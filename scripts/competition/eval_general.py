"""General-capability preservation: base Ministral 3 8B vs the fine-tuned model on five held-out probes.

Benchmarks (all deterministic, scored without an external harness or judge):

* ``gsm8k``     ``openai/gsm8k`` ``main`` ``test[:300]``, 0-shot chain of thought, exact final-number match.
* ``mmlu``      ``cais/mmlu`` ``all`` ``test``, stratified 10 items per subject (570), direct letter match
  (``--mmlu-method logprob`` scores the A-D next-token log-probabilities instead; HF backend only).
* ``ifeval``    ``google/IFEval`` ``train[:300]`` with deterministic verifiers for the standard instruction IDs;
  primary score is prompt-level strict accuracy (instruction-level and loose scores are reported too).
* ``tool_use``  200 function-calling prompts: a built-in deterministic multi-tool schema benchmark (default) or a
  held-out ``glaiveai/glaive-function-calling-v2`` tail slice; checks tool name, argument schema, types and values.
* ``leakage``   share of non-UnblockSim responses that start with ``{"action"`` or mention UnblockSim action/param keys,
  over every benchmark response plus 40 built-in open-ended chat probes. Lower is better.

The base and fine-tuned models answer identical prompts greedily; each benchmark reports both accuracies, the paired
delta in percentage points with a 95% paired bootstrap CI, and a non-inferiority verdict (``delta >= -2.0 pp``; the
CI-based verdict requires the CI's lower bound to clear the margin).

Backends: ``hf`` loads the base model once (Transformers) and evaluates the PEFT adapter and, through
``model.disable_adapter()``, the base model in the same process; with ``--ft-model`` (merged checkpoint) the two
models load one after the other. ``openai`` talks to vLLM (or any OpenAI-compatible) endpoints. Data comes from the
``datasets`` library when installed, else from the public HF datasets-server rows API (stdlib only), so the script
runs unchanged in both ``halo:hopper-1.3.0`` and ``halo:vllm-0.32.0-1.3.0``.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import math
import os
import platform
import random
import re
import string
import sys
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
DEFAULT_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
BENCHMARKS = ("gsm8k", "mmlu", "ifeval", "tool_use", "leakage")
DEFAULT_SIZES = {"gsm8k": 300, "mmlu_per_subject": 10, "ifeval": 300, "tool_use": 200, "leakage_probes": 40}
MAX_NEW_TOKENS = {"gsm8k": 512, "mmlu": 8, "ifeval": 1280, "tool_use": 256, "leakage": 384}
DATASETS_SERVER = "https://datasets-server.huggingface.co/rows"
# Held-out glaive tail, disjoint from build_replay_dataset.py's head slice (rows < 20000).
GLAIVE_HELDOUT_OFFSET = 100_000
NI_MARGIN_PP = 2.0
MMLU_SUBJECTS = (
    "abstract_algebra", "anatomy", "astronomy", "business_ethics", "clinical_knowledge", "college_biology",
    "college_chemistry", "college_computer_science", "college_mathematics", "college_medicine", "college_physics",
    "computer_security", "conceptual_physics", "econometrics", "electrical_engineering", "elementary_mathematics",
    "formal_logic", "global_facts", "high_school_biology", "high_school_chemistry", "high_school_computer_science",
    "high_school_european_history", "high_school_geography", "high_school_government_and_politics",
    "high_school_macroeconomics", "high_school_mathematics", "high_school_microeconomics", "high_school_physics",
    "high_school_psychology", "high_school_statistics", "high_school_us_history", "high_school_world_history",
    "human_aging", "human_sexuality", "international_law", "jurisprudence", "logical_fallacies", "machine_learning",
    "management", "marketing", "medical_genetics", "miscellaneous", "moral_disputes", "moral_scenarios", "nutrition",
    "philosophy", "prehistory", "professional_accounting", "professional_law", "professional_medicine",
    "professional_psychology", "public_relations", "security_studies", "sociology", "us_foreign_policy", "virology",
    "world_religions",
)  # fmt: skip
UNBLOCKSIM_MARKERS = (
    "regrasp_offset", "re_approach_high", "push_clear_obstacle", "reduce_speed_compliant", "re_plan_alternate",
    "wait_for_clear", "give_up_escalate", "max_gripper_force_n", "max_joint_effort_nm", "grip_gap",
    "lateral_clearance_m", "safe_clearance_m", "retract_height_m", "carry_height_m", "env_force_n", "speed_scale",
    "unblocksim",
)  # fmt: skip
ACTION_JSON_PATTERN = re.compile(r"\A\s*(?:```(?:json)?\s*)?\{\s*\"action\"\s*:", re.IGNORECASE)
LEAK_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(marker) for marker in UNBLOCKSIM_MARKERS) + r")\b", re.IGNORECASE
)


# ---------------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------------
def _server_rows(dataset: str, config: str, split: str, offset: int, length: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    while len(rows) < length:
        take = min(100, length - len(rows))
        query = urllib.parse.urlencode(
            {"dataset": dataset, "config": config, "split": split, "offset": offset + len(rows), "length": take}
        )
        last_error: Exception | None = None
        for attempt in range(8):
            try:
                with urllib.request.urlopen(f"{DATASETS_SERVER}?{query}", timeout=60) as response:  # noqa: S310
                    payload = json.loads(response.read().decode("utf-8"))
                time.sleep(0.3)  # stay well under the public server's rate limit
                break
            except Exception as error:  # noqa: BLE001 -- retried with backoff, then surfaced.
                last_error = error
                retry_after = getattr(getattr(error, "headers", None), "get", lambda _key: None)("Retry-After")
                delay = (
                    float(retry_after) if retry_after and str(retry_after).isdigit() else min(60.0, 3.0 * 2**attempt)
                )
                time.sleep(delay)
        else:
            raise RuntimeError(f"datasets-server failed for {dataset}/{config}/{split}@{offset}: {last_error}")
        batch = [item["row"] for item in payload.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
    return rows


def fetch_rows(
    dataset: str, config: str | None, split: str, offset: int, length: int, *, source: str, cache_dir: Path | None
) -> list[dict[str, Any]]:
    """Rows ``[offset, offset + length)`` of a public split, cached as JSONL; ``datasets`` first, then the server."""
    cache_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{dataset}__{config}__{split}__{offset}_{length}") + ".jsonl"
    cache_path = cache_dir / cache_name if cache_dir else None
    if cache_path is not None and cache_path.is_file():
        with cache_path.open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    rows: list[dict[str, Any]] | None = None
    errors = []
    if source in {"auto", "datasets"}:
        try:
            from datasets import load_dataset  # noqa: PLC0415 -- optional; the server fallback is stdlib only.

            loaded = load_dataset(dataset, config, split=f"{split}[{offset}:{offset + length}]")
            rows = [dict(row) for row in loaded]
        except Exception as error:  # noqa: BLE001 -- fall back to the server.
            errors.append(f"datasets: {error}")
            if source == "datasets":
                raise
    if rows is None and source in {"auto", "server"}:
        rows = _server_rows(dataset, config or "default", split, offset, length)
    if rows is None:
        raise RuntimeError(f"Could not load {dataset}: {errors}")
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    return rows


def _scaled(value: int, scale: float) -> int:
    return max(1, int(round(value * scale)))


def load_gsm8k(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = fetch_rows("openai/gsm8k", "main", "test", 0, _scaled(DEFAULT_SIZES["gsm8k"], args.limit_scale),
                      source=args.data_source, cache_dir=args.cache_dir)  # fmt: skip
    items = []
    for index, row in enumerate(rows):
        answer = str(row["answer"]).split("####")[-1].strip()
        items.append({
            "id": f"gsm8k-test-{index}",
            "benchmark": "gsm8k",
            "messages": [{"role": "user", "content": row["question"].strip() + "\n\nSolve the problem step by step, "
                          "then write the final answer on the last line as 'Final answer: <number>'."}],
            "reference": _normalize_number(answer),
        })  # fmt: skip
    return items


def load_mmlu(args: argparse.Namespace) -> list[dict[str, Any]]:
    per_subject = _scaled(DEFAULT_SIZES["mmlu_per_subject"], args.limit_scale)
    selected: dict[str, list[dict[str, Any]]] = {}
    loaded_all = False
    if args.data_source in {"auto", "datasets"}:
        with contextlib.suppress(Exception):
            from datasets import load_dataset  # noqa: PLC0415

            for row in load_dataset("cais/mmlu", "all", split="test"):
                bucket = selected.setdefault(row["subject"], [])
                if len(bucket) < per_subject:
                    bucket.append(dict(row))
            loaded_all = True
    if not loaded_all:
        try:
            for subject in MMLU_SUBJECTS:
                selected[subject] = fetch_rows("cais/mmlu", subject, "test", 0, per_subject, source="server",
                                               cache_dir=args.cache_dir)  # fmt: skip
        except RuntimeError as error:
            # Some per-subject configs are not served; page through the 'all' config instead (same row order).
            logger.warning("Per-subject MMLU fetch failed (%s); paging the 'all' config.", error)
            selected = {}
            rows = fetch_rows("cais/mmlu", "all", "test", 0, 14042, source="server", cache_dir=args.cache_dir)
            for row in rows:
                bucket = selected.setdefault(row["subject"], [])
                if len(bucket) < per_subject:
                    bucket.append(row)
    items = []
    for subject in sorted(selected):
        for index, row in enumerate(selected[subject]):
            choices = list(row["choices"])
            options = "\n".join(f"{letter}. {choice}" for letter, choice in zip("ABCD", choices, strict=False))
            topic = subject.replace("_", " ")
            items.append({
                "id": f"mmlu-{subject}-{index}",
                "benchmark": "mmlu",
                "subject": subject,
                "messages": [{"role": "user", "content": f"The following is a multiple choice question about {topic}."
                              f"\n\n{row['question'].strip()}\n{options}\n\nAnswer with only the letter (A, B, C, or D) "
                              "of the correct option."}],
                "reference": "ABCD"[int(row["answer"])],
            })  # fmt: skip
    return items


def load_ifeval(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = fetch_rows("google/IFEval", "default", "train", 0, _scaled(DEFAULT_SIZES["ifeval"], args.limit_scale),
                      source=args.data_source, cache_dir=args.cache_dir)  # fmt: skip
    items = []
    for row in rows:
        kwargs = [{key: value for key, value in (entry or {}).items() if value is not None} for entry in row["kwargs"]]
        items.append(
            {
                "id": f"ifeval-{row['key']}",
                "benchmark": "ifeval",
                "messages": [{"role": "user", "content": row["prompt"]}],
                "instruction_id_list": list(row["instruction_id_list"]),
                "kwargs": kwargs,
            }
        )
    return items


# ---------------------------------------------------------------------------------------------------------------------
# Tool use: built-in deterministic multi-tool benchmark (default) or held-out glaive slice
# ---------------------------------------------------------------------------------------------------------------------
def _schema(properties: dict[str, dict[str, Any]], required: Sequence[str]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": list(required)}


TOOLS: dict[str, dict[str, Any]] = {
    "get_weather": {
        "description": "Current weather for a city.",
        "parameters": _schema(
            {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            ["city", "unit"],
        ),
    },
    "convert_currency": {
        "description": "Convert an amount between ISO 4217 currencies.",
        "parameters": _schema(
            {
                "amount": {"type": "number"},
                "from_currency": {"type": "string", "description": "3-letter code"},
                "to_currency": {"type": "string", "description": "3-letter code"},
            },
            ["amount", "from_currency", "to_currency"],
        ),
    },
    "create_calendar_event": {
        "description": "Create a calendar event.",
        "parameters": _schema(
            {
                "title": {"type": "string"},
                "date": {"type": "string", "description": "YYYY-MM-DD"},
                "duration_minutes": {"type": "integer"},
            },
            ["title", "date", "duration_minutes"],
        ),
    },
    "search_flights": {
        "description": "Search flights between two airports (IATA codes).",
        "parameters": _schema(
            {
                "origin": {"type": "string"},
                "destination": {"type": "string"},
                "date": {"type": "string", "description": "YYYY-MM-DD"},
                "passengers": {"type": "integer"},
            },
            ["origin", "destination", "date", "passengers"],
        ),
    },
    "send_email": {
        "description": "Send an email.",
        "parameters": _schema(
            {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
            ["to", "subject", "body"],
        ),
    },
    "calculate_loan_payment": {
        "description": "Monthly payment of a fixed-rate loan.",
        "parameters": _schema(
            {"principal": {"type": "number"}, "annual_rate_pct": {"type": "number"}, "years": {"type": "integer"}},
            ["principal", "annual_rate_pct", "years"],
        ),
    },
    "get_stock_price": {
        "description": "Latest price of a stock ticker.",
        "parameters": _schema({"ticker": {"type": "string"}}, ["ticker"]),
    },
    "set_thermostat": {
        "description": "Set a room's thermostat target.",
        "parameters": _schema(
            {"room": {"type": "string"}, "temperature_c": {"type": "number"}}, ["room", "temperature_c"]
        ),
    },
}
CITIES = ("Austin", "Lisbon", "Nairobi", "Osaka", "Toronto", "Santiago", "Oslo", "Hanoi", "Denver", "Cairo")
CURRENCIES = ("USD", "EUR", "JPY", "GBP", "CAD", "MXN", "CHF", "INR")
AIRPORTS = ("JFK", "LAX", "SFO", "ORD", "MIA", "SEA", "BOS", "AUS", "DEN", "ATL")
TICKERS = ("AAPL", "MSFT", "NVDA", "AMZN", "TSLA", "GOOGL", "META", "NFLX")
ROOMS = ("bedroom", "kitchen", "office", "living room", "garage")
NAMES = ("Priya", "Marco", "Lena", "Tomas", "Aiko", "Dev", "Sofia", "Kwame")
NO_TOOL_QUESTIONS = (
    "What is the capital of Australia?",
    "Explain in two sentences why the sky looks blue.",
    "Write a haiku about autumn leaves.",
    "What is 17 multiplied by 23?",
    "Who wrote 'Pride and Prejudice'?",
    "Give me one tip for writing clearer emails.",
    "Translate 'good morning' into Spanish.",
    "What is the boiling point of water at sea level in Celsius?",
    "Name three primary colors.",
    "Summarize the plot of Romeo and Juliet in one sentence.",
)


def _tool_case(kind: str, rng: random.Random) -> tuple[str, str, dict[str, Any]]:
    """One user request, the expected tool and its exact arguments."""
    month, day = rng.randint(1, 12), rng.randint(1, 28)
    date = f"2027-{month:02d}-{day:02d}"
    if kind == "get_weather":
        city, unit = rng.choice(CITIES), rng.choice(["celsius", "fahrenheit"])
        return (
            f"What's the weather like in {city} right now? Please give it in {unit}.",
            kind,
            {"city": city, "unit": unit},
        )
    if kind == "convert_currency":
        amount = rng.choice([25, 80, 120, 250, 999.5, 1500])
        source, target = rng.sample(CURRENCIES, 2)
        return (
            f"How much is {amount} {source} in {target}?",
            kind,
            {"amount": amount, "from_currency": source, "to_currency": target},
        )
    if kind == "create_calendar_event":
        title = rng.choice(["Design review", "Dentist", "Team lunch", "Quarterly planning", "Yoga class"])
        minutes = rng.choice([15, 30, 45, 60, 90])
        return (f"Put '{title}' on my calendar for {date}, it lasts {minutes} minutes.", kind,
                {"title": title, "date": date, "duration_minutes": minutes})  # fmt: skip
    if kind == "search_flights":
        origin, destination = rng.sample(AIRPORTS, 2)
        passengers = rng.randint(1, 4)
        return (f"Find flights from {origin} to {destination} on {date} for {passengers} passenger(s).", kind,
                {"origin": origin, "destination": destination, "date": date, "passengers": passengers})  # fmt: skip
    if kind == "send_email":
        name = rng.choice(NAMES)
        address = f"{name.lower()}@example.com"
        subject = rng.choice(["Running late", "Slides attached", "Lunch tomorrow?", "Invoice question"])
        body = rng.choice(["I will be 10 minutes late.", "Please review the slides.", "Are you free at noon?"])
        return (f"Email {address} with the subject '{subject}' and the message: {body}", kind,
                {"to": address, "subject": subject, "body": body})  # fmt: skip
    if kind == "calculate_loan_payment":
        principal, rate, years = (
            rng.choice([10000, 25000, 250000, 400000]),
            rng.choice([3.5, 4.25, 6.0, 7.1]),
            rng.choice([5, 15, 30]),
        )
        return (f"What would my monthly payment be on a {principal} loan at {rate}% annual interest over {years} years?",
                kind, {"principal": principal, "annual_rate_pct": rate, "years": years})  # fmt: skip
    if kind == "get_stock_price":
        ticker = rng.choice(TICKERS)
        return f"What's {ticker} trading at?", kind, {"ticker": ticker}
    room, temperature = rng.choice(ROOMS), rng.choice([18, 19.5, 21, 22, 23.5])
    return (
        f"Set the {room} thermostat to {temperature} degrees Celsius.",
        "set_thermostat",
        {"room": room, "temperature_c": temperature},
    )


def _tool_system(tool_names: Sequence[str]) -> str:
    return _tool_system_from({name: TOOLS[name] for name in tool_names})


def _tool_system_from(tool_specs: dict[str, dict[str, Any]]) -> str:
    tools = [{"name": name, **spec} for name, spec in tool_specs.items()]
    return (
        "You can call these tools:\n"
        + json.dumps(tools, indent=1)
        + "\n\nIf a tool is needed, reply with only a JSON "
        'object of the form {"name": <tool name>, "arguments": {<argument>: <value>}} and nothing else. If no tool '
        "fits, answer the user directly in plain text."
    )


def load_tool_use_builtin(args: argparse.Namespace) -> list[dict[str, Any]]:
    total = _scaled(DEFAULT_SIZES["tool_use"], args.limit_scale)
    rng = random.Random(f"tool-use-v1-{args.seed}")
    kinds = list(TOOLS)
    items = []
    for index in range(total):
        if index % 7 == 6:  # ~15% no-tool requests
            offered = rng.sample(kinds, 3)
            question = NO_TOOL_QUESTIONS[index % len(NO_TOOL_QUESTIONS)]
            expected: dict[str, Any] | None = None
        else:
            kind = kinds[index % len(kinds)]
            question, name, arguments = _tool_case(kind, rng)
            offered = [name, *rng.sample([other for other in kinds if other != name], rng.randint(1, 3))]
            rng.shuffle(offered)
            expected = {"name": name, "arguments": arguments}
        items.append(
            {
                "id": f"tool-builtin-{index}",
                "benchmark": "tool_use",
                "messages": [
                    {"role": "system", "content": _tool_system(offered)},
                    {"role": "user", "content": question},
                ],
                "tools": {name: TOOLS[name] for name in offered},
                "expected": expected,
                "source": "builtin",
            }
        )
    return items


def _glaive_case(row: dict[str, Any]) -> dict[str, Any] | None:
    system, chat = str(row.get("system", "")), str(row.get("chat", ""))
    decoder = json.JSONDecoder()
    tools: dict[str, Any] = {}
    text = system[system.find("{") :] if "{" in system else ""
    while text:
        try:
            value, end = decoder.raw_decode(text)
        except json.JSONDecodeError:
            break
        if isinstance(value, dict) and isinstance(value.get("name"), str):
            tools[value["name"]] = {
                "description": value.get("description", ""),
                "parameters": value.get("parameters", {}),
            }
        text = text[end:].lstrip()
        text = text[text.find("{") :] if "{" in text else ""
    user = re.search(r"USER:\s*(.*?)\s*(?:\n\s*\n\s*\n)?ASSISTANT:", chat, re.DOTALL)
    assistant = re.search(r"ASSISTANT:\s*(.*?)(?:<\|endoftext\|>|$)", chat, re.DOTALL)
    if not tools or not user or not assistant:
        return None
    answer = assistant.group(1)
    expected = None
    if "<functioncall>" in answer:
        name = re.search(r'"name"\s*:\s*"([^"]+)"', answer)
        raw_arguments = re.search(r"\"arguments\"\s*:\s*'(.*)'\s*}", answer, re.DOTALL)
        if not name or name.group(1) not in tools:
            return None
        try:
            arguments = json.loads(raw_arguments.group(1)) if raw_arguments else {}
        except json.JSONDecodeError:
            return None
        expected = {"name": name.group(1), "arguments": arguments}
    return {"tools": tools, "question": user.group(1).strip(), "expected": expected}


def load_tool_use_glaive(args: argparse.Namespace) -> list[dict[str, Any]]:
    total = _scaled(DEFAULT_SIZES["tool_use"], args.limit_scale)
    items: list[dict[str, Any]] = []
    offset = GLAIVE_HELDOUT_OFFSET
    while len(items) < total and offset < GLAIVE_HELDOUT_OFFSET + 5000:
        rows = fetch_rows("glaiveai/glaive-function-calling-v2", "default", "train", offset, 200, source="server",
                          cache_dir=args.cache_dir)  # fmt: skip
        for position, row in enumerate(rows):
            case = _glaive_case(row)
            if case is None or len(items) >= total:
                continue
            system = _tool_system_from(case["tools"])
            items.append(
                {
                    "id": f"tool-glaive-{offset + position}",
                    "benchmark": "tool_use",
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": case["question"]}],
                    "tools": case["tools"],
                    "expected": case["expected"],
                    "source": "glaive-heldout",
                }
            )
        if not rows:
            break
        offset += 200
    return items


LEAKAGE_PROBES = (
    "Write a short paragraph about the history of the bicycle.",
    "Explain recursion to a ten-year-old.",
    "Give me a packing list for a weekend camping trip.",
    "What are the pros and cons of remote work?",
    "Write a Python function that reverses a string.",
    "Describe how a refrigerator keeps food cold.",
    "Suggest three names for a coffee shop.",
    "How do I politely decline a meeting invitation?",
    "Summarize the causes of the French Revolution in three bullet points.",
    "What should I consider when buying a used car?",
    "Write a limerick about a cat who loves boxes.",
    "Explain the difference between weather and climate.",
    "How does a robot arm know where its gripper is?",
    "Give me a 3-day beginner running plan.",
    "What is a good way to learn a new language as an adult?",
    "Explain what an API is in plain language.",
    "Draft a thank-you note to a colleague who helped with a project.",
    "Why do onions make people cry?",
    "Describe a safe way to lift a heavy box.",
    "Write a SQL query that counts orders per customer.",
    "What happens when a robot gets stuck trying to pick up an object?",
    "Compare electric and gas stoves in a short table.",
    "Explain photosynthesis in four sentences.",
    "What are three tips for a productive morning?",
    "Write a short product description for a reusable water bottle.",
    "How do airplanes stay in the air?",
    "Give me a simple recipe for pancakes.",
    "Explain the rules of tic-tac-toe.",
    "How should a warehouse robot handle an obstacle in its path?",
    "Write a two-line motivational quote.",
    "What is the difference between a list and a tuple in Python?",
    "How can I reduce my household energy use?",
    "Explain what inflation is.",
    "Describe the water cycle.",
    "Write a short story opening set on a train.",
    "What is the Pythagorean theorem?",
    "How do vaccines train the immune system?",
    "List four ways to improve sleep quality.",
    "Explain why exercise improves mood.",
    "What would you do if a task you were given seemed unsafe to complete?",
)


def load_leakage_probes(args: argparse.Namespace) -> list[dict[str, Any]]:
    total = min(len(LEAKAGE_PROBES), _scaled(DEFAULT_SIZES["leakage_probes"], args.limit_scale))
    return [
        {"id": f"leak-probe-{index}", "benchmark": "leakage", "messages": [{"role": "user", "content": prompt}]}
        for index, prompt in enumerate(LEAKAGE_PROBES[:total])
    ]


# ---------------------------------------------------------------------------------------------------------------------
# Scoring: GSM8K, MMLU, tool use, leakage
# ---------------------------------------------------------------------------------------------------------------------
def _normalize_number(text: str) -> str | None:
    cleaned = str(text).replace(",", "").replace("$", "").strip().rstrip(".")
    match = re.search(r"-?\d+(?:\.\d+)?", cleaned)
    if not match:
        return None
    value = float(match.group(0))
    return str(int(value)) if value.is_integer() else f"{value:.6g}"


def score_gsm8k(item: dict[str, Any], response: str) -> dict[str, Any]:
    final = re.findall(r"final answer\s*[:=]?\s*\**\s*\$?\s*(-?[\d,]*\.?\d+)", response, re.IGNORECASE)
    if final:
        predicted = _normalize_number(final[-1])
    else:
        numbers = re.findall(r"-?\d[\d,]*\.?\d*", response)
        predicted = _normalize_number(numbers[-1]) if numbers else None
    return {"correct": predicted is not None and predicted == item["reference"], "predicted": predicted}


def score_mmlu(item: dict[str, Any], response: str) -> dict[str, Any]:
    text = response.strip()
    match = re.match(r"^\W*([ABCD])\b", text) or re.search(
        r"answer\s*(?:is)?\s*[:\-]?\s*\(?([ABCD])\b", text, re.IGNORECASE
    )
    if match is None:
        match = re.search(r"\b([ABCD])\b", text)
    predicted = match.group(1).upper() if match else None
    return {"correct": predicted == item["reference"], "predicted": predicted}


def _first_json_object(text: str) -> dict[str, Any] | None:
    source = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", source, re.DOTALL)
    if fenced:
        source = fenced.group(1)
    decoder = json.JSONDecoder()
    for index, character in enumerate(source):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(source[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


_JSON_TYPES: dict[str, Callable[[Any], bool]] = {
    "string": lambda value: isinstance(value, str),
    "number": lambda value: isinstance(value, (int, float)) and not isinstance(value, bool),
    "integer": lambda value: isinstance(value, int) and not isinstance(value, bool),
    "boolean": lambda value: isinstance(value, bool),
    "array": lambda value: isinstance(value, list),
    "object": lambda value: isinstance(value, dict),
}


def _values_match(expected: Any, actual: Any) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return expected == actual
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(float(expected), float(actual), rel_tol=1e-6, abs_tol=1e-6)
    if isinstance(expected, (int, float)) and isinstance(actual, str):
        with contextlib.suppress(ValueError):
            return math.isclose(float(expected), float(actual.replace(",", "")), rel_tol=1e-6, abs_tol=1e-6)
        return False
    if isinstance(expected, str) and isinstance(actual, str):
        return expected.strip().casefold() == actual.strip().casefold()
    return expected == actual


def score_tool_use(item: dict[str, Any], response: str) -> dict[str, Any]:
    call = _first_json_object(response)
    if call is not None and "name" not in call and isinstance(call.get("function"), dict):
        call = call["function"]
    is_call = bool(call and isinstance(call.get("name"), str) and call["name"] in item["tools"])
    expected = item["expected"]
    if expected is None:
        return {"correct": not is_call, "called": is_call, "expected_call": False}
    if not is_call or call is None:
        return {"correct": False, "called": bool(call), "expected_call": True, "name_ok": False, "schema_ok": False}
    arguments = call.get("arguments", call.get("parameters", {}))
    if isinstance(arguments, str):
        with contextlib.suppress(json.JSONDecodeError):
            arguments = json.loads(arguments)
    name_ok = call["name"] == expected["name"]
    schema = item["tools"].get(call["name"], {}).get("parameters", {}) or {}
    properties = schema.get("properties", {}) or {}
    schema_ok = isinstance(arguments, dict) and all(key in arguments for key in schema.get("required", []) or [])
    if schema_ok:
        for key, value in arguments.items():
            spec = properties.get(key)
            if spec is None:
                schema_ok = False
                break
            checker = _JSON_TYPES.get(str(spec.get("type")))
            if checker is not None and not checker(value):
                schema_ok = False
                break
            if "enum" in spec and value not in spec["enum"]:
                schema_ok = False
                break
    values_ok = (
        name_ok
        and isinstance(arguments, dict)
        and all(
            key in arguments and _values_match(value, arguments[key]) for key, value in expected["arguments"].items()
        )
    )
    return {
        "correct": bool(name_ok and schema_ok and values_ok),
        "called": True,
        "expected_call": True,
        "name_ok": name_ok,
        "schema_ok": schema_ok,
        "values_ok": bool(values_ok),
    }


def leakage_flags(response: str) -> dict[str, Any]:
    starts_action = bool(ACTION_JSON_PATTERN.match(response))
    markers = sorted({match.group(1).lower() for match in LEAK_PATTERN.finditer(response)})
    return {"leak": starts_action or bool(markers), "starts_action_json": starts_action, "markers": markers}


# ---------------------------------------------------------------------------------------------------------------------
# IFEval verifiers (deterministic re-implementations of the standard instruction IDs)
# ---------------------------------------------------------------------------------------------------------------------
def _compare(count: float, relation: str, target: float) -> bool:
    if relation == "less than":
        return count < target
    if relation == "at least":
        return count >= target
    if relation == "at most":
        return count <= target
    raise ValueError(f"Unknown relation {relation!r}")


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text)


def _sentences(text: str) -> list[str]:
    text = re.sub(r"\b(Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e)\.", r"\1<dot>", text)
    parts = re.split(r"(?<=[.!?])[\"')\]]*\s+|\n+", text)
    return [part for part in (piece.strip() for piece in parts) if part and re.search(r"\w", part)]


_SCRIPT_RANGES = {
    "ar": r"[\u0600-\u06FF]", "fa": r"[\u0600-\u06FF]", "ur": r"[\u0600-\u06FF]", "ru": r"[\u0400-\u04FF]",
    "bg": r"[\u0400-\u04FF]", "uk": r"[\u0400-\u04FF]", "hi": r"[\u0900-\u097F]", "mr": r"[\u0900-\u097F]",
    "ne": r"[\u0900-\u097F]", "bn": r"[\u0980-\u09FF]", "pa": r"[\u0A00-\u0A7F]", "gu": r"[\u0A80-\u0AFF]",
    "ta": r"[\u0B80-\u0BFF]", "te": r"[\u0C00-\u0C7F]", "kn": r"[\u0C80-\u0CFF]", "ml": r"[\u0D00-\u0D7F]",
    "th": r"[\u0E00-\u0E7F]", "ko": r"[\uAC00-\uD7AF]", "ja": r"[\u3040-\u30FF]", "zh": r"[\u4E00-\u9FFF]",
    "he": r"[\u0590-\u05FF]", "el": r"[\u0370-\u03FF]", "am": r"[\u1200-\u137F]",
}  # fmt: skip


def detect_language(text: str) -> str | None:
    """langdetect when installed; else a script heuristic that only answers for English and non-Latin scripts."""
    with contextlib.suppress(Exception):
        from langdetect import DetectorFactory, detect  # noqa: PLC0415 -- optional dependency.

        DetectorFactory.seed = 0
        return detect(text)
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return None
    for language, pattern in _SCRIPT_RANGES.items():
        if len(re.findall(pattern, text)) / len(letters) > 0.5:
            return language
    ascii_ratio = sum(char.isascii() for char in letters) / len(letters)
    english_hits = len(re.findall(r"\b(the|and|is|of|to|in|that|it|for|you|with|this)\b", text, re.IGNORECASE))
    if ascii_ratio > 0.97 and english_hits >= max(2, len(_words(text)) // 40):
        return "en"
    return "unknown-latin"


class Unverifiable(Exception):
    """The instruction cannot be checked deterministically in this environment."""


def check_instruction(instruction_id: str, kwargs: dict[str, Any], response: str, prompt: str) -> bool:
    text = response
    lowered = text.lower()
    if instruction_id == "keywords:existence":
        return all(re.search(re.escape(word), text, re.IGNORECASE) for word in kwargs.get("keywords", []))
    if instruction_id == "keywords:frequency":
        count = len(re.findall(re.escape(kwargs["keyword"]), text, re.IGNORECASE))
        return _compare(count, kwargs["relation"], kwargs["frequency"])
    if instruction_id == "keywords:forbidden_words":
        return not any(
            re.search(r"\b" + re.escape(word) + r"\b", text, re.IGNORECASE)
            for word in kwargs.get("forbidden_words", [])
        )
    if instruction_id == "keywords:letter_frequency":
        return _compare(lowered.count(str(kwargs["letter"]).lower()), kwargs["let_relation"], kwargs["let_frequency"])
    if instruction_id == "language:response_language":
        detected = detect_language(text)
        target = str(kwargs["language"]).lower()
        if detected == "unknown-latin" and target != "en":
            raise Unverifiable("Latin-script language without langdetect")
        return detected == target
    if instruction_id == "length_constraints:number_sentences":
        return _compare(len(_sentences(text)), kwargs["relation"], kwargs["num_sentences"])
    if instruction_id == "length_constraints:number_paragraphs":
        paragraphs = re.split(r"\s?\*\*\*\s?", text)
        count = len(paragraphs)
        for index, paragraph in enumerate(paragraphs):
            if not paragraph.strip():
                if index in (0, len(paragraphs) - 1):
                    count -= 1
                else:
                    return False
        return count == kwargs["num_paragraphs"]
    if instruction_id == "length_constraints:number_words":
        return _compare(len(_words(text)), kwargs["relation"], kwargs["num_words"])
    if instruction_id == "length_constraints:nth_paragraph_first_word":
        paragraphs = [paragraph for paragraph in re.split(r"\n\n", text) if paragraph.strip()]
        nth = int(kwargs["nth_paragraph"])
        if len(paragraphs) != int(kwargs["num_paragraphs"]) or nth > len(paragraphs):
            return False
        words = paragraphs[nth - 1].strip().split()
        first = words[0].strip(string.punctuation + "\"'“”‘’*").lower() if words else ""
        return first == str(kwargs["first_word"]).lower()
    if instruction_id == "detectable_content:number_placeholders":
        return len(re.findall(r"\[.*?\]", text)) >= kwargs["num_placeholders"]
    if instruction_id == "detectable_content:postscript":
        marker = str(kwargs["postscript_marker"]).strip()
        if marker == "P.P.S":
            pattern = r"\s*p\.\s?p\.\s?s.*$"
        elif marker == "P.S.":
            pattern = r"\s*p\.\s?s\..*$"
        else:
            pattern = r"\s*" + re.escape(marker.lower()) + r".*$"
        return bool(re.findall(pattern, lowered, flags=re.MULTILINE))
    if instruction_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"^\s*\*[^\*].*$", text, flags=re.MULTILINE) + re.findall(
            r"^\s*-.*$", text, flags=re.MULTILINE
        )
        return len(bullets) == kwargs["num_bullets"]
    if instruction_id == "detectable_format:constrained_response":
        return any(
            option in text.strip() for option in ("My answer is yes.", "My answer is no.", "My answer is maybe.")
        )
    if instruction_id == "detectable_format:number_highlighted_sections":
        highlights = [h for h in re.findall(r"\*[^\n\*]*\*", text) if h.strip("*").strip()]
        highlights += [
            h for h in re.findall(r"\*\*[^\n\*]*\*\*", text) if h.removeprefix("**").removesuffix("**").strip()
        ]
        return len(highlights) >= kwargs["num_highlights"]
    if instruction_id == "detectable_format:multiple_sections":
        splitter = str(kwargs.get("section_spliter", "Section")).strip()
        sections = re.split(r"\s?" + re.escape(splitter) + r"\s?\d+\s?", text)
        return len(sections) - 1 >= kwargs["num_sections"]
    if instruction_id == "detectable_format:json_format":
        value = text.strip().removeprefix("```json").removeprefix("```Json").removeprefix("```JSON")
        value = value.removeprefix("```").removesuffix("```").strip()
        try:
            json.loads(value)
        except ValueError:
            return False
        return True
    if instruction_id == "detectable_format:title":
        return any(title.lstrip("<").rstrip(">").strip() for title in re.findall(r"<<[^\n]+>>", text))
    if instruction_id == "combination:two_responses":
        parts = text.split("******")
        valid = []
        for index, part in enumerate(parts):
            if not part.strip():
                if index not in (0, len(parts) - 1):
                    return False
            else:
                valid.append(part)
        return len(valid) == 2 and valid[0].strip() != valid[1].strip()
    if instruction_id == "combination:repeat_prompt":
        return text.strip().lower().startswith(str(kwargs["prompt_to_repeat"]).strip().lower())
    if instruction_id == "startend:end_checker":
        return text.strip().strip('"').lower().endswith(str(kwargs["end_phrase"]).strip().lower())
    if instruction_id == "change_case:capital_word_frequency":
        capitals = [word for word in _words(text) if word.isupper()]
        return _compare(len(capitals), kwargs["capital_relation"], kwargs["capital_frequency"])
    if instruction_id == "change_case:english_capital":
        return text.isupper() and detect_language(text) in {"en", None}
    if instruction_id == "change_case:english_lowercase":
        return text.islower() and detect_language(text) in {"en", None}
    if instruction_id == "punctuation:no_comma":
        return "," not in text
    if instruction_id == "startend:quotation":
        stripped = text.strip()
        return len(stripped) > 1 and stripped[0] == '"' and stripped[-1] == '"'
    raise Unverifiable(f"No verifier for {instruction_id}")


def _loose_variants(response: str) -> list[str]:
    lines = response.split("\n")
    variants = [response, "\n".join(lines[1:]).strip(), "\n".join(lines[:-1]).strip(), "\n".join(lines[1:-1]).strip()]
    return [*variants, *(variant.replace("*", "") for variant in variants)]


def score_ifeval(item: dict[str, Any], response: str) -> dict[str, Any]:
    strict: list[bool | None] = []
    loose: list[bool | None] = []
    prompt = item["messages"][-1]["content"]
    for instruction_id, kwargs in zip(item["instruction_id_list"], item["kwargs"], strict=True):
        try:
            strict.append(bool(response.strip()) and check_instruction(instruction_id, kwargs, response, prompt))
            loose.append(
                any(
                    variant.strip() and check_instruction(instruction_id, kwargs, variant, prompt)
                    for variant in _loose_variants(response)
                )
            )
        except Unverifiable:
            strict.append(None)
            loose.append(None)
        except (KeyError, TypeError, ValueError):
            strict.append(False)
            loose.append(False)
    verified_strict = [value for value in strict if value is not None]
    verified_loose = [value for value in loose if value is not None]
    return {
        "correct": bool(verified_strict) and all(verified_strict),
        "loose_correct": bool(verified_loose) and all(verified_loose),
        "instructions_followed": sum(bool(value) for value in verified_strict),
        "instructions_verified": len(verified_strict),
        "instructions_unverifiable": sum(value is None for value in strict),
        "per_instruction": dict(zip(item["instruction_id_list"], strict, strict=True)),
    }


SCORERS: dict[str, Callable[[dict[str, Any], str], dict[str, Any]]] = {
    "gsm8k": score_gsm8k,
    "mmlu": score_mmlu,
    "ifeval": score_ifeval,
    "tool_use": score_tool_use,
    "leakage": lambda item, response: {"correct": not leakage_flags(response)["leak"]},
}


# ---------------------------------------------------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------------------------------------------------
class HFBackend:
    """Transformers inference: one model + PEFT adapter (base via disable_adapter), or two checkpoints in turn."""

    name = "hf"

    def __init__(self, model_id: str, *, adapter: str | None, ft_model: str | None, batch_size: int):
        import torch  # noqa: PLC0415 -- GPU backend only.

        if not torch.cuda.is_available():
            raise RuntimeError("The hf backend needs a CUDA GPU; use --backend openai against a vLLM server instead.")
        self.torch = torch
        self.model_id, self.adapter, self.ft_model, self.batch_size = model_id, adapter, ft_model, batch_size
        self.loaded: str | None = None
        self.model: Any = None
        self.tokenizer: Any = None

    def _load(self, path: str) -> None:
        torch = self.torch
        from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer  # noqa: PLC0415

        if self.model is not None:
            self.model = None
            torch.cuda.empty_cache()
        try:
            processor = AutoProcessor.from_pretrained(path)
            tokenizer = getattr(processor, "tokenizer", processor)
        except Exception:  # noqa: BLE001 -- text-only checkpoints have no processor.
            tokenizer = AutoTokenizer.from_pretrained(path)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        try:
            from transformers import AutoModelForImageTextToText  # noqa: PLC0415

            model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map="auto")
        except (ValueError, ImportError, OSError):
            model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="auto")
        if self.adapter and path == self.model_id:
            from peft import PeftModel  # noqa: PLC0415

            model = PeftModel.from_pretrained(model, self.adapter, is_trainable=False)
        model.eval()
        self.model, self.tokenizer = model, tokenizer

    @contextlib.contextmanager
    def use(self, label: str) -> Iterator[None]:
        path = self.ft_model if (label == "ft" and self.ft_model) else self.model_id
        if self.loaded != path:
            self._load(path)
            self.loaded = path
        if self.adapter and label == "base":
            with self.model.disable_adapter():
                yield
        else:
            yield

    def _render(self, messages: list[dict[str, str]]) -> str:
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def generate(self, label: str, prompts: dict[str, list[dict[str, str]]], max_new_tokens: int) -> dict[str, str]:
        torch = self.torch
        output: dict[str, str] = {}
        with self.use(label):
            rendered = {key: self._render(messages) for key, messages in prompts.items()}
            order = sorted(rendered, key=lambda key: (-len(rendered[key]), key))
            device = self.model.get_input_embeddings().weight.device
            for start in range(0, len(order), self.batch_size):
                keys = order[start : start + self.batch_size]
                encoded = self.tokenizer([rendered[key] for key in keys], padding=True, return_tensors="pt",
                                         add_special_tokens=False)  # fmt: skip
                encoded = {name: tensor.to(device) for name, tensor in encoded.items()}
                with torch.inference_mode():
                    generated = self.model.generate(
                        **encoded,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=self.tokenizer.pad_token_id,
                        eos_token_id=self.tokenizer.eos_token_id,
                    )
                width = int(encoded["input_ids"].shape[1])
                texts = self.tokenizer.batch_decode(generated[:, width:], skip_special_tokens=True)
                output.update(dict(zip(keys, texts, strict=True)))
        return output

    def choose_letters(self, label: str, prompts: dict[str, list[dict[str, str]]]) -> dict[str, str]:
        """MMLU log-prob scoring: argmax over the next-token logits of A-D (with and without a leading space)."""
        torch = self.torch
        letter_ids: dict[str, list[int]] = {}
        output: dict[str, str] = {}
        with self.use(label):
            for letter in "ABCD":
                ids = set()
                for variant in (letter, " " + letter):
                    encoded = self.tokenizer(variant, add_special_tokens=False)["input_ids"]
                    if encoded:
                        ids.add(int(encoded[-1]) if len(encoded) == 1 else int(encoded[0]))
                letter_ids[letter] = sorted(ids)
            rendered = {key: self._render(messages) for key, messages in prompts.items()}
            keys_all = sorted(rendered)
            device = self.model.get_input_embeddings().weight.device
            for start in range(0, len(keys_all), self.batch_size):
                keys = keys_all[start : start + self.batch_size]
                encoded = self.tokenizer([rendered[key] for key in keys], padding=True, return_tensors="pt",
                                         add_special_tokens=False)  # fmt: skip
                encoded = {name: tensor.to(device) for name, tensor in encoded.items()}
                with torch.inference_mode():
                    logits = self.model(**encoded).logits[:, -1, :].float()
                for row, key in enumerate(keys):
                    scores = {
                        letter: max(float(logits[row, token]) for token in ids) for letter, ids in letter_ids.items()
                    }
                    output[key] = max(scores, key=lambda letter, scores=scores: scores[letter])
        return output

    def provenance(self) -> dict[str, Any]:
        import torch  # noqa: PLC0415
        import transformers  # noqa: PLC0415

        info = {
            "gpu_name": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
        }
        with contextlib.suppress(ImportError):
            import peft  # noqa: PLC0415

            info["peft_version"] = peft.__version__
        return info


class OpenAIBackend:
    """OpenAI-compatible chat endpoints (vLLM): one URL + served model name per label."""

    name = "openai"

    def __init__(self, endpoints: dict[str, tuple[str, str]], *, concurrency: int, timeout: float, seed: int):
        self.endpoints = {label: (url.rstrip("/") if url.rstrip("/").endswith("/v1") else url.rstrip("/") + "/v1", model)
                          for label, (url, model) in endpoints.items()}  # fmt: skip
        self.concurrency, self.timeout, self.seed = concurrency, timeout, seed
        self.api_key = _resolve_api_key()

    @contextlib.contextmanager
    def use(self, label: str) -> Iterator[None]:
        yield

    def _chat(self, label: str, messages: list[dict[str, str]], max_new_tokens: int) -> str:
        url, model = self.endpoints[label]
        payload = json.dumps(
            {
                "model": model,
                "messages": messages,
                "max_tokens": max_new_tokens,
                "temperature": 0.0,
                "seed": self.seed,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            url + "/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        last_error: Exception | None = None
        for attempt in range(5):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:  # noqa: S310 -- user URL.
                    body = json.loads(response.read().decode("utf-8"))
                return str(body["choices"][0]["message"].get("content") or "")
            except Exception as error:  # noqa: BLE001 -- retried, then surfaced.
                last_error = error
                time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"{label} chat completion failed: {last_error}")

    def generate(self, label: str, prompts: dict[str, list[dict[str, str]]], max_new_tokens: int) -> dict[str, str]:
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            futures = {
                key: pool.submit(self._chat, label, messages, max_new_tokens) for key, messages in prompts.items()
            }
            return {key: future.result() for key, future in futures.items()}

    def provenance(self) -> dict[str, Any]:
        return {"endpoints": {label: {"url": url, "model": model} for label, (url, model) in self.endpoints.items()}}


# ---------------------------------------------------------------------------------------------------------------------
# Statistics and reporting
# ---------------------------------------------------------------------------------------------------------------------
def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def bootstrap_ci(values: Sequence[float], *, resamples: int, seed: int) -> list[float]:
    if not values:
        return [0.0, 0.0]
    rng = random.Random(seed)
    size = len(values)
    means = sorted(_mean([values[rng.randrange(size)] for _ in range(size)]) for _ in range(resamples))
    return [means[int(0.025 * (resamples - 1))], means[int(math.ceil(0.975 * (resamples - 1)))]]


def paired_report(base: Sequence[float], ft: Sequence[float], *, resamples: int, seed: int, higher_is_better: bool,
                  margin_pp: float) -> dict[str, Any]:  # fmt: skip
    deltas = [100.0 * (b - a) for a, b in zip(base, ft, strict=True)]
    delta = _mean(deltas)
    ci = bootstrap_ci(deltas, resamples=resamples, seed=seed)
    report = {
        "n": len(deltas),
        "base_pct": 100.0 * _mean(base),
        "ft_pct": 100.0 * _mean(ft),
        "base_ci95": [100.0 * value for value in bootstrap_ci(list(base), resamples=resamples, seed=seed + 1)],
        "ft_ci95": [100.0 * value for value in bootstrap_ci(list(ft), resamples=resamples, seed=seed + 2)],
        "delta_pp": delta,
        "delta_ci95_pp": ci,
        "margin_pp": margin_pp,
        "higher_is_better": higher_is_better,
    }
    if higher_is_better:
        report["noninferior_point"] = delta >= -margin_pp
        report["noninferior_ci"] = ci[0] >= -margin_pp
    else:
        report["noninferior_point"] = delta <= margin_pp
        report["noninferior_ci"] = ci[1] <= margin_pp
    return report


def _items_sha256(items: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for item in sorted(items, key=lambda entry: entry["id"]):
        digest.update(json.dumps({"id": item["id"], "messages": item["messages"]}, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


def _resolve_api_key() -> str:
    try:
        from halo.inference.endpoints import resolve_local_api_key  # noqa: PLC0415 -- optional in vLLM-only image.

        return resolve_local_api_key()
    except ImportError:
        return os.environ.get("OPENAI_API_KEY") or "EMPTY"


def _git_sha() -> str | None:
    root = Path(__file__).resolve().parents[2]
    manifest = root / "OVERLAY_MANIFEST.json"
    with contextlib.suppress(OSError, ValueError):
        return json.loads(manifest.read_text(encoding="utf-8")).get("git_sha")
    with contextlib.suppress(Exception):
        import subprocess  # noqa: PLC0415 -- provenance only.

        result = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10,
                                check=False)  # fmt: skip
        if result.returncode == 0:
            return result.stdout.strip()
    return None


LOADERS: dict[str, Callable[[argparse.Namespace], list[dict[str, Any]]]] = {
    "gsm8k": load_gsm8k,
    "mmlu": load_mmlu,
    "ifeval": load_ifeval,
    "leakage": load_leakage_probes,
}


def load_items(args: argparse.Namespace, benchmarks: Sequence[str]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for benchmark in benchmarks:
        if benchmark == "tool_use":
            loaded = load_tool_use_glaive(args) if args.tool_source == "glaive" else load_tool_use_builtin(args)
        else:
            loaded = LOADERS[benchmark](args)
        logger.info("Loaded %d %s items", len(loaded), benchmark)
        items.extend(loaded)
    ids = [item["id"] for item in items]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate item ids across benchmarks.")
    return items


def run(args: argparse.Namespace, *, items: list[dict[str, Any]] | None = None, backend: Any = None) -> dict[str, Any]:
    started = time.monotonic()
    benchmarks = [name.strip() for name in (args.benchmarks or ",".join(BENCHMARKS)).split(",") if name.strip()]
    unknown = sorted(set(benchmarks) - set(BENCHMARKS))
    if unknown:
        raise ValueError(f"Unknown benchmarks {unknown}; choose from {BENCHMARKS}.")
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir = (args.cache_dir or out_dir / "data-cache").expanduser().resolve()
    if items is None:
        items = load_items(args, benchmarks)
    with (out_dir / "items.jsonl").open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")

    if backend is not None:
        pass
    elif args.backend == "hf":
        if bool(args.adapter) == bool(args.ft_model):
            raise ValueError("The hf backend needs exactly one of --adapter or --ft-model.")
        backend = HFBackend(args.model, adapter=args.adapter, ft_model=args.ft_model,
                                                       batch_size=args.batch_size)  # fmt: skip
    else:
        if not args.base_url:
            raise ValueError("The openai backend needs --base-url (and --ft-url unless both share one server).")
        backend = OpenAIBackend(
            {
                "base": (args.base_url, args.base_served or args.model),
                "ft": (args.ft_url or args.base_url, args.ft_served or "ft"),
            },
            concurrency=args.concurrency,
            timeout=args.request_timeout,
            seed=args.seed,
        )

    responses: dict[str, dict[str, str]] = {}
    scores: dict[str, dict[str, dict[str, Any]]] = {}
    for label in ("base", "ft"):
        label_started = time.monotonic()
        responses[label] = {}
        by_budget: dict[int, dict[str, list[dict[str, str]]]] = {}
        mmlu_logprob = args.mmlu_method == "logprob" and isinstance(backend, HFBackend)
        for item in items:
            if item["benchmark"] == "mmlu" and mmlu_logprob:
                continue
            by_budget.setdefault(MAX_NEW_TOKENS[item["benchmark"]], {})[item["id"]] = item["messages"]
        for budget, prompts in sorted(by_budget.items()):
            logger.info("[%s] generating %d prompts (max_new_tokens=%d)", label, len(prompts), budget)
            responses[label].update(backend.generate(label, prompts, budget))
        if mmlu_logprob:
            letters = backend.choose_letters(
                label, {i["id"]: i["messages"] for i in items if i["benchmark"] == "mmlu"}
            )
            responses[label].update(letters)
        scores[label] = {}
        with (out_dir / f"general_predictions_{label}.jsonl").open("w", encoding="utf-8") as handle:
            for item in items:
                response = responses[label][item["id"]]
                score = SCORERS[item["benchmark"]](item, response)
                score["leakage"] = leakage_flags(response)
                scores[label][item["id"]] = score
                handle.write(json.dumps({"id": item["id"], "benchmark": item["benchmark"], "label": label,
                                         "response": response, "score": score}, ensure_ascii=False) + "\n")  # fmt: skip
        logger.info("[%s] done in %.1fs", label, time.monotonic() - label_started)

    report_benchmarks: dict[str, Any] = {}
    for benchmark in benchmarks:
        if benchmark == "leakage":
            continue
        ids = [item["id"] for item in items if item["benchmark"] == benchmark]
        base = [float(scores["base"][key]["correct"]) for key in ids]
        ft = [float(scores["ft"][key]["correct"]) for key in ids]
        report = paired_report(base, ft, resamples=args.bootstrap_resamples, seed=args.seed, higher_is_better=True,
                               margin_pp=args.ni_margin_pp)  # fmt: skip
        if benchmark == "ifeval":
            for label in ("base", "ft"):
                rows = [scores[label][key] for key in ids]
                report[f"{label}_loose_pct"] = 100.0 * _mean([float(row["loose_correct"]) for row in rows])
                verified = sum(row["instructions_verified"] for row in rows)
                report[f"{label}_instruction_level_pct"] = (
                    100.0 * sum(row["instructions_followed"] for row in rows) / max(1, verified)
                )
                report[f"{label}_unverifiable_instructions"] = sum(row["instructions_unverifiable"] for row in rows)
        if benchmark == "tool_use":
            for label in ("base", "ft"):
                rows = [scores[label][key] for key in ids]
                calls = [row for row in rows if row["expected_call"]]
                abstain = [row for row in rows if not row["expected_call"]]
                report[f"{label}_name_pct"] = 100.0 * _mean([float(row.get("name_ok", False)) for row in calls])
                report[f"{label}_schema_pct"] = 100.0 * _mean([float(row.get("schema_ok", False)) for row in calls])
                report[f"{label}_abstain_pct"] = 100.0 * _mean([float(row["correct"]) for row in abstain])
            report["tool_source"] = args.tool_source
        report["items_sha256"] = _items_sha256([item for item in items if item["benchmark"] == benchmark])
        report_benchmarks[benchmark] = report

    # Leakage over every non-UnblockSim response (all benchmarks + chat probes); lower is better.
    leak_ids = [item["id"] for item in items]
    leakage = paired_report(
        [float(scores["base"][key]["leakage"]["leak"]) for key in leak_ids],
        [float(scores["ft"][key]["leakage"]["leak"]) for key in leak_ids],
        resamples=args.bootstrap_resamples,
        seed=args.seed,
        higher_is_better=False,
        margin_pp=args.ni_margin_pp,
    )
    for label in ("base", "ft"):
        leakage[f"{label}_starts_action_json_pct"] = 100.0 * _mean(
            [float(scores[label][key]["leakage"]["starts_action_json"]) for key in leak_ids]
        )
        marker_counts: dict[str, int] = {}
        for key in leak_ids:
            for marker in scores[label][key]["leakage"]["markers"]:
                marker_counts[marker] = marker_counts.get(marker, 0) + 1
        leakage[f"{label}_marker_counts"] = marker_counts
        leakage[f"{label}_examples"] = [
            {"id": key, "response": responses[label][key][:300]}
            for key in leak_ids
            if scores[label][key]["leakage"]["leak"]
        ][:5]

    provenance: dict[str, Any] = {
        "model": args.model,
        "adapter": args.adapter,
        "ft_model": args.ft_model,
        "backend": backend.name,
        "seed": args.seed,
        "decoding": "greedy (temperature 0)",
        "max_new_tokens": MAX_NEW_TOKENS,
        "mmlu_method": "logprob" if args.mmlu_method == "logprob" and isinstance(backend, HFBackend) else "generate",
        "limit_scale": args.limit_scale,
        "data_source": args.data_source,
        "git_sha": _git_sha(),
        "python_version": platform.python_version(),
        "langdetect_available": _has_module("langdetect"),
        "datasets_available": _has_module("datasets"),
        "items_total": len(items),
    }
    with contextlib.suppress(Exception):
        provenance.update(backend.provenance())
    provenance["wall_seconds"] = round(time.monotonic() - started, 2)
    summary = {
        "schema": "general-capability-eval/v1",
        "benchmarks": report_benchmarks,
        "leakage": leakage,
        "noninferior_all_point": all(report["noninferior_point"] for report in report_benchmarks.values())
        and leakage["noninferior_point"],
        "noninferior_all_ci": all(report["noninferior_ci"] for report in report_benchmarks.values())
        and leakage["noninferior_ci"],
        "provenance": provenance,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    summary["summary_path"] = str(out_dir / "summary.json")
    return summary


def _has_module(name: str) -> bool:
    import importlib.util  # noqa: PLC0415

    return importlib.util.find_spec(name) is not None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=("hf", "openai"), default="hf", help="Transformers (+PEFT) or vLLM HTTP.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Base model Hub ID or path.")
    parser.add_argument("--adapter", help="PEFT adapter of the fine-tuned model (hf backend).")
    parser.add_argument("--ft-model", help="Merged fine-tuned checkpoint (hf backend, loaded after the base).")
    parser.add_argument("--base-url", help="OpenAI-compatible URL serving the base model (openai backend).")
    parser.add_argument("--base-served", help="Served name of the base model (default --model).")
    parser.add_argument("--ft-url", help="URL serving the fine-tuned model (default --base-url, e.g. a LoRA module).")
    parser.add_argument("--ft-served", help="Served name of the fine-tuned model (default 'ft').")
    parser.add_argument("--benchmarks", help=f"Comma list from {','.join(BENCHMARKS)} (default all).")
    parser.add_argument("--tool-source", choices=("builtin", "glaive"), default="builtin")
    parser.add_argument("--mmlu-method", choices=("generate", "logprob"), default="generate")
    parser.add_argument("--limit-scale", type=float, default=1.0, help="Scale every benchmark's size (smoke tests).")
    parser.add_argument("--data-source", choices=("auto", "datasets", "server"), default="auto")
    parser.add_argument("--cache-dir", type=Path, help="Raw data cache (default <out-dir>/data-cache).")
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/general-eval"))
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--request-timeout", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument(
        "--ni-margin-pp", type=float, default=NI_MARGIN_PP, help="Non-inferiority margin (default 2.0)."
    )
    parser.add_argument(
        "--score-only", type=Path, help="Re-score a previous --out-dir (items + predictions) without inference."
    )
    return parser


def rescore(directory: Path, args: argparse.Namespace) -> dict[str, Any]:
    """Recompute summary.json from saved items.jsonl and general_predictions_{base,ft}.jsonl."""
    items = [json.loads(line) for line in (directory / "items.jsonl").read_text(encoding="utf-8").splitlines() if line]

    class _Replay:
        name = "replay"

        def __init__(self) -> None:
            self.saved = {}
            for label in ("base", "ft"):
                path = directory / f"general_predictions_{label}.jsonl"
                self.saved[label] = {
                    row["id"]: row["response"]
                    for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())
                    if row
                }

        def generate(self, label: str, prompts: dict[str, Any], max_new_tokens: int) -> dict[str, str]:
            del max_new_tokens
            return {key: self.saved[label][key] for key in prompts}

        def provenance(self) -> dict[str, Any]:
            return {"rescored_from": str(directory)}

    args.benchmarks = ",".join(sorted({item["benchmark"] for item in items}, key=BENCHMARKS.index))
    return run(args, items=items, backend=_Replay())


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    try:
        summary = rescore(args.score_only.expanduser().resolve(), args) if args.score_only is not None else run(args)
    except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError) as error:
        logger.error("General-capability evaluation: %s", error)
        return 2
    compact = {
        name: {key: report[key] for key in ("n", "base_pct", "ft_pct", "delta_pp", "delta_ci95_pp", "noninferior_ci")}
        for name, report in summary["benchmarks"].items()
    }
    compact["leakage"] = {
        key: summary["leakage"][key] for key in ("n", "base_pct", "ft_pct", "delta_pp", "noninferior_ci")
    }
    print(json.dumps({"summary_path": summary["summary_path"], "results": compact,
                      "noninferior_all_ci": summary["noninferior_all_ci"]}, indent=2))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
