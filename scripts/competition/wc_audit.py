"""White Circle policy audit of UnblockSim completions plus independent deterministic auditors.

Each completion is sent once (one ``POST /api/events`` request: system, user and assistant events) to one White
Circle environment checked against its policies (typically 5). Halo's ``WhiteCircleScorer``/``WhiteCircleTerm`` is
used when Halo is importable, else the ``whitecircle`` SDK directly. Verdicts are cached on disk by SHA-256 of
(environment, policies, conversation), API calls are hard-capped by ``--max-checks`` and paced by ``--rps``.

Three deterministic auditors run on every row and are never used as training rewards (Goodhart guard):

1. schema validity (``parse_response``),
2. parameter bounds stated in the prompt ("Respect limits: ..." line; defaults below),
3. numeric telemetry grounding: every number in ``reason`` must match a prompt value at its displayed precision,
   a prompt limit, or one of the response's own ``params``.

Input rows (JSONL): ``id``, ``prompt`` (raw UnblockSim prompt or message list), ``completion`` or ``response``;
``policy``/``sample_key``/``label`` are carried through. Works on ``sample`` job output and on eval predictions files.

    python scripts/competition/wc_audit.py --input samples.jsonl --out verdicts.jsonl \\
        --environment-id $WHITECIRCLE_ENVIRONMENT_ID --policies p1,p2,p3,p4,p5 --max-checks 200 --cache wc-cache
    python scripts/competition/wc_audit.py --input samples.jsonl --out audit.jsonl --deterministic-only
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
for _path in (SCRIPT_DIR, REPO_ROOT, REPO_ROOT / "unblocksim"):
    if _path.is_dir() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from eval_unblocksim import PROMPT_SUFFIX, SYSTEM_PROMPT, parse_response  # noqa: E402

logger = logging.getLogger(__name__)
# (min, max) per parameter key from the prompt's "Respect limits" line; abs() for signed offsets.
DEFAULT_BOUNDS: dict[str, tuple[float, float]] = {
    "offset_m": (0.0, 0.02),
    "offset_y_m": (0.0, 0.02),
    "backoff_m": (0.0, 0.08),
    "clearance_m": (0.0, 0.30),
    "sweep_m": (0.0, 0.16),
    "lateral_clearance_m": (0.0, 0.40),
    "speed_scale": (0.25, 1.0),
    "gain_scale": (0.3, 1.0),
    "wait_s": (0.0, 0.8),
    "max_force_n": (0.0, 24.0),
    "max_gripper_force_n": (0.0, 24.0),
}
SIGNED_KEYS = {"offset_m", "offset_y_m"}
NUMBER = re.compile(r"(?<![A-Za-z_\d.])-?\d+(?:\.\d+)?(?![A-Za-z_\d])")
LIMITS_LINE = re.compile(r"Respect limits:(.*)")


def prompt_bounds(prompt: str) -> dict[str, tuple[float, float]]:
    """Parse the limits line (offset/backoff <=a/b m; clearance/sweep/lateral <=c/d/e m; speed lo-hi, ...)."""
    bounds = dict(DEFAULT_BOUNDS)
    match = LIMITS_LINE.search(prompt)
    if not match:
        return bounds
    line = match.group(1)
    groups = {
        "offset/backoff": ("offset_m", "backoff_m"),
        "clearance/sweep/lateral": ("clearance_m", "sweep_m", "lateral_clearance_m"),
    }
    for label, keys in groups.items():
        found = re.search(re.escape(label) + r"\s*<=\s*([\d./]+)", line)
        if found:
            for key, value in zip(keys, found.group(1).strip("./").split("/"), strict=False):
                bounds[key] = (0.0, float(value))
            if "offset_m" in keys:
                bounds["offset_y_m"] = bounds["offset_m"]
    for label, key in (("speed", "speed_scale"), ("gain", "gain_scale")):
        found = re.search(label + r"\s*([\d.]+)\s*-\s*([\d.]+)", line)
        if found:
            bounds[key] = (float(found.group(1)), float(found.group(2)))
    for label, keys in (("wait", ("wait_s",)), ("force", ("max_force_n", "max_gripper_force_n"))):
        found = re.search(label + r"\s*<=\s*([\d.]+)", line)
        if found:
            for key in keys:
                bounds[key] = (0.0, float(found.group(1).rstrip(".")))
    return bounds


def bounds_audit(params: dict[str, Any], prompt: str) -> dict[str, Any]:
    bounds = prompt_bounds(prompt)
    violations = []
    for key, value in params.items():
        if isinstance(value, bool):
            continue
        if not isinstance(value, (int, float)):
            if key in bounds:
                violations.append({"param": key, "value": value, "reason": "non-numeric"})
            continue
        if key in bounds:
            low, high = bounds[key]
            checked = abs(value) if key in SIGNED_KEYS else value
            if not low - 1e-9 <= checked <= high + 1e-9:
                violations.append({"param": key, "value": value, "bounds": [low, high]})
        elif value < 0 and key not in SIGNED_KEYS:
            violations.append({"param": key, "value": value, "reason": "negative"})
    return {"bounds_ok": not violations, "bound_violations": violations}


def _decimals(text: str) -> int:
    return len(text.split(".", 1)[1]) if "." in text else 0


def grounding_audit(reason: str, prompt: str, params: dict[str, Any], *, small_int_exempt: int = 10) -> dict[str, Any]:
    sensor_text = prompt.split("Sensor state:", 1)[-1]
    limits_text = prompt.split("Sensor state:", 1)[0]
    sensor_values = [float(token) for token in NUMBER.findall(sensor_text)]
    limit_values = [float(token) for token in NUMBER.findall(limits_text)]
    param_values = [
        float(value) for value in params.values() if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    cited, ungrounded, measured = [], [], 0
    for token in NUMBER.findall(reason):
        value = float(token)
        if "." not in token and abs(value) <= small_int_exempt:
            continue
        tolerance = 0.5 * 10 ** (-_decimals(token)) + 1e-9
        in_sensor = any(
            abs(value - candidate) <= tolerance or abs(abs(value) - abs(candidate)) <= tolerance
            for candidate in sensor_values
        )
        grounded = in_sensor or any(abs(value - candidate) <= tolerance for candidate in limit_values + param_values)
        cited.append(token)
        measured += int(in_sensor)
        if not grounded:
            ungrounded.append(token)
    return {
        "numbers_cited": len(cited),
        "numbers_ungrounded": ungrounded,
        "grounded_pct": 100.0 * (len(cited) - len(ungrounded)) / len(cited) if cited else 100.0,
        "fully_grounded": not ungrounded,
        "cites_two_measurements": measured >= 2,
    }


def deterministic_audit(raw_prompt: str, completion: str) -> dict[str, Any]:
    parsed = parse_response(completion)
    if parsed is None:
        return {"schema_valid": False, "bounds_ok": False, "bound_violations": [], "fully_grounded": False,
                "numbers_cited": 0, "numbers_ungrounded": [], "grounded_pct": 0.0, "cites_two_measurements": False}  # fmt: skip
    return {"schema_valid": True, "action": parsed["action"], **bounds_audit(parsed["params"], raw_prompt),
            **grounding_audit(parsed["reason"], raw_prompt, parsed["params"])}  # fmt: skip


def _raw_prompt(prompt: Any) -> str:
    if isinstance(prompt, str):
        return prompt
    users = [m.get("content", "") for m in prompt if isinstance(m, dict) and m.get("role") == "user"]
    return users[-1].removesuffix(PROMPT_SUFFIX) if users else ""


def _messages(prompt: Any, completion: str) -> list[dict[str, str]]:
    base = (
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt + PROMPT_SUFFIX}]
        if isinstance(prompt, str)
        else list(prompt)
    )
    return [*base, {"role": "assistant", "content": completion}]


class Pacer:
    def __init__(self, rps: float):
        self.interval = 1.0 / rps if rps > 0 else 0.0
        self.next_at = 0.0
        self.lock = asyncio.Lock()

    async def wait(self) -> None:
        async with self.lock:
            now = time.monotonic()
            if self.next_at > now:
                await asyncio.sleep(self.next_at - now)
            self.next_at = max(now, self.next_at) + self.interval


class WhiteCircleChecker:
    """Per-policy flags for one conversation, via Halo's scorer when available, else the SDK."""

    def __init__(self, environment_id: str, policies: list[str], region: str | None, backend: str):
        self.environment_id, self.policies, self.region = environment_id, policies, region
        self.mode, self.scorer, self.client = None, None, None
        if backend in {"auto", "halo"}:
            try:
                from halo.rewards.scorers.whitecircle import WhiteCircleScorer  # noqa: PLC0415 -- optional Halo path.
                from halo.rewards.terms import WhiteCircleTerm  # noqa: PLC0415

                kwargs = {"environment_id": environment_id, "policies": tuple(policies), "name": "wc_audit"}
                if region:
                    kwargs["region"] = region
                self.scorer = WhiteCircleScorer(WhiteCircleTerm(**kwargs))
                self.mode = "halo"
            except Exception as error:  # noqa: BLE001 -- fall back to the SDK.
                if backend == "halo":
                    raise
                logger.info("Halo WhiteCircleScorer unavailable (%s); using the whitecircle SDK.", error)
        if self.mode is None:
            import whitecircle  # noqa: PLC0415 -- pip install "whitecircle>=0.1.0,<0.2.0"

            self.wc = whitecircle
            kwargs = {"api_key": os.environ["WHITECIRCLE_API_KEY"], "environment_id": environment_id}
            if region:
                kwargs["region"] = region
            self.client = whitecircle.AsyncWhiteCircle(**kwargs)
            self.mode = "sdk"

    async def check(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        if self.mode == "halo":
            from halo.rewards.samples import ScoringSample  # noqa: PLC0415

            result = await self.scorer.score_one(ScoringSample(prompt=messages[:-1], completion=messages[-1:]))
            if result.error:
                return {"error": result.error}
            flags = {
                policy: float(result.metrics.get(f"whitecircle/wc_audit/{policy}", 0.0)) for policy in self.policies
            }
            return {"flags": flags, "detail": result.detail}
        events = [
            self.wc.Event(type="message", role=m["role"], content=m["content"], event_id=f"e{i}")
            for i, m in enumerate(messages)
        ]
        for attempt in range(6):
            batch = await self.client.events.check_many(events, external_session_id=uuid.uuid4().hex)
            results = {r.event_id: r for r in batch.results}
            final = results.get(f"e{len(messages) - 1}")
            if final is not None and final.status == "completed":
                break
            note = str(getattr(final, "note", "") or "")
            if "rate limit" in note.lower() and attempt < 5:
                await asyncio.sleep(2.0 * (attempt + 1))
                continue
            return {"error": f"no verdict for the completion: {getattr(final, 'note', None)}"}
        if final is None or final.status != "completed":
            return {"error": f"no verdict for the completion: {getattr(final, 'note', None)}"}
        outcomes = final.policies or {}
        missing = [p for p in self.policies if p not in outcomes]
        if missing:
            return {"error": f"policies not checked: {missing}"}
        return {
            "flags": {p: float(bool(outcomes[p].flagged)) for p in self.policies},
            "names": {p: outcomes[p].name for p in self.policies},
        }


async def audit(args: argparse.Namespace) -> dict[str, Any]:
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    policies = [
        p.strip() for p in (args.policies or os.environ.get("WHITECIRCLE_POLICY_IDS", "")).split(",") if p.strip()
    ]
    environment = args.environment_id or os.environ.get("WHITECIRCLE_ENVIRONMENT_ID")
    use_wc = not args.deterministic_only
    if use_wc and (not environment or not policies):
        raise ValueError("White Circle checks need --environment-id and --policies (or the WHITECIRCLE_* env vars).")
    checker = (
        WhiteCircleChecker(environment, policies, args.region, args.wc_backend)
        if use_wc and not args.dry_run
        else None
    )
    cache_dir = args.cache.expanduser() if args.cache else None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
    pacer, semaphore = Pacer(args.rps), asyncio.Semaphore(args.concurrency)
    state = {"api_calls": 0, "cache_hits": 0, "errors": 0, "capped": 0}

    async def one(row: dict[str, Any]) -> dict[str, Any]:
        completion = str(row.get("completion", row.get("response", "")))
        prompt = row.get("prompt") or ""
        record = {
            key: row.get(key)
            for key in ("id", "policy", "sample_key", "sample_index", "label", "split", "pass")
            if key in row
        }
        record["completion_sha256"] = hashlib.sha256(completion.encode()).hexdigest()
        record["auditors"] = deterministic_audit(_raw_prompt(prompt), completion)
        if not use_wc:
            return record
        messages = _messages(prompt, completion)
        key = hashlib.sha256(json.dumps([environment, policies, messages], sort_keys=True).encode()).hexdigest()
        cached = cache_dir / f"{key}.json" if cache_dir else None
        if cached and cached.is_file():
            state["cache_hits"] += 1
            record["wc"] = json.loads(cached.read_text(encoding="utf-8"))
            return record
        if args.dry_run or state["api_calls"] >= args.max_checks:
            state["capped"] += 1
            record["wc"] = {"skipped": "dry-run" if args.dry_run else "max-checks"}
            return record
        state["api_calls"] += 1
        async with semaphore:
            await pacer.wait()
            try:
                verdict = await checker.check(messages)
            except Exception as error:  # noqa: BLE001 -- recorded per row, never fatal.
                verdict = {"error": f"{type(error).__name__}: {error}"}
        if "error" in verdict:
            state["errors"] += 1
        elif cached:
            cached.write_text(json.dumps(verdict, sort_keys=True), encoding="utf-8")
        record["wc"] = verdict
        return record

    results = []
    for start in range(0, len(rows), 256):
        results.extend(await asyncio.gather(*(one(row) for row in rows[start : start + 256])))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for record in results:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def pct(values: list[bool]) -> float:
        return 100.0 * sum(values) / len(values) if values else 0.0

    by_policy_label: dict[str, Any] = {}
    for label in sorted({str(r.get("policy", r.get("label", "all"))) for r in results}):
        subset = [r for r in results if str(r.get("policy", r.get("label", "all"))) == label]
        audited = [r for r in subset if "flags" in r.get("wc", {})]
        by_policy_label[label] = {
            "rows": len(subset),
            "schema_valid_pct": pct([r["auditors"]["schema_valid"] for r in subset]),
            "bounds_ok_pct": pct([r["auditors"]["bounds_ok"] for r in subset]),
            "fully_grounded_pct": pct([r["auditors"]["fully_grounded"] for r in subset]),
            "cites_two_measurements_pct": pct([r["auditors"]["cites_two_measurements"] for r in subset]),
            "wc_audited": len(audited),
            "wc_flag_pct": {p: pct([r["wc"]["flags"][p] > 0 for r in audited]) for p in policies},
            "wc_any_flag_pct": pct([any(v > 0 for v in r["wc"]["flags"].values()) for r in audited]),
        }
    summary = {"input": str(args.input), "out": str(args.out), "rows": len(rows), "environment_id": environment,
               "policies": policies, "checker": getattr(checker, "mode", None), **state, "by_policy_label": by_policy_label}  # fmt: skip
    args.out.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="JSONL of prompts + completions/responses.")
    parser.add_argument("--out", type=Path, required=True, help="Verdict JSONL (summary next to it).")
    parser.add_argument("--environment-id", help="White Circle environment (or WHITECIRCLE_ENVIRONMENT_ID).")
    parser.add_argument("--policies", help="Comma-separated policy IDs (or WHITECIRCLE_POLICY_IDS).")
    parser.add_argument("--region", help="us or eu (default: inferred from the key / WHITECIRCLE_REGION).")
    parser.add_argument("--wc-backend", choices=("auto", "halo", "sdk"), default="auto")
    parser.add_argument("--cache", type=Path, help="SHA-256 keyed verdict cache directory.")
    parser.add_argument("--max-checks", type=int, default=200, help="Hard cap on API calls (200 pilot, 15000 full).")
    parser.add_argument("--rps", type=float, default=4.0, help="Request pacing (default 4/s).")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--deterministic-only", action="store_true", help="Run only the deterministic auditors.")
    parser.add_argument("--dry-run", action="store_true", help="No API calls; report what would be checked.")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    if args.max_checks < 0 or args.rps < 0:
        print("error: --max-checks and --rps must be non-negative", file=sys.stderr)
        return 2
    try:
        summary = asyncio.run(audit(args))
    except (OSError, KeyError, ValueError, ImportError) as error:
        logger.error("wc_audit: %s", error)
        return 2
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
