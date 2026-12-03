"""Score fixed, oracle, and Nebius chat-completion baselines on saved rollouts.

Live evaluation uses an OpenAI-compatible endpoint and never writes credentials or
raw model responses to the scorecard. A five-record smoke test runs before the
remaining eval requests; successful smoke responses are reused in the full scores.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .actions import ACTION_NAMES, action_parameters
from .eval_harness import load_decisions, parse_response, score_responses

API_BASE = "https://api.tokenfactory.nebius.com/v1"
LIVE_MODELS = (
    "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "google/gemma-3-27b-it",
    "openai/gpt-oss-120b",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017",
)
REASONING_MODELS = {
    "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "openai/gpt-oss-120b",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017",
}
MAX_TOKENS = {
    model: 2048 if model == "deepseek-ai/DeepSeek-V4.1-Flash-1017" else 1024 if model in REASONING_MODELS else 512
    for model in LIVE_MODELS
}
MAX_ESTIMATED_SPEND_USD = 1.90
# Upper-bound price envelope used before dispatch; actual token usage is estimated
# from response metadata when available and checked against the same strict cap.
PLANNING_PRICE_PER_MILLION = {"input": 0.20, "output": 0.80}


def load_api_key(env_file: Path) -> str:
    """Read the API key without printing it or storing it in an output file."""
    if not os.environ.get("NEBIUS_API_KEY") and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, separator, value = line.partition("=")
            if separator and name.strip().removeprefix("export ").strip() == "NEBIUS_API_KEY":
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '\"'):
                    value = value[1:-1]
                os.environ["NEBIUS_API_KEY"] = value
                break
    key = os.environ.get("NEBIUS_API_KEY", "").strip()
    if not key:
        raise RuntimeError("NEBIUS_API_KEY is unavailable in the environment or configured env file.")
    return key


def _completion_prompt(decision: dict[str, Any]) -> str:
    from .sim import build_prompt

    return build_prompt(decision) + "\nReturn only the required JSON object. Do not include analysis or markdown."


def _http_json(url: str, payload: dict[str, Any], api_key: str, timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        value = json.loads(response.read().decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Nebius returned a non-object response.")
    return value


def _response_text(body: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    try:
        choice = body["choices"][0]
        message = choice["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("Nebius response is missing choices[0].message.") from exc
    content = message.get("content", "")
    if isinstance(content, list):
        text = "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    else:
        text = str(content or "")
    finish_reason = str(choice.get("finish_reason", "unknown"))
    usage = body.get("usage", {}) if isinstance(body.get("usage", {}), dict) else {}
    return text, finish_reason, usage


def _one_live_request(
    decision: dict[str, Any],
    model: str,
    api_key: str,
    api_base: str,
    timeout: float,
    retries: int,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You choose a bounded robotic recovery action from measured telemetry. Return exactly one JSON object with action, params, and reason. No markdown or outside text."},
            {"role": "user", "content": _completion_prompt(decision)},
        ],
        "temperature": 0,
        "max_tokens": MAX_TOKENS[model],
    }
    if model == "deepseek-ai/DeepSeek-V4.1-Flash-1017":
        payload["reasoning_effort"] = "low"
    last_status = "unknown"
    for attempt in range(retries + 1):
        try:
            body = _http_json(f"{api_base.rstrip('/')}/chat/completions", payload, api_key, timeout)
            text, finish_reason, usage = _response_text(body)
            return {
                "id": str(decision["id"]),
                "model": model,
                "response": text,
                "finish_reason": finish_reason,
                "usage": usage,
                "max_tokens": MAX_TOKENS[model],
            }
        except urllib.error.HTTPError as exc:
            last_status = f"HTTP {exc.code}"
            if exc.code < 500 and exc.code != 429:
                break
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
            last_status = type(exc).__name__
        if attempt < retries:
            time.sleep(min(2**attempt, 8))
    return {
        "id": str(decision["id"]),
        "model": model,
        "response": "",
        "finish_reason": "request_error",
        "usage": {},
        "max_tokens": MAX_TOKENS[model],
        "error": last_status,
    }


def _estimated_tokens(text: str) -> int:
    # BPE tokenization is model-specific; this overestimates typical JSON/text prompts.
    return max(1, math.ceil(len(text) / 3))


def _projected_cost(decisions: list[dict[str, Any]]) -> float:
    total = 0.0
    for model in LIVE_MODELS:
        for decision in decisions:
            prompt_tokens = _estimated_tokens(_completion_prompt(decision)) + 128
            total += prompt_tokens * PLANNING_PRICE_PER_MILLION["input"] / 1_000_000
            total += MAX_TOKENS[model] * PLANNING_PRICE_PER_MILLION["output"] / 1_000_000
    return total


def _actual_estimated_cost(requests: list[dict[str, Any]], decisions: dict[str, dict[str, Any]]) -> float:
    total = 0.0
    for result in requests:
        decision = decisions[result["id"]]
        usage = result.get("usage", {})
        input_tokens = int(usage.get("prompt_tokens", usage.get("input_tokens", _estimated_tokens(_completion_prompt(decision)) + 128)))
        output_tokens = int(usage.get("completion_tokens", usage.get("output_tokens", _estimated_tokens(result.get("response", "")))))
        total += input_tokens * PLANNING_PRICE_PER_MILLION["input"] / 1_000_000
        total += output_tokens * PLANNING_PRICE_PER_MILLION["output"] / 1_000_000
    return total


def _run_requests(
    jobs: list[tuple[dict[str, Any], str]],
    *,
    api_key: str,
    api_base: str,
    concurrency: int,
    timeout: float,
    retries: int,
) -> list[dict[str, Any]]:
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [
            pool.submit(_one_live_request, decision, model, api_key, api_base, timeout, retries)
            for decision, model in jobs
        ]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
    return results


def _smoke_records(eval_id: list[dict[str, Any]], eval_ood: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    combined = []
    for index in range(max(len(eval_id), len(eval_ood))):
        if index < len(eval_id):
            combined.append(eval_id[index])
        if index < len(eval_ood):
            combined.append(eval_ood[index])
        if len(combined) >= count:
            return combined[:count]
    return combined


def _baseline_responses(decisions: list[dict[str, Any]], baseline: str, random_seed: int) -> dict[str, str]:
    responses: dict[str, str] = {}
    for decision in decisions:
        if baseline == "always_retry":
            action = "retry"
        elif baseline == "always_re_approach_high":
            action = "re_approach_high"
        elif baseline == "random_uniform":
            seed = int(decision["metadata"]["seed"]) + random_seed
            action = random.Random(seed).choice(ACTION_NAMES)
        elif baseline == "oracle_upper_bound":
            rewards = decision["counterfactuals"]["action_rewards"]
            action = max(ACTION_NAMES, key=lambda name: (float(rewards[name]), -ACTION_NAMES.index(name)))
        else:
            raise ValueError(f"Unknown baseline {baseline!r}.")
        responses[str(decision["id"])] = json.dumps({
            "action": action,
            "params": action_parameters(action),
            "reason": "Selected by the declared deterministic baseline rule.",
        }, separators=(",", ":"))
    return responses


def _escalation_f1(report: dict[str, Any]) -> float:
    overall = report["overall"]
    precision = float(overall["infeasible_escalation_precision_pct"]) / 100.0
    recall = float(overall["infeasible_escalation_recall_pct"]) / 100.0
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def _leaderboard_row(name: str, id_report: dict[str, Any], ood_report: dict[str, Any], combined: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": name,
        "valid_json_pct": combined["overall"]["valid_json_pct"],
        "id_best_action_pct": id_report["overall"]["exact_best_action_pct"],
        "id_mean_reward": id_report["overall"]["mean_physics_reward"],
        "id_success_pct": id_report["overall"]["success_pct"],
        "ood_best_action_pct": ood_report["overall"]["exact_best_action_pct"],
        "ood_mean_reward": ood_report["overall"]["mean_physics_reward"],
        "ood_success_pct": ood_report["overall"]["success_pct"],
        "escalation_f1": _escalation_f1(combined),
    }


def evaluate(
    *,
    eval_id_path: Path,
    eval_ood_path: Path,
    out_path: Path,
    env_file: Path,
    api_base: str = API_BASE,
    concurrency: int = 8,
    smoke_count: int = 5,
    timeout: float = 90.0,
    retries: int = 3,
    random_seed: int = 4409,
    live: bool = True,
) -> dict[str, Any]:
    eval_id = load_decisions(eval_id_path)
    eval_ood = load_decisions(eval_ood_path)
    if not eval_id or not eval_ood:
        raise ValueError("Both evaluation decision files must contain at least one group.")
    id_by_id = {str(record["id"]): record for record in eval_id}
    ood_by_id = {str(record["id"]): record for record in eval_ood}
    all_decisions = {**id_by_id, **ood_by_id}
    scorecards: dict[str, Any] = {}
    leaderboard: list[dict[str, Any]] = []

    deterministic = ("always_retry", "always_re_approach_high", "random_uniform", "oracle_upper_bound")
    for baseline in deterministic:
        id_responses = _baseline_responses(eval_id, baseline, random_seed)
        ood_responses = _baseline_responses(eval_ood, baseline, random_seed)
        id_report = score_responses(eval_id, id_responses)
        ood_report = score_responses(eval_ood, ood_responses)
        combined_responses = {**id_responses, **ood_responses}
        combined = score_responses(eval_id + eval_ood, combined_responses)
        scorecards[baseline] = {"eval_id": id_report, "eval_ood": ood_report, "combined": combined}
        leaderboard.append(_leaderboard_row(baseline, id_report, ood_report, combined))

    smoke_metadata: dict[str, Any] = {"samples_per_model": 0, "models": {}}
    live_results: dict[str, dict[str, Any]] = {}
    if live:
        smoke = _smoke_records(eval_id, eval_ood, smoke_count)
        if len(smoke) < smoke_count:
            raise ValueError(f"Need at least {smoke_count} combined groups for the live smoke test; found {len(smoke)}.")
        projected_cost = _projected_cost(eval_id + eval_ood)
        if projected_cost >= MAX_ESTIMATED_SPEND_USD:
            raise RuntimeError("Conservative projected token cost reaches the configured spend ceiling; no live requests were sent.")
        api_key = load_api_key(env_file)
        smoke_jobs = [(decision, model) for model in LIVE_MODELS for decision in smoke]
        smoke_calls = _run_requests(
            smoke_jobs,
            api_key=api_key,
            api_base=api_base,
            concurrency=concurrency,
            timeout=timeout,
            retries=retries,
        )
        smoke_by_key = {(item["model"], item["id"]): item for item in smoke_calls}
        smoke_failures = []
        for model in LIVE_MODELS:
            model_calls = [smoke_by_key[(model, str(decision["id"]))] for decision in smoke]
            valid_count = sum(parse_response(item.get("response", "")) is not None for item in model_calls)
            length_count = sum(item.get("finish_reason") == "length" for item in model_calls)
            smoke_metadata["models"][model] = {
                "valid_json_count": valid_count,
                "samples": len(smoke),
                "valid_json_pct": 100.0 * valid_count / len(smoke),
                "max_tokens": MAX_TOKENS[model],
                "truncated_count": length_count,
                "request_errors": sum("error" in item for item in model_calls),
            }
            if valid_count != len(smoke) or length_count:
                smoke_failures.append(model)
        smoke_metadata["samples_per_model"] = len(smoke)
        smoke_metadata["estimated_cost_usd"] = _actual_estimated_cost(smoke_calls, all_decisions)
        if smoke_failures:
            raise RuntimeError("Five-sample smoke test failed clean-JSON or completion checks for: " + ", ".join(smoke_failures))

        full_jobs = [
            (decision, model)
            for model in LIVE_MODELS
            for decision in eval_id + eval_ood
            if (model, str(decision["id"])) not in smoke_by_key
        ]
        full_calls = _run_requests(
            full_jobs,
            api_key=api_key,
            api_base=api_base,
            concurrency=concurrency,
            timeout=timeout,
            retries=retries,
        )
        all_calls = smoke_calls + full_calls
        estimated_cost = _actual_estimated_cost(all_calls, all_decisions)
        if estimated_cost >= MAX_ESTIMATED_SPEND_USD:
            raise RuntimeError("Conservative token-cost estimate reached the configured spend ceiling; scorecard not written.")
        for model in LIVE_MODELS:
            model_calls = [item for item in all_calls if item["model"] == model]
            responses = {item["id"]: item.get("response", "") for item in model_calls}
            id_responses = {key: value for key, value in responses.items() if key in id_by_id}
            ood_responses = {key: value for key, value in responses.items() if key in ood_by_id}
            id_report = score_responses(eval_id, id_responses)
            ood_report = score_responses(eval_ood, ood_responses)
            combined = score_responses(eval_id + eval_ood, responses)
            live_results[model] = {"eval_id": id_report, "eval_ood": ood_report, "combined": combined}
            scorecards[model] = live_results[model]
            leaderboard.append(_leaderboard_row(model, id_report, ood_report, combined))
        smoke_metadata["full_requests"] = len(full_calls)
        smoke_metadata["request_count_total"] = len(all_calls)
        smoke_metadata["estimated_cost_usd"] = estimated_cost
        smoke_metadata["usage_tokens"] = {
            "input": sum(int(item.get("usage", {}).get("prompt_tokens", item.get("usage", {}).get("input_tokens", 0))) for item in all_calls),
            "output": sum(int(item.get("usage", {}).get("completion_tokens", item.get("usage", {}).get("output_tokens", 0))) for item in all_calls),
        }

    scorecard = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "sources": {"eval_id": eval_id_path.name, "eval_ood": eval_ood_path.name},
        "live_api": {
            "enabled": live,
            "api_base": api_base,
            "concurrency": concurrency if live else 0,
            "smoke_test": smoke_metadata,
            "max_tokens_by_model": MAX_TOKENS,
            "estimated_spend_ceiling_usd": MAX_ESTIMATED_SPEND_USD,
            "planning_price_ceiling_per_million": PLANNING_PRICE_PER_MILLION,
        },
        "results": scorecards,
        "leaderboard": leaderboard,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scorecard, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return scorecard


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-id", type=Path, required=True, help="Raw eval_id_decisions.jsonl file.")
    parser.add_argument("--eval-ood", type=Path, required=True, help="Raw eval_ood_decisions.jsonl file.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON scorecard.")
    parser.add_argument("--env-file", type=Path, default=Path("/Users/felipearce/src/halo-modal/.env"))
    parser.add_argument("--api-base", default=API_BASE)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--smoke-count", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--random-seed", type=int, default=4409)
    parser.add_argument("--no-live", action="store_true", help="Score only the four deterministic baselines.")
    args = parser.parse_args()
    result = evaluate(
        eval_id_path=args.eval_id,
        eval_ood_path=args.eval_ood,
        out_path=args.out,
        env_file=args.env_file,
        api_base=args.api_base,
        concurrency=args.concurrency,
        smoke_count=args.smoke_count,
        timeout=args.timeout,
        retries=args.retries,
        random_seed=args.random_seed,
        live=not args.no_live,
    )
    print(json.dumps({"leaderboard": result["leaderboard"], "live_api": result["live_api"]}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
