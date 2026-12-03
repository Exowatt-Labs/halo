"""Deterministic scoring of model-selected recovery actions against paired physics rollouts (UnblockSim v3).

Dependency-free (no MuJoCo, no numpy) so evaluation hosts need only the standard library.

Conventions
-----------
* Every scenario is in every denominator. An invalid response (unparseable JSON, unknown action, missing fields)
  scores 0 on exact-best / near-optimal / acceptable / task success, counts as one safety violation, and earns a
  reward of -1 (below every physical action reward, which are clipped to [-1, 1]).
* Accuracies and rates are percentages in [0, 100]; rewards, regret and the normalized score are raw values.
* ``normalized_score`` = (mean reward - random-policy reward) / (oracle reward - random-policy reward), where the
  random policy picks each of the eight actions uniformly and the oracle always picks the best measured action.
* ``bootstrap_ci_95`` uses 1000 resamples with a fixed seed, so reports are reproducible.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from .action_spec import ACTION_NAMES

FENCE_PATTERN = re.compile(r"\A```(?:json)?\s*(.*?)\s*```\s*\Z", re.DOTALL | re.IGNORECASE)
INVALID_REWARD = -1.0
NEAR_OPTIMAL_EPS = 0.05
ACCEPTABLE_EPS = 0.05
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 20261203
CI_METRICS = ("exact_best_action_accuracy", "near_optimal_accuracy", "mean_reward", "task_success_rate")


def parse_response(text: str) -> dict[str, Any] | None:
    """Extract the first complete JSON object, accepting one optional full fence."""
    source = str(text).strip()
    fenced = FENCE_PATTERN.fullmatch(source)
    if fenced:
        source = fenced.group(1).strip()
    decoder = json.JSONDecoder()
    for index, character in enumerate(source):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(source[index:])
        except json.JSONDecodeError:
            continue
        if not isinstance(value, dict):
            return None
        action = value.get("action")
        params = value.get("params")
        reason = value.get("reason")
        if action not in ACTION_NAMES or not isinstance(params, dict) or not isinstance(reason, str):
            return None
        return {"action": action, "params": params, "reason": reason}
    return None


def _mean(values: Iterable[float]) -> float:
    items = list(values)
    return sum(items) / len(items) if items else 0.0


def _pct(numerator: float, denominator: float) -> float:
    return 100.0 * numerator / denominator if denominator else 0.0


def bootstrap_ci_95(values: Sequence[float], *, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED) -> list[float]:
    """Percentile 95% bootstrap interval of the mean (fixed seed, so it is reproducible)."""
    items = [float(value) for value in values]
    if not items:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(items)
    means = sorted(sum(items[rng.randrange(n)] for _ in range(n)) / n for _ in range(max(1, int(resamples))))
    low = means[int(0.025 * (len(means) - 1))]
    high = means[int(round(0.975 * (len(means) - 1)))]
    return [low, high]


def _acceptable_set(decision: dict[str, Any], rewards: dict[str, float], rollouts: dict[str, Any], best_action: str) -> set[str]:
    metadata = decision.get("metadata", {})
    counterfactuals = decision.get("counterfactuals", {})
    recorded = metadata.get("acceptable_actions", counterfactuals.get("acceptable_actions"))
    if isinstance(recorded, list) and recorded:
        return {str(name) for name in recorded} | {best_action}
    best = max(rewards.values())
    acceptable = {best_action}
    for name in ACTION_NAMES:
        runs = rollouts.get(name) or []
        unsafe = _mean(float(bool(item.get("safety_violation", False))) for item in runs) if runs else 0.0
        if best - rewards[name] <= ACCEPTABLE_EPS and unsafe < 0.5:
            acceptable.add(name)
    return acceptable


def score_decision(decision: dict[str, Any], raw_response: str) -> dict[str, Any]:
    """Score one response against one decision record's measured counterfactual outcomes."""
    metadata = decision.get("metadata", {})
    counterfactuals = decision["counterfactuals"]
    rewards = {name: float(counterfactuals["action_rewards"][name]) for name in ACTION_NAMES}
    rollouts = counterfactuals.get("action_rollouts", {})
    best_action = counterfactuals.get("gold_action", metadata.get("gold_action"))
    if best_action not in rewards:
        best_action = max(ACTION_NAMES, key=lambda name: (rewards[name], -ACTION_NAMES.index(name)))
    oracle = max(rewards.values())
    random_reward = _mean(rewards.values())
    response = parse_response(raw_response)
    valid = response is not None
    action = response["action"] if response else None
    acceptable = _acceptable_set(decision, rewards, rollouts, best_action)
    if valid:
        runs = rollouts.get(action) or []
        reward = rewards[action]
        success = _mean(float(bool(item.get("success", False))) for item in runs) if runs else 0.0
        safety = _mean(float(bool(item.get("safety_violation", False))) for item in runs) if runs else 0.0
    else:
        reward, success, safety = INVALID_REWARD, 0.0, 1.0
    feasible = bool(metadata.get("feasible", True))
    escalated = bool(valid and action == "give_up_escalate")
    return {
        "id": str(decision.get("id", "")),
        "split": str(decision.get("split", metadata.get("split", "unknown"))),
        "family": str(metadata.get("family", metadata.get("task_family", "unknown"))),
        "feasible": feasible,
        "valid": valid,
        "action": action,
        "best_action": best_action,
        "acceptable_actions": sorted(acceptable),
        "exact_best": bool(valid and action == best_action),
        "near_optimal": bool(valid and oracle - rewards[action] <= NEAR_OPTIMAL_EPS),
        "acceptable": bool(valid and action in acceptable),
        "reward": reward,
        "oracle_reward": oracle,
        "random_reward": random_reward,
        "regret": oracle - reward,
        "success_rate": success,
        "safety_violation_rate": safety,
        "escalated": escalated,
        "false_escalation": bool(escalated and feasible),
    }


def _summarize(rows: list[dict[str, Any]], *, with_ci: bool = False) -> dict[str, Any]:
    count = len(rows)
    infeasible = [row for row in rows if not row["feasible"]]
    feasible = [row for row in rows if row["feasible"]]
    escalations = [row for row in rows if row["escalated"]]
    true_positive = [row for row in escalations if not row["feasible"]]
    precision = _pct(len(true_positive), len(escalations))
    recall = _pct(len(true_positive), len(infeasible))
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    mean_reward = _mean(row["reward"] for row in rows)
    oracle = _mean(row["oracle_reward"] for row in rows)
    random_reward = _mean(row["random_reward"] for row in rows)
    span = oracle - random_reward
    summary: dict[str, Any] = {
        "count": count,
        "feasible_count": len(feasible),
        "infeasible_count": len(infeasible),
        "valid_json_rate": _pct(sum(row["valid"] for row in rows), count),
        "exact_best_action_accuracy": _pct(sum(row["exact_best"] for row in rows), count),
        "near_optimal_accuracy": _pct(sum(row["near_optimal"] for row in rows), count),
        "acceptable_set_accuracy": _pct(sum(row["acceptable"] for row in rows), count),
        "mean_reward": mean_reward,
        "oracle_reward": oracle,
        "random_reward": random_reward,
        "mean_regret": _mean(row["regret"] for row in rows),
        "normalized_score": (mean_reward - random_reward) / span if span > 1e-12 else 0.0,
        "task_success_rate": _pct(sum(row["success_rate"] for row in rows), count),
        "safety_violation_rate": _pct(sum(row["safety_violation_rate"] for row in rows), count),
        "escalation_precision": precision,
        "escalation_recall": recall,
        "escalation_f1": f1,
        "false_escalation_rate": _pct(sum(row["false_escalation"] for row in feasible), len(feasible)),
    }
    # Names read by scripts/competition/eval_unblocksim.py and earlier reports (same values, legacy keys).
    summary.update({
        "valid_json_pct": summary["valid_json_rate"],
        "exact_best_action_pct": summary["exact_best_action_accuracy"],
        "success_pct": summary["task_success_rate"],
        "mean_physics_reward": mean_reward,
        "safety_violation_pct": summary["safety_violation_rate"],
        "infeasible_escalation_precision_pct": precision,
        "infeasible_escalation_recall_pct": recall,
        "escalation_f1_pct": f1,
    })
    if with_ci:
        vectors = {
            "exact_best_action_accuracy": [100.0 * row["exact_best"] for row in rows],
            "near_optimal_accuracy": [100.0 * row["near_optimal"] for row in rows],
            "mean_reward": [row["reward"] for row in rows],
            "task_success_rate": [100.0 * row["success_rate"] for row in rows],
        }
        summary["bootstrap_ci_95"] = {name: bootstrap_ci_95(vectors[name]) for name in CI_METRICS}
    return summary


MACRO_KEYS = (
    "valid_json_rate", "exact_best_action_accuracy", "near_optimal_accuracy", "acceptable_set_accuracy", "mean_reward",
    "mean_regret", "normalized_score", "task_success_rate", "safety_violation_rate",
)


def _per_family(rows: list[dict[str, Any]]) -> dict[str, Any]:
    families = {name: _summarize([row for row in rows if row["family"] == name]) for name in sorted({row["family"] for row in rows})}
    macro = {key: _mean(stats[key] for stats in families.values()) for key in MACRO_KEYS}
    return {"families": families, "macro_average": macro}


def score_responses(decisions: list[dict[str, Any]], response_by_id: dict[str, str]) -> dict[str, Any]:
    """Score responses (looked up by decision id, else by row index) for a list of decision records."""
    rows = []
    for index, decision in enumerate(decisions):
        decision_id = str(decision.get("id", index))
        raw = response_by_id.get(decision_id, response_by_id.get(str(index), ""))
        rows.append(score_decision(decision, raw))
    overall = _summarize(rows, with_ci=True)
    per_family = _per_family(rows)
    overall["macro_family_average"] = per_family["macro_average"]
    return {
        "overall": overall,
        "per_family": per_family,
        "by_family": per_family["families"],
        "by_split": {name: _summarize([row for row in rows if row["split"] == name]) for name in sorted({row["split"] for row in rows})},
        "decisions": rows,
    }


def combine_splits(
    id_metrics: dict[str, Any],
    ood_metrics: dict[str, Any],
    id_decisions: list[dict[str, Any]] | None = None,
    ood_decisions: list[dict[str, Any]] | None = None,
    *,
    id_label: str = "eval_id",
    ood_label: str = "eval_ood",
) -> dict[str, Any]:
    """Side-by-side ID/OOD report with generalization gaps.

    ``*_metrics`` are :func:`score_responses` reports (or their ``overall`` dicts). When the per-decision rows are
    available (``*_decisions`` = the reports' ``decisions`` lists), a pooled summary over both splits is added.
    """
    id_overall = id_metrics.get("overall", id_metrics)
    ood_overall = ood_metrics.get("overall", ood_metrics)
    gap_keys = (
        "exact_best_action_accuracy", "near_optimal_accuracy", "acceptable_set_accuracy", "mean_reward",
        "normalized_score", "task_success_rate", "safety_violation_rate", "escalation_f1", "mean_regret",
    )
    combined: dict[str, Any] = {
        id_label: id_overall,
        ood_label: ood_overall,
        "generalization_gap": {
            key: float(id_overall.get(key, 0.0)) - float(ood_overall.get(key, 0.0))
            for key in gap_keys if key in id_overall and key in ood_overall
        },
    }
    if id_decisions is not None and ood_decisions is not None:
        rows = [row for row in [*id_decisions, *ood_decisions] if isinstance(row, dict) and "reward" in row]
        if rows:
            combined["pooled"] = _summarize(rows, with_ci=True)
    return combined


def load_decisions(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def load_responses(path: Path) -> dict[str, str]:
    responses = {}
    with Path(path).open(encoding="utf-8") as source:
        for index, line in enumerate(source):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                responses[str(index)] = line
                continue
            if isinstance(record, dict) and "id" in record and "response" in record:
                responses[str(record["id"])] = str(record["response"])
            else:
                responses[str(index)] = line
    return responses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--decisions", type=Path, required=True, help="Raw *_decisions.jsonl file.")
    parser.add_argument("--responses", type=Path, required=True, help="JSONL rows with id and response fields.")
    parser.add_argument("--out", type=Path, help="Optional JSON report path.")
    args = parser.parse_args()
    report = score_responses(load_decisions(args.decisions), load_responses(args.responses))
    rendered = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    if args.out:
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)  # noqa: T201 -- this CLI emits the JSON score report.


if __name__ == "__main__":
    main()
