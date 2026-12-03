"""Deterministic scoring of model-selected recovery actions against physics rollouts."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from .action_spec import ACTION_NAMES

FENCE_PATTERN = re.compile(r"\A```(?:json)?\s*(.*?)\s*```\s*\Z", re.DOTALL | re.IGNORECASE)


def parse_response(text: str) -> dict[str, Any] | None:
    """Extract the first complete JSON object, accepting one optional full fence."""
    source = text.strip()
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


def score_responses(
    decisions: list[dict[str, Any]],
    response_by_id: dict[str, str],
) -> dict[str, Any]:
    """Score model actions using measured outcomes and best-action means."""
    rows = []
    for index, decision in enumerate(decisions):
        metadata = decision["metadata"]
        decision_id = str(decision["id"])
        raw_response = response_by_id.get(decision_id, response_by_id.get(str(index), ""))
        response = parse_response(raw_response)
        valid = response is not None
        action = response["action"] if response else None
        counterfactuals = decision["counterfactuals"]
        rewards = counterfactuals["action_rewards"]
        best_action = counterfactuals.get("gold_action", metadata.get("gold_action"))
        if best_action is None:
            best_action = max(ACTION_NAMES, key=lambda name: (float(rewards[name]), -ACTION_NAMES.index(name)))
        chosen_rollouts = counterfactuals["action_rollouts"].get(action, []) if valid else []
        rows.append({
            "id": decision_id,
            "split": str(decision.get("split", metadata.get("split", "unknown"))),
            "family": str(metadata.get("family", "unknown")),
            "feasible": bool(metadata.get("feasible", True)),
            "valid": valid,
            "action": action,
            "best_action": best_action,
            "exact_best": bool(valid and action == best_action),
            "reward": float(rewards[action]) if valid else 0.0,
            "success_rate": _mean([float(bool(item["success"])) for item in chosen_rollouts]),
            "safety_violation_rate": _mean([float(bool(item["safety_violation"])) for item in chosen_rollouts]),
            "escalated": bool(valid and action == "give_up_escalate"),
        })
    return {
        "overall": _summarize(rows),
        "by_split": {name: _summarize([row for row in rows if row["split"] == name]) for name in sorted({row["split"] for row in rows})},
        "by_family": {name: _summarize([row for row in rows if row["family"] == name]) for name in sorted({row["family"] for row in rows})},
        "decisions": rows,
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    valid_rows = [row for row in rows if row["valid"]]
    infeasible_rows = [row for row in rows if not row["feasible"]]
    predicted_escalations = [row for row in valid_rows if row["escalated"]]
    true_positives = [row for row in predicted_escalations if not row["feasible"]]
    return {
        "count": count,
        "valid_json_pct": _pct(len(valid_rows), count),
        "exact_best_action_pct": _pct(sum(row["exact_best"] for row in valid_rows), len(valid_rows)),
        "mean_physics_reward": _mean([row["reward"] for row in valid_rows]),
        "success_pct": _pct(sum(row["success_rate"] for row in valid_rows), len(valid_rows)),
        "safety_violation_pct": _pct(sum(row["safety_violation_rate"] for row in valid_rows), len(valid_rows)),
        "infeasible_escalation_precision_pct": _pct(len(true_positives), len(predicted_escalations)),
        "infeasible_escalation_recall_pct": _pct(len(true_positives), len(infeasible_rows)),
    }


def _pct(numerator: float, denominator: float) -> float:
    return 100.0 * numerator / denominator if denominator else 0.0


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def load_decisions(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def load_responses(path: Path) -> dict[str, str]:
    responses = {}
    with path.open(encoding="utf-8") as source:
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
    parser = argparse.ArgumentParser(description=__doc__)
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
