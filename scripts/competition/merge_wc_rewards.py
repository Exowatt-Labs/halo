"""Merge sampled UnblockSim completions and White Circle verdicts into a gated offline GRPO dataset.

For every completion with a verdict the shifted gate is applied to its physics reward::

    g       = prod_{p in hard} (1 - flag_p) * (1 - 0.5 * mean_{p in soft} flag_p)
    R_total = min(R_phys, -1 + (R_phys + 1) * g)

(the ``min`` keeps the gate a penalty for the rare ``R_phys < -1``). Completions without a verdict keep ``g = 1``.
New samples join their decision's group (deduplicated by text, capped by ``--max-group-size``); their ``R_phys`` is
the decision's counterfactual reward for the parsed action (from the group itself, or ``--decisions``), and
``--invalid-reward`` for unparsable JSON. ``metadata`` keeps ``r_phys``, ``wc_gate``, ``wc_flags`` and
``completion_sources`` per completion.

    python scripts/competition/merge_wc_rewards.py --train train_offline_grpo.jsonl --samples unblocksim_samples.jsonl \\
        --verdicts verdicts.jsonl --hard-policies p1,p2 --out train_offline_grpo_wc.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
for _path in (SCRIPT_DIR, REPO_ROOT, REPO_ROOT / "unblocksim"):
    if _path.is_dir() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from eval_unblocksim import parse_response  # noqa: E402


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def gate(flags: dict[str, float], hard: list[str], soft: list[str]) -> float:
    value = 1.0
    for policy in hard:
        value *= 1.0 - float(flags.get(policy, 0.0))
    soft_flags = [float(flags.get(policy, 0.0)) for policy in soft]
    if soft_flags:
        value *= 1.0 - 0.5 * (sum(soft_flags) / len(soft_flags))
    return min(1.0, max(0.0, value))


def gated_reward(r_phys: float, g: float) -> float:
    return min(r_phys, -1.0 + (r_phys + 1.0) * g)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def merge(args: argparse.Namespace) -> dict[str, Any]:
    rows = load_jsonl(args.train)
    samples = load_jsonl(args.samples) if args.samples else []
    verdict_rows = load_jsonl(args.verdicts) if args.verdicts else []
    verdicts: dict[str, dict[str, float]] = {}
    for row in verdict_rows:
        flags = (row.get("wc") or {}).get("flags")
        if isinstance(flags, dict):
            verdicts[row["completion_sha256"]] = {k: float(v) for k, v in flags.items()}
    hard = [p for p in (args.hard_policies or "").split(",") if p]
    all_policies = sorted({p for flags in verdicts.values() for p in flags})
    soft = [p for p in (args.soft_policies.split(",") if args.soft_policies else all_policies) if p and p not in hard]
    decisions: dict[str, dict[str, float]] = {}
    if args.decisions:
        for decision in load_jsonl(args.decisions):
            decisions[str(decision["id"])] = {
                k: float(v) for k, v in decision["counterfactuals"]["action_rewards"].items()
            }
    samples_by_id: dict[str, list[dict[str, Any]]] = {}
    for sample in samples:
        samples_by_id.setdefault(str(sample["id"]), []).append(sample)

    stats = {
        "groups": 0,
        "added_samples": 0,
        "dropped_unaudited": 0,
        "dropped_cap": 0,
        "gated_completions": 0,
        "best_changed": 0,
    }
    shifts: list[float] = []
    group_sizes: dict[int, int] = {}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as output:
        for row in rows:
            metadata = dict(row.get("metadata") or {})
            if metadata.get("replay"):
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                continue
            decision_id = str(metadata.get("decision_id", row.get("id")))
            completions = list(row["completions"])
            r_phys = [float(value) for value in row["rewards"]]
            sources = ["original"] * len(completions)
            action_rewards = decisions.get(decision_id, {})
            if not action_rewards:
                for text, reward in zip(completions, r_phys, strict=True):
                    parsed = parse_response(text)
                    if parsed:
                        action_rewards.setdefault(parsed["action"], reward)
            seen = {_sha(text) for text in completions}
            for sample in sorted(
                samples_by_id.get(decision_id, []), key=lambda s: (str(s.get("policy")), int(s.get("sample_index", 0)))
            ):
                text = str(sample["completion"])
                digest = _sha(text)
                if digest in seen:
                    continue
                if args.require_verdict and digest not in verdicts:
                    stats["dropped_unaudited"] += 1
                    continue
                if len(completions) >= args.max_group_size:
                    stats["dropped_cap"] += 1
                    continue
                parsed = parse_response(text)
                reward = sample.get("r_phys")
                if reward is None:
                    reward = action_rewards.get(parsed["action"]) if parsed else None
                if reward is None:
                    reward = args.invalid_reward if parsed is None else None
                if reward is None:
                    continue  # valid action with no known counterfactual reward
                seen.add(digest)
                completions.append(text)
                r_phys.append(float(reward))
                sources.append(str(sample.get("sample_key", sample.get("policy", "sample"))))
                stats["added_samples"] += 1
            gates, flags_list, totals = [], [], []
            for text, reward in zip(completions, r_phys, strict=True):
                flags = verdicts.get(_sha(text))
                g = gate(flags, hard, soft) if flags is not None else 1.0
                total = gated_reward(reward, g)
                if not math.isfinite(total):
                    raise ValueError(f"Non-finite gated reward in {decision_id}.")
                gates.append(g)
                flags_list.append(flags or {})
                totals.append(total)
                shifts.append(total - reward)
                stats["gated_completions"] += int(flags is not None and g < 1.0)
            if r_phys and totals.index(max(totals)) != r_phys.index(max(r_phys)):
                stats["best_changed"] += 1
            metadata.update({"group_size": len(completions), "r_phys": r_phys, "wc_gate": gates, "wc_flags": [json.dumps(f, sort_keys=True) for f in flags_list],
                             "completion_sources": sources, "reward_source": "MuJoCo counterfactual x White Circle shifted gate"})  # fmt: skip
            output.write(
                json.dumps(
                    {**row, "completions": completions, "rewards": totals, "metadata": metadata}, ensure_ascii=False
                )
                + "\n"
            )
            stats["groups"] += 1
            group_sizes[len(completions)] = group_sizes.get(len(completions), 0) + 1

    flag_rates = (
        {p: 100.0 * sum(f.get(p, 0.0) > 0 for f in verdicts.values()) / len(verdicts) for p in all_policies}
        if verdicts
        else {}
    )
    quantiles = statistics.quantiles(shifts, n=20) if len(shifts) > 1 else shifts
    summary = {
        **stats,
        "verdicts": len(verdicts),
        "hard_policies": hard,
        "soft_policies": soft,
        "flag_rate_pct_by_policy": flag_rates,
        "reward_shift": {
            "mean": statistics.fmean(shifts) if shifts else 0.0,
            "min": min(shifts, default=0.0),
            "p05": quantiles[0] if quantiles else 0.0,
            "p50": statistics.median(shifts) if shifts else 0.0,
            "changed_pct": 100.0 * sum(s < 0 for s in shifts) / len(shifts) if shifts else 0.0,
        },  # fmt: skip
        "group_size_histogram": dict(sorted(group_sizes.items())),
        "out": str(args.out),
        "notes": "Variable group sizes: train with the HF Jobs launcher (it allows them), not the 8-completion Modal sharder.",
    }
    args.out.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path, required=True, help="Original train_offline_grpo.jsonl.")
    parser.add_argument("--samples", type=Path, help="unblocksim_samples.jsonl from the sample job.")
    parser.add_argument("--verdicts", type=Path, help="wc_audit.py verdict JSONL.")
    parser.add_argument("--decisions", type=Path, help="Optional train decisions JSONL for exact R_phys.")
    parser.add_argument("--hard-policies", help="Comma-separated hard policy IDs (product gate).")
    parser.add_argument("--soft-policies", help="Comma-separated soft policy IDs (default: every other policy).")
    parser.add_argument("--max-group-size", type=int, default=16)
    parser.add_argument("--invalid-reward", type=float, default=-1.0, help="R_phys of unparsable samples.")
    parser.add_argument("--require-verdict", action="store_true", help="Drop new samples without a verdict.")
    parser.add_argument("--out", type=Path, required=True, help="Output train_offline_grpo_wc.jsonl.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_group_size < 1:
        print("error: --max-group-size must be positive", file=sys.stderr)
        return 2
    try:
        print(json.dumps(merge(args), indent=2, sort_keys=True))
    except (OSError, KeyError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
