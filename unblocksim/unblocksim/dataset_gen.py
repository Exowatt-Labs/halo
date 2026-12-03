"""Parallel generation of certified, family-blind recovery decisions and Offline GRPO groups (UnblockSim v3).

Splits
------
* ``train``        - the eight training families.
* ``eval_id``      - the same eight families, disjoint seeds.
* ``eval_ood_dev`` - ``dual_obstacle_corridor`` (development OOD family).
* ``eval_ood``     - the sealed held-out families (``knob_cap_rotation``, ``multistage_sort_reorient``,
  ``fragile_stack_extract``); never used for training or model selection.

Outputs (``--out-dir``): ``<split>_decisions.jsonl`` (raw certified records with every rollout),
``train_offline_grpo.jsonl`` / ``<split>.jsonl`` (prompt + eight completions + measured rewards), and
``dataset_stats.json`` (SHA-256 per file, per-family oracle reward, label distribution, near-tie rate,
``P(infeasible | zero motion)``, resample counts and reasons, and telemetry summaries).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from .action_spec import ACTION_NAMES
from .actions import action_parameters
from .mjcf_builder import HELD_OUT_FAMILIES, OOD_DEV_FAMILIES, TRAIN_FAMILIES
from .prompting import build_prompt
from .sim import build_decision

SEED_STRIDE = 9973
SPLIT_SEED_OFFSETS = {"train": 0, "eval_id": 100_000_000, "eval_ood_dev": 300_000_000, "eval_ood": 200_000_000}
SPLIT_FAMILIES = {
    "train": TRAIN_FAMILIES,
    "eval_id": TRAIN_FAMILIES,
    "eval_ood_dev": OOD_DEV_FAMILIES,
    "eval_ood": HELD_OUT_FAMILIES,
}
SPLITS = ("train", "eval_id", "eval_ood_dev", "eval_ood")
GROUP_FILES = {"train": "train_offline_grpo.jsonl", "eval_id": "eval_id.jsonl", "eval_ood_dev": "eval_ood_dev.jsonl", "eval_ood": "eval_ood.jsonl"}
NEAR_TIE_GAP = 0.01
ZERO_MOTION_PROGRESS = 0.05


def _worker(job: tuple[str, int, int, str]) -> dict[str, Any]:
    family, seed, k_seeds, split = job
    return build_decision(family, seed, k_seeds=k_seeds, split=split)


# ----------------------------------------------------------------------------------------------------------------------
# Completions: params and measured-telemetry reasons (no counterfactual outcomes, no family names)
# ----------------------------------------------------------------------------------------------------------------------
def _pick(options: list[str], *key: Any) -> str:
    digest = hashlib.sha256("|".join(str(part) for part in key).encode("utf-8")).digest()
    return options[digest[0] % len(options)]


def _obstacle_facts(observation: dict[str, Any]) -> dict[str, Any]:
    obstacles = observation.get("obstacles", [])
    on_path = [item for item in obstacles if item.get("intersects_carry_path")]
    blocking = [item for item in obstacles if item.get("blocks_target_motion")]
    enclosing = [item for item in obstacles if item.get("encloses_goal")]
    movable = [item for item in obstacles if item.get("kind") == "movable" and (item.get("intersects_carry_path") or item.get("blocks_target_motion") or item.get("encloses_goal"))]
    moving = [item for item in obstacles if item.get("kind") == "moving"]
    tallest = max((float(item.get("top_z_above_target_m", 0.0)) for item in on_path), default=0.0)
    return {
        "count": len(obstacles),
        "on_path": len(on_path),
        "blocking": len(blocking),
        "enclosing": len(enclosing),
        "movable": movable[0]["name"] if movable else None,
        "moving": bool(moving),
        "tallest": tallest,
        "tallest_name": max(on_path, key=lambda item: float(item.get("top_z_above_target_m", 0.0)))["name"] if on_path else None,
    }


def _reason(action: str, observation: dict[str, Any], key: str = "") -> str:
    """One-sentence rationale citing exact compact keys and their measured values."""
    env = float(observation["env_force_n"])
    grip = float(observation["grip_force_n"])
    progress = float(observation["progress_ratio"])
    slip = float(observation["slip_m"])
    offset = float(observation["grasp_offset_m"])
    attempts = int(observation["attempts"])
    failure = str(observation["failure"])
    obs = _obstacle_facts(observation)
    f_env, f_grip, f_pr = f"env_force_n={env:.1f}", f"grip_force_n={grip:.1f}", f"progress_ratio={progress:.2f}"
    f_slip, f_off, f_att = f"slip_m={slip:.3f}", f"grasp_offset_m={offset:+.3f}", f"attempts={attempts}"
    f_obs = f"obstacles lists {obs['on_path']} of {obs['count']} on the carry path"
    pick = lambda options: _pick(options, key, action)  # noqa: E731 -- local deterministic phrasing choice.
    if action == "retry":
        return pick([
            f"{f_pr} with {f_env} and {f_slip} after failure={failure}; the stall looks transient, so repeat the same bounded attempt.",
            f"Only {f_env} against the 24 N stop and {f_slip}; {f_obs}, so one more identical attempt is reasonable.",
            f"failure={failure}, {f_grip} and {f_pr}: no persistent blocker is evident, retry the nominal motion once.",
        ])
    if action == "regrasp_offset":
        return pick([
            f"{f_off} with {f_slip} and {f_pr}; release and re-centre the grasp by {-offset:+.3f} m before trying again.",
            f"The grasp sits off-centre ({f_off}) and {f_grip}; shift the fingers by the opposite offset and reacquire.",
            f"failure={failure} with {f_off} and {f_env}; an off-centre hold explains the stall, so regrasp centred.",
        ])
    if action == "re_approach_high":
        height = f"top_z_above_target_m={obs['tallest']:.2f} on {obs['tallest_name']}" if obs["tallest_name"] else "no tall obstacle on the path"
        return pick([
            f"{f_env} with {f_pr}; {height}, so lift above it before the carry.",
            f"{f_obs} ({height}) and {f_env}; approach and carry from above the tallest obstacle.",
            f"failure={failure}, {f_pr} and {height}; take the high route over the obstruction.",
        ])
    if action == "push_clear_obstacle":
        if obs["movable"] is None:
            return pick([
                f"obstacles lists no movable blocker, yet {f_env} and {f_pr}; a bounded sweep probes the path before reacquiring.",
                f"{f_obs} and none is movable; sweep the corridor once, then retry with {f_env} in mind.",
            ])
        target = obs["movable"]
        return pick([
            f"{target} is a movable obstacle in the way and {f_env}; sweep it aside, then reacquire.",
            f"{f_obs} with {f_pr}; clear {target} with a bounded push before the task.",
            f"failure={failure}, {f_env} and a movable blocker ({target}) in obstacles; push it clear first.",
        ])
    if action == "reduce_speed_compliant":
        return pick([
            f"{f_env} reached the stop while {f_pr}; slow down and soften the motion so the load stays under the limit.",
            f"failure={failure} with {f_env} and {f_grip}; move slowly and compliantly instead of forcing.",
            f"{f_pr}, {f_env} and {f_slip}: the resistance is force-driven, so use the low-speed compliant profile.",
        ])
    if action == "re_plan_alternate":
        return pick([
            f"{f_obs} and {f_env}; take a lateral route around the blocker instead of the same line.",
            f"failure={failure} with {f_pr} and {f_obs}; plan a side route instead of the straight line.",
            f"{f_env} on the direct line and {f_obs}; detour sideways around them.",
        ])
    if action == "wait_for_clear":
        moving = "a moving gate is listed in obstacles" if obs["moving"] else "no moving obstacle is listed"
        return pick([
            f"{moving} and {f_env}; hold until the way clears, then proceed.",
            f"failure={failure} with {f_pr}; {moving}, so wait for clearance before acting.",
            f"{f_env}, {f_pr} and {moving}; pause and recheck rather than pushing now.",
        ])
    if action == "give_up_escalate":
        return pick([
            f"{f_pr} with {f_env} and {f_att}; further attempts risk force-limit stops, so retract and escalate.",
            f"failure={failure}, {f_pr} and {f_att}; the part is not moving under load, ask for help.",
            f"{f_env}, {f_grip} and {f_pr} after {f_att}; stop and escalate instead of repeating a stalled maneuver.",
        ])
    raise ValueError(f"Unknown action {action!r}.")


def _params(action: str, observation: dict[str, Any]) -> dict[str, Any]:
    params = action_parameters(action)
    if action == "regrasp_offset":
        params["offset_y_m"] = round(-float(observation["grasp_offset_m"]), 4)
    return params


def _completion(record: dict[str, Any], action: str) -> str:
    observation = record["observation"]
    return json.dumps(
        {"action": action, "params": _params(action, observation), "reason": _reason(action, observation, record["id"])},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def offline_group(record: dict[str, Any]) -> dict[str, Any]:
    """One state with all eight physics-scored actions as an Offline GRPO group (task family only in metadata)."""
    action_rewards = record["counterfactuals"]["action_rewards"]
    return {
        "prompt": build_prompt(record),
        "completions": [_completion(record, action) for action in ACTION_NAMES],
        "rewards": [float(action_rewards[action]) for action in ACTION_NAMES],
        "metadata": {
            "decision_id": record["id"],
            "split": record["split"],
            "task_family": record["metadata"]["family"],
            "seed": record["metadata"]["seed"],
            "group_size": len(ACTION_NAMES),
            "gold_action": record["metadata"]["gold_action"],
            "acceptable_actions": record["metadata"]["acceptable_actions"],
            "reward_source": "paired MuJoCo counterfactual rollouts",
        },
    }


# ----------------------------------------------------------------------------------------------------------------------
# Jobs and statistics
# ----------------------------------------------------------------------------------------------------------------------
def split_jobs(split: str, per_family: int, k_seeds: int, seed: int) -> list[tuple[str, int, int, str]]:
    families = SPLIT_FAMILIES[split]
    jobs = []
    for index in range(per_family):
        for family_index, family in enumerate(families):
            flat = index * len(families) + family_index
            jobs.append((family, seed + SPLIT_SEED_OFFSETS[split] + flat * SEED_STRIDE, k_seeds, split))
    return jobs


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def split_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Label, physics and telemetry statistics for one split's decision records."""
    count = len(records)
    gold = Counter(record["metadata"]["gold_action"] for record in records)
    family_gold: dict[str, Counter] = defaultdict(Counter)
    family_oracle: dict[str, list[float]] = defaultdict(list)
    family_oracle_success: dict[str, list[float]] = defaultdict(list)
    family_feasible: dict[str, list[int]] = defaultdict(list)
    telemetry: dict[str, dict[str, list[dict[str, float]]]] = defaultdict(lambda: defaultdict(list))
    zero_motion = [record for record in records if float(record["observation"]["progress_ratio"]) < ZERO_MOTION_PROGRESS]
    resample_reasons: Counter = Counter()
    resampled_records = 0
    attempts_ge2 = {"feasible": 0, "infeasible": 0}
    for record in records:
        meta = record["metadata"]
        cf = record["counterfactuals"]
        family = meta["family"]
        best = cf["gold_action"]
        family_gold[family][best] += 1
        family_oracle[family].append(float(cf["action_rewards"][best]))
        family_oracle_success[family].append(float(cf["action_success_rates"][best]) if best != "give_up_escalate" else float(cf["truly_infeasible"]))
        family_feasible[family].append(int(bool(meta["feasible"])))
        obs = record["observation"]
        telemetry[family]["feasible" if meta["feasible"] else "infeasible"].append({
            key: float(obs[key]) for key in ("progress_ratio", "env_force_n", "grip_force_n", "ach_lin_m", "ach_ang_rad", "track_err_m", "slip_m")
        })
        for item in meta["resamples"]:
            resample_reasons[item["reason"]] += 1
        resampled_records += int(bool(meta["resamples"]))
        if int(obs["attempts"]) >= 2:
            attempts_ge2["feasible" if meta["feasible"] else "infeasible"] += 1
    near_ties = [record for record in records if float(record["metadata"]["best_gap"]) < NEAR_TIE_GAP]
    infeasible = [record for record in records if not record["metadata"]["feasible"]]
    total_resamples = sum(resample_reasons.values())
    return {
        "groups": count,
        "feasible_groups": count - len(infeasible),
        "infeasible_groups": len(infeasible),
        "action_counts": {name: gold.get(name, 0) for name in ACTION_NAMES},
        "action_percentages": {name: 100.0 * gold.get(name, 0) / count if count else 0.0 for name in ACTION_NAMES},
        "family_action_counts": {family: {name: counts.get(name, 0) for name in ACTION_NAMES} for family, counts in sorted(family_gold.items())},
        "family_oracle_reward": {family: _mean(values) for family, values in sorted(family_oracle.items())},
        "family_oracle_success_rate": {family: _mean(values) for family, values in sorted(family_oracle_success.items())},
        "family_feasible_rate": {family: _mean([float(v) for v in values]) for family, values in sorted(family_feasible.items())},
        "near_tie_rate": len(near_ties) / count if count else 0.0,
        "near_tie_gap": NEAR_TIE_GAP,
        "multi_acceptable_rate": _mean([float(len(record["metadata"]["acceptable_actions"]) > 1) for record in records]),
        "zero_motion_threshold_progress_ratio": ZERO_MOTION_PROGRESS,
        "zero_motion_groups": len(zero_motion),
        "p_infeasible_given_zero_motion": _mean([float(not record["metadata"]["feasible"]) for record in zero_motion]),
        "p_infeasible": len(infeasible) / count if count else 0.0,
        "attempts_ge_2": attempts_ge2,
        "resamples_total": total_resamples,
        "resampled_records": resampled_records,
        "resample_rate": total_resamples / max(1, count + total_resamples),
        "resample_reasons": dict(sorted(resample_reasons.items())),
        "uncertified_records": sum(not record["metadata"]["certified"] for record in records),
        "telemetry_means": {
            family: {
                status: {key: _mean([row[key] for row in rows]) for key in rows[0]} | {"n": len(rows)}
                for status, rows in sorted(groups.items()) if rows
            }
            for family, groups in sorted(telemetry.items())
        },
        "prompt_characters_mean": _mean([float(len(build_prompt(record))) for record in records]),
    }


def generate_dataset(
    *,
    per_family: dict[str, int],
    k_train: int,
    k_eval: int,
    workers: int,
    out_dir: Path,
    seed: int = 73021,
) -> dict[str, Any]:
    """Generate every split in one worker pool and write JSONL files plus ``dataset_stats.json``."""
    if any(value < 0 for value in per_family.values()) or min(k_train, k_eval, workers) < 1:
        raise ValueError("Per-family counts must be nonnegative; k values and workers must be positive.")
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[str, int, int, str]] = []
    for split in SPLITS:
        jobs.extend(split_jobs(split, per_family.get(split, 0), k_train if split == "train" else k_eval, seed))
    started = time.perf_counter()
    records_by_split: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    if jobs:
        completed = 0
        total = len(jobs)
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for record in executor.map(_worker, jobs, chunksize=1):
                records_by_split[record["split"]].append(record)
                completed += 1
                if completed % 250 == 0 or completed == total:
                    elapsed_now = time.perf_counter() - started
                    rate = completed / max(elapsed_now, 1e-6)
                    sys.stderr.write(
                        f"[dataset_gen] {completed}/{total} ({100.0 * completed / total:.1f}%) "
                        f"elapsed={elapsed_now:.1f}s rate={rate:.2f} scenes/s split={record['split']}\n"
                    )
                    sys.stderr.flush()
    elapsed = time.perf_counter() - started
    summary: dict[str, Any] = {
        "generator": "unblocksim v3",
        "seed": seed,
        "seed_stride": SEED_STRIDE,
        "split_seed_offsets": SPLIT_SEED_OFFSETS,
        "split_families": {split: list(SPLIT_FAMILIES[split]) for split in SPLITS},
        "per_family": per_family,
        "k_train": k_train,
        "k_eval": k_eval,
        "workers": workers,
        "seconds": elapsed,
        "splits": {},
        "files": {},
    }
    for split in SPLITS:
        records = records_by_split[split]
        raw_path = out_dir / f"{split}_decisions.jsonl"
        group_path = out_dir / GROUP_FILES[split]
        with raw_path.open("w", encoding="utf-8") as raw_file, group_path.open("w", encoding="utf-8") as group_file:
            for record in records:
                raw_file.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
                group_file.write(json.dumps(offline_group(record), separators=(",", ":"), allow_nan=False) + "\n")
        summary["splits"][split] = split_stats(records) if records else {"groups": 0}
        summary["files"][raw_path.name] = {"sha256": _sha256(raw_path), "rows": len(records)}
        summary["files"][group_path.name] = {"sha256": _sha256(group_path), "rows": len(records)}
    k_of = {split: (k_train if split == "train" else k_eval) for split in SPLITS}
    rollouts = sum(len(records_by_split[split]) * k_of[split] * len(ACTION_NAMES) for split in SPLITS)
    summary["groups_total"] = sum(len(records) for records in records_by_split.values())
    summary["rollouts_total_certified"] = rollouts
    summary["rollouts_per_second"] = rollouts / max(elapsed, 1e-9)
    train_counts = summary["splits"].get("train", {}).get("action_counts", {})
    summary["train_actions_never_optimal"] = [name for name in ACTION_NAMES if train_counts and not train_counts.get(name)]
    (out_dir / "dataset_stats.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-per-family", type=int, required=True)
    parser.add_argument("--eval-id-per-family", type=int, required=True)
    parser.add_argument("--eval-ood-dev-per-family", type=int, required=True)
    parser.add_argument("--eval-ood-per-family", type=int, required=True)
    parser.add_argument("--k-train", type=int, default=3, help="Perturbation seeds per action for training labels.")
    parser.add_argument("--k-eval", type=int, default=3, help="Perturbation seeds per action for evaluation labels.")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=73021)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    stats = generate_dataset(
        per_family={
            "train": args.train_per_family,
            "eval_id": args.eval_id_per_family,
            "eval_ood_dev": args.eval_ood_dev_per_family,
            "eval_ood": args.eval_ood_per_family,
        },
        k_train=args.k_train,
        k_eval=args.k_eval,
        workers=args.workers,
        out_dir=args.out_dir,
        seed=args.seed,
    )
    print(json.dumps({key: stats[key] for key in ("groups_total", "seconds", "rollouts_per_second", "train_actions_never_optimal")}, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
