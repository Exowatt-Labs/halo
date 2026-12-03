"""Parallel generation of physics-verified recovery decisions and GRPO groups."""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from .actions import ACTION_NAMES, action_parameters
from .mjcf_builder import HELD_OUT_FAMILIES, TRAIN_FAMILIES
from .sim import build_decision, build_prompt

SEED_STRIDE = 9973
SPLIT_SEED_OFFSETS = {"train": 0, "eval_id": 100_000_000, "eval_ood": 200_000_000}
POC_SUBSET_LIMITS = {"train": 400, "eval_id": 100, "eval_ood": 100}
POC_SUBSET_NAMES = {"train": "train_poc_400.jsonl", "eval_id": "eval_id_100.jsonl", "eval_ood": "eval_ood_100.jsonl"}


def _worker(job: tuple[str, int, int, str]) -> dict[str, Any]:
    family, seed, k_seeds, split = job
    return build_decision(family, seed, k_seeds=k_seeds, split=split)


def _completion(record: dict[str, Any], action: str) -> str:
    observation = record["observation"]
    gripper = observation["gripper"]
    params = action_parameters(action)
    if action == "regrasp_offset" and gripper["grasp_lateral_offset_m"]:
        grasp_offset = float(gripper["grasp_lateral_offset_m"])
        params["offset_m"] = abs(grasp_offset)
        params["offset_y_m"] = -grasp_offset
    reason = _reason(action, observation)
    return json.dumps({
        "action": action,
        "params": params,
        "reason": reason,
    }, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _reason(action: str, observation: dict[str, Any]) -> str:
    force = float(observation["contacts"]["peak_force_n"])
    limit = float(observation["safety"]["force_limit_n"])
    slip = float(observation["gripper"]["slip_displacement_m"])
    offset = float(observation["gripper"]["grasp_lateral_offset_m"])
    goal = float(observation["goal_distance_m"])
    failure = str(observation["failure_code"])
    obstacles = int(observation["obstacle_count"])
    movable = int(observation["movable_obstacle_count"])
    moving_count = int(observation["moving_obstacle_count"])
    moving_speed = float(observation["moving_obstacle_speed_m_s"])
    if action == "wait_for_clear" and moving_count > 0 and moving_speed > 1e-3:
        return (
            f"moving_obstacle_speed_m_s={moving_speed:.3f} m/s and failure_code={failure}; "
            f"wait briefly for a fresh clearance check, with contacts.peak_force_n={force:.1f} N."
        )
    if action == "wait_for_clear":
        return (
            f"failure_code={failure} with contacts.peak_force_n={force:.1f} N and "
            f"gripper.slip_displacement_m={slip:.3f} m; hold briefly, then recheck the measured state."
        )
    if action == "retry":
        return (
            f"failure_code={failure}, contacts.peak_force_n={force:.1f} N, and "
            f"gripper.slip_displacement_m={slip:.3f} m; repeat the bounded approach to test whether contact has settled."
        )
    if action == "regrasp_offset":
        if abs(offset) > 1e-6:
            return (
                f"failure_code={failure}, gripper.grasp_lateral_offset_m={offset:+.3f} m, and "
                f"gripper.slip_displacement_m={slip:.3f} m; release, shift by the opposite signed offset, "
                f"and reacquire with contacts.peak_force_n={force:.1f} N."
            )
        return (
            f"failure_code={failure}, gripper.grasp_lateral_offset_m={offset:+.3f} m, and "
            f"gripper.slip_displacement_m={slip:.3f} m; release, use the bounded 0.018 m recentering, "
            f"and reacquire with contacts.peak_force_n={force:.1f} N."
        )
    if action == "re_approach_high":
        return (
            f"goal_distance_m={goal:.3f} m and failure_code={failure}; "
            f"change the approach height using the observed route, with obstacle_count={obstacles}."
        )
    if action == "push_clear_obstacle":
        return (
            f"movable_obstacle_count={movable} and contacts.peak_force_n={force:.1f} N; "
            f"use a bounded sweep before reacquiring, with failure_code={failure}."
        )
    if action == "reduce_speed_compliant":
        return (
            f"failure_code={failure}, contacts.peak_force_n={force:.1f} N against safety.force_limit_n={limit:.1f} N and "
            f"gripper.slip_displacement_m={slip:.3f} m; slower, softer motion limits impact."
        )
    if action == "re_plan_alternate":
        return (
            f"goal_distance_m={goal:.3f} m and obstacle_count={obstacles}; "
            f"test a side route rather than repeating the same line after failure_code={failure}."
        )
    if action == "give_up_escalate":
        return (
            f"failure_code={failure}, contacts.peak_force_n={force:.1f} N against safety.force_limit_n={limit:.1f} N, "
            f"and gripper.slip_displacement_m={slip:.3f} m; retract and ask for help instead of repeating a stalled maneuver."
        )
    raise ValueError(f"Unknown action {action!r}.")


def _goal_distance(observation: dict[str, Any]) -> float:
    target = observation["target"]["position_m"]
    goal = observation["target"]["goal_position_m"]
    return sum((float(target[i]) - float(goal[i])) ** 2 for i in range(2)) ** 0.5


def offline_group(record: dict[str, Any]) -> dict[str, Any]:
    """Format one state and all eight physics-scored actions as an Offline GRPO group."""
    action_rewards = record["counterfactuals"]["action_rewards"]
    return {
        "prompt": build_prompt(record),
        "completions": [_completion(record, action) for action in ACTION_NAMES],
        "rewards": [float(action_rewards[action]) for action in ACTION_NAMES],
        "metadata": {
            "decision_id": record["id"],
            "split": record["split"],
            "task_family": record["scenario"]["family"],
            "seed": record["metadata"]["seed"],
            "group_size": len(ACTION_NAMES),
            "reward_source": "paired MuJoCo counterfactual rollouts",
        },
    }


def generate_dataset(
    *,
    n_train: int,
    n_eval_id: int,
    n_eval_ood: int,
    k_seeds: int,
    workers: int,
    out_dir: Path,
    seed: int = 73021,
) -> dict[str, Any]:
    """Generate split-specific JSONL files and return measured run statistics."""
    if min(n_train, n_eval_id, n_eval_ood) < 0 or k_seeds < 1 or workers < 1:
        raise ValueError("Group counts must be nonnegative; k_seeds and workers must be positive.")
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {"train": n_train, "eval_id": n_eval_id, "eval_ood": n_eval_ood}
    family_sets = {"train": TRAIN_FAMILIES, "eval_id": TRAIN_FAMILIES, "eval_ood": HELD_OUT_FAMILIES}
    offsets = SPLIT_SEED_OFFSETS
    subset_limits = POC_SUBSET_LIMITS
    subset_names = POC_SUBSET_NAMES
    summary: dict[str, Any] = {
        "seed": seed,
        "seed_stride": 9973,
        "split_seed_offsets": offsets,
        "k_seeds": k_seeds,
        "workers": workers,
        "poc_subset_counts": {},
        "splits": {},
    }
    start_time = time.perf_counter()
    for split in ("train", "eval_id", "eval_ood"):
        count = counts[split]
        if count == 0:
            _write_empty_split(out_dir, split)
            summary["poc_subset_counts"][split] = 0
            summary["splits"][split] = {"groups": 0, "family_counts": {}, "mode_counts": {}, "action_counts": {}, "reward_spread_nonzero": 0}
            continue
        families = family_sets[split]
        jobs = [
            (
                families[index % len(families)],
                seed + offsets[split] + index * SEED_STRIDE + index // len(families),
                k_seeds,
                split,
            )
            for index in range(count)
        ]
        raw_path = out_dir / f"{split}_decisions.jsonl"
        grpo_path = out_dir / ("train_offline_grpo.jsonl" if split == "train" else f"{split}.jsonl")
        subset_path = out_dir / subset_names[split]
        family_counts: dict[str, int] = {}
        mode_counts: dict[str, int] = {}
        family_action_counts: dict[str, dict[str, int]] = {}
        failure_code_counts: dict[str, int] = {}
        action_counts = {action: 0 for action in ACTION_NAMES}
        feasible_groups = 0
        prompt_chars: list[int] = []
        nonzero_spread = 0
        spread_sum = 0.0
        elapsed_start = time.perf_counter()
        with (
            raw_path.open("w", encoding="utf-8") as raw_file,
            grpo_path.open("w", encoding="utf-8") as grpo_file,
            subset_path.open("w", encoding="utf-8") as subset_file,
            ProcessPoolExecutor(max_workers=workers) as executor,
        ):
            for record_index, record in enumerate(executor.map(_worker, jobs, chunksize=max(1, count // (workers * 8)))):
                group = offline_group(record)
                raw_line = json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
                group_line = json.dumps(group, separators=(",", ":"), allow_nan=False) + "\n"
                raw_file.write(raw_line)
                grpo_file.write(group_line)
                if record_index < subset_limits[split]:
                    subset_file.write(group_line)
                family = str(record["metadata"]["family"])
                mode = str(record["scenario"]["mode"])
                family_counts[family] = family_counts.get(family, 0) + 1
                mode_counts[mode] = mode_counts.get(mode, 0) + 1
                family_action_counts.setdefault(family, {action: 0 for action in ACTION_NAMES})[record["metadata"]["gold_action"]] += 1
                failure_code = str(record["observation"]["failure_code"])
                failure_code_counts[failure_code] = failure_code_counts.get(failure_code, 0) + 1
                feasible_groups += int(bool(record["metadata"]["feasible"]))
                prompt_chars.append(len(group["prompt"]))
                action_counts[record["metadata"]["gold_action"]] += 1
                spread = float(record["metadata"]["reward_spread"])
                spread_sum += spread
                nonzero_spread += int(spread > 1e-8)
        split_elapsed = time.perf_counter() - elapsed_start
        summary["splits"][split] = {
            "groups": count,
            "completions": count * len(ACTION_NAMES),
            "family_counts": family_counts,
            "mode_counts": mode_counts,
            "family_action_counts": family_action_counts,
            "action_counts": action_counts,
            "action_percentages": {action: 100.0 * action_counts[action] / count for action in ACTION_NAMES},
            "seed_min": seed + offsets[split],
            "seed_max": seed + offsets[split] + (count - 1) * SEED_STRIDE + (count - 1) // len(families),
            "feasible_groups": feasible_groups,
            "infeasible_groups": count - feasible_groups,
            "failure_code_counts": failure_code_counts,
            "prompt_characters": {
                "min": min(prompt_chars),
                "mean": sum(prompt_chars) / len(prompt_chars),
                "max": max(prompt_chars),
            },
            "reward_spread_nonzero": nonzero_spread,
            "reward_spread_mean": spread_sum / count,
            "seconds": split_elapsed,
            "groups_per_second": count / max(split_elapsed, 1e-9),
            "rollouts_per_second": count * k_seeds * len(ACTION_NAMES) / max(split_elapsed, 1e-9),
            "raw_path": raw_path.name,
            "offline_grpo_path": grpo_path.name,
            "poc_subset_path": subset_path.name,
        }
        summary["poc_subset_counts"][split] = min(count, subset_limits[split])
    summary["seconds_total"] = time.perf_counter() - start_time
    summary["wall_time_seconds"] = summary["seconds_total"]
    summary["groups_total"] = sum(counts.values())
    summary["rollouts_total"] = sum(counts.values()) * k_seeds * len(ACTION_NAMES)
    summary["rollouts_per_second_total"] = summary["rollouts_total"] / max(summary["seconds_total"], 1e-9)
    summary["all_action_counts"] = {
        action: sum(summary["splits"][split]["action_counts"].get(action, 0) for split in summary["splits"])
        for action in ACTION_NAMES
    }
    stats_path = out_dir / "dataset_stats.json"
    stats_path.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def _write_empty_split(out_dir: Path, split: str) -> None:
    (out_dir / f"{split}_decisions.jsonl").write_text("", encoding="utf-8")
    grpo_name = "train_offline_grpo.jsonl" if split == "train" else f"{split}.jsonl"
    (out_dir / grpo_name).write_text("", encoding="utf-8")
    subset_name = POC_SUBSET_NAMES[split]
    (out_dir / subset_name).write_text("", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-train", type=int, required=True)
    parser.add_argument("--n-eval-id", type=int, required=True)
    parser.add_argument("--n-eval-ood", type=int, required=True)
    parser.add_argument("--k-seeds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=73021)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    stats = generate_dataset(
        n_train=args.n_train,
        n_eval_id=args.n_eval_id,
        n_eval_ood=args.n_eval_ood,
        k_seeds=args.k_seeds,
        workers=args.workers,
        out_dir=args.out_dir,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
