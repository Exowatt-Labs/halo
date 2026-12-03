"""Physics, label, leakage and scoring regressions for UnblockSim v3 (run where MuJoCo is installed)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "cgl")

import mujoco
import numpy as np
import pytest

from .action_spec import ACTION_NAMES
from .actions import execute_action, target_joint_kind
from .mjcf_builder import (
    FAMILY_MODES,
    HELD_OUT_FAMILIES,
    OOD_DEV_FAMILIES,
    TASK_FAMILIES,
    TRAIN_FAMILIES,
    build_mjcf,
    make_scenario,
)
from .prompting import GLOSSARY, PROMPT_SUFFIX, STATE_KEYS, SYSTEM_PROMPT, build_prompt
from .sim import INTEGRATION_STATE, build_decision, build_episode, physics_reward, restore_episode_state

REPO_ROOT = next(
    (parent for parent in Path(__file__).resolve().parents if (parent / "scripts" / "competition" / "check_overlap.py").is_file()),
    Path(__file__).resolve().parents[2],
)


def _state(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    result = np.empty(mujoco.mj_stateSize(model, INTEGRATION_STATE), dtype=np.float64)
    mujoco.mj_getState(model, data, result, INTEGRATION_STATE)
    return result


# ----------------------------------------------------------------------------------------------------------------------
# Families and snapshots
# ----------------------------------------------------------------------------------------------------------------------
def test_family_splits_are_sealed() -> None:
    assert len(TRAIN_FAMILIES) == 8
    assert OOD_DEV_FAMILIES == ("dual_obstacle_corridor",)
    assert HELD_OUT_FAMILIES == ("knob_cap_rotation", "multistage_sort_reorient", "fragile_stack_extract")
    assert not set(TRAIN_FAMILIES) & set(OOD_DEV_FAMILIES + HELD_OUT_FAMILIES)
    assert set(TASK_FAMILIES) == set(TRAIN_FAMILIES + OOD_DEV_FAMILIES + HELD_OUT_FAMILIES)


def test_integration_snapshot_replays_bitwise() -> None:
    episode = build_episode("bin_pick_jam", 331)
    states = []
    for _repeat in range(2):
        restore_episode_state(episode)
        for _step in range(80):
            mujoco.mj_step(episode.model, episode.data)
        states.append(_state(episode.model, episode.data))
    assert np.array_equal(states[0], states[1])


def test_snapshot_binds_integration_state_to_procedural_mjcf() -> None:
    record = build_decision("peg_insertion_misaligned", 884, k_seeds=1, split="snapshot")
    snapshot = record["snapshot"]
    scenario = make_scenario(record["scenario"]["family"], record["scenario"]["seed"])
    assert snapshot["state_spec"] == "mjSTATE_INTEGRATION"
    assert hashlib.sha256(build_mjcf(scenario).encode("utf-8")).hexdigest() == snapshot["model_xml_sha256"]


@pytest.mark.parametrize("family", TASK_FAMILIES)
def test_every_family_builds_finite_state_and_generic_joint_telemetry(family: str) -> None:
    episode = build_episode(family, 1400 + TASK_FAMILIES.index(family))
    for _ in range(30):
        mujoco.mj_step(episode.model, episode.data)
    assert np.isfinite(_state(episode.model, episode.data)).all()
    observation = episode.observation
    kind = target_joint_kind(episode.model)
    assert observation["target"]["joint"] == kind == episode.scenario.joint
    if kind == "hinge":
        assert observation["cmd_ang_rad"] > 0.0
    else:
        assert observation["cmd_lin_m"] > 0.0 and observation["cmd_ang_rad"] == 0.0
    assert 0.0 <= observation["progress_ratio"] <= 2.0
    assert observation["attempts"] == 1 + len(observation["history"])


# ----------------------------------------------------------------------------------------------------------------------
# Family-blind prompts
# ----------------------------------------------------------------------------------------------------------------------
LEAK_WORDS = {"seal", "sealed", "weld", "welded", "feasible", "infeasible", "gold", "tether", "drawer", "lid", "knob", "peg", "shelf"}


@pytest.mark.parametrize("family", TASK_FAMILIES)
def test_prompt_is_family_blind_and_anonymized(family: str) -> None:
    episode = build_episode(family, 2200 + TASK_FAMILIES.index(family))
    prompt = build_prompt(episode.observation)
    state = json.loads(prompt.split("State:\n", 1)[1].split("\n", 1)[0])
    assert tuple(state) == STATE_KEYS
    lowered = prompt.lower()
    for name in TASK_FAMILIES:
        assert name not in lowered
    modes = {mode for modes in FAMILY_MODES.values() for mode in modes} - {"gate"}
    state_text = json.dumps(state).lower()
    for mode in modes:
        assert f'"{mode}"' not in state_text
    assert not LEAK_WORDS & set(re.findall(r"[a-z_]+", state_text))
    for item in state["obstacles"]:
        assert re.fullmatch(r"obj_\d+|gate", item["name"]), item["name"]
        assert item["kind"] in {"fixed", "movable", "moving"}
        assert set(item) >= {"intersects_carry_path", "blocks_target_motion", "encloses_goal", "top_z_above_target_m"}
    for contact in state["contacts"]:
        for token in contact["pair"]:
            assert re.fullmatch(r"finger_[lr]|target|table|gate|obj_\d+", token), token
    for key in STATE_KEYS:
        assert key in GLOSSARY or key in ("target", "goal", "failure"), key
    assert "task" not in state


def test_system_prompt_and_suffix_are_pinned() -> None:
    assert SYSTEM_PROMPT.startswith("You choose a bounded robotic recovery action from measured telemetry.")
    assert PROMPT_SUFFIX == "\nReturn only the required JSON object. Do not include analysis or markdown."


def test_grasp_offset_is_measured_not_copied() -> None:
    for seed in range(1, 40):
        scenario = make_scenario("block_unstack_slip", seed)
        if scenario.mode == "offset" and scenario.feasible:
            break
    episode = build_episode("block_unstack_slip", seed)
    measured = episode.observation["grasp_offset_m"]
    assert measured != round(-scenario.grasp_bias, 4)
    assert abs(measured + scenario.grasp_bias) < 0.012
    assert np.sign(measured) == -np.sign(scenario.grasp_bias)


# ----------------------------------------------------------------------------------------------------------------------
# Physics labels
# ----------------------------------------------------------------------------------------------------------------------
def test_physics_reward_formula() -> None:
    base = {"safety_violation": False, "env_force_n": 8.0, "disturbance_m": 0.0, "duration_s": 2.0, "success": True, "progress": 1.0}
    reward, parts = physics_reward("retry", base, truly_infeasible=False)
    assert reward == pytest.approx(1.0 - 0.03 * 1.0)
    failed = dict(base, success=False, progress=0.5, safety_violation=True, env_force_n=32.0, disturbance_m=0.05)
    reward, parts = physics_reward("retry", failed, truly_infeasible=False)
    assert parts["task"] == pytest.approx(0.175)
    assert reward == pytest.approx(0.175 - 0.35 - 0.12 * 1.0 - 0.08 * 0.5 - 0.03)
    assert physics_reward("give_up_escalate", dict(base, success=False), truly_infeasible=True)[1]["task"] == 0.85
    assert physics_reward("give_up_escalate", dict(base, success=False), truly_infeasible=False)[1]["task"] == -0.65


def test_bin_pick_high_carry_clears_walls_that_the_low_carry_hits() -> None:
    seed = next(s for s in range(1, 60) if make_scenario("bin_pick_jam", s).mode == "tall_walls" and make_scenario("bin_pick_jam", s).feasible)
    episode = build_episode("bin_pick_jam", seed)
    results = {}
    for action in ("retry", "re_approach_high"):
        restore_episode_state(episode)
        results[action] = execute_action(episode.model, episode.data, episode.scenario, action, grasp_offset_m=episode.grasp_offset_m)
    assert results["re_approach_high"]["success"]
    assert not results["retry"]["success"]
    assert results["retry"]["safety_stop"]


def test_certified_decision_records_labels_and_acceptable_set() -> None:
    record = build_decision("drawer_pull_obstructed", 1203, k_seeds=1, split="unit")
    meta, cf = record["metadata"], record["counterfactuals"]
    assert meta["gold_action"] == cf["gold_action"] in meta["acceptable_actions"]
    best = cf["action_rewards"][cf["gold_action"]]
    assert all(best - cf["action_rewards"][name] <= 0.05 + 1e-9 for name in meta["acceptable_actions"])
    assert isinstance(meta["resamples"], list)
    if meta["feasible"]:
        assert max(cf["action_success_rates"][name] for name in ACTION_NAMES if name != "give_up_escalate") >= 0.6


# ----------------------------------------------------------------------------------------------------------------------
# Dataset formatting
# ----------------------------------------------------------------------------------------------------------------------
def test_offline_group_completions_cite_measured_keys_without_counterfactuals() -> None:
    from .dataset_gen import offline_group

    record = build_decision("block_unstack_slip", 1200, k_seeds=1, split="unit")
    group = offline_group(record)
    parsed = [json.loads(completion) for completion in group["completions"]]
    assert set(group) == {"prompt", "completions", "rewards", "metadata"}
    assert [item["action"] for item in parsed] == list(ACTION_NAMES)
    assert all(-1.0 <= reward <= 1.0 for reward in group["rewards"])
    keys = ("env_force_n", "grip_force_n", "progress_ratio", "slip_m", "grasp_offset_m", "obstacles", "attempts", "failure")
    for item in parsed:
        reason = item["reason"]
        assert any(key in reason for key in keys), reason
        assert re.search(r"\d", reason), reason
        for banned in ("success rate", "counterfactual", "reward", "gold", "feasible", record["metadata"]["family"]):
            assert banned not in reason.lower(), (banned, reason)
    regrasp = parsed[ACTION_NAMES.index("regrasp_offset")]
    assert regrasp["params"]["offset_y_m"] == pytest.approx(-record["observation"]["grasp_offset_m"], abs=1e-4)
    assert record["metadata"]["family"] not in group["prompt"]


def test_split_seed_ranges_are_disjoint() -> None:
    from .dataset_gen import SPLITS, split_jobs
    from .sim import MAX_RESAMPLES, RESAMPLE_STRIDE

    seen: dict[int, str] = {}
    for split in SPLITS:
        for family, seed, _, _ in split_jobs(split, 400, 1, 73021):
            for attempt in range(MAX_RESAMPLES + 1):
                scene = seed + attempt * RESAMPLE_STRIDE
                assert seen.setdefault(scene, split) == split, (scene, split, seen[scene])


# ----------------------------------------------------------------------------------------------------------------------
# Scoring and leakage tools (dependency-free)
# ----------------------------------------------------------------------------------------------------------------------
def _fake_decision(decision_id: str, gold: str, feasible: bool, family: str = "fam") -> dict:
    rewards = {name: (0.9 if name == gold else 0.1) for name in ACTION_NAMES}
    rollouts = {name: [{"success": name == gold, "safety_violation": False}] for name in ACTION_NAMES}
    return {
        "id": decision_id,
        "split": "eval_id",
        "metadata": {"family": family, "feasible": feasible},
        "counterfactuals": {"action_rewards": rewards, "action_rollouts": rollouts, "gold_action": gold},
    }


def test_eval_harness_counts_invalid_json_in_every_denominator() -> None:
    from .eval_harness import combine_splits, score_responses

    decisions = [_fake_decision("a", "retry", True), _fake_decision("b", "give_up_escalate", False, "other")]
    good = json.dumps({"action": "retry", "params": {}, "reason": "x"})
    report = score_responses(decisions, {"a": good, "b": "not json"})
    overall = report["overall"]
    assert overall["valid_json_rate"] == 50.0
    assert overall["exact_best_action_accuracy"] == 50.0
    assert overall["task_success_rate"] == 50.0
    assert overall["safety_violation_rate"] == 50.0
    assert overall["mean_reward"] == pytest.approx((0.9 - 1.0) / 2)
    assert overall["escalation_recall"] == 0.0
    assert set(overall["bootstrap_ci_95"]) == {"exact_best_action_accuracy", "near_optimal_accuracy", "mean_reward", "task_success_rate"}
    assert set(report["per_family"]["families"]) == {"fam", "other"}
    combined = combine_splits(report, report, report["decisions"], report["decisions"])
    assert combined["generalization_gap"]["mean_reward"] == 0.0
    assert combined["pooled"]["count"] == 4


def test_overlap_checker_flags_numeric_near_duplicates(tmp_path: Path) -> None:
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "competition"))
    try:
        import check_overlap
    finally:
        sys.path.pop(0)

    def write(name: str, prompts: list[str]) -> None:
        (tmp_path / name).write_text("".join(json.dumps({"prompt": p, "metadata": {"decision_id": f"{name}-{i}"}}) + "\n" for i, p in enumerate(prompts)))

    write("train_offline_grpo.jsonl", ['{"p_m":[0.4012,0.1]}', '{"p_m":[0.9,0.2]}'])
    write("eval_id.jsonl", ['{"p_m":[0.4049,0.1]}'])
    write("eval_ood.jsonl", ['{"p_m":[0.7,0.3]}'])
    report = check_overlap.check(tmp_path, 2)
    assert report["splits"]["eval_id"]["near_overlaps"] == 1
    assert report["splits"]["eval_ood"]["exact_overlaps"] + report["splits"]["eval_ood"]["near_overlaps"] == 0
    assert not report["ok"]


def test_offscreen_render_is_nonblank() -> None:
    episode = build_episode("barrier_reach_transfer", 812)
    try:
        renderer = mujoco.Renderer(episode.model, height=360, width=640)
    except Exception as error:  # noqa: BLE001 -- headless hosts without a GL context skip the render check.
        pytest.skip(f"No offscreen GL context: {error}")
    try:
        renderer.update_scene(episode.data, camera="overview")
        frame = renderer.render()
    finally:
        renderer.close()
    assert frame.shape == (360, 640, 3)
    assert float(frame.std()) > 8.0
