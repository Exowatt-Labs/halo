"""Physics, data-diversity, and offscreen-render regressions for UnblockSim."""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "cgl")

import mujoco
import numpy as np
from PIL import Image

from .actions import ACTION_NAMES, _alternate_route_y
from .mjcf_builder import TASK_FAMILIES, TRAIN_FAMILIES, build_mjcf, make_scenario
from .sim import INTEGRATION_STATE, build_decision, build_episode, restore_episode_state


def _state(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    result = np.empty(mujoco.mj_stateSize(model, INTEGRATION_STATE), dtype=np.float64)
    mujoco.mj_getState(model, data, result, INTEGRATION_STATE)
    return result


def test_integration_snapshot_replays_bitwise() -> None:
    episode = build_episode("bin_pick_jam", 331)
    restore_episode_state(episode)
    for _ in range(80):
        mujoco.mj_step(episode.model, episode.data)
    expected = _state(episode.model, episode.data)
    restore_episode_state(episode)
    for _ in range(80):
        mujoco.mj_step(episode.model, episode.data)
    actual = _state(episode.model, episode.data)
    assert np.array_equal(expected, actual)


def test_all_task_families_step_without_nonfinite_state() -> None:
    for index, family in enumerate(TASK_FAMILIES):
        episode = build_episode(family, 1400 + index)
        for _ in range(30):
            mujoco.mj_step(episode.model, episode.data)
        state = _state(episode.model, episode.data)
        assert np.isfinite(state).all(), family
        assert episode.model.njnt >= 8, family
        assert episode.model.nu >= 8, family
        assert episode.observation["failure_code"]


def test_snapshot_binds_integration_state_to_procedural_mjcf() -> None:
    record = build_decision("peg_insertion_misaligned", 884, k_seeds=1, split="snapshot")
    snapshot = record["snapshot"]
    scenario = make_scenario(record["scenario"]["family"], record["scenario"]["seed"])
    model_xml = build_mjcf(scenario)
    assert snapshot["state_spec"] == "mjSTATE_INTEGRATION"
    assert snapshot["model_rebuild"] == "unblocksim.mjcf_builder.build_mjcf(scenario)"
    assert hashlib.sha256(model_xml.encode("utf-8")).hexdigest() == snapshot["model_xml_sha256"]


def test_train_and_held_out_family_separation() -> None:
    assert len(TRAIN_FAMILIES) == 6
    assert len(set(TRAIN_FAMILIES).intersection(TASK_FAMILIES[6:])) == 0
    assert TASK_FAMILIES[6:] == ("knob_cap_rotation", "multistage_sort_reorient")


def _diversity_sample(index: int) -> tuple[str, float]:
    family_index = index % len(TASK_FAMILIES)
    family = TASK_FAMILIES[family_index]
    replicate = index // len(TASK_FAMILIES)
    seed = 9001 + replicate * 37 + family_index
    decision = build_decision(family, seed, k_seeds=1, split="diversity-test")
    return decision["metadata"]["gold_action"], float(decision["metadata"]["reward_spread"])


def test_counterfactual_action_diversity_across_320_states() -> None:
    sample_count = 320
    winners = {action: 0 for action in ACTION_NAMES}
    spreads = []
    with ProcessPoolExecutor(max_workers=12) as executor:
        for winner, spread in executor.map(_diversity_sample, range(sample_count), chunksize=2):
            winners[winner] += 1
            spreads.append(spread)
    print("ACTION_COUNTS:" + json.dumps(winners, sort_keys=True))
    assert all(0.06 <= count / sample_count <= 0.26 for count in winners.values()), winners
    assert sum(spread > 1e-8 for spread in spreads) / sample_count > 0.95, (winners, min(spreads))


def test_overhead_faults_leave_a_collision_free_side_corridor() -> None:
    for family, seed in (("barrier_reach_transfer", 103), ("shelf_place_tipover", 103)):
        scenario = make_scenario(family, seed)
        beam = next(item for item in scenario.obstacles if item["kind"] == "overhead")
        high_height = max(scenario.target_pos[2] + 0.22, (scenario.wall_top or 0.0) + 0.10)
        assert abs(high_height - float(beam["pos"][2])) <= float(beam["halfsize"][2]) + 0.045
        route_height = max(scenario.target_pos[2] + 0.14, scenario.goal_pos[2] + 0.14)
        side_y = _alternate_route_y(
            scenario,
            np.asarray((0.34, 0.0, route_height)),
            np.asarray(scenario.goal_pos),
            route_height,
        )
        assert abs(side_y - float(beam["pos"][1])) > float(beam["halfsize"][1]) + 0.045
        if family == "shelf_place_tipover":
            blocker = next(item for item in scenario.obstacles if item["kind"] == "corridor_blocker")
            assert abs(side_y - float(blocker["pos"][1])) > float(blocker["halfsize"][1]) + 0.045


def test_offscreen_1080p_render_is_nonblank(tmp_path: Path) -> None:
    episode = build_episode("barrier_reach_transfer", 812)
    renderer = mujoco.Renderer(episode.model, height=1080, width=1920)
    try:
        renderer.update_scene(episode.data, camera="overview")
        frame = renderer.render()
    finally:
        renderer.close()
    output = tmp_path / "unblocksim_1080p.png"
    Image.fromarray(frame).save(output)
    decoded = np.asarray(Image.open(output).convert("RGB"))
    assert decoded.shape == (1080, 1920, 3)
    assert float(decoded.std()) > 8.0
    assert int(np.count_nonzero(decoded.max(axis=2) - decoded.min(axis=2) > 25)) > 1000


def test_offline_group_has_eight_json_completions_and_shared_prompt() -> None:
    from .dataset_gen import offline_group

    record = build_decision("block_unstack_slip", 1200, k_seeds=1, split="unit")
    group = offline_group(record)
    parsed = [json.loads(completion) for completion in group["completions"]]
    assert set(group) == {"prompt", "completions", "rewards", "metadata"}
    assert len(parsed) == len(group["rewards"]) == 8
    assert [item["action"] for item in parsed] == list(ACTION_NAMES)
    assert all(-1.0 <= reward <= 1.0 for reward in group["rewards"])
    assert '"feasible"' not in group["prompt"].lower()
    assert '"gold_action"' not in group["prompt"]


def test_completion_reasons_cite_present_state_and_never_invent_motion() -> None:
    from .dataset_gen import offline_group

    for family, seed in (("bin_pick_jam", 101), ("barrier_reach_transfer", 103), ("multistage_sort_reorient", 105)):
        record = build_decision(family, seed, k_seeds=1, split="reason-test")
        observation = record["observation"]
        completions = [json.loads(text) for text in offline_group(record)["completions"]]
        for completion in completions:
            reason = completion["reason"]
            assert "failure_code=" in reason
            assert reason.count("=") >= 2, (completion["action"], reason)
            if observation["moving_obstacle_count"] == 0 or observation["moving_obstacle_speed_m_s"] <= 1e-3:
                lowered = reason.lower()
                assert "moving_obstacle" not in lowered
                assert "moving gate" not in lowered
                assert "transient" not in lowered
            if completion["action"] == "wait_for_clear" and observation["moving_obstacle_speed_m_s"] > 1e-3:
                assert f"{observation['moving_obstacle_speed_m_s']:.3f}" in reason


def test_split_seed_ranges_are_disjoint_for_full_dataset() -> None:
    from .dataset_gen import SEED_STRIDE, SPLIT_SEED_OFFSETS

    seed = 73021
    ranges = {
        split: (
            seed + offset,
            seed + offset + (count - 1) * SEED_STRIDE + (count - 1) // family_count,
        )
        for split, offset, count, family_count in (
            ("train", SPLIT_SEED_OFFSETS["train"], 3200, 6),
            ("eval_id", SPLIT_SEED_OFFSETS["eval_id"], 200, 6),
            ("eval_ood", SPLIT_SEED_OFFSETS["eval_ood"], 200, 2),
        )
    }
    assert ranges["train"][1] < ranges["eval_id"][0]
    assert ranges["eval_id"][1] < ranges["eval_ood"][0]


def test_grasp_offset_is_encoded_and_applied_as_signed_correction() -> None:
    from .dataset_gen import offline_group

    record = build_decision("block_unstack_slip", 1206, k_seeds=1, split="offset-test")
    offset = record["scenario"]["grasp_offset_y"]
    assert offset != 0.0
    group = offline_group(record)
    assert f"grasp_lateral_offset_m={offset:+.3f}" in group["completions"][1]
    regrasp = json.loads(group["completions"][1])
    assert regrasp["params"]["offset_y_m"] == -offset
