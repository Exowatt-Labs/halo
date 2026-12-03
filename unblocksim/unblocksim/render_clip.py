"""Render matched 30 fps RGB image sequences for import into Orb Cut Lite."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "cgl")

import mujoco
from PIL import Image

from .actions import ACTION_NAMES, execute_action
from .mjcf_builder import TASK_FAMILIES
from .sim import build_episode, restore_episode_state

WIDTH = 1920
HEIGHT = 1080
FRAME_RATE = 30


def render_pair(
    family: str,
    seed: int,
    recovery_action: str,
    out_dir: Path,
    *,
    duration_s: float = 3.0,
) -> dict[str, object]:
    """Render equal-length before/after RGB frame sequences from one exact snapshot."""
    if family not in TASK_FAMILIES:
        raise ValueError(f"Unknown task family {family!r}.")
    if recovery_action not in ACTION_NAMES:
        raise ValueError(f"Unknown recovery action {recovery_action!r}.")
    if duration_s <= 0:
        raise ValueError("duration_s must be positive.")
    episode = build_episode(family, seed)
    renderer = mujoco.Renderer(episode.model, height=HEIGHT, width=WIDTH)
    frame_count = max(1, round(duration_s * FRAME_RATE))
    actions = {"before": "retry", "after": recovery_action}
    results = {}
    try:
        for label, action in actions.items():
            restore_episode_state(episode)
            frame_dir = out_dir / label
            frame_dir.mkdir(parents=True, exist_ok=True)
            frame_accumulator = 0.0
            frame_index = 0

            def capture_step(model: mujoco.MjModel, data: mujoco.MjData, frame_dir: Path = frame_dir) -> None:
                nonlocal frame_accumulator, frame_index
                frame_accumulator += model.opt.timestep
                if frame_accumulator + 1e-12 < 1.0 / FRAME_RATE or frame_index >= frame_count:
                    return
                frame_accumulator -= 1.0 / FRAME_RATE
                renderer.update_scene(data, camera="overview")
                Image.fromarray(renderer.render()).save(frame_dir / f"frame_{frame_index:04d}.png", optimize=True)
                frame_index += 1

            action_result = execute_action(episode.model, episode.data, episode.scenario, action, on_step=capture_step)
            hold_joint_ids = [episode.model.jnt_qposadr[mujoco.mj_name2id(episode.model, mujoco.mjtObj.mjOBJ_JOINT, name)] for name in ("j1", "j2", "j3", "j4", "j5", "j6")]
            arm_act_ids = [mujoco.mj_name2id(episode.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_j{index}") for index in range(1, 7)]
            while frame_index < frame_count:
                episode.data.ctrl[arm_act_ids] = episode.data.qpos[hold_joint_ids]
                mujoco.mj_step(episode.model, episode.data)
                capture_step(episode.model, episode.data)
            results[label] = {"action": action, "metrics": action_result, "frames": frame_index}
    finally:
        renderer.close()
    manifest = {
        "family": family,
        "seed": seed,
        "model_xml_sha256": episode.xml_sha256,
        "snapshot_state_sha256": hashlib.sha256(episode.state.tobytes()).hexdigest(),
        "width": WIDTH,
        "height": HEIGHT,
        "frame_rate": FRAME_RATE,
        "frame_count_per_sequence": frame_count,
        "matched_snapshot": True,
        "sequences": results,
        "assembly_note": "Import each PNG sequence as a 30 fps image sequence into Orb Cut Lite; this script does not encode a video.",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "clip_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=TASK_FAMILIES, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--recovery-action", choices=ACTION_NAMES, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--duration-s", type=float, default=3.0)
    args = parser.parse_args()
    report = render_pair(args.family, args.seed, args.recovery_action, args.out_dir, duration_s=args.duration_s)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
