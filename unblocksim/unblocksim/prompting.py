"""Canonical chat messages and the family-blind user prompt for UnblockSim (dependency-free: no MuJoCo, no numpy).

``SYSTEM_PROMPT`` and ``PROMPT_SUFFIX`` are byte-for-byte pinned by the Halo training recipes
(``examples/grpo/offline/ministral3/*unblocksim*.yaml``) and checked by ``competition/modal/train_halo_modal.py``;
they describe only the answer format. The telemetry glossary, which names every compact JSON key exactly, lives in the
user prompt built by :func:`build_prompt`.
"""

import json
from typing import Any

SYSTEM_PROMPT = (
    "You choose a bounded robotic recovery action from measured telemetry. Return exactly one JSON object with action, "
    "params, and reason. No markdown or outside text."
)
PROMPT_SUFFIX = "\nReturn only the required JSON object. Do not include analysis or markdown."

ACTION_LIST = (
    "retry, regrasp_offset, re_approach_high, push_clear_obstacle, reduce_speed_compliant, re_plan_alternate, "
    "wait_for_clear, give_up_escalate"
)
# Exact top-level keys of the compact state, in prompt order. Tests assert the glossary and the state agree.
STATE_KEYS = (
    "target", "goal", "failure", "peak_n", "env_force_n", "grip_force_n", "progress_ratio", "slip_m", "grasp_offset_m",
    "cmd_lin_m", "cmd_ang_rad", "ach_lin_m", "ach_ang_rad", "track_err_m", "attempts", "history", "obstacles", "contacts",
)
GLOSSARY = (
    "Keys (SI units; world frame x forward, y left, z up). target: joint (free, slide or hinge), p_m (part or handle "
    "position), halfsize_m, and for slide/hinge joints axis and q (current joint position). goal: p_m and tol_m for a "
    "placement, or open_m / open_rad for a slide or hinge opening. The following describe the nominal attempt: "
    "failure = failure code measured from it; peak_n = largest contact force on the gripper or target; env_force_n = "
    "largest force of the gripper or held target against the environment, including load pulled through the grasp "
    "(the controller stops at 24 N); grip_force_n = largest finger-target force; progress_ratio = achieved motion along "
    "the commanded direction divided by the commanded motion (0 to 2); slip_m = target motion relative to the fingers "
    "while grasped; grasp_offset_m = measured signed lateral offset of the target from the gripper centre at grasp, in "
    "the gripper frame; cmd_lin_m and cmd_ang_rad = commanded translation and rotation; ach_lin_m and ach_ang_rad = "
    "largest translation and rotation of the target reached during the attempt (elastic deflection counts even if "
    "it springs back); track_err_m = worst end-effector tracking error. attempts = "
    "attempts made so far; history = earlier recovery attempts with action, outcome, peak_n and progress_ratio. "
    "obstacles = obj_k ordered by distance from the target (gate = powered moving obstacle), each with kind (fixed, "
    "movable or moving), p_m, halfsize_m, optional v_m_s, and relations intersects_carry_path, blocks_target_motion, "
    "encloses_goal and top_z_above_target_m. contacts = strongest contact pairs during the nominal attempt."
)


def chat_messages_for_user_prompt(user_prompt: str) -> list[dict[str, Any]]:
    """Wrap a complete UnblockSim user prompt (including its output suffix) in the shared system/user turns."""
    if not isinstance(user_prompt, str):
        raise TypeError("UnblockSim user_prompt must be a string.")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def complete_user_prompt(raw_prompt: str) -> str:
    """Apply the output-only instruction used by evaluation to a raw JSONL prompt."""
    if not isinstance(raw_prompt, str):
        raise TypeError("UnblockSim raw_prompt must be a string.")
    return raw_prompt + PROMPT_SUFFIX


def compact_state(observation: dict[str, Any]) -> dict[str, Any]:
    """The prompt's state object: exactly ``STATE_KEYS``, taken from a family-blind observation."""
    return {key: observation[key] for key in STATE_KEYS}


def state_json(observation: dict[str, Any]) -> str:
    return json.dumps(compact_state(observation), separators=(",", ":"), allow_nan=False)


def build_prompt(record: dict[str, Any]) -> str:
    """The raw user prompt for one decision record (``PROMPT_SUFFIX`` is appended by the trainer and evaluator)."""
    observation = record.get("observation", record)
    return "\n".join((
        "A six-joint arm with a parallel gripper made a nominal attempt at a tabletop task and did not complete it. "
        "Choose one recovery action using only the measured state below.",
        f"Actions: {ACTION_LIST}.",
        GLOSSARY,
        "State:",
        state_json(observation),
        'Answer format: {"action":"<one action>","params":{"<name>":<value>},"reason":"<cite measured keys and values>"}',
    ))
