"""Procedural task scenes and MuJoCo MJCF generation for UnblockSim v3.

Every scene is built from three generic ingredients: a target body whose MuJoCo joint is ``free``, ``slide`` or
``hinge``; obstacles whose only public kinds are ``fixed``, ``movable`` and ``moving``; and optional physical
mechanisms (viscous joints, a gripper glitch during the nominal attempt, a perception bias, a tendon tether, a scheduled
moving gate, a compliant weld). The task family and the internal mode only choose parameters here: the simulator,
actions and prompts never branch on them.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

TRAIN_FAMILIES = (
    "drawer_pull_obstructed",
    "bin_pick_jam",
    "peg_insertion_misaligned",
    "block_unstack_slip",
    "barrier_reach_transfer",
    "shelf_place_tipover",
    "hinged_lid_open",
    "tethered_cable_pull",
)
OOD_DEV_FAMILIES = ("dual_obstacle_corridor",)
HELD_OUT_FAMILIES = ("knob_cap_rotation", "multistage_sort_reorient", "fragile_stack_extract")
TASK_FAMILIES = TRAIN_FAMILIES + OOD_DEV_FAMILIES + HELD_OUT_FAMILIES

TABLE_Z = 0.56
FORCE_LIMIT_N = 24.0
# Shoulder (j2) position of the arm; the gripper reach radius is measured from here in the horizontal plane.
SHOULDER_XY = (-0.18, 0.0)
REACH_RADIUS_M = 1.00
INFEASIBLE_RATE = 0.20

# Internal modes per family (never exposed in prompts). Each mode turns on one physical failure cause.
FAMILY_MODES: dict[str, tuple[str, ...]] = {
    "drawer_pull_obstructed": ("viscous", "tab_offset", "wedged_box", "gate", "glitch", "viscous", "tab_offset"),
    "bin_pick_jam": ("tall_walls", "tall_walls", "shallow_offset", "shallow_glitch", "shallow_clutter", "shallow_gate", "tall_walls"),
    "peg_insertion_misaligned": ("funnel_bias", "funnel_bias", "tall_fixture", "glitch", "gate", "movable_tall_path"),
    "block_unstack_slip": ("offset", "glitch", "goal_clutter", "gate", "offset", "tall_movable_path"),
    "barrier_reach_transfer": ("tall_wall", "beam_over_wall", "beam_over_wall", "low_wall_glitch", "low_wall_gate", "movable_tall_path"),
    "shelf_place_tipover": ("shelf_lip", "lip_and_upper_shelf", "goal_clutter", "glitch", "offset", "gate"),
    "hinged_lid_open": ("viscous", "tab_offset", "weight_on_lid", "gate", "glitch", "viscous"),
    "tethered_cable_pull": ("taut", "taut", "slack_glitch", "slack_offset", "slack_gate", "taut", "slack_clutter_goal"),
    "dual_obstacle_corridor": ("two_tall_walls", "wall_and_beam", "low_wall_movable_tall", "low_wall_gate", "two_low_walls_offset", "two_low_walls_glitch"),
    "knob_cap_rotation": ("viscous", "fin_offset", "glitch", "gate", "movable_in_arc", "viscous"),
    "multistage_sort_reorient": ("tall_sort_bin", "occupied_slot", "glitch", "offset", "conveyor_gate", "bin_under_beam"),
    "fragile_stack_extract": ("fragile_beside", "offset", "movable_blocker", "glitch", "gate", "tall_fragile_wall"),
}
INFEASIBLE_KINDS: dict[str, tuple[str, ...]] = {
    "drawer_pull_obstructed": ("welded", "outside_workspace"),
    "hinged_lid_open": ("welded", "outside_workspace"),
    "knob_cap_rotation": ("welded", "outside_workspace"),
    "tethered_cable_pull": ("tether_short", "welded", "sealed_goal"),
}
DEFAULT_INFEASIBLE = ("welded", "outside_workspace", "sealed_goal")


@dataclass(frozen=True)
class Scenario:
    family: str
    seed: int
    mode: str
    feasible: bool
    infeasible_kind: str | None
    joint: str  # MJCF construction choice; runtime code reads model.jnt_type instead.
    shape: str  # box | tower | peg | drawer | lid | knob (rendering only)
    target_pos: tuple[float, float, float]
    goal_pos: tuple[float, float, float]
    target_halfsize: tuple[float, float, float]
    target_mass: float = 0.12
    target_friction: float = 1.0
    goal_tolerance: float = 0.05
    joint_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    joint_damping: float = 0.4
    joint_stiffness: float = 0.0
    joint_frictionloss: float = 0.0
    joint_range: tuple[float, float] = (0.0, 0.0)
    success_threshold: float = 0.0
    full_motion: float = 0.0
    grasp_bias: float = 0.0
    goal_bias: tuple[float, float] = (0.0, 0.0)
    glitch: bool = False
    obstacles: tuple[dict[str, Any], ...] = ()
    gate: dict[str, Any] | None = None
    tether: dict[str, Any] | None = None
    weld_solref: tuple[float, float] = (0.0, 0.0)
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _hash_unit(*parts: Any) -> float:
    digest = hashlib.sha256("|".join(str(part) for part in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def scenario_is_feasible(family: str, seed: int) -> bool:
    """Deterministic, seed-hashed feasibility draw (about ``INFEASIBLE_RATE`` of scenes are infeasible)."""
    return _hash_unit("feasible", family, seed) >= INFEASIBLE_RATE


def _obstacle(
    pos: Any,
    halfsize: Any,
    *,
    kind: str = "fixed",
    mass: float = 0.1,
    fragile: bool = False,
    euler: tuple[float, float, float] | None = None,
    friction: float = 1.0,
    anchor: bool = False,
) -> dict[str, Any]:
    if kind not in ("fixed", "movable"):
        raise ValueError(f"Static obstacle kind must be fixed or movable, not {kind!r}.")
    item: dict[str, Any] = {
        "pos": tuple(round(float(x), 5) for x in pos),
        "halfsize": tuple(round(float(x), 5) for x in halfsize),
        "kind": kind,
        "mass": float(mass),
        "fragile": bool(fragile),
        "friction": float(friction),
        "anchor": bool(anchor),
    }
    if euler is not None:
        item["euler"] = tuple(float(x) for x in euler)
    return item


def _box_on_table(x: float, y: float, halfsize: tuple[float, float, float], **kwargs: Any) -> dict[str, Any]:
    return _obstacle((x, y, TABLE_Z + halfsize[2]), halfsize, **kwargs)


def _gate(pos: tuple[float, float, float], halfsize: tuple[float, float, float], rng: np.random.Generator, *, open_axis=(0.0, 1.0, 0.0), blocking: bool = True) -> dict[str, Any]:
    """A powered sliding gate: ``blocking`` gates sit in the path until ``closed_s`` after the snapshot, then slide open."""
    return {
        "pos": tuple(round(float(x), 5) for x in pos),
        "halfsize": tuple(float(x) for x in halfsize),
        "open_axis": tuple(float(x) for x in open_axis),
        "open_dist": float(rng.uniform(0.26, 0.32)),
        "closed_s": float(rng.uniform(8.0, 9.5)) if blocking else 0.0,
        "open_window_s": float(rng.uniform(6.0, 7.0)),
        "wobble_m": float(rng.uniform(0.008, 0.016)),
        "wobble_hz": float(rng.uniform(0.6, 1.1)),
        "blocking": bool(blocking),
    }


def _sealed_goal(goal: np.ndarray, half: float = 0.075, height: float = 0.16) -> list[dict[str, Any]]:
    x, y, _ = (float(v) for v in goal)
    z = TABLE_Z + height / 2
    t = 0.008
    return [
        _obstacle((x, y - half, z), (half + t, t, height / 2)),
        _obstacle((x, y + half, z), (half + t, t, height / 2)),
        _obstacle((x - half, y, z), (t, half, height / 2)),
        _obstacle((x + half, y, z), (t, half, height / 2)),
        _obstacle((x, y, TABLE_Z + height + t), (half + t, half + t, t)),
    ]


def _outside_workspace_xy(rng: np.random.Generator) -> tuple[float, float]:
    """Sample a grasp point on the table strictly beyond the arm's reach radius (continuous, not a fixed corner)."""
    for _ in range(500):
        radius = float(rng.uniform(REACH_RADIUS_M + 0.08, REACH_RADIUS_M + 0.15))
        angle = float(rng.uniform(0.30, 0.56)) * (1.0 if rng.random() < 0.5 else -1.0)
        x = SHOULDER_XY[0] + radius * math.cos(angle)
        y = SHOULDER_XY[1] + radius * math.sin(angle)
        if x <= 0.845 and abs(y) <= 0.565:
            return x, y
    return 0.845, 0.565 if rng.random() < 0.5 else -0.565


def _grasp_offset_xy(spec: dict[str, Any]) -> tuple[float, float]:
    """Approximate horizontal offset of the grasp point from ``target_pos`` for each target construction."""
    if spec["joint"] == "slide":
        return (-0.036, 0.0)
    if spec.get("shape") == "lid":
        return (-2 * spec["target_halfsize"][0] - 0.038, 0.0)
    if spec.get("shape") == "knob":
        return (spec["target_halfsize"][0] + 0.045, 0.0)
    return (0.0, 0.0)


def make_scenario(family: str, seed: int) -> Scenario:
    """Return a deterministic, bounded scene specification for a task family and seed."""
    if family not in TASK_FAMILIES:
        raise ValueError(f"Unknown task family {family!r}; expected one of {TASK_FAMILIES}.")
    rng = np.random.default_rng(int(_hash_unit("scene", family, seed) * 2**63))
    modes = FAMILY_MODES[family]
    mode = modes[int(_hash_unit("mode", family, seed) * len(modes))]
    feasible = scenario_is_feasible(family, seed)
    kinds = INFEASIBLE_KINDS.get(family, DEFAULT_INFEASIBLE)
    infeasible_kind = None if feasible else kinds[int(_hash_unit("kind", family, seed) * len(kinds))]
    builder = _BUILDERS[family]
    spec = builder(rng, mode, infeasible_kind)
    spec.setdefault("joint", "free")
    joint = spec["joint"]
    if infeasible_kind == "outside_workspace":
        _move_outside_workspace(spec, rng)
    elif infeasible_kind == "sealed_goal" and joint == "free":
        spec["obstacles"] = [item for item in spec.get("obstacles", []) if item.get("anchor") or not _overlaps_xy(item, spec["goal_pos"], 0.10)]
        spec["obstacles"].extend(_sealed_goal(np.asarray(spec["goal_pos"])))
        spec["gate"] = None
    elif infeasible_kind == "welded":
        if joint == "free":
            spec["weld_solref"] = (-float(rng.uniform(9000.0, 16000.0)), -float(rng.uniform(70.0, 120.0)))
        elif joint == "slide":
            spec["joint_stiffness"] = float(rng.uniform(7000.0, 14000.0))
            spec["joint_damping"] = float(rng.uniform(4.0, 12.0))
        else:
            spec["joint_stiffness"] = float(rng.uniform(70.0, 160.0))
            spec["joint_damping"] = float(rng.uniform(0.3, 1.0))
    elif infeasible_kind == "tether_short" and spec.get("tether"):
        tether = dict(spec["tether"])
        anchor = np.asarray(tether["anchor"], dtype=float)
        goal = np.asarray(spec["goal_pos"], dtype=float)
        direction = goal[:2] - anchor[:2]
        direction /= max(float(np.linalg.norm(direction)), 1e-9)
        # Place the goal far outside the tether sphere so no route can reach it.
        far = anchor[:2] + direction * (tether["length"] + float(rng.uniform(0.10, 0.16)))
        spec["goal_pos"] = (float(far[0]), float(far[1]), float(goal[2]))
        spec["tether"] = tether
    obstacles = tuple(spec.pop("obstacles", ()))
    obstacles = tuple({**item, "name": f"obs_{index}"} for index, item in enumerate(obstacles))
    return Scenario(
        family=family,
        seed=int(seed),
        mode=mode,
        feasible=feasible,
        infeasible_kind=infeasible_kind,
        obstacles=obstacles,
        **spec,
    )


def _overlaps_xy(item: dict[str, Any], point: Any, margin: float) -> bool:
    px, py = float(point[0]), float(point[1])
    x, y, _ = item["pos"]
    hx, hy, _ = item["halfsize"]
    return abs(px - x) <= hx + margin and abs(py - y) <= hy + margin


def _move_outside_workspace(spec: dict[str, Any], rng: np.random.Generator) -> None:
    """Translate the whole task (target, goal, local obstacles) so the target lies outside the reach radius."""
    tx, ty, _ = spec["target_pos"]
    ox, oy = _grasp_offset_xy(spec)
    gx_new, gy_new = _outside_workspace_xy(rng)
    nx, ny = gx_new - ox, gy_new - oy
    dx, dy = nx - tx, ny - ty
    if spec["joint"] == "free":
        gx, gy, gz = spec["goal_pos"]
        # Keep the goal reachable-looking but on the far side: only the target is moved.
        spec["target_pos"] = (nx, ny, spec["target_pos"][2])
        spec["obstacles"] = [item for item in spec.get("obstacles", []) if item.get("anchor") or not _overlaps_xy(item, (tx, ty), 0.20)]
        if spec.get("gate") is not None:
            spec["gate"] = None
        spec["goal_pos"] = (gx, gy, gz)
        return
    spec["target_pos"] = (tx + dx, ty + dy, spec["target_pos"][2])
    gx, gy, gz = spec["goal_pos"]
    spec["goal_pos"] = (gx + dx, gy + dy, gz)
    moved = []
    for item in spec.get("obstacles", []):
        x, y, z = item["pos"]
        moved.append({**item, "pos": (round(x + dx, 5), round(y + dy, 5), z)})
    spec["obstacles"] = moved
    spec["gate"] = None


# ----------------------------------------------------------------------------------------------------------------------
# Family builders. Each returns keyword arguments for Scenario (minus family/seed/mode/feasibility/names).
# ----------------------------------------------------------------------------------------------------------------------


def _free_box(rng, x, y, halfsize, *, mass=None, friction=None, z_base=TABLE_Z) -> dict[str, Any]:
    return {
        "joint": "free",
        "shape": "box",
        "target_pos": (float(x), float(y), float(z_base + halfsize[2] + 0.0005)),
        "target_halfsize": tuple(float(v) for v in halfsize),
        "target_mass": float(mass if mass is not None else rng.uniform(0.08, 0.14)),
        "target_friction": float(friction if friction is not None else rng.uniform(0.9, 1.3)),
    }


def _offset_bias(rng: np.random.Generator, half_width: float) -> float:
    """A lateral perception bias large enough that one finger lands on top of a part ``half_width`` wide."""
    landing = 0.035 - half_width
    magnitude = float(rng.uniform(landing + 0.004, landing + 0.010))
    return magnitude if rng.random() < 0.5 else -magnitude


def _mild_bias(rng: np.random.Generator) -> float:
    return float(rng.uniform(-0.004, 0.004))


def _corridor_gate(rng, target, goal, *, height=0.30, blocking=True) -> dict[str, Any]:
    """A tall, wide sliding door across the carry corridor (perpendicular to it), opening sideways."""
    t = np.asarray(target, dtype=float)[:2]
    g = np.asarray(goal, dtype=float)[:2]
    mid = t + 0.55 * (g - t)
    u = (g - t) / max(float(np.linalg.norm(g - t)), 1e-9)
    if abs(u[0]) >= abs(u[1]):
        halfsize, axis = (0.018, 0.24, height / 2), (0.0, 1.0, 0.0)
    else:
        halfsize, axis = (0.24, 0.018, height / 2), (1.0, 0.0, 0.0)
    gate = _gate((mid[0], mid[1], TABLE_Z + height / 2 + 0.002), halfsize, rng, open_axis=axis)
    gate["open_dist"] = float(rng.uniform(0.52, 0.58))
    return gate


def _build_bin_pick_jam(rng, mode, infeasible_kind) -> dict[str, Any]:
    cx, cy = 0.30 + rng.uniform(-0.02, 0.02), rng.uniform(-0.03, 0.03)
    tx, ty = cx + rng.uniform(-0.015, 0.015), cy + rng.uniform(-0.015, 0.015)
    halfsize = (0.026, float(rng.uniform(0.020, 0.024)), 0.024)
    spec = _free_box(rng, tx, ty, halfsize)
    goal = (float(rng.uniform(0.58, 0.64)), float(rng.uniform(-0.22, -0.12)), spec["target_pos"][2])
    spec["goal_pos"] = goal
    spec["goal_tolerance"] = 0.05
    tall = mode == "tall_walls"
    wall_h = float(rng.uniform(0.135, 0.175)) if tall else float(rng.uniform(0.045, 0.070))
    inner_x, inner_y, t = 0.135, 0.135, 0.010
    z = TABLE_Z + wall_h / 2
    obstacles = [
        _obstacle((cx, cy - inner_y - t, z), (inner_x + 2 * t, t, wall_h / 2)),
        _obstacle((cx, cy + inner_y + t, z), (inner_x + 2 * t, t, wall_h / 2)),
        _obstacle((cx - inner_x - t, cy, z), (t, inner_y, wall_h / 2)),
        _obstacle((cx + inner_x + t, cy, z), (t, inner_y, wall_h / 2)),
    ]
    spec["grasp_bias"] = _mild_bias(rng)
    if mode == "shallow_offset":
        spec["grasp_bias"] = _offset_bias(rng, halfsize[1])
    elif mode == "shallow_glitch":
        spec["glitch"] = True
    elif mode == "shallow_clutter":
        side = 1.0 if rng.random() < 0.5 else -1.0
        clutter_half = (0.022, 0.016, 0.022)
        cy_clutter = ty + side * (halfsize[1] + clutter_half[1] + float(rng.uniform(0.004, 0.008)))
        obstacles.append(_box_on_table(tx + rng.uniform(-0.006, 0.006), cy_clutter, clutter_half, kind="movable", mass=0.06))
    elif mode == "shallow_gate":
        spec["gate"] = _corridor_gate(rng, (tx, ty), goal)
    spec["obstacles"] = obstacles
    return spec


def _build_peg(rng, mode, infeasible_kind) -> dict[str, Any]:
    radius, half_len = 0.013, 0.060
    tx, ty = 0.30 + rng.uniform(-0.02, 0.02), 0.06 + rng.uniform(-0.03, 0.03)
    goal_xy = (0.52 + rng.uniform(-0.02, 0.02), 0.16 + rng.uniform(-0.03, 0.03))
    spec = {
        "joint": "free",
        "shape": "peg",
        "target_pos": (float(tx), float(ty), TABLE_Z + half_len + 0.0005),
        "target_halfsize": (radius, radius, half_len),
        "target_mass": float(rng.uniform(0.06, 0.09)),
        "target_friction": float(rng.uniform(0.6, 0.9)),
        "goal_pos": (float(goal_xy[0]), float(goal_xy[1]), TABLE_Z + half_len + 0.0005),
        "goal_tolerance": 0.012,
        "grasp_bias": _mild_bias(rng) * 0.5,
    }
    clearance = float(rng.uniform(0.0025, 0.0040))
    obstacles = _funnel(goal_xy, radius + clearance)
    if mode == "funnel_bias":
        angle = float(rng.uniform(0, 2 * math.pi))
        magnitude = float(rng.uniform(0.009, 0.016))
        spec["goal_bias"] = (magnitude * math.cos(angle), magnitude * math.sin(angle))
    elif mode == "tall_fixture":
        height = float(rng.uniform(0.19, 0.23))
        mid = (np.asarray((tx, ty)) + np.asarray(goal_xy)) / 2
        obstacles.append(_box_on_table(mid[0], mid[1], (0.012, 0.16, height / 2)))
    elif mode == "glitch":
        spec["glitch"] = True
    elif mode == "gate":
        spec["gate"] = _corridor_gate(rng, (tx, ty), goal_xy)
    elif mode == "movable_tall_path":
        mid = np.asarray((tx, ty)) + 0.5 * (np.asarray(goal_xy) - np.asarray((tx, ty)))
        obstacles.append(_box_on_table(mid[0], mid[1], (0.03, 0.045, 0.11), kind="movable", mass=0.12))
    spec["obstacles"] = obstacles
    return spec


def _funnel(goal_xy, opening_half: float) -> list[dict[str, Any]]:
    """Four inclined plates whose lower edges leave a square opening of ``opening_half`` around the goal."""
    gx, gy = goal_xy
    tilt = 0.62  # radians from vertical
    plate_half_len = 0.032
    thickness = 0.003
    bottom_z = TABLE_Z + 0.030
    center_offset = opening_half + thickness + plate_half_len * math.sin(tilt)
    center_z = bottom_z + plate_half_len * math.cos(tilt)
    span = opening_half + 2 * plate_half_len * math.sin(tilt) + 0.004
    return [
        _obstacle((gx + center_offset, gy, center_z), (thickness, span, plate_half_len), euler=(0.0, -tilt, 0.0)),
        _obstacle((gx - center_offset, gy, center_z), (thickness, span, plate_half_len), euler=(0.0, tilt, 0.0)),
        _obstacle((gx, gy + center_offset, center_z), (span, thickness, plate_half_len), euler=(tilt, 0.0, 0.0)),
        _obstacle((gx, gy - center_offset, center_z), (span, thickness, plate_half_len), euler=(-tilt, 0.0, 0.0)),
    ]


def _build_block_unstack(rng, mode, infeasible_kind) -> dict[str, Any]:
    sx, sy = 0.36 + rng.uniform(-0.03, 0.03), 0.10 + rng.uniform(-0.03, 0.03)
    base_half = (0.05, 0.05, 0.03)
    obstacles = [_box_on_table(sx, sy, base_half)]
    halfsize = (0.025, float(rng.uniform(0.020, 0.024)), 0.022)
    spec = _free_box(rng, sx + rng.uniform(-0.01, 0.01), sy + rng.uniform(-0.01, 0.01), halfsize, z_base=TABLE_Z + 2 * base_half[2])
    goal = (float(rng.uniform(0.50, 0.58)), float(rng.uniform(-0.20, -0.10)), TABLE_Z + halfsize[2] + 0.0005)
    spec["goal_pos"] = goal
    spec["goal_tolerance"] = 0.05
    spec["grasp_bias"] = _mild_bias(rng)
    tx, ty, _ = spec["target_pos"]
    if mode == "offset":
        spec["grasp_bias"] = _offset_bias(rng, halfsize[1])
    elif mode == "glitch":
        spec["glitch"] = True
    elif mode == "goal_clutter":
        obstacles.append(_box_on_table(goal[0] + rng.uniform(-0.01, 0.01), goal[1] + rng.uniform(-0.01, 0.01), (0.03, 0.03, 0.03), kind="movable", mass=0.35))
    elif mode == "gate":
        spec["gate"] = _corridor_gate(rng, (tx, ty), goal)
    elif mode == "tall_movable_path":
        mid = np.asarray((tx, ty)) + 0.55 * (np.asarray(goal[:2]) - np.asarray((tx, ty)))
        obstacles.append(_box_on_table(mid[0], mid[1], (0.03, 0.045, 0.095), kind="movable", mass=0.10))
    spec["obstacles"] = obstacles
    return spec


def _build_barrier(rng, mode, infeasible_kind) -> dict[str, Any]:
    tx, ty = 0.24 + rng.uniform(-0.02, 0.02), rng.uniform(-0.04, 0.04)
    halfsize = (0.025, float(rng.uniform(0.020, 0.024)), 0.024)
    spec = _free_box(rng, tx, ty, halfsize)
    goal = (float(rng.uniform(0.62, 0.68)), float(rng.uniform(-0.05, 0.05)), spec["target_pos"][2])
    spec["goal_pos"] = goal
    spec["goal_tolerance"] = 0.05
    spec["grasp_bias"] = _mild_bias(rng)
    wall_x = 0.45 + rng.uniform(-0.02, 0.02)
    obstacles: list[dict[str, Any]] = []
    if mode == "tall_wall":
        height = float(rng.uniform(0.15, 0.20))
        obstacles.append(_box_on_table(wall_x, 0.0, (0.015, 0.58, height / 2)))
    elif mode == "beam_over_wall":
        height = float(rng.uniform(0.13, 0.16))
        wall_half_y = float(rng.uniform(0.08, 0.11))
        wall_y = float(rng.uniform(-0.02, 0.02))
        obstacles.append(_box_on_table(wall_x, wall_y, (0.015, wall_half_y, height / 2)))
        beam_bottom = TABLE_Z + height + float(rng.uniform(0.07, 0.085))
        obstacles.append(_obstacle((wall_x, wall_y, beam_bottom + 0.03), (0.13, wall_half_y + 0.02, 0.03)))
    elif mode in ("low_wall_glitch", "low_wall_gate"):
        height = float(rng.uniform(0.04, 0.06))
        obstacles.append(_box_on_table(wall_x, 0.0, (0.015, 0.30, height / 2)))
        if mode == "low_wall_glitch":
            spec["glitch"] = True
        else:
            spec["gate"] = _corridor_gate(rng, (wall_x - 0.25, ty), (wall_x + 0.11, ty))
    elif mode == "movable_tall_path":
        obstacles.append(_box_on_table(wall_x, ty * 0.5 + goal[1] * 0.5, (0.03, 0.05, 0.095), kind="movable", mass=0.10))
    spec["obstacles"] = obstacles
    return spec


def _build_shelf(rng, mode, infeasible_kind) -> dict[str, Any]:
    tx, ty = 0.26 + rng.uniform(-0.02, 0.02), -0.08 + rng.uniform(-0.03, 0.03)
    tower_half = (0.022, 0.022, 0.060)
    shelf_top = TABLE_Z + 0.04
    shelf_x, shelf_y = 0.56 + rng.uniform(-0.02, 0.02), 0.10 + rng.uniform(-0.03, 0.03)
    spec = {
        "joint": "free",
        "shape": "tower",
        "target_pos": (float(tx), float(ty), TABLE_Z + tower_half[2] + 0.0005),
        "target_halfsize": tower_half,
        "target_mass": float(rng.uniform(0.12, 0.18)),
        "target_friction": float(rng.uniform(0.8, 1.2)),
        "goal_pos": (float(shelf_x - 0.02), float(shelf_y), shelf_top + tower_half[2] + 0.0005),
        "goal_tolerance": 0.05,
        "grasp_bias": _mild_bias(rng),
    }
    obstacles = [_obstacle((shelf_x, shelf_y, TABLE_Z + 0.02), (0.11, 0.13, 0.02))]
    gx, gy, _ = spec["goal_pos"]
    if mode in ("shelf_lip", "lip_and_upper_shelf"):
        lip_height = float(rng.uniform(0.15, 0.19))
        lip_half_y = 0.13 if mode == "shelf_lip" else float(rng.uniform(0.06, 0.08))
        lip_y = shelf_y if mode == "shelf_lip" else gy
        obstacles.append(_obstacle((shelf_x - 0.115, lip_y, shelf_top + lip_height / 2), (0.006, lip_half_y, lip_height / 2)))
        if mode == "shelf_lip":
            # Side fences make the front lip a three-sided enclosure: only a high approach clears it.
            for side in (-1.0, 1.0):
                obstacles.append(_obstacle((shelf_x, shelf_y + side * 0.125, shelf_top + lip_height / 2), (0.11, 0.006, lip_height / 2)))
        else:
            upper_bottom = shelf_top + lip_height + float(rng.uniform(0.07, 0.085))
            obstacles.append(_obstacle((shelf_x - 0.06, lip_y, upper_bottom + 0.02), (0.08, lip_half_y + 0.02, 0.02)))
    elif mode == "goal_clutter":
        obstacles.append(_obstacle((gx, gy, shelf_top + 0.03), (0.028, 0.028, 0.03), kind="movable", mass=0.35))
    elif mode == "glitch":
        spec["glitch"] = True
    elif mode == "offset":
        spec["grasp_bias"] = _offset_bias(rng, tower_half[1])
    elif mode == "gate":
        spec["gate"] = _corridor_gate(rng, (tx, ty), (gx, gy))
    spec["obstacles"] = obstacles
    return spec


def _build_drawer(rng, mode, infeasible_kind) -> dict[str, Any]:
    front_x = 0.43 + rng.uniform(-0.03, 0.03)
    dy = float(rng.uniform(-0.06, 0.06))
    handle_z = TABLE_Z + 0.085 + rng.uniform(-0.01, 0.01)
    spec = {
        "joint": "slide",
        "shape": "drawer",
        "target_pos": (float(front_x), dy, float(handle_z)),
        "goal_pos": (float(front_x - 0.14), dy, float(handle_z)),
        "target_halfsize": (0.02, 0.022, 0.008),
        "target_mass": float(rng.uniform(0.6, 1.0)),
        "joint_axis": (-1.0, 0.0, 0.0),
        "joint_damping": float(rng.uniform(3.0, 8.0)),
        "joint_frictionloss": float(rng.uniform(0.5, 1.5)),
        "joint_range": (0.0, 0.20),
        "success_threshold": 0.12,
        "full_motion": 0.165,
        "grasp_bias": _mild_bias(rng),
    }
    obstacles: list[dict[str, Any]] = []
    if mode == "viscous":
        spec["joint_damping"] = float(rng.uniform(180.0, 280.0))
    elif mode == "tab_offset":
        spec["grasp_bias"] = _offset_bias(rng, 0.022)
    elif mode == "wedged_box":
        box_half = (0.030, 0.050, 0.030)
        box_x = front_x - 0.03 - box_half[0] - 0.012
        obstacles.append(_box_on_table(box_x, dy + rng.uniform(-0.02, 0.02), box_half, kind="movable", mass=0.40, friction=0.6))
        obstacles.append(_box_on_table(box_x - box_half[0] - 0.008, dy, (0.006, 0.075, 0.005)))
    elif mode == "gate":
        spec["gate"] = _gate((front_x - 0.112, dy, TABLE_Z + 0.064), (0.012, 0.13, 0.06), rng)
        spec["gate"]["open_dist"] = float(rng.uniform(0.34, 0.38))
    elif mode == "glitch":
        spec["glitch"] = True
    spec["obstacles"] = obstacles
    return spec


def _build_lid(rng, mode, infeasible_kind) -> dict[str, Any]:
    hinge_x = 0.50 + rng.uniform(-0.03, 0.03)
    hy = float(rng.uniform(-0.08, 0.08))
    hinge_z = TABLE_Z + 0.09
    spec = {
        "joint": "hinge",
        "shape": "lid",
        "target_pos": (float(hinge_x), hy, float(hinge_z)),
        "goal_pos": (float(hinge_x), hy, float(hinge_z)),
        "target_halfsize": (0.09, 0.10, 0.008),
        "target_mass": float(rng.uniform(0.18, 0.30)),
        "joint_axis": (0.0, 1.0, 0.0),
        "joint_damping": float(rng.uniform(0.05, 0.15)),
        "joint_frictionloss": float(rng.uniform(0.02, 0.06)),
        "joint_range": (0.0, 1.6),
        "success_threshold": 0.55,
        "full_motion": 0.78,
        "grasp_bias": _mild_bias(rng),
    }
    obstacles: list[dict[str, Any]] = []
    if mode == "viscous":
        spec["joint_damping"] = float(rng.uniform(6.0, 9.0))
    elif mode == "tab_offset":
        spec["grasp_bias"] = _offset_bias(rng, 0.022)
    elif mode == "weight_on_lid":
        obstacles.append(_obstacle((hinge_x - float(rng.uniform(0.15, 0.16)), hy + rng.uniform(-0.03, 0.03), hinge_z + 0.008 + 0.035), (0.035, 0.035, 0.035), kind="movable", mass=float(rng.uniform(3.4, 3.8)), friction=0.12))
    elif mode == "gate":
        spec["gate"] = _gate((hinge_x - 0.11, hy, hinge_z + 0.075), (0.06, 0.12, 0.010), rng)
    elif mode == "glitch":
        spec["glitch"] = True
    spec["obstacles"] = obstacles
    return spec


def _build_tether(rng, mode, infeasible_kind) -> dict[str, Any]:
    """A part tied to a floor eyelet beside it. Taut modes put the goal near the tether's horizontal reach, so a
    standard lift-and-carry over-stretches it while a shallow drag reaches the goal."""
    halfsize = (0.025, float(rng.uniform(0.020, 0.024)), 0.024)
    tx, ty = 0.30 + rng.uniform(-0.03, 0.03), -0.04 + rng.uniform(-0.04, 0.04)
    direction = float(rng.uniform(-0.6, 0.6))
    away = np.array((math.cos(direction), math.sin(direction)))
    anchor_xy = np.array((tx, ty)) - away * 0.062
    taut = mode == "taut"
    length = float(rng.uniform(0.17, 0.21)) if taut else float(rng.uniform(0.26, 0.30))
    goal_radius = length - float(rng.uniform(0.006, 0.012)) if taut else float(rng.uniform(0.14, 0.18))
    bend = float(rng.uniform(-0.5, 0.5))
    goal_dir = np.array((math.cos(direction + bend), math.sin(direction + bend)))
    goal_xy = anchor_xy + goal_dir * goal_radius
    spec = _free_box(rng, tx, ty, halfsize)
    spec["goal_pos"] = (float(goal_xy[0]), float(goal_xy[1]), spec["target_pos"][2])
    spec["goal_tolerance"] = 0.05
    spec["grasp_bias"] = _mild_bias(rng)
    spec["tether"] = {"anchor": (float(anchor_xy[0]), float(anchor_xy[1]), TABLE_Z + 0.004), "length": length}
    obstacles = [_box_on_table(anchor_xy[0], anchor_xy[1], (0.006, 0.006, 0.004), anchor=True)]
    if mode == "slack_glitch":
        spec["glitch"] = True
    elif mode == "slack_offset":
        spec["grasp_bias"] = _offset_bias(rng, halfsize[1])
    elif mode == "slack_gate":
        spec["gate"] = _corridor_gate(rng, (tx, ty), goal_xy)
    elif mode == "slack_clutter_goal":
        obstacles.append(_box_on_table(goal_xy[0], goal_xy[1], (0.028, 0.028, 0.03), kind="movable", mass=0.35))
    spec["obstacles"] = obstacles
    return spec


def _build_dual_corridor(rng, mode, infeasible_kind) -> dict[str, Any]:
    tx, ty = 0.22 + rng.uniform(-0.02, 0.02), rng.uniform(-0.05, 0.05)
    halfsize = (0.025, float(rng.uniform(0.020, 0.024)), 0.024)
    spec = _free_box(rng, tx, ty, halfsize)
    goal = (float(rng.uniform(0.66, 0.70)), float(rng.uniform(-0.06, 0.06)), spec["target_pos"][2])
    spec["goal_pos"] = goal
    spec["goal_tolerance"] = 0.05
    spec["grasp_bias"] = _mild_bias(rng)
    x1, x2 = 0.36 + rng.uniform(-0.01, 0.01), 0.53 + rng.uniform(-0.01, 0.01)
    obstacles: list[dict[str, Any]] = []
    low = float(rng.uniform(0.04, 0.06))
    if mode == "two_tall_walls":
        for x in (x1, x2):
            obstacles.append(_box_on_table(x, 0.0, (0.012, 0.58, float(rng.uniform(0.07, 0.095)))))
    elif mode == "wall_and_beam":
        height = float(rng.uniform(0.13, 0.15))
        obstacles.append(_box_on_table(x1, 0.0, (0.012, 0.09, low / 2)))
        obstacles.append(_box_on_table(x2, 0.0, (0.012, 0.09, height / 2)))
        beam_bottom = TABLE_Z + height + float(rng.uniform(0.07, 0.085))
        obstacles.append(_obstacle(((x1 + x2) / 2, 0.0, beam_bottom + 0.03), (0.16, 0.11, 0.03)))
    elif mode == "low_wall_movable_tall":
        obstacles.append(_box_on_table(x1, 0.0, (0.012, 0.30, low / 2)))
        obstacles.append(_box_on_table(x2, (ty + goal[1]) / 2, (0.03, 0.05, 0.095), kind="movable", mass=0.10))
    elif mode == "low_wall_gate":
        obstacles.append(_box_on_table(x1, 0.0, (0.012, 0.30, low / 2)))
        spec["gate"] = _corridor_gate(rng, (x2 - 0.40, ty), (x2 + 0.10, ty))
    else:
        for x in (x1, x2):
            obstacles.append(_box_on_table(x, 0.0, (0.012, 0.30, low / 2)))
        if mode == "two_low_walls_offset":
            spec["grasp_bias"] = _offset_bias(rng, halfsize[1])
        else:
            spec["glitch"] = True
    spec["obstacles"] = obstacles
    return spec


def _build_knob(rng, mode, infeasible_kind) -> dict[str, Any]:
    kx, ky = 0.40 + rng.uniform(-0.04, 0.04), rng.uniform(-0.08, 0.08)
    kz = TABLE_Z + 0.08
    spec = {
        "joint": "hinge",
        "shape": "knob",
        "target_pos": (float(kx), float(ky), float(kz)),
        "goal_pos": (float(kx), float(ky), float(kz)),
        "target_halfsize": (0.035, 0.035, 0.02),
        "target_mass": float(rng.uniform(0.12, 0.2)),
        "joint_axis": (0.0, 0.0, 1.0),
        "joint_damping": float(rng.uniform(0.02, 0.06)),
        "joint_frictionloss": float(rng.uniform(0.005, 0.02)),
        "joint_range": (0.0, 1.5),
        "success_threshold": 0.55,
        "full_motion": 0.78,
        "grasp_bias": _mild_bias(rng),
    }
    obstacles: list[dict[str, Any]] = []
    if mode == "viscous":
        spec["joint_damping"] = float(rng.uniform(3.0, 4.5))
    elif mode == "fin_offset":
        spec["grasp_bias"] = _offset_bias(rng, 0.022)
    elif mode == "glitch":
        spec["glitch"] = True
    elif mode == "gate":
        spec["gate"] = _gate((kx + 0.06, ky + 0.07, kz), (0.04, 0.012, 0.03), rng, open_axis=(1.0, 0.0, 0.0))
    elif mode == "movable_in_arc":
        obstacles.append(_obstacle((kx + 0.055, ky + 0.075, kz - 0.005), (0.022, 0.018, 0.03), kind="movable", mass=0.35))
        obstacles.append(_box_on_table(kx + 0.055, ky + 0.075, (0.03, 0.03, (kz - 0.035 - TABLE_Z) / 2)))
    spec["obstacles"] = obstacles
    return spec


def _build_sort(rng, mode, infeasible_kind) -> dict[str, Any]:
    tx, ty = 0.26 + rng.uniform(-0.02, 0.02), 0.12 + rng.uniform(-0.03, 0.03)
    halfsize = (0.025, float(rng.uniform(0.020, 0.024)), 0.024)
    spec = _free_box(rng, tx, ty, halfsize)
    gx, gy = 0.60 + rng.uniform(-0.02, 0.02), -0.14 + rng.uniform(-0.03, 0.03)
    spec["goal_pos"] = (float(gx), float(gy), spec["target_pos"][2])
    spec["goal_tolerance"] = 0.05
    spec["grasp_bias"] = _mild_bias(rng)
    tall = mode == "tall_sort_bin"
    wall_h = float(rng.uniform(0.14, 0.17)) if tall else float(rng.uniform(0.04, 0.055))
    inner, t = 0.07, 0.008
    z = TABLE_Z + wall_h / 2
    obstacles = [] if mode == "occupied_slot" else [
        _obstacle((gx, gy - inner - t, z), (inner + 2 * t, t, wall_h / 2)),
        _obstacle((gx, gy + inner + t, z), (inner + 2 * t, t, wall_h / 2)),
        _obstacle((gx - inner - t, gy, z), (t, inner, wall_h / 2)),
        _obstacle((gx + inner + t, gy, z), (t, inner, wall_h / 2)),
    ]
    if mode == "occupied_slot":
        obstacles.append(_box_on_table(gx, gy, (0.026, 0.026, 0.026), kind="movable", mass=0.35))
    elif mode == "glitch":
        spec["glitch"] = True
    elif mode == "offset":
        spec["grasp_bias"] = _offset_bias(rng, halfsize[1])
    elif mode == "conveyor_gate":
        spec["gate"] = _corridor_gate(rng, (tx, ty), (gx, gy))
    elif mode == "bin_under_beam":
        mid = (np.asarray((tx, ty)) + np.asarray((gx, gy))) / 2
        obstacles.append(_box_on_table(mid[0], mid[1], (0.10, 0.012, 0.075)))
        obstacles.append(_obstacle((mid[0], mid[1], TABLE_Z + 0.15 + 0.08 + 0.03), (0.12, 0.10, 0.03)))
    spec["obstacles"] = obstacles
    return spec


def _build_fragile(rng, mode, infeasible_kind) -> dict[str, Any]:
    tx, ty = 0.34 + rng.uniform(-0.02, 0.02), 0.10 + rng.uniform(-0.03, 0.03)
    halfsize = (0.025, float(rng.uniform(0.020, 0.024)), 0.024)
    spec = _free_box(rng, tx, ty, halfsize)
    goal = (float(rng.uniform(0.56, 0.62)), float(rng.uniform(-0.20, -0.12)), spec["target_pos"][2])
    spec["goal_pos"] = goal
    spec["goal_tolerance"] = 0.05
    spec["grasp_bias"] = _mild_bias(rng)
    obstacles: list[dict[str, Any]] = []
    # A light stack of fragile blocks always stands behind the target; some modes put one in the finger lane.
    for level in range(3):
        obstacles.append(_obstacle((tx - 0.078, ty, TABLE_Z + 0.0185 + level * 0.0365), (0.018, 0.03, 0.018), kind="movable", mass=0.012, fragile=True))
    if mode == "fragile_beside":
        side = 1.0 if rng.random() < 0.5 else -1.0
        for level in range(2):
            obstacles.append(_obstacle((tx + rng.uniform(-0.004, 0.004), ty + side * (halfsize[1] + 0.034), TABLE_Z + 0.03 + level * 0.06), (0.012, 0.010, 0.03), kind="movable", mass=0.010, fragile=True))
    elif mode == "offset":
        spec["grasp_bias"] = _offset_bias(rng, halfsize[1])
    elif mode == "movable_blocker":
        obstacles.append(_box_on_table(goal[0], goal[1], (0.03, 0.03, 0.03), kind="movable", mass=0.35))
    elif mode == "glitch":
        spec["glitch"] = True
    elif mode == "gate":
        spec["gate"] = _corridor_gate(rng, (tx, ty), goal)
    elif mode == "tall_fragile_wall":
        mid = np.asarray((tx, ty)) + 0.6 * (np.asarray(goal[:2]) - np.asarray((tx, ty)))
        obstacles.append(_box_on_table(mid[0], mid[1], (0.015, 0.20, 0.08)))
    spec["obstacles"] = obstacles
    return spec


_BUILDERS = {
    "bin_pick_jam": _build_bin_pick_jam,
    "peg_insertion_misaligned": _build_peg,
    "block_unstack_slip": _build_block_unstack,
    "barrier_reach_transfer": _build_barrier,
    "shelf_place_tipover": _build_shelf,
    "drawer_pull_obstructed": _build_drawer,
    "hinged_lid_open": _build_lid,
    "tethered_cable_pull": _build_tether,
    "dual_obstacle_corridor": _build_dual_corridor,
    "knob_cap_rotation": _build_knob,
    "multistage_sort_reorient": _build_sort,
    "fragile_stack_extract": _build_fragile,
}


# ----------------------------------------------------------------------------------------------------------------------
# MJCF
# ----------------------------------------------------------------------------------------------------------------------

ARM_BODY_XML = '''    <body name="robot_base" pos="-0.18 0 0.56">
      <geom name="base_pedestal" type="cylinder" pos="0 0 0.065" size="0.082 0.065" rgba="0.14 0.16 0.18 1" contype="0" conaffinity="0"/>
      <body name="link1" pos="0 0 0.12" gravcomp="1">
        <joint name="j1" type="hinge" axis="0 0 1" range="-2.9 2.9"/>
        <geom type="cylinder" pos="0 0 0.035" size="0.055 0.045" rgba="0.17 0.19 0.21 1" contype="0" conaffinity="0"/>
        <body name="link2" gravcomp="1">
          <joint name="j2" type="hinge" axis="0 1 0" range="-3.05 3.05"/>
          <geom name="upper_arm" type="capsule" fromto="0 0 0 0.35 0 0" size="0.034" mass="0.42" rgba="0.16 0.18 0.20 1" contype="0" conaffinity="0"/>
          <body name="link3" pos="0.35 0 0" gravcomp="1">
            <joint name="j3" type="hinge" axis="0 1 0" range="-3.05 3.05"/>
            <geom name="forearm" type="capsule" fromto="0 0 0 0.30 0 0" size="0.029" mass="0.30" rgba="0.20 0.22 0.24 1" contype="0" conaffinity="0"/>
            <body name="link4" pos="0.30 0 0" gravcomp="1">
              <joint name="j4" type="hinge" axis="1 0 0" range="-2.8 2.8"/>
              <geom type="capsule" fromto="0 0 0 0.13 0 0" size="0.024" mass="0.12" rgba="0.15 0.17 0.19 1" contype="0" conaffinity="0"/>
              <body name="link5" pos="0.13 0 0" gravcomp="1">
                <joint name="j5" type="hinge" axis="0 1 0" range="-2.2 2.2"/>
                <geom type="capsule" fromto="0 0 0 0.10 0 0" size="0.021" mass="0.08" rgba="0.17 0.19 0.21 1" contype="0" conaffinity="0"/>
                <body name="link6" pos="0.10 0 0" gravcomp="1">
                  <joint name="j6" type="hinge" axis="1 0 0" range="-3.0 3.0"/>
                  <body name="palm" pos="0.08 0 0" gravcomp="1">
                    <geom name="palm_geom" type="box" pos="0.018 0 0" size="0.037 0.043 0.026" mass="0.16" rgba="0.12 0.14 0.16 1" contype="0" conaffinity="0"/>
                    <site name="ee" pos="0.05 0 0"/>
                    <body name="left_finger" pos="0.025 0.044 0" gravcomp="1">
                      <joint name="finger_left" type="slide" axis="0 -1 0" range="0 0.031" damping="1.5"/>
                      <geom name="finger_left_geom" type="box" pos="0.018 0 0" size="0.040 0.009 0.020" mass="0.04" rgba="0.12 0.14 0.16 1" friction="1.6 0.1 0.02"/>
                    </body>
                    <body name="right_finger" pos="0.025 -0.044 0" gravcomp="1">
                      <joint name="finger_right" type="slide" axis="0 1 0" range="0 0.031" damping="1.5"/>
                      <geom name="finger_right_geom" type="box" pos="0.018 0 0" size="0.040 0.009 0.020" mass="0.04" rgba="0.12 0.14 0.16 1" friction="1.6 0.1 0.02"/>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
'''
ARM_JOINTS = ("j1", "j2", "j3", "j4", "j5", "j6")
ARM_KP = (420.0, 420.0, 340.0, 180.0, 150.0, 120.0)
ARM_KV_RATIO = 0.05
GRIP_FORCE_N = 16.0


def _fmt(values: Any) -> str:
    return " ".join(f"{float(v):.5f}" for v in values)


def _euler_attr(item: dict[str, Any]) -> str:
    euler = item.get("euler")
    return f' euler="{_fmt(euler)}"' if euler else ""


def build_mjcf(scenario: Scenario) -> str:
    """Build a self-contained MJCF model using only procedural geometry."""
    gx, gy, gz = scenario.goal_pos
    xml = f'''<mujoco model="unblocksim_v3">
  <compiler angle="radian" autolimits="true" coordinate="local" inertiafromgeom="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" iterations="30" tolerance="1e-9" cone="elliptic"/>
  <size nconmax="400" njmax="1600"/>
  <custom>
    <numeric name="gate_open_time" data="1000000"/>
  </custom>
  <visual>
    <headlight diffuse="0.55 0.55 0.55" ambient="0.32 0.32 0.32" specular="0.15 0.15 0.15"/>
    <rgba haze="0.92 0.94 0.96 1"/>
    <global offwidth="1920" offheight="1080" azimuth="135" elevation="-24"/>
  </visual>
  <default>
    <joint limited="true" damping="1.2" armature="0.02"/>
    <geom friction="1.0 0.02 0.002" condim="4" solref="0.006 1" solimp="0.92 0.98 0.002"/>
    <site size="0.006" rgba="0.1 0.85 0.95 1"/>
  </default>
  <worldbody>
    <light name="key" pos="0.0 -0.6 2.2" dir="0.0 0.2 -1" directional="true" diffuse="0.82 0.82 0.82" specular="0.24 0.24 0.24"/>
    <light name="fill" pos="-0.8 0.9 1.8" dir="0.2 -0.1 -1" directional="true" diffuse="0.42 0.46 0.52" specular="0.08 0.08 0.08"/>
    <camera name="overview" pos="0.95 -1.45 1.45" xyaxes="0.83 0.56 0 -0.31 0.47 0.83" fovy="42"/>
    <geom name="floor" type="plane" pos="0 0 0.0" size="3 3 0.1" rgba="0.82 0.84 0.86 1"/>
    <geom name="table" type="box" pos="0.18 0 0.515" size="0.72 0.62 0.045" rgba="0.76 0.78 0.80 1"/>
{ARM_BODY_XML}    <geom name="goal_marker" type="cylinder" pos="{gx:.5f} {gy:.5f} {TABLE_Z + 0.0006:.5f}" size="0.03 0.0005" rgba="0.18 0.72 0.43 0.6" contype="0" conaffinity="0"/>
'''
    xml += _target_xml(scenario)
    for item in scenario.obstacles:
        name = str(item["name"])
        sx, sy, sz = item["halfsize"]
        color = "0.92 0.90 0.55 1" if item.get("fragile") else "0.96 0.65 0.18 1" if item["kind"] == "movable" else "0.34 0.37 0.40 1"
        friction = float(item.get("friction", 1.0))
        if item["kind"] == "movable":
            xml += f'''    <body name="{name}" pos="{_fmt(item['pos'])}"{_euler_attr(item)}>
      <freejoint name="{name}_free"/>
      <geom name="{name}_geom" type="box" size="{sx:.5f} {sy:.5f} {sz:.5f}" mass="{float(item['mass']):.4f}" friction="{friction:.3f} 0.02 0.002" rgba="{color}"/>
    </body>
'''
        else:
            xml += f'''    <geom name="{name}_geom" type="box" pos="{_fmt(item['pos'])}"{_euler_attr(item)} size="{sx:.5f} {sy:.5f} {sz:.5f}" friction="{friction:.3f} 0.02 0.002" rgba="{color}"/>
'''
        if item.get("anchor"):
            ax, ay, az = scenario.tether["anchor"] if scenario.tether else item["pos"]
            xml += f'    <site name="tether_anchor" pos="{ax:.5f} {ay:.5f} {az:.5f}"/>\n'
    if scenario.gate is not None:
        gate = scenario.gate
        hx, hy, hz = gate["halfsize"]
        xml += f'''    <body name="gate" pos="{_fmt(gate['pos'])}">
      <joint name="gate_slide" type="slide" axis="{_fmt(gate['open_axis'])}" range="-0.05 {gate['open_dist'] + 0.05:.4f}" damping="25"/>
      <geom name="gate_geom" type="box" size="{hx:.5f} {hy:.5f} {hz:.5f}" mass="1.2" rgba="0.42 0.44 0.80 1"/>
    </body>
'''
    if scenario.infeasible_kind == "welded" and scenario.joint == "free":
        tx, ty, tz = scenario.target_pos
        xml += f'''    <body name="weld_anchor" pos="{tx:.5f} {ty:.5f} {tz:.5f}"><geom type="sphere" size="0.004" mass="0.01" contype="0" conaffinity="0" rgba="0 0 0 0"/></body>
'''
    xml += "  </worldbody>\n"
    if scenario.tether is not None:
        xml += f'''  <tendon>
    <spatial name="tether" limited="true" range="0 {scenario.tether['length']:.5f}" width="0.002" rgba="0.2 0.2 0.2 1" solreflimit="0.004 1">
      <site site="tether_anchor"/>
      <site site="tether_target"/>
    </spatial>
  </tendon>
'''
    # The two jaws are coupled like a single-motor parallel gripper, so a grasp is rigid along the closing axis.
    xml += '  <equality>\n    <joint name="finger_coupling" joint1="finger_left" joint2="finger_right" polycoef="0 1 0 0 0" solref="0.004 1"/>\n'
    if scenario.infeasible_kind == "welded" and scenario.joint == "free":
        k, b = scenario.weld_solref
        xml += f'    <weld name="target_weld" body1="target" body2="weld_anchor" solref="{k:.2f} {b:.2f}" solimp="0.95 0.99 0.001"/>\n'
    xml += "  </equality>\n"
    xml += "  <actuator>\n"
    for name, gain in zip(ARM_JOINTS, ARM_KP, strict=True):
        xml += f'    <position name="act_{name}" joint="{name}" kp="{gain}" kv="{gain * ARM_KV_RATIO:.2f}" ctrlrange="-3.1 3.1" forcerange="-26 26"/>\n'
    xml += f'''    <position name="act_finger_left" joint="finger_left" kp="1500" kv="8" ctrlrange="0 0.031" forcerange="-{GRIP_FORCE_N} {GRIP_FORCE_N}"/>
    <position name="act_finger_right" joint="finger_right" kp="1500" kv="8" ctrlrange="0 0.031" forcerange="-{GRIP_FORCE_N} {GRIP_FORCE_N}"/>
'''
    if scenario.gate is not None:
        xml += f'    <position name="gate_act" joint="gate_slide" kp="900" kv="60" ctrlrange="-0.05 {scenario.gate["open_dist"] + 0.05:.4f}" forcerange="-60 60"/>\n'
    xml += "  </actuator>\n</mujoco>\n"
    return xml


def _target_xml(scenario: Scenario) -> str:
    tx, ty, tz = scenario.target_pos
    hx, hy, hz = scenario.target_halfsize
    color = "0.06 0.72 0.88 1"
    friction = f"{scenario.target_friction:.4f} 0.02 0.002"
    joint_attrs = (
        f'damping="{scenario.joint_damping:.4f}" stiffness="{scenario.joint_stiffness:.4f}" '
        f'frictionloss="{scenario.joint_frictionloss:.4f}" range="{scenario.joint_range[0]:.4f} {scenario.joint_range[1]:.4f}" armature="0.01"'
    )
    if scenario.joint == "free":
        if scenario.shape == "peg":
            geometry = f'      <geom name="target_geom" type="cylinder" size="{hx:.5f} {hz:.5f}" mass="{scenario.target_mass:.4f}" friction="{friction}" rgba="{color}"/>\n'
            grasp_z = hz - 0.018
        elif scenario.shape == "tower":
            geometry = (
                f'      <geom name="target_geom" type="box" size="{hx:.5f} {hy:.5f} {hz:.5f}" mass="{scenario.target_mass * 0.5:.4f}" friction="{friction}" rgba="{color}"/>\n'
                f'      <geom name="target_top" type="box" pos="0 0 {hz - 0.016:.5f}" size="{hx - 0.002:.5f} {hy - 0.002:.5f} 0.014" mass="{scenario.target_mass * 0.5:.4f}" friction="{friction}" rgba="0.92 0.57 0.20 1"/>\n'
            )
            grasp_z = 0.0
        else:
            geometry = f'      <geom name="target_geom" type="box" size="{hx:.5f} {hy:.5f} {hz:.5f}" mass="{scenario.target_mass:.4f}" friction="{friction}" rgba="{color}"/>\n'
            grasp_z = 0.006
        tether_site = ""
        if scenario.tether is not None:
            anchor = np.asarray(scenario.tether["anchor"][:2]) - np.asarray((tx, ty))
            direction = anchor / max(float(np.linalg.norm(anchor)), 1e-9)
            tether_site = f'      <site name="tether_target" pos="{direction[0] * hx:.5f} {direction[1] * hx:.5f} {0.0:.5f}"/>\n'
        return f'''    <body name="target" pos="{tx:.5f} {ty:.5f} {tz:.5f}">
      <freejoint name="target_joint"/>
{geometry}      <site name="grasp" pos="0 0 {grasp_z:.5f}"/>
{tether_site}    </body>
'''
    if scenario.joint == "slide":
        # The drawer front faces the robot (-x); the handle tab protrudes toward the robot from the front panel.
        ax = _fmt(scenario.joint_axis)
        return f'''    <body name="cabinet" pos="{tx + 0.13:.5f} {ty:.5f} {TABLE_Z + 0.075:.5f}">
      <geom type="box" size="0.13 0.13 0.075" rgba="0.55 0.57 0.60 0.35" contype="0" conaffinity="0"/>
    </body>
    <body name="target" pos="{tx:.5f} {ty:.5f} {tz:.5f}">
      <joint name="target_joint" type="slide" axis="{ax}" {joint_attrs}/>
      <geom name="target_geom" type="box" pos="{-hx:.5f} 0 0" size="{hx:.5f} {hy:.5f} {hz:.5f}" mass="0.05" rgba="{color}"/>
      <geom name="target_front" type="box" pos="0.010 0 {TABLE_Z + 0.064 - tz:.5f}" size="0.010 0.12 0.050" mass="{scenario.target_mass * 0.4:.4f}" rgba="0.24 0.27 0.30 1"/>
      <geom name="target_tray" type="box" pos="0.12 0 {TABLE_Z + 0.040 - tz:.5f}" size="0.10 0.11 0.035" mass="{scenario.target_mass * 0.6:.4f}" rgba="0.31 0.34 0.37 1" contype="0" conaffinity="0"/>
      <site name="grasp" pos="{-2 * hx + 0.004:.5f} 0 0"/>
    </body>
'''
    # hinge
    axis = np.asarray(scenario.joint_axis, dtype=float)
    ax = _fmt(axis)
    if scenario.shape == "knob":
        mount_top = tz - hz
        return f'''    <geom name="knob_mount" type="box" pos="{tx:.5f} {ty:.5f} {(TABLE_Z + mount_top) / 2:.5f}" size="0.045 0.045 {(mount_top - TABLE_Z) / 2:.5f}" rgba="0.33 0.35 0.37 1"/>
    <body name="target" pos="{tx:.5f} {ty:.5f} {tz:.5f}">
      <joint name="target_joint" type="hinge" axis="{ax}" {joint_attrs}/>
      <geom name="target_geom" type="cylinder" size="{hx:.5f} {hz:.5f}" mass="{scenario.target_mass:.4f}" rgba="{color}"/>
      <geom name="target_fin" type="box" pos="{hx + 0.030:.5f} 0 0.008" size="0.030 0.022 0.008" mass="0.02" rgba="0.02 0.55 0.72 1"/>
      <site name="grasp" pos="{hx + 0.045:.5f} 0 0.008"/>
    </body>
'''
    # Lid: hinge at the back edge (+x), lid extends toward the robot (-x), tab at the front edge.
    base_h = tz - TABLE_Z - 0.010
    return f'''    <geom name="lid_box" type="box" pos="{tx - hx:.5f} {ty:.5f} {TABLE_Z + base_h / 2:.5f}" size="{hx:.5f} {hy:.5f} {base_h / 2:.5f}" rgba="0.40 0.42 0.45 1"/>
    <body name="target" pos="{tx:.5f} {ty:.5f} {tz:.5f}">
      <joint name="target_joint" type="hinge" axis="{ax}" {joint_attrs}/>
      <geom name="target_geom" type="box" pos="{-hx:.5f} 0 0" size="{hx:.5f} {hy:.5f} {hz:.5f}" mass="{scenario.target_mass:.4f}" rgba="{color}" friction="0.12 0.005 0.0001"/>
      <geom name="target_tab" type="box" pos="{-2 * hx - 0.030:.5f} 0 0" size="0.030 0.022 0.008" mass="0.02" rgba="0.02 0.55 0.72 1"/>
      <site name="grasp" pos="{-2 * hx - 0.038:.5f} 0 0"/>
    </body>
'''


def scene_parameters(scenario: Scenario) -> dict[str, Any]:
    """Return the exact procedural inputs needed to rebuild a scene."""
    return json.loads(json.dumps(scenario.to_dict()))


def scenario_from_dict(values: dict[str, Any]) -> Scenario:
    """Rebuild a Scenario from :func:`scene_parameters` output."""
    fields = dict(values)
    for key in ("target_pos", "goal_pos", "target_halfsize", "joint_axis", "joint_range", "goal_bias", "weld_solref"):
        if key in fields and fields[key] is not None:
            fields[key] = tuple(fields[key])
    fields["obstacles"] = tuple({**item, "pos": tuple(item["pos"]), "halfsize": tuple(item["halfsize"])} for item in fields.get("obstacles", ()))
    return Scenario(**fields)
