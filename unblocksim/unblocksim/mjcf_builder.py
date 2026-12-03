"""Procedural task scenes and MuJoCo MJCF generation."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

TRAIN_FAMILIES = (
    "bin_pick_jam",
    "peg_insertion_misaligned",
    "drawer_pull_obstructed",
    "shelf_place_tipover",
    "barrier_reach_transfer",
    "block_unstack_slip",
)
HELD_OUT_FAMILIES = ("knob_cap_rotation", "multistage_sort_reorient")
TASK_FAMILIES = TRAIN_FAMILIES + HELD_OUT_FAMILIES
FAMILY_MODES = {
    "bin_pick_jam": ("side_wall_jam", "jaw_blocked", "contact_bounce", "off_center_grasp", "movable_clutter", "clutter_at_grasp"),
    "peg_insertion_misaligned": ("lateral_binding", "angular_binding", "transient_gate", "high_friction", "heavy_binding", "contact_bounce"),
    "drawer_pull_obstructed": ("sticky_latch", "pull_path_blocked", "push_clear_corridor", "push_clear_wide", "handle_slip", "handle_slip_narrow", "handle_slip_small", "handle_slip_raised", "handle_slip_short", "heavy_binding", "transient_gate"),
    "shelf_place_tipover": ("edge_tipover", "top_heavy", "impact_sensitive", "corridor_blocked_overhead", "movable_clutter"),
    "barrier_reach_transfer": ("solid_barrier", "narrow_corridor", "high_reattempt", "overhead_beam", "low_ceiling"),
    "block_unstack_slip": ("low_friction", "contact_bounce", "off_center_grasp", "off_center_grasp_wide", "off_center_grasp_narrow", "narrow_stack", "push_clear_path"),
    "knob_cap_rotation": ("sticky_torque", "arc_obstruction", "wrist_offset", "off_center_grasp", "low_friction", "stiff_return", "angular_bounce"),
    "multistage_sort_reorient": ("occluded_pick", "distractor_block", "reorient_then_sort", "contact_bounce", "transient_interference", "low_friction", "plain_transfer"),
}


@dataclass(frozen=True)
class Scenario:
    family: str
    seed: int
    mode: str
    feasible: bool
    infeasible_kind: str | None
    target_pos: tuple[float, float, float]
    goal_pos: tuple[float, float, float]
    obstacles: tuple[dict[str, Any], ...]
    target_kind: str = "cube"
    target_halfsize: tuple[float, float, float] = (0.032, 0.028, 0.028)
    target_mass: float = 0.12
    target_friction: float = 1.1
    target_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    goal_tolerance: float = 0.085
    wall_top: float | None = None
    drawer_stiffness: float = 0.0
    knob_friction: float = 0.0
    grasp_offset_y: float = 0.0
    contact_bounce: bool = False
    transient_gate: bool = False
    transient_gate_x: float = 0.44

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_scenario(family: str, seed: int) -> Scenario:
    """Return a deterministic, bounded scene specification for a task family."""
    if family not in TASK_FAMILIES:
        raise ValueError(f"Unknown task family {family!r}; expected one of {TASK_FAMILIES}.")
    rng = np.random.default_rng(seed)
    mode = FAMILY_MODES[family][seed % len(FAMILY_MODES[family])]
    feasible = seed % 11 != 0
    infeasible_options = ("welded", "outside_workspace") if family in ("drawer_pull_obstructed", "knob_cap_rotation") else ("welded", "outside_workspace", "sealed_goal")
    infeasible_kind = None if feasible else infeasible_options[seed % len(infeasible_options)]
    dx, dy = rng.uniform(-0.025, 0.025, size=2)
    target = np.array([0.28 + dx, 0.02 + dy, 0.61], dtype=float)
    goal = np.array([0.61, -0.12 + rng.uniform(-0.04, 0.04), 0.61], dtype=float)
    obstacles: list[dict[str, Any]] = []
    target_kind = "cube"
    halfsize = (0.032, 0.028, 0.028)
    target_mass = float(rng.uniform(0.09, 0.15))
    target_friction = float(rng.uniform(0.65, 1.35))
    goal_tolerance = 0.085
    wall_top = None
    drawer_stiffness = 0.0
    knob_friction = 0.0
    grasp_offset_y = 0.0
    if family == "bin_pick_jam":
        target[:] = (0.30 + dx * 0.3, dy * 0.3, 0.625)
        goal[:] = (0.63, -0.18, 0.61)
        halfsize = (0.027, 0.024, 0.024)
        obstacles.extend((
            _obstacle("bin_wall_left", (0.30, -0.16, 0.655), (0.19, 0.015, 0.075), movable=False, kind="bin_wall"),
            _obstacle("bin_wall_right", (0.30, 0.16, 0.655), (0.19, 0.015, 0.075), movable=False, kind="bin_wall"),
            _obstacle("bin_wall_back", (0.105, 0.0, 0.655), (0.010, 0.16, 0.075), movable=False, kind="bin_wall"),
            _obstacle("bin_wall_front", (0.495, 0.0, 0.655), (0.010, 0.16, 0.075), movable=False, kind="bin_wall"),
        ))
        if mode in ("jaw_blocked", "movable_clutter", "clutter_at_grasp") or infeasible_kind == "sealed_goal":
            clutter_pos = (0.40, -0.06, 0.655)
            clutter_size = (0.034, 0.032, 0.030) if mode == "jaw_blocked" else (0.022, 0.020, 0.024)
            obstacles.append(_obstacle("bin_clutter", clutter_pos, clutter_size, movable=True, mass=0.07, kind="clutter"))
        if mode == "off_center_grasp":
            target[0] = 0.40 + dx * 0.3
            grasp_offset_y = 0.020 if seed % 2 == 0 else -0.020
            halfsize = (0.027, 0.016, 0.024)
    elif family == "peg_insertion_misaligned":
        target[:] = (0.37 + dx, 0.08 + dy, 0.625)
        goal[:] = (0.50, 0.16, 0.62)
        target_kind = "peg"
        halfsize = (0.052, 0.014, 0.014)
        target_mass = 0.09
        target_friction = 2.0 if mode in ("high_friction", "heavy_binding") else 0.9
        if mode == "heavy_binding":
            target_mass = 0.16
        goal_tolerance = 0.045
        obstacles.append(_obstacle("socket_rim", (goal[0], goal[1], 0.625), (0.045, 0.045, 0.018), movable=False, kind="fixture"))
    elif family == "drawer_pull_obstructed":
        target[:] = (0.175, 0.0, 0.655)
        goal[:] = (0.385, 0.0, 0.655)
        target_kind = "drawer"
        halfsize = (0.09, 0.075, 0.035)
        target_mass = 1.0
        drawer_stiffness = 16.0 if mode in ("sticky_latch", "heavy_binding") else 4.0
        if mode == "heavy_binding":
            target_mass = 1.8
        if mode in ("pull_path_blocked", "push_clear_corridor", "push_clear_wide"):
            block_halfsize = (0.055, 0.075, 0.060) if mode == "push_clear_wide" else (0.045, 0.065, 0.055)
            obstacles.append(_obstacle("drawer_path_block", (0.36, 0.0, 0.63), block_halfsize, movable=True, mass=0.12, kind="clutter"))
        if mode in ("handle_slip", "handle_slip_narrow", "handle_slip_small", "handle_slip_raised", "handle_slip_short"):
            grasp_offset_y = 0.020 if seed % 2 == 0 else -0.020
    elif family == "shelf_place_tipover":
        target[:] = (0.25 + dx, -0.05 + dy, 0.635)
        goal[:] = (0.51, 0.10, 0.693)
        target_kind = "tower"
        halfsize = (0.025, 0.025, 0.075)
        target_mass = 0.28 if mode == "top_heavy" else 0.20
        target_friction = 0.45 if mode in ("edge_tipover", "impact_sensitive") else 0.85
        obstacles.append(_obstacle("shelf_edge", (0.51, 0.10, 0.60), (0.17, 0.14, 0.018), movable=False, kind="shelf"))
        obstacles.append(_obstacle("shelf_backstop", (0.67, 0.10, 0.68), (0.012, 0.14, 0.09), movable=False, kind="fixture"))
        if mode == "corridor_blocked_overhead":
            obstacles.append(_obstacle("shelf_overhead_beam", (0.39, 0.0, 0.82), (0.12, 0.15, 0.035), movable=False, kind="overhead"))
            obstacles.append(_obstacle("shelf_lateral_blocker", (0.39, 0.30, 0.79), (0.12, 0.06, 0.11), movable=False, kind="corridor_blocker"))
        elif mode == "movable_clutter":
            obstacles.append(_obstacle("shelf_clutter", (0.40, 0.04, 0.65), (0.018, 0.020, 0.024), movable=True, mass=0.08, kind="clutter"))
    elif family == "barrier_reach_transfer":
        target[:] = (0.20 + dx, 0.0 + dy, 0.61)
        goal[:] = (0.68, 0.0, 0.61)
        wall_height = 0.44 if mode == "solid_barrier" else 0.18 if mode == "overhead_beam" else 0.26
        wall_half_width = 0.26 if mode in ("narrow_corridor", "low_ceiling") else 0.18
        wall_top = 0.57 + wall_height
        obstacles.append(_obstacle("barrier", (0.46, 0.0, 0.57 + wall_height / 2), (0.020, wall_half_width, wall_height / 2), movable=False, kind="wall"))
        if mode in ("overhead_beam", "low_ceiling"):
            beam_bottom = 0.82 if mode == "overhead_beam" else 0.88
            beam_half_width = 0.16 if mode == "overhead_beam" else 0.29
            obstacles.append(_obstacle("overhead_beam", (0.46, 0.0, beam_bottom + 0.035), (0.16, beam_half_width, 0.035), movable=False, kind="overhead"))
    elif family == "block_unstack_slip":
        target[:] = (0.56 + dx, 0.03 + dy, 0.625)
        goal[:] = (0.61, -0.16, 0.61)
        target_mass = 0.075
        target_friction = 0.35 if mode == "low_friction" else 0.8
        if mode in ("off_center_grasp", "off_center_grasp_wide", "off_center_grasp_narrow"):
            grasp_offset_y = 0.020 if seed % 2 == 0 else -0.020
            half_y = {"off_center_grasp": 0.016, "off_center_grasp_wide": 0.014, "off_center_grasp_narrow": 0.012}[mode]
            halfsize = (0.032, half_y, 0.024)
        elif mode in ("low_friction", "narrow_stack", "push_clear_path"):
            clutter_pos = (0.62, -0.08, 0.72) if mode == "push_clear_path" else (0.60, -0.08, 0.72)
            clutter_size = (0.030, 0.030, 0.050) if mode == "push_clear_path" else (0.025, 0.025, 0.050)
            obstacles.append(_obstacle("block_path_clutter", clutter_pos, clutter_size, movable=True, mass=0.07, kind="clutter"))
        obstacles.append(_obstacle("stack_base", (0.56, 0.03, 0.58), (0.065, 0.060, 0.020), movable=False, kind="support"))
    elif family == "knob_cap_rotation":
        target[:] = (0.34, 0.02, 0.69)
        goal[:] = (0.34, 0.02, 0.69)
        target_kind = "knob"
        halfsize = (0.035, 0.035, 0.018)
        target_mass = 0.18
        knob_friction = 0.015 if mode == "sticky_torque" else 0.003
        if mode == "arc_obstruction":
            obstacles.append(_obstacle("knob_guard", (0.389, 0.059, 0.69), (0.009, 0.008, 0.045), movable=False, kind="fixture"))
        if mode in ("wrist_offset", "off_center_grasp"):
            grasp_offset_y = 0.020 if seed % 2 == 0 else -0.020
    elif family == "multistage_sort_reorient":
        target[:] = (0.24 + dx, 0.02 + dy, 0.61)
        goal[:] = (0.64, -0.18, 0.61)
        if mode == "distractor_block":
            obstacles.append(_obstacle("occluding_distractor", (0.51, -0.11, 0.665), (0.025, 0.025, 0.020), movable=True, mass=0.09, kind="distractor"))
        elif mode == "occluded_pick":
            obstacles.append(_obstacle("occluding_panel", (0.31, 0.01, 0.70), (0.035, 0.045, 0.10), movable=False, kind="wall"))
        target_mass = 0.11

    if not feasible:
        if infeasible_kind == "outside_workspace":
            target[0] = 0.76
            target[1] = 0.48
        elif infeasible_kind == "sealed_goal":
            obstacles.extend(_goal_seal(goal))

    target_quat = (1.0, 0.0, 0.0, 0.0)
    if family == "peg_insertion_misaligned":
        tilt = 0.36 if mode == "angular_binding" else 0.12
        target_quat = (math.cos(tilt / 2), 0.0, math.sin(tilt / 2), 0.0)

    return Scenario(
        family=family,
        seed=int(seed),
        mode=mode,
        feasible=feasible,
        infeasible_kind=infeasible_kind,
        target_pos=tuple(float(x) for x in target),
        goal_pos=tuple(float(x) for x in goal),
        obstacles=tuple(obstacles),
        target_kind=target_kind,
        target_halfsize=halfsize,
        target_mass=target_mass,
        target_friction=target_friction,
        target_quat=target_quat,
        goal_tolerance=goal_tolerance,
        wall_top=wall_top,
        drawer_stiffness=drawer_stiffness,
        knob_friction=knob_friction,
        grasp_offset_y=grasp_offset_y,
        contact_bounce=mode in ("contact_bounce", "angular_bounce"),
        transient_gate=(mode in ("transient_gate", "transient_interference") or (
            family in ("bin_pick_jam", "drawer_pull_obstructed", "barrier_reach_transfer", "shelf_place_tipover", "block_unstack_slip", "multistage_sort_reorient")
            and seed % 5 == 0
            and mode != "corridor_blocked_overhead"
        )),
        transient_gate_x=0.30 if family == "drawer_pull_obstructed" else 0.44,
    )


def _obstacle(
    name: str,
    pos: tuple[float, float, float] | np.ndarray,
    halfsize: tuple[float, float, float],
    *,
    movable: bool,
    mass: float = 0.1,
    kind: str,
) -> dict[str, Any]:
    return {"name": name, "pos": tuple(float(x) for x in pos), "halfsize": halfsize, "movable": movable, "mass": mass, "kind": kind}


def _goal_seal(goal: np.ndarray) -> list[dict[str, Any]]:
    x, y, z = (float(v) for v in goal)
    h, w = 0.09, 0.09
    return [
        _obstacle("seal_left", (x, y - w, z + 0.07), (h, 0.01, 0.07), movable=False, kind="seal"),
        _obstacle("seal_right", (x, y + w, z + 0.07), (h, 0.01, 0.07), movable=False, kind="seal"),
        _obstacle("seal_back", (x + h, y, z + 0.07), (0.01, w, 0.07), movable=False, kind="seal"),
        _obstacle("seal_front", (x - h, y, z + 0.07), (0.01, w, 0.07), movable=False, kind="seal"),
        _obstacle("seal_roof", (x, y, z + 0.15), (h, w, 0.01), movable=False, kind="seal"),
    ]


def build_mjcf(scenario: Scenario) -> str:
    """Build a self-contained MJCF model using only procedural geometry."""
    target_x, target_y, target_z = scenario.target_pos
    goal_x, goal_y, goal_z = scenario.goal_pos
    xml = f'''<mujoco model="unblocksim_{scenario.family}">
  <compiler angle="radian" autolimits="true" coordinate="local" inertiafromgeom="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" iterations="20" tolerance="1e-8"/>
  <size nconmax="300" njmax="1200"/>
  <visual>
    <headlight diffuse="0.55 0.55 0.55" ambient="0.32 0.32 0.32" specular="0.15 0.15 0.15"/>
    <rgba haze="0.92 0.94 0.96 1"/>
    <global offwidth="1920" offheight="1080" azimuth="135" elevation="-24"/>
  </visual>
  <default>
    <joint limited="true" damping="1.2" armature="0.02"/>
    <geom friction="1.0 0.08 0.02" condim="4" solref="0.008 1" solimp="0.92 0.98 0.002"/>
    <site size="0.008" rgba="0.1 0.85 0.95 1"/>
    <position ctrllimited="true" forcelimited="true" forcerange="-55 55"/>
  </default>
  <worldbody>
    <light name="key" pos="0.0 -0.6 2.2" dir="0.0 0.2 -1" directional="true" diffuse="0.82 0.82 0.82" specular="0.24 0.24 0.24"/>
    <light name="fill" pos="-0.8 0.9 1.8" dir="0.2 -0.1 -1" directional="true" diffuse="0.42 0.46 0.52" specular="0.08 0.08 0.08"/>
    <camera name="overview" pos="0.95 -1.45 1.45" xyaxes="0.83 0.56 0 -0.31 0.47 0.83" fovy="42"/>
    <geom name="floor" type="plane" pos="0 0 0.47" size="2 2 0.1" rgba="0.82 0.84 0.86 1" contype="0" conaffinity="0"/>
    <geom name="table" type="box" pos="0.18 0 0.515" size="0.72 0.62 0.045" rgba="0.76 0.78 0.80 1"/>
    <geom name="table_front" type="box" pos="0.18 -0.53 0.44" size="0.72 0.025 0.075" rgba="0.42 0.44 0.47 1" contype="0" conaffinity="0"/>
    <body name="robot_base" pos="-0.18 0 0.56">
      <geom name="base_pedestal" type="cylinder" pos="0 0 0.065" size="0.082 0.065" rgba="0.14 0.16 0.18 1" contype="0" conaffinity="0"/>
      <body name="link1" pos="0 0 0.12">
        <joint name="j1" type="hinge" axis="0 0 1" range="-2.9 2.9"/>
        <geom type="cylinder" pos="0 0 0.035" size="0.055 0.045" rgba="0.17 0.19 0.21 1" contype="0" conaffinity="0"/>
        <body name="link2">
          <joint name="j2" type="hinge" axis="0 1 0" range="-3.05 3.05"/>
          <geom name="upper_arm" type="capsule" fromto="0 0 0 0.35 0 0" size="0.034" mass="0.42" rgba="0.16 0.18 0.20 1" contype="0" conaffinity="0"/>
          <body name="link3" pos="0.35 0 0">
            <joint name="j3" type="hinge" axis="0 1 0" range="-3.05 3.05"/>
            <geom name="forearm" type="capsule" fromto="0 0 0 0.30 0 0" size="0.029" mass="0.30" rgba="0.20 0.22 0.24 1" contype="0" conaffinity="0"/>
            <body name="link4" pos="0.30 0 0">
              <joint name="j4" type="hinge" axis="1 0 0" range="-2.8 2.8"/>
              <geom type="capsule" fromto="0 0 0 0.13 0 0" size="0.024" mass="0.12" rgba="0.15 0.17 0.19 1" contype="0" conaffinity="0"/>
              <body name="link5" pos="0.13 0 0">
                <joint name="j5" type="hinge" axis="0 1 0" range="-2.2 2.2"/>
                <geom type="capsule" fromto="0 0 0 0.10 0 0" size="0.021" mass="0.08" rgba="0.17 0.19 0.21 1" contype="0" conaffinity="0"/>
                <body name="link6" pos="0.10 0 0">
                  <joint name="j6" type="hinge" axis="1 0 0" range="-3.0 3.0"/>
                  <body name="palm" pos="0.08 0 0">
                    <geom name="palm_geom" type="box" pos="0.018 0 0" size="0.037 0.043 0.026" mass="0.16" rgba="0.12 0.14 0.16 1" contype="0" conaffinity="0"/>
                    <site name="ee" pos="0.05 0 0"/>
                    <body name="left_finger" pos="0.025 0.044 0">
                      <joint name="finger_left" type="slide" axis="0 -1 0" range="0 0.026" damping="2"/>
                      <geom name="finger_left_geom" type="box" pos="0.018 0 0" size="0.040 0.009 0.020" mass="0.04" rgba="0.12 0.14 0.16 1" friction="1.6 0.1 0.02"/>
                    </body>
                    <body name="right_finger" pos="0.025 -0.044 0">
                      <joint name="finger_right" type="slide" axis="0 1 0" range="0 0.026" damping="2"/>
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
    <geom name="goal_ring" type="cylinder" pos="{goal_x:.5f} {goal_y:.5f} {goal_z - 0.03:.5f}" size="0.075 0.004" rgba="0.18 0.72 0.43 0.72" contype="0" conaffinity="0"/>
    <geom name="goal_center" type="cylinder" pos="{goal_x:.5f} {goal_y:.5f} {goal_z - 0.025:.5f}" size="0.018 0.005" rgba="0.18 0.72 0.43 0.72" contype="0" conaffinity="0"/>
'''
    if scenario.target_kind == "drawer":
        stiffness = scenario.drawer_stiffness
        drawer_x = target_x + 0.005
        handle_halfspan = 0.018 if scenario.mode == "handle_slip_short" else 0.025 if scenario.mode in ("handle_slip_narrow", "handle_slip_raised") else 0.055
        handle_radius = 0.008 if scenario.mode in ("handle_slip_small", "handle_slip_short") else 0.012
        handle_height = 0.095 if scenario.mode == "handle_slip_raised" else 0.080
        xml += f'''    <body name="drawer" pos="{drawer_x:.5f} {target_y:.5f} 0.575">
      <joint name="drawer_slide" type="slide" axis="1 0 0" range="0 0.24" damping="{stiffness:.3f}" frictionloss="{stiffness * 0.025:.3f}"/>
      <geom name="drawer_tray" type="box" pos="0.08 0 0.035" size="0.10 0.11 0.025" mass="1.0" rgba="0.31 0.34 0.37 1"/>
      <geom name="drawer_front" type="box" pos="-0.02 0 0.07" size="0.015 0.115 0.055" mass="0.35" rgba="0.24 0.27 0.30 1"/>
      <body name="handle" pos="-0.005 0 {handle_height:.3f}">
        <geom name="handle_geom" type="capsule" fromto="0 -{handle_halfspan:.3f} 0 0 {handle_halfspan:.3f} 0" size="{handle_radius:.3f}" mass="0.08" rgba="0.08 0.72 0.86 1"/>
      </body>
    </body>
'''
    elif scenario.target_kind == "knob":
        xml += f'''    <body name="knob_mount" pos="{target_x:.5f} {target_y:.5f} {target_z:.5f}">
      <geom type="box" pos="0 0 -0.045" size="0.08 0.08 0.035" rgba="0.33 0.35 0.37 1" contype="0" conaffinity="0"/>
      <body name="target" pos="0 0 0">
        <joint name="knob_joint" type="hinge" axis="0 0 1" range="-0.1 1.2" damping="0.08" frictionloss="{scenario.knob_friction:.3f}"/>
        <geom name="target_geom" type="cylinder" size="0.035 0.018" mass="{scenario.target_mass:.4f}" rgba="0.06 0.72 0.88 1" friction="1.4 0.12 0.02"/>
        <geom name="knob_tab" type="box" pos="0.043 0 0" size="0.030 0.009 0.009" mass="0.025" rgba="0.02 0.55 0.72 1"/>
      </body>
    </body>
'''
    else:
        target_shape = "cylinder" if scenario.target_kind == "peg" else "box"
        if target_shape == "cylinder":
            size = f"{scenario.target_halfsize[1]:.5f} {scenario.target_halfsize[0]:.5f}"
        else:
            size = " ".join(f"{value:.5f}" for value in scenario.target_halfsize)
        target_zpos = target_z
        target_quat = " ".join(f"{value:.6f}" for value in scenario.target_quat)
        if scenario.target_kind == "tower":
            geometry = f'''      <geom name="target_geom" type="box" size="0.025 0.025 0.075" mass="{scenario.target_mass * 0.55:.4f}" rgba="0.06 0.72 0.88 1" friction="{scenario.target_friction:.4f} 0.12 0.02"/>
      <geom name="tower_top_weight" type="box" pos="0 0 0.046" size="0.023 0.023 0.024" mass="{scenario.target_mass * 0.45:.4f}" rgba="0.92 0.57 0.20 1" friction="{scenario.target_friction:.4f} 0.12 0.02"/>'''
        else:
            geometry = f'''      <geom name="target_geom" type="{target_shape}" size="{size}" mass="{scenario.target_mass:.4f}" rgba="0.06 0.72 0.88 1" friction="{scenario.target_friction:.4f} 0.12 0.02"/>'''
        xml += f'''    <body name="target" pos="{target_x:.5f} {target_y:.5f} {target_zpos:.5f}" quat="{target_quat}">
      <freejoint name="target_free"/>
{geometry}
    </body>
'''

    for index, obstacle in enumerate(scenario.obstacles):
        name = str(obstacle["name"])
        px, py, pz = obstacle["pos"]
        sx, sy, sz = obstacle["halfsize"]
        color = _obstacle_color(str(obstacle["kind"]))
        if bool(obstacle["movable"]):
            xml += f'''    <body name="{name}" pos="{px:.5f} {py:.5f} {pz:.5f}">
      <freejoint name="{name}_free"/>
      <geom name="{name}_geom" type="box" size="{sx:.5f} {sy:.5f} {sz:.5f}" mass="{float(obstacle['mass']):.4f}" rgba="{color}"/>
    </body>
'''
        elif name == "socket_rim":
            xml += f'''    <geom name="socket_rim_n" type="box" pos="{px:.5f} {py + 0.030:.5f} {pz:.5f}" size="0.040 0.008 0.025" rgba="{color}"/>
    <geom name="socket_rim_s" type="box" pos="{px:.5f} {py - 0.030:.5f} {pz:.5f}" size="0.040 0.008 0.025" rgba="{color}"/>
    <geom name="socket_rim_e" type="box" pos="{px + 0.030:.5f} {py:.5f} {pz:.5f}" size="0.008 0.022 0.025" rgba="{color}"/>
    <geom name="socket_rim_w" type="box" pos="{px - 0.030:.5f} {py:.5f} {pz:.5f}" size="0.008 0.022 0.025" rgba="{color}"/>
'''
        else:
            xml += f'''    <geom name="{name}" type="box" pos="{px:.5f} {py:.5f} {pz:.5f}" size="{sx:.5f} {sy:.5f} {sz:.5f}" rgba="{color}"/>
'''

    if scenario.transient_gate:
        xml += f'''    <body name="transient_gate" pos="{scenario.transient_gate_x:.5f} 0 0.70">
      <joint name="gate_slide" type="slide" axis="0 1 0" range="-0.16 0.16" damping="0.45"/>
      <geom name="gate_geom" type="box" size="0.018 0.055 0.09" mass="0.45" rgba="0.42 0.44 0.47 1"/>
    </body>
'''
    if not scenario.feasible and scenario.infeasible_kind == "welded":
        anchor = (target_x + 0.005, target_y, 0.575) if scenario.target_kind == "drawer" else (target_x, target_y, target_z)
        xml += f'''    <body name="anchor" pos="{anchor[0]:.5f} {anchor[1]:.5f} {anchor[2]:.5f}"><geom type="sphere" size="0.012" mass="0.01" rgba="0.15 0.17 0.19 1" contype="0" conaffinity="0"/></body>
'''
    xml += "  </worldbody>\n  <equality>\n"
    if not scenario.feasible and scenario.infeasible_kind == "welded":
        welded_body = "drawer" if scenario.target_kind == "drawer" else "target"
        xml += f'    <weld name="target_weld" body1="{welded_body}" body2="anchor" active="true" solref="0.002 1" solimp="0.95 0.99 0.001"/>\n'
    xml += "  </equality>\n  <actuator>\n"
    joint_names = ("j1", "j2", "j3", "j4", "j5", "j6")
    gains = (150, 150, 125, 72, 62, 48)
    for name, gain in zip(joint_names, gains, strict=True):
        xml += f'    <position name="act_{name}" joint="{name}" kp="{gain}" kv="{gain * 0.28:.2f}" ctrlrange="-3.1 3.1" forcerange="-55 55"/>\n'
    xml += '''    <position name="act_finger_left" joint="finger_left" kp="120" kv="16" ctrlrange="0 0.026" forcerange="-22 22"/>
    <position name="act_finger_right" joint="finger_right" kp="120" kv="16" ctrlrange="0 0.026" forcerange="-22 22"/>
'''
    if scenario.transient_gate:
        xml += '    <position name="gate_act" joint="gate_slide" kp="45" kv="18" ctrlrange="-0.16 0.16" forcerange="-6 6"/>\n'
    xml += "  </actuator>\n</mujoco>\n"
    return xml


def scene_parameters(scenario: Scenario) -> dict[str, Any]:
    """Return the exact procedural inputs needed to rebuild a scene."""
    return json.loads(json.dumps(scenario.to_dict()))


def _obstacle_color(kind: str) -> str:
    if kind in ("bin_wall", "wall", "fixture", "seal", "support", "shelf", "overhead", "corridor_blocker"): 
        return "0.34 0.37 0.40 1"
    if kind == "distractor":
        return "0.93 0.43 0.30 1"
    return "0.96 0.65 0.18 1"
