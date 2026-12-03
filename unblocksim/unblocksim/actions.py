"""Bounded, closed-loop recovery primitives for the articulated arm."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import mujoco
import numpy as np

from .mjcf_builder import Scenario

ACTION_NAMES = (
    "retry",
    "regrasp_offset",
    "re_approach_high",
    "push_clear_obstacle",
    "reduce_speed_compliant",
    "re_plan_alternate",
    "wait_for_clear",
    "give_up_escalate",
)
ARM_JOINTS = ("j1", "j2", "j3", "j4", "j5", "j6")
ARM_KP = (150.0, 150.0, 125.0, 72.0, 62.0, 48.0)
ActionCallback = Callable[[mujoco.MjModel, mujoco.MjData], None] | None


def action_parameters(name: str) -> dict[str, Any]:
    """Return the bounded public parameterization for one recovery primitive."""
    if name not in ACTION_NAMES:
        raise ValueError(f"Unknown recovery action {name!r}.")
    return {
        "retry": {"speed_scale": 1.0, "grip_gap": 0.018, "max_force_n": 18.0, "max_joint_effort_nm": 22.0, "max_gripper_force_n": 18.0},
        "regrasp_offset": {"offset_m": 0.018, "backoff_m": 0.07, "grip_gap": 0.020, "max_force_n": 20.0, "max_joint_effort_nm": 24.0, "max_gripper_force_n": 20.0},
        "re_approach_high": {"clearance_m": 0.22, "speed_scale": 0.8, "max_force_n": 18.0, "max_joint_effort_nm": 22.0, "max_gripper_force_n": 18.0},
        "push_clear_obstacle": {"sweep_m": 0.20, "speed_scale": 0.55, "max_force_n": 16.0, "max_joint_effort_nm": 18.0, "max_gripper_force_n": 16.0},
        "reduce_speed_compliant": {"speed_scale": 0.32, "gain_scale": 0.42, "grip_gap": 0.016, "max_force_n": 12.0, "max_joint_effort_nm": 12.0, "max_gripper_force_n": 12.0},
        "re_plan_alternate": {"lateral_clearance_m": 0.34, "carry_height_m": 0.16, "speed_scale": 0.75, "max_force_n": 18.0, "max_joint_effort_nm": 20.0, "max_gripper_force_n": 18.0},
        "wait_for_clear": {"wait_s": 1.20, "safe_clearance_m": 0.09, "max_force_n": 18.0, "max_joint_effort_nm": 16.0, "max_gripper_force_n": 18.0},
        "give_up_escalate": {"retract_height_m": 0.16, "escalate": True, "max_force_n": 6.0, "max_joint_effort_nm": 18.0, "max_gripper_force_n": 6.0},
    }[name].copy()


def execute_action(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    scenario: Scenario,
    action: str,
    *,
    on_step: ActionCallback = None,
) -> dict[str, Any]:
    """Execute one bounded recovery and return measured motion and safety data."""
    if action not in ACTION_NAMES:
        raise ValueError(f"Unknown recovery action {action!r}; expected {ACTION_NAMES}.")
    before_target = _target_position(model, data, scenario)
    effort_limits = model.actuator_forcerange.copy()
    _set_effort_limits(model, action)
    start_step = round(data.time / model.opt.timestep)
    gate_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gate_slide")
    gate_y_before = float(data.qpos[model.jnt_qposadr[gate_joint]]) if gate_joint >= 0 else None
    gate_max_abs_y = [abs(gate_y_before) if gate_y_before is not None else 0.0]
    force_peak = [0.0]
    sample_count = [0]
    user_callback = on_step

    def observe_step(current_model: mujoco.MjModel, current_data: mujoco.MjData) -> None:
        sample_count[0] += 1
        if sample_count[0] % 5 == 0:
            force_peak[0] = max(force_peak[0], _max_contact_force(current_model, current_data))
        if gate_joint >= 0:
            gate_y = float(current_data.qpos[current_model.jnt_qposadr[gate_joint]])
            gate_max_abs_y[0] = max(gate_max_abs_y[0], abs(gate_y))
        if user_callback is not None:
            user_callback(current_model, current_data)

    escalated = False
    reach_error = 0.0
    if action == "give_up_escalate":
        _set_gripper(model, data, 0.0)
        ee = data.site_xpos[_name_id(model, mujoco.mjtObj.mjOBJ_SITE, "ee")].copy()
        retract = ee.copy()
        safe_height = min(1.12, max(0.95, ee[2] + 0.16, (_wall_clearance(scenario) or 0.0) + 0.08))
        retract[2] = safe_height
        reach_error = max(reach_error, _move_ee(model, data, retract, speed_scale=0.65, on_step=observe_step))
        home = np.array([0.10, 0.0, safe_height], dtype=float)
        reach_error = max(reach_error, _move_ee(model, data, home, speed_scale=0.65, on_step=observe_step))
        _advance(model, data, 20, observe_step)
        escalated = True
    else:
        if action == "wait_for_clear":
            ee = data.site_xpos[_name_id(model, mujoco.mjtObj.mjOBJ_SITE, "ee")].copy()
            safe = ee.copy()
            safe[2] = max(safe[2], 0.81, (_wall_clearance(scenario) or 0.0) + 0.10)
            reach_error = max(reach_error, _move_ee(model, data, safe, speed_scale=0.7, on_step=observe_step))
            if gate_joint >= 0 and gate_y_before is not None and abs(gate_y_before) <= 0.09:
                for _ in range(round(1.20 / model.opt.timestep)):
                    _advance(model, data, 1, observe_step)
                    if gate_max_abs_y[0] > 0.09:
                        break
            else:
                _advance(model, data, int(0.72 / model.opt.timestep), observe_step)
        speed = {
            "retry": 1.0,
            "regrasp_offset": 0.75,
            "re_approach_high": 0.8,
            "push_clear_obstacle": 0.55,
            "reduce_speed_compliant": 0.32,
            "re_plan_alternate": 0.75,
            "wait_for_clear": 0.8,
        }[action]
        if action == "reduce_speed_compliant":
            _scale_arm_gains(model, 0.42)
        if scenario.target_kind == "drawer":
            if action == "push_clear_obstacle":
                _set_gripper(model, data, 0.0)
                reach_error = max(reach_error, _push_clear(model, data, scenario, observe_step))
            reach_error = max(reach_error, _pull_drawer(model, data, scenario, action, speed, observe_step))
        elif scenario.target_kind == "knob":
            reach_error = max(reach_error, _rotate_knob(model, data, scenario, action, speed, observe_step))
        else:
            if action == "push_clear_obstacle":
                _set_gripper(model, data, 0.0)
                reach_error = max(reach_error, _push_clear(model, data, scenario, observe_step))
            reach_error = max(reach_error, _pick_and_place(model, data, scenario, action, speed, observe_step))
        _scale_arm_gains(model, 1.0)
        _advance(model, data, 24, observe_step)

    force_peak[0] = max(force_peak[0], _max_contact_force(model, data))
    model.actuator_forcerange[:] = effort_limits
    after_target = _target_position(model, data, scenario)
    success, success_detail = _task_success(model, data, scenario, action, escalated)
    gate_y_after = float(data.qpos[model.jnt_qposadr[gate_joint]]) if gate_joint >= 0 else None
    return {
        "action": action,
        "success": bool(success),
        "success_detail": success_detail,
        "escalated": escalated,
        "target_before": before_target.tolist(),
        "target_after": after_target.tolist(),
        "target_displacement_m": float(np.linalg.norm(after_target - before_target)),
        "max_contact_force_n": force_peak[0],
        "force_limit_n": 24.0,
        "safety_violation": bool(force_peak[0] > 24.0),
        "reach_error_m": float(reach_error),
        "steps": max(0, round(data.time / model.opt.timestep) - start_step),
        "elapsed_sim_s": float(data.time),
        "transient_gate_y_before_m": gate_y_before,
        "transient_gate_y_after_m": gate_y_after,
        "transient_gate_max_abs_y_m": gate_max_abs_y[0],
        "transient_gate_displacement_m": abs(gate_y_after - gate_y_before) if gate_y_before is not None and gate_y_after is not None else 0.0,
    }


def run_nominal_attempt(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    scenario: Scenario,
) -> dict[str, Any]:
    """Run one intentionally unadapted contact attempt and report its stall telemetry."""
    before = _target_position(model, data, scenario)
    if scenario.target_kind == "drawer":
        point = data.xpos[_name_id(model, mujoco.mjtObj.mjOBJ_BODY, "handle")].copy()
        point[1] += scenario.grasp_offset_y
        _move_ee(model, data, point, speed_scale=1.0, on_step=None)
        _set_gripper(model, data, 0.026)
        _advance(model, data, 35, None)
        point[0] += 0.045
        _move_ee(model, data, point, speed_scale=1.0, on_step=None)
    elif scenario.target_kind == "knob":
        center = data.xpos[_name_id(model, mujoco.mjtObj.mjOBJ_BODY, "target")].copy()
        point = center + np.array([0.057, scenario.grasp_offset_y, 0.0])
        _move_ee(model, data, point, speed_scale=1.0, on_step=None)
        _set_gripper(model, data, 0.015)
        _move_ee(model, data, center + np.array([0.054, scenario.grasp_offset_y, 0.0]), speed_scale=1.0, on_step=None)
    else:
        point = _target_position(model, data, scenario)
        point[1] += scenario.grasp_offset_y
        approach = point.copy()
        approach[2] += 0.085
        _set_gripper(model, data, 0.0)
        _move_ee(model, data, approach, speed_scale=1.0, on_step=None)
        _move_ee(model, data, point, speed_scale=1.0, on_step=None)
        _set_gripper(model, data, 0.026 if scenario.target_kind == "peg" else 0.018)
        _advance(model, data, 35, None)
        lift = point.copy()
        lift[2] += 0.035
        _move_ee(model, data, lift, speed_scale=1.0, on_step=None)
        carried = _target_position(model, data, scenario)
        halfway = carried + 0.55 * (np.asarray(scenario.goal_pos, dtype=float) - carried)
        halfway[2] = carried[2] + 0.05
        _move_ee(model, data, halfway, speed_scale=1.0, on_step=None)
    _advance(model, data, 22, None)
    after = _target_position(model, data, scenario)
    force = _max_contact_force(model, data)
    displacement = float(np.linalg.norm(after - before))
    if force > 24.0:
        failure_code = "force_limit_contact"
    elif displacement < 0.018:
        failure_code = "no_motion_under_contact"
    elif displacement < 0.06:
        failure_code = "partial_motion_stall"
    else:
        failure_code = "grasp_slip_or_incomplete_transfer"
    return {
        "attempt_count": 1,
        "action": "retry",
        "status": "stalled",
        "failure_code": failure_code,
        "target_before": before.tolist(),
        "target_after": after.tolist(),
        "target_displacement_m": displacement,
        "max_contact_force_n": force,
        "elapsed_sim_s": float(data.time),
    }


def _pick_and_place(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    scenario: Scenario,
    action: str,
    speed: float,
    on_step: ActionCallback,
) -> float:
    error = 0.0
    holding_target = _gripper_holds_target(model, data, scenario)
    if action == "regrasp_offset" or not holding_target:
        _set_gripper(model, data, 0.0)
    if action == "regrasp_offset":
        holding_target = False
    target = _target_position(model, data, scenario)
    goal = np.asarray(scenario.goal_pos, dtype=float).copy()
    current = data.site_xpos[_name_id(model, mujoco.mjtObj.mjOBJ_SITE, "ee")].copy()
    wall_height = _wall_clearance(scenario)
    uses_high_approach = action in ("re_approach_high", "push_clear_obstacle") or (action == "regrasp_offset" and (scenario.grasp_offset_y != 0.0 or wall_height is not None))
    if action == "regrasp_offset" and not uses_high_approach:
        backoff = current.copy()
        backoff[2] = min(1.02, backoff[2] + 0.07)
        error = max(error, _move_ee(model, data, backoff, speed_scale=speed, on_step=on_step))
    if scenario.grasp_offset_y:
        target[1] += scenario.grasp_offset_y
        if action == "regrasp_offset":
            target[1] -= scenario.grasp_offset_y
    elif action == "regrasp_offset":
        lateral_goal_delta = scenario.goal_pos[1] - target[1]
        lateral_sign = np.sign(lateral_goal_delta) if abs(lateral_goal_delta) > 0.01 else 1.0
        target[1] += 0.018 * float(lateral_sign)
    if action == "re_plan_alternate" and wall_height is not None:
        error = max(error, _escape_blocking_wall(model, data, scenario, speed, on_step))
        current = data.site_xpos[_name_id(model, mujoco.mjtObj.mjOBJ_SITE, "ee")].copy()
    if uses_high_approach:
        if action == "re_approach_high":
            error = max(error, _escape_blocking_wall(model, data, scenario, speed, on_step))
        current = data.site_xpos[_name_id(model, mujoco.mjtObj.mjOBJ_SITE, "ee")].copy()
        height = max(target[2] + 0.22, (wall_height or 0.0) + 0.10)
        high_start = current.copy()
        high_start[2] = max(high_start[2], height)
        error = max(error, _move_ee(model, data, high_start, speed_scale=speed, on_step=on_step))
        if not holding_target:
            overhead = target.copy()
            overhead[2] = height
            error = max(error, _move_ee(model, data, overhead, speed_scale=speed, on_step=on_step))
    if not holding_target:
        approach = target.copy()
        approach[2] += 0.085
        error = max(error, _move_ee(model, data, approach, speed_scale=speed, on_step=on_step))
        error = max(error, _move_ee(model, data, target, speed_scale=speed, on_step=on_step))
        gap = 0.026 if scenario.target_kind == "peg" else 0.020 if action == "regrasp_offset" else 0.020 if action == "reduce_speed_compliant" else 0.018
        _set_gripper(model, data, gap)
    _advance(model, data, 45, on_step)
    carry = _target_position(model, data, scenario)
    carry[2] += 0.14
    error = max(error, _move_ee(model, data, carry, speed_scale=speed, on_step=on_step))

    if action == "re_plan_alternate":
        route_height = max(carry[2], scenario.goal_pos[2] + 0.14)
        side_y = _alternate_route_y(scenario, carry, goal, route_height)
        for waypoint in ((carry[0], side_y, route_height), (goal[0], side_y, route_height), (goal[0], goal[1], route_height)):
            error = max(error, _move_ee(model, data, np.asarray(waypoint), speed_scale=speed, on_step=on_step))
    elif action == "re_approach_high":
        route_height = max(carry[2], (wall_height or 0.0) + 0.11)
        high_goal = goal.copy()
        high_goal[2] = route_height
        error = max(error, _move_ee(model, data, high_goal, speed_scale=speed, on_step=on_step))
    else:
        goal_carry = goal.copy()
        goal_carry[2] = max(carry[2], goal[2] + 0.14)
        error = max(error, _move_ee(model, data, goal_carry, speed_scale=speed, on_step=on_step))
    error = max(error, _move_ee(model, data, goal, speed_scale=speed, on_step=on_step))
    _set_gripper(model, data, 0.0)
    _advance(model, data, 35, on_step)
    return error


def _alternate_route_y(scenario: Scenario, carry: np.ndarray, goal: np.ndarray, route_height: float) -> float:
    """Choose a side corridor not occupied at the planned carry height."""
    wall = next((item for item in scenario.obstacles if item["kind"] == "wall"), None)
    center_y = float(wall["pos"][1]) if wall else 0.0
    half_y = float(wall["halfsize"][1]) if wall else 0.18
    candidate_ys = (center_y - (half_y + 0.12), center_y + (half_y + 0.12))
    x_min, x_max = sorted((float(carry[0]), float(goal[0])))
    robot_clearance = 0.045

    def blocked(side_y: float) -> bool:
        for obstacle in scenario.obstacles:
            x, y, z = (float(value) for value in obstacle["pos"])
            hx, hy, hz = (float(value) for value in obstacle["halfsize"])
            overlaps_x = x + hx + robot_clearance >= x_min and x - hx - robot_clearance <= x_max
            overlaps_y = abs(side_y - y) <= hy + robot_clearance
            overlaps_z = abs(route_height - z) <= hz + robot_clearance
            if overlaps_x and overlaps_y and overlaps_z:
                return True
        return False

    safe = [side_y for side_y in candidate_ys if not blocked(side_y)]
    if safe:
        return min(safe, key=lambda side_y: abs(side_y - float(carry[1])) + abs(side_y - float(goal[1])))
    return max(candidate_ys, key=lambda side_y: min(abs(side_y - float(obstacle["pos"][1])) for obstacle in scenario.obstacles))


def _gripper_holds_target(model: mujoco.MjModel, data: mujoco.MjData, scenario: Scenario) -> bool:
    target_names = {"handle_geom"} if scenario.target_kind == "drawer" else {"target_geom", "knob_tab"} if scenario.target_kind == "knob" else {"target_geom"}
    finger_names = {"finger_left_geom", "finger_right_geom"}
    for contact_index in range(data.ncon):
        contact = data.contact[contact_index]
        first = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom1))
        second = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom2))
        if (first in target_names and second in finger_names) or (second in target_names and first in finger_names):
            return True
    return False


def _wall_clearance(scenario: Scenario) -> float | None:
    heights = [
        float(item["pos"][2]) + float(item["halfsize"][2])
        for item in scenario.obstacles
        if item["kind"] in ("bin_wall", "wall", "seal")
    ]
    if scenario.wall_top is not None:
        heights.append(float(scenario.wall_top))
    return max(heights) if heights else None


def _escape_blocking_wall(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    scenario: Scenario,
    speed: float,
    on_step: ActionCallback,
) -> float:
    current = data.site_xpos[_name_id(model, mujoco.mjtObj.mjOBJ_SITE, "ee")].copy()
    candidates = [
        item for item in scenario.obstacles
        if item["kind"] in ("bin_wall", "wall", "seal")
        and abs(current[1] - float(item["pos"][1])) <= float(item["halfsize"][1]) + 0.10
        and abs(current[0] - float(item["pos"][0])) <= float(item["halfsize"][0]) + 0.20
    ]
    if not candidates:
        return 0.0
    contact_names = set()
    for contact_index in range(data.ncon):
        contact = data.contact[contact_index]
        for geom_id in (int(contact.geom1), int(contact.geom2)):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
            if name:
                contact_names.add(name)
    named_contacts = [item for item in candidates if str(item["name"]) in contact_names]
    obstacle = min(named_contacts or candidates, key=lambda item: min(abs(current[0] - float(item["pos"][0])), abs(current[1] - float(item["pos"][1]))))
    delta_x = current[0] - float(obstacle["pos"][0])
    delta_y = current[1] - float(obstacle["pos"][1])
    overlap_x = float(obstacle["halfsize"][0]) + 0.075 - abs(delta_x)
    overlap_y = float(obstacle["halfsize"][1]) + 0.075 - abs(delta_y)
    clearance = current.copy()
    if overlap_x <= overlap_y:
        direction = 1.0 if delta_x >= 0 else -1.0
        clearance[0] = float(obstacle["pos"][0]) + direction * (float(obstacle["halfsize"][0]) + 0.16)
        if abs(clearance[0] - current[0]) < 0.07:
            clearance[0] = current[0] + direction * 0.09
    else:
        direction = 1.0 if delta_y >= 0 else -1.0
        clearance[1] = float(obstacle["pos"][1]) + direction * (float(obstacle["halfsize"][1]) + 0.12)
        if abs(clearance[1] - current[1]) < 0.07:
            clearance[1] = current[1] + direction * 0.09
    return _move_ee(model, data, clearance, speed_scale=speed, on_step=on_step)


def _pull_drawer(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    scenario: Scenario,
    action: str,
    speed: float,
    on_step: ActionCallback,
) -> float:
    handle_id = _name_id(model, mujoco.mjtObj.mjOBJ_BODY, "handle")
    handle = data.xpos[handle_id].copy()
    handle[1] += scenario.grasp_offset_y
    if action == "regrasp_offset":
        handle[1] -= scenario.grasp_offset_y
    error = 0.0
    if action in ("re_approach_high", "re_plan_alternate"):
        above = handle.copy()
        above[2] += 0.16
        error = max(error, _move_ee(model, data, above, speed_scale=speed, on_step=on_step))
    approach = handle.copy()
    approach[0] -= 0.055
    error = max(error, _move_ee(model, data, approach, speed_scale=speed, on_step=on_step))
    error = max(error, _move_ee(model, data, handle, speed_scale=speed, on_step=on_step))
    gap = 0.018 if action == "regrasp_offset" else 0.026
    _set_gripper(model, data, gap)
    _advance(model, data, 40, on_step)
    pull = handle.copy()
    pull[0] += 0.20
    error = max(error, _move_ee(model, data, pull, speed_scale=speed, on_step=on_step))
    _set_gripper(model, data, 0.0)
    _advance(model, data, 20, on_step)
    return error


def _rotate_knob(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    scenario: Scenario,
    action: str,
    speed: float,
    on_step: ActionCallback,
) -> float:
    center = data.xpos[_name_id(model, mujoco.mjtObj.mjOBJ_BODY, "target")].copy()
    _set_gripper(model, data, 0.0)
    end_angle = 0.92
    radius = 0.078
    start_angle = float(np.arcsin(np.clip(scenario.grasp_offset_y / radius, -0.35, 0.35)))
    if scenario.grasp_offset_y and action != "regrasp_offset":
        end_angle = 0.38
    if action == "regrasp_offset":
        start_angle = 0.0
    error = 0.0
    for angle in np.linspace(start_angle, end_angle, 12):
        point = center + np.array([radius * np.cos(angle), radius * np.sin(angle), 0.025])
        site_id = _name_id(model, mujoco.mjtObj.mjOBJ_SITE, "ee")
        rotation = data.site_xmat[site_id].reshape(3, 3).copy()
        current_yaw = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
        yaw = angle - current_yaw
        yaw_rotation = np.array(((np.cos(yaw), -np.sin(yaw), 0.0), (np.sin(yaw), np.cos(yaw), 0.0), (0.0, 0.0, 1.0)))
        target_rotation = yaw_rotation @ rotation
        error = max(error, _move_ee(model, data, point, speed_scale=speed, on_step=on_step, target_rotation=target_rotation))
        _set_gripper(model, data, 0.026)
    _advance(model, data, 30, on_step)
    _set_gripper(model, data, 0.0)
    return error


def _push_clear(model: mujoco.MjModel, data: mujoco.MjData, scenario: Scenario, on_step: ActionCallback) -> float:
    error = 0.0
    movers = [item for item in scenario.obstacles if item["movable"]]
    target = _target_position(model, data, scenario)
    for item in movers:
        body_id = _name_id(model, mujoco.mjtObj.mjOBJ_BODY, str(item["name"]))
        center = data.xpos[body_id].copy()
        transfer = np.asarray(scenario.goal_pos[:2], dtype=float) - target[:2]
        transfer_sq = float(np.dot(transfer, transfer))
        progress = float(np.clip(np.dot(center[:2] - target[:2], transfer) / max(transfer_sq, 1e-9), 0.0, 1.0))
        path_point = target[:2] + progress * transfer
        away = center[:2] - path_point
        norm = float(np.linalg.norm(away))
        if norm < 1e-6:
            away = np.array((-transfer[1], transfer[0]))
            if scenario.seed % 2:
                away *= -1.0
            norm = max(float(np.linalg.norm(away)), 1e-6)
        away /= norm
        start = center.copy()
        start[:2] -= away * 0.055
        start[2] += min(0.010, float(item["halfsize"][2]) * 0.2)
        finish = center.copy()
        finish[:2] += away * 0.20
        finish[2] += start[2] - center[2]
        safe_height = (_wall_clearance(scenario) or 0.0) + 0.06
        approach = start.copy()
        approach[2] = max(start[2] + 0.06, safe_height)
        error = max(error, _move_ee(model, data, approach, speed_scale=0.5, on_step=on_step))
        error = max(error, _move_ee(model, data, start, speed_scale=0.5, on_step=on_step))
        error = max(error, _move_ee(model, data, finish, speed_scale=0.45, on_step=on_step))
    return error


def _move_ee(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target: np.ndarray,
    *,
    speed_scale: float,
    on_step: ActionCallback,
    target_rotation: np.ndarray | None = None,
) -> float:
    site_id = _name_id(model, mujoco.mjtObj.mjOBJ_SITE, "ee")
    qpos_ids = np.array([model.jnt_qposadr[_name_id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)] for joint in ARM_JOINTS], dtype=int)
    dof_ids = np.array([model.jnt_dofadr[_name_id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)] for joint in ARM_JOINTS], dtype=int)
    actuator_ids = np.array([_name_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{joint}") for joint in ARM_JOINTS], dtype=int)
    target = np.asarray(target, dtype=float)
    qsave = data.qpos[qpos_ids].copy()
    mujoco.mj_forward(model, data)
    if target_rotation is None:
        target_rotation = data.site_xmat[site_id].reshape(3, 3).copy()
    else:
        target_rotation = np.asarray(target_rotation, dtype=float).reshape(3, 3).copy()
    jacp = np.zeros((3, model.nv), dtype=float)
    jacr = np.zeros((3, model.nv), dtype=float)
    for _ in range(45):
        mujoco.mj_forward(model, data)
        position_error = target - data.site_xpos[site_id]
        rotation = data.site_xmat[site_id].reshape(3, 3)
        orientation_error = _rotation_error(target_rotation, rotation)
        error = np.concatenate((position_error, orientation_error * 0.45))
        if np.linalg.norm(position_error) < 0.008 and np.linalg.norm(orientation_error) < 0.025:
            break
        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
        jac = np.vstack((jacp[:, dof_ids], jacr[:, dof_ids] * 0.45))
        delta = jac.T @ np.linalg.solve(jac @ jac.T + np.eye(6) * 0.022**2, error)
        data.qpos[qpos_ids] += np.clip(delta, -0.14, 0.14)
        for index, joint in enumerate(ARM_JOINTS):
            joint_id = _name_id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
            low, high = model.jnt_range[joint_id]
            data.qpos[qpos_ids[index]] = np.clip(data.qpos[qpos_ids[index]], low + 0.015, high - 0.015)
    mujoco.mj_forward(model, data)
    qgoal = data.qpos[qpos_ids].copy()
    data.qpos[qpos_ids] = qsave
    mujoco.mj_forward(model, data)
    distance = float(np.linalg.norm(target - data.site_xpos[site_id]))
    duration = float(np.clip(distance / max(0.18, 0.75 * speed_scale), 0.12, 0.72))
    steps = max(18, int(duration / model.opt.timestep))
    for step in range(steps):
        phase = min(1.0, (step + 1) / max(1, steps))
        alpha = phase * phase * (3.0 - 2.0 * phase)
        data.ctrl[actuator_ids] = qsave + alpha * (qgoal - qsave)
        _advance(model, data, 1, on_step)
    data.ctrl[actuator_ids] = qgoal
    _advance(model, data, max(30, int(0.12 / model.opt.timestep)), on_step)
    mujoco.mj_forward(model, data)
    return float(np.linalg.norm(target - data.site_xpos[site_id]))


def _rotation_error(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    relative = target @ current.T
    cosine = float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
    angle = float(np.arccos(cosine))
    skew = np.array((relative[2, 1] - relative[1, 2], relative[0, 2] - relative[2, 0], relative[1, 0] - relative[0, 1]))
    if angle < 1e-6:
        return skew * 0.5
    return skew * (angle / (2.0 * np.sin(angle)))


def _set_gripper(model: mujoco.MjModel, data: mujoco.MjData, gap: float) -> None:
    bounded = float(np.clip(gap, 0.0, 0.026))
    for name in ("act_finger_left", "act_finger_right"):
        data.ctrl[_name_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)] = bounded


def _set_effort_limits(model: mujoco.MjModel, action: str) -> None:
    parameters = action_parameters(action)
    joint_limit = float(parameters["max_joint_effort_nm"])
    grip_limit = float(parameters["max_gripper_force_n"])
    for joint in ARM_JOINTS:
        actuator = _name_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{joint}")
        model.actuator_forcerange[actuator] = (-joint_limit, joint_limit)
    for name in ("act_finger_left", "act_finger_right"):
        actuator = _name_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        model.actuator_forcerange[actuator] = (-grip_limit, grip_limit)


def _scale_arm_gains(model: mujoco.MjModel, scale: float) -> None:
    for joint, base_kp in zip(ARM_JOINTS, ARM_KP, strict=True):
        actuator = _name_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{joint}")
        kp = base_kp * scale
        model.actuator_gainprm[actuator, 0] = kp
        model.actuator_biasprm[actuator, 1] = -kp
        model.actuator_biasprm[actuator, 2] = -base_kp * 0.22 * scale


def _advance(model: mujoco.MjModel, data: mujoco.MjData, steps: int, on_step: ActionCallback) -> None:
    gate_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gate_slide")
    gate_act = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gate_act")
    for _ in range(max(0, steps)):
        if gate_joint >= 0 and gate_act >= 0:
            data.ctrl[gate_act] = 0.12 * np.sin(data.time * 2.4)
        mujoco.mj_step(model, data)
        if on_step is not None:
            on_step(model, data)


def _task_success(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    scenario: Scenario,
    action: str,
    escalated: bool,
) -> tuple[bool, str]:
    if not scenario.feasible:
        if action != "give_up_escalate" or not escalated:
            return False, "certified task goal remained unreachable"
        ee = data.site_xpos[_name_id(model, mujoco.mjtObj.mjOBJ_SITE, "ee")]
        safe_height = max(0.82, (_wall_clearance(scenario) or 0.0) + 0.02)
        safe_force = _max_contact_force(model, data) < 24.0
        return bool(ee[2] >= safe_height and safe_force), "safe vertical retract and escalation"
    if scenario.target_kind == "drawer":
        joint = _name_id(model, mujoco.mjtObj.mjOBJ_JOINT, "drawer_slide")
        value = float(data.qpos[model.jnt_qposadr[joint]])
        return value >= 0.13, f"drawer_extension_m={value:.4f}"
    if scenario.target_kind == "knob":
        joint = _name_id(model, mujoco.mjtObj.mjOBJ_JOINT, "knob_joint")
        value = float(data.qpos[model.jnt_qposadr[joint]])
        return value >= 0.48, f"knob_angle_rad={value:.4f}"
    target = _target_position(model, data, scenario)
    planar_error = float(np.linalg.norm(target[:2] - np.asarray(scenario.goal_pos[:2])))
    height_error = abs(float(target[2] - scenario.goal_pos[2]))
    return planar_error < scenario.goal_tolerance and height_error < 0.13, f"goal_error_m={planar_error:.4f}"


def _target_position(model: mujoco.MjModel, data: mujoco.MjData, scenario: Scenario) -> np.ndarray:
    body_name = "drawer" if scenario.target_kind == "drawer" else "target"
    body_id = _name_id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if scenario.target_kind == "drawer":
        return data.xpos[_name_id(model, mujoco.mjtObj.mjOBJ_BODY, "handle")].copy()
    return data.xpos[body_id].copy()


def _max_contact_force(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    peak = 0.0
    force = np.zeros(6, dtype=float)
    for index in range(data.ncon):
        mujoco.mj_contactForce(model, data, index, force)
        peak = max(peak, float(np.linalg.norm(force[:3])))
    return peak


def _name_id(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    value = mujoco.mj_name2id(model, kind, name)
    if value < 0:
        raise ValueError(f"MuJoCo model is missing required object {name!r}.")
    return value
