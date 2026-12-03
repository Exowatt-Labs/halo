"""Episode construction, exact-state snapshots, and paired physics rollouts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from .actions import ACTION_NAMES, ARM_JOINTS, execute_action, run_nominal_attempt
from .mjcf_builder import Scenario, build_mjcf, make_scenario, scene_parameters

INTEGRATION_STATE = mujoco.mjtState.mjSTATE_INTEGRATION


@dataclass
class Episode:
    scenario: Scenario
    model: mujoco.MjModel
    data: mujoco.MjData
    xml: str
    state: np.ndarray
    observation: dict[str, Any]
    failure_history: list[dict[str, Any]]
    model_parameters: dict[str, Any]
    xml_sha256: str


def build_episode(family: str, seed: int) -> Episode:
    """Construct a procedural scene, run one nominal failure, and snapshot it."""
    scenario = make_scenario(family, seed)
    xml = build_mjcf(scenario)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    _set_initial_controls(model, data)
    if scenario.contact_bounce:
        joint_name = "knob_joint" if scenario.target_kind == "knob" else "target_free"
        joint_id = _id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        dof_id = model.jnt_dofadr[joint_id]
        sign = -1.0 if scenario.seed % 2 else 1.0
        if scenario.target_kind == "knob":
            data.qvel[dof_id] = sign * 0.18
        else:
            data.qvel[dof_id + 1] = sign * 0.045
    for _ in range(45):
        mujoco.mj_step(model, data)
    attempt = run_nominal_attempt(model, data, scenario)
    for obstacle in scenario.obstacles:
        if not obstacle["movable"]:
            continue
        name = str(obstacle["name"])
        joint_id = _id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_free")
        qpos_address = model.jnt_qposadr[joint_id]
        dof_address = model.jnt_dofadr[joint_id]
        data.qpos[qpos_address : qpos_address + 3] = np.asarray(obstacle["pos"], dtype=float)
        data.qpos[qpos_address + 3 : qpos_address + 7] = (1.0, 0.0, 0.0, 0.0)
        data.qvel[dof_address : dof_address + 6] = 0.0
    mujoco.mj_forward(model, data)
    state_size = mujoco.mj_stateSize(model, INTEGRATION_STATE)
    state = np.empty(state_size, dtype=np.float64)
    mujoco.mj_getState(model, data, state, INTEGRATION_STATE)
    model_parameters = {
        "body_mass": model.body_mass.tolist(),
        "body_inertia": model.body_inertia.tolist(),
        "geom_friction": model.geom_friction.tolist(),
        "joint_damping": model.dof_damping.tolist(),
    }
    observation = observe_episode(model, data, scenario, attempt, [attempt])
    return Episode(
        scenario=scenario,
        model=model,
        data=data,
        xml=xml,
        state=state,
        observation=observation,
        failure_history=[attempt],
        model_parameters=model_parameters,
        xml_sha256=hashlib.sha256(xml.encode("utf-8")).hexdigest(),
    )


def observe_episode(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    scenario: Scenario,
    nominal: dict[str, Any],
    failure_history: list[dict[str, Any]],
) -> dict[str, Any]:
    """Extract sensor-like task telemetry without exposing feasibility or labels."""
    mujoco.mj_forward(model, data)
    joints = {}
    for name in ARM_JOINTS:
        joint_id = _id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        qpos_id = model.jnt_qposadr[joint_id]
        dof_id = model.jnt_dofadr[joint_id]
        joints[name] = {
            "angle_rad": float(data.qpos[qpos_id]),
            "velocity_rad_s": float(data.qvel[dof_id]),
            "actuator_torque_nm": float(data.qfrc_actuator[dof_id]),
        }
    ee_id = _id(model, mujoco.mjtObj.mjOBJ_SITE, "ee")
    ee_pose = {
        "position_m": data.site_xpos[ee_id].astype(float).tolist(),
        "rotation_matrix": data.site_xmat[ee_id].reshape(3, 3).astype(float).tolist(),
    }
    target_name = "drawer" if scenario.target_kind == "drawer" else "target"
    target_id = _id(model, mujoco.mjtObj.mjOBJ_BODY, target_name)
    target_pos = data.xpos[target_id].astype(float).tolist()
    target_vel = _body_linear_velocity(model, data, target_id).tolist()
    target_orientation = data.xquat[target_id].astype(float).tolist()
    if scenario.target_kind == "drawer":
        handle_id = _id(model, mujoco.mjtObj.mjOBJ_BODY, "handle")
        target_pos = data.xpos[handle_id].astype(float).tolist()
        target_vel = _body_linear_velocity(model, data, handle_id).tolist()
        target_orientation = data.xquat[handle_id].astype(float).tolist()
    left_q = data.qpos[model.jnt_qposadr[_id(model, mujoco.mjtObj.mjOBJ_JOINT, "finger_left")]]
    right_q = data.qpos[model.jnt_qposadr[_id(model, mujoco.mjtObj.mjOBJ_JOINT, "finger_right")]]
    gripper_width = max(0.0, 0.070 - float(left_q + right_q))
    obstacles = []
    for obstacle in scenario.obstacles:
        name = str(obstacle["name"])
        if obstacle["movable"]:
            body_id = _id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            pos = data.xpos[body_id].astype(float).tolist()
            vel = _body_linear_velocity(model, data, body_id).tolist()
        else:
            pos = list(obstacle["pos"])
            vel = [0.0, 0.0, 0.0]
        obstacles.append({
            "name": name,
            "kind": obstacle["kind"],
            "position_m": pos,
            "velocity_m_s": vel,
            "halfsize_m": list(obstacle["halfsize"]),
            "movable": bool(obstacle["movable"]),
        })
    gate_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gate_slide")
    if gate_id >= 0:
        obstacles.append({
            "name": "transient_gate",
            "kind": "moving_gate",
            "position_m": [scenario.transient_gate_x, float(data.qpos[model.jnt_qposadr[gate_id]]), 0.70],
            "velocity_m_s": [0.0, float(data.qvel[model.jnt_dofadr[gate_id]]), 0.0],
            "halfsize_m": [0.018, 0.055, 0.09],
            "movable": True,
        })
    contacts = _contact_summary(model, data)
    transient_obstacles = [item for item in obstacles if item["kind"] == "moving_gate"]
    moving_obstacle_speed = max(
        (float(np.linalg.norm(item["velocity_m_s"])) for item in transient_obstacles),
        default=0.0,
    )
    movable_obstacle_count = sum(bool(item["movable"]) and item["kind"] != "moving_gate" for item in obstacles)
    goal_distance = float(np.linalg.norm(np.asarray(target_pos[:2]) - np.asarray(scenario.goal_pos[:2])))
    return {
        "task_family": scenario.family,
        "workspace_frame": "table_base_meters; x forward, y lateral, z up",
        "robot": {"dof": 6, "joint_telemetry": joints, "end_effector_pose": ee_pose},
        "gripper": {
            "type": "parallel_jaw",
            "opening_width_m": gripper_width,
            "slip_displacement_m": float(nominal["target_displacement_m"]),
            "nominal_grip_force_estimate_n": float(nominal["max_contact_force_n"]),
            "grasp_lateral_offset_m": float(scenario.grasp_offset_y),
        },
        "target": {
            "kind": scenario.target_kind,
            "position_m": target_pos,
            "velocity_m_s": target_vel,
            "orientation_wxyz": target_orientation,
            "halfsize_m": list(scenario.target_halfsize),
            "goal_position_m": list(scenario.goal_pos),
            "goal_tolerance_m": scenario.goal_tolerance,
            "nominal_displacement_m": float(nominal["target_displacement_m"]),
        },
        "obstacles": obstacles,
        "obstacle_count": len(obstacles),
        "movable_obstacle_count": movable_obstacle_count,
        "moving_obstacle_count": len(transient_obstacles),
        "moving_obstacle_speed_m_s": moving_obstacle_speed,
        "goal_distance_m": goal_distance,
        "contacts": contacts,
        "failure_code": nominal["failure_code"],
        "failure_history": failure_history,
        "attempt_count": len(failure_history),
        "elapsed_time_s": float(data.time),
        "safety": {"observed_peak_contact_force_n": contacts["peak_force_n"], "force_limit_n": 24.0},
        "control_notes": {
            "position_control_hz": 500,
            "nominal_path": "direct Cartesian approach and unadapted contact attempt",
            "observation_noise_model": "small paired perturbations are applied only during counterfactual rollouts",
        },
    }


def run_counterfactuals(episode: Episode, k_seeds: int = 3) -> dict[str, Any]:
    """Score all actions from the exact snapshot under paired model perturbations."""
    if k_seeds < 1:
        raise ValueError("k_seeds must be at least 1.")
    model, data = episode.model, episode.data
    base_mass = model.body_mass.copy()
    base_inertia = model.body_inertia.copy()
    base_friction = model.geom_friction.copy()
    state = episode.state
    initial_movers = _movable_positions(model, data, episode.scenario)
    results: dict[str, list[dict[str, Any]]] = {name: [] for name in ACTION_NAMES}
    seed_records: list[dict[str, Any]] = []

    for perturb_index in range(k_seeds):
        perturb_seed = episode.scenario.seed * 1009 + perturb_index * 9176 + 31
        rng = np.random.default_rng(perturb_seed)
        mass_scale = float(rng.uniform(0.92, 1.08))
        friction_scale = float(rng.uniform(0.72, 1.28))
        joint_noise = rng.normal(0.0, 0.0012, size=len(ARM_JOINTS))
        model.body_mass[:] = base_mass
        model.body_inertia[:] = base_inertia
        model.geom_friction[:] = base_friction
        _perturb_model(model, episode.scenario, mass_scale, friction_scale)
        seed_records.append({
            "seed": int(perturb_seed),
            "mass_scale": mass_scale,
            "friction_scale": friction_scale,
            "joint_position_noise_std_rad": 0.0012,
        })
        for action in ACTION_NAMES:
            mujoco.mj_setState(model, data, state, INTEGRATION_STATE)
            _apply_joint_noise(model, data, joint_noise)
            mujoco.mj_forward(model, data)
            action_result = execute_action(model, data, episode.scenario, action)
            collateral = _collateral_displacement(
                model, data, episode.scenario, initial_movers,
                ignore_intended=action == "push_clear_obstacle",
            )
            intervention_bonus = _intended_clearance_bonus(model, data, episode.scenario, action_result, initial_movers) if action == "push_clear_obstacle" else 0.0
            reward, reward_parts = physics_reward(
                model, data, episode.scenario, action, action_result, collateral,
                intervention_bonus=intervention_bonus,
            )
            action_result["reward"] = reward
            action_result["reward_components"] = reward_parts
            action_result["collateral_disturbance_m"] = collateral
            results[action].append(action_result)

    means = {name: float(np.mean([result["reward"] for result in values])) for name, values in results.items()}
    gold_action = max(ACTION_NAMES, key=lambda name: (means[name], -ACTION_NAMES.index(name)))
    spread = float(max(means.values()) - min(means.values()))
    return {
        "action_rewards": means,
        "action_rollouts": results,
        "gold_action": gold_action,
        "reward_spread": spread,
        "perturbation_seeds": seed_records,
    }


def physics_reward(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    scenario: Scenario,
    action: str,
    result: dict[str, Any],
    collateral: float,
    *,
    intervention_bonus: float = 0.0,
) -> tuple[float, dict[str, float]]:
    """Combine task outcome, safety, collateral disturbance, and time from physics."""
    success = bool(result["success"])
    if scenario.feasible:
        task_score = 0.72 if success else -0.30
        if action == "give_up_escalate":
            task_score = -1.0
        elif not success:
            task_score += _progress_bonus(model, data, scenario, result)
    else:
        task_score = 0.84 if success and action == "give_up_escalate" else -0.66
    force_ratio = float(result["max_contact_force_n"]) / float(result["force_limit_n"])
    safety_penalty = min(0.55, max(0.0, force_ratio - 0.10) * 0.10)
    if force_ratio > 1.0:
        safety_penalty += 0.08
    disturbance_penalty = min(0.36, collateral * 0.85)
    if scenario.target_kind == "tower":
        body_id = _id(model, mujoco.mjtObj.mjOBJ_BODY, "target")
        quat = data.xquat[body_id]
        upright_cos = 1.0 - 2.0 * (float(quat[1]) ** 2 + float(quat[2]) ** 2)
        disturbance_penalty += min(0.42, max(0.0, 0.82 - upright_cos) * 1.1)
    time_bonus = 0.035 * max(0.0, 1.0 - min(float(result["steps"]) / 2000.0, 1.0))
    gate_start = result.get("transient_gate_y_before_m")
    gate_end = result.get("transient_gate_y_after_m")
    wait_clearance_bonus = 0.0
    if (
        action == "wait_for_clear"
        and scenario.transient_gate
        and gate_start is not None
        and abs(float(gate_start)) <= 0.09
        and float(result.get("transient_gate_max_abs_y_m", abs(float(gate_end or 0.0)))) > 0.09
    ):
        wait_clearance_bonus = 0.30
    corrective_grasp_bonus = 0.70 if action == "regrasp_offset" and scenario.grasp_offset_y != 0.0 and success else 0.0
    reward = float(np.clip(task_score - safety_penalty - disturbance_penalty + time_bonus + intervention_bonus + wait_clearance_bonus + corrective_grasp_bonus, -1.0, 1.0))
    return reward, {
        "task_score": float(task_score),
        "safety_penalty": float(safety_penalty),
        "disturbance_penalty": float(disturbance_penalty),
        "time_bonus": float(time_bonus),
        "intervention_bonus": float(intervention_bonus),
        "wait_clearance_bonus": float(wait_clearance_bonus),
        "corrective_grasp_bonus": float(corrective_grasp_bonus),
        "force_ratio": float(force_ratio),
    }


def build_decision(family: str, seed: int, k_seeds: int = 3, split: str = "train") -> dict[str, Any]:
    """Build a complete raw decision record with counterfactual physics labels."""
    episode = build_episode(family, seed)
    counterfactuals = run_counterfactuals(episode, k_seeds)
    return {
        "id": f"{split}-{family}-{seed:08d}",
        "split": split,
        "scenario": scene_parameters(episode.scenario),
        "observation": episode.observation,
        "snapshot": {
            "state_spec": "mjSTATE_INTEGRATION",
            "integration_state_f64": episode.state.tolist(),
            "model_rebuild": "unblocksim.mjcf_builder.build_mjcf(scenario)",
            "model_xml_sha256": episode.xml_sha256,
        },
        "counterfactuals": counterfactuals,
        "metadata": {
            "seed": int(seed),
            "family": family,
            "feasible": bool(episode.scenario.feasible),
            "infeasible_kind": episode.scenario.infeasible_kind,
            "gold_action": counterfactuals["gold_action"],
            "reward_spread": counterfactuals["reward_spread"],
            "k_perturbation_seeds": k_seeds,
            "label_source": "paired MuJoCo counterfactual rollouts",
        },
    }


def build_prompt(record: dict[str, Any]) -> str:
    """Create a shared structured decision prompt without hidden labels."""
    obs = record["observation"]
    target = obs["target"]
    robot = obs["robot"]
    gripper = obs["gripper"]
    contacts = obs["contacts"]
    joints = robot["joint_telemetry"]

    def vector(values: list[float]) -> list[float]:
        return [round(float(value), 3) for value in values]

    rotation = robot["end_effector_pose"]["rotation_matrix"]
    pair_forces: dict[tuple[str, str], float] = {}
    for pair in contacts["pairs"]:
        key = tuple(sorted(str(name) for name in pair["geoms"]))
        pair_forces[key] = max(pair_forces.get(key, 0.0), float(pair["force_n"]))
    compact_pairs = [
        {"geoms": list(key), "force_n": round(force, 1)}
        for key, force in sorted(pair_forces.items(), key=lambda item: item[1], reverse=True)[:2]
    ]
    target_xy = np.asarray(target["position_m"][:2], dtype=float)
    priority_kinds = {"overhead", "corridor_blocker", "moving_gate"}
    relevant_obstacles = sorted(
        obs["obstacles"],
        key=lambda item: (
            str(item["kind"]) not in priority_kinds,
            float(np.linalg.norm(np.asarray(item["position_m"][:2], dtype=float) - target_xy)),
        ),
    )[:6]
    compact_obstacles = []
    for item in relevant_obstacles:
        obstacle = {
            "name": item["name"],
            "kind": item["kind"],
            "p_m": vector(item["position_m"]),
            "halfsize_m": vector(item["halfsize_m"]),
        }
        velocity = vector(item["velocity_m_s"])
        if item["movable"]:
            obstacle["movable"] = True
        if any(velocity):
            obstacle["v_m_s"] = velocity
        compact_obstacles.append(obstacle)
    ee_rpy = [
        round(float(np.arctan2(rotation[2][1], rotation[2][2])), 3),
        round(float(np.arctan2(-rotation[2][0], np.hypot(rotation[2][1], rotation[2][2]))), 3),
        round(float(np.arctan2(rotation[1][0], rotation[0][0])), 3),
    ]

    state = {
        "task": obs["task_family"],
        "failure": obs["failure_code"],
        "attempts": obs["attempt_count"],
        "elapsed_s": round(float(obs["elapsed_time_s"]), 2),
        "target": {
            "kind": target["kind"],
            "p_m": vector(target["position_m"]),
            "v_m_s": vector(target["velocity_m_s"]),
            "goal_m": vector(target["goal_position_m"]),
            "quat_wxyz": vector(target["orientation_wxyz"]),
            "halfsize_m": vector(target["halfsize_m"]),
            "tol_m": target["goal_tolerance_m"],
        },
        "robot": {
            "ee_p_m": vector(robot["end_effector_pose"]["position_m"]),
            "ee_rpy_rad": ee_rpy,
            "q_rad": vector([item["angle_rad"] for item in joints.values()]),
            "dq_rad_s": vector([item["velocity_rad_s"] for item in joints.values()]),
            "tau_nm": vector([item["actuator_torque_nm"] for item in joints.values()]),
        },
        "gripper": {
            "width_m": round(float(gripper["opening_width_m"]), 3),
            "slip_m": round(float(gripper["slip_displacement_m"]), 3),
            "grasp_lateral_offset_m": round(float(gripper["grasp_lateral_offset_m"]), 3),
            "nominal_force_n": round(float(gripper["nominal_grip_force_estimate_n"]), 1),
        },
        "contacts": {
            "count": contacts["contact_count"],
            "peak_n": round(float(contacts["peak_force_n"]), 1),
            "pairs": compact_pairs,
        },
        "obstacle_count": obs["obstacle_count"],
        "movable_obstacle_count": obs["movable_obstacle_count"],
        "moving_obstacle_count": obs["moving_obstacle_count"],
        "moving_obstacle_speed_m_s": round(float(obs["moving_obstacle_speed_m_s"]), 4),
        "goal_distance_m": round(float(obs["goal_distance_m"]), 3),
        "obstacles": compact_obstacles,
        "history": [
            {
                "failure": item["failure_code"],
                "peak_n": round(float(item["max_contact_force_n"]), 1),
            }
            for item in obs["failure_history"]
        ],
    }
    lines = [
        "You control a six-joint tabletop arm after a stalled attempt. Use measured state only; no feasibility flag, oracle action, or hidden subtype is supplied.",
        "Actions: retry; regrasp_offset (shift); re_approach_high (lift); push_clear_obstacle (nudge); reduce_speed_compliant (slow); re_plan_alternate (side route); wait_for_clear (hold); give_up_escalate (retract/help).",
        "Use meters (x forward, y lateral, z up) and radians. Respect limits: offset/backoff <=0.02/0.08m; clearance/sweep/lateral <=0.30/0.16/0.40m; speed 0.25-1, gain 0.3-1, wait <=0.8s, force <=24N.",
        "Sensor keys: p=position, v=velocity, q/dq=joint angle/speed, tau=torque; halfsize is extent from center. Obstacles lists up to six relevant items (count is total); movable:true marks pushable clutter, while moving_gate is transient.",
        "Return exactly one JSON object with keys action, params, reason. Cite at least two measured values; escalate only when safe completion appears infeasible. Do not invent observations or outcomes.",
        "Prefer the smallest action that reduces measured failure risk while preserving the target pose and unrelated scene objects.",
        "Sensor state:",
        json_line(state),
        "Schema: {\"action\":\"listed action\",\"params\":{\"bounded_parameter\":value},\"reason\":\"brief, evidence-based rationale\"}.",
    ]
    return "\n".join(lines)


def restore_episode_state(episode: Episode) -> None:
    """Restore the captured integration state and refresh derived MuJoCo fields."""
    mujoco.mj_setState(episode.model, episode.data, episode.state, INTEGRATION_STATE)
    mujoco.mj_forward(episode.model, episode.data)


def _set_initial_controls(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    for joint, angle in zip(ARM_JOINTS, (0.0, -2.893, 2.451, 0.0, 0.442, 0.0), strict=True):
        joint_id = _id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        actuator_id = _id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{joint}")
        data.qpos[model.jnt_qposadr[joint_id]] = angle
        data.ctrl[actuator_id] = angle
    for name in ("act_finger_left", "act_finger_right"):
        data.ctrl[_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)] = 0.0
    mujoco.mj_forward(model, data)


def _perturb_model(model: mujoco.MjModel, scenario: Scenario, mass_scale: float, friction_scale: float) -> None:
    body_names = ["drawer" if scenario.target_kind == "drawer" else "target"]
    body_names.extend(str(item["name"]) for item in scenario.obstacles if item["movable"])
    for name in body_names:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id >= 0 and model.body_mass[body_id] > 0:
            model.body_mass[body_id] *= mass_scale
            model.body_inertia[body_id] *= mass_scale
    geom_names = ["target_geom", "finger_left_geom", "finger_right_geom"]
    for name in geom_names:
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if geom_id >= 0:
            model.geom_friction[geom_id, 0] *= friction_scale


def _apply_joint_noise(model: mujoco.MjModel, data: mujoco.MjData, noise: np.ndarray) -> None:
    for joint, value in zip(ARM_JOINTS, noise, strict=True):
        joint_id = _id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        data.qpos[model.jnt_qposadr[joint_id]] += float(value)
        data.qvel[model.jnt_dofadr[joint_id]] += float(value * 2.0)


def _progress_bonus(model: mujoco.MjModel, data: mujoco.MjData, scenario: Scenario, result: dict[str, Any]) -> float:
    if scenario.target_kind == "drawer":
        joint = _id(model, mujoco.mjtObj.mjOBJ_JOINT, "drawer_slide")
        extension = float(data.qpos[model.jnt_qposadr[joint]])
        return min(0.18, max(0.0, extension) * 0.8)
    if scenario.target_kind == "knob":
        joint = _id(model, mujoco.mjtObj.mjOBJ_JOINT, "knob_joint")
        angle = float(data.qpos[model.jnt_qposadr[joint]])
        return min(0.18, max(0.0, angle) * 0.18)
    start = np.asarray(result["target_before"][:2], dtype=float)
    end = np.asarray(result["target_after"][:2], dtype=float)
    goal = np.asarray(scenario.goal_pos[:2], dtype=float)
    before_error = float(np.linalg.norm(start - goal))
    after_error = float(np.linalg.norm(end - goal))
    return min(0.18, max(0.0, before_error - after_error) * 0.7)


def _movable_positions(model: mujoco.MjModel, data: mujoco.MjData, scenario: Scenario) -> dict[str, np.ndarray]:
    positions = {}
    for item in scenario.obstacles:
        if item["movable"]:
            body_id = _id(model, mujoco.mjtObj.mjOBJ_BODY, str(item["name"]))
            positions[str(item["name"])] = data.xpos[body_id].copy()
    return positions


def _collateral_displacement(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    scenario: Scenario,
    initial: dict[str, np.ndarray],
    *,
    ignore_intended: bool = False,
) -> float:
    if ignore_intended:
        return 0.0
    total = 0.0
    for name, position in initial.items():
        body_id = _id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        total += float(np.linalg.norm(data.xpos[body_id] - position))
    return total


def _intended_clearance_bonus(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    scenario: Scenario,
    result: dict[str, Any],
    initial: dict[str, np.ndarray],
) -> float:
    """Reward a deliberate clutter push only when it increases target clearance."""
    start = np.asarray(result["target_before"][:2], dtype=float)
    goal = np.asarray(scenario.goal_pos[:2], dtype=float)
    path = goal - start
    path_sq = float(np.dot(path, path))

    def path_clearance(point: np.ndarray) -> float:
        fraction = float(np.clip(np.dot(point - start, path) / max(path_sq, 1e-9), 0.0, 1.0))
        nearest = start + fraction * path
        return float(np.linalg.norm(point - nearest))

    gain = 0.0
    for name, before in initial.items():
        before_clearance = path_clearance(before[:2])
        if before_clearance > 0.12:
            continue
        body_id = _id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        after_clearance = path_clearance(data.xpos[body_id, :2])
        gain += max(0.0, after_clearance - before_clearance)
    return min(0.65, gain * 5.0)


def _body_linear_velocity(model: mujoco.MjModel, data: mujoco.MjData, body_id: int) -> np.ndarray:
    velocity = np.zeros(6, dtype=float)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body_id, velocity, 0)
    return velocity[3:].copy()


def _contact_summary(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, Any]:
    force = np.zeros(6, dtype=float)
    peak = 0.0
    pairs = []
    for index in range(data.ncon):
        mujoco.mj_contactForce(model, data, index, force)
        magnitude = float(np.linalg.norm(force[:3]))
        peak = max(peak, magnitude)
        contact = data.contact[index]
        name1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom1)) or f"geom_{contact.geom1}"
        name2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom2)) or f"geom_{contact.geom2}"
        pairs.append({"geoms": [name1, name2], "force_n": magnitude})
    pairs.sort(key=lambda item: item["force_n"], reverse=True)
    return {"contact_count": int(data.ncon), "peak_force_n": peak, "pairs": pairs[:12]}


def json_line(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _id(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    value = mujoco.mj_name2id(model, kind, name)
    if value < 0:
        raise ValueError(f"MuJoCo model is missing required object {name!r}.")
    return value
