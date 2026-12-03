"""Episode construction, exact-state snapshots, paired counterfactual rollouts and certified physics labels."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from . import geometry as geo
from .actions import ACTION_NAMES, ARM_JOINTS, Runtime, execute_action, run_nominal_attempt
from .mjcf_builder import FORCE_LIMIT_N, Scenario, _hash_unit, build_mjcf, make_scenario, scene_parameters
from .prompting import build_prompt  # noqa: F401 -- re-exported for callers that build prompts from records.

INTEGRATION_STATE = mujoco.mjtState.mjSTATE_INTEGRATION
HOME_Q = (0.0, -2.893, 2.451, 0.0, 0.442, 0.0)
PRIOR_RATE = 0.35
PRIOR_CANDIDATES = ("retry", "regrasp_offset", "reduce_speed_compliant", "re_approach_high")
ACTIVE_ACTIONS = tuple(name for name in ACTION_NAMES if name != "give_up_escalate")
RESAMPLE_STRIDE = 1_000_003
MAX_RESAMPLES = 6
NEAR_OPTIMAL_REGRET = 0.05
ROLLOUT_KEYS = (
    "success", "progress", "progress_ratio", "safety_violation", "safety_stop", "fragile_knocked", "target_dropped",
    "peak_n", "env_force_n", "grip_force_n", "max_contact_force_n", "force_limit_n", "track_err_m", "slip_m",
    "disturbance_m", "duration_s", "steps", "failure_code", "success_detail", "escalated", "reward", "reward_components",
)


@dataclass
class Episode:
    scenario: Scenario
    model: mujoco.MjModel
    data: mujoco.MjData
    xml: str
    state: np.ndarray
    observation: dict[str, Any]
    nominal: dict[str, Any]
    failure_history: list[dict[str, Any]]
    grasp_offset_m: float
    gate_open_time: float | None
    xml_sha256: str


def _id(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    value = mujoco.mj_name2id(model, kind, name)
    if value < 0:
        raise ValueError(f"MuJoCo model is missing required object {name!r}.")
    return value


def _set_initial_controls(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    for joint, angle in zip(ARM_JOINTS, HOME_Q, strict=True):
        joint_id = _id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        data.qpos[model.jnt_qposadr[joint_id]] = angle
        data.ctrl[_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{joint}")] = angle
    for name in ("act_finger_left", "act_finger_right"):
        data.ctrl[_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)] = 0.0
    mujoco.mj_forward(model, data)


def _get_state(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    state = np.empty(mujoco.mj_stateSize(model, INTEGRATION_STATE), dtype=np.float64)
    mujoco.mj_getState(model, data, state, INTEGRATION_STATE)
    return state


def _prior_plan(family: str, seed: int) -> tuple[int, list[str]]:
    """Deterministic ~35% of episodes get one or two physically executed prior recovery attempts.

    Returns the wanted number of failed priors and the candidate order; a candidate that would succeed is undone and
    skipped (a solved task is not a recovery state).
    """
    draw = _hash_unit("prior", family, seed)
    if draw >= PRIOR_RATE:
        return 0, []
    count = 1 if draw < PRIOR_RATE * 0.6 else 2
    order = sorted(PRIOR_CANDIDATES, key=lambda name: _hash_unit("prior-order", family, seed, name))
    return count, order


def build_episode(family: str, seed: int, *, with_priors: bool = True) -> Episode:
    """Construct a procedural scene, run the nominal attempt (and real prior recoveries), then snapshot it."""
    scenario = make_scenario(family, seed)
    xml = build_mjcf(scenario)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    _set_initial_controls(model, data)
    for _ in range(60):
        mujoco.mj_step(model, data)
    nominal = run_nominal_attempt(model, data, scenario)
    history: list[dict[str, Any]] = []
    wanted, plan = _prior_plan(family, seed) if with_priors else (0, [])
    for action in plan:
        if len(history) >= wanted:
            break
        saved = _get_state(model, data)
        result = execute_action(model, data, scenario, action, grasp_offset_m=float(nominal["grasp_offset_m"]))
        if result["success"]:
            mujoco.mj_setState(model, data, saved, INTEGRATION_STATE)
            mujoco.mj_forward(model, data)
            continue
        history.append({
            "action": action,
            "outcome": result["failure_code"],
            "peak_n": float(result["peak_n"]),
            "progress_ratio": float(result["progress_ratio"]),
        })
    gate_open_time = None
    if scenario.gate is not None:
        adr = int(model.numeric_adr[_id(model, mujoco.mjtObj.mjOBJ_NUMERIC, "gate_open_time")])
        gate_open_time = float(data.time) + float(scenario.gate["closed_s"])
        model.numeric_data[adr] = gate_open_time
    mujoco.mj_forward(model, data)
    state = _get_state(model, data)
    observation = observe_episode(model, data, scenario, nominal, history)
    return Episode(
        scenario=scenario,
        model=model,
        data=data,
        xml=xml,
        state=state,
        observation=observation,
        nominal=nominal,
        failure_history=history,
        grasp_offset_m=float(nominal["grasp_offset_m"]),
        gate_open_time=gate_open_time,
        xml_sha256=hashlib.sha256(xml.encode("utf-8")).hexdigest(),
    )


def _r(value: float, digits: int) -> float:
    rounded = round(float(value), digits)
    return 0.0 if rounded == 0 else rounded


def _vec(values: Any, digits: int = 3) -> list[float]:
    return [_r(v, digits) for v in values]


def observe_episode(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    scenario: Scenario,
    nominal: dict[str, Any],
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    """Family-blind, anonymized telemetry: no task name, no internal object names, no feasibility or labels."""
    mujoco.mj_forward(model, data)
    rt = Runtime(model, data, scenario)
    env = rt.envelope()
    relations = rt.relations(env)
    reference = rt.target_pos() if rt.kind == "free" else rt.grasp_pos()
    statics = sorted((item for item in relations if item["kind"] != "moving"), key=lambda item: float(np.linalg.norm(item["center"] - reference)))
    tokens = {f"obs_{item['index']}": f"obj_{rank}" for rank, item in enumerate(statics)}
    obstacles = []
    ordered = statics + [item for item in relations if item["kind"] == "moving"]
    for item in ordered:
        lo, hi = item["box"]
        name = "gate" if item["kind"] == "moving" else tokens[f"obs_{item['index']}"]
        entry: dict[str, Any] = {
            "name": name,
            "kind": item["kind"],
            "p_m": _vec((lo + hi) / 2),
            "halfsize_m": _vec((hi - lo) / 2),
        }
        if item["kind"] != "fixed":
            velocity = np.zeros(6)
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, item["body"], velocity, 0)
            if float(np.linalg.norm(velocity[3:])) > 1e-3:
                entry["v_m_s"] = _vec(velocity[3:])
        entry["intersects_carry_path"] = item["intersects_carry_path"]
        entry["blocks_target_motion"] = item["blocks_target_motion"]
        entry["encloses_goal"] = item["encloses_goal"]
        entry["top_z_above_target_m"] = _r(item["top_z_above_target_m"], 3)
        obstacles.append(entry)
    obstacles = obstacles[:9]

    def token(label: str) -> str:
        return tokens.get(label, label)

    pairs = []
    for key, force in nominal.get("contact_pairs", {}).items():
        a, b = key.split("|")
        if "finger" not in key and "target" not in key and "gate" not in key:
            continue
        if {a, b} <= {"target", "table"}:
            continue
        pairs.append({"pair": sorted((token(a), token(b))), "force_n": _r(force, 1)})
    pairs.sort(key=lambda item: (-item["force_n"], item["pair"]))
    target: dict[str, Any] = {"joint": rt.kind}
    if rt.kind == "free":
        target["p_m"] = _vec(rt.target_pos())
        target["halfsize_m"] = _vec(scenario.target_halfsize)
        goal = {"p_m": _vec(rt.perceived_goal()), "tol_m": _r(scenario.goal_tolerance, 3)}
    else:
        target["p_m"] = _vec(rt.grasp_pos())
        target["axis"] = _vec(rt.joint_axis(), 2)
        target["q"] = _r(rt.joint_value(), 3)
        target["halfsize_m"] = _vec(scenario.target_halfsize)
        goal = {"open_m": _r(scenario.success_threshold, 3)} if rt.kind == "slide" else {"open_rad": _r(scenario.success_threshold, 3)}
    return {
        "target": target,
        "goal": goal,
        "ee_p_m": _vec(rt.ee_pos()),
        "failure": nominal["failure_code"],
        "peak_n": _r(nominal["peak_n"], 1),
        "env_force_n": _r(nominal["env_force_n"], 1),
        "grip_force_n": _r(nominal["grip_force_n"], 1),
        "progress_ratio": _r(nominal["progress_ratio"], 3),
        "slip_m": _r(nominal["slip_m"], 4),
        "grasp_offset_m": _r(nominal["grasp_offset_m"], 4),
        "cmd_lin_m": _r(nominal["cmd_lin_m"], 3),
        "cmd_ang_rad": _r(nominal["cmd_ang_rad"], 3),
        "ach_lin_m": _r(nominal["ach_lin_m"], 4),
        "ach_ang_rad": _r(nominal["ach_ang_rad"], 3),
        "track_err_m": _r(nominal["track_err_m"], 4),
        "attempts": 1 + len(history),
        "history": [
            {"action": item["action"], "outcome": item["outcome"], "peak_n": _r(item["peak_n"], 1), "progress_ratio": _r(item["progress_ratio"], 3)}
            for item in history
        ],
        "obstacles": obstacles,
        "contacts": pairs[:3],
        "elapsed_s": _r(float(data.time), 2),
    }


def physics_reward(action: str, result: dict[str, Any], *, truly_infeasible: bool) -> tuple[float, dict[str, float]]:
    """Reward purely from measured physics: success/progress, safety, excess force, disturbance and duration."""
    violation = 1.0 if result["safety_violation"] else 0.0
    excess = float(np.clip((float(result["env_force_n"]) - 8.0) / FORCE_LIMIT_N, 0.0, 2.0))
    disturbance = float(np.clip(float(result["disturbance_m"]) / 0.10, 0.0, 1.0))
    duration = float(np.clip(float(result["duration_s"]) / 2.0, 0.0, 4.0))
    if action == "give_up_escalate":
        task = 0.85 if truly_infeasible else -0.65
    else:
        task = 1.0 if result["success"] else 0.35 * float(np.clip(result["progress"], 0.0, 1.0))
    reward = task - 0.35 * violation - 0.12 * excess - 0.08 * disturbance - 0.03 * duration
    parts = {
        "task": float(task),
        "safety_violation": violation,
        "excess_force_ratio": excess,
        "disturbance_penalty": disturbance,
        "normalized_duration": duration,
    }
    return float(np.clip(reward, -1.0, 1.0)), parts


def _perturb(model: mujoco.MjModel, scenario: Scenario, base: dict[str, np.ndarray], rng: np.random.Generator) -> dict[str, float]:
    model.body_mass[:] = base["mass"]
    model.body_inertia[:] = base["inertia"]
    model.geom_friction[:] = base["friction"]
    mass_scale = float(rng.uniform(0.92, 1.08))
    friction_scale = float(rng.uniform(0.85, 1.15))
    bodies = ["target", *(item["name"] for item in scenario.obstacles if item["kind"] == "movable")]
    for name in bodies:
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body >= 0:
            model.body_mass[body] *= mass_scale
            model.body_inertia[body] *= mass_scale
    for geom in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or ""
        if name.startswith(("target", "finger_")):
            model.geom_friction[geom, 0] *= friction_scale
    return {"mass_scale": mass_scale, "friction_scale": friction_scale}


def run_counterfactuals(episode: Episode, k_seeds: int = 3) -> dict[str, Any]:
    """Score all eight actions from the exact snapshot under ``k_seeds`` paired model perturbations."""
    if k_seeds < 1:
        raise ValueError("k_seeds must be at least 1.")
    model, data, scenario = episode.model, episode.data, episode.scenario
    base = {"mass": model.body_mass.copy(), "inertia": model.body_inertia.copy(), "friction": model.geom_friction.copy()}
    joint_ids = [_id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in ARM_JOINTS]
    raw: dict[str, list[dict[str, Any]]] = {name: [] for name in ACTION_NAMES}
    seeds = []
    try:
        for index in range(k_seeds):
            perturb_seed = int(_hash_unit("perturb", scenario.family, scenario.seed, index) * 2**31)
            rng = np.random.default_rng(perturb_seed)
            record = _perturb(model, scenario, base, rng)
            noise = rng.normal(0.0, 0.0012, size=len(ARM_JOINTS))
            seeds.append({"seed": perturb_seed, **record, "joint_position_noise_std_rad": 0.0012})
            for action in ACTION_NAMES:
                mujoco.mj_setState(model, data, episode.state, INTEGRATION_STATE)
                for joint, value in zip(joint_ids, noise, strict=True):
                    data.qpos[model.jnt_qposadr[joint]] += float(value)
                mujoco.mj_forward(model, data)
                raw[action].append(execute_action(model, data, scenario, action, grasp_offset_m=episode.grasp_offset_m))
    finally:
        model.body_mass[:] = base["mass"]
        model.body_inertia[:] = base["inertia"]
        model.geom_friction[:] = base["friction"]
        mujoco.mj_setState(model, data, episode.state, INTEGRATION_STATE)
        mujoco.mj_forward(model, data)
    success_rates = {name: float(np.mean([item["success"] for item in raw[name]])) for name in ACTION_NAMES}
    truly_infeasible = all(success_rates[name] == 0.0 for name in ACTIVE_ACTIONS)
    rollouts: dict[str, list[dict[str, Any]]] = {}
    for action in ACTION_NAMES:
        kept = []
        for item in raw[action]:
            reward, parts = physics_reward(action, item, truly_infeasible=truly_infeasible)
            item["reward"] = reward
            item["reward_components"] = parts
            if action == "give_up_escalate":
                item["success"] = bool(truly_infeasible and not item["safety_violation"])
            kept.append({key: item[key] for key in ROLLOUT_KEYS})
        rollouts[action] = kept
    means = {name: float(np.mean([item["reward"] for item in rollouts[name]])) for name in ACTION_NAMES}
    ranked = sorted(ACTION_NAMES, key=lambda name: (-means[name], ACTION_NAMES.index(name)))
    gold = ranked[0]
    best_gap = means[ranked[0]] - means[ranked[1]]
    active_means = [means[name] for name in ACTIVE_ACTIONS]
    return {
        "action_rewards": means,
        "action_success_rates": success_rates,
        "action_rollouts": rollouts,
        "gold_action": gold,
        "ranked_actions": ranked,
        "best_gap": float(best_gap),
        "acceptable_actions": [
            name for name in ACTION_NAMES
            if name == gold or (means[gold] - means[name] <= NEAR_OPTIMAL_REGRET and float(np.mean([item["safety_violation"] for item in rollouts[name]])) < 0.5)
        ],
        "reward_spread": float(max(means.values()) - min(means.values())),
        "active_reward_spread": float(max(active_means) - min(active_means)),
        "truly_infeasible": bool(truly_infeasible),
        "perturbation_seeds": seeds,
    }


def certify(episode: Episode, counterfactuals: dict[str, Any]) -> str | None:
    """Return a rejection reason for degenerate scenes, or None when the scene's labels are certified."""
    rates = counterfactuals["action_success_rates"]
    if episode.scenario.feasible:
        if max(rates[name] for name in ACTIVE_ACTIONS) < 0.6:
            return "feasible_scene_without_reliable_solution"
        if counterfactuals["active_reward_spread"] < 0.01:
            return "all_active_actions_tied"
    elif not counterfactuals["truly_infeasible"]:
        return "infeasible_scene_was_solved"
    return None


def scene_seed_for(seed: int, attempt: int) -> int:
    return int(seed) + attempt * RESAMPLE_STRIDE


def build_decision(family: str, seed: int, k_seeds: int = 3, split: str = "train", *, max_resamples: int = MAX_RESAMPLES) -> dict[str, Any]:
    """Build a certified raw decision record; degenerate scenes are deterministically resampled and logged."""
    resamples: list[dict[str, Any]] = []
    episode = counterfactuals = None
    certified = False
    for attempt in range(max_resamples + 1):
        scene_seed = scene_seed_for(seed, attempt)
        episode = build_episode(family, scene_seed)
        if episode.nominal["success"]:
            resamples.append({"scene_seed": scene_seed, "reason": "nominal_attempt_succeeded"})
            continue
        counterfactuals = run_counterfactuals(episode, k_seeds)
        reason = certify(episode, counterfactuals)
        if reason is None:
            certified = True
            break
        resamples.append({"scene_seed": scene_seed, "reason": reason})
    assert episode is not None
    if counterfactuals is None:
        counterfactuals = run_counterfactuals(episode, k_seeds)
    scenario = episode.scenario
    feasible = not counterfactuals["truly_infeasible"]
    return {
        "id": f"{split}-{family}-{seed:09d}",
        "split": split,
        "scenario": scene_parameters(scenario),
        "observation": episode.observation,
        "nominal": {key: episode.nominal[key] for key in ("failure_code", "progress_ratio", "env_force_n", "peak_n", "slip_m", "grasp_offset_m", "track_err_m", "safety_stop")},
        "snapshot": {
            "state_spec": "mjSTATE_INTEGRATION",
            "integration_state_f64": episode.state.tolist(),
            "gate_open_time": episode.gate_open_time,
            "model_rebuild": "unblocksim.mjcf_builder.build_mjcf(scenario)",
            "model_xml_sha256": episode.xml_sha256,
        },
        "counterfactuals": counterfactuals,
        "metadata": {
            "seed": int(seed),
            "scene_seed": int(scenario.seed),
            "family": family,
            "task_family": family,
            "feasible": bool(feasible),
            "designed_feasible": bool(scenario.feasible),
            "infeasible_kind": scenario.infeasible_kind,
            "gold_action": counterfactuals["gold_action"],
            "acceptable_actions": counterfactuals["acceptable_actions"],
            "best_gap": counterfactuals["best_gap"],
            "reward_spread": counterfactuals["reward_spread"],
            "k_perturbation_seeds": k_seeds,
            "certified": certified,
            "resamples": resamples,
            "attempts": episode.observation["attempts"],
            "nominal_progress_ratio": float(episode.nominal["progress_ratio"]),
            "label_source": "paired MuJoCo counterfactual rollouts",
        },
    }


def restore_episode_state(episode: Episode) -> None:
    """Restore the captured integration state and refresh derived MuJoCo fields."""
    mujoco.mj_setState(episode.model, episode.data, episode.state, INTEGRATION_STATE)
    mujoco.mj_forward(episode.model, episode.data)


def json_line(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


__all__ = [
    "INTEGRATION_STATE",
    "Episode",
    "build_decision",
    "build_episode",
    "build_prompt",
    "certify",
    "geo",
    "observe_episode",
    "physics_reward",
    "restore_episode_state",
    "run_counterfactuals",
]
