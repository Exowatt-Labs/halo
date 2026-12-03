"""Bounded, closed-loop recovery primitives for the articulated arm (UnblockSim v3).

All primitives are geometry-driven: they inspect the target's MuJoCo joint type (``model.jnt_type``), obstacle AABBs and
kinds (fixed geoms, free-joint bodies, actuated gate) and tendons. Nothing here reads the task family or the internal
scene mode. A force-limited controller halts any motion whose filtered environment force exceeds 24 N.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import mujoco
import numpy as np

from . import geometry as geo
from .action_spec import ACTION_NAMES
from .mjcf_builder import ARM_JOINTS, ARM_KP, ARM_KV_RATIO, FORCE_LIMIT_N, TABLE_Z, Scenario

ActionCallback = Callable[[mujoco.MjModel, mujoco.MjData], None] | None

ROLE_OTHER, ROLE_FINGER_L, ROLE_FINGER_R, ROLE_TARGET, ROLE_SUPPORT, ROLE_OBSTACLE, ROLE_GATE = range(7)
JOINT_KIND = {int(mujoco.mjtJoint.mjJNT_FREE): "free", int(mujoco.mjtJoint.mjJNT_SLIDE): "slide", int(mujoco.mjtJoint.mjJNT_HINGE): "hinge"}
FREE_SPEED_MPS = 0.60
CONTACT_SPEED_MPS = 0.25
NOMINAL_SLIDE_M = 0.045
NOMINAL_HINGE_RAD = 0.18
STANDARD_CLEARANCE_M = 0.10
HIGH_MARGIN_M = 0.065
CLOSED_GRIP = 0.031

# Physical execution profiles. ``contact`` scales the speed of contact-phase motions (descents, pulls, rotations).
PROFILES: dict[str, dict[str, float]] = {
    "nominal": {"speed": 1.0, "contact": 1.0, "gain": 1.0, "effort": 26.0},
    "retry": {"speed": 1.0, "contact": 1.0, "gain": 1.0, "effort": 26.0},
    "regrasp_offset": {"speed": 0.7, "contact": 0.7, "gain": 1.0, "effort": 26.0},
    "re_approach_high": {"speed": 0.75, "contact": 0.75, "gain": 1.0, "effort": 26.0},
    "push_clear_obstacle": {"speed": 0.75, "contact": 0.75, "gain": 1.0, "effort": 26.0},
    "reduce_speed_compliant": {"speed": 0.35, "contact": 0.12, "gain": 0.35, "effort": 10.0},
    "re_plan_alternate": {"speed": 0.75, "contact": 0.75, "gain": 1.0, "effort": 26.0},
    "wait_for_clear": {"speed": 0.8, "contact": 0.8, "gain": 1.0, "effort": 26.0},
    "give_up_escalate": {"speed": 0.6, "contact": 0.6, "gain": 1.0, "effort": 26.0},
}


class SafetyStop(Exception):
    """Raised by the force monitor when the filtered environment force exceeds the 24 N limit."""


def action_parameters(name: str) -> dict[str, Any]:
    """Return the bounded public parameterization for one recovery primitive."""
    if name not in ACTION_NAMES:
        raise ValueError(f"Unknown recovery action {name!r}.")
    return {
        "retry": {"speed_scale": 1.0, "force_limit_n": 24.0},
        "regrasp_offset": {"offset_y_m": 0.0, "backoff_m": 0.07, "speed_scale": 0.8, "force_limit_n": 24.0},
        "re_approach_high": {"clearance_m": HIGH_MARGIN_M, "speed_scale": 0.85, "force_limit_n": 24.0},
        "push_clear_obstacle": {"sweep_m": 0.15, "speed_scale": 0.8, "force_limit_n": 24.0},
        "reduce_speed_compliant": {"speed_scale": 0.35, "contact_speed_scale": 0.12, "gain_scale": 0.35, "max_joint_effort_nm": 10.0, "force_limit_n": 24.0},
        "re_plan_alternate": {"lateral_clearance_m": 0.06, "speed_scale": 0.8, "force_limit_n": 24.0},
        "wait_for_clear": {"max_wait_s": 11.0, "speed_scale": 0.85, "force_limit_n": 24.0},
        "give_up_escalate": {"retract_height_m": 0.12, "escalate": True},
    }[name].copy()


def _name_id(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    value = mujoco.mj_name2id(model, kind, name)
    if value < 0:
        raise ValueError(f"MuJoCo model is missing required object {name!r}.")
    return value


def target_joint_kind(model: mujoco.MjModel) -> str:
    """The target's joint type, read from the compiled model (never from the task family)."""
    body = _name_id(model, mujoco.mjtObj.mjOBJ_BODY, "target")
    joint = int(model.body_jntadr[body])
    return JOINT_KIND[int(model.jnt_type[joint])]


# Joint-space re-solve for stalled free-space moves; off by default (it can sweep the arm through clutter).
JOINT_FALLBACK = False
IK_NEUTRAL = np.array((0.0, -1.3, 2.2, 0.0, -0.9, 0.0))


class Runtime:
    """One controller session on a model/data pair: motion, gripper, force monitor and bookkeeping."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, scenario: Scenario, *, on_step: ActionCallback = None) -> None:
        self.m, self.d, self.sc = model, data, scenario
        self.on_step = on_step
        self.excursion_ref: dict[str, Any] | None = None
        self.excursion_lin = 0.0
        self.excursion_ang = 0.0
        self.ee = _name_id(model, mujoco.mjtObj.mjOBJ_SITE, "ee")
        self.grasp_site = _name_id(model, mujoco.mjtObj.mjOBJ_SITE, "grasp")
        self.target_body = _name_id(model, mujoco.mjtObj.mjOBJ_BODY, "target")
        self.joint = int(model.body_jntadr[self.target_body])
        self.kind = JOINT_KIND[int(model.jnt_type[self.joint])]
        self.qadr = int(model.jnt_qposadr[self.joint])
        joint_ids = [_name_id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in ARM_JOINTS]
        self.arm_q = np.array([model.jnt_qposadr[j] for j in joint_ids], dtype=int)
        self.arm_dof = np.array([model.jnt_dofadr[j] for j in joint_ids], dtype=int)
        self.arm_range = np.array([model.jnt_range[j] for j in joint_ids])
        self.arm_act = np.array([_name_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{name}") for name in ARM_JOINTS], dtype=int)
        self.finger_act = [_name_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in ("act_finger_left", "act_finger_right")]
        self.gate_act = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gate_act")
        gate_numeric = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, "gate_open_time")
        self.gate_open_adr = int(model.numeric_adr[gate_numeric]) if gate_numeric >= 0 else -1
        self.gate_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gate")
        self.gate_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "gate_geom")
        self._build_roles()
        self.ik_data = mujoco.MjData(model)
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))
        self.tendon = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TENDON, "tether")
        self.reset_metrics()
        self.last_direction = np.array((0.0, 0.0, -1.0))
        self.safety_armed = True
        self._step_counter = 0

    # ---------------------------------------------------------------- roles and force monitoring
    def _build_roles(self) -> None:
        m = self.m
        self.geom_role = np.full(m.ngeom, ROLE_OTHER, dtype=int)
        self.geom_obstacle = np.full(m.ngeom, -1, dtype=int)
        target_bodies = {self.target_body}
        for geom in range(m.ngeom):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, geom) or ""
            body = int(m.geom_bodyid[geom])
            if name == "finger_left_geom":
                self.geom_role[geom] = ROLE_FINGER_L
            elif name == "finger_right_geom":
                self.geom_role[geom] = ROLE_FINGER_R
            elif body in target_bodies:
                self.geom_role[geom] = ROLE_TARGET
            elif name == "gate_geom":
                self.geom_role[geom] = ROLE_GATE
            elif name.startswith("obs_"):
                self.geom_role[geom] = ROLE_OBSTACLE
                self.geom_obstacle[geom] = int(name.split("_")[1])
            elif body == 0 or name in ("table", "floor"):
                self.geom_role[geom] = ROLE_SUPPORT
        self.obstacle_geom: dict[int, int] = {}
        for geom in range(m.ngeom):
            if self.geom_obstacle[geom] >= 0:
                self.obstacle_geom[int(self.geom_obstacle[geom])] = geom
        self.fragile = [int(item["name"].split("_")[1]) for item in self.sc.obstacles if item.get("fragile")]

    def role_label(self, geom: int) -> str:
        role = int(self.geom_role[geom])
        if role == ROLE_FINGER_L:
            return "finger_l"
        if role == ROLE_FINGER_R:
            return "finger_r"
        if role == ROLE_TARGET:
            return "target"
        if role == ROLE_GATE:
            return "gate"
        if role == ROLE_OBSTACLE:
            return f"obs_{int(self.geom_obstacle[geom])}"
        return "table"

    def reset_metrics(self) -> None:
        self.peak_all = 0.0
        self.peak_env = 0.0
        self.peak_grip = 0.0
        self.pair_peaks: dict[tuple[str, str], float] = {}
        self.track_err = 0.0
        self.stopped = False
        self._env_window = [0.0, 0.0, 0.0]
        self._grip_window = [0.0, 0.0, 0.0]
        self._all_window = [0.0, 0.0, 0.0]
        self.start_time = float(self.d.time)

    def _measure(self) -> float:
        d = self.d
        n = int(d.ncon)
        env = grip = everything = target_env = 0.0
        load = np.zeros(3)
        if n:
            geoms = np.asarray(d.contact.geom[:n], dtype=int)
            roles = self.geom_role[geoms]
            finger = (roles == ROLE_FINGER_L) | (roles == ROLE_FINGER_R)
            target = roles == ROLE_TARGET
            relevant = finger.any(axis=1) | target.any(axis=1) | (roles == ROLE_GATE).any(axis=1)
            buffer = np.zeros(6)
            for index in np.nonzero(relevant)[0]:
                mujoco.mj_contactForce(self.m, d, int(index), buffer)
                magnitude = float(np.linalg.norm(buffer[:3]))
                a, b = int(roles[index, 0]), int(roles[index, 1])
                pair = tuple(sorted((self.role_label(int(geoms[index, 0])), self.role_label(int(geoms[index, 1])))))
                if magnitude > self.pair_peaks.get(pair, 0.0):
                    self.pair_peaks[pair] = magnitude
                is_finger = (a in (ROLE_FINGER_L, ROLE_FINGER_R), b in (ROLE_FINGER_L, ROLE_FINGER_R))
                is_target = (a == ROLE_TARGET, b == ROLE_TARGET)
                if (is_finger[0] and is_target[1]) or (is_finger[1] and is_target[0]):
                    grip = max(grip, magnitude)
                    everything = max(everything, magnitude)
                    # Tangential load carried through the grasp (pull/twist/lift load), world frame.
                    frame = np.asarray(d.contact.frame[index]).reshape(3, 3)
                    tangential = buffer[1] * frame[1] + buffer[2] * frame[2]
                    load += tangential if is_finger[0] else -tangential
                elif is_finger[0] or is_finger[1]:
                    other = b if is_finger[0] else a
                    if other not in (ROLE_FINGER_L, ROLE_FINGER_R):
                        env = max(env, magnitude)
                    everything = max(everything, magnitude)
                elif is_target[0] or is_target[1]:
                    other = b if is_target[0] else a
                    if other in (ROLE_OBSTACLE, ROLE_GATE):
                        target_env = max(target_env, magnitude)
                    everything = max(everything, magnitude)
        # Target-vs-obstacle contact is the robot's doing only while it is touching the target (carry collisions);
        # a part merely resting on or against something does not load the arm.
        if grip > 0.0:
            env = max(env, target_env)
        # A grasp that transmits more than the limit (pulling a stuck drawer, lifting a tethered or welded part)
        # loads the environment through the target, so it counts toward the monitored environment force.
        env = max(env, float(np.linalg.norm(load)))
        self._env_window = [*self._env_window[1:], env]
        self._grip_window = [*self._grip_window[1:], grip]
        self._all_window = [*self._all_window[1:], everything]
        env_f = sum(self._env_window) / 3.0
        self.peak_env = max(self.peak_env, env_f)
        self.peak_grip = max(self.peak_grip, sum(self._grip_window) / 3.0)
        self.peak_all = max(self.peak_all, sum(self._all_window) / 3.0, env_f)
        return env_f

    def _gate_control(self) -> None:
        if self.gate_act < 0 or self.sc.gate is None:
            return
        t = float(self.d.time)
        open_time = float(self.m.numeric_data[self.gate_open_adr]) if self.gate_open_adr >= 0 else 1e9
        gate = self.sc.gate
        window = float(gate.get("open_window_s", 1e9))
        if open_time <= t < open_time + window:
            value = float(gate["open_dist"]) * min(1.0, (t - open_time) / 0.8)
        else:
            value = float(gate["wobble_m"]) * math.sin(2.0 * math.pi * float(gate["wobble_hz"]) * t)
        self.d.ctrl[self.gate_act] = value

    def step(self, count: int = 1) -> None:
        for _ in range(max(0, int(count))):
            self._gate_control()
            mujoco.mj_step(self.m, self.d)
            self._step_counter += 1
            if self._step_counter % 2 == 0:
                if self.excursion_ref is not None:
                    self._track_excursion()
                env = self._measure()
                if self.safety_armed and env > FORCE_LIMIT_N:
                    self.stopped = True
                    raise SafetyStop
            if self.on_step is not None:
                self.on_step(self.m, self.d)

    def _track_excursion(self) -> None:
        """Largest target displacement from the attempt's start (captures elastic deflection that springs back)."""
        ref = self.excursion_ref
        if self.kind == "free":
            lin = float(np.linalg.norm(self.d.xpos[self.target_body] - ref["pos"]))
            ang = geo.quat_angle(ref["quat"], self.d.xquat[self.target_body])
        else:
            delta = abs(self.joint_value() - ref["joint"])
            lin, ang = (delta, 0.0) if self.kind == "slide" else (0.0, delta)
        self.excursion_lin = max(self.excursion_lin, lin)
        self.excursion_ang = max(self.excursion_ang, ang)

    def wait(self, seconds: float) -> None:
        self.step(int(round(seconds / self.m.opt.timestep)))

    # ---------------------------------------------------------------- kinematics
    def ee_pos(self) -> np.ndarray:
        return self.d.site_xpos[self.ee].copy()

    def ee_rot(self) -> np.ndarray:
        return self.d.site_xmat[self.ee].reshape(3, 3).copy()

    def grasp_pos(self) -> np.ndarray:
        return self.d.site_xpos[self.grasp_site].copy()

    def target_pos(self) -> np.ndarray:
        return self.d.xpos[self.target_body].copy()

    def joint_value(self) -> float:
        return float(self.d.qpos[self.qadr]) if self.kind != "free" else 0.0

    def joint_axis(self) -> np.ndarray:
        return self.d.xaxis[self.joint].copy()

    def joint_anchor(self) -> np.ndarray:
        return self.d.xanchor[self.joint].copy()

    def ik(self, position: np.ndarray, rotation: np.ndarray, seed: np.ndarray) -> np.ndarray:
        """Damped least-squares IK from ``seed``."""
        return self._ik_once(position, rotation, seed)

    def _ik_error(self, q: np.ndarray, position: np.ndarray) -> float:
        self.ik_data.qpos[self.arm_q] = q
        mujoco.mj_kinematics(self.m, self.ik_data)
        return float(np.linalg.norm(position - self.ik_data.site_xpos[self.ee]))

    def _ik_once(self, position: np.ndarray, rotation: np.ndarray, seed: np.ndarray) -> np.ndarray:
        m, d = self.m, self.ik_data
        d.qpos[:] = self.d.qpos
        q = seed.copy()
        weight = 0.35
        for _ in range(80):
            d.qpos[self.arm_q] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            err_p = position - d.site_xpos[self.ee]
            err_r = geo.rotation_log(rotation @ d.site_xmat[self.ee].reshape(3, 3).T)
            if np.linalg.norm(err_p) < 4e-4 and np.linalg.norm(err_r) < 4e-3:
                break
            mujoco.mj_jacSite(m, d, self.jacp, self.jacr, self.ee)
            jac = np.vstack((self.jacp[:, self.arm_dof], weight * self.jacr[:, self.arm_dof]))
            err = np.concatenate((err_p, weight * err_r))
            dq = jac.T @ np.linalg.solve(jac @ jac.T + np.eye(6) * 0.012**2, err)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.arm_range[:, 0] + 0.01, self.arm_range[:, 1] - 0.01)
        return q

    def move(self, target: np.ndarray, *, speed: float, rotation: np.ndarray | None = None, contact: bool = False) -> float:
        """Track a straight Cartesian segment with a smooth joint-space schedule; returns the final position error."""
        target = np.asarray(target, dtype=float)
        if not np.all(np.isfinite(target)):
            return float("inf")
        target = np.array(
            (
                float(np.clip(target[0], -1.2, 1.2)),
                float(np.clip(target[1], -1.2, 1.2)),
                float(np.clip(target[2], 0.45, 1.15)),
            ),
            dtype=float,
        )
        start = self.ee_pos()
        if not np.all(np.isfinite(start)):
            return float("inf")
        r0 = self.ee_rot()
        r1 = r0 if rotation is None else np.asarray(rotation, dtype=float)
        if rotation is not None:
            # A parallel-jaw gripper is symmetric under a half turn about its approach axis: take the shorter one.
            flipped = r1 @ np.diag((-1.0, -1.0, 1.0))
            if np.linalg.norm(geo.rotation_log(flipped @ r0.T)) < np.linalg.norm(geo.rotation_log(r1 @ r0.T)):
                r1 = flipped
        rotvec = geo.rotation_log(r1 @ r0.T)
        distance = float(np.linalg.norm(target - start))
        if distance > 1e-6:
            self.last_direction = (target - start) / distance
        pieces = min(64, max(1, math.ceil(distance / 0.03), math.ceil(float(np.linalg.norm(rotvec)) / 0.12)))
        q_prev = self.d.qpos[self.arm_q].copy()
        path = [self.d.ctrl[self.arm_act].copy()]
        for index in range(1, pieces + 1):
            fraction = index / pieces
            q_prev = self.ik(start + fraction * (target - start), geo.rotation_from_vector(fraction * rotvec) @ r0, q_prev)
            path.append(q_prev.copy())
        if JOINT_FALLBACK and not contact and self._ik_error(path[-1], target) > 6e-3:
            # The seeded solution stalled in a poor wrist branch: re-solve the goal from a neutral posture and
            # move there in joint space (free-space moves only).
            alt = self._ik_once(target, r1, np.clip(IK_NEUTRAL, self.arm_range[:, 0] + 0.01, self.arm_range[:, 1] - 0.01))
            if self._ik_error(alt, target) < 2e-3:
                q0 = np.asarray(path[0], dtype=float)
                path = [q0 + (alt - q0) * (index / pieces) for index in range(pieces + 1)]
        linear = (CONTACT_SPEED_MPS if contact else FREE_SPEED_MPS) * speed
        joint_span = float(np.max(np.abs(path[-1] - path[0])))
        duration = min(
            6.0,
            max(
                distance / max(linear, 1e-3),
                joint_span / (2.2 * speed),
                float(np.linalg.norm(rotvec)) / (1.4 * speed),
                0.08,
            ),
        )
        steps = max(2, int(duration / self.m.opt.timestep))
        path_arr = np.array(path)
        for k in range(steps):
            phase = (k + 1) / steps
            s = phase * phase * (3.0 - 2.0 * phase) * pieces
            index = min(int(s), pieces - 1)
            local = s - index
            self.d.ctrl[self.arm_act] = path_arr[index] + local * (path_arr[index + 1] - path_arr[index])
            self.step(1)
        self.d.ctrl[self.arm_act] = path_arr[-1]
        self.wait(0.06)
        for _ in range(12):
            if float(np.linalg.norm(target - self.ee_pos())) < 0.003:
                break
            self.wait(0.03)
        error = float(np.linalg.norm(target - self.ee_pos()))
        self.track_err = max(self.track_err, error)
        return error

    def grip(self, close: bool, settle: float = 0.15) -> None:
        for actuator in self.finger_act:
            self.d.ctrl[actuator] = CLOSED_GRIP if close else 0.0
        self.wait(settle)

    def gripper_closed(self) -> bool:
        return float(self.d.ctrl[self.finger_act[0]]) > 0.0

    def holding(self) -> bool:
        """Both fingers touch the target and the gripper is commanded closed."""
        if not self.gripper_closed():
            return False
        n = int(self.d.ncon)
        if not n:
            return False
        geoms = np.asarray(self.d.contact.geom[:n], dtype=int)
        roles = self.geom_role[geoms]
        touching = set()
        for a, b in roles:
            if a == ROLE_TARGET and b in (ROLE_FINGER_L, ROLE_FINGER_R):
                touching.add(int(b))
            elif b == ROLE_TARGET and a in (ROLE_FINGER_L, ROLE_FINGER_R):
                touching.add(int(a))
        return len(touching) == 2

    # ---------------------------------------------------------------- scene geometry
    def obstacle_boxes(self) -> list[dict[str, Any]]:
        """Current world AABBs of every scene obstacle (fixed geoms, movable bodies, the moving gate)."""
        items = []
        for item in self.sc.obstacles:
            index = int(item["name"].split("_")[1])
            geom = self.obstacle_geom[index]
            box = geo.box_aabb(self.d.geom_xpos[geom], self.m.geom_size[geom], self.d.geom_xmat[geom])
            items.append({"index": index, "kind": item["kind"], "box": box, "center": self.d.geom_xpos[geom].copy(), "anchor": bool(item.get("anchor")), "geom": geom, "body": int(self.m.geom_bodyid[geom]), "fragile": bool(item.get("fragile"))})
        if self.gate_geom >= 0:
            box = geo.box_aabb(self.d.geom_xpos[self.gate_geom], self.m.geom_size[self.gate_geom], self.d.geom_xmat[self.gate_geom])
            items.append({"index": -1, "kind": "moving", "box": box, "center": self.d.geom_xpos[self.gate_geom].copy(), "anchor": False, "geom": self.gate_geom, "body": self.gate_body, "fragile": False})
        return items

    def target_boxes(self) -> list[tuple[np.ndarray, np.ndarray]]:
        boxes = []
        for geom in range(self.m.ngeom):
            if self.geom_role[geom] == ROLE_TARGET and self.m.geom_contype[geom]:
                boxes.append(self._geom_box(geom))
        return boxes

    def _geom_box(self, geom: int) -> tuple[np.ndarray, np.ndarray]:
        size = self.m.geom_size[geom].copy()
        if int(self.m.geom_type[geom]) == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            size = np.array((size[0], size[0], size[1]))
        return geo.box_aabb(self.d.geom_xpos[geom], size, self.d.geom_xmat[geom])

    def perceived_goal(self) -> np.ndarray:
        goal = np.asarray(self.sc.goal_pos, dtype=float).copy()
        goal[:2] += np.asarray(self.sc.goal_bias, dtype=float)
        return goal

    def target_halfheight(self) -> float:
        return float(self.sc.target_halfsize[2])

    def envelope(self) -> dict[str, Any]:
        """The task's motion envelope: grasp zone, carry corridor, swept target volume and goal point."""
        grasp = self.grasp_pos()
        boxes = self.target_boxes()
        if self.kind == "free":
            center = self.target_pos()
            goal = self.perceived_goal()
            hz = self.target_halfheight()
            carry = max(center[2], goal[2]) + STANDARD_CLEARANCE_M
            half = max(float(self.sc.target_halfsize[0]), float(self.sc.target_halfsize[1]))
            zone = (grasp + np.array((-0.05, -0.056, -0.022)), grasp + np.array((0.04, 0.056, 0.10)))
            corridor = {"p0": center[:2], "p1": goal[:2], "half_width": half + 0.03, "z_lo": TABLE_Z + 0.004, "z_hi": carry + hz + 0.02}
            return {"kind": "free", "grasp_zone": zone, "corridor": corridor, "swept": [zone], "goal": goal, "carry_z": carry, "motion_dir": _unit(goal[:2] - center[:2])}
        axis = self.joint_axis()
        full = float(self.sc.full_motion)
        threshold = float(self.sc.success_threshold)
        swept: list[tuple[np.ndarray, np.ndarray]] = []
        handle_points = []
        samples = np.linspace(0.0, full, 6)
        if self.kind == "slide":
            for amount in samples:
                shift = axis * amount
                swept.extend((lo + shift, hi + shift) for lo, hi in boxes)
                handle_points.append(grasp + shift)
            goal = grasp + axis * threshold
            motion_dir = _unit(axis[:2]) if np.linalg.norm(axis[:2]) > 1e-6 else np.array((1.0, 0.0))
        else:
            anchor = self.joint_anchor()
            for amount in samples:
                rotation = geo.axis_angle_matrix(axis, amount)
                for lo, hi in boxes:
                    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
                    moved = (rotation @ (corners - anchor).T).T + anchor
                    swept.append((moved.min(axis=0), moved.max(axis=0)))
                handle_points.append(rotation @ (grasp - anchor) + anchor)
            goal = geo.axis_angle_matrix(axis, threshold) @ (grasp - anchor) + anchor
            motion_dir = _unit(handle_points[-1][:2] - grasp[:2]) if np.linalg.norm(handle_points[-1][:2] - grasp[:2]) > 1e-6 else np.array((1.0, 0.0))
        handle_points = np.array(handle_points)
        zone = (grasp + np.array((-0.05, -0.056, -0.022)), grasp + np.array((0.04, 0.056, 0.10)))
        path_boxes = [(point + np.array((-0.05, -0.05, -0.022)), point + np.array((0.04, 0.05, 0.03))) for point in handle_points]
        corridor = {"p0": handle_points[0][:2], "p1": handle_points[-1][:2], "half_width": 0.05, "z_lo": float(handle_points[:, 2].min()) - 0.022, "z_hi": float(handle_points[:, 2].max()) + 0.03}
        return {"kind": self.kind, "grasp_zone": zone, "corridor": corridor, "swept": swept, "path_boxes": path_boxes, "goal": goal, "carry_z": float(grasp[2]), "motion_dir": motion_dir}

    def tether_taut(self) -> bool:
        if self.tendon < 0:
            return False
        length = float(self.d.ten_length[self.tendon])
        limit = float(self.m.tendon_range[self.tendon][1])
        return length >= 0.95 * limit

    def tether_blocks_route(self, env: dict[str, Any]) -> bool:
        """Whether the tether is too short for the standard lift-and-carry to the goal."""
        if self.tendon < 0 or self.kind != "free":
            return False
        anchor = self.d.site_xpos[_name_id(self.m, mujoco.mjtObj.mjOBJ_SITE, "tether_anchor")]
        goal = np.asarray(env["goal"], dtype=float)
        lifted = np.array((goal[0], goal[1], env["carry_z"] - self.target_halfheight() + 0.012))
        return float(np.linalg.norm(lifted - anchor)) > float(self.m.tendon_range[self.tendon][1])

    def relations(self, envelope: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Generic geometric relations of every obstacle to the task envelope."""
        env = envelope or self.envelope()
        items = self.obstacle_boxes()
        goal = env["goal"]
        enclosure = geo.enclosure_members(goal, [item["box"] for item in items if item["kind"] != "moving"])
        static_items = [item for item in items if item["kind"] != "moving"]
        enclose_map = {id(item): flag for item, flag in zip(static_items, enclosure, strict=True)}
        target_center = self.target_pos() if self.kind == "free" else self.grasp_pos()
        taut = self.tether_taut()
        result = []
        for item in items:
            box = item["box"]
            if self.kind == "free":
                carry_hit = geo.corridor_hit(box, env["corridor"])
                blocks = geo.aabb_overlap(box, env["grasp_zone"], 0.0)
            else:
                carry_hit = any(geo.aabb_overlap(box, path, 0.0) for path in env["path_boxes"])
                blocks = any(geo.aabb_overlap(box, swept, 0.003) for swept in env["swept"])
            if item["anchor"] and self.tendon >= 0:
                blocks = blocks or taut or self.tether_blocks_route(env)
            result.append({
                **item,
                "intersects_carry_path": bool(carry_hit),
                "blocks_target_motion": bool(blocks),
                "encloses_goal": bool(enclose_map.get(id(item), False)),
                "top_z_above_target_m": float(box[1][2] - target_center[2]),
            })
        return result

    def set_profile(self, profile: dict[str, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        saved = (self.m.actuator_gainprm.copy(), self.m.actuator_biasprm.copy(), self.m.actuator_forcerange.copy())
        for actuator, base in zip(self.arm_act, ARM_KP, strict=True):
            kp = base * profile["gain"]
            self.m.actuator_gainprm[actuator, 0] = kp
            self.m.actuator_biasprm[actuator, 1] = -kp
            self.m.actuator_biasprm[actuator, 2] = -base * ARM_KV_RATIO * math.sqrt(profile["gain"])
            self.m.actuator_forcerange[actuator] = (-profile["effort"], profile["effort"])
        return saved

    def restore_profile(self, saved: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
        self.m.actuator_gainprm[:] = saved[0]
        self.m.actuator_biasprm[:] = saved[1]
        self.m.actuator_forcerange[:] = saved[2]


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return np.asarray(vector, dtype=float) / norm if norm > 1e-9 else np.zeros_like(np.asarray(vector, dtype=float))


# ======================================================================================================================
# Primitive building blocks
# ======================================================================================================================


def _finger_boxes(point: np.ndarray, yaw: float) -> list[tuple[np.ndarray, np.ndarray]]:
    rotation = geo.yaw_matrix(yaw)
    boxes = []
    for side in (-1.0, 1.0):
        center = point + rotation @ np.array((-0.007, side * 0.044, 0.0))
        boxes.append(geo.box_aabb(center, np.array((0.040, 0.009, 0.020)), rotation))
    return boxes


def _overlap_volume(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> float:
    extent = np.minimum(a[1], b[1]) - np.maximum(a[0], b[0])
    return float(np.prod(np.clip(extent, 0.0, None)))


def _choose_grasp(rt: Runtime) -> tuple[float, float]:
    """Collision-aware grasp yaw and along-finger shift: avoid finger footprints that intersect obstacles."""
    if rt.kind == "free":
        rotation = rt.d.xmat[rt.target_body].reshape(3, 3)
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        yaw = (yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
        yaws = [yaw, yaw - math.pi / 2 if yaw > 0 else yaw + math.pi / 2]
        shifts = [0.0, -0.012, 0.012]
    else:
        rotation = rt.d.site_xmat[rt.grasp_site].reshape(3, 3)
        yaws = [math.atan2(rotation[1, 0], rotation[0, 0])]
        shifts = [0.0]
    obstacles = [item["box"] for item in rt.obstacle_boxes()]
    grasp = rt.grasp_pos()
    best = None
    for yaw_index, yaw in enumerate(yaws):
        for shift_index, shift in enumerate(shifts):
            point = grasp + geo.yaw_matrix(yaw)[:, 0] * shift
            cost = sum(_overlap_volume(finger, box) for finger in _finger_boxes(point, yaw) for box in obstacles)
            key = (round(cost * 1e9), yaw_index, shift_index)
            if best is None or key < best[0]:
                best = (key, yaw, shift)
    assert best is not None
    return best[1], best[2]


def _approach_and_grasp(rt: Runtime, prof: dict[str, float], *, correction: float = 0.0, approach_z: float | None = None) -> None:
    rt.grip(False, 0.10)
    yaw, shift = _choose_grasp(rt)
    rotation = geo.yaw_matrix(yaw)
    lateral, forward = rotation[:, 1], rotation[:, 0]
    # ``correction`` is the measured target-minus-gripper lateral offset; re-centering moves the gripper by it.
    point = rt.grasp_pos() + (float(rt.sc.grasp_bias) + correction) * lateral + shift * forward
    rt.pending_lateral = lateral
    ee = rt.ee_pos()
    z_approach = max(point[2] + 0.08, approach_z or 0.0)
    if ee[2] < z_approach - 0.005:
        rt.move(np.array((ee[0], ee[1], z_approach)), speed=prof["speed"])
    rt.move(np.array((point[0], point[1], z_approach)), speed=prof["speed"], rotation=rotation)
    # Pre-contact measurement (hand hovering over the part); refined after a clean descent.
    rt.measured_offset = float(np.dot(rt.grasp_pos() - rt.ee_pos(), lateral))
    if z_approach > point[2] + 0.085:
        rt.move(np.array((point[0], point[1], point[2] + 0.08)), speed=prof["speed"], rotation=rotation)
    rt.move(point, speed=prof["contact"], contact=True)
    rt.measured_offset = float(np.dot(rt.grasp_pos() - rt.ee_pos(), lateral))
    rt.pending_lateral = None
    rt.grip(True, 0.20)
    rt.slip_ref = rt.ee_rot().T @ (rt.grasp_pos() - rt.ee_pos())


def _record_slip(rt: Runtime) -> None:
    if rt.slip_ref is not None:
        now = rt.ee_rot().T @ (rt.grasp_pos() - rt.ee_pos())
        rt.slip = max(rt.slip, float(np.linalg.norm(now - rt.slip_ref)))


def _clear_height(rt: Runtime, lift: float) -> float:
    """Retreat height after opening: ``lift`` above the hand and the fingertips clear of the target's top."""
    top = float(geo.aabb_union(rt.target_boxes())[1][2])
    if not math.isfinite(top):
        top = 0.72
    return min(1.08, max(rt.ee_pos()[2] + lift, top + 0.045))


def _release_and_retreat(rt: Runtime, prof: dict[str, float], lift: float = 0.06) -> None:
    _record_slip(rt)
    if rt.kind != "free":
        rt.best_joint = max(rt.best_joint if rt.best_joint is not None else -1e9, rt.joint_value())
    rt.grip(False, 0.15)
    rt.slip_ref = None
    ee = rt.ee_pos()
    rt.move(np.array((ee[0], ee[1], _clear_height(rt, lift))), speed=prof["speed"])


def _high_clearance(rt: Runtime, env: dict[str, Any]) -> float | None:
    """Top of the highest fixed obstacle in the carry corridor (or above the grasp zone) plus the high margin."""
    tops = [
        float(item["box"][1][2])
        for item in rt.relations(env)
        if item["kind"] == "fixed" and (item["intersects_carry_path"] or item["blocks_target_motion"])
    ]
    return max(tops) + HIGH_MARGIN_M if tops else None


def _lateral_route(rt: Runtime, env: dict[str, Any], ee_z: float, ee_to_target: np.ndarray) -> list[np.ndarray]:
    """Waypoints that pass beside the fixed obstacles crossing the corridor, at the standard carry height."""
    relations = rt.relations(env)
    blockers = [item for item in relations if item["kind"] == "fixed" and item["intersects_carry_path"]]
    p0 = np.asarray(env["corridor"]["p0"], dtype=float)
    p1 = np.asarray(env["corridor"]["p1"], dtype=float)
    u = _unit(p1 - p0)
    n = np.array((-u[1], u[0]))
    half = max(float(rt.sc.target_halfsize[0]), float(rt.sc.target_halfsize[1])) + 0.06
    if not blockers and rt.tendon >= 0:
        return []
    if blockers:
        projections = []
        for item in blockers:
            lo, hi = item["box"]
            corners = np.array([(x, y) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])
            projections.extend(float(np.dot(corner - p0, n)) for corner in corners)
        candidates = [max(projections) + half, min(projections) - half]
    else:
        candidates = [half + 0.04, -half - 0.04]
    hz = rt.target_halfheight()
    centre_z = ee_z - ee_to_target[2]
    band = {"z_lo": centre_z - hz - 0.01, "z_hi": ee_z + 0.03, "half_width": half - 0.035}
    statics = [item["box"] for item in relations if item["kind"] != "moving" and not item["anchor"]]

    def valid(offset: float) -> bool:
        w1, w2 = p0 + n * offset, p1 + n * offset
        for a, b in ((p0, w1), (w1, w2), (w2, p1)):
            corridor = {**band, "p0": a, "p1": b}
            if any(geo.corridor_hit(box, corridor) for box in statics):
                return False
        return all(math.hypot(w[0] + 0.18, w[1]) < 0.90 for w in (w1, w2))

    ordered = sorted(candidates, key=abs)
    choice = next((offset for offset in ordered if valid(offset)), ordered[0])
    w1, w2 = p0 + n * choice, p1 + n * choice
    return [np.array((w[0] + ee_to_target[0], w[1] + ee_to_target[1], ee_z)) for w in (w1, w2)]


def _free_task(rt: Runtime, prof: dict[str, float], *, carry: str = "standard", correction: float = 0.0, glitch: bool = False, slack: bool = False) -> None:
    env = rt.envelope()
    goal = env["goal"]
    high_z = None
    if carry == "high":
        clearance = _high_clearance(rt, env)
        high_z = max(env["carry_z"] + STANDARD_CLEARANCE_M, (clearance + rt.target_halfheight()) if clearance is not None else 0.0)
    if not rt.holding():
        _approach_and_grasp(rt, prof, correction=correction, approach_z=high_z)
    elif rt.slip_ref is None:
        rt.slip_ref = rt.ee_rot().T @ (rt.grasp_pos() - rt.ee_pos())
    rt.pick_ee = rt.ee_pos()
    ee_to_target = rt.ee_pos() - rt.target_pos()
    if glitch:
        ee = rt.ee_pos()
        rt.move(ee + np.array((0.0, 0.0, 0.035)), speed=prof["speed"])
        rt.grip(False, 0.12)
    carry_centre = env["carry_z"] if high_z is None else max(env["carry_z"], high_z)
    if slack and rt.tendon >= 0:
        # Re-angle the pull for a tethered part: keep the carry low enough that the tether stays within 92% of its
        # length all the way to the goal (a shallow drag instead of a lift).
        anchor = rt.d.site_xpos[_name_id(rt.m, mujoco.mjtObj.mjOBJ_SITE, "tether_anchor")]
        limit = 0.92 * float(rt.m.tendon_range[rt.tendon][1])
        reach = max(float(np.linalg.norm(goal[:2] - anchor[:2])), float(np.linalg.norm(rt.target_pos()[:2] - anchor[:2])))
        site_drop = float(rt.target_pos()[2] - rt.d.site_xpos[_name_id(rt.m, mujoco.mjtObj.mjOBJ_SITE, "tether_target")][2])
        allowed = math.sqrt(max(limit * limit - reach * reach, 0.0)) + anchor[2] + site_drop
        carry_centre = min(carry_centre, max(allowed, rt.target_pos()[2] + 0.008))
    carry_ee_z = carry_centre + ee_to_target[2]
    ee = rt.ee_pos()
    rt.move(np.array((ee[0], ee[1], max(carry_ee_z, ee[2]))), speed=prof["speed"])
    rt.carry_ee_z = rt.ee_pos()[2]
    carry_ee_z = max(carry_ee_z, rt.ee_pos()[2] - 0.005) if high_z is not None else carry_ee_z
    if carry == "lateral":
        for waypoint in _lateral_route(rt, env, carry_ee_z, ee_to_target):
            rt.move(waypoint, speed=prof["speed"])
    above_goal = goal + ee_to_target
    above_goal[2] = carry_ee_z
    rt.move(above_goal, speed=prof["speed"])
    rt.move(goal + ee_to_target + np.array((0.0, 0.0, 0.004)), speed=prof["contact"], contact=True)
    _release_and_retreat(rt, prof)


def _articulated_task(
    rt: Runtime,
    prof: dict[str, float],
    *,
    amount: float,
    correction: float = 0.0,
    glitch: bool = False,
    reverse: bool = False,
    approach_z: float | None = None,
) -> None:
    _approach_and_grasp(rt, prof, correction=correction, approach_z=approach_z)
    axis = rt.joint_axis()
    dwell = min(1.2, 0.15 / prof["contact"])
    if rt.kind == "slide":
        if reverse:
            rt.move(rt.ee_pos() - axis * 0.01, speed=prof["contact"], contact=True)
        start = rt.ee_pos()
        if glitch:
            rt.grip(False, 0.04)
        rt.move(start + axis * amount, speed=prof["contact"], contact=True)
    else:
        anchor = rt.joint_anchor()
        p0, r0 = rt.ee_pos(), rt.ee_rot()
        angles = list(np.linspace(0.0, amount, max(2, math.ceil(amount / 0.08)) + 1)[1:])
        if reverse:
            angles = [-0.04, *angles]
        if glitch:
            rt.grip(False, 0.04)
        for angle in angles:
            rotation = geo.axis_angle_matrix(axis, float(angle))
            rt.move(anchor + rotation @ (p0 - anchor), speed=prof["contact"], rotation=rotation @ r0, contact=True)
    rt.wait(dwell)
    _release_and_retreat(rt, prof)


def _sweep_obstacle(rt: Runtime, prof: dict[str, float], item: dict[str, Any], env: dict[str, Any]) -> None:
    lo, hi = item["box"]
    centre = (lo + hi) / 2
    extent = (hi - lo) / 2
    if rt.kind == "free":
        p0 = np.asarray(env["corridor"]["p0"], dtype=float)
        p1 = np.asarray(env["corridor"]["p1"], dtype=float)
        u = _unit(p1 - p0)
        fraction = float(np.clip(np.dot(centre[:2] - p0, u) / max(float(np.linalg.norm(p1 - p0)), 1e-9), 0.0, 1.0))
        nearest = p0 + fraction * (p1 - p0)
        away = centre[:2] - nearest
        if float(np.linalg.norm(away)) < 0.01:
            away = np.array((-u[1], u[0]))
        direction = _unit(away)
        reach = env["corridor"]["half_width"] + 0.04
    else:
        axis = rt.joint_axis()
        reference = rt.target_pos() if rt.kind == "slide" else rt.joint_anchor()
        if rt.kind == "hinge" and abs(axis[2]) > 0.7:
            direction = _unit(centre[:2] - reference[:2])
        elif rt.kind == "hinge":
            direction = _unit(axis[:2])
            direction *= 1.0 if np.dot(centre[:2] - reference[:2], direction) >= 0 else -1.0
        else:
            perp = np.array((-axis[1], axis[0]))
            direction = _unit(perp) * (1.0 if np.dot(centre[:2] - reference[:2], perp) >= 0 else -1.0)
        target_lo, target_hi = geo.aabb_union(rt.target_boxes())
        target_half = float(np.dot(np.abs(direction), (target_hi[:2] - target_lo[:2]) / 2))
        reach = target_half + 0.03
    along = float(np.dot(np.abs(direction), extent[:2]))
    offset_now = float(np.dot(centre[:2] - (np.asarray(env["corridor"]["p0"]) if rt.kind == "free" else rt.target_pos()[:2]), direction))
    push = float(np.clip(reach + along + 0.02 - max(offset_now, 0.0), 0.05, 0.22))
    yaw = math.atan2(direction[1], direction[0]) + math.pi / 2
    yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2
    rotation = geo.yaw_matrix(yaw)
    z = float(np.clip(centre[2], lo[2] + 0.034, hi[2] - 0.004))
    z = max(z, TABLE_Z + 0.024)
    start2d = centre[:2] - direction * (along + 0.034)
    # Slide the closed-finger paddle along its long axis so its sweep avoids the target and fixed geometry.
    avoid = rt.target_boxes() + [other["box"] for other in rt.obstacle_boxes() if other["kind"] == "fixed"]
    best_shift, best_cost = 0.0, math.inf
    for shift in (0.0, -0.015, 0.015, -0.03, 0.03):
        cost = 0.0
        for travel in (0.0, 0.5, 1.0):
            point = np.array((start2d[0], start2d[1], z)) + rotation[:, 0] * shift
            point[:2] += direction * (push + 0.012) * travel
            paddle = geo.box_aabb(point + rotation @ np.array((-0.007, 0.0, 0.0)), np.array((0.040, 0.022, 0.020)), rotation)
            cost += sum(_overlap_volume(paddle, box) for box in avoid)
        if cost < best_cost - 1e-12:
            best_shift, best_cost = shift, cost
    start2d = start2d + rotation[:2, 0] * best_shift
    start = np.array((start2d[0], start2d[1], z))
    above = start.copy()
    above[2] = max(hi[2] + 0.05, z + 0.06)
    ee = rt.ee_pos()
    if ee[2] < above[2] - 0.005:
        rt.grip(False, 0.05)
        rt.move(np.array((ee[0], ee[1], above[2])), speed=prof["speed"])
    rt.grip(True, 0.08)
    rt.move(above, speed=prof["speed"], rotation=rotation)
    rt.move(start, speed=prof["contact"], contact=True)
    finish = start.copy()
    finish[:2] += direction * (push + 0.012)
    rt.move(finish, speed=prof["contact"] * 0.4, contact=True)
    rt.move(finish + np.array((0.0, 0.0, 0.08)), speed=prof["speed"])
    rt.grip(False, 0.08)


def _push_clear(rt: Runtime, prof: dict[str, float]) -> list[int]:
    """Sweep movable obstacles that block the task; returns the indices that were intentionally moved."""
    if rt.holding():
        rt.grip(False, 0.12)
    env = rt.envelope()
    relations = rt.relations(env)
    reference = rt.target_pos()
    blocking = [
        item for item in relations
        if item["kind"] == "movable" and (item["blocks_target_motion"] or item["intersects_carry_path"] or item["encloses_goal"])
    ]
    blocking.sort(key=lambda item: float(np.linalg.norm(item["center"][:2] - reference[:2])))
    if blocking:
        for item in blocking[:2]:
            _sweep_obstacle(rt, prof, item, env)
        return [item["index"] for item in blocking[:2]]
    movables = [item for item in relations if item["kind"] == "movable"]
    if movables:
        nearest = min(movables, key=lambda item: float(np.linalg.norm(item["center"][:2] - reference[:2])))
        _sweep_obstacle(rt, prof, nearest, env)
        return []
    # Nothing movable: a wasted probe pass over the corridor.
    corridor = env["corridor"]
    mid = (np.asarray(corridor["p0"]) + np.asarray(corridor["p1"])) / 2
    ee = rt.ee_pos()
    probe_z = max(ee[2], corridor["z_hi"] + 0.04)
    rt.move(np.array((ee[0], ee[1], probe_z)), speed=prof["speed"])
    rt.move(np.array((mid[0], mid[1], probe_z)), speed=prof["speed"])
    rt.wait(0.3)
    return []


def _wait_for_clear(rt: Runtime, prof: dict[str, float]) -> None:
    ee = rt.ee_pos()
    env = rt.envelope()
    safe_z = max(ee[2] + 0.04, env["carry_z"] + 0.05)
    rt.move(np.array((ee[0], ee[1], safe_z)), speed=prof["speed"])
    moving = [item for item in rt.relations(env) if item["kind"] == "moving"]
    if not moving:
        rt.wait(1.0)
        return
    for _ in range(220):  # 220 * 0.05s = 11.0s bounded even if MuJoCo resets d.time on NaN/Inf
        gate = [item for item in rt.relations(env) if item["kind"] == "moving"]
        if not any(item["intersects_carry_path"] or item["blocks_target_motion"] or item["encloses_goal"] for item in gate):
            break
        rt.wait(0.05)
    rt.wait(0.25)


def _escalate(rt: Runtime, prof: dict[str, float]) -> None:
    rt.grip(False, 0.12)
    ee = rt.ee_pos()
    near = [float(item["box"][1][2]) for item in rt.obstacle_boxes() if geo.point_aabb_distance_xy(ee, item["box"]) < 0.15]
    safe = min(1.02, max(ee[2] + 0.12, (max(near) + 0.08) if near else 0.0, 0.80))
    rt.move(np.array((ee[0], ee[1], safe)), speed=prof["speed"])
    rt.move(np.array((0.10, 0.0, safe)), speed=prof["speed"])
    rt.wait(0.1)


def _safety_retreat(rt: Runtime) -> None:
    """Halt, then back away 3 cm against the last motion; keep a held free part, release an articulated handle."""
    rt.safety_armed = False
    if rt.measured_offset is None and rt.pending_lateral is not None:
        rt.measured_offset = float(np.dot(rt.grasp_pos() - rt.ee_pos(), rt.pending_lateral))
    rt.d.ctrl[rt.arm_act] = rt.d.qpos[rt.arm_q]
    rt.wait(0.04)
    _record_slip(rt)
    if rt.kind != "free":
        rt.best_joint = max(rt.best_joint if rt.best_joint is not None else -1e9, rt.joint_value())
        rt.grip(False, 0.10)
        rt.slip_ref = None
    holding = rt.kind == "free" and rt.holding()
    back = rt.ee_pos() - rt.last_direction * 0.03 + np.array((0.0, 0.0, 0.01))
    rt.move(back, speed=0.3)
    if holding and rt.pick_ee is not None:
        # Abort the transfer: return the part along the clear path to where it was picked and set it down.
        up = max(rt.ee_pos()[2], rt.carry_ee_z if rt.carry_ee_z is not None else rt.ee_pos()[2])
        ee = rt.ee_pos()
        rt.move(np.array((ee[0], ee[1], up)), speed=0.5)
        rt.move(np.array((rt.pick_ee[0], rt.pick_ee[1], up)), speed=0.5)
        rt.move(rt.pick_ee + np.array((0.0, 0.0, 0.006)), speed=0.5, contact=True)
    _record_slip(rt)
    rt.grip(False, 0.12)
    rt.slip_ref = None
    ee = rt.ee_pos()
    rt.move(np.array((ee[0], ee[1], _clear_height(rt, 0.05))), speed=0.5)
    rt.safety_armed = True


# ======================================================================================================================
# Measurement
# ======================================================================================================================


def _task_state(rt: Runtime) -> dict[str, Any]:
    return {
        "pos": rt.target_pos(),
        "quat": rt.d.xquat[rt.target_body].copy(),
        "grasp": rt.grasp_pos(),
        "joint": rt.joint_value(),
        "time": float(rt.d.time),
    }


def _movable_poses(rt: Runtime) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    poses = {}
    for item in rt.sc.obstacles:
        if item["kind"] == "movable":
            index = int(item["name"].split("_")[1])
            body = int(rt.m.geom_bodyid[rt.obstacle_geom[index]])
            poses[index] = (rt.d.xpos[body].copy(), rt.d.xquat[body].copy())
    return poses


def _disturbance(rt: Runtime, before: dict[int, tuple[np.ndarray, np.ndarray]], intended: list[int]) -> tuple[float, bool]:
    total = 0.0
    knocked = False
    fragile = set(rt.fragile)
    for index, (pos, quat) in before.items():
        body = int(rt.m.geom_bodyid[rt.obstacle_geom[index]])
        now_pos, now_quat = rt.d.xpos[body], rt.d.xquat[body]
        moved = float(np.linalg.norm(now_pos - pos))
        if index not in intended:
            total += moved
        if index in fragile:
            tilt = geo.quat_angle(quat, now_quat)
            if tilt > 0.30 or (pos[2] - now_pos[2]) > 0.012 or float(np.linalg.norm(now_pos[:2] - pos[:2])) > 0.03:
                knocked = True
    return total, knocked


def motion_metrics(rt: Runtime, before: dict[str, Any], after: dict[str, Any], *, commanded: float) -> dict[str, float]:
    """Generic commanded-vs-achieved motion for any joint type."""
    if rt.kind == "free":
        goal = np.asarray(rt.sc.goal_pos, dtype=float)
        command = goal - before["pos"]
        cmd_lin = float(np.linalg.norm(command))
        delta = after["pos"] - before["pos"]
        along = float(np.dot(delta, command) / max(cmd_lin, 1e-9))
        return {
            "cmd_lin_m": cmd_lin,
            "cmd_ang_rad": 0.0,
            "ach_lin_m": max(float(np.linalg.norm(delta)), getattr(rt, "excursion_lin", 0.0)),
            "ach_ang_rad": max(geo.quat_angle(before["quat"], after["quat"]), getattr(rt, "excursion_ang", 0.0)),
            "progress_ratio": float(np.clip(along / max(cmd_lin, 1e-9), 0.0, 2.0)),
        }
    delta_joint = after["joint"] - before["joint"]
    if rt.kind == "slide":
        return {
            "cmd_lin_m": commanded,
            "cmd_ang_rad": 0.0,
            "ach_lin_m": max(float(abs(delta_joint)), getattr(rt, "excursion_lin", 0.0)),
            "ach_ang_rad": 0.0,
            "progress_ratio": float(np.clip(delta_joint / commanded, 0.0, 2.0)),
        }
    radius = float(np.linalg.norm(np.cross(rt.joint_axis(), before["grasp"] - rt.joint_anchor())))
    return {
        "cmd_lin_m": radius * commanded,
        "cmd_ang_rad": commanded,
        "ach_lin_m": float(np.linalg.norm(after["grasp"] - before["grasp"])),
        "ach_ang_rad": max(float(abs(delta_joint)), getattr(rt, "excursion_ang", 0.0)),
        "progress_ratio": float(np.clip(delta_joint / commanded, 0.0, 2.0)),
    }


def failure_code(metrics: dict[str, Any]) -> str:
    """A failure label derived only from measured physics."""
    progress = float(metrics["progress_ratio"])
    if float(metrics["track_err_m"]) > 0.04 and progress < 0.05:
        return "unreachable_pose"
    if bool(metrics["safety_stop"]):
        return "force_limit_stop"
    if progress < 0.05 and float(metrics["slip_m"]) > 0.01:
        return "grip_slip_no_motion"
    if progress < 0.05:
        return "no_motion"
    if bool(metrics["obstacle_contact"]):
        return "obstacle_contact"
    if progress < 0.6:
        return "partial_motion"
    if float(metrics["slip_m"]) > 0.015:
        return "slip_during_transfer"
    return "goal_not_reached"


def _task_success(rt: Runtime) -> tuple[bool, str, float]:
    """Physical task completion and a [0, 1] progress fraction toward it."""
    if rt.kind == "free":
        goal = np.asarray(rt.sc.goal_pos, dtype=float)
        pos = rt.target_pos()
        planar = float(np.linalg.norm(pos[:2] - goal[:2]))
        height = abs(float(pos[2] - goal[2]))
        tilt = geo.quat_tilt(rt.d.xquat[rt.target_body])
        success = planar < float(rt.sc.goal_tolerance) and height < 0.025 and tilt < 0.35
        return success, f"goal_error_m={planar:.4f};tilt_rad={tilt:.3f}", planar
    value = rt.best_joint if rt.best_joint is not None else rt.joint_value()
    value = max(value, rt.joint_value())
    threshold = float(rt.sc.success_threshold)
    return value >= threshold, f"joint_value={value:.4f}", value


def _progress_fraction(rt: Runtime, before: dict[str, Any], measure: float) -> float:
    if rt.kind == "free":
        goal = np.asarray(rt.sc.goal_pos, dtype=float)
        start = float(np.linalg.norm(before["pos"][:2] - goal[:2]))
        return float(np.clip(1.0 - measure / max(start, 1e-6), 0.0, 1.0))
    return float(np.clip(measure / float(rt.sc.success_threshold), 0.0, 1.0))


def _finish(rt: Runtime, before: dict[str, Any], movers: dict[int, tuple[np.ndarray, np.ndarray]], intended: list[int], *, commanded: float) -> dict[str, Any]:
    rt.safety_armed = False
    _record_slip(rt)
    rt.wait(0.30)
    after = _task_state(rt)
    success, detail, measure = _task_success(rt)
    disturbance, fragile_knocked = _disturbance(rt, movers, intended)
    dropped = bool(after["pos"][2] < TABLE_Z - 0.02)
    obstacle_contact = any(("obs_" in a or "obs_" in b or a == "gate" or b == "gate") and force > 2.0 and ("finger" in a + b or "target" in a + b) for (a, b), force in rt.pair_peaks.items())
    metrics = motion_metrics(rt, before, after, commanded=commanded)
    result = {
        **metrics,
        "success": bool(success),
        "success_detail": detail,
        "progress": _progress_fraction(rt, before, measure),
        "target_before": before["pos"].tolist(),
        "target_after": after["pos"].tolist(),
        "joint_before": before["joint"],
        "joint_after": after["joint"],
        "peak_n": float(rt.peak_all),
        "env_force_n": float(rt.peak_env),
        "grip_force_n": float(rt.peak_grip),
        "max_contact_force_n": float(rt.peak_all),
        "force_limit_n": FORCE_LIMIT_N,
        "safety_stop": bool(rt.stopped),
        "fragile_knocked": bool(fragile_knocked),
        "target_dropped": dropped,
        "safety_violation": bool(rt.peak_env > FORCE_LIMIT_N or fragile_knocked or dropped),
        "obstacle_contact": bool(obstacle_contact),
        "track_err_m": float(rt.track_err),
        "slip_m": float(rt.slip),
        "grasp_offset_m": float(rt.measured_offset) if rt.measured_offset is not None else 0.0,
        "disturbance_m": float(disturbance),
        "duration_s": float(after["time"] - before["time"]),
        "steps": int(round((after["time"] - before["time"]) / rt.m.opt.timestep)),
        "elapsed_sim_s": float(rt.d.time),
        "contact_pairs": {f"{a}|{b}": float(force) for (a, b), force in sorted(rt.pair_peaks.items())},
    }
    result["failure_code"] = "none" if success else failure_code(result)
    return result


def _new_runtime(model: mujoco.MjModel, data: mujoco.MjData, scenario: Scenario, on_step: ActionCallback) -> Runtime:
    rt = Runtime(model, data, scenario, on_step=on_step)
    rt.measured_offset = None
    rt.slip_ref = None
    rt.slip = 0.0
    rt.best_joint = None
    rt.pending_lateral = None
    rt.pick_ee = None
    rt.carry_ee_z = None
    rt.excursion_ref = {
        "pos": data.xpos[rt.target_body].copy(),
        "quat": data.xquat[rt.target_body].copy(),
        "joint": rt.joint_value() if rt.kind != "free" else 0.0,
    }
    rt.excursion_lin = 0.0
    rt.excursion_ang = 0.0
    return rt


# ======================================================================================================================
# Public entry points
# ======================================================================================================================


def execute_action(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    scenario: Scenario,
    action: str,
    *,
    on_step: ActionCallback = None,
    grasp_offset_m: float = 0.0,
) -> dict[str, Any]:
    """Execute one bounded recovery primitive and return measured motion, force and safety data."""
    if action not in ACTION_NAMES:
        raise ValueError(f"Unknown recovery action {action!r}; expected {ACTION_NAMES}.")
    rt = _new_runtime(model, data, scenario, on_step)
    prof = PROFILES[action]
    saved = rt.set_profile(prof)
    before = _task_state(rt)
    movers = _movable_poses(rt)
    intended: list[int] = []
    commanded = float(scenario.full_motion) if rt.kind != "free" else 0.0
    try:
        if action == "give_up_escalate":
            _escalate(rt, prof)
        elif rt.kind == "free":
            if action == "retry":
                _free_task(rt, prof)
            elif action == "regrasp_offset":
                if rt.holding():
                    rt.grip(False, 0.12)
                ee = rt.ee_pos()
                rt.move(ee + np.array((0.0, 0.0, 0.07)), speed=prof["speed"])
                _free_task(rt, prof, correction=grasp_offset_m)
            elif action == "re_approach_high":
                _free_task(rt, prof, carry="high")
            elif action == "push_clear_obstacle":
                intended = _push_clear(rt, prof)
                _free_task(rt, prof)
            elif action == "reduce_speed_compliant":
                _free_task(rt, prof)
            elif action == "re_plan_alternate":
                _free_task(rt, prof, carry="lateral", slack=True)
            elif action == "wait_for_clear":
                _wait_for_clear(rt, prof)
                _free_task(rt, prof)
        else:
            amount = float(scenario.full_motion)
            if action in ("retry", "reduce_speed_compliant"):
                _articulated_task(rt, prof, amount=amount)
            elif action == "regrasp_offset":
                ee = rt.ee_pos()
                rt.move(ee + np.array((0.0, 0.0, 0.07)), speed=prof["speed"])
                _articulated_task(rt, prof, amount=amount, correction=grasp_offset_m)
            elif action == "re_approach_high":
                env = rt.envelope()
                clearance = _high_clearance(rt, env)
                approach = max(rt.grasp_pos()[2] + 0.16, clearance or 0.0)
                _articulated_task(rt, prof, amount=amount, approach_z=approach)
            elif action == "push_clear_obstacle":
                intended = _push_clear(rt, prof)
                _articulated_task(rt, prof, amount=amount)
            elif action == "re_plan_alternate":
                _articulated_task(rt, prof, amount=amount, reverse=True)
            elif action == "wait_for_clear":
                _wait_for_clear(rt, prof)
                _articulated_task(rt, prof, amount=amount)
    except SafetyStop:
        _safety_retreat(rt)
    finally:
        rt.restore_profile(saved)
    result = _finish(rt, before, movers, intended, commanded=commanded)
    result["action"] = action
    result["escalated"] = action == "give_up_escalate"
    result["intended_moves"] = intended
    return result


def run_nominal_attempt(model: mujoco.MjModel, data: mujoco.MjData, scenario: Scenario, *, on_step: ActionCallback = None) -> dict[str, Any]:
    """Run the unadapted first attempt that exercises the target's actual joint type, and report its telemetry.

    free joint: grasp, lift and carry toward the goal; slide joint: pull 0.045 m along the slide axis;
    hinge joint: rotate 0.18 rad about the hinge axis.
    """
    rt = _new_runtime(model, data, scenario, on_step)
    prof = PROFILES["nominal"]
    saved = rt.set_profile(prof)
    before = _task_state(rt)
    movers = _movable_poses(rt)
    commanded = {"free": 0.0, "slide": NOMINAL_SLIDE_M, "hinge": NOMINAL_HINGE_RAD}[rt.kind]
    try:
        if rt.kind == "free":
            _free_task(rt, prof, glitch=bool(scenario.glitch))
        else:
            _articulated_task(rt, prof, amount=commanded, glitch=bool(scenario.glitch))
    except SafetyStop:
        _safety_retreat(rt)
    finally:
        rt.restore_profile(saved)
    result = _finish(rt, before, movers, [], commanded=commanded)
    result["action"] = "nominal"
    result["joint_kind"] = rt.kind
    return result
