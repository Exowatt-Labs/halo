"""Pure-numpy geometric helpers shared by the recovery primitives and the observation relations."""

from __future__ import annotations

import math

import numpy as np

AXES = np.eye(3)


def box_aabb(center: np.ndarray, halfsize: np.ndarray, rotation: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """World AABB of an oriented box."""
    center = np.asarray(center, dtype=float)
    halfsize = np.asarray(halfsize, dtype=float)
    extent = halfsize if rotation is None else np.abs(np.asarray(rotation, dtype=float).reshape(3, 3)) @ halfsize
    return center - extent, center + extent


def aabb_union(boxes: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    lows = np.array([box[0] for box in boxes])
    highs = np.array([box[1] for box in boxes])
    return lows.min(axis=0), highs.max(axis=0)


def aabb_overlap(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray], margin: float = 0.0) -> bool:
    return bool(np.all(a[0] - margin <= b[1]) and np.all(b[0] - margin <= a[1]))


def point_aabb_distance_xy(point: np.ndarray, box: tuple[np.ndarray, np.ndarray]) -> float:
    lo, hi = box
    dx = max(lo[0] - point[0], 0.0, point[0] - hi[0])
    dy = max(lo[1] - point[1], 0.0, point[1] - hi[1])
    return math.hypot(dx, dy)


def segment_aabb_distance_xy(p0: np.ndarray, p1: np.ndarray, box: tuple[np.ndarray, np.ndarray], samples: int = 32) -> float:
    p0 = np.asarray(p0, dtype=float)[:2]
    p1 = np.asarray(p1, dtype=float)[:2]
    best = math.inf
    for fraction in np.linspace(0.0, 1.0, samples):
        best = min(best, point_aabb_distance_xy(p0 + fraction * (p1 - p0), box))
    return best


def corridor_hit(box: tuple[np.ndarray, np.ndarray], corridor: dict) -> bool:
    """Whether an AABB enters a swept corridor (segment in xy inflated by half_width, between z_lo and z_hi)."""
    lo, hi = box
    if hi[2] < corridor["z_lo"] or lo[2] > corridor["z_hi"]:
        return False
    return segment_aabb_distance_xy(corridor["p0"], corridor["p1"], box) <= corridor["half_width"]


def ray_hits_aabb(origin: np.ndarray, direction: np.ndarray, box: tuple[np.ndarray, np.ndarray], max_distance: float) -> bool:
    lo, hi = box
    t_min, t_max = 0.0, max_distance
    for axis in range(3):
        if abs(direction[axis]) < 1e-12:
            if origin[axis] < lo[axis] or origin[axis] > hi[axis]:
                return False
            continue
        t1 = (lo[axis] - origin[axis]) / direction[axis]
        t2 = (hi[axis] - origin[axis]) / direction[axis]
        t1, t2 = min(t1, t2), max(t1, t2)
        t_min, t_max = max(t_min, t1), min(t_max, t2)
        if t_min > t_max:
            return False
    return True


def enclosure_members(goal: np.ndarray, boxes: list[tuple[np.ndarray, np.ndarray]], reach: float = 0.25) -> list[bool]:
    """Per box: whether it is part of a closure around ``goal`` (rays along +-x, +-y and +z are all blocked), or it
    occupies the goal point itself."""
    goal = np.asarray(goal, dtype=float)
    members = [bool(np.all(box[0] <= goal) and np.all(goal <= box[1])) for box in boxes]
    directions = [AXES[0], -AXES[0], AXES[1], -AXES[1], AXES[2]]
    hits = [[ray_hits_aabb(goal, direction, box, reach) for box in boxes] for direction in directions]
    if all(any(row) for row in hits):
        for index in range(len(boxes)):
            if any(row[index] for row in hits):
                members[index] = True
    return members


def axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    k = np.array(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)))
    return np.eye(3) + s * k + (1.0 - c) * (k @ k)


def rotation_log(rotation: np.ndarray) -> np.ndarray:
    """Rotation vector of a rotation matrix."""
    cosine = float(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0))
    angle = math.acos(cosine)
    skew = np.array((rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]))
    if angle < 1e-7:
        return skew * 0.5
    if math.pi - angle < 1e-4:
        diag = np.clip((np.diag(rotation) + 1.0) / 2.0, 0.0, None)
        axis = np.sqrt(diag)
        axis[1] = math.copysign(axis[1], rotation[0, 1] + rotation[1, 0]) if axis[0] > 1e-6 else axis[1]
        axis[2] = math.copysign(axis[2], rotation[0, 2] + rotation[2, 0]) if axis[0] > 1e-6 else axis[2]
        return axis / max(float(np.linalg.norm(axis)), 1e-12) * angle
    return skew * (angle / (2.0 * math.sin(angle)))


def rotation_from_vector(vector: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3)
    return axis_angle_matrix(vector / angle, angle)


def yaw_matrix(yaw: float) -> np.ndarray:
    return axis_angle_matrix(AXES[2], yaw)


def quat_tilt(quat_wxyz: np.ndarray) -> float:
    """Angle between a body's z axis and world z."""
    w, x, y, z = (float(v) for v in quat_wxyz)
    cos_tilt = 1.0 - 2.0 * (x * x + y * y)
    return math.acos(max(-1.0, min(1.0, cos_tilt)))


def quat_angle(q0: np.ndarray, q1: np.ndarray) -> float:
    dot = abs(float(np.dot(np.asarray(q0, dtype=float), np.asarray(q1, dtype=float))))
    return 2.0 * math.acos(max(-1.0, min(1.0, dot)))
