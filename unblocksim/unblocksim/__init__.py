"""Procedural MuJoCo tasks for learning safe robotic recovery."""

from importlib import import_module
from typing import Any

__all__ = ["ACTION_NAMES", "HELD_OUT_FAMILIES", "OOD_DEV_FAMILIES", "TASK_FAMILIES", "TRAIN_FAMILIES"]  # noqa: F822 -- lazy API.


def __getattr__(name: str) -> Any:
    """Load the simulator-backed API only when requested, so lightweight helpers need no MuJoCo installation."""
    if name == "ACTION_NAMES":
        return import_module(".action_spec", __name__).ACTION_NAMES
    if name in {"HELD_OUT_FAMILIES", "OOD_DEV_FAMILIES", "TASK_FAMILIES", "TRAIN_FAMILIES"}:
        return getattr(import_module(".mjcf_builder", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
