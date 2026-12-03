"""Launch independent DiLoCo workers on one node with one visible GPU per process."""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from halo.distributed.diloco import DiLoCoConfig

logger = logging.getLogger(__name__)

_WORKER_SCORE_ENV = "HALO_DILOCO_WORKER_SCORE"

_TRAINING_BOOTSTRAP = r"""
import inspect
import os
import runpy
import sys
from halo.distributed.diloco import DiLoCoConfig, DiLoCoTrainerCallback, LocalRoundStore
from halo.env import env_float
from transformers import Trainer

config = DiLoCoConfig.from_json(os.environ["HALO_DILOCO_CONFIG_JSON"])
score = env_float("__WORKER_SCORE_ENV__", None)
score_provider = (lambda model, state: score) if score is not None else None
callback = DiLoCoTrainerCallback(config, store=LocalRoundStore(config.sync_dir), score_provider=score_provider)
original_init = Trainer.__init__
init_sig = inspect.signature(original_init)
created = {"count": 0}
def init_with_diloco(self, *args, **kwargs):
    bound = init_sig.bind_partial(self, *args, **kwargs)
    attached = list(bound.arguments.get("callbacks") or ())
    if all(candidate is not callback for candidate in attached):
        attached.append(callback)
    bound.arguments["callbacks"] = attached
    created["count"] += 1
    return original_init(*bound.args, **bound.kwargs)
Trainer.__init__ = init_with_diloco
script, train_config, *extra_args = sys.argv[1:]
sys.argv = [script, train_config, *extra_args]
try:
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as error:
        if error.code not in (None, 0):
            raise
    if created["count"] == 0:
        raise RuntimeError("The training script did not construct a Transformers Trainer; DiLoCo was not attached.")
finally:
    Trainer.__init__ = original_init
"""


def _automatic_training_command(config_data: Mapping[str, Any], cwd: Path) -> list[str] | None:
    script_value = config_data.get("training_script")
    config_value = config_data.get("training_config")
    if script_value is None and config_value is None:
        return None
    if not isinstance(script_value, str) or not isinstance(config_value, str):
        raise TypeError("training_script and training_config must both be relative or absolute paths.")
    script = Path(script_value).expanduser()
    training_config = Path(config_value).expanduser()
    if not script.is_absolute():
        script = cwd / script
    if not training_config.is_absolute():
        training_config = cwd / training_config
    script = script.resolve()
    training_config = training_config.resolve()
    if not script.is_file() or not training_config.is_file():
        raise FileNotFoundError(f"Missing training script {script} or training config {training_config}.")
    extra_args = config_data.get("training_args", [])
    if not isinstance(extra_args, list) or any(not isinstance(argument, str) for argument in extra_args):
        raise TypeError("training_args must be a list of strings.")
    return [
        sys.executable,
        "-c",
        _TRAINING_BOOTSTRAP.replace("__WORKER_SCORE_ENV__", _WORKER_SCORE_ENV),
        str(script),
        str(training_config),
        *extra_args,
    ]


def run_local_workers(config_path: str | Path, num_workers: int) -> int:
    """Run the configured worker command once per visible GPU and stop peers on a failed worker."""
    if num_workers < 1:
        raise ValueError(f"num_workers must be positive, got {num_workers}.")
    path = Path(config_path).expanduser().resolve()
    with path.open(encoding="utf-8") as handle:
        config_data = yaml.safe_load(handle)
    if not isinstance(config_data, dict):
        raise TypeError(f"Local DiLoCo config {path} must contain a YAML or JSON object.")
    run_id = config_data.get("run_id")
    diloco_values = config_data.get("diloco", {})
    if not isinstance(diloco_values, dict):
        raise TypeError("The 'diloco' section must be a mapping.")
    if run_id is None:
        run_id = diloco_values.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("Local DiLoCo config must provide run_id at top level or under 'diloco'.")
    cwd_value = config_data.get("cwd")
    cwd = Path(cwd_value).expanduser().resolve() if cwd_value else Path.cwd()
    if not cwd.is_dir():
        raise ValueError(f"Worker cwd is not a directory: {cwd}")
    command = config_data.get("command")
    if command is None:
        command = _automatic_training_command(config_data, cwd)
    if not isinstance(command, Sequence) or isinstance(command, str) or not command:
        raise ValueError(
            "Local DiLoCo config needs either training_script + training_config or a non-empty command list."
        )
    if any(not isinstance(argument, str) for argument in command):
        raise TypeError("Every local worker command argument must be a string.")
    sync_dir = diloco_values.get("sync_dir", f"/tmp/diloco/{run_id}")
    sync_dir = str(Path(sync_dir).expanduser().resolve())
    diloco_values = {
        **diloco_values,
        "run_id": run_id,
        "sync_dir": sync_dir,
        "num_workers": num_workers,
        "enabled": True,
        "is_modal_volume": False,
    }
    diloco_values.pop("worker_id", None)
    base_env = config_data.get("env", {})
    if not isinstance(base_env, dict) or any(
        not isinstance(key, str) or not isinstance(value, str) for key, value in base_env.items()
    ):
        raise TypeError("The optional 'env' section must map string names to string values.")
    worker_envs = config_data.get("worker_env", {})
    if not isinstance(worker_envs, dict):
        raise TypeError("The optional 'worker_env' section must be a mapping from worker IDs to environment maps.")
    processes: dict[int, subprocess.Popen] = {}
    placeholders = {
        "run_id": run_id,
        "num_workers": str(num_workers),
        "sync_dir": sync_dir,
    }
    try:
        for worker_id in range(num_workers):
            worker_config = DiLoCoConfig(worker_id=worker_id, **diloco_values)
            worker_placeholders = {**placeholders, "worker_id": str(worker_id)}
            worker_command = [
                argument.replace("{run_id}", worker_placeholders["run_id"])
                .replace("{num_workers}", worker_placeholders["num_workers"])
                .replace("{sync_dir}", worker_placeholders["sync_dir"])
                .replace("{worker_id}", worker_placeholders["worker_id"])
                for argument in command
            ]
            environment = os.environ.copy()
            project_root = str(Path(__file__).resolve().parents[2])
            existing_pythonpath = environment.get("PYTHONPATH")
            environment["PYTHONPATH"] = (
                f"{project_root}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else project_root
            )
            environment.update(base_env)
            worker_specific = worker_envs.get(str(worker_id), worker_envs.get(worker_id, {}))
            if not isinstance(worker_specific, dict) or any(
                not isinstance(key, str) or not isinstance(value, str) for key, value in worker_specific.items()
            ):
                raise TypeError(f"worker_env[{worker_id}] must map string names to string values.")
            environment.update(worker_specific)
            environment.update(
                {
                    "CUDA_VISIBLE_DEVICES": str(worker_id),
                    "HALO_DILOCO_CONFIG_JSON": worker_config.to_json(),
                    "HALO_DILOCO_RUN_ID": run_id,
                    "HALO_DILOCO_SYNC_DIR": sync_dir,
                    "HALO_DILOCO_WORKER_ID": str(worker_id),
                    "HALO_DILOCO_NUM_WORKERS": str(num_workers),
                }
            )
            worker_score = config_data.get("worker_eval_score")
            if worker_score is not None:
                environment.update({"HALO_DILOCO_WORKER_SCORE": str(worker_score)})
            processes[worker_id] = subprocess.Popen(worker_command, cwd=cwd, env=environment)
            logger.info(
                "Started DiLoCo worker %d/%d: %s",
                worker_id,
                num_workers,
                worker_command,
            )

        pending = dict(processes)
        while pending:
            finished = [(worker_id, process.poll()) for worker_id, process in pending.items()]
            for worker_id, returncode in finished:
                if returncode is None:
                    continue
                pending.pop(worker_id)
                if returncode != 0:
                    logger.error(
                        "DiLoCo worker %d exited with status %d; stopping remaining workers.",
                        worker_id,
                        returncode,
                    )
                    _terminate_workers(pending)
                    return returncode
            if pending:
                time.sleep(0.2)
        return 0
    except KeyboardInterrupt:
        _terminate_workers(processes)
        return 130
    except BaseException:
        _terminate_workers(processes)
        raise
    finally:
        for process in processes.values():
            if process.poll() is None:
                process.terminate()
                process.wait()


def _terminate_workers(processes: Mapping[int, subprocess.Popen]) -> None:
    for process in processes.values():
        if process.poll() is None:
            process.terminate()
    for process in processes.values():
        if process.poll() is None:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Spawn one independent worker per GPU. Config YAML/JSON needs run_id and either a training_script + "
            "training_config (the launcher attaches the DiLoCo callback) or a custom command list."
        )
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        required=True,
        help="number of GPUs and independent worker processes",
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="YAML/JSON worker config with training paths or command and DiLoCo settings",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run_local_workers(args.config, args.num_workers)
    except (OSError, TypeError, ValueError, yaml.YAMLError) as error:
        logger.error("DiLoCo local launcher: %s", error)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
