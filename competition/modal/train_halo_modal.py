"""Halo on Modal: smoke SFT and budget-bounded UnblockSim DiLoCo runs.

Smoke checks:
    modal run competition/modal/train_halo_modal.py --mode smoke --gpu h100
    modal run competition/modal/train_halo_modal.py --mode smoke --gpu b200

Full-scale UnblockSim run (launch only after an explicit operator decision):
    modal run competition/modal/train_halo_modal.py --mode diloco \\
        --max-total-cost-usd 15.00 --estimated-worker-usd-per-hour 7.50

The full-scale image overlays this checkout's Halo source onto the pinned 1.3.0
runtime, so the worker actually runs the new objective/config code rather than
silently using the prebuilt image's older Halo package. Four workers read one
presharded-in-container dataset, train independently, and synchronize LoRA
adapters through the Modal Volume `halo-runs`.
"""

from __future__ import annotations

import json
import math
import os
import signal
import sys
import time
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import modal

HALO_VERSION = "1.3.0"
VOLUME_PATH = "/mnt/halo"
SYNC_VOLUME_PATH = "/mnt/diloco-sync"
RUNS_PATH = f"{SYNC_VOLUME_PATH}/runs/diloco"
_THIS_FILE = Path(__file__).resolve()
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else Path("/opt/halo-src")
TRAIN_CONFIG = REPO_ROOT / "examples/grpo/offline/ministral3/ministral3-8b-unblocksim-diloco-full.yaml"
TRAIN_DATA = REPO_ROOT / "unblocksim/data_full/train_offline_grpo.jsonl"
OFFLINE_SCRIPT = REPO_ROOT / "scripts/training/grpo/offline.py"
WORKER_COUNT = 4
FULL_DATASET_GROUPS = 3200
COMPLETIONS_PER_GROUP = 8
GROUPS_PER_WORKER = FULL_DATASET_GROUPS // WORKER_COUNT
GROUPS_PER_OPTIMIZER_STEP = 2 * 2
OPTIMIZER_STEPS_PER_WORKER = GROUPS_PER_WORKER * 2 // GROUPS_PER_OPTIMIZER_STEP
SYNC_EVERY_STEPS = 50
EXPECTED_ROUNDS = OPTIMIZER_STEPS_PER_WORKER // SYNC_EVERY_STEPS
WORKER_FUNCTION_TIMEOUT_SECONDS = 3600
MAX_TOTAL_COST_USD = 15.00
DEFAULT_WORKER_USD_PER_HOUR = 7.50
MIN_WORKER_USD_PER_HOUR = 7.50
BUDGET_RESERVE_FRACTION = 0.10

app = modal.App("halo-unblocksim")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
sync_volume = modal.Volume.from_name("halo-diloco-sync", create_if_missing=True, version=2)


def halo_image(arch: str) -> modal.Image:
    """arch: 'hopper' for H100/H200, 'blackwell' for B200/B300."""
    return (
        modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{arch}-{HALO_VERSION}")
        .entrypoint([])
        .run_commands(
            "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' "
            f"'whitehalo=={HALO_VERSION}'"
        )
        .env(
            {
                "HALO_IN_CONTAINER": "1",
                "PYTHONPATH": "/workspace",
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "HF_HOME": f"{VOLUME_PATH}/hf",
                "HF_DATASETS_CACHE": f"{VOLUME_PATH}/hf/datasets",
                "TMPDIR": f"{VOLUME_PATH}/tmp",
                "HALO_DATA_ROOT": VOLUME_PATH,
            }
        )
    )


def full_scale_image() -> modal.Image:
    """Overlay the working-tree implementation, config, prompt helper, and fixed training data."""
    return (
        halo_image("hopper")
        .env({"PYTHONPATH": "/opt/halo-src:/workspace:/opt/halo-src/unblocksim"})
        .add_local_dir(str(REPO_ROOT / "halo"), remote_path="/opt/halo-src/halo")
        .add_local_file(str(OFFLINE_SCRIPT), remote_path="/opt/halo-src/scripts/training/grpo/offline.py")
        .add_local_file(
            str(TRAIN_CONFIG),
            remote_path="/opt/halo-src/examples/grpo/offline/ministral3/ministral3-8b-unblocksim-diloco-full.yaml",
        )
        .add_local_dir(str(REPO_ROOT / "unblocksim/unblocksim"), remote_path="/opt/halo-src/unblocksim/unblocksim")
        .add_local_file(str(TRAIN_DATA), remote_path="/opt/halo-src/unblocksim/data_full/train_offline_grpo.jsonl")
    )


def _smoke(run_name: str, max_steps: int) -> int:
    """Tiny Qwen3-4B LoRA SFT: prove GPU, image, data, and checkpoint."""
    import whitehalo as wh  # noqa: PLC0415 -- installed in the remote smoke image only.

    for sub in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path(VOLUME_PATH) / sub).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")

    cfg = wh.InlineConfig(
        model_name_or_path="Qwen/Qwen3-4B-Instruct-2507",
        output_dir=Path(f"{VOLUME_PATH}/checkpoints/{run_name}"),
        dataset=("HuggingFaceH4/ultrachat_200k@train_sft[:2000]",),
        extra=(
            wh.ConfigEntry(key="conversation_field", value="messages"),
            wh.ConfigEntry(key="assistant_message_template", value="<|im_start|>assistant\n"),
            wh.ConfigEntry(key="use_peft", value=True),
            wh.ConfigEntry(key="lora_r", value=64),
            wh.ConfigEntry(key="lora_alpha", value=128),
            wh.ConfigEntry(key="per_device_train_batch_size", value=4),
            wh.ConfigEntry(key="gradient_accumulation_steps", value=4),
            wh.ConfigEntry(key="learning_rate", value=1.0e-4),
            wh.ConfigEntry(key="max_steps", value=max_steps),
            wh.ConfigEntry(key="max_length", value=4096),
            wh.ConfigEntry(key="packing", value=True),
            wh.ConfigEntry(key="logging_steps", value=1),
            wh.ConfigEntry(key="save_strategy", value="steps"),
            wh.ConfigEntry(key="save_steps", value=max_steps),
            wh.ConfigEntry(key="save_only_model", value=True),
            wh.ConfigEntry(key="report_to", value="none"),
        ),
    )
    result = wh.sft(cfg)
    volume.commit()
    return result.returncode


@app.function(
    image=halo_image("hopper"),
    gpu="H100",
    volumes={VOLUME_PATH: volume},
    timeout=WORKER_FUNCTION_TIMEOUT_SECONDS,
)
def smoke_h100(max_steps: int = 30) -> int:
    return _smoke("smoke-qwen3-4b-lora-h100", max_steps)


@app.function(
    image=halo_image("blackwell"),
    gpu="B200",
    volumes={VOLUME_PATH: volume},
    timeout=WORKER_FUNCTION_TIMEOUT_SECONDS,
)
def smoke_b200(max_steps: int = 30) -> int:
    return _smoke("smoke-qwen3-4b-lora-b200", max_steps)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "item") and callable(value.item):
        return _jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _worker_runtime_seconds(max_total_cost_usd: float, worker_usd_per_hour: float) -> tuple[int, float]:
    """Derive a hard worker wall-clock cap from an operator-supplied all-in hourly rate.

    Ten percent of the total cap stays reserved for image startup, the CPU finalizer, and volume overhead. Modal's
    billing rates are not queried here, so the CLI hourly-rate input must be no lower than the current all-in rate.
    """
    if not math.isfinite(max_total_cost_usd) or not 0 < max_total_cost_usd <= MAX_TOTAL_COST_USD:
        raise ValueError(f"--max-total-cost-usd must be positive and no greater than ${MAX_TOTAL_COST_USD:.2f}.")
    if not math.isfinite(worker_usd_per_hour) or worker_usd_per_hour < MIN_WORKER_USD_PER_HOUR:
        raise ValueError(
            "--estimated-worker-usd-per-hour must be finite and at least "
            f"{MIN_WORKER_USD_PER_HOUR:.2f}; do not lower the guard below its conservative default."
        )
    reserved_usd = max_total_cost_usd * BUDGET_RESERVE_FRACTION
    worker_budget_usd = max_total_cost_usd - reserved_usd
    seconds = math.floor(worker_budget_usd * 3600 / (WORKER_COUNT * worker_usd_per_hour))
    seconds = min(WORKER_FUNCTION_TIMEOUT_SECONDS, seconds)
    if seconds < 60:
        raise ValueError("The cost ceiling leaves less than one minute per worker; refusing to launch.")
    return seconds, reserved_usd


def _write_worker_shard(source: Path, destination: Path, worker_id: int) -> int:
    """Write a deterministic family-balanced shard so every DiLoCo worker sees all 6 ID task families."""
    import random  # noqa: PLC0415

    raw_lines: list[bytes] = []
    with source.open("rb") as source_file:
        for index, line in enumerate(source_file):
            if not line.strip():
                continue
            row = json.loads(line)
            completions, rewards = row.get("completions"), row.get("rewards")
            if not isinstance(row.get("prompt"), str) or not isinstance(completions, list) or not isinstance(rewards, list):
                raise ValueError(f"Training row {index} must contain a string prompt, completions, and rewards.")
            if len(completions) != COMPLETIONS_PER_GROUP or len(rewards) != COMPLETIONS_PER_GROUP:
                raise ValueError(
                    f"Training row {index} has {len(completions)} completions and {len(rewards)} rewards; "
                    f"expected {COMPLETIONS_PER_GROUP} of each."
                )
            raw_lines.append(line if line.endswith(b"\n") else line + b"\n")
    rows = len(raw_lines)
    # Deterministic seeded shuffle breaks the 6-family round-robin parity (6 mod 4 = 2) so each worker gets IID shards.
    order = list(range(rows))
    random.Random(17).shuffle(order)
    selected_indices = order[worker_id::WORKER_COUNT]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as target_file:
        for idx in selected_indices:
            target_file.write(raw_lines[idx])
    selected = len(selected_indices)
    expected = FULL_DATASET_GROUPS // WORKER_COUNT
    if rows != FULL_DATASET_GROUPS or selected != expected:
        raise ValueError(
            f"Expected {FULL_DATASET_GROUPS} total groups and {expected} in worker {worker_id}'s shard; "
            f"found {rows} and {selected}."
        )
    return selected


def _load_training_config(shard_path: Path, output_dir: Path) -> dict[str, Any]:
    import yaml  # noqa: PLC0415 -- YAML is read inside the remote Halo image.

    from unblocksim.prompting import PROMPT_SUFFIX, SYSTEM_PROMPT  # noqa: PLC0415 -- bundled only in that image.

    config_path = Path(
        "/opt/halo-src/examples/grpo/offline/ministral3/ministral3-8b-unblocksim-diloco-full.yaml"
    )
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise TypeError(f"Training config {config_path} must contain a YAML mapping.")
    if config.get("system_prompt") != SYSTEM_PROMPT or config.get("prompt_suffix") != PROMPT_SUFFIX:
        raise ValueError("Training config system_prompt/prompt_suffix diverge from the UnblockSim evaluation messages.")
    if config.get("max_prompt_length") is not None:
        raise ValueError("Training config must not truncate prompts; preserve the evaluation token prefix.")
    config["dataset"] = str(shard_path)
    config["test_size"] = None
    config["eval_strategy"] = "no"
    config["save_strategy"] = "no"
    config["output_dir"] = str(output_dir)
    return config


def _install_worker_budget_alarm(seconds: int):
    def expire(_signum, _frame):
        raise TimeoutError(f"DiLoCo worker reached its {seconds}s cost-derived runtime ceiling.")

    previous = signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    return previous


@app.function(
    image=full_scale_image(),
    gpu="H100",
    cpu=8,
    memory=32768,
    volumes={VOLUME_PATH: volume, SYNC_VOLUME_PATH: sync_volume},
    timeout=WORKER_FUNCTION_TIMEOUT_SECONDS,
)
def diloco_worker(run_id: str, worker_id: int, worker_runtime_seconds: int) -> dict[str, Any]:
    """Run one H100 worker with its dataset shard and explicitly published DiLoCo volume state."""
    worker_started = time.monotonic()
    import importlib.util  # noqa: PLC0415

    for path_entry in ("/opt/halo-src/unblocksim", "/opt/halo-src"):
        sys.path[:] = [path_entry, *(entry for entry in sys.path if entry != path_entry)]
    spec = importlib.util.find_spec("halo")
    if spec is None or spec.origin is None or not Path(spec.origin).is_relative_to(Path("/opt/halo-src/halo")):
        raise RuntimeError(f"Expected overlay halo from /opt/halo-src/halo, resolved {spec!r}")

    import yaml  # noqa: PLC0415

    from halo.distributed.diloco import (  # noqa: PLC0415
        DiLoCoConfig,
        DiLoCoTrainerCallback,
        ModalVolumeRoundStore,
    )

    if not 0 <= worker_id < WORKER_COUNT:
        raise ValueError(f"worker_id must be in [0, {WORKER_COUNT}), got {worker_id}.")
    run_root = Path(RUNS_PATH) / run_id
    run_root.mkdir(parents=True, exist_ok=True)
    shard_path = Path("/tmp") / f"unblocksim-{run_id}-worker-{worker_id:02d}.jsonl"
    group_count = _write_worker_shard(
        Path("/opt/halo-src/unblocksim/data_full/train_offline_grpo.jsonl"), shard_path, worker_id
    )
    worker_output = Path("/tmp") / f"unblocksim-{run_id}-worker-{worker_id:02d}-trainer"
    worker_output.mkdir(parents=True, exist_ok=True)
    config_path = Path("/tmp") / f"unblocksim-{run_id}-worker-{worker_id:02d}.yaml"
    training_config = _load_training_config(shard_path, worker_output)
    config_path.write_text(yaml.safe_dump(training_config, sort_keys=False), encoding="utf-8")

    sync_config = DiLoCoConfig(
        enabled=True,
        run_id=run_id,
        sync_dir=str(run_root),
        worker_id=worker_id,
        num_workers=WORKER_COUNT,
        sync_every_steps=SYNC_EVERY_STEPS,
        outer_lr=0.7,
        outer_momentum=0.9,
        aggregation="ties_nesterov",
        ties_density=0.8,
        min_quorum=WORKER_COUNT - 1,
        quorum_grace_seconds=5.0,
        round_timeout_seconds=180.0,
        inner_opt_momentum_decay=0.5,
        is_modal_volume=True,
        intermediate_checkpoint_round=4,
    )
    callback = DiLoCoTrainerCallback(
        sync_config,
        store=ModalVolumeRoundStore(str(run_root), sync_volume),
    )

    script_path = Path("/opt/halo-src/scripts/training/grpo/offline.py")
    remaining_seconds = worker_runtime_seconds - (time.monotonic() - worker_started)
    worker_timeout = math.floor(remaining_seconds)
    if worker_timeout < 1:
        raise TimeoutError("Worker setup exhausted its cost-derived runtime ceiling before training began.")
    previous_alarm = _install_worker_budget_alarm(worker_timeout)
    old_argv = sys.argv
    os.chdir("/opt/halo-src")
    sys.argv = [str(script_path), str(config_path)]
    try:
        offline_spec = importlib.util.spec_from_file_location("halo_offline_grpo_script", script_path)
        if offline_spec is None or offline_spec.loader is None:
            raise ImportError(f"Unable to load offline GRPO script: {script_path}")
        offline_module = importlib.util.module_from_spec(offline_spec)
        offline_spec.loader.exec_module(offline_module)
        offline_module.with_distributed_teardown(offline_module.main)(extra_callbacks=[callback])
    finally:
        sys.argv = old_argv
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_alarm)

    worker_summary = {
        "run_id": run_id,
        "worker_id": worker_id,
        "status": "completed",
        "dataset_groups": group_count,
        "global_step": int(callback._last_sync_step),
        "rounds": _jsonable(callback.metrics_history),
    }
    if len(callback.metrics_history) != EXPECTED_ROUNDS:
        raise RuntimeError(
            f"Worker {worker_id} completed {len(callback.metrics_history)} DiLoCo rounds; expected {EXPECTED_ROUNDS}."
        )
    _write_json(run_root / f"worker_{worker_id:02d}_metrics.json", worker_summary)
    sync_volume.commit()
    return {"worker_id": worker_id, "status": "completed", "global_step": worker_summary["global_step"]}


@app.function(
    image=full_scale_image(),
    cpu=1,
    memory=2048,
    volumes={VOLUME_PATH: volume, SYNC_VOLUME_PATH: sync_volume},
    timeout=300,
)
def finalize_diloco(run_id: str) -> dict[str, Any]:
    """Combine each worker's round timings and merged-optimizer metrics into the run summary on the Volume."""
    import shutil  # noqa: PLC0415

    run_root = Path(RUNS_PATH) / run_id
    sync_volume.reload()
    worker_summaries = []
    for worker_id in range(WORKER_COUNT):
        path = run_root / f"worker_{worker_id:02d}_metrics.json"
        if not path.is_file():
            raise FileNotFoundError(f"Worker {worker_id} did not publish its metrics file: {path}")
        worker_summaries.append(json.loads(path.read_text(encoding="utf-8")))
    if any(len(summary["rounds"]) != EXPECTED_ROUNDS for summary in worker_summaries):
        raise ValueError("Workers published inconsistent DiLoCo round counts.")

    rounds = []
    for round_index in range(EXPECTED_ROUNDS):
        worker_metrics = {
            str(summary["worker_id"]): summary["rounds"][round_index] for summary in worker_summaries
        }
        first = worker_metrics["0"]
        rounds.append(
            {
                "round": round_index + 1,
                "quorum": first["quorum"],
                "delta_norm": first["delta_norm"],
                "pairwise_cosine": first["pairwise_cosine"],
                "comm_savings_pct": first["comm_savings_pct"],
                "sync_seconds_by_worker": {
                    worker_id: metrics["sync_seconds"] for worker_id, metrics in worker_metrics.items()
                },
                "worker_metrics": worker_metrics,
            }
        )
    summary = {
        "run_id": run_id,
        "status": "completed",
        "num_workers": WORKER_COUNT,
        "dataset_groups": FULL_DATASET_GROUPS,
        "groups_per_worker": GROUPS_PER_WORKER,
        "completions_per_group": COMPLETIONS_PER_GROUP,
        "groups_per_optimizer_step": GROUPS_PER_OPTIMIZER_STEP,
        "completions_per_optimizer_step": GROUPS_PER_OPTIMIZER_STEP * COMPLETIONS_PER_GROUP,
        "optimizer_steps_per_worker": OPTIMIZER_STEPS_PER_WORKER,
        "sync_every_steps": SYNC_EVERY_STEPS,
        "round_count": EXPECTED_ROUNDS,
        "rounds": rounds,
        "worker_summaries": worker_summaries,
        "intermediate_adapter": str(run_root / "round_0004" / "merged_adapter"),
        "final_adapter": str(run_root / "final_adapter"),
    }
    _write_json(run_root / "diloco_summary.json", summary)
    sync_volume.commit()
    # Mirror final adapter, round-10 checkpoint, and summary into halo-runs for unified eval/storage.
    dest_root = Path(VOLUME_PATH) / "runs" / "diloco" / run_id
    dest_root.mkdir(parents=True, exist_ok=True)
    for rel in ("final_adapter", "round_0004/merged_adapter"):
        src = run_root / rel
        if src.is_dir():
            dst = dest_root / rel
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
    _write_json(dest_root / "diloco_summary.json", summary)
    volume.commit()
    return summary


@app.local_entrypoint()
def main(
    mode: str = "smoke",
    gpu: str = "h100",
    max_steps: int = 30,
    run_id: str = "",
    max_total_cost_usd: float = 15.0,
    estimated_worker_usd_per_hour: float = DEFAULT_WORKER_USD_PER_HOUR,
) -> None:
    if mode == "smoke":
        fn = {"h100": smoke_h100, "b200": smoke_b200}.get(gpu.lower())
        if fn is None:
            raise ValueError("--gpu must be h100 or b200 for smoke mode.")
        result = fn.remote(max_steps=max_steps)
        print(f"halo smoke ({gpu}) exit code: {result}")  # noqa: T201 -- local-entrypoint output.
        if result != 0:
            raise SystemExit(result)
        return
    if mode != "diloco":
        raise ValueError("--mode must be smoke or diloco.")

    worker_runtime_seconds, reserved_usd = _worker_runtime_seconds(
        max_total_cost_usd, estimated_worker_usd_per_hour
    )
    run_id = run_id or datetime.now(UTC).strftime("unblocksim-%Y%m%dT%H%M%SZ")
    if any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for char in run_id):
        raise ValueError("--run-id may contain only letters, digits, '-' and '_'.")
    planned_worker_usd = WORKER_COUNT * worker_runtime_seconds * estimated_worker_usd_per_hour / 3600
    preflight = {
        "run_id": run_id,
        "workers": WORKER_COUNT,
        "max_total_cost_usd": max_total_cost_usd,
        "estimated_worker_usd_per_hour": estimated_worker_usd_per_hour,
        "worker_runtime_ceiling_seconds": worker_runtime_seconds,
        "worker_spend_ceiling_usd": round(planned_worker_usd, 2),
        "reserved_budget_usd": round(reserved_usd, 2),
        "optimizer_steps_per_worker": OPTIMIZER_STEPS_PER_WORKER,
        "expected_rounds": EXPECTED_ROUNDS,
    }
    print("DiLoCo budget preflight: " + json.dumps(preflight, sort_keys=True), flush=True)  # noqa: T201
    calls = []
    try:
        for worker_id in range(WORKER_COUNT):
            calls.append(diloco_worker.spawn(run_id, worker_id, worker_runtime_seconds))
        results = [call.get() for call in calls]
    except BaseException:
        for call in calls:
            with suppress(AttributeError, RuntimeError):
                call.cancel(terminate_containers=True)
        raise
    summary = finalize_diloco.remote(run_id)
    print(  # noqa: T201 -- local-entrypoint output.
        "DiLoCo completed: " + json.dumps({"workers": results, "summary": summary}, sort_keys=True),
        flush=True,
    )
