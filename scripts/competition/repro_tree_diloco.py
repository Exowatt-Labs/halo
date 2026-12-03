"""Run a one-step Tree-CGC-DAPO plus local Halo-DiLoCo smoke test on visible GPUs."""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import signal
import subprocess
import sys
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = REPO_ROOT / "unblocksim" / "data_full" / "train_poc_400.jsonl"
DEFAULT_RECIPE = REPO_ROOT / "examples" / "grpo" / "offline" / "ministral3" / "ministral3-8b-unblocksim-smoke.yaml"
DEFAULT_OUT_DIR = Path("/tmp/halo-unblocksim-repro")
MAX_DATASET_BYTES = 10_000_000
EXPECTED_COMPLETIONS = 8
MAX_WORKERS = 8
logger = logging.getLogger(__name__)


def _resolve_path(path: Path) -> Path:
    expanded = path.expanduser()
    if not expanded.is_absolute():
        expanded = REPO_ROOT / expanded
    return expanded.resolve()


def _inside_repo(path: Path) -> bool:
    try:
        path.resolve().relative_to(REPO_ROOT)
    except ValueError:
        return False
    return True


def resolve_dataset(value: str | Path, cache_dir: Path) -> Path:
    """Local path, ``hf://datasets/<owner>/<repo>/<file>`` or ``hf://buckets/<owner>/<bucket>/<file>`` -> local file."""
    text = str(value)
    if not text.startswith("hf://"):
        return _resolve_path(Path(text))
    kind, _, rest = text[len("hf://") :].partition("/")
    parts = rest.split("/", 2)
    if kind not in {"datasets", "buckets"} or len(parts) != 3 or not all(parts):
        raise ValueError(
            "HF dataset paths must be hf://datasets/<owner>/<repo>/<file> or hf://buckets/<owner>/<bucket>/<file>."
        )
    repo_id, filename = f"{parts[0]}/{parts[1]}", parts[2]
    if not filename.endswith(".jsonl"):
        raise ValueError(f"The training subset must be a .jsonl file, got {filename!r}.")
    cache_dir.mkdir(parents=True, exist_ok=True)
    import huggingface_hub  # noqa: PLC0415 -- only needed for hf:// inputs.

    if kind == "datasets":
        return Path(
            huggingface_hub.hf_hub_download(repo_id, filename, repo_type="dataset", cache_dir=str(cache_dir))
        ).resolve()
    target = cache_dir / "buckets" / repo_id / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    huggingface_hub.HfApi().download_bucket_files(repo_id, [(filename, str(target))], raise_on_missing_files=True)
    return target.resolve()


def _validate_dataset(path: Path) -> tuple[int, int]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Training subset is missing: {path}. Supply --dataset with a local 8-completion UnblockSim JSONL file."
        )
    size_bytes = path.stat().st_size
    if size_bytes >= MAX_DATASET_BYTES:
        raise ValueError(f"Training subset must be smaller than 10 MB for this smoke recipe; got {size_bytes} bytes.")
    row_count = 0
    group_size = None
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path}:{line_number}: {error.msg}.") from error
            if not isinstance(record, dict) or not isinstance(record.get("prompt"), str):
                raise ValueError(f"{path}:{line_number} must contain a JSON object with a string prompt.")
            completions = record.get("completions")
            rewards = record.get("rewards")
            if not isinstance(completions, list) or not isinstance(rewards, list) or len(completions) != len(rewards):
                raise ValueError(f"{path}:{line_number} must have equally sized completions and rewards lists.")
            if group_size is None:
                group_size = len(completions)
            if len(completions) != EXPECTED_COMPLETIONS or len(completions) != group_size:
                raise ValueError(
                    f"{path}:{line_number} must have a consistent group of {EXPECTED_COMPLETIONS} completions."
                )
            row_count += 1
    if row_count == 0 or group_size is None:
        raise ValueError(f"Training subset is empty: {path}")
    return size_bytes, row_count


def _read_recipe(path: Path, dataset_path: Path, output_dir: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Training recipe does not exist: {path}")
    try:
        recipe = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"Training recipe is not valid YAML: {error}") from error
    if not isinstance(recipe, dict):
        raise ValueError(f"Training recipe must be a YAML mapping: {path}")
    required = {
        "tree_packing": True,
        "loss_type": "dapo",
        "max_steps": 1,
        "use_peft": True,
    }
    mismatches = {key: (recipe.get(key), value) for key, value in required.items() if recipe.get(key) != value}
    if mismatches:
        raise ValueError(f"Training recipe is not the bounded smoke config; invalid settings: {mismatches}.")
    if recipe.get("predictor_gather_lm_head", True) is not True:
        raise ValueError("Training recipe must keep predictor_gather_lm_head enabled (True or parser default).")
    if recipe.get("report_to", "none") != "none":
        raise ValueError(
            f"Training recipe must keep report_to disabled ('none' or parser default), got {recipe.get('report_to')!r}."
        )
    for key in ("cgc_margin_weight", "cgc_sft_weight", "cgc_hard_negative_mode"):
        if key not in recipe:
            raise ValueError(f"Training recipe must enable Tree-CGC-DAPO field {key!r}.")
    recipe["dataset"] = [str(dataset_path)]
    recipe["output_dir"] = str(output_dir)
    recipe["eval_strategy"] = "no"
    recipe["save_strategy"] = "no"
    recipe["report_to"] = "none"
    return recipe


def _validate_runtime(num_workers: int) -> None:
    if sys.platform != "linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
        raise RuntimeError("Training must run on x86_64 Linux inside the Halo image.")
    import torch  # noqa: PLC0415 -- CUDA is only needed for the actual training run, not --dry-run.

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPUs are visible. Run inside the Halo image on one node with 1-8 GPUs.")
    available = torch.cuda.device_count()
    if available < num_workers:
        raise RuntimeError(f"Requested {num_workers} workers but only {available} CUDA GPUs are visible.")


def build_launch_plan(
    dataset: Path | str = DEFAULT_DATASET,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    num_workers: int = 2,
    recipe_path: Path = DEFAULT_RECIPE,
    timeout_seconds: int = 900,
) -> dict[str, Any]:
    """Validate inputs and produce an external-directory training and launcher configuration."""
    if not 1 <= num_workers <= MAX_WORKERS:
        raise ValueError(f"num-workers must be between 1 and {MAX_WORKERS}.")
    if not 60 <= timeout_seconds <= 1800:
        raise ValueError("timeout-seconds must be between 60 and 1800.")
    out_path = _resolve_path(out_dir)
    if _inside_repo(out_path):
        raise ValueError(f"Output directory must be outside the repository: {out_path}")
    dataset_path = (
        resolve_dataset(dataset, out_path / "cache" / "datasets")
        if str(dataset).startswith("hf://")
        else _resolve_path(Path(dataset))
    )
    recipe_file = _resolve_path(recipe_path)
    if _inside_repo(out_path):
        raise ValueError(f"Output directory must be outside the repository: {out_path}")
    size_bytes, rows = _validate_dataset(dataset_path)
    run_id = f"unblocksim-smoke-{uuid.uuid4().hex[:12]}"
    run_dir = out_path / "runs" / run_id
    cache_dir = out_path / "cache"
    training_config = _read_recipe(recipe_file, dataset_path, run_dir / "workers" / "default")
    training_config_path = run_dir / "training.yaml"
    launcher_config = {
        "run_id": run_id,
        "cwd": str(REPO_ROOT),
        "training_script": "scripts/training/grpo/offline.py",
        "training_config": str(training_config_path),
        "training_args": [
            f"--output_dir={run_dir}/workers/worker_{{worker_id}}",
            "--max_steps=1",
            "--seed={worker_id}",
            "--data_seed={worker_id}",
            "--eval_strategy=no",
            "--save_strategy=no",
            "--report_to=none",
        ],
        "diloco": {
            "sync_dir": str(run_dir / "diloco_sync"),
            "sync_every_steps": 1,
            "outer_lr": 0.7,
            "outer_momentum": 0.9,
            "aggregation": "nesterov_mean",
            "quorum_grace_seconds": 15.0,
            "round_timeout_seconds": 300.0,
        },
        "env": {
            "HF_HOME": str(cache_dir / "hf"),
            "HF_DATASETS_CACHE": str(cache_dir / "hf" / "datasets"),
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "WANDB_DISABLED": "true",
            "TOKENIZERS_PARALLELISM": "false",
            "TMPDIR": str(run_dir / "tmp"),
        },
    }
    command = [
        sys.executable,
        "-m",
        "halo.distributed.diloco_local",
        "--num-workers",
        str(num_workers),
        "--config",
        str(run_dir / "local-diloco.json"),
    ]
    return {
        "dataset": str(dataset_path),
        "dataset_bytes": size_bytes,
        "dataset_groups": rows,
        "out_dir": str(out_path),
        "run_dir": str(run_dir),
        "run_id": run_id,
        "training_config": training_config,
        "training_config_path": str(training_config_path),
        "launcher_config": launcher_config,
        "launcher_config_path": str(run_dir / "local-diloco.json"),
        "num_workers": num_workers,
        "timeout_seconds": timeout_seconds,
        "command": command,
    }


def _write_plan(plan: dict[str, Any]) -> None:
    run_dir = Path(plan["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "workers").mkdir(parents=True, exist_ok=True)
    (run_dir / "tmp").mkdir(parents=True, exist_ok=True)
    Path(plan["training_config_path"]).write_text(
        yaml.safe_dump(plan["training_config"], sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    Path(plan["launcher_config_path"]).write_text(
        json.dumps(plan["launcher_config"], indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _terminate_process_group(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET),
        help="Small UnblockSim group JSONL: local path, hf://datasets/<owner>/<repo>/<file> or hf://buckets/<owner>/<bucket>/<file>.",
    )
    parser.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE, help="Bounded one-step Halo training YAML.")
    parser.add_argument(
        "--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Write run state and caches outside the repo."
    )
    parser.add_argument(
        "--num-workers", type=int, default=2, help="One independent local DiLoCo worker per visible GPU (1-8)."
    )
    parser.add_argument(
        "--timeout-seconds", type=int, default=900, help="Stop the whole worker process group after this limit."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate YAML and dataset and print the launch plan without GPUs."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 1 <= args.num_workers <= MAX_WORKERS:
        parser.error(f"--num-workers must be between 1 and {MAX_WORKERS}.")
    if not 60 <= args.timeout_seconds <= 1800:
        parser.error("--timeout-seconds must be between 60 and 1800.")
    if not str(args.dataset).startswith("hf://") and not str(args.dataset).endswith(".jsonl"):
        parser.error("--dataset must be a .jsonl file.")
    try:
        plan = build_launch_plan(
            args.dataset,
            args.out_dir,
            num_workers=args.num_workers,
            recipe_path=args.recipe,
            timeout_seconds=args.timeout_seconds,
        )
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "plan": {
                            key: value
                            for key, value in plan.items()
                            if key not in {"training_config", "launcher_config"}
                        },
                        "tree_cgc_dapo_config": plan["training_config"],
                        "local_diloco_config": plan["launcher_config"],
                    },
                    indent=2,
                )
            )
            return 0

        _validate_runtime(args.num_workers)
        _write_plan(plan)
        logger.info("Running %d-worker one-step DiLoCo smoke; state is under %s", args.num_workers, plan["run_dir"])
        process = subprocess.Popen(plan["command"], cwd=REPO_ROOT, start_new_session=True)
        try:
            return_code = process.wait(timeout=args.timeout_seconds)
        except subprocess.TimeoutExpired as error:
            _terminate_process_group(process)
            raise TimeoutError(
                f"Local DiLoCo smoke exceeded {args.timeout_seconds} seconds; workers were stopped."
            ) from error
        except KeyboardInterrupt:
            _terminate_process_group(process)
            raise
        if return_code != 0:
            return return_code
        adapter_path = Path(plan["launcher_config"]["diloco"]["sync_dir"]) / "final_adapter"
        adapter_files = {path.name for path in adapter_path.iterdir()} if adapter_path.is_dir() else set()
        has_weights = any(name in adapter_files for name in ("adapter_model.safetensors", "adapter_model.bin"))
        if "adapter_config.json" not in adapter_files or not has_weights:
            raise RuntimeError(
                f"DiLoCo workers exited successfully but did not save a complete final adapter at {adapter_path}."
            )
        print(json.dumps({"status": "ok", "run_dir": plan["run_dir"], "final_adapter": str(adapter_path)}, indent=2))
        return 0
    except KeyboardInterrupt:
        logger.error("Interrupted; stopping local DiLoCo workers.")
        return 130
    except (FileNotFoundError, OSError, RuntimeError, TimeoutError, TypeError, ValueError, yaml.YAMLError) as error:
        logger.error("UnblockSim local DiLoCo smoke: %s", error)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
