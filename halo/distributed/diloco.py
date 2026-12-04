"""Low-communication outer optimization for independent LoRA workers."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal, get_args

import torch
from transformers import TrainerCallback

try:
    from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
except ImportError:
    get_peft_model_state_dict = None
    set_peft_model_state_dict = None

logger = logging.getLogger(__name__)

DiLoCoAggregation = Literal["nesterov_mean", "eval_weighted", "ties_nesterov", "lora_stack_svd"]
_DEFAULT_SCORE_LOGIT_CLIP = 20.0
_INITIAL_POLL_SECONDS = 0.5
_MAX_POLL_SECONDS = 3.0
_HASH_CHUNK_BYTES = 1024 * 1024
# A LoRA down-projection key; its up-projection swaps the component for ``lora_B``.
_LORA_A_COMPONENT = re.compile(r"(^|\.)lora_A(\.|$)")
_PRODUCT_ERROR_EPS = 1e-12


@dataclass(frozen=True, slots=True, kw_only=True)
class DiLoCoConfig:
    enabled: bool = False
    run_id: str
    sync_dir: str
    worker_id: int
    num_workers: int
    sync_every_steps: int = 20
    outer_lr: float = 0.7
    outer_momentum: float = 0.9
    aggregation: DiLoCoAggregation = "nesterov_mean"
    ties_density: float = 0.7
    min_quorum: int | None = None
    quorum_grace_seconds: float = 15.0
    round_timeout_seconds: float = 300.0
    inner_opt_momentum_decay: float = 0.5
    is_modal_volume: bool = False
    eval_score_temperature: float = 1.0
    intermediate_checkpoint_round: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool) or not isinstance(self.is_modal_volume, bool):
            raise TypeError("enabled and is_modal_volume must be booleans.")
        integer_fields = {
            "worker_id": self.worker_id,
            "num_workers": self.num_workers,
            "sync_every_steps": self.sync_every_steps,
        }
        for name, value in integer_fields.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer, got {value!r}.")
        if self.min_quorum is not None and (isinstance(self.min_quorum, bool) or not isinstance(self.min_quorum, int)):
            raise TypeError(f"min_quorum must be an integer or None, got {self.min_quorum!r}.")
        if self.intermediate_checkpoint_round is not None and (
            isinstance(self.intermediate_checkpoint_round, bool)
            or not isinstance(self.intermediate_checkpoint_round, int)
        ):
            raise TypeError("intermediate_checkpoint_round must be an integer or None.")
        if self.intermediate_checkpoint_round is not None and self.intermediate_checkpoint_round < 1:
            raise ValueError("intermediate_checkpoint_round must be positive when set.")
        if (
            not isinstance(self.run_id, str)
            or not self.run_id
            or any(
                char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for char in self.run_id
            )
        ):
            raise ValueError("run_id must be non-empty and contain only letters, digits, '-' or '_'.")
        if not isinstance(self.sync_dir, str) or not self.sync_dir:
            raise ValueError("sync_dir must name a shared filesystem directory.")
        if self.num_workers < 1:
            raise ValueError(f"num_workers must be positive, got {self.num_workers}.")
        if not 0 <= self.worker_id < self.num_workers:
            raise ValueError(f"worker_id must be in [0, {self.num_workers}), got {self.worker_id}.")
        if self.sync_every_steps < 1:
            raise ValueError(f"sync_every_steps must be positive, got {self.sync_every_steps}.")
        if not math.isfinite(self.outer_lr) or self.outer_lr < 0:
            raise ValueError(f"outer_lr must be finite and non-negative, got {self.outer_lr}.")
        if not math.isfinite(self.outer_momentum) or not 0 <= self.outer_momentum < 1:
            raise ValueError(f"outer_momentum must be finite and in [0, 1), got {self.outer_momentum}.")
        if self.aggregation not in get_args(DiLoCoAggregation):
            raise ValueError(f"Unsupported aggregation {self.aggregation!r}; expected {get_args(DiLoCoAggregation)}.")
        if not math.isfinite(self.ties_density) or not 0 < self.ties_density <= 1:
            raise ValueError(f"ties_density must be in (0, 1], got {self.ties_density}.")
        if self.min_quorum is not None and not 1 <= self.min_quorum <= self.num_workers:
            raise ValueError(f"min_quorum must be in [1, {self.num_workers}], got {self.min_quorum}.")
        if not math.isfinite(self.quorum_grace_seconds) or self.quorum_grace_seconds < 0:
            raise ValueError(f"quorum_grace_seconds must be finite and non-negative, got {self.quorum_grace_seconds}.")
        if not math.isfinite(self.round_timeout_seconds) or self.round_timeout_seconds <= 0:
            raise ValueError(f"round_timeout_seconds must be finite and positive, got {self.round_timeout_seconds}.")
        if not math.isfinite(self.inner_opt_momentum_decay) or not 0 <= self.inner_opt_momentum_decay <= 1:
            raise ValueError(
                "inner_opt_momentum_decay must be in [0, 1] (0 resets inner Adam momentum, 1 keeps it), "
                f"got {self.inner_opt_momentum_decay}."
            )
        if not math.isfinite(self.eval_score_temperature) or self.eval_score_temperature <= 0:
            raise ValueError(f"eval_score_temperature must be finite and positive, got {self.eval_score_temperature}.")

    @property
    def quorum(self) -> int:
        """The configured quorum, or the one-worker-loss default for groups of three or more."""
        if self.min_quorum is not None:
            return self.min_quorum
        return max(1, self.num_workers - 1) if self.num_workers >= 3 else self.num_workers

    @classmethod
    def from_json(cls, config_json: str, **overrides: Any) -> DiLoCoConfig:
        """Build a config from JSON, replacing only explicitly supplied worker-specific fields."""
        data = json.loads(config_json)
        if not isinstance(data, dict):
            raise TypeError("DiLoCo config JSON must encode an object.")
        data.update(overrides)
        return cls(**data)

    def to_json(self) -> str:
        """Serialize this worker's complete config for a spawned process."""
        return json.dumps(asdict(self), sort_keys=True)


class RoundStore:
    """Atomic persistence for round records; subclasses provide shared-store commit and reload hooks."""

    def __init__(self, sync_dir: str | Path) -> None:
        self.root = Path(sync_dir).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, relative_path: str) -> Path:
        relative = PurePosixPath(relative_path)
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError(f"Round-store path must stay under sync_dir, got {relative_path!r}.")
        return self.root.joinpath(*relative.parts)

    def commit(self) -> None:
        """Publish completed writes; local filesystems need no extra action."""

    def reload(self) -> None:
        """Refresh shared files before a poll; local filesystems need no extra action."""

    def write_torch_record(
        self,
        state_path: str,
        metadata_path: str,
        payload: Any,
        metadata: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Atomically write a torch payload and its checksum-bearing metadata, then publish both."""
        state_file = self._path(state_path)
        metadata_file = self._path(metadata_path)
        state_file.parent.mkdir(parents=True, exist_ok=True)
        metadata_file.parent.mkdir(parents=True, exist_ok=True)
        state_temp: Path | None = None
        metadata_temp: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=state_file.parent, prefix=f".{state_file.name}.", delete=False
            ) as handle:
                state_temp = Path(handle.name)
                torch.save(payload, handle)
                handle.flush()
                os.fsync(handle.fileno())
            checksum = _sha256_file(state_temp)
            os.replace(state_temp, state_file)
            state_temp = None
            record = dict(metadata)
            record["sha256"] = checksum
            metadata_temp = _write_json_temp(metadata_file, record)
            os.replace(metadata_temp, metadata_file)
            metadata_temp = None
            self.commit()
            return record
        finally:
            for temporary in (state_temp, metadata_temp):
                if temporary is not None:
                    temporary.unlink(missing_ok=True)

    def read_torch_record(
        self,
        state_path: str,
        metadata_path: str,
        *,
        reload: bool = True,
        allow_transient_incomplete: bool = False,
    ) -> tuple[Any, dict[str, Any]] | None:
        """Read and verify a committed torch payload; incomplete state-only writes are not records.

        When ``allow_transient_incomplete=True`` (used during polling on distributed stores like Modal Volume v2,
        where concurrent multi-container commits can briefly expose an in-flight or empty file between reloads),
        empty/corrupt reads or transient missing payloads return ``None`` so the polling barrier cleanly retries
        on the next ``reload()`` instead of aborting the round.
        """
        if reload:
            self.reload()
        state_file = self._path(state_path)
        metadata_file = self._path(metadata_path)
        if not state_file.exists() and not metadata_file.exists():
            return None
        if state_file.exists() and not metadata_file.exists():
            return None
        if not state_file.exists():
            if allow_transient_incomplete:
                return None
            raise ValueError(f"Round metadata {metadata_path!r} exists without its payload {state_path!r}.")
        try:
            raw_meta = metadata_file.read_text(encoding="utf-8")
            if not raw_meta.strip():
                if allow_transient_incomplete:
                    return None
                raise json.JSONDecodeError("Empty metadata file", raw_meta, 0)
            metadata = json.loads(raw_meta)
        except (OSError, json.JSONDecodeError):
            if allow_transient_incomplete:
                return None
            raise
        expected_checksum = metadata.get("sha256")
        try:
            actual_checksum = _sha256_file(state_file)
        except OSError:
            if allow_transient_incomplete:
                return None
            raise
        if not isinstance(expected_checksum, str) or actual_checksum != expected_checksum:
            if allow_transient_incomplete:
                return None
            raise ValueError(
                f"Checksum mismatch for {state_path!r}: metadata has {expected_checksum!r}, "
                f"payload has {actual_checksum}."
            )
        try:
            payload = torch.load(state_file, map_location="cpu", weights_only=True)
        except (OSError, EOFError, RuntimeError, ValueError):
            if allow_transient_incomplete:
                return None
            raise
        return payload, metadata


class LocalRoundStore(RoundStore):
    """Round records on a local shared directory."""


class ModalVolumeRoundStore(LocalRoundStore):
    """Round records on a mounted Modal Volume, with explicit snapshot publication and refresh."""

    def __init__(self, sync_dir: str | Path, volume: Any) -> None:
        super().__init__(sync_dir)
        self.volume = volume

    def commit(self) -> None:
        self.volume.commit()

    def reload(self) -> None:
        self.volume.reload()


def extract_lora_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Return adapter tensors as independent CPU float32 values for exact outer averaging."""
    if get_peft_model_state_dict is not None:
        peft_state = get_peft_model_state_dict(model)
        state = {name: value for name, value in peft_state.items() if isinstance(value, torch.Tensor)}
    else:
        state = {name: parameter for name, parameter in model.named_parameters() if "lora_" in name}
    if not state:
        raise ValueError(f"No PEFT LoRA parameters were found on {type(model).__name__}.")
    return _cpu_float32_state(state)


def load_lora_state_dict(model: torch.nn.Module, state_dict: Mapping[str, torch.Tensor]) -> None:
    """Load a complete adapter state after validating keys and shapes against the live PEFT model."""
    expected = extract_lora_state_dict(model)
    actual = _cpu_float32_state(state_dict)
    missing = sorted(expected.keys() - actual.keys())
    unexpected = sorted(actual.keys() - expected.keys())
    reshaped = [
        f"{name}: expected {tuple(expected[name].shape)}, got {tuple(actual[name].shape)}"
        for name in sorted(expected.keys() & actual.keys())
        if expected[name].shape != actual[name].shape
    ]
    if missing or unexpected or reshaped:
        raise ValueError(
            f"LoRA state does not match the live model: missing={missing}, unexpected={unexpected}, "
            f"reshaped={reshaped}."
        )
    if set_peft_model_state_dict is not None:
        set_peft_model_state_dict(model, actual)
        return
    live = {name: parameter for name, parameter in model.named_parameters() if "lora_" in name}
    with torch.no_grad():
        for name, parameter in live.items():
            parameter.copy_(actual[name].to(device=parameter.device, dtype=parameter.dtype))


def calculate_communication_savings(
    adapter_bytes: int,
    num_workers: int,
    sync_every_steps: int,
) -> dict[str, int | float]:
    """Estimate per-worker collective bytes saved against dense DDP over one outer round."""
    if adapter_bytes < 0 or num_workers < 1 or sync_every_steps < 1:
        raise ValueError("adapter_bytes must be non-negative; num_workers and sync_every_steps must be positive.")
    if num_workers == 1:
        ddp_bytes = diloco_bytes = 0
    else:
        ddp_bytes = int(2 * (num_workers - 1) / num_workers * adapter_bytes * sync_every_steps)
        diloco_bytes = 2 * adapter_bytes
    saved = ddp_bytes - diloco_bytes
    fraction = saved / ddp_bytes if ddp_bytes else 0.0
    return {
        "ddp_bytes_per_worker_round": ddp_bytes,
        "diloco_bytes_per_worker_round": diloco_bytes,
        "communication_bytes_saved_per_worker_round": saved,
        "communication_savings_fraction": fraction,
    }


def aggregate_deltas(
    round_start_state: Mapping[str, torch.Tensor],
    worker_states: Mapping[int, Mapping[str, torch.Tensor]],
    worker_scores: Mapping[int, float | None] | None,
    outer_velocity: Mapping[str, torch.Tensor] | None,
    config: DiLoCoConfig,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    """Merge local adapter states and apply the configured Nesterov outer update."""
    if not worker_states:
        raise ValueError("At least one worker state is required for aggregation.")
    if len(worker_states) < config.quorum:
        raise ValueError(f"Aggregation received {len(worker_states)} worker(s), below quorum {config.quorum}.")
    theta = _cpu_float32_state(round_start_state)
    worker_ids = sorted(worker_states)
    if any(worker_id < 0 or worker_id >= config.num_workers for worker_id in worker_ids):
        raise ValueError(f"Worker ids {worker_ids} are outside [0, {config.num_workers}).")
    workers = {worker_id: _cpu_float32_state(worker_states[worker_id]) for worker_id in worker_ids}
    _validate_matching_states(theta, workers)
    deltas = {worker_id: {name: workers[worker_id][name] - theta[name] for name in theta} for worker_id in worker_ids}
    weights: dict[int, float] | None = None
    if config.aggregation in ("nesterov_mean", "lora_stack_svd"):
        aggregate = _mean_deltas(deltas, worker_ids, theta)
    elif config.aggregation == "eval_weighted":
        weights = _score_weights(worker_ids, worker_scores, config.eval_score_temperature)
        aggregate = _weighted_deltas(deltas, weights, theta)
    else:
        aggregate = _ties_deltas(deltas, worker_ids, theta, config.ties_density)

    if outer_velocity is None:
        velocity = {name: torch.zeros_like(value) for name, value in theta.items()}
    else:
        velocity = _cpu_float32_state(outer_velocity)
        _validate_matching_states(theta, {0: velocity})
    delta = {name: -aggregate[name] for name in theta}
    next_velocity = {name: config.outer_momentum * velocity[name] + delta[name] for name in theta}
    new_theta = {
        name: theta[name] - config.outer_lr * (config.outer_momentum * next_velocity[name] + delta[name])
        for name in theta
    }
    pairs = lora_factor_pairs(theta)
    product_weights = (
        weights if weights is not None else {worker_id: 1.0 / len(worker_ids) for worker_id in worker_ids}
    )
    if config.aggregation == "lora_stack_svd":
        product_errors = _lora_stack_svd_update(
            theta, workers, product_weights, velocity, pairs, config, aggregate, next_velocity, new_theta
        )
    else:
        merged = {name: theta[name] + aggregate[name] for name in theta}
        product_errors = [
            _factor_merge_error(workers, product_weights, merged, a_name, b_name) for a_name, b_name in pairs.items()
        ]
    adapter_bytes = sum(value.numel() * value.element_size() for value in theta.values())
    similarity = _pairwise_cosines(deltas, worker_ids, theta)
    metrics: dict[str, Any] = {
        "aggregation": config.aggregation,
        "participating_worker_ids": worker_ids,
        "participating_quorum": len(worker_ids),
        "required_quorum": config.quorum,
        "l2_delta_norm": _state_norm(aggregate),
        "outer_update_l2_norm": _state_norm({name: new_theta[name] - theta[name] for name in theta}),
        "pairwise_cosine_mean": sum(similarity) / len(similarity) if similarity else 0.0,
        "pairwise_cosine_min": min(similarity) if similarity else 0.0,
        **_product_error_metrics(product_errors),
        **calculate_communication_savings(adapter_bytes, config.num_workers, config.sync_every_steps),
    }
    if weights is not None:
        metrics["worker_weights"] = {str(worker_id): weights[worker_id] for worker_id in worker_ids}
    return new_theta, next_velocity, metrics


def synchronize_worker_round(
    round_start_state: Mapping[str, torch.Tensor],
    worker_state: Mapping[str, torch.Tensor],
    outer_velocity: Mapping[str, torch.Tensor] | None,
    config: DiLoCoConfig,
    store: RoundStore,
    round_number: int,
    *,
    worker_score: float | None = None,
    local_step: int | None = None,
    final_round: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    """COLLECTIVE: publish this worker's delta, wait for a quorum merge, and return identical outer state."""
    if not config.enabled:
        raise ValueError("synchronize_worker_round requires enabled=True.")
    if not config.is_modal_volume and not isinstance(store, LocalRoundStore):
        raise TypeError("Local workers require LocalRoundStore or a compatible LocalRoundStore subclass.")
    store.reload()
    existing = _read_merged(store, config, round_number, reload=False)
    if existing is not None:
        return existing

    records = _read_workers(store, config, round_number, reload=False)
    now = time.time()
    if (
        not records
        or now <= min(_submitted_at(record[1]) for record in records.values()) + config.round_timeout_seconds
    ):
        relative = f"round_{round_number:04d}"
        worker_path = f"{relative}/worker_{config.worker_id:02d}.pt"
        metadata_path = f"{relative}/worker_{config.worker_id:02d}.json"
        store.write_torch_record(
            worker_path,
            metadata_path,
            _cpu_float32_state(worker_state),
            {
                "run_id": config.run_id,
                "round": round_number,
                "worker_id": config.worker_id,
                "submitted_at": now,
                "worker_score": worker_score,
                "local_step": local_step,
                "final_round": final_round,
            },
        )
    return _wait_for_merge(round_start_state, outer_velocity, config, store, round_number)


def _wait_for_merge(
    round_start_state: Mapping[str, torch.Tensor],
    outer_velocity: Mapping[str, torch.Tensor] | None,
    config: DiLoCoConfig,
    store: RoundStore,
    round_number: int,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    first_poll = time.monotonic()
    delay = _INITIAL_POLL_SECONDS
    while True:
        store.reload()
        merged = _read_merged(store, config, round_number, reload=False)
        if merged is not None:
            return merged
        records = _read_workers(store, config, round_number, reload=False)
        if not records:
            if time.monotonic() - first_poll >= config.round_timeout_seconds:
                raise TimeoutError(f"DiLoCo round {round_number} saw no worker records within the timeout.")
            time.sleep(delay)
            delay = min(_MAX_POLL_SECONDS, delay * 1.5)
            continue

        first_submission = min(_submitted_at(record[1]) for record in records.values())
        deadline = first_submission + config.round_timeout_seconds
        eligible = {worker_id: record for worker_id, record in records.items() if _submitted_at(record[1]) <= deadline}
        now = time.time()
        if len(eligible) < config.quorum:
            if now >= deadline:
                raise TimeoutError(
                    f"DiLoCo round {round_number} timed out with {len(eligible)} worker(s); "
                    f"quorum requires {config.quorum}."
                )
        else:
            quorum_time = sorted(_submitted_at(record[1]) for record in eligible.values())[config.quorum - 1]
            ready_at = min(quorum_time + config.quorum_grace_seconds, deadline)
            leader = 0 if 0 in eligible else (min(eligible) if now >= deadline else None)
            if now >= ready_at and leader == config.worker_id:
                store.reload()
                merged = _read_merged(store, config, round_number, reload=False)
                if merged is not None:
                    return merged
                records = _read_workers(store, config, round_number, reload=False)
                current = {
                    worker_id: record for worker_id, record in records.items() if _submitted_at(record[1]) <= deadline
                }
                if len(current) >= config.quorum:
                    current_quorum_time = sorted(_submitted_at(record[1]) for record in current.values())[
                        config.quorum - 1
                    ]
                    current_ready_at = min(
                        current_quorum_time + config.quorum_grace_seconds,
                        deadline,
                    )
                    current_leader = 0 if 0 in current else (min(current) if now >= deadline else None)
                    if now >= current_ready_at and current_leader == config.worker_id:
                        states = {worker_id: record[0] for worker_id, record in current.items()}
                        scores = {worker_id: record[1].get("worker_score") for worker_id, record in current.items()}
                        aggregated_theta, aggregated_velocity, metrics = aggregate_deltas(
                            round_start_state,
                            states,
                            scores,
                            outer_velocity,
                            config,
                        )
                        round_start = _cpu_float32_state(round_start_state)
                        final_noop = all(record[1].get("final_round") is True for record in current.values()) and all(
                            torch.equal(states[worker_id][name], round_start[name])
                            for worker_id in states
                            for name in round_start
                        )
                        if final_noop:
                            theta_next = round_start
                            velocity_next = (
                                _cpu_float32_state(outer_velocity)
                                if outer_velocity is not None
                                else {name: torch.zeros_like(value) for name, value in round_start.items()}
                            )
                            metrics["outer_update_l2_norm"] = 0.0
                        else:
                            theta_next = aggregated_theta
                            velocity_next = aggregated_velocity
                        metrics["final_noop"] = final_noop
                        metrics["round"] = round_number
                        metrics["round_timeout_seconds"] = config.round_timeout_seconds
                        payload = {"theta": theta_next, "velocity": velocity_next}
                        relative = f"round_{round_number:04d}"
                        store.write_torch_record(
                            f"{relative}/merged.pt",
                            f"{relative}/merged_meta.json",
                            payload,
                            {
                                "run_id": config.run_id,
                                "round": round_number,
                                "participant_ids": sorted(current),
                                "merged_at": time.time(),
                                "metrics": metrics,
                            },
                        )
                        logger.info("DiLoCo round merged: %s", metrics)
                        continue
        sleep_for = min(delay, max(0.0, deadline - now)) if now < deadline else delay
        time.sleep(sleep_for)
        delay = min(_MAX_POLL_SECONDS, delay * 1.5)


def _read_merged(
    store: RoundStore,
    config: DiLoCoConfig,
    round_number: int,
    *,
    reload: bool,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]] | None:
    relative = f"round_{round_number:04d}"
    record = store.read_torch_record(
        f"{relative}/merged.pt",
        f"{relative}/merged_meta.json",
        reload=reload,
        allow_transient_incomplete=config.is_modal_volume,
    )
    if record is None:
        return None
    payload, metadata = record
    _validate_record_identity(metadata, config, round_number)
    if not isinstance(payload, dict) or set(payload) != {"theta", "velocity"}:
        raise ValueError(f"Merged DiLoCo round {round_number} has an invalid payload.")
    theta = _cpu_float32_state(payload["theta"])
    velocity = _cpu_float32_state(payload["velocity"])
    return theta, velocity, dict(metadata["metrics"])


def _read_workers(
    store: RoundStore,
    config: DiLoCoConfig,
    round_number: int,
    *,
    reload: bool,
) -> dict[int, tuple[dict[str, torch.Tensor], dict[str, Any]]]:
    relative = f"round_{round_number:04d}"
    records: dict[int, tuple[dict[str, torch.Tensor], dict[str, Any]]] = {}
    for worker_id in range(config.num_workers):
        record = store.read_torch_record(
            f"{relative}/worker_{worker_id:02d}.pt",
            f"{relative}/worker_{worker_id:02d}.json",
            reload=reload,
            allow_transient_incomplete=config.is_modal_volume,
        )
        if record is None:
            continue
        payload, metadata = record
        _validate_record_identity(metadata, config, round_number)
        if metadata.get("worker_id") != worker_id:
            raise ValueError(f"Worker record {worker_id} contains metadata for worker {metadata.get('worker_id')!r}.")
        records[worker_id] = (_cpu_float32_state(payload), metadata)
    return records


def _validate_record_identity(metadata: Mapping[str, Any], config: DiLoCoConfig, round_number: int) -> None:
    if metadata.get("run_id") != config.run_id or metadata.get("round") != round_number:
        raise ValueError(
            f"Round record identity mismatch: expected run={config.run_id!r}, round={round_number}; "
            f"got run={metadata.get('run_id')!r}, round={metadata.get('round')!r}."
        )


def _submitted_at(metadata: Mapping[str, Any]) -> float:
    value = metadata.get("submitted_at")
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Worker record has invalid submitted_at={value!r}.")
    return float(value)


def _initial_state(
    model: torch.nn.Module,
    config: DiLoCoConfig,
    store: RoundStore,
) -> dict[str, torch.Tensor]:
    state_path = "round_0000/init.pt"
    metadata_path = "round_0000/init_meta.json"
    if config.worker_id == 0:
        store.reload()
        record = store.read_torch_record(state_path, metadata_path, reload=False)
        if record is None:
            initial = extract_lora_state_dict(model)
            metadata = store.write_torch_record(
                state_path,
                metadata_path,
                initial,
                {
                    "run_id": config.run_id,
                    "round": 0,
                    "worker_id": 0,
                    "created_at": time.time(),
                },
            )
            record = (initial, metadata)
    else:
        record = None
    started = time.monotonic()
    delay = _INITIAL_POLL_SECONDS
    while record is None:
        if time.monotonic() - started >= config.round_timeout_seconds:
            raise TimeoutError(f"Worker {config.worker_id} timed out waiting for round 0 initialization.")
        store.reload()
        record = store.read_torch_record(
            state_path,
            metadata_path,
            reload=False,
            allow_transient_incomplete=config.is_modal_volume,
        )
        if record is None:
            time.sleep(delay)
            delay = min(_MAX_POLL_SECONDS, delay * 1.5)
    state, metadata = record
    _validate_record_identity(metadata, config, 0)
    state = _cpu_float32_state(state)
    load_lora_state_dict(model, state)
    return state


def _save_adapter(model: torch.nn.Module, output_dir: Path, store: RoundStore) -> None:
    save_pretrained = getattr(model, "save_pretrained", None)
    if not callable(save_pretrained):
        raise TypeError(f"{type(model).__name__} cannot save a PEFT adapter with save_pretrained().")
    output_dir.mkdir(parents=True, exist_ok=True)
    save_pretrained(output_dir)
    store.commit()


def _save_intermediate_adapter(
    model: torch.nn.Module, config: DiLoCoConfig, store: RoundStore, round_number: int
) -> None:
    if config.worker_id != 0:
        return
    output_dir = Path(config.sync_dir) / f"round_{round_number:04d}" / "merged_adapter"
    _save_adapter(model, output_dir, store)


def _save_final_adapter(model: torch.nn.Module, config: DiLoCoConfig, store: RoundStore) -> None:
    if config.worker_id != 0:
        return
    _save_adapter(model, Path(config.sync_dir) / "final_adapter", store)


def _decay_inner_momentum(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    decay: float,
) -> None:
    if decay == 1.0:
        return
    if optimizer is None:
        raise ValueError("DiLoCo needs the Trainer optimizer to apply inner_opt_momentum_decay after an outer update.")
    for name, parameter in model.named_parameters():
        if "lora_" not in name:
            continue
        exp_avg = optimizer.state.get(parameter, {}).get("exp_avg")
        if isinstance(exp_avg, torch.Tensor):
            exp_avg.mul_(decay)


class DiLoCoTrainerCallback(TrainerCallback):
    """Synchronize independent LoRA workers every H optimizer steps and save the final merged adapter."""

    def __init__(
        self,
        config: DiLoCoConfig,
        store: RoundStore | None = None,
        score_provider: Callable[[torch.nn.Module, Any], float] | None = None,
    ) -> None:
        self.config = config
        if config.enabled and store is None:
            if config.is_modal_volume:
                raise ValueError("is_modal_volume=True requires an injected ModalVolumeRoundStore.")
            store = LocalRoundStore(config.sync_dir)
        if config.enabled and config.is_modal_volume and not isinstance(store, ModalVolumeRoundStore):
            raise TypeError("Modal workers require ModalVolumeRoundStore so commits and reloads are explicit.")
        self.store = store
        self.score_provider = score_provider
        self._model: torch.nn.Module | None = None
        self._round_start_state: dict[str, torch.Tensor] | None = None
        self._outer_velocity: dict[str, torch.Tensor] | None = None
        self._round_number = 1
        self._last_sync_step = 0
        self.metrics_history: list[dict[str, Any]] = []

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if not self.config.enabled:
            return control
        if model is None:
            raise ValueError("DiLoCoTrainerCallback requires model in TrainerCallback.on_train_begin().")
        self._model = model
        assert self.store is not None
        self._round_start_state = _initial_state(model, self.config, self.store)
        self._outer_velocity = {name: torch.zeros_like(value) for name, value in self._round_start_state.items()}
        self._last_sync_step = int(getattr(state, "global_step", 0) or 0)
        return control

    def on_step_end(self, args, state, control, model=None, optimizer=None, **kwargs):
        if not self.config.enabled:
            return control
        step = int(getattr(state, "global_step", 0) or 0)
        if step <= 0 or step % self.config.sync_every_steps:
            return control
        if model is None:
            model = self._model
        if model is None or self._round_start_state is None or self.store is None:
            raise RuntimeError("DiLoCo callback did not complete on_train_begin before the first sync.")
        self._synchronize(model, state, optimizer, step)
        return control

    def on_train_end(self, args, state, control, model=None, optimizer=None, **kwargs):
        if not self.config.enabled:
            return control
        if model is None:
            model = self._model
        if model is None or self._round_start_state is None or self.store is None:
            raise RuntimeError("DiLoCo callback did not complete on_train_begin before on_train_end.")
        step = int(getattr(state, "global_step", 0) or 0)
        if step > self._last_sync_step or not self.metrics_history:
            self._synchronize(model, state, optimizer, step, final_round=True)
        _save_final_adapter(model, self.config, self.store)
        return control

    def _synchronize(self, model, state, optimizer, step: int, *, final_round: bool = False) -> None:
        if self.config.aggregation == "eval_weighted" and self.score_provider is None:
            raise ValueError("eval_weighted aggregation requires a score_provider returning a higher-is-better score.")
        sync_started = time.monotonic()
        round_number = self._round_number
        worker_state = extract_lora_state_dict(model)
        score = self.score_provider(model, state) if self.score_provider is not None else None
        assert self._round_start_state is not None
        assert self.store is not None
        theta, velocity, metrics = synchronize_worker_round(
            self._round_start_state,
            worker_state,
            self._outer_velocity,
            self.config,
            self.store,
            round_number,
            worker_score=score,
            local_step=step,
            final_round=final_round,
        )
        previous_state = self._round_start_state
        load_lora_state_dict(model, theta)
        if any(not torch.equal(theta[name], previous_state[name]) for name in theta):
            _decay_inner_momentum(model, optimizer, self.config.inner_opt_momentum_decay)
        self._round_start_state = extract_lora_state_dict(model)
        self._outer_velocity = velocity
        self._last_sync_step = step
        metrics.update(
            {
                "round": round_number,
                "worker_id": self.config.worker_id,
                "quorum": int(metrics.get("participating_quorum", 0)),
                "delta_norm": float(metrics.get("l2_delta_norm", 0.0)),
                "pairwise_cosine": float(metrics.get("pairwise_cosine_mean", 0.0)),
                "comm_savings_pct": 100.0 * float(metrics.get("communication_savings_fraction", 0.0)),
                "lora_product_merge_error": float(metrics.get("lora_product_merge_error", 0.0)),
                "sync_seconds": time.monotonic() - sync_started,
            }
        )
        if self.config.intermediate_checkpoint_round == round_number:
            _save_intermediate_adapter(model, self.config, self.store, round_number)
        self._round_number += 1
        self.metrics_history.append(dict(metrics))
        logger.info(
            "DiLoCo worker round metrics: %s",
            json.dumps(
                {
                    key: metrics[key]
                    for key in (
                        "worker_id",
                        "round",
                        "quorum",
                        "delta_norm",
                        "pairwise_cosine",
                        "comm_savings_pct",
                        "lora_product_merge_error",
                        "sync_seconds",
                    )
                },
                sort_keys=True,
            ),
        )


def _cpu_float32_state(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if not isinstance(state, Mapping) or not state:
        raise ValueError("LoRA state must be a non-empty mapping of parameter names to tensors.")
    result: dict[str, torch.Tensor] = {}
    for name in sorted(state):
        value = state[name]
        if not isinstance(name, str) or not isinstance(value, torch.Tensor):
            raise TypeError(f"LoRA state entry {name!r} must map a string key to a tensor.")
        if not value.is_floating_point():
            raise TypeError(f"LoRA tensor {name!r} must be floating point, got {value.dtype}.")
        if not torch.isfinite(value).all().item():
            raise ValueError(f"LoRA tensor {name!r} contains non-finite values.")
        result[name] = value.detach().to(device="cpu", dtype=torch.float32).contiguous().clone()
    return result


def _validate_matching_states(
    reference: Mapping[str, torch.Tensor],
    states: Mapping[int, Mapping[str, torch.Tensor]],
) -> None:
    expected = set(reference)
    for worker_id, state in states.items():
        missing = sorted(expected - set(state))
        unexpected = sorted(set(state) - expected)
        reshaped = [
            f"{name}: expected {tuple(reference[name].shape)}, got {tuple(state[name].shape)}"
            for name in sorted(expected & set(state))
            if reference[name].shape != state[name].shape
        ]
        if missing or unexpected or reshaped:
            raise ValueError(
                f"Worker {worker_id} adapter state differs from round start: missing={missing}, "
                f"unexpected={unexpected}, reshaped={reshaped}."
            )


def _mean_deltas(
    deltas: Mapping[int, Mapping[str, torch.Tensor]],
    worker_ids: list[int],
    theta: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    return {
        name: torch.stack([deltas[worker_id][name] for worker_id in worker_ids], dim=0).mean(dim=0) for name in theta
    }


def _score_weights(
    worker_ids: list[int],
    worker_scores: Mapping[int, float | None] | None,
    temperature: float,
) -> dict[int, float]:
    if worker_scores is None or any(worker_id not in worker_scores for worker_id in worker_ids):
        raise ValueError("eval_weighted aggregation needs one evaluation score per participating worker.")
    scores = {worker_id: worker_scores[worker_id] for worker_id in worker_ids}
    if any(score is None or not math.isfinite(float(score)) for score in scores.values()):
        raise ValueError("eval_weighted aggregation scores must be finite higher-is-better numbers.")
    numeric_scores = {worker_id: float(score) for worker_id, score in scores.items()}
    maximum = max(numeric_scores.values())
    logits = {
        worker_id: max(
            -_DEFAULT_SCORE_LOGIT_CLIP,
            (numeric_scores[worker_id] - maximum) / temperature,
        )
        for worker_id in worker_ids
    }
    exp_logits = {worker_id: math.exp(logits[worker_id]) for worker_id in worker_ids}
    normalizer = sum(exp_logits.values())
    return {worker_id: exp_logits[worker_id] / normalizer for worker_id in worker_ids}


def _weighted_deltas(
    deltas: Mapping[int, Mapping[str, torch.Tensor]],
    weights: Mapping[int, float],
    theta: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    return {name: sum(deltas[worker_id][name] * weights[worker_id] for worker_id in weights) for name in theta}


def _ties_deltas(
    deltas: Mapping[int, Mapping[str, torch.Tensor]],
    worker_ids: list[int],
    theta: Mapping[str, torch.Tensor],
    density: float,
) -> dict[str, torch.Tensor]:
    merged: dict[str, torch.Tensor] = {}
    for name, reference in theta.items():
        source = torch.stack([deltas[worker_id][name] for worker_id in worker_ids], dim=0)
        retained: list[torch.Tensor] = []
        for worker_delta in source:
            flat = worker_delta.reshape(-1)
            keep_count = max(1, math.ceil(density * flat.numel()))
            keep_indices = flat.abs().topk(keep_count, sorted=False).indices
            mask = torch.zeros(flat.numel(), dtype=torch.bool)
            mask[keep_indices] = True
            retained.append(torch.where(mask.view_as(worker_delta), worker_delta, 0.0))
        trimmed = torch.stack(retained, dim=0)
        elected_sign = trimmed.sign().sum(dim=0).sign()
        agreement = (trimmed.sign() == elected_sign.unsqueeze(0)) & (trimmed != 0) & (elected_sign.unsqueeze(0) != 0)
        count = agreement.sum(dim=0).clamp_min(1)
        merged[name] = (trimmed * agreement).sum(dim=0) / count
        if merged[name].shape != reference.shape:
            raise RuntimeError(f"TIES aggregation changed the shape of {name!r}.")
    return merged


def lora_factor_pairs(state: Mapping[str, torch.Tensor]) -> dict[str, str]:
    """Each matrix LoRA pair as ``{lora_A key: lora_B key}``: ``A`` is ``[r, d_in]`` and ``B`` is ``[d_out, r]`` on the
    same module. Embedding, convolution and unmatched adapter tensors are not pairs."""
    pairs: dict[str, str] = {}
    for a_name, a_value in state.items():
        if not _LORA_A_COMPONENT.search(a_name):
            continue
        b_name = _LORA_A_COMPONENT.sub(r"\1lora_B\2", a_name)
        b_value = state.get(b_name)
        if b_value is None or a_value.ndim != 2 or b_value.ndim != 2 or a_value.shape[0] != b_value.shape[1]:
            continue
        pairs[a_name] = b_name
    return pairs


def _stacked_qr_r(left: list[torch.Tensor], right: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """The triangular factors of ``[left_j]`` (``d_out x n``) and ``[right_j]^T`` (``d_in x n``).
    ``sum_j left_j right_j = Q_L (R_L R_R^T) Q_R^T``, so its Frobenius norm and singular values are those of the
    ``n x n`` core: ``O(d n^2)`` work, and the ``d_out x d_in`` product is never formed."""
    device = torch.device("cuda") if torch.cuda.is_available() else left[0].device
    dtype = torch.float32 if device.type == "cuda" else torch.float64
    stacked_left = torch.cat(left, dim=1).to(device=device, dtype=dtype)
    stacked_right = torch.cat(right, dim=0).to(device=device, dtype=dtype)
    r_left = torch.linalg.qr(stacked_left, mode="r").R
    r_right = torch.linalg.qr(stacked_right.T, mode="r").R
    return r_left.cpu().double(), r_right.cpu().double()


def _stacked_svd(
    left: list[torch.Tensor], right: list[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``U, S, Vh`` of ``sum_j left_j right_j`` from two thin QRs and the SVD of their ``n x n`` core."""
    device = torch.device("cuda") if torch.cuda.is_available() else left[0].device
    dtype = torch.float32 if device.type == "cuda" else torch.float64
    stacked_left = torch.cat(left, dim=1).to(device=device, dtype=dtype)
    stacked_right = torch.cat(right, dim=0).to(device=device, dtype=dtype)
    q_left, r_left = torch.linalg.qr(stacked_left)
    q_right, r_right = torch.linalg.qr(stacked_right.T)
    core_u, singular, core_vh = torch.linalg.svd(r_left @ r_right.T, full_matrices=False)
    return (q_left @ core_u).cpu().double(), singular.cpu().double(), (core_vh @ q_right.T).cpu().double()


def _rank_r_factors(
    left: list[torch.Tensor], right: list[torch.Tensor], rank: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The best rank-``rank`` ``(B, A)`` of ``sum_j left_j right_j`` with ``sqrt(S)`` split evenly between them, and
    every singular value of the sum."""
    u, singular, vh = _stacked_svd(left, right)
    kept = min(rank, singular.numel())
    root = singular[:kept].sqrt()
    b_factor = torch.zeros(u.size(0), rank, dtype=torch.float64)
    a_factor = torch.zeros(rank, vh.size(1), dtype=torch.float64)
    b_factor[:, :kept] = u[:, :kept] * root
    a_factor[:kept] = root.unsqueeze(1) * vh[:kept]
    return b_factor.float(), a_factor.float(), singular


def _lora_stack_svd_update(
    theta: Mapping[str, torch.Tensor],
    workers: Mapping[int, Mapping[str, torch.Tensor]],
    weights: Mapping[int, float],
    velocity: Mapping[str, torch.Tensor],
    pairs: Mapping[str, str],
    config: DiLoCoConfig,
    aggregate: dict[str, torch.Tensor],
    next_velocity: dict[str, torch.Tensor],
    new_theta: dict[str, torch.Tensor],
) -> list[tuple[float, float]]:
    """Replace each LoRA pair's entries with the product-space merge, in place, and return its merge errors.

    The merged target is ``P = sum_k w_k B_k A_k`` and the round's update ``Delta = P - B_0 A_0``. Outer Nesterov runs
    on products, with the velocity kept as a rank-``r`` factor pair: ``V' = mu V - Delta`` and
    ``W' = B_0 A_0 - lr (mu V' - Delta)``, each truncated to rank ``r`` through :func:`_rank_r_factors`. Every product is
    invariant to a worker's ``(B G, G^-1 A)`` gauge, and at ``outer_lr = 1, outer_momentum = 0`` the result is exactly
    the best rank-``r`` approximation of ``P``."""
    errors: list[tuple[float, float]] = []
    mu, lr = config.outer_momentum, config.outer_lr
    for a_name, b_name in pairs.items():
        rank = theta[a_name].size(0)
        roots = {worker_id: math.sqrt(weight) for worker_id, weight in weights.items()}
        target_left = [roots[worker_id] * workers[worker_id][b_name] for worker_id in weights]
        target_right = [roots[worker_id] * workers[worker_id][a_name] for worker_id in weights]
        merged_b, merged_a, singular = _rank_r_factors(target_left, target_right, rank)
        total = float(singular.square().sum())
        tail = float(singular[rank:].square().sum())
        errors.append((tail, total))
        aggregate[b_name] = merged_b - theta[b_name]
        aggregate[a_name] = merged_a - theta[a_name]

        delta_left = [*target_left, theta[b_name]]
        delta_right = [*target_right, -theta[a_name]]
        velocity_b, velocity_a, _ = _rank_r_factors(
            [mu * velocity[b_name], *(-part for part in delta_left)], [velocity[a_name], *delta_right], rank
        )
        next_velocity[b_name], next_velocity[a_name] = velocity_b, velocity_a
        new_theta[b_name], new_theta[a_name], _ = _rank_r_factors(
            [theta[b_name], -lr * mu * velocity_b, *(lr * part for part in delta_left)],
            [theta[a_name], velocity_a, *delta_right],
            rank,
        )
    return errors


def _factor_merge_error(
    workers: Mapping[int, Mapping[str, torch.Tensor]],
    weights: Mapping[int, float],
    merged: Mapping[str, torch.Tensor],
    a_name: str,
    b_name: str,
) -> tuple[float, float]:
    """``(||P - B A||_F^2, ||P||_F^2)`` for the target ``P = sum_k w_k B_k A_k`` and merged factors ``(B, A)``, from one
    stacked QR per side."""
    roots = [math.sqrt(weights[worker_id]) for worker_id in weights]
    left = [root * workers[worker_id][b_name] for root, worker_id in zip(roots, weights, strict=True)]
    right = [root * workers[worker_id][a_name] for root, worker_id in zip(roots, weights, strict=True)]
    width = sum(part.size(1) for part in left)
    r_left, r_right = _stacked_qr_r([*left, merged[b_name]], [*right, merged[a_name]])
    target = r_left[:, :width] @ r_right[:, :width].T
    difference = target - r_left[:, width:] @ r_right[:, width:].T
    return float(difference.square().sum()), float(target.square().sum())


def _product_error_metrics(errors: list[tuple[float, float]]) -> dict[str, float | int]:
    """The relative Frobenius error of the merged LoRA products over every pair, and the worst single pair."""
    squared_error = sum(error for error, _ in errors)
    squared_norm = sum(norm for _, norm in errors)
    worst = max(
        (math.sqrt(error) / (math.sqrt(norm) + _PRODUCT_ERROR_EPS) for error, norm in errors),
        default=0.0,
    )
    return {
        "lora_pair_count": len(errors),
        "lora_product_merge_error": math.sqrt(squared_error) / (math.sqrt(squared_norm) + _PRODUCT_ERROR_EPS),
        "lora_product_merge_error_max": worst,
    }


def _pairwise_cosines(
    deltas: Mapping[int, Mapping[str, torch.Tensor]],
    worker_ids: list[int],
    theta: Mapping[str, torch.Tensor],
) -> list[float]:
    cosines: list[float] = []
    for left_index, left_id in enumerate(worker_ids):
        for right_id in worker_ids[left_index + 1 :]:
            dot = sum((deltas[left_id][name] * deltas[right_id][name]).sum().item() for name in theta)
            left_norm = _state_norm(deltas[left_id])
            right_norm = _state_norm(deltas[right_id])
            cosines.append(dot / (left_norm * right_norm) if left_norm and right_norm else 0.0)
    return cosines


def _state_norm(state: Mapping[str, torch.Tensor]) -> float:
    squared = sum(torch.sum(value * value).item() for value in state.values())
    return math.sqrt(squared)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_temp(path: Path, payload: Mapping[str, Any]) -> Path:
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        json.dump(payload, handle, sort_keys=True, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    return temporary
