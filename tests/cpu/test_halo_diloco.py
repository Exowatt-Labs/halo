"""CPU coverage for DiLoCo math, durable rounds, quorum handling, and Trainer integration."""

from __future__ import annotations

import json
import multiprocessing
import sys
import time
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn

import halo.distributed.diloco as diloco
from halo.distributed.diloco import (
    DiLoCoConfig,
    DiLoCoTrainerCallback,
    LocalRoundStore,
    aggregate_deltas,
    calculate_communication_savings,
    extract_lora_state_dict,
    load_lora_state_dict,
    synchronize_worker_round,
)
from halo.distributed.diloco_local import run_local_workers


def _config(
    sync_dir: Path,
    *,
    run_id: str = "test-run",
    worker_id: int = 0,
    num_workers: int = 1,
    **overrides,
) -> DiLoCoConfig:
    return DiLoCoConfig(
        run_id=run_id,
        sync_dir=str(sync_dir),
        worker_id=worker_id,
        num_workers=num_workers,
        enabled=True,
        **overrides,
    )


def _one_worker_state(value: float) -> dict[str, torch.Tensor]:
    return {"lora_A": torch.tensor([value], dtype=torch.float32)}


def test_config_resolves_worker_loss_quorum_and_rejects_bad_worker() -> None:
    assert DiLoCoConfig(run_id="r", sync_dir="/tmp/r", worker_id=0, num_workers=1).quorum == 1
    assert DiLoCoConfig(run_id="r", sync_dir="/tmp/r", worker_id=0, num_workers=2).quorum == 2
    assert DiLoCoConfig(run_id="r", sync_dir="/tmp/r", worker_id=0, num_workers=3).quorum == 2
    with pytest.raises(ValueError, match="worker_id must be in"):
        DiLoCoConfig(run_id="r", sync_dir="/tmp/r", worker_id=3, num_workers=3)


def test_config_json_round_trip_preserves_worker_settings(tmp_path: Path) -> None:
    original = _config(
        tmp_path,
        worker_id=1,
        num_workers=3,
        aggregation="ties_nesterov",
        ties_density=0.4,
    )
    restored = DiLoCoConfig.from_json(original.to_json())
    assert restored == original


def test_nesterov_outer_update_matches_hand_derived_multiple_rounds(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path, outer_lr=0.7, outer_momentum=0.9)
    theta = _one_worker_state(0.0)
    velocity = None

    theta, velocity, _ = aggregate_deltas(theta, {0: _one_worker_state(1.0)}, None, velocity, config)
    assert theta["lora_A"].item() == pytest.approx(1.33)
    assert velocity["lora_A"].item() == pytest.approx(-1.0)

    theta, velocity, _ = aggregate_deltas(theta, {0: _one_worker_state(3.33)}, None, velocity, config)
    assert theta["lora_A"].item() == pytest.approx(4.557)
    assert velocity["lora_A"].item() == pytest.approx(-2.9)


def test_eval_weighted_aggregation_uses_clipped_softmax_scores(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        num_workers=2,
        aggregation="eval_weighted",
        outer_lr=1.0,
        outer_momentum=0.0,
    )
    theta, _, metrics = aggregate_deltas(
        _one_worker_state(0.0),
        {0: _one_worker_state(1.0), 1: _one_worker_state(3.0)},
        {0: 0.0, 1: 2.0},
        None,
        config,
    )
    expected_weight_1 = 1.0 / (1.0 + torch.exp(torch.tensor(-2.0)).item())
    assert theta["lora_A"].item() == pytest.approx(1.0 * (1 - expected_weight_1) + 3.0 * expected_weight_1)
    assert metrics["worker_weights"]["1"] == pytest.approx(expected_weight_1)


def test_eval_weighted_requires_one_finite_score_per_worker(tmp_path: Path) -> None:
    config = _config(tmp_path, aggregation="eval_weighted")
    with pytest.raises(ValueError, match="one evaluation score per participating worker"):
        aggregate_deltas(_one_worker_state(0.0), {0: _one_worker_state(1.0)}, None, None, config)
    with pytest.raises(ValueError, match="finite higher-is-better"):
        aggregate_deltas(
            _one_worker_state(0.0),
            {0: _one_worker_state(1.0)},
            {0: float("nan")},
            None,
            config,
        )


def test_ties_trims_each_worker_then_elects_sign_and_disjoint_means(
    tmp_path: Path,
) -> None:
    config = _config(
        tmp_path,
        num_workers=3,
        aggregation="ties_nesterov",
        ties_density=0.5,
        outer_lr=1.0,
        outer_momentum=0.0,
    )
    start = {"lora_A": torch.zeros(4, dtype=torch.float32)}
    worker_deltas = {
        0: torch.tensor([10.0, 1.0, -5.0, 0.0]),
        1: torch.tensor([9.0, -2.0, 4.0, 0.0]),
        2: torch.tensor([-8.0, 3.0, 2.0, 0.0]),
    }
    worker_states = {worker_id: {"lora_A": delta} for worker_id, delta in worker_deltas.items()}
    theta, velocity, _ = aggregate_deltas(start, worker_states, None, None, config)
    torch.testing.assert_close(theta["lora_A"], torch.tensor([9.5, 3.0, 0.0, 0.0]))
    torch.testing.assert_close(velocity["lora_A"], torch.tensor([-9.5, -3.0, 0.0, 0.0]))


def test_communication_savings_reports_the_per_worker_round_estimate() -> None:
    metrics = calculate_communication_savings(adapter_bytes=400, num_workers=4, sync_every_steps=5)
    assert metrics == {
        "ddp_bytes_per_worker_round": 3000,
        "diloco_bytes_per_worker_round": 800,
        "communication_bytes_saved_per_worker_round": 2200,
        "communication_savings_fraction": pytest.approx(2200 / 3000),
    }
    assert calculate_communication_savings(400, 1, 5)["communication_bytes_saved_per_worker_round"] == 0


def test_aggregate_reports_delta_similarity_quorum_and_comm_bytes(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path, num_workers=2, outer_lr=0.0, sync_every_steps=1)
    _, _, metrics = aggregate_deltas(
        {"lora_A": torch.zeros(2)},
        {
            0: {"lora_A": torch.tensor([1.0, 0.0])},
            1: {"lora_A": torch.tensor([0.0, 1.0])},
        },
        None,
        None,
        config,
    )
    assert metrics["participating_quorum"] == 2
    assert metrics["required_quorum"] == 2
    assert metrics["pairwise_cosine_mean"] == pytest.approx(0.0)
    assert metrics["l2_delta_norm"] == pytest.approx(2**-0.5)
    assert metrics["communication_bytes_saved_per_worker_round"] < 0


class _ToyPeftModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lora_A = nn.Parameter(torch.tensor([1.0], dtype=torch.float16))
        self.lora_B = nn.Parameter(torch.tensor([2.0], dtype=torch.float64))
        self.base_weight = nn.Parameter(torch.tensor([3.0], dtype=torch.float32))

    def save_pretrained(self, path: str | Path) -> None:
        output = Path(path)
        output.mkdir(parents=True, exist_ok=True)
        (output / "adapter.txt").write_text("saved", encoding="utf-8")


def test_lora_state_fallback_is_cpu_float32_and_loads_only_adapter_parameters(
    monkeypatch,
) -> None:
    monkeypatch.setattr(diloco, "get_peft_model_state_dict", None)
    monkeypatch.setattr(diloco, "set_peft_model_state_dict", None)
    model = _ToyPeftModel()
    extracted = extract_lora_state_dict(model)
    assert set(extracted) == {"lora_A", "lora_B"}
    assert all(value.device.type == "cpu" and value.dtype == torch.float32 for value in extracted.values())

    incoming = {"lora_A": torch.tensor([4.0]), "lora_B": torch.tensor([5.0])}
    load_lora_state_dict(model, incoming)
    assert model.lora_A.item() == pytest.approx(4.0)
    assert model.lora_B.item() == pytest.approx(5.0)
    assert model.base_weight.item() == pytest.approx(3.0)
    with pytest.raises(ValueError, match="LoRA state does not match"):
        load_lora_state_dict(model, {"lora_A": torch.tensor([1.0])})


def test_round_store_checks_payload_checksum(tmp_path: Path) -> None:
    store = LocalRoundStore(tmp_path)
    store.write_torch_record(
        "round_0001/state.pt",
        "round_0001/state.json",
        _one_worker_state(2),
        {"run_id": "r"},
    )
    result = store.read_torch_record("round_0001/state.pt", "round_0001/state.json")
    assert result is not None
    torch.testing.assert_close(result[0]["lora_A"], torch.tensor([2.0]))
    (tmp_path / "round_0001/state.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        store.read_torch_record("round_0001/state.pt", "round_0001/state.json")


def test_nonzero_worker_loads_worker_zeros_bitwise_initial_adapter(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(diloco, "get_peft_model_state_dict", None)
    monkeypatch.setattr(diloco, "set_peft_model_state_dict", None)
    store = LocalRoundStore(tmp_path)
    initial = {"lora_A": torch.tensor([4.0]), "lora_B": torch.tensor([5.0])}
    store.write_torch_record(
        "round_0000/init.pt",
        "round_0000/init_meta.json",
        initial,
        {"run_id": "test-run", "round": 0, "worker_id": 0},
    )
    config = _config(tmp_path, worker_id=1, num_workers=2)
    model = _ToyPeftModel()
    callback = DiLoCoTrainerCallback(config, store=store)
    callback.on_train_begin(None, type("State", (), {"global_step": 0})(), None, model=model)
    assert model.lora_A.item() == pytest.approx(4.0)
    assert model.lora_B.item() == pytest.approx(5.0)


def test_local_launcher_sets_one_visible_gpu_and_worker_config_per_process(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "workers.yaml"
    output_dir = tmp_path / "workers"
    output_dir.mkdir()
    worker_code = (
        "import json, os, pathlib, sys; "
        "pathlib.Path(sys.argv[1]).write_text(json.dumps({"
        "'gpu': os.environ['CUDA_VISIBLE_DEVICES'], "
        "'config': json.loads(os.environ['HALO_DILOCO_CONFIG_JSON'])}), encoding='utf-8')"
    )
    config_path.write_text(
        yaml.safe_dump(
            {
                "run_id": "launcher-test",
                "cwd": str(output_dir),
                "command": [sys.executable, "-c", worker_code, "{worker_id}.json"],
                "diloco": {"sync_every_steps": 3},
            }
        ),
        encoding="utf-8",
    )
    assert run_local_workers(config_path, 2) == 0
    first = json.loads((output_dir / "0.json").read_text(encoding="utf-8"))
    second = json.loads((output_dir / "1.json").read_text(encoding="utf-8"))
    assert first["gpu"] == "0" and second["gpu"] == "1"
    assert first["config"]["worker_id"] == 0 and second["config"]["worker_id"] == 1
    assert first["config"]["num_workers"] == second["config"]["num_workers"] == 2
    assert first["config"]["enabled"] is True
    assert first["config"]["sync_every_steps"] == 3


def test_local_launcher_injects_callback_for_a_halo_training_script(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "auto-worker-output"
    output_dir.mkdir()
    training_config = output_dir / "training.yaml"
    training_config.write_text("{}\n", encoding="utf-8")
    training_script = output_dir / "train.py"
    training_script.write_text(
        "import os\n"
        "from pathlib import Path\n"
        "from torch import nn\n"
        "from transformers import Trainer, TrainingArguments\n"
        "root = Path(os.environ['HALO_DILOCO_SYNC_DIR'])\n"
        "args = TrainingArguments(output_dir=str(root / 'trainer'), report_to=[], use_cpu=True)\n"
        "Trainer(model=nn.Linear(1, 1), args=args)\n"
        "worker_id = os.environ['HALO_DILOCO_WORKER_ID']\n"
        "(root / ('callback-attached-' + worker_id)).write_text('yes')\n",
        encoding="utf-8",
    )
    config_path = tmp_path / "auto-workers.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "run_id": "auto-launcher-test",
                "cwd": str(output_dir),
                "training_script": str(training_script),
                "training_config": str(training_config),
                "diloco": {"sync_every_steps": 2},
            }
        ),
        encoding="utf-8",
    )
    assert run_local_workers(config_path, 2) == 0
    sync_dir = Path("/tmp/diloco/auto-launcher-test")
    assert (sync_dir / "callback-attached-0").read_text(encoding="utf-8") == "yes"
    assert (sync_dir / "callback-attached-1").read_text(encoding="utf-8") == "yes"


def _multiprocess_worker(
    sync_dir: str,
    worker_id: int,
    num_workers: int,
    run_id: str,
    target: float,
    rounds: int,
    local_steps: int,
    delay_seconds: float,
    outer_lr: float,
    outer_momentum: float,
    min_quorum: int | None,
    round_timeout_seconds: float,
    quorum_grace_seconds: float,
    result_queue,
) -> None:
    try:
        torch.set_num_threads(1)
        config = DiLoCoConfig(
            run_id=run_id,
            sync_dir=sync_dir,
            worker_id=worker_id,
            num_workers=num_workers,
            enabled=True,
            sync_every_steps=local_steps,
            outer_lr=outer_lr,
            outer_momentum=outer_momentum,
            min_quorum=min_quorum,
            round_timeout_seconds=round_timeout_seconds,
            quorum_grace_seconds=quorum_grace_seconds,
        )
        store = LocalRoundStore(sync_dir)
        theta = _one_worker_state(0.0)
        velocity = None
        for round_number in range(1, rounds + 1):
            round_start = theta
            local = theta["lora_A"].clone()
            for _ in range(local_steps):
                local -= 0.2 * (local - target)
            if delay_seconds and worker_id == num_workers - 1 and round_number == 1:
                time.sleep(delay_seconds)
            theta, velocity, _ = synchronize_worker_round(
                round_start,
                {"lora_A": local},
                velocity,
                config,
                store,
                round_number,
                local_step=round_number * local_steps,
            )
        result_queue.put(("ok", worker_id, theta["lora_A"].contiguous().numpy().tobytes()))
    except BaseException as exc:
        result_queue.put(("error", worker_id, f"{type(exc).__name__}: {exc}"))
        raise


def _run_workers(
    tmp_path: Path,
    *,
    num_workers: int,
    targets: tuple[float, ...],
    rounds: int,
    local_steps: int,
    delay_seconds: float = 0.0,
    min_quorum: int | None = None,
    timeout: float = 10.0,
    grace: float = 0.0,
) -> list[tuple[str, int, bytes | str]]:
    context = multiprocessing.get_context("spawn")
    results = context.Queue()
    sync_dir = tmp_path / "shared"
    processes = [
        context.Process(
            target=_multiprocess_worker,
            args=(
                str(sync_dir),
                worker_id,
                num_workers,
                "process-test",
                targets[worker_id],
                rounds,
                local_steps,
                delay_seconds,
                0.7,
                0.9,
                min_quorum,
                timeout,
                grace,
                results,
            ),
        )
        for worker_id in range(num_workers)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=30)
    try:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
        assert all(process.exitcode == 0 for process in processes), [process.exitcode for process in processes]
        return [results.get(timeout=5) for _ in processes]
    finally:
        results.close()
        results.join_thread()


def _global_loss(value: float, targets: tuple[float, ...]) -> float:
    return sum((value - target) ** 2 for target in targets) / (2 * len(targets))


def _single_worker_baseline(target: float, rounds: int, local_steps: int, tmp_path: Path) -> float:
    config = _config(tmp_path, outer_lr=0.7, outer_momentum=0.9, sync_every_steps=local_steps)
    theta = _one_worker_state(0.0)
    velocity = None
    for _ in range(rounds):
        local = theta["lora_A"].clone()
        for _ in range(local_steps):
            local -= 0.2 * (local - target)
        theta, velocity, _ = aggregate_deltas(theta, {0: {"lora_A": local}}, None, velocity, config)
    return theta["lora_A"].item()


def test_three_process_workers_reduce_global_loss_vs_one_shard_in_equal_steps(
    tmp_path: Path,
) -> None:
    targets = (0.8, 1.0, 1.2)
    rounds = 8
    local_steps = 2
    results = _run_workers(
        tmp_path,
        num_workers=3,
        targets=targets,
        rounds=rounds,
        local_steps=local_steps,
        min_quorum=3,
        timeout=10.0,
    )
    assert all(result[0] == "ok" for result in results), results
    merged_bytes = {result[2] for result in results}
    assert len(merged_bytes) == 1
    multi_worker_value = torch.frombuffer(bytearray(next(iter(merged_bytes))), dtype=torch.float32).item()
    single_worker_value = _single_worker_baseline(targets[0], rounds, local_steps, tmp_path / "single")
    assert _global_loss(multi_worker_value, targets) < _global_loss(single_worker_value, targets)
    assert abs(multi_worker_value - sum(targets) / len(targets)) < abs(
        single_worker_value - sum(targets) / len(targets)
    )


def test_quorum_merge_excludes_late_worker_then_releases_identical_weights(
    tmp_path: Path,
) -> None:
    results = _run_workers(
        tmp_path,
        num_workers=3,
        targets=(0.8, 1.0, 1.2),
        rounds=1,
        local_steps=1,
        delay_seconds=0.6,
        timeout=0.2,
        grace=0.01,
    )
    assert all(result[0] == "ok" for result in results), results
    assert len({result[2] for result in results}) == 1
    store = LocalRoundStore(tmp_path / "shared")
    merged = store.read_torch_record("round_0001/merged.pt", "round_0001/merged_meta.json")
    assert merged is not None
    assert merged[1]["participant_ids"] == [0, 1]


def test_callback_initializes_synchronizes_decays_adam_momentum_and_saves_adapter(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(diloco, "get_peft_model_state_dict", None)
    monkeypatch.setattr(diloco, "set_peft_model_state_dict", None)
    config = _config(
        tmp_path,
        sync_every_steps=1,
        inner_opt_momentum_decay=0.5,
        intermediate_checkpoint_round=1,
    )
    model = _ToyPeftModel()
    model.lora_A.data.zero_()
    optimizer = torch.optim.Adam([model.lora_A])
    optimizer.state[model.lora_A]["exp_avg"] = torch.tensor([2.0])
    callback = DiLoCoTrainerCallback(config)
    callback.on_train_begin(None, type("State", (), {"global_step": 0})(), None, model=model)
    model.lora_A.data.fill_(1.0)
    callback.on_step_end(
        None,
        type("State", (), {"global_step": 1})(),
        None,
        model=model,
        optimizer=optimizer,
    )
    assert model.lora_A.item() == pytest.approx(1.33, abs=1e-3)
    assert optimizer.state[model.lora_A]["exp_avg"].item() == pytest.approx(1.0)
    callback.on_train_end(
        None,
        type("State", (), {"global_step": 1})(),
        None,
        model=model,
        optimizer=optimizer,
    )
    assert model.lora_A.item() == pytest.approx(1.33, abs=1e-3)
    assert len(callback.metrics_history) == 1
    metrics = callback.metrics_history[0]
    assert metrics["round"] == 1
    assert metrics["quorum"] == 1
    assert metrics["delta_norm"] >= 0
    assert metrics["pairwise_cosine"] == pytest.approx(0.0)
    assert metrics["comm_savings_pct"] == pytest.approx(0.0)
    assert metrics["sync_seconds"] >= 0
    assert metrics["final_noop"] is False
    assert (tmp_path / "round_0001/merged_adapter/adapter.txt").read_text(encoding="utf-8") == "saved"
    assert (tmp_path / "final_adapter/adapter.txt").read_text(encoding="utf-8") == "saved"


def test_modal_volume_store_calls_commit_and_reload_after_handles_close(
    tmp_path: Path,
) -> None:
    class _Volume:
        def __init__(self) -> None:
            self.commits = 0
            self.reloads = 0

        def commit(self) -> None:
            self.commits += 1

        def reload(self) -> None:
            self.reloads += 1

    volume = _Volume()
    store = diloco.ModalVolumeRoundStore(tmp_path, volume)
    store.write_torch_record(
        "round_0001/state.pt",
        "round_0001/state.json",
        _one_worker_state(1),
        {"run_id": "r"},
    )
    assert volume.commits == 1
    assert store.read_torch_record("round_0001/state.pt", "round_0001/state.json") is not None
    assert volume.reloads == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
