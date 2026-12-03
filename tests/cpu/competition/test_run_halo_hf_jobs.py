"""CPU-only tests for the Hugging Face Jobs Halo-DiLoCo v3 launcher wiring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.common.repo import load_script_module

launcher = load_script_module("competition/hf_jobs/run_halo_hf_jobs.py", "run_halo_hf_jobs", register=True)


def _extract_remote_spec(stdout: str) -> dict[str, Any]:
    marker = "In-container driver spec (passed base64-encoded):\n"
    start = stdout.index(marker) + len(marker)
    payload, _ = json.JSONDecoder().raw_decode(stdout[start:])
    return payload


def test_train_defaults_to_lora_stack_svd_and_accepts_aliases_and_overrides(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = launcher.main(
        [
            "train",
            "--dry-run",
            "--overlay-tag",
            "v3-test",
            "--data",
            "v3",
            "--run-name",
            "arm-v3",
            "--override",
            "cgc_replay_weight=0.0",
            "--set",
            "kl_beta=0.02",
            "--inner-opt-momentum-decay",
            "0.25",
            "--outer-lr",
            "0.6",
            "--outer-momentum",
            "0.85",
            "--sync-every",
            "25",
        ]
    )
    assert rc == 0
    remote = _extract_remote_spec(capsys.readouterr().out)
    assert remote["config"] == "examples/grpo/offline/ministral3/ministral3-8b-unblocksim-v3-diloco.yaml"
    assert remote["aggregation"] == "lora_stack_svd"
    assert remote["inner_opt_momentum_decay"] == 0.25
    assert remote["outer_lr"] == 0.6
    assert remote["outer_momentum"] == 0.85
    assert remote["sync_every_steps"] == 25
    assert remote["overrides"] == {"cgc_replay_weight": 0.0, "kl_beta": 0.02}


@pytest.mark.parametrize(
    ("flag_value", "expected"),
    [
        ("lora_stack_svd", "lora_stack_svd"),
        ("ties", "ties_nesterov"),
        ("ties_nesterov", "ties_nesterov"),
        ("mean", "nesterov_mean"),
        ("nesterov_mean", "nesterov_mean"),
        ("eval_weighted", "eval_weighted"),
    ],
)
def test_aggregation_aliases_resolve_to_diloco_config_values(
    flag_value: str, expected: str, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = launcher.main(
        [
            "train",
            "--dry-run",
            "--overlay-tag",
            "v3-test",
            "--data",
            "v3",
            "--aggregation",
            flag_value,
        ]
    )
    assert rc == 0
    remote = _extract_remote_spec(capsys.readouterr().out)
    assert remote["aggregation"] == expected


def test_publish_diloco_and_summarize_lora_product_merge_error(tmp_path: Path) -> None:
    sync_dir = tmp_path / "sync"
    out_dir = tmp_path / "out"
    for round_number, err, pair_max in ((1, 0.02, 0.05), (2, 0.01, 0.03)):
        round_dir = sync_dir / f"round_{round_number:04d}"
        round_dir.mkdir(parents=True)
        meta: dict[str, Any] = {
            "round": round_number,
            "metrics": {
                "round": round_number,
                "lora_pair_count": 224,
                "lora_product_merge_error": err,
                "lora_product_merge_error_max": pair_max,
            },
        }
        (round_dir / "merged_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    final_dir = sync_dir / "final_adapter"
    final_dir.mkdir(parents=True)
    (final_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

    published, rounds = launcher._publish_diloco(sync_dir, out_dir)
    summary = launcher._summarize_lora_product_merge_error(rounds)

    assert "final_adapter" in published
    assert len(rounds) == 2
    assert (out_dir / "rounds.json").is_file()
    assert summary["rounds_with_metric"] == 2
    assert summary["mean"] == pytest.approx(0.015)
    assert summary["max"] == pytest.approx(0.02)
    assert summary["last"] == pytest.approx(0.01)
    assert summary["worst_pair_max"] == pytest.approx(0.05)
    assert len(summary["per_round"]) == 2
    assert summary["per_round"][0]["lora_pair_count"] == 224


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
