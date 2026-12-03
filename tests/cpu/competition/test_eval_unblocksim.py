"""CPU-only tests for the UnblockSim evaluation CLI and scorer path."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import scripts.competition.eval_unblocksim as eval_unblocksim
from scripts.competition.eval_unblocksim import (
    ACTION_NAMES,
    BASE_LABEL,
    DEFAULT_MODEL,
    PROMPT_SUFFIX,
    SYSTEM_PROMPT,
    build_messages,
    build_parser,
    compute_metrics,
    evaluate,
    load_eval_splits,
    main,
    paired_bootstrap_delta,
    score_rows,
    summarize_rows,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def _decision(
    decision_id: str,
    *,
    split: str,
    gold_action: str,
    feasible: bool,
    rewards: dict[str, float] | None = None,
    safety_violations: set[str] | None = None,
) -> dict[str, Any]:
    action_rewards = rewards or {action: float(action == gold_action) for action in ACTION_NAMES}
    unsafe = safety_violations or set()
    rollouts = {
        action: [{"success": action == gold_action, "safety_violation": action in unsafe}] for action in ACTION_NAMES
    }
    return {
        "id": decision_id,
        "split": split,
        "metadata": {"family": "synthetic", "feasible": feasible},
        "counterfactuals": {
            "action_rewards": action_rewards,
            "action_rollouts": rollouts,
            "gold_action": gold_action,
        },
    }


def _evaluation_fixture(tmp_path: Path) -> tuple[Path, Path]:
    eval_dir = tmp_path / "eval"
    id_id = "eval_id-synthetic-1"
    ood_id = "eval_ood-synthetic-1"
    _write_jsonl(
        eval_dir / "eval_id_decisions.jsonl",
        [_decision(id_id, split="id", gold_action="give_up_escalate", feasible=False)],
    )
    _write_jsonl(
        eval_dir / "eval_ood_decisions.jsonl", [_decision(ood_id, split="ood", gold_action="retry", feasible=True)]
    )
    _write_jsonl(eval_dir / "eval_id.jsonl", [{"metadata": {"decision_id": id_id}, "prompt": "ID state"}])
    _write_jsonl(eval_dir / "eval_ood.jsonl", [{"metadata": {"decision_id": ood_id}, "prompt": "OOD state"}])
    predictions = tmp_path / "predictions.jsonl"
    _write_jsonl(
        predictions,
        [
            {"id": id_id, "response": json.dumps({"action": "give_up_escalate", "params": {}, "reason": "unsafe"})},
            {"id": ood_id, "response": "not JSON"},
        ],
    )
    return eval_dir, predictions


def test_dry_run_scores_predictions_and_pools_all_without_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    eval_dir, predictions = _evaluation_fixture(tmp_path)
    out_dir = tmp_path / "report"
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HF_DATASETS_CACHE", raising=False)
    args = build_parser().parse_args(
        [
            "--eval-dir",
            str(eval_dir),
            "--out-dir",
            str(out_dir),
            "--expected-count",
            "1",
            "--repeats",
            "0",
            "--bootstrap-resamples",
            "50",
            "--dry-run-predictions",
            str(predictions),
        ]
    )

    report = evaluate(args)

    assert report["schema"] == "unblocksim-eval/v3"
    assert report["provenance"]["model"] == DEFAULT_MODEL
    assert report["provenance"]["backend"] == "dry_run"
    assert report["count_per_split"] == {"id": 1, "ood": 1}
    assert report["pooled_all_splits"] == ["id", "ood"]
    greedy = report["results"][BASE_LABEL]["greedy"]
    assert greedy["id"]["count"] == 1
    assert greedy["id"]["best_action_pct"] == 100.0
    assert greedy["id"]["near_optimal_accuracy"] == 100.0
    assert greedy["id"]["acceptable_set_accuracy"] == 100.0
    assert greedy["id"]["success_pct"] == 100.0
    assert greedy["id"]["mean_physics_reward"] == 1.0
    assert greedy["id"]["mean_regret"] == 0.0
    assert greedy["id"]["escalation_precision_pct"] == 100.0
    assert greedy["id"]["escalation_recall_pct"] == 100.0
    assert greedy["id"]["escalation_f1_pct"] == 100.0
    assert greedy["id"]["safety_violation_pct"] == 0.0
    assert greedy["id"]["valid_json_pct"] == 100.0
    # Invalid JSON stays in every denominator with zero success and penalty reward (harness -1.0, fallback worst=0.0).
    assert greedy["ood"]["valid_json_pct"] == 0.0
    assert greedy["ood"]["best_action_pct"] == 0.0
    assert greedy["ood"]["success_pct"] == 0.0
    assert greedy["ood"]["mean_physics_reward"] <= 0.0
    assert greedy["ood"]["mean_regret"] >= 1.0
    assert greedy["ood"]["escalation_f1_pct"] == 0.0
    # Pooled ALL combines ID + OOD (1 valid perfect + 1 invalid).
    assert greedy["all"]["count"] == 2
    assert greedy["all"]["valid_json_pct"] == 50.0
    assert greedy["all"]["best_action_pct"] == 50.0
    assert greedy["all"]["success_pct"] == 50.0
    assert greedy["all"]["mean_physics_reward"] == pytest.approx(
        0.5 * (greedy["id"]["mean_physics_reward"] + greedy["ood"]["mean_physics_reward"])
    )
    assert "ci95" in greedy["all"]
    # Back-compat view stays populated (keyed by first seed, default 17).
    assert report["results_by_seed"]["17"]["id"]["escalation_f1_pct"] == 100.0
    summary_path = Path(report["summary_path"])
    assert summary_path.is_file()
    assert json.loads(summary_path.read_text(encoding="utf-8"))["summary_path"] == str(summary_path)


def test_cli_prints_a_json_summary_for_dry_run_predictions(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    eval_dir, predictions = _evaluation_fixture(tmp_path)

    result = main(
        [
            "--eval-dir",
            str(eval_dir),
            "--out-dir",
            str(tmp_path / "cli-report"),
            "--expected-count",
            "1",
            "--bootstrap-resamples",
            "50",
            "--dry-run-predictions",
            str(predictions),
        ]
    )

    assert result == 0
    rendered = json.loads(capsys.readouterr().out)
    assert rendered["results"][BASE_LABEL]["greedy"]["id"]["escalation_f1_pct"] == 100.0
    assert rendered["results"][BASE_LABEL]["greedy"]["all"]["count"] == 2
    assert "ci95" not in rendered["results"][BASE_LABEL]["greedy"]["id"]


def test_compare_base_seeded_repeats_and_paired_deltas(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eval_dir, _ = _evaluation_fixture(tmp_path)
    out_dir = tmp_path / "compare-report"
    calls: list[tuple[str, float, int]] = []

    class FakeGenerator:
        backend = "fake"

        def __init__(self, model_id: str, adapters: dict[str, str]) -> None:
            self.model_id = model_id
            self.adapters = adapters

        def generate(
            self,
            label: str,
            messages_by_id: dict[str, list[dict[str, str]]],
            *,
            temperature: float,
            seed: int,
            max_new_tokens: int,
            batch_size: int,
        ) -> dict[str, str]:
            del max_new_tokens, batch_size
            calls.append((label, temperature, seed))
            responses: dict[str, str] = {}
            for key in messages_by_id:
                if label == BASE_LABEL:
                    # Base escalates correctly on ID, fails JSON on OOD.
                    action = "give_up_escalate" if key.startswith("eval_id") else None
                else:
                    # Adapter solves both ID and OOD; varies slightly by seed for sampled stats.
                    action = (
                        "give_up_escalate"
                        if key.startswith("eval_id")
                        else ("retry" if seed != 29 else "wait_for_clear")
                    )
                responses[key] = (
                    json.dumps({"action": action, "params": {}, "reason": f"{label}-{seed}"})
                    if action is not None
                    else "malformed"
                )
            return responses

        def provenance(self) -> dict[str, Any]:
            return {"gpu_name": "fake-gpu"}

    monkeypatch.setattr(eval_unblocksim, "HFGenerator", FakeGenerator)
    args = build_parser().parse_args(
        [
            "--compare-base",
            "--adapters",
            "v3=/fake/v3-adapter",
            "--eval-dir",
            str(eval_dir),
            "--out-dir",
            str(out_dir),
            "--expected-count",
            "1",
            "--seeds",
            "17,29",
            "--temperature",
            "0.7",
            "--bootstrap-resamples",
            "50",
        ]
    )

    report = evaluate(args)

    assert report["provenance"]["labels"] == [BASE_LABEL, "v3"]
    assert report["provenance"]["seeds"] == [17, 29]
    assert report["provenance"]["repeats"] == 2
    assert report["provenance"]["include_greedy"] is True
    assert [p["name"] for p in report["passes"]] == ["greedy", "seed17", "seed29"]
    # Every (label, pass, split) ran and wrote per-pass prediction JSONLs.
    assert len(calls) == 2 * 3 * 2
    assert len(report["prediction_files"]) == 2 * 3 * 2
    assert all(Path(path).is_file() for path in report["prediction_files"])
    # Paired delta vs base on greedy pooled ALL: v3 gets 100% vs base 50% (+50 pp).
    greedy_delta = report["paired_vs_base"]["v3"]["greedy"]["all"]
    assert greedy_delta["best_action_pct"]["delta"] == pytest.approx(50.0)
    assert greedy_delta["valid_json_pct"]["delta"] == pytest.approx(50.0)
    assert greedy_delta["mean_physics_reward"]["delta"] == pytest.approx(0.5)
    # Sampled aggregate summarizes seed17 (100% OOD) and seed29 (0% OOD) -> mean 50%, std > 0.
    v3_sampled_ood = report["sampled_aggregate"]["v3"]["ood"]["best_action_pct"]
    assert v3_sampled_ood["n"] == 2
    assert v3_sampled_ood["mean"] == pytest.approx(50.0)
    assert v3_sampled_ood["min"] == pytest.approx(0.0)
    assert v3_sampled_ood["max"] == pytest.approx(100.0)
    assert v3_sampled_ood["std"] > 0.0


def test_build_messages_uses_canonical_system_prompt_and_suffix() -> None:
    expected_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "observed state" + PROMPT_SUFFIX},
    ]
    assert build_messages("observed state") == expected_messages


def test_eval_data_requires_physics_decisions(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="raw physics decision records"):
        load_eval_splits(eval_dir, expected_count=1)


def test_fallback_scoring_handles_near_optimal_acceptable_and_escalation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(eval_unblocksim, "_HARNESS", None)
    rewards = {action: 0.0 for action in ACTION_NAMES}
    rewards["retry"] = 1.0
    rewards["regrasp_offset"] = 0.96  # within near_optimal_eps=0.05
    rewards["re_approach_high"] = 0.92  # within acceptable_eps=0.10, unsafe
    decisions = [
        _decision("d1", split="id", gold_action="give_up_escalate", feasible=False),
        _decision(
            "d2",
            split="id",
            gold_action="retry",
            feasible=True,
            rewards=rewards,
            safety_violations={"re_approach_high"},
        ),
        _decision("d3", split="id", gold_action="retry", feasible=True, rewards=rewards),
    ]
    responses = {
        "d1": json.dumps({"action": "give_up_escalate", "params": {}, "reason": "unsafe"}),
        "d2": json.dumps({"action": "regrasp_offset", "params": {}, "reason": "close"}),
        "d3": "not valid json",
    }

    rows = score_rows(decisions, responses, near_optimal_eps=0.05, acceptable_eps=0.10)
    summary = summarize_rows(rows)
    metrics, _ = compute_metrics(
        decisions, responses, near_optimal_eps=0.05, acceptable_eps=0.10, bootstrap_resamples=50
    )

    assert summary["escalation_f1_pct"] == 100.0
    assert summary["false_escalation_rate"] == 0.0
    assert summary["valid_json_pct"] == pytest.approx(200.0 / 3.0)
    assert summary["best_action_pct"] == pytest.approx(100.0 / 3.0)
    assert summary["near_optimal_accuracy"] == pytest.approx(200.0 / 3.0)
    assert summary["acceptable_set_accuracy"] == pytest.approx(200.0 / 3.0)
    assert rows[1]["acceptable_set"] == ["regrasp_offset", "retry"]  # unsafe re_approach_high excluded
    assert rows[2]["reward"] == 0.0
    assert rows[2]["regret"] == 1.0
    assert metrics["metric_sources"]["near_optimal_accuracy"] == "fallback"
    assert metrics["ci95"]["best_action_pct"][0] <= metrics["ci95"]["best_action_pct"][1]
    paired = paired_bootstrap_delta([1.0, 1.0], [0.0, 1.0], resamples=50, seed=0)
    assert paired["delta"] == pytest.approx(0.5)
    assert paired["n"] == 2


def test_eval_harness_import_does_not_require_mujoco() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "unblocksim")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from unblocksim import ACTION_NAMES; import unblocksim.eval_harness; "
            "assert len(ACTION_NAMES) == 8 and 'mujoco' not in sys.modules",
        ],
        cwd=REPO_ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
