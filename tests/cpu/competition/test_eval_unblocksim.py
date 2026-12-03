"""CPU-only tests for the UnblockSim evaluation CLI and scorer path."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from scripts.competition.eval_unblocksim import (
    ACTION_NAMES,
    DEFAULT_MODEL,
    PROMPT_SUFFIX,
    SYSTEM_PROMPT,
    _metrics,
    _render_chat,
    build_parser,
    evaluate,
    load_eval_splits,
    main,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def _decision(decision_id: str, *, split: str, gold_action: str, feasible: bool) -> dict[str, Any]:
    rewards = {action: float(action == gold_action) for action in ACTION_NAMES}
    rollouts = {action: [{"success": action == gold_action, "safety_violation": False}] for action in ACTION_NAMES}
    return {
        "id": decision_id,
        "split": split,
        "metadata": {"family": "synthetic", "feasible": feasible},
        "counterfactuals": {
            "action_rewards": rewards,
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


def test_dry_run_scores_predictions_without_model_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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
            "--dry-run-predictions",
            str(predictions),
        ]
    )

    report = evaluate(args)

    assert report["model"] == DEFAULT_MODEL
    assert report["count_per_split"] == {"id": 1, "ood": 1}
    by_split = report["results_by_seed"]["17"]
    assert by_split["id"] == {
        "count": 1,
        "best_action_pct": 100.0,
        "success_pct": 100.0,
        "mean_physics_reward": 1.0,
        "escalation_precision_pct": 100.0,
        "escalation_recall_pct": 100.0,
        "escalation_f1_pct": 100.0,
        "safety_violation_pct": 0.0,
        "valid_json_pct": 100.0,
    }
    assert by_split["ood"]["valid_json_pct"] == 0.0
    assert by_split["ood"]["escalation_f1_pct"] == 0.0
    assert Path(report["summary_path"]).is_file()
    assert "summary_path" in json.loads(Path(report["summary_path"]).read_text(encoding="utf-8"))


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
            "--dry-run-predictions",
            str(predictions),
        ]
    )

    assert result == 0
    rendered = json.loads(capsys.readouterr().out)
    assert rendered["results_by_seed"]["17"]["id"]["escalation_f1_pct"] == 100.0


def test_chat_template_uses_canonical_system_prompt_and_suffix() -> None:
    class FakeTokenizer:
        def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
            assert kwargs == {"tokenize": False, "add_generation_prompt": True}
            assert messages == [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "observed state" + PROMPT_SUFFIX},
            ]
            return "rendered"

    assert _render_chat(FakeTokenizer(), "observed state") == "rendered"


def test_eval_data_requires_physics_decisions(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="raw physics decision records"):
        load_eval_splits(eval_dir, expected_count=1)


def test_metrics_report_escalation_f1() -> None:
    decision = _decision("d1", split="id", gold_action="give_up_escalate", feasible=False)
    response = {"d1": json.dumps({"action": "give_up_escalate", "params": {}, "reason": "unsafe"})}

    result = _metrics([decision], response)

    assert result["escalation_f1_pct"] == 100.0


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
