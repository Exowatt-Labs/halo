"""CPU-only tests for the bounded local Tree-CGC-DAPO/DiLoCo launch plan."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts.competition.repro_tree_diloco import (
    DEFAULT_RECIPE,
    REPO_ROOT,
    build_launch_plan,
    main,
)


def _write_dataset(path: Path, *, group_size: int = 8) -> Path:
    record: dict[str, Any] = {
        "prompt": "A bounded recovery scenario.",
        "completions": [json.dumps({"action": f"action-{index}"}) for index in range(group_size)],
        "rewards": [float(index) for index in range(group_size)],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return path


def test_build_launch_plan_is_bounded_and_writes_only_under_external_outdir(tmp_path: Path) -> None:
    dataset = _write_dataset(tmp_path / "train.jsonl")
    out_dir = tmp_path / "halo-out"

    plan = build_launch_plan(dataset, out_dir, num_workers=2, recipe_path=DEFAULT_RECIPE)

    assert plan["dataset_groups"] == 1
    assert plan["dataset_bytes"] == dataset.stat().st_size
    assert Path(plan["run_dir"]).is_relative_to(out_dir)
    assert not Path(plan["run_dir"]).exists()
    recipe = plan["training_config"]
    assert recipe["dataset"] == [str(dataset.resolve())]
    assert recipe["max_steps"] == 1
    assert recipe["tree_packing"] is True
    assert recipe.get("predictor_gather_lm_head", True) is True
    assert recipe["loss_type"] == "dapo"
    assert recipe["report_to"] == "none"
    assert recipe["eval_strategy"] == "no"
    assert recipe["save_strategy"] == "no"
    launch = plan["launcher_config"]
    assert launch["diloco"]["sync_every_steps"] == 1
    assert launch["diloco"]["aggregation"] == "nesterov_mean"
    assert "--seed={worker_id}" in launch["training_args"]
    assert "--report_to=none" in launch["training_args"]
    assert launch["env"]["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
    assert plan["command"][1:3] == ["-m", "halo.distributed.diloco_local"]


def test_dataset_requires_eight_completions(tmp_path: Path) -> None:
    dataset = _write_dataset(tmp_path / "bad.jsonl", group_size=4)

    with pytest.raises(ValueError, match="group of 8 completions"):
        build_launch_plan(dataset, tmp_path / "output")


def test_output_dir_inside_repo_is_rejected(tmp_path: Path) -> None:
    dataset = _write_dataset(tmp_path / "train.jsonl")

    with pytest.raises(ValueError, match="outside the repository"):
        build_launch_plan(dataset, REPO_ROOT / "tmp-smoke-output")


def test_dry_run_validates_and_prints_plan_without_creating_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = _write_dataset(tmp_path / "train.jsonl")
    out_dir = tmp_path / "external"

    result = main(["--dataset", str(dataset), "--out-dir", str(out_dir), "--dry-run"])

    assert result == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["plan"]["dataset_groups"] == 1
    assert printed["tree_cgc_dapo_config"]["max_steps"] == 1
    assert printed["local_diloco_config"]["diloco"]["sync_every_steps"] == 1
    assert not out_dir.exists()


def test_recipe_is_valid_yaml_and_one_step() -> None:
    recipe = yaml.safe_load(DEFAULT_RECIPE.read_text(encoding="utf-8"))

    assert recipe["model_name_or_path"] == "mistralai/Ministral-3-8B-Instruct-2512-BF16"
    assert recipe["tree_packing"] is True
    assert recipe["cgc_margin_weight"] > 0
    assert recipe["max_steps"] == 1
    assert recipe.get("report_to", "none") == "none"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
