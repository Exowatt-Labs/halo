#!/usr/bin/env python3
"""Detect prompt leakage between UnblockSim training data and every evaluation split.

Two prompts collide when they are byte-identical (``exact``) or identical after every number is rounded to
``--decimals`` places and whitespace is collapsed (``near``, numeric-rounded near-duplicates). The check runs
train vs ``eval_id``, ``eval_ood_dev`` and ``eval_ood`` and also reports duplicates *within* train.

Exit status is non-zero when any train/eval overlap is found (within-train duplicates are reported only).

Usage::

    python scripts/competition/check_overlap.py --data-dir path/to/unblocksim_data [--decimals 2] [--out report.json]

Each split file is a JSONL of rows with a string ``prompt`` (``train_offline_grpo.jsonl``, ``eval_id.jsonl``,
``eval_ood_dev.jsonl``, ``eval_ood.jsonl``); missing eval files are skipped with a note.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
WHITESPACE = re.compile(r"\s+")
TRAIN_FILE = "train_offline_grpo.jsonl"
EVAL_FILES = {"eval_id": "eval_id.jsonl", "eval_ood_dev": "eval_ood_dev.jsonl", "eval_ood": "eval_ood.jsonl"}


def normalize(prompt: str, decimals: int) -> str:
    """Round every number to ``decimals`` places (with -0 folded to 0) and collapse whitespace."""

    def _round(match: re.Match[str]) -> str:
        value = round(float(match.group(0)), decimals)
        if value == 0:
            value = 0.0
        return f"{value:.{decimals}f}"

    return WHITESPACE.sub(" ", NUMBER.sub(_round, prompt)).strip()


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_prompts(path: Path) -> list[tuple[str, str]]:
    """``(row_id, prompt)`` pairs; the id is ``metadata.decision_id`` when present, else the line number."""
    rows = []
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            prompt = record.get("prompt")
            if not isinstance(prompt, str):
                raise ValueError(f"{path}:{number} has no string prompt.")
            metadata = record.get("metadata") or {}
            rows.append((str(metadata.get("decision_id", f"{path.name}:{number}")), prompt))
    return rows


def _index(rows: list[tuple[str, str]], decimals: int) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    exact: dict[str, list[str]] = defaultdict(list)
    near: dict[str, list[str]] = defaultdict(list)
    for row_id, prompt in rows:
        exact[_digest(prompt)].append(row_id)
        near[_digest(normalize(prompt, decimals))].append(row_id)
    return exact, near


def compare(train: list[tuple[str, str]], other: list[tuple[str, str]], decimals: int, limit: int = 20) -> dict[str, Any]:
    train_exact, train_near = _index(train, decimals)
    exact_hits, near_hits = [], []
    for row_id, prompt in other:
        exact_key = _digest(prompt)
        near_key = _digest(normalize(prompt, decimals))
        if exact_key in train_exact:
            exact_hits.append({"eval_id": row_id, "train_ids": train_exact[exact_key][:5]})
        elif near_key in train_near:
            near_hits.append({"eval_id": row_id, "train_ids": train_near[near_key][:5]})
    return {
        "eval_rows": len(other),
        "exact_overlaps": len(exact_hits),
        "near_overlaps": len(near_hits),
        "examples": (exact_hits + near_hits)[:limit],
    }


def within(rows: list[tuple[str, str]], decimals: int, limit: int = 20) -> dict[str, Any]:
    exact, near = _index(rows, decimals)
    exact_groups = [ids for ids in exact.values() if len(ids) > 1]
    near_groups = [ids for ids in near.values() if len(ids) > 1]
    return {
        "rows": len(rows),
        "exact_duplicate_rows": sum(len(ids) - 1 for ids in exact_groups),
        "near_duplicate_rows": sum(len(ids) - 1 for ids in near_groups),
        "examples": near_groups[:limit],
    }


def check(data_dir: Path, decimals: int) -> dict[str, Any]:
    train_path = data_dir / TRAIN_FILE
    if not train_path.is_file():
        raise FileNotFoundError(f"Missing {train_path}.")
    train = load_prompts(train_path)
    report: dict[str, Any] = {"data_dir": str(data_dir), "decimals": decimals, "train_rows": len(train), "splits": {}, "skipped": []}
    for split, name in EVAL_FILES.items():
        path = data_dir / name
        if not path.is_file():
            report["skipped"].append(name)
            continue
        report["splits"][split] = compare(train, load_prompts(path), decimals)
    report["within_train"] = within(train, decimals)
    report["train_eval_overlaps"] = sum(item["exact_overlaps"] + item["near_overlaps"] for item in report["splits"].values())
    report["ok"] = report["train_eval_overlaps"] == 0
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with train_offline_grpo.jsonl and eval_*.jsonl.")
    parser.add_argument("--decimals", type=int, default=2, help="Rounding for numeric near-duplicate detection.")
    parser.add_argument("--out", type=Path, help="Optional JSON report path.")
    args = parser.parse_args(argv)
    report = check(args.data_dir, args.decimals)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)  # noqa: T201 -- CLI report.
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
