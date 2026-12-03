"""Build ~480 general-capability replay prompts and optionally interleave them into the UnblockSim GRPO data.

Sources are train splits only and strictly disjoint from ``eval_general.py``'s test material:
``HuggingFaceH4/ultrachat_200k`` ``train_sft`` (first user turns), ``openai/gsm8k`` ``main`` ``train`` (GSM8K eval uses
``test``) and the head of ``glaiveai/glaive-function-calling-v2`` ``train`` (rows < 20000; the eval's held-out
slice starts at 100000). The output rows (``id``, ``source``, ``messages``) feed the launcher's ``sample`` job,
which adds a base-model greedy ``completion`` per row.

``--merge-with-unblocksim`` then writes a mixed offline GRPO file: every UnblockSim prompt becomes the exact
system/user message list used in training (so the YAML must set ``system_prompt: null`` and ``prompt_suffix: ""``;
the HF Jobs ``train`` driver does this automatically for message-list data) and each replay row becomes a size-1
group (``rewards: [0.0]``). Size-1 groups carry zero GRPO advantage: they act through the KL anchor (``kl_beta``)
toward the base model on general prompts, so keep ``drop_degenerate_groups`` false.

    python scripts/competition/build_replay_dataset.py --out replay_prompts.jsonl
    python scripts/competition/build_replay_dataset.py --merge-with-unblocksim train_offline_grpo.jsonl \\
        --replay-completions replay_completions.jsonl --out train_offline_grpo_replay.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
for _path in (SCRIPT_DIR, REPO_ROOT, REPO_ROOT / "unblocksim"):
    if _path.is_dir() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from eval_general import GLAIVE_HELDOUT_OFFSET, _glaive_case, _tool_system_from, fetch_rows  # noqa: E402
from eval_unblocksim import build_messages  # noqa: E402

GLAIVE_REPLAY_LIMIT = 20_000
GSM8K_SUFFIX = (
    "\n\nSolve the problem step by step, then write the final answer on the last line as 'Final answer: <number>'."
)


def _pick(rows: list[dict[str, Any]], count: int, seed: str) -> list[tuple[int, dict[str, Any]]]:
    indexed = list(enumerate(rows))
    random.Random(seed).shuffle(indexed)
    return indexed[:count]


def build_prompts(args: argparse.Namespace) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    ultrachat = fetch_rows(
        "HuggingFaceH4/ultrachat_200k",
        "default",
        "train_sft",
        0,
        args.pool,
        source=args.data_source,
        cache_dir=args.cache_dir,
    )
    usable = [
        row for row in ultrachat if row.get("messages") and len(str(row["messages"][0].get("content", ""))) <= 2000
    ]
    for index, row in _pick(usable, args.ultrachat, f"ultrachat-{args.seed}"):
        out.append({"id": f"replay-ultrachat-{index}", "source": "ultrachat_200k/train_sft",
                    "messages": [{"role": "user", "content": row["messages"][0]["content"]}]})  # fmt: skip
    gsm8k = fetch_rows(
        "openai/gsm8k", "main", "train", 0, args.pool, source=args.data_source, cache_dir=args.cache_dir
    )
    for index, row in _pick(gsm8k, args.gsm8k, f"gsm8k-{args.seed}"):
        out.append({"id": f"replay-gsm8k-{index}", "source": "gsm8k/main/train",
                    "messages": [{"role": "user", "content": row["question"].strip() + GSM8K_SUFFIX}]})  # fmt: skip
    glaive_rows = fetch_rows("glaiveai/glaive-function-calling-v2", "default", "train", 0, min(args.pool, GLAIVE_REPLAY_LIMIT),
                             source="server", cache_dir=args.cache_dir)  # fmt: skip
    cases = [(index, case) for index, case in ((i, _glaive_case(row)) for i, row in enumerate(glaive_rows)) if case]
    for _, (position, parsed) in _pick(cases, args.glaive, f"glaive-{args.seed}"):
        if position >= GLAIVE_HELDOUT_OFFSET:
            raise ValueError("Replay glaive rows must stay below the eval's held-out offset.")
        out.append({"id": f"replay-glaive-{position}", "source": "glaive-function-calling-v2/train-head",
                    "messages": [{"role": "system", "content": _tool_system_from(parsed["tools"])},
                                 {"role": "user", "content": parsed["question"]}]})  # fmt: skip
    return out


def merge(args: argparse.Namespace) -> dict[str, Any]:
    groups = [
        json.loads(line)
        for line in args.merge_with_unblocksim.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    replay = [
        json.loads(line) for line in args.replay_completions.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    replay = [row for row in replay if isinstance(row.get("completion"), str) and row["completion"].strip()]
    if not groups or not replay:
        raise ValueError("Both the UnblockSim groups and the replay completions must be non-empty.")
    template = groups[0].get("metadata") or {}

    def replay_metadata(row: dict[str, Any]) -> dict[str, Any]:
        values = {"decision_id": row["id"], "split": "replay", "task_family": row.get("source", "replay"), "seed": 0,
                  "group_size": 1, "reward_source": "replay:base-greedy", "replay": True}  # fmt: skip
        for key, value in template.items():
            if key not in values:
                values[key] = (
                    [type(value[0])()]
                    if isinstance(value, list) and value
                    else (type(value)() if value is not None else None)
                )
        return values

    def unblocksim_row(row: dict[str, Any]) -> dict[str, Any]:
        prompt = row["prompt"] if isinstance(row["prompt"], list) else build_messages(row["prompt"])
        return {**row, "prompt": prompt, "metadata": {**(row.get("metadata") or {}), "replay": False}}

    every = max(1, len(groups) // len(replay))
    out_rows, pending = [], list(replay)
    for index, group in enumerate(groups):
        out_rows.append(unblocksim_row(group))
        if pending and (index + 1) % every == 0:
            row = pending.pop(0)
            out_rows.append(
                {
                    "prompt": row["messages"],
                    "completions": [row["completion"]],
                    "rewards": [0.0],
                    "metadata": replay_metadata(row),
                }
            )
    for row in pending:
        out_rows.append(
            {
                "prompt": row["messages"],
                "completions": [row["completion"]],
                "rewards": [0.0],
                "metadata": replay_metadata(row),
            }
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in out_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"out": str(args.out), "unblocksim_groups": len(groups), "replay_groups": len(replay), "rows": len(out_rows),
            "notes": "Set system_prompt: null and prompt_suffix: '' (the HF Jobs train driver does); keep drop_degenerate_groups false."}  # fmt: skip


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ultrachat", type=int, default=240)
    parser.add_argument("--gsm8k", type=int, default=160)
    parser.add_argument("--glaive", type=int, default=80)
    parser.add_argument(
        "--pool", type=int, default=2000, help="Rows read from the head of each source before sampling."
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--data-source", choices=("auto", "datasets", "server"), default="auto")
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/replay-data-cache"))
    parser.add_argument("--merge-with-unblocksim", type=Path, help="train_offline_grpo.jsonl to interleave into.")
    parser.add_argument("--replay-completions", type=Path, help="replay_completions.jsonl from the sample job.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.merge_with_unblocksim:
            if not args.replay_completions:
                raise ValueError("--merge-with-unblocksim needs --replay-completions.")
            print(json.dumps(merge(args), indent=2))
            return 0
        rows = build_prompts(args)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
        counts: dict[str, int] = {}
        for row in rows:
            counts[row["source"]] = counts.get(row["source"], 0) + 1
        print(json.dumps({"out": str(args.out), "rows": len(rows), "by_source": counts, "sha256": digest}, indent=2))
    except (OSError, KeyError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
