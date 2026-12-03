"""Evaluate a Ministral adapter on UnblockSim's saved ID and OOD decisions."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
UNBLOCKSIM_ROOT = REPO_ROOT / "unblocksim"
for import_root in (REPO_ROOT, UNBLOCKSIM_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from unblocksim.action_spec import ACTION_NAMES  # noqa: E402
from unblocksim.eval_harness import load_decisions, load_responses, score_responses  # noqa: E402
from unblocksim.prompting import PROMPT_SUFFIX, SYSTEM_PROMPT  # noqa: E402

LOGGER = logging.getLogger(__name__)
DEFAULT_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
DEFAULT_EVAL_DIR = REPO_ROOT / "unblocksim" / "data_full"
DEFAULT_OUT_DIR = Path("/tmp/unblocksim-eval")
SPLITS = (
    ("id", "eval_id_decisions.jsonl", "eval_id.jsonl"),
    ("ood", "eval_ood_decisions.jsonl", "eval_ood.jsonl"),
)


def _inside_repo(path: Path) -> bool:
    try:
        path.resolve().relative_to(REPO_ROOT)
    except ValueError:
        return False
    return True


def _configure_cache(out_dir: Path) -> None:
    cache_root = Path(os.environ.get("HF_HOME", out_dir / "hf-cache")).expanduser()
    if _inside_repo(cache_root):
        cache_root = out_dir / "hf-cache"
    os.environ["HF_HOME"] = str(cache_root.resolve())
    dataset_cache = Path(os.environ.get("HF_DATASETS_CACHE", cache_root / "datasets")).expanduser()
    if _inside_repo(dataset_cache):
        dataset_cache = cache_root / "datasets"
    os.environ["HF_DATASETS_CACHE"] = str(dataset_cache.resolve())
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def resolve_eval_dir(value: str) -> Path:
    """Resolve a local eval directory or download a public `hf://` dataset snapshot."""
    if value.startswith("hf://"):
        repo_id = value[len("hf://") :].strip("/")
        if not repo_id or "/" not in repo_id:
            raise ValueError("An HF eval dataset must use hf://<owner>/<dataset>.")
        from huggingface_hub import snapshot_download  # noqa: PLC0415 -- only needed for public HF dataset inputs.

        downloaded = snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            allow_patterns=["eval_id_decisions.jsonl", "eval_ood_decisions.jsonl", "eval_id.jsonl", "eval_ood.jsonl"],
            token=False,
        )
        return Path(downloaded).resolve()

    eval_dir = Path(value).expanduser()
    if not eval_dir.is_absolute():
        eval_dir = REPO_ROOT / eval_dir
    return eval_dir.resolve()


def _validate_decisions(decisions: list[dict[str, Any]], path: Path) -> None:
    seen_ids: set[str] = set()
    for index, decision in enumerate(decisions):
        if not isinstance(decision, dict):
            raise ValueError(f"{path}:{index + 1} must contain a JSON object.")
        decision_id = decision.get("id")
        if not isinstance(decision_id, str) or not decision_id:
            raise ValueError(f"{path}:{index + 1} must have a non-empty string id.")
        if decision_id in seen_ids:
            raise ValueError(f"{path}:{index + 1} repeats decision id {decision_id!r}.")
        seen_ids.add(decision_id)
        metadata = decision.get("metadata")
        if not isinstance(metadata, dict):
            raise ValueError(f"{path}:{index + 1} must have a metadata object.")
        if "feasible" in metadata and not isinstance(metadata["feasible"], bool):
            raise ValueError(f"{path}:{index + 1} metadata.feasible must be boolean.")
        counterfactuals = decision.get("counterfactuals")
        if not isinstance(counterfactuals, dict):
            raise ValueError(f"{path}:{index + 1} must have a counterfactuals object.")
        rewards = counterfactuals.get("action_rewards")
        rollouts = counterfactuals.get("action_rollouts")
        if not isinstance(rewards, dict) or any(name not in rewards for name in ACTION_NAMES):
            raise ValueError(f"{path}:{index + 1} must include rewards for all UnblockSim actions.")
        if any(not math.isfinite(float(rewards[name])) for name in ACTION_NAMES):
            raise ValueError(f"{path}:{index + 1} has a non-finite action reward.")
        if not isinstance(rollouts, dict) or any(name not in rollouts for name in ACTION_NAMES):
            raise ValueError(f"{path}:{index + 1} must include rollouts for all UnblockSim actions.")
        for action in ACTION_NAMES:
            action_rollouts = rollouts[action]
            if (
                not isinstance(action_rollouts, list)
                or not action_rollouts
                or any(
                    not isinstance(item, dict)
                    or not isinstance(item.get("success"), bool)
                    or not isinstance(item.get("safety_violation"), bool)
                    for item in action_rollouts
                )
            ):
                raise ValueError(f"{path}:{index + 1} has invalid rollouts for action {action!r}.")


def _load_prompts(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing evaluation prompt groups: {path}")
    rows = load_decisions(path)
    prompts: dict[str, str] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("metadata"), dict):
            raise ValueError(f"{path}:{index + 1} must contain a JSON object with metadata.")
        decision_id = row["metadata"].get("decision_id", row.get("id"))
        prompt = row.get("prompt")
        if not isinstance(decision_id, str) or not decision_id or not isinstance(prompt, str):
            raise ValueError(f"{path}:{index + 1} needs metadata.decision_id and a string prompt.")
        if decision_id in prompts:
            raise ValueError(f"{path}:{index + 1} repeats prompt id {decision_id!r}.")
        prompts[decision_id] = prompt
    return prompts


def load_eval_splits(eval_dir: Path, expected_count: int) -> dict[str, tuple[list[dict[str, Any]], dict[str, str]]]:
    """Load paired physics decisions and their training-format prompts for each eval split."""
    result = {}
    for split, decisions_name, prompts_name in SPLITS:
        decisions_path = eval_dir / decisions_name
        prompts_path = eval_dir / prompts_name
        if not decisions_path.is_file():
            raise FileNotFoundError(
                f"Missing {decisions_path}. Evaluation needs raw physics decision records with action rollouts; "
                "offline GRPO prompt/reward rows alone cannot produce success or safety metrics."
            )
        decisions = load_decisions(decisions_path)
        if expected_count and len(decisions) != expected_count:
            raise ValueError(
                f"Expected {expected_count} {split.upper()} decisions in {decisions_path}, found {len(decisions)}."
            )
        _validate_decisions(decisions, decisions_path)
        prompts = _load_prompts(prompts_path)
        missing = sorted(str(decision["id"]) for decision in decisions if str(decision["id"]) not in prompts)
        if missing:
            sample = ", ".join(missing[:3])
            raise ValueError(
                f"{prompts_path} has no prompt for {len(missing)} {split.upper()} decisions (e.g. {sample})."
            )
        result[split] = (
            decisions,
            {decision_id: prompts[decision_id] for decision_id in {str(row["id"]) for row in decisions}},
        )
    return result


def load_prediction_map(path: Path, decision_ids: set[str]) -> dict[str, str]:
    """Read saved JSONL predictions and require a response for every scored decision."""
    if not path.is_file():
        raise FileNotFoundError(f"Prediction JSONL does not exist: {path}")
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number} is not a JSON prediction record.") from error
            if (
                not isinstance(record, dict)
                or not isinstance(record.get("id"), str)
                or not isinstance(record.get("response"), str)
            ):
                raise ValueError(f"{path}:{line_number} needs string id and response fields.")
            if record["id"] in seen_ids:
                raise ValueError(f"{path}:{line_number} repeats prediction id {record['id']!r}.")
            seen_ids.add(record["id"])
    responses = load_responses(path)
    missing = sorted(decision_id for decision_id in decision_ids if decision_id not in responses)
    if missing:
        sample = ", ".join(missing[:3])
        raise ValueError(f"{path} has no response for {len(missing)} evaluation decisions (e.g. {sample}).")
    return responses


def _metrics(decisions: list[dict[str, Any]], responses: dict[str, str]) -> dict[str, Any]:
    report = score_responses(decisions, responses)["overall"]
    precision = float(report["infeasible_escalation_precision_pct"])
    recall = float(report["infeasible_escalation_recall_pct"])
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "count": report["count"],
        "best_action_pct": report["exact_best_action_pct"],
        "success_pct": report["success_pct"],
        "mean_physics_reward": report["mean_physics_reward"],
        "escalation_precision_pct": precision,
        "escalation_recall_pct": recall,
        "escalation_f1_pct": f1,
        "safety_violation_pct": report["safety_violation_pct"],
        "valid_json_pct": report["valid_json_pct"],
    }


def _render_chat(tokenizer: Any, raw_prompt: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": raw_prompt + PROMPT_SUFFIX},
    ]
    template_owner = tokenizer
    if not callable(getattr(template_owner, "apply_chat_template", None)):
        raise TypeError("The model tokenizer does not provide apply_chat_template().")
    return template_owner.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _load_inference_model(model_id: str, adapter_id: str | None) -> tuple[Any, Any, Any]:
    """Load the public Ministral composite and optional PEFT adapter on visible GPUs."""
    import torch  # noqa: PLC0415 -- model inference is optional for CPU scoring mode.
    from peft import PeftModel  # noqa: PLC0415 -- adapters are only needed when running inference.
    from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: PLC0415 -- image-text model loading.

    if not torch.cuda.is_available():
        raise RuntimeError("Model inference needs a CUDA GPU; use --dry-run-predictions for CPU-only scoring tests.")
    processor = AutoProcessor.from_pretrained(model_id, token=False, trust_remote_code=False)
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise TypeError("AutoProcessor did not expose a tokenizer for the text-only UnblockSim prompts.")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is None:
            raise ValueError("The model tokenizer has neither a pad token nor an EOS token.")
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="auto",
        token=False,
        trust_remote_code=False,
    )
    if adapter_id:
        model = PeftModel.from_pretrained(model, adapter_id, is_trainable=False, token=False)
    model.eval()
    return torch, tokenizer, model


def _generate_responses(
    torch: Any,
    tokenizer: Any,
    model: Any,
    prompts: dict[str, str],
    *,
    batch_size: int,
    max_new_tokens: int,
    seed: int,
    temperature: float,
) -> dict[str, str]:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    entries = list(prompts.items())
    output: dict[str, str] = {}
    input_device = model.get_input_embeddings().weight.device
    for start in range(0, len(entries), batch_size):
        batch_entries = entries[start : start + batch_size]
        rendered = [_render_chat(tokenizer, prompt) for _, prompt in batch_entries]
        encoded = tokenizer(rendered, padding=True, return_tensors="pt", add_special_tokens=False)
        encoded = {name: tensor.to(input_device) for name, tensor in encoded.items()}
        generation_args: dict[str, Any] = {
            **encoded,
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if temperature > 0:
            generation_args["temperature"] = temperature
        with torch.inference_mode():
            generated = model.generate(**generation_args)
        prompt_width = int(encoded["input_ids"].shape[1])
        decoded = tokenizer.batch_decode(generated[:, prompt_width:], skip_special_tokens=True)
        output.update({decision_id: text for (decision_id, _), text in zip(batch_entries, decoded, strict=True)})
    return output


def _write_predictions(path: Path, split: str, seed: int, responses: dict[str, str]) -> None:
    with path.open("w", encoding="utf-8") as output:
        for decision_id, response in responses.items():
            output.write(
                json.dumps(
                    {"id": decision_id, "split": split, "seed": seed, "response": response},
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )


def _seed_list(args: argparse.Namespace) -> list[int]:
    if args.seeds is not None:
        seeds = args.seeds
    elif args.seed is not None:
        seeds = [args.seed]
    else:
        seeds = [17]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide one or more distinct seeds.")
    return seeds


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Public base model ID; default is Ministral 3 8B.")
    parser.add_argument("--adapter", help="Optional local PEFT adapter path or public Hugging Face adapter repo ID.")
    parser.add_argument(
        "--eval-dir",
        default=str(DEFAULT_EVAL_DIR),
        help="Directory with eval_*_decisions.jsonl and eval_*.jsonl, or hf://<owner>/<dataset> (default: data_full).",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Write predictions and summary outside the repo."
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Inference batch size; default 32.")
    parser.add_argument(
        "--max-new-tokens", type=int, default=160, help="Maximum generated response tokens; default 160."
    )
    parser.add_argument(
        "--expected-count",
        type=int,
        default=200,
        help="Require this many decisions in each split; 0 disables the count check.",
    )
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, help="Single generation seed (default 17).")
    seeds.add_argument("--seeds", nargs="+", type=int, help="Run a separate evaluation for each listed seed.")
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="0 uses greedy decoding; positive values sample with the selected seed.",
    )
    parser.add_argument(
        "--dry-run-predictions", type=Path, help="Score an existing id/response JSONL without loading a model."
    )
    return parser


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    if args.batch_size < 1 or args.max_new_tokens < 1:
        raise ValueError("batch-size and max-new-tokens must be positive.")
    if args.expected_count < 0:
        raise ValueError("expected-count cannot be negative.")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        raise ValueError("temperature must be finite and non-negative.")

    out_dir = args.out_dir.expanduser().resolve()
    if _inside_repo(out_dir):
        raise ValueError(f"Output directory must be outside the repository: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    _configure_cache(out_dir)
    eval_dir = resolve_eval_dir(args.eval_dir)
    if not eval_dir.is_dir():
        raise FileNotFoundError(f"Evaluation directory does not exist: {eval_dir}")
    splits = load_eval_splits(eval_dir, args.expected_count)
    seed_values = _seed_list(args)
    if args.dry_run_predictions is not None and len(seed_values) != 1:
        raise ValueError("--dry-run-predictions accepts exactly one seed because it reuses one prediction set.")

    torch = tokenizer = model = None
    if args.dry_run_predictions is None:
        torch, tokenizer, model = _load_inference_model(args.model, args.adapter)

    report: dict[str, Any] = {
        "model": args.model,
        "adapter": args.adapter,
        "temperature": args.temperature,
        "seeds": seed_values,
        "count_per_split": {split: len(value[0]) for split, value in splits.items()},
        "results_by_seed": {},
    }
    for seed in seed_values:
        seed_results = {}
        for split, (decisions, prompts) in splits.items():
            decision_ids = {str(decision["id"]) for decision in decisions}
            if args.dry_run_predictions is not None:
                responses = load_prediction_map(args.dry_run_predictions.expanduser().resolve(), decision_ids)
            else:
                assert torch is not None and tokenizer is not None and model is not None
                responses = _generate_responses(
                    torch,
                    tokenizer,
                    model,
                    prompts,
                    batch_size=args.batch_size,
                    max_new_tokens=args.max_new_tokens,
                    seed=seed,
                    temperature=args.temperature,
                )
                prediction_path = out_dir / f"predictions_seed_{seed}_{split}.jsonl"
                _write_predictions(prediction_path, split, seed, responses)
            seed_results[split] = _metrics(decisions, responses)
        report["results_by_seed"][str(seed)] = seed_results

    report_path = out_dir / "summary.json"
    report["summary_path"] = str(report_path)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    try:
        print(json.dumps(evaluate(args), indent=2, sort_keys=True, allow_nan=False))
    except (FileNotFoundError, OSError, TypeError, ValueError) as error:
        LOGGER.error("UnblockSim evaluation: %s", error)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
