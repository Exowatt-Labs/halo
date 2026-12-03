"""Evaluate Ministral (base and/or PEFT adapters) on UnblockSim's saved ID, OOD-dev and OOD decisions.

One GPU process loads the base model once, attaches every adapter under its own name, and evaluates the base model
through ``model.disable_adapter()``: no second load. Each label runs an optional greedy pass plus ``--repeats``
sampled passes (one per seed). Every pass writes full per-scenario predictions
(``predictions_<label>_<split>_<pass>.jsonl``) and the run writes one ``summary.json`` with metrics, 95% bootstrap
CIs, pooled ``all`` (ID + OOD) metrics, paired deltas against the base model and reproducibility provenance.

The script runs without the ``unblocksim`` package (for example from a downloaded HF dataset bundle on an unmodified
Halo checkout): the action vocabulary, prompts, parser and scoring fall back to vendored copies below. When the
package's ``eval_harness`` is importable and reports the V3 fields (invalid JSON counted in every denominator,
``near_optimal_accuracy`` and friends), those values take precedence; an older harness is ignored for the fields
whose denominators it computes differently.

Examples::

    # base vs V3 adapter, greedy + 3 sampled repeats, on the GPU
    python scripts/competition/eval_unblocksim.py --compare-base --adapters v3=/outputs/runs/v3/final_adapter \\
        --eval-dir /outputs/data/v3 --out-dir /outputs/evals/v3

    # same through a vLLM OpenAI endpoint serving base + LoRA module "v3"
    python scripts/competition/eval_unblocksim.py --vllm-url http://127.0.0.1:8000 --compare-base \\
        --adapters v3=v3 --eval-dir hf://<owner>/<dataset> --out-dir /tmp/eval-v3

    # CPU-only: re-score saved predictions
    python scripts/competition/eval_unblocksim.py --dry-run-predictions preds.jsonl --repeats 0
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import math
import os
import platform
import random
import re
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
UNBLOCKSIM_ROOT = REPO_ROOT / "unblocksim"
for import_root in (REPO_ROOT, UNBLOCKSIM_ROOT):
    if import_root.is_dir() and str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------------------------------------------
# Vendored UnblockSim contract (used when the unblocksim package is absent). Kept byte-identical to the package.
# ---------------------------------------------------------------------------------------------------------------------
_VENDORED_ACTION_NAMES = (
    "retry",
    "regrasp_offset",
    "re_approach_high",
    "push_clear_obstacle",
    "reduce_speed_compliant",
    "re_plan_alternate",
    "wait_for_clear",
    "give_up_escalate",
)
_VENDORED_SYSTEM_PROMPT = (
    "You choose a bounded robotic recovery action from measured telemetry. Return exactly one JSON object with action, "
    "params, and reason. No markdown or outside text."
)
_VENDORED_PROMPT_SUFFIX = "\nReturn only the required JSON object. Do not include analysis or markdown."
_FENCE_PATTERN = re.compile(r"\A```(?:json)?\s*(.*?)\s*```\s*\Z", re.DOTALL | re.IGNORECASE)

try:
    from unblocksim import eval_harness as _HARNESS  # noqa: E402
    from unblocksim.action_spec import ACTION_NAMES  # noqa: E402
    from unblocksim.prompting import PROMPT_SUFFIX, SYSTEM_PROMPT  # noqa: E402

    CONTRACT_SOURCE = "unblocksim"
except ImportError:  # pragma: no cover - exercised on unmodified Halo checkouts
    _HARNESS = None
    ACTION_NAMES = _VENDORED_ACTION_NAMES
    SYSTEM_PROMPT = _VENDORED_SYSTEM_PROMPT
    PROMPT_SUFFIX = _VENDORED_PROMPT_SUFFIX
    CONTRACT_SOURCE = "vendored"

DEFAULT_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
DEFAULT_EVAL_DIR = REPO_ROOT / "unblocksim" / "data_full"
DEFAULT_OUT_DIR = Path("/tmp/unblocksim-eval")
DEFAULT_SEEDS = (17, 29, 41)
BASE_LABEL = "base"
# (split, decisions file, prompts file, required, pooled into "all")
SPLITS = (
    ("id", "eval_id_decisions.jsonl", "eval_id.jsonl", True, True),
    ("ood_dev", "eval_ood_dev_decisions.jsonl", "eval_ood_dev.jsonl", False, False),
    ("ood", "eval_ood_decisions.jsonl", "eval_ood.jsonl", True, True),
)
EVAL_FILE_PATTERNS = [name for _, decisions, prompts, _, _ in SPLITS for name in (decisions, prompts)]
CI_METRICS = (
    "best_action_pct",
    "near_optimal_accuracy",
    "acceptable_set_accuracy",
    "success_pct",
    "mean_physics_reward",
    "mean_regret",
    "normalized_score",
    "safety_violation_pct",
    "false_escalation_rate",
    "valid_json_pct",
)
# Fields the V3 harness computes with invalid JSON in every denominator; an older harness computes some of them over
# valid rows only, so only a harness that reports near_optimal_accuracy is trusted for them.
HARNESS_V3_FIELDS = {
    "count": "count",
    "valid_json_pct": "valid_json_pct",
    "best_action_pct": "exact_best_action_pct",
    "success_pct": "success_pct",
    "mean_physics_reward": "mean_physics_reward",
    "safety_violation_pct": "safety_violation_pct",
    "escalation_precision_pct": "infeasible_escalation_precision_pct",
    "escalation_recall_pct": "infeasible_escalation_recall_pct",
    "near_optimal_accuracy": "near_optimal_accuracy",
    "acceptable_set_accuracy": "acceptable_set_accuracy",
    "mean_regret": "mean_regret",
    "normalized_score": "normalized_score",
    "false_escalation_rate": "false_escalation_rate",
}


def parse_response(text: str) -> dict[str, Any] | None:
    """Extract the first complete action JSON object, accepting one optional full code fence."""
    if _HARNESS is not None and callable(getattr(_HARNESS, "parse_response", None)):
        return _HARNESS.parse_response(text)
    source = str(text).strip()
    fenced = _FENCE_PATTERN.fullmatch(source)
    if fenced:
        source = fenced.group(1).strip()
    decoder = json.JSONDecoder()
    for index, character in enumerate(source):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(source[index:])
        except json.JSONDecodeError:
            continue
        if not isinstance(value, dict):
            return None
        action, params, reason = value.get("action"), value.get("params"), value.get("reason")
        if action not in ACTION_NAMES or not isinstance(params, dict) or not isinstance(reason, str):
            return None
        return {"action": action, "params": params, "reason": reason}
    return None


def build_messages(raw_prompt: str) -> list[dict[str, str]]:
    """The exact system/user turns used in training and evaluation."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": raw_prompt + PROMPT_SUFFIX},
    ]


def load_jsonl(path: Path) -> list[Any]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def load_responses(path: Path) -> dict[str, str]:
    """Read ``{"id", "response"}`` JSONL rows (raw lines keyed by index when they are not JSON records)."""
    responses: dict[str, str] = {}
    with path.open(encoding="utf-8") as source:
        for index, line in enumerate(source):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                responses[str(index)] = line
                continue
            if isinstance(record, dict) and "id" in record and "response" in record:
                responses[str(record["id"])] = str(record["response"])
            else:
                responses[str(index)] = line
    return responses


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------------------------------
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
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def resolve_eval_dir(value: str) -> Path:
    """Resolve a local eval directory or download a public ``hf://<owner>/<dataset>`` snapshot."""
    if value.startswith("hf://"):
        repo_id = value[len("hf://") :].strip("/")
        if repo_id.startswith("datasets/"):
            repo_id = repo_id[len("datasets/") :]
        if not repo_id or repo_id.count("/") != 1:
            raise ValueError("An HF eval dataset must use hf://<owner>/<dataset>.")
        from huggingface_hub import snapshot_download  # noqa: PLC0415 -- only needed for HF dataset inputs.

        downloaded = snapshot_download(
            repo_id=repo_id, repo_type="dataset", allow_patterns=EVAL_FILE_PATTERNS, token=False
        )
        return Path(downloaded).resolve()
    eval_dir = Path(value).expanduser()
    if not eval_dir.is_absolute():
        eval_dir = REPO_ROOT / eval_dir
    return eval_dir.resolve()


def _validate_decisions(decisions: list[dict[str, Any]], path: Path) -> None:
    seen_ids: set[str] = set()
    for index, decision in enumerate(decisions):
        where = f"{path}:{index + 1}"
        if not isinstance(decision, dict):
            raise ValueError(f"{where} must contain a JSON object.")
        decision_id = decision.get("id")
        if not isinstance(decision_id, str) or not decision_id:
            raise ValueError(f"{where} must have a non-empty string id.")
        if decision_id in seen_ids:
            raise ValueError(f"{where} repeats decision id {decision_id!r}.")
        seen_ids.add(decision_id)
        metadata = decision.get("metadata")
        if not isinstance(metadata, dict):
            raise ValueError(f"{where} must have a metadata object.")
        if "feasible" in metadata and not isinstance(metadata["feasible"], bool):
            raise ValueError(f"{where} metadata.feasible must be boolean.")
        counterfactuals = decision.get("counterfactuals")
        if not isinstance(counterfactuals, dict):
            raise ValueError(f"{where} must have a counterfactuals object.")
        rewards = counterfactuals.get("action_rewards")
        rollouts = counterfactuals.get("action_rollouts")
        if not isinstance(rewards, dict) or any(name not in rewards for name in ACTION_NAMES):
            raise ValueError(f"{where} must include rewards for all UnblockSim actions.")
        if any(not math.isfinite(float(rewards[name])) for name in ACTION_NAMES):
            raise ValueError(f"{where} has a non-finite action reward.")
        if not isinstance(rollouts, dict) or any(name not in rollouts for name in ACTION_NAMES):
            raise ValueError(f"{where} must include rollouts for all UnblockSim actions.")
        for action in ACTION_NAMES:
            items = rollouts[action]
            if (
                not isinstance(items, list)
                or not items
                or any(
                    not isinstance(item, dict)
                    or not isinstance(item.get("success"), bool)
                    or not isinstance(item.get("safety_violation"), bool)
                    for item in items
                )
            ):
                raise ValueError(f"{where} has invalid rollouts for action {action!r}.")


def _load_prompts(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing evaluation prompt groups: {path}")
    prompts: dict[str, str] = {}
    for index, row in enumerate(load_jsonl(path)):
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


def load_eval_splits(
    eval_dir: Path, expected_count: int, only: Sequence[str] | None = None
) -> dict[str, tuple[list[dict[str, Any]], dict[str, str]]]:
    """Load paired physics decisions and training-format prompts; ``ood_dev`` is used only when present."""
    result: dict[str, tuple[list[dict[str, Any]], dict[str, str]]] = {}
    for split, decisions_name, prompts_name, required, _ in SPLITS:
        if only and split not in only:
            continue
        decisions_path = eval_dir / decisions_name
        prompts_path = eval_dir / prompts_name
        if not decisions_path.is_file():
            if required:
                raise FileNotFoundError(
                    f"Missing {decisions_path}. Evaluation needs raw physics decision records with action rollouts; "
                    "offline GRPO prompt/reward rows alone cannot produce success or safety metrics."
                )
            continue
        decisions = load_jsonl(decisions_path)
        if expected_count and required and len(decisions) != expected_count:
            raise ValueError(
                f"Expected {expected_count} {split.upper()} decisions in {decisions_path}, found {len(decisions)}."
            )
        _validate_decisions(decisions, decisions_path)
        prompts = _load_prompts(prompts_path)
        missing = sorted(str(decision["id"]) for decision in decisions if str(decision["id"]) not in prompts)
        if missing:
            raise ValueError(
                f"{prompts_path} has no prompt for {len(missing)} {split.upper()} decisions (e.g. {', '.join(missing[:3])})."
            )
        result[split] = (decisions, {str(decision["id"]): prompts[str(decision["id"])] for decision in decisions})
    if only:
        absent = sorted(set(only) - set(result))
        if absent:
            raise FileNotFoundError(f"Requested splits are missing from {eval_dir}: {absent}")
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
        raise ValueError(
            f"{path} has no response for {len(missing)} evaluation decisions (e.g. {', '.join(missing[:3])})."
        )
    return responses


# ---------------------------------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------------------------------
def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _pct(numerator: float, denominator: float) -> float:
    return 100.0 * numerator / denominator if denominator else 0.0


def score_rows(
    decisions: list[dict[str, Any]],
    responses: dict[str, str],
    *,
    near_optimal_eps: float,
    acceptable_eps: float,
) -> list[dict[str, Any]]:
    """Per-scenario outcomes; an invalid response scores the scenario's worst action reward and zero success."""
    rows = []
    for index, decision in enumerate(decisions):
        metadata = decision["metadata"]
        decision_id = str(decision["id"])
        raw = responses.get(decision_id, responses.get(str(index), ""))
        parsed = parse_response(raw)
        valid = parsed is not None
        action = parsed["action"] if parsed else None
        counterfactuals = decision["counterfactuals"]
        rewards = {name: float(counterfactuals["action_rewards"][name]) for name in ACTION_NAMES}
        rollouts = counterfactuals["action_rollouts"]
        best_action = counterfactuals.get("gold_action", metadata.get("gold_action"))
        if best_action not in rewards:
            best_action = max(ACTION_NAMES, key=lambda name: (rewards[name], -ACTION_NAMES.index(name)))
        best_reward = max(rewards.values())
        worst_reward = min(rewards.values())
        safety_rate = {
            name: _mean([float(bool(item["safety_violation"])) for item in rollouts[name]]) for name in ACTION_NAMES
        }
        acceptable = {best_action} | {
            name for name in ACTION_NAMES if best_reward - rewards[name] <= acceptable_eps and safety_rate[name] < 0.5
        }
        reward = rewards[action] if valid else worst_reward
        chosen = rollouts.get(action, []) if valid else []
        spread = best_reward - worst_reward
        feasible = bool(metadata.get("feasible", True))
        escalated = bool(valid and action == "give_up_escalate")
        rows.append(
            {
                "id": decision_id,
                "family": str(metadata.get("family", metadata.get("task_family", "unknown"))),
                "feasible": feasible,
                "valid": valid,
                "action": action,
                "params": parsed["params"] if parsed else None,
                "best_action": best_action,
                "exact_best": bool(valid and action == best_action),
                "near_optimal": bool(valid and best_reward - rewards[action] <= near_optimal_eps),
                "acceptable": bool(valid and action in acceptable),
                "acceptable_set": sorted(acceptable),
                "reward": reward,
                "best_reward": best_reward,
                "regret": best_reward - reward,
                "normalized": (reward - worst_reward) / spread if spread > 0 else (1.0 if valid else 0.0),
                "success_rate": _mean([float(bool(item["success"])) for item in chosen]),
                "safety_violation_rate": _mean([float(bool(item["safety_violation"])) for item in chosen]),
                "escalated": escalated,
                "false_escalation": bool(escalated and feasible),
            }
        )
    return rows


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate metrics with every scenario (invalid JSON included) in every denominator."""
    count = len(rows)
    escalations = [row for row in rows if row["escalated"]]
    infeasible = [row for row in rows if not row["feasible"]]
    feasible = [row for row in rows if row["feasible"]]
    true_positive = [row for row in escalations if not row["feasible"]]
    precision = _pct(len(true_positive), len(escalations))
    recall = _pct(len(true_positive), len(infeasible))
    return {
        "count": count,
        "valid_json_pct": _pct(sum(row["valid"] for row in rows), count),
        "best_action_pct": _pct(sum(row["exact_best"] for row in rows), count),
        "near_optimal_accuracy": _pct(sum(row["near_optimal"] for row in rows), count),
        "acceptable_set_accuracy": _pct(sum(row["acceptable"] for row in rows), count),
        "success_pct": _pct(sum(row["success_rate"] for row in rows), count),
        "mean_physics_reward": _mean([row["reward"] for row in rows]),
        "mean_regret": _mean([row["regret"] for row in rows]),
        "normalized_score": _mean([row["normalized"] for row in rows]),
        "safety_violation_pct": _pct(sum(row["safety_violation_rate"] for row in rows), count),
        "escalation_precision_pct": precision,
        "escalation_recall_pct": recall,
        "escalation_f1_pct": 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "false_escalation_rate": _pct(sum(row["false_escalation"] for row in feasible), len(feasible)),
        "infeasible_count": len(infeasible),
    }


def _row_metric_vector(rows: list[dict[str, Any]], metric: str) -> list[float]:
    """Per-scenario values whose mean is the named aggregate (pct metrics scaled to 0-100)."""
    extract = {
        "best_action_pct": lambda row: 100.0 * row["exact_best"],
        "near_optimal_accuracy": lambda row: 100.0 * row["near_optimal"],
        "acceptable_set_accuracy": lambda row: 100.0 * row["acceptable"],
        "success_pct": lambda row: 100.0 * row["success_rate"],
        "mean_physics_reward": lambda row: row["reward"],
        "mean_regret": lambda row: row["regret"],
        "normalized_score": lambda row: row["normalized"],
        "safety_violation_pct": lambda row: 100.0 * row["safety_violation_rate"],
        "valid_json_pct": lambda row: 100.0 * row["valid"],
    }
    if metric == "false_escalation_rate":
        return [100.0 * row["false_escalation"] for row in rows if row["feasible"]]
    return [float(extract[metric](row)) for row in rows]


def _fallback_bootstrap(values: Sequence[float], *, resamples: int, seed: int) -> list[float]:
    if not values:
        return [0.0, 0.0]
    rng = random.Random(seed)
    size = len(values)
    means = sorted(_mean([values[rng.randrange(size)] for _ in range(size)]) for _ in range(resamples))
    return [means[int(0.025 * (resamples - 1))], means[int(math.ceil(0.975 * (resamples - 1)))]]


def bootstrap_ci_95(values: Sequence[float], *, resamples: int = 2000, seed: int = 0) -> list[float]:
    """Percentile 95% bootstrap CI of the mean; uses the harness implementation when it exposes a compatible one."""
    candidate = getattr(_HARNESS, "bootstrap_ci_95", None) if _HARNESS is not None else None
    if callable(candidate):
        try:
            result = candidate(list(values), resamples=resamples, seed=seed)
        except TypeError:
            try:
                result = candidate(list(values))
            except Exception:  # noqa: BLE001 -- incompatible harness signature falls back to the local bootstrap.
                result = None
        except Exception:  # noqa: BLE001
            result = None
        if isinstance(result, dict):
            result = [result.get("low", result.get("lo")), result.get("high", result.get("hi"))]
        if (
            isinstance(result, (list, tuple))
            and len(result) == 2
            and all(isinstance(item, (int, float)) and math.isfinite(item) for item in result)
        ):
            return [float(result[0]), float(result[1])]
    return _fallback_bootstrap(values, resamples=resamples, seed=seed)


def paired_bootstrap_delta(
    left: Sequence[float], right: Sequence[float], *, resamples: int = 2000, seed: int = 0
) -> dict[str, Any]:
    """``mean(left - right)`` with a paired percentile 95% CI over scenarios."""
    if len(left) != len(right):
        raise ValueError("Paired bootstrap needs equally long, aligned vectors.")
    deltas = [a - b for a, b in zip(left, right, strict=True)]
    return {
        "delta": _mean(deltas),
        "ci95": _fallback_bootstrap(deltas, resamples=resamples, seed=seed),
        "n": len(deltas),
    }


def compute_metrics(
    decisions: list[dict[str, Any]],
    responses: dict[str, str],
    *,
    near_optimal_eps: float,
    acceptable_eps: float,
    bootstrap_resamples: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = score_rows(decisions, responses, near_optimal_eps=near_optimal_eps, acceptable_eps=acceptable_eps)
    metrics = summarize_rows(rows)
    sources = dict.fromkeys(metrics, "fallback")
    if _HARNESS is not None:
        try:
            overall = _HARNESS.score_responses(decisions, responses)["overall"]
        except Exception as error:  # noqa: BLE001 -- the local scorer is authoritative when the harness disagrees.
            logger.warning("eval_harness.score_responses failed (%s); using fallback metrics.", error)
            overall = {}
        if "near_optimal_accuracy" in overall:  # V3 harness: invalid JSON counted in all denominators.
            for name, harness_name in HARNESS_V3_FIELDS.items():
                value = overall.get(harness_name)
                if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                    metrics[name] = value
                    sources[name] = "harness"
            precision, recall = metrics["escalation_precision_pct"], metrics["escalation_recall_pct"]
            metrics["escalation_f1_pct"] = (
                2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
            )
    metrics["ci95"] = {
        name: bootstrap_ci_95(_row_metric_vector(rows, name), resamples=bootstrap_resamples) for name in CI_METRICS
    }
    metrics["metric_sources"] = sources
    return metrics, rows


# ---------------------------------------------------------------------------------------------------------------------
# Inference backends
# ---------------------------------------------------------------------------------------------------------------------
class HFGenerator:
    """One base model with N named PEFT adapters; ``base`` runs inside ``model.disable_adapter()``."""

    backend = "transformers"

    def __init__(self, model_id: str, adapters: dict[str, str]):
        import torch  # noqa: PLC0415 -- model inference is optional for CPU scoring mode.
        from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: PLC0415

        if not torch.cuda.is_available():
            raise RuntimeError("Model inference needs a CUDA GPU; use --dry-run-predictions or --vllm-url instead.")
        self.torch = torch
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=False)
        tokenizer = getattr(processor, "tokenizer", processor)
        if not callable(getattr(tokenizer, "apply_chat_template", None)):
            raise TypeError("The model tokenizer does not provide apply_chat_template().")
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token is None:
                raise ValueError("The model tokenizer has neither a pad token nor an EOS token.")
            tokenizer.pad_token = tokenizer.eos_token
        self.tokenizer = tokenizer
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="auto", trust_remote_code=False
        )
        self.adapter_labels: list[str] = []
        if adapters:
            from peft import PeftModel  # noqa: PLC0415 -- adapters are only needed when running inference.

            for position, (label, path) in enumerate(adapters.items()):
                if position == 0:
                    model = PeftModel.from_pretrained(model, path, adapter_name=label, is_trainable=False)
                else:
                    model.load_adapter(path, adapter_name=label, is_trainable=False)
                self.adapter_labels.append(label)
        model.eval()
        self.model = model

    @contextlib.contextmanager
    def use(self, label: str) -> Iterator[None]:
        if label == BASE_LABEL:
            if self.adapter_labels:
                with self.model.disable_adapter():
                    yield
            else:
                yield
            return
        if label not in self.adapter_labels:
            raise KeyError(f"Adapter {label!r} is not loaded.")
        self.model.set_adapter(label)
        yield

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
        torch = self.torch
        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        rendered = {
            key: self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            for key, messages in messages_by_id.items()
        }
        order = sorted(rendered, key=lambda key: (-len(rendered[key]), key))
        output: dict[str, str] = {}
        device = self.model.get_input_embeddings().weight.device
        with self.use(label):
            for start in range(0, len(order), batch_size):
                keys = order[start : start + batch_size]
                encoded = self.tokenizer(
                    [rendered[key] for key in keys], padding=True, return_tensors="pt", add_special_tokens=False
                )
                encoded = {name: tensor.to(device) for name, tensor in encoded.items()}
                arguments: dict[str, Any] = {
                    **encoded,
                    "max_new_tokens": max_new_tokens,
                    "do_sample": temperature > 0,
                    "pad_token_id": self.tokenizer.pad_token_id,
                    "eos_token_id": self.tokenizer.eos_token_id,
                }
                if temperature > 0:
                    arguments.update({"temperature": temperature, "top_p": 1.0, "top_k": 0})
                with torch.inference_mode():
                    generated = self.model.generate(**arguments)
                width = int(encoded["input_ids"].shape[1])
                texts = self.tokenizer.batch_decode(generated[:, width:], skip_special_tokens=True)
                output.update(dict(zip(keys, texts, strict=True)))
        return {key: output[key] for key in messages_by_id}

    def provenance(self) -> dict[str, Any]:
        import torch  # noqa: PLC0415
        import transformers  # noqa: PLC0415

        info: dict[str, Any] = {
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_count": torch.cuda.device_count(),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
        }
        with contextlib.suppress(ImportError):
            import peft  # noqa: PLC0415

            info["peft_version"] = peft.__version__
        return info


class OpenAIGenerator:
    """vLLM (or any OpenAI-compatible) chat endpoint; each label maps to a served model name (LoRA modules too)."""

    backend = "openai"

    def __init__(self, base_url: str, served: dict[str, str], *, concurrency: int, timeout: float):
        url = base_url.rstrip("/")
        self.base_url = url if url.endswith("/v1") else url + "/v1"
        self.served = served
        self.concurrency = concurrency
        self.timeout = timeout
        self.api_key = _resolve_api_key()

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        import urllib.request  # noqa: PLC0415 -- stdlib, only for the HTTP backend.

        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        last_error: Exception | None = None
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:  # noqa: S310 -- user URL.
                    return json.loads(response.read().decode("utf-8"))
            except Exception as error:  # noqa: BLE001 -- retried, then surfaced.
                last_error = error
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Chat completion failed after retries: {last_error}")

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
        del batch_size
        model_name = self.served[label]

        def one(item: tuple[str, list[dict[str, str]]]) -> tuple[str, str]:
            key, messages = item
            payload = {
                "model": model_name,
                "messages": messages,
                "max_tokens": max_new_tokens,
                "temperature": temperature,
                "top_p": 1.0,
                "seed": seed + int(hashlib.sha256(key.encode()).hexdigest()[:6], 16) if temperature > 0 else seed,
            }
            body = self._post(payload)
            return key, str(body["choices"][0]["message"].get("content") or "")

        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            return dict(pool.map(one, messages_by_id.items()))

    def provenance(self) -> dict[str, Any]:
        return {"vllm_url": self.base_url, "served_models": self.served}


# ---------------------------------------------------------------------------------------------------------------------
# Run plan
# ---------------------------------------------------------------------------------------------------------------------
def _parse_seeds(values: Sequence[str] | None) -> list[int] | None:
    if values is None:
        return None
    seeds = [int(part) for value in values for part in str(value).split(",") if part.strip()]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide one or more distinct integer seeds.")
    return seeds


def _parse_adapters(args: argparse.Namespace) -> tuple[dict[str, str], bool]:
    """``label=path`` adapters in order, and whether the base model is evaluated."""
    adapters: dict[str, str] = {}
    include_base = bool(args.compare_base)
    entries: list[str] = []
    for value in args.adapters or []:
        entries.extend(part.strip() for part in value.split(",") if part.strip())
    if args.adapter:
        entries.append(f"{args.label or 'adapter'}={args.adapter}")
    for entry in entries:
        label, separator, path = entry.partition("=")
        label, path = label.strip(), path.strip()
        if not separator or not label or not path:
            raise ValueError(f"Adapters must look like label=path, got {entry!r}.")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", label):
            raise ValueError(f"Adapter label {label!r} may contain only letters, digits, '.', '-' and '_'.")
        if path.lower() in {"none", "base", "-"}:
            if label != BASE_LABEL:
                raise ValueError(f"Only the label {BASE_LABEL!r} may point at no adapter (got {label!r}).")
            include_base = True
            continue
        if label == BASE_LABEL:
            raise ValueError(f"The label {BASE_LABEL!r} is reserved for the adapter-free model.")
        if label in adapters:
            raise ValueError(f"Adapter label {label!r} is repeated.")
        adapters[label] = path
    if not adapters:
        include_base = True
    return adapters, include_base


def build_passes(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Greedy pass (optional) followed by ``repeats`` sampled passes, one per seed."""
    seeds = _parse_seeds(args.seeds)
    if args.seed is not None:
        seeds = [args.seed]
    repeats = args.repeats
    if seeds is None:
        seeds = list(DEFAULT_SEEDS)
    elif repeats is None:
        repeats = len(seeds)
    if repeats is None:
        repeats = 3
    if repeats < 0 or repeats > len(seeds):
        raise ValueError(f"--repeats must be between 0 and the {len(seeds)} provided seeds.")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        raise ValueError("temperature must be finite and non-negative.")
    passes: list[dict[str, Any]] = []
    if args.include_greedy:
        passes.append({"name": "greedy", "temperature": 0.0, "seed": seeds[0], "sampled": False})
    for seed in seeds[:repeats]:
        if args.temperature == 0 and args.include_greedy:
            continue  # identical to the greedy pass
        passes.append(
            {
                "name": f"seed{seed}",
                "temperature": args.temperature,
                "seed": seed,
                "sampled": args.temperature > 0,
            }
        )
    if not passes:
        raise ValueError("Nothing to run: enable --include-greedy or set --repeats >= 1.")
    return passes


def _resolve_api_key() -> str:
    try:
        from halo.inference.endpoints import resolve_local_api_key  # noqa: PLC0415 -- optional without halo.

        return resolve_local_api_key()
    except ImportError:
        return os.environ.get("OPENAI_API_KEY") or "EMPTY"


def _git_sha() -> str | None:
    manifest = REPO_ROOT / "OVERLAY_MANIFEST.json"
    if manifest.is_file():
        with contextlib.suppress(OSError, ValueError):
            return json.loads(manifest.read_text(encoding="utf-8")).get("git_sha")
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        result = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, check=False
        )
        if result.returncode == 0:
            return result.stdout.strip()
    return None


def _halo_file() -> str | None:
    with contextlib.suppress(Exception):
        import halo  # noqa: PLC0415 -- provenance only.

        return str(getattr(halo, "__file__", None))
    return None


def _write_predictions(
    path: Path,
    *,
    label: str,
    split: str,
    run_pass: dict[str, Any],
    prompts: dict[str, str],
    responses: dict[str, str],
    rows: list[dict[str, Any]],
) -> None:
    by_id = {row["id"]: row for row in rows}
    with path.open("w", encoding="utf-8") as output:
        for decision_id, response in responses.items():
            row = by_id.get(decision_id, {})
            record = {
                "id": decision_id,
                "label": label,
                "split": split,
                "pass": run_pass["name"],
                "seed": run_pass["seed"],
                "temperature": run_pass["temperature"],
                "prompt": prompts.get(decision_id),
                "response": response,
                **{
                    key: row.get(key)
                    for key in (
                        "family",
                        "feasible",
                        "valid",
                        "action",
                        "best_action",
                        "exact_best",
                        "near_optimal",
                        "acceptable",
                        "reward",
                        "best_reward",
                        "regret",
                        "success_rate",
                        "safety_violation_rate",
                    )
                },
            }
            output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def _aggregate_sampled(per_pass: dict[str, dict[str, Any]], passes: list[dict[str, Any]]) -> dict[str, Any]:
    sampled = [run_pass["name"] for run_pass in passes if run_pass["sampled"] and run_pass["name"] in per_pass]
    if not sampled:
        return {}
    result: dict[str, Any] = {}
    for split in per_pass[sampled[0]]:
        result[split] = {}
        for metric in (*CI_METRICS, "escalation_f1_pct"):
            values = [float(per_pass[name][split][metric]) for name in sampled]
            mean = _mean(values)
            std = math.sqrt(_mean([(value - mean) ** 2 for value in values])) if len(values) > 1 else 0.0
            result[split][metric] = {
                "mean": mean,
                "std": std,
                "min": min(values),
                "max": max(values),
                "n": len(values),
            }
    return result


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    if args.batch_size < 1 or args.max_new_tokens < 1:
        raise ValueError("batch-size and max-new-tokens must be positive.")
    if args.expected_count < 0:
        raise ValueError("expected-count cannot be negative.")
    if args.near_optimal_eps < 0 or args.acceptable_eps < 0:
        raise ValueError("near-optimal-eps and acceptable-eps must be non-negative.")
    adapters, include_base = _parse_adapters(args)
    passes = build_passes(args)

    out_dir = args.out_dir.expanduser().resolve()
    if _inside_repo(out_dir):
        raise ValueError(f"Output directory must be outside the repository: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    _configure_cache(out_dir)
    eval_dir = resolve_eval_dir(args.eval_dir)
    if not eval_dir.is_dir():
        raise FileNotFoundError(f"Evaluation directory does not exist: {eval_dir}")
    splits = load_eval_splits(eval_dir, args.expected_count, args.splits)
    pooled_splits = [name for name, _, _, _, pooled in SPLITS if pooled and name in splits]
    eval_files = {name: str(eval_dir / name) for name in EVAL_FILE_PATTERNS if (eval_dir / name).is_file()}

    labels = ([BASE_LABEL] if include_base else []) + list(adapters)
    vllm_url = args.vllm_url
    generator: HFGenerator | OpenAIGenerator | None = None
    if args.dry_run_predictions is not None:
        if len(passes) != 1 or len(labels) != 1:
            raise ValueError("--dry-run-predictions scores one prediction set: use one label and one pass.")
    elif vllm_url:
        served = {BASE_LABEL: args.vllm_base_model or args.model}
        served.update({label: label for label in adapters})
        for entry in args.vllm_served or []:
            label, _, name = entry.partition("=")
            served[label.strip()] = name.strip()
        generator = OpenAIGenerator(vllm_url, served, concurrency=args.vllm_concurrency, timeout=args.request_timeout)
    else:
        generator = HFGenerator(args.model, adapters)

    results: dict[str, dict[str, dict[str, Any]]] = {}
    vectors: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    prediction_files: list[str] = []
    for label in labels:
        results[label] = {}
        for run_pass in passes:
            pass_results: dict[str, Any] = {}
            all_decisions: list[dict[str, Any]] = []
            all_responses: dict[str, str] = {}
            for split, (decisions, prompts) in splits.items():
                if args.dry_run_predictions is not None:
                    ids = {str(decision["id"]) for decision in decisions}
                    responses = load_prediction_map(args.dry_run_predictions.expanduser().resolve(), ids)
                else:
                    assert generator is not None
                    logger.info("Generating %s/%s/%s (%d prompts)", label, split, run_pass["name"], len(prompts))
                    responses = generator.generate(
                        label,
                        {key: build_messages(prompt) for key, prompt in prompts.items()},
                        temperature=run_pass["temperature"],
                        seed=run_pass["seed"],
                        max_new_tokens=args.max_new_tokens,
                        batch_size=args.batch_size,
                    )
                metrics, rows = compute_metrics(
                    decisions,
                    responses,
                    near_optimal_eps=args.near_optimal_eps,
                    acceptable_eps=args.acceptable_eps,
                    bootstrap_resamples=args.bootstrap_resamples,
                )
                pass_results[split] = metrics
                vectors[(label, run_pass["name"], split)] = rows
                if args.dry_run_predictions is None:
                    path = out_dir / f"predictions_{label}_{split}_{run_pass['name']}.jsonl"
                    _write_predictions(
                        path,
                        label=label,
                        split=split,
                        run_pass=run_pass,
                        prompts=prompts,
                        responses=responses,
                        rows=rows,
                    )
                    prediction_files.append(str(path))
                if split in pooled_splits:
                    all_decisions.extend(decisions)
                    all_responses.update(responses)
            if len(pooled_splits) > 1:
                metrics, rows = compute_metrics(
                    all_decisions,
                    all_responses,
                    near_optimal_eps=args.near_optimal_eps,
                    acceptable_eps=args.acceptable_eps,
                    bootstrap_resamples=args.bootstrap_resamples,
                )
                pass_results["all"] = metrics
                vectors[(label, run_pass["name"], "all")] = rows
            results[label][run_pass["name"]] = pass_results
            logger.info(
                "%s %s: %s",
                label,
                run_pass["name"],
                {split: round(value["best_action_pct"], 2) for split, value in pass_results.items()},
            )

    paired: dict[str, Any] = {}
    if include_base and adapters:
        for label in adapters:
            paired[label] = {}
            for run_pass in passes:
                paired[label][run_pass["name"]] = {}
                for split in results[label][run_pass["name"]]:
                    left = vectors[(label, run_pass["name"], split)]
                    right = vectors[(BASE_LABEL, run_pass["name"], split)]
                    paired[label][run_pass["name"]][split] = {
                        metric: paired_bootstrap_delta(
                            _row_metric_vector(left, metric),
                            _row_metric_vector(right, metric),
                            resamples=args.bootstrap_resamples,
                        )
                        for metric in CI_METRICS
                    }

    provenance: dict[str, Any] = {
        "model": args.model,
        "adapter": args.adapter,
        "adapters": adapters,
        "labels": labels,
        "seeds": [run_pass["seed"] for run_pass in passes if run_pass["sampled"]],
        "temperature": args.temperature,
        "repeats": sum(1 for run_pass in passes if run_pass["sampled"]),
        "include_greedy": bool(args.include_greedy),
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "backend": "dry_run" if generator is None else generator.backend,
        "git_sha": _git_sha(),
        "halo_file": _halo_file(),
        "contract_source": CONTRACT_SOURCE,
        "harness_file": getattr(_HARNESS, "__file__", None) if _HARNESS is not None else None,
        "python_version": platform.python_version(),
        "gpu_name": None,
        "torch_version": None,
        "transformers_version": None,
        "eval_dir": str(eval_dir),
        "eval_file_sha256s": {name: sha256_file(Path(path)) for name, path in sorted(eval_files.items())},
        "near_optimal_eps": args.near_optimal_eps,
        "acceptable_eps": args.acceptable_eps,
        "invalid_response_policy": "counted in every denominator; reward = scenario's worst action reward; success 0",
        "bootstrap_resamples": args.bootstrap_resamples,
    }
    if generator is not None:
        with contextlib.suppress(Exception):
            provenance.update(generator.provenance())
    provenance["wall_seconds"] = round(time.monotonic() - started, 3)

    report: dict[str, Any] = {
        "schema": "unblocksim-eval/v3",
        "passes": passes,
        "count_per_split": {split: len(value[0]) for split, value in splits.items()},
        "pooled_all_splits": pooled_splits if len(pooled_splits) > 1 else [],
        "results": results,
        "sampled_aggregate": {label: _aggregate_sampled(results[label], passes) for label in labels},
        "paired_vs_base": paired,
        "prediction_files": prediction_files,
        "provenance": provenance,
    }
    # Back-compat view for older tooling: greedy (or first) pass of the first label.
    first = results[labels[0]][passes[0]["name"]]
    report["results_by_seed"] = {str(passes[0]["seed"]): first}
    summary_path = out_dir / "summary.json"
    report["summary_path"] = str(summary_path)
    summary_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Public base model ID; default is Ministral 3 8B.")
    parser.add_argument("--adapter", help="One PEFT adapter path or Hub ID (label from --label, default 'adapter').")
    parser.add_argument("--label", help="Label for --adapter in file names and the summary.")
    parser.add_argument(
        "--adapters",
        action="append",
        help="Comma-separated label=path adapters, e.g. 'base=none,v2=/outputs/v2,v3=/outputs/v3'. Repeatable.",
    )
    parser.add_argument(
        "--compare-base",
        action="store_true",
        help="Also evaluate the adapter-free base model in the same process via model.disable_adapter().",
    )
    parser.add_argument(
        "--eval-dir",
        default=str(DEFAULT_EVAL_DIR),
        help="Directory with eval_{id,ood_dev,ood}{_decisions,}.jsonl, or hf://<owner>/<dataset> (default: data_full).",
    )
    parser.add_argument(
        "--splits", nargs="+", choices=[split for split, *_ in SPLITS], help="Evaluate only these splits."
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory outside the repo.")
    parser.add_argument("--batch-size", type=int, default=32, help="Inference batch size; default 32.")
    parser.add_argument("--max-new-tokens", type=int, default=160, help="Maximum generated tokens; default 160.")
    parser.add_argument(
        "--expected-count",
        type=int,
        default=200,
        help="Require this many decisions in the ID and OOD splits; 0 disables the check.",
    )
    parser.add_argument("--seed", type=int, help="Single sampling seed (implies --repeats 1).")
    parser.add_argument("--seeds", nargs="+", help="Sampling seeds, comma and/or space separated (default 17,29,41).")
    parser.add_argument("--repeats", type=int, help="Sampled repeats, one per seed (default 3, or len(--seeds)).")
    parser.add_argument(
        "--temperature", type=float, default=0.7, help="Sampling temperature of the repeats (default 0.7)."
    )
    parser.add_argument(
        "--include-greedy",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also run one greedy (temperature 0) pass per label (default on).",
    )
    parser.add_argument("--near-optimal-eps", type=float, default=0.05, help="Reward gap counted as near-optimal.")
    parser.add_argument(
        "--acceptable-eps", type=float, default=0.10, help="Reward gap of the safe acceptable-action set."
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=2000, help="Bootstrap resamples per CI.")
    parser.add_argument("--vllm-url", help="OpenAI-compatible base URL (vLLM). Skips local loading.")
    parser.add_argument("--vllm-base-model", help="Served name of the base model (default: --model).")
    parser.add_argument(
        "--vllm-served", action="append", help="label=served_name overrides (default: LoRA module named as label)."
    )
    parser.add_argument("--vllm-concurrency", type=int, default=32, help="Concurrent HTTP requests (default 32).")
    parser.add_argument("--request-timeout", type=float, default=180.0, help="Per-request HTTP timeout in seconds.")
    parser.add_argument(
        "--dry-run-predictions", type=Path, help="Score an existing id/response JSONL without loading a model."
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    if args.dry_run_predictions is not None and args.seeds is None and args.repeats is None and args.seed is None:
        args.repeats = 0
    try:
        report = evaluate(args)
    except (FileNotFoundError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        logger.error("UnblockSim evaluation: %s", error)
        return 2
    compact = {
        "summary_path": report["summary_path"],
        "results": {
            label: {
                name: {
                    split: {k: v for k, v in metrics.items() if k not in {"ci95", "metric_sources"}}
                    for split, metrics in splits.items()
                }
                for name, splits in passes.items()
            }
            for label, passes in report["results"].items()
        },
        "provenance": report["provenance"],
    }
    print(json.dumps(compact, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
