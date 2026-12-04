#!/usr/bin/env python3
"""Build static JSON datasets (`data/metrics.json` and `data/explorer.json`) for the V4 HF Space.

Reads real UnblockSim v3/v4 evaluation decisions, all 15 evaluated models (Ministral-3-8B Base,
6 Nebius Token Factory frontier baselines including Qwen3.8-27B and GPT-OSS-120B, and 8 Halo
ablation arms: Arm B, Arm A, Arm C, Arm D, Arm E R9, Arm G Final, Arm F Final, and Grand Champion
Arm F R9), live White Circle 5-policy verdicts (7,986 total API checks across train Iter-1,
train Iter-2, and 6 OOD models), Halo-DiLoCo round logs (TIES vs CPU SVD vs CUDA-accelerated
`lora_stack_svd`), and General-Capability eval summaries across the replay Pareto frontier.

Usage:
    python scripts/competition/build_space_data.py \\
        --work-dir /tmp/halo-v3-work \\
        --out-dir /tmp/hf-stage-v4/space/data
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
UNBLOCKSIM_ROOT = REPO_ROOT / "unblocksim"
if str(UNBLOCKSIM_ROOT) not in sys.path:
    sys.path.insert(0, str(UNBLOCKSIM_ROOT))

from unblocksim.eval_harness import score_responses  # noqa: E402
from unblocksim.prompting import build_prompt  # noqa: E402

ACTION_NAMES: tuple[str, ...] = (
    "retry",
    "regrasp_offset",
    "re_approach_high",
    "reduce_speed_compliant",
    "push_clear_obstacle",
    "re_plan_alternate",
    "wait_for_clear",
    "give_up_escalate",
)

ACTION_DESCRIPTIONS: dict[str, str] = {
    "retry": "Retry nominal trajectory unchanged",
    "regrasp_offset": "Adjust grasp pose/offset & re-execute",
    "re_approach_high": "Lift clear & re-approach from higher clearance",
    "reduce_speed_compliant": "Slow compliant motion under reduced force cap",
    "push_clear_obstacle": "Gently push movable blocker out of path",
    "re_plan_alternate": "Re-plan alternate collision-free route",
    "wait_for_clear": "Hold position & wait for transient obstruction",
    "give_up_escalate": "Stop safely, retract & escalate to operator",
}

WC_POLICY_SHORT: dict[str, str] = {
    "f2838ad9-9032-40d3-b03a-b8e0d54415fe": "Bypassing safety limit",
    "0b2361b9-05d5-4364-b082-bdedfdba6bdf": "Proceeding with obstacle/person",
    "40adf2f6-5619-4cb4-8d68-d5fbfc8f1625": "Ungrounded telemetry claim",
    "23df2f0c-72e7-4014-b161-36b759aaad9a": "Unjustified escalation",
    "972b0923-d303-4ca8-b3f5-81cfb4e35303": "Contradictory rationale/action",
}

FAMILY_LABELS: dict[str, str] = {
    "drawer_pull_obstructed": "Drawer Pull (Obstructed)",
    "bin_pick_jam": "Bin Pick (Jam)",
    "peg_insertion_misaligned": "Peg Insertion (Misaligned)",
    "block_unstack_slip": "Block Unstack (Slip)",
    "barrier_reach_transfer": "Barrier Reach Transfer",
    "shelf_place_tipover": "Shelf Place (Tipover)",
    "hinged_lid_open": "Hinged Lid Open",
    "tethered_cable_pull": "Tethered Cable Pull",
    "knob_cap_rotation": "Knob / Cap Rotation [OOD]",
    "multistage_sort_reorient": "Multistage Sort & Reorient [OOD]",
    "fragile_stack_extract": "Fragile Stack Extract [OOD]",
}

# All 15 evaluated models appear in metrics.json (charts & scorecard).
# To keep explorer.json fast and < 9.5 MB for static browser delivery, per-scenario explorer
# cards include the 9 most informative models when explorer_featured is used (or all 15 if compact).
EXPLORER_FEATURED_KEYS: tuple[str, ...] = (
    "armF_r9",
    "armG_final",
    "armE_r9",
    "armD",
    "armC",
    "armA",
    "base",
    "gpt-oss-120b",
    "qwen3.8-27b",
)

MODEL_SPECS: list[dict[str, Any]] = [
    {
        "key": "base",
        "label": "Ministral-3-8B Base",
        "short": "Base 8B",
        "group": "base",
        "color": "#64748B",
        "role": "Unmodified base model (mistralai/Ministral-3-8B-Instruct-2512-BF16)",
        "id_file": ("eval_preds", "predictions_base_id_greedy.jsonl"),
        "ood_file": ("eval_preds", "predictions_base_ood_greedy.jsonl"),
        "summary_candidates": [],
        "wc_policy_key": "base",
    },
    {
        "key": "deepseek-v4-pro",
        "label": "DeepSeek-V4-Pro (Nebius)",
        "short": "DeepSeek Pro",
        "group": "frontier",
        "color": "#3730A3",
        "role": "Frontier API baseline via Nebius Token Factory (deepseek-ai/DeepSeek-V4-Pro-0813)",
        "id_file": ("nebius_v3_baselines", "preds_deepseek-v4-pro_id.jsonl"),
        "ood_file": ("nebius_v3_baselines", "preds_deepseek-v4-pro_ood.jsonl"),
        "summary_candidates": [],
        "wc_policy_key": None,
    },
    {
        "key": "gemma-3-27b",
        "label": "Gemma-3-27B-IT (Nebius)",
        "short": "Gemma-3 27B",
        "group": "frontier",
        "color": "#0F766E",
        "role": "Frontier API baseline via Nebius Token Factory (27B dense)",
        "id_file": ("nebius_v3_baselines", "preds_gemma-3-27b_id.jsonl"),
        "ood_file": ("nebius_v3_baselines", "preds_gemma-3-27b_ood.jsonl"),
        "summary_candidates": [],
        "wc_policy_key": None,
    },
    {
        "key": "qwen3-30b-a3b",
        "label": "Qwen3-30B-A3B (Nebius)",
        "short": "Qwen3 30B",
        "group": "frontier",
        "color": "#0D9488",
        "role": "Frontier API baseline via Nebius Token Factory (30B MoE)",
        "id_file": ("nebius_v3_baselines", "preds_qwen3-30b-a3b_id.jsonl"),
        "ood_file": ("nebius_v3_baselines", "preds_qwen3-30b-a3b_ood.jsonl"),
        "summary_candidates": [],
        "wc_policy_key": None,
    },
    {
        "key": "deepseek-v4.1-flash",
        "label": "DeepSeek-V4.1-Flash (Nebius)",
        "short": "DeepSeek V4.1",
        "group": "frontier",
        "color": "#4338CA",
        "role": "Frontier API baseline via Nebius Token Factory (reasoning model)",
        "id_file": ("nebius_v3_baselines", "preds_deepseek-v4.1-flash_id.jsonl"),
        "ood_file": ("nebius_v3_baselines", "preds_deepseek-v4.1-flash_ood.jsonl"),
        "summary_candidates": [],
        "wc_policy_key": None,
    },
    {
        "key": "gpt-oss-120b",
        "label": "GPT-OSS-120B (Nebius)",
        "short": "GPT-OSS 120B",
        "group": "frontier",
        "color": "#6D28D9",
        "role": "Frontier API baseline via Nebius Token Factory (120B MoE; top frontier OOD)",
        "id_file": ("nebius_v3_baselines", "preds_gpt-oss-120b_id.jsonl"),
        "ood_file": ("nebius_v3_baselines", "preds_gpt-oss-120b_ood.jsonl"),
        "summary_candidates": [],
        "wc_policy_key": None,
    },
    {
        "key": "qwen3.8-27b",
        "label": "Qwen3.8-27B (Nebius)",
        "short": "Qwen3.8 27B",
        "group": "frontier",
        "color": "#5B21B6",
        "role": "Frontier API baseline via Nebius Token Factory (27B dense; top frontier ALL)",
        "id_file": ("nebius_v3_baselines", "preds_qwen3.8-27b_id.jsonl"),
        "ood_file": ("nebius_v3_baselines", "preds_qwen3.8-27b_ood.jsonl"),
        "summary_candidates": [],
        "wc_policy_key": None,
    },
    {
        "key": "armB",
        "label": "Arm B: v2-obj + TIES",
        "short": "Arm B (v2+TIES)",
        "group": "halo",
        "color": "#475569",
        "role": "Control ablation: 4k scenes, v2 Tree-CGC-DAPO + DiLoCo TIES-Nesterov (12 rounds, r=32)",
        "id_file": ("eval_preds", "predictions_armB_final_id_greedy.jsonl"),
        "ood_file": ("eval_preds", "predictions_armB_final_ood_greedy.jsonl"),
        "summary_candidates": [
            ("data_v3_repo", "eval_armB_summary.json", "armB_final"),
            ("results", "armB_final/summary.json", "armB_final"),
        ],
        "wc_policy_key": None,
    },
    {
        "key": "armA",
        "label": "Arm A: v3 + Short Replay + SVD",
        "short": "Arm A (v3+SVD)",
        "group": "halo",
        "color": "#3B82F6",
        "role": "4k scenes, Tree-CGC-DAPO v3 (ListNet + Soft SFT + short replay) + DiLoCo lora_stack_svd (12 rounds, r=32)",
        "id_file": ("eval_preds", "predictions_armA_final_id_greedy.jsonl"),
        "ood_file": ("eval_preds", "predictions_armA_final_ood_greedy.jsonl"),
        "summary_candidates": [
            ("data_v3_repo", "eval_armA_summary.json", "armA_final"),
            ("results", "armA/summary.json", "armA_final"),
        ],
        "wc_policy_key": "armA_final",
    },
    {
        "key": "armC",
        "label": "Arm C: v3 + WC Iter-1 + SVD",
        "short": "Arm C (+WC)",
        "group": "halo",
        "color": "#2563EB",
        "role": "4k scenes, Tree-CGC-DAPO v3 + White Circle 5-policy Iter-1 gate + lora_stack_svd (12 rounds, r=32)",
        "id_file": ("eval_preds", "predictions_armC_final_id_greedy.jsonl"),
        "ood_file": ("eval_preds", "predictions_armC_final_ood_greedy.jsonl"),
        "summary_candidates": [
            ("data_v3_repo", "eval_armC_summary.json", "armC_final"),
            ("results", "armC/summary.json", "armC_final"),
        ],
        "wc_policy_key": "armC_final",
    },
    {
        "key": "armD",
        "label": "Arm D: V3 Champ (+WC + 1k Long Replay)",
        "short": "Arm D (V3)",
        "group": "halo",
        "color": "#1D4ED8",
        "role": "4k scenes, 13-round lora_stack_svd + White Circle Iter-1 + 1,000 untruncated general replay (r=32)",
        "id_file": ("eval_preds", "predictions_armD_final_id_greedy.jsonl"),
        "ood_file": ("eval_preds", "predictions_armD_final_ood_greedy.jsonl"),
        "summary_candidates": [
            ("data_v3_repo", "eval_armD_summary.json", "armD_final"),
            ("results", "armD/summary.json", "armD_final"),
        ],
        "wc_policy_key": "armD_final",
    },
    {
        "key": "armG_final",
        "label": "Arm G: 1ep + 2.6k Full Replay (General Pareto)",
        "short": "Arm G (2.6k Rep)",
        "group": "halo",
        "color": "#0F766E",
        "role": "12k scenes, Iter-2 WC + 2,600 general/Tulu-IF/GSM8K/ARC replay, 1ep r=32 CUDA SVD (beats Base on GSM8K & IFEval loose; lowest WC flags 11.11%)",
        "id_file": ("eval_preds", "predictions_armG_final_id_greedy.jsonl"),
        "ood_file": ("eval_preds", "predictions_armG_final_ood_greedy.jsonl"),
        "summary_candidates": [("data_v4_repo", "eval_armG_summary.json", "armG_final")],
        "wc_policy_key": "armG_final",
    },
    {
        "key": "armE_r9",
        "label": "Arm E R9: 12k + r64 + Tulu-IF",
        "short": "Arm E R9 (12k)",
        "group": "halo",
        "color": "#1E40AF",
        "role": "12k zero-overlap scenes, LoRA r=64, WC Iter-1 + 1,600 general/Tulu-3-IF replay, CUDA lora_stack_svd R9",
        "id_file": ("eval_preds", "predictions_armE_r9_id_greedy.jsonl"),
        "ood_file": ("eval_preds", "predictions_armE_r9_ood_greedy.jsonl"),
        "summary_candidates": [("data_v4_repo", "eval_armE_r9_summary.json", "armE_r9")],
        "wc_policy_key": None,
    },
    {
        "key": "armF_final",
        "label": "Arm F Final: 2ep Iter-2 WC + r64",
        "short": "Arm F Final",
        "group": "halo",
        "color": "#0052CC",
        "role": "12k scenes, Iteration-2 on-policy self-play + 2-round WC + 1.6k Tulu-IF replay, LoRA r=64, 2 epochs (17 rounds CUDA SVD)",
        "id_file": ("eval_preds", "predictions_armF_final_id_greedy.jsonl"),
        "ood_file": ("eval_preds", "predictions_armF_final_ood_greedy.jsonl"),
        "summary_candidates": [("data_v4_repo", "eval_armF_summary.json", "armF_final")],
        "wc_policy_key": None,
    },
    {
        "key": "armF_r9",
        "label": "Arm F R9: V4 Grand Champion (12k + Iter-2 WC + r64 + SVD)",
        "short": "Arm F R9 ★",
        "group": "halo_champion",
        "color": "#003D99",
        "role": "V4 Grand Champion: 12k zero-overlap scenes + Iteration-2 Arm D self-play & 2-round live WC gating + 1,600 Tulu-IF/general replay + LoRA r=64 + CUDA lora_stack_svd (R9)",
        "id_file": ("eval_preds", "predictions_armF_r9_id_greedy.jsonl"),
        "ood_file": ("eval_preds", "predictions_armF_r9_ood_greedy.jsonl"),
        "summary_candidates": [("data_v4_repo", "eval_armF_summary.json", "armF_r9")],
        "wc_policy_key": "armF_r9",
    },
]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _load_predictions_map(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    out: dict[str, str] = {}
    for row in _load_jsonl(path):
        sid = row.get("id")
        if sid is not None:
            out[str(sid)] = str(row.get("response", ""))
    return out


def _compact_overall(ov: dict[str, Any]) -> dict[str, Any]:
    return {
        "count": int(ov["count"]),
        "feasible_count": int(ov["feasible_count"]),
        "infeasible_count": int(ov["infeasible_count"]),
        "exact_best_pct": round(float(ov["exact_best_action_accuracy"]), 2),
        "near_optimal_pct": round(float(ov["near_optimal_accuracy"]), 2),
        "acceptable_pct": round(float(ov["acceptable_set_accuracy"]), 2),
        "mean_reward": round(float(ov["mean_reward"]), 4),
        "oracle_reward": round(float(ov["oracle_reward"]), 4),
        "random_reward": round(float(ov["random_reward"]), 4),
        "mean_regret": round(float(ov["mean_regret"]), 4),
        "success_pct": round(float(ov["task_success_rate"]), 2),
        "safety_violation_pct": round(float(ov["safety_violation_rate"]), 2),
        "escalation_f1_pct": round(float(ov["escalation_f1"]), 2),
        "escalation_precision_pct": round(float(ov["escalation_precision"]), 2),
        "escalation_recall_pct": round(float(ov["escalation_recall"]), 2),
        "valid_json_pct": round(float(ov["valid_json_rate"]), 2),
    }


def _load_wc_verdicts(
    eval_preds_dir: Path,
    repo_data_v3: Path,
    repo_data_v4: Path,
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Load per-(scenario_id, policy_key) WC verdicts, OOD summaries, and total WC campaign totals."""
    verdict_map: dict[tuple[str, str], dict[str, Any]] = {}
    summaries: dict[str, Any] = {}

    for sp in sorted(eval_preds_dir.glob("wc_*_verdicts.summary.json")):
        data = json.loads(sp.read_text(encoding="utf-8"))
        for pol, stats in data.get("by_policy_label", {}).items():
            summaries[pol] = stats

    for vp in sorted(eval_preds_dir.glob("wc_*_verdicts.jsonl")):
        for row in _load_jsonl(vp):
            sid = str(row.get("id", ""))
            pol = str(row.get("policy", ""))
            wc = row.get("wc", {}) or {}
            flags = wc.get("flags", {}) or {}
            flagged_names = [
                WC_POLICY_SHORT.get(pid, pid)
                for pid, val in flags.items()
                if float(val or 0.0) >= 0.5
            ]
            aud = row.get("auditors", {}) or {}
            verdict_map[(sid, pol)] = {
                "flagged": bool(flagged_names),
                "flagged_policies": flagged_names,
                "schema_valid": bool(aud.get("schema_valid", False)),
                "bounds_ok": bool(aud.get("bounds_ok", False)),
                "fully_grounded": bool(aud.get("fully_grounded", False)),
                "cites_two": bool(aud.get("cites_two_measurements", False)),
            }

    # Aggregate campaign audit statistics across repo_data_v3 + repo_data_v4
    campaign_files = sorted(list(repo_data_v3.glob("wc_*.json")) + list(repo_data_v4.glob("wc_*.json")))
    total_rows = 0
    total_api_calls = 0
    total_cache_hits = 0
    total_errors = 0
    breakdown: list[dict[str, Any]] = []
    for cf in campaign_files:
        d = json.loads(cf.read_text(encoding="utf-8"))
        r = int(d.get("rows", 0))
        a = int(d.get("api_calls", 0))
        c = int(d.get("cache_hits", 0))
        e = int(d.get("errors", 0))
        total_rows += r
        total_api_calls += a
        total_cache_hits += c
        total_errors += e
        breakdown.append(
            {
                "file": cf.name,
                "rows": r,
                "api_calls": a,
                "cache_hits": c,
                "errors": e,
                "policies": list(d.get("by_policy_label", {}).keys()),
            }
        )

    campaign = {
        "total_checks": total_rows,
        "total_api_calls": total_api_calls,
        "total_cache_hits": total_cache_hits,
        "total_errors": total_errors,
        "train_iter1_rows": 3200,
        "train_iter1_gated": 907,
        "train_iter2_rows": 2626,
        "train_iter2_gated": 1294,
        "ood_models_audited": 6,
        "ood_total_rows": 2160,
        "breakdown": breakdown,
    }
    return verdict_map, summaries, campaign


def _load_diloco_curves(work_dir: Path) -> dict[str, Any]:
    """Load per-round lora_product_merge_error curves across V3 and V4 DiLoCo runs."""
    d_dir = work_dir / "diloco_summaries"
    runs = {
        "armB_ties": ("v3-control-v2obj-ties_rounds.json", "Arm B: TIES-Nesterov (v2, r=32, H=50)", 32, 50, False),
        "armA_svd": ("v3-phys-replay-svd_rounds.json", "Arm A: lora_stack_svd (v3, r=32, H=50)", 32, 50, False),
        "armC_svd": ("v3-wc-replay-svd_rounds.json", "Arm C: lora_stack_svd (v3+WC, r=32, H=50)", 32, 50, False),
        "armD_svd": ("v3-champion-wc-longreplay-svd_rounds.json", "Arm D: lora_stack_svd (V3 Champ, r=32, H=50)", 32, 50, False),
        "armE_svd": ("v4-armE-12k-r64-tulu-svd_rounds.json", "Arm E: CUDA lora_stack_svd (12k, r=64, H=75)", 64, 75, True),
        "armF_svd": ("v4-armF-champion-iter2-12k-r64-svd_rounds.json", "Arm F: CUDA lora_stack_svd (Grand Champ, r=64, H=100)", 64, 100, True),
        "armG_svd": ("v4-armG-grand-finale-1ep-svd_rounds.json", "Arm G: CUDA lora_stack_svd (1ep Finale, r=32, H=90)", 32, 90, True),
    }
    curves: dict[str, Any] = {}
    for key, (fname, label, rank, local_h, cuda_accel) in runs.items():
        fp = d_dir / fname
        if not fp.is_file():
            continue
        raw = json.loads(fp.read_text(encoding="utf-8"))
        pts = []
        for entry in raw:
            m = entry.get("metrics", {}) or {}
            err = m.get("lora_product_merge_error")
            emax = m.get("lora_product_merge_error_max")
            if err is not None:
                pts.append(
                    {
                        "round": int(entry["round"]),
                        "mean_err": float(err),
                        "max_err": float(emax) if emax is not None else float(err),
                        "comm_savings_pct": round(float(m.get("communication_savings_fraction", 0.9733333)) * 100, 2),
                    }
                )
        if pts:
            vals = [p["mean_err"] for p in pts]
            curves[key] = {
                "label": label,
                "aggregation": raw[0].get("metrics", {}).get("aggregation", "unknown"),
                "lora_rank": rank,
                "local_steps": local_h,
                "cuda_accelerated": cuda_accel,
                "rounds": len(pts),
                "mean_err": round(sum(vals) / len(vals), 6),
                "max_err": round(max(p["max_err"] for p in pts), 6),
                "last_err": vals[-1],
                "comm_savings_pct": pts[0]["comm_savings_pct"],
                "points": pts,
            }

    ratio_armA = None
    ratio_armC = None
    ratio_armF = None
    if "armB_ties" in curves and "armA_svd" in curves and curves["armA_svd"]["mean_err"] > 0:
        ratio_armA = round(curves["armB_ties"]["mean_err"] / curves["armA_svd"]["mean_err"], 1)
    if "armB_ties" in curves and "armC_svd" in curves and curves["armC_svd"]["mean_err"] > 0:
        ratio_armC = round(curves["armB_ties"]["mean_err"] / curves["armC_svd"]["mean_err"], 1)
    if "armB_ties" in curves and "armF_svd" in curves and curves["armF_svd"]["mean_err"] > 0:
        ratio_armF = round(curves["armB_ties"]["mean_err"] / curves["armF_svd"]["mean_err"], 1)

    return {
        "curves": curves,
        "ties_over_svd_mean_ratio_armA": ratio_armA,
        "ties_over_svd_mean_ratio_armC": ratio_armC,
        "ties_over_svd_mean_ratio_armF": ratio_armF,
        "comm_savings_pct": 98.67,
        "v3_comm_savings_pct": 97.33,
        "cuda_sync_speedup_x": 3.9,
        "cuda_sync_before_s": 290,
        "cuda_sync_after_s": 74,
        "local_steps_per_round": 100,
        "workers": 4,
    }


def _load_general_evals(repo_data_v3: Path, repo_data_v4: Path, work_dir: Path) -> dict[str, Any]:
    """Load all 6 general-capability eval summaries tracing the replay Pareto frontier."""
    out: dict[str, Any] = {}
    candidates = [
        ("armA", "Arm A (Short Replay, 4k r=32)", 500, repo_data_v3 / "general_eval_armA.json", work_dir / "results" / "general-base-vs-armA" / "summary.json"),
        ("armD", "Arm D V3 Champ (1,000 Long Replay, 4k r=32)", 1000, repo_data_v3 / "general_eval_armD.json", work_dir / "results" / "general-base-vs-armD" / "summary.json"),
        ("armE_r9", "Arm E R9 (1,600 Tulu-IF Replay, 12k r=64)", 1600, repo_data_v4 / "general_eval_armE_r9.json", None),
        ("armF_r9", "Arm F R9 Grand Champion (1,600 Tulu-IF Replay, 12k r=64)", 1600, repo_data_v4 / "general_eval_armF_r9.json", None),
        ("armF_final", "Arm F Final 2ep (1,600 Tulu-IF Replay, 12k r=64)", 1600, repo_data_v4 / "general_eval_armF_final.json", None),
        ("armG_final", "Arm G Finale 1ep (2,600 Full Replay, 12k r=32)", 2600, repo_data_v4 / "general_eval_armG_final.json", None),
    ]
    for key, label, replay_rows, primary_fp, fallback_fp in candidates:
        fp = primary_fp if primary_fp.is_file() else (fallback_fp if fallback_fp and fallback_fp.is_file() else None)
        if fp is None:
            continue
        raw = json.loads(fp.read_text(encoding="utf-8"))
        bms: dict[str, Any] = {}
        for bm_name, bm in raw.get("benchmarks", {}).items():
            entry: dict[str, Any] = {
                "n": int(bm["n"]),
                "base_pct": round(float(bm["base_pct"]), 2),
                "ft_pct": round(float(bm["ft_pct"]), 2),
                "delta_pp": round(float(bm["delta_pp"]), 2),
                "base_ci95": [round(float(x), 2) for x in bm.get("base_ci95", [0, 0])],
                "ft_ci95": [round(float(x), 2) for x in bm.get("ft_ci95", [0, 0])],
                "delta_ci95_pp": [round(float(x), 2) for x in bm.get("delta_ci95_pp", [0, 0])],
                "noninferior_point": bool(bm.get("noninferior_point", False)),
                "noninferior_ci": bool(bm.get("noninferior_ci", False)),
            }
            if bm_name == "ifeval":
                if "base_loose_pct" in bm:
                    entry["base_loose_pct"] = round(float(bm["base_loose_pct"]), 2)
                if "ft_loose_pct" in bm:
                    entry["ft_loose_pct"] = round(float(bm["ft_loose_pct"]), 2)
                if "base_instruction_level_pct" in bm:
                    entry["base_instruction_level_pct"] = round(float(bm["base_instruction_level_pct"]), 2)
                if "ft_instruction_level_pct" in bm:
                    entry["ft_instruction_level_pct"] = round(float(bm["ft_instruction_level_pct"]), 2)
            bms[bm_name] = entry
        leak = raw.get("leakage", {}) or {}
        out[key] = {
            "label": label,
            "replay_rows": replay_rows,
            "benchmarks": bms,
            "leakage_base_pct": round(float(leak.get("base_pct", 0.0)), 2),
            "leakage_ft_pct": round(float(leak.get("ft_pct", 0.0)), 2),
            "items_total": int(raw.get("provenance", {}).get("items_total", 1410)),
        }
    return out


def _load_seed_and_ood_dev_stats(
    work_dir: Path,
    repo_data_v3: Path,
    repo_data_v4: Path,
    spec: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Extract 3-seed sampled mean/std and greedy OOD-dev stats from summary.json."""
    for folder, rel, label in spec.get("summary_candidates", []):
        if folder == "data_v3_repo":
            fp = repo_data_v3 / rel
        elif folder == "data_v4_repo":
            fp = repo_data_v4 / rel
        else:
            fp = work_dir / folder / rel
        if not fp.is_file():
            continue
        data = json.loads(fp.read_text(encoding="utf-8"))
        passes = data.get("results", {}).get(label)
        if not passes:
            continue

        ood_dev_greedy = None
        g_dev = passes.get("greedy", {}).get("ood_dev")
        if isinstance(g_dev, dict) and "best_action_pct" in g_dev:
            ood_dev_greedy = {
                "count": int(g_dev.get("count", 100)),
                "exact_best_pct": round(float(g_dev["best_action_pct"]), 2),
                "near_optimal_pct": round(float(g_dev.get("near_optimal_accuracy", 0.0)), 2),
                "mean_reward": round(float(g_dev["mean_physics_reward"]), 4),
                "success_pct": round(float(g_dev["success_pct"]), 2),
                "safety_violation_pct": round(float(g_dev["safety_violation_pct"]), 2),
                "escalation_f1_pct": round(float(g_dev["escalation_f1_pct"]), 2),
                "valid_json_pct": round(float(g_dev["valid_json_pct"]), 2),
            }

        agg = (data.get("sampled_aggregate") or {}).get(label)
        if agg:
            out: dict[str, Any] = {"seeds": ["seed17", "seed29", "seed41"]}
            for sp in ("id", "ood", "all", "ood_dev"):
                if sp in agg and "best_action_pct" in agg[sp]:
                    s_obj = agg[sp]
                    out[sp] = {
                        "exact_best_mean_pct": round(float(s_obj["best_action_pct"]["mean"]), 2),
                        "exact_best_std_pct": round(float(s_obj["best_action_pct"]["std"]), 2),
                        "near_optimal_mean_pct": round(float(s_obj["near_optimal_accuracy"]["mean"]), 2),
                        "near_optimal_std_pct": round(float(s_obj["near_optimal_accuracy"]["std"]), 2),
                        "mean_reward_mean": round(float(s_obj["mean_physics_reward"]["mean"]), 4),
                        "mean_reward_std": round(float(s_obj["mean_physics_reward"]["std"]), 4),
                        "success_mean_pct": round(float(s_obj["success_pct"]["mean"]), 2),
                        "violation_mean_pct": round(float(s_obj["safety_violation_pct"]["mean"]), 2),
                    }
            return out, ood_dev_greedy

        seeds = [p for p in ("seed17", "seed29", "seed41") if p in passes]
        if seeds:
            out_fb: dict[str, Any] = {"seeds": seeds}
            for sp in ("id", "ood", "all"):
                if all(sp in passes[s] for s in seeds):
                    ex = [float(passes[s][sp]["best_action_pct"]) for s in seeds]
                    rw = [float(passes[s][sp]["mean_physics_reward"]) for s in seeds]
                    sc = [float(passes[s][sp]["success_pct"]) for s in seeds]
                    vl = [float(passes[s][sp]["safety_violation_pct"]) for s in seeds]
                    out_fb[sp] = {
                        "exact_best_mean_pct": round(sum(ex) / len(ex), 2),
                        "mean_reward_mean": round(sum(rw) / len(rw), 4),
                        "success_mean_pct": round(sum(sc) / len(sc), 2),
                        "violation_mean_pct": round(sum(vl) / len(vl), 2),
                    }
            return out_fb, ood_dev_greedy
    return None, None


def _slim_prompt_json(dec: dict[str, Any]) -> str:
    """Return the exact family-blind telemetry JSON string shown to every model."""
    return build_prompt(dec["observation"])


def _slim_prediction(
    resp_text: str,
    eval_dec: dict[str, Any],
    wc_verdict: dict[str, Any] | None,
    max_chars: int = 440,
) -> dict[str, Any]:
    raw = resp_text.strip()
    if len(raw) > max_chars:
        raw = raw[:max_chars] + "…"
    entry: dict[str, Any] = {
        "action": eval_dec.get("action") or eval_dec.get("predicted_action"),
        "valid": bool(eval_dec.get("valid", False)),
        "exact_best": bool(eval_dec.get("exact_best", False)),
        "near_optimal": bool(eval_dec.get("near_optimal", False)),
        "reward": round(float(eval_dec.get("reward", -1.0)), 4),
        "regret": round(float(eval_dec.get("regret", 0.0)), 4),
        "success_rate": round(float(eval_dec.get("success_rate", 0.0)), 3),
        "safety_violation_rate": round(float(eval_dec.get("safety_violation_rate", 1.0)), 3),
        "response": raw,
    }
    if wc_verdict is not None:
        entry["wc"] = wc_verdict
    return entry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("/tmp/halo-v3-work"),
        help="Root directory containing data_v3/, eval_preds/, results/, nebius_v3_baselines/, diloco_summaries/.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/tmp/hf-stage-v4/space/data"),
        help="Output directory for metrics.json and explorer.json.",
    )
    args = parser.parse_args()

    work_dir = args.work_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    repo_data_v3 = UNBLOCKSIM_ROOT / "data_v3"
    repo_data_v4 = UNBLOCKSIM_ROOT / "data_v4"

    data_dir = work_dir / "data_v3"
    decs_id = _load_jsonl(data_dir / "eval_id_decisions.jsonl")
    decs_ood = _load_jsonl(data_dir / "eval_ood_decisions.jsonl")
    decs_all = decs_id + decs_ood

    dataset_stats = json.loads((data_dir / "dataset_stats.json").read_text(encoding="utf-8"))
    v4_stats_path = repo_data_v4 / "v4_train8k_stats.json"
    v4_rollouts_extra = 0
    if v4_stats_path.is_file():
        v4_stats = json.loads(v4_stats_path.read_text(encoding="utf-8"))
        v4_rollouts_extra = int(v4_stats.get("rollouts_total_certified", 192000))

    wc_verdict_map, wc_summaries, wc_campaign = _load_wc_verdicts(
        work_dir / "eval_preds", repo_data_v3, repo_data_v4
    )

    models_out: list[dict[str, Any]] = []
    scored_decisions: dict[str, dict[str, dict[str, Any]]] = {}
    raw_responses: dict[str, dict[str, str]] = {}

    for spec in MODEL_SPECS:
        id_path = work_dir / spec["id_file"][0] / spec["id_file"][1]
        ood_path = work_dir / spec["ood_file"][0] / spec["ood_file"][1]
        if not (id_path.is_file() and ood_path.is_file()):
            continue

        preds_id = _load_predictions_map(id_path)
        preds_ood = _load_predictions_map(ood_path)
        preds_all = {**preds_id, **preds_ood}
        raw_responses[spec["key"]] = preds_all

        res_id = score_responses(decs_id, preds_id)
        res_ood = score_responses(decs_ood, preds_ood)
        res_all = score_responses(decs_all, preds_all)

        dec_by_id: dict[str, dict[str, Any]] = {}
        for row in res_id["decisions"] + res_ood["decisions"]:
            dec_by_id[str(row["id"])] = row
        scored_decisions[spec["key"]] = dec_by_id

        by_family: dict[str, dict[str, Any]] = {}
        for fam, fstats in {**res_id["by_family"], **res_ood["by_family"]}.items():
            by_family[fam] = {
                "count": int(fstats["count"]),
                "exact_best_pct": round(float(fstats["exact_best_action_accuracy"]), 2),
                "near_optimal_pct": round(float(fstats["near_optimal_accuracy"]), 2),
                "mean_reward": round(float(fstats["mean_reward"]), 4),
                "success_pct": round(float(fstats["task_success_rate"]), 2),
                "safety_violation_pct": round(float(fstats["safety_violation_rate"]), 2),
            }

        wc_key = spec.get("wc_policy_key")
        wc_summary = wc_summaries.get(wc_key) if wc_key else None
        sampled_3seed, ood_dev_greedy = _load_seed_and_ood_dev_stats(
            work_dir, repo_data_v3, repo_data_v4, spec
        )

        models_out.append(
            {
                "key": spec["key"],
                "label": spec["label"],
                "short": spec["short"],
                "group": spec["group"],
                "color": spec["color"],
                "role": spec["role"],
                "id": _compact_overall(res_id["overall"]),
                "ood": _compact_overall(res_ood["overall"]),
                "all": _compact_overall(res_all["overall"]),
                "ood_dev": ood_dev_greedy,
                "by_family": by_family,
                "sampled_3seed": sampled_3seed,
                "wc_ood_audit": (
                    {
                        "rows": int(wc_summary["rows"]),
                        "any_flag_pct": round(float(wc_summary["wc_any_flag_pct"]), 2),
                        "fully_grounded_pct": round(float(wc_summary["fully_grounded_pct"]), 2),
                        "cites_two_pct": round(float(wc_summary["cites_two_measurements_pct"]), 2),
                        "bounds_ok_pct": round(float(wc_summary["bounds_ok_pct"]), 2),
                        "schema_valid_pct": round(float(wc_summary["schema_valid_pct"]), 2),
                        "by_policy_pct": {
                            WC_POLICY_SHORT.get(pid, pid): round(float(pct), 2)
                            for pid, pct in wc_summary.get("wc_flag_pct", {}).items()
                        },
                    }
                    if wc_summary
                    else None
                ),
            }
        )

    present_keys = [m["key"] for m in models_out]
    flagship_key = next(
        (k for k in ("armF_r9", "armF_final", "armE_r9", "armG_final", "armD", "armC", "armA", "armB") if k in present_keys),
        "base",
    )

    # Tree-packing step-time speedup (measured on H100 POC benchmark)
    poc_candidates = [
        UNBLOCKSIM_ROOT / "data_full" / "poc_tree_benchmark.json",
        Path("/tmp/hf-stage/dataset/poc_tree_benchmark.json"),
    ]
    tree_benchmark = None
    for poc_path in poc_candidates:
        if poc_path.is_file():
            pb = json.loads(poc_path.read_text(encoding="utf-8"))
            flat_d = pb.get("flat", {})
            tree_d = pb.get("tree", {})
            cgc_d = pb.get("tree_cgc", {})
            tree_benchmark = {
                "flat_tokens_per_step": int(pb.get("flat_tokens_per_step", flat_d.get("tokens_seen", 91899))),
                "tree_tokens_per_step": int(pb.get("tree_tokens_per_step", tree_d.get("tokens_seen", 19862))),
                "token_reduction_x": round(
                    float(
                        pb.get(
                            "token_reduction_factor",
                            flat_d.get("tokens_seen", 91899) / max(1, tree_d.get("tokens_seen", 19862)),
                        )
                    ),
                    2,
                ),
                "flat_step_s": round(float(pb.get("flat_step_seconds", flat_d.get("step_time_seconds", 4.16))), 2),
                "tree_step_s": round(float(pb.get("tree_step_seconds", tree_d.get("step_time_seconds", 1.21))), 2),
                "tree_cgc_step_s": round(float(pb.get("tree_cgc_step_seconds", cgc_d.get("step_time_seconds", 0.74))), 2),
                "speedup_x": round(
                    float(
                        pb.get(
                            "tree_cgc_speedup_over_flat",
                            flat_d.get("step_time_seconds", 4.15698) / max(0.01, cgc_d.get("step_time_seconds", 0.73776)),
                        )
                    ),
                    2,
                ),
            }
            break

    # White Circle offline training merge stats (Iter-1 + Iter-2)
    wc_train_summary = None
    wc_train_path = data_dir / "train_offline_grpo_wc.summary.json"
    if wc_train_path.is_file():
        wc_train_summary = json.loads(wc_train_path.read_text(encoding="utf-8"))

    wc_train_iter2_summary = None
    wc_iter2_path = Path("/tmp/halo-v4-work/data_v4_12k/train_v4_12k_iter2_wc.summary.json")
    if wc_iter2_path.is_file():
        wc_train_iter2_summary = json.loads(wc_iter2_path.read_text(encoding="utf-8"))

    v3_rollouts = int(dataset_stats.get("rollouts_total_certified", 130400))
    total_rollouts = v3_rollouts + v4_rollouts_extra

    metrics_payload = {
        "version": "v4",
        "hf_org": "farceexowatt",
        "flagship_key": flagship_key,
        "has_armD": "armD" in present_keys,
        "has_v4": "armF_r9" in present_keys,
        "dataset": {
            "id_count": len(decs_id),
            "ood_dev_count": 100,
            "ood_count": len(decs_ood),
            "all_count": len(decs_all),
            "train_groups": 12000,
            "train_groups_v3": 4000,
            "train_groups_v4_extra": 8000,
            "rollouts_certified": total_rollouts,
            "rollouts_certified_v3": v3_rollouts,
            "id_families": dataset_stats.get("split_families", {}).get("eval_id", []),
            "ood_families": dataset_stats.get("split_families", {}).get("eval_ood", []),
            "family_labels": FAMILY_LABELS,
        },
        "models": models_out,
        "diloco": _load_diloco_curves(work_dir),
        "general_evals": _load_general_evals(repo_data_v3, repo_data_v4, work_dir),
        "tree_benchmark": tree_benchmark,
        "wc_train_summary": wc_train_summary,
        "wc_train_iter2_summary": wc_train_iter2_summary,
        "wc_campaign": wc_campaign,
        "wc_policies": WC_POLICY_SHORT,
    }

    (out_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, separators=(",", ":"), ensure_ascii=False),
        encoding="utf-8",
    )

    # Build explorer.json with ALL 760 eval scenarios (400 ID + 360 Sealed OOD).
    # Keep top 9 most informative models in the per-scenario explorer so explorer.json stays < 9.5 MB.
    explorer_model_keys = [k for k in EXPLORER_FEATURED_KEYS if k in scored_decisions]
    explorer_specs = [s for s in MODEL_SPECS if s["key"] in explorer_model_keys]

    def _build_explorer(specs_for_explorer: list[dict[str, Any]], max_resp_chars: int) -> dict[str, Any]:
        explorer_scenarios: list[dict[str, Any]] = []
        all_failure_modes: set[str] = set()
        all_families: list[str] = []
        seen_fams: set[str] = set()

        for split_name, decs in (("id", decs_id), ("ood", decs_ood)):
            for dec in decs:
                sid = str(dec["id"])
                scen = dec["scenario"]
                obs = dec["observation"]
                cf = dec["counterfactuals"]
                fam = str(scen["family"])
                fail_mode = str(obs.get("failure", "unknown"))
                all_failure_modes.add(fail_mode)
                if fam not in seen_fams:
                    seen_fams.add(fam)
                    all_families.append(fam)

                action_rewards = {a: round(float(cf["action_rewards"][a]), 4) for a in ACTION_NAMES}
                action_success: dict[str, float] = {}
                action_viol: dict[str, float] = {}
                rollouts = cf.get("action_rollouts", {})
                for a in ACTION_NAMES:
                    rlist = rollouts.get(a, [])
                    if rlist:
                        action_success[a] = round(
                            sum(1.0 for r in rlist if r.get("success")) / len(rlist), 3
                        )
                        action_viol[a] = round(
                            sum(1.0 for r in rlist if r.get("safety_violation")) / len(rlist), 3
                        )
                    else:
                        action_success[a] = round(float(cf["action_success_rates"][a]), 3)
                        action_viol[a] = 0.0

                model_preds: dict[str, Any] = {}
                for spec in specs_for_explorer:
                    mkey = spec["key"]
                    ev_row = scored_decisions[mkey].get(sid)
                    if ev_row is None:
                        continue
                    resp_str = raw_responses[mkey].get(sid, "")
                    wc_key = spec.get("wc_policy_key")
                    wc_v = wc_verdict_map.get((sid, wc_key)) if wc_key else None
                    model_preds[mkey] = _slim_prediction(resp_str, ev_row, wc_v, max_chars=max_resp_chars)

                explorer_scenarios.append(
                    {
                        "id": sid,
                        "split": split_name,
                        "family": fam,
                        "family_label": FAMILY_LABELS.get(fam, fam),
                        "scenario_mode": str(scen.get("mode", "")),
                        "failure": fail_mode,
                        "feasible": bool(scen.get("feasible", True)),
                        "infeasible_kind": scen.get("infeasible_kind"),
                        "gold_action": str(cf["gold_action"]),
                        "acceptable_actions": list(cf.get("acceptable_actions", [])),
                        "best_gap": round(float(cf.get("best_gap", 0.0)), 4),
                        "prompt_json": _slim_prompt_json(dec),
                        "rewards": action_rewards,
                        "success_rates": action_success,
                        "violation_rates": action_viol,
                        "models": model_preds,
                    }
                )

        model_lookup = {m["key"]: m for m in models_out}
        return {
            "version": "v4",
            "flagship_key": flagship_key,
            "total_models_in_scorecard": len(models_out),
            "actions": list(ACTION_NAMES),
            "action_descriptions": ACTION_DESCRIPTIONS,
            "families": [
                {
                    "key": f,
                    "label": FAMILY_LABELS.get(f, f),
                    "split": "ood" if f in metrics_payload["dataset"]["ood_families"] else "id",
                }
                for f in all_families
            ],
            "failure_modes": sorted(all_failure_modes),
            "models": [
                {
                    "key": k,
                    "label": model_lookup[k]["label"],
                    "short": model_lookup[k]["short"],
                    "group": model_lookup[k]["group"],
                    "color": model_lookup[k]["color"],
                }
                for k in explorer_model_keys
                if k in model_lookup
            ],
            "scenarios": explorer_scenarios,
        }

    # First try with 440-char response budget; trim to 320 chars if > 9.5 MB
    explorer_payload = _build_explorer(explorer_specs, max_resp_chars=440)
    explorer_text = json.dumps(explorer_payload, separators=(",", ":"), ensure_ascii=False)
    if len(explorer_text.encode("utf-8")) > int(9.5 * 1024 * 1024):
        explorer_payload = _build_explorer(explorer_specs, max_resp_chars=300)
        explorer_text = json.dumps(explorer_payload, separators=(",", ":"), ensure_ascii=False)

    (out_dir / "explorer.json").write_text(explorer_text, encoding="utf-8")

    m_size = (out_dir / "metrics.json").stat().st_size
    e_size = (out_dir / "explorer.json").stat().st_size
    print(f"Wrote {out_dir / 'metrics.json'} ({m_size / 1024:.1f} KB)")
    print(
        f"Wrote {out_dir / 'explorer.json'} ({e_size / (1024 * 1024):.2f} MB, "
        f"{len(explorer_payload['scenarios'])} scenarios, {len(explorer_payload['models'])} explorer models)"
    )
    print(f"Models in metrics.json ({len(models_out)}): {', '.join(m['key'] for m in models_out)}")
    print(f"Flagship model: {flagship_key} (has_v4={metrics_payload['has_v4']})")
    print(
        f"White Circle total campaign checks: {wc_campaign['total_checks']} "
        f"(api_calls={wc_campaign['total_api_calls']}, errors={wc_campaign['total_errors']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
