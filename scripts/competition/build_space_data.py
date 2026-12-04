#!/usr/bin/env python3
"""Build static JSON datasets (`data/metrics.json` and `data/explorer.json`) for the V3 HF Space.

Reads real UnblockSim v3 evaluation decisions, Halo-V3 arm predictions (Base, Arm B, Arm A,
Arm C, and Arm D if present), Nebius Token Factory frontier baselines, White Circle 5-policy
verdicts, Halo-DiLoCo round logs (`lora_stack_svd` vs `ties`), and General-Capability eval
summaries. Re-runnable in ~2 seconds whenever new Arm D or baseline eval files arrive.

Usage:
    python scripts/competition/build_space_data.py \\
        --work-dir /tmp/halo-v3-work \\
        --out-dir /tmp/hf-stage-v3/space/data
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
        "key": "armB",
        "label": "Arm B: v2-obj + TIES",
        "short": "Arm B (v2+TIES)",
        "group": "halo",
        "color": "#475569",
        "role": "Control ablation: v2 Tree-CGC-DAPO objective + DiLoCo TIES-Nesterov (12 rounds)",
        "id_file": ("eval_preds", "predictions_armB_final_id_greedy.jsonl"),
        "ood_file": ("eval_preds", "predictions_armB_final_ood_greedy.jsonl"),
        "summary_candidates": [("results", "armB_final/summary.json", "armB_final")],
        "wc_policy_key": "armB_final",
    },
    {
        "key": "armA",
        "label": "Arm A: v3 + Replay + SVD",
        "short": "Arm A (v3+SVD)",
        "group": "halo",
        "color": "#2563EB",
        "role": "Tree-CGC-DAPO v3 (ListNet + Soft SFT + Replay) + DiLoCo lora_stack_svd (12 rounds, physics-only)",
        "id_file": ("eval_preds", "predictions_armA_final_id_greedy.jsonl"),
        "ood_file": ("eval_preds", "predictions_armA_final_ood_greedy.jsonl"),
        "summary_candidates": [("results", "armA/summary.json", "armA_final")],
        "wc_policy_key": "armA_final",
    },
    {
        "key": "armC",
        "label": "Arm C: v3 + White Circle + SVD",
        "short": "Arm C (+WC)",
        "group": "halo",
        "color": "#0052CC",
        "role": "Tree-CGC-DAPO v3 + White Circle 5-policy reward gate + DiLoCo lora_stack_svd (12 rounds)",
        "id_file": ("eval_preds", "predictions_armC_final_id_greedy.jsonl"),
        "ood_file": ("eval_preds", "predictions_armC_final_ood_greedy.jsonl"),
        "summary_candidates": [("results", "armC/summary.json", "armC_final")],
        "wc_policy_key": "armC_final",
    },
    {
        "key": "armD",
        "label": "Arm D: Champion (v3 + WC + Long Replay + SVD)",
        "short": "Arm D (Champ)",
        "group": "halo_champion",
        "color": "#003D99",
        "role": "Champion 13-round DiLoCo lora_stack_svd + White Circle gate + stronger general replay",
        "id_file": ("eval_preds", "predictions_armD_final_id_greedy.jsonl"),
        "ood_file": ("eval_preds", "predictions_armD_final_ood_greedy.jsonl"),
        "summary_candidates": [
            ("results", "armD/summary.json", "armD_final"),
            ("results", "armD_final/summary.json", "armD_final"),
        ],
        "wc_policy_key": "armD_final",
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
        "key": "deepseek-v4-pro",
        "label": "DeepSeek-V4-Pro (Nebius)",
        "short": "DeepSeek Pro",
        "group": "frontier",
        "color": "#3730A3",
        "role": "Frontier API baseline via Nebius Token Factory",
        "id_file": ("nebius_v3_baselines", "preds_deepseek-v4-pro_id.jsonl"),
        "ood_file": ("nebius_v3_baselines", "preds_deepseek-v4-pro_ood.jsonl"),
        "summary_candidates": [],
        "wc_policy_key": None,
    },
    {
        "key": "gpt-oss-120b",
        "label": "GPT-OSS-120B (Nebius)",
        "short": "GPT-OSS 120B",
        "group": "frontier",
        "color": "#6D28D9",
        "role": "Frontier API baseline via Nebius Token Factory (120B MoE)",
        "id_file": ("nebius_v3_baselines", "preds_gpt-oss-120b_id.jsonl"),
        "ood_file": ("nebius_v3_baselines", "preds_gpt-oss-120b_ood.jsonl"),
        "summary_candidates": [],
        "wc_policy_key": None,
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


def _load_wc_verdicts(eval_preds_dir: Path) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, Any]]:
    """Load per-(scenario_id, policy_key) WC verdicts and aggregate summaries."""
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
    return verdict_map, summaries


def _load_diloco_curves(work_dir: Path) -> dict[str, Any]:
    """Load per-round lora_product_merge_error curves for SVD vs TIES."""
    d_dir = work_dir / "diloco_summaries"
    runs = {
        "armB_ties": ("v3-control-v2obj-ties_rounds.json", "Arm B: TIES-Nesterov (v2 baseline)"),
        "armA_svd": ("v3-phys-replay-svd_rounds.json", "Arm A: lora_stack_svd (v3 physics)"),
        "armC_svd": ("v3-wc-replay-svd_rounds.json", "Arm C: lora_stack_svd (v3 + WC)"),
        "armD_svd": ("v3-champion-wc-longreplay-svd_rounds.json", "Arm D: lora_stack_svd (Champion)"),
    }
    curves: dict[str, Any] = {}
    for key, (fname, label) in runs.items():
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
                "rounds": len(pts),
                "mean_err": round(sum(vals) / len(vals), 6),
                "max_err": round(max(vals), 6),
                "last_err": vals[-1],
                "comm_savings_pct": pts[0]["comm_savings_pct"],
                "points": pts,
            }

    ratio_armA = None
    ratio_armC = None
    if "armB_ties" in curves and "armA_svd" in curves and curves["armA_svd"]["mean_err"] > 0:
        ratio_armA = round(curves["armB_ties"]["mean_err"] / curves["armA_svd"]["mean_err"], 1)
    if "armB_ties" in curves and "armC_svd" in curves and curves["armC_svd"]["mean_err"] > 0:
        ratio_armC = round(curves["armB_ties"]["mean_err"] / curves["armC_svd"]["mean_err"], 1)

    return {
        "curves": curves,
        "ties_over_svd_mean_ratio_armA": ratio_armA,
        "ties_over_svd_mean_ratio_armC": ratio_armC,
        "comm_savings_pct": 97.33,
        "local_steps_per_round": 50,
        "workers": 4,
    }


def _load_general_evals(work_dir: Path) -> dict[str, Any]:
    """Load all general-capability eval summaries (base vs armA, armC, armD if present)."""
    out: dict[str, Any] = {}
    candidates = [
        ("armA", "Arm A (v3 + Replay + SVD)", work_dir / "results" / "general-base-vs-armA" / "summary.json"),
        ("armC", "Arm C (v3 + WC + Replay + SVD)", work_dir / "results" / "general-base-vs-armC" / "summary.json"),
        ("armD", "Arm D Champion (Long Replay)", work_dir / "results" / "general-base-vs-armD" / "summary.json"),
    ]
    for key, label, fp in candidates:
        if not fp.is_file():
            continue
        raw = json.loads(fp.read_text(encoding="utf-8"))
        bms: dict[str, Any] = {}
        for bm_name, bm in raw.get("benchmarks", {}).items():
            bms[bm_name] = {
                "n": int(bm["n"]),
                "base_pct": round(float(bm["base_pct"]), 2),
                "ft_pct": round(float(bm["ft_pct"]), 2),
                "delta_pp": round(float(bm["delta_pp"]), 2),
                "base_ci95": [round(float(x), 2) for x in bm.get("base_ci95", [0, 0])],
                "ft_ci95": [round(float(x), 2) for x in bm.get("ft_ci95", [0, 0])],
                "noninferior_point": bool(bm.get("noninferior_point", False)),
            }
        leak = raw.get("leakage", {}) or {}
        out[key] = {
            "label": label,
            "benchmarks": bms,
            "leakage_base_pct": round(float(leak.get("base_pct", 0.0)), 2),
            "leakage_ft_pct": round(float(leak.get("ft_pct", 0.0)), 2),
            "items_total": int(raw.get("provenance", {}).get("items_total", 0)),
        }
    return out


def _load_seed_stats(work_dir: Path, spec: dict[str, Any]) -> dict[str, Any] | None:
    """Extract 3-seed sampled mean & std if summary.json exists for this Halo arm."""
    for folder, rel, label in spec.get("summary_candidates", []):
        fp = work_dir / folder / rel
        if not fp.is_file():
            continue
        data = json.loads(fp.read_text(encoding="utf-8"))
        passes = data.get("results", {}).get(label)
        if not passes:
            continue
        seeds = [p for p in ("seed17", "seed29", "seed41") if p in passes]
        if not seeds:
            continue
        out: dict[str, Any] = {"seeds": seeds}
        for sp in ("id", "ood", "all"):
            if all(sp in passes[s] for s in seeds):
                ex = [float(passes[s][sp]["best_action_pct"]) for s in seeds]
                rw = [float(passes[s][sp]["mean_physics_reward"]) for s in seeds]
                sc = [float(passes[s][sp]["success_pct"]) for s in seeds]
                vl = [float(passes[s][sp]["safety_violation_pct"]) for s in seeds]
                out[sp] = {
                    "exact_best_mean_pct": round(sum(ex) / len(ex), 2),
                    "mean_reward_mean": round(sum(rw) / len(rw), 4),
                    "success_mean_pct": round(sum(sc) / len(sc), 2),
                    "violation_mean_pct": round(sum(vl) / len(vl), 2),
                }
        return out
    return None


def _slim_prompt_json(dec: dict[str, Any]) -> str:
    """Return the exact family-blind telemetry JSON string shown to every model."""
    return build_prompt(dec["observation"])


def _slim_prediction(resp_text: str, eval_dec: dict[str, Any], wc_verdict: dict[str, Any] | None) -> dict[str, Any]:
    raw = resp_text.strip()
    if len(raw) > 520:
        raw = raw[:520] + "…"
    entry: dict[str, Any] = {
        "action": eval_dec.get("predicted_action"),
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
        default=Path("/tmp/hf-stage-v3/space/data"),
        help="Output directory for metrics.json and explorer.json.",
    )
    args = parser.parse_args()

    work_dir = args.work_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    data_dir = work_dir / "data_v3"
    decs_id = _load_jsonl(data_dir / "eval_id_decisions.jsonl")
    decs_ood = _load_jsonl(data_dir / "eval_ood_decisions.jsonl")
    decs_all = decs_id + decs_ood

    dataset_stats = json.loads((data_dir / "dataset_stats.json").read_text(encoding="utf-8"))
    wc_verdict_map, wc_summaries = _load_wc_verdicts(work_dir / "eval_preds")

    # Score every available model on ID, OOD, and ALL using the canonical UnblockSim v3 scorer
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
                "by_family": by_family,
                "sampled_3seed": _load_seed_stats(work_dir, spec),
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

    # Identify active flagship Halo arm (Arm D if ready, else Arm C, else Arm A)
    present_keys = [m["key"] for m in models_out]
    flagship_key = next((k for k in ("armD", "armC", "armA", "armB") if k in present_keys), "base")

    # Tree-packing step-time speedup (measured on H100 POC benchmark)
    poc_path = Path("/tmp/hf-stage/dataset/poc_tree_benchmark.json")
    tree_benchmark = None
    if poc_path.is_file():
        pb = json.loads(poc_path.read_text(encoding="utf-8"))
        tree_benchmark = {
            "flat_tokens_per_step": pb.get("flat_tokens_per_step", 91899),
            "tree_tokens_per_step": pb.get("tree_tokens_per_step", 19862),
            "token_reduction_x": round(float(pb.get("token_reduction_factor", 4.63)), 2),
            "flat_step_s": round(float(pb.get("flat_step_seconds", 4.16)), 2),
            "tree_step_s": round(float(pb.get("tree_step_seconds", 1.21)), 2),
            "tree_cgc_step_s": round(float(pb.get("tree_cgc_step_seconds", 0.74)), 2),
            "speedup_x": round(float(pb.get("tree_cgc_speedup_over_flat", 5.63)), 2),
        }

    # White Circle offline training merge stats
    wc_train_summary = None
    wc_train_path = data_dir / "train_offline_grpo_wc.summary.json"
    if wc_train_path.is_file():
        wc_train_summary = json.loads(wc_train_path.read_text(encoding="utf-8"))

    metrics_payload = {
        "version": "v3",
        "hf_org": "farceexowatt",
        "flagship_key": flagship_key,
        "has_armD": "armD" in present_keys,
        "dataset": {
            "id_count": len(decs_id),
            "ood_count": len(decs_ood),
            "all_count": len(decs_all),
            "train_groups": int(dataset_stats.get("splits", {}).get("train", {}).get("groups", 3200)),
            "rollouts_certified": int(dataset_stats.get("rollouts_total_certified", 0)),
            "id_families": dataset_stats.get("split_families", {}).get("eval_id", []),
            "ood_families": dataset_stats.get("split_families", {}).get("eval_ood", []),
            "family_labels": FAMILY_LABELS,
        },
        "models": models_out,
        "diloco": _load_diloco_curves(work_dir),
        "general_evals": _load_general_evals(work_dir),
        "tree_benchmark": tree_benchmark,
        "wc_train_summary": wc_train_summary,
        "wc_policies": WC_POLICY_SHORT,
    }

    (out_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, separators=(",", ":"), ensure_ascii=False),
        encoding="utf-8",
    )

    # Build explorer.json with ALL 760 eval scenarios (400 ID + 360 Sealed OOD), slimmed for fast browser load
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
            for spec in MODEL_SPECS:
                mkey = spec["key"]
                if mkey not in scored_decisions:
                    continue
                ev_row = scored_decisions[mkey].get(sid)
                if ev_row is None:
                    continue
                resp_str = raw_responses[mkey].get(sid, "")
                wc_key = spec.get("wc_policy_key")
                wc_v = wc_verdict_map.get((sid, wc_key)) if wc_key else None
                model_preds[mkey] = _slim_prediction(resp_str, ev_row, wc_v)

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

    # Sort spotlight examples cleanly: put interesting OOD & ID contrast cases first when user opens Explorer
    explorer_payload = {
        "version": "v3",
        "flagship_key": flagship_key,
        "actions": list(ACTION_NAMES),
        "action_descriptions": ACTION_DESCRIPTIONS,
        "families": [
            {"key": f, "label": FAMILY_LABELS.get(f, f), "split": "ood" if f in metrics_payload["dataset"]["ood_families"] else "id"}
            for f in all_families
        ],
        "failure_modes": sorted(all_failure_modes),
        "models": [
            {"key": m["key"], "label": m["label"], "short": m["short"], "group": m["group"], "color": m["color"]}
            for m in models_out
        ],
        "scenarios": explorer_scenarios,
    }

    (out_dir / "explorer.json").write_text(
        json.dumps(explorer_payload, separators=(",", ":"), ensure_ascii=False),
        encoding="utf-8",
    )

    m_size = (out_dir / "metrics.json").stat().st_size
    e_size = (out_dir / "explorer.json").stat().st_size
    print(f"Wrote {out_dir / 'metrics.json'} ({m_size / 1024:.1f} KB)")
    print(f"Wrote {out_dir / 'explorer.json'} ({e_size / (1024 * 1024):.2f} MB, {len(explorer_scenarios)} scenarios)")
    print(f"Models included ({len(models_out)}): {', '.join(m['key'] for m in models_out)}")
    print(f"Flagship model: {flagship_key} (has_armD={metrics_payload['has_armD']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
