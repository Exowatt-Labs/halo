# Submission — UnblockSim V4 Grand Champion (`armF_r9`) in Halo

<!-- One page at most (<=60 lines). In sync with competition/submission.yaml; every number appears in the manifest. -->

- **Track:** `ft-mistral` (`mistralai/Ministral-3-8B-Instruct-2512-BF16`) · **Partner tracks:** `white-circle`, `modal`, `nebius`
- **Model:** `mistralai/Ministral-3-8B-Instruct-2512-BF16` · **Team lead:** `@astherath` · **Team:** `@astherath` (Felipe Arce), `@collinrijock` (Collin Rijock)
- **Public fork & branch:** `Exowatt-Labs/halo` (`competition`) · **Status:** `final_review: true`
- **Links:** [Model (`armF_r9`)](https://huggingface.co/farceexowatt/ministral-3-8b-unblocksim-v3-halo) · [Dataset (12k+860)](https://huggingface.co/datasets/farceexowatt/unblocksim-v3) · [Writeup Space](https://huggingface.co/spaces/farceexowatt/unblocksim-halo-v3) ([direct](https://farceexowatt-unblocksim-halo-v3.static.hf.space/writeup.html)) · [Trajectories](https://huggingface.co/datasets/farceexowatt/unblocksim-v3/resolve/main/trajectories.tar.gz) · [X post](https://x.com/astherath/status/2130321279383453713)

## What changed and why

We built **UnblockSim**, a clean-room, family-blind 6-DOF MuJoCo robotic recovery benchmark (`12,860` scenes, `322,400` certified paired physics rollouts: `12,000` zero-overlap train across 8 families, `400` ID, `100` OOD-dev, `360` strictly sealed OOD across 3 unseen families; `0` duplicates). Four Halo extensions produce our **V4 Grand Champion `armF_r9`** (`v4-armF-champion-iter2-12k-r64-svd`, Round 9 merged LoRA `r=64` adapter):
1. **Tree-Packed Offline GRPO** (`halo/data/collators/tree_grpo_collator.py`): packs each shared telemetry prefix once with a 4D block-causal tree mask — **`5.63×` faster** step time on H100 (`0.738s` vs `4.157s`) and `8.85%` lower peak VRAM (`0.00046` eval-loss parity).
2. **Tree-CGC-DAPO v3/v4** (`halo/trainers/grpo/offline/`): full-group ListNet ranking + soft gap-gated multi-positive SFT + `1,600` untruncated general/Tulu-3-IF self-distillation replay rows (swept up to `2,600` in Arm G).
3. **2-Iteration On-Policy White Circle 5-Policy Gating**: `7,986` live SDK checks (`0` errors) across Iter-1 (`3,200` base rollouts → `907` gated), Iter-2 (`2,626` Arm D hard mistakes → `1,294` gated), and `6` sealed OOD models (`2,160` checks) — slashing OOD flags **`-36%` relative** (`19.44%` Arm A → `12.50%` `armF_r9`; `11.11%` Arm G), with `0.0%` safety-bypass/contradiction/loop flags, `0.28%` obstacle-in-way (`5×` drop), `100%` JSON, `98.3%` bounds, and `99.4%` grounded citations.
4. **CUDA-Accelerated Halo-DiLoCo `lora_stack_svd`** (`halo/distributed/diloco.py`): thin QR+SVD on GPU (`3.9×` faster r=64 sync: `290s → 74s`), **`22×` lower** mean LoRA product merge error than TIES (`0.00307–0.00535` vs `0.06753`; Arm G R11 `3.93e-9`, Arm F R17 `6.51e-7`), and **`98.67%`** DDP sync byte savings across `4× H200`.

## Headline results (15-model comparative study; canonical greedy scorer on 760 scenes + 1,410 general items)

| Model / Arm | ID Exact | OOD Exact | ALL Exact | ALL Near-Opt | ALL Rew | ALL Succ | Esc F1 | JSON |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Ministral-3-8B Base** | 8.50% | 7.50% | **8.03%** | 15.53% | -0.478 | 18.6% | 0.0% | 48.3% |
| Top Nebius Frontiers: **Qwen3.8-27B** / **GPT-OSS-120B** | 30.75% / 23.50% | 19.44% / 24.44% | **25.39%** / **23.95%** | 36.3% / 32.9% | +0.131 / +0.103 | 44.5% / 42.2% | 0.0% / 1.9% | 99.7% / 99.9% |
| Other 4 Nebius APIs (DS-V4.1 / Qwen3-30B / Gemma-27B / DS-Pro) | 11.0–21.8% | 12.8–24.4% | **11.84–22.89%** | 16.1–34.9% | -0.610 to +0.007 | 16.7–38.0% | 0.0–2.9% | 29.9–100% |
| Halo V3 Arms: **B** (TIES) → **A** (SVD) → **C** (+WC) → **D** (+1k Rep) | 75.5–84.0% | 52.5–68.1% | **64.61→75.53%** | 76.2–86.1% | +0.527→+0.672 | 76.8–86.1% | 80.5–89.6% | 95.7–99.7% |
| Halo V4 Arms: **Arm G** (2.6k Rep) / **Arm E R9** / **Arm F 2ep** | 85.0 / 87.8 / 87.3% | 66.9 / 66.9 / 66.7% | **76.45 / 77.89 / 77.50%** | 85.9 / 86.1 / 85.8% | +0.653–+0.673 | 85.5–86.9% | 91.8–93.5% | 97.2–99.5% |
| **Grand Champion `armF_r9` (12k + Iter-2 WC + r=64 + CUDA SVD)** | **87.25%** | **69.17%** | **78.68%** | **86.71%** | **+0.685** | **88.2%** | **92.2%** | **99.9%** |

- **OOD-dev & 3-Seed Stability (`T=0.7`, seeds 17/29/41):** `armF_r9` scores `73.00%` exact / `85.00%` near-opt on OOD-dev (`n=100`); 3-seed sampled ALL **`70.53 ± 0.98%`** exact / `80.44 ± 0.97%` near-opt (ID `78.92 ± 1.59%`, OOD `61.20 ± 0.92%` exact / `71.11 ± 0.99%` near-opt; Base `8.25 ± 0.27%`).
- **General-Capability Pareto (`1,410` items):** `armF_r9` holds GSM8K `95.00→94.33%` (`-0.67 pp`), MMLU `73.68→72.11%` (`-1.58 pp`), Tool-Use `100%`, `0.0%` JSON leakage, IFEval loose `59.7→57.0%` / strict `55.3→49.7%` (`-5.67 pp`). **Arm G** (`2,600` replay) **beats Base** on GSM8K (`95.33% vs 94.67%`) and IFEval loose (`62.33% vs 60.00%`), strict `-2.00 pp`, and lowest WC flags (`11.11%`).

## Platforms used

| Platform | Role, Volume & Evidence |
| --- | --- |
| **Hugging Face Jobs, Storage & Spaces** | `$150/$150` credits: `4× H200` DiLoCo training (8 arms B–G), `1× H200` 4-pass evals & general evals, bucket checkpoints, public model/dataset/Space. |
| **White Circle 5-Policy API** | `7,986` live SDK checks (`0` errors): Iter-1 (`3,200`) + Iter-2 (`2,626`) training reward gating + `6` sealed OOD audits (`2,160` rows). |
| **Modal** | `$30.00` Starter credit (`+$0.64` metered overage): `1× H100` `5.63×` tree-packing POC, v1/v2 prototyping, final `1× H200` Arm G & `armF_r9` general evals. |
| **Nebius Token Factory** | `4,560` zero-shot API calls benchmarking `6` frontier models (`Qwen3.8-27B`, `gpt-oss-120b`, `DeepSeek-V4.1-Flash`, `Qwen3-30B-A3B`, `Gemma-3-27B`, `DeepSeek-V4-Pro`). |

## Reproduce (unmodified Halo `base_commit`, 1× H200, ~35 min, no tokens)

```bash
curl -fsSL https://huggingface.co/datasets/farceexowatt/unblocksim-v3/resolve/main/eval_standalone.py -o /tmp/unblocksim_eval_standalone.py && \
python /tmp/unblocksim_eval_standalone.py --compare-base --adapters armF_r9=farceexowatt/ministral-3-8b-unblocksim-v3-halo \
  --eval-dir hf://farceexowatt/unblocksim-v3 --splits id ood --seeds 17,29,41 --repeats 3 --out-dir /tmp/unblocksim-v4-eval
```

## What it builds on

whitecircle/halo (`37fee13f`), Ministral 3 8B, MuJoCo, ListNet, DAPO, DiLoCo, TIES (baseline only), White Circle API, Tulu-3 / UltraChat / GSM8K / ARC / Glaive replay data, i2rt OpenYAM MJCF (Space videos only). Full list in `builds_on`.

## Limits

Simulation only, single-turn decisions; strict IFEval −5.67 pp (Arm G −2.00 pp); sampled accuracy ~8 pp below greedy; 18.1 pp ID-to-OOD gap. Details in `limitations`.

## Acknowledgment

- Rules read and accepted by: @astherath, 2026-12-07

