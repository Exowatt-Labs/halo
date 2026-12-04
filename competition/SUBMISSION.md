# Submission — UnblockSim v3 & Tree-CGC-DAPO v3 in Halo

<!-- One page at most. In sync with competition/submission.yaml; every number appears in the manifest. -->

- **Track:** `ft-mistral` (`mistralai/Ministral-3-8B-Instruct-2512-BF16`) · **Partner tracks:** `white-circle`, `modal`, `nebius`
- **Team lead:** `@astherath` · **Public fork & branch:** `Exowatt-Labs/halo` (`competition`) · **Status:** `final_review: false`
- **Links:** [Model](https://huggingface.co/farceexowatt/ministral-3-8b-unblocksim-v3-halo) · [Dataset](https://huggingface.co/datasets/farceexowatt/unblocksim-v3) · [Writeup Space](https://huggingface.co/spaces/farceexowatt/unblocksim-halo-v3) · [Trajectories](https://huggingface.co/datasets/farceexowatt/unblocksim-v3/resolve/main/trajectories.tar.gz)

## What changed and why

We built **UnblockSim v3**, a clean-room, family-blind 6-DOF MuJoCo robotic recovery benchmark (`4,860` scenes, `130,400` paired rollouts: `4,000` train across 8 families, `400` ID, `100` OOD-dev, `360` sealed OOD across 3 unseen families; `0` train-eval overlaps). Four Halo extensions power the V3 champion (**Arm D**, `v3-champion-wc-longreplay-svd`):

1. **Tree-Packed Offline GRPO** (`halo/data/collators/tree_grpo_collator.py`, `halo/trainers/grpo/offline/`): encodes each shared telemetry prefix once via a 4D block-causal tree mask (`5.6x` step speedup on H100, `0.738s` vs `4.157s`; `-8.9%` peak VRAM; held-out loss diff `0.00046` vs `0.00086`).
2. **Tree-CGC-DAPO v3**: full-group ListNet ranking, soft gap-gated multi-positive SFT, and `1,000` untruncated general-capability replay rows (UltraChat/GSM8K/Glaive train splits).
3. **White Circle 5-Policy Gate**: live SDK audit of `3,200` base rollouts (`0` errors, `28.3%` flagged -> `907` negative counterfactuals gated) plus `1,440` sealed OOD audits.
4. **Gauge-Invariant Halo-DiLoCo (`lora_stack_svd`)** (`halo/distributed/diloco.py`): cuts mean LoRA product merge error `22x` vs TIES (`0.00314` vs `0.06753`, final round `1.02e-7`, `97.3%` sync byte savings across 4x H200, `4/4` quorum).

## Results (1x H200, greedy; invalid JSON = reward -1.0 and violation)

| Model | ID Exact | OOD Exact | ALL Exact | ALL Near-Opt | ALL Reward | ALL Succ | ALL Viol |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ministral-3-8B Base | 8.50% | 7.50% | 8.03% | 15.53% | -0.4781 | 18.61% | 73.84% |
| Gemma-3-27B-IT (Nebius) | 19.75% | 12.78% | 16.45% | 29.21% | -0.0449 | 32.87% | 59.00% |
| Qwen3-30B-A3B (Nebius) | 21.75% | 20.28% | 21.05% | 34.87% | +0.0072 | 38.03% | 55.26% |
| DeepSeek-V4.1-Flash (Nebius) | 21.50% | 24.44% | 22.89% | 28.03% | -0.2957 | 30.26% | 63.97% |
| DeepSeek-V4-Pro (Nebius) | 11.00% | 12.78% | 11.84% | 16.05% | -0.6100 | 16.68% | 79.34% |
| GPT-OSS-120B (Nebius) | 23.50% | 24.44% | 23.95% | 32.89% | +0.1032 | 42.16% | 45.74% |
| Arm B: v2-obj + TIES | 75.50% | 52.50% | 64.61% | 76.18% | +0.5271 | 76.82% | 18.47% |
| Arm A: v3 + short replay + SVD | 84.00% | 65.83% | 75.39% | 84.34% | +0.6476 | 84.58% | 12.68% |
| Arm C: v3 + WC + short replay + SVD | 83.25% | 65.56% | 74.87% | 83.68% | +0.6536 | 85.34% | 10.74% |
| **Arm D: Champion (+WC+LongReplay+SVD)** | **82.25%** | **68.06%** | **75.53%** | **86.05%** | **+0.6723** | **86.11%** | **10.24%** |

- **Stability & safety:** 3-seed sampled (`temp=0.7`, seeds `17/29/41`) Arm D hits `66.4 +/- 0.8%` exact (`77.1 +/- 0.6%` near-opt) ALL vs Base `8.3 +/- 0.3%`. Greedy Esc F1 `94.7%` ID / `83.7%` OOD; Valid JSON `100.0%` ID / `99.4%` OOD. White Circle OOD audits show Arm C cuts flags `19.4% -> 14.4%` (`-26%` rel.) vs Arm A; Arm D cuts obstacle flags `5x` (`0.28%`), holds safety-bypass at `0.0%`, and reaches `98.9%` grounding (`78.6%` `>=2`-sensor citations).
- **General retention (`1,410` items):** Arm D matches Base on GSM8K (`95.0%`), Tool-Use (`100.0%`), and JSON leakage (`0.0%`), holds MMLU (`73.7% -> 72.5%`), and recovers `+14.0 pp` on IFEval strict over Arm A (`35.0% -> 49.0%`; loose `57.3%`).

## Platforms used

| Platform | Workload | Purpose |
|---|---|---|
| **White Circle** (`white-circle`) | 5 policies, `4,640` SDK audits (`0` errors) | Train-time negative gate (`907` gated) & causal OOD audit |
| **Hugging Face** (Jobs/Hub/Space) | `4x H200` DiLoCo (Arms B–D), `1x H200` evals | Training, multi-seed & general evals, model/dataset/Space hosting |
| **Modal** (`modal`) | `1x H100` tree-packing POC + v1/v2 runs | Verified `5.6x` speedup & `-8.9%` VRAM before H200 scaling |
| **Nebius** (`nebius`) | `5` frontier models x `760` scenes (`3,800` calls) | Zero-shot baselines (`gpt-oss-120b`, `Qwen3-30B`, `DeepSeek`, `Gemma-3`) |

## Reproduce (unmodified `base_commit`, no installs/tokens, ~35 min on 1x H200)

```bash
bash -c 'curl -fsSL https://huggingface.co/datasets/farceexowatt/unblocksim-v3/resolve/main/eval_standalone.py \
  -o /tmp/unblocksim_eval_standalone.py && python /tmp/unblocksim_eval_standalone.py --compare-base \
  --adapters armD=farceexowatt/ministral-3-8b-unblocksim-v3-halo \
  --eval-dir hf://farceexowatt/unblocksim-v3 --splits id ood --seeds 17,29,41 --repeats 3 \
  --out-dir /tmp/unblocksim-v3-eval'
```

## Reuse, limitations, and acknowledgment

Builds on `whitecircle/halo` (`37fee13`), `Ministral-3-8B-Instruct-2512-BF16`, MuJoCo, ListNet/LiPO, DAPO, DiLoCo, TIES-Merging, White Circle SDK, UltraChat/GSM8K/MMLU/IFEval/Glaive, and i2rt OpenYAM (Space video illustration only). **Limitations:** IFEval strict remains `-7.3 pp` vs Base (`56.3% -> 49.0%`); simulation-only single-turn MuJoCo; `temp=0.7` trails greedy by `~9.2 pp`; sealed OOD trails ID by `14.2 pp`. Built with `phi` (`claude-opus-5-5`, `gemini-4-neon`, `luna`, `claude-sonnet-5`); sanitized session archive (`3,803` entries) is linked above.
