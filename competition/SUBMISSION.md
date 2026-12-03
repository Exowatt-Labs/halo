# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-mistral` — `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Best-use tracks: Modal, Nebius Token Factory
- Team lead: @astherath
- Final-code branch: `work` in the public fork `Exowatt-Labs/halo`
- Draft status: `final_review: false`; Hugging Face repository IDs remain placeholders.

## Method and result

Tree-packed offline GRPO applies Counterfactual Group-Contrast DAPO and best-only SFT; Halo-DiLoCo uses IID family-balanced shards, KL anchoring and TIES-Nesterov. v2 R7 reached **38.5%** exact best-action accuracy over **400** ID and sealed OOD MuJoCo scenarios, against **8.5%** for the base. Training used four H100 workers; one greedy evaluation used one H100, but its RNG seed is not recorded. The H100 POC measured **5.634596616785947×** Tree-CGC-DAPO step-time speedup and **4.62×** reported compression; v2 saved **97.33%** of per-round LoRA-sync bytes. The non-IID, unanchored r7 ablation ended at **74.0%** valid JSON versus **100.0%** for v2 R7.

## How to reproduce

```bash
python scripts/competition/eval_unblocksim.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --adapter <HF_ORG>/ministral3-8b-unblocksim-tree-cgc-dapo --eval-dir hf://<HF_ORG>/unblocksim-counterfactual-grpo --expected-count 200 --temperature 0 --seed 17 --out-dir /tmp/unblocksim-eval
```

Omit `--adapter` to score the base. HF IDs are placeholders, runtime is unmeasured, and the script is absent at `base_commit`; clean-checkout compatibility and seed correspondence remain unverified.

## What it builds on

White Circle Halo; the Ministral 3 8B base model; MuJoCo; DiLoCo, TIES-Merging and DAPO.

## Platforms used

Modal: H100 POC, smoke, r1–r7, v2 and GPU evals; **$23.34** from the **$30** Starter credit (**$0** out of pocket). Nebius: four open-weight baselines, **400** scenarios each (**1,600** API calls), from the free **$100** promo balance.

## Limits

OOD mean physics reward regressed to **-0.08546074383396862** from **-0.005843379758924218** for the base, alongside more conservative escalation. The v2 run stopped at round **7/8** under its cost guard. Only one greedy evaluation is available and its RNG seed is unrecorded; clean-room tabletop MuJoCo results do not establish physical-robot transfer.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @astherath, 2026-12-03
