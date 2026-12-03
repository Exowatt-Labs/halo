# Offline GRPO

Offline GRPO trains on pre-collected, off-policy data: several completions per prompt, each with a pre-computed reward. Trainer `OfflineGRPOTrainer`, script `scripts/training/grpo/offline.py`, config `OfflineGRPOConfig` ([field reference](../../reference/configuration-reference.md#offlinegrpoconfig)).

- **Models:** decoder-only, text-only. An encoder-decoder model is refused at construction, and the script refuses an image column.
- **Parallelism:** EP, TP, EP+TP, EP+ETP, pure ETP (`ep_size=1`), CP, EP+CP, PP, PP+EP and PP+ETP.
- **CP:** full fine-tuning only. PEFT and native expert LoRA are rejected under CP, even at `kl_beta: 0`.
- **PP:** full fine-tuning with both `max_prompt_length` and `max_completion_length` set; rows pad to the two caps' sum. `use_chunked_grpo_logprobs`, `compute_metrics` and PEFT are refused ([Trainer support](../../parallelism/pipeline-parallelism.md#trainer-support)).

![Offline GRPO pipeline: per-group advantages at tokenization, then a floored per-token loss with optional k3 KL, normalized by loss_type](../../assets/diagrams/offline_grpo_pipeline.png)

## Dataset

Three conversational columns. A group is one **row**: put every completion of a prompt in one row, since two rows with the same prompt stay two groups.

| Column | Type | Contents |
|---|---|---|
| `prompt` | `list[dict]` | Message list (`{"role", "content"}`) |
| `completions` | `list[list[dict]]` | One message list per completion (typically 4–16) |
| `rewards` | `list[float]` | One reward per completion |

```jsonl
{"prompt": [{"role": "user", "content": "What is 2+2?"}], "completions": [[{"role": "assistant", "content": "4"}], [{"role": "assistant", "content": "5"}]], "rewards": [1.0, -0.5]}
```

- A singleton or exactly-tied group gets advantage 0 under every method, and so does any group whose IQR is 0 under `robust` (one success among seven failures).
- A `completions`/`rewards` length mismatch, an empty tokenized prompt, or a non-finite reward raises, naming the row or group.
- Strict templates (Qwen3.5) work: the script renders `prompt + completion` and strips the prompt.
- `system_prompt` and `prompt_suffix` are applied to the raw messages before rendering: the former inserts or verifies a leading system turn, and the latter appends to the last string-valued user turn. Both default to no change, so stored datasets keep their existing template behavior.
- A `tools_field` column is passed as `tools=`, and a `reasoning_effort_field` column as `reasoning_effort=`.
- Every split, one passed to `evaluate()` included, must be a map-style `datasets.Dataset`: the sampler cuts rows by group, and anything else raises.

`scripts/inference/reward_model/rejection_sample.py` emits this shape with `--output_format offline_grpo`. `scripts/before_training/score_offline_grpo.py` writes the `rewards` of rows that carry only `prompt` and `completions` with any reward terms, a `whitecircle` term included ([Offline GRPO](rewards/whitecircle.md#offline-grpo)).

## Configuration

```yaml
model_name_or_path: Qwen/Qwen3.6-35B-A3B
dataset:
  - path/to/gsm8k_<model>_offline_grpo.jsonl
advantage_method: quantile_norm
loss_type: dapo
kl_beta: 0.0
initial_min_log_prob: -0.5
max_prompt_length: 512
max_completion_length: 6144
expert_parallel_size: 8
learning_rate: 5.0e-06
```

Per token the default `policy_gradient_formulation: prob_weighted` trains `-(π·A)`, and `reinforce` trains `-(log π·A)`. `min_log_prob` floors the log-probs of negative-advantage rows only, below 0, ramped linearly from `initial_min_log_prob` when that is set (refused with no floor to ramp toward). `kl_beta` is the k3 KL coefficient (Schulman's KL estimator, [Reference model](#reference-model)). Types and defaults: [OfflineGRPOConfig](../../reference/configuration-reference.md#offlinegrpoconfig).

- The shipped recipes run `learning_rate: 5.0e-06`, the top of the SFT full-FT band; a wider batch helps ([sizing](../sft.md#learning-rate-and-global-batch-size)).
- Both length knobs truncate, and the tokenizer's window is pinned only when both are bounded. A completion cut at its cap gets no EOS, so it is never taught to stop there.

### Advantages

Rewards map to advantages per group at preprocessing, then clip to `[-10, 10]`.

| `advantage_method` | Formula | Best for |
|---|---|---|
| `quantile_norm` (default) | inverse normal CDF of ranks | ordinal or outlier-heavy rewards |
| `z_norm` | `(r - mean) / (std + ε)` | normal reward distributions |
| `minmax` | `2(r - min)/(max - min) - 1` | bounded `[-1, +1]` advantages |
| `quantile_uniform` | uniform from ranks | most outlier-tolerant |
| `robust` | `(r - median) / IQR` | extreme outliers |

- `best_completion_emphasis` takes `0.0` (off), a float above `1.0` (`2.0` = 2× weight) or `"auto"` (`3.0 + 2.0·std/(1.0 + std)`); any other value raises.
- `drop_degenerate_groups: true` raises if it empties the dataset. Near-ties are kept at full scale under the rank methods.

### Loss types

Each row carries the weight `w = 1/group_size`, and the loss divides by one denominator over every row of the optimizer step: all accumulation micro-batches on every data-parallel rank, a shorter last window included. How `per_device_train_batch_size`, `gradient_accumulation_steps` and the data-parallel ranks split the step's rows changes no row's weight. With `T` a row's supervised tokens and the sums over the step's rows:

| `loss_type` | Row weight in the step | Use |
|---|---|---|
| `dapo` (default) | `w·T / Σ w·T`: every token of the step at its row's `w` | the token-level form, TRL's `dapo` without importance ratios |
| `grpo` | `w / Σ w`, over the row's mean token loss | completions of very different lengths, each counting alike |
| `dr_grpo` | `w·T / (Σ w × max_completion_length)` | no length bias from the denominator; a `null` cap raises at init |

- A group counts equally only approximately. The sampler deals a group's rows across steps, and each step divides by the weights of the rows it holds, so a group's share follows how many of its rows share a step. With group sizes 4 to 16, a simulation put the largest groups about 27% above the smallest at 8 rows per step and about 3% at 64.
- `loss_type: bnpo` raises when the config is built, from a YAML, a CLI flag or Python, and names the two forms to choose from: `dapo`, the step-wide token mean, and `grpo`, every completion alike whatever its length.
- A step whose rows hold no supervised token divides its zero `dapo` numerator by 1; a weighted token count below 1 is a real denominator.
- Evaluation keeps per-batch normalization: each evaluation batch divides by its own rows, so `eval_loss` depends on `per_device_eval_batch_size` and is not the estimator the train loss is.

### Row positions

DeepSeek-V4 and the towers that scale queries by position (Mistral 4, Ministral 3 and Devstral Small 2) read a token's row index in attention. DeepSeek-V4's compressors cut KV windows at fixed indices, and the llama-4 query scale steps at a position. A left-padded row would score as another row, so these models always take the chunked scorer, which forwards each row alone, trimmed to its real tokens. `attention_reads_row_positions` decides it: the family spec's flag, or a nonzero `llama_4_scaling_beta` in the tower's `rope_parameters`. At `per_device_train_batch_size` above 1 that is one forward per row before each backward. PP's stages forward the collated batch whole, so DeepSeek-V4 under PP is refused above one row per batch.

### Memory: chunked log-probs

The default path materializes `[B, T_completion, vocab]` logits, the memory peak on wide vocabularies with long completions (twice per micro-batch where the reference is scored live). `use_chunked_grpo_logprobs: true` computes the same log-probs from `last_hidden_state` with a vocab-chunked softmax. CP always takes this path, as do the [row-position families](#row-positions). Limits: [Chunked log-probs](../async-grpo/performance.md#chunked-log-probs).

### Tree-packed Offline GRPO

`tree_packing: true` enables the separate trie-forest path; it defaults to `false`, so the established flat path is unchanged. It accepts complete prompt groups only, regroups expanded examples by `group_id`, and refuses an incomplete group rather than splitting it. The sampler assigns whole groups to one rank and one micro-batch. In tree mode `per_device_train_batch_size` and `per_device_eval_batch_size` count prompt groups, not completion rows. Context and pipeline parallelism are refused, and `disable_dropout` must remain `true` so the shared prefix has deterministic token states. Supported attention families are those registered in [`TREE_FAMILIES`](../../optimization/tree-packing.md#attention), including the native Ministral 3 text tower (`mistral3` composite with `text_config.model_type == "ministral3"`). Offline GRPO remains text-only; the script rejects image columns.

```yaml
tree_packing: true
tree_full_form: auto
predictor_gather_lm_head: true
cgc_margin_weight: 0.0
cgc_sft_weight: 0.0
```

Offline GRPO tree mode selects FA2 on Hopper (H100/H200), using the `gather` form, and FA4 on Blackwell (B200/B300), using `split` unless the model's FA4 head-dimension-256 kernel requires `gather`. Explicit FA3, `flex_attention`, SDPA and eager labels are refused for full-attention tree layers; Halo does not use FlexAttention as a Hopper tree fallback. This tree path's GPU suite is Blackwell-only, so Hopper kernel runtime still needs a targeted smoke test even though the Halo Hopper image includes FA2.

`tree_full_form: auto` selects the verified full-attention form for the resolved backend. The default predictor-gather scorer gathers unique `predictor_index` hidden states before the LM head and chunked vocabulary sweep, then maps each `target_index` back to every completion. That predecessor map includes the last shared prompt token for the first completion token. A model wrapper without the supported hidden-state backbone/head takes the full-logits selection fallback. The collator reports `flat_token_count` and `tree_token_count`; `tree_compression_ratio` is their exact ratio, aggregated across logged batches.

`TreeCGCDAPOLoss`'s DAPO term uses the same per-token PG objective and group-weighted `offline_loss` denominator as the flat path. `cgc_margin_weight > 0` adds a reference-free smooth margin between the highest-reward branch and either the lowest-reward branch (`cgc_hard_negative_mode: worst`) or the most likely lower-reward branch (`hard_neg`); groups with tied rewards are skipped. `cgc_sft_weight > 0` adds unweighted NLL over tokens of branches whose advantage is strictly above `cgc_sft_advantage_floor`, normalized by the number of those tokens. With `cgc_sft_best_only: true`, it additionally selects only maximal-reward branches in non-degenerate groups (all branches tied for the maximum are selected); the option defaults to `false`. Both weights default to zero. At `kl_beta > 0`, the optional k3 term uses the cached `ref_per_token_logps` or scores a live reference. For PEFT, `precompute_peft_ref_logps: true` (requires `tree_packing: true` and `kl_beta > 0`) runs one adapter-disabled tree sweep before training and saves its per-token reference scores, avoiding a reference forward on every training step.

`OfflineGRPOTrainer` also accepts `extra_callbacks=[...]`; the offline script's `main(extra_callbacks=...)` exposes the same injection point for callbacks such as DiLoCo.

### Tree-CGC-DAPO v3

Four optional terms extend `TreeCGCDAPOLoss`. Each is off at its default, and with all of them off the loss, its gradient and its metrics are the v2 ones bit for bit. All are tree-mode only: set with `tree_packing: false`, the config refuses them. The full objective is `L = L_DAPO + kl_beta·L_k3 + cgc_listnet_weight·L_ListNet + cgc_sft_weight·L_SFT + cgc_margin_weight·L_margin + cgc_replay_weight·L_replay`.

- **Soft best-only SFT anchor.** With `cgc_sft_best_only: true`, `cgc_sft_epsilon` widens the anchored set to the near-optimal branches `N_eps = {i : R* - R_i <= eps}` of each non-degenerate group. Above zero, it or `cgc_sft_temperature` splits the group's unit anchor mass over `N_eps` by `softmax((R_i - R*) / T)`, equally at `T = 0`. At both zero every maximal branch weighs 1, as in v2. `cgc_sft_gap_scale` scales a group's weights by `clip(Delta / scale, cgc_sft_min_weight, 1)`, where `Delta = R* - max_{j not in N_eps} R_j`, and drops a group whose branches all lie in `N_eps`. The anchor divides by the weighted token count `sum_i w_i·L_i`. These three knobs require `cgc_sft_best_only: true`, and `cgc_sft_min_weight` requires a gap scale, since each is otherwise a silent no-op. With `cgc_sft_epsilon` set, every gated group's gap exceeds epsilon, so the gate never falls below `epsilon / gap_scale`.
- **Full-group ListNet.** `cgc_listnet_weight > 0` adds `KL(softmax(R / tau_R) || softmax(x / beta_L))` over every branch of each non-degenerate group, with `tau_R = cgc_listnet_reward_temperature` and `beta_L = cgc_listnet_beta`. It reuses the tree forward's log-probs, so it costs no extra forward. The branch score `x` is the summed completion log-prob (`cgc_listnet_score: sum`) or the summed log-ratio to the reference (`ref_ratio`). The reference log-probs exist only at `kl_beta > 0`, so the config refuses `ref_ratio` without it; a direct call without them falls back to `sum` with one warning. The gradient on a branch's score is `(p - q) / beta_L`, divided by the step's count of contributing groups. Tied and single-completion groups take no part.
- **Margin gap gate.** `cgc_margin_gap_scale > 0` scales each group's margin loss by `clip((R_best - R_negative) / scale, 0, 1)`, the reward gap of the pair it contrasts.
- **Replay SFT.** `cgc_replay_weight > 0` trains single-completion groups (`group_size == 1`), such as general-capability replay rows mixed into the same JSONL, by token-mean NLL over their tokens. It also takes those groups out of the policy-gradient and KL terms and out of the DAPO step denominator. Their token counts then never rescale the policy gradient of the multi-completion groups. Their rows need a placeholder reward, and `drop_degenerate_groups: true`, which would drop them, is refused. Rows whose prompt already carries its own system message render unchanged while `system_prompt` is unset.

Each auxiliary term divides by its share of an optimizer-step-wide count, as the DAPO term does: non-degenerate groups for the margin and ListNet terms, `sum_i w_i·L_i` for the anchor, and replay tokens for replay SFT. Training logs `listnet_loss`, `listnet_top1_agreement` (the fraction of contrasted groups whose most likely branch has the maximal reward), `sft_effective_branches` (the mean `(sum w)^2 / sum w^2` over anchored groups, with a soft-anchor knob set) and `replay_loss` when the matching term is on. `examples/grpo/offline/ministral3/ministral3-8b-unblocksim-v3-diloco.yaml` turns all four on.

### DiLoCo LoRA merge

`halo.distributed.diloco` merges independent LoRA workers every `sync_every_steps` steps. `aggregation: lora_stack_svd` merges each matched `(lora_A, lora_B)` pair through its product, not factor by factor. The target `P = mean_k B_k A_k` is invariant to a worker's `(B G, G^-1 A)` gauge, which a factor mean is not. Its best rank-`r` approximation comes from two thin QRs of the stacked `[B_k]` and `[A_k]^T` and the SVD of a small `(K·r) x (K·r)` core. `sqrt(S)` is split evenly between the new `B` and `A`, and no dense `d_out x d_in` matrix is formed. Outer Nesterov momentum runs on products too: the velocity is kept as a rank-`r` factor pair, and each update is truncated back to rank `r`. Tensors outside a pair take the plain mean and the usual outer update. The merge re-gauges both factors every round, and the inner Adam moments kept from before it do not match the new gauge; `inner_opt_momentum_decay` sets how much of them to keep.

Every aggregation logs `lora_product_merge_error`, `||P - B A||_F / ||P||_F` over all pairs, where `(B, A)` is the round's merged adapter before the outer step. It is computed from stacked QRs, never from dense products. `lora_stack_svd` leaves only its rank-`r` truncation error, and a factor mean also pays for any gauge mismatch between workers.

### MoE balancing

`moe_balancing: aux_loss` warns and does nothing (a policy-gradient loss adds no router aux term), or raises at construction with `output_router_logits` on and a positive `router_aux_loss_coef`. `bias_update` works on a family whose bias exports ([Callbacks](../callbacks.md#balancingbiascallback)). The recipes set `none`.

### Reference model

At `kl_beta > 0` the loss adds a k3 KL to a reference policy (log-ratio capped at 5 nats).

| Policy | Reference scoring |
|---|---|
| Full fine-tuning | One sweep of the run-start policy over the train and evaluation splits before the first update; no second resident model. Same lifecycle under CP |
| Full fine-tuning with a frozen `ref_model` (outside CP) | That model is swept once and released |
| PEFT (outside CP) | Live at every step with the adapters disabled; no sweep, no sidecar by default. In tree mode, `precompute_peft_ref_logps: true` opts into a single adapter-disabled sweep and cached per-token scores |
| Native expert-only LoRA | Live at every step against a required frozen base `ref_model`, which the script loads from `model_name_or_path` (never the resume checkpoint) with the policy's revision, attention and sinks settings |

A supplied reference is moved to the policy's device and frozen in eval mode. A run without KL rejects an unused `ref_model`.

#### The sweep

- It needs finite, unsharded `datasets.Dataset` splits. A pre-sharded dataset or a supplied `ref_per_token_logps` column is refused by the script before the model loads and by the trainer at construction. With KL off, PEFT or expert LoRA, neither restriction applies and unused reference columns are dropped.
- It finishes before step 1 and does not rerun on resume.
- Global rank 0 writes the scores on shared storage, each node's local rank 0 on node-local storage; every rank memory-maps the merged file. A write, merge or mapping failure on any rank raises on every rank.
- DPO and KTO share this persistence and resume lifecycle ([Checkpoints](../../reference/checkpoints.md#what-gets-saved)).

#### Resume

Every checkpoint carries the raw completion-token scores in `reference_logps.pt`, which a resume restores as the original anchor (the `min_log_prob` clamp is applied live).

- Token digests, row counts, reference settings and scoring precision must match: fp32 on the chunked and CP paths, the compute dtype on the full-logits path. A bf16 or fp16 resume off CP that toggles `use_chunked_grpo_logprobs` is refused with the regeneration steps.
- Non-finite scores or rank-divergent reference values raise.
- From Python, pass the resolved `resume_checkpoint` at trainer construction and the same path to `train()`.

A KL checkpoint without its sidecar cannot resume, since rescoring would anchor to the trained weights. The refusal gives the recovery flags. Either:

- copy `reference_logps.pt` from a complete checkpoint, or
- run one step of the same tokenized splits and configuration from the exact original model and revision into a scratch output, and copy its `checkpoint-1/reference_logps.pt` over (to each node, with node-local storage). Supplied scores and pre-sharded KL datasets are refused here too.

#### Scratch cache

The mapped files live under `_reference_cache/<launch>/` in `output_dir` for the whole run (a resume maps a hard link or copy of the sidecar). Hub uploads, export copies and the fresh-output-dir check skip it.

- Each new cache removes only the other launches' scratch whose `_reference_cache/<launch>.lock` it can take: a finished run's goes, a still-running job's stays. A mount without locks removes nothing.
- Host-local locks (NFS `nolock`, Lustre `localflock`, most FUSE mounts) cannot see a job on another host; give that job its own `output_dir`.

#### Evaluating new rows

`evaluate(new_tokenized_dataset)` reuses the original scores for token-identical rows and keeps new rows' scores for the run. Unseen rows need the exact original frozen policy:

- outside CP, pass the run-start weights as `original_reference_model`, fully frozen and in eval mode;
- under CP, declare evaluation splits before training.

## Launch

```bash
torchrun --nproc_per_node=8 scripts/training/grpo/offline.py \
    examples/grpo/offline/qwen3_5/offline-grpo-qwen3.6-35b-a3b-gsm8k.yaml --expert_parallel_size=8
```

`halo launch grpo/offline <config> --nproc 8` builds the same line. From Python, load the model through `load_distributed_model` and pass the same `ParallelismConfig` to the trainer.

## Testing a setup

Run `max_steps: 10` with `save_strategy: "no"` on a slice of the data first. A bad `loss_type`, `advantage_method` or `policy_gradient_formulation` fails when the config is parsed.

- CPU: `pytest tests/cpu/grpo -m cpu`.
- GPU, under `tests/gpu/`: `trainers/grpo/test_offline_grpo*.py`, `parallelism/{cp,combined}/test_*cp_grpo_scoring.py` (CP1 vs CP2/CP4), `trainers/lora/test_lora_offline_grpo*.py`; under pipeline parallelism `parallelism/pp/test_pp_offline_grpo*.py` and, for save, exact resume and export, `parallelism/pp/test_pp_trainer_checkpoints.py --trainer offline_grpo` / `offline_grpo_kl`.

## What to watch

Per-sample diagnostics, split by advantage sign, once per log step:

- `{positive,negative}/{logps,pg_objective,kl,ref_logps}_{mean,std,min,max,range}`, plus the pre-clamp `negative/*_unclamped_*`. `kl` and `ref_logps` exist only at `kl_beta > 0`.
- Tree mode logs `dapo_loss`, `cgc_margin_loss`, `cgc_sft_loss`, `kl_loss`, `margin_gap` and `tree_compression_ratio`, plus the [v3 metrics](#tree-cgc-dapo-v3) of the terms that are on.
- `min_log_prob_restriction`: the live clamp floor.
- Evaluation prefixes every key with `eval_`.

Read `positive/logps_mean` (stable or rising), `negative/logps_mean` (falling) and `positive/pg_objective_mean`.

| Symptom | Cause | Fix |
|---|---|---|
| Loss NaN or exploding | Low-probability tokens on negative-advantage rows | Raise `min_log_prob` toward 0, or lower `max_grad_norm` below its `1.0` default |
| `positive/pg_objective_mean` falls through training | Distribution shift from the offline data | Add `kl_beta: 0.05`, lower the learning rate |
| `Batch-count equalization left 0 full batches` | The split is too small for this world size | Lower `per_device_train_batch_size`, shrink the world |
| OOM | Full-vocab logits over long completions | `use_chunked_grpo_logprobs: true`, lower the batch or `max_completion_length`, or raise EP size |

## Related pages

[Online GRPO (RLVR)](online.md) · [Async GRPO with Environments](../async-grpo/README.md) · [Pipeline Parallelism](../../parallelism/pipeline-parallelism.md) · [Trainer Architecture](../../reference/trainer-architecture.md)
