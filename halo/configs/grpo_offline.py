from dataclasses import dataclass, field
from typing import ClassVar, Literal

from transformers import TrainingArguments

from halo.config_validation import ValidatedConfig, present, require_finite, require_int
from halo.configs.grpo import ChunkedLogprobsArguments
from halo.configs.script_arguments import (
    CommonScriptArguments,
    DatasetNumProcArguments,
    GenerationEvalArguments,
    ModelInitKwargsArguments,
)


@dataclass
class OfflineGRPOScriptArguments(GenerationEvalArguments, CommonScriptArguments):
    PROJECT_NAME: ClassVar[str] = "offline-grpo-tuning"


@dataclass
class OfflineGRPOConfig(
    ChunkedLogprobsArguments, DatasetNumProcArguments, ModelInitKwargsArguments, ValidatedConfig, TrainingArguments
):
    RETIRED_CHOICES: ClassVar[dict[str, dict[str, str]]] = {
        "loss_type": {
            "bnpo": "it divided each micro-batch by its own weighted token count. The step-wide weighted token mean "
            "is 'dapo'; 'grpo' weighs each completion alike whatever its length. Set loss_type to 'dapo' or 'grpo'."
        }
    }
    max_prompt_length: int | None = field(
        default=512,
        metadata={
            "help": "Prompt budget in tokens; a longer prompt is left-truncated, keeping the tokens nearest the "
            "completion. Unset = no cap, which pipeline parallelism refuses."
        },
    )
    max_completion_length: int | None = field(
        default=None,
        metadata={
            "help": "Completion budget in tokens; a longer stored completion is truncated from the end. Unset = no "
            "cap, which loss_type='dr_grpo' (its normalizer) and pipeline parallelism refuse."
        },
    )
    system_prompt: str | None = field(
        default=None,
        metadata={"help": "Optional system message prepended to offline GRPO prompt messages before chat templating."},
    )
    prompt_suffix: str = field(
        default="",
        metadata={"help": "Optional text appended to the last user message before chat templating."},
    )
    # Not a key: the trainer writes pipeline parallelism's fixed row length here, and the attribute's presence is how a
    # config declares rows to the EP capacity gate.
    max_length: int | None = field(default=None, init=False)
    kl_beta: float = field(
        default=0.0, metadata={"help": "Coefficient of the KL penalty to the reference policy; 0 = no KL term."}
    )
    disable_dropout: bool = field(default=True, metadata={"help": "Whether to disable dropout in the model."})
    advantage_method: Literal["z_norm", "minmax", "quantile_norm", "quantile_uniform", "robust"] = field(
        default="quantile_norm",
        metadata={
            "help": "How rewards map to advantages: 'z_norm' (z-score), 'minmax' ([-1, 1]), 'quantile_norm' "
            "(inverse normal CDF of ranks), 'quantile_uniform' ([-1, 1]) or 'robust' (median/IQR, outlier-resistant)."
        },
    )
    best_completion_emphasis: float | str = field(
        default=0.0,
        metadata={
            "help": "Boost of the best completion(s) per group: 0.0 = off, a float > 1.0 a fixed boost (1.5 = "
            "+50%), 'auto' std-adaptive. A value in (0.0, 1.0] is rejected as a silent no-op. "
            "See agent-docs/reference/configuration-reference.md#offlinegrpoconfig."
        },
    )
    min_log_prob: float | None = field(
        default=-3.0,
        metadata={
            "help": "Clip floor for completion tokens with negative advantages (-3.0 ≈ 5% probability), below 0; "
            "prevents instability from extremely low-probability tokens. Unset = no clipping."
        },
    )
    initial_min_log_prob: float | None = field(
        default=None,
        metadata={
            "help": "When set, linearly schedules min_log_prob from this start value to its final value over "
            "training; below 0, refused without min_log_prob. A start near minus the mean CE loss on the SFT data works."
        },
    )
    drop_degenerate_groups: bool = field(
        default=False,
        metadata={
            "help": "Drop groups whose completions all scored exactly the same reward, or that hold fewer than two, "
            "at tokenization: their all-zero advantages carry no gradient yet dilute the loss normalizer. Near-ties "
            "are kept, since the rank-based advantage methods train them at full scale."
        },
    )
    loss_type: Literal["grpo", "dapo", "dr_grpo"] = field(
        default="dapo",
        metadata={
            "help": "Loss normalization over the optimizer step's rows, each weighted 1/group_size: 'dapo' (the "
            "weighted token mean, a row weighing w·tokens), 'grpo' (each row's token mean, then the weighted row "
            "mean, a row weighing w) or 'dr_grpo' (the weighted token sum over the summed weights times "
            "max_completion_length, a row weighing w·tokens, length-bias-free)."
        },
    )
    policy_gradient_formulation: Literal["prob_weighted", "reinforce"] = field(
        default="prob_weighted",
        metadata={
            "help": "Per-token policy gradient: 'prob_weighted' (L = -π·A, conservative, with no importance ratio) "
            "or 'reinforce' (L = -log π·A, unscaled, more aggressive and less stable offline)."
        },
    )
    tree_packing: bool = field(
        default=False,
        metadata={
            "help": "Offline GRPO only: combine complete groups into one prefix-sharing tree forward. "
            "Requires a verified tree-attention family; per-device batch size counts groups."
        },
    )
    tree_full_form: Literal["auto", "split", "gather"] = field(
        default="auto",
        metadata={"help": "Offline tree GRPO full attention form: auto, split, or gather."},
    )
    precompute_peft_ref_logps: bool = field(
        default=False,
        metadata={
            "help": "Tree Offline GRPO with PEFT and kl_beta > 0: score the adapter-disabled reference once "
            "before training and cache its per-token log-probs."
        },
    )
    cgc_margin_weight: float = field(default=0.0, metadata={"help": "Weight of the tree counterfactual margin term."})
    cgc_margin_beta: float = field(default=2.0, metadata={"help": "Temperature of the smooth CGC margin lower bound."})
    cgc_target_margin: float = field(default=0.5, metadata={"help": "Target mean-log-prob gap for the CGC margin."})
    cgc_sft_weight: float = field(default=0.0, metadata={"help": "Weight of the positive-advantage SFT anchor."})
    cgc_sft_best_only: bool = field(
        default=False,
        metadata={"help": "Restrict the CGC SFT anchor to maximal-reward branches in non-degenerate groups."},
    )
    cgc_sft_advantage_floor: float = field(
        default=0.0, metadata={"help": "Only SFT-anchor branches with advantage strictly above this floor."}
    )
    cgc_hard_negative_mode: Literal["worst", "hard_neg"] = field(
        default="worst",
        metadata={"help": "CGC negative selection: the lowest-reward branch, or highest-log-prob branch below best."},
    )
    predictor_gather_lm_head: bool = field(
        default=True,
        metadata={
            "help": "Tree Offline GRPO: gather unique predecessor hidden states before the LM head; fall back to "
            "chunked full-logits selection for wrappers without a supported hidden-state head."
        },
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        if self.system_prompt is not None and (not isinstance(self.system_prompt, str) or not self.system_prompt.strip()):
            raise ValueError("system_prompt must be a non-empty string when set.")
        if not isinstance(self.prompt_suffix, str):
            raise TypeError("prompt_suffix must be a string.")
        if not isinstance(self.cgc_sft_best_only, bool):
            raise TypeError("cgc_sft_best_only must be a boolean.")
        # The ``float | str`` union bypasses the Literal gate: a misspelled sentinel fails only in ``datasets.map``.
        emphasis = self.best_completion_emphasis
        if isinstance(emphasis, str):
            if emphasis != "auto":
                raise ValueError(
                    f"best_completion_emphasis must be 'auto' or a number, got {emphasis!r}; "
                    f"'auto' is the only string sentinel (std-adaptive boost)."
                )
        else:
            require_finite(owner, best_completion_emphasis=emphasis)
            if emphasis != 0.0 and not emphasis > 1.0:
                raise ValueError(
                    f"best_completion_emphasis must be 0.0 (off), a value > 1.0 (a boost), or 'auto', got "
                    f"{emphasis}. The consumer applies the factor only when it exceeds 1.0, so (0.0, 1.0] "
                    f"and negative values are silent no-ops."
                )
        require_finite(owner, ge=0, why=" (0 = no KL term)", kl_beta=self.kl_beta)
        require_finite(
            owner,
            ge=0,
            cgc_margin_weight=self.cgc_margin_weight,
            cgc_sft_weight=self.cgc_sft_weight,
        )
        require_finite(
            owner,
            gt=0,
            why=" (the smooth margin loss requires a positive beta)",
            cgc_margin_beta=self.cgc_margin_beta,
        )
        require_finite(
            owner,
            cgc_target_margin=self.cgc_target_margin,
            cgc_sft_advantage_floor=self.cgc_sft_advantage_floor,
        )
        if self.tree_full_form not in ("auto", "split", "gather"):
            raise ValueError("tree_full_form must be 'auto', 'split', or 'gather'")
        if self.precompute_peft_ref_logps:
            if not self.tree_packing:
                raise ValueError("precompute_peft_ref_logps requires tree_packing: true")
            if self.kl_beta <= 0:
                raise ValueError("precompute_peft_ref_logps requires kl_beta > 0")
        tree_only_options = {
            "tree_full_form": (self.tree_full_form, "auto"),
            "cgc_margin_weight": (self.cgc_margin_weight, 0.0),
            "cgc_margin_beta": (self.cgc_margin_beta, 2.0),
            "cgc_target_margin": (self.cgc_target_margin, 0.5),
            "cgc_sft_weight": (self.cgc_sft_weight, 0.0),
            "cgc_sft_best_only": (self.cgc_sft_best_only, False),
            "cgc_sft_advantage_floor": (self.cgc_sft_advantage_floor, 0.0),
            "cgc_hard_negative_mode": (self.cgc_hard_negative_mode, "worst"),
            "predictor_gather_lm_head": (self.predictor_gather_lm_head, True),
        }
        changed_tree_options = [name for name, (value, default) in tree_only_options.items() if value != default]
        if not self.tree_packing and changed_tree_options:
            raise ValueError(f"{', '.join(changed_tree_options)} require tree_packing: true")
        # A floor at or above 0 clamps every negative-advantage token to that constant, zeroing their gradient.
        require_finite(
            owner,
            lt=0,
            why=" (log probabilities are <= 0)",
            **present(min_log_prob=self.min_log_prob, initial_min_log_prob=self.initial_min_log_prob),
        )
        if self.initial_min_log_prob is not None and self.min_log_prob is None:
            raise ValueError(
                f"initial_min_log_prob={self.initial_min_log_prob} schedules min_log_prob, which is unset: there is "
                f"no floor to schedule toward. Set min_log_prob, or drop initial_min_log_prob."
            )
        require_int(
            owner,
            ge=1,
            **present(
                max_prompt_length=self.max_prompt_length,
                max_completion_length=self.max_completion_length,
            ),
        )
