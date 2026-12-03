"""Tree-CGC-DAPO: one tree-forward policy objective with group contrast, positive-SFT anchoring and optional k3 KL."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from halo.trainers.grpo.objective.offline_loss import (
    clamp_negative_advantage_logps,
    offline_loss,
    offline_token_objective,
)


@dataclass(frozen=True)
class TreeCGCDAPOLoss:
    """Compose Halo's offline policy loss with counterfactual margin and positive-advantage SFT terms."""

    loss_type: str = "dapo"
    policy_gradient_formulation: str = "prob_weighted"
    max_completion_length: int | None = None
    min_log_prob: float | None = None
    kl_beta: float = 0.0
    cgc_margin_weight: float = 0.0
    cgc_margin_beta: float = 2.0
    cgc_target_margin: float = 0.5
    cgc_sft_weight: float = 0.0
    cgc_sft_best_only: bool = False
    cgc_sft_advantage_floor: float = 0.0
    cgc_hard_negative_mode: str = "worst"

    def __call__(
        self,
        per_token_logps: torch.Tensor,
        completion_mask: torch.Tensor,
        advantage: torch.Tensor,
        reward: torch.Tensor,
        branch_group_index: torch.Tensor,
        group_size: torch.Tensor,
        ref_per_token_logps: torch.Tensor | None = None,
        *,
        normalizer: torch.Tensor | None = None,
        margin_normalizer: torch.Tensor | None = None,
        sft_normalizer: torch.Tensor | None = None,
        group_count: int | None = None,
        flat_token_count: int | torch.Tensor | None = None,
        tree_token_count: int | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return the normalized total loss and detached-friendly component metrics.

        ``normalizer``, ``margin_normalizer`` and ``sft_normalizer`` may be shares of optimizer-step-wide divisors
        supplied by the trainer. If omitted, this call normalizes each component over its local batch.
        """
        self._validate_shapes(
            per_token_logps, completion_mask, advantage, reward, branch_group_index, group_size, ref_per_token_logps
        )
        completion_mask = completion_mask.bool()
        raw_logps = per_token_logps.float()
        advantages = advantage.to(device=raw_logps.device, dtype=torch.float32)
        rewards = reward.to(device=raw_logps.device, dtype=torch.float32)
        groups = branch_group_index.to(device=raw_logps.device, dtype=torch.long)
        sizes = group_size.to(device=raw_logps.device, dtype=torch.float32)
        ref_logps = None
        if self.kl_beta > 0:
            if ref_per_token_logps is None:
                raise ValueError("Tree-CGC-DAPO with kl_beta > 0 requires cached or live reference log-probs")
            ref_logps = ref_per_token_logps.to(device=raw_logps.device, dtype=torch.float32)

        pg_logps = clamp_negative_advantage_logps(raw_logps, advantages, self.min_log_prob)
        ref_pg_logps = (
            None if ref_logps is None else clamp_negative_advantage_logps(ref_logps, advantages, self.min_log_prob)
        )
        combined_per_token, sample_values = offline_token_objective(
            pg_logps,
            raw_logps,
            advantages,
            policy_gradient_formulation=self.policy_gradient_formulation,
            beta=self.kl_beta,
            ref_logps=ref_pg_logps,
            ref_logps_unclamped=ref_logps,
        )
        del combined_per_token
        dapo_per_token = -sample_values["pg_objective"]
        dapo_loss = offline_loss(
            dapo_per_token,
            completion_mask,
            sizes,
            loss_type=self.loss_type,
            max_completion_length=self.max_completion_length,
            normalizer=normalizer,
        )
        if self.kl_beta > 0:
            kl_per_token = self.kl_beta * sample_values["kl"]
            kl_loss = offline_loss(
                kl_per_token,
                completion_mask,
                sizes,
                loss_type=self.loss_type,
                max_completion_length=self.max_completion_length,
                normalizer=normalizer,
            )
        else:
            kl_loss = raw_logps.sum() * 0.0

        margin_loss, margin_gap, valid_margin_groups = self._margin_term(
            raw_logps,
            completion_mask,
            rewards,
            groups,
            group_count=group_count,
            normalizer=margin_normalizer,
        )
        sft_rows = self._sft_row_mask(advantages, rewards, groups, group_count=group_count)
        sft_loss = self._sft_term(
            raw_logps,
            completion_mask,
            sft_rows,
            normalizer=sft_normalizer,
        )
        loss = (
            dapo_loss
            + kl_loss
            + self.cgc_margin_weight * margin_loss
            + self.cgc_sft_weight * sft_loss
        )
        ratio = self._compression_ratio(raw_logps, flat_token_count, tree_token_count)
        return loss, {
            "dapo_loss": dapo_loss,
            "cgc_margin_loss": margin_loss,
            "cgc_sft_loss": sft_loss,
            "kl_loss": kl_loss,
            "margin_gap": margin_gap,
            "margin_group_count": valid_margin_groups,
            "sft_token_count": (sft_rows.unsqueeze(1) & completion_mask).sum(dtype=torch.float32),
            "tree_compression_ratio": ratio,
        }

    @staticmethod
    def _validate_shapes(
        per_token_logps, completion_mask, advantage, reward, branch_group_index, group_size, ref_per_token_logps
    ) -> None:
        if per_token_logps.ndim != 2 or completion_mask.shape != per_token_logps.shape:
            raise ValueError("Tree-CGC-DAPO needs per_token_logps and completion_mask with shape [N, Cmax]")
        rows = per_token_logps.size(0)
        for name, tensor in (
            ("advantage", advantage),
            ("reward", reward),
            ("branch_group_index", branch_group_index),
            ("group_size", group_size),
        ):
            if tensor.shape != (rows,):
                raise ValueError(f"Tree-CGC-DAPO needs {name} with shape [{rows}]")
        if ref_per_token_logps is not None and ref_per_token_logps.shape != per_token_logps.shape:
            raise ValueError("Tree-CGC-DAPO reference log-probs must match per_token_logps [N, Cmax]")

    def _margin_term(
        self,
        logps: torch.Tensor,
        mask: torch.Tensor,
        rewards: torch.Tensor,
        groups: torch.Tensor,
        *,
        group_count: int | None,
        normalizer: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zero = logps.sum() * 0.0
        if self.cgc_margin_weight == 0.0 or not groups.numel():
            return zero, zero.detach(), torch.zeros((), dtype=torch.float32, device=logps.device)
        if self.cgc_margin_beta <= 0:
            raise ValueError("cgc_margin_beta must be positive when the margin term is enabled")
        num_groups = group_count if group_count is not None else int(groups.max().item()) + 1
        if num_groups < 1:
            return zero, zero.detach(), torch.zeros((), dtype=torch.float32, device=logps.device)

        token_counts = mask.sum(dim=1).clamp(min=1).to(torch.float32)
        mean_logps = (logps * mask).sum(dim=1, dtype=torch.float32) / token_counts
        group_reward_max = torch.full((num_groups,), -torch.inf, device=logps.device)
        group_reward_min = torch.full((num_groups,), torch.inf, device=logps.device)
        group_reward_max.scatter_reduce_(0, groups, rewards, reduce="amax", include_self=True)
        group_reward_min.scatter_reduce_(0, groups, rewards, reduce="amin", include_self=True)
        best_candidates = rewards == group_reward_max[groups]
        if self.cgc_hard_negative_mode == "worst":
            negative_candidates = rewards == group_reward_min[groups]
        elif self.cgc_hard_negative_mode == "hard_neg":
            negative_candidates = rewards < group_reward_max[groups]
        else:
            raise ValueError("cgc_hard_negative_mode must be 'worst' or 'hard_neg'")

        # Among reward ties choose the highest-log-prob candidate; the selected indices are discrete, while the chosen
        # log-prob values remain in the differentiable graph.
        group_best_logp = torch.full((num_groups,), -torch.inf, device=logps.device)
        group_best_logp.scatter_reduce_(
            0, groups, torch.where(best_candidates, mean_logps, -torch.inf), reduce="amax", include_self=True
        )
        if self.cgc_hard_negative_mode == "hard_neg":
            group_negative_logp = torch.full((num_groups,), -torch.inf, device=logps.device)
            group_negative_logp.scatter_reduce_(
                0,
                groups,
                torch.where(negative_candidates, mean_logps, -torch.inf),
                reduce="amax",
                include_self=True,
            )
            negative_candidates &= mean_logps == group_negative_logp[groups]
        else:
            group_worst_logp = torch.full((num_groups,), -torch.inf, device=logps.device)
            group_worst_logp.scatter_reduce_(
                0,
                groups,
                torch.where(negative_candidates, mean_logps, -torch.inf),
                reduce="amax",
                include_self=True,
            )
            negative_candidates &= mean_logps == group_worst_logp[groups]
        best_candidates &= mean_logps == group_best_logp[groups]

        row_ids = torch.arange(groups.numel(), device=logps.device)
        sentinel = groups.numel()
        best_rows = torch.full((num_groups,), sentinel, dtype=torch.long, device=logps.device)
        negative_rows = torch.full_like(best_rows, sentinel)
        best_rows.scatter_reduce_(
            0, groups, torch.where(best_candidates, row_ids, sentinel), reduce="amin", include_self=True
        )
        negative_rows.scatter_reduce_(
            0, groups, torch.where(negative_candidates, row_ids, sentinel), reduce="amin", include_self=True
        )
        valid = (group_reward_max > group_reward_min) & (best_rows < sentinel) & (negative_rows < sentinel)
        safe_best = best_rows.clamp(max=max(sentinel - 1, 0))
        safe_negative = negative_rows.clamp(max=max(sentinel - 1, 0))
        gap = mean_logps[safe_best] - mean_logps[safe_negative]
        per_group = F.softplus(-self.cgc_margin_beta * (gap - self.cgc_target_margin)) / self.cgc_margin_beta
        selected_loss = torch.where(valid, per_group, 0.0)
        selected_gap = torch.where(valid, gap, 0.0)
        count = valid.sum(dtype=torch.float32)
        divisor = count if normalizer is None else normalizer.to(device=logps.device, dtype=torch.float32)
        loss = selected_loss.sum() / divisor.clamp(min=1.0)
        mean_gap = selected_gap.sum() / count.clamp(min=1.0)
        return loss, mean_gap, count

    def _sft_row_mask(
        self,
        advantages: torch.Tensor,
        rewards: torch.Tensor,
        groups: torch.Tensor,
        *,
        group_count: int | None,
    ) -> torch.Tensor:
        selected = advantages > self.cgc_sft_advantage_floor
        if not self.cgc_sft_best_only or not groups.numel():
            return selected
        num_groups = group_count if group_count is not None else int(groups.max().item()) + 1
        if num_groups < 1:
            return torch.zeros_like(selected)
        group_reward_max = torch.full((num_groups,), -torch.inf, device=rewards.device)
        group_reward_min = torch.full((num_groups,), torch.inf, device=rewards.device)
        group_reward_max.scatter_reduce_(0, groups, rewards, reduce="amax", include_self=True)
        group_reward_min.scatter_reduce_(0, groups, rewards, reduce="amin", include_self=True)
        best_in_non_degenerate_group = (rewards == group_reward_max[groups]) & (
            group_reward_max[groups] > group_reward_min[groups]
        )
        return selected & best_in_non_degenerate_group

    @staticmethod
    def _sft_term(
        logps: torch.Tensor,
        mask: torch.Tensor,
        selected_rows: torch.Tensor,
        *,
        normalizer: torch.Tensor | None,
    ) -> torch.Tensor:
        selected = selected_rows.unsqueeze(1) & mask
        count = selected.sum(dtype=torch.float32)
        divisor = count if normalizer is None else normalizer.to(device=logps.device, dtype=torch.float32)
        numerator = -(logps * selected).sum(dtype=torch.float32)
        return numerator / divisor.clamp(min=1.0)

    @staticmethod
    def _compression_ratio(
        logps: torch.Tensor, flat_token_count: int | torch.Tensor | None, tree_token_count: int | torch.Tensor | None
    ) -> torch.Tensor:
        if flat_token_count is None or tree_token_count is None:
            return logps.new_tensor(1.0, dtype=torch.float32)
        if torch.is_tensor(flat_token_count) or torch.is_tensor(tree_token_count):
            flat = torch.as_tensor(flat_token_count, device=logps.device, dtype=torch.float32)
            tree = torch.as_tensor(tree_token_count, device=logps.device, dtype=torch.float32)
            return flat / tree.clamp(min=1.0)
        return logps.new_tensor(float(flat_token_count) / max(int(tree_token_count), 1), dtype=torch.float32)
