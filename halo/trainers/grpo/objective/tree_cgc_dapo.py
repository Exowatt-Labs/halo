"""Tree-CGC-DAPO: one tree-forward policy objective with group contrast, positive-SFT anchoring, a full-group ListNet
term, replay SFT and optional k3 KL."""

import functools
import logging
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from halo.trainers.grpo.objective.offline_loss import (
    clamp_negative_advantage_logps,
    offline_loss,
    offline_token_objective,
)

logger = logging.getLogger(__name__)

LISTNET_SCORES = ("sum", "ref_ratio")


@functools.cache
def _warn_ref_ratio_fallback() -> None:
    logger.warning(
        "cgc_listnet_score='ref_ratio' received no reference log-probs; scoring ListNet branches by their summed "
        "log-prob instead."
    )


@dataclass(frozen=True)
class TreeAuxCounts:
    """One micro-batch's raw auxiliary-term denominators, or their optimizer-step-wide shares: non-degenerate groups for
    the margin and ListNet terms, ``sum(w_i * L_i)`` for the SFT anchor and replay tokens for replay SFT."""

    margin: torch.Tensor
    sft: torch.Tensor
    listnet: torch.Tensor
    replay: torch.Tensor

    def stacked(self) -> torch.Tensor:
        return torch.stack((self.margin, self.sft, self.listnet, self.replay))

    @classmethod
    def from_stacked(cls, values: torch.Tensor) -> "TreeAuxCounts":
        return cls(margin=values[0], sft=values[1], listnet=values[2], replay=values[3])


def _num_groups(groups: torch.Tensor, group_count: int | torch.Tensor | None) -> int:
    if group_count is not None:
        return int(group_count)
    return int(groups.max().item()) + 1 if groups.numel() else 0


def _group_extrema(values: torch.Tensor, groups: torch.Tensor, num_groups: int) -> tuple[torch.Tensor, torch.Tensor]:
    maximum = torch.full((num_groups,), -torch.inf, dtype=values.dtype, device=values.device)
    minimum = torch.full((num_groups,), torch.inf, dtype=values.dtype, device=values.device)
    maximum.scatter_reduce_(0, groups, values, reduce="amax", include_self=True)
    minimum.scatter_reduce_(0, groups, values, reduce="amin", include_self=True)
    return maximum, minimum


def _group_log_softmax(logits: torch.Tensor, groups: torch.Tensor, num_groups: int, valid: torch.Tensor):
    """Each valid row's log-softmax within its group; invalid rows and empty groups take no part and read 0."""
    masked = torch.where(valid, logits, -torch.inf)
    peak = torch.full((num_groups,), -torch.inf, dtype=logits.dtype, device=logits.device)
    peak = peak.scatter_reduce(0, groups, masked.detach(), reduce="amax", include_self=True)
    safe_peak = torch.where(torch.isfinite(peak), peak, 0.0)
    # Zero the invalid rows before exp: an overflowing exp there would turn the masked gradient into NaN.
    shifted = torch.where(valid, logits - safe_peak[groups], 0.0)
    exps = torch.where(valid, shifted.exp(), 0.0)
    totals = torch.zeros(num_groups, dtype=logits.dtype, device=logits.device).index_add(0, groups, exps)
    log_totals = torch.where(totals > 0, totals, 1.0).log()
    return torch.where(valid, shifted - log_totals[groups], 0.0)


@dataclass(frozen=True)
class TreeCGCDAPOLoss:
    """Compose Halo's offline policy loss with counterfactual margin, positive-advantage SFT, full-group ListNet and
    replay-SFT terms."""

    loss_type: str = "dapo"
    policy_gradient_formulation: str = "prob_weighted"
    max_completion_length: int | None = None
    min_log_prob: float | None = None
    kl_beta: float = 0.0
    cgc_margin_weight: float = 0.0
    cgc_margin_beta: float = 2.0
    cgc_target_margin: float = 0.5
    cgc_margin_gap_scale: float = 0.0
    cgc_sft_weight: float = 0.0
    cgc_sft_best_only: bool = False
    cgc_sft_advantage_floor: float = 0.0
    cgc_sft_epsilon: float = 0.0
    cgc_sft_temperature: float = 0.0
    cgc_sft_gap_scale: float = 0.0
    cgc_sft_min_weight: float = 0.0
    cgc_hard_negative_mode: str = "worst"
    cgc_listnet_weight: float = 0.0
    cgc_listnet_reward_temperature: float = 0.1
    cgc_listnet_beta: float = 1.0
    cgc_listnet_score: str = "sum"
    cgc_replay_weight: float = 0.0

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
        aux_normalizers: TreeAuxCounts | None = None,
        group_count: int | torch.Tensor | None = None,
        flat_token_count: int | torch.Tensor | None = None,
        tree_token_count: int | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return the normalized total loss and detached-friendly component metrics.

        ``normalizer`` and ``aux_normalizers`` may be shares of optimizer-step-wide divisors supplied by the trainer. If
        omitted, this call normalizes each component over its local batch.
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
        num_groups = _num_groups(groups, group_count)
        supplied_ref = (
            None
            if ref_per_token_logps is None
            else ref_per_token_logps.to(device=raw_logps.device, dtype=torch.float32)
        )
        ref_logps = None
        if self.kl_beta > 0:
            if supplied_ref is None:
                raise ValueError("Tree-CGC-DAPO with kl_beta > 0 requires cached or live reference log-probs")
            ref_logps = supplied_ref

        dapo_loss, kl_loss = self._policy_terms(raw_logps, completion_mask, advantages, sizes, ref_logps, normalizer)
        margin_loss, margin_gap, valid_margin_groups = self._margin_term(
            raw_logps,
            completion_mask,
            rewards,
            groups,
            group_count=num_groups,
            normalizer=None if aux_normalizers is None else aux_normalizers.margin,
        )
        sft_weights = self._sft_weights(advantages, rewards, groups, sizes, num_groups)
        sft_loss, sft_token_count = self._sft_term(
            raw_logps,
            completion_mask,
            sft_weights,
            normalizer=None if aux_normalizers is None else aux_normalizers.sft,
        )
        loss = dapo_loss + kl_loss + self.cgc_margin_weight * margin_loss + self.cgc_sft_weight * sft_loss
        metrics = {
            "dapo_loss": dapo_loss,
            "cgc_margin_loss": margin_loss,
            "cgc_sft_loss": sft_loss,
            "kl_loss": kl_loss,
            "margin_gap": margin_gap,
            "margin_group_count": valid_margin_groups,
            "sft_token_count": sft_token_count,
            "tree_compression_ratio": self._compression_ratio(raw_logps, flat_token_count, tree_token_count),
        }
        if self.cgc_sft_weight > 0 and self._soft_sft:
            effective, anchored = self._effective_branches(sft_weights.detach(), groups, num_groups)
            metrics["sft_effective_branches"] = effective
            metrics["sft_anchor_group_count"] = anchored
        if self.cgc_listnet_weight > 0:
            scores = self._listnet_scores(raw_logps, completion_mask, supplied_ref)
            listnet_sum, top1_sum, listnet_groups = self._listnet_term(scores, rewards, groups, num_groups)
            divisor = listnet_groups if aux_normalizers is None else aux_normalizers.listnet
            listnet_loss = listnet_sum / divisor.to(device=raw_logps.device, dtype=torch.float32).clamp(min=1.0)
            loss = loss + self.cgc_listnet_weight * listnet_loss
            metrics["listnet_loss"] = listnet_loss
            metrics["listnet_top1_agreement"] = top1_sum
            metrics["listnet_group_count"] = listnet_groups
        if self.cgc_replay_weight > 0:
            replay_sum, replay_tokens = self._replay_term(raw_logps, completion_mask, sizes)
            divisor = replay_tokens if aux_normalizers is None else aux_normalizers.replay
            replay_loss = replay_sum / divisor.to(device=raw_logps.device, dtype=torch.float32).clamp(min=1.0)
            loss = loss + self.cgc_replay_weight * replay_loss
            metrics["replay_loss"] = replay_loss
            metrics["replay_token_count"] = replay_tokens
        return loss, metrics

    @property
    def _soft_sft(self) -> bool:
        """Whether a v3 knob shapes the SFT anchor's weights beyond the v2 0/1 mask."""
        return self.cgc_sft_best_only and (
            self.cgc_sft_epsilon > 0 or self.cgc_sft_temperature > 0 or self.cgc_sft_gap_scale > 0
        )

    def policy_rows(self, group_size: torch.Tensor) -> torch.Tensor | None:
        """Rows the policy-gradient and KL terms (and their step denominator) span: every row, as ``None``, unless replay
        SFT is on, which takes single-completion groups out so their token counts never rescale the group gradients."""
        if self.cgc_replay_weight <= 0:
            return None
        return group_size != 1

    def aux_counts(
        self,
        completion_mask: torch.Tensor,
        advantage: torch.Tensor,
        reward: torch.Tensor,
        branch_group_index: torch.Tensor,
        group_size: torch.Tensor,
        group_count: int | torch.Tensor | None,
    ) -> TreeAuxCounts:
        """This micro-batch's raw auxiliary denominators, from its metadata alone, as :meth:`__call__` counts them."""
        rewards = reward.float()
        groups = branch_group_index.to(device=rewards.device, dtype=torch.long)
        sizes = group_size.to(device=rewards.device, dtype=torch.float32)
        mask = completion_mask.bool().to(rewards.device)
        num_groups = _num_groups(groups, group_count)
        contrast = self._contrast_groups(rewards, groups, num_groups).sum(dtype=torch.float32)
        weights = self._sft_weights(advantage.to(rewards.device).float(), rewards, groups, sizes, num_groups)
        sft = (weights.unsqueeze(1) * mask).sum(dtype=torch.float32)
        replay = (mask & (sizes == 1).unsqueeze(1)).sum(dtype=torch.float32)
        return TreeAuxCounts(margin=contrast, sft=sft, listnet=contrast, replay=replay)

    @staticmethod
    def sft_row_weights(
        rewards: torch.Tensor,
        branch_group_index: torch.Tensor,
        num_groups: int,
        *,
        advantages: torch.Tensor,
        advantage_floor: float = 0.0,
        best_only: bool = False,
        epsilon: float = 0.0,
        temperature: float = 0.0,
        gap_scale: float = 0.0,
        min_weight: float = 0.0,
    ) -> torch.Tensor:
        """Float SFT-anchor weight per branch ``[N]``.

        Without ``best_only`` every branch with advantage above ``advantage_floor`` weighs 1. With it, only the
        near-optimal set ``N_eps = {i : R* - R_i <= epsilon}`` of a non-degenerate group is anchored: at ``epsilon`` and
        ``temperature`` both 0 each maximal branch weighs 1 (the v2 anchor); otherwise the group's unit mass splits
        over ``N_eps`` by ``softmax((R_i - R*) / temperature)``, equally at temperature 0. ``gap_scale > 0`` scales a
        group by ``clip(Delta / gap_scale, min_weight, 1)``, ``Delta = R* - max_{j not in N_eps} R_j``, and zeroes a
        group whose branches all lie in ``N_eps``.
        """
        rewards = rewards.float()
        groups = branch_group_index.to(device=rewards.device, dtype=torch.long)
        selected = advantages.to(rewards.device) > advantage_floor
        if not best_only or not groups.numel():
            return selected.float()
        if num_groups < 1:
            return torch.zeros_like(rewards)
        group_max, group_min = _group_extrema(rewards, groups, num_groups)
        best = group_max[groups]
        near = (best - rewards) <= epsilon
        candidates = selected & near & (best > group_min[groups])
        if epsilon > 0 or temperature > 0:
            logits = (rewards - best) / temperature if temperature > 0 else torch.zeros_like(rewards)
            weights = torch.where(candidates, _group_log_softmax(logits, groups, num_groups, candidates).exp(), 0.0)
        else:
            weights = candidates.float()
        if gap_scale > 0:
            outside = torch.full((num_groups,), -torch.inf, dtype=rewards.dtype, device=rewards.device)
            outside.scatter_reduce_(
                0, groups, torch.where(near, -torch.inf, rewards), reduce="amax", include_self=True
            )
            gate = ((group_max - outside) / gap_scale).clamp(min=min_weight, max=1.0)
            gate = torch.where(torch.isfinite(outside), gate, 0.0)
            weights = weights * gate[groups]
        return weights

    def _sft_weights(self, advantages, rewards, groups, sizes, num_groups: int) -> torch.Tensor:
        weights = self.sft_row_weights(
            rewards,
            groups,
            num_groups,
            advantages=advantages,
            advantage_floor=self.cgc_sft_advantage_floor,
            best_only=self.cgc_sft_best_only,
            epsilon=self.cgc_sft_epsilon,
            temperature=self.cgc_sft_temperature,
            gap_scale=self.cgc_sft_gap_scale,
            min_weight=self.cgc_sft_min_weight,
        )
        policy = self.policy_rows(sizes)
        return weights if policy is None else torch.where(policy, weights, 0.0)

    def _policy_terms(self, raw_logps, mask, advantages, sizes, ref_logps, normalizer):
        """The DAPO policy-gradient term and the k3 KL term, over :meth:`policy_rows` only."""
        pg_logps = clamp_negative_advantage_logps(raw_logps, advantages, self.min_log_prob)
        ref_pg_logps = (
            None if ref_logps is None else clamp_negative_advantage_logps(ref_logps, advantages, self.min_log_prob)
        )
        _, sample_values = offline_token_objective(
            pg_logps,
            raw_logps,
            advantages,
            policy_gradient_formulation=self.policy_gradient_formulation,
            beta=self.kl_beta,
            ref_logps=ref_pg_logps,
            ref_logps_unclamped=ref_logps,
        )
        dapo_per_token = -sample_values["pg_objective"]
        kl_per_token = self.kl_beta * sample_values["kl"] if self.kl_beta > 0 else None
        policy = self.policy_rows(sizes)
        if policy is not None:
            dapo_per_token, mask, sizes = dapo_per_token[policy], mask[policy], sizes[policy]
            kl_per_token = None if kl_per_token is None else kl_per_token[policy]
        options = {
            "loss_type": self.loss_type,
            "max_completion_length": self.max_completion_length,
            "normalizer": normalizer,
        }
        dapo_loss = offline_loss(dapo_per_token, mask, sizes, **options)
        kl_loss = raw_logps.sum() * 0.0 if kl_per_token is None else offline_loss(kl_per_token, mask, sizes, **options)
        return dapo_loss, kl_loss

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

    @staticmethod
    def _contrast_groups(rewards: torch.Tensor, groups: torch.Tensor, num_groups: int) -> torch.Tensor:
        """Per group: whether its rewards differ, the groups the margin and ListNet terms contrast. A single-completion
        group never does."""
        if num_groups < 1 or not groups.numel():
            return torch.zeros(max(num_groups, 0), dtype=torch.bool, device=rewards.device)
        maximum, minimum = _group_extrema(rewards.float(), groups, num_groups)
        return maximum > minimum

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
        num_groups = _num_groups(groups, group_count)
        if num_groups < 1:
            return zero, zero.detach(), torch.zeros((), dtype=torch.float32, device=logps.device)

        token_counts = mask.sum(dim=1).clamp(min=1).to(torch.float32)
        mean_logps = (logps * mask).sum(dim=1, dtype=torch.float32) / token_counts
        group_reward_max, group_reward_min = _group_extrema(rewards, groups, num_groups)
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
        group_negative_logp = torch.full((num_groups,), -torch.inf, device=logps.device)
        group_negative_logp.scatter_reduce_(
            0,
            groups,
            torch.where(negative_candidates, mean_logps, -torch.inf),
            reduce="amax",
            include_self=True,
        )
        negative_candidates &= mean_logps == group_negative_logp[groups]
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
        if self.cgc_margin_gap_scale > 0:
            reward_gap = rewards[safe_best] - rewards[safe_negative]
            per_group = per_group * (reward_gap / self.cgc_margin_gap_scale).clamp(min=0.0, max=1.0)
        selected_loss = torch.where(valid, per_group, 0.0)
        selected_gap = torch.where(valid, gap, 0.0)
        count = valid.sum(dtype=torch.float32)
        divisor = count if normalizer is None else normalizer.to(device=logps.device, dtype=torch.float32)
        loss = selected_loss.sum() / divisor.clamp(min=1.0)
        mean_gap = selected_gap.sum() / count.clamp(min=1.0)
        return loss, mean_gap, count

    @staticmethod
    def _sft_term(
        logps: torch.Tensor,
        mask: torch.Tensor,
        row_weights: torch.Tensor,
        *,
        normalizer: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Weighted NLL ``-sum_i w_i sum_t logp_it / sum_i w_i L_i`` and that weighted token count."""
        token_weights = row_weights.to(device=logps.device, dtype=torch.float32).unsqueeze(1) * mask
        count = token_weights.sum(dtype=torch.float32)
        divisor = count if normalizer is None else normalizer.to(device=logps.device, dtype=torch.float32)
        numerator = -(logps * token_weights).sum(dtype=torch.float32)
        return numerator / divisor.clamp(min=1.0), count

    def _listnet_scores(self, logps: torch.Tensor, mask: torch.Tensor, ref_logps: torch.Tensor | None) -> torch.Tensor:
        """Each branch's ListNet score: its summed completion log-prob, or its summed log-ratio to the reference."""
        if self.cgc_listnet_score not in LISTNET_SCORES:
            raise ValueError(f"cgc_listnet_score must be one of {LISTNET_SCORES}, got {self.cgc_listnet_score!r}")
        values = logps
        if self.cgc_listnet_score == "ref_ratio":
            if ref_logps is None:
                _warn_ref_ratio_fallback()
            else:
                values = logps - ref_logps
        return (values * mask).sum(dim=1, dtype=torch.float32)

    def _listnet_term(
        self, scores: torch.Tensor, rewards: torch.Tensor, groups: torch.Tensor, num_groups: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sum over non-degenerate groups of ``KL(softmax(R / tau_R) || softmax(score / beta))``, with the number of
        groups whose most likely branch is a maximal-reward one and the number of contributing groups."""
        if self.cgc_listnet_reward_temperature <= 0 or self.cgc_listnet_beta <= 0:
            raise ValueError("cgc_listnet_reward_temperature and cgc_listnet_beta must be positive")
        zero = scores.sum() * 0.0
        active_groups = self._contrast_groups(rewards, groups, num_groups)
        if not active_groups.any():
            return zero, zero.detach(), torch.zeros((), dtype=torch.float32, device=scores.device)
        rows = active_groups[groups]
        target_log = _group_log_softmax(rewards / self.cgc_listnet_reward_temperature, groups, num_groups, rows)
        policy_log = _group_log_softmax(scores / self.cgc_listnet_beta, groups, num_groups, rows)
        target = torch.where(rows, target_log.exp(), 0.0)
        loss_sum = (target * (target_log - policy_log)).sum()

        detached = scores.detach()
        best_score = torch.full((num_groups,), -torch.inf, dtype=detached.dtype, device=detached.device)
        best_score.scatter_reduce_(
            0, groups, torch.where(rows, detached, -torch.inf), reduce="amax", include_self=True
        )
        reward_max, _ = _group_extrema(rewards, groups, num_groups)
        agree_rows = rows & (detached == best_score[groups]) & (rewards == reward_max[groups])
        agreement = torch.zeros(num_groups, dtype=torch.float32, device=scores.device)
        agreement.scatter_reduce_(0, groups, agree_rows.float(), reduce="amax", include_self=True)
        return loss_sum, agreement.sum(), active_groups.sum(dtype=torch.float32)

    @staticmethod
    def _replay_term(
        logps: torch.Tensor, mask: torch.Tensor, sizes: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Summed NLL over single-completion (replay) groups' tokens, and their token count."""
        tokens = mask & (sizes == 1).unsqueeze(1)
        return -(logps * tokens).sum(dtype=torch.float32), tokens.sum(dtype=torch.float32)

    @staticmethod
    def _effective_branches(weights: torch.Tensor, groups: torch.Tensor, num_groups: int):
        """Mean over anchored groups of the SFT weights' effective count ``(sum w)^2 / sum w^2``, and those groups."""
        if num_groups < 1 or not groups.numel():
            zero = torch.zeros((), dtype=torch.float32, device=weights.device)
            return zero, zero
        totals = torch.zeros(num_groups, dtype=torch.float32, device=weights.device).index_add(0, groups, weights)
        squares = torch.zeros_like(totals).index_add(0, groups, weights * weights)
        anchored = squares > 0
        effective = torch.where(anchored, totals.square() / torch.where(anchored, squares, 1.0), 0.0)
        count = anchored.sum(dtype=torch.float32)
        return effective.sum() / count.clamp(min=1.0), count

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
