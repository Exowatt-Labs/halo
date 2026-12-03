"""CPU coverage for tree attention, packed Offline GRPO with the Tree-CGC-DAPO v3 terms, input-schema normalization,
the DiLoCo LoRA product merge, and White Circle request pacing."""

import asyncio
import copy
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import PretrainedConfig

from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.data.collators.tree_offline_grpo import DataCollatorForTreeOfflineGRPO
from halo.data.conversation import as_assistant_completion, as_conversation, prepare_prompt_messages
from halo.distributed.diloco import DiLoCoConfig, aggregate_deltas, lora_factor_pairs
from halo.models.attention import tree as tree_attention
from halo.models.attention.tree import TREE_FAMILIES, TreeAttentionRegistry, install_tree_attention
from halo.models.attention.tree_plan import build_node_table
from halo.rewards.samples import ScoringSample
from halo.rewards.scorers import whitecircle as whitecircle_scorer
from halo.rewards.scorers.whitecircle import RequestPacer, WhiteCircleScorer
from halo.rewards.terms import WhiteCircleTerm
from halo.trainers.grpo.objective.offline_loss import offline_loss
from halo.trainers.grpo.objective.tree_cgc_dapo import TreeAuxCounts, TreeCGCDAPOLoss
from halo.trainers.grpo.offline.group_sampler import TreeGroupBatchSampler
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer, predictor_gather_logprobs, tree_logits_logprobs
from scripts.before_training.create_whitecircle_policies import policy_specs
from scripts.training.grpo import offline as offline_script

_PROMPTING_PATH = Path(__file__).resolve().parents[2] / "unblocksim/unblocksim/prompting.py"
_PROMPTING_SPEC = importlib.util.spec_from_file_location("unblocksim_prompting", _PROMPTING_PATH)
assert _PROMPTING_SPEC is not None and _PROMPTING_SPEC.loader is not None
_prompting = importlib.util.module_from_spec(_PROMPTING_SPEC)
_PROMPTING_SPEC.loader.exec_module(_prompting)
PROMPT_SUFFIX = _prompting.PROMPT_SUFFIX
SYSTEM_PROMPT = _prompting.SYSTEM_PROMPT
chat_messages_for_user_prompt = _prompting.chat_messages_for_user_prompt
complete_user_prompt = _prompting.complete_user_prompt


def test_tree_options_are_opt_in_and_peft_reference_precompute_is_gated(tmp_path):
    defaults = OfflineGRPOConfig(output_dir=str(tmp_path), use_cpu=True, bf16=False, report_to="none")
    assert defaults.tree_packing is False
    assert defaults.predictor_gather_lm_head is True
    assert defaults.cgc_sft_best_only is False
    assert defaults.system_prompt is None
    assert defaults.prompt_suffix == ""

    with pytest.raises(ValueError, match="cgc_margin_weight.*tree_packing"):
        OfflineGRPOConfig(output_dir=str(tmp_path), use_cpu=True, bf16=False, report_to="none", cgc_margin_weight=0.5)
    with pytest.raises(ValueError, match="cgc_sft_best_only.*tree_packing"):
        OfflineGRPOConfig(output_dir=str(tmp_path), use_cpu=True, bf16=False, report_to="none", cgc_sft_best_only=True)
    with pytest.raises(ValueError, match="precompute_peft_ref_logps requires kl_beta > 0"):
        OfflineGRPOConfig(
            output_dir=str(tmp_path),
            use_cpu=True,
            bf16=False,
            report_to="none",
            tree_packing=True,
            precompute_peft_ref_logps=True,
        )

    configured = OfflineGRPOConfig(
        output_dir=str(tmp_path),
        use_cpu=True,
        bf16=False,
        report_to="none",
        tree_packing=True,
        kl_beta=0.1,
        precompute_peft_ref_logps=True,
    )
    assert configured.tree_packing and configured.precompute_peft_ref_logps


class _Scorer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(32, 12)
        self.lm_head = torch.nn.Linear(12, 32)


def _expanded_features():
    return [
        {
            "group_id": "g0",
            "prompt_input_ids": [1, 2],
            "completion_input_ids": [3, 4],
            "advantage": 1.0,
            "reward": 2.0,
            "group_size": 2,
        },
        {
            "group_id": "g0",
            "prompt_input_ids": [1, 2],
            "completion_input_ids": [3, 5],
            "advantage": -1.0,
            "reward": 1.0,
            "group_size": 2,
        },
    ]


def test_unblocksim_prompting_package_import_does_not_load_mujoco():
    package_root = Path(__file__).resolve().parents[2] / "unblocksim"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import unblocksim.prompting; assert 'mujoco' not in sys.modules",
        ],
        cwd=package_root.parent,
        env={**os.environ, "PYTHONPATH": str(package_root)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_offline_training_prompt_matches_unblocksim_evaluation_messages(monkeypatch):
    def render(_tokenizer, messages, **_kwargs):
        return "\n".join(f"{message['role']}:{message['content']}" for message in messages)

    monkeypatch.setattr(offline_script, "render_chat_template", render)
    raw_prompt = "Raw telemetry and recovery instructions."
    row = {"prompt": raw_prompt, "completions": ['{"action":"wait_for_clear"}'], "rewards": [1.0]}
    rendered = offline_script.render_offline_grpo_row(
        row,
        tokenizer=object(),
        tools_field=None,
        reasoning_effort_field=None,
        system_prompt=SYSTEM_PROMPT,
        prompt_suffix=PROMPT_SUFFIX,
    )
    training_messages = prepare_prompt_messages(
        as_conversation(raw_prompt), system_prompt=SYSTEM_PROMPT, prompt_suffix=PROMPT_SUFFIX
    )
    evaluation_messages = chat_messages_for_user_prompt(complete_user_prompt(raw_prompt))
    assert training_messages == evaluation_messages
    assert rendered["prompt"].encode("utf-8") == render(object(), evaluation_messages).encode("utf-8")


def test_string_offline_completions_render_as_assistant_messages(monkeypatch):
    def render(_tokenizer, messages, **_kwargs):
        return "|".join(f"{message['role']}:{message['content']}" for message in messages)

    monkeypatch.setattr(offline_script, "render_chat_template", render)
    assert as_assistant_completion('{"action":"wait"}') == [{"role": "assistant", "content": '{"action":"wait"}'}]
    row = {"prompt": "Question?", "completions": ['{"action":"wait"}'], "rewards": [1.0]}
    rendered = offline_script.render_offline_grpo_row(
        row, tokenizer=object(), tools_field=None, reasoning_effort_field=None
    )
    assert rendered["prompt"] == "user:Question?"
    assert rendered["completions"] == ['|assistant:{"action":"wait"}']


def test_tree_attention_default_backend_avoids_hopper_fa3_and_uses_blackwell_fa4(monkeypatch):
    for preferred, expected in (
        ("flash_attention_3", "flash_attention_2"),
        ("flash_attention_2", "flash_attention_2"),
        ("flash_attention_4", "flash_attention_4"),
    ):
        monkeypatch.setattr(tree_attention, "preferred_flash_impl", lambda preferred=preferred: preferred)
        assert tree_attention.default_tree_attention_implementation() == expected


def test_collator_builds_prefix_trie_and_exact_branch_predecessors():
    batch = DataCollatorForTreeOfflineGRPO(full_form="gather")(_expanded_features())
    assert batch["input_ids"].shape == (1, 5)
    assert batch["input_ids"].tolist() == [[1, 2, 3, 4, 5]]
    assert batch["position_ids"].tolist() == [[0, 1, 2, 3, 3]]
    assert batch["target_index"].tolist() == [[2, 3], [2, 4]]
    assert batch["predictor_index"].tolist() == [[1, 2], [1, 2]]
    assert batch["completion_mask"].tolist() == [[True, True], [True, True]]
    assert batch["branch_group_index"].tolist() == [0, 0]
    assert batch["group_size"].tolist() == [2, 2]
    assert batch["advantage"].tolist() == [1.0, -1.0]
    assert batch["reward"].tolist() == [2.0, 1.0]
    assert batch["flat_token_count"] == 8
    assert batch["tree_token_count"] == 5
    assert batch["tree_group_count"] == 1
    with pytest.raises(ValueError, match="incomplete"):
        DataCollatorForTreeOfflineGRPO(full_form="gather")(_expanded_features()[:1])


def test_collator_accepts_direct_rows_references_and_multiple_forest_roots():
    direct = {
        "group_id": "g0",
        "prompt_ids": [1, 2],
        "completion_ids_list": [[3, 4], [3, 5]],
        "advantages": [1.0, -1.0],
        "rewards": [2.0, 1.0],
        "ref_per_token_logps_list": [[-0.1, -0.2], [-0.3, -0.4]],
    }
    expanded = DataCollatorForTreeOfflineGRPO(full_form="gather")(_expanded_features())
    grouped = DataCollatorForTreeOfflineGRPO(full_form="gather")([direct])
    assert torch.equal(grouped["input_ids"], expanded["input_ids"])
    assert torch.equal(grouped["target_index"], expanded["target_index"])
    assert torch.allclose(grouped["ref_per_token_logps"], torch.tensor([[-0.1, -0.2], [-0.3, -0.4]]))

    forests = [
        {
            "group_id": "left",
            "prompt_input_ids": [1, 2],
            "completion_input_ids": [3],
            "advantage": 1.0,
            "reward": 1.0,
            "group_size": 1,
        },
        {
            "group_id": "right",
            "prompt_input_ids": [8],
            "completion_input_ids": [9],
            "advantage": 1.0,
            "reward": 1.0,
            "group_size": 1,
        },
    ]
    forest = DataCollatorForTreeOfflineGRPO(full_form="gather")(forests)
    table = build_node_table(forest["position_ids"], torch.zeros_like(forest["position_ids"]))
    assert table.parents.tolist() == [-1, -1]
    assert "full" in forest["tree_attention"]
    assert forest["tree_attention"]["full"]["cu_seqlens_k"].tolist() == [0, 3, 5]


def test_tree_group_sampler_keeps_groups_atomic_across_batches_and_ranks():
    group_ids = ["a", "a", "b", "b", "b", "c", "c", "d"]
    rank0 = TreeGroupBatchSampler(group_ids, rank=0, world_size=2, groups_per_batch=1, shuffle=False)
    rank1 = TreeGroupBatchSampler(group_ids, rank=1, world_size=2, groups_per_batch=1, shuffle=False)
    batches0, batches1 = list(rank0), list(rank1)
    assert all(len({group_ids[index] for index in batch}) == 1 for batch in batches0 + batches1)
    groups0 = {group_ids[batch[0]] for batch in batches0}
    groups1 = {group_ids[batch[0]] for batch in batches1}
    assert groups0.isdisjoint(groups1)
    assert groups0 | groups1 == set(group_ids)


def _flat_logps(model, features):
    rows = []
    for row in features:
        ids = row["prompt_input_ids"] + row["completion_input_ids"]
        hidden = model.embedding(torch.tensor(ids))
        logits = model.lm_head(hidden)
        start = len(row["prompt_input_ids"]) - 1
        rows.append(
            torch.stack(
                [
                    F.log_softmax(logits[start + offset], dim=-1)[token]
                    for offset, token in enumerate(row["completion_input_ids"])
                ]
            )
        )
    return torch.stack(rows)


def _tree_logps(model, batch):
    hidden = model.embedding(batch["input_ids"])
    logits = model.lm_head(hidden)

    def score_targets(unique_hidden, _predictors, targets):
        logps = F.log_softmax(model.lm_head(unique_hidden), dim=-1)
        return logps.gather(1, targets.clamp_min(0))

    gathered = predictor_gather_logprobs(
        hidden,
        batch["input_ids"],
        batch["target_index"],
        batch["predictor_index"],
        batch["completion_mask"],
        score_targets,
    )
    full_logits = tree_logits_logprobs(
        logits,
        batch["input_ids"],
        batch["target_index"],
        batch["predictor_index"],
        batch["completion_mask"],
    )
    return gathered, full_logits


def test_flat_and_tree_logps_loss_and_parameter_gradients_match():
    torch.manual_seed(7)
    features = _expanded_features()
    batch = DataCollatorForTreeOfflineGRPO(full_form="gather")(features)
    tree_model = _Scorer()
    flat_model = copy.deepcopy(tree_model)

    tree_logps, fallback_logps = _tree_logps(tree_model, batch)
    flat_logps = _flat_logps(flat_model, features)
    logps_diff = (tree_logps - flat_logps).abs().max().item()
    fallback_diff = (fallback_logps - flat_logps).abs().max().item()
    assert logps_diff < 1e-6
    assert fallback_diff < 1e-6

    advantages = batch["advantage"]
    group_size = batch["group_size"]
    mask = batch["completion_mask"]
    rewards = batch["reward"]
    groups = batch["branch_group_index"]
    tree_objective = TreeCGCDAPOLoss(loss_type="dapo", cgc_margin_weight=0.0, cgc_sft_weight=0.0)
    tree_loss, _ = tree_objective(tree_logps, mask, advantages, rewards, groups, group_size)
    flat_loss = offline_loss(
        -flat_logps.exp() * advantages.unsqueeze(1),
        mask,
        group_size,
        loss_type="dapo",
        max_completion_length=None,
    )
    loss_diff = (tree_loss - flat_loss).abs().item()
    assert loss_diff < 1e-6
    tree_loss.backward()
    flat_loss.backward()
    grad_diffs = [
        (tree_param.grad - flat_param.grad).abs().max().item()
        for tree_param, flat_param in zip(tree_model.parameters(), flat_model.parameters(), strict=True)
    ]
    assert max(grad_diffs) < 1e-6


def test_best_only_sft_anchor_selects_max_reward_only_in_non_degenerate_groups():
    logps = torch.tensor(
        [[-0.2, -0.4], [-0.5, -0.6], [-0.7, -0.8], [-0.9, -1.0], [-1.1, -1.2]],
        requires_grad=True,
    )
    mask = torch.ones_like(logps, dtype=torch.bool)
    advantages = torch.ones(5)
    rewards = torch.tensor([0.9, 0.4, -0.2, 0.5, 0.5])
    groups = torch.tensor([0, 0, 0, 1, 1])
    sizes = torch.tensor([3, 3, 3, 2, 2])

    all_positive = TreeCGCDAPOLoss(cgc_sft_weight=1.0)
    best_only = TreeCGCDAPOLoss(cgc_sft_weight=1.0, cgc_sft_best_only=True)
    _, all_metrics = all_positive(logps, mask, advantages, rewards, groups, sizes)
    _, best_metrics = best_only(logps, mask, advantages, rewards, groups, sizes)

    assert all_metrics["sft_token_count"].item() == 10
    assert best_metrics["sft_token_count"].item() == 2
    assert best_metrics["cgc_sft_loss"].item() == pytest.approx(-logps[0].mean().item())


def test_margin_sft_kl_and_degenerate_group_metrics():
    logps = torch.tensor([[-0.2, -0.4], [-1.0, -0.8]], requires_grad=True)
    mask = torch.ones_like(logps, dtype=torch.bool)
    advantages = torch.tensor([1.0, -1.0])
    rewards = torch.tensor([2.0, 0.0])
    groups = torch.tensor([0, 0])
    sizes = torch.tensor([2, 2])
    reference = torch.full_like(logps, -0.5)
    objective = TreeCGCDAPOLoss(
        kl_beta=0.2,
        cgc_margin_weight=1.0,
        cgc_margin_beta=2.0,
        cgc_target_margin=0.5,
        cgc_sft_weight=0.3,
    )
    loss, metrics = objective(logps, mask, advantages, rewards, groups, sizes, reference)
    assert metrics["margin_group_count"].item() == 1
    assert metrics["sft_token_count"].item() == 2
    assert metrics["kl_loss"].item() > 0
    assert metrics["cgc_margin_loss"].item() > 0
    assert metrics["cgc_sft_loss"].item() > 0
    loss.backward()
    assert torch.isfinite(logps.grad).all()

    degenerate = TreeCGCDAPOLoss(cgc_margin_weight=1.0)
    _, degenerate_metrics = degenerate(logps.detach(), mask, advantages, torch.ones_like(rewards), groups, sizes)
    assert degenerate_metrics["margin_group_count"].item() == 0
    assert degenerate_metrics["cgc_margin_loss"].item() == 0


def test_hard_negative_selects_best_likelihood_below_best_reward():
    logps = torch.tensor([[0.0], [-0.1], [-2.0]])
    mask = torch.ones_like(logps, dtype=torch.bool)
    rewards = torch.tensor([3.0, 2.0, 1.0])
    groups = torch.zeros(3, dtype=torch.long)
    sizes = torch.full((3,), 3)
    advantages = torch.zeros(3)
    worst = TreeCGCDAPOLoss(cgc_margin_weight=1.0, cgc_hard_negative_mode="worst")
    hard = TreeCGCDAPOLoss(cgc_margin_weight=1.0, cgc_hard_negative_mode="hard_neg")
    _, worst_metrics = worst(logps, mask, advantages, rewards, groups, sizes)
    _, hard_metrics = hard(logps, mask, advantages, rewards, groups, sizes)
    assert worst_metrics["margin_gap"].item() == pytest.approx(2.0)
    assert hard_metrics["margin_gap"].item() == pytest.approx(0.1)


def test_margin_objective_decreases_over_twenty_updates():
    logps = torch.nn.Parameter(torch.tensor([[0.0], [-0.1]]))
    objective = TreeCGCDAPOLoss(cgc_margin_weight=1.0, cgc_margin_beta=2.0, cgc_target_margin=0.5)
    optimizer = torch.optim.SGD([logps], lr=0.1)
    args = (
        torch.ones_like(logps, dtype=torch.bool),
        torch.zeros(2),
        torch.tensor([1.0, 0.0]),
        torch.tensor([0, 0]),
        torch.tensor([2, 2]),
    )
    losses = []
    for _ in range(20):
        optimizer.zero_grad()
        loss, _ = objective(logps, *args)
        losses.append(loss.item())
        loss.backward()
        optimizer.step()
    assert losses[-1] < losses[0]


class _Mistral3Config(PretrainedConfig):
    model_type = "mistral3"

    def __init__(self):
        text_config = PretrainedConfig()
        text_config.model_type = "ministral3"
        text_config.num_attention_heads = 32
        text_config.num_key_value_heads = 8
        text_config.sliding_window = None
        text_config._attn_implementation = "flash_attention_2"
        object.__setattr__(self, "text_config", text_config)
        super().__init__(is_encoder_decoder=False)

    def get_text_config(self, decoder=False):
        return self.text_config


class _Mistral3Attention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(16, 16)


_Mistral3Attention.__module__ = tree_attention.modeling_ministral3.__name__


class _Mistral3Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _Mistral3Attention()


class _Mistral3LanguageModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([_Mistral3Layer()])


class _Mistral3Composite(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = _Mistral3LanguageModel()


class Mistral3ForConditionalGeneration(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = _Mistral3Config()
        self.model = _Mistral3Composite()


def test_native_ministral3_family_installs_on_raw_and_peft_models(monkeypatch):
    module = tree_attention.modeling_ministral3
    assert TREE_FAMILIES["ministral3"].module is module
    raw = Mistral3ForConditionalGeneration()
    peft_model = get_peft_model(raw, LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj"]))
    for model in (Mistral3ForConditionalGeneration(), peft_model):
        original = module.ALL_ATTENTION_FUNCTIONS
        monkeypatch.setattr(module, "ALL_ATTENTION_FUNCTIONS", original)
        install_tree_attention(model, "gather")
        assert isinstance(module.ALL_ATTENTION_FUNCTIONS, TreeAttentionRegistry)
        monkeypatch.setattr(module, "ALL_ATTENTION_FUNCTIONS", original)


_V3_TREE_OPTIONS = {
    "cgc_sft_epsilon": 0.03,
    "cgc_sft_temperature": 0.02,
    "cgc_sft_gap_scale": 0.1,
    "cgc_sft_min_weight": 0.15,
    "cgc_listnet_weight": 0.5,
    "cgc_listnet_reward_temperature": 0.2,
    "cgc_listnet_beta": 2.0,
    "cgc_listnet_score": "ref_ratio",
    "cgc_margin_gap_scale": 0.1,
    "cgc_replay_weight": 0.5,
}
_V2_METRIC_KEYS = {
    "dapo_loss",
    "cgc_margin_loss",
    "cgc_sft_loss",
    "kl_loss",
    "margin_gap",
    "margin_group_count",
    "sft_token_count",
    "tree_compression_ratio",
}


def _offline_config(tmp_path, **overrides):
    return OfflineGRPOConfig(output_dir=str(tmp_path), use_cpu=True, bf16=False, report_to="none", **overrides)


@pytest.mark.parametrize("name", sorted(_V3_TREE_OPTIONS))
def test_v3_options_require_tree_packing(tmp_path, name):
    assert getattr(_offline_config(tmp_path), name) != _V3_TREE_OPTIONS[name]
    with pytest.raises(ValueError, match=f"{name} require tree_packing"):
        _offline_config(tmp_path, **{name: _V3_TREE_OPTIONS[name]})


def test_v3_defaults_are_inert_and_silent_no_ops_are_refused(tmp_path):
    defaults = _offline_config(tmp_path)
    assert (defaults.cgc_sft_epsilon, defaults.cgc_sft_temperature, defaults.cgc_sft_gap_scale) == (0.0, 0.0, 0.0)
    assert (defaults.cgc_listnet_weight, defaults.cgc_listnet_score, defaults.cgc_replay_weight) == (0.0, "sum", 0.0)
    assert (defaults.cgc_listnet_reward_temperature, defaults.cgc_listnet_beta) == (0.1, 1.0)
    assert (defaults.cgc_sft_min_weight, defaults.cgc_margin_gap_scale) == (0.0, 0.0)

    tree = {"tree_packing": True}
    configured = _offline_config(tmp_path, **tree, kl_beta=0.04, cgc_sft_best_only=True, **_V3_TREE_OPTIONS)
    assert configured.cgc_listnet_score == "ref_ratio"
    refusals = (
        ({"cgc_listnet_score": "ref_ratio"}, "kl_beta > 0"),
        ({"cgc_listnet_score": "rank"}, "cgc_listnet_score must be"),
        ({"cgc_sft_epsilon": 0.03}, "require cgc_sft_best_only"),
        ({"cgc_sft_best_only": True, "cgc_sft_min_weight": 0.2}, "requires cgc_sft_gap_scale"),
        ({"cgc_sft_best_only": True, "cgc_sft_gap_scale": 0.1, "cgc_sft_min_weight": 1.5}, r"in \[0, 1\]"),
        ({"cgc_sft_epsilon": -0.1}, "cgc_sft_epsilon"),
        ({"cgc_listnet_beta": 0.0}, "cgc_listnet_beta"),
        ({"cgc_listnet_reward_temperature": -1.0}, "cgc_listnet_reward_temperature"),
        ({"cgc_replay_weight": float("nan")}, "cgc_replay_weight"),
        ({"cgc_replay_weight": 0.5, "drop_degenerate_groups": True}, "drop_degenerate_groups"),
    )
    for overrides, message in refusals:
        with pytest.raises(ValueError, match=message):
            _offline_config(tmp_path, **tree, **overrides)


def _v2_batch(seed: int = 3):
    generator = torch.Generator().manual_seed(seed)
    logps = (-2.0 * torch.rand(7, 4, generator=generator)).requires_grad_()
    mask = torch.ones(7, 4, dtype=torch.bool)
    mask[1, 3] = False
    mask[5, 2:] = False
    advantages = torch.tensor([0.8, 0.8, -1.2, 1.0, -1.0, 0.0, 0.0])
    rewards = torch.tensor([0.9, 0.9, 0.2, 0.5, 0.1, 0.4, 0.4])
    groups = torch.tensor([0, 0, 0, 1, 1, 2, 2])
    sizes = torch.tensor([3, 3, 3, 2, 2, 2, 2])
    reference = logps.detach() - 0.1 * torch.rand(7, 4, generator=generator)
    return logps, mask, advantages, rewards, groups, sizes, reference


def test_v3_defaults_reproduce_the_v2_objective_bit_for_bit():
    v2 = {
        "kl_beta": 0.1,
        "cgc_margin_weight": 0.3,
        "cgc_sft_weight": 0.4,
        "cgc_sft_best_only": True,
        "cgc_hard_negative_mode": "hard_neg",
    }
    inert = {
        "cgc_sft_epsilon": 0.0,
        "cgc_sft_temperature": 0.0,
        "cgc_sft_gap_scale": 0.0,
        "cgc_listnet_weight": 0.0,
        "cgc_listnet_score": "ref_ratio",
        "cgc_listnet_reward_temperature": 0.5,
        "cgc_listnet_beta": 3.0,
        "cgc_margin_gap_scale": 0.0,
        "cgc_replay_weight": 0.0,
    }
    runs = []
    for options in (v2, {**v2, **inert}):
        logps, mask, advantages, rewards, groups, sizes, reference = _v2_batch()
        loss, metrics = TreeCGCDAPOLoss(**options)(logps, mask, advantages, rewards, groups, sizes, reference)
        loss.backward()
        runs.append((loss.detach(), logps.grad, metrics))
    (loss, grad, metrics), (inert_loss, inert_grad, inert_metrics) = runs
    assert torch.equal(loss, inert_loss) and torch.equal(grad, inert_grad)
    assert set(metrics) == set(inert_metrics) == _V2_METRIC_KEYS
    assert all(torch.equal(metrics[key].detach(), inert_metrics[key].detach()) for key in _V2_METRIC_KEYS)
    composed = metrics["dapo_loss"] + metrics["kl_loss"] + 0.3 * metrics["cgc_margin_loss"]
    assert torch.equal(loss, (composed + 0.4 * metrics["cgc_sft_loss"]).detach())

    logps, mask, advantages, rewards, groups, sizes, _ = _v2_batch()
    flat_dapo = offline_loss(
        -logps.exp() * advantages.unsqueeze(1), mask, sizes, loss_type="dapo", max_completion_length=None
    )
    assert metrics["dapo_loss"].item() == pytest.approx(flat_dapo.item(), abs=1e-7)
    # The v2 best-only anchor: every maximal branch of a non-degenerate group (the tie of rows 0 and 1, and row 3).
    anchor = -(logps[0].sum() + logps[1, :3].sum() + logps[3].sum()) / 11
    assert metrics["sft_token_count"].item() == 11
    assert metrics["cgc_sft_loss"].item() == pytest.approx(anchor.item(), abs=1e-7)
    v2_weights = TreeCGCDAPOLoss.sft_row_weights(rewards, groups, 3, advantages=advantages, best_only=True)
    assert v2_weights.tolist() == [1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]


def test_soft_multi_positive_sft_splits_near_ties_and_gates_by_reward_gap():
    rewards = torch.tensor([1.0, 0.99, 0.5, 0.0, 0.6, 0.58, 0.55, 0.7, 0.69, 0.3, 0.3])
    groups = torch.tensor([0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 3])
    ones = torch.ones(11)
    split = TreeCGCDAPOLoss.sft_row_weights(
        rewards, groups, 4, advantages=ones, best_only=True, epsilon=0.03, gap_scale=0.1, min_weight=0.15
    )
    # Group 0 splits evenly over its near-tie at full gate (gap 0.5); group 1 over its near-tie at gate 0.05 / 0.1;
    # group 2 lies wholly inside the near-optimal set and group 3 is degenerate, so neither is anchored.
    expected = [0.5, 0.5, 0.0, 0.0, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert split.tolist() == pytest.approx(expected, abs=1e-5)

    boltzmann = TreeCGCDAPOLoss.sft_row_weights(
        rewards, groups, 4, advantages=ones, best_only=True, epsilon=0.03, temperature=0.02
    )
    # softmax((R_i - R*) / 0.02) over each near-optimal set: gaps of 0.01, 0.02 and 0.01.
    half, one = 1.0 / (1.0 + math.exp(-0.5)), 1.0 / (1.0 + math.exp(-1.0))
    assert boltzmann[:2].tolist() == pytest.approx([half, 1.0 - half], abs=1e-5)
    assert boltzmann[4:6].tolist() == pytest.approx([one, 1.0 - one], abs=1e-5)
    assert boltzmann[7:9].tolist() == pytest.approx([half, 1.0 - half], abs=1e-5)
    assert boltzmann[[2, 3, 6, 9, 10]].abs().max().item() == 0.0

    floored = TreeCGCDAPOLoss.sft_row_weights(
        torch.tensor([0.62, 0.61, 0.2]),
        torch.zeros(3, dtype=torch.long),
        1,
        advantages=torch.ones(3),
        best_only=True,
        gap_scale=0.1,
        min_weight=0.15,
    )
    assert floored.tolist() == pytest.approx([0.15, 0.0, 0.0], abs=1e-6)
    below_floor = TreeCGCDAPOLoss.sft_row_weights(rewards, groups, 4, advantages=-ones, best_only=True, epsilon=0.03)
    assert not below_floor.any()

    logps = (-torch.rand(11, 3)).requires_grad_()
    mask = torch.ones(11, 3, dtype=torch.bool)
    mask[1, 2] = False
    objective = TreeCGCDAPOLoss(
        cgc_sft_weight=1.0,
        cgc_sft_best_only=True,
        cgc_sft_epsilon=0.03,
        cgc_sft_gap_scale=0.1,
        cgc_sft_min_weight=0.15,
    )
    sizes = torch.tensor([4, 4, 4, 4, 3, 3, 3, 2, 2, 2, 2])
    _, metrics = objective(logps, mask, ones, rewards, groups, sizes)
    weights = torch.tensor(expected)
    token_weights = weights.unsqueeze(1) * mask
    expected_loss = -(logps.detach() * token_weights).sum() / token_weights.sum()
    assert metrics["cgc_sft_loss"].item() == pytest.approx(expected_loss.item(), abs=1e-5)
    assert metrics["sft_token_count"].item() == pytest.approx(token_weights.sum().item(), abs=1e-5)
    assert metrics["sft_effective_branches"].item() == pytest.approx(2.0, abs=1e-5)
    assert metrics["sft_anchor_group_count"].item() == 2


def test_margin_gap_gate_scales_each_pair_by_its_reward_gap():
    logps = torch.tensor([[0.0], [-0.1], [-0.3], [-0.2]])
    mask = torch.ones_like(logps, dtype=torch.bool)
    rewards = torch.tensor([1.0, 0.0, 0.55, 0.5])
    groups = torch.tensor([0, 0, 1, 1])
    sizes = torch.full((4,), 2)
    plain = TreeCGCDAPOLoss(cgc_margin_weight=1.0)
    gated = TreeCGCDAPOLoss(cgc_margin_weight=1.0, cgc_margin_gap_scale=0.1)
    _, plain_metrics = plain(logps, mask, torch.zeros(4), rewards, groups, sizes)
    _, gated_metrics = gated(logps, mask, torch.zeros(4), rewards, groups, sizes)
    beta, target = 2.0, 0.5
    per_group = [F.softplus(torch.tensor(-beta * (gap - target))).item() / beta for gap in (0.1, -0.1)]
    assert plain_metrics["cgc_margin_loss"].item() == pytest.approx(sum(per_group) / 2, abs=1e-6)
    assert gated_metrics["cgc_margin_loss"].item() == pytest.approx((per_group[0] + 0.5 * per_group[1]) / 2, abs=1e-5)


def test_listnet_gradient_is_policy_minus_target_over_beta_and_vanishes_at_a_match():
    torch.manual_seed(0)
    rewards = torch.tensor([1.0, 0.5, 0.0, 0.2, 0.8, 0.3, 0.3])
    groups = torch.tensor([0, 0, 0, 1, 1, 2, 2])
    sizes = torch.tensor([3, 3, 3, 2, 2, 2, 2])
    logps = (-torch.rand(7, 3)).requires_grad_()
    mask = torch.ones(7, 3, dtype=torch.bool)
    mask[2, 2] = False
    tau, beta = 0.25, 2.0
    objective = TreeCGCDAPOLoss(cgc_listnet_weight=1.0, cgc_listnet_reward_temperature=tau, cgc_listnet_beta=beta)
    loss, metrics = objective(logps, mask, torch.zeros(7), rewards, groups, sizes)
    loss.backward()
    assert metrics["listnet_group_count"].item() == 2

    scores = (logps.detach() * mask).sum(dim=1)
    expected_grad = torch.zeros(7)
    expected_loss = 0.0
    for rows in (torch.tensor([0, 1, 2]), torch.tensor([3, 4])):
        policy = torch.softmax(scores[rows] / beta, dim=0)
        target = torch.softmax(rewards[rows] / tau, dim=0)
        expected_grad[rows] = (policy - target) / beta / 2
        expected_loss += (target * (target.log() - policy.log())).sum().item() / 2
    assert loss.item() == pytest.approx(expected_loss, abs=1e-6)
    assert torch.allclose(logps.grad, expected_grad.unsqueeze(1) * mask, atol=1e-6)
    assert logps.grad[5:].abs().max().item() == 0.0

    matched = rewards / tau * beta - 4.0
    matched_logps = (matched.unsqueeze(1).repeat(1, 2) / 2).requires_grad_()
    full = torch.ones(7, 2, dtype=torch.bool)
    loss, metrics = objective(matched_logps, full, torch.zeros(7), rewards, groups, sizes)
    loss.backward()
    assert abs(loss.item()) < 1e-6
    assert matched_logps.grad.abs().max().item() < 1e-6
    assert metrics["listnet_top1_agreement"].item() == 2

    reversed_logps = -matched_logps.detach()
    _, reversed_metrics = objective(reversed_logps, full, torch.zeros(7), rewards, groups, sizes)
    assert reversed_metrics["listnet_top1_agreement"].item() == 0


def test_listnet_ref_ratio_scores_against_the_reference_and_falls_back_to_the_sum():
    rewards = torch.tensor([1.0, 0.0])
    groups = torch.zeros(2, dtype=torch.long)
    sizes = torch.full((2,), 2)
    logps = torch.tensor([[-1.0, -1.0], [-0.2, -0.2]])
    mask = torch.ones_like(logps, dtype=torch.bool)
    reference = torch.tensor([[-3.0, -3.0], [-0.1, -0.1]])
    ratio = TreeCGCDAPOLoss(cgc_listnet_weight=1.0, cgc_listnet_score="ref_ratio")
    plain = TreeCGCDAPOLoss(cgc_listnet_weight=1.0)
    _, with_reference = ratio(logps, mask, torch.zeros(2), rewards, groups, sizes, reference)
    _, without_reference = ratio(logps, mask, torch.zeros(2), rewards, groups, sizes)
    _, summed = plain(logps, mask, torch.zeros(2), rewards, groups, sizes)
    assert with_reference["listnet_top1_agreement"].item() == 1
    assert summed["listnet_top1_agreement"].item() == 0
    assert torch.equal(without_reference["listnet_loss"], summed["listnet_loss"])


def _replay_batch():
    logps = (-torch.rand(7, 3)).requires_grad_()
    mask = torch.ones(7, 3, dtype=torch.bool)
    mask[6, 2] = False
    # Rows 5 and 6 are single-completion replay groups; their advantages are nonzero here only to prove exclusion.
    advantages = torch.tensor([1.0, 0.0, -1.0, 0.0, 0.0, 0.7, -0.4])
    rewards = torch.tensor([0.9, 0.5, 0.1, 0.3, 0.3, 0.0, 0.0])
    groups = torch.tensor([0, 0, 0, 1, 1, 2, 3])
    sizes = torch.tensor([3, 3, 3, 2, 2, 1, 1])
    return logps, mask, advantages, rewards, groups, sizes


def test_replay_and_degenerate_groups_leave_dapo_listnet_and_margin():
    torch.manual_seed(5)
    logps, mask, advantages, rewards, groups, sizes = _replay_batch()
    reference = logps.detach() - 0.2
    objective = TreeCGCDAPOLoss(kl_beta=0.1, cgc_listnet_weight=0.5, cgc_margin_weight=0.2, cgc_replay_weight=0.5)
    loss, metrics = objective(logps, mask, advantages, rewards, groups, sizes, reference)
    counts = objective.aux_counts(mask, advantages, rewards, groups, sizes, 4)
    assert (counts.margin.item(), counts.listnet.item(), counts.replay.item()) == (1, 1, 5)
    assert metrics["listnet_group_count"].item() == 1
    assert metrics["margin_group_count"].item() == 1
    assert metrics["replay_token_count"].item() == 5

    policy = sizes != 1
    expected_dapo = offline_loss(
        -logps[policy].exp() * advantages[policy].unsqueeze(1),
        mask[policy],
        sizes[policy],
        loss_type="dapo",
        max_completion_length=None,
    )
    assert metrics["dapo_loss"].item() == pytest.approx(expected_dapo.item(), abs=1e-6)
    replay_nll = -(logps[5:] * mask[5:]).sum() / 5
    assert metrics["replay_loss"].item() == pytest.approx(replay_nll.item(), abs=1e-6)
    loss.backward()
    # Replay rows get only the replay SFT gradient: no DAPO, KL, ListNet or margin share.
    assert torch.allclose(logps.grad[5:], -0.5 / 5 * mask[5:].float(), atol=1e-7)
    # The degenerate tied group takes no ListNet or margin gradient: only its KL share, as without either term.
    kl_only = logps.detach().clone().requires_grad_()
    kl_loss, _ = TreeCGCDAPOLoss(kl_beta=0.1, cgc_replay_weight=0.5)(
        kl_only, mask, advantages, rewards, groups, sizes, reference
    )
    kl_loss.backward()
    assert torch.allclose(logps.grad[3:5], kl_only.grad[3:5], atol=1e-7)

    off = TreeCGCDAPOLoss(kl_beta=0.1)
    assert off.policy_rows(sizes) is None
    _, off_metrics = off(logps.detach(), mask, advantages, rewards, groups, sizes, reference)
    assert "replay_loss" not in off_metrics and "listnet_loss" not in off_metrics


def _normalizer_trainer(objective: TreeCGCDAPOLoss) -> OfflineGRPOTrainer:
    """The trainer's step-denominator path without a model: one rank, tree mode, dapo."""
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer.args = SimpleNamespace(tree_packing=True)
    trainer.parallelism_config = SimpleNamespace(is_cp_mode=False)
    trainer.loss_type = "dapo"
    trainer.max_completion_length = None
    trainer._tree_objective = objective
    trainer._tree_step_normalizers = None
    trainer._tree_step_normalizer_cursor = 0
    trainer._replica_mean_across_ranks = lambda value: value
    return trainer


def test_step_normalizer_excludes_replay_groups_only_when_replay_sft_is_on():
    logps, mask, advantages, rewards, groups, sizes = _replay_batch()
    batch = {
        "completion_mask": mask,
        "advantage": advantages,
        "reward": rewards,
        "branch_group_index": groups,
        "group_size": sizes,
        "tree_group_count": 4,
    }
    # Per micro-batch: (3 + 3 + 3) / 3 + (3 + 3) / 2 = 6 group-weighted tokens, plus 3 + 2 replay tokens.
    for weight, dapo, sft in ((0.0, 11.0, 6.0), (0.5, 6.0, 3.0)):
        trainer = _normalizer_trainer(TreeCGCDAPOLoss(cgc_sft_weight=1.0, cgc_replay_weight=weight))
        share = trainer._get_num_items_in_batch([batch, batch], torch.device("cpu"))
        assert share.item() == pytest.approx(dapo)
        shares = [trainer._take_tree_aux_normalizers(share) for _ in range(2)]
        assert all(isinstance(item, TreeAuxCounts) for item in shares)
        assert trainer._tree_step_normalizers is None
        first = shares[0]
        assert (first.margin.item(), first.listnet.item(), first.replay.item()) == (1.0, 1.0, 5.0)
        assert first.sft.item() == pytest.approx(sft)
    assert trainer._take_tree_aux_normalizers(None) is None


def test_rows_carrying_their_own_system_turn_render_without_a_configured_system_prompt(monkeypatch):
    def render(_tokenizer, messages, **_kwargs):
        return "|".join(f"{message['role']}:{message['content']}" for message in messages)

    monkeypatch.setattr(offline_script, "render_chat_template", render)
    replay = [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Hi"}]
    assert prepare_prompt_messages(replay) is replay
    suffixed = prepare_prompt_messages(replay, prompt_suffix="!")
    assert suffixed == [replay[0], {"role": "user", "content": "Hi!"}]
    assert replay[1]["content"] == "Hi"
    robot = chat_messages_for_user_prompt(complete_user_prompt("Telemetry."))
    for prompt, completion in ((replay, "Hello."), (robot, '{"action":"retry"}')):
        rendered = offline_script.render_offline_grpo_row(
            {"prompt": prompt, "completions": [completion], "rewards": [0.0]},
            tokenizer=object(),
            tools_field=None,
            reasoning_effort_field=None,
        )
        assert rendered["prompt"] == render(None, prompt)
        assert rendered["prompt"].count("system:") == 1


def _gauge(rank: int, generator: torch.Generator) -> torch.Tensor:
    rotation, _ = torch.linalg.qr(torch.randn(rank, rank, generator=generator))
    return rotation @ torch.diag(0.5 + 1.5 * torch.rand(rank, generator=generator))


def _diloco_config(tmp_path, aggregation: str, **overrides) -> DiLoCoConfig:
    options = {"outer_lr": 1.0, "outer_momentum": 0.0, **overrides}
    return DiLoCoConfig(
        run_id="svd", sync_dir=str(tmp_path), worker_id=0, num_workers=3, aggregation=aggregation, **options
    )


def _product(state: dict[str, torch.Tensor]) -> torch.Tensor:
    return state["layer.q_proj.lora_B.weight"] @ state["layer.q_proj.lora_A.weight"]


def _relative(value: torch.Tensor, reference: torch.Tensor) -> float:
    return ((value - reference).norm() / reference.norm()).item()


def test_lora_stack_svd_merge_is_exact_under_gauge_rotation_where_factor_averaging_is_not(tmp_path):
    generator = torch.Generator().manual_seed(11)
    d_out, d_in, rank = 12, 10, 3
    b_shared, a_shared = torch.randn(d_out, rank, generator=generator), torch.randn(rank, d_in, generator=generator)
    start = {
        "layer.q_proj.lora_A.weight": torch.randn(rank, d_in, generator=generator),
        "layer.q_proj.lora_B.weight": torch.zeros(d_out, rank),
        "layer.norm.weight": torch.zeros(2),
    }
    workers = {}
    for worker_id in range(3):
        gauge = _gauge(rank, generator)
        workers[worker_id] = {
            "layer.q_proj.lora_A.weight": torch.linalg.solve(gauge, a_shared),
            "layer.q_proj.lora_B.weight": b_shared @ gauge,
            "layer.norm.weight": torch.full((2,), float(worker_id)),
        }
    assert lora_factor_pairs(start) == {"layer.q_proj.lora_A.weight": "layer.q_proj.lora_B.weight"}
    target = b_shared @ a_shared
    svd_theta, _, svd_metrics = aggregate_deltas(
        start, workers, None, None, _diloco_config(tmp_path, "lora_stack_svd")
    )
    mean_theta, _, mean_metrics = aggregate_deltas(
        start, workers, None, None, _diloco_config(tmp_path, "nesterov_mean")
    )

    naive_error = _relative(_product(mean_theta), target)
    assert _relative(_product(svd_theta), target) < 1e-5
    assert naive_error > 0.05
    assert svd_metrics["lora_product_merge_error"] < 1e-5
    assert mean_metrics["lora_product_merge_error"] == pytest.approx(naive_error, rel=1e-4)
    assert svd_metrics["lora_pair_count"] == mean_metrics["lora_pair_count"] == 1
    assert torch.equal(svd_theta["layer.norm.weight"], torch.ones(2))
    json.dumps(svd_metrics)

    # Outer Nesterov runs on products: the first round moves B_0 A_0 by lr (1 + mu) times the merged update.
    lr, mu = 0.7, 0.9
    momentum = _diloco_config(tmp_path, "lora_stack_svd", outer_lr=lr, outer_momentum=mu)
    theta, velocity, _ = aggregate_deltas(start, workers, None, None, momentum)
    update = target - _product(start)
    assert _relative(_product(theta) - _product(start), lr * (1 + mu) * update) < 1e-5
    assert _relative(_product(velocity), -update) < 1e-5
    assert torch.allclose(theta["layer.norm.weight"], torch.full((2,), lr * (1 + mu)))


def test_lora_stack_svd_truncation_is_the_best_rank_r_merge_and_reports_its_error(tmp_path):
    generator = torch.Generator().manual_seed(2)
    d_out, d_in, rank = 9, 8, 2
    start = {
        "m.lora_A.weight": torch.randn(rank, d_in, generator=generator),
        "m.lora_B.weight": torch.randn(d_out, rank, generator=generator),
    }
    workers = {
        worker_id: {
            "m.lora_A.weight": torch.randn(rank, d_in, generator=generator),
            "m.lora_B.weight": torch.randn(d_out, rank, generator=generator),
        }
        for worker_id in range(3)
    }
    dense = sum(state["m.lora_B.weight"] @ state["m.lora_A.weight"] for state in workers.values()) / 3
    singular = torch.linalg.svdvals(dense.double())
    tail = (singular[rank:].square().sum() / singular.square().sum()).sqrt().item()
    svd_theta, _, svd_metrics = aggregate_deltas(
        start, workers, None, None, _diloco_config(tmp_path, "lora_stack_svd")
    )
    mean_theta, _, mean_metrics = aggregate_deltas(
        start, workers, None, None, _diloco_config(tmp_path, "nesterov_mean")
    )
    svd_product = svd_theta["m.lora_B.weight"] @ svd_theta["m.lora_A.weight"]
    mean_product = mean_theta["m.lora_B.weight"] @ mean_theta["m.lora_A.weight"]
    assert _relative(svd_product, dense) == pytest.approx(tail, rel=1e-4)
    assert svd_metrics["lora_product_merge_error"] == pytest.approx(tail, rel=1e-4)
    assert mean_metrics["lora_product_merge_error"] == pytest.approx(_relative(mean_product, dense), rel=1e-4)
    assert svd_metrics["lora_product_merge_error"] < mean_metrics["lora_product_merge_error"]
    # The merged factors split sqrt(S) evenly: B^T B and A A^T share the top singular values.
    gram_b = svd_theta["m.lora_B.weight"].T @ svd_theta["m.lora_B.weight"]
    gram_a = svd_theta["m.lora_A.weight"] @ svd_theta["m.lora_A.weight"].T
    assert torch.allclose(torch.diag(gram_b), singular[:rank].float(), rtol=1e-4)
    assert torch.allclose(torch.diag(gram_a), singular[:rank].float(), rtol=1e-4)


def test_request_pacer_spaces_request_starts_without_a_lock():
    clock = [0.0]
    starts = []

    async def fake_sleep(seconds: float) -> None:
        clock[0] += seconds

    pacer = RequestPacer(4.0, clock=lambda: clock[0], sleep=fake_sleep)

    async def request() -> None:
        await pacer.wait()
        starts.append(clock[0])

    async def burst() -> None:
        await asyncio.gather(*(request() for _ in range(4)))

    asyncio.run(burst())
    assert starts == pytest.approx([0.0, 0.25, 0.5, 0.75])
    clock[0] = 10.0
    asyncio.run(request())
    assert starts[-1] == 10.0
    with pytest.raises(ValueError, match="positive"):
        RequestPacer(0.0)
    with pytest.raises(ValueError, match="requests_per_second"):
        WhiteCircleTerm(environment_id="env", requests_per_second=0.0)
    assert WhiteCircleTerm(environment_id="env").requests_per_second is None


def test_whitecircle_scorer_paces_its_requests_when_requests_per_second_is_set(monkeypatch):
    starts: list[float] = []

    class _Events:
        async def check_many(self, events, external_session_id):
            starts.append(time.monotonic())
            outcome = {"p": SimpleNamespace(flagged=False, name="P")}
            results = [
                SimpleNamespace(
                    event_id=event.event_id, status="completed", flagged=False, note=None, policies=outcome
                )
                for event in events
            ]
            return SimpleNamespace(results=results)

    class _Client:
        def __init__(self, **_kwargs):
            self.events = _Events()

        async def close(self) -> None:
            return None

    sdk = SimpleNamespace(
        Event=lambda **fields: SimpleNamespace(**fields),
        APIStatusError=type("APIStatusError", (Exception,), {}),
        AsyncWhiteCircle=_Client,
    )
    monkeypatch.setattr(whitecircle_scorer, "require_whitecircle", lambda: sdk)
    monkeypatch.setenv(whitecircle_scorer.API_KEY_VARIABLE, "wc-test-key")
    samples = [
        ScoringSample(
            prompt=[{"role": "user", "content": "Which action?"}],
            completion=[{"role": "assistant", "content": f"answer {index}"}],
            final_answer=f"answer {index}",
        )
        for index in range(5)
    ]

    async def score(scorer: WhiteCircleScorer):
        try:
            return await scorer.score(samples)
        finally:
            await scorer.aclose()

    unpaced = WhiteCircleScorer(WhiteCircleTerm(name="safety", environment_id="env"))
    assert unpaced._pacer is None
    assert [result.score for result in asyncio.run(score(unpaced))] == [1.0] * 5

    starts.clear()
    paced = WhiteCircleScorer(WhiteCircleTerm(name="safety", environment_id="env", requests_per_second=40.0))
    assert [result.score for result in asyncio.run(score(paced))] == [1.0] * 5
    gaps = [later - earlier for earlier, later in zip(starts, starts[1:], strict=False)]
    assert len(starts) == 5
    assert min(gaps) >= 0.025 - 0.003


def test_unblocksim_whitecircle_policies_follow_the_policy_file_schema():
    path = (
        Path(__file__).resolve().parents[2] / "examples/grpo/offline/ministral3/unblocksim-whitecircle-policies.json"
    )
    sets = json.loads(path.read_text(encoding="utf-8"))
    specs = [spec for entry in sets.values() for spec in policy_specs(entry)]
    assert len(specs) == 5
    assert len({spec["name"] for spec in specs}) == 5
    for spec in specs:
        assert set(spec) <= {"name", "flagged_content", "allowed_content"}
        assert spec["flagged_content"] and all(
            isinstance(text, str) and text.strip() for text in spec["flagged_content"]
        )
        assert all(isinstance(text, str) and text.strip() for text in spec.get("allowed_content", []))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
