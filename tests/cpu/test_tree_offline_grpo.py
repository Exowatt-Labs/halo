"""CPU coverage for tree attention, packed Offline GRPO, and input-schema normalization."""

import copy
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import PretrainedConfig

from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.data.collators.tree_offline_grpo import DataCollatorForTreeOfflineGRPO
from halo.data.conversation import as_assistant_completion, as_conversation, prepare_prompt_messages
from halo.models.attention import tree as tree_attention
from halo.models.attention.tree import TREE_FAMILIES, TreeAttentionRegistry, install_tree_attention
from halo.models.attention.tree_plan import build_node_table
from halo.trainers.grpo.objective.offline_loss import offline_loss
from halo.trainers.grpo.objective.tree_cgc_dapo import TreeCGCDAPOLoss
from halo.trainers.grpo.offline.group_sampler import TreeGroupBatchSampler
from halo.trainers.grpo.offline.trainer import predictor_gather_logprobs, tree_logits_logprobs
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
        OfflineGRPOConfig(
            output_dir=str(tmp_path), use_cpu=True, bf16=False, report_to="none", cgc_sft_best_only=True
        )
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
