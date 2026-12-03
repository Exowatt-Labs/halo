"""Tree-packed Offline GRPO: one flat forest per batch and exact branch-to-token scoring maps."""

from collections import OrderedDict
from dataclasses import dataclass, field
from numbers import Number
from typing import Any

import numpy as np
import torch
from transformers import PreTrainedTokenizerBase

from halo.data.collators.offline_grpo import REF_PER_TOKEN_LOGPS_COLUMN
from halo.models.attention.tree_plan import (
    FULL_ATTENTION_FORMS,
    NodeTable,
    build_tree_attention_plan,
)


@dataclass(eq=False)
class _TrieNode:
    token: int
    children: dict[int, "_TrieNode"] = field(default_factory=dict)

    def child(self, token: int) -> "_TrieNode":
        return self.children.setdefault(token, _TrieNode(token))


@dataclass
class _Group:
    group_id: Any
    prompt: list[int]
    completions: list[list[int]]
    advantages: list[float]
    rewards: list[float]
    references: list[list[float]] | None


def _ids(value, field: str) -> list[int]:
    try:
        return [int(token) for token in value]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Tree Offline GRPO {field} must be a sequence of token IDs") from exc


def _floats(value, field: str) -> list[float]:
    try:
        return [float(item) for item in value]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Tree Offline GRPO {field} must be a sequence of numbers") from exc


def _required(row: dict[str, Any], key: str, row_index: int):
    if key not in row:
        raise ValueError(f"Tree Offline GRPO row {row_index} is missing required field {key!r}")
    return row[key]


def _grouped_rows(features: list[dict[str, Any]]) -> list[_Group]:
    if not features:
        raise ValueError("Tree Offline GRPO needs at least one grouped example per batch")
    direct = ["completion_ids_list" in row for row in features]
    if any(direct) and not all(direct):
        raise ValueError("Tree Offline GRPO cannot mix grouped rows and expanded completion rows in one batch")

    if all(direct):
        groups = []
        seen = set()
        for index, row in enumerate(features):
            group_id = _required(row, "group_id", index)
            try:
                if group_id in seen:
                    raise ValueError(f"Tree Offline GRPO received grouped row {group_id!r} more than once")
                seen.add(group_id)
            except TypeError as exc:
                raise ValueError(f"Tree Offline GRPO group_id must be hashable, got {group_id!r}") from exc
            prompt = _ids(_required(row, "prompt_ids", index), "prompt_ids")
            completions = [_ids(item, "completion_ids_list") for item in _required(row, "completion_ids_list", index)]
            advantages = _floats(_required(row, "advantages", index), "advantages")
            rewards_value = row.get("rewards", row.get("reward"))
            rewards = _floats(rewards_value, "rewards")
            if len(completions) != len(advantages) or len(completions) != len(rewards):
                raise ValueError(
                    f"Tree Offline GRPO group {group_id!r} has {len(completions)} completions, "
                    f"{len(advantages)} advantages and {len(rewards)} rewards"
                )
            if "group_size" in row and int(row["group_size"]) != len(completions):
                raise ValueError(
                    f"Tree Offline GRPO group {group_id!r} declares group_size={row['group_size']}, "
                    f"but has {len(completions)} completions"
                )
            refs_value = row.get("ref_per_token_logps_list", row.get(REF_PER_TOKEN_LOGPS_COLUMN))
            refs = None if refs_value is None else [_floats(item, REF_PER_TOKEN_LOGPS_COLUMN) for item in refs_value]
            if refs is not None:
                if len(refs) != len(completions):
                    raise ValueError(f"Tree Offline GRPO group {group_id!r} has the wrong number of reference rows")
                if any(len(values) != len(completion) for values, completion in zip(refs, completions, strict=True)):
                    raise ValueError(f"Tree Offline GRPO group {group_id!r} has misaligned reference token scores")
            groups.append(_Group(group_id, prompt, completions, advantages, rewards, refs))
        return groups

    by_group: OrderedDict[Any, list[dict[str, Any]]] = OrderedDict()
    for index, row in enumerate(features):
        group_id = _required(row, "group_id", index)
        try:
            by_group.setdefault(group_id, []).append(row)
        except TypeError as exc:
            raise ValueError(f"Tree Offline GRPO group_id must be hashable, got {group_id!r}") from exc

    groups = []
    for group_id, rows in by_group.items():
        first = rows[0]
        prompt = _ids(first.get("prompt_input_ids", first.get("prompt_ids")), "prompt_input_ids")
        prompt_rows = [
            _ids(row.get("prompt_input_ids", row.get("prompt_ids")), "prompt_input_ids") for row in rows
        ]
        if any(row_prompt != prompt for row_prompt in prompt_rows):
            raise ValueError(f"Tree Offline GRPO group {group_id!r} has inconsistent prompts")
        completions = [
            _ids(row.get("completion_input_ids", row.get("completion_ids")), "completion_input_ids") for row in rows
        ]
        advantages = [float(_required(row, "advantage", index)) for index, row in enumerate(rows)]
        rewards = []
        for index, row in enumerate(rows):
            reward = row.get("reward", row.get("rewards"))
            if not isinstance(reward, Number):
                raise ValueError(f"Tree Offline GRPO expanded row {index} needs one numeric 'reward'")
            rewards.append(float(reward))
        declared_sizes = {int(row.get("group_size", len(rows))) for row in rows}
        if declared_sizes != {len(rows)}:
            raise ValueError(
                f"Tree Offline GRPO group {group_id!r} is incomplete in this microbatch: "
                f"received {len(rows)} rows, declared sizes {sorted(declared_sizes)}"
            )
        has_refs = [REF_PER_TOKEN_LOGPS_COLUMN in row for row in rows]
        if any(has_refs) and not all(has_refs):
            raise ValueError(f"Tree Offline GRPO group {group_id!r} mixes rows with and without reference log-probs")
        refs = None
        if all(has_refs):
            refs = []
            for completion, row in zip(completions, rows, strict=True):
                values = _floats(row[REF_PER_TOKEN_LOGPS_COLUMN], REF_PER_TOKEN_LOGPS_COLUMN)
                if len(values) != len(completion):
                    raise ValueError(
                        f"{REF_PER_TOKEN_LOGPS_COLUMN} holds {len(values)} values for a completion of "
                        f"{len(completion)} tokens in group {group_id!r}"
                    )
                refs.append(values)
        groups.append(_Group(group_id, prompt, completions, advantages, rewards, refs))

    has_refs = [group.references is not None for group in groups]
    if any(has_refs) and not all(has_refs):
        raise ValueError("Tree Offline GRPO cannot mix groups with and without reference log-probs")
    return groups


@dataclass
class DataCollatorForTreeOfflineGRPO:
    """Build a depth-first trie forest from complete groups; each batch item must contain whole groups."""

    tokenizer: PreTrainedTokenizerBase | None = None
    full_form: str = "gather"
    sliding_window: int | None = None
    conv_kernel: int | None = None
    sparse_attention: bool = False

    def __post_init__(self) -> None:
        if self.full_form not in FULL_ATTENTION_FORMS:
            raise ValueError(f"tree full_form must be one of {FULL_ATTENTION_FORMS}, got {self.full_form!r}")

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        groups = _grouped_rows(features)
        if any(not group.prompt for group in groups):
            group = next(group for group in groups if not group.prompt)
            raise ValueError(f"Tree Offline GRPO group {group.group_id!r} has an empty prompt")
        if any(not group.completions for group in groups):
            group = next(group for group in groups if not group.completions)
            raise ValueError(f"Tree Offline GRPO group {group.group_id!r} has no completions")
        if any(not completion for group in groups for completion in group.completions):
            raise ValueError("Tree Offline GRPO cannot score an empty completion sequence")

        roots: list[_TrieNode] = []
        branch_nodes: list[tuple[int, list[_TrieNode], list[_TrieNode]]] = []
        branch_group_indices: list[int] = []
        advantages: list[float] = []
        rewards: list[float] = []
        references: list[list[float]] = []
        has_references = groups[0].references is not None
        flat_token_count = 0

        for group_index, group in enumerate(groups):
            root = _TrieNode(-1)
            prompt_end = root
            for token in group.prompt:
                prompt_end = prompt_end.child(token)
            roots.append(root)
            flat_token_count += len(group.prompt) * len(group.completions)
            for branch_index, completion in enumerate(group.completions):
                node = prompt_end
                predictors: list[_TrieNode] = []
                targets: list[_TrieNode] = []
                for token in completion:
                    predictors.append(node)
                    node = node.child(token)
                    targets.append(node)
                branch_nodes.append((group_index, predictors, targets))
                branch_group_indices.append(group_index)
                advantages.append(group.advantages[branch_index])
                rewards.append(group.rewards[branch_index])
                flat_token_count += len(completion)
                if has_references:
                    assert group.references is not None
                    references.append(group.references[branch_index])

        token_ids: list[int] = []
        positions: list[int] = []
        starts: list[int] = []
        lengths: list[int] = []
        parents: list[int] = []
        token_offsets: dict[_TrieNode, int] = {}

        def emit(first: _TrieNode, parent: int, position: int) -> None:
            segment: list[_TrieNode] = []
            node = first
            while True:
                segment.append(node)
                if len(node.children) != 1:
                    break
                node = next(iter(node.children.values()))
            node_index = len(starts)
            starts.append(len(token_ids))
            lengths.append(len(segment))
            parents.append(parent)
            for offset, item in enumerate(segment):
                token_offsets[item] = len(token_ids)
                token_ids.append(item.token)
                positions.append(position + offset)
            for child in node.children.values():
                emit(child, node_index, position + len(segment))

        for root in roots:
            for child in root.children.values():
                emit(child, -1, 0)

        table = NodeTable(
            starts=np.asarray(starts, dtype=np.int64),
            lengths=np.asarray(lengths, dtype=np.int64),
            parents=np.asarray(parents, dtype=np.int64),
        )
        plan = build_tree_attention_plan(
            table,
            sliding_window=self.sliding_window,
            full_form=self.full_form,
            conv_kernel=self.conv_kernel,
            sparse_attention=self.sparse_attention,
        )

        branch_count = len(branch_nodes)
        max_completion = max((len(targets) for _, _, targets in branch_nodes), default=0)
        target_index = torch.full((branch_count, max_completion), -1, dtype=torch.long)
        predictor_index = torch.full_like(target_index, -1)
        completion_mask = torch.zeros((branch_count, max_completion), dtype=torch.bool)
        for branch, (_group_index, predictors, targets) in enumerate(branch_nodes):
            count = len(targets)
            if count:
                target_index[branch, :count] = torch.tensor([token_offsets[node] for node in targets])
                predictor_index[branch, :count] = torch.tensor([token_offsets[node] for node in predictors])
                completion_mask[branch, :count] = True

        output: dict[str, Any] = {
            "input_ids": torch.tensor(token_ids, dtype=torch.long).unsqueeze(0),
            "position_ids": torch.tensor(positions, dtype=torch.long).unsqueeze(0),
            "tree_attention": plan,
            "target_index": target_index,
            "predictor_index": predictor_index,
            "completion_mask": completion_mask,
            "branch_group_index": torch.tensor(branch_group_indices, dtype=torch.long),
            "group_size": torch.tensor([len(group.completions) for group in groups for _ in group.completions], dtype=torch.long),
            "advantage": torch.tensor(advantages, dtype=torch.float32),
            "reward": torch.tensor(rewards, dtype=torch.float32),
            "flat_token_count": flat_token_count,
            "tree_token_count": len(token_ids),
            "tree_group_count": len(groups),
        }
        if has_references:
            ref_grid = torch.zeros((branch_count, max_completion), dtype=torch.float32)
            for branch, values in enumerate(references):
                if values:
                    ref_grid[branch, : len(values)] = torch.tensor(values, dtype=torch.float32)
            output[REF_PER_TOKEN_LOGPS_COLUMN] = ref_grid
        return output
