"""CPU planner and bucket snapshots recorded from ART main at 6103d3952."""

from dataclasses import fields, is_dataclass
import hashlib
import json

from pydantic import BaseModel
import pytest
import torch

from art.megatron.context_parallel.layout_index import TokenLayoutIndex
from art.megatron.gdn import gdn_prefix_tree as gdn

# Includes every decision field, rank-local bucket tensor, and exchange plan.
_MAIN_SHA256 = {
    (2, 1024): "a7299ab51f615937d34d1cc988a31a3e2f0c898d938f3b9fb4716a6d93f1fea4",
    (4, 1024): "aa13578fea1d5a35e21c69b2191da15215333a059f755b7d95a96969f8a97faa",
    (2, 32768): "d3888fe67126a37859911072cf55fd539eaaf0ca5de0d264ecc94dea2f762f30",
    (4, 32768): "2105fd0c8fc2df4b7298541347d1595aabbc3084a71f70524e9b953bbc6f518c",
}


def _metadata(value):
    if isinstance(value, torch.Tensor):
        return {
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "sha256": hashlib.sha256(value.numpy().tobytes()).hexdigest(),
        }
    if isinstance(value, BaseModel):
        value = {name: getattr(value, name) for name in type(value).model_fields}
    elif is_dataclass(value):
        value = {field.name: getattr(value, field.name) for field in fields(value)}
    if isinstance(value, dict):
        return {key: _metadata(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_metadata(item) for item in value]
    return value


def _default_plan_metadata(cp_size, prefix_length, planner=gdn):
    groups, parents = [], []
    for length, group, parent in (
        (prefix_length, 0, 0),
        (512, 1, 0),
        (512, 2, 0),
        (512, 3, 3),
        (512, 4, 3),
    ):
        groups.extend([group] * length)
        parents.extend([parent] * length)
    spec = planner.parse_gdn_prefix_tree_segments(
        torch.tensor([groups]), torch.tensor([parents])
    )
    ranges = tuple(
        ((len(groups) * r // cp_size, len(groups) * (r + 1) // cp_size, 0),)
        for r in range(cp_size)
    )
    layout = TokenLayoutIndex(ranges, tuple(b - a for ((a, b, _),) in ranges))
    decision = planner.build_gdn_global_execution_decision(
        spec,
        cp_size=cp_size,
        attention_token_layout_index=layout,
    )
    plans = tuple(
        planner.materialize_gdn_rank_execution_plan(
            spec, decision, device="cpu", cp_rank=rank
        )
        for rank in range(cp_size)
    )
    return spec, decision, plans


@pytest.mark.parametrize("cp_size,prefix_length", _MAIN_SHA256)
def test_default_cp_decisions_and_buckets_match_main(cp_size, prefix_length):
    _, decision, plans = _default_plan_metadata(cp_size, prefix_length)
    assert any(decision.chained_nodes) == (prefix_length >= 32768)
    snapshot = json.dumps(
        _metadata((decision, plans)), sort_keys=True, separators=(",", ":")
    )
    assert (
        hashlib.sha256(snapshot.encode()).hexdigest()
        == _MAIN_SHA256[cp_size, prefix_length]
    )


@pytest.mark.parametrize("prefix_length", [1024, 32768])
def test_gdn_local_and_chained_buckets_address_their_own_parent_and_tokens(
    prefix_length,
):
    spec, decision, plans = _default_plan_metadata(4, prefix_length)
    for plan in plans:
        local = torch.tensor(plan.gdn_token_indices)
        assert local.tolist() == sorted(local.tolist())
        covered = []
        for buckets in (
            plan.tree_segment_buckets_by_depth,
            plan.tree_chain_buckets_by_depth,
        ):
            for depth, level in enumerate(buckets):
                for bucket in level:
                    ends = bucket.cu_seqlens_cpu.tolist()
                    for column, node in enumerate(bucket.family_indices.tolist()):
                        seg = spec.tree_segments[node]
                        parent = spec.tree_parent_indices[node]
                        assert bucket.parent_indices is not None
                        assert bucket.parent_indices[column].item() == parent
                        assert spec.tree_depths[node] == depth
                        if parent >= 0:
                            assert spec.tree_segments[parent].end <= seg.start
                        positions = bucket.position_indices[
                            ends[column] : ends[column + 1]
                        ]
                        actual = local[positions]
                        assert torch.equal(
                            actual, local[(local >= seg.start) & (local < seg.end)]
                        )
                        covered.extend(positions.tolist())
        assert sorted(covered) == list(range(plan.gdn_token_count))
    assert any(decision.chained_nodes) == (prefix_length == 32768)
