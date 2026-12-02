from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
import hashlib
import json
from threading import Lock
from typing import Any, cast

import numpy as np
from pydantic import BaseModel
import torch

from art.loss import shift_tensor
from art.megatron.selective_lm_head import LmHeadTokenSelection
from art.preprocessing.pack import PackedTensors

from .builder import build_prefix_tree_attention_spec
from .layout_index import TokenLayoutIndex
from .types import (
    ArtContextParallelState,
    AttnMaskKind,
    AttnSlice,
    ContextParallelConfig,
    ContextParallelWorkloadProfile,
    CpBlockMaskVariant,
    DispatchedPackedTensors,
    DkvReducePlan,
    ExactMaskMetadata,
    KvFetchPlan,
    LazyAttnSlices,
    PackedBatchAttentionSpec,
    PackedRowAttentionSpec,
    ParallelTopology,
    PreparedMegatronBatch,
    RankRuntimePlan,
    StagePlan,
    TokenRange,
    TrainingMicrobatchWorkload,
)

_CP4_SEARCH_PROBE_CANDIDATE_LIMIT = 2
_CP4_SEARCH_PROBE_IMPROVEMENT_MS = 1.0
_FOLDED_REFINEMENT_MAX_STEPS = 2
_FOLDED_REFINEMENT_CANDIDATE_LIMIT = 4
_FOLDED_REFINEMENT_SPREAD_THRESHOLD = 0.01
_FOLDED_FASTER_TOKEN_REDUCTION_MIN = 0.10
_FOLDED_PARITY_TOKEN_REDUCTION_MIN = 0.15
_FOLDED_PARITY_SCORE_TOLERANCE = 1.015
_PLAN_CACHE_MAX_ENTRIES = 128

StagePiece = tuple[TokenRange, TokenRange, AttnMaskKind, int | None]
StageSliceKey = tuple[int, int, int, int, int, str, int]
ProfiledChunkPiece = tuple[int, int, int, int, int, int, str, int | None]


@dataclass(frozen=True)
class _PlanningBundle:
    spec: PackedBatchAttentionSpec
    row_spec: PackedRowAttentionSpec
    chunk_ranges: tuple[TokenRange, ...]
    owners: tuple[int, ...]
    wave_assignment: tuple[int, ...]
    token_layout_index: TokenLayoutIndex
    gdn_execution_spec: Any | None = None


_PLANNING_BUNDLE_CACHE: dict[str, _PlanningBundle] = {}
_RUNTIME_PLAN_CACHE: dict[str, tuple[RankRuntimePlan, ...]] = {}
_RANK_RUNTIME_PLAN_CACHE: dict[tuple[str, int], RankRuntimePlan] = {}
_GDN_GLOBAL_DECISION_CACHE: dict[tuple[str, str], Any] = {}
_GDN_RANK_PLAN_CACHE: dict[tuple[str, str, int | None, int, str], Any] = {}
_PLAN_CACHE_LOCK = Lock()


def _json_cache_key(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _cache_put(cache: dict[Any, Any], key: Any, value: Any) -> None:
    with _PLAN_CACHE_LOCK:
        if key not in cache and len(cache) >= _PLAN_CACHE_MAX_ENTRIES:
            cache.pop(next(iter(cache)))
        cache[key] = value


def _metadata_tensor_digest(tensor: torch.Tensor) -> str:
    """Digest planning metadata without touching CUDA in the normal path.

    CP lookahead depends on this function receiving CPU metadata. CUDA input is
    still accepted for compatibility, but the device-to-host copy below will
    synchronize and break host-ahead overlap with the previous microbatch's GPU
    work.
    """
    cpu_tensor = tensor.detach().to(device="cpu").contiguous()
    digest = hashlib.sha1()
    digest.update(str(tuple(cpu_tensor.shape)).encode("utf-8"))
    digest.update(str(cpu_tensor.dtype).encode("utf-8"))
    digest.update(cpu_tensor.numpy().tobytes())
    return digest.hexdigest()


def _planning_metadata_cpu(tensor: torch.Tensor) -> torch.Tensor:
    """Return metadata on CPU for the no-sync CP planning boundary.

    Production lookahead callers should pass CPU tensors, making this a cheap
    detach/contiguous operation. CUDA input is a compatibility fallback and
    necessarily synchronizes.
    """
    return tensor.detach().to(device="cpu").contiguous()


def _planning_bundle_cache_key(
    *,
    group_ids: torch.Tensor,
    parent_ids: torch.Tensor,
    topology: ParallelTopology,
    config: ContextParallelConfig,
    original_seq_len: int,
    build_gdn_execution_spec: bool,
) -> str:
    return _json_cache_key(
        {
            "group_ids": _metadata_tensor_digest(group_ids),
            "parent_ids": _metadata_tensor_digest(parent_ids),
            "topology": _dataclass_payload(topology),
            "config": _dataclass_payload(config),
            "original_seq_len": int(original_seq_len),
            "build_gdn_execution_spec": bool(build_gdn_execution_spec),
        }
    )


def _get_or_build_planning_bundle(
    *,
    group_ids: torch.Tensor,
    parent_ids: torch.Tensor,
    topology: ParallelTopology,
    config: ContextParallelConfig,
    original_seq_len: int,
    build_gdn_execution_spec: bool,
) -> tuple[str, _PlanningBundle, torch.Tensor, torch.Tensor]:
    group_ids_cpu = _planning_metadata_cpu(group_ids)
    parent_ids_cpu = _planning_metadata_cpu(parent_ids)
    planning_key = _planning_bundle_cache_key(
        group_ids=group_ids_cpu,
        parent_ids=parent_ids_cpu,
        topology=topology,
        config=config,
        original_seq_len=original_seq_len,
        build_gdn_execution_spec=build_gdn_execution_spec,
    )
    bundle = _PLANNING_BUNDLE_CACHE.get(planning_key)
    if bundle is not None:
        return planning_key, bundle, group_ids_cpu, parent_ids_cpu

    spec = build_prefix_tree_attention_spec(
        group_ids=group_ids_cpu,
        parent_ids=parent_ids_cpu,
    )
    gdn_execution_spec = None
    if build_gdn_execution_spec:
        from art.megatron.gdn.gdn_prefix_tree import parse_gdn_prefix_tree_segments

        gdn_execution_spec = parse_gdn_prefix_tree_segments(
            group_ids_cpu,
            parent_ids_cpu,
        )
    row_spec, chunk_ranges, owners, wave_assignment = _runtime_plan_assignment(
        spec,
        topology=topology,
        config=config,
    )
    bundle = _PlanningBundle(
        spec=spec,
        row_spec=row_spec,
        chunk_ranges=chunk_ranges,
        owners=owners,
        wave_assignment=wave_assignment,
        token_layout_index=_build_runtime_token_layout_index(
            chunk_ranges=chunk_ranges,
            owners=owners,
            cp_size=max(int(topology.cp), 1),
        ),
        gdn_execution_spec=gdn_execution_spec,
    )
    _cache_put(_PLANNING_BUNDLE_CACHE, planning_key, bundle)
    return planning_key, bundle, group_ids_cpu, parent_ids_cpu


@dataclass(frozen=True)
class ContextParallelPlanSummary:
    """Structure of one packed row's context-parallel plan: the number of
    remote attention waves and the largest per-rank token load. Derived from
    the cached planning bundle, so a caller that summarizes a row and then
    executes it pays for the assignment search once."""

    wave_count: int
    max_rank_tokens: int


def summarize_prefix_tree_plan(
    *,
    group_ids: torch.Tensor,
    parent_ids: torch.Tensor,
    topology: ParallelTopology,
    config: ContextParallelConfig,
    original_seq_len: int,
    build_gdn_execution_spec: bool = False,
) -> ContextParallelPlanSummary:
    """Plan one packed row (CPU metadata) and report its CP plan structure.

    The layout planner's second stage prices shortlisted layouts with this;
    the bundle it builds is the one ``prepare_cp_micro`` reuses for the layout
    that is finally executed.
    """

    _planning_key, bundle, _group_ids, _parent_ids = _get_or_build_planning_bundle(
        group_ids=group_ids,
        parent_ids=parent_ids,
        topology=topology,
        config=config,
        original_seq_len=original_seq_len,
        build_gdn_execution_spec=build_gdn_execution_spec,
    )
    wave_count = max(bundle.wave_assignment) + 1 if bundle.wave_assignment else 0
    return ContextParallelPlanSummary(
        wave_count=int(wave_count),
        max_rank_tokens=int(
            max(bundle.token_layout_index.token_counts_by_rank, default=0)
        ),
    )


def _get_or_build_bundle_rank_plan(
    *,
    planning_key: str,
    bundle: _PlanningBundle,
    original_seq_len: int,
    target_rank: int,
    block_size: int,
) -> RankRuntimePlan:
    """Materialize only the caller's rank plan at the host-ahead boundary.

    Building every rank plan here scales CPU work with CP size, can exceed the
    planning budget, and exposes planning after lookahead GPU work completes.
    Each rank plan depends only on the shared assignment, so peer plans are not
    part of this runtime boundary.
    """
    cache_key = (planning_key, int(target_rank))
    cached = _RANK_RUNTIME_PLAN_CACHE.get(cache_key)
    if cached is not None:
        return cached
    plan = replace(
        _build_rank_runtime_plan(
            row_spec=bundle.row_spec,
            chunk_ranges=bundle.chunk_ranges,
            owners=bundle.owners,
            wave_assignment=bundle.wave_assignment,
            token_layout_index=bundle.token_layout_index,
            cp_size=len(bundle.token_layout_index.token_counts_by_rank),
            original_seq_len=original_seq_len,
            target_rank=target_rank,
            block_size=block_size,
        ),
        planning_key=planning_key,
    )
    _cache_put(_RANK_RUNTIME_PLAN_CACHE, cache_key, plan)
    return plan


def _gdn_planner_config_cache_key(gdn_planner_config: Any | None) -> str:
    return (
        _json_cache_key(_dataclass_payload(gdn_planner_config))
        if gdn_planner_config is not None
        else ""
    )


def _gdn_rank_plan_cache_key(
    *,
    planning_key: str,
    cp_rank: int,
    gdn_planner_config: Any | None,
    device: torch.device,
) -> tuple[str, str, int | None, int, str]:
    return (
        planning_key,
        device.type,
        device.index,
        int(cp_rank),
        _gdn_planner_config_cache_key(gdn_planner_config),
    )


def _plan_gdn_global_execution(
    *,
    planning_key: str,
    bundle: _PlanningBundle,
    topology: ParallelTopology,
    gdn_planner_config: Any | None,
) -> Any:
    """Select one all-rank GDN decision without rank-local tensors."""
    if bundle.gdn_execution_spec is None:
        raise RuntimeError("GDN CP planning requires a parsed execution spec")
    cache_key = (
        planning_key,
        _gdn_planner_config_cache_key(gdn_planner_config),
    )
    cached = _GDN_GLOBAL_DECISION_CACHE.get(cache_key)
    if cached is not None:
        return cached

    from art.megatron.gdn.gdn_prefix_tree import (
        build_gdn_global_execution_decision,
    )

    decision = build_gdn_global_execution_decision(
        bundle.gdn_execution_spec,
        cp_size=int(topology.cp),
        attention_token_layout_index=bundle.token_layout_index,
        planner_config=gdn_planner_config,
    )
    _cache_put(_GDN_GLOBAL_DECISION_CACHE, cache_key, decision)
    return decision


def _plan_gdn_rank_execution(
    *,
    planning_key: str,
    bundle: _PlanningBundle,
    topology: ParallelTopology,
    cp_rank: int,
    gdn_planner_config: Any | None,
) -> Any:
    """Plan one GDN rank on CPU at the explicit CP planning boundary."""
    if bundle.gdn_execution_spec is None:
        raise RuntimeError("GDN CP planning requires a parsed execution spec")
    cache_key = _gdn_rank_plan_cache_key(
        planning_key=planning_key,
        cp_rank=cp_rank,
        gdn_planner_config=gdn_planner_config,
        device=torch.device("cpu"),
    )
    cached = _GDN_RANK_PLAN_CACHE.get(cache_key)
    if cached is not None:
        return cached

    decision = _plan_gdn_global_execution(
        planning_key=planning_key,
        bundle=bundle,
        topology=topology,
        gdn_planner_config=gdn_planner_config,
    )
    from art.megatron.gdn.gdn_prefix_tree import materialize_gdn_rank_execution_plan

    plan = materialize_gdn_rank_execution_plan(
        bundle.gdn_execution_spec,
        decision,
        device="cpu",
        cp_rank=int(cp_rank),
        planner_config=gdn_planner_config,
    )
    _cache_put(_GDN_RANK_PLAN_CACHE, cache_key, plan)
    return plan


def _materialize_preplanned_gdn_rank_execution(
    *,
    planning_key: str,
    cp_rank: int,
    gdn_planner_config: Any | None,
    device: torch.device,
) -> Any:
    """Materialize a CPU-planned GDN rank without permitting late planning."""
    cpu_key = _gdn_rank_plan_cache_key(
        planning_key=planning_key,
        cp_rank=cp_rank,
        gdn_planner_config=gdn_planner_config,
        device=torch.device("cpu"),
    )
    cpu_plan = _GDN_RANK_PLAN_CACHE.get(cpu_key)
    if cpu_plan is None:
        raise RuntimeError(
            "GDN execution plan was not built at the CPU planning boundary"
        )
    if device.type == "cpu":
        return cpu_plan

    device_key = _gdn_rank_plan_cache_key(
        planning_key=planning_key,
        cp_rank=cp_rank,
        gdn_planner_config=gdn_planner_config,
        device=device,
    )
    device_plan = _GDN_RANK_PLAN_CACHE.get(device_key)
    if device_plan is not None:
        return device_plan

    from art.megatron.gdn.gdn_prefix_tree import (
        move_gdn_rank_execution_plan_to_device,
    )

    device_plan = move_gdn_rank_execution_plan_to_device(cpu_plan, device)
    _cache_put(_GDN_RANK_PLAN_CACHE, device_key, device_plan)
    return device_plan


def context_parallel_rank_model_token_counts(
    *,
    group_ids: torch.Tensor,
    parent_ids: torch.Tensor,
    topology: ParallelTopology,
    config: ContextParallelConfig,
    original_seq_len: int,
    build_gdn_execution_spec: bool,
    gdn_planner_config: Any | None = None,
) -> tuple[int, ...]:
    """Return each CP rank's maximum model rows across physical layouts."""
    planning_key, bundle, _group_ids_cpu, _parent_ids_cpu = (
        _get_or_build_planning_bundle(
            group_ids=group_ids,
            parent_ids=parent_ids,
            topology=topology,
            config=config,
            original_seq_len=original_seq_len,
            build_gdn_execution_spec=build_gdn_execution_spec,
        )
    )
    attention_counts = bundle.token_layout_index.token_counts_by_rank
    if not build_gdn_execution_spec:
        return attention_counts
    decision = _plan_gdn_global_execution(
        planning_key=planning_key,
        bundle=bundle,
        topology=topology,
        gdn_planner_config=gdn_planner_config,
    )
    gdn_counts = decision.gdn_token_counts_by_rank
    return tuple(
        max(attention_count, gdn_count)
        for attention_count, gdn_count in zip(attention_counts, gdn_counts, strict=True)
    )


def context_parallel_memory_workload(
    *,
    group_ids: torch.Tensor,
    parent_ids: torch.Tensor,
    topology: ParallelTopology,
    config: ContextParallelConfig,
    original_seq_len: int,
    build_gdn_execution_spec: bool,
    gdn_planner_config: Any | None = None,
) -> tuple[str, tuple[tuple[int, ...], ...]]:
    """Rank-wise caller coverage from the same cached plans as execution.

    The family fixes the attention algorithm/configuration and GDN chain/local
    decisions, without fixing length. Numeric dimensions cover both model rows
    and attention/GDN workspace. Keep ranks separate: caller peaks are local,
    so a measurement's busiest rank cannot cover another rank's larger request.
    """
    planning_key, bundle, _, _ = _get_or_build_planning_bundle(
        group_ids=group_ids,
        parent_ids=parent_ids,
        topology=topology,
        config=config,
        original_seq_len=original_seq_len,
        build_gdn_execution_spec=build_gdn_execution_spec,
    )
    decision = (
        _plan_gdn_global_execution(
            planning_key=planning_key,
            bundle=bundle,
            topology=topology,
            gdn_planner_config=gdn_planner_config,
        )
        if build_gdn_execution_spec
        else None
    )
    loads = []
    masks = []
    for rank, attention_rows in enumerate(
        bundle.token_layout_index.token_counts_by_rank
    ):
        plan = _get_or_build_bundle_rank_plan(
            planning_key=planning_key,
            bundle=bundle,
            original_seq_len=original_seq_len,
            target_rank=rank,
            block_size=config.block_size,
        )
        stages = [s for s in plan.stage_plans if s.q_len and s.k_len and s.slices]
        qs = [s.q_len for s in stages]
        ks = [s.k_len for s in stages]
        pairs = [q * k for q, k in zip(qs, ks, strict=True)]
        stage_mask_kinds: set[str] = set()
        for stage in stages:
            if isinstance(stage.slices, LazyAttnSlices):
                stage_mask_kinds.update(stage.slices.mask_kinds)
            else:
                stage_mask_kinds.update(s.mask_kind.value for s in stage.slices)
        masks.append(sorted(stage_mask_kinds))
        gdn_rows = bucket_rows = bucket_count = segments = states = 0
        max_bucket = exchange_send = exchange_recv = 0
        if decision is not None:
            gdn_rows = decision.gdn_token_counts_by_rank[rank]
            gdn = _plan_gdn_rank_execution(
                planning_key=planning_key,
                bundle=bundle,
                topology=topology,
                cp_rank=rank,
                gdn_planner_config=gdn_planner_config,
            )
            buckets = [
                bucket
                for depth in gdn.tree_segment_buckets_by_depth
                + gdn.tree_chain_buckets_by_depth
                for bucket in depth
            ]
            bucket_rows = sum(b.length * b.segment_count for b in buckets)
            max_bucket = max((b.length for b in buckets), default=0)
            bucket_count = len(buckets)
            segments = sum(b.segment_count for b in buckets)
            states = sum(b.segment_count * int(b.needs_final_state) for b in buckets)
            if gdn.attention_to_gdn is not None:
                exchange_send = gdn.attention_to_gdn.source_token_counts_by_rank[rank]
                exchange_recv = gdn.attention_to_gdn.dest_token_counts_by_rank[rank]
        loads.append(
            (
                max(attention_rows, gdn_rows),
                attention_rows,
                gdn_rows,
                max(qs, default=0),
                max(ks, default=0),
                sum(qs),
                sum(ks),
                sum(pairs),
                max(pairs, default=0),
                sum(plan.remote_dkv_reduce_plan.recv_splits),
                sum(plan.remote_dkv_reduce_plan.send_splits),
                len(stages),
                len(plan.local_row_ranges),
                bucket_rows,
                max_bucket,
                bucket_count,
                segments,
                states,
                exchange_send,
                exchange_recv,
            )
        )
    family = _json_cache_key(
        {
            "version": 1,
            "attention_config": _dataclass_payload(config),
            "masks": masks,
            "gdn_config": _gdn_planner_config_cache_key(gdn_planner_config),
            "gdn": None
            if decision is None
            else (
                decision.depth_count,
                decision.chained_nodes,
                decision.tree_has_children,
            ),
        }
    )
    return family, tuple(loads)


def _normalized_chunk_size(
    *,
    valid_tokens: int,
    block_size: int,
    requested_chunk_size: int,
    cp_size: int | None = None,
    config: ContextParallelConfig | None = None,
) -> int:
    chunk_size = max(int(block_size), int(requested_chunk_size))
    if chunk_size % int(block_size) != 0:
        chunk_size = ((chunk_size + int(block_size) - 1) // int(block_size)) * int(
            block_size
        )
    chunk_size = max(1, min(chunk_size, max(valid_tokens, 1)))
    if cp_size is None or config is None:
        return chunk_size

    chunk_budget_base = max(int(config.planner_chunk_budget_base), 0)
    chunk_budget_per_cp_rank = max(int(config.planner_chunk_budget_per_cp_rank), 0)
    if chunk_budget_base <= 0 and chunk_budget_per_cp_rank <= 0:
        return chunk_size

    chunk_budget = max(
        int(cp_size),
        chunk_budget_base + chunk_budget_per_cp_rank * max(int(cp_size), 1),
    )
    if chunk_budget <= 0:
        return chunk_size

    requested_chunk_count = max(
        1,
        (max(int(valid_tokens), 1) + int(chunk_size) - 1) // int(chunk_size),
    )
    if requested_chunk_count <= chunk_budget:
        return chunk_size

    chunk_size = max(
        int(chunk_size),
        (max(int(valid_tokens), 1) + int(chunk_budget) - 1) // int(chunk_budget),
    )
    if chunk_size % int(block_size) != 0:
        chunk_size = ((chunk_size + int(block_size) - 1) // int(block_size)) * int(
            block_size
        )
    return max(1, min(chunk_size, max(valid_tokens, 1)))


def _search_config_for_chunk_count(
    *,
    config: ContextParallelConfig,
    chunk_count: int,
) -> ContextParallelConfig:
    if int(chunk_count) >= 128:
        updates = {
            "planner_max_search_steps": min(int(config.planner_max_search_steps), 2),
            "planner_candidate_chunk_limit": min(
                int(config.planner_candidate_chunk_limit), 4
            ),
            "planner_max_remote_waves": min(int(config.planner_max_remote_waves), 2),
        }
    elif int(chunk_count) >= 64:
        updates = {
            "planner_max_search_steps": min(int(config.planner_max_search_steps), 4),
            "planner_candidate_chunk_limit": min(
                int(config.planner_candidate_chunk_limit), 6
            ),
            "planner_max_remote_waves": min(int(config.planner_max_remote_waves), 3),
        }
    else:
        return config
    if all(int(getattr(config, key)) == int(value) for key, value in updates.items()):
        return config
    return replace(config, **updates)


def _best_improving_move(
    *,
    current_owners: tuple[int, ...],
    current_eval: dict[str, Any],
    wave_assignment: tuple[int, ...],
    cp_size: int,
    q_weights: list[float],
    candidate_limit: int,
    evaluate_candidates: Any,
) -> tuple[tuple[int, ...], dict[str, Any]] | None:
    slow_rank = int(
        max(
            range(cp_size),
            key=lambda rank: cast(tuple[float, ...], current_eval["rank_scores"])[rank],
        )
    )
    candidate_chunks = _candidate_chunk_indices(
        owners=current_owners,
        target_rank=slow_rank,
        q_weights=q_weights,
        limit=int(candidate_limit),
    )
    if not candidate_chunks:
        return None

    # Only boundary chunks move, and only to the rank owning the neighbouring
    # chunk on that side, so every rank keeps a contiguous token range: the
    # executor's per-range overheads stay minimal and models that chain state
    # along the sequence (GDN) keep one hop per boundary.
    moves: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    for chunk_index in candidate_chunks:
        neighbours = []
        if chunk_index > 0 and int(current_owners[chunk_index - 1]) != slow_rank:
            neighbours.append(int(current_owners[chunk_index - 1]))
        if (
            chunk_index + 1 < len(current_owners)
            and int(current_owners[chunk_index + 1]) != slow_rank
        ):
            neighbours.append(int(current_owners[chunk_index + 1]))
        for dst_rank in neighbours:
            candidate = list(current_owners)
            candidate[chunk_index] = dst_rank
            candidate_owners = tuple(candidate)
            if candidate_owners in seen:
                continue
            if len(set(candidate_owners)) < min(len(candidate_owners), cp_size):
                continue
            seen.add(candidate_owners)
            moves.append(candidate_owners)
    evaluations = evaluate_candidates(
        owners_list=moves,
        wave_assignment=wave_assignment,
    )
    best_move: tuple[tuple[int, ...], dict[str, Any]] | None = None
    for candidate_owners, candidate_eval in zip(moves, evaluations, strict=True):
        if float(candidate_eval["score"]) + 1e-9 >= float(current_eval["score"]):
            continue
        if best_move is None or float(candidate_eval["score"]) + 1e-9 < float(
            best_move[1]["score"]
        ):
            best_move = (candidate_owners, candidate_eval)
    return best_move


def _build_chunk_ranges(
    *,
    valid_tokens: int,
    chunk_size: int,
) -> tuple[TokenRange, ...]:
    return tuple(
        TokenRange(start=start, end=min(start + chunk_size, valid_tokens))
        for start in range(0, valid_tokens, chunk_size)
    )


def _balanced_subdivide_range(
    *,
    start: int,
    end: int,
    parts: int,
) -> list[TokenRange]:
    """Split ``[start, end)`` into ``parts`` contiguous ranges differing in size by at most 1."""
    length = int(end) - int(start)
    if length <= 0:
        return []
    count = max(1, min(int(parts), length))
    base, extra = divmod(length, count)
    ranges: list[TokenRange] = []
    cursor = int(start)
    for index in range(count):
        size = base + (1 if index < extra else 0)
        ranges.append(TokenRange(start=cursor, end=cursor + size))
        cursor += size
    return ranges


def _merge_strictly_overlapping_intervals(
    intervals: list[tuple[int, int]],
) -> tuple[TokenRange, ...]:
    if not intervals:
        return tuple()
    ordered = sorted(intervals, key=lambda pair: (pair[0], pair[1]))
    merged: list[list[int]] = [[ordered[0][0], ordered[0][1]]]
    for start, end in ordered[1:]:
        if start < merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1][1] = end
        else:
            merged.append([start, end])
    return tuple(TokenRange(start=lo, end=hi) for lo, hi in merged)


def _independent_attention_spans(
    row_spec: PackedRowAttentionSpec,
) -> tuple[TokenRange, ...]:
    """Return disjoint contiguous token spans with zero cross-span attention dependencies.

    Produces identical spans whether ``row_spec.tree_row`` is populated or only
    ``row_spec.slices`` are present.
    """
    valid_tokens = int(row_spec.valid_tokens)
    if valid_tokens <= 0:
        return tuple()
    intervals: list[tuple[int, int]] = []
    if row_spec.tree_row is not None:
        bounds_by_family: dict[int, list[int]] = {}
        for seg in row_spec.tree_row.segments:
            fam = int(seg.family_index)
            lo = int(seg.start)
            hi = int(seg.end)
            if hi <= lo:
                continue
            existing = bounds_by_family.get(fam)
            if existing is None:
                bounds_by_family[fam] = [lo, hi]
            else:
                if lo < existing[0]:
                    existing[0] = lo
                if hi > existing[1]:
                    existing[1] = hi
        intervals = [(lo, hi) for lo, hi in bounds_by_family.values()]
    else:
        for slice_ in row_spec.slices:
            lo = min(int(slice_.q_range.start), int(slice_.k_range.start))
            hi = max(int(slice_.q_range.end), int(slice_.k_range.end))
            if hi > lo:
                intervals.append((lo, hi))
    spans = _merge_strictly_overlapping_intervals(intervals)
    if (
        not spans
        or spans[0].start != 0
        or spans[-1].end != valid_tokens
        or any(spans[idx].end != spans[idx + 1].start for idx in range(len(spans) - 1))
    ):
        return (TokenRange(start=0, end=valid_tokens),)
    return spans


def _build_tree_aligned_chunk_ranges(
    *,
    row_spec: PackedRowAttentionSpec,
    chunk_size: int,
    cp_size: int,
    config: ContextParallelConfig,
) -> tuple[TokenRange, ...]:
    """Build CP planning chunks aligned to independent prefix-tree boundaries.

    Never cuts a chunk across two independent prefix trees and never splits a
    sub-block independent tree (``length < max(block_size, cp_size)``) across CP
    ranks, eliminating unnecessary remote KV stages, cross-rank BF16 LSE merges,
    and cross-rank GDN layout exchanges on packed multi-datum batches.
    """
    valid_tokens = int(row_spec.valid_tokens)
    if valid_tokens <= 0:
        return tuple()

    spans = _independent_attention_spans(row_spec)
    if len(spans) <= 1:
        chunk_ranges = _build_chunk_ranges(
            valid_tokens=valid_tokens,
            chunk_size=chunk_size,
        )
        if len(chunk_ranges) < cp_size and valid_tokens >= cp_size:
            return tuple(
                _balanced_subdivide_range(
                    start=0,
                    end=valid_tokens,
                    parts=cp_size,
                )
            )
        return chunk_ranges

    sub_block_threshold = max(int(config.block_size), cp_size)
    span_chunk_lists: list[list[TokenRange]] = []
    for span in spans:
        span_len = span.size()
        if span_len <= chunk_size:
            span_chunk_lists.append([span])
        else:
            span_chunk_lists.append(
                [
                    TokenRange(start=pos, end=min(pos + chunk_size, span.end))
                    for pos in range(span.start, span.end, chunk_size)
                ]
            )

    total_chunks = sum(len(chunks) for chunks in span_chunk_lists)
    if total_chunks < cp_size:
        splits = [len(chunks) for chunks in span_chunk_lists]
        original_splits = list(splits)
        while sum(splits) < cp_size:
            best_idx = -1
            best_key: tuple[float, int, int] | None = None
            for idx, span in enumerate(spans):
                span_len = span.size()
                if span_len < sub_block_threshold or splits[idx] >= span_len:
                    continue
                key = (float(span_len) / float(splits[idx]), span_len, -idx)
                if best_key is None or key > best_key:
                    best_key = key
                    best_idx = idx
            if best_idx < 0:
                break
            splits[best_idx] += 1
        out_chunks: list[TokenRange] = []
        for idx, span in enumerate(spans):
            if splits[idx] > original_splits[idx]:
                out_chunks.extend(
                    _balanced_subdivide_range(
                        start=span.start,
                        end=span.end,
                        parts=splits[idx],
                    )
                )
            else:
                out_chunks.extend(span_chunk_lists[idx])
        return tuple(out_chunks)

    chunk_budget_base = max(int(config.planner_chunk_budget_base), 0)
    chunk_budget_per_cp_rank = max(int(config.planner_chunk_budget_per_cp_rank), 0)
    chunk_budget = (
        max(
            int(cp_size),
            chunk_budget_base + chunk_budget_per_cp_rank * max(int(cp_size), 1),
        )
        if (chunk_budget_base > 0 or chunk_budget_per_cp_rank > 0)
        else 0
    )
    if chunk_budget > 0 and total_chunks > chunk_budget:
        bin_target = min(
            max(chunk_size, (valid_tokens + chunk_budget - 1) // chunk_budget),
            max(1, (valid_tokens + max(cp_size, 1) - 1) // max(cp_size, 1)),
        )
        coalesced: list[TokenRange] = []
        bin_start: int | None = None
        bin_end = 0
        for span, chunks in zip(spans, span_chunk_lists, strict=True):
            if len(chunks) > 1:
                if bin_start is not None:
                    coalesced.append(TokenRange(start=bin_start, end=bin_end))
                    bin_start = None
                coalesced.extend(chunks)
                continue
            span_len = span.size()
            if bin_start is None:
                bin_start = span.start
                bin_end = span.end
            elif (bin_end - bin_start) + span_len <= bin_target:
                bin_end = span.end
            else:
                coalesced.append(TokenRange(start=bin_start, end=bin_end))
                bin_start = span.start
                bin_end = span.end
        if bin_start is not None:
            coalesced.append(TokenRange(start=bin_start, end=bin_end))
        return tuple(coalesced)

    return tuple(chunk for chunks in span_chunk_lists for chunk in chunks)


def _indexed_intersections(
    base_range: TokenRange,
    candidate_ranges: tuple[TokenRange, ...],
    *,
    candidate_starts: tuple[int, ...] | None = None,
    candidate_ends: tuple[int, ...] | None = None,
) -> list[tuple[int, TokenRange]]:
    if not candidate_ranges:
        return []
    base_start = int(base_range.start)
    base_end = int(base_range.end)
    if candidate_starts is None:
        candidate_starts = tuple(int(candidate.start) for candidate in candidate_ranges)
    if candidate_ends is None:
        candidate_ends = tuple(int(candidate.end) for candidate in candidate_ranges)
    first_index = bisect_right(candidate_ends, base_start)
    last_index = bisect_left(candidate_starts, base_end, lo=first_index)
    intersections: list[tuple[int, TokenRange]] = []
    for index in range(first_index, last_index):
        candidate = candidate_ranges[index]
        start = max(base_start, int(candidate.start))
        end = min(base_end, int(candidate.end))
        if end > start:
            intersections.append((index, TokenRange(start=start, end=end)))
    return intersections


def _causal_piece_pair_count_from_bounds(
    *,
    q_start: int,
    q_end: int,
    k_start: int,
    k_end: int,
) -> int:
    if q_end <= q_start or k_end <= k_start:
        return 0

    k_len = k_end - k_start
    partial_q_start = max(q_start, k_start)
    partial_q_end = min(q_end - 1, k_end - 2)
    partial = 0
    if partial_q_start <= partial_q_end:
        count = partial_q_end - partial_q_start + 1
        partial = count * (partial_q_start + partial_q_end + 2 - 2 * k_start) // 2

    full_q_start = max(q_start, k_end - 1)
    full_q_end = q_end - 1
    full = 0
    if full_q_start <= full_q_end:
        full = (full_q_end - full_q_start + 1) * k_len
    return int(partial + full)


def _segment_chunk_intersections(
    segments: tuple[Any, ...],
    chunk_ranges: tuple[TokenRange, ...],
) -> list[list[tuple[int, TokenRange]]]:
    num_segs = len(segments)
    num_chunks = len(chunk_ranges)
    seg_chunks: list[list[tuple[int, TokenRange]]] = [[] for _ in range(num_segs)]
    if num_segs == 0 or num_chunks == 0:
        return seg_chunks
    c_ptr = 0
    for g, seg in enumerate(segments):
        s_start = int(seg.start)
        s_end = int(seg.end)
        while c_ptr < num_chunks and int(chunk_ranges[c_ptr].end) <= s_start:
            c_ptr += 1
        c = c_ptr
        while c < num_chunks and int(chunk_ranges[c].start) < s_end:
            c_start = int(chunk_ranges[c].start)
            c_end = int(chunk_ranges[c].end)
            lo = s_start if s_start > c_start else c_start
            hi = s_end if s_end < c_end else c_end
            if hi > lo:
                seg_chunks[g].append((c, TokenRange(start=lo, end=hi)))
            if c_end <= s_end:
                c += 1
            else:
                break
    return seg_chunks


def _tree_parent_indices(segments: tuple[Any, ...]) -> list[int]:
    index_by_group: dict[int, int] = {}
    parent_indices = [-1] * len(segments)
    for idx, seg in enumerate(segments):
        index_by_group[seg.group_id] = idx
        if seg.ancestors:
            parent_indices[idx] = index_by_group[seg.parent_id]
    return parent_indices


def _build_chunk_pair_program_from_tree(
    tree_row: Any,
    *,
    chunk_ranges: tuple[TokenRange, ...],
) -> tuple[torch.Tensor, list[float]]:
    chunk_count = len(chunk_ranges)
    if chunk_count == 0:
        return torch.zeros((0, 0), dtype=torch.int64), []
    segments = tree_row.segments
    num_segs = len(segments)
    if num_segs == 0:
        return torch.zeros((chunk_count, chunk_count), dtype=torch.int64), [
            0.0
        ] * chunk_count

    seg_chunks = _segment_chunk_intersections(segments, chunk_ranges)
    parent_indices = _tree_parent_indices(segments)
    own_chunk_len = np.zeros((num_segs, chunk_count), dtype=np.int64)
    for g, parts in enumerate(seg_chunks):
        for c, piece in parts:
            own_chunk_len[g, c] = piece.size()

    strict_desc_len = np.zeros((num_segs, chunk_count), dtype=np.int64)
    for g in range(num_segs - 1, -1, -1):
        p = parent_indices[g]
        if p >= 0:
            strict_desc_len[p] += own_chunk_len[g] + strict_desc_len[g]

    if int(tree_row.valid_tokens) < (1 << 26):
        pair_np = np.rint(
            strict_desc_len.T.astype(np.float64) @ own_chunk_len.astype(np.float64)
        ).astype(np.int64)
    else:
        pair_np = strict_desc_len.T @ own_chunk_len

    for parts in seg_chunks:
        part_count = len(parts)
        if part_count == 0:
            continue
        if part_count == 1:
            c0, piece0 = parts[0]
            length0 = piece0.size()
            pair_np[c0, c0] += length0 * (length0 + 1) // 2
            continue
        cs = [c for c, _ in parts]
        ls = [piece.size() for _, piece in parts]
        if part_count <= 16:
            for i in range(part_count):
                c_q = cs[i]
                q_len_c = ls[i]
                pair_np[c_q, c_q] += q_len_c * (q_len_c + 1) // 2
                for j in range(i):
                    pair_np[c_q, cs[j]] += q_len_c * ls[j]
        else:
            cs_arr = np.asarray(cs, dtype=np.int64)
            ls_arr = np.asarray(ls, dtype=np.int64)
            pair_np[cs_arr, cs_arr] += ls_arr * (ls_arr + 1) // 2
            pair_np[np.ix_(cs_arr, cs_arr)] += np.tril(np.outer(ls_arr, ls_arr), k=-1)

    q_weights = pair_np.sum(axis=1, dtype=np.int64).astype(np.float64).tolist()
    return torch.from_numpy(pair_np), q_weights


def _build_chunk_pair_program(
    row_spec: PackedRowAttentionSpec,
    *,
    chunk_ranges: tuple[TokenRange, ...],
) -> tuple[torch.Tensor, list[float]]:
    if row_spec.tree_row is not None:
        return _build_chunk_pair_program_from_tree(
            row_spec.tree_row,
            chunk_ranges=chunk_ranges,
        )
    chunk_count = len(chunk_ranges)
    if chunk_count == 0:
        return torch.zeros((0, 0), dtype=torch.int64), []
    chunk_starts = tuple(int(range_.start) for range_ in chunk_ranges)
    chunk_ends = tuple(int(range_.end) for range_ in chunk_ranges)
    pair_rows = [[0 for _ in range(chunk_count)] for _ in range(chunk_count)]
    q_weights = [0.0 for _ in range(chunk_count)]

    for slice_ in row_spec.slices:
        q_start = int(slice_.q_range.start)
        q_end = int(slice_.q_range.end)
        k_start = int(slice_.k_range.start)
        k_end = int(slice_.k_range.end)
        if q_end <= q_start or k_end <= k_start:
            continue

        k_parts = _indexed_intersections(
            slice_.k_range,
            chunk_ranges,
            candidate_starts=chunk_starts,
            candidate_ends=chunk_ends,
        )
        if not k_parts:
            continue
        q_parts = _indexed_intersections(
            slice_.q_range,
            chunk_ranges,
            candidate_starts=chunk_starts,
            candidate_ends=chunk_ends,
        )
        if not q_parts:
            continue

        if slice_.mask_kind is AttnMaskKind.FULL:
            total_k_len = sum(k_piece.size() for _, k_piece in k_parts)
            for q_chunk_index, q_piece in q_parts:
                q_piece_len = q_piece.size()
                row = pair_rows[q_chunk_index]
                for k_chunk_index, k_piece in k_parts:
                    row[k_chunk_index] += q_piece_len * k_piece.size()
                q_weights[q_chunk_index] += float(q_piece_len * total_k_len)
            continue

        for q_chunk_index, q_piece in q_parts:
            q_piece_len = q_piece.size()
            row = pair_rows[q_chunk_index]
            q_total = 0
            for k_chunk_index, k_piece in k_parts:
                if k_piece.start >= q_piece.end:
                    break
                if k_piece.end <= q_piece.start:
                    pair_count = q_piece_len * k_piece.size()
                else:
                    pair_count = _causal_piece_pair_count_from_bounds(
                        q_start=int(q_piece.start),
                        q_end=int(q_piece.end),
                        k_start=int(k_piece.start),
                        k_end=int(k_piece.end),
                    )
                if pair_count > 0:
                    row[k_chunk_index] += pair_count
                    q_total += pair_count
            if q_total > 0:
                q_weights[q_chunk_index] += float(q_total)
    return torch.tensor(pair_rows, dtype=torch.int64), q_weights


def _collect_rank_stage_pieces(
    row_spec: PackedRowAttentionSpec,
    *,
    chunk_ranges: tuple[TokenRange, ...],
    owners: tuple[int, ...],
    wave_assignment: tuple[int, ...],
    target_rank: int,
    cp_size: int,
) -> tuple[
    list[StagePiece],
    list[list[StagePiece]],
    list[list[list[TokenRange]]],
    list[list[list[TokenRange]]],
]:
    wave_count = max(wave_assignment, default=0) + 1 if wave_assignment else 0
    local_stage_pieces: list[StagePiece] = []
    remote_stage_pieces: list[list[StagePiece]] = [[] for _ in range(wave_count)]
    recv_request_ranges: list[list[list[TokenRange]]] = [
        [[] for _ in range(cp_size)] for _ in range(wave_count)
    ]
    send_request_ranges: list[list[list[TokenRange]]] = [
        [[] for _ in range(cp_size)] for _ in range(wave_count)
    ]
    chunk_starts = tuple(int(range_.start) for range_ in chunk_ranges)
    chunk_ends = tuple(int(range_.end) for range_ in chunk_ranges)

    for slice_ in row_spec.slices:
        q_parts = _indexed_intersections(
            slice_.q_range,
            chunk_ranges,
            candidate_starts=chunk_starts,
            candidate_ends=chunk_ends,
        )
        if not q_parts:
            continue
        k_parts = _indexed_intersections(
            slice_.k_range,
            chunk_ranges,
            candidate_starts=chunk_starts,
            candidate_ends=chunk_ends,
        )
        if not k_parts:
            continue

        target_q_parts = [
            (q_chunk_index, q_piece)
            for q_chunk_index, q_piece in q_parts
            if int(owners[q_chunk_index]) == int(target_rank)
        ]
        target_k_parts = [
            (k_chunk_index, k_piece)
            for k_chunk_index, k_piece in k_parts
            if int(owners[k_chunk_index]) == int(target_rank)
        ]

        if target_q_parts:
            for q_chunk_index, q_piece in target_q_parts:
                del q_chunk_index
                for k_chunk_index, k_piece in k_parts:
                    piece_mask_kind = _resolve_stage_mask_kind(
                        mask_kind=slice_.mask_kind,
                        q_piece=q_piece,
                        k_piece=k_piece,
                    )
                    if piece_mask_kind is None:
                        continue
                    source_rank = int(owners[k_chunk_index])
                    piece = (
                        q_piece,
                        k_piece,
                        piece_mask_kind,
                        slice_.family_index,
                    )
                    if source_rank == int(target_rank):
                        local_stage_pieces.append(piece)
                        continue
                    wave_index = int(wave_assignment[k_chunk_index])
                    remote_stage_pieces[wave_index].append(piece)
                    recv_request_ranges[wave_index][source_rank].append(k_piece)

        if target_k_parts:
            for q_chunk_index, q_piece in q_parts:
                host_rank = int(owners[q_chunk_index])
                if host_rank == int(target_rank):
                    continue
                for k_chunk_index, k_piece in target_k_parts:
                    piece_mask_kind = _resolve_stage_mask_kind(
                        mask_kind=slice_.mask_kind,
                        q_piece=q_piece,
                        k_piece=k_piece,
                    )
                    if piece_mask_kind is None:
                        continue
                    wave_index = int(wave_assignment[k_chunk_index])
                    send_request_ranges[wave_index][host_rank].append(k_piece)

    return (
        local_stage_pieces,
        remote_stage_pieces,
        recv_request_ranges,
        send_request_ranges,
    )


def _contiguous_chunk_assignment(
    *,
    q_weights: list[float],
    cp_size: int,
) -> tuple[int, ...]:
    chunk_count = len(q_weights)
    if chunk_count == 0:
        return tuple()
    if cp_size <= 1:
        return tuple(0 for _ in range(chunk_count))
    if chunk_count <= cp_size:
        return tuple(range(chunk_count))
    prefix = [0.0]
    for weight in q_weights:
        prefix.append(prefix[-1] + weight)
    total = prefix[-1]
    boundaries = [0]
    for split_index in range(1, cp_size):
        remaining_ranks = cp_size - split_index
        min_boundary = boundaries[-1] + 1
        max_boundary = chunk_count - remaining_ranks
        if min_boundary > max_boundary:
            boundaries.append(boundaries[-1])
            continue
        target = (
            total * split_index / cp_size
            if total > 0.0
            else float(chunk_count) * split_index / cp_size
        )
        best_boundary = min_boundary
        best_error = float("inf")
        for boundary in range(min_boundary, max_boundary + 1):
            current = prefix[boundary] if total > 0.0 else float(boundary)
            error = abs(current - target)
            if error < best_error:
                best_error = error
                best_boundary = boundary
        boundaries.append(best_boundary)
    boundaries.append(chunk_count)

    owners = [0 for _ in range(chunk_count)]
    for rank, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        for chunk_index in range(start, end):
            owners[chunk_index] = rank
    return tuple(owners)


def _candidate_chunk_indices(
    *,
    owners: tuple[int, ...],
    target_rank: int,
    q_weights: list[float],
    limit: int,
) -> tuple[int, ...]:
    rank_chunks = [
        chunk_index
        for chunk_index, owner in enumerate(owners)
        if int(owner) == int(target_rank)
    ]
    if not rank_chunks:
        return tuple()
    if limit <= 0 or len(rank_chunks) <= limit:
        return tuple(rank_chunks)

    boundary_chunks = [
        chunk_index
        for chunk_index in rank_chunks
        if chunk_index == 0
        or chunk_index + 1 == len(owners)
        or int(owners[chunk_index - 1]) != int(target_rank)
        or int(owners[chunk_index + 1]) != int(target_rank)
    ]
    weighted_chunks = sorted(
        rank_chunks,
        key=lambda index: (-q_weights[index], index),
    )[:limit]
    ordered_candidates = [*boundary_chunks, *weighted_chunks]
    deduped: list[int] = []
    seen: set[int] = set()
    for chunk_index in ordered_candidates:
        if chunk_index in seen:
            continue
        deduped.append(chunk_index)
        seen.add(chunk_index)
        if len(deduped) >= limit:
            break
    return tuple(deduped)


def _wave_assignment(
    *,
    chunk_count: int,
    wave_count: int,
) -> tuple[int, ...]:
    if chunk_count <= 0:
        return tuple()
    if wave_count <= 1:
        return tuple(0 for _ in range(chunk_count))
    return tuple(
        (chunk_index * wave_count) // chunk_count for chunk_index in range(chunk_count)
    )


def _chunk_ranges_for_owner(
    *,
    chunk_ranges: tuple[TokenRange, ...],
    owners: tuple[int, ...],
    owner_rank: int,
) -> tuple[TokenRange, ...]:
    return _merge_ranges(
        [
            chunk_ranges[chunk_index]
            for chunk_index, rank in enumerate(owners)
            if int(rank) == int(owner_rank)
        ]
    )


def _ranges_size(ranges: tuple[TokenRange, ...]) -> int:
    return int(sum(range_.size() for range_ in ranges))


@dataclass(frozen=True)
class _PairProgram:
    """The chunk pair program as the plan evaluator consumes it.

    Pair counts and their positivity are float64 matrices: every value is an
    integer far below 2**53, so the BLAS-backed products below are exact, and
    the evaluator only ever compares them with zero or converts them back to
    ``int``.
    """

    pair_counts: np.ndarray
    pair_positive: np.ndarray
    chunk_lengths: np.ndarray


def _pair_program(
    pair_matrix: list[list[int]] | torch.Tensor,
    *,
    chunk_ranges: tuple[TokenRange, ...],
) -> _PairProgram:
    chunk_count = len(chunk_ranges)
    counts = (
        pair_matrix.to(torch.float64).numpy()
        if isinstance(pair_matrix, torch.Tensor)
        else np.asarray(pair_matrix, dtype=np.float64)
    ).reshape(chunk_count, chunk_count)
    return _PairProgram(
        pair_counts=counts,
        pair_positive=(counts > 0).astype(np.float64),
        chunk_lengths=np.asarray(
            [int(range_.size()) for range_ in chunk_ranges], dtype=np.int64
        ),
    )


def _mask_token_and_range_counts(
    masks: np.ndarray,
    chunk_lengths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """For every chunk mask along the last axis: the tokens it covers and the
    number of contiguous chunk runs it consists of."""

    tokens = masks.astype(np.int64) @ chunk_lengths
    if masks.shape[-1] == 0:
        return tokens, np.zeros(masks.shape[:-1], dtype=np.int64)
    runs = masks[..., 0].astype(np.int64) + (masks[..., 1:] & ~masks[..., :-1]).sum(
        axis=-1, dtype=np.int64
    )
    return tokens, runs


def _stage_cost_ms(
    *,
    pair_count: int,
    q_tokens: int,
    k_tokens: int,
    q_range_count: int,
    k_range_count: int,
    config: ContextParallelConfig,
    backward: bool,
    local: bool,
) -> float:
    pair_ms = (
        config.planner_local_backward_pair_ms
        if backward and local
        else (
            config.planner_remote_backward_pair_ms
            if backward
            else (
                config.planner_local_pair_ms if local else config.planner_remote_pair_ms
            )
        )
    )
    remote_underfill_ms = 0.0
    remote_host_ms = 0.0 if local else float(config.planner_remote_stage_host_ms)
    if not local and (pair_count > 0 or q_tokens > 0 or k_tokens > 0):
        token_shortfall = max(
            int(config.planner_remote_stage_token_floor) - min(q_tokens, k_tokens),
            0,
        )
        pair_shortfall = max(
            int(config.planner_remote_stage_pair_floor) - int(pair_count),
            0,
        )
        token_scale = (
            float(token_shortfall) / float(config.planner_remote_stage_token_floor)
            if int(config.planner_remote_stage_token_floor) > 0
            else 0.0
        )
        pair_scale = (
            float(pair_shortfall) / float(config.planner_remote_stage_pair_floor)
            if int(config.planner_remote_stage_pair_floor) > 0
            else 0.0
        )
        remote_underfill_ms = float(config.planner_remote_stage_underfill_ms) * max(
            token_scale,
            pair_scale,
        )
    return (
        float(config.planner_stage_overhead_ms)
        + float(pair_count) * float(pair_ms)
        + float(q_tokens) * float(config.planner_merge_q_token_ms)
        + float(q_range_count + k_range_count)
        * float(config.planner_interval_overhead_ms)
        + remote_underfill_ms
        + remote_host_ms
    )


def _comm_cost_ms(
    *,
    tokens: int,
    range_count: int,
    config: ContextParallelConfig,
    backward: bool,
) -> float:
    per_token = (
        float(config.planner_reduce_token_ms)
        if backward
        else float(config.planner_fetch_token_ms)
    )
    if tokens <= 0 and range_count <= 0:
        return 0.0
    return (
        float(config.planner_comm_stage_overhead_ms)
        + float(tokens) * per_token
        + float(range_count) * float(config.planner_interval_overhead_ms)
    )


def _simulate_forward_time_ms(
    *,
    local_stage_ms: float,
    remote_stage_ms: tuple[float, ...],
    remote_fetch_ms: tuple[float, ...],
) -> float:
    if not remote_stage_ms:
        return local_stage_ms

    fetch_ready = float(remote_fetch_ms[0])
    current_time = float(local_stage_ms)
    for wave_index, stage_ms in enumerate(remote_stage_ms):
        compute_start = max(current_time, fetch_ready)
        if wave_index + 1 < len(remote_stage_ms):
            fetch_ready = compute_start + float(remote_fetch_ms[wave_index + 1])
        current_time = compute_start + float(stage_ms)
    return current_time


def _simulate_backward_time_ms(
    *,
    local_stage_ms: float,
    remote_stage_ms: tuple[float, ...],
    remote_reduce_ms: tuple[float, ...],
) -> float:
    if not remote_stage_ms:
        return local_stage_ms

    current_time = 0.0
    reduce_ready_times: list[float] = []
    for stage_ms, reduce_ms in zip(remote_stage_ms, remote_reduce_ms):
        current_time += float(stage_ms)
        reduce_ready_times.append(current_time + float(reduce_ms))
    current_time += float(local_stage_ms)
    return max(current_time, max(reduce_ready_times, default=0.0))


def _stage_cost_ms_array(
    *,
    pair_count: np.ndarray,
    q_tokens: np.ndarray,
    k_tokens: np.ndarray,
    q_range_count: np.ndarray,
    k_range_count: np.ndarray,
    config: ContextParallelConfig,
    backward: bool,
    local: bool,
) -> np.ndarray:
    """``_stage_cost_ms`` over arrays of integer-valued float64 counts, term by
    term in the same order, so every element equals the scalar formula."""

    pair_ms = (
        config.planner_local_backward_pair_ms
        if backward and local
        else (
            config.planner_remote_backward_pair_ms
            if backward
            else (
                config.planner_local_pair_ms if local else config.planner_remote_pair_ms
            )
        )
    )
    remote_underfill_ms = np.zeros_like(pair_count)
    remote_host_ms = 0.0 if local else float(config.planner_remote_stage_host_ms)
    if not local:
        token_floor = int(config.planner_remote_stage_token_floor)
        pair_floor = int(config.planner_remote_stage_pair_floor)
        token_shortfall = np.maximum(token_floor - np.minimum(q_tokens, k_tokens), 0.0)
        pair_shortfall = np.maximum(pair_floor - pair_count, 0.0)
        token_scale = (
            token_shortfall / float(token_floor)
            if token_floor > 0
            else np.zeros_like(pair_count)
        )
        pair_scale = (
            pair_shortfall / float(pair_floor)
            if pair_floor > 0
            else np.zeros_like(pair_count)
        )
        remote_underfill_ms = np.where(
            (pair_count > 0) | (q_tokens > 0) | (k_tokens > 0),
            float(config.planner_remote_stage_underfill_ms)
            * np.maximum(token_scale, pair_scale),
            0.0,
        )
    return (
        float(config.planner_stage_overhead_ms)
        + pair_count * float(pair_ms)
        + q_tokens * float(config.planner_merge_q_token_ms)
        + (q_range_count + k_range_count) * float(config.planner_interval_overhead_ms)
        + remote_underfill_ms
        + remote_host_ms
    )


def _comm_cost_ms_array(
    *,
    tokens: np.ndarray,
    range_count: np.ndarray,
    config: ContextParallelConfig,
    backward: bool,
) -> np.ndarray:
    per_token = (
        float(config.planner_reduce_token_ms)
        if backward
        else float(config.planner_fetch_token_ms)
    )
    return np.where(
        (tokens <= 0) & (range_count <= 0),
        0.0,
        float(config.planner_comm_stage_overhead_ms)
        + tokens * per_token
        + range_count * float(config.planner_interval_overhead_ms),
    )


def _simulate_forward_time_ms_array(
    *,
    local_stage_ms: np.ndarray,
    remote_stage_ms: np.ndarray,
    remote_fetch_ms: np.ndarray,
    active: np.ndarray,
) -> np.ndarray:
    """``_simulate_forward_time_ms`` over (..., wave) arrays whose inactive
    waves are skipped exactly as the scalar version skips absent stages."""

    wave_count = active.shape[-1]
    # The fetch of the next active wave after each wave (a reverse scan).
    next_fetch = np.zeros_like(remote_fetch_ms)
    has_next = np.zeros(active.shape, dtype=bool)
    carry_fetch = np.zeros_like(local_stage_ms)
    carry_has = np.zeros(local_stage_ms.shape, dtype=bool)
    for wave in reversed(range(wave_count)):
        next_fetch[..., wave] = carry_fetch
        has_next[..., wave] = carry_has
        carry_fetch = np.where(
            active[..., wave], remote_fetch_ms[..., wave], carry_fetch
        )
        carry_has = carry_has | active[..., wave]
    current = local_stage_ms.copy()
    fetch_ready = np.zeros_like(local_stage_ms)
    started = np.zeros(local_stage_ms.shape, dtype=bool)
    for wave in range(wave_count):
        is_active = active[..., wave]
        ready = np.where(started, fetch_ready, remote_fetch_ms[..., wave])
        compute_start = np.maximum(current, ready)
        current = np.where(
            is_active, compute_start + remote_stage_ms[..., wave], current
        )
        fetch_ready = np.where(
            is_active & has_next[..., wave],
            compute_start + next_fetch[..., wave],
            fetch_ready,
        )
        started = started | is_active
    return current


def _simulate_backward_time_ms_array(
    *,
    local_stage_ms: np.ndarray,
    remote_stage_ms: np.ndarray,
    remote_reduce_ms: np.ndarray,
    active: np.ndarray,
) -> np.ndarray:
    current = np.zeros_like(local_stage_ms)
    reduce_ready = np.zeros_like(local_stage_ms)
    for wave in range(active.shape[-1]):
        is_active = active[..., wave]
        current = np.where(is_active, current + remote_stage_ms[..., wave], current)
        reduce_ready = np.where(
            is_active,
            np.maximum(reduce_ready, current + remote_reduce_ms[..., wave]),
            reduce_ready,
        )
    total = current + local_stage_ms
    return np.where(
        active.any(axis=-1), np.maximum(total, reduce_ready), local_stage_ms
    )


def _evaluate_plans(
    *,
    program: _PairProgram,
    owners_batch: np.ndarray,
    wave_assignment: tuple[int, ...],
    cp_size: int,
    config: ContextParallelConfig,
) -> list[dict[str, Any]]:
    """Predicted per-rank forward and backward time of a batch of chunk
    assignments (``owners_batch``: candidate x chunk) under one wave assignment.

    The mask algebra (which chunks each rank owns, attends, fetches and sends
    per wave), the cost formulas and the stage simulations are all vectorized
    over candidates, ranks, sources and waves; each candidate prices exactly as
    it would on its own.
    """

    batch = int(owners_batch.shape[0])
    chunk_count = int(program.chunk_lengths.shape[0])
    wave_count = max(wave_assignment, default=0) + 1 if wave_assignment else 0
    lengths = program.chunk_lengths
    waves_array = np.asarray(wave_assignment, dtype=np.int64).reshape(chunk_count)
    # (candidate, rank, chunk): ownership; (wave, chunk): wave membership.
    owned = owners_batch[:, None, :] == np.arange(cp_size)[None, :, None]
    in_wave = waves_array[None, :] == np.arange(wave_count)[:, None]
    owned_f = owned.astype(np.float64)
    # (candidate, rank, k chunk): pairs between the rank's q chunks and each k chunk.
    owned_pair_counts = owned_f @ program.pair_counts
    positive_cols = owned_pair_counts > 0
    local_pairs = (owned_pair_counts * owned_f).sum(axis=2)
    local_q = owned & ((owned_f @ program.pair_positive.T) > 0)
    local_k = owned & positive_cols
    local_q_tokens, local_q_ranges = _mask_token_and_range_counts(local_q, lengths)
    local_k_tokens, local_k_ranges = _mask_token_and_range_counts(local_k, lengths)

    not_self = ~np.eye(cp_size, dtype=bool)
    # (candidate, rank, source, wave, chunk): the source's chunks in this wave
    # that the rank's queries attend, i.e. what the rank fetches from it.
    touched_source = (
        owned[:, None, :, None, :]
        & in_wave[None, None, None, :, :]
        & positive_cols[:, :, None, None, :]
        & not_self[None, :, :, None, None]
    )
    request_tokens, request_ranges = _mask_token_and_range_counts(
        touched_source, lengths
    )
    recv_tokens = request_tokens.sum(axis=2)
    recv_ranges = request_ranges.sum(axis=2)
    touched = touched_source.any(axis=2)  # (candidate, rank, wave, chunk)
    touched_f = touched.astype(np.float64)
    request_pairs = np.einsum("crj,crwj->crw", owned_pair_counts, touched_f)
    touched_q = owned[:, :, None, :] & ((touched_f @ program.pair_positive.T) > 0)
    q_tokens, q_ranges = _mask_token_and_range_counts(touched_q, lengths)
    # (candidate, rank, wave, peer, chunk): the rank's owned chunks in this
    # wave that the peer's queries attend, i.e. what the rank sends to it.
    send_mask = (
        (owned[:, :, None, :] & in_wave[None, None, :, :])[:, :, :, None, :]
        & positive_cols[:, None, None, :, :]
        & not_self[None, :, None, :, None]
    )
    send_tokens_by_peer, send_ranges_by_peer = _mask_token_and_range_counts(
        send_mask, lengths
    )
    aggregate_tokens, aggregate_ranges = _mask_token_and_range_counts(
        send_mask.any(axis=3), lengths
    )
    send_tokens = send_tokens_by_peer.sum(axis=3) + aggregate_tokens
    send_ranges = send_ranges_by_peer.sum(axis=3) + aggregate_ranges
    active = (request_pairs > 0) | (recv_tokens > 0) | (recv_ranges > 0)

    local_costs: dict[str, Any] = dict(
        pair_count=local_pairs,
        q_tokens=local_q_tokens.astype(np.float64),
        k_tokens=local_k_tokens.astype(np.float64),
        q_range_count=local_q_ranges.astype(np.float64),
        k_range_count=local_k_ranges.astype(np.float64),
        config=config,
        local=True,
    )
    local_forward = np.where(
        local_pairs > 0, _stage_cost_ms_array(backward=False, **local_costs), 0.0
    )
    local_backward = np.where(
        local_pairs > 0, _stage_cost_ms_array(backward=True, **local_costs), 0.0
    )
    stage_costs: dict[str, Any] = dict(
        pair_count=request_pairs,
        q_tokens=q_tokens.astype(np.float64),
        k_tokens=recv_tokens.astype(np.float64),
        q_range_count=q_ranges.astype(np.float64),
        k_range_count=recv_ranges.astype(np.float64),
        config=config,
        local=False,
    )
    comm_costs: dict[str, Any] = dict(
        tokens=np.maximum(send_tokens, recv_tokens).astype(np.float64),
        range_count=np.maximum(send_ranges, recv_ranges).astype(np.float64),
        config=config,
    )
    forward_ms = _simulate_forward_time_ms_array(
        local_stage_ms=local_forward,
        remote_stage_ms=_stage_cost_ms_array(backward=False, **stage_costs),
        remote_fetch_ms=_comm_cost_ms_array(backward=False, **comm_costs),
        active=active,
    )
    backward_ms = _simulate_backward_time_ms_array(
        local_stage_ms=local_backward,
        remote_stage_ms=_stage_cost_ms_array(backward=True, **stage_costs),
        remote_reduce_ms=_comm_cost_ms_array(backward=True, **comm_costs),
        active=active,
    )
    # The rest of the layer's work scales with the tokens a rank owns
    # (backward about twice the forward).
    owned_tokens = owned_f @ lengths.astype(np.float64)
    owned_ms = owned_tokens * float(config.planner_owned_token_ms)
    forward_ms = forward_ms + owned_ms / 3.0
    backward_ms = backward_ms + owned_ms * (2.0 / 3.0)
    rank_scores = forward_ms + backward_ms
    return [
        {
            "score": float(rank_scores[index].max()) if cp_size else 0.0,
            "rank_scores": tuple(float(value) for value in rank_scores[index]),
            "rank_forward_ms": tuple(float(value) for value in forward_ms[index]),
            "rank_backward_ms": tuple(float(value) for value in backward_ms[index]),
        }
        for index in range(batch)
    ]


def _evaluate_plan(
    *,
    program: _PairProgram,
    owners: tuple[int, ...],
    wave_assignment: tuple[int, ...],
    cp_size: int,
    config: ContextParallelConfig,
) -> dict[str, Any]:
    """Predicted per-rank forward and backward time of one chunk assignment."""

    owners_batch = np.asarray(owners, dtype=np.int64).reshape(
        1, int(program.chunk_lengths.shape[0])
    )
    return _evaluate_plans(
        program=program,
        owners_batch=owners_batch,
        wave_assignment=wave_assignment,
        cp_size=cp_size,
        config=config,
    )[0]


def _search_generic_chunk_assignment(
    *,
    chunk_ranges: tuple[TokenRange, ...],
    pair_matrix: list[list[int]] | torch.Tensor,
    q_weights: list[float],
    cp_size: int,
    config: ContextParallelConfig,
) -> tuple[tuple[int, ...], tuple[int, ...], dict[str, Any]]:
    config = _search_config_for_chunk_count(
        config=config,
        chunk_count=len(chunk_ranges),
    )
    wave_count_candidates = range(
        1,
        min(int(config.planner_max_remote_waves), len(chunk_ranges)) + 1,
    )
    best: tuple[tuple[int, ...], tuple[int, ...], dict[str, Any]] | None = None
    eval_cache: dict[tuple[tuple[int, ...], tuple[int, ...]], dict[str, Any]] = {}
    program = _pair_program(pair_matrix, chunk_ranges=chunk_ranges)

    def _evaluate_candidates(
        *,
        owners_list: list[tuple[int, ...]],
        wave_assignment: tuple[int, ...],
    ) -> list[dict[str, Any]]:
        misses = [
            owners
            for owners in dict.fromkeys(owners_list)
            if (owners, wave_assignment) not in eval_cache
        ]
        if misses:
            evaluations = _evaluate_plans(
                program=program,
                owners_batch=np.asarray(misses, dtype=np.int64).reshape(
                    len(misses), len(chunk_ranges)
                ),
                wave_assignment=wave_assignment,
                cp_size=cp_size,
                config=config,
            )
            for owners, evaluation in zip(misses, evaluations, strict=True):
                eval_cache[(owners, wave_assignment)] = evaluation
        return [eval_cache[(owners, wave_assignment)] for owners in owners_list]

    def _evaluate_candidate(
        *,
        owners: tuple[int, ...],
        wave_assignment: tuple[int, ...],
    ) -> dict[str, Any]:
        return _evaluate_candidates(
            owners_list=[owners],
            wave_assignment=wave_assignment,
        )[0]

    # The contiguous start balances the whole layer per chunk: attention pairs
    # at the local pair cost (forward + backward) plus the per-token compute
    # the chunk's tokens bring with them.
    pair_ms = float(config.planner_local_pair_ms) + float(
        config.planner_local_backward_pair_ms
    )
    chunk_weights = [
        float(weight) * pair_ms + float(length) * float(config.planner_owned_token_ms)
        for weight, length in zip(
            q_weights, program.chunk_lengths.tolist(), strict=True
        )
    ]
    contiguous_owners = _contiguous_chunk_assignment(
        q_weights=chunk_weights,
        cp_size=cp_size,
    )
    if not contiguous_owners:
        wave_assignment = _wave_assignment(chunk_count=len(chunk_ranges), wave_count=1)
        return (
            contiguous_owners,
            wave_assignment,
            _evaluate_candidate(
                owners=contiguous_owners,
                wave_assignment=wave_assignment,
            ),
        )

    for wave_count in wave_count_candidates:
        wave_assignment = _wave_assignment(
            chunk_count=len(chunk_ranges),
            wave_count=wave_count,
        )
        current_owners = contiguous_owners
        current_eval = _evaluate_candidate(
            owners=current_owners,
            wave_assignment=wave_assignment,
        )

        search_steps_remaining = (
            0 if cp_size >= 8 else int(config.planner_max_search_steps)
        )
        if cp_size == 4 and search_steps_remaining > 0:
            probe_move = _best_improving_move(
                current_owners=current_owners,
                current_eval=current_eval,
                wave_assignment=wave_assignment,
                cp_size=cp_size,
                q_weights=chunk_weights,
                candidate_limit=min(
                    int(config.planner_candidate_chunk_limit),
                    _CP4_SEARCH_PROBE_CANDIDATE_LIMIT,
                ),
                evaluate_candidates=_evaluate_candidates,
            )
            if (
                probe_move is not None
                and float(current_eval["score"]) - float(probe_move[1]["score"])
                >= _CP4_SEARCH_PROBE_IMPROVEMENT_MS
            ):
                current_owners, current_eval = probe_move
                search_steps_remaining -= 1
            else:
                search_steps_remaining = 0

        for _ in range(search_steps_remaining):
            best_move = _best_improving_move(
                current_owners=current_owners,
                current_eval=current_eval,
                wave_assignment=wave_assignment,
                cp_size=cp_size,
                q_weights=chunk_weights,
                candidate_limit=int(config.planner_candidate_chunk_limit),
                evaluate_candidates=_evaluate_candidates,
            )
            if best_move is None:
                break
            current_owners, current_eval = best_move

        if best is None or float(current_eval["score"]) + 1e-9 < float(
            best[2]["score"]
        ):
            best = (current_owners, wave_assignment, current_eval)
    if best is None:
        raise RuntimeError("Failed to evaluate any CP planner wave assignment.")

    allow_folded = cp_size >= 2 and (
        config.workload_profile is None
        or int(config.workload_profile.max_ownership_ranges_per_rank) >= 2
    )
    if allow_folded:
        chunk_lengths = [int(length) for length in program.chunk_lengths.tolist()]
        folded_init = _folded_causal_ramp_assignment(
            contiguous_owners=best[0],
            chunk_lengths=chunk_lengths,
            pair_positive=program.pair_positive,
            q_weights=q_weights,
            cp_size=cp_size,
            min_slab_tokens=max(int(config.planner_remote_stage_token_floor), 0),
        )
        if folded_init:
            candidate_waves = [
                _wave_assignment(chunk_count=len(chunk_ranges), wave_count=1)
            ]
            if best[1] != candidate_waves[0]:
                candidate_waves.append(best[1])
            best_folded: (
                tuple[tuple[int, ...], tuple[int, ...], dict[str, Any]] | None
            ) = None
            for wave_assignment in candidate_waves:
                folded_owners = folded_init
                folded_eval = _evaluate_candidate(
                    owners=folded_owners,
                    wave_assignment=wave_assignment,
                )
                rank_scores = cast(tuple[float, ...], folded_eval["rank_scores"])
                max_rank_score = max(rank_scores, default=0.0)
                min_rank_score = min(rank_scores, default=0.0)
                if (
                    max_rank_score > 0.0
                    and (max_rank_score - min_rank_score) / max_rank_score
                    > _FOLDED_REFINEMENT_SPREAD_THRESHOLD
                ):
                    initial_max_tokens = _max_rank_tokens(
                        folded_owners,
                        chunk_lengths=chunk_lengths,
                        cp_size=cp_size,
                    )
                    for _ in range(_FOLDED_REFINEMENT_MAX_STEPS):
                        move = _best_improving_move(
                            current_owners=folded_owners,
                            current_eval=folded_eval,
                            wave_assignment=wave_assignment,
                            cp_size=cp_size,
                            q_weights=chunk_weights,
                            candidate_limit=min(
                                int(config.planner_candidate_chunk_limit),
                                _FOLDED_REFINEMENT_CANDIDATE_LIMIT,
                            ),
                            evaluate_candidates=_evaluate_candidates,
                        )
                        if move is None:
                            break
                        move_max_tokens = _max_rank_tokens(
                            move[0],
                            chunk_lengths=chunk_lengths,
                            cp_size=cp_size,
                        )
                        if move_max_tokens > initial_max_tokens:
                            break
                        if (
                            max(
                                _ownership_range_counts(move[0], cp_size=cp_size),
                                default=0,
                            )
                            > 2
                        ):
                            break
                        folded_owners, folded_eval = move
                if best_folded is None or float(folded_eval["score"]) + 1e-9 < float(
                    best_folded[2]["score"]
                ):
                    best_folded = (folded_owners, wave_assignment, folded_eval)
            if best_folded is not None and _should_prefer_folded_plan(
                contiguous_owners=best[0],
                contiguous_eval=best[2],
                folded_owners=best_folded[0],
                folded_eval=best_folded[2],
                chunk_lengths=chunk_lengths,
                cp_size=cp_size,
            ):
                best = best_folded
    return best


def _max_rank_tokens(
    owners: tuple[int, ...],
    *,
    chunk_lengths: list[int],
    cp_size: int,
) -> int:
    if cp_size <= 0:
        return 0
    totals = [0 for _ in range(cp_size)]
    for length, owner in zip(chunk_lengths, owners, strict=True):
        totals[int(owner)] += int(length)
    return max(totals, default=0)


def _should_prefer_folded_plan(
    *,
    contiguous_owners: tuple[int, ...],
    contiguous_eval: dict[str, Any],
    folded_owners: tuple[int, ...],
    folded_eval: dict[str, Any],
    chunk_lengths: list[int],
    cp_size: int,
) -> bool:
    contiguous_max = _max_rank_tokens(
        contiguous_owners,
        chunk_lengths=chunk_lengths,
        cp_size=cp_size,
    )
    folded_max = _max_rank_tokens(
        folded_owners,
        chunk_lengths=chunk_lengths,
        cp_size=cp_size,
    )
    contiguous_score = float(contiguous_eval["score"])
    folded_score = float(folded_eval["score"])
    if contiguous_max <= 0 or contiguous_score <= 0.0:
        return False
    token_reduction = (contiguous_max - folded_max) / float(contiguous_max)
    if (
        token_reduction >= _FOLDED_FASTER_TOKEN_REDUCTION_MIN
        and folded_score + 1e-9 < contiguous_score
    ):
        return True
    return (
        token_reduction >= _FOLDED_PARITY_TOKEN_REDUCTION_MIN
        and folded_score <= contiguous_score * _FOLDED_PARITY_SCORE_TOLERANCE
    )


def _folded_causal_ramp_assignment(
    *,
    contiguous_owners: tuple[int, ...],
    chunk_lengths: list[int],
    pair_positive: np.ndarray,
    q_weights: list[float],
    cp_size: int,
    min_slab_tokens: int,
) -> tuple[int, ...]:
    """Fold multi-rank causal ramps in a contiguous assignment via 2-slab zigzag.

    Inside a single causal chain (or a shared-prefix root followed by its first
    leaf), each chunk attends the previous chunk and the mean attended key count
    per query token increases monotonically. A contiguous split balances causal
    compute only by assigning several times more tokens to the earliest rank.
    Folding each multi-rank causal ramp across its owning ranks balances both
    token count (saved activations / recompute HBM) and causal attention work
    while keeping every rank at most two contiguous ranges and avoiding
    cross-sequence / cross-branch pairing.
    """
    chunk_count = len(chunk_lengths)
    if cp_size < 2 or chunk_count < 4 or len(contiguous_owners) != chunk_count:
        return tuple()

    densities = [
        (float(q_weights[index]) / float(chunk_lengths[index]))
        if chunk_lengths[index] > 0
        else 0.0
        for index in range(chunk_count)
    ]
    ramps: list[tuple[int, int]] = []
    ramp_start = 0
    for index in range(1, chunk_count):
        continues = (
            bool(pair_positive[index, index - 1] > 0.0)
            and bool(pair_positive[index, ramp_start] > 0.0)
            and densities[index] >= densities[index - 1] - 1e-9
        )
        if not continues:
            ramps.append((ramp_start, index))
            ramp_start = index
    ramps.append((ramp_start, chunk_count))

    # Extract each rank's contiguous chunk span from the contiguous assignment.
    rank_spans: list[tuple[int, int] | None] = [None for _ in range(cp_size)]
    cursor = 0
    while cursor < chunk_count:
        rank = int(contiguous_owners[cursor])
        start = cursor
        while cursor < chunk_count and int(contiguous_owners[cursor]) == rank:
            cursor += 1
        if rank_spans[rank] is not None:
            return tuple()
        rank_spans[rank] = (start, cursor)

    ordered_ranks = sorted(
        (
            (span[0], span[1], rank)
            for rank, span in enumerate(rank_spans)
            if span is not None
        ),
        key=lambda item: item[0],
    )
    new_owners = list(contiguous_owners)
    used_ranks: set[int] = set()
    changed = False

    for ramp_start, ramp_end in ramps:
        if ramp_end - ramp_start < 4:
            continue
        matching: list[tuple[int, int, int, int]] = []
        for pos_index, (span_start, span_end, rank) in enumerate(ordered_ranks):
            if rank in used_ranks:
                continue
            ov_start = max(ramp_start, span_start)
            ov_end = min(ramp_end, span_end)
            # Require the rank to live almost entirely inside this ramp (at most
            # one boundary chunk straddling into a neighbouring sequence/branch)
            # so folding never overloads a rank that also owns external work.
            if ov_end - ov_start >= 2 and (ov_end - ov_start) >= (
                span_end - span_start - 1
            ):
                matching.append((pos_index, rank, ov_start, ov_end))
        if len(matching) < 2:
            continue

        runs: list[list[tuple[int, int, int, int]]] = []
        current_run = [matching[0]]
        for item in matching[1:]:
            prev = current_run[-1]
            if item[0] == prev[0] + 1 and item[2] == prev[3]:
                current_run.append(item)
            else:
                runs.append(current_run)
                current_run = [item]
        runs.append(current_run)

        for run in runs:
            span_ranks = len(run)
            if span_ranks < 2:
                continue
            fold_start = run[0][2]
            fold_end = run[-1][3]
            if fold_end - fold_start < 2 * span_ranks:
                continue
            span_tokens = sum(chunk_lengths[fold_start:fold_end])
            if min_slab_tokens > 0 and span_tokens < 2 * span_ranks * min_slab_tokens:
                continue
            sub_owners = _folded_chunk_assignment(
                weights=[
                    float(length) for length in chunk_lengths[fold_start:fold_end]
                ],
                cp_size=span_ranks,
            )
            if not sub_owners:
                continue
            run_ranks = tuple(item[1] for item in run)
            for offset, local_rank in enumerate(sub_owners):
                new_owners[fold_start + offset] = run_ranks[int(local_rank)]
            used_ranks.update(run_ranks)
            changed = True

    if not changed:
        return tuple()
    candidate = tuple(new_owners)
    if len(set(candidate)) != cp_size:
        return tuple()
    if max(_ownership_range_counts(candidate, cp_size=cp_size), default=0) > 2:
        return tuple()
    return candidate


def _folded_chunk_assignment(
    *,
    weights: list[float],
    cp_size: int,
) -> tuple[int, ...]:
    if len(weights) < 2 * cp_size:
        return tuple()
    slab_owners = _contiguous_chunk_assignment(
        q_weights=weights,
        cp_size=2 * cp_size,
    )
    return tuple(min(owner, 2 * cp_size - 1 - owner) for owner in slab_owners)


def _ownership_range_counts(
    owners: tuple[int, ...],
    *,
    cp_size: int,
) -> tuple[int, ...]:
    counts = [0 for _ in range(cp_size)]
    previous = -1
    for owner in owners:
        if owner != previous:
            counts[int(owner)] += 1
        previous = int(owner)
    return tuple(counts)


def _rounded(value: int, multiple: int) -> int:
    return ((int(value) + int(multiple) - 1) // int(multiple)) * int(multiple)


def _stage_indexer_tile_pairs(
    pieces: list[ProfiledChunkPiece],
    *,
    profile: ContextParallelWorkloadProfile,
) -> int:
    queries: dict[tuple[int, int], int] = {}
    for (
        _q_index,
        _k_index,
        q_start,
        q_end,
        k_start,
        k_end,
        _mask_kind,
        _family,
    ) in pieces:
        query = (q_start, q_end)
        queries[query] = queries.get(query, 0) + k_end - k_start

    tile_pairs = 0
    for (q_start, q_end), k_tokens in queries.items():
        if k_tokens <= 0:
            continue
        k_chunk = min(k_tokens, int(profile.indexer_max_k_tokens))
        q_chunk = max(1, int(profile.indexer_score_workspace_elements) // k_chunk)
        rounded_q = sum(
            _rounded(
                min(q_chunk, q_end - start),
                int(profile.query_tile_size),
            )
            for start in range(q_start, q_end, q_chunk)
        )
        rounded_k = sum(
            _rounded(
                min(k_chunk, k_tokens - start),
                int(profile.key_tile_size),
            )
            for start in range(0, k_tokens, k_chunk)
        )
        tile_pairs += rounded_q * rounded_k
    return tile_pairs


def _intervals_size(intervals: list[tuple[int, int]]) -> int:
    if not intervals:
        return 0
    ordered = sorted(set(intervals))
    total = 0
    current_start, current_end = ordered[0]
    for start, end in ordered[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
        else:
            total += current_end - current_start
            current_start, current_end = start, end
    return total + current_end - current_start


def _profiled_chunk_pieces(
    row_spec: PackedRowAttentionSpec,
    *,
    chunk_ranges: tuple[TokenRange, ...],
) -> tuple[ProfiledChunkPiece, ...]:
    pieces = []
    chunk_starts = tuple(int(range_.start) for range_ in chunk_ranges)
    chunk_ends = tuple(int(range_.end) for range_ in chunk_ranges)
    for slice_ in row_spec.slices:
        q_parts = _indexed_intersections(
            slice_.q_range,
            chunk_ranges,
            candidate_starts=chunk_starts,
            candidate_ends=chunk_ends,
        )
        k_parts = _indexed_intersections(
            slice_.k_range,
            chunk_ranges,
            candidate_starts=chunk_starts,
            candidate_ends=chunk_ends,
        )
        for q_index, q_piece in q_parts:
            for k_index, k_piece in k_parts:
                mask_kind = _resolve_stage_mask_kind(
                    mask_kind=slice_.mask_kind,
                    q_piece=q_piece,
                    k_piece=k_piece,
                )
                if mask_kind is not None:
                    pieces.append(
                        (
                            q_index,
                            k_index,
                            int(q_piece.start),
                            int(q_piece.end),
                            int(k_piece.start),
                            int(k_piece.end),
                            mask_kind.value,
                            slice_.family_index,
                        )
                    )
    return tuple(dict.fromkeys(pieces))


def _profiled_rank_statistics(
    *,
    chunk_pieces: tuple[ProfiledChunkPiece, ...],
    chunk_ranges: tuple[TokenRange, ...],
    owners: tuple[int, ...],
    wave_assignment: tuple[int, ...],
    cp_size: int,
    profile: ContextParallelWorkloadProfile,
) -> list[dict[str, int]]:
    wave_count = max(wave_assignment, default=0) + 1 if wave_assignment else 0
    stages: list[list[list[ProfiledChunkPiece]]] = [
        [[] for _ in range(wave_count + 1)] for _ in range(cp_size)
    ]
    recv_ranges: list[list[list[list[tuple[int, int]]]]] = [
        [[[] for _ in range(cp_size)] for _ in range(wave_count)]
        for _ in range(cp_size)
    ]
    send_ranges: list[list[list[list[tuple[int, int]]]]] = [
        [[[] for _ in range(cp_size)] for _ in range(wave_count)]
        for _ in range(cp_size)
    ]
    for piece in chunk_pieces:
        q_index, k_index, _q_start, _q_end, k_start, k_end, _mask, _family = piece
        destination = int(owners[q_index])
        source = int(owners[k_index])
        if source == destination:
            stages[destination][0].append(piece)
            continue
        wave = int(wave_assignment[k_index])
        stages[destination][wave + 1].append(piece)
        interval = (k_start, k_end)
        recv_ranges[destination][wave][source].append(interval)
        send_ranges[source][wave][destination].append(interval)

    query_tokens = [0 for _ in range(cp_size)]
    for range_, owner in zip(chunk_ranges, owners, strict=True):
        query_tokens[int(owner)] += int(range_.size())
    statistics = []
    for rank in range(cp_size):
        combined_k_tokens = _intervals_size(
            [(piece[4], piece[5]) for piece in stages[rank][0]]
        )
        recv_tokens = 0
        send_tokens = 0
        remote_peers: set[int] = set()
        for wave_recv, wave_send in zip(
            recv_ranges[rank],
            send_ranges[rank],
            strict=True,
        ):
            for peer, (peer_recv, peer_send) in enumerate(
                zip(wave_recv, wave_send, strict=True)
            ):
                recv_size = _intervals_size(peer_recv)
                send_size = _intervals_size(peer_send)
                recv_tokens += recv_size
                send_tokens += send_size
                combined_k_tokens += recv_size
                if peer != rank and (recv_size or send_size):
                    remote_peers.add(peer)
        statistics.append(
            {
                "query_tokens": query_tokens[rank],
                "tile_pairs": sum(
                    _stage_indexer_tile_pairs(pieces, profile=profile)
                    for pieces in stages[rank]
                ),
                "combined_k_tokens": combined_k_tokens,
                "fetch_send_tokens": send_tokens,
                "fetch_recv_tokens": recv_tokens,
                "remote_peers": len(remote_peers),
            }
        )
    return statistics


def _evaluate_profiled_assignment(
    *,
    chunk_pieces: tuple[ProfiledChunkPiece, ...],
    chunk_ranges: tuple[TokenRange, ...],
    owners: tuple[int, ...],
    wave_assignment: tuple[int, ...],
    cp_size: int,
    profile: ContextParallelWorkloadProfile,
) -> dict[str, Any]:
    rank_stats = _profiled_rank_statistics(
        chunk_pieces=chunk_pieces,
        chunk_ranges=chunk_ranges,
        owners=owners,
        wave_assignment=wave_assignment,
        cp_size=cp_size,
        profile=profile,
    )
    query_flops = 0
    indexer_flops = 0
    hbm_k_bytes = 0
    peak_memory_bytes = 0
    fetch_send_bytes = 0
    fetch_recv_bytes = 0
    dkv_send_bytes = 0
    dkv_recv_bytes = 0
    for rank in rank_stats:
        for stage in profile.stages:
            query_flops = max(
                query_flops,
                rank["query_tokens"] * int(stage.query_flops_per_token),
            )
            indexer_flops = max(
                indexer_flops,
                rank["tile_pairs"] * int(stage.tile_pair_flops),
            )
            hbm_k_bytes = max(
                hbm_k_bytes,
                rank["combined_k_tokens"] * int(stage.k_hbm_bytes_per_token),
            )
            peak_memory_bytes = max(
                peak_memory_bytes,
                rank["query_tokens"] * int(stage.query_memory_bytes_per_token)
                + rank["combined_k_tokens"] * int(stage.k_memory_bytes_per_token),
            )
            fetch_send_bytes = max(
                fetch_send_bytes,
                rank["fetch_send_tokens"] * int(stage.k_fetch_bytes_per_token),
            )
            fetch_recv_bytes = max(
                fetch_recv_bytes,
                rank["fetch_recv_tokens"] * int(stage.k_fetch_bytes_per_token),
            )
            dkv_send_bytes = max(
                dkv_send_bytes,
                rank["fetch_recv_tokens"] * int(stage.dkv_reduce_bytes_per_token),
            )
            dkv_recv_bytes = max(
                dkv_recv_bytes,
                rank["fetch_send_tokens"] * int(stage.dkv_reduce_bytes_per_token),
            )

    range_counts = _ownership_range_counts(owners, cp_size=cp_size)
    max_network_bytes = max(
        fetch_send_bytes,
        fetch_recv_bytes,
        dkv_send_bytes,
        dkv_recv_bytes,
    )
    return {
        "score": query_flops,
        "query_flops": query_flops,
        "indexer_flops": indexer_flops,
        "hbm_k_bytes": hbm_k_bytes,
        "peak_memory_bytes": peak_memory_bytes,
        "max_network_bytes": max_network_bytes,
        "fetch_send_bytes": fetch_send_bytes,
        "fetch_recv_bytes": fetch_recv_bytes,
        "dkv_send_bytes": dkv_send_bytes,
        "dkv_recv_bytes": dkv_recv_bytes,
        "max_remote_peers": max(
            (rank["remote_peers"] for rank in rank_stats),
            default=0,
        ),
        "max_ownership_ranges": max(range_counts, default=0),
        "rank_query_tokens": tuple(rank["query_tokens"] for rank in rank_stats),
        "rank_tile_pairs": tuple(rank["tile_pairs"] for rank in rank_stats),
        "rank_combined_k_tokens": tuple(
            rank["combined_k_tokens"] for rank in rank_stats
        ),
        "rank_fetch_send_tokens": tuple(
            rank["fetch_send_tokens"] for rank in rank_stats
        ),
        "rank_fetch_recv_tokens": tuple(
            rank["fetch_recv_tokens"] for rank in rank_stats
        ),
        "rank_remote_peers": tuple(rank["remote_peers"] for rank in rank_stats),
        "ownership_range_counts": range_counts,
    }


def _profiled_assignment_key(
    evaluation: dict[str, Any],
    owners: tuple[int, ...],
) -> tuple[Any, ...]:
    # These terms retain their own physical units; they are never added together.
    return (
        int(evaluation["query_flops"]),
        int(evaluation["max_network_bytes"]),
        int(evaluation["hbm_k_bytes"]),
        int(evaluation["indexer_flops"]),
        int(evaluation["max_remote_peers"]),
        int(evaluation["max_ownership_ranges"]),
        owners,
    )


def _search_chunk_assignment(
    *,
    row_spec: PackedRowAttentionSpec | None = None,
    chunk_ranges: tuple[TokenRange, ...],
    pair_matrix: list[list[int]] | torch.Tensor,
    q_weights: list[float],
    cp_size: int,
    config: ContextParallelConfig,
) -> tuple[tuple[int, ...], tuple[int, ...], dict[str, Any]]:
    generic = _search_generic_chunk_assignment(
        chunk_ranges=chunk_ranges,
        pair_matrix=pair_matrix,
        q_weights=q_weights,
        cp_size=cp_size,
        config=config,
    )
    profile = config.workload_profile
    if profile is None:
        return generic
    if row_spec is None:
        raise RuntimeError("Profile-aware CP planning requires the packed row spec.")

    chunk_pieces = _profiled_chunk_pieces(row_spec, chunk_ranges=chunk_ranges)
    lengths = [float(range_.size()) for range_ in chunk_ranges]
    candidates = [
        generic[0],
        _contiguous_chunk_assignment(q_weights=lengths, cp_size=cp_size),
        _folded_chunk_assignment(weights=lengths, cp_size=cp_size),
    ]
    baseline = _evaluate_profiled_assignment(
        chunk_pieces=chunk_pieces,
        chunk_ranges=chunk_ranges,
        owners=generic[0],
        wave_assignment=generic[1],
        cp_size=cp_size,
        profile=profile,
    )
    best_owners = generic[0]
    best_eval = baseline
    seen = {generic[0]}
    for owners in candidates[1:]:
        if not owners or owners in seen:
            continue
        seen.add(owners)
        if len(set(owners)) != cp_size:
            continue
        range_counts = _ownership_range_counts(owners, cp_size=cp_size)
        if max(range_counts, default=0) > int(profile.max_ownership_ranges_per_rank):
            continue
        evaluation = _evaluate_profiled_assignment(
            chunk_pieces=chunk_pieces,
            chunk_ranges=chunk_ranges,
            owners=owners,
            wave_assignment=generic[1],
            cp_size=cp_size,
            profile=profile,
        )
        if int(evaluation["peak_memory_bytes"]) > int(
            baseline["peak_memory_bytes"]
        ) or _profiled_assignment_key(evaluation, owners) >= _profiled_assignment_key(
            baseline, generic[0]
        ):
            continue
        if _profiled_assignment_key(evaluation, owners) < _profiled_assignment_key(
            best_eval, best_owners
        ):
            best_owners = owners
            best_eval = evaluation
    return best_owners, generic[1], best_eval


def _flatten_ranges_by_peer(
    ranges_by_peer: tuple[tuple[TokenRange, ...], ...],
) -> tuple[TokenRange, ...]:
    return tuple(range_ for peer_ranges in ranges_by_peer for range_ in peer_ranges)


def _stage_local_buffer_ranges(
    global_ranges: tuple[TokenRange, ...],
) -> tuple[TokenRange, ...]:
    cursor = 0
    local_ranges: list[TokenRange] = []
    for range_ in global_ranges:
        size = int(range_.size())
        if size <= 0:
            continue
        local_ranges.append(TokenRange(start=cursor, end=cursor + size))
        cursor += size
    return tuple(local_ranges)


def _build_stage_from_pieces(
    *,
    stage_index: int,
    source_rank: int,
    source_ranks: tuple[int, ...],
    is_local_stage: bool,
    wave_index: int | None,
    pieces: list[StagePiece],
    host_local_ranges: tuple[TokenRange, ...],
    global_k_ranges: tuple[TokenRange, ...],
    local_k_ranges: tuple[TokenRange, ...],
    kv_fetch_plan: KvFetchPlan | None,
    dkv_reduce_plan: DkvReducePlan | None,
    remote_buffer_range: TokenRange | None,
    block_size: int,
) -> StagePlan:
    global_q_ranges = _merge_ranges([piece[0] for piece in pieces])
    logical_q_len = _ranges_size(global_q_ranges)
    logical_k_len = _ranges_size(global_k_ranges)
    q_len = (
        0
        if logical_q_len <= 0
        else ((logical_q_len + int(block_size) - 1) // int(block_size))
        * int(block_size)
    )
    k_len = (
        0
        if logical_k_len <= 0
        else ((logical_k_len + int(block_size) - 1) // int(block_size))
        * int(block_size)
    )
    owner_local_q_ranges: tuple[TokenRange, ...] = tuple()
    localized_slices: list[AttnSlice] = []
    mask_metadata: ExactMaskMetadata | None = None
    q_remap_cache: dict[tuple[int, int], TokenRange] = {}
    k_remap_cache: dict[tuple[int, int], TokenRange] = {}
    source_index_cache: dict[tuple[int, int], torch.Tensor] = {}
    assigned_q_keys: set[tuple[int, int]] = set()
    assigned_k_keys: set[tuple[int, int]] = set()

    if global_q_ranges:
        owner_local_q_ranges = tuple(
            _remap_subrange(range_, host_local_ranges) for range_ in global_q_ranges
        )
    q_token_indices = torch.full((q_len,), -1, dtype=torch.int64)
    k_token_indices = torch.full((k_len,), -1, dtype=torch.int64)
    last_slice_key: StageSliceKey | None = None
    for q_piece, k_piece, piece_mask_kind, family_index in sorted(
        pieces,
        key=lambda piece: (
            int(piece[0].start),
            int(piece[0].end),
            int(piece[1].start),
            int(piece[1].end),
            piece[2].value,
            -1 if piece[3] is None else int(piece[3]),
        ),
    ):
        q_key = _range_key(q_piece)
        k_key = _range_key(k_piece)
        localized_q = q_remap_cache.get(q_key)
        if localized_q is None:
            localized_q = _remap_subrange(q_piece, global_q_ranges)
            q_remap_cache[q_key] = localized_q
        localized_k = k_remap_cache.get(k_key)
        if localized_k is None:
            localized_k = _remap_subrange(k_piece, global_k_ranges)
            k_remap_cache[k_key] = localized_k
        q_source_indices = source_index_cache.get(q_key)
        if q_source_indices is None:
            q_source_indices = torch.arange(
                q_piece.start, q_piece.end, dtype=torch.int64
            )
            source_index_cache[q_key] = q_source_indices
        k_source_indices = source_index_cache.get(k_key)
        if k_source_indices is None:
            k_source_indices = torch.arange(
                k_piece.start, k_piece.end, dtype=torch.int64
            )
            source_index_cache[k_key] = k_source_indices
        slice_key = (
            0,
            int(localized_q.start),
            int(localized_q.end),
            int(localized_k.start),
            int(localized_k.end),
            piece_mask_kind.value,
            -1 if family_index is None else int(family_index),
        )
        if slice_key != last_slice_key:
            localized_slices.append(
                AttnSlice(
                    q_range=localized_q,
                    k_range=localized_k,
                    mask_kind=piece_mask_kind,
                    row_index=0,
                    family_index=family_index,
                )
            )
            last_slice_key = slice_key
        if q_key not in assigned_q_keys:
            _set_stage_token_indices(
                target_indices=q_token_indices,
                stage_range=localized_q,
                source_range=q_piece,
                source_indices=q_source_indices,
            )
            assigned_q_keys.add(q_key)
        if k_key not in assigned_k_keys:
            _set_stage_token_indices(
                target_indices=k_token_indices,
                stage_range=localized_k,
                source_range=k_piece,
                source_indices=k_source_indices,
            )
            assigned_k_keys.add(k_key)
    if localized_slices:
        mask_metadata = ExactMaskMetadata(
            q_token_indices=q_token_indices,
            k_token_indices=k_token_indices,
            cache_key=_exact_mask_metadata_cache_key(
                q_token_indices=q_token_indices,
                k_token_indices=k_token_indices,
            ),
        )
    return StagePlan(
        stage_index=stage_index,
        source_rank=source_rank,
        source_ranks=source_ranks,
        is_local_stage=is_local_stage,
        wave_index=wave_index,
        slices=tuple(localized_slices),
        global_q_ranges=global_q_ranges,
        global_k_ranges=global_k_ranges,
        owner_local_q_ranges=owner_local_q_ranges,
        owner_local_k_ranges=local_k_ranges,
        mask_metadata=mask_metadata,
        remote_buffer_range=remote_buffer_range,
        q_len=q_len,
        k_len=k_len,
        kv_fetch_plan=kv_fetch_plan,
        dkv_reduce_plan=dkv_reduce_plan,
    )


def _stage_token_indices_from_ranges(
    ranges: tuple[TokenRange, ...],
    *,
    padded_len: int,
) -> torch.Tensor:
    indices = torch.full((padded_len,), -1, dtype=torch.int64)
    offset = 0
    for range_ in ranges:
        size = int(range_.size())
        if size <= 0:
            continue
        indices[offset : offset + size] = torch.arange(
            int(range_.start), int(range_.end), dtype=torch.int64
        )
        offset += size
    return indices


def _materialize_stage_slices_from_tree(
    *,
    tree_row: Any,
    seg_chunks: list[list[tuple[int, TokenRange]]],
    owners: tuple[int, ...],
    wave_assignment: tuple[int, ...],
    target_rank: int,
    is_local_stage: bool,
    wave_index: int | None,
    global_q_ranges: tuple[TokenRange, ...],
    global_k_ranges: tuple[TokenRange, ...],
) -> tuple[AttnSlice, ...]:
    segments = tree_row.segments
    idx_by_group = {seg.group_id: idx for idx, seg in enumerate(segments)}
    pieces: list[StagePiece] = []
    target_wave = -1 if is_local_stage else int(cast(int, wave_index))
    for g, seg in enumerate(segments):
        q_parts = [
            (c, piece)
            for c, piece in seg_chunks[g]
            if int(owners[c]) == int(target_rank)
        ]
        if not q_parts:
            continue
        for anc_gid in seg.ancestors:
            anc_idx = idx_by_group[anc_gid]
            for k_c, k_piece in seg_chunks[anc_idx]:
                k_owner = int(owners[k_c])
                if is_local_stage:
                    if k_owner != int(target_rank):
                        continue
                elif (
                    k_owner == int(target_rank)
                    or int(wave_assignment[k_c]) != target_wave
                ):
                    continue
                for _q_c, q_piece in q_parts:
                    pieces.append(
                        (q_piece, k_piece, AttnMaskKind.FULL, seg.family_index)
                    )
        for k_c, k_piece in seg_chunks[g]:
            k_owner = int(owners[k_c])
            if is_local_stage:
                if k_owner != int(target_rank):
                    continue
            elif (
                k_owner == int(target_rank) or int(wave_assignment[k_c]) != target_wave
            ):
                continue
            for _q_c, q_piece in q_parts:
                piece_mask_kind = _resolve_stage_mask_kind(
                    mask_kind=AttnMaskKind.CAUSAL,
                    q_piece=q_piece,
                    k_piece=k_piece,
                )
                if piece_mask_kind is not None:
                    pieces.append((q_piece, k_piece, piece_mask_kind, seg.family_index))
    q_remap_cache: dict[tuple[int, int], TokenRange] = {}
    k_remap_cache: dict[tuple[int, int], TokenRange] = {}
    localized_slices: list[AttnSlice] = []
    last_slice_key: StageSliceKey | None = None
    for q_piece, k_piece, piece_mask_kind, family_index in sorted(
        pieces,
        key=lambda piece: (
            int(piece[0].start),
            int(piece[0].end),
            int(piece[1].start),
            int(piece[1].end),
            piece[2].value,
            -1 if piece[3] is None else int(piece[3]),
        ),
    ):
        q_key = _range_key(q_piece)
        k_key = _range_key(k_piece)
        localized_q = q_remap_cache.get(q_key)
        if localized_q is None:
            localized_q = _remap_subrange(q_piece, global_q_ranges)
            q_remap_cache[q_key] = localized_q
        localized_k = k_remap_cache.get(k_key)
        if localized_k is None:
            localized_k = _remap_subrange(k_piece, global_k_ranges)
            k_remap_cache[k_key] = localized_k
        slice_key = (
            0,
            int(localized_q.start),
            int(localized_q.end),
            int(localized_k.start),
            int(localized_k.end),
            piece_mask_kind.value,
            -1 if family_index is None else int(family_index),
        )
        if slice_key != last_slice_key:
            localized_slices.append(
                AttnSlice(
                    q_range=localized_q,
                    k_range=localized_k,
                    mask_kind=piece_mask_kind,
                    row_index=0,
                    family_index=family_index,
                )
            )
            last_slice_key = slice_key
    return tuple(localized_slices)


def _build_stage_from_ranges_lazy(
    *,
    stage_index: int,
    source_rank: int,
    source_ranks: tuple[int, ...],
    is_local_stage: bool,
    wave_index: int | None,
    global_q_ranges: tuple[TokenRange, ...],
    global_k_ranges: tuple[TokenRange, ...],
    host_local_ranges: tuple[TokenRange, ...],
    local_k_ranges: tuple[TokenRange, ...],
    kv_fetch_plan: KvFetchPlan | None,
    dkv_reduce_plan: DkvReducePlan | None,
    remote_buffer_range: TokenRange | None,
    block_size: int,
    has_slices: bool,
    mask_kinds: tuple[str, ...],
    tree_row: Any,
    seg_chunks: list[list[tuple[int, TokenRange]]],
    owners: tuple[int, ...],
    wave_assignment: tuple[int, ...],
    target_rank: int,
) -> StagePlan:
    logical_q_len = _ranges_size(global_q_ranges)
    logical_k_len = _ranges_size(global_k_ranges)
    q_len = (
        0
        if logical_q_len <= 0
        else ((logical_q_len + int(block_size) - 1) // int(block_size))
        * int(block_size)
    )
    k_len = (
        0
        if logical_k_len <= 0
        else ((logical_k_len + int(block_size) - 1) // int(block_size))
        * int(block_size)
    )
    owner_local_q_ranges: tuple[TokenRange, ...] = (
        tuple(_remap_subrange(range_, host_local_ranges) for range_ in global_q_ranges)
        if global_q_ranges
        else tuple()
    )
    mask_metadata: ExactMaskMetadata | None = None
    if has_slices:
        q_token_indices = _stage_token_indices_from_ranges(
            global_q_ranges,
            padded_len=q_len,
        )
        k_token_indices = _stage_token_indices_from_ranges(
            global_k_ranges,
            padded_len=k_len,
        )
        mask_metadata = ExactMaskMetadata(
            q_token_indices=q_token_indices,
            k_token_indices=k_token_indices,
            cache_key=_exact_mask_metadata_cache_key(
                q_token_indices=q_token_indices,
                k_token_indices=k_token_indices,
            ),
        )
        stage_slices: tuple[AttnSlice, ...] | LazyAttnSlices = LazyAttnSlices(
            lambda: _materialize_stage_slices_from_tree(
                tree_row=tree_row,
                seg_chunks=seg_chunks,
                owners=owners,
                wave_assignment=wave_assignment,
                target_rank=target_rank,
                is_local_stage=is_local_stage,
                wave_index=wave_index,
                global_q_ranges=global_q_ranges,
                global_k_ranges=global_k_ranges,
            ),
            non_empty=True,
            mask_kinds=mask_kinds,
            row_index=0,
            min_q_start=0,
            max_q_end=logical_q_len,
            min_k_start=0,
            max_k_end=logical_k_len,
        )
    else:
        stage_slices = tuple()
    return StagePlan(
        stage_index=stage_index,
        source_rank=source_rank,
        source_ranks=source_ranks,
        is_local_stage=is_local_stage,
        wave_index=wave_index,
        slices=stage_slices,
        global_q_ranges=global_q_ranges,
        global_k_ranges=global_k_ranges,
        owner_local_q_ranges=owner_local_q_ranges,
        owner_local_k_ranges=local_k_ranges,
        mask_metadata=mask_metadata,
        remote_buffer_range=remote_buffer_range,
        q_len=q_len,
        k_len=k_len,
        kv_fetch_plan=kv_fetch_plan,
        dkv_reduce_plan=dkv_reduce_plan,
    )


def _build_rank_runtime_plan_from_tree(
    *,
    tree_row: Any,
    chunk_ranges: tuple[TokenRange, ...],
    owners: tuple[int, ...],
    wave_assignment: tuple[int, ...],
    token_layout_index: TokenLayoutIndex,
    cp_size: int,
    original_seq_len: int,
    target_rank: int,
    block_size: int,
) -> RankRuntimePlan:
    host_local_ranges = _chunk_ranges_for_owner(
        chunk_ranges=chunk_ranges,
        owners=owners,
        owner_rank=target_rank,
    )
    local_row_ranges = (
        tuple(host_local_ranges)
        if host_local_ranges
        else cast(tuple[TokenRange | None, ...], (None,))
    )
    local_token_count = _ranges_size(host_local_ranges)
    wave_count = max(wave_assignment, default=0) + 1 if wave_assignment else 0
    segments = tree_row.segments
    num_segs = len(segments)
    num_chunks = len(chunk_ranges)
    seg_chunks = _segment_chunk_intersections(segments, chunk_ranges)

    recv_request_ranges: list[list[list[TokenRange]]] = [
        [[] for _ in range(cp_size)] for _ in range(wave_count)
    ]
    send_request_ranges: list[list[list[TokenRange]]] = [
        [[] for _ in range(cp_size)] for _ in range(wave_count)
    ]
    remote_q_ranges_raw: list[list[TokenRange]] = [[] for _ in range(wave_count)]
    local_has_full = False

    if num_segs > 0 and num_chunks > 0:
        parent_indices = _tree_parent_indices(segments)
        seg_has_rank = np.zeros((num_segs, cp_size), dtype=bool)
        max_chunk_on_rank = np.full((num_segs, cp_size), -1, dtype=np.int64)
        seg_count_on_target = [0] * num_segs
        own_remote_wave = np.zeros((num_segs, wave_count), dtype=bool)
        min_remote_chunk_in_wave = np.full(
            (num_segs, wave_count), num_chunks, dtype=np.int64
        )
        for g, parts in enumerate(seg_chunks):
            for c, _piece in parts:
                r = int(owners[c])
                seg_has_rank[g, r] = True
                if c > max_chunk_on_rank[g, r]:
                    max_chunk_on_rank[g, r] = c
                if r == target_rank:
                    seg_count_on_target[g] += 1
                else:
                    w = int(wave_assignment[c])
                    own_remote_wave[g, w] = True
                    if c < min_remote_chunk_in_wave[g, w]:
                        min_remote_chunk_in_wave[g, w] = c

        has_strict_desc_on_rank = np.zeros((num_segs, cp_size), dtype=bool)
        for g in range(num_segs - 1, -1, -1):
            p = parent_indices[g]
            if p >= 0:
                has_strict_desc_on_rank[p] |= (
                    seg_has_rank[g] | has_strict_desc_on_rank[g]
                )

        has_strict_anc_remote_wave = np.zeros((num_segs, wave_count), dtype=bool)
        has_strict_anc_on_target = [False] * num_segs
        for g in range(num_segs):
            p = parent_indices[g]
            if p >= 0:
                has_strict_anc_remote_wave[g] = (
                    has_strict_anc_remote_wave[p] | own_remote_wave[p]
                )
                has_strict_anc_on_target[g] = has_strict_anc_on_target[p] or (
                    seg_count_on_target[p] > 0
                )
            if not local_has_full and (
                (seg_count_on_target[g] > 0 and has_strict_anc_on_target[g])
                or seg_count_on_target[g] >= 2
            ):
                local_has_full = True

        for g, parts in enumerate(seg_chunks):
            desc_row = has_strict_desc_on_rank[g]
            max_row = max_chunk_on_rank[g]
            anc_wave_row = has_strict_anc_remote_wave[g]
            min_wave_row = min_remote_chunk_in_wave[g]
            desc_target = bool(desc_row[target_rank])
            max_target = int(max_row[target_rank])
            for c, piece in parts:
                owner = int(owners[c])
                w = int(wave_assignment[c])
                if owner == target_rank:
                    for w_rem in range(wave_count):
                        if bool(anc_wave_row[w_rem]) or c > int(min_wave_row[w_rem]):
                            remote_q_ranges_raw[w_rem].append(piece)
                    for peer in range(cp_size):
                        if peer == target_rank:
                            continue
                        if bool(desc_row[peer]) or c < int(max_row[peer]):
                            send_request_ranges[w][peer].append(piece)
                else:
                    if desc_target or c < max_target:
                        recv_request_ranges[w][owner].append(piece)

    stage_plans: list[StagePlan] = []
    local_has_slices = bool(host_local_ranges) and num_segs > 0
    local_global_q_ranges = host_local_ranges if local_has_slices else tuple()
    local_global_k_ranges = host_local_ranges if local_has_slices else tuple()
    local_mask_kinds = (
        tuple()
        if not local_has_slices
        else (
            (AttnMaskKind.CAUSAL.value, AttnMaskKind.FULL.value)
            if local_has_full
            else (AttnMaskKind.CAUSAL.value,)
        )
    )
    local_stage = _build_stage_from_ranges_lazy(
        stage_index=0,
        source_rank=target_rank,
        source_ranks=(target_rank,),
        is_local_stage=True,
        wave_index=None,
        global_q_ranges=local_global_q_ranges,
        global_k_ranges=local_global_k_ranges,
        host_local_ranges=host_local_ranges,
        local_k_ranges=tuple(
            _remap_subrange(range_, host_local_ranges)
            for range_ in local_global_k_ranges
        ),
        kv_fetch_plan=None,
        dkv_reduce_plan=None,
        remote_buffer_range=None,
        block_size=block_size,
        has_slices=local_has_slices,
        mask_kinds=local_mask_kinds,
        tree_row=tree_row,
        seg_chunks=seg_chunks,
        owners=owners,
        wave_assignment=wave_assignment,
        target_rank=target_rank,
    )
    stage_plans.append(local_stage)

    remote_cursor = 0
    aggregate_send_ranges_by_peer: list[list[TokenRange]] = [[] for _ in range(cp_size)]
    aggregate_recv_splits = [0 for _ in range(cp_size)]
    backward_stage_indices: list[int] = []

    for wave_index in range(wave_count):
        request_ranges_by_source = tuple(
            (
                _merge_ranges(recv_request_ranges[wave_index][source_rank])
                if source_rank != target_rank
                else tuple()
            )
            for source_rank in range(cp_size)
        )
        send_global_ranges_by_peer = tuple(
            (
                _merge_ranges(send_request_ranges[wave_index][peer_rank])
                if peer_rank != target_rank
                else tuple()
            )
            for peer_rank in range(cp_size)
        )
        send_ranges_by_peer = tuple(
            (
                tuple(
                    _remap_subrange(range_, host_local_ranges) for range_ in peer_ranges
                )
                if peer_rank != target_rank
                else tuple()
            )
            for peer_rank, peer_ranges in enumerate(send_global_ranges_by_peer)
        )
        recv_splits = tuple(
            (
                _ranges_size(request_ranges_by_source[source_rank])
                if source_rank != target_rank
                else 0
            )
            for source_rank in range(cp_size)
        )
        send_splits = tuple(
            _ranges_size(peer_ranges) for peer_ranges in send_ranges_by_peer
        )
        for peer_rank, peer_ranges in enumerate(send_ranges_by_peer):
            if peer_rank == target_rank:
                continue
            aggregate_send_ranges_by_peer[peer_rank].extend(peer_ranges)
            aggregate_recv_splits[peer_rank] += int(recv_splits[peer_rank])
        global_q_ranges = _merge_ranges(remote_q_ranges_raw[wave_index])
        global_k_ranges = _flatten_ranges_by_peer(request_ranges_by_source)
        local_k_ranges = _stage_local_buffer_ranges(global_k_ranges)
        stage_k_len = _ranges_size(global_k_ranges)
        remote_buffer_range = None
        if stage_k_len > 0:
            remote_buffer_range = TokenRange(
                start=remote_cursor,
                end=remote_cursor + stage_k_len,
            )
            remote_cursor += stage_k_len
        source_ranks = tuple(
            source_rank
            for source_rank in range(cp_size)
            if source_rank != target_rank and recv_splits[source_rank] > 0
        )
        remote_has_slices = bool(global_q_ranges) and bool(global_k_ranges)
        stage_plan = _build_stage_from_ranges_lazy(
            stage_index=wave_index + 1,
            source_rank=-1 if len(source_ranks) != 1 else source_ranks[0],
            source_ranks=source_ranks,
            is_local_stage=False,
            wave_index=wave_index,
            global_q_ranges=global_q_ranges,
            global_k_ranges=global_k_ranges,
            host_local_ranges=host_local_ranges,
            local_k_ranges=local_k_ranges,
            kv_fetch_plan=KvFetchPlan(
                send_splits=send_splits,
                recv_splits=recv_splits,
                send_ranges_by_peer=send_ranges_by_peer,
            ),
            dkv_reduce_plan=DkvReducePlan(
                send_splits=recv_splits,
                recv_splits=send_splits,
                recv_ranges_by_peer=send_ranges_by_peer,
            ),
            remote_buffer_range=remote_buffer_range,
            block_size=block_size,
            has_slices=remote_has_slices,
            mask_kinds=(AttnMaskKind.FULL.value,) if remote_has_slices else tuple(),
            tree_row=tree_row,
            seg_chunks=seg_chunks,
            owners=owners,
            wave_assignment=wave_assignment,
            target_rank=target_rank,
        )
        stage_plans.append(stage_plan)
        backward_stage_indices.append(int(stage_plan.stage_index))

    aggregate_send_ranges = tuple(
        tuple(peer_ranges) for peer_ranges in aggregate_send_ranges_by_peer
    )
    aggregate_send_splits = tuple(
        _ranges_size(peer_ranges) for peer_ranges in aggregate_send_ranges
    )
    return RankRuntimePlan(
        rank=target_rank,
        original_seq_len=original_seq_len,
        token_layout_index=token_layout_index,
        local_valid_lengths=(local_token_count,),
        local_row_ranges=local_row_ranges,
        stage_plans=tuple(stage_plans),
        backward_stage_indices=tuple(backward_stage_indices + [0]),
        remote_dkv_reduce_plan=DkvReducePlan(
            send_splits=tuple(aggregate_recv_splits),
            recv_splits=aggregate_send_splits,
            recv_ranges_by_peer=aggregate_send_ranges,
        ),
    )


def _build_rank_runtime_plan(
    *,
    row_spec: PackedRowAttentionSpec,
    chunk_ranges: tuple[TokenRange, ...],
    owners: tuple[int, ...],
    wave_assignment: tuple[int, ...],
    token_layout_index: TokenLayoutIndex,
    cp_size: int,
    original_seq_len: int,
    target_rank: int,
    block_size: int,
) -> RankRuntimePlan:
    if row_spec.tree_row is not None:
        return _build_rank_runtime_plan_from_tree(
            tree_row=row_spec.tree_row,
            chunk_ranges=chunk_ranges,
            owners=owners,
            wave_assignment=wave_assignment,
            token_layout_index=token_layout_index,
            cp_size=cp_size,
            original_seq_len=original_seq_len,
            target_rank=target_rank,
            block_size=block_size,
        )
    host_local_ranges = _chunk_ranges_for_owner(
        chunk_ranges=chunk_ranges,
        owners=owners,
        owner_rank=target_rank,
    )
    local_row_ranges = (
        tuple(host_local_ranges)
        if host_local_ranges
        else cast(tuple[TokenRange | None, ...], (None,))
    )
    local_token_count = _ranges_size(host_local_ranges)
    (
        local_stage_pieces,
        remote_stage_pieces,
        recv_request_ranges,
        send_request_ranges,
    ) = _collect_rank_stage_pieces(
        row_spec,
        chunk_ranges=chunk_ranges,
        owners=owners,
        wave_assignment=wave_assignment,
        target_rank=target_rank,
        cp_size=cp_size,
    )

    stage_plans: list[StagePlan] = []
    local_global_k_ranges = _merge_ranges([piece[1] for piece in local_stage_pieces])
    local_stage = _build_stage_from_pieces(
        stage_index=0,
        source_rank=target_rank,
        source_ranks=(target_rank,),
        is_local_stage=True,
        wave_index=None,
        pieces=local_stage_pieces,
        host_local_ranges=host_local_ranges,
        global_k_ranges=local_global_k_ranges,
        local_k_ranges=tuple(
            _remap_subrange(range_, host_local_ranges)
            for range_ in local_global_k_ranges
        ),
        kv_fetch_plan=None,
        dkv_reduce_plan=None,
        remote_buffer_range=None,
        block_size=block_size,
    )
    stage_plans.append(local_stage)

    wave_count = max(wave_assignment, default=0) + 1 if wave_assignment else 0
    remote_cursor = 0
    aggregate_send_ranges_by_peer: list[list[TokenRange]] = [[] for _ in range(cp_size)]
    aggregate_recv_splits = [0 for _ in range(cp_size)]
    backward_stage_indices: list[int] = []

    for wave_index in range(wave_count):
        request_ranges_by_source = tuple(
            (
                _merge_ranges(recv_request_ranges[wave_index][source_rank])
                if source_rank != target_rank
                else tuple()
            )
            for source_rank in range(cp_size)
        )
        send_global_ranges_by_peer = tuple(
            (
                _merge_ranges(send_request_ranges[wave_index][peer_rank])
                if peer_rank != target_rank
                else tuple()
            )
            for peer_rank in range(cp_size)
        )
        send_ranges_by_peer = tuple(
            (
                tuple(
                    _remap_subrange(range_, host_local_ranges) for range_ in peer_ranges
                )
                if peer_rank != target_rank
                else tuple()
            )
            for peer_rank, peer_ranges in enumerate(send_global_ranges_by_peer)
        )
        recv_splits = tuple(
            (
                _ranges_size(request_ranges_by_source[source_rank])
                if source_rank != target_rank
                else 0
            )
            for source_rank in range(cp_size)
        )
        send_splits = tuple(
            _ranges_size(peer_ranges) for peer_ranges in send_ranges_by_peer
        )
        for peer_rank, peer_ranges in enumerate(send_ranges_by_peer):
            if peer_rank == target_rank:
                continue
            aggregate_send_ranges_by_peer[peer_rank].extend(peer_ranges)
            aggregate_recv_splits[peer_rank] += int(recv_splits[peer_rank])
        global_k_ranges = _flatten_ranges_by_peer(request_ranges_by_source)
        local_k_ranges = _stage_local_buffer_ranges(global_k_ranges)
        stage_k_len = _ranges_size(global_k_ranges)
        remote_buffer_range = None
        if stage_k_len > 0:
            remote_buffer_range = TokenRange(
                start=remote_cursor,
                end=remote_cursor + stage_k_len,
            )
            remote_cursor += stage_k_len
        source_ranks = tuple(
            source_rank
            for source_rank in range(cp_size)
            if source_rank != target_rank and recv_splits[source_rank] > 0
        )
        stage_plan = _build_stage_from_pieces(
            stage_index=wave_index + 1,
            source_rank=-1 if len(source_ranks) != 1 else source_ranks[0],
            source_ranks=source_ranks,
            is_local_stage=False,
            wave_index=wave_index,
            pieces=remote_stage_pieces[wave_index],
            host_local_ranges=host_local_ranges,
            global_k_ranges=global_k_ranges,
            local_k_ranges=local_k_ranges,
            kv_fetch_plan=KvFetchPlan(
                send_splits=send_splits,
                recv_splits=recv_splits,
                send_ranges_by_peer=send_ranges_by_peer,
            ),
            dkv_reduce_plan=DkvReducePlan(
                send_splits=recv_splits,
                recv_splits=send_splits,
                recv_ranges_by_peer=send_ranges_by_peer,
            ),
            remote_buffer_range=remote_buffer_range,
            block_size=block_size,
        )
        stage_plans.append(stage_plan)
        backward_stage_indices.append(int(stage_plan.stage_index))

    aggregate_send_ranges = tuple(
        tuple(peer_ranges) for peer_ranges in aggregate_send_ranges_by_peer
    )
    aggregate_send_splits = tuple(
        _ranges_size(peer_ranges) for peer_ranges in aggregate_send_ranges
    )
    return RankRuntimePlan(
        rank=target_rank,
        original_seq_len=original_seq_len,
        token_layout_index=token_layout_index,
        local_valid_lengths=(local_token_count,),
        local_row_ranges=local_row_ranges,
        stage_plans=tuple(stage_plans),
        backward_stage_indices=tuple(backward_stage_indices + [0]),
        remote_dkv_reduce_plan=DkvReducePlan(
            send_splits=tuple(aggregate_recv_splits),
            recv_splits=aggregate_send_splits,
            recv_ranges_by_peer=aggregate_send_ranges,
        ),
    )


def prepare_cp_micro(
    *,
    micro: PackedTensors,
    topology: ParallelTopology,
    config: ContextParallelConfig,
    cp_group: Any,
    cp_rank: int,
    build_gdn_execution_spec: bool = False,
    gdn_planner_config: Any | None = None,
    trace_token_uids: bool = False,
    prepare_execution_state: bool = True,
    block_mask_variants: tuple[CpBlockMaskVariant, ...] = (),
    target_device: torch.device | None = None,
    ref_logprobs: torch.Tensor | None = None,
    model_support_handler: Any | None = None,
    attention_head_dim: int | None = None,
    attention_value_head_dim: int | None = None,
) -> PreparedMegatronBatch:
    """Prepare one CP microbatch with a CPU-only planning phase.

    The intended overlap contract is: build the prefix-tree/runtime plan from
    CPU metadata, then materialize local tensors and BlockMasks on
    `target_device`. Passing CUDA `group_ids` or `parent_ids` still works for
    older direct callers, but it reintroduces D2H syncs and invalidates the
    host-ahead/device-behind lookahead assumption.

    Model-owned state is built exactly once here, after rank-local dispatch.
    Its handler must only enqueue device work: scalar CUDA reads would expose
    planning on the host and invalidate lookahead overlap.
    """
    state, rank_plan, spec, pad_multiple = prepare_megatron_context_parallel_state(
        micro=micro,
        topology=topology,
        config=config,
        cp_group=cp_group,
        cp_rank=cp_rank,
        build_gdn_execution_spec=build_gdn_execution_spec,
        gdn_planner_config=gdn_planner_config,
        block_mask_variants=block_mask_variants,
        target_device=target_device,
    )
    tensors, workload = dispatch_megatron_context_parallel_training_tensors(
        micro=micro,
        rank_plan=rank_plan,
        spec=spec,
        pad_multiple=pad_multiple,
        trace_token_uids=trace_token_uids,
        target_device=target_device,
        cp_group=cp_group,
        ref_logprobs=ref_logprobs,
    )
    if model_support_handler is not None:
        from art.megatron.model_support.spec import PrefixTreeModelStateContext

        state.model_state = dict(
            model_support_handler.build_prefix_tree_model_state(
                PrefixTreeModelStateContext(
                    input_pos=tensors.input_pos,
                    group_ids=micro["group_ids"],
                    parent_ids=micro["parent_ids"],
                    device=tensors.tokens.device,
                    attention_token_layout_index=rank_plan.token_layout_index,
                    attention_head_dim=attention_head_dim,
                    attention_value_head_dim=attention_value_head_dim,
                    context_parallel_state=state,
                )
            )
        )
    if tensors.token_uids is not None:
        state = replace(state, trace_token_uids=tensors.token_uids)
    if prepare_execution_state:
        from .executor import prepare_context_parallel_execution_state

        prepare_context_parallel_execution_state(
            state=state,
            device=tensors.tokens.device,
        )
    return PreparedMegatronBatch(
        tensors=tensors,
        packed_seq_params=None,
        attention_state=state,
        workload=workload,
        rank_plan=rank_plan,
        pad_multiple=pad_multiple,
    )


def preplan_megatron_context_parallel_state(
    *,
    group_ids: torch.Tensor,
    parent_ids: torch.Tensor,
    original_seq_len: int,
    topology: ParallelTopology,
    config: ContextParallelConfig,
    cp_rank: int,
    build_gdn_execution_spec: bool = False,
    gdn_planner_config: Any | None = None,
) -> str:
    """Warm one rank's immutable CPU plans without touching CUDA or collectives."""
    if int(topology.cp) <= 1:
        raise RuntimeError("context-parallel preplanning requires CP > 1")
    planning_key, bundle, _group_ids, _parent_ids = _get_or_build_planning_bundle(
        group_ids=group_ids,
        parent_ids=parent_ids,
        topology=topology,
        config=config,
        original_seq_len=original_seq_len,
        build_gdn_execution_spec=build_gdn_execution_spec,
    )
    _get_or_build_bundle_rank_plan(
        planning_key=planning_key,
        bundle=bundle,
        original_seq_len=original_seq_len,
        target_rank=cp_rank,
        block_size=int(config.block_size),
    )
    if build_gdn_execution_spec:
        _plan_gdn_rank_execution(
            planning_key=planning_key,
            bundle=bundle,
            topology=topology,
            cp_rank=cp_rank,
            gdn_planner_config=gdn_planner_config,
        )
    return planning_key


def prepare_megatron_context_parallel_state(
    *,
    micro: PackedTensors,
    topology: ParallelTopology,
    config: ContextParallelConfig,
    cp_group: Any,
    cp_rank: int,
    build_gdn_execution_spec: bool = False,
    gdn_planner_config: Any | None = None,
    block_mask_variants: tuple[CpBlockMaskVariant, ...] = (),
    target_device: torch.device | None = None,
) -> tuple[ArtContextParallelState, RankRuntimePlan, PackedBatchAttentionSpec, int]:
    """Build CP runtime state from CPU metadata.

    This is the portion of CP prepare that must stay free of CUDA reads so the
    training loop can run it after enqueueing backward for the previous
    microbatch. If device metadata reaches this function, scalar reads,
    cache-key hashing, and prefix-tree parsing can block the host on GPU work.
    """
    if int(topology.cp) <= 1:
        raise RuntimeError(
            "prepare_cp_micro is CP-only. Non-CP runs must bypass the context parallel dispatcher in train.py."
        )
    if int(micro["tokens"].shape[0]) != 1:
        raise RuntimeError(
            "ART context parallel currently supports exactly one packed sequence at a time, "
            f"got token batch={int(micro['tokens'].shape[0])}."
        )
    if int(micro["group_ids"].shape[0]) != 1:
        raise RuntimeError(
            "ART context parallel currently supports exactly one packed sequence at a time, "
            f"got batch={int(micro['group_ids'].shape[0])}."
        )
    input_pos_cpu = _planning_metadata_cpu(micro["input_pos"])
    planning_key, bundle, group_ids_cpu, parent_ids_cpu = _get_or_build_planning_bundle(
        group_ids=micro["group_ids"],
        parent_ids=micro["parent_ids"],
        topology=topology,
        config=config,
        original_seq_len=int(micro["tokens"].shape[1]),
        build_gdn_execution_spec=build_gdn_execution_spec,
    )
    rank_plan = _get_or_build_bundle_rank_plan(
        planning_key=planning_key,
        bundle=bundle,
        original_seq_len=int(micro["tokens"].shape[1]),
        target_rank=cp_rank,
        block_size=int(config.block_size),
    )
    gdn_execution_plan = None
    if build_gdn_execution_spec:
        _plan_gdn_rank_execution(
            planning_key=planning_key,
            bundle=bundle,
            topology=topology,
            cp_rank=cp_rank,
            gdn_planner_config=gdn_planner_config,
        )
        gdn_plan_device = (
            target_device if target_device is not None else micro["tokens"].device
        )
        gdn_execution_plan = _materialize_preplanned_gdn_rank_execution(
            planning_key=planning_key,
            cp_rank=cp_rank,
            gdn_planner_config=gdn_planner_config,
            device=gdn_plan_device,
        )
    pad_multiple = int(topology.tp) if bool(topology.sp) and int(topology.tp) > 1 else 1
    state_input_pos = (
        input_pos_cpu[0, 0].contiguous()
        if input_pos_cpu.ndim == 3
        else input_pos_cpu[0].contiguous()
    )
    state = ArtContextParallelState(
        rank_plan=rank_plan,
        cp_group=cp_group,
        config=config,
        group_ids=group_ids_cpu[0].contiguous(),
        parent_ids=parent_ids_cpu[0].contiguous(),
        input_pos=state_input_pos,
        block_mask_variants=block_mask_variants,
        gdn_execution_spec=bundle.gdn_execution_spec,
        gdn_execution_plan=gdn_execution_plan,
        trace_token_uids=None,
    )
    return state, rank_plan, bundle.spec, pad_multiple


def dispatch_megatron_context_parallel_training_tensors(
    *,
    micro: PackedTensors,
    rank_plan: RankRuntimePlan,
    spec: PackedBatchAttentionSpec,
    pad_multiple: int,
    trace_token_uids: bool = False,
    target_device: torch.device | None = None,
    cp_group: Any | None = None,
    ref_logprobs: torch.Tensor | None = None,
) -> tuple[DispatchedPackedTensors, TrainingMicrobatchWorkload]:
    """Gather this rank's training tensors and optionally move them to device.

    Dispatch may enqueue H2D copies when `target_device` is CUDA, but it must
    not read CUDA metadata back to host. Padding control flow is therefore
    derived from rank-plan shape metadata, not from scalar CUDA tensor reads.
    """
    dispatch_meta_cache: dict[
        tuple[tuple[tuple[int, int], ...], int, str, int | None],
        tuple[torch.Tensor, torch.Tensor],
    ] = {}
    assistant_mask = shift_tensor(micro["assistant_mask"], False)
    labels = torch.where(
        assistant_mask,
        shift_tensor(micro["tokens"], -100),
        torch.full_like(micro["tokens"], -100),
    )
    old_logprobs = shift_tensor(micro["logprobs"], float("nan"))
    advantages = shift_tensor(micro["advantages"], 0.0)
    weights = shift_tensor(micro["weights"], 0.0)
    shifted_group_ids = shift_tensor(micro["group_ids"], 0)
    original_logprobs_source = cast(Any, micro).get("original_logprobs")
    original_logprobs = (
        None
        if original_logprobs_source is None
        else shift_tensor(original_logprobs_source, 0.0)
    )
    token_uids = (
        _build_token_uids(spec, seq_len=int(micro["tokens"].shape[1]))
        if trace_token_uids
        else None
    )

    def dispatch(
        tensor: torch.Tensor,
        pad_value: int | float | bool,
        *,
        move_to_target: bool = True,
    ) -> torch.Tensor:
        local = _dispatch_tensor(
            tensor,
            rank_plan=rank_plan,
            pad_value=pad_value,
            pad_multiple=pad_multiple,
            dispatch_meta_cache=dispatch_meta_cache,
        )
        return _to_target_device(local, target_device) if move_to_target else local

    def maybe_dispatch(
        tensor: torch.Tensor | None,
        pad_value: int | float | bool,
    ) -> torch.Tensor | None:
        return None if tensor is None else dispatch(tensor, pad_value)

    local_labels = dispatch(labels, -100, move_to_target=False)
    lm_head_selection = LmHeadTokenSelection.from_labels(
        local_labels,
        target_device=target_device,
    )
    local_token_uids = (
        None if token_uids is None else dispatch(token_uids, -1, move_to_target=False)
    )
    tensors = DispatchedPackedTensors(
        tokens=dispatch(micro["tokens"], 0),
        labels=_to_target_device(local_labels, target_device),
        input_pos=dispatch(micro["input_pos"], 0),
        assistant_mask=dispatch(assistant_mask, False).to(dtype=torch.bool),
        group_ids=dispatch(shifted_group_ids, 0),
        old_logprobs=dispatch(old_logprobs, float("nan")),
        advantages=dispatch(advantages, 0.0),
        weights=dispatch(weights, 0.0),
        valid_lengths=rank_plan.local_valid_lengths,
        lm_head_selection=lm_head_selection,
        original_logprobs=maybe_dispatch(original_logprobs, 0.0),
        ref_logprobs=maybe_dispatch(ref_logprobs, float("nan")),
        loss_all_reduce_group=cp_group,
        token_uids=None if local_token_uids is None else local_token_uids.contiguous(),
    )
    workload = TrainingMicrobatchWorkload(
        logical_nonpadding_tokens=sum(rank_plan.local_valid_lengths),
        loss_bearing_tokens=int((local_labels != -100).sum().item()),
        executed_token_equivalents=int(local_labels.numel()),
        nominal_schedule_capacity_tokens=rank_plan.original_seq_len,
    )
    return tensors, workload


def get_or_build_runtime_plan(
    spec: PackedBatchAttentionSpec,
    *,
    topology: ParallelTopology,
    config: ContextParallelConfig,
    original_seq_len: int,
) -> tuple[RankRuntimePlan, ...]:
    key = _runtime_plan_cache_key(
        spec,
        topology=topology,
        config=config,
        original_seq_len=original_seq_len,
    )
    cached = _RUNTIME_PLAN_CACHE.get(key)
    if cached is not None:
        return cached
    plan = _build_runtime_plan(
        spec,
        topology=topology,
        config=config,
        original_seq_len=original_seq_len,
    )
    _cache_put(_RUNTIME_PLAN_CACHE, key, plan)
    return plan


def _runtime_plan_assignment(
    spec: PackedBatchAttentionSpec,
    *,
    topology: ParallelTopology,
    config: ContextParallelConfig,
) -> tuple[
    PackedRowAttentionSpec, tuple[TokenRange, ...], tuple[int, ...], tuple[int, ...]
]:
    cp_size = max(int(topology.cp), 1)
    if len(spec.rows) != 1:
        raise RuntimeError(
            "ART context parallel runtime planning expects exactly one packed sequence, "
            f"got {len(spec.rows)} rows."
        )
    row_spec = spec.rows[0]
    valid_tokens = int(row_spec.valid_tokens)
    # Keep sub-block sequences on CP rank 0 as a single contiguous chunk.
    # Every FlashAttention CP stage pads Q/K/V to block_size, so splitting
    # sub-block sequences across CP ranks adds remote KV ring stages and
    # GDN<->attention all-to-alls without reducing attention compute, and
    # shifts token-to-rank ownership / LSE-merge depth across adjacent lengths.
    if cp_size > 1 and 0 < valid_tokens < max(int(config.block_size), cp_size):
        return (
            row_spec,
            (TokenRange(start=0, end=valid_tokens),),
            (0,),
            (0,),
        )
    chunk_size = _normalized_chunk_size(
        valid_tokens=int(row_spec.valid_tokens),
        block_size=int(config.block_size),
        requested_chunk_size=int(config.planner_chunk_size),
        cp_size=cp_size,
        config=config,
    )
    chunk_ranges = _build_tree_aligned_chunk_ranges(
        row_spec=row_spec,
        chunk_size=chunk_size,
        cp_size=cp_size,
        config=config,
    )
    pair_matrix, q_weights = _build_chunk_pair_program(
        row_spec,
        chunk_ranges=chunk_ranges,
    )
    owners, wave_assignment, _planner_eval = _search_chunk_assignment(
        row_spec=row_spec,
        chunk_ranges=chunk_ranges,
        pair_matrix=pair_matrix,
        q_weights=q_weights,
        cp_size=cp_size,
        config=config,
    )
    return row_spec, chunk_ranges, owners, wave_assignment


def _build_runtime_plan(
    spec: PackedBatchAttentionSpec,
    *,
    topology: ParallelTopology,
    config: ContextParallelConfig,
    original_seq_len: int,
) -> tuple[RankRuntimePlan, ...]:
    row_spec, chunk_ranges, owners, wave_assignment = _runtime_plan_assignment(
        spec,
        topology=topology,
        config=config,
    )
    cp_size = max(int(topology.cp), 1)
    token_layout_index = _build_runtime_token_layout_index(
        chunk_ranges=chunk_ranges,
        owners=owners,
        cp_size=cp_size,
    )
    return tuple(
        _build_rank_runtime_plan(
            row_spec=row_spec,
            chunk_ranges=chunk_ranges,
            owners=owners,
            wave_assignment=wave_assignment,
            token_layout_index=token_layout_index,
            cp_size=cp_size,
            original_seq_len=original_seq_len,
            target_rank=rank,
            block_size=int(config.block_size),
        )
        for rank in range(cp_size)
    )


def _build_runtime_token_layout_index(
    *,
    chunk_ranges: tuple[TokenRange, ...],
    owners: tuple[int, ...],
    cp_size: int,
) -> TokenLayoutIndex:
    ranges_by_rank: list[list[tuple[int, int, int]]] = [[] for _ in range(cp_size)]
    rank_positions = [0 for _ in range(cp_size)]
    for chunk_range, owner in zip(chunk_ranges, owners, strict=True):
        rank = int(owner)
        position = rank_positions[rank]
        ranges_by_rank[rank].append(
            (int(chunk_range.start), int(chunk_range.end), position)
        )
        rank_positions[rank] += int(chunk_range.size())
    return TokenLayoutIndex(
        ownership_ranges_by_rank=tuple(tuple(ranges) for ranges in ranges_by_rank),
        token_counts_by_rank=tuple(rank_positions),
    )


def _row_signature(row_spec: PackedRowAttentionSpec) -> str:
    if row_spec.tree_row is not None:
        payload: dict[str, Any] = {
            "valid_tokens": row_spec.valid_tokens,
            "tree_segments": [
                (
                    int(seg.group_id),
                    int(seg.parent_id),
                    int(seg.start),
                    int(seg.end),
                    int(seg.family_index),
                )
                for seg in row_spec.tree_row.segments
            ],
        }
        return json.dumps(payload, sort_keys=True)
    payload = {
        "valid_tokens": row_spec.valid_tokens,
        "slices": [_attn_slice_payload(slice_) for slice_ in row_spec.slices],
    }
    return json.dumps(payload, sort_keys=True)


def _runtime_plan_cache_key(
    spec: PackedBatchAttentionSpec,
    *,
    topology: ParallelTopology,
    config: ContextParallelConfig,
    original_seq_len: int,
) -> str:
    return _json_cache_key(
        {
            "topology": _dataclass_payload(topology),
            "config": _dataclass_payload(config),
            "row_signatures": tuple(_row_signature(row) for row in spec.rows),
            "original_seq_len": int(original_seq_len),
        }
    )


def _dataclass_payload(value: Any) -> dict[str, Any]:
    return {
        key: (item.model_dump(mode="json") if isinstance(item, BaseModel) else item)
        for key, item in value.__dict__.items()
    }


def _attn_slice_payload(slice_: AttnSlice) -> dict[str, Any]:
    return {
        "q_range": _dataclass_payload(slice_.q_range),
        "k_range": _dataclass_payload(slice_.k_range),
        "mask_kind": slice_.mask_kind.value,
        "row_index": slice_.row_index,
        "family_index": slice_.family_index,
    }


def _range_key(range_: TokenRange) -> tuple[int, int]:
    return (int(range_.start), int(range_.end))


def _set_stage_token_indices(
    *,
    target_indices: torch.Tensor,
    stage_range: TokenRange,
    source_range: TokenRange,
    source_indices: torch.Tensor,
) -> None:
    if stage_range.size() != source_range.size():
        raise RuntimeError(
            "Stage-local and packed-sequence token ranges must have matched sizes, got "
            f"{stage_range} vs {source_range}"
        )

    current_indices = target_indices[stage_range.start : stage_range.end]
    if not bool(
        torch.logical_or(current_indices == -1, current_indices == source_indices)
        .all()
        .item()
    ):
        mismatch = torch.nonzero(
            torch.logical_not(
                torch.logical_or(
                    current_indices == -1, current_indices == source_indices
                )
            ),
            as_tuple=False,
        ).flatten()
        mismatch_offset = int(mismatch[0].item())
        mismatch_index = int(stage_range.start) + mismatch_offset
        raise RuntimeError(
            "Stage mask token index mismatch at stage index "
            f"{mismatch_index}: {int(current_indices[mismatch_offset].item())} vs "
            f"{int(source_indices[mismatch_offset].item())}"
        )
    current_indices.copy_(source_indices)


def _resolve_stage_mask_kind(
    *,
    mask_kind: AttnMaskKind,
    q_piece: TokenRange,
    k_piece: TokenRange,
) -> AttnMaskKind | None:
    if mask_kind is AttnMaskKind.FULL:
        return AttnMaskKind.FULL
    if k_piece.start >= q_piece.end:
        return None
    if k_piece.end <= q_piece.start:
        return AttnMaskKind.FULL
    return AttnMaskKind.CAUSAL


def _merge_ranges(ranges: list[TokenRange]) -> tuple[TokenRange, ...]:
    if not ranges:
        return tuple()
    sorted_ranges = sorted(ranges, key=lambda range_: (range_.start, range_.end))
    merged: list[TokenRange] = [sorted_ranges[0]]
    for range_ in sorted_ranges[1:]:
        last = merged[-1]
        if range_.start <= last.end:
            merged[-1] = TokenRange(start=last.start, end=max(last.end, range_.end))
            continue
        merged.append(range_)
    return tuple(merged)


def _remap_subrange(
    subrange: TokenRange,
    merged_ranges: tuple[TokenRange, ...],
) -> TokenRange:
    stage_offset = 0
    for merged_range in merged_ranges:
        if subrange.start >= merged_range.start and subrange.end <= merged_range.end:
            return TokenRange(
                start=stage_offset + subrange.start - merged_range.start,
                end=stage_offset + subrange.end - merged_range.start,
            )
        stage_offset += merged_range.size()
    raise RuntimeError(
        "Failed to remap subrange into merged ranges: "
        f"subrange={subrange}, merged_ranges={merged_ranges}"
    )


def _tensor_sha1(tensor: torch.Tensor) -> str:
    cpu_tensor = tensor.detach().contiguous().to(device="cpu", dtype=torch.int64)
    return hashlib.sha1(cpu_tensor.numpy().tobytes()).hexdigest()


def _exact_mask_metadata_cache_key(
    *,
    q_token_indices: torch.Tensor,
    k_token_indices: torch.Tensor,
) -> str:
    return json.dumps(
        {
            "q_token_indices_sha1": _tensor_sha1(q_token_indices),
            "k_token_indices_sha1": _tensor_sha1(k_token_indices),
            "q_len": int(q_token_indices.numel()),
            "k_len": int(k_token_indices.numel()),
        },
        sort_keys=True,
    )


def _build_token_uids(
    spec: PackedBatchAttentionSpec,
    *,
    seq_len: int,
) -> torch.Tensor:
    tensor = torch.full((len(spec.rows), seq_len), fill_value=-1, dtype=torch.int64)
    cursor = 0
    for row_index, row_spec in enumerate(spec.rows):
        if row_spec.valid_tokens <= 0:
            continue
        tensor[row_index, : row_spec.valid_tokens] = torch.arange(
            cursor,
            cursor + row_spec.valid_tokens,
            dtype=torch.int64,
        )
        cursor += row_spec.valid_tokens
    return tensor


def _to_target_device(
    tensor: torch.Tensor,
    target_device: torch.device | None,
) -> torch.Tensor:
    """Move dispatched local tensors without adding host-side device reads."""
    if target_device is None or tensor.device == target_device:
        return tensor
    return tensor.to(device=target_device, non_blocking=True)


def _dispatch_tensor(
    tensor: torch.Tensor,
    *,
    rank_plan: RankRuntimePlan,
    pad_value: int | float | bool,
    pad_multiple: int = 1,
    dispatch_meta_cache: (
        dict[
            tuple[tuple[tuple[int, int], ...], int, str, int | None],
            tuple[torch.Tensor, torch.Tensor],
        ]
        | None
    ) = None,
) -> torch.Tensor:
    """Gather local rows without branching on CUDA tensor values.

    The old `bool(valid_mask.all())` branch synchronized whenever dispatch ran
    on CUDA. Use the rank plan's Python length metadata to decide whether a pad
    mask is needed.
    """
    if tensor.ndim == 3:
        if int(tensor.shape[1]) != 1:
            raise RuntimeError(
                "ART context parallel dispatch expects exactly one packed sequence, "
                f"got tensor batch={int(tensor.shape[1])} for shape {tuple(tensor.shape)}."
            )
    elif tensor.ndim == 2:
        if int(tensor.shape[0]) != 1:
            raise RuntimeError(
                "ART context parallel dispatch expects exactly one packed sequence, "
                f"got tensor batch={int(tensor.shape[0])}."
            )
    else:
        raise RuntimeError(
            "_dispatch_tensor expected a rank-2 or rank-3 tensor, "
            f"got shape {tuple(tensor.shape)}"
        )
    if len(rank_plan.local_valid_lengths) != 1:
        raise RuntimeError(
            "ART context parallel dispatch expects exactly one packed local sequence length, "
            f"got local_valid_lengths={len(rank_plan.local_valid_lengths)}."
        )
    max_local_len = max(int(rank_plan.local_valid_lengths[0]), 1)
    if pad_multiple > 1 and max_local_len % pad_multiple != 0:
        max_local_len = (
            (max_local_len + pad_multiple - 1) // pad_multiple
        ) * pad_multiple
    gather_index, valid_mask = _dispatch_meta(
        rank_plan=rank_plan,
        max_local_len=max_local_len,
        device=tensor.device,
        dispatch_meta_cache=dispatch_meta_cache,
    )
    if tensor.ndim == 3:
        leading = int(tensor.shape[0])
        gather_index_3d = gather_index.unsqueeze(0).expand(leading, -1, -1)
        output = torch.gather(tensor, dim=2, index=gather_index_3d)
        if int(rank_plan.local_valid_lengths[0]) < max_local_len:
            output = output.masked_fill(~valid_mask.unsqueeze(0), pad_value)
        return output
    output = torch.gather(tensor, dim=1, index=gather_index)
    if int(rank_plan.local_valid_lengths[0]) < max_local_len:
        output = output.masked_fill(~valid_mask, pad_value)
    return output


def _dispatch_meta(
    *,
    rank_plan: RankRuntimePlan,
    max_local_len: int,
    device: torch.device,
    dispatch_meta_cache: (
        dict[
            tuple[tuple[tuple[int, int], ...], int, str, int | None],
            tuple[torch.Tensor, torch.Tensor],
        ]
        | None
    ) = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    owner_ranges = tuple(
        range_
        for range_ in rank_plan.local_row_ranges
        if isinstance(range_, TokenRange) and range_.size() > 0
    )
    key = (
        tuple((range_.start, range_.end) for range_ in owner_ranges),
        max_local_len,
        device.type,
        device.index,
    )
    if dispatch_meta_cache is not None:
        cached = dispatch_meta_cache.get(key)
        if cached is not None:
            return cached

    flat_indices_parts = [
        torch.arange(range_.start, range_.end, device=device, dtype=torch.int64)
        for range_ in owner_ranges
    ]
    flat_indices = (
        torch.cat(flat_indices_parts, dim=0)
        if flat_indices_parts
        else torch.empty((0,), device=device, dtype=torch.int64)
    )
    valid_count = int(flat_indices.numel())
    if valid_count < max_local_len:
        gather_index = torch.zeros((max_local_len,), device=device, dtype=torch.int64)
        if valid_count > 0:
            gather_index[:valid_count] = flat_indices
    else:
        gather_index = flat_indices[:max_local_len].contiguous()
    valid_mask = torch.zeros((max_local_len,), device=device, dtype=torch.bool)
    if valid_count > 0:
        valid_mask[: min(valid_count, max_local_len)] = True
    gather_index = gather_index.unsqueeze(0)
    valid_mask = valid_mask.unsqueeze(0)
    cached = (gather_index, valid_mask)
    if dispatch_meta_cache is not None:
        dispatch_meta_cache[key] = cached
    return cached
