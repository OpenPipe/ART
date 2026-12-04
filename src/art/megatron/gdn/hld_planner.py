"""Iterative Heavy-Path Decomposition (HLD) planner for GDN prefix trees.

Decomposes any prefix tree of depth ``D > 2`` and ``L`` leaves into disjoint
heavy-path super-segments in ``O(S)`` time with zero recursion, collapsing
``O(D)`` serial GDN depth epochs into at most ``floor(log2(L)) + 1`` HLD epochs
(and **exactly 2 epochs** for any depth-``D`` multi-turn agentic comb).

At every 64-token chunk boundary where light children branch off a heavy spine,
the spine emits exact FP32 recurrent snapshots (via fused ``fla_hld_kernels``)
and raw causal-conv tails (``qkv[b - tail : b]``) for downstream epochs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, NamedTuple

import torch

if TYPE_CHECKING:
    from art.megatron.context_parallel.layout_index import TokenLayoutIndex

    from .gdn_prefix_tree import (
        GdnGlobalExecutionDecision,
        GdnPackedExecutionSpec,
        GdnPlannerConfig,
        GdnSegmentBucketPlan,
        GdnSegmentSpec,
        GdnStateExchangePlan,
        _AttentionLayoutIndex,
    )

FLA_CHUNK_SIZE = 64
_STANDALONE_GPT_MODULE: Any | None = None


def _gpt() -> Any:
    if _STANDALONE_GPT_MODULE is not None:
        return _STANDALONE_GPT_MODULE
    from . import gdn_prefix_tree

    return gdn_prefix_tree


@dataclass(frozen=True)
class GdnBucketSnapshotPlan:
    """Chunk-boundary recurrent & conv snapshot metadata for an HLD bucket."""

    snapshot_family_indices: tuple[int, ...]
    snapshot_slot_by_chunk: torch.Tensor
    final_snapshot_slot_by_seq: torch.Tensor | None
    conv_snapshot_token_ends: torch.Tensor
    active_on_any_rank: bool = True

    @property
    def snapshot_count(self) -> int:
        return len(self.snapshot_family_indices)


@dataclass(frozen=True)
class GdnHldSnapshotSpec:
    """One 64-token aligned interior snapshot point along an HLD heavy path."""

    state_id: int
    token_offset: int


@dataclass(frozen=True)
class GdnHldPathSpec:
    """One heavy-path super-segment formed by iterative HLD over a prefix tree."""

    path_index: int
    epoch: int
    row_index: int
    nodes: tuple[GdnSegmentSpec, ...]
    parent_state_id: int
    final_state_id: int
    has_final_children: bool
    snapshots: tuple[GdnHldSnapshotSpec, ...] = ()
    replay_positions: tuple[int, ...] = ()

    @property
    def own_length(self) -> int:
        return sum(node.length for node in self.nodes)

    @property
    def length(self) -> int:
        return len(self.replay_positions) + self.own_length


@dataclass(frozen=True)
class GdnHldGlobalPlan:
    """All-rank Heavy-Path Decomposition assignment without device tensors."""

    epoch_count: int
    paths: tuple[GdnHldPathSpec, ...]
    owner_by_path: tuple[int, ...]
    chained_paths: tuple[bool, ...]
    rank_gdn_spans_by_path: tuple[tuple[tuple[int, int], ...], ...]
    local_paths_by_rank_epoch: tuple[tuple[tuple[int, ...], ...], ...]
    chain_paths_by_epoch: tuple[tuple[int, ...], ...]
    state_owner_by_id: dict[int, int]
    broadcast_state_ids: frozenset[int]


class _HldChainSearchDecision(NamedTuple):
    chain_path_indices: frozenset[int]
    score: float


class _HldChainCandidateInfo(NamedTuple):
    rank_lengths: tuple[int, ...]
    rank_spans: tuple[tuple[tuple[int, int], ...], ...]
    cross_rank_tokens: int


class _HldPathDagMetadata(NamedTuple):
    epoch_count: int
    parent_path_by_path: tuple[int, ...]
    child_paths_by_path: tuple[tuple[int, ...], ...]
    root_paths: tuple[int, ...]
    subtree_tokens: tuple[int, ...]
    subtree_paths: tuple[tuple[int, ...], ...]
    subtree_attention_counts: tuple[tuple[int, ...], ...]
    path_lengths: tuple[int, ...]
    path_epochs: tuple[int, ...]
    path_attention_counts: tuple[tuple[int, ...], ...]


def move_snapshot_plan_to_device(
    snapshot_plan: GdnBucketSnapshotPlan | None,
    device: torch.device | str,
) -> GdnBucketSnapshotPlan | None:
    """Move all tensor buffers inside a bucket snapshot plan to ``device``."""
    if snapshot_plan is None:
        return None
    target = torch.device(device)
    if target.type == "cpu":
        return snapshot_plan
    return replace(
        snapshot_plan,
        snapshot_slot_by_chunk=snapshot_plan.snapshot_slot_by_chunk.to(device=target),
        final_snapshot_slot_by_seq=(
            snapshot_plan.final_snapshot_slot_by_seq.to(device=target)
            if snapshot_plan.final_snapshot_slot_by_seq is not None
            else None
        ),
        conv_snapshot_token_ends=snapshot_plan.conv_snapshot_token_ends.to(
            device=target
        ),
    )


def decompose_gdn_prefix_tree_hld(
    spec: GdnPackedExecutionSpec,
    *,
    allow_unaligned_replay: bool,
) -> tuple[GdnHldPathSpec, ...]:
    """Iteratively decompose a GDN prefix forest via Heavy-Path Decomposition.

    Runs in ``O(S)`` with zero Python recursion (safe at arbitrary depth ``D``).
    At every internal node, the heavy child maximizes
    ``(subtree_leaves, subtree_height, subtree_tokens, -child_index)``:

    - Guarantees every root-to-leaf path crosses at most ``floor(log2(L))`` light
      edges, so total HLD epochs are ``<= floor(log2(L)) + 1`` (and **2** for any
      depth-``D`` comb).
    - When a branching split lands on a 64-token chunk boundary (always true for
      canonical CP > 1 trees), an exact FP32 chunk-boundary snapshot is scheduled
      with zero token replay.
    - When a branching split is unaligned:
      - If ``allow_unaligned_replay`` is True (``CP == 1``), snapshots at the
        preceding 64-token floor and replays the ``< 64`` tail tokens on light
        children with ``output_mask=False``, keeping the 2-epoch comb bound even
        on unaligned ``CP == 1`` trees.
      - If ``allow_unaligned_replay`` is False (``CP > 1``), terminates the path
        cleanly at the unaligned split and emits its exact final state ``ht``.
    """
    node_count = len(spec.tree_segments)
    if node_count == 0:
        return ()

    children_by_node: list[list[int]] = [[] for _ in range(node_count)]
    roots: list[int] = []
    for node_index, parent_index in enumerate(spec.tree_parent_indices):
        if parent_index < 0:
            roots.append(node_index)
        else:
            children_by_node[parent_index].append(node_index)

    # Iterative topological order (parents strictly before children).
    topo: list[int] = []
    stack = list(reversed(roots))
    while stack:
        u = stack.pop()
        topo.append(u)
        for child in reversed(children_by_node[u]):
            stack.append(child)
    if len(topo) != node_count:
        raise ValueError(
            "prefix tree contains unreachable or cyclic nodes: "
            f"visited {len(topo)} of {node_count}"
        )

    # Iterative bottom-up subtree metrics & heavy-child selection.
    subtree_leaves = [0] * node_count
    subtree_height = [0] * node_count
    subtree_tokens = [0] * node_count
    heavy_child = [-1] * node_count
    for u in reversed(topo):
        children = children_by_node[u]
        seg_len = spec.tree_segments[u].length
        if not children:
            subtree_leaves[u] = 1
            subtree_height[u] = 1
            subtree_tokens[u] = seg_len
            continue
        total_leaves = 0
        max_height = 0
        total_tokens = seg_len
        best_child = -1
        best_key: tuple[int, int, int, int] | None = None
        for child in children:
            total_leaves += subtree_leaves[child]
            if subtree_height[child] > max_height:
                max_height = subtree_height[child]
            total_tokens += subtree_tokens[child]
            key = (
                subtree_leaves[child],
                subtree_height[child],
                subtree_tokens[child],
                -child,
            )
            if best_key is None or key > best_key:
                best_key = key
                best_child = child
        subtree_leaves[u] = total_leaves
        subtree_height[u] = max_height + 1
        subtree_tokens[u] = total_tokens
        heavy_child[u] = best_child

    # Iterative epoch-by-epoch heavy-path extraction.
    paths: list[GdnHldPathSpec] = []
    current_heads: list[tuple[int, int, tuple[int, ...]]] = [
        (root, -1, ()) for root in roots
    ]
    epoch = 0
    while current_heads:
        next_heads: list[tuple[int, int, tuple[int, ...]]] = []
        for head_node, parent_state_id, replay_positions in current_heads:
            path_nodes: list[GdnSegmentSpec] = []
            path_snapshots: list[GdnHldSnapshotSpec] = []
            snapshot_state_by_offset: dict[int, int] = {}
            cum_len = len(replay_positions)
            cur = head_node
            has_final_children = False
            while cur >= 0:
                seg = spec.tree_segments[cur]
                path_nodes.append(seg)
                cum_len += seg.length
                hc = heavy_child[cur]
                if hc < 0:
                    break
                children = children_by_node[cur]
                light_children = [c for c in children if c != hc]
                if not light_children:
                    cur = hc
                    continue

                rem = cum_len % FLA_CHUNK_SIZE
                if rem == 0:
                    snap_state_id = snapshot_state_by_offset.get(cum_len)
                    if snap_state_id is None:
                        snap_state_id = seg.family_index
                        snapshot_state_by_offset[cum_len] = snap_state_id
                        path_snapshots.append(
                            GdnHldSnapshotSpec(
                                state_id=snap_state_id,
                                token_offset=cum_len,
                            )
                        )
                    for lc in light_children:
                        next_heads.append((lc, snap_state_id, ()))
                    cur = hc
                    continue

                if allow_unaligned_replay:
                    snap_floor = cum_len - rem
                    if snap_floor > 0:
                        snap_state_id = snapshot_state_by_offset.get(snap_floor)
                        if snap_state_id is None:
                            snap_state_id = seg.family_index
                            snapshot_state_by_offset[snap_floor] = snap_state_id
                            path_snapshots.append(
                                GdnHldSnapshotSpec(
                                    state_id=snap_state_id,
                                    token_offset=snap_floor,
                                )
                            )
                        child_parent_state_id = snap_state_id
                    else:
                        child_parent_state_id = parent_state_id
                    child_replay = _hld_path_tail_positions(
                        replay_positions,
                        path_nodes,
                        rem,
                    )
                    for lc in light_children:
                        next_heads.append((lc, child_parent_state_id, child_replay))
                    cur = hc
                    continue

                # CP > 1 unaligned branching node: stop path cleanly and emit `ht`.
                has_final_children = True
                for child in children:
                    next_heads.append((child, seg.family_index, ()))
                break

            paths.append(
                GdnHldPathSpec(
                    path_index=len(paths),
                    epoch=epoch,
                    row_index=path_nodes[0].row_index,
                    nodes=tuple(path_nodes),
                    parent_state_id=parent_state_id,
                    final_state_id=path_nodes[-1].family_index,
                    has_final_children=has_final_children,
                    snapshots=tuple(path_snapshots),
                    replay_positions=replay_positions,
                )
            )
        current_heads = next_heads
        epoch += 1

    return tuple(paths)


def _hld_path_tail_positions(
    replay_positions: tuple[int, ...],
    path_nodes: Sequence[GdnSegmentSpec],
    count: int,
) -> tuple[int, ...]:
    if count <= 0:
        return ()
    remaining = int(count)
    chunks: list[tuple[int, ...]] = []
    for node in reversed(path_nodes):
        take = min(remaining, node.length)
        chunks.append(tuple(range(node.end - take, node.end)))
        remaining -= take
        if remaining == 0:
            break
    if remaining > 0:
        if remaining > len(replay_positions):
            raise RuntimeError("HLD tail replay exceeded path history")
        chunks.append(replay_positions[len(replay_positions) - remaining :])
    chunks.reverse()
    positions: list[int] = []
    for chunk in chunks:
        positions.extend(chunk)
    return tuple(positions)


def build_gdn_hld_global_execution_decision(
    spec: GdnPackedExecutionSpec,
    *,
    cp_size: int,
    source_layout: TokenLayoutIndex,
    attention_layout_index: _AttentionLayoutIndex,
    segment_attention_counts: dict[tuple[int, int, int], tuple[int, ...]],
    planner_config: GdnPlannerConfig,
    require_epoch_reduction: bool = False,
) -> GdnGlobalExecutionDecision | None:
    """Build all-rank GDN global decision using Heavy-Path Decomposition.

    When ``require_epoch_reduction`` is True, returns ``None`` if HLD does not
    strictly reduce the epoch count below ``max(spec.tree_depths) + 1`` (for
    example, on a perfectly balanced binary tree where ``log2(L) + 1 == D`` or
    an unaligned ``CP > 1`` tree), so the caller keeps the standard depth-by-
    depth schedule with zero overhead.
    """
    gpt = _gpt()
    GdnGlobalExecutionDecision = gpt.GdnGlobalExecutionDecision
    _segment_key = gpt._segment_key

    paths = decompose_gdn_prefix_tree_hld(
        spec,
        allow_unaligned_replay=(cp_size == 1),
    )
    epoch_count = max((p.epoch for p in paths), default=0) + 1
    raw_depth_count = max(spec.tree_depths, default=0) + 1
    if require_epoch_reduction and epoch_count >= raw_depth_count:
        return None
    tree_has_children = [False] * len(spec.tree_segments)
    for parent_index in spec.tree_parent_indices:
        if parent_index >= 0:
            tree_has_children[parent_index] = True

    if cp_size == 1:
        gdn_ranges_rank0: list[tuple[int, int, int]] = []
        cursor = 0
        rank_spans_by_path: list[tuple[tuple[int, int], ...]] = []
        segments_by_epoch: list[list[GdnSegmentSpec]] = [[] for _ in range(epoch_count)]
        local_paths_by_epoch: list[list[int]] = [[] for _ in range(epoch_count)]
        state_owner_by_id: dict[int, int] = {}
        for path in paths:
            path_start = cursor
            for node in path.nodes:
                tok_start = node.row_index * spec.sequence_length + node.start
                gdn_ranges_rank0.append((tok_start, tok_start + node.length, cursor))
                cursor += node.length
                segments_by_epoch[path.epoch].append(node)
            rank_spans_by_path.append(((path_start, path.own_length),))
            local_paths_by_epoch[path.epoch].append(path.path_index)
            for snap in path.snapshots:
                state_owner_by_id[snap.state_id] = 0
            if path.has_final_children:
                state_owner_by_id[path.final_state_id] = 0

        hld_plan = GdnHldGlobalPlan(
            epoch_count=epoch_count,
            paths=paths,
            owner_by_path=(0,) * len(paths),
            chained_paths=(False,) * len(paths),
            rank_gdn_spans_by_path=tuple(rank_spans_by_path),
            local_paths_by_rank_epoch=(
                tuple(tuple(ids) for ids in local_paths_by_epoch),
            ),
            chain_paths_by_epoch=tuple(() for _ in range(epoch_count)),
            state_owner_by_id=state_owner_by_id,
            broadcast_state_ids=frozenset(),
        )
        ranges_by_pos = (tuple(gdn_ranges_rank0),)
        ranges_by_src = (tuple(sorted(gdn_ranges_rank0)),)
        return GdnGlobalExecutionDecision(
            cp_size=1,
            source_layout=source_layout,
            depth_count=epoch_count,
            gdn_token_counts_by_rank=(cursor,),
            owner_by_node=(0,) * len(spec.tree_segments),
            chained_nodes=(False,) * len(spec.tree_segments),
            tree_has_children=tuple(tree_has_children),
            gdn_ranges_by_rank_by_position=ranges_by_pos,
            gdn_ranges_by_rank_by_source=ranges_by_src,
            segments_by_rank_depth=(tuple(tuple(segs) for segs in segments_by_epoch),),
            chain_segments_by_depth=tuple(() for _ in range(epoch_count)),
            cross_rank_token_count=0,
            hld_plan=hld_plan,
        )

    # CP > 1: run Path-DAG chain selection and rank placement.
    path_attention_counts = tuple(
        tuple(
            sum(
                segment_attention_counts[_segment_key(node)][rank]
                for node in path.nodes
            )
            for rank in range(cp_size)
        )
        for path in paths
    )
    dag_meta = _build_hld_path_dag_metadata(
        paths,
        epoch_count=epoch_count,
        path_attention_counts=path_attention_counts,
    )
    chain_candidates: dict[int, _HldChainCandidateInfo] = {}
    for path in paths:
        if _can_chain_hld_path(path, cp_size=cp_size):
            chain_candidates[path.path_index] = _chain_hld_path_shards(
                path,
                spec,
                cp_size=cp_size,
                attention_layout_index=attention_layout_index,
            )

    selected_chain_paths = _select_hld_chain_path_indices(
        spec,
        paths,
        dag_meta=dag_meta,
        chain_candidates=chain_candidates,
        cp_size=cp_size,
        planner_config=planner_config,
    )

    return _materialize_hld_global_decision_cp(
        spec,
        paths=paths,
        dag_meta=dag_meta,
        chain_candidates=chain_candidates,
        selected_chain_paths=selected_chain_paths,
        tree_has_children=tuple(tree_has_children),
        cp_size=cp_size,
        source_layout=source_layout,
        planner_config=planner_config,
    )


def _can_chain_hld_path(path: GdnHldPathSpec, *, cp_size: int) -> bool:
    return path.own_length >= cp_size and path.own_length // FLA_CHUNK_SIZE >= cp_size


def _build_hld_path_dag_metadata(
    paths: tuple[GdnHldPathSpec, ...],
    *,
    epoch_count: int,
    path_attention_counts: tuple[tuple[int, ...], ...],
) -> _HldPathDagMetadata:
    producer_by_state: dict[int, int] = {}
    for path in paths:
        for snap in path.snapshots:
            producer_by_state[snap.state_id] = path.path_index
        if path.has_final_children:
            producer_by_state[path.final_state_id] = path.path_index

    path_count = len(paths)
    parent_path_by_path = [-1] * path_count
    child_paths_by_path: list[list[int]] = [[] for _ in range(path_count)]
    root_paths: list[int] = []
    for path in paths:
        if path.parent_state_id < 0:
            root_paths.append(path.path_index)
        else:
            parent_p = producer_by_state[path.parent_state_id]
            parent_path_by_path[path.path_index] = parent_p
            child_paths_by_path[parent_p].append(path.path_index)

    path_lengths = tuple(path.own_length for path in paths)
    path_epochs = tuple(path.epoch for path in paths)
    subtree_tokens = list(path_lengths)
    subtree_paths: list[tuple[int, ...]] = [(i,) for i in range(path_count)]
    subtree_attention = [tuple(counts) for counts in path_attention_counts]

    # Paths are emitted epoch-by-epoch (parents strictly before children).
    for path_idx in reversed(range(path_count)):
        for child_idx in child_paths_by_path[path_idx]:
            subtree_tokens[path_idx] += subtree_tokens[child_idx]
            subtree_paths[path_idx] = (
                *subtree_paths[path_idx],
                *subtree_paths[child_idx],
            )
            subtree_attention[path_idx] = tuple(
                a + b
                for a, b in zip(
                    subtree_attention[path_idx],
                    subtree_attention[child_idx],
                    strict=True,
                )
            )

    return _HldPathDagMetadata(
        epoch_count=epoch_count,
        parent_path_by_path=tuple(parent_path_by_path),
        child_paths_by_path=tuple(tuple(c) for c in child_paths_by_path),
        root_paths=tuple(root_paths),
        subtree_tokens=tuple(subtree_tokens),
        subtree_paths=tuple(subtree_paths),
        subtree_attention_counts=tuple(subtree_attention),
        path_lengths=path_lengths,
        path_epochs=path_epochs,
        path_attention_counts=path_attention_counts,
    )


def _merged_path_token_spans(
    path: GdnHldPathSpec,
    sequence_length: int,
) -> tuple[tuple[int, int], ...]:
    merged: list[tuple[int, int]] = []
    for node in path.nodes:
        start = node.row_index * sequence_length + node.start
        end = start + node.length
        if merged and merged[-1][1] == start:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return tuple(merged)


def _slice_spans_into_shards(
    spans: Sequence[tuple[int, int]],
    shard_lengths: Sequence[int],
) -> tuple[tuple[tuple[int, int], ...], ...]:
    result: list[tuple[tuple[int, int], ...]] = []
    span_idx = 0
    span_cursor = spans[0][0] if spans else 0
    for shard_len in shard_lengths:
        remaining = int(shard_len)
        pieces: list[tuple[int, int]] = []
        while remaining > 0:
            span_start, span_end = spans[span_idx]
            del span_start
            avail = span_end - span_cursor
            take = min(remaining, avail)
            pieces.append((span_cursor, span_cursor + take))
            span_cursor += take
            remaining -= take
            if span_cursor == span_end:
                span_idx += 1
                if span_idx < len(spans):
                    span_cursor = spans[span_idx][0]
        result.append(tuple(pieces))
    return tuple(result)


def _chain_hld_path_shards(
    path: GdnHldPathSpec,
    spec: GdnPackedExecutionSpec,
    *,
    cp_size: int,
    attention_layout_index: _AttentionLayoutIndex,
) -> _HldChainCandidateInfo:
    gpt = _gpt()
    _attention_contiguous_chain_shards = gpt._attention_contiguous_chain_shards
    _fla_aligned_chain_shard_lengths = gpt._fla_aligned_chain_shard_lengths
    _range_overlap_count = gpt._range_overlap_count

    merged_spans = _merged_path_token_spans(path, spec.sequence_length)
    if len(merged_spans) == 1:
        contiguous_shards = _attention_contiguous_chain_shards(
            merged_spans[0][0],
            path.own_length,
            cp_size=cp_size,
            attention_layout_index=attention_layout_index,
        )
        if contiguous_shards is not None:
            return _HldChainCandidateInfo(
                rank_lengths=tuple(len(shard) for shard in contiguous_shards),
                rank_spans=tuple(
                    ((shard.start, shard.stop),) for shard in contiguous_shards
                ),
                cross_rank_tokens=0,
            )

    shard_lengths = _fla_aligned_chain_shard_lengths(path.own_length, cp_size=cp_size)
    rank_spans = _slice_spans_into_shards(merged_spans, shard_lengths)
    cross_rank_tokens = 0
    for rank, (shard_len, pieces) in enumerate(
        zip(shard_lengths, rank_spans, strict=True)
    ):
        owned = sum(
            _range_overlap_count(
                start,
                end,
                attention_layout_index.token_ranges_by_rank[rank],
                attention_layout_index.token_range_ends_by_rank[rank],
            )
            for start, end in pieces
        )
        cross_rank_tokens += shard_len - owned
    return _HldChainCandidateInfo(
        rank_lengths=shard_lengths,
        rank_spans=rank_spans,
        cross_rank_tokens=cross_rank_tokens,
    )


def _snapshot_owner_rank_in_chain(
    token_offset: int,
    rank_lengths: tuple[int, ...],
) -> int:
    cursor = 0
    for rank, shard_len in enumerate(rank_lengths):
        next_cursor = cursor + shard_len
        if cursor < token_offset <= next_cursor:
            return rank
        cursor = next_cursor
    raise RuntimeError(
        f"HLD snapshot offset {token_offset} fell outside chained shard lengths {rank_lengths}"
    )


def _best_hld_search_owner(
    segment_length: int,
    on_rank_tokens: tuple[int, ...],
    rank_loads: list[int],
    *,
    preferred_rank: int | None,
    target_rank_load: float,
    planner_config: GdnPlannerConfig,
) -> int:
    gpt = _gpt()
    _least_loaded_rank = gpt._least_loaded_rank
    _predict_layout_exchange_runtime_ms = gpt._predict_layout_exchange_runtime_ms
    _predict_parent_state_exchange_runtime_ms = (
        gpt._predict_parent_state_exchange_runtime_ms
    )

    # Co-locating a light branch on its parent snapshot's rank avoids both the
    # per-GDN-layer `(conv + rec)` state transfer (fwd + bwd) and the associated
    # NCCL all-to-all collective barrier, without sacrificing rank load balance.
    remote_parent_state_ms = (
        max(
            _predict_parent_state_exchange_runtime_ms(1, planner_config),
            (2.0 * planner_config.runtime_parent_state_bytes_per_exchange)
            / max(1.0, planner_config.runtime_layout_bandwidth_bytes_per_ms),
        )
        + 0.05
    )

    best: tuple[float, float, int, int, int, int] | None = None
    for rank, tokens in enumerate(on_rank_tokens):
        projected_loads = list(rank_loads)
        projected_loads[rank] += segment_length
        # By pigeonhole principle, the final makespan across ranks is at least
        # `target_rank_load`. Flooring the projected max load by `target_rank_load`
        # prevents sequential greedy assignment from unnecessarily spraying early
        # parent-local leaves to remote ranks before those ranks receive their own
        # parent-local leaves, while still spilling immediately once a rank reaches
        # its fair share.
        effective_max_load = max(target_rank_load, float(max(projected_loads)))
        rank_runtime_ms = (
            effective_max_load / planner_config.runtime_local_recurrent_tokens_per_ms
        )
        cross_rank_tokens = segment_length - int(tokens)
        exchange_runtime_ms = _predict_layout_exchange_runtime_ms(
            cross_rank_tokens,
            planner_config,
        )
        parent_miss = 0 if (preferred_rank is None or rank == preferred_rank) else 1
        parent_state_ms = remote_parent_state_ms if parent_miss else 0.0
        candidate = (
            rank_runtime_ms + exchange_runtime_ms + parent_state_ms,
            exchange_runtime_ms + parent_state_ms,
            cross_rank_tokens,
            -int(tokens),
            parent_miss,
            rank,
        )
        if best is None or candidate < best:
            best = candidate
    if best is None:
        return _least_loaded_rank(rank_loads)
    return best[-1]


def _score_hld_chain_paths(
    spec: GdnPackedExecutionSpec,
    paths: tuple[GdnHldPathSpec, ...],
    *,
    dag_meta: _HldPathDagMetadata,
    chain_candidates: dict[int, _HldChainCandidateInfo],
    chain_path_indices: frozenset[int],
    cp_size: int,
    planner_config: GdnPlannerConfig,
) -> float:
    gpt = _gpt()
    _estimate_chain_runtime_from_counts = gpt._estimate_chain_runtime_from_counts
    _estimate_local_runtime_from_lengths = gpt._estimate_local_runtime_from_lengths
    _predict_gdn_plan_runtime_ms = gpt._predict_gdn_plan_runtime_ms

    path_count = len(paths)
    chain_flags = [i in chain_path_indices for i in range(path_count)]
    subtree_has_chain = list(chain_flags)
    for i in reversed(range(path_count)):
        if not subtree_has_chain[i]:
            subtree_has_chain[i] = any(
                subtree_has_chain[c] for c in dag_meta.child_paths_by_path[i]
            )

    rank_loads = [0] * cp_size
    owner_by_path = [-1] * path_count
    state_owner_by_id: dict[int, int] = {}
    broadcast_states: set[int] = set()
    local_lengths_by_rank_epoch: list[list[list[int]]] = [
        [[] for _ in range(dag_meta.epoch_count)] for _ in range(cp_size)
    ]
    chain_rank_counts_by_epoch: list[list[tuple[int, ...]]] = [
        [] for _ in range(dag_meta.epoch_count)
    ]
    cross_rank_token_count = 0
    target_rank_load = spec.real_token_count / max(1, cp_size)
    max_local_group_tokens = max(1, int(target_rank_load))

    stack = list(reversed(dag_meta.root_paths))
    while stack:
        path_idx = stack.pop()
        path = paths[path_idx]
        if chain_flags[path_idx]:
            info = chain_candidates[path_idx]
            chain_rank_counts_by_epoch[path.epoch].append(info.rank_lengths)
            cross_rank_token_count += info.cross_rank_tokens
            for rank, count in enumerate(info.rank_lengths):
                rank_loads[rank] += count
            for snap in path.snapshots:
                state_owner_by_id[snap.state_id] = _snapshot_owner_rank_in_chain(
                    snap.token_offset, info.rank_lengths
                )
            if path.has_final_children:
                broadcast_states.add(path.final_state_id)
            stack.extend(reversed(dag_meta.child_paths_by_path[path_idx]))
            continue

        preferred = (
            state_owner_by_id.get(path.parent_state_id)
            if path.parent_state_id >= 0
            else None
        )
        if (
            not subtree_has_chain[path_idx]
            and dag_meta.subtree_tokens[path_idx] <= max_local_group_tokens
        ):
            owner = _best_hld_search_owner(
                dag_meta.subtree_tokens[path_idx],
                dag_meta.subtree_attention_counts[path_idx],
                rank_loads,
                preferred_rank=preferred,
                target_rank_load=target_rank_load,
                planner_config=planner_config,
            )
            rank_loads[owner] += dag_meta.subtree_tokens[path_idx]
            cross_rank_token_count += (
                dag_meta.subtree_tokens[path_idx]
                - dag_meta.subtree_attention_counts[path_idx][owner]
            )
            for member_idx in dag_meta.subtree_paths[path_idx]:
                member = paths[member_idx]
                owner_by_path[member_idx] = owner
                local_lengths_by_rank_epoch[owner][member.epoch].append(
                    member.own_length
                )
                for snap in member.snapshots:
                    state_owner_by_id[snap.state_id] = owner
                if member.has_final_children:
                    state_owner_by_id[member.final_state_id] = owner
            continue

        owner = _best_hld_search_owner(
            path.own_length,
            dag_meta.path_attention_counts[path_idx],
            rank_loads,
            preferred_rank=preferred,
            target_rank_load=target_rank_load,
            planner_config=planner_config,
        )
        rank_loads[owner] += path.own_length
        cross_rank_token_count += (
            path.own_length - dag_meta.path_attention_counts[path_idx][owner]
        )
        owner_by_path[path_idx] = owner
        local_lengths_by_rank_epoch[owner][path.epoch].append(path.own_length)
        for snap in path.snapshots:
            state_owner_by_id[snap.state_id] = owner
        if path.has_final_children:
            state_owner_by_id[path.final_state_id] = owner
        stack.extend(reversed(dag_meta.child_paths_by_path[path_idx]))

    exchanges_by_epoch = [0] * dag_meta.epoch_count
    for path in paths:
        parent_state = path.parent_state_id
        if parent_state < 0 or parent_state in broadcast_states:
            continue
        src_rank = state_owner_by_id[parent_state]
        if chain_flags[path.path_index] or owner_by_path[path.path_index] != src_rank:
            exchanges_by_epoch[path.epoch] += 1

    local_runtime = _estimate_local_runtime_from_lengths(
        tuple(
            tuple(tuple(epoch_lens) for epoch_lens in rank_epochs)
            for rank_epochs in local_lengths_by_rank_epoch
        )
    )
    chain_runtime = _estimate_chain_runtime_from_counts(
        tuple(tuple(epoch_counts) for epoch_counts in chain_rank_counts_by_epoch),
        cp_size=cp_size,
    )
    return _predict_gdn_plan_runtime_ms(
        local_runtime,
        chain_runtime,
        cross_rank_token_count=cross_rank_token_count,
        parent_state_exchange_count=sum(exchanges_by_epoch),
        planner_config=planner_config,
        rank_token_counts=tuple(rank_loads),
        parent_state_exchanges_by_depth=tuple(exchanges_by_epoch),
    )


def _select_hld_chain_path_indices(
    spec: GdnPackedExecutionSpec,
    paths: tuple[GdnHldPathSpec, ...],
    *,
    dag_meta: _HldPathDagMetadata,
    chain_candidates: dict[int, _HldChainCandidateInfo],
    cp_size: int,
    planner_config: GdnPlannerConfig,
) -> frozenset[int]:
    if not chain_candidates:
        return frozenset()

    score_cache: dict[frozenset[int], _HldChainSearchDecision] = {}

    def decision_for(selected: frozenset[int]) -> _HldChainSearchDecision:
        cached = score_cache.get(selected)
        if cached is not None:
            return cached
        score = _score_hld_chain_paths(
            spec,
            paths,
            dag_meta=dag_meta,
            chain_candidates=chain_candidates,
            chain_path_indices=selected,
            cp_size=cp_size,
            planner_config=planner_config,
        )
        decision = _HldChainSearchDecision(chain_path_indices=selected, score=score)
        score_cache[selected] = decision
        return decision

    def best_decisions(
        decisions: Sequence[_HldChainSearchDecision], limit: int
    ) -> tuple[_HldChainSearchDecision, ...]:
        return tuple(
            sorted(
                decisions,
                key=lambda d: (
                    d.score,
                    len(d.chain_path_indices),
                    tuple(sorted(d.chain_path_indices)),
                ),
            )[: max(1, limit)]
        )

    legal_indices = frozenset(chain_candidates.keys())
    epoch0_indices = frozenset(i for i in legal_indices if paths[i].epoch == 0)
    non_epoch0_indices = legal_indices - epoch0_indices

    best = decision_for(frozenset())
    all_chain = decision_for(legal_indices)
    if best.score - all_chain.score > planner_config.cp_chain_min_runtime_delta_ms:
        best = all_chain
    seeds = [decision_for(frozenset()), all_chain]
    if epoch0_indices and epoch0_indices != legal_indices:
        epoch0_dec = decision_for(epoch0_indices)
        seeds.append(epoch0_dec)
        if best.score - epoch0_dec.score > planner_config.cp_chain_min_runtime_delta_ms:
            best = epoch0_dec
    beam = best_decisions(seeds, limit=planner_config.cp_chain_beam_width)

    # Bounded priority-ordered candidate groups.
    groups: list[frozenset[int]] = []
    for grp in (legal_indices, epoch0_indices, non_epoch0_indices):
        if grp and grp not in groups:
            groups.append(grp)
    ranked_singletons = sorted(
        legal_indices,
        key=lambda idx: (
            paths[idx].own_length - max(chain_candidates[idx].rank_lengths, default=0),
            paths[idx].own_length,
            max(dag_meta.path_attention_counts[idx], default=0),
            -idx,
        ),
        reverse=True,
    )
    for idx in ranked_singletons:
        grp = frozenset((idx,))
        if grp not in groups:
            groups.append(grp)
        if len(groups) >= planner_config.cp_chain_beam_candidate_limit:
            break
    candidate_groups = tuple(
        groups[: max(1, planner_config.cp_chain_beam_candidate_limit)]
    )

    stale_steps = 0
    for _ in range(max(0, planner_config.cp_chain_beam_max_steps)):
        if not candidate_groups:
            break
        expanded: dict[frozenset[int], _HldChainSearchDecision] = {}
        for decision in beam:
            neighbors: list[_HldChainSearchDecision] = []
            selected_groups: list[frozenset[int]] = []
            for grp in candidate_groups:
                if grp and not grp.issubset(decision.chain_path_indices):
                    selected_groups.append(grp)
                    if (
                        len(selected_groups)
                        >= planner_config.cp_chain_beam_branch_factor
                    ):
                        break
            if len(selected_groups) < planner_config.cp_chain_beam_branch_factor:
                for grp in reversed(candidate_groups):
                    if (
                        grp
                        and grp.intersection(decision.chain_path_indices)
                        and grp not in selected_groups
                    ):
                        selected_groups.append(grp)
                        if (
                            len(selected_groups)
                            >= planner_config.cp_chain_beam_branch_factor
                        ):
                            break
            for grp in selected_groups:
                next_set = (
                    decision.chain_path_indices - grp
                    if grp.issubset(decision.chain_path_indices)
                    else decision.chain_path_indices | grp
                )
                neighbors.append(decision_for(frozenset(next_set)))
            for neighbor in best_decisions(
                neighbors, limit=planner_config.cp_chain_beam_branch_factor
            ):
                expanded[neighbor.chain_path_indices] = neighbor
        if not expanded:
            break
        beam = best_decisions(
            (*beam, *expanded.values()),
            limit=planner_config.cp_chain_beam_width,
        )
        step_best = beam[0]
        if best.score - step_best.score > planner_config.cp_chain_min_runtime_delta_ms:
            best = step_best
            stale_steps = 0
        else:
            stale_steps += 1
            if stale_steps >= 2:
                break
    return best.chain_path_indices


def _materialize_hld_global_decision_cp(
    spec: GdnPackedExecutionSpec,
    *,
    paths: tuple[GdnHldPathSpec, ...],
    dag_meta: _HldPathDagMetadata,
    chain_candidates: dict[int, _HldChainCandidateInfo],
    selected_chain_paths: frozenset[int],
    tree_has_children: tuple[bool, ...],
    cp_size: int,
    source_layout: TokenLayoutIndex,
    planner_config: GdnPlannerConfig,
) -> GdnGlobalExecutionDecision:
    GdnGlobalExecutionDecision = _gpt().GdnGlobalExecutionDecision

    path_count = len(paths)
    epoch_count = dag_meta.epoch_count
    chain_flags = [i in selected_chain_paths for i in range(path_count)]
    subtree_has_chain = list(chain_flags)
    for i in reversed(range(path_count)):
        if not subtree_has_chain[i]:
            subtree_has_chain[i] = any(
                subtree_has_chain[c] for c in dag_meta.child_paths_by_path[i]
            )

    rank_loads = [0] * cp_size
    owner_by_path = [-1] * path_count
    owner_by_node = [-1] * len(spec.tree_segments)
    chained_nodes = [False] * len(spec.tree_segments)
    gdn_ranges_by_rank: list[list[tuple[int, int, int]]] = [[] for _ in range(cp_size)]
    rank_gdn_spans_by_path: list[list[tuple[int, int]]] = [
        [(0, 0) for _ in range(cp_size)] for _ in range(path_count)
    ]
    local_paths_by_rank_epoch: list[list[list[int]]] = [
        [[] for _ in range(epoch_count)] for _ in range(cp_size)
    ]
    chain_paths_by_epoch: list[list[int]] = [[] for _ in range(epoch_count)]
    segments_by_rank_epoch: list[list[list[GdnSegmentSpec]]] = [
        [[] for _ in range(epoch_count)] for _ in range(cp_size)
    ]
    chain_segments_by_epoch: list[list[GdnSegmentSpec]] = [
        [] for _ in range(epoch_count)
    ]
    state_owner_by_id: dict[int, int] = {}
    broadcast_states: set[int] = set()
    cross_rank_token_count = 0

    target_rank_load = spec.real_token_count / max(1, cp_size)
    max_local_group_tokens = max(1, int(target_rank_load))

    def assign_local_path(member: GdnHldPathSpec, owner: int) -> None:
        owner_by_path[member.path_index] = owner
        local_paths_by_rank_epoch[owner][member.epoch].append(member.path_index)
        gdn_start = rank_loads[owner]
        for node in member.nodes:
            owner_by_node[node.family_index] = owner
            segments_by_rank_epoch[owner][member.epoch].append(node)
            tok_start = node.row_index * spec.sequence_length + node.start
            gdn_ranges_by_rank[owner].append(
                (tok_start, tok_start + node.length, rank_loads[owner])
            )
            rank_loads[owner] += node.length
        rank_gdn_spans_by_path[member.path_index][owner] = (
            gdn_start,
            member.own_length,
        )
        for snap in member.snapshots:
            state_owner_by_id[snap.state_id] = owner
        if member.has_final_children:
            state_owner_by_id[member.final_state_id] = owner

    stack = list(reversed(dag_meta.root_paths))
    while stack:
        path_idx = stack.pop()
        path = paths[path_idx]
        if chain_flags[path_idx]:
            info = chain_candidates[path_idx]
            chain_paths_by_epoch[path.epoch].append(path_idx)
            for node in path.nodes:
                chained_nodes[node.family_index] = True
                chain_segments_by_epoch[path.epoch].append(node)
            for rank, (shard_len, pieces) in enumerate(
                zip(info.rank_lengths, info.rank_spans, strict=True)
            ):
                gdn_start = rank_loads[rank]
                for start, end in pieces:
                    gdn_ranges_by_rank[rank].append((start, end, rank_loads[rank]))
                    rank_loads[rank] += end - start
                rank_gdn_spans_by_path[path_idx][rank] = (gdn_start, shard_len)
            cross_rank_token_count += info.cross_rank_tokens
            for snap in path.snapshots:
                state_owner_by_id[snap.state_id] = _snapshot_owner_rank_in_chain(
                    snap.token_offset, info.rank_lengths
                )
            if path.has_final_children:
                broadcast_states.add(path.final_state_id)
            stack.extend(reversed(dag_meta.child_paths_by_path[path_idx]))
            continue

        preferred = (
            state_owner_by_id.get(path.parent_state_id)
            if path.parent_state_id >= 0
            else None
        )
        if (
            not subtree_has_chain[path_idx]
            and dag_meta.subtree_tokens[path_idx] <= max_local_group_tokens
        ):
            owner = _best_hld_search_owner(
                dag_meta.subtree_tokens[path_idx],
                dag_meta.subtree_attention_counts[path_idx],
                rank_loads,
                preferred_rank=preferred,
                target_rank_load=target_rank_load,
                planner_config=planner_config,
            )
            cross_rank_token_count += (
                dag_meta.subtree_tokens[path_idx]
                - dag_meta.subtree_attention_counts[path_idx][owner]
            )
            for member_idx in dag_meta.subtree_paths[path_idx]:
                assign_local_path(paths[member_idx], owner)
            continue

        owner = _best_hld_search_owner(
            path.own_length,
            dag_meta.path_attention_counts[path_idx],
            rank_loads,
            preferred_rank=preferred,
            target_rank_load=target_rank_load,
            planner_config=planner_config,
        )
        cross_rank_token_count += (
            path.own_length - dag_meta.path_attention_counts[path_idx][owner]
        )
        assign_local_path(path, owner)
        stack.extend(reversed(dag_meta.child_paths_by_path[path_idx]))

    hld_plan = GdnHldGlobalPlan(
        epoch_count=epoch_count,
        paths=paths,
        owner_by_path=tuple(owner_by_path),
        chained_paths=tuple(chain_flags),
        rank_gdn_spans_by_path=tuple(tuple(row) for row in rank_gdn_spans_by_path),
        local_paths_by_rank_epoch=tuple(
            tuple(tuple(epoch_ids) for epoch_ids in rank_epochs)
            for rank_epochs in local_paths_by_rank_epoch
        ),
        chain_paths_by_epoch=tuple(
            tuple(epoch_ids) for epoch_ids in chain_paths_by_epoch
        ),
        state_owner_by_id=state_owner_by_id,
        broadcast_state_ids=frozenset(broadcast_states),
    )

    gdn_ranges_by_pos = tuple(tuple(r) for r in gdn_ranges_by_rank)
    gdn_ranges_by_src = tuple(tuple(sorted(r)) for r in gdn_ranges_by_rank)
    return GdnGlobalExecutionDecision(
        cp_size=cp_size,
        source_layout=source_layout,
        depth_count=epoch_count,
        gdn_token_counts_by_rank=tuple(rank_loads),
        owner_by_node=tuple(owner_by_node),
        chained_nodes=tuple(chained_nodes),
        tree_has_children=tree_has_children,
        gdn_ranges_by_rank_by_position=gdn_ranges_by_pos,
        gdn_ranges_by_rank_by_source=gdn_ranges_by_src,
        segments_by_rank_depth=tuple(
            tuple(tuple(segs) for segs in rank_epochs)
            for rank_epochs in segments_by_rank_epoch
        ),
        chain_segments_by_depth=tuple(tuple(segs) for segs in chain_segments_by_epoch),
        cross_rank_token_count=cross_rank_token_count,
        hld_plan=hld_plan,
    )


def materialize_gdn_hld_rank_buckets(
    hld_plan: GdnHldGlobalPlan,
    *,
    cp_rank: int,
    cp_size: int,
    device: torch.device | str,
) -> tuple[
    tuple[tuple[GdnSegmentBucketPlan, ...], ...],
    tuple[tuple[GdnSegmentBucketPlan, ...], ...],
    tuple[GdnStateExchangePlan | None, ...],
]:
    """Materialize rank-local HLD bucket plans and cross-rank state exchanges."""
    epoch_count = hld_plan.epoch_count
    if cp_size == 1:
        local_buckets = tuple(
            _build_hld_cp1_epoch_buckets(
                tuple(
                    hld_plan.paths[idx]
                    for idx in hld_plan.local_paths_by_rank_epoch[0][epoch]
                ),
                device=device,
            )
            for epoch in range(epoch_count)
        )
        chain_buckets = tuple(() for _ in range(epoch_count))
        state_exchanges: tuple[GdnStateExchangePlan | None, ...] = tuple(
            None for _ in range(epoch_count)
        )
        return local_buckets, chain_buckets, state_exchanges

    local_buckets = tuple(
        _build_hld_cp_local_epoch_buckets(
            tuple(
                hld_plan.paths[idx]
                for idx in hld_plan.local_paths_by_rank_epoch[cp_rank][epoch]
            ),
            hld_plan=hld_plan,
            cp_rank=cp_rank,
            device=device,
        )
        for epoch in range(epoch_count)
    )
    chain_buckets = tuple(
        _build_hld_cp_chain_epoch_buckets(
            tuple(hld_plan.paths[idx] for idx in hld_plan.chain_paths_by_epoch[epoch]),
            hld_plan=hld_plan,
            cp_rank=cp_rank,
            cp_size=cp_size,
            device=device,
        )
        for epoch in range(epoch_count)
    )
    state_exchanges = _build_hld_state_exchanges_by_epoch(
        hld_plan,
        cp_rank=cp_rank,
        cp_size=cp_size,
        device=device,
    )
    return local_buckets, chain_buckets, state_exchanges


def _build_hld_cp1_epoch_buckets(
    epoch_paths: tuple[GdnHldPathSpec, ...],
    *,
    device: torch.device | str,
) -> tuple[GdnSegmentBucketPlan, ...]:
    gpt = _gpt()
    GdnSegmentBucketPlan = gpt.GdnSegmentBucketPlan
    _move_planner_tensor = gpt._move_planner_tensor

    if not epoch_paths:
        return ()
    ordered = tuple(sorted(epoch_paths, key=lambda p: (p.length, p.path_index)))
    lengths_cpu = torch.tensor([p.length for p in ordered], dtype=torch.long)
    total_tokens = int(lengths_cpu.sum().item())
    max_length = int(lengths_cpu.max().item())
    cu_seqlens_cpu = torch.cat(
        [lengths_cpu.new_zeros(1), torch.cumsum(lengths_cpu, dim=0)]
    )

    row_pieces: list[torch.Tensor] = []
    pos_pieces: list[torch.Tensor] = []
    has_replay = any(bool(p.replay_positions) for p in ordered)
    mask_pieces: list[torch.Tensor] = []
    for path in ordered:
        row_pieces.append(torch.full((path.length,), path.row_index, dtype=torch.long))
        if path.replay_positions:
            pos_pieces.append(torch.tensor(path.replay_positions, dtype=torch.long))
            if has_replay:
                mask_pieces.append(
                    torch.zeros(len(path.replay_positions), dtype=torch.bool)
                )
        for node in path.nodes:
            pos_pieces.append(torch.arange(node.start, node.end, dtype=torch.long))
        if has_replay:
            mask_pieces.append(torch.ones(path.own_length, dtype=torch.bool))

    row_indices_cpu = torch.cat(row_pieces, dim=0).contiguous()
    position_indices_cpu = torch.cat(pos_pieces, dim=0).contiguous()
    output_mask_cpu = torch.cat(mask_pieces, dim=0).contiguous() if has_replay else None
    real_mask_cpu = torch.ones(total_tokens, dtype=torch.bool)
    family_indices_cpu = torch.tensor(
        [p.final_state_id for p in ordered], dtype=torch.long
    )
    parent_indices_cpu = torch.tensor(
        [p.parent_state_id for p in ordered], dtype=torch.long
    )

    snapshot_plan = _build_local_snapshot_plan(
        ordered,
        lengths_cpu=lengths_cpu,
        cu_seqlens_cpu=cu_seqlens_cpu,
        device=device,
    )
    bucket = GdnSegmentBucketPlan(
        length=max_length,
        lengths=_move_planner_tensor(lengths_cpu, device),
        lengths_cpu=lengths_cpu,
        real_mask=_move_planner_tensor(real_mask_cpu, device),
        cu_seqlens=_move_planner_tensor(cu_seqlens_cpu, device),
        cu_seqlens_cpu=cu_seqlens_cpu,
        row_indices=_move_planner_tensor(row_indices_cpu, device),
        position_indices=_move_planner_tensor(position_indices_cpu, device),
        family_indices=_move_planner_tensor(family_indices_cpu, device),
        family_indices_cpu=family_indices_cpu,
        parent_indices=_move_planner_tensor(parent_indices_cpu, device),
        parent_indices_cpu=parent_indices_cpu,
        real_token_count_static=total_tokens,
        needs_final_state=any(p.has_final_children for p in ordered),
        output_mask=(
            _move_planner_tensor(output_mask_cpu, device)
            if output_mask_cpu is not None
            else None
        ),
        snapshot_plan=snapshot_plan,
    )
    return (bucket,)


def _build_hld_cp_local_epoch_buckets(
    epoch_paths: tuple[GdnHldPathSpec, ...],
    *,
    hld_plan: GdnHldGlobalPlan,
    cp_rank: int,
    device: torch.device | str,
) -> tuple[GdnSegmentBucketPlan, ...]:
    gpt = _gpt()
    GdnSegmentBucketPlan = gpt.GdnSegmentBucketPlan
    _move_planner_tensor = gpt._move_planner_tensor

    if not epoch_paths:
        return ()
    ordered = tuple(sorted(epoch_paths, key=lambda p: (p.own_length, p.path_index)))
    lengths_cpu = torch.tensor([p.own_length for p in ordered], dtype=torch.long)
    total_tokens = int(lengths_cpu.sum().item())
    max_length = int(lengths_cpu.max().item())
    cu_seqlens_cpu = torch.cat(
        [lengths_cpu.new_zeros(1), torch.cumsum(lengths_cpu, dim=0)]
    )

    pos_pieces = []
    for path in ordered:
        gdn_start, shard_len = hld_plan.rank_gdn_spans_by_path[path.path_index][cp_rank]
        if shard_len != path.own_length:
            raise RuntimeError(
                f"HLD local path {path.path_index} rank {cp_rank} span length "
                f"{shard_len} != {path.own_length}"
            )
        pos_pieces.append(
            torch.arange(gdn_start, gdn_start + shard_len, dtype=torch.long)
        )
    position_indices_cpu = torch.cat(pos_pieces, dim=0).contiguous()
    row_indices_cpu = torch.zeros(total_tokens, dtype=torch.long)
    real_mask_cpu = torch.ones(total_tokens, dtype=torch.bool)
    family_indices_cpu = torch.tensor(
        [p.final_state_id for p in ordered], dtype=torch.long
    )
    parent_indices_cpu = torch.tensor(
        [p.parent_state_id for p in ordered], dtype=torch.long
    )

    snapshot_plan = _build_local_snapshot_plan(
        ordered,
        lengths_cpu=lengths_cpu,
        cu_seqlens_cpu=cu_seqlens_cpu,
        device=device,
    )
    bucket = GdnSegmentBucketPlan(
        length=max_length,
        lengths=_move_planner_tensor(lengths_cpu, device),
        lengths_cpu=lengths_cpu,
        real_mask=_move_planner_tensor(real_mask_cpu, device),
        cu_seqlens=_move_planner_tensor(cu_seqlens_cpu, device),
        cu_seqlens_cpu=cu_seqlens_cpu,
        row_indices=_move_planner_tensor(row_indices_cpu, device),
        position_indices=_move_planner_tensor(position_indices_cpu, device),
        family_indices=_move_planner_tensor(family_indices_cpu, device),
        family_indices_cpu=family_indices_cpu,
        parent_indices=_move_planner_tensor(parent_indices_cpu, device),
        parent_indices_cpu=parent_indices_cpu,
        real_token_count_static=total_tokens,
        needs_final_state=any(p.has_final_children for p in ordered),
        snapshot_plan=snapshot_plan,
    )
    return (bucket,)


def _build_hld_cp_chain_epoch_buckets(
    epoch_paths: tuple[GdnHldPathSpec, ...],
    *,
    hld_plan: GdnHldGlobalPlan,
    cp_rank: int,
    cp_size: int,
    device: torch.device | str,
) -> tuple[GdnSegmentBucketPlan, ...]:
    gpt = _gpt()
    GdnSegmentBucketPlan = gpt.GdnSegmentBucketPlan
    _move_planner_tensor = gpt._move_planner_tensor

    if not epoch_paths:
        return ()
    ordered = tuple(sorted(epoch_paths, key=lambda p: (p.own_length, p.path_index)))
    lengths_by_rank = [
        [hld_plan.rank_gdn_spans_by_path[p.path_index][rank][1] for p in ordered]
        for rank in range(cp_size)
    ]
    lengths_by_rank_cpu = torch.tensor(lengths_by_rank, dtype=torch.long)
    lengths_cpu = lengths_by_rank_cpu[cp_rank].contiguous()
    total_tokens = int(lengths_cpu.sum().item())
    max_length = int(lengths_cpu.max().item())
    cu_seqlens_cpu = torch.cat(
        [lengths_cpu.new_zeros(1), torch.cumsum(lengths_cpu, dim=0)]
    )

    pos_pieces = []
    for path in ordered:
        gdn_start, shard_len = hld_plan.rank_gdn_spans_by_path[path.path_index][cp_rank]
        pos_pieces.append(
            torch.arange(gdn_start, gdn_start + shard_len, dtype=torch.long)
        )
    position_indices_cpu = torch.cat(pos_pieces, dim=0).contiguous()
    row_indices_cpu = torch.zeros(total_tokens, dtype=torch.long)
    real_mask_cpu = torch.ones(total_tokens, dtype=torch.bool)
    family_indices_cpu = torch.tensor(
        [p.final_state_id for p in ordered], dtype=torch.long
    )
    parent_indices_cpu = torch.tensor(
        [p.parent_state_id for p in ordered], dtype=torch.long
    )

    snapshot_plan = _build_chain_snapshot_plan(
        ordered,
        lengths_by_rank_cpu=lengths_by_rank_cpu,
        cu_seqlens_cpu=cu_seqlens_cpu,
        cp_rank=cp_rank,
        device=device,
    )
    bucket = GdnSegmentBucketPlan(
        length=max_length,
        lengths=_move_planner_tensor(lengths_cpu, device),
        lengths_cpu=lengths_cpu,
        lengths_by_rank_cpu=lengths_by_rank_cpu,
        real_mask=_move_planner_tensor(real_mask_cpu, device),
        cu_seqlens=_move_planner_tensor(cu_seqlens_cpu, device),
        cu_seqlens_cpu=cu_seqlens_cpu,
        row_indices=_move_planner_tensor(row_indices_cpu, device),
        position_indices=_move_planner_tensor(position_indices_cpu, device),
        family_indices=_move_planner_tensor(family_indices_cpu, device),
        family_indices_cpu=family_indices_cpu,
        parent_indices=_move_planner_tensor(parent_indices_cpu, device),
        parent_indices_cpu=parent_indices_cpu,
        real_token_count_static=total_tokens,
        needs_final_state=any(p.has_final_children for p in ordered),
        snapshot_plan=snapshot_plan,
    )
    return (bucket,)


def _build_local_snapshot_plan(
    ordered_paths: tuple[GdnHldPathSpec, ...],
    *,
    lengths_cpu: torch.Tensor,
    cu_seqlens_cpu: torch.Tensor,
    device: torch.device | str,
) -> GdnBucketSnapshotPlan | None:
    _move_planner_tensor = _gpt()._move_planner_tensor

    if not any(path.snapshots for path in ordered_paths):
        return None
    chunk_counts = [
        (int(length) + FLA_CHUNK_SIZE - 1) // FLA_CHUNK_SIZE
        for length in lengths_cpu.tolist()
    ]
    total_chunks = sum(chunk_counts)
    slot_by_chunk_cpu = torch.full((total_chunks,), -1, dtype=torch.int32)
    snapshot_families: list[int] = []
    conv_ends: list[int] = []
    chunk_cursor = 0
    for seq_idx, (path, n_chunks) in enumerate(
        zip(ordered_paths, chunk_counts, strict=True)
    ):
        seq_bos = int(cu_seqlens_cpu[seq_idx].item())
        seq_len = int(lengths_cpu[seq_idx].item())
        for snap in path.snapshots:
            if (
                snap.token_offset <= 0
                or snap.token_offset >= seq_len
                or snap.token_offset % FLA_CHUNK_SIZE != 0
            ):
                raise RuntimeError(
                    f"invalid local HLD snapshot offset {snap.token_offset} for len {seq_len}"
                )
            slot = len(snapshot_families)
            snapshot_families.append(snap.state_id)
            slot_by_chunk_cpu[chunk_cursor + snap.token_offset // FLA_CHUNK_SIZE] = slot
            conv_ends.append(seq_bos + snap.token_offset)
        chunk_cursor += n_chunks

    conv_ends_cpu = torch.tensor(conv_ends, dtype=torch.long)
    return GdnBucketSnapshotPlan(
        snapshot_family_indices=tuple(snapshot_families),
        snapshot_slot_by_chunk=_move_planner_tensor(slot_by_chunk_cpu, device),
        final_snapshot_slot_by_seq=None,
        conv_snapshot_token_ends=_move_planner_tensor(conv_ends_cpu, device),
        active_on_any_rank=True,
    )


def _build_chain_snapshot_plan(
    ordered_paths: tuple[GdnHldPathSpec, ...],
    *,
    lengths_by_rank_cpu: torch.Tensor,
    cu_seqlens_cpu: torch.Tensor,
    cp_rank: int,
    device: torch.device | str,
) -> GdnBucketSnapshotPlan | None:
    _move_planner_tensor = _gpt()._move_planner_tensor

    if not any(path.snapshots for path in ordered_paths):
        return None
    local_lengths = lengths_by_rank_cpu[cp_rank].tolist()
    chunk_counts = [
        (int(length) + FLA_CHUNK_SIZE - 1) // FLA_CHUNK_SIZE for length in local_lengths
    ]
    total_chunks = sum(chunk_counts)
    slot_by_chunk_cpu = torch.full((total_chunks,), -1, dtype=torch.int32)
    final_slot_by_seq_cpu = torch.full((len(ordered_paths),), -1, dtype=torch.int32)
    has_final_slot = False
    snapshot_families: list[int] = []
    conv_ends: list[int] = []
    chunk_cursor = 0

    for seq_idx, (path, n_chunks) in enumerate(
        zip(ordered_paths, chunk_counts, strict=True)
    ):
        shard_lo = int(lengths_by_rank_cpu[:cp_rank, seq_idx].sum().item())
        shard_len = int(local_lengths[seq_idx])
        shard_hi = shard_lo + shard_len
        seq_bos = int(cu_seqlens_cpu[seq_idx].item())
        for snap in path.snapshots:
            if shard_lo < snap.token_offset <= shard_hi:
                local_off = snap.token_offset - shard_lo
                if local_off <= 0 or local_off % FLA_CHUNK_SIZE != 0:
                    raise RuntimeError(
                        f"unaligned chained HLD snapshot local_off={local_off} "
                        f"(global={snap.token_offset}, shard=[{shard_lo}, {shard_hi}))"
                    )
                slot = len(snapshot_families)
                snapshot_families.append(snap.state_id)
                conv_ends.append(seq_bos + local_off)
                if local_off < shard_len:
                    slot_by_chunk_cpu[chunk_cursor + local_off // FLA_CHUNK_SIZE] = slot
                else:
                    final_slot_by_seq_cpu[seq_idx] = slot
                    has_final_slot = True
        chunk_cursor += n_chunks

    conv_ends_cpu = torch.tensor(conv_ends, dtype=torch.long)
    return GdnBucketSnapshotPlan(
        snapshot_family_indices=tuple(snapshot_families),
        snapshot_slot_by_chunk=_move_planner_tensor(slot_by_chunk_cpu, device),
        final_snapshot_slot_by_seq=(
            _move_planner_tensor(final_slot_by_seq_cpu, device)
            if has_final_slot
            else None
        ),
        conv_snapshot_token_ends=_move_planner_tensor(conv_ends_cpu, device),
        active_on_any_rank=True,
    )


def _build_hld_state_exchanges_by_epoch(
    hld_plan: GdnHldGlobalPlan,
    *,
    cp_rank: int,
    cp_size: int,
    device: torch.device | str,
) -> tuple[GdnStateExchangePlan | None, ...]:
    from art.megatron.gdn.layout import (
        GdnCpExchangePlan,
        _make_peer_transfer,
        _reverse_exchange_plan,
    )

    GdnStateExchangePlan = _gpt().GdnStateExchangePlan

    epoch_count = hld_plan.epoch_count
    if cp_size <= 1:
        return tuple(None for _ in range(epoch_count))

    families_by_epoch_pair: list[dict[tuple[int, int], set[int]]] = [
        {} for _ in range(epoch_count)
    ]
    available_on_rank: list[set[int]] = [set() for _ in range(cp_size)]
    for state_id, owner in hld_plan.state_owner_by_id.items():
        available_on_rank[owner].add(state_id)

    for epoch in range(epoch_count):
        for path in hld_plan.paths:
            if path.epoch != epoch:
                continue
            parent_state = path.parent_state_id
            if parent_state < 0 or parent_state in hld_plan.broadcast_state_ids:
                continue
            source_rank = hld_plan.state_owner_by_id[parent_state]
            if hld_plan.chained_paths[path.path_index]:
                dest_ranks = range(cp_size)
            else:
                dest_ranks = (hld_plan.owner_by_path[path.path_index],)
            for dest_rank in dest_ranks:
                if (
                    dest_rank == source_rank
                    or parent_state in available_on_rank[dest_rank]
                ):
                    continue
                families_by_epoch_pair[epoch].setdefault(
                    (source_rank, dest_rank), set()
                ).add(parent_state)
        for (_, dest_rank), transferred in families_by_epoch_pair[epoch].items():
            available_on_rank[dest_rank].update(transferred)

    state_exchanges: list[GdnStateExchangePlan | None] = []
    for pair_families in families_by_epoch_pair:
        if not pair_families:
            state_exchanges.append(None)
            continue
        source_families_by_rank = [set[int]() for _ in range(cp_size)]
        dest_families_by_rank = [set[int]() for _ in range(cp_size)]
        for (source_rank, dest_rank), parent_indices in pair_families.items():
            source_families_by_rank[source_rank].update(parent_indices)
            dest_families_by_rank[dest_rank].update(parent_indices)
        source_families = tuple(
            tuple(sorted(families)) for families in source_families_by_rank
        )
        dest_families = tuple(
            tuple(sorted(families)) for families in dest_families_by_rank
        )
        source_pos_by_rank = tuple(
            {family: idx for idx, family in enumerate(families)}
            for families in source_families
        )
        dest_pos_by_rank = tuple(
            {family: idx for idx, family in enumerate(families)}
            for families in dest_families
        )
        transfers = []
        transfer_count = 0
        for (source_rank, dest_rank), parent_indices in sorted(pair_families.items()):
            ordered = tuple(sorted(parent_indices))
            transfer_count += len(ordered)
            transfers.append(
                _make_peer_transfer(
                    source_rank=source_rank,
                    dest_rank=dest_rank,
                    source_positions=torch.tensor(
                        [source_pos_by_rank[source_rank][f] for f in ordered],
                        dtype=torch.long,
                    ),
                    dest_positions=torch.tensor(
                        [dest_pos_by_rank[dest_rank][f] for f in ordered],
                        dtype=torch.long,
                    ),
                    source_count=len(source_families[source_rank]),
                    dest_count=len(dest_families[dest_rank]),
                    device=device,
                )
            )
        exchange = GdnCpExchangePlan(
            cp_size=cp_size,
            source_token_counts_by_rank=tuple(
                len(families) for families in source_families
            ),
            dest_token_counts_by_rank=tuple(
                len(families) for families in dest_families
            ),
            transfers=tuple(transfers),
            cross_rank_token_count_override=transfer_count,
        )
        state_exchanges.append(
            GdnStateExchangePlan(
                source_family_indices=source_families[cp_rank],
                dest_family_indices=dest_families[cp_rank],
                exchange=exchange,
                reverse_exchange=_reverse_exchange_plan(exchange),
            )
        )
    return tuple(state_exchanges)
