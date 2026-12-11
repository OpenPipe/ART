from __future__ import annotations

from dataclasses import dataclass, field
import os
from typing import Any, Literal, NamedTuple

import numpy as np
import torch
from torch import Tensor

from art.megatron.inkling2.ops import (
    PrefixTreeSconvPlan,
    build_sconv_plan_from_parents,
    cp_exchange_rows,
)
from art.megatron.prefix_tree import parse_prefix_tree_row

INKLING2_VECTORIZED_PREFIX_TREE_ENV = "ART_INKLING2_VECTORIZED_PREFIX_TREE"
INKLING2_PAIRED_KV_A2A_ENV = "ART_INKLING2_PAIRED_KV_A2A"


def inkling2_paired_kv_a2a_enabled(raw: str | None = None) -> bool:
    value = (
        (os.environ.get(INKLING2_PAIRED_KV_A2A_ENV, "1") if raw is None else raw)
        .strip()
        .lower()
    )
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(
        f"{INKLING2_PAIRED_KV_A2A_ENV} must be a boolean ('1'/'0'), got {value!r}."
    )


def inkling2_vectorized_prefix_tree_enabled(raw: str | None = None) -> bool:
    value = (
        (
            os.environ.get(INKLING2_VECTORIZED_PREFIX_TREE_ENV, "1")
            if raw is None
            else raw
        )
        .strip()
        .lower()
    )
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(
        f"{INKLING2_VECTORIZED_PREFIX_TREE_ENV} must be a boolean ('1'/'0'), got {value!r}."
    )


@dataclass(frozen=True)
class CpKvExchangePlan:
    mode: Literal["halo", "all_gather"]
    cp_group: Any
    kv_depths: Tensor
    kv_seg_ids: Tensor
    send_indices: Tensor
    send_splits: tuple[int, ...] = ()
    recv_splits: tuple[int, ...] = ()
    gather_order: Tensor | None = None
    expected_local_tokens: int = 0

    def exchange_kv(self, tensor: Tensor) -> Tensor:
        """Transform local ``[S_local, B, Hkv, D]`` -> ``[S_kv, B, Hkv, D]``."""
        remote = cp_exchange_rows(
            tensor,
            send_indices=self.send_indices,
            send_splits=self.send_splits,
            recv_splits=self.recv_splits,
            cp_group=self.cp_group,
        )
        if self.mode == "halo":
            return torch.cat((tensor, remote), dim=0)
        assert self.gather_order is not None
        return remote.index_select(0, self.gather_order)

    def exchange_kv_pair(self, key: Tensor, value: Tensor) -> tuple[Tensor, Tensor]:
        """Exchange ``(key, value)`` in a single CP all-to-all collective."""
        if self.mode == "halo":
            n_send = int(self.send_indices.numel())
            if n_send > 0:
                packed_send = torch.cat(
                    (
                        key.index_select(0, self.send_indices),
                        value.index_select(0, self.send_indices),
                    ),
                    dim=2,
                )
                id_indices = torch.arange(n_send, dtype=torch.int64, device=key.device)
            else:
                packed_send = key.new_empty(
                    (0, int(key.shape[1]), 2 * int(key.shape[2]), int(key.shape[3]))
                )
                id_indices = self.send_indices
            remote = cp_exchange_rows(
                packed_send,
                send_indices=id_indices,
                send_splits=self.send_splits,
                recv_splits=self.recv_splits,
                cp_group=self.cp_group,
            )
            k_remote, v_remote = remote.chunk(2, dim=2)
            return torch.cat((key, k_remote), dim=0), torch.cat(
                (value, v_remote), dim=0
            )
        packed = torch.cat((key, value), dim=2)
        remote = cp_exchange_rows(
            packed,
            send_indices=self.send_indices,
            send_splits=self.send_splits,
            recv_splits=self.recv_splits,
            cp_group=self.cp_group,
        )
        assert self.gather_order is not None
        gathered = remote.index_select(0, self.gather_order)
        k_out, v_out = gathered.chunk(2, dim=2)
        return k_out, v_out


@dataclass
class Inkling2PrefixTreeState:
    positions: Tensor
    q_depths: Tensor
    kv_depths: Tensor
    q_seg_ids: Tensor
    kv_seg_ids: Tensor
    is_ancestor: Tensor
    sconv_plan: PrefixTreeSconvPlan
    structure_signature: tuple[Any, ...]
    local_kv_plan: CpKvExchangePlan | None = None
    full_kv_plan: CpKvExchangePlan | None = None
    block_mask_cache: dict[tuple[Any, ...], Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _PrefixTreeAnalysis:
    parent_toks_by_row: list[np.ndarray]
    depths_bs: Tensor
    seg_ids_bs: Tensor
    is_ancestor: Tensor
    sig_rows: tuple[Any, ...]


def _analyze_prefix_tree_scalar(
    group_ids_cpu: Tensor,
    parent_ids_cpu: Tensor,
) -> _PrefixTreeAnalysis:
    batch, seq_len = int(group_ids_cpu.shape[0]), int(group_ids_cpu.shape[1])
    parent_toks_by_row: list[np.ndarray] = []
    depths_out = torch.zeros((batch, seq_len), dtype=torch.int64)
    seg_ids_out = torch.full((batch, seq_len), -1, dtype=torch.int64)
    per_row_anc: list[list[list[bool]]] = []
    max_groups = 1
    sig_rows: list[tuple[Any, ...]] = []

    for b in range(batch):
        try:
            row = parse_prefix_tree_row(
                group_ids=group_ids_cpu[b],
                parent_ids=parent_ids_cpu[b],
                row_index=b,
            )
        except RuntimeError as exc:
            raise ValueError(str(exc)) from exc

        parent_tok = [-1] * seq_len
        depths = [0] * seq_len
        last_tok_of_group: dict[int, int] = {}
        gid_to_dense: dict[int, int] = {}
        seg_runs: list[tuple[int, int, int, int]] = []

        n_groups = max(1, len(row.segments))
        max_groups = max(max_groups, n_groups)
        anc_mat = [[False] * n_groups for _ in range(n_groups)]

        for dense_id, seg in enumerate(row.segments):
            gid_to_dense[seg.group_id] = dense_id
            anc_mat[dense_id][dense_id] = True
            for anc_gid in seg.ancestors:
                anc_mat[dense_id][gid_to_dense[anc_gid]] = True

            if seg.ancestors:
                parent_gid = seg.ancestors[-1]
                parent_dense_id = gid_to_dense[parent_gid]
                anc = last_tok_of_group[parent_gid]
                base_depth = depths[anc] + 1
            else:
                parent_dense_id = -1
                anc = -1
                base_depth = 0

            for offset, tok in enumerate(range(seg.start, seg.end)):
                parent_tok[tok] = anc if offset == 0 else tok - 1
                depths[tok] = base_depth + offset
            last_tok_of_group[seg.group_id] = seg.end - 1

            seg_ids_out[b, seg.start : seg.end] = dense_id
            seg_runs.append((seg.start, seg.end, dense_id, parent_dense_id))

        parent_toks_by_row.append(np.asarray(parent_tok, dtype=np.int64))
        depths_out[b] = torch.tensor(depths, dtype=torch.int64)
        per_row_anc.append(anc_mat)
        sig_rows.append(tuple(seg_runs))

    is_ancestor = torch.zeros((batch, max_groups, max_groups), dtype=torch.bool)
    for b, anc_mat in enumerate(per_row_anc):
        ng = len(anc_mat)
        is_ancestor[b, :ng, :ng] = torch.tensor(anc_mat, dtype=torch.bool)

    return _PrefixTreeAnalysis(
        parent_toks_by_row=parent_toks_by_row,
        depths_bs=depths_out,
        seg_ids_bs=seg_ids_out,
        is_ancestor=is_ancestor,
        sig_rows=tuple(sig_rows),
    )


def _analyze_prefix_tree(
    group_ids: Tensor,
    parent_ids: Tensor,
) -> _PrefixTreeAnalysis:
    group_ids_cpu = group_ids.detach().to(device="cpu", dtype=torch.int64)
    parent_ids_cpu = parent_ids.detach().to(device="cpu", dtype=torch.int64)
    if not inkling2_vectorized_prefix_tree_enabled():
        return _analyze_prefix_tree_scalar(group_ids_cpu, parent_ids_cpu)

    batch, seq_len = int(group_ids_cpu.shape[0]), int(group_ids_cpu.shape[1])
    parent_toks_by_row: list[np.ndarray] = []
    depths_np = np.zeros((batch, seq_len), dtype=np.int64)
    seg_ids_np = np.full((batch, seq_len), -1, dtype=np.int64)
    per_row_anc: list[np.ndarray] = []
    max_groups = 1
    sig_rows: list[tuple[Any, ...]] = []

    for b in range(batch):
        try:
            row = parse_prefix_tree_row(
                group_ids=group_ids_cpu[b],
                parent_ids=parent_ids_cpu[b],
                row_index=b,
            )
        except RuntimeError as exc:
            raise ValueError(str(exc)) from exc

        parent_tok = np.full(seq_len, -1, dtype=np.int64)
        depths = depths_np[b]
        segs = seg_ids_np[b]
        last_tok_of_group: dict[int, int] = {}
        gid_to_dense: dict[int, int] = {}
        seg_runs: list[tuple[int, int, int, int]] = []

        n_groups = max(1, len(row.segments))
        max_groups = max(max_groups, n_groups)
        anc_mat = np.zeros((n_groups, n_groups), dtype=np.bool_)

        for dense_id, seg in enumerate(row.segments):
            gid_to_dense[seg.group_id] = dense_id
            anc_mat[dense_id, dense_id] = True
            for anc_gid in seg.ancestors:
                anc_mat[dense_id, gid_to_dense[anc_gid]] = True

            if seg.ancestors:
                parent_gid = seg.ancestors[-1]
                parent_dense_id = gid_to_dense[parent_gid]
                anc = last_tok_of_group[parent_gid]
                base_depth = int(depths[anc]) + 1
            else:
                parent_dense_id = -1
                anc = -1
                base_depth = 0

            s, e = int(seg.start), int(seg.end)
            seg_len = e - s
            if seg_len > 0:
                parent_tok[s] = anc
                if seg_len > 1:
                    parent_tok[s + 1 : e] = np.arange(s, e - 1, dtype=np.int64)
                depths[s:e] = np.arange(
                    base_depth, base_depth + seg_len, dtype=np.int64
                )
                segs[s:e] = dense_id
                last_tok_of_group[seg.group_id] = e - 1

            seg_runs.append((s, e, dense_id, parent_dense_id))

        parent_toks_by_row.append(parent_tok)
        per_row_anc.append(anc_mat)
        sig_rows.append(tuple(seg_runs))

    is_ancestor_np = np.zeros((batch, max_groups, max_groups), dtype=np.bool_)
    for b, anc_mat in enumerate(per_row_anc):
        ng = int(anc_mat.shape[0])
        is_ancestor_np[b, :ng, :ng] = anc_mat

    return _PrefixTreeAnalysis(
        parent_toks_by_row=parent_toks_by_row,
        depths_bs=torch.from_numpy(depths_np),
        seg_ids_bs=torch.from_numpy(seg_ids_np),
        is_ancestor=torch.from_numpy(is_ancestor_np),
        sig_rows=tuple(sig_rows),
    )


def _build_segment_ancestor_tables(
    group_ids: Tensor,
    parent_ids: Tensor,
) -> tuple[Tensor, Tensor, Tensor, tuple[Any, ...]]:
    analysis = _analyze_prefix_tree(group_ids, parent_ids)
    return (
        analysis.depths_bs,
        analysis.seg_ids_bs,
        analysis.is_ancestor,
        analysis.sig_rows,
    )


def _build_cp1_sconv_plan_vectorized(
    *,
    seg_ids_bs: Tensor,
    parent_toks_by_row: list[np.ndarray],
    width: int,
    device: torch.device,
) -> PrefixTreeSconvPlan:
    batch, seq_len = int(seg_ids_bs.shape[0]), int(seg_ids_bs.shape[1])
    lags_np = np.full((width, seq_len, batch), -1, dtype=np.int64)
    seg_np = seg_ids_bs.numpy()
    arange_s = np.arange(seq_len, dtype=np.int64)
    for b in range(batch):
        parent_tok = parent_toks_by_row[b]
        cur = np.where(seg_np[b] >= 0, arange_s, -1)
        for lag in range(width):
            alive = cur >= 0
            if not alive.any():
                break
            lags_np[lag, :, b] = cur
            next_cur = np.full(seq_len, -1, dtype=np.int64)
            next_cur[alive] = parent_tok[cur[alive]]
            cur = next_cur
    return PrefixTreeSconvPlan(lag_sources=torch.from_numpy(lags_np).to(device=device))


def build_inkling2_prefix_tree_state(
    *,
    group_ids: Tensor,
    parent_ids: Tensor,
    device: torch.device,
    sconv_width: int = 4,
) -> Inkling2PrefixTreeState:
    if group_ids.ndim != 2 or parent_ids.shape != group_ids.shape:
        raise ValueError(
            f"Inkling2 prefix-tree expects matching 2D [B, S], got {tuple(group_ids.shape)}"
        )
    group_ids_cpu = group_ids.detach().to(device="cpu", dtype=torch.int64)
    parent_ids_cpu = parent_ids.detach().to(device="cpu", dtype=torch.int64)
    analysis = _analyze_prefix_tree(group_ids_cpu, parent_ids_cpu)
    if inkling2_vectorized_prefix_tree_enabled():
        sconv_plan = _build_cp1_sconv_plan_vectorized(
            seg_ids_bs=analysis.seg_ids_bs,
            parent_toks_by_row=analysis.parent_toks_by_row,
            width=sconv_width,
            device=device,
        )
    else:
        sconv_plan = build_sconv_plan_from_parents(
            group_ids=analysis.seg_ids_bs,
            parent_toks_by_row=[row.tolist() for row in analysis.parent_toks_by_row],
            width=sconv_width,
            device=device,
        )
    depths_dev = analysis.depths_bs.to(device=device)
    seg_dev = analysis.seg_ids_bs.to(device=device)
    return Inkling2PrefixTreeState(
        positions=depths_dev.transpose(0, 1).contiguous(),
        q_depths=depths_dev,
        kv_depths=depths_dev,
        q_seg_ids=seg_dev,
        kv_seg_ids=seg_dev,
        is_ancestor=analysis.is_ancestor.to(device=device),
        sconv_plan=sconv_plan,
        structure_signature=("cp1", tuple(group_ids.shape), analysis.sig_rows),
    )


@dataclass(frozen=True)
class _RankOwnership:
    cp_size: int
    valid_counts: list[int]
    owner_rank: list[int]
    owner_local_row: list[int]
    rank_local_to_global: list[list[int]]
    own_run: list[int]


@dataclass(frozen=True)
class _VectorizedRankOwnership:
    cp_size: int
    valid_counts: list[int]
    owner_rank: np.ndarray
    owner_local_row: np.ndarray
    rank_local_to_global: list[np.ndarray]
    in_rank_local: np.ndarray


@dataclass(frozen=True)
class _LinearRuns:
    starts: np.ndarray
    ends: np.ndarray
    ranks: np.ndarray
    segs: np.ndarray
    in_local: np.ndarray
    parent_of_start: np.ndarray


def _index_rank_ownership(
    layout_index: Any, parent_tok: list[int], s_global: int
) -> _RankOwnership:
    cp_size = len(layout_index.ownership_ranges_by_rank)
    valid_counts = [int(c) for c in layout_index.token_counts_by_rank]
    owner_rank = [-1] * s_global
    owner_local_row = [-1] * s_global
    rank_local_to_global = [[-1] * valid_counts[r] for r in range(cp_size)]

    for r, ranges in enumerate(layout_index.ownership_ranges_by_rank):
        for g_start, g_end, l_start in ranges:
            for offset, g in enumerate(range(int(g_start), int(g_end))):
                if not 0 <= g < s_global:
                    continue
                local_row = int(l_start) + offset
                owner_rank[g] = r
                owner_local_row[g] = local_row
                if local_row < valid_counts[r]:
                    rank_local_to_global[r][local_row] = g

    own_run = [0] * s_global
    for g in range(s_global):
        r = owner_rank[g]
        if r < 0:
            continue
        p = parent_tok[g]
        own_run[g] = own_run[p] + 1 if (0 <= p < g and owner_rank[p] == r) else 1

    return _RankOwnership(
        cp_size=cp_size,
        valid_counts=valid_counts,
        owner_rank=owner_rank,
        owner_local_row=owner_local_row,
        rank_local_to_global=rank_local_to_global,
        own_run=own_run,
    )


def _index_rank_ownership_vectorized(
    layout_index: Any, s_global: int
) -> _VectorizedRankOwnership:
    cp_size = len(layout_index.ownership_ranges_by_rank)
    valid_counts = [int(c) for c in layout_index.token_counts_by_rank]
    owner_rank = np.full(s_global, -1, dtype=np.int64)
    owner_local_row = np.full(s_global, -1, dtype=np.int64)
    in_rank_local = np.zeros(s_global, dtype=np.bool_)
    rank_local_to_global = [
        np.full(valid_counts[r], -1, dtype=np.int64) for r in range(cp_size)
    ]

    for r, ranges in enumerate(layout_index.ownership_ranges_by_rank):
        vc = valid_counts[r]
        l2g = rank_local_to_global[r]
        for g_start_raw, g_end_raw, l_start_raw in ranges:
            g_start = int(g_start_raw)
            g_end = int(g_end_raw)
            l_start = int(l_start_raw)
            gs = max(0, g_start)
            ge = min(s_global, g_end)
            if ge <= gs:
                continue
            ls = l_start + (gs - g_start)
            n = ge - gs
            owner_rank[gs:ge] = r
            owner_local_row[gs:ge] = np.arange(ls, ls + n, dtype=np.int64)
            # Track tokens mapped into valid local rows [0, vc)
            lo_off = max(0, -ls)
            hi_off = min(n, vc - ls)
            if hi_off > lo_off:
                l2g[ls + lo_off : ls + hi_off] = np.arange(
                    gs + lo_off, gs + hi_off, dtype=np.int64
                )
                in_rank_local[gs + lo_off : gs + hi_off] = True

    return _VectorizedRankOwnership(
        cp_size=cp_size,
        valid_counts=valid_counts,
        owner_rank=owner_rank,
        owner_local_row=owner_local_row,
        rank_local_to_global=rank_local_to_global,
        in_rank_local=in_rank_local,
    )


def _build_linear_runs(
    ownership: _VectorizedRankOwnership,
    parent_tok: np.ndarray,
    global_seg_ids: np.ndarray,
) -> _LinearRuns:
    """Partition ``[0, S)`` into maximal linear single-rank, single-segment runs.

    Within each run ``[a, b)``, every token ``t > a`` satisfies
    ``parent_tok[t] == t - 1`` and shares ``owner_rank``, ``global_seg_ids``,
    and ``in_rank_local`` with ``a``. Consequently, remote-ancestor discovery
    for the entire run reduces to jumping across run boundaries starting from
    ``parent_tok[a]``.
    """
    s_global = int(parent_tok.shape[0])
    if s_global == 0:
        empty = np.empty(0, dtype=np.int64)
        return _LinearRuns(
            starts=empty,
            ends=empty,
            ranks=empty,
            segs=empty,
            in_local=np.empty(0, dtype=np.bool_),
            parent_of_start=empty,
        )

    if s_global == 1:
        starts = np.zeros(1, dtype=np.int64)
    else:
        breaks = (
            (parent_tok[1:] != np.arange(s_global - 1, dtype=np.int64))
            | (ownership.owner_rank[1:] != ownership.owner_rank[:-1])
            | (global_seg_ids[1:] != global_seg_ids[:-1])
            | (ownership.in_rank_local[1:] != ownership.in_rank_local[:-1])
        )
        break_idx = np.flatnonzero(breaks) + 1
        starts = np.empty(break_idx.shape[0] + 1, dtype=np.int64)
        starts[0] = 0
        starts[1:] = break_idx

    ends = np.empty_like(starts)
    if starts.shape[0] > 1:
        ends[:-1] = starts[1:]
    ends[-1] = s_global

    return _LinearRuns(
        starts=starts,
        ends=ends,
        ranks=ownership.owner_rank[starts],
        segs=global_seg_ids[starts],
        in_local=ownership.in_rank_local[starts],
        parent_of_start=parent_tok[starts],
    )


def _materialize_merged_intervals(intervals: list[tuple[int, int]]) -> np.ndarray:
    if not intervals:
        return np.empty(0, dtype=np.int64)
    if len(intervals) == 1:
        lo, hi = intervals[0]
        return np.arange(lo, hi, dtype=np.int64)
    intervals.sort()
    merged: list[tuple[int, int]] = []
    cur_lo, cur_hi = intervals[0]
    for lo, hi in intervals[1:]:
        if lo <= cur_hi:
            if hi > cur_hi:
                cur_hi = hi
        else:
            merged.append((cur_lo, cur_hi))
            cur_lo, cur_hi = lo, hi
    merged.append((cur_lo, cur_hi))
    if len(merged) == 1:
        return np.arange(merged[0][0], merged[0][1], dtype=np.int64)
    total = sum(hi - lo for lo, hi in merged)
    out = np.empty(total, dtype=np.int64)
    cursor = 0
    for lo, hi in merged:
        n = hi - lo
        out[cursor : cursor + n] = np.arange(lo, hi, dtype=np.int64)
        cursor += n
    return out


class _VectorizedTreeHaloExchange(NamedTuple):
    send_local_rows: np.ndarray
    send_splits: tuple[int, ...]
    recv_splits: tuple[int, ...]
    recv_global_toks: np.ndarray


def _build_tree_halo_exchange_vectorized(
    ownership: _VectorizedRankOwnership,
    runs: _LinearRuns,
    *,
    my_rank: int,
    max_lag: int,
) -> _VectorizedTreeHaloExchange:
    cp_size = ownership.cp_size
    if max_lag <= 0 or runs.starts.shape[0] == 0:
        empty = np.empty(0, dtype=np.int64)
        zeros = (0,) * cp_size
        return _VectorizedTreeHaloExchange(
            send_local_rows=empty,
            send_splits=zeros,
            recv_splits=zeros,
            recv_global_toks=empty,
        )

    needed_intervals: list[list[list[tuple[int, int]]]] = [
        [[] for _ in range(cp_size)] for _ in range(cp_size)
    ]

    starts_list = runs.starts.tolist()
    ranks_list = runs.ranks.tolist()
    segs_list = runs.segs.tolist()
    in_local_list = runs.in_local.tolist()
    parent_list = runs.parent_of_start.tolist()
    starts_arr = runs.starts

    from bisect import bisect_right

    for i in range(len(starts_list)):
        dst_r = ranks_list[i]
        if dst_r < 0 or segs_list[i] < 0 or not in_local_list[i]:
            continue
        cur = parent_list[i]
        remaining = max_lag
        dst_lists = needed_intervals[dst_r]
        while cur >= 0 and remaining > 0:
            j = bisect_right(starts_list, cur) - 1
            r_start = starts_list[j]
            take = cur - r_start + 1
            if take > remaining:
                take = remaining
            lo = cur - take + 1
            src_r = ranks_list[j]
            if src_r >= 0 and src_r != dst_r:
                dst_lists[src_r].append((lo, cur + 1))
            remaining -= take
            if remaining > 0:
                cur = parent_list[j]
    del starts_arr

    send_parts: list[np.ndarray] = []
    send_splits_list: list[int] = []
    for dst_r in range(cp_size):
        toks = _materialize_merged_intervals(needed_intervals[dst_r][my_rank])
        send_splits_list.append(int(toks.shape[0]))
        if toks.shape[0] > 0:
            send_parts.append(ownership.owner_local_row[toks])
    send_local_rows = (
        np.concatenate(send_parts) if send_parts else np.empty(0, dtype=np.int64)
    )

    recv_parts: list[np.ndarray] = []
    recv_splits_list: list[int] = []
    for src_r in range(cp_size):
        toks = _materialize_merged_intervals(needed_intervals[my_rank][src_r])
        recv_splits_list.append(int(toks.shape[0]))
        if toks.shape[0] > 0:
            recv_parts.append(toks)
    recv_global_toks = (
        np.concatenate(recv_parts) if recv_parts else np.empty(0, dtype=np.int64)
    )

    return _VectorizedTreeHaloExchange(
        send_local_rows=send_local_rows,
        send_splits=tuple(send_splits_list),
        recv_splits=tuple(recv_splits_list),
        recv_global_toks=recv_global_toks,
    )


def _collect_remote_ancestors(
    g: int,
    dst_r: int,
    max_lag: int,
    ownership: _RankOwnership,
    parent_tok: list[int],
    needed_by_dst: list[set[int]],
) -> None:
    cur = parent_tok[g]
    steps = 1
    while cur >= 0 and steps <= max_lag:
        src_r = ownership.owner_rank[cur]
        if src_r >= 0 and src_r != dst_r:
            needed_by_dst[src_r].add(cur)
        cur = parent_tok[cur]
        steps += 1


class _TreeHaloExchange(NamedTuple):
    send_local_rows: list[int]
    send_splits: list[int]
    recv_splits: list[int]
    remote_global_to_offset: dict[int, int]


def _build_tree_halo_exchange(
    ownership: _RankOwnership,
    parent_tok: list[int],
    global_seg_ids: list[int],
    *,
    my_rank: int,
    max_lag: int,
) -> _TreeHaloExchange:
    cp_size = ownership.cp_size
    needed_by: list[list[set[int]]] = [
        [set() for _ in range(cp_size)] for _ in range(cp_size)
    ]
    for dst_r in range(cp_size):
        for g in ownership.rank_local_to_global[dst_r]:
            if g < 0 or global_seg_ids[g] < 0 or ownership.own_run[g] > max_lag:
                continue
            _collect_remote_ancestors(
                g, dst_r, max_lag, ownership, parent_tok, needed_by[dst_r]
            )

    send_local_rows: list[int] = []
    send_splits: list[int] = []
    for dst_r in range(cp_size):
        toks = sorted(needed_by[dst_r][my_rank])
        send_splits.append(len(toks))
        send_local_rows.extend(ownership.owner_local_row[g] for g in toks)

    recv_splits: list[int] = []
    remote_global_to_offset: dict[int, int] = {}
    recv_cursor = 0
    for src_r in range(cp_size):
        toks = sorted(needed_by[my_rank][src_r])
        recv_splits.append(len(toks))
        for g in toks:
            remote_global_to_offset[g] = recv_cursor
            recv_cursor += 1
    return _TreeHaloExchange(
        send_local_rows=send_local_rows,
        send_splits=send_splits,
        recv_splits=recv_splits,
        remote_global_to_offset=remote_global_to_offset,
    )


def _build_cp_sconv_plan(
    ownership: _RankOwnership,
    parent_tok: list[int],
    global_depths: list[int],
    global_seg_ids: list[int],
    *,
    my_rank: int,
    local_padded: int,
    sconv_width: int,
    cp_group: Any,
    device: torch.device,
) -> tuple[PrefixTreeSconvPlan, list[int], list[int]]:
    halo = _build_tree_halo_exchange(
        ownership, parent_tok, global_seg_ids, my_rank=my_rank, max_lag=sconv_width - 1
    )
    lag_sources = torch.full((sconv_width, local_padded, 1), -1, dtype=torch.int64)
    local_depths = [0] * local_padded
    local_segs = [-1] * local_padded

    for l_idx, g in enumerate(ownership.rank_local_to_global[my_rank]):
        if g < 0 or global_seg_ids[g] < 0:
            continue
        local_depths[l_idx] = global_depths[g]
        local_segs[l_idx] = global_seg_ids[g]
        cur = g
        for lag in range(sconv_width):
            if ownership.owner_rank[cur] == my_rank:
                lag_sources[lag, l_idx, 0] = ownership.owner_local_row[cur]
            else:
                lag_sources[lag, l_idx, 0] = (
                    local_padded + halo.remote_global_to_offset[cur]
                )
            cur = parent_tok[cur]
            if cur < 0:
                break

    plan = PrefixTreeSconvPlan(
        lag_sources=lag_sources.to(device=device),
        cp_group=cp_group,
        send_indices=torch.tensor(
            halo.send_local_rows, dtype=torch.int64, device=device
        ),
        send_splits=tuple(halo.send_splits),
        recv_splits=tuple(halo.recv_splits),
    )
    return plan, local_depths, local_segs


def _build_cp_sconv_plan_vectorized(
    ownership: _VectorizedRankOwnership,
    runs: _LinearRuns,
    parent_tok: np.ndarray,
    global_depths: np.ndarray,
    global_seg_ids: np.ndarray,
    *,
    my_rank: int,
    local_padded: int,
    sconv_width: int,
    cp_group: Any,
    device: torch.device,
) -> tuple[PrefixTreeSconvPlan, np.ndarray, np.ndarray]:
    halo = _build_tree_halo_exchange_vectorized(
        ownership, runs, my_rank=my_rank, max_lag=sconv_width - 1
    )
    s_global = int(parent_tok.shape[0])
    l2g = ownership.rank_local_to_global[my_rank]
    vc = int(l2g.shape[0])

    local_depths = np.zeros(local_padded, dtype=np.int64)
    local_segs = np.full(local_padded, -1, dtype=np.int64)
    lag_sources = np.full((sconv_width, local_padded, 1), -1, dtype=np.int64)

    if vc > 0:
        valid = l2g >= 0
        if valid.any():
            valid_idx = l2g[valid]
            seg_ok = global_seg_ids[valid_idx] >= 0
            valid[valid] = seg_ok
        if valid.any():
            valid_g = l2g[valid]
            local_depths[:vc][valid] = global_depths[valid_g]
            local_segs[:vc][valid] = global_seg_ids[valid_g]

            remote_offset = np.full(s_global, -1, dtype=np.int64)
            if halo.recv_global_toks.shape[0] > 0:
                remote_offset[halo.recv_global_toks] = np.arange(
                    halo.recv_global_toks.shape[0], dtype=np.int64
                )

            cur = np.where(valid, l2g, -1)
            for lag in range(sconv_width):
                alive = cur >= 0
                if not alive.any():
                    break
                alive_cur = cur[alive]
                is_mine = ownership.owner_rank[alive_cur] == my_rank
                src_rows = np.where(
                    is_mine,
                    ownership.owner_local_row[alive_cur],
                    local_padded + remote_offset[alive_cur],
                )
                lag_sources[lag, :vc, 0][alive] = src_rows
                next_cur = np.full(vc, -1, dtype=np.int64)
                next_cur[alive] = parent_tok[alive_cur]
                cur = next_cur

    plan = PrefixTreeSconvPlan(
        lag_sources=torch.from_numpy(lag_sources).to(device=device),
        cp_group=cp_group,
        send_indices=torch.from_numpy(halo.send_local_rows).to(device=device),
        send_splits=halo.send_splits,
        recv_splits=halo.recv_splits,
    )
    return plan, local_depths, local_segs


def _build_cp_local_kv_plan(
    ownership: _RankOwnership,
    parent_tok: list[int],
    global_depths: list[int],
    global_seg_ids: list[int],
    local_depths: list[int],
    local_segs: list[int],
    *,
    my_rank: int,
    local_padded: int,
    sliding_window: int,
    cp_group: Any,
    device: torch.device,
) -> CpKvExchangePlan:
    halo = _build_tree_halo_exchange(
        ownership,
        parent_tok,
        global_seg_ids,
        my_rank=my_rank,
        max_lag=max(0, sliding_window - 1),
    )
    kv_depths = [*local_depths, *([0] * len(halo.remote_global_to_offset))]
    kv_segs = [*local_segs, *([-1] * len(halo.remote_global_to_offset))]
    for g, offset in halo.remote_global_to_offset.items():
        kv_depths[local_padded + offset] = global_depths[g]
        kv_segs[local_padded + offset] = global_seg_ids[g]
    return CpKvExchangePlan(
        mode="halo",
        cp_group=cp_group,
        kv_depths=torch.tensor([kv_depths], dtype=torch.int64, device=device),
        kv_seg_ids=torch.tensor([kv_segs], dtype=torch.int64, device=device),
        send_indices=torch.tensor(
            halo.send_local_rows, dtype=torch.int64, device=device
        ),
        send_splits=tuple(halo.send_splits),
        recv_splits=tuple(halo.recv_splits),
    )


def _build_cp_local_kv_plan_vectorized(
    ownership: _VectorizedRankOwnership,
    runs: _LinearRuns,
    global_depths: np.ndarray,
    global_seg_ids: np.ndarray,
    local_depths: np.ndarray,
    local_segs: np.ndarray,
    *,
    my_rank: int,
    sliding_window: int,
    cp_group: Any,
    device: torch.device,
) -> CpKvExchangePlan:
    halo = _build_tree_halo_exchange_vectorized(
        ownership,
        runs,
        my_rank=my_rank,
        max_lag=max(0, sliding_window - 1),
    )
    if halo.recv_global_toks.shape[0] > 0:
        kv_depths_np = np.concatenate(
            (local_depths, global_depths[halo.recv_global_toks])
        )
        kv_segs_np = np.concatenate((local_segs, global_seg_ids[halo.recv_global_toks]))
    else:
        kv_depths_np = local_depths
        kv_segs_np = local_segs
    return CpKvExchangePlan(
        mode="halo",
        cp_group=cp_group,
        kv_depths=torch.from_numpy(kv_depths_np).unsqueeze(0).to(device=device),
        kv_seg_ids=torch.from_numpy(kv_segs_np).unsqueeze(0).to(device=device),
        send_indices=torch.from_numpy(halo.send_local_rows).to(device=device),
        send_splits=halo.send_splits,
        recv_splits=halo.recv_splits,
    )


def _build_cp_full_kv_plan(
    ownership: _RankOwnership,
    depths_dev: Tensor,
    seg_ids_dev: Tensor,
    *,
    my_rank: int,
    local_padded: int,
    s_global: int,
    cp_group: Any,
    device: torch.device,
) -> CpKvExchangePlan:
    del s_global
    rank_offsets: list[int] = []
    cur_offset = 0
    for count in ownership.valid_counts:
        rank_offsets.append(cur_offset)
        cur_offset += count
    gather_order = [
        rank_offsets[r] + lr if (r >= 0 and lr >= 0) else 0
        for r, lr in zip(ownership.owner_rank, ownership.owner_local_row, strict=True)
    ]
    local_valid = ownership.valid_counts[my_rank]
    send_indices = torch.arange(local_valid, dtype=torch.int64, device=device).repeat(
        ownership.cp_size
    )
    return CpKvExchangePlan(
        mode="all_gather",
        cp_group=cp_group,
        kv_depths=depths_dev,
        kv_seg_ids=seg_ids_dev,
        send_indices=send_indices,
        send_splits=(local_valid,) * ownership.cp_size,
        recv_splits=tuple(ownership.valid_counts),
        gather_order=torch.tensor(gather_order, dtype=torch.int64, device=device),
        expected_local_tokens=local_padded,
    )


def _build_cp_full_kv_plan_vectorized(
    ownership: _VectorizedRankOwnership,
    depths_dev: Tensor,
    seg_ids_dev: Tensor,
    *,
    my_rank: int,
    local_padded: int,
    cp_group: Any,
    device: torch.device,
) -> CpKvExchangePlan:
    rank_offsets = np.zeros(ownership.cp_size, dtype=np.int64)
    if ownership.cp_size > 1:
        rank_offsets[1:] = np.cumsum(ownership.valid_counts[:-1], dtype=np.int64)
    valid_owner = (ownership.owner_rank >= 0) & (ownership.owner_local_row >= 0)
    gather_order_np = np.where(
        valid_owner,
        rank_offsets[np.maximum(ownership.owner_rank, 0)]
        + np.maximum(ownership.owner_local_row, 0),
        0,
    )
    local_valid = ownership.valid_counts[my_rank]
    send_indices = torch.arange(local_valid, dtype=torch.int64, device=device).repeat(
        ownership.cp_size
    )
    return CpKvExchangePlan(
        mode="all_gather",
        cp_group=cp_group,
        kv_depths=depths_dev,
        kv_seg_ids=seg_ids_dev,
        send_indices=send_indices,
        send_splits=(local_valid,) * ownership.cp_size,
        recv_splits=tuple(ownership.valid_counts),
        gather_order=torch.from_numpy(gather_order_np).to(device=device),
        expected_local_tokens=local_padded,
    )


def build_inkling2_context_parallel_state(
    *,
    group_ids: Tensor,
    parent_ids: Tensor,
    context_parallel_state: Any,
    device: torch.device,
    sconv_width: int = 4,
    sliding_window: int = 1024,
    input_pos: Tensor | None = None,
) -> Inkling2PrefixTreeState:
    group_ids_cpu = group_ids.detach().to(device="cpu", dtype=torch.int64)
    parent_ids_cpu = parent_ids.detach().to(device="cpu", dtype=torch.int64)
    if int(group_ids_cpu.shape[0]) != 1:
        raise ValueError(
            f"Inkling2 context parallel requires packed B=1, got shape {tuple(group_ids_cpu.shape)}"
        )

    cp_group = context_parallel_state.cp_group
    rank_plan = context_parallel_state.rank_plan
    my_rank = int(rank_plan.rank)
    s_global = int(group_ids_cpu.shape[1])

    analysis = _analyze_prefix_tree(group_ids_cpu, parent_ids_cpu)
    pos_hint = (
        input_pos
        if isinstance(input_pos, Tensor)
        else getattr(context_parallel_state, "input_pos", None)
    )
    depths_dev = analysis.depths_bs.to(device=device)
    seg_ids_dev = analysis.seg_ids_bs.to(device=device)

    if inkling2_vectorized_prefix_tree_enabled():
        parent_tok_np = analysis.parent_toks_by_row[0]
        global_depths_np = analysis.depths_bs[0].numpy()
        global_seg_ids_np = analysis.seg_ids_bs[0].numpy()
        ownership_v = _index_rank_ownership_vectorized(
            rank_plan.token_layout_index, s_global
        )
        local_padded = ownership_v.valid_counts[my_rank]
        if isinstance(pos_hint, Tensor) and pos_hint.ndim >= 2:
            local_padded = max(local_padded, int(pos_hint.shape[-1]))
        runs = _build_linear_runs(ownership_v, parent_tok_np, global_seg_ids_np)
        sconv_plan, local_depths_np, local_segs_np = _build_cp_sconv_plan_vectorized(
            ownership_v,
            runs,
            parent_tok_np,
            global_depths_np,
            global_seg_ids_np,
            my_rank=my_rank,
            local_padded=local_padded,
            sconv_width=sconv_width,
            cp_group=cp_group,
            device=device,
        )
        local_kv_plan = _build_cp_local_kv_plan_vectorized(
            ownership_v,
            runs,
            global_depths_np,
            global_seg_ids_np,
            local_depths_np,
            local_segs_np,
            my_rank=my_rank,
            sliding_window=sliding_window,
            cp_group=cp_group,
            device=device,
        )
        full_kv_plan = _build_cp_full_kv_plan_vectorized(
            ownership_v,
            depths_dev,
            seg_ids_dev,
            my_rank=my_rank,
            local_padded=local_padded,
            cp_group=cp_group,
            device=device,
        )
        q_depths_t = torch.from_numpy(local_depths_np).unsqueeze(0).to(device=device)
        q_seg_t = torch.from_numpy(local_segs_np).unsqueeze(0).to(device=device)
        cp_size = ownership_v.cp_size
    else:
        parent_tok = analysis.parent_toks_by_row[0].tolist()
        global_depths = analysis.depths_bs[0].tolist()
        global_seg_ids = analysis.seg_ids_bs[0].tolist()
        ownership = _index_rank_ownership(
            rank_plan.token_layout_index, parent_tok, s_global
        )
        local_padded = ownership.valid_counts[my_rank]
        if isinstance(pos_hint, Tensor) and pos_hint.ndim >= 2:
            local_padded = max(local_padded, int(pos_hint.shape[-1]))
        sconv_plan, local_depths, local_segs = _build_cp_sconv_plan(
            ownership,
            parent_tok,
            global_depths,
            global_seg_ids,
            my_rank=my_rank,
            local_padded=local_padded,
            sconv_width=sconv_width,
            cp_group=cp_group,
            device=device,
        )
        local_kv_plan = _build_cp_local_kv_plan(
            ownership,
            parent_tok,
            global_depths,
            global_seg_ids,
            local_depths,
            local_segs,
            my_rank=my_rank,
            local_padded=local_padded,
            sliding_window=sliding_window,
            cp_group=cp_group,
            device=device,
        )
        full_kv_plan = _build_cp_full_kv_plan(
            ownership,
            depths_dev,
            seg_ids_dev,
            my_rank=my_rank,
            local_padded=local_padded,
            s_global=s_global,
            cp_group=cp_group,
            device=device,
        )
        q_depths_t = torch.tensor([local_depths], dtype=torch.int64, device=device)
        q_seg_t = torch.tensor([local_segs], dtype=torch.int64, device=device)
        cp_size = ownership.cp_size

    ownership_sig = tuple(
        tuple(
            (int(g_start), int(g_end), int(l_start))
            for g_start, g_end, l_start in ranges
        )
        for ranges in rank_plan.token_layout_index.ownership_ranges_by_rank
    )
    return Inkling2PrefixTreeState(
        positions=q_depths_t.transpose(0, 1).contiguous(),
        q_depths=q_depths_t,
        kv_depths=depths_dev,
        q_seg_ids=q_seg_t,
        kv_seg_ids=seg_ids_dev,
        is_ancestor=analysis.is_ancestor.to(device=device),
        sconv_plan=sconv_plan,
        structure_signature=(
            "cp",
            my_rank,
            cp_size,
            local_padded,
            s_global,
            int(sliding_window),
            ownership_sig,
            analysis.sig_rows,
        ),
        local_kv_plan=local_kv_plan,
        full_kv_plan=full_kv_plan,
    )


def _causal_fallback_state(
    *,
    seq_len: int,
    batch: int,
    device: torch.device,
    sconv_width: int = 4,
    cu_seqlens: Tensor | None = None,
) -> Inkling2PrefixTreeState:
    if cu_seqlens is None:
        group_ids = torch.zeros((batch, seq_len), dtype=torch.int64)
        parent_ids = torch.zeros((batch, seq_len), dtype=torch.int64)
    else:
        if batch != 1:
            raise ValueError("Packed cu_seqlens requires batch size 1")
        bounds = cu_seqlens.detach().cpu().flatten().tolist()
        group_ids = torch.full((1, seq_len), -1, dtype=torch.int64)
        parent_ids = torch.full((1, seq_len), -1, dtype=torch.int64)
        for doc_idx in range(len(bounds) - 1):
            start = int(bounds[doc_idx])
            end = min(seq_len, int(bounds[doc_idx + 1]))
            if end > start:
                group_ids[0, start:end] = doc_idx
                parent_ids[0, start:end] = doc_idx
    return build_inkling2_prefix_tree_state(
        group_ids=group_ids,
        parent_ids=parent_ids,
        device=device,
        sconv_width=sconv_width,
    )


def require_inkling2_state(attention_bias: Any) -> Inkling2PrefixTreeState | None:
    model_state = getattr(attention_bias, "model_state", None)
    state = model_state.get("inkling2") if isinstance(model_state, dict) else None
    if state is None:
        return None
    if not isinstance(state, Inkling2PrefixTreeState):
        raise TypeError(
            f"Expected Inkling2PrefixTreeState, got {type(state).__name__}."
        )
    return state


def resolve_inkling2_state(
    attention_bias: Any,
    packed_seq_params: Any,
    *,
    seq_len: int,
    batch: int,
    device: torch.device,
    sconv_width: int,
) -> Inkling2PrefixTreeState:
    state = require_inkling2_state(attention_bias)
    if state is not None:
        return state
    cu = None
    if packed_seq_params is not None:
        cu = getattr(packed_seq_params, "cu_seqlens_q_padded", None)
        if cu is None:
            cu = getattr(packed_seq_params, "cu_seqlens_q", None)
    return _causal_fallback_state(
        seq_len=seq_len,
        batch=batch,
        device=device,
        sconv_width=sconv_width,
        cu_seqlens=cu,
    )


__all__ = [
    "INKLING2_PAIRED_KV_A2A_ENV",
    "INKLING2_VECTORIZED_PREFIX_TREE_ENV",
    "CpKvExchangePlan",
    "Inkling2PrefixTreeState",
    "_build_segment_ancestor_tables",
    "build_inkling2_context_parallel_state",
    "build_inkling2_prefix_tree_state",
    "inkling2_paired_kv_a2a_enabled",
    "inkling2_vectorized_prefix_tree_enabled",
    "require_inkling2_state",
    "resolve_inkling2_state",
]
