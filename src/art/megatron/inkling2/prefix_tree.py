from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple

import torch
from torch import Tensor

from art.megatron.inkling2.ops import (
    PrefixTreeSconvPlan,
    build_sconv_plan_from_parents,
    cp_exchange_rows,
)
from art.megatron.prefix_tree import parse_prefix_tree_row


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
    parent_toks_by_row: list[list[int]]
    depths_bs: Tensor
    seg_ids_bs: Tensor
    is_ancestor: Tensor
    sig_rows: tuple[Any, ...]


def _analyze_prefix_tree(
    group_ids: Tensor,
    parent_ids: Tensor,
) -> _PrefixTreeAnalysis:
    batch, seq_len = int(group_ids.shape[0]), int(group_ids.shape[1])
    group_ids_cpu = group_ids.detach().to(device="cpu", dtype=torch.int64)
    parent_ids_cpu = parent_ids.detach().to(device="cpu", dtype=torch.int64)

    parent_toks_by_row: list[list[int]] = []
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

        parent_toks_by_row.append(parent_tok)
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
    sconv_plan = build_sconv_plan_from_parents(
        group_ids=analysis.seg_ids_bs,
        parent_toks_by_row=analysis.parent_toks_by_row,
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
    parent_tok = analysis.parent_toks_by_row[0]
    global_depths = analysis.depths_bs[0].tolist()
    global_seg_ids = analysis.seg_ids_bs[0].tolist()
    ownership = _index_rank_ownership(
        rank_plan.token_layout_index, parent_tok, s_global
    )

    local_padded = ownership.valid_counts[my_rank]
    pos_hint = (
        input_pos
        if isinstance(input_pos, Tensor)
        else getattr(context_parallel_state, "input_pos", None)
    )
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
    depths_dev = analysis.depths_bs.to(device=device)
    seg_ids_dev = analysis.seg_ids_bs.to(device=device)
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
            ownership.cp_size,
            local_padded,
            s_global,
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
    "CpKvExchangePlan",
    "Inkling2PrefixTreeState",
    "_build_segment_ancestor_tables",
    "build_inkling2_context_parallel_state",
    "build_inkling2_prefix_tree_state",
    "require_inkling2_state",
    "resolve_inkling2_state",
]
