"""CPU-safe prefix-tree state and Context Parallel K/V exchange planning for Inkling 2."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from torch import Tensor

from art.megatron.inkling2.ops import (
    PrefixTreeSconvPlan,
    build_sconv_plan_from_parents,
    cp_exchange_rows,
)


@dataclass(frozen=True)
class CpKvExchangePlan:
    """Precomputed K/V exchange plan for CP > 1 (either local halo or full all-to-all gather)."""

    mode: Literal["halo", "all_gather"]
    cp_group: Any
    kv_depths: Tensor  # [1, S_kv] int64
    kv_seg_ids: Tensor  # [1, S_kv] int64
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
    """Per-batch prefix-tree metadata for Inkling 2 short convs, relative bias, and CP."""

    positions: Tensor  # [S_local, B] int64 logical depth (for tau & simple lag)
    q_depths: Tensor  # [B, S_q] int64 logical depth
    kv_depths: Tensor  # [B, S_kv_default] int64 (CP=1: same as q_depths; CP>1: global)
    q_seg_ids: Tensor  # [B, S_q] int64 dense segment id (0..G-1, -1 for padding)
    kv_seg_ids: Tensor  # [B, S_kv_default] int64
    is_ancestor: Tensor  # [B, G_max, G_max] bool (is_ancestor[b, q_seg, kv_seg])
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
    """Single-pass prefix-tree analysis producing parent pointers, depths, dense segments, and ancestors."""
    batch, seq_len = int(group_ids.shape[0]), int(group_ids.shape[1])
    g_rows = group_ids.detach().cpu().tolist()
    p_rows = parent_ids.detach().cpu().tolist()

    parent_toks_by_row: list[list[int]] = []
    depths_out = torch.zeros((batch, seq_len), dtype=torch.int64)
    seg_ids_out = torch.full((batch, seq_len), -1, dtype=torch.int64)
    per_row_anc: list[list[list[bool]]] = []
    max_groups = 1
    sig_rows: list[tuple[Any, ...]] = []

    for b in range(batch):
        g_list = g_rows[b]
        p_list = p_rows[b]
        parent_tok = [-1] * seq_len
        depths = [0] * seq_len
        last_tok_of_group: dict[int, int] = {}
        gid_to_dense: dict[int, int] = {}
        parent_dense: list[int] = []
        seg_runs: list[tuple[int, int, int, int]] = []

        idx = 0
        while idx < seq_len:
            gid = int(g_list[idx])
            pid = int(p_list[idx])
            if gid < 0:
                idx += 1
                continue
            seg_start = idx
            while idx < seq_len and int(g_list[idx]) == gid and int(p_list[idx]) == pid:
                idx += 1
            seg_end = idx

            has_parent = pid >= 0 and pid != gid
            if has_parent and pid in last_tok_of_group:
                anc = last_tok_of_group[pid]
                base_depth = depths[anc] + 1
            else:
                anc = -1
                base_depth = 0

            for offset, tok in enumerate(range(seg_start, seg_end)):
                parent_tok[tok] = anc if offset == 0 else tok - 1
                depths[tok] = base_depth + offset
            last_tok_of_group[gid] = seg_end - 1

            if gid not in gid_to_dense:
                dense_id = len(gid_to_dense)
                gid_to_dense[gid] = dense_id
                parent_dense.append(gid_to_dense.get(pid, -1) if has_parent else -1)
            else:
                dense_id = gid_to_dense[gid]
            seg_ids_out[b, seg_start:seg_end] = dense_id
            seg_runs.append((seg_start, seg_end, dense_id, parent_dense[dense_id]))

        parent_toks_by_row.append(parent_tok)
        depths_out[b] = torch.tensor(depths, dtype=torch.int64)

        n_groups = max(1, len(gid_to_dense))
        max_groups = max(max_groups, n_groups)
        anc_mat = [[False] * n_groups for _ in range(n_groups)]
        for g in range(len(gid_to_dense)):
            cur = g
            while cur >= 0 and not anc_mat[g][cur]:
                anc_mat[g][cur] = True
                cur = parent_dense[cur]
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
    """Build exact CP=1 prefix-tree state for Inkling 2 attention & short convolutions."""
    if group_ids.ndim != 2 or parent_ids.shape != group_ids.shape:
        raise ValueError(
            f"Inkling2 prefix-tree expects matching 2D [B, S], got {tuple(group_ids.shape)}"
        )
    group_ids_cpu = group_ids.detach().to(device="cpu", dtype=torch.int64)
    parent_ids_cpu = parent_ids.detach().to(device="cpu", dtype=torch.int64)
    analysis = _analyze_prefix_tree(group_ids_cpu, parent_ids_cpu)
    sconv_plan = build_sconv_plan_from_parents(
        group_ids=group_ids_cpu,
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
    """Build exact CP > 1 prefix-tree state with 3-row sconv halo, SWA-1024 KV halo, and full K/V gather."""
    group_ids_cpu = group_ids.detach().to(device="cpu", dtype=torch.int64)
    parent_ids_cpu = parent_ids.detach().to(device="cpu", dtype=torch.int64)
    if int(group_ids_cpu.shape[0]) != 1:
        raise ValueError(
            f"Inkling2 context parallel requires packed B=1, got shape {tuple(group_ids_cpu.shape)}"
        )

    cp_group = context_parallel_state.cp_group
    rank_plan = context_parallel_state.rank_plan
    layout_index = rank_plan.token_layout_index
    cp_size = len(layout_index.ownership_ranges_by_rank)
    my_rank = int(rank_plan.rank)
    s_global = int(group_ids_cpu.shape[1])

    # ART CP dispatches each rank to its own local length (valid_counts[my_rank]
    # rounded up to pad_multiple), which need NOT equal max(valid_counts) across ranks.
    valid_counts = [int(c) for c in layout_index.token_counts_by_rank]
    local_valid = valid_counts[my_rank]
    local_padded = local_valid
    pos_hint = (
        input_pos
        if isinstance(input_pos, Tensor)
        else getattr(context_parallel_state, "input_pos", None)
    )
    if isinstance(pos_hint, Tensor) and pos_hint.ndim >= 2:
        local_padded = max(local_padded, int(pos_hint.shape[-1]))

    owner_rank = [-1] * s_global
    owner_local_row = [-1] * s_global
    rank_local_to_global: list[list[int]] = [
        [-1] * valid_counts[r] for r in range(cp_size)
    ]
    for r, ranges in enumerate(layout_index.ownership_ranges_by_rank):
        for g_start, g_end, l_start in ranges:
            for offset, g in enumerate(range(int(g_start), int(g_end))):
                if 0 <= g < s_global:
                    owner_rank[g] = r
                    owner_local_row[g] = int(l_start) + offset
                    if int(l_start) + offset < valid_counts[r]:
                        rank_local_to_global[r][int(l_start) + offset] = g

    analysis = _analyze_prefix_tree(group_ids_cpu, parent_ids_cpu)
    parent_tok = analysis.parent_toks_by_row[0]
    global_depths = analysis.depths_bs[0].tolist()
    global_seg_ids = analysis.seg_ids_bs[0].tolist()

    # Precompute how many consecutive ancestors (including g itself) share owner_rank[g].
    # Whenever own_run[g] > max_lag, all max_lag ancestors are guaranteed local to dst_r.
    own_run = [0] * s_global
    for g in range(s_global):
        r = owner_rank[g]
        if r < 0:
            continue
        p = parent_tok[g]
        own_run[g] = own_run[p] + 1 if (0 <= p < g and owner_rank[p] == r) else 1

    def _build_tree_halo_exchange(
        max_lag: int,
    ) -> tuple[list[int], list[int], list[int], dict[int, int]]:
        """Return (my_send_local_rows, send_splits, recv_splits, remote_global_to_recv_offset)."""
        needed_by: list[list[set[int]]] = [
            [set() for _ in range(cp_size)] for _ in range(cp_size)
        ]
        for dst_r in range(cp_size):
            for l_idx in range(valid_counts[dst_r]):
                g = rank_local_to_global[dst_r][l_idx]
                if g < 0 or global_seg_ids[g] < 0 or own_run[g] > max_lag:
                    continue
                cur = parent_tok[g]
                steps = 1
                while cur >= 0 and steps <= max_lag:
                    src_r = owner_rank[cur]
                    if src_r >= 0 and src_r != dst_r:
                        needed_by[dst_r][src_r].add(cur)
                    cur = parent_tok[cur]
                    steps += 1

        send_local_rows: list[int] = []
        send_splits: list[int] = []
        for dst_r in range(cp_size):
            toks = sorted(needed_by[dst_r][my_rank])
            send_splits.append(len(toks))
            send_local_rows.extend(owner_local_row[g] for g in toks)

        recv_splits: list[int] = []
        remote_global_to_offset: dict[int, int] = {}
        recv_cursor = 0
        for src_r in range(cp_size):
            toks = sorted(needed_by[my_rank][src_r])
            recv_splits.append(len(toks))
            for g in toks:
                remote_global_to_offset[g] = recv_cursor
                recv_cursor += 1
        return send_local_rows, send_splits, recv_splits, remote_global_to_offset

    # 1) Tree-aware 3-row short-conv halo
    sconv_send, sconv_send_splits, sconv_recv_splits, sconv_remote_map = (
        _build_tree_halo_exchange(sconv_width - 1)
    )
    lag_sources = torch.full((sconv_width, local_padded), -1, dtype=torch.int64)
    local_depths_list = [0] * local_padded
    local_seg_list = [-1] * local_padded
    for l_idx in range(local_valid):
        g = rank_local_to_global[my_rank][l_idx]
        if g < 0 or global_seg_ids[g] < 0:
            continue
        local_depths_list[l_idx] = global_depths[g]
        local_seg_list[l_idx] = global_seg_ids[g]
        cur = g
        for lag in range(sconv_width):
            if owner_rank[cur] == my_rank:
                lag_sources[lag, l_idx] = owner_local_row[cur]
            else:
                lag_sources[lag, l_idx] = local_padded + sconv_remote_map[cur]
            cur = parent_tok[cur]
            if cur < 0:
                break

    sconv_plan = PrefixTreeSconvPlan(
        lag_sources=lag_sources.to(device=device),
        cp_group=cp_group,
        send_indices=torch.tensor(sconv_send, dtype=torch.int64, device=device),
        send_splits=tuple(sconv_send_splits),
        recv_splits=tuple(sconv_recv_splits),
    )

    # 2) Tree-aware local SWA-1024 KV halo
    swa_send, swa_send_splits, swa_recv_splits, swa_remote_map = (
        _build_tree_halo_exchange(max(0, sliding_window - 1))
    )
    n_swa_remote = len(swa_remote_map)
    swa_kv_depths = list(local_depths_list) + [0] * n_swa_remote
    swa_kv_segs = list(local_seg_list) + [-1] * n_swa_remote
    for g, offset in swa_remote_map.items():
        swa_kv_depths[local_padded + offset] = global_depths[g]
        swa_kv_segs[local_padded + offset] = global_seg_ids[g]
    local_kv_plan = CpKvExchangePlan(
        mode="halo",
        cp_group=cp_group,
        kv_depths=torch.tensor([swa_kv_depths], dtype=torch.int64, device=device),
        kv_seg_ids=torch.tensor([swa_kv_segs], dtype=torch.int64, device=device),
        send_indices=torch.tensor(swa_send, dtype=torch.int64, device=device),
        send_splits=tuple(swa_send_splits),
        recv_splits=tuple(swa_recv_splits),
    )

    # 3) Full-attention global K/V all-gather (supports uneven per-rank lengths via all_to_all)
    rank_offsets: list[int] = []
    cur_offset = 0
    for count in valid_counts:
        rank_offsets.append(cur_offset)
        cur_offset += count
    gather_order_list = [0] * s_global
    for g in range(s_global):
        r = owner_rank[g]
        lr = owner_local_row[g]
        if r >= 0 and lr >= 0:
            gather_order_list[g] = rank_offsets[r] + lr
    full_send_indices = torch.arange(
        local_valid, dtype=torch.int64, device=device
    ).repeat(cp_size)
    full_kv_plan = CpKvExchangePlan(
        mode="all_gather",
        cp_group=cp_group,
        kv_depths=analysis.depths_bs.to(device=device),
        kv_seg_ids=analysis.seg_ids_bs.to(device=device),
        send_indices=full_send_indices,
        send_splits=(local_valid,) * cp_size,
        recv_splits=tuple(valid_counts),
        gather_order=torch.tensor(gather_order_list, dtype=torch.int64, device=device),
        expected_local_tokens=local_padded,
    )

    q_depths_t = torch.tensor([local_depths_list], dtype=torch.int64, device=device)
    q_seg_t = torch.tensor([local_seg_list], dtype=torch.int64, device=device)
    positions_sb = q_depths_t.transpose(0, 1).contiguous()
    return Inkling2PrefixTreeState(
        positions=positions_sb,
        q_depths=q_depths_t,
        kv_depths=analysis.depths_bs.to(device=device),
        q_seg_ids=q_seg_t,
        kv_seg_ids=analysis.seg_ids_bs.to(device=device),
        is_ancestor=analysis.is_ancestor.to(device=device),
        sconv_plan=sconv_plan,
        structure_signature=(
            "cp",
            my_rank,
            cp_size,
            local_padded,
            s_global,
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
    """Fallback Inkling2PrefixTreeState when called without ART's PrefixTreeAttentionState."""
    if cu_seqlens is None:
        group_ids = torch.zeros((batch, seq_len), dtype=torch.int64)
        parent_ids = torch.full((batch, seq_len), -1, dtype=torch.int64)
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
    """Return attached ``Inkling2PrefixTreeState`` or build a causal fallback from ``packed_seq_params``."""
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
