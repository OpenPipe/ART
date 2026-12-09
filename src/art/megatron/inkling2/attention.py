"""Inkling 2 relative-bias FlexAttention + sink + short convolutions + Prefix-Tree & CP.

Key properties:
  - 6 LoRA target projections (`wq_du`, `wr_du`, `gate_attn`, `wk_dv`, `wv_dv`, `wo_ud`)
    plus permanently frozen `attn_sink_proj`.
  - L2-clipping on Q, K, and R, with full-layer length scaling ``tau`` applied to BOTH
    clipped BF16 Q and clipped BF16 R in FP32 -> BF16 (matching HF `modeling_inkling2.py`).
  - Weightless RMSNorm on V.
  - Static (`W=4`, `1/sqrt(5)`) & dynamic (`W=4`, `1/sqrt(9)`) causal short convolutions
    using exact prefix-tree ancestor indices (zero cross-document or cross-branch leakage).
  - FlexAttention (`enable_gqa=True, scale=head_dim**-0.5, return_lse=True`) with tree-depth
    relative bias `score_mod`, outside-softmax sink `out * sigmoid(lse - sink.float())`,
    Blackwell SM10x backward tile options, and bucket-padded lengths (`128` / `1024`).
  - CP > 1: 3-row tree-aware `sconv` halo, 1,023-token tree-aware local SWA-1024 KV halo,
    and 1-layer-at-a-time K/V all-gather on full-attention layers.
"""

from __future__ import annotations

from collections import OrderedDict
import copy
from dataclasses import dataclass, field
from typing import Any, cast

from megatron.core.extensions.transformer_engine import (
    TEColumnParallelLinear,
    TERowParallelLinear,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.layers import set_tensor_model_parallel_attributes
from megatron.core.tensor_parallel.mappings import (
    copy_to_tensor_model_parallel_region,
    gather_from_sequence_parallel_region,
    scatter_to_sequence_parallel_region,
)
from megatron.core.transformer.module import MegatronModule
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from art.megatron.inkling2.ops import (
    PrefixTreeSconvPlan,
    build_prefix_tree_sconv_plan,
    compute_prefix_tree_ancestors_and_depths,
    cp_exchange_rows,
    dynamic_short_conv,
    l2_clip,
    length_scaling_tau,
    raise_recompile_limits,
    static_short_conv,
    unweighted_rms_norm,
)

_FLEX_BLOCK = 128
_FLEX_BUCKET = 1024
_BLOCK_MASK_CACHE: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
_COMPILED_FLEX_ATTENTION: Any = None

_BLACKWELL_BACKWARD_KERNEL_OPTIONS: dict[str, Any] = {
    "bwd_BLOCK_M1": 32,
    "bwd_BLOCK_N1": 64,
    "bwd_BLOCK_M2": 64,
    "bwd_BLOCK_N2": 32,
    "bwd_num_warps": 4,
    "bwd_num_stages": 3,
}


def flex_padded_length(seq_len: int) -> int:
    """Bucketed sequence length for FlexAttention (`128` up to `1024`, then `1024`)."""
    if seq_len <= 0:
        return _FLEX_BLOCK
    step = _FLEX_BLOCK if seq_len <= _FLEX_BUCKET else _FLEX_BUCKET
    return -(-seq_len // step) * step


def _get_compiled_flex_attention() -> Any:
    global _COMPILED_FLEX_ATTENTION
    if _COMPILED_FLEX_ATTENTION is None:
        from torch.nn.attention.flex_attention import flex_attention

        raise_recompile_limits()
        _COMPILED_FLEX_ATTENTION = torch.compile(flex_attention, dynamic=False)
    return _COMPILED_FLEX_ATTENTION


def _flex_kernel_options(device: torch.device, head_dim: int) -> dict[str, Any] | None:
    if device.type != "cuda":
        return None
    major, _minor = torch.cuda.get_device_capability(device)
    if major == 10 and head_dim <= 128:
        return dict(_BLACKWELL_BACKWARD_KERNEL_OPTIONS)
    return None


@dataclass(frozen=True)
class CpKvExchangePlan:
    """Precomputed K/V exchange plan for CP > 1 (either local halo or full gather)."""

    mode: str  # "halo" or "all_gather"
    cp_group: Any
    kv_depths: Tensor  # [1, S_kv] int64
    kv_seg_ids: Tensor  # [1, S_kv] int64
    # For mode == "halo" (or uneven all_to_all):
    send_indices: Tensor | None = None
    send_splits: tuple[int, ...] = ()
    recv_splits: tuple[int, ...] = ()
    # For mode == "all_gather":
    gather_order: Tensor | None = None
    expected_local_tokens: int = 0

    def exchange_kv(self, tensor: Tensor) -> Tensor:
        """Transform local ``[S_local, B, Hkv, D]`` -> ``[S_kv, B, Hkv, D]``."""
        if self.mode == "all_gather" and self.gather_order is not None:
            if self.send_indices is not None:
                gathered = cp_exchange_rows(
                    tensor,
                    send_indices=self.send_indices,
                    send_splits=self.send_splits,
                    recv_splits=self.recv_splits,
                    cp_group=self.cp_group,
                )
                return gathered.index_select(0, self.gather_order)
            gathered = gather_from_sequence_parallel_region(
                tensor.contiguous(),
                tensor_parallel_output_grad=True,
                group=self.cp_group,
            )
            return gathered.index_select(0, self.gather_order)
        assert self.send_indices is not None
        remote = cp_exchange_rows(
            tensor,
            send_indices=self.send_indices,
            send_splits=self.send_splits,
            recv_splits=self.recv_splits,
            cp_group=self.cp_group,
        )
        if self.mode == "halo":
            return torch.cat((tensor, remote), dim=0)
        return remote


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


def _build_segment_ancestor_tables(
    group_ids: Tensor,
    parent_ids: Tensor,
) -> tuple[Tensor, Tensor, Tensor, tuple[Any, ...]]:
    """Build dense segment IDs, logical depths, and ancestor matrices for ``[B, S]`` rows."""
    batch, seq_len = int(group_ids.shape[0]), int(group_ids.shape[1])
    depths_out = torch.zeros((batch, seq_len), dtype=torch.int64)
    seg_ids_out = torch.full((batch, seq_len), -1, dtype=torch.int64)
    per_row_anc: list[list[list[bool]]] = []
    max_groups = 1
    sig_rows: list[tuple[Any, ...]] = []

    for b in range(batch):
        g_list = group_ids[b].detach().cpu().tolist()
        p_list = parent_ids[b].detach().cpu().tolist()
        _parent_tok, depths, _roots = compute_prefix_tree_ancestors_and_depths(
            group_ids[b], parent_ids[b]
        )
        depths_out[b] = torch.tensor(depths, dtype=torch.int64)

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
            if gid not in gid_to_dense:
                dense_id = len(gid_to_dense)
                gid_to_dense[gid] = dense_id
                parent_dense.append(
                    gid_to_dense.get(pid, -1) if pid >= 0 and pid != gid else -1
                )
            else:
                dense_id = gid_to_dense[gid]
            seg_ids_out[b, seg_start:seg_end] = dense_id
            seg_runs.append((seg_start, seg_end, dense_id, parent_dense[dense_id]))

        n_groups = max(1, len(gid_to_dense))
        max_groups = max(max_groups, n_groups)
        anc = [[False] * n_groups for _ in range(n_groups)]
        for g in range(len(gid_to_dense)):
            cur = g
            while cur >= 0 and not anc[g][cur]:
                anc[g][cur] = True
                cur = parent_dense[cur]
        per_row_anc.append(anc)
        sig_rows.append(tuple(seg_runs))

    is_ancestor = torch.zeros((batch, max_groups, max_groups), dtype=torch.bool)
    for b, anc in enumerate(per_row_anc):
        ng = len(anc)
        is_ancestor[b, :ng, :ng] = torch.tensor(anc, dtype=torch.bool)

    return depths_out, seg_ids_out, is_ancestor, tuple(sig_rows)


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
    sconv_plan, positions_sb = build_prefix_tree_sconv_plan(
        group_ids=group_ids_cpu,
        parent_ids=parent_ids_cpu,
        width=sconv_width,
        device=device,
    )
    depths_bs, seg_ids_bs, is_ancestor, sig_rows = _build_segment_ancestor_tables(
        group_ids_cpu, parent_ids_cpu
    )
    depths_dev = depths_bs.to(device=device)
    seg_dev = seg_ids_bs.to(device=device)
    return Inkling2PrefixTreeState(
        positions=positions_sb,
        q_depths=depths_dev,
        kv_depths=depths_dev,
        q_seg_ids=seg_dev,
        kv_seg_ids=seg_dev,
        is_ancestor=is_ancestor.to(device=device),
        sconv_plan=sconv_plan,
        structure_signature=(
            "cp1",
            int(group_ids_cpu.shape[0]),
            int(group_ids_cpu.shape[1]),
            sig_rows,
        ),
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
    if isinstance(input_pos, Tensor) and input_pos.ndim >= 2:
        local_padded = max(local_padded, int(input_pos.shape[-1]))
    else:
        cp_input_pos = getattr(context_parallel_state, "input_pos", None)
        if isinstance(cp_input_pos, Tensor) and cp_input_pos.ndim >= 2:
            local_padded = max(local_padded, int(cp_input_pos.shape[-1]))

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

    parent_tok, global_depths, _roots = compute_prefix_tree_ancestors_and_depths(
        group_ids_cpu[0], parent_ids_cpu[0]
    )
    depths_bs, seg_ids_bs, is_ancestor, sig_rows = _build_segment_ancestor_tables(
        group_ids_cpu, parent_ids_cpu
    )
    global_seg_ids = seg_ids_bs[0].tolist()

    # Precompute how many consecutive ancestors (including g itself) share owner_rank[g].
    # Whenever own_run[g] > max_lag, all max_lag ancestors are guaranteed local to dst_r.
    own_run = [0] * s_global
    for g in range(s_global):
        r = owner_rank[g]
        if r < 0:
            continue
        p = parent_tok[g]
        if 0 <= p < g and owner_rank[p] == r:
            own_run[g] = own_run[p] + 1
        else:
            own_run[g] = 1

    # Build per-rank remote-need tables for a given backward tree radius `max_lag`
    def _build_tree_halo_exchange(
        max_lag: int,
    ) -> tuple[list[int], list[int], list[int], dict[int, int]]:
        """Return (my_send_local_rows, send_splits, recv_splits, remote_global_to_recv_offset)."""
        # needed_by[dst_rank][src_rank] = sorted unique global tokens owned by src_rank needed by dst_rank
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
        kv_depths=depths_bs.to(device=device),
        kv_seg_ids=seg_ids_bs.to(device=device),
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
        kv_depths=depths_bs.to(device=device),
        q_seg_ids=q_seg_t,
        kv_seg_ids=seg_ids_bs.to(device=device),
        is_ancestor=is_ancestor.to(device=device),
        sconv_plan=sconv_plan,
        structure_signature=(
            "cp",
            my_rank,
            cp_size,
            local_padded,
            s_global,
            sig_rows,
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


def _get_or_create_block_mask(
    *,
    q_depths: Tensor,
    kv_depths: Tensor,
    q_seg_ids: Tensor,
    kv_seg_ids: Tensor,
    is_ancestor: Tensor,
    window: int | None,
    cache: dict[tuple[Any, ...], Any],
    cache_key: tuple[Any, ...],
) -> Any:
    cached = cache.get(cache_key)
    if cached is not None:
        return cached
    global_cached = _BLOCK_MASK_CACHE.get(cache_key)
    if global_cached is not None:
        _BLOCK_MASK_CACHE.move_to_end(cache_key)
        cache[cache_key] = global_cached
        return global_cached

    from torch.nn.attention.flex_attention import BlockMask, _dense_to_ordered

    batch = int(q_depths.shape[0])
    q_len = int(q_depths.shape[1])
    kv_len = int(kv_depths.shape[1])
    device = q_depths.device

    def mask_mod(b, h, q_idx, kv_idx):
        del h
        qs = q_seg_ids[b, q_idx]
        ks = kv_seg_ids[b, kv_idx]
        anc = is_ancestor[b, qs.clamp(min=0), ks.clamp(min=0)]
        dist = q_depths[b, q_idx] - kv_depths[b, kv_idx]
        visible = (qs >= 0) & (ks >= 0) & anc & (dist >= 0)
        if window is not None:
            visible = visible & (dist < window)
        return visible

    # Build sparse block tables directly at block granularity (128x128) so 262K
    # contexts never materialize a dense [Q_LEN, KV_LEN] boolean matrix (~128 GiB).
    block = _FLEX_BLOCK
    q_blocks = max(1, (q_len + block - 1) // block)
    k_blocks = max(1, (kv_len + block - 1) // block)
    q_pad_len = q_blocks * block - q_len
    k_pad_len = k_blocks * block - kv_len
    qs_pad = F.pad(q_seg_ids, (0, q_pad_len), value=-1) if q_pad_len > 0 else q_seg_ids
    qd_pad = F.pad(q_depths, (0, q_pad_len), value=0) if q_pad_len > 0 else q_depths
    ks_pad = (
        F.pad(kv_seg_ids, (0, k_pad_len), value=-1) if k_pad_len > 0 else kv_seg_ids
    )
    kd_pad = F.pad(kv_depths, (0, k_pad_len), value=0) if k_pad_len > 0 else kv_depths

    qs_b = qs_pad.view(batch, q_blocks, block)
    qd_b = qd_pad.view(batch, q_blocks, block)
    ks_b = ks_pad.view(batch, k_blocks, block)
    kd_b = kd_pad.view(batch, k_blocks, block)

    q_valid = qs_b >= 0
    k_valid = ks_b >= 0
    q_any_valid = q_valid.any(dim=-1)
    k_any_valid = k_valid.any(dim=-1)
    q_all_valid = q_valid.all(dim=-1)
    k_all_valid = k_valid.all(dim=-1)

    num_groups = int(is_ancestor.shape[1])
    q_seg_has = torch.zeros(
        (batch, q_blocks, num_groups), dtype=torch.float32, device=device
    )
    q_seg_has.scatter_add_(2, qs_b.clamp(min=0), q_valid.float())
    k_seg_has = torch.zeros(
        (batch, k_blocks, num_groups), dtype=torch.float32, device=device
    )
    k_seg_has.scatter_add_(2, ks_b.clamp(min=0), k_valid.float())
    any_anc = (
        torch.bmm(
            torch.bmm((q_seg_has > 0).float(), is_ancestor.float()),
            (k_seg_has > 0).float().transpose(1, 2),
        )
        > 0
    )

    q_seg_min = qs_b.amin(dim=-1)
    q_seg_max = qs_b.amax(dim=-1)
    k_seg_min = ks_b.amin(dim=-1)
    k_seg_max = ks_b.amax(dim=-1)
    q_uniform = q_all_valid & (q_seg_min == q_seg_max)
    k_uniform = k_all_valid & (k_seg_min == k_seg_max)
    batch_idx = torch.arange(batch, device=device)[:, None, None]
    all_anc = (
        q_uniform.unsqueeze(2)
        & k_uniform.unsqueeze(1)
        & is_ancestor[
            batch_idx,
            q_seg_min.clamp(min=0).unsqueeze(2),
            k_seg_min.clamp(min=0).unsqueeze(1),
        ]
    )

    big_pos = 1 << 60
    q_dmin = torch.where(q_valid, qd_b, big_pos).amin(dim=-1)
    q_dmax = torch.where(q_valid, qd_b, -big_pos).amax(dim=-1)
    k_dmin = torch.where(k_valid, kd_b, big_pos).amin(dim=-1)
    k_dmax = torch.where(k_valid, kd_b, -big_pos).amax(dim=-1)

    any_dist = (
        q_any_valid.unsqueeze(2)
        & k_any_valid.unsqueeze(1)
        & (q_dmax.unsqueeze(2) >= k_dmin.unsqueeze(1))
    )
    all_dist = (
        q_all_valid.unsqueeze(2)
        & k_all_valid.unsqueeze(1)
        & (q_dmin.unsqueeze(2) >= k_dmax.unsqueeze(1))
    )
    if window is not None:
        win = int(window)
        any_dist = any_dist & (q_dmin.unsqueeze(2) < k_dmax.unsqueeze(1) + win)
        all_dist = all_dist & (q_dmax.unsqueeze(2) < k_dmin.unsqueeze(1) + win)

    any_vis = any_anc & any_dist
    full_vis = all_anc & all_dist
    partial_vis = any_vis & (~full_vis)

    kv_num_blocks, kv_indices = _dense_to_ordered(partial_vis.unsqueeze(1))
    full_kv_num_blocks, full_kv_indices = _dense_to_ordered(full_vis.unsqueeze(1))
    mask = BlockMask.from_kv_blocks(
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
        BLOCK_SIZE=(block, block),
        mask_mod=mask_mod,
        seq_lengths=(q_len, kv_len),
    )
    cache[cache_key] = mask
    _BLOCK_MASK_CACHE[cache_key] = mask
    while len(_BLOCK_MASK_CACHE) > 16:
        _BLOCK_MASK_CACHE.popitem(last=False)
    return mask


def _eager_relative_sink_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    rel_logits: Tensor,
    sink: Tensor,
    *,
    q_depths: Tensor,
    kv_depths: Tensor,
    q_seg_ids: Tensor,
    kv_seg_ids: Tensor,
    is_ancestor: Tensor,
    window: int | None,
    out_dtype: torch.dtype,
) -> Tensor:
    """Exact FP32 eager reference for CPU unit tests (handles arbitrary prefix trees)."""
    q_len, batch, heads, head_dim = (int(d) for d in query.shape)
    kv_len = int(key.shape[0])
    kv_heads = int(key.shape[2])
    repeat = heads // kv_heads
    extent = int(rel_logits.shape[-1])

    q = query.float().permute(1, 2, 0, 3)  # [B, Hq, S_q, D]
    k = key.float().repeat_interleave(repeat, dim=2).permute(1, 2, 0, 3)
    v = value.float().repeat_interleave(repeat, dim=2).permute(1, 2, 0, 3)

    scores = torch.einsum("bhqd,bhkd->bhqk", q, k) * (head_dim**-0.5)
    dist = q_depths[:, :, None] - kv_depths[:, None, :]  # [B, S_q, S_kv]
    gather_idx = (
        dist.clamp(0, extent - 1).unsqueeze(1).expand(batch, heads, q_len, kv_len)
    )
    bias = torch.gather(rel_logits.float(), 3, gather_idx)
    in_range = ((dist >= 0) & (dist < extent)).unsqueeze(1)
    scores = scores + torch.where(in_range, bias, torch.zeros_like(bias))

    qs = q_seg_ids[:, :, None]  # [B, S_q, 1]
    ks = kv_seg_ids[:, None, :]  # [B, 1, S_kv]
    b_idx = torch.arange(batch, device=query.device)[:, None, None]
    anc = is_ancestor[b_idx, qs.clamp(min=0), ks.clamp(min=0)]
    visible = (qs >= 0) & (ks >= 0) & anc & (dist >= 0)
    if window is not None:
        visible = visible & (dist < window)
    scores = scores.masked_fill(~visible.unsqueeze(1), float("-inf"))

    combined = torch.cat((scores, sink.float().unsqueeze(-1)), dim=-1)
    probs = torch.softmax(combined, dim=-1)[..., :kv_len]
    out = torch.einsum("bhqk,bhkd->bhqd", probs, v)
    return out.permute(2, 0, 1, 3).to(out_dtype)


def _largest_divisor_at_most(n: int, limit: int) -> int:
    limit = max(1, min(n, int(limit)))
    for cand in range(limit, 0, -1):
        if n % cand == 0:
            return cand
    return 1


def _plan_flex_head_chunks(
    *,
    batch: int,
    n_q: int,
    n_kv: int,
    pad_q_len: int,
    extent: int,
    max_rel_elems: int = 1 << 30,
) -> list[tuple[int, int, int, int]]:
    """Partition ``(n_q, n_kv)`` into uniform GQA head chunks so ``rel_logits`` stays < 2^30 elems.

    Prevents Triton FlexAttention backward int32 stride overflow (``Scalar >= 2^31``)
    and caps peak ``rel_logits`` HBM to <= 2 GiB at 131K–262K sequence lengths while
    keeping every chunk identical in shape for single-kernel ``torch.compile`` reuse.
    """
    b_factor = 1 if batch == 1 else batch
    elems_per_head = max(1, b_factor * pad_q_len * extent)
    max_q = max(1, int(max_rel_elems) // elems_per_head)
    if n_q <= max_q:
        return [(0, n_q, 0, n_kv)]

    gqa = n_q // n_kv
    if gqa <= max_q:
        kv_step = _largest_divisor_at_most(n_kv, max_q // gqa)
        return [
            (kv0 * gqa, (kv0 + kv_step) * gqa, kv0, kv0 + kv_step)
            for kv0 in range(0, n_kv, kv_step)
        ]

    q_step = _largest_divisor_at_most(gqa, max_q)
    chunks: list[tuple[int, int, int, int]] = []
    for kv_i in range(n_kv):
        base = kv_i * gqa
        for off in range(0, gqa, q_step):
            chunks.append((base + off, base + off + q_step, kv_i, kv_i + 1))
    return chunks


def relative_sink_flex_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    rel_logits: Tensor | None,
    sink: Tensor,
    *,
    rel: Tensor | None = None,
    rel_logits_proj: Tensor | None = None,
    q_depths: Tensor,
    kv_depths: Tensor,
    q_seg_ids: Tensor,
    kv_seg_ids: Tensor,
    is_ancestor: Tensor,
    window: int | None,
    block_mask_cache: dict[tuple[Any, ...], Any],
    structure_signature: tuple[Any, ...],
    out_dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Run FlexAttention (CUDA) or eager reference (CPU) with tree-depth relative bias + sink."""
    if not query.is_cuda:
        if rel_logits is None:
            assert rel is not None and rel_logits_proj is not None
            rel_logits = torch.einsum("sbhd,de->bhse", rel, rel_logits_proj)
        return _eager_relative_sink_attention(
            query,
            key,
            value,
            rel_logits,
            sink,
            q_depths=q_depths,
            kv_depths=kv_depths,
            q_seg_ids=q_seg_ids,
            kv_seg_ids=kv_seg_ids,
            is_ancestor=is_ancestor,
            window=window,
            out_dtype=out_dtype,
        )

    q_len = int(query.shape[0])
    batch = int(query.shape[1])
    n_q = int(query.shape[2])
    head_dim = int(query.shape[-1])
    kv_len = int(key.shape[0])
    n_kv = int(key.shape[2])
    if rel_logits is not None:
        extent = int(rel_logits.shape[-1])
    else:
        assert rel is not None and rel_logits_proj is not None
        extent = int(rel_logits_proj.shape[-1])

    pad_q_len = flex_padded_length(q_len)
    pad_kv_len = flex_padded_length(kv_len)
    q_pad = pad_q_len - q_len
    kv_pad = pad_kv_len - kv_len

    if q_pad > 0:
        query = F.pad(query, (0, 0, 0, 0, 0, 0, 0, q_pad))
        if rel_logits is not None:
            rel_logits = F.pad(rel_logits, (0, 0, 0, q_pad))
        if rel is not None:
            rel = F.pad(rel, (0, 0, 0, 0, 0, 0, 0, q_pad))
        sink = F.pad(sink, (0, q_pad))
        q_depths = F.pad(q_depths, (0, q_pad), value=0)
        q_seg_ids = F.pad(q_seg_ids, (0, q_pad), value=-1)
    if kv_pad > 0:
        key = F.pad(key, (0, 0, 0, 0, 0, 0, 0, kv_pad))
        value = F.pad(value, (0, 0, 0, 0, 0, 0, 0, kv_pad))
        kv_depths = F.pad(kv_depths, (0, kv_pad), value=0)
        kv_seg_ids = F.pad(kv_seg_ids, (0, kv_pad), value=-1)

    cache_key = (
        structure_signature,
        window,
        pad_q_len,
        pad_kv_len,
        str(query.device),
    )
    block_mask = _get_or_create_block_mask(
        q_depths=q_depths,
        kv_depths=kv_depths,
        q_seg_ids=q_seg_ids,
        kv_seg_ids=kv_seg_ids,
        is_ancestor=is_ancestor,
        window=window,
        cache=block_mask_cache,
        cache_key=cache_key,
    )

    q_bhqd = query.permute(1, 2, 0, 3).contiguous()
    k_bhkd = key.permute(1, 2, 0, 3).contiguous()
    v_bhkd = value.permute(1, 2, 0, 3).contiguous()
    rel_bhqd = rel.permute(1, 2, 0, 3).contiguous() if rel is not None else None
    kernel_opts = _flex_kernel_options(q_bhqd.device, head_dim)
    flex_fn = _get_compiled_flex_attention()

    def _run_chunk(
        q_c: Tensor,
        k_c: Tensor,
        v_c: Tensor,
        rl_c: Tensor,
        sink_c: Tensor,
    ) -> Tensor:
        if batch == 1:
            rl_3d = rl_c[0]

            def score_mod(score, b, h, q_idx, kv_idx):
                dist = q_depths[b, q_idx] - kv_depths[b, kv_idx]
                bias = rl_3d[h, q_idx, torch.clamp(dist, 0, extent - 1)]
                return score + torch.where(
                    (dist >= 0) & (dist < extent), bias.to(score.dtype), 0.0
                )
        else:

            def score_mod(score, b, h, q_idx, kv_idx):
                dist = q_depths[b, q_idx] - kv_depths[b, kv_idx]
                bias = rl_c[b, h, q_idx, torch.clamp(dist, 0, extent - 1)]
                return score + torch.where(
                    (dist >= 0) & (dist < extent), bias.to(score.dtype), 0.0
                )

        out_c, lse_c = flex_fn(
            q_c,
            k_c,
            v_c,
            score_mod=score_mod,
            block_mask=block_mask,
            enable_gqa=True,
            scale=head_dim**-0.5,
            return_lse=True,
            kernel_options=kernel_opts,
        )
        # Guard against all-masked padding rows where lse == -inf: sigmoid(-inf - sink) == 0.
        sink_scale = torch.sigmoid(lse_c.float() - sink_c.float()).unsqueeze(-1)
        return out_c.float() * sink_scale

    chunks = _plan_flex_head_chunks(
        batch=batch,
        n_q=n_q,
        n_kv=n_kv,
        pad_q_len=pad_q_len,
        extent=extent,
    )
    if len(chunks) == 1:
        if rel_logits is None:
            assert rel_bhqd is not None and rel_logits_proj is not None
            rel_logits = torch.matmul(rel_bhqd, rel_logits_proj)
        output = _run_chunk(q_bhqd, k_bhkd, v_bhkd, rel_logits, sink)
    else:
        from torch.utils.checkpoint import checkpoint as _torch_checkpoint

        out_parts: list[Tensor] = []
        use_ckpt = torch.is_grad_enabled() and rel_logits is None
        for q0, q1, kv0, kv1 in chunks:
            q_c = q_bhqd[:, q0:q1].contiguous()
            k_c = k_bhkd[:, kv0:kv1].contiguous()
            v_c = v_bhkd[:, kv0:kv1].contiguous()
            sink_c = sink[:, q0:q1].contiguous()
            if rel_logits is not None:
                rl_c = rel_logits[:, q0:q1].contiguous()
                out_parts.append(_run_chunk(q_c, k_c, v_c, rl_c, sink_c))
            else:
                assert rel_bhqd is not None and rel_logits_proj is not None
                rel_c = rel_bhqd[:, q0:q1].contiguous()
                if use_ckpt:

                    def _ckpt_chunk(
                        _q: Tensor,
                        _k: Tensor,
                        _v: Tensor,
                        _rel: Tensor,
                        _proj: Tensor,
                        _sink: Tensor,
                    ) -> Tensor:
                        _rl = torch.matmul(_rel, _proj)
                        return _run_chunk(_q, _k, _v, _rl, _sink)

                    out_c = cast(
                        Tensor,
                        _torch_checkpoint(
                            _ckpt_chunk,
                            q_c,
                            k_c,
                            v_c,
                            rel_c,
                            rel_logits_proj,
                            sink_c,
                            use_reentrant=False,
                            preserve_rng_state=False,
                        ),
                    )
                    out_parts.append(out_c)
                else:
                    rl_c = torch.matmul(rel_c, rel_logits_proj)
                    out_parts.append(_run_chunk(q_c, k_c, v_c, rl_c, sink_c))
        output = torch.cat(out_parts, dim=1)

    return output.permute(2, 0, 1, 3)[:q_len].to(out_dtype)


def _linear(module: nn.Module, x: Tensor, lora: nn.Module | None = None) -> Tensor:
    out, bias = module(x)
    if bias is not None:
        out = out + bias
    if lora is not None:
        out = out + lora(x)
    return out


def _tp_sharded_param(tensor: Tensor, partition_dim: int) -> nn.Parameter:
    param = nn.Parameter(tensor)
    set_tensor_model_parallel_attributes(param, True, partition_dim, 1)
    return param


class Inkling2SelfAttention(MegatronModule):
    """Inkling 2 attention module (local SWA-1024 or full attention) with 6 LoRA hooks."""

    def __init__(
        self,
        config: Any,
        submodules: Any = None,
        layer_number: int = 1,
        attn_mask_type: Any = None,
        cp_comm_type: str | None = None,
        pg_collection: ProcessGroupCollection | None = None,
        **_: Any,
    ) -> None:
        del submodules, attn_mask_type, cp_comm_type
        super().__init__(config=config)
        if pg_collection is None:
            pg_collection = ProcessGroupCollection.use_mpu_process_groups(
                required_pgs=["tp", "cp"]
            )
        self.pg_collection = pg_collection
        self.tp_group = pg_collection.tp
        self.tp_size = int(self.tp_group.size()) if self.tp_group is not None else 1
        self.cp_group = pg_collection.cp
        self.sequence_parallel = bool(getattr(config, "sequence_parallel", False))

        self.linear_config = copy.copy(config)
        self.linear_config.sequence_parallel = False

        self.layer_number = int(layer_number)
        self.layer_idx = self.layer_number - 1
        local_layers = set(getattr(config, "inkling2_local_layers", ()))
        self.is_local = self.layer_idx in local_layers

        self.num_heads = int(config.num_attention_heads)
        self.num_kv_heads = int(config.num_query_groups)
        self.head_dim = int(config.kv_channels)
        if self.num_heads % self.tp_size != 0 or self.num_kv_heads % self.tp_size != 0:
            raise ValueError(
                f"TP={self.tp_size} must divide num_heads={self.num_heads} and "
                f"num_kv_heads={self.num_kv_heads}"
            )
        self.local_heads = self.num_heads // self.tp_size
        self.local_kv_heads = self.num_kv_heads // self.tp_size

        self.rel_dim = int(getattr(config, "inkling2_rel_dim", 16))
        self.sliding_window = int(getattr(config, "inkling2_sliding_window", 1024))
        self.window: int | None = self.sliding_window if self.is_local else None
        self.rel_extent = (
            self.sliding_window
            if self.is_local
            else int(getattr(config, "inkling2_rel_extent", 1024))
        )
        self.conv_width = int(getattr(config, "inkling2_sconv_kernel_size", 4))
        self.qk_clip = float(
            getattr(config, "inkling2_qk_clip_threshold", 22.627416997969522)
        )
        self.rel_clip = float(getattr(config, "inkling2_rel_clip_threshold", 8.0))
        self.use_value_norm = bool(getattr(config, "inkling2_value_norm", True))
        self.log_scaling_n_floor = float(
            getattr(config, "inkling2_log_scaling_n_floor", 8192.0)
        )
        self.log_scaling_alpha = float(
            getattr(config, "inkling2_log_scaling_alpha", 0.1)
        )
        self.rms_norm_eps = float(getattr(config, "layernorm_epsilon", 1e-6))

        hidden = int(config.hidden_size)
        self.wq_du = self._column_linear(hidden, self.num_heads * self.head_dim)
        self.wk_dv = self._column_linear(hidden, self.num_kv_heads * self.head_dim)
        self.wv_dv = self._column_linear(hidden, self.num_kv_heads * self.head_dim)
        self.wr_du = self._column_linear(hidden, self.num_heads * self.rel_dim)
        self.gate_attn = self._column_linear(hidden, self.num_heads * self.head_dim)
        self.attn_sink_proj = self._column_linear(hidden, self.num_heads)
        self.wo_ud: nn.Module = TERowParallelLinear(
            self.num_heads * self.head_dim,
            hidden,
            config=self.linear_config,
            init_method=config.output_layer_init_method,
            bias=False,
            input_is_parallel=True,
            skip_bias_add=False,
            is_expert=False,
            tp_group=self.tp_group,
        )

        # Optional LoRA submodules attached by `apply_inkling2_attention_lora`
        self.wq_du_lora: nn.Module | None = None
        self.wr_du_lora: nn.Module | None = None
        self.gate_attn_lora: nn.Module | None = None
        self.wk_dv_lora: nn.Module | None = None
        self.wv_dv_lora: nn.Module | None = None

        device = self.wq_du.weight.device
        dtype = config.params_dtype
        kv_width = self.local_kv_heads * self.head_dim

        self.q_l2_clip_scale = _tp_sharded_param(
            torch.ones(self.local_heads, self.head_dim, device=device, dtype=dtype), 0
        )
        self.rel_l2_clip_scale = _tp_sharded_param(
            torch.ones(self.local_heads, self.rel_dim, device=device, dtype=dtype), 0
        )
        self.rel_logits_proj = nn.Parameter(
            torch.zeros(self.rel_dim, self.rel_extent, device=device, dtype=dtype)
        )
        setattr(self.rel_logits_proj, "sum_gradients_across_tp_domain", True)

        if self.is_local:
            self.k_sconv_weight = _tp_sharded_param(
                torch.zeros(kv_width, 1, self.conv_width, device=device, dtype=dtype), 0
            )
            self.v_sconv_weight = _tp_sharded_param(
                torch.zeros(kv_width, 1, self.conv_width, device=device, dtype=dtype), 0
            )
        else:
            self.k_sconv_static = _tp_sharded_param(
                torch.zeros(self.conv_width, kv_width, device=device, dtype=dtype), 1
            )
            self.k_sconv_proj = _tp_sharded_param(
                torch.zeros(
                    self.local_kv_heads * self.conv_width,
                    hidden,
                    device=device,
                    dtype=dtype,
                ),
                0,
            )
            self.v_sconv_static = _tp_sharded_param(
                torch.zeros(self.conv_width, kv_width, device=device, dtype=dtype), 1
            )
            self.v_sconv_proj = _tp_sharded_param(
                torch.zeros(
                    self.local_kv_heads * self.conv_width,
                    hidden,
                    device=device,
                    dtype=dtype,
                ),
                0,
            )

        self.attn_sconv_weight = nn.Parameter(
            torch.zeros(hidden, 1, self.conv_width, device=device, dtype=dtype)
        )

    def _column_linear(
        self, input_size: int, output_size: int
    ) -> TEColumnParallelLinear:
        return TEColumnParallelLinear(
            input_size,
            output_size,
            config=self.linear_config,
            init_method=self.config.init_method,
            gather_output=False,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
            tp_group=self.tp_group,
        )

    def _gather_sp(self, tensor: Tensor) -> Tensor:
        if not self.sequence_parallel:
            return tensor
        return cast(
            Tensor,
            gather_from_sequence_parallel_region(
                tensor,
                tensor_parallel_output_grad=False,
                group=self.tp_group,
            ),
        )

    def _dynamic_conv(
        self,
        inputs: Tensor,
        source: Tensor,
        static_weight: Tensor,
        projection: Tensor,
        positions: Tensor,
        halo: PrefixTreeSconvPlan | None,
    ) -> Tensor:
        if self.tp_size > 1:
            source = copy_to_tensor_model_parallel_region(source, group=self.tp_group)
        dyn = F.linear(source, projection.to(source.dtype))
        dyn = dyn.view(*dyn.shape[:-1], self.local_kv_heads, self.conv_width)
        return dynamic_short_conv(inputs, static_weight, dyn, positions, halo=halo)

    def forward(
        self,
        query_source: Tensor,
        key_source: Tensor | None = None,
        value_source: Tensor | None = None,
        *,
        attention_bias: Any = None,
        packed_seq_params: Any = None,
        position_ids: Tensor | None = None,
    ) -> Tensor:
        del position_ids
        key_source = query_source if key_source is None else key_source
        value_source = query_source if value_source is None else value_source

        gathered: dict[int, Tensor] = {}
        for src in (query_source, key_source, value_source):
            if id(src) not in gathered:
                gathered[id(src)] = self._gather_sp(src)
        xq = gathered[id(query_source)]
        xk = gathered[id(key_source)]
        xv = gathered[id(value_source)]

        seq_len, batch = int(xq.shape[0]), int(xq.shape[1])
        state = require_inkling2_state(attention_bias)
        if state is None:
            cu = None
            if packed_seq_params is not None:
                cu = getattr(packed_seq_params, "cu_seqlens_q_padded", None)
                if cu is None:
                    cu = getattr(packed_seq_params, "cu_seqlens_q", None)
            state = _causal_fallback_state(
                seq_len=seq_len,
                batch=batch,
                device=xq.device,
                sconv_width=self.conv_width,
                cu_seqlens=cu,
            )

        positions = state.positions
        sconv_halo = state.sconv_plan

        query = _linear(self.wq_du, xq, self.wq_du_lora)
        key = _linear(self.wk_dv, xk, self.wk_dv_lora)
        value = _linear(self.wv_dv, xv, self.wv_dv_lora)
        rel = _linear(self.wr_du, xq, self.wr_du_lora)
        gate = _linear(self.gate_attn, xq, self.gate_attn_lora)
        sink = _linear(self.attn_sink_proj, xq, None)

        if self.is_local:
            key = static_short_conv(
                key, self.k_sconv_weight.squeeze(1), positions, halo=sconv_halo
            )
            value = static_short_conv(
                value, self.v_sconv_weight.squeeze(1), positions, halo=sconv_halo
            )
            tau: Tensor | None = None
        else:
            key = self._dynamic_conv(
                key, xk, self.k_sconv_static, self.k_sconv_proj, positions, sconv_halo
            )
            value = self._dynamic_conv(
                value, xv, self.v_sconv_static, self.v_sconv_proj, positions, sconv_halo
            )
            tau = length_scaling_tau(
                positions, self.log_scaling_n_floor, self.log_scaling_alpha
            )

        query = l2_clip(
            query.view(seq_len, batch, self.local_heads, self.head_dim),
            self.qk_clip,
            scale=self.q_l2_clip_scale,
            output_scale=tau,
        )
        key = l2_clip(
            key.view(seq_len, batch, self.local_kv_heads, self.head_dim),
            self.qk_clip,
        )
        value = value.view(seq_len, batch, self.local_kv_heads, self.head_dim)
        if self.use_value_norm:
            value = unweighted_rms_norm(value, eps=self.rms_norm_eps)
        rel = l2_clip(
            rel.view(seq_len, batch, self.local_heads, self.rel_dim),
            self.rel_clip,
            scale=self.rel_l2_clip_scale,
            output_scale=tau,
        )
        sink_bhs = sink.view(seq_len, batch, self.local_heads).permute(1, 2, 0).float()

        # Select KV exchange plan under CP > 1
        kv_depths = state.kv_depths
        kv_seg_ids = state.kv_seg_ids
        sig = state.structure_signature
        if self.is_local and state.local_kv_plan is not None:
            key_attn = state.local_kv_plan.exchange_kv(key)
            value_attn = state.local_kv_plan.exchange_kv(value)
            kv_depths = state.local_kv_plan.kv_depths
            kv_seg_ids = state.local_kv_plan.kv_seg_ids
            sig = (*sig, "local_halo")
        elif not self.is_local and state.full_kv_plan is not None:
            key_attn = state.full_kv_plan.exchange_kv(key)
            value_attn = state.full_kv_plan.exchange_kv(value)
            kv_depths = state.full_kv_plan.kv_depths
            kv_seg_ids = state.full_kv_plan.kv_seg_ids
            sig = (*sig, "full_gather")
        else:
            key_attn = key
            value_attn = value

        attn_out = relative_sink_flex_attention(
            query,
            key_attn,
            value_attn,
            None,
            sink_bhs,
            rel=rel,
            rel_logits_proj=self.rel_logits_proj.to(rel.dtype),
            q_depths=state.q_depths,
            kv_depths=kv_depths,
            q_seg_ids=state.q_seg_ids,
            kv_seg_ids=kv_seg_ids,
            is_ancestor=state.is_ancestor,
            window=self.window,
            block_mask_cache=state.block_mask_cache,
            structure_signature=sig,
            out_dtype=torch.float32,
        )

        gate_4d = gate.view(seq_len, batch, self.local_heads, self.head_dim)
        attn_out = (
            (attn_out * torch.sigmoid(gate_4d.float())).to(query.dtype).flatten(2)
        )
        out = _linear(self.wo_ud, attn_out, None)
        out = static_short_conv(
            out, self.attn_sconv_weight.squeeze(1), positions, halo=sconv_halo
        )
        if self.sequence_parallel:
            out = cast(
                Tensor,
                scatter_to_sequence_parallel_region(out, group=self.tp_group),
            )
        return out


__all__ = [
    "CpKvExchangePlan",
    "Inkling2PrefixTreeState",
    "Inkling2SelfAttention",
    "build_inkling2_context_parallel_state",
    "build_inkling2_prefix_tree_state",
    "flex_padded_length",
    "relative_sink_flex_attention",
    "require_inkling2_state",
]
