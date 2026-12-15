# ruff: noqa: E501, PLR0913, PLR0915
"""Native Context-Parallel + Prefix-Tree Kimi Delta Attention (KDA) for GLM-5.3-Flash.

Extends ART's GDN prefix-tree + native CP execution architecture (`art.megatron.gdn`)
to GLM-5.3-Flash's KDA recurrence:
  - Per-channel bounded forget gate `g = lower_bound * sigmoid(exp(A_log) * (f_b(f_a(x)) + dt_bias))`
    in base-2 log space (`scale=RCP_LN2`, `lower_bound=-5.0`)
  - Channel-wise `exp2(gk_last)` Tensor-Core `tf32x3` transition summary kernel
    (`fill_summary_transition_gk`) with associative FP64 split reduction
  - Multi-sequence CP backward summary kernel with corrected `(bos + last_idx) * H * K + i_h * K`
    indexing for `USE_GK=True, USE_EXP2=True`
  - Megatron TP / SP / CP / prefix-tree `Glm53KdaSelfAttention` with LoRA hooks for all 9
    linear projections (`q_proj`, `k_proj`, `v_proj`, `b_proj`, `f_a_proj`, `f_b_proj`,
    `g_a_proj`, `g_b_proj`, `o_proj`).
"""

from __future__ import annotations

import os
from typing import Any, cast

from megatron.core.extensions.transformer_engine import (
    TEColumnParallelLinear,
    TERowParallelLinear,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.mappings import (
    copy_to_tensor_model_parallel_region,
    gather_from_sequence_parallel_region,
)
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import build_module
from megatron.core.utils import get_pg_size
import torch
from torch import Tensor, nn
import torch.distributed as dist
import torch.nn.functional as F
import triton
import triton.language as tl

from art.megatron.gdn.conv_gelu import PackedConvActivation, packed_varlen_causal_conv
from art.megatron.gdn.fla_autotune import ensure_blackwell_fwd_h_configs
from art.megatron.gdn.fla_cp import (
    _MAX_RECOMPUTE_LOCAL_INITIAL_BYTES,
    _broadcast_chain_final_state,
    _external_final_state_grad,
    _fla_chunk_boundaries_aligned_cpu,
    _prefix_summary_exclusive,
    _scan_bwd_initial_state_grad,
    _scan_bwd_local_final_grad,
    _scan_fwd_initial_state,
    _suffix_summary_exclusive_and_full,
)
from art.megatron.gdn.fla_cp_kernels import (
    _compose_transition_splits,
    _select_transition_num_splits,
    _select_transition_tile_and_stages,
)
from art.megatron.gdn.gdn_prefix_tree import (
    GdnRankExecutionPlan,
    GdnSegmentBucketPlan,
    GdnStateExchangePlan,
)
from art.megatron.gdn.operator import (
    _add_autograd_dependency,
    _bucket_family_indices_cpu,
    _bucket_has_parent_state,
    _bucket_has_uniform_lengths,
    _bucket_output_mask,
    _bucket_parent_indices_cpu,
    _chain_conv_initial_and_final,
    _couple_parent_states,
    _default_cp_group,
    _empty_autograd_dependency,
    _extract_conv_snapshots,
    _gdn_runtime_state,
    _is_megatron_checkpointing,
    _make_autograd_dependency,
    _make_zero_autograd_dependency,
    _scale_state_gradient,
    gdn_cp_attention_to_gdn_layout,
    gdn_cp_gdn_to_attention_layout,
)
from art.megatron.gdn.segment_layout import scatter_bucket_output_compact
from art.megatron.glm53.kda import FLA_SAFE_GATE, validated_gate_lower_bound
from art.megatron.glm53.tilelang_nope_mla import install_tilelang_sm103_compat


def _ensure_kda_runtime_compat() -> None:
    """Ensure Blackwell FLA kernels and TileLang SM103/CUDA12.8 compat are active."""
    ensure_blackwell_fwd_h_configs()
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability()
        if major >= 10:
            os.environ.setdefault("FLA_TILELANG", "0")
    install_tilelang_sm103_compat()


@triton.jit(do_not_specialize=["T"])
def _summary_transition_gk_kernel(
    K_ptr,
    W_ptr,
    GK_ptr,
    Summary,
    Cu,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BC: tl.constexpr,
    BT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    REVERSE: tl.constexpr,
):
    """Form per-channel KDA transition matrix M in FP32 / Tensor-Core tf32x3.

    In KDA, `K_ptr` receives `kg = k * exp2(gk_last - gk)` already decayed to chunk end:
      - Forward chunk: `M_c = diag(exp2(gk_last)) - kg^T @ w`
      - Reverse chunk: `dM_c = diag(exp2(gk_last)) - w^T @ kg`
    """
    column, head = tl.program_id(0), tl.program_id(1)
    sequence = tl.program_id(2).to(tl.int64)
    if IS_VARLEN:
        bos = tl.load(Cu + sequence).to(tl.int64)
        eos = tl.load(Cu + sequence + 1).to(tl.int64)
    else:
        bos, eos = tl.full((), 0, tl.int64), T.to(tl.int64)
    length = eos - bos
    row = tl.arange(0, BK)
    col = column * BC + tl.arange(0, BC)
    token = tl.arange(0, BT)
    matrix = tl.where(row[:, None] == col[None, :], 1.0, 0.0)
    for step in range(tl.cdiv(length, 64)):
        chunk = tl.cdiv(length, 64) - step - 1 if REVERSE else step
        last = tl.minimum((chunk + 1) * 64, length) - 1
        gk_last_offsets = ((bos + last) * H + head) * K + row
        gk_last = tl.load(GK_ptr + gk_last_offsets, mask=row < K, other=0.0).to(
            tl.float32
        )
        decay = tl.math.exp2(gk_last)
        product = tl.full((BK, BC), 0.0, tl.float32)
        for part in range(64 // BT):
            positions = chunk * 64 + part * BT + token
            valid = positions < length
            offsets = ((bos + positions[:, None]) * H + head) * K + row[None, :]
            mask = valid[:, None] & (row[None, :] < K)
            key = tl.load(K_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            wy = tl.load(W_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            if REVERSE:
                projected = tl.dot(key, matrix, input_precision="tf32x3")
                product += tl.dot(tl.trans(wy), projected, input_precision="tf32x3")
            else:
                projected = tl.dot(wy, matrix, input_precision="tf32x3")
                product += tl.dot(tl.trans(key), projected, input_precision="tf32x3")
        matrix = decay[:, None] * matrix - product
    out_offsets = (
        ((sequence * H + head) * K + row[:, None]) * (V + K) + V + col[None, :]
    )
    tl.store(Summary + out_offsets, matrix, (row[:, None] < K) & (col[None, :] < K))


@triton.jit(do_not_specialize=["T"])
def _summary_transition_gk_split_kernel(
    K_ptr,
    W_ptr,
    GK_ptr,
    Out_ptr,
    Cu,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    BC: tl.constexpr,
    BT: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    REVERSE: tl.constexpr,
):
    column, head = tl.program_id(0), tl.program_id(1)
    seq_and_split = tl.program_id(2)
    split_id = seq_and_split % NUM_SPLITS
    sequence = (seq_and_split // NUM_SPLITS).to(tl.int64)
    if IS_VARLEN:
        bos = tl.load(Cu + sequence).to(tl.int64)
        eos = tl.load(Cu + sequence + 1).to(tl.int64)
    else:
        bos, eos = tl.full((), 0, tl.int64), T.to(tl.int64)
    length = eos - bos
    total_chunks = tl.cdiv(length, 64)
    chunks_per_split = tl.cdiv(total_chunks, NUM_SPLITS)
    c_begin = split_id * chunks_per_split
    c_end = tl.minimum(c_begin + chunks_per_split, total_chunks)
    row = tl.arange(0, BK)
    col = column * BC + tl.arange(0, BC)
    token = tl.arange(0, BT)
    matrix = tl.where(row[:, None] == col[None, :], 1.0, 0.0)
    count = tl.maximum(c_end - c_begin, 0)
    for step in range(count):
        chunk = (c_end - 1 - step) if REVERSE else (c_begin + step)
        last = tl.minimum((chunk + 1) * 64, length) - 1
        gk_last_offsets = ((bos + last) * H + head) * K + row
        gk_last = tl.load(GK_ptr + gk_last_offsets, mask=row < K, other=0.0).to(
            tl.float32
        )
        decay = tl.math.exp2(gk_last)
        product = tl.full((BK, BC), 0.0, tl.float32)
        for part in range(64 // BT):
            positions = chunk * 64 + part * BT + token
            valid = positions < length
            offsets = ((bos + positions[:, None]) * H + head) * K + row[None, :]
            mask = valid[:, None] & (row[None, :] < K)
            key = tl.load(K_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            wy = tl.load(W_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            if REVERSE:
                projected = tl.dot(key, matrix, input_precision="tf32x3")
                product += tl.dot(tl.trans(wy), projected, input_precision="tf32x3")
            else:
                projected = tl.dot(wy, matrix, input_precision="tf32x3")
                product += tl.dot(tl.trans(key), projected, input_precision="tf32x3")
        matrix = decay[:, None] * matrix - product
    out_offsets = (
        ((sequence * NUM_SPLITS + split_id) * H + head) * K + row[:, None]
    ) * K + col[None, :]
    tl.store(Out_ptr + out_offsets, matrix, (row[:, None] < K) & (col[None, :] < K))


def fill_summary_transition_gk(
    summary: Tensor,
    *,
    k: Tensor,
    w: Tensor,
    gk: Tensor,
    cu_seqlens: Tensor | None,
    reverse: bool,
) -> None:
    """Fill the `[..., H, K, K]` transition submatrix of a KDA CP summary tensor."""
    _, tokens, heads, key_dim = k.shape
    value_dim = summary.shape[-1] - key_dim
    sequences = 1 if cu_seqlens is None else int(cu_seqlens.numel()) - 1
    key_block = max(16, triton.next_power_of_2(key_dim))
    properties = torch.cuda.get_device_properties(k.device)
    token_block, col_block, num_stages = _select_transition_tile_and_stages(
        key_block=key_block,
        major=int(properties.major),
        shared_limit=int(properties.shared_memory_per_block_optin),
    )
    num_splits = _select_transition_num_splits(
        tokens=int(tokens),
        heads=int(heads),
        key_dim=int(key_dim),
        sequences=int(sequences),
    )
    if num_splits > 1:
        partials = k.new_empty(
            (sequences, num_splits, heads, key_dim, key_dim),
            dtype=torch.float32,
        )
        split_kernel = cast(Any, _summary_transition_gk_split_kernel)
        split_kernel[(triton.cdiv(key_dim, col_block), heads, sequences * num_splits)](
            k,
            w,
            gk,
            partials,
            cu_seqlens,
            tokens,
            heads,
            key_dim,
            BK=key_block,
            BC=col_block,
            BT=token_block,
            NUM_SPLITS=num_splits,
            IS_VARLEN=cu_seqlens is not None,
            REVERSE=reverse,
            num_warps=4,
            num_stages=num_stages,
        )
        reduced = _compose_transition_splits(partials, reverse=reverse)
        if summary.ndim == 3:
            summary[..., value_dim:].copy_(reduced[0])
        else:
            summary[..., value_dim:].copy_(reduced)
        return

    kernel = cast(Any, _summary_transition_gk_kernel)
    kernel[(triton.cdiv(key_dim, col_block), heads, sequences)](
        k,
        w,
        gk,
        summary,
        cu_seqlens,
        tokens,
        heads,
        key_dim,
        value_dim,
        BK=key_block,
        BC=col_block,
        BT=token_block,
        IS_VARLEN=cu_seqlens is not None,
        REVERSE=reverse,
        num_warps=4,
        num_stages=num_stages,
    )


@triton.jit(do_not_specialize=["T"])
def _pre_process_bwd_kda_dh_kernel(
    q,
    k,
    w,
    gk,
    do,
    dhm,
    dv,
    cu_seqlens,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Compute the `[..., H, K, V]` affine backward summary for KDA (`USE_GK=True, USE_EXP2=True`).

    Fixes the missing `(bos, i_h)` offset bug in `fla_cp_kernels.py:456` by indexing
    `gk + ((bos + last_idx) * H + i_h) * K + o_k`.
    """
    i_v, i_h, i_n = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        bos = tl.full((), 0, tl.int64)
    NT = tl.cdiv(T, BT)

    q += ((bos * H + i_h) * K).to(tl.int64)
    k += ((bos * H + i_h) * K).to(tl.int64)
    w += ((bos * H + i_h) * K).to(tl.int64)
    do += ((bos * H + i_h) * V).to(tl.int64)
    dv += ((bos * H + i_h) * V).to(tl.int64)
    dhm += ((i_n.to(tl.int64) * H + i_h) * K * (V + K)).to(tl.int64)
    stride_k = H * K
    stride_v = H * V

    b_dh1 = tl.zeros([64, BLOCK_SIZE], dtype=tl.float32)
    if K > 64:
        b_dh2 = tl.zeros([64, BLOCK_SIZE], dtype=tl.float32)
    if K > 128:
        b_dh3 = tl.zeros([64, BLOCK_SIZE], dtype=tl.float32)
    if K > 192:
        b_dh4 = tl.zeros([64, BLOCK_SIZE], dtype=tl.float32)

    o_k1 = tl.arange(0, 64)
    for i_t in range(NT - 1, -1, -1):
        last_idx = min((i_t + 1) * BT, T) - 1
        gk_base = ((bos + last_idx) * H + i_h) * K

        p_dv = tl.make_block_ptr(
            dv,
            (T, V),
            (stride_v, 1),
            (i_t * BT, i_v * BLOCK_SIZE),
            (BT, BLOCK_SIZE),
            (1, 0),
        )
        p_do = tl.make_block_ptr(
            do,
            (T, V),
            (stride_v, 1),
            (i_t * BT, i_v * BLOCK_SIZE),
            (BT, BLOCK_SIZE),
            (1, 0),
        )
        b_do = tl.load(p_do, boundary_check=(0, 1))

        p_k = tl.make_block_ptr(
            k, (T, K), (stride_k, 1), (i_t * BT, 0), (BT, 64), (1, 0)
        )
        b_k = tl.load(p_k, boundary_check=(0, 1))
        b_gk_last1 = tl.load(gk + gk_base + o_k1, mask=o_k1 < K, other=0.0).to(
            tl.float32
        )
        b_dv = tl.dot(b_k, b_dh1.to(b_k.dtype))

        if K > 64:
            p_k = tl.make_block_ptr(
                k, (T, K), (stride_k, 1), (i_t * BT, 64), (BT, 64), (1, 0)
            )
            b_k = tl.load(p_k, boundary_check=(0, 1))
            o_k2 = 64 + o_k1
            b_gk_last2 = tl.load(gk + gk_base + o_k2, mask=o_k2 < K, other=0.0).to(
                tl.float32
            )
            b_dv += tl.dot(b_k, b_dh2.to(b_k.dtype))

        if K > 128:
            p_k = tl.make_block_ptr(
                k, (T, K), (stride_k, 1), (i_t * BT, 128), (BT, 64), (1, 0)
            )
            b_k = tl.load(p_k, boundary_check=(0, 1))
            o_k3 = 128 + o_k1
            b_gk_last3 = tl.load(gk + gk_base + o_k3, mask=o_k3 < K, other=0.0).to(
                tl.float32
            )
            b_dv += tl.dot(b_k, b_dh3.to(b_k.dtype))

        if K > 192:
            p_k = tl.make_block_ptr(
                k, (T, K), (stride_k, 1), (i_t * BT, 192), (BT, 64), (1, 0)
            )
            b_k = tl.load(p_k, boundary_check=(0, 1))
            o_k4 = 192 + o_k1
            b_gk_last4 = tl.load(gk + gk_base + o_k4, mask=o_k4 < K, other=0.0).to(
                tl.float32
            )
            b_dv += tl.dot(b_k, b_dh4.to(b_k.dtype))

        b_dv += tl.load(p_dv, boundary_check=(0, 1))

        p_w = tl.make_block_ptr(
            w, (K, T), (1, stride_k), (0, i_t * BT), (64, BT), (0, 1)
        )
        p_q = tl.make_block_ptr(
            q, (K, T), (1, stride_k), (0, i_t * BT), (64, BT), (0, 1)
        )
        b_w = tl.load(p_w, boundary_check=(0, 1))
        b_q = tl.load(p_q, boundary_check=(0, 1))
        b_dh1 *= tl.math.exp2(b_gk_last1[:, None])
        b_dh1 += tl.dot(b_q, b_do.to(b_q.dtype)) * scale - tl.dot(
            b_w, b_dv.to(b_w.dtype)
        )

        if K > 64:
            p_q = tl.make_block_ptr(
                q, (K, T), (1, stride_k), (64, i_t * BT), (64, BT), (0, 1)
            )
            p_w = tl.make_block_ptr(
                w, (K, T), (1, stride_k), (64, i_t * BT), (64, BT), (0, 1)
            )
            b_q = tl.load(p_q, boundary_check=(0, 1))
            b_w = tl.load(p_w, boundary_check=(0, 1))
            b_dh2 *= tl.math.exp2(b_gk_last2[:, None])
            b_dh2 += tl.dot(b_q, b_do.to(b_q.dtype)) * scale - tl.dot(
                b_w, b_dv.to(b_w.dtype)
            )

        if K > 128:
            p_q = tl.make_block_ptr(
                q, (K, T), (1, stride_k), (128, i_t * BT), (64, BT), (0, 1)
            )
            p_w = tl.make_block_ptr(
                w, (K, T), (1, stride_k), (128, i_t * BT), (64, BT), (0, 1)
            )
            b_q = tl.load(p_q, boundary_check=(0, 1))
            b_w = tl.load(p_w, boundary_check=(0, 1))
            b_dh3 *= tl.math.exp2(b_gk_last3[:, None])
            b_dh3 += tl.dot(b_q, b_do.to(b_q.dtype)) * scale - tl.dot(
                b_w, b_dv.to(b_w.dtype)
            )

        if K > 192:
            p_q = tl.make_block_ptr(
                q, (K, T), (1, stride_k), (192, i_t * BT), (64, BT), (0, 1)
            )
            p_w = tl.make_block_ptr(
                w, (K, T), (1, stride_k), (192, i_t * BT), (64, BT), (0, 1)
            )
            b_q = tl.load(p_q, boundary_check=(0, 1))
            b_w = tl.load(p_w, boundary_check=(0, 1))
            b_dh4 *= tl.math.exp2(b_gk_last4[:, None])
            b_dh4 += tl.dot(b_q, b_do.to(b_q.dtype)) * scale - tl.dot(
                b_w, b_dv.to(b_w.dtype)
            )

    p_dh1 = tl.make_block_ptr(
        dhm, (K, V), (V + K, 1), (0, i_v * BLOCK_SIZE), (64, BLOCK_SIZE), (1, 0)
    )
    tl.store(p_dh1, b_dh1.to(p_dh1.dtype.element_ty), boundary_check=(0, 1))
    if K > 64:
        p_dh2 = tl.make_block_ptr(
            dhm, (K, V), (V + K, 1), (64, i_v * BLOCK_SIZE), (64, BLOCK_SIZE), (1, 0)
        )
        tl.store(p_dh2, b_dh2.to(p_dh2.dtype.element_ty), boundary_check=(0, 1))
    if K > 128:
        p_dh3 = tl.make_block_ptr(
            dhm, (K, V), (V + K, 1), (128, i_v * BLOCK_SIZE), (64, BLOCK_SIZE), (1, 0)
        )
        tl.store(p_dh3, b_dh3.to(p_dh3.dtype.element_ty), boundary_check=(0, 1))
    if K > 192:
        p_dh4 = tl.make_block_ptr(
            dhm, (K, V), (V + K, 1), (192, i_v * BLOCK_SIZE), (64, BLOCK_SIZE), (1, 0)
        )
        tl.store(p_dh4, b_dh4.to(p_dh4.dtype.element_ty), boundary_check=(0, 1))


def _kda_fwd_summary(
    *,
    kg: Tensor,
    w: Tensor,
    u: Tensor,
    gk: Tensor,
    cu_seqlens: Tensor | None,
) -> Tensor:
    from fla.ops.cp.chunk_delta_h import pre_process_fwd_kernel_merged

    _, token_count, head_count, key_dim = kg.shape
    value_dim = int(u.shape[-1])
    sequence_count = 1 if cu_seqlens is None else int(cu_seqlens.numel()) - 1
    summary_shape = (
        (head_count, key_dim, value_dim + key_dim)
        if cu_seqlens is None
        else (sequence_count, head_count, key_dim, value_dim + key_dim)
    )
    summary = kg.new_zeros(*summary_shape, dtype=torch.float32)
    block_size = 32 if key_dim <= 64 else 64
    grid = (
        triton.cdiv(value_dim, block_size),
        head_count,
        *(() if cu_seqlens is None else (sequence_count,)),
    )
    pre_process_fwd_kernel_merged[grid](
        k=kg,
        v=u,
        w=w,
        g=None,
        gk=gk,
        bg=None,
        u=u,
        hm=summary,
        cu_seqlens=cu_seqlens,
        T=token_count,
        H=head_count,
        HV=head_count,
        K=key_dim,
        V=value_dim,
        BT=64,
        BK1=max(16, triton.next_power_of_2(key_dim)),
        USE_EXP2=True,
        BLOCK_SIZE=block_size,
        MULTI_SEQS=cu_seqlens is not None,
    )
    fill_summary_transition_gk(
        summary,
        k=kg,
        w=w,
        gk=gk,
        cu_seqlens=cu_seqlens,
        reverse=False,
    )
    return summary


def _kda_bwd_summary(
    *,
    qg: Tensor,
    kg: Tensor,
    w: Tensor,
    gk: Tensor,
    do: Tensor,
    dv: Tensor,
    scale: float,
    cu_seqlens: Tensor | None,
) -> Tensor:
    _, token_count, head_count, key_dim = qg.shape
    value_dim = int(do.shape[-1])
    sequence_count = 1 if cu_seqlens is None else int(cu_seqlens.numel()) - 1
    summary_shape = (
        (head_count, key_dim, value_dim + key_dim)
        if cu_seqlens is None
        else (sequence_count, head_count, key_dim, value_dim + key_dim)
    )
    summary = qg.new_zeros(*summary_shape, dtype=torch.float32)
    block_size = 32 if key_dim <= 64 else 64
    grid = (triton.cdiv(value_dim, block_size), head_count, sequence_count)
    kernel = cast(Any, _pre_process_bwd_kda_dh_kernel)
    kernel[grid](
        qg,
        kg,
        w,
        gk,
        do,
        summary,
        dv,
        cu_seqlens,
        scale,
        token_count,
        H=head_count,
        K=key_dim,
        V=value_dim,
        BT=64,
        BLOCK_SIZE=block_size,
        IS_VARLEN=cu_seqlens is not None,
    )
    fill_summary_transition_gk(
        summary,
        k=kg,
        w=w,
        gk=gk,
        cu_seqlens=cu_seqlens,
        reverse=True,
    )
    return summary


def _kda_bwd_summary_with_snapshots(
    *,
    qg: Tensor,
    kg: Tensor,
    w: Tensor,
    gk: Tensor,
    do: Tensor,
    dv: Tensor,
    d_snapshots: Tensor,
    snapshot_slot_by_chunk: Tensor | None,
    final_snapshot_slot_by_seq: Tensor | None,
    scale: float,
    cu_seqlens: Tensor | None,
) -> Tensor:
    from art.megatron.gdn.fla_hld_kernels import pre_process_bwd_summary_with_snapshots

    summary = pre_process_bwd_summary_with_snapshots(
        q=qg,
        k=kg,
        w=w,
        g=None,
        gk=gk,
        do=do,
        dv=dv,
        d_snapshots=d_snapshots,
        snapshot_slot_by_chunk=snapshot_slot_by_chunk,
        final_snapshot_slot_by_seq=final_snapshot_slot_by_seq,
        cu_seqlens=cu_seqlens,
        scale=scale,
        use_exp2=True,
        fill_transition=False,
    )
    fill_summary_transition_gk(
        summary,
        k=kg,
        w=w,
        gk=gk,
        cu_seqlens=cu_seqlens,
        reverse=True,
    )
    return summary


def _identity_summary(
    *,
    reference: Tensor,
    head_count: int,
    key_dim: int,
    value_dim: int,
    sequence_count: int,
    multi: bool,
) -> Tensor:
    shape = (
        (sequence_count, head_count, key_dim, value_dim + key_dim)
        if multi
        else (head_count, key_dim, value_dim + key_dim)
    )
    summary = reference.new_zeros(shape, dtype=torch.float32)
    eye = torch.eye(key_dim, device=reference.device, dtype=torch.float32)
    summary[..., value_dim:].copy_(eye)
    return summary


class _NativeCpChunkKDA(torch.autograd.Function):
    """CP-sharded FLA KDA recurrence with optional fused chunk-boundary FP32 snapshots."""

    @staticmethod
    def forward(
        ctx: Any,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        g_raw: Tensor,
        beta: Tensor,
        A_log: Tensor,
        dt_bias: Tensor,
        initial_state: Tensor,
        cu_seqlens: Tensor | None,
        cu_seqlens_cpu: Tensor | None,
        group: Any,
        output_final_state: bool,
        scale: float,
        lower_bound: float,
        use_qk_l2norm_in_kernel: bool,
        snapshot_slot_by_chunk: Tensor | None,
        final_snapshot_slot_by_seq: Tensor | None,
        num_snapshots: int,
        precomputed_local_initial: Tensor | None = None,
        capture_local_initial: list[Tensor] | None = None,
    ) -> tuple[Tensor, Tensor | None, Tensor]:
        _ensure_kda_runtime_compat()
        from fla.modules.l2norm import l2norm_fwd
        from fla.ops.gla.chunk import chunk_gla_fwd_o_gk
        from fla.ops.kda.chunk_intra import chunk_kda_fwd_intra
        from fla.ops.kda.gate import kda_gate_chunk_cumsum
        from fla.ops.utils import prepare_chunk_indices
        from fla.ops.utils.constant import RCP_LN2

        from art.megatron.gdn.fla_hld_kernels import (
            chunk_gated_delta_rule_fwd_h_with_snapshots,
        )

        token_count = int(q.shape[1])
        head_count = int(q.shape[2])
        key_dim = int(q.shape[3])
        value_dim = int(v.shape[3])
        sequence_count = 1 if cu_seqlens is None else int(cu_seqlens.numel()) - 1

        q_rstd = k_rstd = None
        if token_count == 0:
            if int(num_snapshots) != 0:
                raise ValueError(
                    f"empty CP KDA shard cannot emit {int(num_snapshots)} snapshots"
                )
            if (
                precomputed_local_initial is not None
                and tuple(precomputed_local_initial.shape) == tuple(initial_state.shape)
                and precomputed_local_initial.device == initial_state.device
            ):
                local_initial = precomputed_local_initial.float().contiguous()
            else:
                summary = _identity_summary(
                    reference=q,
                    head_count=head_count,
                    key_dim=key_dim,
                    value_dim=value_dim,
                    sequence_count=sequence_count,
                    multi=cu_seqlens is not None,
                )
                prefix_summary = _prefix_summary_exclusive(summary, group)
                local_initial = _scan_fwd_initial_state(
                    prefix_summary, initial_state
                ).contiguous()
                if (
                    capture_local_initial is not None
                    and int(local_initial.numel()) * int(local_initial.element_size())
                    <= _MAX_RECOMPUTE_LOCAL_INITIAL_BYTES
                ):
                    capture_local_initial.append(local_initial.detach())
            final_state = (
                _broadcast_chain_final_state(local_initial, group)
                if output_final_state
                else None
            )
            empty_snaps = q.new_empty(
                (0, head_count, key_dim, value_dim), dtype=torch.float32
            )
            empty_tensor = q.new_empty(0)
            ctx.save_for_backward(
                q,
                empty_tensor,
                k,
                empty_tensor,
                v,
                g_raw,
                empty_tensor,
                beta,
                A_log,
                dt_bias,
                empty_tensor,
                empty_tensor,
                local_initial,
                snapshot_slot_by_chunk,
                final_snapshot_slot_by_seq,
            )
            ctx.cu_seqlens = cu_seqlens
            ctx.chunk_indices = None
            ctx.group = group
            ctx.scale = scale
            ctx.lower_bound = lower_bound
            ctx.output_final_state = output_final_state
            ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
            ctx.empty_shard = True
            return q.new_empty((1, 0, head_count, value_dim)), final_state, empty_snaps

        q_norm, k_norm = q, k
        if use_qk_l2norm_in_kernel:
            q_norm, q_rstd = l2norm_fwd(q)
            k_norm, k_rstd = l2norm_fwd(k)

        chunk_indices = (
            prepare_chunk_indices(cu_seqlens, 64, cu_seqlens_cpu=cu_seqlens_cpu)
            if cu_seqlens is not None
            else None
        )
        g_cumsum = kda_gate_chunk_cumsum(
            g=g_raw,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=RCP_LN2,
            chunk_size=64,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            lower_bound=lower_bound,
        )
        w, u, _qg, kg, Aqk, Akk = chunk_kda_fwd_intra(
            q=q_norm,
            k=k_norm,
            v=v,
            gk=g_cumsum,
            beta=beta,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=64,
            chunk_indices=chunk_indices,
            safe_gate=FLA_SAFE_GATE,
            disable_recompute=False,
        )
        if (
            precomputed_local_initial is not None
            and tuple(precomputed_local_initial.shape) == tuple(initial_state.shape)
            and precomputed_local_initial.device == initial_state.device
        ):
            local_initial = precomputed_local_initial.float().contiguous()
        else:
            summary = _kda_fwd_summary(
                kg=kg, w=w, u=u, gk=g_cumsum, cu_seqlens=cu_seqlens
            )
            prefix_summary = _prefix_summary_exclusive(summary, group)
            local_initial = _scan_fwd_initial_state(
                prefix_summary, initial_state
            ).contiguous()
            if (
                capture_local_initial is not None
                and int(local_initial.numel()) * int(local_initial.element_size())
                <= _MAX_RECOMPUTE_LOCAL_INITIAL_BYTES
            ):
                capture_local_initial.append(local_initial.detach())
        h, v_new, local_final_state, snapshots = (
            chunk_gated_delta_rule_fwd_h_with_snapshots(
                k=kg,
                w=w,
                u=u,
                gk=g_cumsum,
                initial_state=local_initial,
                output_final_state=output_final_state,
                snapshot_slot_by_chunk=snapshot_slot_by_chunk,
                final_snapshot_slot_by_seq=final_snapshot_slot_by_seq,
                num_snapshots=int(num_snapshots),
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                use_exp2=True,
            )
        )
        out = chunk_gla_fwd_o_gk(
            q=q_norm,
            v=v_new,
            g=g_cumsum,
            A=Aqk,
            h=h,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=64,
            chunk_indices=chunk_indices,
            use_exp2=True,
        )
        final_state = (
            _broadcast_chain_final_state(local_final_state, group)
            if output_final_state
            else None
        )
        ctx.save_for_backward(
            q_norm,
            q_rstd if q_rstd is not None else q.new_empty(0),
            k_norm,
            k_rstd if k_rstd is not None else k.new_empty(0),
            v,
            g_raw,
            g_cumsum,
            beta,
            A_log,
            dt_bias,
            Aqk,
            Akk,
            local_initial,
            snapshot_slot_by_chunk,
            final_snapshot_slot_by_seq,
        )
        ctx.cu_seqlens = cu_seqlens
        ctx.chunk_indices = chunk_indices
        ctx.group = group
        ctx.scale = scale
        ctx.lower_bound = lower_bound
        ctx.output_final_state = output_final_state
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.empty_shard = False
        return out.to(q.dtype), final_state, snapshots

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor | None) -> tuple[Any, ...]:
        _ensure_kda_runtime_compat()
        from fla.modules.l2norm import l2norm_bwd
        from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
        from fla.ops.kda.chunk_bwd import (
            chunk_kda_bwd_dAv,
            chunk_kda_bwd_wy_dqkg_fused,
        )
        from fla.ops.kda.chunk_intra import chunk_kda_bwd_intra
        from fla.ops.kda.gate import kda_gate_bwd
        from fla.ops.kda.wy_fast import recompute_w_u_fwd
        from fla.ops.utils import chunk_local_cumsum

        from art.megatron.gdn.fla_hld_kernels import (
            chunk_gated_delta_rule_bwd_dhu_with_snapshots,
        )

        (
            q_norm,
            q_rstd,
            k_norm,
            k_rstd,
            v,
            g_raw,
            g_cumsum,
            beta,
            A_log,
            dt_bias,
            Aqk,
            Akk,
            local_initial,
            snapshot_slot_by_chunk,
            final_snapshot_slot_by_seq,
        ) = ctx.saved_tensors
        do = grad_outputs[0]
        if do is None:
            do = v.new_zeros(v.shape)
        do = cast(Tensor, do).contiguous()
        dht = grad_outputs[1]
        d_snapshots = grad_outputs[2]

        external_dht = _external_final_state_grad(
            dht,
            local_initial,
            group=ctx.group,
            enabled=ctx.output_final_state,
        )
        if ctx.empty_shard:
            head_count = int(q_norm.shape[2])
            key_dim = int(q_norm.shape[3])
            value_dim = int(v.shape[3])
            sequence_count = (
                1 if ctx.cu_seqlens is None else int(ctx.cu_seqlens.numel()) - 1
            )
            bwd_summary = _identity_summary(
                reference=q_norm,
                head_count=head_count,
                key_dim=key_dim,
                value_dim=value_dim,
                sequence_count=sequence_count,
                multi=ctx.cu_seqlens is not None,
            )
            _suffix_summary, full_bwd_summary = _suffix_summary_exclusive_and_full(
                bwd_summary, ctx.group
            )
            dh0 = _scan_bwd_initial_state_grad(full_bwd_summary, external_dht)
            return (
                torch.zeros_like(q_norm),
                torch.zeros_like(k_norm),
                torch.zeros_like(v),
                torch.zeros_like(g_raw),
                torch.zeros_like(beta),
                torch.zeros_like(A_log),
                torch.zeros_like(dt_bias),
                dh0.to(local_initial),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        has_d_snapshots = (
            d_snapshots is not None
            and int(d_snapshots.shape[0]) > 0
            and (
                snapshot_slot_by_chunk is not None
                or final_snapshot_slot_by_seq is not None
            )
        )
        d_snapshots_f32 = (
            d_snapshots.contiguous().float()
            if has_d_snapshots and d_snapshots is not None
            else None
        )

        w, u, qg, kg = recompute_w_u_fwd(
            q=q_norm,
            k=k_norm,
            v=v,
            beta=beta,
            A=Akk,
            gk=g_cumsum,
            cu_seqlens=ctx.cu_seqlens,
            chunk_indices=ctx.chunk_indices,
        )
        h, v_new, _ = chunk_gated_delta_rule_fwd_h(
            k=kg,
            w=w,
            u=u,
            gk=g_cumsum,
            initial_state=local_initial,
            output_final_state=False,
            cu_seqlens=ctx.cu_seqlens,
            chunk_indices=ctx.chunk_indices,
            use_exp2=True,
        )
        dAqk, dv_local = chunk_kda_bwd_dAv(
            q=q_norm,
            k=k_norm,
            v=v_new,
            do=do,
            A=Aqk,
            scale=ctx.scale,
            cu_seqlens=ctx.cu_seqlens,
            chunk_size=64,
            chunk_indices=ctx.chunk_indices,
        )
        if d_snapshots_f32 is not None:
            bwd_summary = _kda_bwd_summary_with_snapshots(
                qg=qg,
                kg=kg,
                w=w,
                gk=g_cumsum,
                do=do,
                dv=dv_local,
                d_snapshots=d_snapshots_f32,
                snapshot_slot_by_chunk=snapshot_slot_by_chunk,
                final_snapshot_slot_by_seq=final_snapshot_slot_by_seq,
                scale=ctx.scale,
                cu_seqlens=ctx.cu_seqlens,
            )
        else:
            bwd_summary = _kda_bwd_summary(
                qg=qg,
                kg=kg,
                w=w,
                gk=g_cumsum,
                do=do,
                dv=dv_local,
                scale=ctx.scale,
                cu_seqlens=ctx.cu_seqlens,
            )
        suffix_summary, full_bwd_summary = _suffix_summary_exclusive_and_full(
            bwd_summary, ctx.group
        )
        local_dht = _scan_bwd_local_final_grad(suffix_summary, external_dht)
        dh, _dh0, dv = chunk_gated_delta_rule_bwd_dhu_with_snapshots(
            q=qg,
            k=kg,
            w=w,
            gk=g_cumsum,
            h0=local_initial,
            dht=local_dht,
            d_snapshots=d_snapshots_f32,
            snapshot_slot_by_chunk=snapshot_slot_by_chunk,
            final_snapshot_slot_by_seq=final_snapshot_slot_by_seq,
            do=do,
            dv=dv_local,
            scale=ctx.scale,
            cu_seqlens=ctx.cu_seqlens,
            chunk_indices=ctx.chunk_indices,
            use_exp2=True,
        )
        dq, dk, dv, db, dg, dAkk = chunk_kda_bwd_wy_dqkg_fused(
            q=q_norm,
            k=k_norm,
            v=v,
            v_new=v_new,
            g=g_cumsum,
            beta=beta,
            A=Akk,
            h=h,
            do=do,
            dh=dh,
            dv=dv,
            scale=ctx.scale,
            cu_seqlens=ctx.cu_seqlens,
            chunk_size=64,
            chunk_indices=ctx.chunk_indices,
        )
        dq, dk, db, dg = chunk_kda_bwd_intra(
            q=q_norm,
            k=k_norm,
            g=g_cumsum,
            beta=beta,
            dAqk=dAqk,
            dAkk=dAkk,
            dq=dq,
            dk=dk,
            db=db,
            dg=dg,
            cu_seqlens=ctx.cu_seqlens,
            chunk_size=64,
            chunk_indices=ctx.chunk_indices,
            safe_gate=FLA_SAFE_GATE,
        )
        dg = chunk_local_cumsum(
            dg,
            chunk_size=64,
            reverse=True,
            cu_seqlens=ctx.cu_seqlens,
            chunk_indices=ctx.chunk_indices,
        )
        dg_raw, dA_log, ddt_bias = kda_gate_bwd(
            g=g_raw,
            A_log=A_log,
            dt_bias=dt_bias,
            dyg=dg,
            lower_bound=ctx.lower_bound,
        )
        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q_norm, q_rstd, dq)
            dk = l2norm_bwd(k_norm, k_rstd, dk)
        dh0 = _scan_bwd_initial_state_grad(full_bwd_summary, external_dht)
        return (
            dq.to(q_norm.dtype),
            dk.to(k_norm.dtype),
            dv.to(v.dtype),
            dg_raw.to(g_raw.dtype),
            db.to(beta.dtype),
            dA_log.to(A_log.dtype) if dA_log is not None else None,
            ddt_bias.to(dt_bias.dtype) if ddt_bias is not None else None,
            dh0.to(local_initial.dtype),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _validate_kda_cp_inputs(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    g_raw: Tensor,
    beta: Tensor,
    initial_state: Tensor,
    group: Any,
    cu_seqlens: Tensor | None,
    cu_seqlens_cpu: Tensor | None,
    lengths_by_rank_cpu: Tensor | None,
) -> None:
    if group is None:
        raise ValueError("native FLA CP KDA requires a process group")
    if not dist.is_available() or not dist.is_initialized():  # ty: ignore[possibly-missing-attribute]
        raise RuntimeError(
            "torch.distributed must be initialized for native FLA CP KDA"
        )
    if q.ndim != 4 or int(q.shape[0]) != 1:
        raise ValueError(f"q must be [1, T, H, K], got {tuple(q.shape)}")
    if tuple(k.shape) != tuple(q.shape) or tuple(v.shape) != tuple(q.shape):
        raise ValueError(
            f"k/v shapes must match q={tuple(q.shape)}, got k={tuple(k.shape)}, v={tuple(v.shape)}"
        )
    if tuple(g_raw.shape) != tuple(q.shape):
        raise ValueError(
            f"g_raw shape must match q={tuple(q.shape)}, got {tuple(g_raw.shape)}"
        )
    if tuple(beta.shape) != tuple(q.shape[:3]):
        raise ValueError(f"beta shape must be [1, T, H], got {tuple(beta.shape)}")
    if initial_state.ndim != 4:
        raise ValueError(
            f"initial_state must be [N, H, K, V], got {tuple(initial_state.shape)}"
        )
    if cu_seqlens is not None:
        if cu_seqlens_cpu is None:
            raise ValueError("native FLA CP KDA varlen requires cu_seqlens_cpu")
        if int(cu_seqlens.numel()) != int(initial_state.shape[0]) + 1:
            raise ValueError(
                f"cu_seqlens entries ({int(cu_seqlens.numel())}) must equal "
                f"initial_state batch + 1 ({int(initial_state.shape[0]) + 1})"
            )
    if lengths_by_rank_cpu is None:
        raise ValueError("native FLA CP KDA requires lengths_by_rank_cpu")
    if not _fla_chunk_boundaries_aligned_cpu(lengths_by_rank_cpu):
        raise ValueError(
            "native FLA CP KDA requires 64-token aligned non-final rank boundaries; "
            f"lengths_by_rank={lengths_by_rank_cpu.tolist()}"
        )


def chunk_kda_native_cp(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    g_raw: Tensor,
    beta: Tensor,
    A_log: Tensor,
    dt_bias: Tensor,
    initial_state: Tensor,
    group: Any,
    output_final_state: bool,
    cu_seqlens: Tensor | None = None,
    cu_seqlens_cpu: Tensor | None = None,
    lengths_by_rank_cpu: Tensor | None = None,
    scale: float | None = None,
    lower_bound: float = -5.0,
    use_qk_l2norm_in_kernel: bool = True,
    precomputed_local_initial: Tensor | None = None,
    capture_local_initial: list[Tensor] | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Run FLA KDA recurrence on a CP-sharded logical chain (single or varlen)."""
    out, final_state, _snapshots = chunk_kda_native_cp_with_snapshots(
        q,
        k,
        v,
        g_raw=g_raw,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state=initial_state,
        group=group,
        output_final_state=output_final_state,
        snapshot_slot_by_chunk=None,
        final_snapshot_slot_by_seq=None,
        num_snapshots=0,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        lengths_by_rank_cpu=lengths_by_rank_cpu,
        scale=scale,
        lower_bound=lower_bound,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        precomputed_local_initial=precomputed_local_initial,
        capture_local_initial=capture_local_initial,
    )
    return out, final_state


def chunk_kda_native_cp_with_snapshots(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    g_raw: Tensor,
    beta: Tensor,
    A_log: Tensor,
    dt_bias: Tensor,
    initial_state: Tensor,
    group: Any,
    output_final_state: bool,
    snapshot_slot_by_chunk: Tensor | None,
    final_snapshot_slot_by_seq: Tensor | None,
    num_snapshots: int,
    cu_seqlens: Tensor | None = None,
    cu_seqlens_cpu: Tensor | None = None,
    lengths_by_rank_cpu: Tensor | None = None,
    scale: float | None = None,
    lower_bound: float = -5.0,
    use_qk_l2norm_in_kernel: bool = True,
    precomputed_local_initial: Tensor | None = None,
    capture_local_initial: list[Tensor] | None = None,
) -> tuple[Tensor, Tensor | None, Tensor]:
    """Run CP-sharded FLA KDA returning `(out, final_state, snapshots)`."""
    lower_bound = validated_gate_lower_bound(float(lower_bound))
    _validate_kda_cp_inputs(
        q,
        k,
        v,
        g_raw=g_raw,
        beta=beta,
        initial_state=initial_state,
        group=group,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        lengths_by_rank_cpu=lengths_by_rank_cpu,
    )
    if scale is None:
        scale = float(q.shape[-1] ** -0.5)
    return _NativeCpChunkKDA.apply(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        g_raw.contiguous(),
        beta.contiguous(),
        A_log.contiguous(),
        dt_bias.contiguous(),
        initial_state.float().contiguous(),
        cu_seqlens,
        cu_seqlens_cpu,
        group,
        bool(output_final_state),
        float(scale),
        lower_bound,
        bool(use_qk_l2norm_in_kernel),
        snapshot_slot_by_chunk,
        final_snapshot_slot_by_seq,
        int(num_snapshots),
        precomputed_local_initial,
        capture_local_initial,
    )


class _ChunkKdaWithSnapshots(torch.autograd.Function):
    """Single-rank FLA KDA recurrence with fused chunk-boundary FP32 snapshots."""

    @staticmethod
    def forward(
        ctx: Any,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        g_raw: Tensor,
        beta: Tensor,
        A_log: Tensor,
        dt_bias: Tensor,
        initial_state: Tensor | None,
        cu_seqlens: Tensor | None,
        cu_seqlens_cpu: Tensor | None,
        snapshot_slot_by_chunk: Tensor | None,
        final_snapshot_slot_by_seq: Tensor | None,
        num_snapshots: int,
        output_final_state: bool,
        scale: float,
        lower_bound: float,
        use_qk_l2norm_in_kernel: bool,
    ) -> tuple[Tensor, Tensor | None, Tensor]:
        _ensure_kda_runtime_compat()
        from fla.modules.l2norm import l2norm_fwd
        from fla.ops.gla.chunk import chunk_gla_fwd_o_gk
        from fla.ops.kda.chunk_intra import chunk_kda_fwd_intra
        from fla.ops.kda.gate import kda_gate_chunk_cumsum
        from fla.ops.utils import prepare_chunk_indices
        from fla.ops.utils.constant import RCP_LN2

        from art.megatron.gdn.fla_hld_kernels import (
            chunk_gated_delta_rule_fwd_h_with_snapshots,
        )

        q_norm, k_norm = q, k
        q_rstd = k_rstd = None
        if use_qk_l2norm_in_kernel:
            q_norm, q_rstd = l2norm_fwd(q)
            k_norm, k_rstd = l2norm_fwd(k)

        chunk_indices = (
            prepare_chunk_indices(cu_seqlens, 64, cu_seqlens_cpu=cu_seqlens_cpu)
            if cu_seqlens is not None
            else None
        )
        g_cumsum = kda_gate_chunk_cumsum(
            g=g_raw,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=RCP_LN2,
            chunk_size=64,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            lower_bound=lower_bound,
        )
        w, u, _qg, kg, Aqk, Akk = chunk_kda_fwd_intra(
            q=q_norm,
            k=k_norm,
            v=v,
            gk=g_cumsum,
            beta=beta,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=64,
            chunk_indices=chunk_indices,
            safe_gate=FLA_SAFE_GATE,
            disable_recompute=False,
        )
        h, v_new, final_state, snapshots = chunk_gated_delta_rule_fwd_h_with_snapshots(
            k=kg,
            w=w,
            u=u,
            gk=g_cumsum,
            initial_state=initial_state,
            output_final_state=output_final_state,
            snapshot_slot_by_chunk=snapshot_slot_by_chunk,
            final_snapshot_slot_by_seq=final_snapshot_slot_by_seq,
            num_snapshots=int(num_snapshots),
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            use_exp2=True,
        )
        out = chunk_gla_fwd_o_gk(
            q=q_norm,
            v=v_new,
            g=g_cumsum,
            A=Aqk,
            h=h,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=64,
            chunk_indices=chunk_indices,
            use_exp2=True,
        )
        ctx.save_for_backward(
            q_norm,
            q_rstd if q_rstd is not None else q.new_empty(0),
            k_norm,
            k_rstd if k_rstd is not None else k.new_empty(0),
            v,
            g_raw,
            g_cumsum,
            beta,
            A_log,
            dt_bias,
            Aqk,
            Akk,
            initial_state,
            snapshot_slot_by_chunk,
            final_snapshot_slot_by_seq,
        )
        ctx.cu_seqlens = cu_seqlens
        ctx.chunk_indices = chunk_indices
        ctx.scale = scale
        ctx.lower_bound = lower_bound
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        return out.to(q.dtype), final_state, snapshots

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor | None) -> tuple[Any, ...]:
        _ensure_kda_runtime_compat()
        from fla.modules.l2norm import l2norm_bwd
        from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
        from fla.ops.kda.chunk_bwd import (
            chunk_kda_bwd_dAv,
            chunk_kda_bwd_wy_dqkg_fused,
        )
        from fla.ops.kda.chunk_intra import chunk_kda_bwd_intra
        from fla.ops.kda.gate import kda_gate_bwd
        from fla.ops.kda.wy_fast import recompute_w_u_fwd
        from fla.ops.utils import chunk_local_cumsum

        from art.megatron.gdn.fla_hld_kernels import (
            chunk_gated_delta_rule_bwd_dhu_with_snapshots,
        )

        (
            q_norm,
            q_rstd,
            k_norm,
            k_rstd,
            v,
            g_raw,
            g_cumsum,
            beta,
            A_log,
            dt_bias,
            Aqk,
            Akk,
            initial_state,
            snapshot_slot_by_chunk,
            final_snapshot_slot_by_seq,
        ) = ctx.saved_tensors
        do = grad_outputs[0]
        if do is None:
            do = v.new_zeros(v.shape)
        do = cast(Tensor, do).contiguous()
        dht = grad_outputs[1]
        if dht is not None:
            dht = dht.contiguous()
        d_snapshots = grad_outputs[2]
        if d_snapshots is not None:
            d_snapshots = d_snapshots.contiguous()

        w, u, qg, kg = recompute_w_u_fwd(
            q=q_norm,
            k=k_norm,
            v=v,
            beta=beta,
            A=Akk,
            gk=g_cumsum,
            cu_seqlens=ctx.cu_seqlens,
            chunk_indices=ctx.chunk_indices,
        )
        h, v_new, _ = chunk_gated_delta_rule_fwd_h(
            k=kg,
            w=w,
            u=u,
            gk=g_cumsum,
            initial_state=initial_state,
            output_final_state=False,
            cu_seqlens=ctx.cu_seqlens,
            chunk_indices=ctx.chunk_indices,
            use_exp2=True,
        )
        dAqk, dv_local = chunk_kda_bwd_dAv(
            q=q_norm,
            k=k_norm,
            v=v_new,
            do=do,
            A=Aqk,
            scale=ctx.scale,
            cu_seqlens=ctx.cu_seqlens,
            chunk_size=64,
            chunk_indices=ctx.chunk_indices,
        )
        dh, dh0, dv = chunk_gated_delta_rule_bwd_dhu_with_snapshots(
            q=qg,
            k=kg,
            w=w,
            gk=g_cumsum,
            h0=initial_state,
            dht=dht,
            d_snapshots=d_snapshots,
            snapshot_slot_by_chunk=snapshot_slot_by_chunk,
            final_snapshot_slot_by_seq=final_snapshot_slot_by_seq,
            do=do,
            dv=dv_local,
            scale=ctx.scale,
            cu_seqlens=ctx.cu_seqlens,
            chunk_indices=ctx.chunk_indices,
            use_exp2=True,
        )
        dq, dk, dv, db, dg, dAkk = chunk_kda_bwd_wy_dqkg_fused(
            q=q_norm,
            k=k_norm,
            v=v,
            v_new=v_new,
            g=g_cumsum,
            beta=beta,
            A=Akk,
            h=h,
            do=do,
            dh=dh,
            dv=dv,
            scale=ctx.scale,
            cu_seqlens=ctx.cu_seqlens,
            chunk_size=64,
            chunk_indices=ctx.chunk_indices,
        )
        dq, dk, db, dg = chunk_kda_bwd_intra(
            q=q_norm,
            k=k_norm,
            g=g_cumsum,
            beta=beta,
            dAqk=dAqk,
            dAkk=dAkk,
            dq=dq,
            dk=dk,
            db=db,
            dg=dg,
            cu_seqlens=ctx.cu_seqlens,
            chunk_size=64,
            chunk_indices=ctx.chunk_indices,
            safe_gate=FLA_SAFE_GATE,
        )
        dg = chunk_local_cumsum(
            dg,
            chunk_size=64,
            reverse=True,
            cu_seqlens=ctx.cu_seqlens,
            chunk_indices=ctx.chunk_indices,
        )
        dg_raw, dA_log, ddt_bias = kda_gate_bwd(
            g=g_raw,
            A_log=A_log,
            dt_bias=dt_bias,
            dyg=dg,
            lower_bound=ctx.lower_bound,
        )
        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q_norm, q_rstd, dq)
            dk = l2norm_bwd(k_norm, k_rstd, dk)
        dh0_out = (
            dh0.to(initial_state.dtype)
            if dh0 is not None and initial_state is not None
            else None
        )
        return (
            dq.to(q_norm.dtype),
            dk.to(k_norm.dtype),
            dv.to(v.dtype),
            dg_raw.to(g_raw.dtype),
            db.to(beta.dtype),
            dA_log.to(A_log.dtype) if dA_log is not None else None,
            ddt_bias.to(dt_bias.dtype) if ddt_bias is not None else None,
            dh0_out,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def chunk_kda_with_snapshots(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    g_raw: Tensor,
    beta: Tensor,
    A_log: Tensor,
    dt_bias: Tensor,
    initial_state: Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: Tensor | None = None,
    cu_seqlens_cpu: Tensor | None = None,
    snapshot_slot_by_chunk: Tensor | None = None,
    final_snapshot_slot_by_seq: Tensor | None = None,
    num_snapshots: int = 0,
    scale: float | None = None,
    lower_bound: float = -5.0,
    use_qk_l2norm_in_kernel: bool = True,
) -> tuple[Tensor, Tensor | None, Tensor]:
    """Run single-rank FLA KDA returning `(out, final_state, snapshots)`."""
    lower_bound = validated_gate_lower_bound(float(lower_bound))
    if scale is None:
        scale = float(q.shape[-1] ** -0.5)
    init_state = (
        initial_state.float().contiguous() if initial_state is not None else None
    )
    return _ChunkKdaWithSnapshots.apply(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        g_raw.contiguous(),
        beta.contiguous(),
        A_log.contiguous(),
        dt_bias.contiguous(),
        init_state,
        cu_seqlens,
        cu_seqlens_cpu,
        snapshot_slot_by_chunk,
        final_snapshot_slot_by_seq,
        int(num_snapshots),
        bool(output_final_state),
        float(scale),
        lower_bound,
        bool(use_qk_l2norm_in_kernel),
    )


def _tensor(value: Any) -> Tensor:
    return value[0] if isinstance(value, tuple) else value


def _mark_tp_param(param: nn.Parameter, *, partition_dim: int) -> None:
    setattr(param, "tensor_model_parallel", True)
    setattr(param, "partition_dim", int(partition_dim))
    setattr(param, "partition_stride", 1)


_KDA_NORM_CHUNK_TOKENS = 4096


def _kda_rms_norm_gated_eager(
    hidden_states: Tensor,
    gate: Tensor,
    weight: Tensor,
    eps: float,
) -> Tensor:
    dtype = hidden_states.dtype
    x = hidden_states.float()
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    x = x * weight.float()
    x = x * torch.sigmoid(gate.float())
    return x.to(dtype)


class _KdaRmsNormGatedChunked(torch.autograd.Function):
    """Token-chunked gated RMSNorm avoiding multi-GiB FP32 autograd saves on long contexts."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: Tensor,
        gate: Tensor,
        weight: Tensor,
        eps: float,
        chunk_tokens: int,
    ) -> Tensor:
        orig_shape = hidden_states.shape
        head_dim = int(orig_shape[-1])
        num_heads = int(orig_shape[-2])
        hs_3d = hidden_states.reshape(-1, num_heads, head_dim)
        gate_3d = gate.reshape(-1, num_heads, head_dim)
        total = int(hs_3d.shape[0])
        out = torch.empty_like(hs_3d)
        for start in range(0, total, chunk_tokens):
            end = min(start + chunk_tokens, total)
            out[start:end] = _kda_rms_norm_gated_eager(
                hs_3d[start:end], gate_3d[start:end], weight, eps
            )
        ctx.save_for_backward(hidden_states, gate, weight)
        ctx.eps = float(eps)
        ctx.chunk_tokens = int(chunk_tokens)
        return out.reshape(orig_shape)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Any, ...]:
        (grad_out,) = cast(tuple[Tensor | None], grad_outputs)
        hidden_states, gate, weight = ctx.saved_tensors
        needs_hs, needs_gate, needs_w = ctx.needs_input_grad[:3]
        orig_shape = hidden_states.shape
        head_dim = int(orig_shape[-1])
        num_heads = int(orig_shape[-2])
        chunk_tokens = int(ctx.chunk_tokens)
        eps = float(ctx.eps)

        hs_3d = hidden_states.detach().reshape(-1, num_heads, head_dim)
        gate_3d = gate.detach().reshape(-1, num_heads, head_dim)
        total = int(hs_3d.shape[0])
        grad_hs_3d = torch.empty_like(hs_3d) if needs_hs else None
        grad_gate_3d = torch.empty_like(gate_3d) if needs_gate else None
        grad_w = (
            torch.zeros(weight.shape, device=weight.device, dtype=torch.float32)
            if needs_w
            else None
        )

        if grad_out is None or total == 0 or not (needs_hs or needs_gate or needs_w):
            if grad_hs_3d is not None:
                grad_hs_3d.zero_()
            if grad_gate_3d is not None:
                grad_gate_3d.zero_()
            return (
                grad_hs_3d.reshape(orig_shape) if grad_hs_3d is not None else None,
                grad_gate_3d.reshape(orig_shape) if grad_gate_3d is not None else None,
                grad_w,
                None,
                None,
            )

        go_3d = grad_out.reshape(total, num_heads, head_dim)
        for start in range(0, total, chunk_tokens):
            end = min(start + chunk_tokens, total)
            hs_c = hs_3d[start:end].detach().requires_grad_(needs_hs)
            gate_c = gate_3d[start:end].detach().requires_grad_(needs_gate)
            w_c = weight.detach().requires_grad_(needs_w)
            with torch.enable_grad():
                out_c = _kda_rms_norm_gated_eager(hs_c, gate_c, w_c, eps)
            inps: list[Tensor] = []
            tags: list[str] = []
            if needs_hs:
                inps.append(hs_c)
                tags.append("hs")
            if needs_gate:
                inps.append(gate_c)
                tags.append("gate")
            if needs_w:
                inps.append(w_c)
                tags.append("w")
            grads = torch.autograd.grad(
                out_c, inps, go_3d[start:end], allow_unused=True
            )
            for tag, g in zip(tags, grads, strict=True):
                if tag == "hs" and grad_hs_3d is not None:
                    if g is None:
                        grad_hs_3d[start:end].zero_()
                    else:
                        grad_hs_3d[start:end].copy_(g)
                elif tag == "gate" and grad_gate_3d is not None:
                    if g is None:
                        grad_gate_3d[start:end].zero_()
                    else:
                        grad_gate_3d[start:end].copy_(g)
                elif tag == "w" and grad_w is not None and g is not None:
                    grad_w.add_(g.float())

        return (
            grad_hs_3d.reshape(orig_shape) if grad_hs_3d is not None else None,
            grad_gate_3d.reshape(orig_shape) if grad_gate_3d is not None else None,
            grad_w.to(weight.dtype) if grad_w is not None else None,
            None,
            None,
        )


class Glm53KdaRmsNormGated(nn.Module):
    """Sigmoid-gated per-head RMSNorm matching `Glm5NextTextRMSNormGated` (`eps=1e-5`)."""

    def __init__(self, head_dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.head_dim))

    def forward(self, hidden_states: Tensor, gate: Tensor) -> Tensor:
        if hidden_states.ndim < 3:
            return _kda_rms_norm_gated_eager(hidden_states, gate, self.weight, self.eps)
        num_heads = int(hidden_states.shape[-2])
        head_dim = int(hidden_states.shape[-1])
        total_tokens = int(hidden_states.numel()) // max(1, num_heads * head_dim)
        if total_tokens <= _KDA_NORM_CHUNK_TOKENS:
            return _kda_rms_norm_gated_eager(hidden_states, gate, self.weight, self.eps)
        if not torch.is_grad_enabled():
            orig_shape = hidden_states.shape
            hs_3d = hidden_states.reshape(total_tokens, num_heads, head_dim)
            gate_3d = gate.reshape(total_tokens, num_heads, head_dim)
            out = torch.empty_like(hs_3d)
            for start in range(0, total_tokens, _KDA_NORM_CHUNK_TOKENS):
                end = min(start + _KDA_NORM_CHUNK_TOKENS, total_tokens)
                out[start:end] = _kda_rms_norm_gated_eager(
                    hs_3d[start:end], gate_3d[start:end], self.weight, self.eps
                )
            return out.reshape(orig_shape)
        return cast(
            Tensor,
            _KdaRmsNormGatedChunked.apply(
                hidden_states,
                gate,
                self.weight,
                self.eps,
                _KDA_NORM_CHUNK_TOKENS,
            ),
        )


class _KdaTreeStateCache:
    """Per-layer prefix-tree state cache for conv + KDA recurrent states across depths."""

    def __init__(self, *, device: torch.device) -> None:
        self._device = device
        self._conv_chunks: list[Tensor] = []
        self._rec_chunks: list[Tensor] = []
        self._source_by_family: list[tuple[int, int] | None] = []

    def append(self, bucket: GdnSegmentBucketPlan, conv: Tensor, rec: Tensor) -> None:
        self.append_families(_bucket_family_indices_cpu(bucket), conv, rec)

    def append_families(
        self, family_indices: tuple[int, ...], conv: Tensor, rec: Tensor
    ) -> None:
        if not family_indices:
            return
        chunk_idx = len(self._conv_chunks)
        self._conv_chunks.append(conv)
        self._rec_chunks.append(rec)
        max_family = max(int(i) for i in family_indices)
        if max_family >= len(self._source_by_family):
            self._source_by_family.extend(
                None for _ in range(max_family + 1 - len(self._source_by_family))
            )
        for row_idx, fam_idx in enumerate(family_indices):
            self._source_by_family[int(fam_idx)] = (chunk_idx, row_idx)

    def _mixed_states(
        self,
        kda: "Glm53KdaSelfAttention",
        family_indices: tuple[int, ...],
        *,
        state_reference: Tensor,
        roots_allowed: bool,
    ) -> tuple[Tensor, Tensor]:
        batch = len(family_indices)
        conv_out = kda._zero_conv_state(state_reference, batch_size=batch)
        rec_out = kda._zero_recurrent_state(state_reference, batch_size=batch)
        rows_by_chunk: dict[int, tuple[list[int], list[int]]] = {}
        for dest_row, fam in enumerate(family_indices):
            if fam < 0:
                if not roots_allowed:
                    raise RuntimeError("Missing remote parent family in KDA exchange")
                continue
            source = (
                self._source_by_family[fam]
                if fam < len(self._source_by_family)
                else None
            )
            if source is None:
                raise RuntimeError(f"KDA tree state cache missing parent family {fam}")
            chunk_idx, src_row = source
            dest_rows, src_rows = rows_by_chunk.setdefault(chunk_idx, ([], []))
            dest_rows.append(dest_row)
            src_rows.append(src_row)
        if not rows_by_chunk:
            return conv_out, rec_out
        conv_rows = conv_out.clone()
        rec_rows = rec_out.clone()
        for chunk_idx, (dest_rows, src_rows) in rows_by_chunk.items():
            dest_t = torch.tensor(dest_rows, dtype=torch.long, device=self._device)
            src_t = torch.tensor(src_rows, dtype=torch.long, device=self._device)
            conv_rows = conv_rows.index_copy(
                0, dest_t, self._conv_chunks[chunk_idx].index_select(0, src_t)
            )
            rec_rows = rec_rows.index_copy(
                0, dest_t, self._rec_chunks[chunk_idx].index_select(0, src_t)
            )
        return conv_rows, rec_rows

    def parent_states(
        self,
        kda: "Glm53KdaSelfAttention",
        bucket: GdnSegmentBucketPlan,
        *,
        state_reference: Tensor,
    ) -> tuple[Tensor, Tensor]:
        parent_ids = _bucket_parent_indices_cpu(bucket)
        if all(p < 0 for p in parent_ids):
            return (
                kda._zero_conv_state(state_reference, batch_size=bucket.segment_count),
                kda._zero_recurrent_state(
                    state_reference, batch_size=bucket.segment_count
                ),
            )
        return self._mixed_states(
            kda, parent_ids, state_reference=state_reference, roots_allowed=True
        )

    def exchange_remote_parent_states(
        self,
        kda: "Glm53KdaSelfAttention",
        exchange: GdnStateExchangePlan | None,
        *,
        state_reference: Tensor,
        rank: int,
        group: Any | None,
        cp_dependency: Tensor | None,
    ) -> Tensor | None:
        if exchange is None:
            return cp_dependency
        from art.megatron.gdn.layout import exchange_rank_tensor_all_to_all

        if len(exchange.source_family_indices) == 0:
            source_conv = kda._zero_conv_state(
                state_reference, batch_size=0
            ).requires_grad_(True)
            source_rec = kda._zero_recurrent_state(
                state_reference, batch_size=0
            ).requires_grad_(True)
        else:
            source_conv, source_rec = self._mixed_states(
                kda,
                tuple(int(i) for i in exchange.source_family_indices),
                state_reference=state_reference,
                roots_allowed=False,
            )
        if cp_dependency is not None:
            source_conv = _add_autograd_dependency(source_conv, cp_dependency)
            source_rec = _add_autograd_dependency(source_rec, cp_dependency)
        remote_conv = exchange_rank_tensor_all_to_all(
            source_conv,
            exchange.exchange,
            rank=rank,
            group=group,
            backward_plan=exchange.reverse_exchange,
        )
        remote_rec = exchange_rank_tensor_all_to_all(
            source_rec,
            exchange.exchange,
            rank=rank,
            group=group,
            backward_plan=exchange.reverse_exchange,
        )
        self.append_families(
            tuple(int(i) for i in exchange.dest_family_indices),
            remote_conv,
            remote_rec,
        )
        dep = _make_zero_autograd_dependency(
            source_conv, source_rec, remote_conv, remote_rec
        )
        return dep if cp_dependency is None else dep + cp_dependency


class Glm53KdaSelfAttention(MegatronModule):
    """Megatron TP/SP/CP/Prefix-Tree KDA attention layer for GLM-5.3-Flash."""

    def __init__(
        self,
        config: Any,
        submodules: Any,
        layer_number: int,
        pg_collection: ProcessGroupCollection | None = None,
        **_: Any,
    ) -> None:
        super().__init__(config=config)
        self.layer_number = int(layer_number)
        if pg_collection is None:
            pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        self.pg_collection = pg_collection
        self.tp_group = pg_collection.tp
        self.tp_size = get_pg_size(self.tp_group)
        self.cp_group = pg_collection.cp

        self.hidden_size = int(config.hidden_size)
        self.num_heads = int(getattr(config, "glm53_linear_num_heads", 64))
        self.head_dim = int(getattr(config, "glm53_linear_head_dim", 128))
        self.conv_kernel_size = int(getattr(config, "glm53_linear_conv_kernel_size", 4))
        self.gate_lower_bound = validated_gate_lower_bound(
            float(getattr(config, "glm53_linear_gate_lower_bound", -5.0))
        )
        self.rms_norm_eps = float(getattr(config, "layernorm_epsilon", 1e-5))
        if self.num_heads % self.tp_size != 0:
            raise ValueError(
                f"GLM-5.3 KDA num_heads ({self.num_heads}) must be divisible by TP ({self.tp_size})."
            )
        self.local_num_heads = self.num_heads // self.tp_size
        self.qkv_dim = self.num_heads * self.head_dim
        self.local_qkv_dim = self.local_num_heads * self.head_dim

        col_builder = submodules.column_linear
        row_builder = submodules.row_linear
        dup_builder = submodules.duplicated_linear

        col_kwargs = {
            "config": config,
            "init_method": config.init_method,
            "gather_output": False,
            "bias": False,
            "skip_bias_add": False,
            "is_expert": False,
            "tp_group": self.tp_group,
        }
        dup_kwargs = {
            "config": config,
            "init_method": config.init_method,
            "bias": False,
            "skip_bias_add": False,
            "skip_weight_param_allocation": False,
            "parallel_mode": "duplicated",
        }
        self.q_proj: Any = build_module(
            col_builder,
            self.hidden_size,
            self.qkv_dim,
            tp_comm_buffer_name="kda_q_proj",
            **col_kwargs,
        )
        self.k_proj: Any = build_module(
            col_builder,
            self.hidden_size,
            self.qkv_dim,
            tp_comm_buffer_name="kda_k_proj",
            **col_kwargs,
        )
        self.v_proj: Any = build_module(
            col_builder,
            self.hidden_size,
            self.qkv_dim,
            tp_comm_buffer_name="kda_v_proj",
            **col_kwargs,
        )
        self.b_proj: Any = build_module(
            col_builder,
            self.hidden_size,
            self.num_heads,
            tp_comm_buffer_name="kda_b_proj",
            **col_kwargs,
        )
        self.f_a_proj: Any = build_module(
            dup_builder,
            self.hidden_size,
            self.head_dim,
            tp_comm_buffer_name="kda_f_a_proj",
            **dup_kwargs,
        )
        self.f_b_proj: Any = build_module(
            col_builder,
            self.head_dim,
            self.qkv_dim,
            tp_comm_buffer_name="kda_f_b_proj",
            **col_kwargs,
        )
        self.g_a_proj: Any = build_module(
            dup_builder,
            self.hidden_size,
            self.head_dim,
            tp_comm_buffer_name="kda_g_a_proj",
            **dup_kwargs,
        )
        self.g_b_proj: Any = build_module(
            col_builder,
            self.head_dim,
            self.qkv_dim,
            tp_comm_buffer_name="kda_g_b_proj",
            **col_kwargs,
        )
        self.out_proj: Any = build_module(
            row_builder,
            self.qkv_dim,
            self.hidden_size,
            config=config,
            init_method=config.output_layer_init_method,
            bias=False,
            input_is_parallel=True,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name="kda_out_proj",
            tp_group=self.tp_group,
        )

        self.q_conv1d = nn.Conv1d(
            self.local_qkv_dim,
            self.local_qkv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.local_qkv_dim,
            padding=self.conv_kernel_size - 1,
            bias=False,
        )
        self.k_conv1d = nn.Conv1d(
            self.local_qkv_dim,
            self.local_qkv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.local_qkv_dim,
            padding=self.conv_kernel_size - 1,
            bias=False,
        )
        self.v_conv1d = nn.Conv1d(
            self.local_qkv_dim,
            self.local_qkv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.local_qkv_dim,
            padding=self.conv_kernel_size - 1,
            bias=False,
        )
        for conv in (self.q_conv1d, self.k_conv1d, self.v_conv1d):
            _mark_tp_param(conv.weight, partition_dim=0)

        self.A_log = nn.Parameter(
            torch.zeros(self.local_num_heads, dtype=torch.float32)
        )
        self.dt_bias = nn.Parameter(
            torch.zeros(self.local_qkv_dim, dtype=torch.float32)
        )
        _mark_tp_param(self.A_log, partition_dim=0)
        _mark_tp_param(self.dt_bias, partition_dim=0)
        setattr(self.A_log, "_keep_fp32", True)
        setattr(self.dt_bias, "_keep_fp32", True)
        self._keep_fp32_parameters = ("A_log", "dt_bias")

        self.o_norm = Glm53KdaRmsNormGated(self.head_dim, eps=self.rms_norm_eps)

        # Optional LoRA adapters attached by `apply_glm53_kda_lora` (out_proj is wrapped directly)
        self.q_lora: Any = None
        self.k_lora: Any = None
        self.v_lora: Any = None
        self.b_lora: Any = None
        self.f_a_lora: Any = None
        self.f_b_lora: Any = None
        self.g_a_lora: Any = None
        self.g_b_lora: Any = None

    def _column_lora_input(self, x: Tensor) -> Tensor:
        if self.tp_size <= 1:
            return x
        if bool(getattr(self.config, "sequence_parallel", False)):
            return gather_from_sequence_parallel_region(x, group=self.tp_group)
        return copy_to_tensor_model_parallel_region(x, group=self.tp_group)

    def _zero_conv_state(self, reference: Tensor, *, batch_size: int) -> Tensor:
        return reference.new_zeros(
            (batch_size, 3 * self.local_qkv_dim, self.conv_kernel_size - 1),
            dtype=reference.dtype,
        )

    def _zero_recurrent_state(self, reference: Tensor, *, batch_size: int) -> Tensor:
        return reference.new_zeros(
            (batch_size, self.local_num_heads, self.head_dim, self.head_dim),
            dtype=torch.float32,
        )

    def _conv_weight_flat(self, dtype: torch.dtype) -> Tensor:
        return torch.cat(
            (
                self.q_conv1d.weight.squeeze(1),
                self.k_conv1d.weight.squeeze(1),
                self.v_conv1d.weight.squeeze(1),
            ),
            dim=0,
        ).to(dtype=dtype)

    def _project_inputs(
        self, hidden_states: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Project `[S_sp, B, D]` -> `(qkv[B,S,3*local_qkv], g_raw[B,S,H,D], beta[B,S,H], gate[B,S,H,D])`."""
        col_x = (
            self._column_lora_input(hidden_states)
            if any(
                lora is not None
                for lora in (self.q_lora, self.k_lora, self.v_lora, self.b_lora)
            )
            else None
        )
        q = _tensor(self.q_proj(hidden_states))
        if self.q_lora is not None:
            q = q + self.q_lora(col_x)
        k = _tensor(self.k_proj(hidden_states))
        if self.k_lora is not None:
            k = k + self.k_lora(col_x)
        v = _tensor(self.v_proj(hidden_states))
        if self.v_lora is not None:
            v = v + self.v_lora(col_x)
        b_logits = _tensor(self.b_proj(hidden_states))
        if self.b_lora is not None:
            b_logits = b_logits + self.b_lora(col_x)

        f_a = _tensor(self.f_a_proj(hidden_states))
        if self.f_a_lora is not None:
            f_a = f_a + self.f_a_lora(hidden_states)
        f_b = _tensor(self.f_b_proj(f_a))
        if self.f_b_lora is not None:
            f_b = f_b + self.f_b_lora(self._column_lora_input(f_a))

        g_a = _tensor(self.g_a_proj(hidden_states))
        if self.g_a_lora is not None:
            g_a = g_a + self.g_a_lora(hidden_states)
        g_b = _tensor(self.g_b_proj(g_a))
        if self.g_b_lora is not None:
            g_b = g_b + self.g_b_lora(self._column_lora_input(g_a))

        seq_len, batch = q.shape[:2]
        dtype = q.dtype
        # [S, B, *] -> [B, S, *]
        qkv = torch.cat((q, k, v), dim=-1).transpose(0, 1).contiguous()
        g_raw = (
            f_b.transpose(0, 1)
            .contiguous()
            .view(batch, seq_len, self.local_num_heads, self.head_dim)
        )
        # FP32 like vLLM's FlashKDA / fused recurrent kernels, which sigmoid the BF16
        # logits in FP32 and never round beta to BF16; FLA's KDA kernels take FP32 beta.
        beta = torch.sigmoid(b_logits.transpose(0, 1).float()).contiguous()
        gate = (
            g_b.transpose(0, 1)
            .contiguous()
            .view(batch, seq_len, self.local_num_heads, self.head_dim)
        )
        return qkv, g_raw, beta, gate

    def _project_empty_inputs(
        self, hidden_states: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        dtype = hidden_states.dtype
        zero = hidden_states.sum() * 0.0
        for mod in (
            self.q_proj,
            self.k_proj,
            self.v_proj,
            self.b_proj,
            self.f_a_proj,
            self.f_b_proj,
            self.g_a_proj,
            self.g_b_proj,
        ):
            w = getattr(mod, "weight", None)
            if isinstance(w, Tensor):
                zero = zero + w.sum().to(dtype) * 0.0
        for lora in (
            self.q_lora,
            self.k_lora,
            self.v_lora,
            self.b_lora,
            self.f_a_lora,
            self.f_b_lora,
            self.g_a_lora,
            self.g_b_lora,
        ):
            if lora is not None:
                zero = zero + (lora.A_T.sum() + lora.B_T.sum()).to(dtype) * 0.0
        qkv = hidden_states.new_zeros((1, 0, 3 * self.local_qkv_dim)) + zero
        g_raw = (
            hidden_states.new_zeros((1, 0, self.local_num_heads, self.head_dim)) + zero
        )
        beta = (
            hidden_states.new_zeros((1, 0, self.local_num_heads), dtype=torch.float32)
            + zero
        )
        gate = (
            hidden_states.new_zeros((1, 0, self.local_num_heads, self.head_dim)) + zero
        )
        return qkv, g_raw, beta, gate

    def _run_kda_bucket(
        self,
        bucket: GdnSegmentBucketPlan,
        qkv_flat: Tensor,
        g_raw_flat: Tensor,
        beta_flat: Tensor,
        parent_states: tuple[Tensor, Tensor],
        *,
        group: Any | None,
        recurrent_cp: bool,
        output_final_state: bool,
        recompute_local_initial_cache: dict[tuple[int, int], Tensor] | None = None,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        from fla.ops.kda import chunk_kda

        conv_initial, recurrent_initial = parent_states
        token_count = int(qkv_flat.shape[0])
        batch_size = int(bucket.segment_count)

        conv_output_final_state = output_final_state
        chain_conv_final: Tensor | None = None
        chain_grad_dep: Tensor | None = None
        if recurrent_cp:
            conv_initial, chain_conv_final, chain_grad_dep = (
                _chain_conv_initial_and_final(
                    qkv_flat,
                    bucket.cu_seqlens_cpu,
                    bucket.lengths_by_rank_cpu,
                    conv_initial,
                    group=group,
                    output_final_state=output_final_state,
                )
            )
            conv_output_final_state = False

        conv_w = self._conv_weight_flat(qkv_flat.dtype)
        if token_count > 0:
            qkv_conv, conv_final = packed_varlen_causal_conv(
                qkv_flat,
                bucket.cu_seqlens,
                conv_initial,
                conv_w,
                None,
                activation=PackedConvActivation.SILU_FP32,
                output_final_state=conv_output_final_state,
            )
        else:
            qkv_conv = qkv_flat
            conv_final = conv_initial if conv_output_final_state else None
        if recurrent_cp:
            conv_final = chain_conv_final

        q_seg, k_seg, v_seg = qkv_conv.split(self.local_qkv_dim, dim=-1)
        dense_local = (
            not recurrent_cp and token_count > 0 and _bucket_has_uniform_lengths(bucket)
        )
        if dense_local:
            seg_len = int(bucket.length)
            q_in = q_seg.view(batch_size, seg_len, self.local_num_heads, self.head_dim)
            k_in = k_seg.view(batch_size, seg_len, self.local_num_heads, self.head_dim)
            v_in = v_seg.view(batch_size, seg_len, self.local_num_heads, self.head_dim)
            g_in = g_raw_flat.view(
                batch_size, seg_len, self.local_num_heads, self.head_dim
            )
            beta_in = beta_flat.view(batch_size, seg_len, self.local_num_heads)
        else:
            q_in = q_seg.view(1, token_count, self.local_num_heads, self.head_dim)
            k_in = k_seg.view(1, token_count, self.local_num_heads, self.head_dim)
            v_in = v_seg.view(1, token_count, self.local_num_heads, self.head_dim)
            g_in = g_raw_flat.view(1, token_count, self.local_num_heads, self.head_dim)
            beta_in = beta_flat.view(1, token_count, self.local_num_heads)

        if recurrent_cp:
            precomputed_local_initial: Tensor | None = None
            capture_local_initial: list[Tensor] | None = None
            cache_key = (id(self), id(bucket))
            if recompute_local_initial_cache is not None:
                if torch.is_grad_enabled():
                    precomputed_local_initial = recompute_local_initial_cache.pop(
                        cache_key, None
                    )
                else:
                    capture_local_initial = []
            rec_out, rec_final = chunk_kda_native_cp(
                q_in,
                k_in,
                v_in,
                g_raw=g_in,
                beta=beta_in,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                initial_state=recurrent_initial,
                group=group,
                output_final_state=output_final_state,
                cu_seqlens=bucket.cu_seqlens,
                cu_seqlens_cpu=bucket.cu_seqlens_cpu,
                lengths_by_rank_cpu=bucket.lengths_by_rank_cpu,
                lower_bound=self.gate_lower_bound,
                use_qk_l2norm_in_kernel=True,
                precomputed_local_initial=precomputed_local_initial,
                capture_local_initial=capture_local_initial,
            )
            if recompute_local_initial_cache is not None and capture_local_initial:
                recompute_local_initial_cache[cache_key] = capture_local_initial[0]
        elif token_count == 0:
            rec_out = q_in
            rec_final = recurrent_initial if output_final_state else None
        else:
            rec_out, rec_final = chunk_kda(
                q_in,
                k_in,
                v_in,
                g_in,
                beta_in,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                initial_state=recurrent_initial,
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                safe_gate=FLA_SAFE_GATE,
                lower_bound=self.gate_lower_bound,
                cu_seqlens=None if dense_local else bucket.cu_seqlens,
                cu_seqlens_cpu=None if dense_local else bucket.cu_seqlens_cpu,
            )
            if dense_local:
                rec_out = rec_out.reshape(
                    1, token_count, self.local_num_heads, self.head_dim
                )

        if chain_grad_dep is not None:
            rec_out = _add_autograd_dependency(rec_out, chain_grad_dep)
            if conv_final is not None:
                conv_final = _add_autograd_dependency(conv_final, chain_grad_dep)
            if rec_final is not None:
                rec_final = _add_autograd_dependency(rec_final, chain_grad_dep)
        return rec_out[0], conv_final, rec_final

    def _run_kda_bucket_with_snapshots(
        self,
        bucket: GdnSegmentBucketPlan,
        qkv_flat: Tensor,
        g_raw_flat: Tensor,
        beta_flat: Tensor,
        parent_states: tuple[Tensor, Tensor],
        *,
        group: Any | None,
        recurrent_cp: bool,
        output_final_state: bool,
        recompute_local_initial_cache: dict[tuple[int, int], Tensor] | None = None,
    ) -> tuple[Tensor, Tensor | None, Tensor | None, Tensor, Tensor]:
        """Run an HLD KDA bucket emitting fused chunk-boundary recurrent & conv snapshots."""
        snapshot_plan = bucket.snapshot_plan
        if snapshot_plan is None:
            raise ValueError(
                "_run_kda_bucket_with_snapshots requires bucket.snapshot_plan"
            )
        conv_initial, recurrent_initial = parent_states
        token_count = int(qkv_flat.shape[0])

        # Gather causal-conv tail windows from RAW pre-conv qkv so backward autograd
        # accumulates light-child conv tail gradients directly onto raw qkv.
        conv_snapshots = _extract_conv_snapshots(
            qkv_flat,
            snapshot_plan.conv_snapshot_token_ends,
            tail_width=int(conv_initial.shape[-1]),
        )

        conv_output_final_state = output_final_state
        chain_conv_final: Tensor | None = None
        chain_grad_dep: Tensor | None = None
        if recurrent_cp:
            conv_initial, chain_conv_final, chain_grad_dep = (
                _chain_conv_initial_and_final(
                    qkv_flat,
                    bucket.cu_seqlens_cpu,
                    bucket.lengths_by_rank_cpu,
                    conv_initial,
                    group=group,
                    output_final_state=output_final_state,
                )
            )
            conv_output_final_state = False

        conv_w = self._conv_weight_flat(qkv_flat.dtype)
        if token_count > 0:
            qkv_conv, conv_final = packed_varlen_causal_conv(
                qkv_flat,
                bucket.cu_seqlens,
                conv_initial,
                conv_w,
                None,
                activation=PackedConvActivation.SILU_FP32,
                output_final_state=conv_output_final_state,
            )
        else:
            qkv_conv = qkv_flat
            conv_final = conv_initial if conv_output_final_state else None
        if recurrent_cp:
            conv_final = chain_conv_final

        q_seg, k_seg, v_seg = qkv_conv.split(self.local_qkv_dim, dim=-1)
        q_in = q_seg.view(1, token_count, self.local_num_heads, self.head_dim)
        k_in = k_seg.view(1, token_count, self.local_num_heads, self.head_dim)
        v_in = v_seg.view(1, token_count, self.local_num_heads, self.head_dim)
        g_in = g_raw_flat.view(1, token_count, self.local_num_heads, self.head_dim)
        beta_in = beta_flat.view(1, token_count, self.local_num_heads)

        if recurrent_cp:
            precomputed_local_initial: Tensor | None = None
            capture_local_initial: list[Tensor] | None = None
            cache_key = (id(self), id(bucket))
            if recompute_local_initial_cache is not None:
                if torch.is_grad_enabled():
                    precomputed_local_initial = recompute_local_initial_cache.pop(
                        cache_key, None
                    )
                else:
                    capture_local_initial = []
            rec_out, rec_final, rec_snapshots = chunk_kda_native_cp_with_snapshots(
                q_in,
                k_in,
                v_in,
                g_raw=g_in,
                beta=beta_in,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                initial_state=recurrent_initial,
                group=group,
                output_final_state=output_final_state,
                snapshot_slot_by_chunk=snapshot_plan.snapshot_slot_by_chunk,
                final_snapshot_slot_by_seq=snapshot_plan.final_snapshot_slot_by_seq,
                num_snapshots=snapshot_plan.snapshot_count,
                cu_seqlens=bucket.cu_seqlens,
                cu_seqlens_cpu=bucket.cu_seqlens_cpu,
                lengths_by_rank_cpu=bucket.lengths_by_rank_cpu,
                lower_bound=self.gate_lower_bound,
                use_qk_l2norm_in_kernel=True,
                precomputed_local_initial=precomputed_local_initial,
                capture_local_initial=capture_local_initial,
            )
            if recompute_local_initial_cache is not None and capture_local_initial:
                recompute_local_initial_cache[cache_key] = capture_local_initial[0]
        elif token_count == 0:
            if snapshot_plan.snapshot_count != 0:
                raise ValueError(
                    f"empty local KDA bucket cannot emit {snapshot_plan.snapshot_count} snapshots"
                )
            rec_out = q_in
            rec_final = recurrent_initial if output_final_state else None
            rec_snapshots = q_in.new_empty(
                (0, self.local_num_heads, self.head_dim, self.head_dim),
                dtype=torch.float32,
            )
        else:
            rec_out, rec_final, rec_snapshots = chunk_kda_with_snapshots(
                q_in,
                k_in,
                v_in,
                g_raw=g_in,
                beta=beta_in,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                initial_state=recurrent_initial,
                output_final_state=output_final_state,
                cu_seqlens=bucket.cu_seqlens,
                cu_seqlens_cpu=bucket.cu_seqlens_cpu,
                snapshot_slot_by_chunk=snapshot_plan.snapshot_slot_by_chunk,
                final_snapshot_slot_by_seq=snapshot_plan.final_snapshot_slot_by_seq,
                num_snapshots=snapshot_plan.snapshot_count,
                lower_bound=self.gate_lower_bound,
                use_qk_l2norm_in_kernel=True,
            )

        if chain_grad_dep is not None:
            rec_out = _add_autograd_dependency(rec_out, chain_grad_dep)
            if conv_final is not None:
                conv_final = _add_autograd_dependency(conv_final, chain_grad_dep)
            if rec_final is not None:
                rec_final = _add_autograd_dependency(rec_final, chain_grad_dep)
            if snapshot_plan.snapshot_count > 0:
                conv_snapshots = _add_autograd_dependency(
                    conv_snapshots, chain_grad_dep
                )
                rec_snapshots = _add_autograd_dependency(rec_snapshots, chain_grad_dep)
        return rec_out[0], conv_final, rec_final, conv_snapshots, rec_snapshots

    def _run_depth_buckets(
        self,
        qkv: Tensor,
        g_raw: Tensor,
        beta: Tensor,
        plan: GdnRankExecutionPlan,
        *,
        group: Any | None,
        cp_dependency: Tensor | None,
        recompute_local_initial_cache: dict[tuple[int, int], Tensor] | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        batch, seq_len = qkv.shape[:2]
        qkv_2d = qkv.reshape(batch * seq_len, 3 * self.local_qkv_dim)
        g_2d = g_raw.reshape(batch * seq_len, self.local_num_heads, self.head_dim)
        beta_2d = beta.reshape(batch * seq_len, self.local_num_heads)
        rec_out = qkv.new_zeros((batch, seq_len, self.local_num_heads, self.head_dim))

        state_cache = _KdaTreeStateCache(device=qkv.device)

        def _exec_bucket(
            bucket: GdnSegmentBucketPlan,
            *,
            recurrent_cp: bool,
            scale_parent: float | None,
        ) -> None:
            nonlocal rec_out, cp_dependency
            parent_conv, parent_rec = state_cache.parent_states(
                self, bucket, state_reference=qkv
            )
            if _bucket_has_parent_state(bucket):
                parent_conv, parent_rec = _couple_parent_states(parent_conv, parent_rec)
                if scale_parent is not None:
                    parent_conv = _scale_state_gradient(parent_conv, scale_parent)
                    parent_rec = _scale_state_gradient(parent_rec, scale_parent)

            flat_idx = bucket.row_indices.to(
                torch.long
            ) * seq_len + bucket.position_indices.to(torch.long)
            seg_qkv = qkv_2d.index_select(0, flat_idx)
            seg_g = g_2d.index_select(0, flat_idx)
            seg_beta = beta_2d.index_select(0, flat_idx)

            if cp_dependency is not None:
                seg_qkv = _add_autograd_dependency(seg_qkv, cp_dependency)
                seg_g = _add_autograd_dependency(seg_g, cp_dependency)
                seg_beta = _add_autograd_dependency(seg_beta, cp_dependency)
                parent_conv = _add_autograd_dependency(parent_conv, cp_dependency)
                parent_rec = _add_autograd_dependency(parent_rec, cp_dependency)

            snapshot_plan = bucket.snapshot_plan
            conv_snapshots: Tensor | None = None
            rec_snapshots: Tensor | None = None
            if snapshot_plan is not None:
                (
                    seg_out,
                    seg_conv,
                    seg_rec,
                    conv_snapshots,
                    rec_snapshots,
                ) = self._run_kda_bucket_with_snapshots(
                    bucket,
                    seg_qkv,
                    seg_g,
                    seg_beta,
                    (parent_conv, parent_rec),
                    group=group,
                    recurrent_cp=recurrent_cp,
                    output_final_state=bucket.needs_final_state,
                    recompute_local_initial_cache=recompute_local_initial_cache,
                )
            else:
                seg_out, seg_conv, seg_rec = self._run_kda_bucket(
                    bucket,
                    seg_qkv,
                    seg_g,
                    seg_beta,
                    (parent_conv, parent_rec),
                    group=group,
                    recurrent_cp=recurrent_cp,
                    output_final_state=bucket.needs_final_state,
                    recompute_local_initial_cache=recompute_local_initial_cache,
                )
            if bucket.needs_final_state and (seg_conv is None or seg_rec is None):
                raise RuntimeError("KDA tree bucket failed to return final states")
            dep_tensors: list[Tensor | None] = [seg_out]
            if (
                bucket.needs_final_state
                and seg_conv is not None
                and seg_rec is not None
            ):
                dep_tensors.extend((seg_conv, seg_rec))
            if (
                snapshot_plan is not None
                and snapshot_plan.snapshot_count > 0
                and conv_snapshots is not None
                and rec_snapshots is not None
            ):
                dep_tensors.extend((conv_snapshots, rec_snapshots))
            cp_dependency = _make_autograd_dependency(*dep_tensors)

            if int(bucket.real_token_count) > 0:
                rec_out = scatter_bucket_output_compact(
                    rec_out,
                    seg_out.unsqueeze(0).to(rec_out.dtype),
                    bucket.row_indices,
                    bucket.position_indices,
                    _bucket_output_mask(bucket),
                )
            if bucket.needs_final_state:
                state_cache.append(
                    bucket, cast(Tensor, seg_conv), cast(Tensor, seg_rec)
                )
            if snapshot_plan is not None and snapshot_plan.snapshot_count > 0:
                if conv_snapshots is None or rec_snapshots is None:
                    raise RuntimeError("HLD KDA snapshot bucket must return snapshots")
                state_cache.append_families(
                    snapshot_plan.snapshot_family_indices,
                    conv_snapshots,
                    rec_snapshots,
                )

        for depth, buckets in enumerate(plan.tree_segment_buckets_by_depth):
            if depth < len(plan.tree_state_exchanges_by_depth):
                cp_dependency = state_cache.exchange_remote_parent_states(
                    self,
                    plan.tree_state_exchanges_by_depth[depth],
                    state_reference=qkv,
                    rank=plan.cp_rank,
                    group=group,
                    cp_dependency=cp_dependency,
                )
            if depth < len(plan.tree_chain_buckets_by_depth):
                for chain_bucket in plan.tree_chain_buckets_by_depth[depth]:
                    _exec_bucket(
                        chain_bucket,
                        recurrent_cp=True,
                        scale_parent=1.0 / plan.cp_size,
                    )
            for local_bucket in buckets:
                _exec_bucket(local_bucket, recurrent_cp=False, scale_parent=None)

        return rec_out, cp_dependency

    def _project_output(
        self, core_out: Tensor, gate: Tensor, *, dependency: Tensor | None = None
    ) -> Tensor:
        batch, seq_len = core_out.shape[:2]
        if seq_len == 0:
            dtype = core_out.dtype
            zero = core_out.sum() * 0.0 + gate.sum() * 0.0
            if dependency is not None:
                zero = zero + dependency.to(dtype) * 0.0
            out_w = getattr(
                getattr(self.out_proj, "linear_proj", self.out_proj), "weight", None
            )
            if isinstance(out_w, Tensor):
                zero = zero + out_w.sum().to(dtype) * 0.0
            out_lora = getattr(self.out_proj, "lora", None)
            if out_lora is not None:
                zero = zero + (out_lora.A_T.sum() + out_lora.B_T.sum()).to(dtype) * 0.0
            return core_out.new_zeros((0, batch, self.hidden_size)) + zero
        normed = self.o_norm(core_out, gate).reshape(batch, seq_len, self.local_qkv_dim)
        # [B, S, D] -> [S, B, D] for Megatron RowParallelLinear
        normed_sbd = normed.transpose(0, 1).contiguous()
        if dependency is not None:
            normed_sbd = _add_autograd_dependency(normed_sbd, dependency)
        # Pad sequence for SP reduce-scatter when CP GDN token count isn't divisible by TP
        sp = bool(getattr(self.config, "sequence_parallel", False)) and self.tp_size > 1
        pad_tokens = (
            (self.tp_size - (seq_len % self.tp_size)) % self.tp_size if sp else 0
        )
        if pad_tokens > 0:
            normed_sbd = F.pad(normed_sbd, (0, 0, 0, 0, 0, pad_tokens))
        out = _tensor(self.out_proj(normed_sbd))
        return out

    @torch.compiler.disable
    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor | None = None,
        attention_bias: Any = None,
        **_: Any,
    ) -> tuple[Tensor, None]:
        del attention_mask
        plan: GdnRankExecutionPlan | None = getattr(
            attention_bias, "gdn_execution_plan", None
        )
        config_cp_size = int(getattr(self.config, "context_parallel_size", 1) or 1)
        if plan is None:
            if config_cp_size > 1:
                raise RuntimeError(
                    "GLM-5.3 KDA received no gdn_execution_plan in attention_bias "
                    f"while context_parallel_size={config_cp_size} "
                    f"(layer={self.layer_number}, "
                    f"attention_bias={type(attention_bias).__name__}); "
                    "refusing to silently fall back to local causal KDA."
                )
            if (
                attention_bias is not None
                and getattr(attention_bias, "group_ids", None) is not None
            ):
                raise RuntimeError(
                    "GLM-5.3 KDA received a prefix-tree attention_bias without "
                    f"gdn_execution_plan (layer={self.layer_number}, "
                    f"attention_bias={type(attention_bias).__name__}); "
                    "refusing to silently fall back to plain causal KDA."
                )
        elif config_cp_size > 1 and int(plan.cp_size) <= 1:
            raise RuntimeError(
                "GLM-5.3 KDA received a CP=1 gdn_execution_plan while "
                f"context_parallel_size={config_cp_size} "
                f"(layer={self.layer_number}); refusing to run without "
                "context-parallel state transfer."
            )
        _ensure_kda_runtime_compat()

        # Case 1: Context-parallel prefix-tree execution
        if plan is not None and int(plan.cp_size) > 1:
            cp_group = self.cp_group or _default_cp_group(int(plan.cp_size))
            gdn_hidden, original_shape = gdn_cp_attention_to_gdn_layout(
                hidden_states, plan, cp_group, gdn=self
            )
            empty_rank = int(plan.gdn_token_count) == 0
            if empty_rank:
                qkv, g_raw, beta, gate = self._project_empty_inputs(gdn_hidden)
                cp_dep: Tensor | None = _make_zero_autograd_dependency(gdn_hidden)
            else:
                qkv, g_raw, beta, gate = self._project_inputs(gdn_hidden)
                # Trim SP padding rows beyond plan.gdn_token_count
                if int(qkv.shape[1]) > int(plan.gdn_token_count):
                    n = int(plan.gdn_token_count)
                    qkv, g_raw, beta, gate = (
                        qkv[:, :n],
                        g_raw[:, :n],
                        beta[:, :n],
                        gate[:, :n],
                    )
                cp_dep = _empty_autograd_dependency(qkv)
            recompute_local_initial_cache = (
                _gdn_runtime_state(attention_bias).recompute_local_initial
                if attention_bias is not None and _is_megatron_checkpointing()
                else None
            )
            core_out, cp_dep = self._run_depth_buckets(
                qkv,
                g_raw,
                beta,
                plan,
                group=cp_group,
                cp_dependency=cp_dep,
                recompute_local_initial_cache=recompute_local_initial_cache,
            )
            gdn_out = self._project_output(core_out, gate, dependency=cp_dep)
            attn_out = gdn_cp_gdn_to_attention_layout(
                gdn_out, plan, original_shape, cp_group, gdn=self
            )
            return attn_out, None

        # Case 2: Single-rank prefix-tree execution
        if plan is not None:
            qkv, g_raw, beta, gate = self._project_inputs(hidden_states)
            core_out, _dep = self._run_depth_buckets(
                qkv, g_raw, beta, plan, group=None, cp_dependency=None
            )
            return self._project_output(core_out, gate), None

        # Case 3: Plain causal unpadded batch (e.g., standalone / HF oracle forward)
        from fla.ops.kda import chunk_kda

        qkv, g_raw, beta, gate = self._project_inputs(hidden_states)
        batch, seq_len = qkv.shape[:2]
        conv_w = torch.cat(
            (self.q_conv1d.weight, self.k_conv1d.weight, self.v_conv1d.weight), dim=0
        )
        # SiLU of the FP32 conv sum, rounded once, like vLLM's KDA conv kernels.
        mixed = (
            F.silu(
                F.conv1d(
                    qkv.transpose(1, 2).float(),
                    conv_w.float(),
                    padding=self.conv_kernel_size - 1,
                    groups=3 * self.local_qkv_dim,
                )[:, :, :seq_len]
            )
            .to(qkv.dtype)
            .transpose(1, 2)
        )
        q_s, k_s, v_s = mixed.split(self.local_qkv_dim, dim=-1)
        q_s = q_s.view(batch, seq_len, self.local_num_heads, self.head_dim)
        k_s = k_s.view(batch, seq_len, self.local_num_heads, self.head_dim)
        v_s = v_s.view(batch, seq_len, self.local_num_heads, self.head_dim)
        core_out, _ = chunk_kda(
            q_s,
            k_s,
            v_s,
            g_raw,
            beta,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            safe_gate=FLA_SAFE_GATE,
            lower_bound=self.gate_lower_bound,
        )
        return self._project_output(core_out, gate), None

    def backward_dw(self) -> None:
        for linear in (
            self.q_proj,
            self.k_proj,
            self.v_proj,
            self.b_proj,
            self.f_a_proj,
            self.f_b_proj,
            self.g_a_proj,
            self.g_b_proj,
            self.out_proj,
        ):
            fn = getattr(linear, "backward_dw", None)
            if callable(fn):
                fn()


def glm53_kda_submodules(backend: Any) -> Any:
    """Build submodule spec container for `Glm53KdaSelfAttention`."""
    from types import SimpleNamespace

    return SimpleNamespace(
        column_linear=backend.column_parallel_linear(),
        row_linear=backend.row_parallel_linear(),
        duplicated_linear=backend.linear(),
    )


__all__ = [
    "Glm53KdaRmsNormGated",
    "Glm53KdaSelfAttention",
    "chunk_kda_native_cp",
    "chunk_kda_native_cp_with_snapshots",
    "chunk_kda_with_snapshots",
    "fill_summary_transition_gk",
    "glm53_kda_submodules",
]
