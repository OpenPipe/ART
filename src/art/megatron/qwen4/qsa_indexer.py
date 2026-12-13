"""Qwen4 QSA block indexer, M-RoPE helper, and prefix-tree / CP state (`OpenPipe/ART#1236`).

Matches HuggingFace `transformers==5.26.0` `Qwen4MoeTextQSAIndexer` and vLLM QSA
indexer semantics:
  - `index_qk_proj`: `Linear(hidden_size=2048, (4 + 1) * 128 = 640, bias=False)`
  - `q_layernorm` / `k_layernorm`: `Qwen4RMSNorm(128, eps=1e-6)` (`1 + weight`)
  - `q`: `[B, S, 4, 128]` -> `q_layernorm` -> partial M-RoPE (`rotary_dim=64`)
  - `k`: `[B, S, 128]` -> non-overlapping groups of `compress_ratio=4` ->
    FP32 mean cast back to `k.dtype` -> `k_layernorm` -> group-start M-RoPE (`cos_groups[:,:,0]`)
  - Scores: `relu(q @ k_comp^T).sum(head) / sqrt(128)` (BF16->FP32 TensorCore MMA
    on CUDA matching vLLM `indexer_kv_dtype="bf16"`, with deterministic smallest-index
    tie-breaking on equal scores via FlashInfer `TopKTieBreak.SMALL` or bit-packed
    `int64` ranking keys; controlled by `ART_QWEN4_QSA_INDEXER_DETERMINISTIC_TIEBREAK=1`).
  - Causal top-`token_budget // compress_ratio` (`512`) complete blocks (`2048` tokens)
    + incomplete tail (`0..3` tokens) packed contiguously at `[0 : n_valid]` followed
    by `-1` padding -> `[B, S, 2051]` `int32` indices.

Also precomputes exact packed-document / prefix-tree / CP routing tables for BOTH:
  - QSA 4-token compression blocks & incomplete tails, and
  - PLE layer-1 token ancestors (`t-1`, `t-2` for n-gram hashing; `t-3`, `t-6`, `t-9`
    for dilated causal conv1d) so packed batches & branching prefix trees have zero
    cross-document leakage.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import importlib
import math
import os
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import Tensor, nn

from art.megatron.prefix_tree import parse_prefix_tree
from art.megatron.qwen4.hc import Qwen4RMSNorm

if TYPE_CHECKING:
    from art.megatron.context_parallel.types import ArtContextParallelState

_TRITON_AVAILABLE = False
triton: Any = None
tl: Any = None
try:
    triton = importlib.import_module("triton")
    tl = importlib.import_module("triton.language")
    _TRITON_AVAILABLE = True
except Exception:
    triton = None
    tl = None

_FLASHINFER_TOPK: Any = None
_FLASHINFER_TIE_BREAK_SMALL: Any = None
try:
    _fi_topk_mod = importlib.import_module("flashinfer.topk")
    _fi_top_k_fn = getattr(_fi_topk_mod, "top_k", None)
    _fi_tie_break = getattr(_fi_topk_mod, "TopKTieBreak", None)
    if (
        callable(_fi_top_k_fn)
        and _fi_tie_break is not None
        and hasattr(_fi_tie_break, "SMALL")
    ):
        _FLASHINFER_TOPK = _fi_top_k_fn
        _FLASHINFER_TIE_BREAK_SMALL = _fi_tie_break.SMALL
except Exception:
    _FLASHINFER_TOPK = None
    _FLASHINFER_TIE_BREAK_SMALL = None

_NEG_INF_KEY = -(1 << 63)


def _env_flag_enabled(name: str, *, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


def qsa_indexer_deterministic_tiebreak_enabled() -> bool:
    return _env_flag_enabled(
        "ART_QWEN4_QSA_INDEXER_DETERMINISTIC_TIEBREAK", default=True
    )


if _TRITON_AVAILABLE and triton is not None and tl is not None:
    _tl: Any = tl

    @triton.jit
    def _qsa_index_scores_kernel(
        q_ptr,
        k_ptr,
        q_ids_ptr,
        k_ids_ptr,
        out_ptr,
        q_len,
        k_len,
        sq_t,
        sq_h,
        sq_d,
        sk_t,
        sk_d,
        so_t,
        so_k,
        scale,
        COMPRESS_RATIO: _tl.constexpr,
        HEADS: _tl.constexpr,
        HEAD_DIM: _tl.constexpr,
        BLOCK_Q: _tl.constexpr,
        BLOCK_K: _tl.constexpr,
        EXPLICIT_IDS: _tl.constexpr,
        RANKING_KEYS: _tl.constexpr,
    ):
        pid_q = tl.program_id(0)
        pid_k = tl.program_id(1)
        q_off = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
        k_off = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        qh_off = pid_q * (BLOCK_Q * HEADS) + tl.arange(0, BLOCK_Q * HEADS)
        d_off = tl.arange(0, HEAD_DIM)

        q_tok = qh_off // HEADS
        q_hd = qh_off % HEADS
        q = tl.load(
            q_ptr
            + q_tok[:, None] * sq_t
            + q_hd[:, None] * sq_h
            + d_off[None, :] * sq_d,
            mask=q_tok[:, None] < q_len,
            other=0.0,
        )
        k = tl.load(
            k_ptr + k_off[None, :] * sk_t + d_off[:, None] * sk_d,
            mask=k_off[None, :] < k_len,
            other=0.0,
        )
        dots = tl.dot(q, k, out_dtype=tl.float32).reshape((BLOCK_Q, HEADS, BLOCK_K))
        scores = tl.sum(tl.maximum(dots, 0.0), axis=1) * scale

        valid = (q_off[:, None] < q_len) & (k_off[None, :] < k_len)
        if EXPLICIT_IDS:
            q_pos = tl.load(q_ids_ptr + q_off, mask=q_off < q_len, other=-1)
            k_pos = tl.load(k_ids_ptr + k_off, mask=k_off < k_len, other=0x7FFF_FFFF)
            valid &= k_pos[None, :] <= q_pos[:, None]
        else:
            q_pos = tl.load(q_ids_ptr + q_off, mask=q_off < q_len, other=-1)
            k_pos = k_off * COMPRESS_RATIO + (COMPRESS_RATIO - 1)
            valid &= k_pos[None, :] <= q_pos[:, None]

        out_ptrs = out_ptr + q_off[:, None] * so_t + k_off[None, :] * so_k
        out_mask = (q_off[:, None] < q_len) & (k_off[None, :] < k_len)
        scores = tl.where(valid, scores, float("-inf"))
        if RANKING_KEYS:
            canon = tl.where(scores == 0.0, 0.0, scores)
            bits = canon.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFF_FFFF
            ordered = tl.where(
                (bits >> 31) != 0,
                (~bits) & 0xFFFF_FFFF,
                bits ^ 0x8000_0000,
            )
            primary = ordered - 0x8000_0000
            # Candidate columns are strictly ordered by logical block position, so
            # smallest column index equals smallest logical block index.
            keys = (primary << 32) | (0xFFFF_FFFF - k_off[None, :].to(tl.int64))
            keys = tl.where(valid, keys, -0x8000_0000_0000_0000)
            tl.store(out_ptrs, keys, mask=out_mask)
        else:
            tl.store(out_ptrs, scores, mask=out_mask)


def _deterministic_topk_from_scores(scores: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """Select top-`k` per row breaking exact score ties by smallest column index.

    Returns `(valid_mask, top_indices)` with shapes `[..., k]`.
    """
    valid = scores != float("-inf")
    canon = torch.where(scores == 0.0, torch.zeros_like(scores), scores)
    bits = canon.to(torch.float32).view(torch.int32).to(torch.int64) & 0xFFFF_FFFF
    ordered = torch.where(
        (bits >> 31) != 0,
        (~bits) & 0xFFFF_FFFF,
        bits ^ 0x8000_0000,
    )
    primary = ordered - 0x8000_0000
    col_ids = torch.arange(scores.shape[-1], device=scores.device, dtype=torch.int64)
    keys = (primary << 32) | (0xFFFF_FFFF - col_ids)
    keys = torch.where(valid, keys, torch.full_like(keys, _NEG_INF_KEY))
    top_keys, top_idx = torch.topk(keys, k, dim=-1)
    top_valid = top_keys != _NEG_INF_KEY
    return top_valid, top_idx


def _can_use_triton_bf16_scores(q_3d: Tensor, k_2d: Tensor) -> bool:
    if not _TRITON_AVAILABLE or not q_3d.is_cuda or not k_2d.is_cuda:
        return False
    if q_3d.dtype is not torch.bfloat16 or k_2d.dtype is not torch.bfloat16:
        return False
    heads = int(q_3d.shape[1])
    head_dim = int(q_3d.shape[2])
    if heads <= 0 or head_dim < 16 or (head_dim & (head_dim - 1)) != 0:
        return False
    # `BLOCK_Q * HEADS` must be >= 16 and power of 2 for `tl.dot` MMA.
    return (heads & (heads - 1)) == 0 and heads <= 64


def _triton_bf16_score_and_topk(
    q_3d: Tensor,
    k_2d: Tensor,
    *,
    q_end_ids: Tensor,
    k_end_ids: Tensor | None,
    k_budget: int,
    scale: float,
    compress_ratio: int,
) -> tuple[Tensor, Tensor]:
    """Compute BF16->FP32 QSA indexer scores and deterministic smallest-index top-k."""
    q_len, heads, head_dim = int(q_3d.shape[0]), int(q_3d.shape[1]), int(q_3d.shape[2])
    k_len = int(k_2d.shape[0])
    block_q = max(1, 64 // heads)
    block_k = 64
    use_flashinfer = (
        _FLASHINFER_TOPK is not None
        and _FLASHINFER_TIE_BREAK_SMALL is not None
        and k_budget < k_len
    )

    out = torch.empty(
        (q_len, k_len),
        device=q_3d.device,
        dtype=torch.float32 if use_flashinfer else torch.int64,
    )
    grid = (triton.cdiv(q_len, block_q), triton.cdiv(k_len, block_k))
    q_ids_i32 = q_end_ids.to(dtype=torch.int32).contiguous()
    k_ids_i32 = (
        k_end_ids.to(dtype=torch.int32).contiguous()
        if k_end_ids is not None
        else q_ids_i32
    )
    with torch.cuda.device(q_3d.device):
        _qsa_index_scores_kernel[grid](
            q_3d,
            k_2d,
            q_ids_i32,
            k_ids_i32,
            out,
            q_len,
            k_len,
            *q_3d.stride(),
            *k_2d.stride(),
            *out.stride(),
            float(scale),
            COMPRESS_RATIO=compress_ratio,  # ty: ignore[invalid-argument-type]
            HEADS=heads,  # ty: ignore[invalid-argument-type]
            HEAD_DIM=head_dim,  # ty: ignore[invalid-argument-type]
            BLOCK_Q=block_q,  # ty: ignore[invalid-argument-type]
            BLOCK_K=block_k,  # ty: ignore[invalid-argument-type]
            EXPLICIT_IDS=(k_end_ids is not None),  # ty: ignore[invalid-argument-type]
            RANKING_KEYS=(not use_flashinfer),  # ty: ignore[invalid-argument-type]
            num_warps=4,  # ty: ignore[unknown-argument]
            num_stages=3,  # ty: ignore[unknown-argument]
        )
    if use_flashinfer:
        top_scores, top_pos = _FLASHINFER_TOPK(
            out,
            k_budget,
            sorted=False,
            deterministic=True,
            tie_break=_FLASHINFER_TIE_BREAK_SMALL,
        )
        return top_scores != float("-inf"), top_pos.to(torch.int64)
    top_keys, top_pos = torch.topk(out, k_budget, dim=-1)
    return top_keys != _NEG_INF_KEY, top_pos


def rotate_half(x: Tensor) -> Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_qwen4_rope(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
) -> Tensor:
    """Apply partial rotary embedding to the first `rotary_dim` channels of `x`.

    `cos` and `sin` must broadcast against `x[..., :rotary_dim]` (e.g.
    `x: [B, S, H, D]`, `cos/sin: [B, S, 1, rotary_dim]`, or
    `x: [B, G, D]`, `cos/sin: [B, G, rotary_dim]`).
    """
    rotary_dim = int(cos.shape[-1])
    x_rope = x[..., :rotary_dim]
    x_nope = x[..., rotary_dim:]
    cos_t = cos.to(dtype=x.dtype)
    sin_t = sin.to(dtype=x.dtype)
    rotated = (x_rope * cos_t) + (rotate_half(x_rope) * sin_t)
    if x_nope.shape[-1] == 0:
        return rotated
    return torch.cat((rotated, x_nope), dim=-1)


@dataclass(frozen=True)
class Qwen4QsaQueryGroup:
    """One prefix-tree segment's query rows and eligible compressed K blocks."""

    owner_q_rows: Tensor  # [M] int64 local query row indices
    q_end_ids: Tensor  # [M] int32 logical position of each query
    pool_indices: Tensor  # [P] int64 candidate block indices in this row's pool table
    pool_end_ids: Tensor  # [P] int32 logical end position of each block (4*g + 3)
    min_q_end: int = -1
    max_q_end: int = -1


@dataclass(frozen=True)
class Qwen4QsaRowPlan:
    """Exact QSA block + tail + PLE ancestor plan for one packed batch row."""

    row_index: int
    valid_tokens: int
    pool_token_routes: Tensor  # [num_pools, 4] int64 indices into combined KV rows
    tail_token_routes: (
        Tensor  # [S_local, 3] int32 indices into combined KV rows (-1 masked)
    )
    query_groups: tuple[Qwen4QsaQueryGroup, ...]
    # PLE exact ancestor indices into the GLOBAL (unsharded) token sequence (-1 = doc start)
    ple_ngram_ancestors: Tensor | None = (
        None  # [S_local, ngram_size] int64 (lags 0, 1, 2)
    )
    ple_conv_ancestors: Tensor | None = None  # [S_local, 4] int64 (lags 9, 6, 3, 0)
    ple_local_to_global: Tensor | None = (
        None  # [S_local] int64 global index per local token
    )
    ple_global_seq_len: int = 0
    # Dense shortcut metadata (computed once during prefix-tree state build)
    max_logical_pos: int = -1
    is_flat_varlen: bool = False
    cu_seqlens: Tensor | None = None
    max_seqlen: int = 0


@dataclass(frozen=True)
class Qwen4PrefixTreeState:
    """Precomputed QSA + PLE prefix-tree / CP routing state stored in `attention_bias.model_state["qwen4"]`."""

    compress_ratio: int
    rows: tuple[Qwen4QsaRowPlan, ...]
    combined_k_rows: int
    context_parallel_state: ArtContextParallelState | None = None
    max_logical_pos: int = -1
    # Per-microbatch AC recompute cache for frozen indexer `topk_indices`, keyed by `layer_number`.
    _topk_cache: dict[int, tuple[tuple[int, ...], torch.device, Tensor] | None] = field(
        default_factory=dict, compare=False, repr=False
    )


def checkpointed_topk_indices(
    state: Qwen4PrefixTreeState | None,
    *,
    phase: str,
    layer_number: int,
    shape: tuple[int, ...],
    device: torch.device,
    compute: Callable[[], Tensor],
) -> Tensor:
    # Only the prefix-tree state identifies a microbatch. Two outstanding
    # standalone forwards can have identical shapes and different routes.
    if state is None:
        return compute()
    cache = state._topk_cache
    if phase == "recompute":
        entry = cache.get(layer_number)
        if entry is not None:
            del cache[layer_number]
            if entry[:2] == (shape, device):
                return entry[2]
    indices = compute()
    if phase == "save":
        # Overlapping forwards can replay in any order. Drop the tensor and
        # keep this layer uncached for the lifetime of the ambiguous state.
        cache[layer_number] = (
            None if layer_number in cache else (shape, device, indices)
        )
    return indices


def _extract_ancestor_boundary(anc_segments: list[Any], max_needed: int) -> np.ndarray:
    """Return up to `max_needed` trailing physical token indices across `anc_segments`."""
    if max_needed <= 0 or not anc_segments:
        return np.empty(0, dtype=np.int64)
    chunks: list[np.ndarray] = []
    rem = max_needed
    for aseg in reversed(anc_segments):
        if rem <= 0:
            break
        alen = int(aseg.end) - int(aseg.start)
        if alen <= 0:
            continue
        take = min(rem, alen)
        chunks.append(np.arange(int(aseg.end) - take, int(aseg.end), dtype=np.int64))
        rem -= take
    if not chunks:
        return np.empty(0, dtype=np.int64)
    chunks.reverse()
    return chunks[0] if len(chunks) == 1 else np.concatenate(chunks)


def _build_logical_pools_and_ancestors_for_row(
    group_ids_row: Tensor,
    parent_ids_row: Tensor,
    *,
    compress_ratio: int = 4,
    ngram_size: int = 3,
    conv_kernel_size: int = 4,
    conv_dilation: int = 3,
) -> tuple[
    np.ndarray,
    np.ndarray,
    dict[int, tuple[int, int]],
    list[tuple[int, int, int, tuple[int, ...]]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
    bool,
    np.ndarray | None,
    int,
]:
    """Vectorized NumPy enumeration of QSA 4-token blocks, tails, and PLE ancestors."""
    seq_len = int(group_ids_row.shape[0])
    kp = int(compress_ratio)
    ng = int(ngram_size)
    ck = int(conv_kernel_size)
    cd = int(conv_dilation)
    tail_slots = max(0, kp - 1)
    spec = parse_prefix_tree(
        group_ids=group_ids_row.unsqueeze(0),
        parent_ids=parent_ids_row.unsqueeze(0),
    )[0]
    by_gid = {seg.group_id: seg for seg in spec.segments}
    ordered = sorted(spec.segments, key=lambda s: s.start)

    chain_by_gid: dict[int, tuple[int, ...]] = {}
    anc_len_by_gid: dict[int, int] = {}
    for seg in ordered:
        chain: list[int] = []
        cur = seg.group_id
        seen: set[int] = set()
        while cur >= 0 and cur in by_gid and cur not in seen:
            seen.add(cur)
            chain.append(cur)
            cur = by_gid[cur].parent_id
        chain.reverse()
        chain_by_gid[seg.group_id] = tuple(chain)
        anc_len_by_gid[seg.group_id] = sum(
            by_gid[g].end - by_gid[g].start for g in chain[:-1]
        )

    max_lag = max(
        0,
        ng - 1,
        (ck - 1) * cd if ck > 0 else 0,
        kp - 1,
    )
    pool_chunks: list[np.ndarray] = []
    pool_end_chunks: list[np.ndarray] = []
    pool_ranges_by_seg: dict[int, tuple[int, int]] = {}
    segment_info: list[tuple[int, int, int, tuple[int, ...]]] = []
    tails_np = np.full((seq_len, tail_slots), -1, dtype=np.int32)
    ngram_np = np.full((seq_len, ng), -1, dtype=np.int64)
    conv_np = np.full((seq_len, ck), -1, dtype=np.int64)
    logical_pos_np = np.full(seq_len, -1, dtype=np.int32)

    pool_cursor = 0
    max_logical_pos = -1
    is_flat_varlen = True
    expected_start = 0
    cu_seqlens_list: list[int] = [0]
    max_seqlen = 0
    kp_rev = np.arange(kp - 1, -1, -1, dtype=np.int64)

    for seg in ordered:
        start = int(seg.start)
        end = int(seg.end)
        seg_len = end - start
        chain_tuple = chain_by_gid[seg.group_id]
        anc_len = anc_len_by_gid[seg.group_id]
        segment_info.append((start, end, anc_len, chain_tuple))

        if anc_len != 0 or start != expected_start:
            is_flat_varlen = False
        if seg_len > 0:
            expected_start = end
            cu_seqlens_list.append(end)
            if seg_len > max_seqlen:
                max_seqlen = seg_len
            seg_max_pos = anc_len + seg_len - 1
            if seg_max_pos > max_logical_pos:
                max_logical_pos = seg_max_pos

        if seg_len <= 0:
            pool_ranges_by_seg[seg.group_id] = (pool_cursor, pool_cursor)
            continue

        local_idx = np.arange(seg_len, dtype=np.int64)
        phys_toks = np.arange(start, end, dtype=np.int64)
        logical_pos_np[start:end] = (anc_len + local_idx).astype(np.int32)

        anc_segments = [by_gid[g] for g in chain_tuple[:-1]]
        boundary = _extract_ancestor_boundary(anc_segments, max_lag)
        b_len = int(boundary.shape[0])

        # 1. Complete `kp`-token QSA compression blocks ending in this segment.
        first_end = (kp - 1 - (anc_len % kp)) % kp
        if first_end < seg_len:
            ends = np.arange(first_end, seg_len, kp, dtype=np.int64)
            n_pools = int(ends.shape[0])
            seg_pool_toks = np.empty((n_pools, kp), dtype=np.int64)
            split_at = 0
            if first_end < kp - 1:
                need = kp - (first_end + 1)
                if b_len >= need:
                    seg_pool_toks[0, :need] = boundary[b_len - need :]
                    seg_pool_toks[0, need:] = np.arange(
                        start, start + first_end + 1, dtype=np.int64
                    )
                    split_at = 1
                else:
                    # Insufficient ancestor tokens (matches original `if len(toks) == kp`).
                    ends = ends[1:]
                    n_pools -= 1
                    seg_pool_toks = seg_pool_toks[1:]
            if n_pools > split_at:
                seg_pool_toks[split_at:] = (start + ends[split_at:, None]) - kp_rev[
                    None, :
                ]
            if n_pools > 0:
                pool_chunks.append(seg_pool_toks)
                pool_end_chunks.append((anc_len + ends).astype(np.int32))
                pool_ranges_by_seg[seg.group_id] = (pool_cursor, pool_cursor + n_pools)
                pool_cursor += n_pools
            else:
                pool_ranges_by_seg[seg.group_id] = (pool_cursor, pool_cursor)
        else:
            pool_ranges_by_seg[seg.group_id] = (pool_cursor, pool_cursor)

        # 2. Incomplete tail (`0..kp-1` tokens) per token.
        if tail_slots > 0:
            rem = (anc_len + local_idx + 1) % kp
            for slot_i in range(tail_slots):
                mask = rem > slot_i
                if not np.any(mask):
                    continue
                li = local_idx[mask]
                lag = rem[mask] - 1 - slot_i
                out_col = np.empty_like(li)
                in_seg = li >= lag
                out_col[in_seg] = start + li[in_seg] - lag[in_seg]
                if not np.all(in_seg):
                    out_mask = ~in_seg
                    need_b = lag[out_mask] - li[out_mask]
                    valid_b = need_b <= b_len
                    b_vals = np.full(need_b.shape, -1, dtype=np.int64)
                    if np.any(valid_b):
                        b_vals[valid_b] = boundary[b_len - need_b[valid_b]]
                    out_col[out_mask] = b_vals
                tails_np[start + li, slot_i] = out_col.astype(np.int32)

        # 3. PLE n-gram ancestors (lags 0..ng-1).
        for lag in range(ng):
            if lag == 0:
                ngram_np[start:end, 0] = phys_toks
            else:
                if seg_len > lag:
                    ngram_np[start + lag : end, lag] = phys_toks[:-lag]
                b_cnt = min(lag, seg_len)
                for li_b in range(b_cnt):
                    back = lag - li_b
                    if back <= b_len:
                        ngram_np[start + li_b, lag] = boundary[b_len - back]

        # 4. PLE dilated conv1d taps: kernel idx 0..ck-1 -> lags (ck-1-k)*cd.
        for k_idx in range(ck):
            lag = (ck - 1 - k_idx) * cd
            if lag == 0:
                conv_np[start:end, k_idx] = phys_toks
            else:
                if seg_len > lag:
                    conv_np[start + lag : end, k_idx] = phys_toks[:-lag]
                b_cnt = min(lag, seg_len)
                for li_b in range(b_cnt):
                    back = lag - li_b
                    if back <= b_len:
                        conv_np[start + li_b, k_idx] = boundary[b_len - back]

    pool_tokens_np = (
        np.concatenate(pool_chunks, axis=0)
        if pool_chunks
        else np.empty((0, kp), dtype=np.int64)
    )
    pool_end_pos_np = (
        np.concatenate(pool_end_chunks, axis=0)
        if pool_end_chunks
        else np.empty(0, dtype=np.int32)
    )
    cu_seqlens_np = (
        np.asarray(cu_seqlens_list, dtype=np.int32)
        if is_flat_varlen and len(cu_seqlens_list) > 1
        else None
    )

    return (
        pool_tokens_np,
        pool_end_pos_np,
        pool_ranges_by_seg,
        segment_info,
        tails_np,
        ngram_np,
        conv_np,
        logical_pos_np,
        max_logical_pos,
        is_flat_varlen and cu_seqlens_np is not None,
        cu_seqlens_np,
        max_seqlen,
    )


def _batched_query_groups_to_device(
    q_rows_list: list[np.ndarray],
    q_ends_list: list[np.ndarray],
    p_idx_list: list[np.ndarray],
    p_ends_list: list[np.ndarray],
    *,
    device: torch.device,
) -> tuple[Qwen4QsaQueryGroup, ...]:
    """Transfer all query groups for a row in 4 single contiguous H2D transfers."""
    if not q_rows_list:
        return ()
    q_sizes = [int(a.shape[0]) for a in q_rows_list]
    p_sizes = [int(a.shape[0]) for a in p_idx_list]
    q_rows_all = torch.from_numpy(np.concatenate(q_rows_list)).to(
        device=device, dtype=torch.int64
    )
    q_ends_all = torch.from_numpy(np.concatenate(q_ends_list)).to(
        device=device, dtype=torch.int32
    )
    p_idx_all = torch.from_numpy(np.concatenate(p_idx_list)).to(
        device=device, dtype=torch.int64
    )
    p_ends_all = torch.from_numpy(np.concatenate(p_ends_list)).to(
        device=device, dtype=torch.int32
    )
    q_rows_splits = q_rows_all.split(q_sizes)
    q_ends_splits = q_ends_all.split(q_sizes)
    p_idx_splits = p_idx_all.split(p_sizes)
    p_ends_splits = p_ends_all.split(p_sizes)
    return tuple(
        Qwen4QsaQueryGroup(
            owner_q_rows=qr,
            q_end_ids=qe,
            pool_indices=pi,
            pool_end_ids=pe,
            min_q_end=int(qe_np.min()),
            max_q_end=int(qe_np.max()),
        )
        for qr, qe, pi, pe, qe_np in zip(
            q_rows_splits,
            q_ends_splits,
            p_idx_splits,
            p_ends_splits,
            q_ends_list,
            strict=True,
        )
    )


def build_qwen4_prefix_tree_state(
    *,
    group_ids: Tensor,
    parent_ids: Tensor,
    device: torch.device,
    compress_ratio: int = 4,
    ngram_size: int = 3,
    conv_kernel_size: int = 4,
    conv_dilation: int | None = None,
) -> Qwen4PrefixTreeState:
    """Precompute exact QSA block/tail and PLE ancestor tables for CP=1 packed batches."""
    if group_ids.ndim != 2 or parent_ids.shape != group_ids.shape:
        raise ValueError(
            f"Qwen4 prefix-tree expects matching 2D group_ids/parent_ids, got {tuple(group_ids.shape)}."
        )
    kp = int(compress_ratio)
    ng = int(ngram_size)
    ck = int(conv_kernel_size)
    cd = ng if conv_dilation is None else int(conv_dilation)
    group_ids_cpu = group_ids.detach().to(device="cpu", dtype=torch.int64)
    parent_ids_cpu = parent_ids.detach().to(device="cpu", dtype=torch.int64)
    rows: list[Qwen4QsaRowPlan] = []
    global_max_pos = -1

    for row_idx in range(int(group_ids_cpu.shape[0])):
        g_row = group_ids_cpu[row_idx]
        p_row = parent_ids_cpu[row_idx]
        seq_len = int(g_row.shape[0])
        (
            pool_tokens_np,
            pool_end_pos_np,
            pool_ranges_by_seg,
            segment_info,
            tails_np,
            ngram_np,
            conv_np,
            logical_pos_np,
            row_max_pos,
            is_flat_varlen,
            cu_seqlens_np,
            max_seqlen,
        ) = _build_logical_pools_and_ancestors_for_row(
            g_row,
            p_row,
            compress_ratio=kp,
            ngram_size=ng,
            conv_kernel_size=ck,
            conv_dilation=cd,
        )
        if row_max_pos > global_max_pos:
            global_max_pos = row_max_pos

        pool_routes = torch.from_numpy(pool_tokens_np).to(
            device=device, dtype=torch.int64
        )
        tail_routes = torch.from_numpy(tails_np).to(device=device, dtype=torch.int32)

        q_rows_list: list[np.ndarray] = []
        q_ends_list: list[np.ndarray] = []
        p_idx_list: list[np.ndarray] = []
        p_ends_list: list[np.ndarray] = []

        for start, end, _anc_len, chain_gids in segment_info:
            seg_len = end - start
            if seg_len <= 0:
                continue
            cand_ranges = [
                pool_ranges_by_seg[gid]
                for gid in chain_gids
                if gid in pool_ranges_by_seg
                and pool_ranges_by_seg[gid][1] > pool_ranges_by_seg[gid][0]
            ]
            if not cand_ranges:
                continue
            if len(cand_ranges) == 1:
                lo, hi = cand_ranges[0]
                cand_pools = np.arange(lo, hi, dtype=np.int64)
            else:
                cand_pools = np.concatenate(
                    [np.arange(lo, hi, dtype=np.int64) for lo, hi in cand_ranges]
                )
            q_rows_list.append(np.arange(start, end, dtype=np.int64))
            q_ends_list.append(logical_pos_np[start:end])
            p_idx_list.append(cand_pools)
            p_ends_list.append(pool_end_pos_np[cand_pools])

        groups = _batched_query_groups_to_device(
            q_rows_list, q_ends_list, p_idx_list, p_ends_list, device=device
        )
        # Terminal padding can repeat the root group, so count tokens from
        # the parsed segments used to build cu_seqlens.
        valid_tokens = segment_info[-1][1] if segment_info else 0
        cu_seqlens_t = (
            torch.from_numpy(cu_seqlens_np).to(device=device, dtype=torch.int32)
            if cu_seqlens_np is not None
            else None
        )
        rows.append(
            Qwen4QsaRowPlan(
                row_index=row_idx,
                valid_tokens=valid_tokens,
                pool_token_routes=pool_routes,
                tail_token_routes=tail_routes,
                query_groups=groups,
                ple_ngram_ancestors=torch.from_numpy(ngram_np),
                ple_conv_ancestors=torch.from_numpy(conv_np).to(
                    device=device, dtype=torch.int64
                ),
                ple_local_to_global=torch.arange(
                    seq_len, dtype=torch.int64, device=device
                ),
                ple_global_seq_len=seq_len,
                max_logical_pos=row_max_pos,
                is_flat_varlen=is_flat_varlen,
                cu_seqlens=cu_seqlens_t,
                max_seqlen=max_seqlen,
            )
        )

    return Qwen4PrefixTreeState(
        compress_ratio=kp,
        rows=tuple(rows),
        combined_k_rows=int(group_ids_cpu.shape[1]),
        context_parallel_state=None,
        max_logical_pos=global_max_pos,
    )


def build_qwen4_context_parallel_state(
    *,
    group_ids: Tensor,
    parent_ids: Tensor,
    context_parallel_state: ArtContextParallelState,
    device: torch.device,
    compress_ratio: int = 4,
    ngram_size: int = 3,
    conv_kernel_size: int = 4,
    conv_dilation: int | None = None,
) -> Qwen4PrefixTreeState:
    """Precompute CP-exact QSA block/tail and PLE ancestor tables for ART CP KV stages."""
    kp = int(compress_ratio)
    ng = int(ngram_size)
    ck = int(conv_kernel_size)
    cd = ng if conv_dilation is None else int(conv_dilation)
    rank_plan = context_parallel_state.rank_plan
    orig_seq_len = int(rank_plan.original_seq_len)
    route_np = np.full(orig_seq_len, -1, dtype=np.int32)
    owner_q_np = np.full(orig_seq_len, -1, dtype=np.int64)
    combined_k_start = 0

    for stage in rank_plan.stage_plans:
        q_len = sum(r.size() for r in stage.owner_local_q_ranges)
        k_len = sum(r.size() for r in stage.owner_local_k_ranges)
        metadata = stage.mask_metadata
        if metadata is None and (q_len or k_len):
            raise RuntimeError(
                f"Qwen4 CP stage {stage.stage_index} is missing exact token ids."
            )
        if metadata is not None:
            if k_len > 0:
                k_ids_np = (
                    metadata.k_token_indices[:k_len]
                    .detach()
                    .to(device="cpu", dtype=torch.int64)
                    .numpy()
                )
                route_np[k_ids_np] = np.arange(
                    combined_k_start, combined_k_start + k_len, dtype=np.int32
                )
            if q_len > 0:
                q_ids_np = (
                    metadata.q_token_indices[:q_len]
                    .detach()
                    .to(device="cpu", dtype=torch.int64)
                    .numpy()
                )
                if len(stage.owner_local_q_ranges) == 1:
                    r0 = stage.owner_local_q_ranges[0]
                    local_q_np = np.arange(int(r0.start), int(r0.end), dtype=np.int64)
                else:
                    local_q_np = np.concatenate(
                        [
                            np.arange(int(r.start), int(r.end), dtype=np.int64)
                            for r in stage.owner_local_q_ranges
                            if int(r.end) > int(r.start)
                        ]
                    )
                if local_q_np.shape[0] != q_ids_np.shape[0]:
                    raise ValueError(
                        f"CP stage {stage.stage_index} q range count mismatch: "
                        f"{local_q_np.shape[0]} vs {q_ids_np.shape[0]}"
                    )
                owner_q_np[q_ids_np] = local_q_np
        combined_k_start += k_len

    group_ids_cpu = group_ids.detach().to(device="cpu", dtype=torch.int64)
    parent_ids_cpu = parent_ids.detach().to(device="cpu", dtype=torch.int64)
    if int(group_ids_cpu.shape[0]) != 1:
        raise ValueError("Qwen4 context parallel supports one packed row (B=1).")

    (
        pool_tokens_np,
        pool_end_pos_np,
        pool_ranges_by_seg,
        segment_info,
        tails_global_np,
        ngram_anc_global_np,
        conv_anc_global_np,
        logical_pos_np,
        global_max_pos,
        _is_flat_varlen,
        _cu_seqlens_np,
        _max_seqlen,
    ) = _build_logical_pools_and_ancestors_for_row(
        group_ids_cpu[0],
        parent_ids_cpu[0],
        compress_ratio=kp,
        ngram_size=ng,
        conv_kernel_size=ck,
        conv_dilation=cd,
    )

    num_global_pools = int(pool_tokens_np.shape[0])
    if num_global_pools > 0:
        mapped_pools = route_np[pool_tokens_np]  # [P, kp] int32
        valid_pool_mask = (mapped_pools >= 0).all(axis=1)
        local_pool_routes_np = mapped_pools[valid_pool_mask].astype(np.int64)
        global_to_local_np = np.full(num_global_pools, -1, dtype=np.int64)
        global_to_local_np[valid_pool_mask] = np.arange(
            local_pool_routes_np.shape[0], dtype=np.int64
        )
    else:
        local_pool_routes_np = np.empty((0, kp), dtype=np.int64)
        global_to_local_np = np.empty(0, dtype=np.int64)

    local_q_total = int(sum(rank_plan.local_valid_lengths))
    tail_slots = max(0, kp - 1)
    local_tails_np = np.full((local_q_total, tail_slots), -1, dtype=np.int32)
    local_ngram_anc_np = np.full((local_q_total, ng), -1, dtype=np.int64)
    local_conv_anc_np = np.full((local_q_total, ck), -1, dtype=np.int64)
    local_to_global_np = np.full(local_q_total, -1, dtype=np.int64)

    valid_g = np.nonzero((owner_q_np >= 0) & (owner_q_np < local_q_total))[0]
    if valid_g.size > 0:
        valid_l = owner_q_np[valid_g]
        local_to_global_np[valid_l] = valid_g
        local_ngram_anc_np[valid_l] = ngram_anc_global_np[valid_g]
        local_conv_anc_np[valid_l] = conv_anc_global_np[valid_g]
        if tail_slots > 0:
            raw_t = tails_global_np[valid_g]  # [N, tail_slots]
            mapped_t = np.where(raw_t >= 0, route_np[np.maximum(raw_t, 0)], -1)
            local_tails_np[valid_l] = mapped_t.astype(np.int32)

    q_rows_list: list[np.ndarray] = []
    q_ends_list: list[np.ndarray] = []
    p_idx_list: list[np.ndarray] = []
    p_ends_list: list[np.ndarray] = []

    for start, end, _anc_len, chain_gids in segment_info:
        if end <= start:
            continue
        seg_owner = owner_q_np[start:end]
        owned_mask = (seg_owner >= 0) & (seg_owner < local_q_total)
        if not np.any(owned_mask):
            continue
        owned_rows = seg_owner[owned_mask]
        owned_ends = logical_pos_np[start:end][owned_mask]

        cand_l_chunks: list[np.ndarray] = []
        cand_e_chunks: list[np.ndarray] = []
        for gid in chain_gids:
            rng = pool_ranges_by_seg.get(gid)
            if rng is None or rng[1] <= rng[0]:
                continue
            lo, hi = rng
            l_pids = global_to_local_np[lo:hi]
            present = l_pids >= 0
            if np.any(present):
                cand_l_chunks.append(l_pids[present])
                cand_e_chunks.append(pool_end_pos_np[lo:hi][present])
        if not cand_l_chunks:
            continue
        q_rows_list.append(owned_rows)
        q_ends_list.append(owned_ends)
        p_idx_list.append(
            cand_l_chunks[0]
            if len(cand_l_chunks) == 1
            else np.concatenate(cand_l_chunks)
        )
        p_ends_list.append(
            cand_e_chunks[0]
            if len(cand_e_chunks) == 1
            else np.concatenate(cand_e_chunks)
        )

    groups = _batched_query_groups_to_device(
        q_rows_list, q_ends_list, p_idx_list, p_ends_list, device=device
    )

    pool_routes_t = torch.from_numpy(local_pool_routes_np).to(
        device=device, dtype=torch.int64
    )
    tail_routes_t = torch.from_numpy(local_tails_np).to(
        device=device, dtype=torch.int32
    )
    ngram_anc_t = torch.from_numpy(local_ngram_anc_np)
    conv_anc_t = torch.from_numpy(local_conv_anc_np).to(
        device=device, dtype=torch.int64
    )
    row_plan = Qwen4QsaRowPlan(
        row_index=0,
        valid_tokens=local_q_total,
        pool_token_routes=pool_routes_t,
        tail_token_routes=tail_routes_t,
        query_groups=groups,
        ple_ngram_ancestors=ngram_anc_t,
        ple_conv_ancestors=conv_anc_t,
        ple_local_to_global=torch.from_numpy(local_to_global_np).to(
            device=device, dtype=torch.int64
        ),
        ple_global_seq_len=orig_seq_len,
        max_logical_pos=global_max_pos,
    )
    return Qwen4PrefixTreeState(
        compress_ratio=kp,
        rows=(row_plan,),
        combined_k_rows=combined_k_start,
        context_parallel_state=context_parallel_state,
        max_logical_pos=global_max_pos,
    )


class Qwen4QSAIndexer(nn.Module):
    """QSA 4-token compressed-block indexer matching HF `Qwen4MoeTextQSAIndexer` and vLLM."""

    _QUERY_TILE = 1024
    _TRITON_QUERY_TILE = 2048

    def __init__(
        self,
        *,
        hidden_size: int,
        index_n_heads: int = 4,
        index_kv_heads: int = 1,
        index_head_dim: int = 128,
        token_budget: int = 2048,
        compress_ratio: int = 4,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.index_n_heads = int(index_n_heads)
        self.index_kv_heads = int(index_kv_heads)
        self.index_head_dim = int(index_head_dim)
        self.token_budget = int(token_budget)
        self.compress_ratio = int(compress_ratio)
        if self.index_kv_heads != 1:
            raise ValueError(
                f"Qwen4QSAIndexer expects index_kv_heads=1, got {self.index_kv_heads}."
            )
        if self.token_budget % self.compress_ratio != 0:
            raise ValueError(
                f"token_budget ({self.token_budget}) must be divisible by "
                f"compress_ratio ({self.compress_ratio})."
            )
        self.group_budget = self.token_budget // self.compress_ratio
        self.scale = 1.0 / math.sqrt(float(self.index_head_dim))

        self.index_qk_proj = nn.Linear(
            self.hidden_size,
            (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
            bias=False,
        )
        self.q_layernorm = Qwen4RMSNorm(self.index_head_dim, eps=eps)
        self.k_layernorm = Qwen4RMSNorm(self.index_head_dim, eps=eps)

    @torch.no_grad()
    def project_qk(
        self,
        hidden_states: Tensor,
        cos: Tensor,
        sin: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Project `[B, S, H]` into RoPE-applied `q: [B, S, 4, 128]` and raw `k: [B, S, 128]`."""
        bsz, seq_len, _ = hidden_states.shape
        qk = self.index_qk_proj(hidden_states)
        q_dim = self.index_n_heads * self.index_head_dim
        q_raw, k_raw = torch.split(qk, [q_dim, self.index_head_dim], dim=-1)
        q = self.q_layernorm(
            q_raw.view(bsz, seq_len, self.index_n_heads, self.index_head_dim)
        )
        q = apply_qwen4_rope(q, cos.unsqueeze(2), sin.unsqueeze(2))
        return q, k_raw

    @torch.no_grad()
    def _compress_blocks(
        self,
        k_blocks: Tensor,  # [..., num_blocks, 4, 128]
        cos_start: Tensor,  # [..., num_blocks, rotary_dim]
        sin_start: Tensor,  # [..., num_blocks, rotary_dim]
    ) -> Tensor:
        k_mean = k_blocks.float().mean(dim=-2).to(dtype=k_blocks.dtype)
        k_normed = self.k_layernorm(k_mean)
        return apply_qwen4_rope(k_normed, cos_start, sin_start)

    @torch.no_grad()
    def _score_and_select_topk(
        self,
        q_tile: Tensor,  # [T, H, D]
        k_cand: Tensor,  # [C, D]
        *,
        q_end_ids: Tensor,  # [T] int32
        k_end_ids: Tensor | None,  # [C] int32 or None (contiguous 4*c + 3)
        k_budget: int,
        det_tiebreak: bool,
    ) -> tuple[Tensor, Tensor]:
        """Return `(valid_mask, top_pos)` of shape `[T, k_budget]`."""
        if det_tiebreak and _can_use_triton_bf16_scores(q_tile, k_cand):
            return _triton_bf16_score_and_topk(
                q_tile,
                k_cand,
                q_end_ids=q_end_ids,
                k_end_ids=k_end_ids,
                k_budget=k_budget,
                scale=self.scale,
                compress_ratio=self.compress_ratio,
            )

        q_f = q_tile.float()
        k_f = k_cand.float()
        scores = torch.einsum("thd,cd->thc", q_f, k_f)
        scores = scores.relu().sum(dim=-2) * self.scale
        if k_end_ids is not None:
            invalid = k_end_ids[None, :] > q_end_ids[:, None]
        else:
            kp = self.compress_ratio
            cand_ends = torch.arange(
                k_cand.shape[0], device=q_tile.device, dtype=torch.int32
            ) * kp + (kp - 1)
            invalid = cand_ends[None, :] > q_end_ids[:, None]
        scores = scores.masked_fill(invalid, float("-inf"))
        if det_tiebreak:
            return _deterministic_topk_from_scores(scores, k_budget)
        top_scores, top_pos = torch.topk(scores, k_budget, dim=-1)
        return top_scores != float("-inf"), top_pos

    @torch.compiler.disable
    @torch.no_grad()
    def forward_contiguous(
        self,
        hidden_states: Tensor,  # [B, S, H]
        cos: Tensor,  # [B, S, rotary_dim]
        sin: Tensor,  # [B, S, rotary_dim]
    ) -> Tensor:
        """Exact QSA selection for contiguous unpadded `[B, S, H]` sequences."""
        bsz, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        kp = self.compress_ratio
        tail_slots = kp - 1
        total_slots = self.token_budget + tail_slots
        det_tiebreak = qsa_indexer_deterministic_tiebreak_enabled()

        out = torch.full(
            (bsz, seq_len, total_slots), -1, dtype=torch.int32, device=device
        )
        if seq_len == 0:
            return out

        # Every position `p <= dense_limit` has `(p + 1) // kp <= group_budget`,
        # so ALL causal keys `[0..p]` fit contiguously at `[0..p]` with zero scoring!
        dense_limit = min(seq_len, self.token_budget + tail_slots)
        cols = torch.arange(total_slots, device=device, dtype=torch.int32)
        dense_pos = torch.arange(dense_limit, device=device, dtype=torch.int32)
        dense_idx = torch.where(
            cols[None, :] <= dense_pos[:, None],
            cols[None, :],
            torch.full((1, 1), -1, device=device, dtype=torch.int32),
        )
        out[:, :dense_limit, :] = dense_idx.unsqueeze(0).expand(bsz, -1, -1)
        if dense_limit == seq_len:
            return out

        # Sparse rows: `p >= token_budget + tail_slots` -> every row has `> group_budget`
        # complete causal blocks, so all `group_budget` top-k slots are valid and tail
        # tokens occupy `[token_budget : total_slots]`.
        q, k = self.project_qk(hidden_states, cos, sin)
        num_complete = seq_len // kp
        usable = num_complete * kp
        k_groups = k[:, :usable].view(bsz, num_complete, kp, self.index_head_dim)
        cos_start = cos[:, :usable:kp, :]
        sin_start = sin[:, :usable:kp, :]
        k_comp = self._compress_blocks(k_groups, cos_start, sin_start)  # [B, G, D]

        sparse_pos = torch.arange(
            dense_limit, seq_len, device=device, dtype=torch.int32
        )
        complete_sparse = (sparse_pos + 1) // kp
        if tail_slots > 0:
            tail_offsets = torch.arange(tail_slots, device=device, dtype=torch.int32)
            tail_idx = complete_sparse[:, None] * kp + tail_offsets[None, :]
            tail_idx = tail_idx.masked_fill(tail_idx > sparse_pos[:, None], -1)
            out[:, dense_limit:, self.token_budget :] = tail_idx.unsqueeze(0).expand(
                bsz, -1, -1
            )

        k_budget = min(self.group_budget, num_complete)
        block_offsets = torch.arange(kp, device=device, dtype=torch.int32)
        tile_sz = (
            self._TRITON_QUERY_TILE
            if (det_tiebreak and _can_use_triton_bf16_scores(q[0], k_comp[0]))
            else self._QUERY_TILE
        )

        for b in range(bsz):
            q_b = q[b]
            k_b = k_comp[b]
            for q_start in range(dense_limit, seq_len, tile_sz):
                q_end = min(q_start + tile_sz, seq_len)
                q_ids = sparse_pos[q_start - dense_limit : q_end - dense_limit]
                valid_mask, top_groups = self._score_and_select_topk(
                    q_b[q_start:q_end],
                    k_b,
                    q_end_ids=q_ids,
                    k_end_ids=None,
                    k_budget=k_budget,
                    det_tiebreak=det_tiebreak,
                )
                top_g_i32 = top_groups.to(torch.int32).masked_fill(~valid_mask, -1)
                expanded = (top_g_i32.unsqueeze(-1) * kp + block_offsets).flatten(-2)
                expanded = expanded.masked_fill(
                    ~valid_mask.repeat_interleave(kp, dim=-1), -1
                )
                out[b, q_start:q_end, : k_budget * kp] = expanded

        return out

    @torch.compiler.disable
    @torch.no_grad()
    def forward_with_state(
        self,
        *,
        q_local: Tensor,  # [B, S_q, 4, 128]
        k_combined: Tensor,  # [B, S_kv, 128]
        cos_combined: Tensor,  # [B, S_kv, rotary_dim]
        sin_combined: Tensor,  # [B, S_kv, rotary_dim]
        state: Qwen4PrefixTreeState,
    ) -> Tensor:
        """Exact QSA selection for packed prefix-tree or CP combined KV stages."""
        bsz, q_len, _, _ = q_local.shape
        device = q_local.device
        kp = self.compress_ratio
        tail_slots = kp - 1
        total_slots = self.token_budget + tail_slots
        det_tiebreak = qsa_indexer_deterministic_tiebreak_enabled()

        out = torch.full(
            (bsz, q_len, total_slots), -1, dtype=torch.int32, device=device
        )
        tail_col_offsets = (
            torch.arange(tail_slots, device=device, dtype=torch.int64)
            if tail_slots > 0
            else None
        )

        for row_plan in state.rows:
            b = row_plan.row_index
            n_tail_rows = int(row_plan.tail_token_routes.shape[0])
            tail_offsets = (
                torch.zeros(n_tail_rows, device=device, dtype=torch.int64)
                if tail_slots > 0 and n_tail_rows > 0
                else None
            )
            num_pools = int(row_plan.pool_token_routes.shape[0])
            if num_pools > 0:
                pool_routes = row_plan.pool_token_routes  # [P, 4] int64
                # Only compress K blocks if at least one group actually needs sparse top-k.
                k_comp: Tensor | None = None

                for grp in row_plan.query_groups:
                    q_rows = grp.owner_q_rows
                    p_idx = grp.pool_indices
                    num_cand = int(p_idx.shape[0])
                    num_q = int(q_rows.shape[0])
                    if num_cand == 0 or num_q == 0:
                        continue

                    cand_routes = pool_routes[p_idx].to(torch.int32)  # [C, kp]
                    # Zero-sync classification via CPU-known `num_cand`, `min_q_end`, `max_q_end`.
                    all_dense = num_cand <= self.group_budget or (
                        grp.max_q_end >= 0
                        and (grp.max_q_end + 1) // kp <= self.group_budget
                    )
                    all_sparse = (
                        not all_dense
                        and grp.min_q_end >= 0
                        and (grp.min_q_end + 1) // kp > self.group_budget
                    )

                    if all_dense:
                        n_vis = torch.searchsorted(
                            grp.pool_end_ids, grp.q_end_ids, right=True
                        )
                        max_vis = (
                            min(num_cand, (grp.max_q_end + 1) // kp)
                            if grp.max_q_end >= 0
                            else num_cand
                        )
                        if max_vis > 0:
                            tok_limit = max_vis * kp
                            flat_cand = cand_routes[:max_vis].reshape(1, tok_limit)
                            slot_idx = torch.arange(
                                tok_limit, device=device, dtype=torch.int64
                            )
                            valid_tok = slot_idx[None, :] < (n_vis[:, None] * kp)
                            out[b, q_rows, :tok_limit] = torch.where(
                                valid_tok,
                                flat_cand.expand(num_q, -1),
                                torch.full(
                                    (1, 1), -1, device=device, dtype=torch.int32
                                ),
                            )
                            if tail_offsets is not None:
                                tail_offsets[q_rows] = n_vis * kp
                        continue

                    if all_sparse:
                        s_rows = q_rows
                        s_q_ends = grp.q_end_ids
                        has_sparse = True
                    else:
                        n_vis = torch.searchsorted(
                            grp.pool_end_ids, grp.q_end_ids, right=True
                        )
                        dense_mask = n_vis <= self.group_budget
                        if bool(dense_mask.any().item()):
                            d_rows = q_rows[dense_mask]
                            d_nvis = n_vis[dense_mask]
                            max_vis = int(d_nvis.max().item())
                            if max_vis > 0:
                                tok_limit = max_vis * kp
                                flat_cand = cand_routes[:max_vis].reshape(1, tok_limit)
                                slot_idx = torch.arange(
                                    tok_limit, device=device, dtype=torch.int64
                                )
                                valid_tok = slot_idx[None, :] < (d_nvis[:, None] * kp)
                                out[b, d_rows, :tok_limit] = torch.where(
                                    valid_tok,
                                    flat_cand.expand(int(d_rows.shape[0]), -1),
                                    torch.full(
                                        (1, 1), -1, device=device, dtype=torch.int32
                                    ),
                                )
                                if tail_offsets is not None:
                                    tail_offsets[d_rows] = d_nvis * kp
                        sparse_mask = ~dense_mask
                        has_sparse = bool(sparse_mask.any().item())
                        s_rows = q_rows[sparse_mask] if has_sparse else q_rows[:0]
                        s_q_ends = (
                            grp.q_end_ids[sparse_mask]
                            if has_sparse
                            else grp.q_end_ids[:0]
                        )

                    # Sparse rows (`n_vis > group_budget`): score + deterministic top-k.
                    if has_sparse:
                        if k_comp is None:
                            k_blocks = k_combined[b, pool_routes]  # [P, kp, D]
                            cos_start = cos_combined[b, pool_routes[:, 0]]
                            sin_start = sin_combined[b, pool_routes[:, 0]]
                            k_comp = self._compress_blocks(
                                k_blocks, cos_start, sin_start
                            )
                        k_cand = k_comp[p_idx]  # [C, D]
                        k_budget = min(self.group_budget, num_cand)
                        num_s = int(s_rows.shape[0])
                        tile_sz = (
                            self._TRITON_QUERY_TILE
                            if (
                                det_tiebreak
                                and _can_use_triton_bf16_scores(q_local[b], k_cand)
                            )
                            else self._QUERY_TILE
                        )
                        for start in range(0, num_s, tile_sz):
                            end = min(start + tile_sz, num_s)
                            qr = s_rows[start:end]
                            qe = s_q_ends[start:end]
                            valid_mask, top_pos = self._score_and_select_topk(
                                q_local[b, qr],
                                k_cand,
                                q_end_ids=qe,
                                k_end_ids=grp.pool_end_ids,
                                k_budget=k_budget,
                                det_tiebreak=det_tiebreak,
                            )
                            gathered = cand_routes[top_pos]  # [T, k_budget, kp]
                            gathered = gathered.masked_fill(
                                ~valid_mask.unsqueeze(-1), -1
                            )
                            out[b, qr, : k_budget * kp] = gathered.flatten(-2)
                        if tail_offsets is not None:
                            tail_offsets[s_rows] = k_budget * kp

            # Pack incomplete tail tokens immediately after each row's valid block tokens
            # so there are ZERO `-1` holes before any valid slot (enables TileLang RowBlocks early exit).
            if tail_offsets is not None and tail_col_offsets is not None:
                scatter_idx = tail_offsets[:, None] + tail_col_offsets[None, :]
                out[b, :n_tail_rows].scatter_(
                    1, scatter_idx, row_plan.tail_token_routes
                )

        return out


__all__ = [
    "Qwen4PrefixTreeState",
    "Qwen4QSAIndexer",
    "Qwen4QsaQueryGroup",
    "Qwen4QsaRowPlan",
    "apply_qwen4_rope",
    "build_qwen4_context_parallel_state",
    "build_qwen4_prefix_tree_state",
    "qsa_indexer_deterministic_tiebreak_enabled",
    "rotate_half",
]
