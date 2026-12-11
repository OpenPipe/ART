"""CED + CSA2 Attention, Compressor, Prefix-Tree `(1, 2)` Layouts, and CP Primitives.

Faithfully matches `dsv41_ref/inference/model.py:368-793`:
  - NO per-head Q RMSNorm after `wq_b`, NO compressor `ape`, NO Hadamard rotation.
  - Ratio > 1 (`2, 8, 14`): FP32 `compressor.wkv` + `wgate` softmax over 2-token group
    -> cast back to BF16 -> `compressor.norm`.
  - Ratio == 1 (`20`): BF16 `norm(wkv(x))` (no `wgate`).
  - Pre-RoPE latent feeds `indexer.compute_index_k` FIRST; RoPE is applied to
    `compress_kv[..., -64:]` at group start positions `j * ratio` (or `comp_start_pos`
    for prefix-tree packed layouts).
  - Sparse attention calls `sparse_attn_tilelang` on CUDA BF16 (`block_I=64`,
    `topk = 128 + 512 = 640`, `640 % 64 == 0` -> zero padding!) and falls back to
    exact FP32 `_sparse_attn_torch` on CPU / FP32.
  - Inverse RoPE applied to `o[..., -64:]` after sparse attention, followed by grouped
    `wo_a` (`8` groups of `8` heads -> `8 * 1024`) and `wo_b` (`8192 -> 5120`).
  - Context Parallelism (`CP=4/8`):
      * SWA-128: exchange 128-token left halo of post-RoPE `kv_window` from CP rank
        `r - 1` (with reverse halo gradient addition in backward).
      * CSA2 `compress_kv` & `index_k`: all-gather ONLY at the 4 KV-source layers
        `[2, 8, 14, 20]` with `reduce_scatter` of `d(compress_kv)` in backward.
      * `sparse_attn_tilelang` and indexer scoring remain 100% local per CP rank.
  - Prefix-Tree / Varlen Packing: ratio `(1, 2)` layouts with strict zero
    cross-sequence leakage across SWA-128, ratio-2 pairs, indexer visibility, and
    candidate blocks.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
import importlib
import inspect
import math
import os
from typing import Any, Literal, cast

import torch
from torch import Tensor, nn
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils._python_dispatch import _disable_current_modes

from art.megatron.dsv41.engram import EngramPrefetchManager
from art.megatron.dsv41.indexer import (
    DSV41_FUSED_DUAL_ROPE_ENV,
    DSV41_SHARED_CSA2_PLAN_ENV,
    DSV41_ZERO_D2H_SYNC_ENV,
    Dsv41Indexer,
    _env_flag_enabled,
    apply_dsv41_partial_rope,
    apply_dsv41_rope,
    compute_dsv41_inv_freqs,
    compute_dsv41_rope_cos_sin,
    dsv41_fake_quant_enabled,
    dsv41_fused_dual_rope_enabled,
    dsv41_shared_csa2_plan_enabled,
    dsv41_zero_d2h_sync_enabled,
    ste_fp4_act_quant,
    ste_fp8_ue8m0_act_quant,
)
from art.megatron.dsv41.spec import Dsv41Config
from art.megatron.prefix_tree import (
    parse_prefix_tree,
    prefix_tree_row_predecessors,
)

DSV41_ATTN_BACKEND_ENV = "ART_DSV41_ATTN_BACKEND"
DSV41_TILELANG_64H_BWD_ENV = "ART_DSV41_TILELANG_64H_BWD"
DSV41_TOKEN_MAJOR_WO_A_ENV = "ART_DSV41_TOKEN_MAJOR_WO_A"

Dsv41AttnBackend = Literal["auto", "cudnn", "tilelang"]


def dsv41_attn_backend() -> Dsv41AttnBackend:
    """Select sparse MLA attention backend (`auto` | `cudnn` | `tilelang`)."""
    raw = os.environ.get(DSV41_ATTN_BACKEND_ENV, "auto").strip().lower()
    if not raw or raw == "auto":
        return "auto"
    if raw == "cudnn":
        return "cudnn"
    if raw == "tilelang":
        return "tilelang"
    raise ValueError(
        f"Unsupported {DSV41_ATTN_BACKEND_ENV}={raw!r}; expected 'auto', 'cudnn', or 'tilelang'."
    )


def dsv41_tilelang_64h_bwd_enabled() -> bool:
    """Toggle single-pass 64-head TileLang backward kernel (default ON)."""
    return _env_flag_enabled(DSV41_TILELANG_64H_BWD_ENV, default=True)


def dsv41_token_major_wo_a_enabled() -> bool:
    """Toggle contiguous token-major grouped GEMM for `wo_a` (default ON)."""
    return _env_flag_enabled(DSV41_TOKEN_MAJOR_WO_A_ENV, default=True)


@contextlib.contextmanager
def _no_grad_disable_modes():
    """Run detached metadata/index work outside autograd and selective-AC dispatch modes."""
    with torch.no_grad(), _disable_current_modes():
        yield


def _to_device_if_needed(t: Tensor, device: torch.device) -> Tensor:
    return t if t.device == device else t.to(device)


def _rms_norm_fp32(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    dtype = x.dtype
    xf = x.float()
    rstd = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (weight * (xf * rstd)).to(dtype)


def _sparse_attn_reference(
    q: Tensor,
    kv: Tensor,
    attn_sink: Tensor,
    topk_idxs: Tensor,
    sm_scale: float,
) -> Tensor:
    """Exact FP32 sparse MQA reference matching TileLang and `dsv41_ref`."""
    B, S, H, D = q.shape
    if kv.shape[1] == 0:
        return torch.zeros_like(q)
    safe_idxs = topk_idxs.clamp_min(0).to(torch.long)
    # Gather [B, S, K, D] from kv [B, S_kv, D].
    flat_idx = safe_idxs.reshape(B, -1)
    gathered = torch.gather(
        kv,
        1,
        flat_idx.unsqueeze(-1).expand(-1, -1, D),
    ).reshape(B, S, topk_idxs.shape[-1], D)
    scores = torch.einsum("bshd,bskd->bshk", q.float(), gathered.float()) * float(
        sm_scale
    )
    scores = scores.masked_fill((topk_idxs < 0).unsqueeze(2), float("-inf"))
    sinks = attn_sink.float().view(1, 1, H, 1).expand(B, S, H, 1)
    probs = torch.softmax(torch.cat((scores, sinks), dim=-1), dim=-1)
    attn_probs = probs[..., :-1]
    out = torch.einsum("bshk,bskd->bshd", attn_probs, gathered.float())
    return out.to(q.dtype)


_TILELANG_SPARSE_MQA_SMEM_BYTES = 196608
_CHUNKED_SPARSE_MQA_Q_CHUNK = 256
_CUDNN_SUPPORTED_HEAD_DIMS = frozenset({512, 576})
_CUDNN_TOPK_ALIGNMENT = 512

_TILELANG_SUPPORT_CACHE: dict[tuple[str, int | None], bool] = {}
_DEVICE_CAP_CACHE: dict[tuple[str, int | None], tuple[int, int]] = {}
_CUDNN_DSA_PROBED = False
_CUDNN_DSA: Any = None
_FLASH_MLA_PROBED = False
_FLASH_MLA_SPARSE_FWD: Any = None
_FLASH_MLA_SUPPORTS_SINK = False


def _device_capability(device: torch.device) -> tuple[int, int]:
    if device.type != "cuda":
        return (0, 0)
    key = (device.type, device.index)
    cached = _DEVICE_CAP_CACHE.get(key)
    if cached is not None:
        return cached
    cap = tuple(int(v) for v in torch.cuda.get_device_capability(device))
    result = (cap[0], cap[1])
    _DEVICE_CAP_CACHE[key] = result
    return result


def _supports_explicit_attn_sink(fn: Any) -> bool:
    """Return True iff `fn` is callable and explicitly accepts `attn_sink` by keyword.

    Do NOT treat `**kwargs` alone as sink support: upstream `cudnn.DSA` wrappers
    may accept `**kwargs` without implementing `attn_sink` / `d_sink`.
    """
    if not callable(fn):
        return False
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    param = sig.parameters.get("attn_sink")
    return param is not None and param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def _probe_cudnn_dsa() -> Any:
    global _CUDNN_DSA_PROBED, _CUDNN_DSA
    if not _CUDNN_DSA_PROBED:
        _CUDNN_DSA_PROBED = True
        try:
            cudnn_mod = importlib.import_module("cudnn")
            dsa = getattr(cudnn_mod, "DSA", None)
            if dsa is not None and _supports_explicit_attn_sink(
                getattr(dsa, "sparse_attention_backward_wrapper", None)
            ):
                _CUDNN_DSA = dsa
            else:
                _CUDNN_DSA = None
        except Exception:
            _CUDNN_DSA = None
    return _CUDNN_DSA


def _probe_flash_mla() -> tuple[Any, bool]:
    global _FLASH_MLA_PROBED, _FLASH_MLA_SPARSE_FWD, _FLASH_MLA_SUPPORTS_SINK
    if not _FLASH_MLA_PROBED:
        _FLASH_MLA_PROBED = True
        try:
            flash_mla_mod = importlib.import_module("flash_mla")
            flash_mla_sparse_fwd = getattr(flash_mla_mod, "flash_mla_sparse_fwd", None)
            _FLASH_MLA_SPARSE_FWD = flash_mla_sparse_fwd
            if callable(flash_mla_sparse_fwd):
                try:
                    sig = inspect.signature(flash_mla_sparse_fwd)
                    _FLASH_MLA_SUPPORTS_SINK = "attn_sink" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in sig.parameters.values()
                    )
                except Exception:
                    _FLASH_MLA_SUPPORTS_SINK = False
            else:
                _FLASH_MLA_SUPPORTS_SINK = False
        except Exception:
            _FLASH_MLA_SPARSE_FWD = None
            _FLASH_MLA_SUPPORTS_SINK = False
    return _FLASH_MLA_SPARSE_FWD, _FLASH_MLA_SUPPORTS_SINK


def _cudnn_padded_head_count(num_heads: int, major: int) -> int | None:
    if major == 10:
        if num_heads == 96:
            return 128
        for padded in (64, 128):
            if num_heads == padded or (num_heads < padded and padded % num_heads == 0):
                return padded
        return num_heads if num_heads % 128 == 0 else None
    if major == 9:
        if num_heads % 64 == 0:
            return num_heads
        if num_heads < 64 and 64 % num_heads == 0:
            return 64
    return None


def _cudnn_forward_kind(device: torch.device) -> Literal["flash_mla", "cudnn"] | None:
    dsa = _probe_cudnn_dsa()
    if dsa is None or not _supports_explicit_attn_sink(
        getattr(dsa, "sparse_attention_backward_wrapper", None)
    ):
        return None
    major, _ = _device_capability(device)
    if major not in (9, 10):
        return None
    flash_fwd, supports_sink = _probe_flash_mla()
    if callable(flash_fwd) and supports_sink:
        return "flash_mla"
    if major == 10 and _supports_explicit_attn_sink(
        getattr(dsa, "sparse_attention_forward_wrapper", None)
    ):
        return "cudnn"
    return None


def is_cudnn_sparse_attention_available(
    device: torch.device | None = None,
    *,
    head_dim: int = 512,
    num_heads: int = 64,
) -> bool:
    """Return whether cuDNN DSA sparse attention (with `attn_sink` support) is usable."""
    if int(head_dim) not in _CUDNN_SUPPORTED_HEAD_DIMS:
        return False
    if device is None:
        if not torch.cuda.is_available():
            return False
        device = torch.device("cuda", torch.cuda.current_device())
    if _cudnn_forward_kind(device) is None:
        return False
    major, _ = _device_capability(device)
    return _cudnn_padded_head_count(int(num_heads), major) is not None


def _tilelang_sparse_mqa_supported(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    key = (device.type, device.index)
    cached = _TILELANG_SUPPORT_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        props = torch.cuda.get_device_properties(device)
        optin = int(
            getattr(
                props,
                "shared_memory_per_block_optin",
                getattr(props, "shared_memory_per_block", 0),
            )
        )
        supported = optin >= _TILELANG_SPARSE_MQA_SMEM_BYTES
    except Exception:
        supported = False
    _TILELANG_SUPPORT_CACHE[key] = supported
    return supported


def compact_and_sort_sparse_indices(
    indices: Tensor, key_count: int
) -> tuple[Tensor, Tensor]:
    """Canonicalize `[Q, K]` indices via a single `int32` value sort.

    Valid coordinates (`0 <= idx < key_count`) sort ascending at the prefix and
    invalid entries are mapped to `-1` at the suffix. Returns
    `(canonical_indices_i32, topk_length_i32)`.
    """
    valid = (indices >= 0) & (indices < key_count)
    topk_length = valid.sum(dim=-1, dtype=torch.int32)
    sort_key = torch.where(valid, indices, key_count).to(torch.int32)
    sorted_key, _ = sort_key.sort(dim=-1)
    return (
        sorted_key.masked_fill(sorted_key == key_count, -1).contiguous(),
        topk_length.contiguous(),
    )


def _pad_to_topk_alignment(
    indices: Tensor, alignment: int = _CUDNN_TOPK_ALIGNMENT
) -> Tensor:
    width = int(indices.shape[-1])
    padded = math.ceil(width / alignment) * alignment
    if padded == width:
        return indices.contiguous()
    return F.pad(indices, (0, padded - width), value=-1).contiguous()


def _flatten_batch_sparse_indices(topk_idxs: Tensor, key_count: int) -> Tensor:
    B, S, K = topk_idxs.shape
    if B == 1:
        return topk_idxs.reshape(S, K)
    offsets = (
        torch.arange(B, device=topk_idxs.device, dtype=torch.int64) * int(key_count)
    ).view(B, 1, 1)
    valid = (topk_idxs >= 0) & (topk_idxs < int(key_count))
    flat_idx = torch.where(
        valid,
        topk_idxs.to(torch.int64) + offsets,
        -1,
    )
    return flat_idx.reshape(B * S, K)


@dataclass(frozen=True)
class Dsv41SparseIndexPlan:
    """Sparse-attention index plan built once per selection lineage and replayed across AC recompute."""

    backend: Literal["cudnn", "tilelang"]
    batch_size: int
    q_seq_len: int
    key_count: int
    win_kv_len: int
    device: torch.device
    topk_idxs: Tensor  # [B, S_local, K] int32 contiguous
    cudnn_indices: Tensor | None = None  # [B*S_local, padded_K] int32 contiguous
    topk_length: Tensor | None = None  # [B*S_local] int32 contiguous
    all_rows_nonempty: bool = False
    valid_row_indices: Tensor | None = None  # [N_valid] int64 contiguous (if padded)
    num_valid_rows: int | None = None


def build_dsv41_sparse_index_plan(
    win_idxs: Tensor,
    comp_idxs: Tensor | None,
    *,
    key_count: int,
    win_kv_len: int,
    backend: Literal["cudnn", "tilelang"],
    prefix_tree: Dsv41PrefixTreeState | None = None,
) -> Dsv41SparseIndexPlan:
    """Build a reusable `Dsv41SparseIndexPlan` under `_no_grad_disable_modes()`."""
    with _no_grad_disable_modes():
        if comp_idxs is None:
            topk_idxs = win_idxs.to(torch.int32).contiguous()
        else:
            topk_idxs = torch.cat(
                (win_idxs.to(torch.int32), comp_idxs.to(torch.int32)), dim=-1
            ).contiguous()
        B, S_q = int(topk_idxs.shape[0]), int(topk_idxs.shape[1])
        device = topk_idxs.device
        if backend != "cudnn":
            return Dsv41SparseIndexPlan(
                backend="tilelang",
                batch_size=B,
                q_seq_len=S_q,
                key_count=int(key_count),
                win_kv_len=int(win_kv_len),
                device=device,
                topk_idxs=topk_idxs,
            )

        flat_idx = _flatten_batch_sparse_indices(topk_idxs, int(key_count))
        sorted_i32, topk_length = compact_and_sort_sparse_indices(
            flat_idx, B * int(key_count)
        )
        cudnn_indices = _pad_to_topk_alignment(sorted_i32)

        all_rows_nonempty = False
        valid_row_indices: Tensor | None = None
        num_valid_rows: int | None = None
        if prefix_tree is None:
            # Contiguous causal sequence: every query attends at least to itself via SWA.
            all_rows_nonempty = True
            num_valid_rows = B * S_q
        elif prefix_tree.all_q_valid is True:
            all_rows_nonempty = True
            num_valid_rows = B * S_q
        elif prefix_tree.all_q_valid is False:
            all_rows_nonempty = False
            if prefix_tree.valid_query_rows is not None:
                valid_row_indices = _to_device_if_needed(
                    prefix_tree.valid_query_rows, device
                ).contiguous()
                num_valid_rows = (
                    int(prefix_tree.num_valid_q_rows)
                    if prefix_tree.num_valid_q_rows is not None
                    else int(valid_row_indices.numel())
                )

        return Dsv41SparseIndexPlan(
            backend="cudnn",
            batch_size=B,
            q_seq_len=S_q,
            key_count=int(key_count),
            win_kv_len=int(win_kv_len),
            device=device,
            topk_idxs=topk_idxs,
            cudnn_indices=cudnn_indices,
            topk_length=topk_length,
            all_rows_nonempty=all_rows_nonempty,
            valid_row_indices=valid_row_indices,
            num_valid_rows=num_valid_rows,
        )


def _pad_heads_for_cudnn(
    q_flat: Tensor, attn_sink_f32: Tensor, padded_heads: int
) -> tuple[Tensor, Tensor]:
    H = int(q_flat.shape[1])
    if H == padded_heads:
        return q_flat, attn_sink_f32
    q_pad = q_flat.new_zeros((q_flat.shape[0], padded_heads, q_flat.shape[2]))
    q_pad[:, :H] = q_flat
    sink_pad = attn_sink_f32.new_full((padded_heads,), float("-inf"))
    sink_pad[:H] = attn_sink_f32
    return q_pad, sink_pad


class _CudnnSparseMqaFn(torch.autograd.Function):
    """cuDNN DSA sparse MQA autograd function supporting `attn_sink` and `d_sink`."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        q: Tensor,
        kv: Tensor,
        attn_sink: Tensor,
        sm_scale: float,
        padded_heads: int,
        indices_2d: Tensor,
        topk_length: Tensor,
        all_rows_nonempty: bool,
        valid_row_indices: Tensor | None,
        num_valid_rows: int | None,
        use_flash_mla: bool,
    ) -> Tensor:
        B, S, H, D = q.shape
        S_kv = int(kv.shape[1])
        ctx.q_shape = (B, S, H, D)
        ctx.kv_shape = (B, S_kv, D)
        ctx.kv_dtype = kv.dtype
        ctx.attn_sink_dtype = attn_sink.dtype
        ctx.softmax_scale = float(sm_scale)
        ctx.padded_heads = int(padded_heads)
        ctx.all_rows_nonempty = bool(all_rows_nonempty)
        ctx.empty_queries = (num_valid_rows == 0) or (B == 0) or (S == 0)

        if ctx.empty_queries:
            dummy = q.new_empty(0)
            ctx.save_for_backward(
                dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy
            )
            ctx.has_cached_valid_rows = True
            return torch.zeros_like(q)

        q_flat = q.contiguous().reshape(B * S, H, D)
        kv_flat = kv.to(q.dtype).contiguous().reshape(B * S_kv, D)
        sink_f32 = (
            attn_sink.detach().to(dtype=torch.float32, device=q.device).contiguous()
        )
        q_kernel, sink_kernel = _pad_heads_for_cudnn(
            q_flat, sink_f32, int(padded_heads)
        )

        if use_flash_mla:
            flash_fwd, _ = _probe_flash_mla()
            assert flash_fwd is not None
            out_kernel, _max_logits, lse_kernel = flash_fwd(
                q_kernel,
                kv_flat.unsqueeze(1),
                indices_2d.unsqueeze(1),
                float(sm_scale),
                d_v=D,
                attn_sink=sink_kernel,
                topk_length=topk_length,
                indexer_topk=0,
            )
        else:
            dsa = _probe_cudnn_dsa()
            assert dsa is not None
            fwd = dsa.sparse_attention_forward_wrapper(
                q_kernel,
                kv_flat,
                indices_2d,
                attn_sink=sink_kernel,
                topk_length=topk_length,
                softmax_scale=float(sm_scale),
            )
            out_kernel, lse_kernel = fwd["out"], fwd["lse"]

        # Allocate directly in target 4D shape `(B, S, H, D)` so the returned
        # tensor is viewless (`out._base is None`, matching ART#1268).
        out = torch.empty(
            (B, S, H, D), dtype=out_kernel.dtype, device=out_kernel.device
        )
        out_flat = out.view(B * S, H, D)
        out_flat.copy_(out_kernel[:, :H])
        lse = lse_kernel[:, :H].contiguous()
        if not all_rows_nonempty:
            out_flat.masked_fill_(topk_length.eq(0).view(-1, 1, 1), 0)

        cached_valid_rows = (
            valid_row_indices
            if valid_row_indices is not None
            else torch.empty(0, dtype=torch.int64, device=q.device)
        )
        ctx.has_cached_valid_rows = valid_row_indices is not None
        ctx.save_for_backward(
            q_flat,
            kv_flat,
            out,
            lse,
            sink_f32,
            indices_2d.clamp_min(0),
            topk_length,
            cached_valid_rows,
        )
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Tensor | None, ...]:
        grad_out = grad_outputs[0]
        B, S, H, D = ctx.q_shape
        _, S_kv, _ = ctx.kv_shape
        if ctx.empty_queries:
            dq = torch.zeros(ctx.q_shape, dtype=grad_out.dtype, device=grad_out.device)
            dkv = torch.zeros(ctx.kv_shape, dtype=ctx.kv_dtype, device=grad_out.device)
            dsink = (
                torch.zeros(H, dtype=ctx.attn_sink_dtype, device=grad_out.device)
                if ctx.needs_input_grad[2]
                else None
            )
            return dq, dkv, dsink, None, None, None, None, None, None, None, None

        (
            q_flat,
            kv_flat,
            out_saved,
            lse,
            sink_f32,
            indices_2d,
            topk_length,
            cached_valid_rows,
        ) = ctx.saved_tensors
        out_flat = out_saved.view(B * S, H, D)
        grad_flat = grad_out.to(q_flat.dtype).contiguous().reshape(B * S, H, D)

        valid_rows: Tensor | None = None
        if not ctx.all_rows_nonempty:
            valid_rows = (
                cached_valid_rows
                if ctx.has_cached_valid_rows
                else torch.nonzero(topk_length > 0, as_tuple=False).flatten()
            )

        if valid_rows is not None and valid_rows.numel() == 0:
            dq = torch.zeros(ctx.q_shape, dtype=q_flat.dtype, device=q_flat.device)
            dkv = torch.zeros(ctx.kv_shape, dtype=ctx.kv_dtype, device=kv_flat.device)
            dsink = (
                torch.zeros(H, dtype=ctx.attn_sink_dtype, device=q_flat.device)
                if ctx.needs_input_grad[2]
                else None
            )
            return dq, dkv, dsink, None, None, None, None, None, None, None, None

        if valid_rows is not None:
            q_in = q_flat.index_select(0, valid_rows)
            out_in = out_flat.index_select(0, valid_rows)
            grad_in = grad_flat.index_select(0, valid_rows)
            lse_in = lse.index_select(0, valid_rows)
            idx_in = indices_2d.index_select(0, valid_rows)
            len_in = topk_length.index_select(0, valid_rows)
        else:
            q_in = q_flat
            out_in = out_flat
            grad_in = grad_flat
            lse_in = lse
            idx_in = indices_2d
            len_in = topk_length

        backward_heads = 96 if H == 96 else int(ctx.padded_heads)
        q_kernel, sink_kernel = _pad_heads_for_cudnn(q_in, sink_f32, backward_heads)
        if backward_heads == H:
            out_kernel = out_in.contiguous()
            grad_kernel = grad_in.contiguous()
            lse_kernel = lse_in.contiguous()
        else:
            out_kernel = out_in.new_zeros((out_in.shape[0], backward_heads, D))
            out_kernel[:, :H] = out_in
            grad_kernel = grad_in.new_zeros((grad_in.shape[0], backward_heads, D))
            grad_kernel[:, :H] = grad_in
            lse_kernel = lse_in.new_zeros((lse_in.shape[0], backward_heads))
            lse_kernel[:, :H] = lse_in

        dsa = _probe_cudnn_dsa()
        assert dsa is not None
        result = dsa.sparse_attention_backward_wrapper(
            q_kernel.contiguous(),
            kv_flat,
            out_kernel,
            grad_kernel,
            lse_kernel,
            idx_in.contiguous(),
            attn_sink=sink_kernel,
            softmax_scale=ctx.softmax_scale,
            topk_length=len_in.contiguous(),
        )

        # Allocate outputs directly in target shapes so gradients are viewless.
        if valid_rows is None:
            dq = torch.empty((B, S, H, D), dtype=q_flat.dtype, device=q_flat.device)
            dq.view(B * S, H, D).copy_(result["dq"][:, :H])
        else:
            dq = torch.zeros((B, S, H, D), dtype=q_flat.dtype, device=q_flat.device)
            dq.view(B * S, H, D).index_copy_(0, valid_rows, result["dq"][:, :H])
        dkv = torch.empty((B, S_kv, D), dtype=ctx.kv_dtype, device=kv_flat.device)
        dkv.copy_(result["dkv"].view(B, S_kv, D))
        grad_sink: Tensor | None = None
        if ctx.needs_input_grad[2]:
            d_sink = result.get("d_sink") if hasattr(result, "get") else None
            if d_sink is None:
                raise RuntimeError(
                    "cuDNN sparse attention backward did not return `d_sink` for `attn_sink`."
                )
            grad_sink = torch.empty(
                (H,), dtype=ctx.attn_sink_dtype, device=q_flat.device
            )
            grad_sink.copy_(d_sink[:H])
        return dq, dkv, grad_sink, None, None, None, None, None, None, None, None


@torch.compiler.disable
def cudnn_sparse_mqa_attention(
    q: Tensor,
    kv: Tensor,
    attn_sink: Tensor,
    topk_idxs: Tensor,
    sm_scale: float,
    *,
    plan: Dsv41SparseIndexPlan | None = None,
) -> Tensor:
    """Run cuDNN DSA sparse MQA attention with `attn_sink` support."""
    B, S, H, D = q.shape
    S_kv = int(kv.shape[1])
    if S_kv == 0 or B == 0 or S == 0:
        return torch.zeros_like(q)
    fwd_kind = _cudnn_forward_kind(q.device)
    if fwd_kind is None:
        raise RuntimeError(
            "cuDNN sparse attention requires nvidia-cudnn-frontend (>= 1.29 on SM100, "
            "or with FlashMLA sparse_fwd supporting attn_sink on SM90/SM100)."
        )
    major, _ = _device_capability(q.device)
    padded_heads = _cudnn_padded_head_count(H, major)
    if padded_heads is None:
        raise ValueError(f"Unsupported head count H={H} for cuDNN DSA on SM{major}x.")

    if (
        plan is not None
        and plan.backend == "cudnn"
        and plan.cudnn_indices is not None
        and plan.topk_length is not None
        and plan.batch_size == B
        and plan.q_seq_len == S
        and plan.key_count == S_kv
        and plan.device == q.device
    ):
        indices_2d = plan.cudnn_indices
        topk_length = plan.topk_length
        all_rows_nonempty = plan.all_rows_nonempty
        valid_row_indices = plan.valid_row_indices
        num_valid_rows = plan.num_valid_rows
    else:
        with _no_grad_disable_modes():
            flat_idx = _flatten_batch_sparse_indices(topk_idxs, S_kv)
            sorted_i32, topk_length = compact_and_sort_sparse_indices(
                flat_idx, B * S_kv
            )
            indices_2d = _pad_to_topk_alignment(sorted_i32)
        all_rows_nonempty = False
        valid_row_indices = None
        num_valid_rows = None

    out = _CudnnSparseMqaFn.apply(
        q,
        kv,
        attn_sink,
        float(sm_scale),
        padded_heads,
        indices_2d,
        topk_length,
        all_rows_nonempty,
        valid_row_indices,
        num_valid_rows,
        fwd_kind == "flash_mla",
    )
    assert isinstance(out, Tensor)
    return out


class _GroupedLinearTokenMajorFn(torch.autograd.Function):
    """Contiguous token-major grouped linear `y[..., g, o] = sum_d x[..., g, d] * w[g, o, d]`.

    Allocates outputs directly in `(*leading, G, D_out)` (viewless, `_base is None`)
    and writes via strided `torch.bmm(..., out=y.view(T, G, D_out).permute(1, 0, 2))`
    so zero extra permute/contiguous copies are needed and `y.flatten(-2)` is a view.
    Saves `x_c` / `w_c` only when the corresponding input requires gradients so frozen
    `wo_a.weight` (default Tinker LoRA contract) does not retain `x_c` (2.0 GiB/layer).
    """

    @staticmethod
    def forward(ctx: Any, x: Tensor, w: Tensor) -> Tensor:  # type: ignore[override]
        dev_type = x.device.type
        if torch.is_autocast_enabled(dev_type):
            compute_dtype = torch.get_autocast_dtype(dev_type)
        else:
            compute_dtype = torch.promote_types(x.dtype, w.dtype)
        x_c = x.to(compute_dtype).contiguous()
        w_c = w.to(compute_dtype).contiguous()
        leading = tuple(int(s) for s in x_c.shape[:-2])
        G = int(x_c.shape[-2])
        D_in = int(x_c.shape[-1])
        D_out = int(w_c.shape[1])
        T = math.prod(leading) if leading else 1
        y = x_c.new_empty((*leading, G, D_out))
        if T > 0:
            torch.bmm(
                x_c.view(T, G, D_in).permute(1, 0, 2),
                w_c.transpose(-1, -2),
                out=y.view(T, G, D_out).permute(1, 0, 2),
            )
        ctx.save_for_backward(
            x_c if ctx.needs_input_grad[1] else None,
            w_c if ctx.needs_input_grad[0] else None,
        )
        ctx.x_shape = tuple(int(s) for s in x_c.shape)
        ctx.w_shape = tuple(int(s) for s in w_c.shape)
        ctx.compute_dtype = compute_dtype
        ctx.x_dtype = x.dtype
        ctx.w_dtype = w.dtype
        return y

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Tensor | None, ...]:
        x_c, w_c = ctx.saved_tensors
        leading = ctx.x_shape[:-2]
        G, D_in = int(ctx.x_shape[-2]), int(ctx.x_shape[-1])
        D_out = int(ctx.w_shape[1])
        T = math.prod(leading) if leading else 1
        grad_y = grad_outputs[0].to(ctx.compute_dtype).contiguous().view(T, G, D_out)
        grad_x: Tensor | None = None
        grad_w: Tensor | None = None
        if ctx.needs_input_grad[0]:
            assert w_c is not None
            gx = grad_y.new_empty(ctx.x_shape)
            if T > 0:
                torch.bmm(
                    grad_y.permute(1, 0, 2),
                    w_c,
                    out=gx.view(T, G, D_in).permute(1, 0, 2),
                )
            grad_x = gx.to(ctx.x_dtype)
        if ctx.needs_input_grad[1]:
            assert x_c is not None
            if T > 0:
                gw = torch.bmm(
                    grad_y.permute(1, 2, 0),
                    x_c.view(T, G, D_in).permute(1, 0, 2),
                )
            else:
                gw = grad_y.new_zeros(ctx.w_shape)
            grad_w = gw.to(ctx.w_dtype)
        return grad_x, grad_w


def grouped_wo_a_projection(o_grp: Tensor, wo_a_w: Tensor) -> Tensor:
    """Grouped output projection `o_grp [B, S, G, D_in] @ wo_a_w [G, D_out, D_in]^T`.

    Uses contiguous token-major grouped GEMM (`ART_DSV41_TOKEN_MAJOR_WO_A=1`)
    with exact `torch.einsum("bsgd,grd->bsgr", o_grp, wo_a_w)` fallback when `0`.
    """
    if dsv41_token_major_wo_a_enabled() and not torch.compiler.is_compiling():
        out = _GroupedLinearTokenMajorFn.apply(o_grp, wo_a_w)
        assert isinstance(out, Tensor)
        return out
    return torch.einsum("bsgd,grd->bsgr", o_grp, wo_a_w)


class _ChunkedSparseMqaFn(torch.autograd.Function):
    """Memory-bounded cuBLAS Flash-Sparse-MQA (`O(Q_chunk * K * D)` peak memory).

    Matches `_sparse_attn_reference` and TileLang sparse MQA with exact FP32
    softmax + `attn_sink` in both forward and backward, while keeping peak
    intermediate memory `< 256 MiB` even at `S = 262,144` on SM120 GPUs where
    TileLang's 192 KiB SMEM kernel cannot launch.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        q: Tensor,
        kv: Tensor,
        attn_sink: Tensor,
        topk_idxs: Tensor,
        sm_scale: float,
        q_chunk: int = _CHUNKED_SPARSE_MQA_Q_CHUNK,
    ) -> Tensor:
        B, S, H, D = q.shape
        K = int(topk_idxs.shape[-1])
        out = torch.empty_like(q)
        compute_dtype = q.dtype
        kv_compute = kv.to(compute_dtype)
        sinks_h = attn_sink.float().view(1, 1, H, 1)
        scale = float(sm_scale)

        for s0 in range(0, S, q_chunk):
            s1 = min(s0 + q_chunk, S)
            qc = s1 - s0
            idx_c = topk_idxs[:, s0:s1, :]
            valid_c = idx_c >= 0
            safe_c = idx_c.clamp_min(0).to(torch.long)
            gathered = torch.gather(
                kv_compute,
                1,
                safe_c.reshape(B, -1).unsqueeze(-1).expand(-1, -1, D),
            ).reshape(B * qc, K, D)
            q_c = q[:, s0:s1].reshape(B * qc, H, D)
            scores = torch.bmm(q_c, gathered.transpose(1, 2)).float() * scale
            scores = scores.view(B, qc, H, K).masked_fill(
                ~valid_c.unsqueeze(2), float("-inf")
            )
            sinks = sinks_h.expand(B, qc, H, 1)
            probs = torch.softmax(torch.cat((scores, sinks), dim=-1), dim=-1)
            attn_probs = probs[..., :-1].to(compute_dtype).reshape(B * qc, H, K)
            out_c = torch.bmm(attn_probs, gathered).reshape(B, qc, H, D)
            out[:, s0:s1] = out_c.to(q.dtype)

        ctx.save_for_backward(q, kv, attn_sink, topk_idxs)
        ctx.sm_scale = scale
        ctx.q_chunk = int(q_chunk)
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Tensor | None, ...]:
        grad_out = grad_outputs[0]
        q, kv, attn_sink, topk_idxs = ctx.saved_tensors
        scale = float(ctx.sm_scale)
        q_chunk = int(ctx.q_chunk)

        B, S, H, D = q.shape
        S_kv = int(kv.shape[1])
        K = int(topk_idxs.shape[-1])
        compute_dtype = q.dtype
        kv_compute = kv.to(compute_dtype)
        sinks_h = attn_sink.float().view(1, 1, H, 1)

        dq = torch.empty_like(q) if ctx.needs_input_grad[0] else None
        dkv_fp32 = (
            torch.zeros((B, S_kv, D), dtype=torch.float32, device=kv.device)
            if ctx.needs_input_grad[1]
            else None
        )
        dkv_fp32_2d = dkv_fp32.view(B * S_kv, D) if dkv_fp32 is not None else None
        d_sink = (
            torch.zeros(H, dtype=torch.float32, device=attn_sink.device)
            if ctx.needs_input_grad[2]
            else None
        )
        batch_offsets = (
            torch.arange(B, device=kv.device, dtype=torch.long).view(B, 1, 1) * S_kv
        )

        for s0 in range(0, S, q_chunk):
            s1 = min(s0 + q_chunk, S)
            qc = s1 - s0
            idx_c = topk_idxs[:, s0:s1, :]
            valid_c = idx_c >= 0
            safe_c = idx_c.clamp_min(0).to(torch.long)
            gathered = torch.gather(
                kv_compute,
                1,
                safe_c.reshape(B, -1).unsqueeze(-1).expand(-1, -1, D),
            ).reshape(B * qc, K, D)
            q_c = q[:, s0:s1].reshape(B * qc, H, D)
            do_c = grad_out[:, s0:s1].to(compute_dtype).reshape(B * qc, H, D)

            scores = torch.bmm(q_c, gathered.transpose(1, 2)).float() * scale
            scores = scores.view(B, qc, H, K).masked_fill(
                ~valid_c.unsqueeze(2), float("-inf")
            )
            sinks = sinks_h.expand(B, qc, H, 1)
            probs = torch.softmax(torch.cat((scores, sinks), dim=-1), dim=-1)
            attn_probs_f = probs[..., :-1]
            sink_prob_f = probs[..., -1]

            d_probs = (
                torch.bmm(do_c, gathered.transpose(1, 2)).float().view(B, qc, H, K)
            )
            dot = (attn_probs_f * d_probs).sum(dim=-1, keepdim=True)
            d_scores = (attn_probs_f * (d_probs - dot) * scale).to(compute_dtype)
            d_scores_flat = d_scores.reshape(B * qc, H, K)

            if d_sink is not None:
                d_sink.add_(-(sink_prob_f * dot.squeeze(-1)).sum(dim=(0, 1)))
            if dq is not None:
                dq[:, s0:s1] = (
                    torch.bmm(d_scores_flat, gathered).reshape(B, qc, H, D).to(q.dtype)
                )
            if dkv_fp32_2d is not None:
                attn_probs_c = attn_probs_f.to(compute_dtype).reshape(B * qc, H, K)
                d_kv_c = (
                    torch.bmm(attn_probs_c.transpose(1, 2), do_c).float()
                    + torch.bmm(d_scores_flat.transpose(1, 2), q_c).float()
                )
                d_kv_c = d_kv_c.view(B, qc, K, D) * valid_c.unsqueeze(-1).float()
                flat_kv_idx = (safe_c + batch_offsets).reshape(-1)
                dkv_fp32_2d.index_add_(0, flat_kv_idx, d_kv_c.reshape(-1, D))

        dkv = dkv_fp32.to(kv.dtype) if dkv_fp32 is not None else None
        d_sink_out = d_sink.to(attn_sink.dtype) if d_sink is not None else None
        return dq, dkv, d_sink_out, None, None, None


def _resolve_sparse_attn_backend(
    device: torch.device,
    *,
    dtype: torch.dtype,
    head_dim: int,
    num_heads: int,
) -> Literal["cudnn", "tilelang"]:
    pref = dsv41_attn_backend()
    if (
        pref in ("auto", "cudnn")
        and dtype == torch.bfloat16
        and is_cudnn_sparse_attention_available(
            device, head_dim=head_dim, num_heads=num_heads
        )
    ):
        return "cudnn"
    return "tilelang"


def sparse_mqa_attention(
    q: Tensor,
    kv: Tensor,
    attn_sink: Tensor,
    topk_idxs: Tensor,
    sm_scale: float,
    *,
    plan: Dsv41SparseIndexPlan | None = None,
) -> Tensor:
    """Dispatch cuDNN DSA (`auto|cudnn`), TileLang (SM90/SM100), chunked Flash-MQA (SM120), or FP32 ref."""
    if kv.shape[1] == 0:
        return torch.zeros_like(q)
    backend = _resolve_sparse_attn_backend(
        q.device,
        dtype=q.dtype,
        head_dim=int(q.shape[-1]),
        num_heads=int(q.shape[2]),
    )
    if backend == "cudnn":
        try:
            return cudnn_sparse_mqa_attention(
                q, kv, attn_sink, topk_idxs, sm_scale, plan=plan
            )
        except Exception:
            pass
    if (
        q.is_cuda
        and q.dtype == torch.bfloat16
        and _tilelang_sparse_mqa_supported(q.device)
    ):  # pragma: no cover
        try:
            from art.megatron.dsv4.kernel.tilelang_sparse_mla import (
                sparse_attn_tilelang,
            )

            idxs_i32 = (
                plan.topk_idxs
                if (plan is not None and plan.topk_idxs.dtype == torch.int32)
                else topk_idxs.to(torch.int32)
            )
            return sparse_attn_tilelang(
                q,
                kv,
                attn_sink.float(),
                idxs_i32,
                sm_scale=sm_scale,
                fast_64h_bwd=dsv41_tilelang_64h_bwd_enabled(),
            ).to(q.dtype)
        except Exception:
            pass
    if q.is_cuda or int(q.shape[1]) > _CHUNKED_SPARSE_MQA_Q_CHUNK:
        out = _ChunkedSparseMqaFn.apply(
            q, kv, attn_sink, topk_idxs, float(sm_scale), _CHUNKED_SPARSE_MQA_Q_CHUNK
        )
        assert isinstance(out, Tensor)
        return out
    return _sparse_attn_reference(q, kv, attn_sink, topk_idxs, sm_scale)


@dataclass(frozen=True)
class Dsv41CompactVisibility:
    """O(S) packed/prefix-tree visibility representation (zero O(S^2) materialization)."""

    q_group_idx: Tensor  # [B, S_q] int64
    q_pos: Tensor  # [B, S_q] int64
    q_valid: Tensor  # [B, S_q] bool
    comp_group_idx: Tensor  # [B, S_c] int64
    comp_end_pos: Tensor  # [B, S_c] int64
    comp_valid: Tensor  # [B, S_c] bool
    group_visible: Tensor  # [B, G, G] bool

    def slice_mask(self, s0: int, s1: int, device: torch.device) -> Tensor:
        qg = _to_device_if_needed(self.q_group_idx[:, s0:s1], device)
        qp = _to_device_if_needed(self.q_pos[:, s0:s1], device)
        qv = _to_device_if_needed(self.q_valid[:, s0:s1], device)
        cg = _to_device_if_needed(self.comp_group_idx, device)
        ce = _to_device_if_needed(self.comp_end_pos, device)
        cv = _to_device_if_needed(self.comp_valid, device)
        gv = _to_device_if_needed(self.group_visible, device)
        B = int(qg.shape[0])
        b_idx = torch.arange(B, device=device).view(B, 1, 1)
        anc_ok = gv[b_idx, qg.unsqueeze(-1), cg.unsqueeze(1)]
        pos_ok = ce.unsqueeze(1) <= qp.unsqueeze(-1)
        return anc_ok & pos_ok & qv.unsqueeze(-1) & cv.unsqueeze(1)


@dataclass(frozen=True)
class Dsv41RatioLayout:
    """Prefix-tree / packed compression layout for a single compression ratio (`1` or `2`)."""

    ratio: int
    pair_indices: Tensor  # [B, S_c, ratio] int64 physical token indices
    comp_start_pos: Tensor  # [B, S_c] int64 logical start position for RoPE
    visible_mask: Tensor | None = None  # [B, S, S_c] bool (small S only)
    compact_visibility: Dsv41CompactVisibility | None = None
    max_comp_pos: int | None = None  # precomputed on CPU for zero D2H sync


@dataclass(frozen=True)
class Dsv41PrefixTreeState:
    """Packed / prefix-tree metadata ensuring zero cross-sequence leakage."""

    position_ids: Tensor  # [B, S_q] int64 logical token positions (local when CP > 1)
    group_ids: Tensor  # [B, S_global] int64 segment ids
    parent_ids: Tensor  # [B, S_global] int64 parent segment ids (-1 for root)
    swa_indices: (
        Tensor  # [B, S_q, W] int32 exact SWA-128 physical key indices (-1 masked)
    )
    ratio_layouts: dict[int, Dsv41RatioLayout]
    is_single_causal_chain: bool = False
    local_valid_mask: Tensor | None = None  # [S_q] bool (True for non-padding rows)
    all_q_valid: bool | None = None  # precomputed on CPU for zero D2H sync
    valid_query_rows: Tensor | None = None  # [N_valid] int64 on device (if padded)
    num_valid_q_rows: int | None = None  # host int count of nonempty query rows


def build_dsv41_cp_info_from_layout_index(
    *,
    token_layout_index: Any,
    cp_rank: int,
    cp_size: int,
    cp_group: Any,
    global_seq_len: int,
    local_seq_len: int,
    device: torch.device | None = None,
) -> Dsv41ContextParallelInfo:
    """Build exact general-layout CP metadata from ART's `TokenLayoutIndex`.

    Handles arbitrary contiguous, 2-slab zigzag, packed prefix-tree, padded,
    and uneven per-rank causal-ramp token counts (padding to `max_local_len`
    across ranks before `all_gather`).
    """
    ranges_by_rank = token_layout_index.ownership_ranges_by_rank
    max_rank_end = int(local_seq_len)
    max_global_end = int(global_seq_len)
    for rank in range(int(cp_size)):
        for g_start, g_end, l_start in ranges_by_rank[rank]:
            end_l = int(l_start) + max(0, int(g_end) - int(g_start))
            if end_l > max_rank_end:
                max_rank_end = end_l
            if int(g_end) > max_global_end:
                max_global_end = int(g_end)
    global_seq_len = max_global_end
    if getattr(token_layout_index, "token_counts_by_rank", None):
        max_rank_end = max(
            max_rank_end,
            max(int(c) for c in token_layout_index.token_counts_by_rank),
        )
    # Use a uniform `gather_seq_len` shared across ALL CP ranks for `all_gather`.
    # If `local_seq_len` exceeds `max_rank_end` due to per-rank padding, synchronize
    # via `all_reduce(MAX)` when `cp_group` is live.
    gather_seq_len = max_rank_end
    if cp_group is not None and int(cp_size) > 1 and dist.is_initialized():
        len_dev = device if device is not None else torch.device("cpu")
        t_len = torch.tensor([gather_seq_len], dtype=torch.long, device=len_dev)
        dist.all_reduce(t_len, op=dist.ReduceOp.MAX, group=cp_group)
        gather_seq_len = int(t_len.item())

    local_to_global_all = torch.full(
        (int(cp_size), gather_seq_len), -1, dtype=torch.long
    )
    global_to_gathered = torch.zeros(int(global_seq_len), dtype=torch.long)
    for rank in range(int(cp_size)):
        for g_start, g_end, l_start in ranges_by_rank[rank]:
            length = int(g_end) - int(g_start)
            if length <= 0:
                continue
            g_range = torch.arange(int(g_start), int(g_end), dtype=torch.long)
            l_range = torch.arange(
                int(l_start), int(l_start) + length, dtype=torch.long
            )
            local_to_global_all[rank, l_range] = g_range
            global_to_gathered[g_range] = rank * gather_seq_len + l_range
    my_l2g = local_to_global_all[int(cp_rank), : int(local_seq_len)].contiguous()
    my_valid = my_l2g >= 0
    all_local_valid = bool(my_valid.all().item())
    dev = device if device is not None else torch.device("cpu")
    local_start = (
        int(my_l2g[0].item()) if int(local_seq_len) > 0 and bool(my_valid[0]) else 0
    )
    return Dsv41ContextParallelInfo(
        cp_rank=int(cp_rank),
        cp_size=int(cp_size),
        cp_group=cp_group,
        global_seq_len=int(global_seq_len),
        local_start=local_start,
        local_len=int(local_seq_len),
        gather_seq_len=int(gather_seq_len),
        local_to_global=my_l2g.to(dev),
        global_to_gathered=global_to_gathered.to(dev),
        local_valid_mask=my_valid.to(dev),
        all_local_valid=all_local_valid,
        local_to_global_cpu=my_l2g,
    )


def build_dsv41_prefix_tree_state(
    *,
    position_ids: Tensor,
    group_ids: Tensor,
    parent_ids: Tensor,
    sliding_window: int = 128,
    ratios: tuple[int, ...] = (1, 2),
    device: torch.device | None = None,
    cp_info: Dsv41ContextParallelInfo | None = None,
) -> Dsv41PrefixTreeState:
    """Build exact ratio `(1, 2)` compression layouts and SWA-128 window indices.

    Guarantees ZERO cross-sequence leakage for arbitrary packed sequences and
    prefix trees, and scales in O(S) memory/time up to 262K+ tokens on CP=1..8
    (both contiguous and 2-slab zigzag CP layouts).
    """
    dev = device if device is not None else position_ids.device
    pos = position_ids.detach().cpu().to(torch.long)
    grp = group_ids.detach().cpu().to(torch.long)
    par = parent_ids.detach().cpu().to(torch.long)
    if pos.ndim == 1:
        pos = pos.unsqueeze(0)
    if grp.ndim == 1:
        grp = grp.unsqueeze(0)
    if par.ndim == 1:
        par = par.unsqueeze(0)
    B, S = pos.shape

    use_cp_map = (
        cp_info is not None
        and cp_info.cp_size > 1
        and (
            cp_info.local_to_global_cpu is not None
            or cp_info.local_to_global is not None
        )
    )
    if use_cp_map:
        assert cp_info is not None
        if cp_info.local_to_global_cpu is not None:
            my_l2g_cpu = cp_info.local_to_global_cpu.to(torch.long)
        else:
            assert cp_info.local_to_global is not None
            my_l2g_cpu = cp_info.local_to_global.detach().cpu().to(torch.long)
        my_valid_cpu = my_l2g_cpu >= 0
        S_q = int(my_l2g_cpu.shape[0])
    else:
        my_l2g_cpu = torch.arange(S, dtype=torch.long)
        my_valid_cpu = torch.ones(S, dtype=torch.bool)
        S_q = S

    # Parse through ART's canonical prefix-tree parser (single source of truth for
    # self-parent roots, contiguous group runs, and padding tail validation).
    rows = parse_prefix_tree(group_ids=grp, parent_ids=par)

    # O(S) fast path for unbranched single causal sequence (e.g. 262K stress,
    # parity captures, single-rollout microbatches). Avoids any O(S^2) mask or
    # Python loop over S while preserving small-S CP=1 unit-test dense layouts.
    expected_pos = torch.arange(S, dtype=torch.long)
    is_single_chain = bool(
        torch.all(pos == expected_pos.unsqueeze(0)).item()
        and all(row.valid_tokens == S and len(row.segments) == 1 for row in rows)
    )
    if is_single_chain and (use_cp_map or S > 2048):
        local_pos = my_l2g_cpu.clamp_min(0).unsqueeze(0).expand(B, -1).contiguous()
        deltas = torch.arange(sliding_window - 1, -1, -1, dtype=torch.long)
        cand = my_l2g_cpu.unsqueeze(-1) - deltas.unsqueeze(0)
        valid_w = (my_l2g_cpu.unsqueeze(-1) >= 0) & (cand >= 0)
        swa_local = (
            torch.where(valid_w, cand, torch.full_like(cand, -1))
            .to(torch.int32)
            .unsqueeze(0)
            .expand(B, -1, -1)
            .contiguous()
        )
        all_q_valid = bool(my_valid_cpu.all().item())
        if all_q_valid:
            valid_rows_dev: Tensor | None = None
            num_valid_q_rows = B * S_q
        else:
            q_valid_flat = my_valid_cpu.unsqueeze(0).expand(B, -1).reshape(-1)
            valid_rows_cpu = (
                torch.nonzero(q_valid_flat, as_tuple=False).flatten().to(torch.int64)
            )
            num_valid_q_rows = int(valid_rows_cpu.numel())
            valid_rows_dev = valid_rows_cpu.to(dev)
        return Dsv41PrefixTreeState(
            position_ids=local_pos.to(dev),
            group_ids=grp.to(dev),
            parent_ids=par.to(dev),
            swa_indices=swa_local.to(dev),
            ratio_layouts={},
            is_single_causal_chain=True,
            local_valid_mask=my_valid_cpu.to(dev),
            all_q_valid=all_q_valid,
            valid_query_rows=valid_rows_dev,
            num_valid_q_rows=num_valid_q_rows,
        )

    swa_all = torch.full((B, S_q, sliding_window), -1, dtype=torch.int32)
    per_ratio_pairs: dict[int, list[Tensor]] = {r: [] for r in ratios}
    per_ratio_start: dict[int, list[Tensor]] = {r: [] for r in ratios}
    per_ratio_end: dict[int, list[Tensor]] = {r: [] for r in ratios}
    per_ratio_comp_gidx: dict[int, list[Tensor]] = {r: [] for r in ratios}
    q_gidx_rows: list[Tensor] = []
    q_pos_rows: list[Tensor] = []
    q_valid_rows: list[Tensor] = []
    group_vis_rows: list[Tensor] = []

    materialize_dense = (not use_cp_map) and (S * S <= 4_194_304)
    l2g_clamped = my_l2g_cpu.clamp_min(0)
    neg_ones_q = torch.full((S_q,), -1, dtype=torch.long)

    for b, row in enumerate(rows):
        seg_to_idx = {seg.group_id: idx for idx, seg in enumerate(row.segments)}
        G = max(len(row.segments), 1)
        gv_b = torch.zeros((G, G), dtype=torch.bool)
        tok_seg_idx = torch.zeros(S, dtype=torch.long)
        for seg_idx, seg in enumerate(row.segments):
            gv_b[seg_idx, seg_idx] = True
            tok_seg_idx[seg.start : seg.end] = seg_idx
            for anc_gid in seg.ancestors:
                gv_b[seg_idx, seg_to_idx[anc_gid]] = True
        group_vis_rows.append(gv_b)

        step1 = prefix_tree_row_predecessors(row, seq_len=S)

        # Vectorized SWA-128 window indices [S_q, W] in O(sliding_window) tensor steps
        # (zero O(S_q * W) Python loop even on 262K packed/padded batches).
        valid_q = (my_l2g_cpu >= 0) & (my_l2g_cpu < row.valid_tokens)
        q_valid_rows.append(valid_q)
        q_gidx_rows.append(
            torch.where(valid_q, tok_seg_idx.index_select(0, l2g_clamped), 0)
        )
        q_pos_rows.append(torch.where(valid_q, pos[b].index_select(0, l2g_clamped), 0))

        cur = torch.where(valid_q, my_l2g_cpu, neg_ones_q)
        for col in range(sliding_window - 1, -1, -1):
            swa_all[b, :, col] = cur.to(torch.int32)
            if col > 0:
                has_cur = cur >= 0
                next_cur = step1.index_select(0, cur.clamp_min(0))
                cur = torch.where(has_cur, next_cur, neg_ones_q)

        # Vectorized global compression pairs & metadata for each ratio.
        v_len = int(row.valid_tokens)
        for r in ratios:
            if r == 1:
                pairs_b = torch.arange(v_len, dtype=torch.long).unsqueeze(-1)
                starts_b = pos[b, :v_len]
                ends_b = pos[b, :v_len]
                comp_gidx_b = tok_seg_idx[:v_len]
            elif r == 2:
                if v_len == 0:
                    pairs_b = torch.empty((0, 2), dtype=torch.long)
                    starts_b = torch.empty((0,), dtype=torch.long)
                    ends_b = torch.empty((0,), dtype=torch.long)
                    comp_gidx_b = torch.empty((0,), dtype=torch.long)
                else:
                    t_valid = torch.arange(v_len, dtype=torch.long)
                    p_valid = pos[b, :v_len]
                    prev_valid = step1[:v_len]
                    prev_pos = pos[b].index_select(0, prev_valid.clamp_min(0))
                    is_pair = (
                        ((p_valid % 2) == 1)
                        & (prev_valid >= 0)
                        & (prev_pos == (p_valid - 1))
                    )
                    t_sel = t_valid[is_pair]
                    prev_sel = prev_valid[is_pair]
                    pairs_b = torch.stack((prev_sel, t_sel), dim=-1)
                    ends_b = p_valid[is_pair]
                    starts_b = ends_b - 1
                    comp_gidx_b = tok_seg_idx[t_sel]
            else:
                raise ValueError(f"Unsupported compression ratio {r}; expected 1 or 2")

            per_ratio_pairs[r].append(pairs_b)
            per_ratio_start[r].append(starts_b)
            per_ratio_end[r].append(ends_b)
            per_ratio_comp_gidx[r].append(comp_gidx_b)

    max_G = max(int(gv.shape[0]) for gv in group_vis_rows)
    gv_t = torch.zeros((B, max_G, max_G), dtype=torch.bool)
    for b, gv_b in enumerate(group_vis_rows):
        g_b = int(gv_b.shape[0])
        gv_t[b, :g_b, :g_b] = gv_b
    q_gidx_t = torch.stack(q_gidx_rows, dim=0)
    q_pos_t = torch.stack(q_pos_rows, dim=0)
    q_valid_t = torch.stack(q_valid_rows, dim=0)

    ratio_layouts: dict[int, Dsv41RatioLayout] = {}
    for r in ratios:
        max_sc = max((int(p.shape[0]) for p in per_ratio_pairs[r]), default=0)
        pair_t = torch.zeros((B, max_sc, r), dtype=torch.long)
        start_t = torch.zeros((B, max_sc), dtype=torch.long)
        end_t = torch.zeros((B, max_sc), dtype=torch.long)
        cgidx_t = torch.zeros((B, max_sc), dtype=torch.long)
        cvalid_t = torch.zeros((B, max_sc), dtype=torch.bool)
        for b in range(B):
            sc = int(per_ratio_pairs[r][b].shape[0])
            if sc > 0:
                pair_t[b, :sc] = per_ratio_pairs[r][b]
                start_t[b, :sc] = per_ratio_start[r][b]
                end_t[b, :sc] = per_ratio_end[r][b]
                cgidx_t[b, :sc] = per_ratio_comp_gidx[r][b]
                cvalid_t[b, :sc] = True
        compact_vis = Dsv41CompactVisibility(
            q_group_idx=q_gidx_t.to(dev),
            q_pos=q_pos_t.to(dev),
            q_valid=q_valid_t.to(dev),
            comp_group_idx=cgidx_t.to(dev),
            comp_end_pos=end_t.to(dev),
            comp_valid=cvalid_t.to(dev),
            group_visible=gv_t.to(dev),
        )
        vis_t: Tensor | None = (
            compact_vis.slice_mask(0, S_q, dev) if materialize_dense else None
        )
        max_comp_pos = int(start_t.max().item()) if max_sc > 0 else -1
        ratio_layouts[r] = Dsv41RatioLayout(
            ratio=r,
            pair_indices=pair_t.to(dev),
            comp_start_pos=start_t.to(dev),
            visible_mask=vis_t,
            compact_visibility=compact_vis,
            max_comp_pos=max_comp_pos,
        )

    q_valid_flat = q_valid_t.reshape(-1)
    all_q_valid = bool(q_valid_flat.all().item())
    if all_q_valid:
        valid_query_rows: Tensor | None = None
        num_valid_q_rows = int(q_valid_flat.numel())
    else:
        valid_rows_cpu = (
            torch.nonzero(q_valid_flat, as_tuple=False).flatten().to(torch.int64)
        )
        num_valid_q_rows = int(valid_rows_cpu.numel())
        valid_query_rows = valid_rows_cpu.to(dev)

    return Dsv41PrefixTreeState(
        position_ids=q_pos_t.to(dev),
        group_ids=grp.to(dev),
        parent_ids=par.to(dev),
        swa_indices=swa_all.to(dev),
        ratio_layouts=ratio_layouts,
        is_single_causal_chain=False,
        local_valid_mask=my_valid_cpu.to(dev),
        all_q_valid=all_q_valid,
        valid_query_rows=valid_query_rows,
        num_valid_q_rows=num_valid_q_rows,
    )


@dataclass
class Dsv41ContextParallelInfo:
    """Context Parallelism metadata (contiguous or general TokenLayoutIndex)."""

    cp_rank: int = 0
    cp_size: int = 1
    cp_group: Any = None
    global_seq_len: int = 0
    local_start: int = 0
    local_len: int = 0
    gather_seq_len: int = 0
    local_to_global: Tensor | None = None  # [S_local] int64 (-1 for padding)
    global_to_gathered: Tensor | None = None  # [S_global] int64
    local_valid_mask: Tensor | None = None  # [S_local] bool
    all_local_valid: bool | None = None  # precomputed on CPU for zero D2H sync
    local_to_global_cpu: Tensor | None = None  # CPU copy avoiding D2H `.cpu()`


@dataclass
class Dsv41SharedContext:
    """Per-forward detached non-differentiable context shared across layers.

    IMPORTANT: Differentiable cross-layer tensors (`hidden_states`, `pre_mix`,
    `compress_kv`) are NEVER stored here: they are carried explicitly through
    checkpointed `TransformerLayer` boundaries so `full/uniform/1` recompute
    preserves exact gradients back into Layers `0..19`!

    This context holds ONLY non-differentiable / frozen metadata:
      - `index_k`: detached `[B, S_c, 128]` produced at KV-source layers `[2, 8, 14, 20]`
      - `candidates`: bool/int32 `[B, S_local, ...]` produced at layer 20, shared with `24, 28, 32, 36`
      - `topk_idxs_by_source`: cached int32 `[B, S_local, 512]` per index-source layer
      - `sparse_plan_by_source`: cached `Dsv41SparseIndexPlan` per selection lineage (`-1`, `2, 8, 14, 20, 24, 28, 32, 36`)
      - `engram_hashes`: pre-computed `{layer_id: LongTensor[B, S_local, 24]}`
      - `engram_mask`: optional Stage 2 VL bool `[B, S_local]` mask
      - `prefix_tree`: optional `Dsv41PrefixTreeState` for packed varlen / prefix-tree runs
      - `cp_info`: optional `Dsv41ContextParallelInfo` for `CP > 1`
      - `prefetch_manager`: optional `EngramPrefetchManager` for async 1-layer-ahead prefetch
    """

    index_k_by_source: dict[int, Tensor] = field(default_factory=dict)
    candidates: Tensor | None = None
    topk_idxs_by_source: dict[int, Tensor] = field(default_factory=dict)
    sparse_plan_by_source: dict[int, Dsv41SparseIndexPlan] = field(default_factory=dict)
    engram_hashes: dict[int, Tensor] = field(default_factory=dict)
    engram_mask: Tensor | None = None
    prefix_tree: Dsv41PrefixTreeState | None = None
    cp_info: Dsv41ContextParallelInfo | None = None
    prefetch_manager: EngramPrefetchManager | None = None
    fake_quant: bool | None = None
    # RoPE inv_freq caches keyed by (ratio > 0, device).
    _inv_freq_cache: dict[tuple[bool, torch.device], Tensor] = field(
        default_factory=dict
    )
    # Per-forward hoisted caches (computed once, reused across all 40 layers + AC recompute).
    _q_positions_cache: dict[tuple[int, int, int, int, torch.device], Tensor] = field(
        default_factory=dict
    )
    _q_cos_sin_cache: dict[
        tuple[bool, int, int, int, int, torch.device], tuple[Tensor, Tensor]
    ] = field(default_factory=dict)
    _win_idxs_cache: dict[tuple[int, int, int, int, int, torch.device], Tensor] = field(
        default_factory=dict
    )
    _ratio_num_blocks_cache: dict[tuple[int, int, int, torch.device], int] = field(
        default_factory=dict
    )
    _topk_meta_by_source: dict[int, tuple[int, int, int, int, torch.device]] = field(
        default_factory=dict
    )


class _SwaHaloExchangeFn(torch.autograd.Function):
    """Exchange `W` left-halo post-RoPE `kv_window` tokens across contiguous CP ranks.

    Forward:
      - Rank `r < cp_size - 1` sends `kv[:, -W:, :]` to rank `r + 1`.
      - Rank `r > 0` receives `halo [B, W, D]` from rank `r - 1` and prepends it.
    Backward:
      - Rank `r > 0` sends `grad_halo` back to rank `r - 1`.
      - Rank `r < cp_size - 1` receives `grad_from_next` and adds it to `grad[:, -W:, :]`.
    """

    @staticmethod
    def forward(
        ctx: Any,
        kv_local: Tensor,
        halo_len: int,
        cp_rank: int,
        cp_size: int,
        cp_group: Any,
    ) -> Tensor:
        B, S_local, D = kv_local.shape
        W = min(int(halo_len), S_local)
        ctx.halo_len = W
        ctx.cp_rank = cp_rank
        ctx.cp_size = cp_size
        ctx.cp_group = cp_group
        if cp_size <= 1 or cp_group is None or W == 0:
            ctx.has_halo = False
            return kv_local

        ops: list[Any] = []
        send_buf: Tensor | None = None
        recv_buf: Tensor | None = None
        if cp_rank < cp_size - 1:
            send_buf = kv_local[:, -W:, :].contiguous()
            ops.append(
                dist.P2POp(
                    dist.isend,
                    send_buf,
                    dist.get_global_rank(cp_group, cp_rank + 1),
                    group=cp_group,
                )
            )
        if cp_rank > 0:
            recv_buf = torch.empty(
                (B, W, D), dtype=kv_local.dtype, device=kv_local.device
            )
            ops.append(
                dist.P2POp(
                    dist.irecv,
                    recv_buf,
                    dist.get_global_rank(cp_group, cp_rank - 1),
                    group=cp_group,
                )
            )
        if ops:
            for req in dist.batch_isend_irecv(ops):
                req.wait()
        if recv_buf is not None:
            ctx.has_halo = True
            return torch.cat((recv_buf, kv_local), dim=1)
        ctx.has_halo = False
        return kv_local

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Tensor | None, ...]:
        grad_cat = grad_outputs[0]
        W = ctx.halo_len
        cp_rank = ctx.cp_rank
        cp_size = ctx.cp_size
        cp_group = ctx.cp_group
        if cp_size <= 1 or cp_group is None or W == 0:
            return grad_cat, None, None, None, None

        if ctx.has_halo:
            grad_halo = grad_cat[:, :W, :].contiguous()
            grad_local = grad_cat[:, W:, :].clone()
        else:
            grad_halo = None
            grad_local = grad_cat.clone()

        ops: list[Any] = []
        recv_grad: Tensor | None = None
        if cp_rank > 0 and grad_halo is not None:
            ops.append(
                dist.P2POp(
                    dist.isend,
                    grad_halo,
                    dist.get_global_rank(cp_group, cp_rank - 1),
                    group=cp_group,
                )
            )
        if cp_rank < cp_size - 1:
            recv_grad = torch.empty_like(grad_local[:, -W:, :])
            ops.append(
                dist.P2POp(
                    dist.irecv,
                    recv_grad,
                    dist.get_global_rank(cp_group, cp_rank + 1),
                    group=cp_group,
                )
            )
        if ops:
            for req in dist.batch_isend_irecv(ops):
                req.wait()
        if recv_grad is not None:
            grad_local[:, -W:, :].add_(recv_grad)
        return grad_local, None, None, None, None


class _CompressKvAllGatherFn(torch.autograd.Function):
    """All-gather `compress_kv` at the 4 KV-source layers; `reduce_scatter` in backward."""

    @staticmethod
    def forward(
        ctx: Any,
        local_kv: Tensor,
        cp_rank: int,
        cp_size: int,
        cp_group: Any,
    ) -> Tensor:
        ctx.cp_rank = cp_rank
        ctx.cp_size = cp_size
        ctx.cp_group = cp_group
        if cp_size <= 1 or cp_group is None:
            return local_kv
        chunks = [torch.empty_like(local_kv) for _ in range(cp_size)]
        dist.all_gather(chunks, local_kv.contiguous(), group=cp_group)
        return torch.cat(chunks, dim=1)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Tensor | None, ...]:
        grad_global = grad_outputs[0]
        cp_size = ctx.cp_size
        cp_group = ctx.cp_group
        if cp_size <= 1 or cp_group is None:
            return grad_global, None, None, None
        chunks = [c.contiguous() for c in grad_global.chunk(cp_size, dim=1)]
        grad_local = torch.empty_like(chunks[0])
        dist.reduce_scatter(grad_local, chunks, op=dist.ReduceOp.SUM, group=cp_group)
        return grad_local, None, None, None


def exchange_swa_left_halo(
    kv_local: Tensor,
    *,
    sliding_window: int,
    cp_info: Dsv41ContextParallelInfo | None,
) -> tuple[Tensor, int]:
    """Return `(kv_with_halo, halo_len)` for SWA-128 on this CP rank."""
    if cp_info is None or cp_info.cp_size <= 1 or cp_info.cp_group is None:
        return kv_local, 0
    W = min(int(sliding_window), int(kv_local.shape[1]))
    kv_cat = cast(
        Tensor,
        _SwaHaloExchangeFn.apply(
            kv_local, W, cp_info.cp_rank, cp_info.cp_size, cp_info.cp_group
        ),
    )
    halo_len = W if cp_info.cp_rank > 0 else 0
    return kv_cat, halo_len


def all_gather_compress_kv(
    local_kv: Tensor,
    *,
    cp_info: Dsv41ContextParallelInfo | None,
) -> Tensor:
    """All-gather `compress_kv` across CP ranks (with `reduce_scatter` in backward)."""
    if cp_info is None or cp_info.cp_size <= 1 or cp_info.cp_group is None:
        return local_kv
    return cast(
        Tensor,
        _CompressKvAllGatherFn.apply(
            local_kv, cp_info.cp_rank, cp_info.cp_size, cp_info.cp_group
        ),
    )


class _AllGatherToGlobalFn(torch.autograd.Function):
    """Differentiable general-CP all-gather + reorder to global token order `[B, S_global, ...]`."""

    @staticmethod
    def forward(
        ctx: Any,
        local_tensor: Tensor,
        cp_size: int,
        cp_group: Any,
        gather_seq_len: int,
        global_to_gathered: Tensor,
        local_to_global: Tensor,
        local_valid_mask: Tensor,
        all_local_valid: bool | None = None,
    ) -> Tensor:
        ctx.cp_size = cp_size
        ctx.cp_group = cp_group
        ctx.all_local_valid = all_local_valid
        ctx.save_for_backward(local_to_global, local_valid_mask)
        if cp_size <= 1 or cp_group is None:
            return local_tensor
        send_t = local_tensor.contiguous()
        cur_len = int(send_t.shape[1])
        target_len = int(gather_seq_len) if int(gather_seq_len) > 0 else cur_len
        if cur_len < target_len:
            pad_shape = (send_t.shape[0], target_len - cur_len, *send_t.shape[2:])
            send_t = torch.cat((send_t, send_t.new_zeros(pad_shape)), dim=1)
        chunks = [torch.empty_like(send_t) for _ in range(cp_size)]
        dist.all_gather(chunks, send_t, group=cp_group)
        gathered = torch.cat(chunks, dim=1)
        g2g = (
            global_to_gathered
            if (
                global_to_gathered.device == gathered.device
                and global_to_gathered.dtype == torch.long
            )
            else global_to_gathered.to(device=gathered.device, dtype=torch.long)
        )
        return gathered.index_select(1, g2g)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Tensor | None, ...]:
        grad_global = grad_outputs[0]
        cp_size = ctx.cp_size
        cp_group = ctx.cp_group
        local_to_global, local_valid_mask = ctx.saved_tensors
        if cp_size <= 1 or cp_group is None:
            return grad_global, None, None, None, None, None, None, None
        grad_sum = grad_global.clone()
        dist.all_reduce(grad_sum, op=dist.ReduceOp.SUM, group=cp_group)
        l2g = (
            local_to_global
            if (
                local_to_global.device == grad_sum.device
                and local_to_global.dtype == torch.long
            )
            else local_to_global.to(device=grad_sum.device, dtype=torch.long)
        )
        valid = _to_device_if_needed(local_valid_mask, grad_sum.device)
        grad_local = grad_sum.index_select(1, l2g.clamp_min(0))
        if dsv41_zero_d2h_sync_enabled():
            # Zero per-layer D2H sync: skip mask only when precomputed host flag
            # guarantees all tokens are valid; otherwise mask directly on device.
            if ctx.all_local_valid is not True:
                view_shape = [1, int(valid.shape[0])] + [1] * (grad_local.ndim - 2)
                grad_local = grad_local * valid.view(*view_shape).to(grad_local.dtype)
        elif not bool(valid.all().item()):
            view_shape = [1, int(valid.shape[0])] + [1] * (grad_local.ndim - 2)
            grad_local = grad_local * valid.view(*view_shape).to(grad_local.dtype)
        return grad_local, None, None, None, None, None, None, None


def all_gather_to_global(
    local_tensor: Tensor,
    *,
    cp_info: Dsv41ContextParallelInfo | None,
) -> Tensor:
    """Differentiable all-gather & reorder `[B, S_local, ...]` -> `[B, S_global, ...]`."""
    if (
        cp_info is None
        or cp_info.cp_size <= 1
        or cp_info.cp_group is None
        or cp_info.global_to_gathered is None
        or cp_info.local_to_global is None
        or cp_info.local_valid_mask is None
    ):
        return local_tensor
    return cast(
        Tensor,
        _AllGatherToGlobalFn.apply(
            local_tensor,
            cp_info.cp_size,
            cp_info.cp_group,
            cp_info.gather_seq_len,
            cp_info.global_to_gathered,
            cp_info.local_to_global,
            cp_info.local_valid_mask,
            cp_info.all_local_valid,
        ),
    )


@torch.no_grad()
def all_gather_to_global_nograd(
    local_tensor: Tensor,
    *,
    cp_info: Dsv41ContextParallelInfo | None,
) -> Tensor:
    """Non-differentiable all-gather & reorder `[B, S_local, ...]` -> `[B, S_global, ...]`."""
    if (
        cp_info is None
        or cp_info.cp_size <= 1
        or cp_info.cp_group is None
        or cp_info.global_to_gathered is None
    ):
        return local_tensor
    send_t = local_tensor.contiguous()
    cur_len = int(send_t.shape[1])
    target_len = (
        int(cp_info.gather_seq_len) if int(cp_info.gather_seq_len) > 0 else cur_len
    )
    if cur_len < target_len:
        pad_shape = (send_t.shape[0], target_len - cur_len, *send_t.shape[2:])
        send_t = torch.cat((send_t, send_t.new_zeros(pad_shape)), dim=1)
    chunks = [torch.empty_like(send_t) for _ in range(cp_info.cp_size)]
    dist.all_gather(chunks, send_t, group=cp_info.cp_group)
    gathered = torch.cat(chunks, dim=1)
    g2g = cp_info.global_to_gathered.to(device=gathered.device, dtype=torch.long)
    return gathered.index_select(1, g2g)


class Dsv41Compressor(nn.Module):
    """CED KV compressor matching `dsv41_ref/inference/model.py:368-426`.

    - `ratio == 1` (Layer 20): BF16 `norm(wkv(x))`, NO `wgate`.
    - `ratio == 2` (Layers 2, 8, 14): FP32 `wkv(x)` & `wgate(x)` softmax pooling
      over 2-token groups -> cast back to BF16 -> `norm(...)`.
    - NO `ape` positional bias (removed in V4.1).
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        head_dim: int,
        compress_ratio: int,
        rms_norm_eps: float = 1e-20,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.dim = int(hidden_size)
        self.head_dim = int(head_dim)
        self.ratio = int(compress_ratio)
        self.rms_norm_eps = float(rms_norm_eps)
        w_dtype = torch.float32 if self.ratio > 1 else dtype
        self.wkv = nn.Linear(self.dim, self.head_dim, bias=False, dtype=w_dtype)
        if self.ratio > 1:
            wgate = nn.Linear(self.dim, self.head_dim, bias=False, dtype=torch.float32)
            setattr(self.wkv.weight, "_keep_fp32", True)
            setattr(wgate.weight, "_keep_fp32", True)
            self.wgate: nn.Linear | None = wgate
        else:
            self.wgate = None
        self.norm_weight = nn.Parameter(torch.ones(self.head_dim, dtype=dtype))

    def forward(
        self,
        x: Tensor,
        *,
        ratio_layout: Dsv41RatioLayout | None = None,
    ) -> Tensor:
        """Compress `[B, S, D]` -> pre-RoPE latent `[B, S_c, head_dim]`."""
        B, S, _ = x.shape
        out_dtype = x.dtype
        if self.ratio == 1:
            if ratio_layout is not None:
                # pair_indices: [B, S_c, 1]
                idx = ratio_layout.pair_indices.squeeze(-1)
                x_sel = torch.gather(
                    x, 1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1])
                )
                return _rms_norm_fp32(
                    self.wkv(x_sel), self.norm_weight, self.rms_norm_eps
                )
            return _rms_norm_fp32(self.wkv(x), self.norm_weight, self.rms_norm_eps)

        assert self.wgate is not None
        if ratio_layout is not None:
            # pair_indices: [B, S_c, ratio]
            S_c = int(ratio_layout.pair_indices.shape[1])
            if S_c == 0:
                return x.new_empty((B, 0, self.head_dim))
            x_f = x.float()
            kv_all = self.wkv(x_f)  # [B, S, head_dim] FP32
            score_all = self.wgate(x_f)  # [B, S, head_dim] FP32
            flat_idx = ratio_layout.pair_indices.reshape(B, S_c * self.ratio)
            kv_grp = torch.gather(
                kv_all, 1, flat_idx.unsqueeze(-1).expand(-1, -1, self.head_dim)
            ).reshape(B, S_c, self.ratio, self.head_dim)
            sc_grp = torch.gather(
                score_all, 1, flat_idx.unsqueeze(-1).expand(-1, -1, self.head_dim)
            ).reshape(B, S_c, self.ratio, self.head_dim)
            pooled = (kv_grp * sc_grp.softmax(dim=2)).sum(dim=2).to(out_dtype)
            return _rms_norm_fp32(pooled, self.norm_weight, self.rms_norm_eps)

        n_groups = S // self.ratio
        if n_groups == 0:
            return x.new_empty((B, 0, self.head_dim))
        used = n_groups * self.ratio
        x_f = x[:, :used, :].float()
        kv_f = self.wkv(x_f).unflatten(1, (n_groups, self.ratio))
        sc_f = self.wgate(x_f).unflatten(1, (n_groups, self.ratio))
        pooled = (kv_f * sc_f.softmax(dim=2)).sum(dim=2).to(out_dtype)
        return _rms_norm_fp32(pooled, self.norm_weight, self.rms_norm_eps)


class Dsv41Attention(nn.Module):
    """DeepSeek-V4.1-Flash CED + CSA2 Attention module.

    Supports both standalone `[B, S, D]` forward (via `forward_bsh`) and Megatron's
    `[S, B, D]` interface (`forward`). Returns `(output, compress_kv_out)` so the
    caller carries `compress_kv` explicitly across checkpointed layer boundaries!
    """

    def __init__(
        self,
        config: Dsv41Config,
        layer_id: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.dsv41_config = config
        self.layer_id = int(layer_id)
        self.dim = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.rope_dim = config.qk_rope_head_dim
        self.q_lora_rank = config.q_lora_rank
        self.o_lora_rank = config.o_lora_rank
        self.o_groups = config.o_groups
        self.heads_per_group = config.heads_per_o_group
        self.sliding_window = config.sliding_window
        self.rms_norm_eps = config.rms_norm_eps
        self.compress_ratio = config.compress_ratios[self.layer_id]
        self.kv_source_layer = config.kv_source_for_layer(self.layer_id)
        self.index_source_layer = config.index_source_for_layer(self.layer_id)
        self.owns_kv = self.layer_id in config.kv_source_layer_ids
        self.owns_index = self.layer_id in config.index_source_layer_ids
        self.softmax_scale = self.head_dim**-0.5

        # Query path (NO per-head Q RMSNorm after wq_b in V4.1!).
        self.wq_a = nn.Linear(self.dim, self.q_lora_rank, bias=False, dtype=dtype)
        self.q_norm_weight = nn.Parameter(torch.ones(self.q_lora_rank, dtype=dtype))
        self.wq_b = nn.Linear(
            self.q_lora_rank, self.n_heads * self.head_dim, bias=False, dtype=dtype
        )

        # Shared single-head SWA KV path.
        self.wkv = nn.Linear(self.dim, self.head_dim, bias=False, dtype=dtype)
        self.kv_norm_weight = nn.Parameter(torch.ones(self.head_dim, dtype=dtype))

        # Learnable FP32 attention sink per Q head.
        self.attn_sink = nn.Parameter(torch.zeros(self.n_heads, dtype=torch.float32))
        setattr(self.attn_sink, "_keep_fp32", True)

        # Grouped output projection: wo_a ([o_groups * o_lora_rank, heads_per_group * head_dim]) + wo_b.
        self.wo_a = nn.Linear(
            self.heads_per_group * self.head_dim,
            self.o_groups * self.o_lora_rank,
            bias=False,
            dtype=dtype,
        )
        self.wo_b = nn.Linear(
            self.o_groups * self.o_lora_rank,
            self.dim,
            bias=False,
            dtype=dtype,
        )

        # Optional CED compressor (layers 2, 8, 14, 20).
        self.compressor: Dsv41Compressor | None = (
            Dsv41Compressor(
                hidden_size=self.dim,
                head_dim=self.head_dim,
                compress_ratio=self.compress_ratio,
                rms_norm_eps=self.rms_norm_eps,
                dtype=dtype,
            )
            if self.owns_kv
            else None
        )

        # Optional two-level indexer (layers 2, 8, 14, 20, 24, 28, 32, 36).
        self.indexer: Dsv41Indexer | None = (
            Dsv41Indexer(
                layer_id=self.layer_id,
                hidden_size=self.dim,
                q_lora_rank=self.q_lora_rank,
                head_dim=self.head_dim,
                n_heads=config.index_n_heads,
                index_head_dim=config.index_head_dim,
                qk_rope_head_dim=self.rope_dim,
                index_topk=config.index_topk,
                owns_k=self.owns_kv,
                produces_candidates=(self.layer_id == config.candidate_source_layer_id),
                uses_candidates=config.uses_candidate_blocks(self.layer_id),
                candidate_topk_blocks=config.candidate_topk_blocks,
                candidate_block_size=config.candidate_block_size,
                rms_norm_eps=self.rms_norm_eps,
                dtype=dtype,
            )
            if self.owns_index
            else None
        )

        # Optional LoRA hook attributes attached by `dsv41/lora.py`.
        self.wq_a_lora: nn.Module | None = None
        self.wq_b_lora: nn.Module | None = None
        self.wkv_lora: nn.Module | None = None
        self.wo_a_lora: nn.Module | None = None
        self.wo_b_lora: nn.Module | None = None

    def _get_inv_freqs(
        self,
        device: torch.device,
        shared_ctx: Dsv41SharedContext,
    ) -> Tensor:
        is_compressed = self.compress_ratio > 0
        key = (is_compressed, device)
        cached = shared_ctx._inv_freq_cache.get(key)
        if cached is not None:
            return cached
        cfg = self.dsv41_config
        with _no_grad_disable_modes():
            if is_compressed:
                inv = compute_dsv41_inv_freqs(
                    rope_dim=self.rope_dim,
                    base=cfg.compress_rope_theta,
                    max_position_embeddings=cfg.max_position_embeddings,
                    original_seq_len=cfg.rope_original_max_position_embeddings,
                    rope_factor=cfg.rope_scaling_factor,
                    beta_fast=cfg.rope_beta_fast,
                    beta_slow=cfg.rope_beta_slow,
                    device=device,
                )
            else:
                inv = compute_dsv41_inv_freqs(
                    rope_dim=self.rope_dim,
                    base=cfg.rope_theta,
                    max_position_embeddings=cfg.max_position_embeddings,
                    original_seq_len=0,
                    rope_factor=1.0,
                    beta_fast=cfg.rope_beta_fast,
                    beta_slow=cfg.rope_beta_slow,
                    device=device,
                )
        shared_ctx._inv_freq_cache[key] = inv
        return inv

    def _build_swa_window_idxs(
        self,
        B: int,
        S_local: int,
        halo_len: int,
        local_start: int,
        device: torch.device,
        prefix_tree: Dsv41PrefixTreeState | None,
    ) -> Tensor:
        if prefix_tree is not None and halo_len == 0 and local_start == 0:
            swa = prefix_tree.swa_indices
            return (
                swa
                if (swa.device == device and swa.dtype == torch.int32)
                else swa.to(device=device, dtype=torch.int32)
            )
        # Contiguous sequence window: global query pos = local_start + t;
        # key at local index `halo_len + t - delta` corresponds to global pos `local_start + t - delta`.
        q_local = torch.arange(S_local, device=device, dtype=torch.int64).unsqueeze(-1)
        deltas = torch.arange(
            self.sliding_window - 1, -1, -1, device=device, dtype=torch.int64
        ).unsqueeze(0)
        global_k = local_start + q_local - deltas
        local_k = halo_len + q_local - deltas
        valid = (global_k >= 0) & (local_k >= 0)
        idxs = torch.where(valid, local_k, torch.full_like(local_k, -1)).to(torch.int32)
        return idxs.unsqueeze(0).expand(B, -1, -1)

    def _get_or_build_sparse_plan(
        self,
        *,
        plan_key: int,
        win_idxs: Tensor,
        comp_idxs: Tensor | None,
        key_count: int,
        win_kv_len: int,
        backend: Literal["cudnn", "tilelang"],
        B: int,
        S_local: int,
        device: torch.device,
        shared_ctx: Dsv41SharedContext,
    ) -> Dsv41SparseIndexPlan:
        cached = shared_ctx.sparse_plan_by_source.get(plan_key)
        if (
            cached is not None
            and cached.backend == backend
            and cached.batch_size == B
            and cached.q_seq_len == S_local
            and cached.key_count == key_count
            and cached.win_kv_len == win_kv_len
            and cached.device == device
        ):
            return cached
        plan = build_dsv41_sparse_index_plan(
            win_idxs,
            comp_idxs,
            key_count=key_count,
            win_kv_len=win_kv_len,
            backend=backend,
            prefix_tree=shared_ctx.prefix_tree,
        )
        shared_ctx.sparse_plan_by_source[plan_key] = plan
        return plan

    def _resolve_num_blocks_hint(
        self,
        *,
        ratio_layout: Dsv41RatioLayout,
        logical_comp_pos: Tensor,
        S_c: int,
        device: torch.device,
        shared_ctx: Dsv41SharedContext,
    ) -> int | None:
        if not dsv41_zero_d2h_sync_enabled():
            return None
        if ratio_layout.max_comp_pos is not None:
            if ratio_layout.max_comp_pos < 0:
                return 1
            return (
                (ratio_layout.max_comp_pos // self.compress_ratio)
                // self.dsv41_config.candidate_block_size
            ) + 1
        cache_key = (id(ratio_layout), self.compress_ratio, S_c, device)
        cached = shared_ctx._ratio_num_blocks_cache.get(cache_key)
        if cached is not None:
            return cached
        # Fallback if caller built `Dsv41RatioLayout` manually without `max_comp_pos`:
        # compute once and cache for the rest of the forward/recompute.
        num_blocks = (
            int(
                (logical_comp_pos // self.dsv41_config.candidate_block_size)
                .max()
                .item()
            )
            + 1
            if S_c > 0
            else 1
        )
        shared_ctx._ratio_num_blocks_cache[cache_key] = num_blocks
        return num_blocks

    def forward_bsh(
        self,
        x: Tensor,
        compress_kv_in: Tensor,
        shared_ctx: Dsv41SharedContext,
    ) -> tuple[Tensor, Tensor]:
        """Run CSA2 attention on `[B, S_local, D]`; returns `(out [B, S_local, D], compress_kv_out)`."""
        B, S_local, _ = x.shape
        device = x.device
        cp_info = shared_ctx.cp_info
        local_start = 0 if cp_info is None else cp_info.local_start
        prefix_tree = shared_ctx.prefix_tree
        use_fq = dsv41_fake_quant_enabled(shared_ctx.fake_quant)
        use_zero_sync = dsv41_zero_d2h_sync_enabled()
        use_shared_plan = dsv41_shared_csa2_plan_enabled()
        pt_id = id(prefix_tree) if prefix_tree is not None else 0

        inv_freqs = self._get_inv_freqs(device, shared_ctx)
        pos_cache_key = (pt_id, B, S_local, local_start, device)
        if use_zero_sync or use_shared_plan:
            q_positions = shared_ctx._q_positions_cache.get(pos_cache_key)
            if q_positions is None:
                with _no_grad_disable_modes():
                    if prefix_tree is not None:
                        q_positions = _to_device_if_needed(
                            prefix_tree.position_ids, device
                        )
                    else:
                        q_positions = (
                            torch.arange(
                                local_start, local_start + S_local, device=device
                            )
                            .unsqueeze(0)
                            .expand(B, -1)
                        )
                shared_ctx._q_positions_cache[pos_cache_key] = q_positions
            cos_sin_key = (
                self.compress_ratio > 0,
                pt_id,
                B,
                S_local,
                local_start,
                device,
            )
            cached_cs = shared_ctx._q_cos_sin_cache.get(cos_sin_key)
            if cached_cs is None:
                with _no_grad_disable_modes():
                    q_cos, q_sin = compute_dsv41_rope_cos_sin(q_positions, inv_freqs)
                shared_ctx._q_cos_sin_cache[cos_sin_key] = (q_cos, q_sin)
            else:
                q_cos, q_sin = cached_cs
        else:
            if prefix_tree is not None:
                q_positions = _to_device_if_needed(prefix_tree.position_ids, device)
            else:
                q_positions = (
                    torch.arange(local_start, local_start + S_local, device=device)
                    .unsqueeze(0)
                    .expand(B, -1)
                )
            q_cos, q_sin = compute_dsv41_rope_cos_sin(q_positions, inv_freqs)

        # Query projection + LoRA (NO per-head Q RMSNorm in V4.1!).
        qr_lin = self.wq_a(x)
        if self.wq_a_lora is not None:
            qr_lin = qr_lin + self.wq_a_lora(x)
        qr = _rms_norm_fp32(qr_lin, self.q_norm_weight, self.rms_norm_eps)
        q_flat = self.wq_b(qr)
        if self.wq_b_lora is not None:
            q_flat = q_flat + self.wq_b_lora(qr)
        q = q_flat.unflatten(-1, (self.n_heads, self.head_dim))
        q = apply_dsv41_partial_rope(q, q_cos, q_sin, rope_dim=self.rope_dim)

        # Local SWA KV projection + LoRA + RoPE.
        kv_lin = self.wkv(x)
        if self.wkv_lora is not None:
            kv_lin = kv_lin + self.wkv_lora(x)
        kv_win = _rms_norm_fp32(kv_lin, self.kv_norm_weight, self.rms_norm_eps)
        kv_win = apply_dsv41_partial_rope(kv_win, q_cos, q_sin, rope_dim=self.rope_dim)
        if use_fq:
            kv_win = ste_fp8_ue8m0_act_quant(kv_win, block_size=32)

        # CP SWA-128 window assembly:
        # - General TokenLayoutIndex CP (contiguous, 2-slab zigzag, packed, padded):
        #   differentiable all-gather to exact global order + exact `prefix_tree.swa_indices`.
        # - Legacy contiguous-only CP without layout index: left-halo P2P exchange.
        general_cp = (
            cp_info is not None
            and cp_info.cp_size > 1
            and cp_info.cp_group is not None
            and cp_info.global_to_gathered is not None
        )
        if general_cp:
            kv_win_with_halo = all_gather_to_global(kv_win, cp_info=cp_info)
            assert prefix_tree is not None
            swa = prefix_tree.swa_indices
            win_idxs = (
                swa
                if (swa.device == device and swa.dtype == torch.int32)
                else swa.to(device=device, dtype=torch.int32)
            )
        else:
            kv_win_with_halo, halo_len = exchange_swa_left_halo(
                kv_win, sliding_window=self.sliding_window, cp_info=cp_info
            )
            win_cache_key = (pt_id, B, S_local, halo_len, local_start, device)
            if use_zero_sync or use_shared_plan:
                cached_win = shared_ctx._win_idxs_cache.get(win_cache_key)
                if cached_win is None:
                    with _no_grad_disable_modes():
                        win_idxs = self._build_swa_window_idxs(
                            B, S_local, halo_len, local_start, device, prefix_tree
                        )
                    shared_ctx._win_idxs_cache[win_cache_key] = win_idxs
                else:
                    win_idxs = cached_win
            else:
                win_idxs = self._build_swa_window_idxs(
                    B, S_local, halo_len, local_start, device, prefix_tree
                )

        resolved_backend = _resolve_sparse_attn_backend(
            device,
            dtype=q.dtype,
            head_dim=self.head_dim,
            num_heads=self.n_heads,
        )

        # CED compression + 4-layer CP all-gather + Indexer.
        compress_kv_out = compress_kv_in
        sparse_plan: Dsv41SparseIndexPlan | None = None
        if self.compress_ratio == 0:
            kv_all = kv_win_with_halo
            if use_shared_plan:
                sparse_plan = self._get_or_build_sparse_plan(
                    plan_key=-1,
                    win_idxs=win_idxs,
                    comp_idxs=None,
                    key_count=int(kv_all.shape[1]),
                    win_kv_len=int(kv_all.shape[1]),
                    backend=resolved_backend,
                    B=B,
                    S_local=S_local,
                    device=device,
                    shared_ctx=shared_ctx,
                )
                topk_idxs = sparse_plan.topk_idxs
            else:
                topk_idxs = win_idxs
        else:
            ratio_layout = (
                prefix_tree.ratio_layouts.get(self.compress_ratio)
                if prefix_tree is not None and not prefix_tree.is_single_causal_chain
                else None
            )
            if self.owns_kv:
                assert self.compressor is not None
                assert self.indexer is not None
                cached_ik = (
                    shared_ctx.index_k_by_source.get(self.layer_id)
                    if use_shared_plan
                    else None
                )
                if general_cp:
                    if self.compress_ratio == 1:
                        latent_local = self.compressor(x, ratio_layout=None)
                        local_compress_kv = apply_dsv41_partial_rope(
                            latent_local, q_cos, q_sin, rope_dim=self.rope_dim
                        )
                        if use_fq:
                            local_compress_kv = ste_fp4_act_quant(
                                local_compress_kv, block_size=16, scale_fmt="e4m3fn"
                            )
                        compress_kv_out = all_gather_to_global(
                            local_compress_kv, cp_info=cp_info
                        )
                        pair_idx_t: Tensor | None = None
                        if ratio_layout is not None:
                            S_c_g = int(ratio_layout.pair_indices.shape[1])
                            if S_c_g == 0:
                                compress_kv_out = compress_kv_out.new_empty(
                                    (B, 0, self.head_dim)
                                )
                            else:
                                pair_idx_t = ratio_layout.pair_indices.squeeze(-1)
                                if (
                                    pair_idx_t.device != device
                                    or pair_idx_t.dtype != torch.long
                                ):
                                    pair_idx_t = pair_idx_t.to(
                                        device=device, dtype=torch.long
                                    )
                                compress_kv_out = torch.gather(
                                    compress_kv_out,
                                    1,
                                    pair_idx_t.unsqueeze(-1).expand(
                                        -1, -1, self.head_dim
                                    ),
                                )
                        reuse_ik = (
                            cached_ik is not None
                            and cached_ik.shape[0] == B
                            and cached_ik.shape[1] == int(compress_kv_out.shape[1])
                            and cached_ik.device == device
                        )
                        if not reuse_ik:
                            with _no_grad_disable_modes():
                                local_index_k = self.indexer.compute_index_k(
                                    latent_local.detach(),
                                    q_cos,
                                    q_sin,
                                    fake_quant=shared_ctx.fake_quant,
                                )
                                global_index_k = all_gather_to_global_nograd(
                                    local_index_k, cp_info=cp_info
                                )
                                if ratio_layout is not None:
                                    if pair_idx_t is None:
                                        global_index_k = global_index_k.new_empty(
                                            (B, 0, global_index_k.shape[-1])
                                        )
                                    else:
                                        global_index_k = torch.gather(
                                            global_index_k,
                                            1,
                                            pair_idx_t.unsqueeze(-1).expand(
                                                -1, -1, global_index_k.shape[-1]
                                            ),
                                        )
                            shared_ctx.index_k_by_source[self.layer_id] = global_index_k
                    else:
                        assert self.compressor.wgate is not None
                        x_f = x.float()
                        kv_global = all_gather_to_global(
                            self.compressor.wkv(x_f), cp_info=cp_info
                        )
                        score_global = all_gather_to_global(
                            self.compressor.wgate(x_f), cp_info=cp_info
                        )
                        if ratio_layout is not None:
                            S_c_g = int(ratio_layout.pair_indices.shape[1])
                            if S_c_g == 0:
                                latent_global = x.new_empty((B, 0, self.head_dim))
                            else:
                                flat_idx = _to_device_if_needed(
                                    ratio_layout.pair_indices, device
                                ).reshape(B, S_c_g * self.compress_ratio)
                                kv_grp = torch.gather(
                                    kv_global,
                                    1,
                                    flat_idx.unsqueeze(-1).expand(
                                        -1, -1, self.head_dim
                                    ),
                                ).reshape(B, S_c_g, self.compress_ratio, self.head_dim)
                                sc_grp = torch.gather(
                                    score_global,
                                    1,
                                    flat_idx.unsqueeze(-1).expand(
                                        -1, -1, self.head_dim
                                    ),
                                ).reshape(B, S_c_g, self.compress_ratio, self.head_dim)
                                pooled = (
                                    (kv_grp * sc_grp.softmax(dim=2))
                                    .sum(dim=2)
                                    .to(x.dtype)
                                )
                                latent_global = _rms_norm_fp32(
                                    pooled,
                                    self.compressor.norm_weight,
                                    self.rms_norm_eps,
                                )
                            comp_pos = _to_device_if_needed(
                                ratio_layout.comp_start_pos, device
                            )
                        else:
                            S_g = int(kv_global.shape[1])
                            n_groups = S_g // self.compress_ratio
                            if n_groups == 0:
                                latent_global = x.new_empty((B, 0, self.head_dim))
                            else:
                                used = n_groups * self.compress_ratio
                                kv_f = kv_global[:, :used, :].unflatten(
                                    1, (n_groups, self.compress_ratio)
                                )
                                sc_f = score_global[:, :used, :].unflatten(
                                    1, (n_groups, self.compress_ratio)
                                )
                                pooled = (
                                    (kv_f * sc_f.softmax(dim=2)).sum(dim=2).to(x.dtype)
                                )
                                latent_global = _rms_norm_fp32(
                                    pooled,
                                    self.compressor.norm_weight,
                                    self.rms_norm_eps,
                                )
                            comp_pos = (
                                (
                                    torch.arange(n_groups, device=device)
                                    * self.compress_ratio
                                )
                                .unsqueeze(0)
                                .expand(B, -1)
                            )
                        comp_cos, comp_sin = compute_dsv41_rope_cos_sin(
                            comp_pos, inv_freqs
                        )
                        compress_kv_out = apply_dsv41_partial_rope(
                            latent_global, comp_cos, comp_sin, rope_dim=self.rope_dim
                        )
                        if use_fq:
                            compress_kv_out = ste_fp4_act_quant(
                                compress_kv_out, block_size=16, scale_fmt="e4m3fn"
                            )
                        reuse_ik = (
                            cached_ik is not None
                            and cached_ik.shape[0] == B
                            and cached_ik.shape[1] == int(compress_kv_out.shape[1])
                            and cached_ik.device == device
                        )
                        if not reuse_ik:
                            with _no_grad_disable_modes():
                                global_index_k = self.indexer.compute_index_k(
                                    latent_global.detach(),
                                    comp_cos,
                                    comp_sin,
                                    fake_quant=shared_ctx.fake_quant,
                                )
                            shared_ctx.index_k_by_source[self.layer_id] = global_index_k
                else:
                    latent = self.compressor(x, ratio_layout=ratio_layout)
                    S_c_local = int(latent.shape[1])
                    if ratio_layout is not None:
                        comp_pos = _to_device_if_needed(
                            ratio_layout.comp_start_pos, device
                        )
                    else:
                        comp_start_token = local_start // self.compress_ratio
                        comp_pos = (
                            (
                                torch.arange(
                                    comp_start_token,
                                    comp_start_token + S_c_local,
                                    device=device,
                                )
                                * self.compress_ratio
                            )
                            .unsqueeze(0)
                            .expand(B, -1)
                        )
                    comp_cos, comp_sin = compute_dsv41_rope_cos_sin(comp_pos, inv_freqs)

                    # Apply RoPE to compress_kv after pre-RoPE latent is saved for indexer.
                    local_compress_kv = apply_dsv41_partial_rope(
                        latent, comp_cos, comp_sin, rope_dim=self.rope_dim
                    )
                    if use_fq:
                        local_compress_kv = ste_fp4_act_quant(
                            local_compress_kv, block_size=16, scale_fmt="e4m3fn"
                        )

                    # All-gather across CP ranks ONLY at the 4 KV-source layers [2, 8, 14, 20]!
                    compress_kv_out = all_gather_compress_kv(
                        local_compress_kv, cp_info=cp_info
                    )
                    reuse_ik = (
                        cached_ik is not None
                        and cached_ik.shape[0] == B
                        and cached_ik.shape[1] == int(compress_kv_out.shape[1])
                        and cached_ik.device == device
                    )
                    if not reuse_ik:
                        with _no_grad_disable_modes():
                            # Indexer K derived from PRE-RoPE compressor latent!
                            local_index_k = self.indexer.compute_index_k(
                                latent.detach(),
                                comp_cos,
                                comp_sin,
                                fake_quant=shared_ctx.fake_quant,
                            )
                            if (
                                cp_info is not None
                                and cp_info.cp_size > 1
                                and cp_info.cp_group is not None
                            ):
                                k_chunks = [
                                    torch.empty_like(local_index_k)
                                    for _ in range(cp_info.cp_size)
                                ]
                                dist.all_gather(
                                    k_chunks,
                                    local_index_k.contiguous(),
                                    group=cp_info.cp_group,
                                )
                                global_index_k = torch.cat(k_chunks, dim=1)
                            else:
                                global_index_k = local_index_k
                        shared_ctx.index_k_by_source[self.layer_id] = global_index_k

            assert self.kv_source_layer is not None
            assert self.index_source_layer is not None
            win_kv_len = int(kv_win_with_halo.shape[1])

            if self.owns_index:
                assert self.indexer is not None
                index_k = shared_ctx.index_k_by_source[self.kv_source_layer]
                S_c = int(index_k.shape[1])
                expected_meta = (B, S_local, S_c, win_kv_len, device)
                cached_comp = (
                    shared_ctx.topk_idxs_by_source.get(self.layer_id)
                    if use_shared_plan
                    else None
                )
                cached_meta = (
                    shared_ctx._topk_meta_by_source.get(self.layer_id)
                    if use_shared_plan
                    else None
                )
                candidates_ok = (not self.indexer.produces_candidates) or (
                    shared_ctx.candidates is not None
                    and shared_ctx.candidates.shape[0] == B
                    and shared_ctx.candidates.shape[1] == S_local
                    and shared_ctx.candidates.device == device
                )
                if (
                    cached_comp is not None
                    and cached_meta == expected_meta
                    and candidates_ok
                ):
                    comp_idxs = cached_comp
                else:
                    with _no_grad_disable_modes():
                        num_blocks_hint: int | None = None
                        if ratio_layout is None:
                            compress_lens = (q_positions + 1) // self.compress_ratio
                            if (
                                prefix_tree is not None
                                and prefix_tree.local_valid_mask is not None
                            ):
                                q_valid = _to_device_if_needed(
                                    prefix_tree.local_valid_mask, device
                                ).unsqueeze(0)
                                compress_lens = torch.where(
                                    q_valid,
                                    compress_lens,
                                    torch.zeros_like(compress_lens),
                                )
                            visible_mask = None
                            compact_vis = None
                            logical_comp_pos = None
                        else:
                            compress_lens = None
                            visible_mask = (
                                None
                                if ratio_layout.visible_mask is None
                                else _to_device_if_needed(
                                    ratio_layout.visible_mask, device
                                )
                            )
                            compact_vis = (
                                None
                                if visible_mask is not None
                                else ratio_layout.compact_visibility
                            )
                            logical_comp_pos = (
                                _to_device_if_needed(
                                    ratio_layout.comp_start_pos, device
                                )
                                // self.compress_ratio
                            )
                            num_blocks_hint = self._resolve_num_blocks_hint(
                                ratio_layout=ratio_layout,
                                logical_comp_pos=logical_comp_pos,
                                S_c=S_c,
                                device=device,
                                shared_ctx=shared_ctx,
                            )
                        comp_idxs, cand_out = self.indexer.select_topk(
                            x.detach(),
                            qr.detach(),
                            index_k,
                            q_cos,
                            q_sin,
                            compress_lens=compress_lens,
                            visible_mask=visible_mask,
                            compact_visibility=compact_vis,
                            logical_comp_pos=logical_comp_pos,
                            candidates_in=shared_ctx.candidates,
                            key_offset=win_kv_len,
                            num_blocks=num_blocks_hint,
                            fake_quant=shared_ctx.fake_quant,
                        )
                    if cand_out is not None:
                        shared_ctx.candidates = cand_out
                    shared_ctx.topk_idxs_by_source[self.layer_id] = comp_idxs
                    shared_ctx._topk_meta_by_source[self.layer_id] = expected_meta
            else:
                comp_idxs = shared_ctx.topk_idxs_by_source[self.index_source_layer]

            kv_all = torch.cat((kv_win_with_halo, compress_kv_out), dim=1)
            if use_shared_plan:
                sparse_plan = self._get_or_build_sparse_plan(
                    plan_key=self.index_source_layer,
                    win_idxs=win_idxs,
                    comp_idxs=comp_idxs,
                    key_count=int(kv_all.shape[1]),
                    win_kv_len=win_kv_len,
                    backend=resolved_backend,
                    B=B,
                    S_local=S_local,
                    device=device,
                    shared_ctx=shared_ctx,
                )
                topk_idxs = sparse_plan.topk_idxs
            else:
                topk_idxs = torch.cat((win_idxs, comp_idxs), dim=-1)

        # Sparse MQA attention + inverse RoPE on o[..., -64:]!
        o = sparse_mqa_attention(
            q,
            kv_all,
            self.attn_sink,
            topk_idxs,
            sm_scale=self.softmax_scale,
            plan=sparse_plan,
        )
        o = apply_dsv41_partial_rope(
            o, q_cos, q_sin, rope_dim=self.rope_dim, inverse=True
        )
        if use_fq:
            o = ste_fp8_ue8m0_act_quant(o, block_size=32)

        # Grouped output projection: wo_a ([o_groups, o_lora_rank, heads_per_group*head_dim]) + wo_b.
        o_grp = o.view(B, S_local, self.o_groups, self.heads_per_group * self.head_dim)
        wo_a_w = self.wo_a.weight.view(
            self.o_groups, self.o_lora_rank, self.heads_per_group * self.head_dim
        )
        o_mid = grouped_wo_a_projection(o_grp, wo_a_w)
        if self.wo_a_lora is not None:
            o_mid = o_mid + self.wo_a_lora(o_grp)
        o_flat = o_mid.flatten(2)
        out = self.wo_b(o_flat)
        if self.wo_b_lora is not None:
            out = out + self.wo_b_lora(o_flat)
        return out, compress_kv_out

    def forward(
        self,
        hidden_states: Tensor,
        *,
        compress_kv: Tensor,
        shared_ctx: Dsv41SharedContext,
    ) -> tuple[Tensor, Tensor]:
        """Megatron `[S, B, D]` interface wrapping `forward_bsh`."""
        x_bsh = hidden_states.transpose(0, 1).contiguous()
        out_bsh, compress_kv_out = self.forward_bsh(x_bsh, compress_kv, shared_ctx)
        return out_bsh.transpose(0, 1).contiguous(), compress_kv_out


__all__ = [
    "DSV41_ATTN_BACKEND_ENV",
    "DSV41_FUSED_DUAL_ROPE_ENV",
    "DSV41_SHARED_CSA2_PLAN_ENV",
    "DSV41_TILELANG_64H_BWD_ENV",
    "DSV41_TOKEN_MAJOR_WO_A_ENV",
    "DSV41_ZERO_D2H_SYNC_ENV",
    "Dsv41Attention",
    "Dsv41Compressor",
    "Dsv41ContextParallelInfo",
    "Dsv41PrefixTreeState",
    "Dsv41RatioLayout",
    "Dsv41SharedContext",
    "Dsv41SparseIndexPlan",
    "all_gather_compress_kv",
    "build_dsv41_prefix_tree_state",
    "build_dsv41_sparse_index_plan",
    "compact_and_sort_sparse_indices",
    "cudnn_sparse_mqa_attention",
    "dsv41_attn_backend",
    "dsv41_fused_dual_rope_enabled",
    "dsv41_shared_csa2_plan_enabled",
    "dsv41_tilelang_64h_bwd_enabled",
    "dsv41_token_major_wo_a_enabled",
    "dsv41_zero_d2h_sync_enabled",
    "exchange_swa_left_halo",
    "grouped_wo_a_projection",
    "is_cudnn_sparse_attention_available",
    "sparse_mqa_attention",
]
