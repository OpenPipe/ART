"""Compiled flex attention entrypoints.

Production uses Inductor; eager/aot_eager capture backends lack its FLASH LSE contract.
"""

from collections import OrderedDict
import json
import logging
import math
import os
import types
from typing import Any, Literal, TypeAlias, cast

import torch
from torch._dynamo.utils import counters
from torch._higher_order_ops.flex_attention import (
    flex_attention as flex_attention_hop,
)
from torch._higher_order_ops.flex_attention import (
    flex_attention_backward as flex_attention_backward_hop,
)
from torch.nn.attention.flex_attention import (
    AuxOutput,
    AuxRequest,
    BlockMask,
    FlexKernelOptions,
    flex_attention,
)

from art.megatron.flex_attn.flash_dlse_patch import (
    SHORT_DETERMINISTIC_BACKWARD_OPTION_KEY,
    apply_deterministic_flash_backward_patch,
    apply_flash_flex_dlse_patch,
    flash_backward_compatibility_options,
)

apply_flash_flex_dlse_patch()
apply_deterministic_flash_backward_patch()


# Integration tests patch this module in-process when they need a non-default
# backend; production ART uses FLASH except for unsupported wide-head cases.
_FORCED_FLEX_BACKEND = "FLASH"
_FLASH_LSE_RESCALE = math.log(2.0)
_LOG2_E = math.log2(math.e)
_INTERVAL_MASK_BACKWARD_SUBMODS: dict[int | None, dict[str, tuple[Any]]] = {}
_logger = logging.getLogger(__name__)
_FLASH_EAGER_FALLBACK_KEYS: OrderedDict[tuple[object, ...], int] = OrderedDict()
_FLASH_EAGER_FALLBACK_WARNINGS = 0
FlexBackend: TypeAlias = Literal["FLASH", "TRITON"]
SparseBlockSize: TypeAlias = int | tuple[int, int]


def flex_backend_for_head_dims(
    *,
    head_dim: int,
    head_dim_v: int,
    device: torch.device | None = None,
) -> FlexBackend:
    if _FORCED_FLEX_BACKEND != "FLASH":
        return "TRITON"
    if device is not None and device.type == "cuda":
        major, _minor = torch.cuda.get_device_capability(device)
        # CuTe SM100 FLASH does not support head_dim=256 (only <=128 or 192x128),
        # requires sparse Q block sizes to be multiples of 256 for <=128, and
        # rejects SM103 in upstream Arch.sm_110f bounds; keep Blackwell on TRITON.
        if major in {10, 11, 12}:
            return "TRITON"
    if int(head_dim) > 256 or int(head_dim_v) > 256:
        return "TRITON"
    return "FLASH"


def normalize_flex_lse(
    lse: torch.Tensor,
    *,
    backend: FlexBackend | None = None,
) -> torch.Tensor:
    if (_FORCED_FLEX_BACKEND if backend is None else backend) != "FLASH":
        return lse
    return lse / _FLASH_LSE_RESCALE


_FLASH_FLEX_KERNEL_OPTIONS = cast(FlexKernelOptions, {"BACKEND": "FLASH"})
_TRITON_FLEX_KERNEL_OPTIONS = cast(FlexKernelOptions, {"BACKEND": "TRITON"})
_TRITON_NUM_STAGES_2_FLEX_KERNEL_OPTIONS = cast(
    FlexKernelOptions,
    {"BACKEND": "TRITON", "num_stages": 2},
)
_BLACKWELL_WIDE_HEAD_FLEX_KERNEL_OPTIONS = cast(
    FlexKernelOptions,
    {
        "BACKEND": "TRITON",
        "num_stages": 2,
        "BLOCK_M": 32,
    },
)
# Calibrated SM100/SM103 (B200/B300, 232 KiB SMEM) BF16/FP16 Triton config for
# 128 < head_dim <= 256 (e.g. Qwen3.8-27B and Qwen3.6-35B-A3B full attention).
# Inductor's default SM10x heuristic uses BLOCK_M=64, BLOCK_N=32 (fwd) and
# 64x64 num_stages=1 (bwd); widening forward to 128x64+TMA and pipelining
# backward at 32x64/64x32 num_stages=3, num_warps=8 gives ~2.45x fwd / ~1.54x
# bwd (~1.68x total) speedup with full numerical parity and determinism.
_SM100_D256_FLEX_KERNEL_OPTIONS = cast(
    FlexKernelOptions,
    {
        "BACKEND": "TRITON",
        "BLOCK_M": 128,
        "BLOCK_N": 64,
        "fwd_num_stages": 2,
        "fwd_num_warps": 8,
        "fwd_USE_TMA": True,
        "bwd_BLOCK_M1": 32,
        "bwd_BLOCK_N1": 64,
        "bwd_BLOCK_M2": 64,
        "bwd_BLOCK_N2": 32,
        "bwd_num_stages": 3,
        "bwd_num_warps": 8,
    },
)
_SM120_WIDE_HEAD_FLEX_KERNEL_OPTIONS = cast(
    FlexKernelOptions,
    {
        "BACKEND": "TRITON",
        "num_stages": 1,
        "BLOCK_M": 32,
        "BLOCK_N": 32,
        "bwd_BLOCK_M1": 32,
        "bwd_BLOCK_N1": 32,
        "bwd_BLOCK_M2": 32,
        "bwd_BLOCK_N2": 32,
    },
)
_FORCED_FLEX_KERNEL_OPTIONS = cast(
    FlexKernelOptions,
    {"BACKEND": _FORCED_FLEX_BACKEND},
)


def normalize_sparse_block_size(block_size: SparseBlockSize) -> tuple[int, int]:
    if isinstance(block_size, tuple):
        if len(block_size) != 2:
            raise RuntimeError(f"Expected 2D sparse block size, got {block_size!r}")
        return int(block_size[0]), int(block_size[1])
    value = int(block_size)
    return value, value


def flash_sparse_block_size_for_head_dim(
    *,
    head_dim: int,
    head_dim_v: int,
    device: torch.device,
) -> tuple[int, int]:
    if (
        flex_backend_for_head_dims(
            head_dim=head_dim, head_dim_v=head_dim_v, device=device
        )
        != "FLASH"
    ):
        return (128, 128)
    if device.type != "cuda":
        return (128, 128)
    major, _minor = torch.cuda.get_device_capability(device)
    if major != 9:
        return (128, 128)
    del head_dim_v
    if int(head_dim) <= 128:
        return (128, 128)
    if int(head_dim) <= 192:
        return (128, 96)
    return (128, 64)


def _flash_eager_fallback(backend: object, frame: str, q, k, v) -> bool:
    global _FLASH_EAGER_FALLBACK_WARNINGS
    if backend != "FLASH" or torch.compiler.is_compiling():
        return False
    rank = (
        str(torch.distributed.get_rank())
        if torch.distributed.is_initialized()
        else os.environ.get("RANK", "0")
    )
    shapes = (tuple(q.shape), tuple(k.shape), tuple(v.shape))
    key = (frame, rank, shapes, q.dtype, q.device, torch.is_grad_enabled())
    count = _FLASH_EAGER_FALLBACK_KEYS.pop(key, 0) + 1
    if len(_FLASH_EAGER_FALLBACK_KEYS) == 64:
        _FLASH_EAGER_FALLBACK_KEYS.popitem(last=False)
        counters["art"]["flex_flash_eager_fallback_overflow"] += 1
    _FLASH_EAGER_FALLBACK_KEYS[key] = count
    counters["art"]["flex_flash_eager_fallback"] += 1
    total = counters["art"]["flex_flash_eager_fallback"]
    # Bound both shape cardinality and process-wide warning volume. Evicted
    # shapes restart their key count; the total and overflow counters are exact.
    if _FLASH_EAGER_FALLBACK_WARNINGS < 8 or total % 1000 == 0:
        _FLASH_EAGER_FALLBACK_WARNINGS += 1
        _logger.warning(
            "ART_FLEX_ATTENTION_EVENT %s",
            json.dumps(
                {
                    "event": "flex_flash_eager_fallback",
                    "counter": "flex_flash_eager_fallback",
                    "count": total,
                    "overflow": counters["art"]["flex_flash_eager_fallback_overflow"],
                    "key_count": count,
                    "rank": rank,
                    "frame": frame,
                    "shapes": shapes,
                    "dtype": str(q.dtype),
                    "grad_enabled": torch.is_grad_enabled(),
                }
            ),
        )
    return True


def _adapt_eager_flash_aux(result):
    if isinstance(result, tuple):
        out, aux = result
        if aux.lse is not None:
            # The public math API returns natural LSE; compiled FLASH's public
            # result is scaled by ln(2). Match that external contract inside
            # autograd, without rewriting the HOP's saved log2 statistic.
            aux = AuxOutput(lse=aux.lse * _FLASH_LSE_RESCALE, max_scores=aux.max_scores)
        return out, aux
    return result


def _forced_flex_attention_dense(
    q,
    k,
    v,
    *,
    block_mask,
    scale,
    enable_gqa,
    return_aux: AuxRequest | None = None,
):
    kernel_options = cast(
        FlexKernelOptions,
        flash_backward_compatibility_options(_FORCED_FLEX_KERNEL_OPTIONS, q.shape[-1]),
    )
    eager_flash = _flash_eager_fallback(
        _FORCED_FLEX_BACKEND, "_forced_flex_attention_dense", q, k, v
    )
    result = flex_attention(
        q,
        k,
        v,
        block_mask=block_mask,
        scale=scale,
        enable_gqa=enable_gqa,
        kernel_options=kernel_options,
        return_aux=return_aux,
    )
    return _adapt_eager_flash_aux(result) if eager_flash else result


def _identity_score(score, _batch, _head, _query, _key):
    return score


def _sparse_flex_attention_with_options(
    kernel_options: FlexKernelOptions,
    *,
    low_precision_only: bool = False,
) -> Any:
    resolved_options = dict(kernel_options)
    resolved_options.setdefault("PRESCALE_QK", False)
    resolved_options.setdefault("ROWS_GUARANTEED_SAFE", False)
    resolved_options.setdefault("BLOCKS_ARE_CONTIGUOUS", False)
    resolved_options.setdefault("WRITE_DQ", True)
    resolved_options["OUTPUT_LOGSUMEXP"] = True
    resolved_options["OUTPUT_MAX"] = False

    fallback_options: dict[str, Any] | None = None
    if low_precision_only:
        fallback_options = {
            "BACKEND": "TRITON",
            "PRESCALE_QK": False,
            "ROWS_GUARANTEED_SAFE": False,
            "BLOCKS_ARE_CONTIGUOUS": False,
            "WRITE_DQ": True,
            "OUTPUT_LOGSUMEXP": True,
            "OUTPUT_MAX": False,
        }

    def _flex_attention(q, k, v, *, block_mask, scale, enable_gqa):
        del enable_gqa
        for tensor in (q, k, v):
            torch._dynamo.mark_static(tensor, -3)
            torch._dynamo.mark_static(tensor, -1)
        # Materialize potentially graph-breaking metadata before detection, so
        # a resumed HOP frame cannot carry a captured, stale False flag.
        mask_tuple = (q.shape[-2], k.shape[-2], *block_mask.as_tuple()[2:])
        base_options = (
            fallback_options
            if fallback_options is not None
            and q.dtype not in (torch.bfloat16, torch.float16)
            else resolved_options
        )
        options = cast(
            dict[str, Any],
            flash_backward_compatibility_options(base_options, q.shape[-1]),
        )
        eager_flash = _flash_eager_fallback(
            base_options.get("BACKEND"), "sparse_flex_attention", q, k, v
        )
        out, lse, _max_scores = flex_attention_hop(
            q,
            k,
            v,
            _identity_score,
            mask_tuple,
            scale,
            options,
        )
        lse = lse * _FLASH_LSE_RESCALE
        if eager_flash:
            # Math HOP LSE is log2; compiled FLASH HOP LSE is natural log.
            lse = lse * _FLASH_LSE_RESCALE
        return out, lse

    return _flex_attention


SHORT_DETERMINISTIC_ATTN_MAX_STAGE_LEN = 256
# Use boolean True (never int 1) so assume_static_by_default=False cannot
# promote the option value into a SymInt node during Dynamo tracing.
_SHORT_DETERMINISTIC_FLASH_SPARSE_OPTIONS: dict[str, Any] = {
    "BACKEND": "FLASH",
    SHORT_DETERMINISTIC_BACKWARD_OPTION_KEY: True,
    "PRESCALE_QK": False,
    "ROWS_GUARANTEED_SAFE": False,
    "BLOCKS_ARE_CONTIGUOUS": False,
    "WRITE_DQ": True,
    "OUTPUT_LOGSUMEXP": True,
    "OUTPUT_MAX": False,
}


def _short_deterministic_flash_sparse_flex_attention(
    q, k, v, *, block_mask, scale, enable_gqa
):
    """FLASH forward + deterministic Triton backward for short grad-enabled stages.

    Defined as a dedicated Python function (distinct ``__code__`` object) so
    TorchDynamo keeps its guard chain completely disjoint from
    ``sparse_compiled_flex_attention``.
    """
    del enable_gqa
    for tensor in (q, k, v):
        torch._dynamo.mark_static(tensor, -3)
        torch._dynamo.mark_static(tensor, -1)
    mask_tuple = (q.shape[-2], k.shape[-2], *block_mask.as_tuple()[2:])
    eager_flash = _flash_eager_fallback(
        "FLASH", "short_deterministic_sparse_flex_attention", q, k, v
    )
    out, lse, _max_scores = flex_attention_hop(
        q,
        k,
        v,
        _identity_score,
        mask_tuple,
        scale,
        _SHORT_DETERMINISTIC_FLASH_SPARSE_OPTIONS,
    )
    lse = lse * _FLASH_LSE_RESCALE
    if eager_flash:
        lse = lse * _FLASH_LSE_RESCALE
    return out, lse


def prepare_sparse_flex_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    block_mask: BlockMask,
    enable_gqa: bool,
) -> None:
    """Validate ART's sparse boundary and keep stage lengths symbolic."""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise RuntimeError("Sparse flex attention requires rank-4 q, k, and v.")
    if int(q.shape[0]) != int(k.shape[0]) or k.shape[:-1] != v.shape[:-1]:
        raise RuntimeError("Sparse flex attention received incompatible q, k, and v.")
    if int(q.shape[-1]) != int(k.shape[-1]):
        raise RuntimeError("Sparse flex attention requires equal q/k head dimensions.")
    q_heads, kv_heads = int(q.shape[1]), int(k.shape[1])
    if (q_heads != kv_heads and not enable_gqa) or q_heads % kv_heads != 0:
        raise RuntimeError(
            f"Sparse flex attention received q_heads={q_heads}, kv_heads={kv_heads}, "
            f"enable_gqa={enable_gqa}."
        )
    if tuple(block_mask.shape[-2:]) != (int(q.shape[2]), int(k.shape[2])):
        raise RuntimeError("Sparse flex attention block-mask lengths do not match q/k.")
    for tensor in (q, k, v):
        torch._dynamo.mark_dynamic(tensor, 2)
    for value in block_mask.as_tuple()[2:]:
        if isinstance(value, torch.Tensor):
            for dim in range(2, value.ndim):
                torch._dynamo.mark_dynamic(value, dim)
    for cell in getattr(block_mask.mask_mod, "__closure__", None) or ():
        value = cell.cell_contents
        if isinstance(value, torch.Tensor):
            for dim in range(value.ndim):
                torch._dynamo.mark_dynamic(value, dim)


def _flex_attention_with_options(
    kernel_options: FlexKernelOptions,
    *,
    low_precision_only: bool = False,
) -> Any:
    def _flex_attention(
        q,
        k,
        v,
        *,
        block_mask,
        scale,
        enable_gqa,
        return_aux: AuxRequest | None = None,
    ):
        base_options = (
            _TRITON_FLEX_KERNEL_OPTIONS
            if low_precision_only and q.dtype not in (torch.bfloat16, torch.float16)
            else kernel_options
        )
        options = cast(
            FlexKernelOptions,
            flash_backward_compatibility_options(base_options, q.shape[-1]),
        )
        eager_flash = _flash_eager_fallback(
            base_options.get("BACKEND"), "dense_flex_attention", q, k, v
        )
        result = flex_attention(
            q,
            k,
            v,
            block_mask=block_mask,
            scale=scale,
            enable_gqa=enable_gqa,
            kernel_options=options,
            return_aux=return_aux,
        )
        return _adapt_eager_flash_aux(result) if eager_flash else result

    return _flex_attention


def select_sparse_execution_family(
    *,
    is_local_stage: bool,
    q_len: int,
    k_len: int,
    block_size: SparseBlockSize,
) -> tuple[int, int, str]:
    del is_local_stage
    q_block, k_block = normalize_sparse_block_size(block_size)
    # Avoid Flex's separate zero/one-block Dynamo specialization.
    target_q_len = (
        0
        if int(q_len) <= 0
        else max(2, (int(q_len) + q_block - 1) // q_block) * q_block
    )
    target_k_len = (
        0
        if int(k_len) <= 0
        else max(2, (int(k_len) + k_block - 1) // k_block) * k_block
    )
    return int(target_q_len), int(target_k_len), "sparse"


def _needs_triton_num_stages_2(
    *,
    backend: FlexBackend,
    head_dim: int,
    head_dim_v: int,
    triton_num_stages_2_head_dims: tuple[int, ...],
) -> bool:
    if backend != "TRITON":
        return False
    return (
        int(head_dim) in triton_num_stages_2_head_dims
        or int(head_dim_v) in triton_num_stages_2_head_dims
    )


def _needs_blackwell_wide_head_tile(
    *,
    backend: FlexBackend,
    head_dim: int,
    head_dim_v: int,
    triton_num_stages_2_head_dims: tuple[int, ...],
    device: torch.device | None,
) -> bool:
    if device is None or device.type != "cuda":
        return False
    major, _minor = torch.cuda.get_device_capability(device)
    return major == 10 and _needs_triton_num_stages_2(
        backend=backend,
        head_dim=head_dim,
        head_dim_v=head_dim_v,
        triton_num_stages_2_head_dims=triton_num_stages_2_head_dims,
    )


def _needs_sm100_d256_tile(
    backend: FlexBackend,
    head_dim: int,
    head_dim_v: int,
    device: torch.device | None,
) -> bool:
    max_dim = max(int(head_dim), int(head_dim_v))
    return (
        backend == "TRITON"
        and 128 < max_dim <= 256
        and device is not None
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] == 10
    )


def get_dense_compiled_flex_attention(
    *,
    backend: FlexBackend,
    head_dim: int,
    head_dim_v: int,
    triton_num_stages_2_head_dims: tuple[int, ...] = (),
    device: torch.device | None = None,
) -> Any:
    if _needs_sm120_wide_head_tile(backend, head_dim, head_dim_v, device):
        return sm120_wide_head_dense_compiled_flex_attention
    if _needs_blackwell_wide_head_tile(
        backend=backend,
        head_dim=head_dim,
        head_dim_v=head_dim_v,
        triton_num_stages_2_head_dims=triton_num_stages_2_head_dims,
        device=device,
    ):
        return blackwell_wide_head_dense_compiled_flex_attention
    if _needs_triton_num_stages_2(
        backend=backend,
        head_dim=head_dim,
        head_dim_v=head_dim_v,
        triton_num_stages_2_head_dims=triton_num_stages_2_head_dims,
    ):
        return triton_num_stages_2_dense_compiled_flex_attention
    if _needs_sm100_d256_tile(backend, head_dim, head_dim_v, device):
        return sm100_d256_dense_compiled_flex_attention
    if backend == _FORCED_FLEX_BACKEND:
        return dense_compiled_flex_attention
    if backend == "FLASH":
        return flash_dense_compiled_flex_attention
    return triton_dense_compiled_flex_attention


def get_sparse_compiled_flex_attention(
    *,
    family_key: str,
    backend: FlexBackend,
    head_dim: int,
    head_dim_v: int,
    triton_num_stages_2_head_dims: tuple[int, ...] = (),
    device: torch.device | None = None,
) -> Any:
    del family_key
    if _needs_sm120_wide_head_tile(backend, head_dim, head_dim_v, device):
        return sm120_wide_head_sparse_compiled_flex_attention
    if _needs_blackwell_wide_head_tile(
        backend=backend,
        head_dim=head_dim,
        head_dim_v=head_dim_v,
        triton_num_stages_2_head_dims=triton_num_stages_2_head_dims,
        device=device,
    ):
        return blackwell_wide_head_sparse_compiled_flex_attention
    if _needs_triton_num_stages_2(
        backend=backend,
        head_dim=head_dim,
        head_dim_v=head_dim_v,
        triton_num_stages_2_head_dims=triton_num_stages_2_head_dims,
    ):
        return triton_num_stages_2_sparse_compiled_flex_attention
    if _needs_sm100_d256_tile(backend, head_dim, head_dim_v, device):
        return sm100_d256_sparse_compiled_flex_attention
    if backend == _FORCED_FLEX_BACKEND:
        return sparse_compiled_flex_attention
    if backend == "FLASH":
        return flash_sparse_compiled_flex_attention
    return triton_sparse_compiled_flex_attention


def _needs_sm120_wide_head_tile(
    backend: FlexBackend,
    head_dim: int,
    head_dim_v: int,
    device: torch.device | None,
) -> bool:
    return (
        backend == "TRITON"
        and max(head_dim, head_dim_v) > 128
        and device is not None
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] == 12
    )


dense_compiled_flex_attention = torch.compile(
    _forced_flex_attention_dense,
)
flash_dense_compiled_flex_attention = torch.compile(
    _flex_attention_with_options(_FLASH_FLEX_KERNEL_OPTIONS),
)
triton_dense_compiled_flex_attention = torch.compile(
    _flex_attention_with_options(_TRITON_FLEX_KERNEL_OPTIONS),
)
triton_num_stages_2_dense_compiled_flex_attention = torch.compile(
    _flex_attention_with_options(_TRITON_NUM_STAGES_2_FLEX_KERNEL_OPTIONS),
)
blackwell_wide_head_dense_compiled_flex_attention = torch.compile(
    _flex_attention_with_options(_BLACKWELL_WIDE_HEAD_FLEX_KERNEL_OPTIONS),
)

sparse_compiled_flex_attention = torch.compile(
    _sparse_flex_attention_with_options(_FORCED_FLEX_KERNEL_OPTIONS),
)
short_deterministic_flash_sparse_compiled_flex_attention = torch.compile(
    _short_deterministic_flash_sparse_flex_attention,
)
flash_sparse_compiled_flex_attention = torch.compile(
    _sparse_flex_attention_with_options(_FLASH_FLEX_KERNEL_OPTIONS),
)
triton_sparse_compiled_flex_attention = torch.compile(
    _sparse_flex_attention_with_options(_TRITON_FLEX_KERNEL_OPTIONS),
)
triton_num_stages_2_sparse_compiled_flex_attention = torch.compile(
    _sparse_flex_attention_with_options(_TRITON_NUM_STAGES_2_FLEX_KERNEL_OPTIONS),
)
blackwell_wide_head_sparse_compiled_flex_attention = torch.compile(
    _sparse_flex_attention_with_options(_BLACKWELL_WIDE_HEAD_FLEX_KERNEL_OPTIONS),
)

sm100_d256_dense_compiled_flex_attention = torch.compile(
    _flex_attention_with_options(
        _SM100_D256_FLEX_KERNEL_OPTIONS, low_precision_only=True
    ),
)

sm100_d256_sparse_compiled_flex_attention = torch.compile(
    _sparse_flex_attention_with_options(
        _SM100_D256_FLEX_KERNEL_OPTIONS, low_precision_only=True
    ),
)

sm120_wide_head_dense_compiled_flex_attention = torch.compile(
    _flex_attention_with_options(_SM120_WIDE_HEAD_FLEX_KERNEL_OPTIONS),
)

sm120_wide_head_sparse_compiled_flex_attention = torch.compile(
    _sparse_flex_attention_with_options(_SM120_WIDE_HEAD_FLEX_KERNEL_OPTIONS),
)


def _identity_joint_score(score, _batch, _head, _query, _key, grad_out):
    return [grad_out, None, None, None, None]


def _interval_mask_graph_no_window(
    _batch,
    _head,
    query_idx,
    kv_idx,
    q_abs,
    k_abs,
    q_enter,
    k_enter,
    k_exit,
):
    q_abs_local = q_abs[query_idx]
    k_abs_local = k_abs[kv_idx]
    q_enter_local = q_enter[query_idx]
    k_enter_local = k_enter[kv_idx]
    k_exit_local = k_exit[kv_idx]
    return (
        (q_abs_local >= k_abs_local)
        & (k_enter_local <= q_enter_local)
        & (q_enter_local < k_exit_local)
    )


def _build_interval_mask_graph_sliding(window: int) -> Any:
    window_int = int(window)

    def _interval_mask_graph_sliding(
        _batch,
        _head,
        query_idx,
        kv_idx,
        q_abs,
        k_abs,
        q_enter,
        k_enter,
        k_exit,
        q_pos,
        k_pos,
    ):
        q_abs_local = q_abs[query_idx]
        k_abs_local = k_abs[kv_idx]
        q_enter_local = q_enter[query_idx]
        k_enter_local = k_enter[kv_idx]
        k_exit_local = k_exit[kv_idx]
        allowed = (
            (q_abs_local >= k_abs_local)
            & (k_enter_local <= q_enter_local)
            & (q_enter_local < k_exit_local)
        )
        delta = q_pos[query_idx] - k_pos[kv_idx]
        return allowed & (delta >= 0) & (delta < window_int)

    return torch.fx.symbolic_trace(_interval_mask_graph_sliding)


def _get_interval_mask_backward_submods(
    sliding_window: int | None,
) -> dict[str, tuple[Any]]:
    key = None if sliding_window is None else int(sliding_window)
    submods = _INTERVAL_MASK_BACKWARD_SUBMODS.get(key)
    if submods is None:
        fw_gm = torch.fx.symbolic_trace(_identity_score)
        joint_gm = torch.fx.symbolic_trace(_identity_joint_score)
        mask_gm = (
            torch.fx.symbolic_trace(_interval_mask_graph_no_window)
            if key is None
            else _build_interval_mask_graph_sliding(key)
        )
        submods = {
            "fw_graph": (fw_gm,),
            "joint_graph": (joint_gm,),
            "mask_graph": (mask_gm,),
        }
        _INTERVAL_MASK_BACKWARD_SUBMODS[key] = submods
    # Dynamo's OutputGraph.install_subgraph sets torchdynamo_force_dynamic=False
    # in-place after registering each subgraph on FakeRootModule. Restore it
    # before each compiled entry so new specializations (e.g. different head_dim,
    # dtype, or grad_lse) still trace as UnspecializedNNModuleVariable.
    for pair in submods.values():
        setattr(pair[0], "torchdynamo_force_dynamic", True)
    return submods


def prepare_sparse_flex_attention_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    grad_out: torch.Tensor,
    grad_lse: torch.Tensor | None,
    *,
    block_mask: BlockMask,
    mask_buffers: tuple[torch.Tensor, ...],
    enable_gqa: bool,
) -> None:
    """Validate ART's sparse backward boundary and keep stage lengths symbolic."""
    prepare_sparse_flex_attention(
        q,
        k,
        v,
        block_mask=block_mask,
        enable_gqa=enable_gqa,
    )
    for tensor in (out, grad_out, lse):
        torch._dynamo.mark_dynamic(tensor, 2)
    if grad_lse is not None:
        torch._dynamo.mark_dynamic(grad_lse, 2)
    for buf in mask_buffers:
        torch._dynamo.mark_dynamic(buf, 0)


def _invoke_compiled_flex_attention_backward(
    compiled_fn: Any,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse_nat: torch.Tensor,
    grad_out: torch.Tensor,
    grad_lse_nat: torch.Tensor | None,
    *,
    effective_backend: object,
    block_mask: BlockMask,
    scale: float,
    enable_gqa: bool,
    mask_buffers: tuple[torch.Tensor, ...],
    sliding_window: int | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if effective_backend == "TRITON":
        lse_kernel = (lse_nat * _LOG2_E).contiguous()
        grad_lse_kernel = (
            None
            if grad_lse_nat is None
            else (grad_lse_nat * _FLASH_LSE_RESCALE).contiguous()
        )
    else:
        # FLASH expects natural-log LSE and natural-log dLSE; the
        # deterministic/head_dim=64 lowering hook converts to log2 if
        # routing a FLASH call to Triton backward.
        lse_kernel = lse_nat.contiguous()
        grad_lse_kernel = None if grad_lse_nat is None else grad_lse_nat.contiguous()
    prepare_sparse_flex_attention_backward(
        q,
        k,
        v,
        out,
        lse_kernel,
        grad_out,
        grad_lse_kernel,
        block_mask=block_mask,
        mask_buffers=mask_buffers,
        enable_gqa=enable_gqa,
    )
    submods = _get_interval_mask_backward_submods(sliding_window)
    bm_tuple = block_mask.as_tuple()
    # Keep non-marked scalar/head args static during Dynamo tracing so
    # Megatron's global assume_static_by_default=False does not trigger
    # RestartAnalysis mid-trace after install_subgraph mutates submods.
    with torch._dynamo.config.patch(assume_static_by_default=True):
        return cast(
            tuple[torch.Tensor, torch.Tensor, torch.Tensor],
            compiled_fn(
                q,
                k,
                v,
                out,
                lse_kernel,
                grad_out,
                grad_lse_kernel,
                bm_tuple[2],
                bm_tuple[3],
                bm_tuple[4],
                bm_tuple[5],
                bm_tuple[6],
                bm_tuple[7],
                bm_tuple[8],
                bm_tuple[9],
                int(bm_tuple[10]),
                int(bm_tuple[11]),
                float(scale),
                mask_buffers,
                submods,
            ),
        )


def _short_deterministic_flash_sparse_flex_attention_backward_impl(
    q,
    k,
    v,
    out,
    lse,
    grad_out,
    grad_lse,
    kv_num_blocks,
    kv_indices,
    full_kv_num_blocks,
    full_kv_indices,
    q_num_blocks,
    q_indices,
    full_q_num_blocks,
    full_q_indices,
    q_block_size,
    kv_block_size,
    scale,
    mask_buffers,
    submods,
):
    """Deterministic Triton backward for short FLASH stages.

    Defined as a dedicated top-level function (distinct ``__code__`` object) so
    TorchDynamo keeps its guard chain completely disjoint from
    ``sparse_compiled_flex_attention_backward`` and cannot misroute short stages
    onto non-deterministic FA4 backward via LIFO guard matching.
    """
    for tensor in (q, k, v, out, grad_out):
        torch._dynamo.mark_static(tensor, -3)
        torch._dynamo.mark_static(tensor, -1)
    torch._dynamo.mark_static(lse, -2)
    if grad_lse is not None:
        torch._dynamo.mark_static(grad_lse, -2)
    mask_tuple = (
        q.shape[-2],
        k.shape[-2],
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
        q_num_blocks,
        q_indices,
        full_q_num_blocks,
        full_q_indices,
        q_block_size,
        kv_block_size,
        submods["mask_graph"][0],
    )
    dq, dk, dv, _ = flex_attention_backward_hop(
        q,
        k,
        v,
        out,
        lse,
        grad_out,
        grad_lse,
        submods["fw_graph"][0],
        submods["joint_graph"][0],
        mask_tuple,
        scale,
        _SHORT_DETERMINISTIC_FLASH_SPARSE_OPTIONS,
        (),
        mask_buffers,
    )
    return dq, dk, dv


_compiled_short_deterministic_flash_sparse_flex_attention_backward = torch.compile(
    _short_deterministic_flash_sparse_flex_attention_backward_impl,
    fullgraph=True,
)


def short_deterministic_flash_sparse_compiled_flex_attention_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse_nat: torch.Tensor,
    grad_out: torch.Tensor,
    grad_lse_nat: torch.Tensor | None,
    *,
    block_mask: BlockMask,
    scale: float,
    enable_gqa: bool,
    mask_buffers: tuple[torch.Tensor, ...],
    sliding_window: int | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _invoke_compiled_flex_attention_backward(
        _compiled_short_deterministic_flash_sparse_flex_attention_backward,
        q,
        k,
        v,
        out,
        lse_nat,
        grad_out,
        grad_lse_nat,
        effective_backend="FLASH",
        block_mask=block_mask,
        scale=scale,
        enable_gqa=enable_gqa,
        mask_buffers=mask_buffers,
        sliding_window=sliding_window,
    )


setattr(
    short_deterministic_flash_sparse_compiled_flex_attention_backward,
    "_compiled_backward_fn",
    _compiled_short_deterministic_flash_sparse_flex_attention_backward,
)


def _sparse_flex_attention_backward_with_options(
    kernel_options: FlexKernelOptions,
    *,
    low_precision_only: bool = False,
    variant_name: str = "default",
) -> Any:
    resolved_options = dict(kernel_options)
    resolved_options.setdefault("PRESCALE_QK", False)
    resolved_options.setdefault("ROWS_GUARANTEED_SAFE", False)
    resolved_options.setdefault("BLOCKS_ARE_CONTIGUOUS", False)
    resolved_options.setdefault("WRITE_DQ", True)
    resolved_options["OUTPUT_LOGSUMEXP"] = True
    resolved_options["OUTPUT_MAX"] = False

    fallback_options: dict[str, Any] | None = None
    if low_precision_only:
        fallback_options = {
            "BACKEND": "TRITON",
            "PRESCALE_QK": False,
            "ROWS_GUARANTEED_SAFE": False,
            "BLOCKS_ARE_CONTIGUOUS": False,
            "WRITE_DQ": True,
            "OUTPUT_LOGSUMEXP": True,
            "OUTPUT_MAX": False,
        }

    def _raw_compiled_flex_attention_backward(
        q,
        k,
        v,
        out,
        lse,
        grad_out,
        grad_lse,
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
        q_num_blocks,
        q_indices,
        full_q_num_blocks,
        full_q_indices,
        q_block_size,
        kv_block_size,
        scale,
        mask_buffers,
        submods,
    ):
        for tensor in (q, k, v, out, grad_out):
            torch._dynamo.mark_static(tensor, -3)
            torch._dynamo.mark_static(tensor, -1)
        torch._dynamo.mark_static(lse, -2)
        if grad_lse is not None:
            torch._dynamo.mark_static(grad_lse, -2)
        base_options = (
            fallback_options
            if fallback_options is not None
            and q.dtype not in (torch.bfloat16, torch.float16)
            else resolved_options
        )
        options = cast(
            dict[str, Any],
            flash_backward_compatibility_options(base_options, q.shape[-1]),
        )
        mask_tuple = (
            q.shape[-2],
            k.shape[-2],
            kv_num_blocks,
            kv_indices,
            full_kv_num_blocks,
            full_kv_indices,
            q_num_blocks,
            q_indices,
            full_q_num_blocks,
            full_q_indices,
            q_block_size,
            kv_block_size,
            submods["mask_graph"][0],
        )
        dq, dk, dv, _ = flex_attention_backward_hop(
            q,
            k,
            v,
            out,
            lse,
            grad_out,
            grad_lse,
            submods["fw_graph"][0],
            submods["joint_graph"][0],
            mask_tuple,
            scale,
            options,
            (),
            mask_buffers,
        )
        return dq, dk, dv

    # Give each compiled backward variant its own PyCodeObject so TorchDynamo
    # never shares a guard chain across closures with differing option dicts.
    distinct_name = f"_compiled_flex_attention_backward_{variant_name}"
    distinct_fn = types.FunctionType(
        _raw_compiled_flex_attention_backward.__code__.replace(co_name=distinct_name),
        _raw_compiled_flex_attention_backward.__globals__,
        name=distinct_name,
        argdefs=_raw_compiled_flex_attention_backward.__defaults__,
        closure=_raw_compiled_flex_attention_backward.__closure__,
    )
    _compiled_flex_attention_backward = torch.compile(distinct_fn, fullgraph=True)

    def _run_backward(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        lse_nat: torch.Tensor,
        grad_out: torch.Tensor,
        grad_lse_nat: torch.Tensor | None,
        *,
        block_mask: BlockMask,
        scale: float,
        enable_gqa: bool,
        mask_buffers: tuple[torch.Tensor, ...],
        sliding_window: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        effective_options = (
            fallback_options
            if fallback_options is not None
            and q.dtype not in (torch.bfloat16, torch.float16)
            else resolved_options
        )
        return _invoke_compiled_flex_attention_backward(
            _compiled_flex_attention_backward,
            q,
            k,
            v,
            out,
            lse_nat,
            grad_out,
            grad_lse_nat,
            effective_backend=effective_options.get("BACKEND"),
            block_mask=block_mask,
            scale=scale,
            enable_gqa=enable_gqa,
            mask_buffers=mask_buffers,
            sliding_window=sliding_window,
        )

    setattr(_run_backward, "_compiled_backward_fn", _compiled_flex_attention_backward)
    return _run_backward


sparse_compiled_flex_attention_backward = _sparse_flex_attention_backward_with_options(
    _FORCED_FLEX_KERNEL_OPTIONS,
    variant_name="forced",
)
flash_sparse_compiled_flex_attention_backward = (
    _sparse_flex_attention_backward_with_options(
        _FLASH_FLEX_KERNEL_OPTIONS,
        variant_name="flash",
    )
)
triton_sparse_compiled_flex_attention_backward = (
    _sparse_flex_attention_backward_with_options(
        _TRITON_FLEX_KERNEL_OPTIONS,
        variant_name="triton",
    )
)
triton_num_stages_2_sparse_compiled_flex_attention_backward = (
    _sparse_flex_attention_backward_with_options(
        _TRITON_NUM_STAGES_2_FLEX_KERNEL_OPTIONS,
        variant_name="triton_num_stages_2",
    )
)
blackwell_wide_head_sparse_compiled_flex_attention_backward = (
    _sparse_flex_attention_backward_with_options(
        _BLACKWELL_WIDE_HEAD_FLEX_KERNEL_OPTIONS,
        variant_name="blackwell_wide_head",
    )
)
sm100_d256_sparse_compiled_flex_attention_backward = (
    _sparse_flex_attention_backward_with_options(
        _SM100_D256_FLEX_KERNEL_OPTIONS,
        low_precision_only=True,
        variant_name="sm100_d256",
    )
)
sm120_wide_head_sparse_compiled_flex_attention_backward = (
    _sparse_flex_attention_backward_with_options(
        _SM120_WIDE_HEAD_FLEX_KERNEL_OPTIONS,
        variant_name="sm120_wide_head",
    )
)


def get_sparse_compiled_flex_attention_backward(
    *,
    family_key: str,
    backend: FlexBackend,
    head_dim: int,
    head_dim_v: int,
    triton_num_stages_2_head_dims: tuple[int, ...] = (),
    device: torch.device | None = None,
) -> Any:
    del family_key
    if _needs_sm120_wide_head_tile(backend, head_dim, head_dim_v, device):
        return sm120_wide_head_sparse_compiled_flex_attention_backward
    if _needs_blackwell_wide_head_tile(
        backend=backend,
        head_dim=head_dim,
        head_dim_v=head_dim_v,
        triton_num_stages_2_head_dims=triton_num_stages_2_head_dims,
        device=device,
    ):
        return blackwell_wide_head_sparse_compiled_flex_attention_backward
    if _needs_triton_num_stages_2(
        backend=backend,
        head_dim=head_dim,
        head_dim_v=head_dim_v,
        triton_num_stages_2_head_dims=triton_num_stages_2_head_dims,
    ):
        return triton_num_stages_2_sparse_compiled_flex_attention_backward
    if _needs_sm100_d256_tile(backend, head_dim, head_dim_v, device):
        return sm100_d256_sparse_compiled_flex_attention_backward
    if backend == _FORCED_FLEX_BACKEND:
        return sparse_compiled_flex_attention_backward
    if backend == "FLASH":
        return flash_sparse_compiled_flex_attention_backward
    return triton_sparse_compiled_flex_attention_backward
