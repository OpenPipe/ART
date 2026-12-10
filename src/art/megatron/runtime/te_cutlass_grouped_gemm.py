from __future__ import annotations

import functools
import itertools
import os
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

_GUARD_ATTR = "__art_te_cutlass_grouped_gemm_guard__"
_ORIGINAL_ATTR = "__art_original_general_grouped_gemm__"
_DEVICE_CAPABILITIES: dict[int, tuple[int, int]] = {}


def force_te_cutlass_grouped_gemm_env(env: dict[str, str] | None = None) -> None:
    target = os.environ if env is None else env
    target["NVTE_USE_CUTLASS_GROUPED_GEMM"] = "1"
    target["NVTE_CUTLASS_GROUPED_GEMM_WARN_FALLBACK"] = "1"


def install_te_cutlass_grouped_gemm_guard() -> None:
    force_te_cutlass_grouped_gemm_env()
    from transformer_engine.pytorch.cpp_extensions import gemm

    current = gemm.general_grouped_gemm
    if getattr(current, _GUARD_ATTR, False):
        return
    original = getattr(current, _ORIGINAL_ATTR, current)

    @functools.wraps(original)
    def _guarded_general_grouped_gemm(
        A: list[torch.Tensor],
        B: list[torch.Tensor],
        out: list[torch.Tensor],
        quantization_params: list[Any | None],
        out_dtype: torch.dtype,
        layout: str = "TN",
        m_splits: list[int] | None = None,
        gelu: bool = False,
        grad: bool = False,
        accumulate: bool = False,
        bias: list[torch.Tensor] | None = None,
        use_bias: bool = False,
        use_split_accumulator: bool = False,
        D_dtype: Any | None = None,
        single_output: bool = False,
    ):
        _raise_if_te_cutlass_grouped_gemm_would_fallback(
            A=A,
            B=B,
            out=out,
            quantization_params=quantization_params,
            layout=layout,
            gelu=gelu,
            use_bias=use_bias,
        )
        if m_splits is not None and not any(m_splits):
            # TE's grouped GEMM segfaults when every group is empty, e.g. on a CP
            # rank that owns no tokens of a layer's layout. Forward and dgrad
            # outputs then have no rows; a non-accumulated wgrad is zero.
            if not accumulate:
                for tensor in out:
                    tensor.zero_()
            empty = [_torch().empty(0, device=out[0].device)] * len(A)
            return out, empty, empty
        sm10x_result = _try_sm10x_torch_grouped_mm(
            A=A,
            B=B,
            out=out,
            quantization_params=quantization_params,
            out_dtype=out_dtype,
            layout=layout,
            m_splits=m_splits,
            gelu=gelu,
            accumulate=accumulate,
            use_bias=use_bias,
            single_output=single_output,
        )
        if sm10x_result is not None:
            return sm10x_result
        return original(
            A,
            B,
            out,
            quantization_params,
            out_dtype,
            layout=layout,
            m_splits=m_splits,
            gelu=gelu,
            grad=grad,
            accumulate=accumulate,
            bias=bias,
            use_bias=use_bias,
            use_split_accumulator=use_split_accumulator,
            D_dtype=D_dtype,
            single_output=single_output,
        )

    setattr(_guarded_general_grouped_gemm, _GUARD_ATTR, True)
    setattr(_guarded_general_grouped_gemm, _ORIGINAL_ATTR, original)
    setattr(gemm, "general_grouped_gemm", _guarded_general_grouped_gemm)
    _patch_cpp_extensions_export(original, _guarded_general_grouped_gemm)
    _patch_imported_grouped_linear(original, _guarded_general_grouped_gemm)


def _raise_if_te_cutlass_grouped_gemm_would_fallback(
    *,
    A: list[torch.Tensor],
    B: list[torch.Tensor],
    out: list[torch.Tensor],
    quantization_params: list[Any | None],
    layout: str,
    gelu: bool,
    use_bias: bool,
) -> None:
    reason = _te_cutlass_grouped_gemm_fallback_reason(
        A=A,
        B=B,
        out=out,
        quantization_params=quantization_params,
        layout=layout,
        gelu=gelu,
        use_bias=use_bias,
    )
    if reason is None:
        return
    raise RuntimeError(
        "ART requires optimized Transformer Engine grouped GEMM, but this "
        f"grouped GEMM call would use the fallback path: {reason}. "
        "Required shape: Hopper SM90 or Blackwell SM100+, BF16/FP16 A/B/out "
        "tensors with matching dtypes, no grouped bias/GELU/debug quantizer "
        "path, and uniform B K dimension divisible by 128."
    )


def _te_cutlass_grouped_gemm_fallback_reason(
    *,
    A: list[torch.Tensor],
    B: list[torch.Tensor],
    out: list[torch.Tensor],
    quantization_params: list[Any | None],
    layout: str,
    gelu: bool,
    use_bias: bool,
) -> str | None:
    torch = _torch()
    # On Hopper (SM90), TE dispatches CUTLASS grouped GEMM directly. On Blackwell
    # SM100/SM103, TE's `general_grouped_gemm` loops per-expert cuBLASLt calls,
    # so `_try_sm10x_torch_grouped_mm` routes eligible BF16 TN/NN calls through
    # PyTorch's single-launch CUTLASS 3.x SM10x `torch._grouped_mm` kernel while
    # cuBLAS 13.3+ also unlocks TE's `nvte_grouped_gemm` GroupedTensor path.
    if not A or not B or not out:
        return "A, B, and out must all be non-empty"
    if len(layout) < 2:
        return f"invalid layout {layout!r}"
    if not torch.cuda.is_available():
        return "CUDA is not available"
    if (device_reason := _grouped_gemm_device_reason(A[0])) is not None:
        return device_reason
    if gelu:
        return "grouped GELU pre-activation output is not supported"
    if use_bias:
        return "grouped bias is not supported"
    if (
        quantization_params
        and quantization_params[0] is not None
        and type(quantization_params[0]).__name__ == "DebugQuantizer"
    ):
        return "Transformer Engine debug quantizer bypasses grouped GEMM"
    if (
        dtype_reason := _dtype_reason(
            _tensor_dtype(A[0], "A[0]"),
            _tensor_dtype(B[0], "B[0]"),
            _tensor_dtype(out[0], "out[0]"),
        )
    ) is not None:
        return dtype_reason
    return _uniform_b_k128_reason(B, transb=layout[1] == "T")


def _grouped_gemm_device_capability(tensor: torch.Tensor) -> tuple[int, int]:
    torch = _torch()
    device = getattr(tensor, "device", None)
    device_index = torch.cuda.current_device()
    if isinstance(device, torch.device) and device.type == "cuda":
        device_index = 0 if device.index is None else device.index
    capability = _DEVICE_CAPABILITIES.get(device_index)
    if capability is None:
        capability = torch.cuda.get_device_capability(device_index)
        _DEVICE_CAPABILITIES[device_index] = capability
    return capability


def _grouped_gemm_device_reason(tensor: torch.Tensor) -> str | None:
    capability = _grouped_gemm_device_capability(tensor)
    if capability != (9, 0) and capability < (10, 0):
        device = getattr(tensor, "device", None)
        device_index = (
            (0 if device.index is None else device.index)
            if isinstance(device, _torch().device) and device.type == "cuda"
            else _torch().cuda.current_device()
        )
        return (
            f"CUDA device {device_index} has capability {capability}, "
            "not SM90 or SM100+"
        )
    return None


def _is_plain_tensor_or_param(tensor: Any) -> bool:
    torch = _torch()
    return type(tensor) in (torch.Tensor, torch.nn.Parameter)


def _as_contiguous_3d_view(tensors: list[torch.Tensor]) -> torch.Tensor | None:
    """Return a zero-copy `[E, R, C]` view if `tensors` share one contiguous backing storage."""
    if not tensors:
        return None
    t0 = tensors[0]
    if not _is_plain_tensor_or_param(t0) or t0.ndim != 2 or not t0.is_contiguous():
        return None
    rows, cols = int(t0.shape[0]), int(t0.shape[1])
    elem_stride = rows * cols
    storage = t0.untyped_storage()
    storage_ptr = storage.data_ptr()
    base_ptr = t0.data_ptr()
    elem_size = t0.element_size()
    step_bytes = elem_stride * elem_size
    if (
        storage.nbytes()
        < (t0.storage_offset() + len(tensors) * elem_stride) * elem_size
    ):
        return None
    for idx, tensor in enumerate(tensors):
        if (
            not _is_plain_tensor_or_param(tensor)
            or tensor.ndim != 2
            or tensor.shape[0] != rows
            or tensor.shape[1] != cols
            or tensor.dtype is not t0.dtype
            or tensor.device != t0.device
            or not tensor.is_contiguous()
            or tensor.untyped_storage().data_ptr() != storage_ptr
            or tensor.data_ptr() != base_ptr + idx * step_bytes
        ):
            return None
    return _torch().as_strided(
        t0,
        size=(len(tensors), rows, cols),
        stride=(elem_stride, cols, 1),
        storage_offset=t0.storage_offset(),
    )


def _resolve_contiguous_3d_weights(
    tensors: list[torch.Tensor],
) -> torch.Tensor | None:
    """Return a contiguous `[E, R, C]` weight tensor, packing frozen Parameters once in-place."""
    view = _as_contiguous_3d_view(tensors)
    if view is not None:
        return view
    torch = _torch()
    if not tensors or not all(
        type(t) is torch.nn.Parameter and not t.requires_grad for t in tensors
    ):
        return None
    t0 = tensors[0]
    if t0.ndim != 2:
        return None
    rows, cols = int(t0.shape[0]), int(t0.shape[1])
    if any(
        t.ndim != 2
        or t.shape[0] != rows
        or t.shape[1] != cols
        or t.dtype is not t0.dtype
        or t.device != t0.device
        for t in tensors
    ):
        return None
    packed = torch.stack([t.contiguous() for t in tensors], dim=0).contiguous()
    for idx, tensor in enumerate(tensors):
        tensor.data = packed[idx]
    return packed


def _as_contiguous_2d_view(tensors: list[torch.Tensor]) -> torch.Tensor | None:
    """Return a zero-copy `[total_rows, C]` view across contiguous non-empty 2D slices."""
    non_empty = [t for t in tensors if t.numel() > 0]
    if not non_empty:
        return None
    t0 = non_empty[0]
    if not _is_plain_tensor_or_param(t0) or t0.ndim != 2 or not t0.is_contiguous():
        return None
    cols = int(t0.shape[1])
    storage = t0.untyped_storage()
    storage_ptr = storage.data_ptr()
    expected_ptr = t0.data_ptr()
    elem_size = t0.element_size()
    total_rows = 0
    for tensor in non_empty:
        if (
            not _is_plain_tensor_or_param(tensor)
            or tensor.ndim != 2
            or tensor.shape[1] != cols
            or tensor.dtype is not t0.dtype
            or tensor.device != t0.device
            or not tensor.is_contiguous()
            or tensor.untyped_storage().data_ptr() != storage_ptr
            or tensor.data_ptr() != expected_ptr
        ):
            return None
        rows = int(tensor.shape[0])
        total_rows += rows
        expected_ptr += rows * cols * elem_size
    if storage.nbytes() < (t0.storage_offset() + total_rows * cols) * elem_size:
        return None
    return _torch().as_strided(
        t0,
        size=(total_rows, cols),
        stride=(cols, 1),
        storage_offset=t0.storage_offset(),
    )


def _try_sm10x_torch_grouped_mm(
    *,
    A: list[torch.Tensor],
    B: list[torch.Tensor],
    out: list[torch.Tensor],
    quantization_params: list[Any | None],
    out_dtype: torch.dtype,
    layout: str,
    m_splits: list[int] | None,
    gelu: bool,
    accumulate: bool,
    use_bias: bool,
    single_output: bool,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]] | None:
    """Dispatch SM100/SM103 BF16 TN/NN grouped GEMMs via single-launch `torch._grouped_mm`."""
    torch = _torch()
    grouped_mm = getattr(torch, "_grouped_mm", None)
    if grouped_mm is None or gelu or use_bias or layout not in ("TN", "NN"):
        return None
    if not A or not B or not out or len(A) != len(B):
        return None
    if any(q is not None for q in quantization_params):
        return None
    if out_dtype is not torch.bfloat16 or A[0].dtype is not torch.bfloat16:
        return None
    if not A[0].is_cuda:
        return None
    if _grouped_gemm_device_capability(A[0])[0] != 10:
        return None
    splits = (
        [int(s) for s in m_splits]
        if m_splits is not None
        else [int(b.shape[0]) for b in B]
    )
    if len(splits) != len(A) or any(s < 0 for s in splits) or not any(splits):
        return None
    if int(A[0].shape[0]) % 8 != 0 or int(A[0].shape[1]) % 8 != 0:
        return None

    with torch.no_grad():
        w_3d = _resolve_contiguous_3d_weights(A)
        if w_3d is None:
            return None
        x_2d = _as_contiguous_2d_view(B)
        if x_2d is None or x_2d.dtype is not torch.bfloat16:
            return None
        out_2d = (
            out[0] if (single_output and len(out) == 1) else _as_contiguous_2d_view(out)
        )
        if (
            out_2d is None
            or not _is_plain_tensor_or_param(out_2d)
            or not out_2d.is_contiguous()
            or out_2d.dtype is not torch.bfloat16
        ):
            return None

        expected_k = int(w_3d.shape[2]) if layout == "TN" else int(w_3d.shape[1])
        expected_n = int(w_3d.shape[1]) if layout == "TN" else int(w_3d.shape[2])
        total_rows = sum(splits)
        if (
            x_2d.device != w_3d.device
            or out_2d.device != w_3d.device
            or int(x_2d.shape[0]) != total_rows
            or int(x_2d.shape[1]) != expected_k
            or int(out_2d.shape[0]) != total_rows
            or int(out_2d.shape[1]) != expected_n
        ):
            return None

        offs = torch.tensor(
            list(itertools.accumulate(splits)),
            dtype=torch.int32,
            device=x_2d.device,
        )
        rhs = w_3d.transpose(1, 2) if layout == "TN" else w_3d
        res = grouped_mm(x_2d, rhs, offs=offs)
        if accumulate:
            out_2d.add_(res)
        else:
            out_2d.copy_(res)

    empty = [torch.empty(0, device=out_2d.device)] * len(A)
    return out, empty, empty


def _tensor_dtype(tensor: torch.Tensor, name: str) -> torch.dtype | str:
    torch = _torch()
    dtype = getattr(tensor, "dtype", None)
    return dtype if isinstance(dtype, torch.dtype) else f"{name} has no torch dtype"


def _dtype_reason(
    a_dtype: torch.dtype | str,
    b_dtype: torch.dtype | str,
    out_dtype: torch.dtype | str,
) -> str | None:
    torch = _torch()
    for dtype in (a_dtype, b_dtype, out_dtype):
        if isinstance(dtype, str):
            return dtype
    if a_dtype != b_dtype or a_dtype != out_dtype:
        return f"dtype mismatch A={a_dtype}, B={b_dtype}, out={out_dtype}"
    if a_dtype not in {torch.bfloat16, torch.float16}:
        return f"dtype {a_dtype} is not BF16 or FP16"
    return None


def _uniform_b_k128_reason(B: list[torch.Tensor], *, transb: bool) -> str | None:
    k_dim = 0 if transb else 1
    expected_k: int | None = None
    for index, tensor in enumerate(B):
        shape = tuple(getattr(tensor, "shape", ()))
        if len(shape) <= k_dim:
            return f"B[{index}] shape {shape} has no K dimension"
        k_value = int(shape[k_dim])
        if expected_k is None:
            expected_k = k_value
            if expected_k % 128 != 0:
                return f"B K dimension {expected_k} is not divisible by 128"
        elif k_value != expected_k:
            return (
                f"B K dimension is not uniform: B[0] has {expected_k}, "
                f"B[{index}] has {k_value}"
            )
    return None


def _patch_imported_grouped_linear(original: Any, guarded: Any) -> None:
    for module_name in (
        "transformer_engine.pytorch.module.grouped_linear",
        "transformer_engine.pytorch.module.linear",
    ):
        module = sys.modules.get(module_name)
        if (
            module is not None
            and getattr(module, "general_grouped_gemm", None) is original
        ):
            setattr(module, "general_grouped_gemm", guarded)


def _patch_cpp_extensions_export(original: Any, guarded: Any) -> None:
    module = sys.modules.get("transformer_engine.pytorch.cpp_extensions")
    if module is not None and getattr(module, "general_grouped_gemm", None) is original:
        setattr(module, "general_grouped_gemm", guarded)


def release_transient_moe_dispatcher_state(mlp: Any) -> None:
    """Release MCore ``_HybridEPManager`` transient tensor refs after combine."""
    dispatcher = getattr(mlp, "token_dispatcher", None)
    comm_manager = getattr(dispatcher, "_comm_manager", None)
    if comm_manager is None:
        return
    for attr in ("token_probs", "dispatched_probs", "routing_map", "tokens_per_expert"):
        if hasattr(comm_manager, attr):
            setattr(comm_manager, attr, None)


def expert_tp_group(tp_group: Any | None, pg_collection: Any | None) -> Any | None:
    if tp_group is not None or pg_collection is None:
        return tp_group
    return pg_collection.expt_tp


def normalize_m_splits(
    tokens_per_expert: list[int] | Any,
    num_gemms: int,
    *,
    owner: str = "FrozenGroupedLinear",
) -> list[int]:
    torch = _torch()
    if isinstance(tokens_per_expert, torch.Tensor):
        splits = [int(v) for v in tokens_per_expert.detach().cpu().tolist()]
    else:
        splits = [int(v) for v in tokens_per_expert]
    if len(splits) != num_gemms:
        raise ValueError(
            f"{owner} expected {num_gemms} expert splits, got {len(splits)}."
        )
    return splits


def grouped_gemm_bf16(
    x: Any,
    w_bf16: Any,
    m_splits: list[int],
    *,
    trans_w: bool,
    grad: bool,
) -> Any:
    """Execute BF16 grouped GEMM via TE CUTLASS on CUDA (or PyTorch loop on CPU)."""
    torch = _torch()
    import torch.nn.functional as F

    num_gemms = int(w_bf16.shape[0])
    out_dim = int(w_bf16.shape[1] if trans_w else w_bf16.shape[2])
    total_rows = int(x.shape[0])
    if total_rows == 0 or not any(m_splits):
        return x.new_zeros((total_rows, out_dim))

    if not x.is_cuda:
        chunks = torch.split(x, m_splits, dim=0)
        parts = []
        for idx, chunk in enumerate(chunks):
            if chunk.shape[0] == 0:
                parts.append(chunk.new_empty((0, out_dim)))
            elif trans_w:
                parts.append(F.linear(chunk, w_bf16[idx]))
            else:
                parts.append(chunk @ w_bf16[idx])
        return torch.cat(parts, dim=0)

    from transformer_engine.pytorch.cpp_extensions import general_grouped_gemm

    x_contig = x.contiguous()
    out = torch.empty((total_rows, out_dim), device=x.device, dtype=x.dtype)
    w_list = list(w_bf16.unbind(0))
    x_list = list(torch.split(x_contig, m_splits, dim=0))
    out_list = list(torch.split(out, m_splits, dim=0))
    general_grouped_gemm(
        w_list,
        x_list,
        out_list,
        [None] * num_gemms,
        x.dtype,
        layout="TN" if trans_w else "NN",
        m_splits=m_splits,
        grad=grad,
        single_output=False,
    )
    return out


def _torch() -> Any:
    import torch

    return torch
