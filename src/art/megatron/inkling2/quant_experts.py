from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import copy
from functools import partial
import os
from typing import Any, Literal, cast
import weakref

from megatron.core.transformer.moe.experts import TEGroupedMLP
from megatron.core.utils import get_pg_size
import torch
from torch import Tensor

from art.megatron.inkling2.quant_dequant import (
    _GLOBAL_INKLING2_SCRATCH_POOL,
    MXFP8_BLOCK_SIZE,
    NVFP4_BLOCK_SIZE,
    StaticScratchPool,
    dequant_mxfp8_3d_to_bf16,
    dequant_nvfp4_3d_to_bf16,
)
from art.megatron.runtime.te_cutlass_grouped_gemm import (
    expert_tp_group,
    grouped_gemm_bf16,
    normalize_m_splits,
)

INKLING2_QUANT_DEQUANT_MODE_ENV = "ART_INKLING2_QUANT_DEQUANT_MODE"
QuantDequantMode = Literal["auto", "baseline", "coalesced", "cache"]
_VALID_DEQUANT_MODES = frozenset({"auto", "baseline", "coalesced", "cache"})
# Minimum HBM headroom to retain AFTER inserting a cached BF16 weight tensor.
_BF16_CACHE_MIN_HEADROOM_BYTES = 32 * (1024**3)
_BF16_CACHE_MIN_HEADROOM_FRAC = 0.30
# Skip populating persistent BF16 cache on tiny memory-planner probe shapes.
_BF16_CACHE_MIN_DISPATCHED_ROWS = 4096
_ALL_QUANT_LINEARS: weakref.WeakSet[FrozenQuantGroupedLinear] = weakref.WeakSet()


def resolve_quant_dequant_mode(raw: str | None = None) -> QuantDequantMode:
    value = (
        (
            os.environ.get(INKLING2_QUANT_DEQUANT_MODE_ENV, "auto")
            if raw is None
            else raw
        )
        .strip()
        .lower()
    )
    if value in _VALID_DEQUANT_MODES:
        return cast(QuantDequantMode, value)
    raise ValueError(
        f"{INKLING2_QUANT_DEQUANT_MODE_ENV} must be one of "
        f"{sorted(_VALID_DEQUANT_MODES)}, got {value!r}."
    )


def _available_cuda_bytes(device: torch.device) -> tuple[int, int]:
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    cached_free = max(
        0,
        int(torch.cuda.memory_reserved(device))
        - int(torch.cuda.memory_allocated(device)),
    )
    return int(free_bytes) + cached_free, int(total_bytes)


def _can_allocate_bf16_cache(device: torch.device, entry_bytes: int) -> bool:
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    avail, total = _available_cuda_bytes(device)
    min_headroom = max(
        _BF16_CACHE_MIN_HEADROOM_BYTES,
        int(total * _BF16_CACHE_MIN_HEADROOM_FRAC),
    )
    return (avail - entry_bytes) >= min_headroom


def clear_inkling2_bf16_weight_cache(device: torch.device | None = None) -> int:
    """Release all cached dequantized BF16 expert weights (e.g. before 262K contexts)."""
    freed = 0
    for mod in list(_ALL_QUANT_LINEARS):
        freed += mod.clear_bf16_cache(device=device)
    return freed


def _tensor_version_sig(
    weight_q: Tensor,
    scale: Tensor,
    amax: Tensor | None,
    denom: Tensor | None,
) -> tuple[int, int, int, int, int, int, int, int]:
    return (
        int(weight_q.data_ptr()),
        int(weight_q._version),
        int(scale.data_ptr()),
        int(scale._version),
        0 if amax is None else int(amax.data_ptr()),
        0 if amax is None else int(amax._version),
        0 if denom is None else int(denom.data_ptr()),
        0 if denom is None else int(denom._version),
    )


def _relocate_tensor(
    tensor: Tensor,
    *,
    dtype: torch.dtype,
    target_device: torch.device,
    materialize_from_meta: bool,
    fill_value: int | float | None = None,
) -> Tensor:
    if materialize_from_meta:
        if fill_value is None:
            return torch.empty(tensor.shape, dtype=dtype, device=target_device)
        if fill_value == 0:
            return torch.zeros(tensor.shape, dtype=dtype, device=target_device)
        if fill_value == 1:
            return torch.ones(tensor.shape, dtype=dtype, device=target_device)
        return torch.full(tensor.shape, fill_value, dtype=dtype, device=target_device)
    return tensor.to(device=target_device, dtype=dtype).contiguous()


def _resolve_etp_shard_size(full_size: int, tp_group: Any | None, *, label: str) -> int:
    etp_size = get_pg_size(tp_group) if tp_group is not None else 1
    if full_size % etp_size != 0:
        raise ValueError(f"{label} ({full_size}) not divisible by ETP ({etp_size}).")
    return full_size // etp_size


def _dequant_to_scratch(
    weight_q: Tensor,
    scale: Tensor,
    amax: Tensor | None,
    denom: Tensor | None,
    *,
    quant_format: str,
    out_features: int,
    in_features: int,
    scratch_pool: StaticScratchPool,
    m_splits: Sequence[int] | None = None,
    coalesced: bool = True,
) -> Tensor:
    scratch = scratch_pool.get(
        (int(weight_q.shape[0]), out_features, in_features),
        device=weight_q.device,
    )
    if quant_format == "nvfp4":
        assert amax is not None and denom is not None
        return dequant_nvfp4_3d_to_bf16(
            weight_q,
            scale,
            amax,
            denom,
            out=scratch,
            m_splits=m_splits if coalesced else None,
            coalesced=coalesced,
        )
    return dequant_mxfp8_3d_to_bf16(
        weight_q,
        scale,
        out=scratch,
        m_splits=m_splits if coalesced else None,
        coalesced=coalesced,
    )


def _resolve_dequantized_weight(
    weight_q: Tensor,
    scale: Tensor,
    amax: Tensor | None,
    denom: Tensor | None,
    *,
    quant_format: str,
    out_features: int,
    in_features: int,
    m_splits: Sequence[int],
    scratch_pool: StaticScratchPool,
    owner: FrozenQuantGroupedLinear | None,
    mode: QuantDequantMode,
    dispatched_rows: int,
) -> Tensor:
    if mode == "baseline":
        return _dequant_to_scratch(
            weight_q,
            scale,
            amax,
            denom,
            quant_format=quant_format,
            out_features=out_features,
            in_features=in_features,
            scratch_pool=scratch_pool,
            m_splits=None,
            coalesced=False,
        )

    if mode in ("auto", "cache") and owner is not None:
        cached = owner._get_or_populate_bf16_cache(
            weight_q,
            scale,
            amax,
            denom,
            allow_populate=dispatched_rows >= _BF16_CACHE_MIN_DISPATCHED_ROWS,
        )
        if cached is not None:
            return cached

    return _dequant_to_scratch(
        weight_q,
        scale,
        amax,
        denom,
        quant_format=quant_format,
        out_features=out_features,
        in_features=in_features,
        scratch_pool=scratch_pool,
        m_splits=m_splits,
        coalesced=True,
    )


class _FrozenQuantGroupedGemm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: Tensor,
        weight_q: Tensor,
        scale: Tensor,
        amax: Tensor | None,
        denom: Tensor | None,
        quant_format: str,
        in_features: int,
        out_features: int,
        m_splits: list[int],
        scratch_pool: StaticScratchPool,
        owner: FrozenQuantGroupedLinear | None,
        mode: QuantDequantMode,
    ) -> Tensor:
        ctx.quant_format = quant_format
        ctx.in_features = in_features
        ctx.out_features = out_features
        ctx.m_splits = m_splits
        ctx.scratch_pool = scratch_pool
        ctx.owner = owner
        ctx.mode = mode
        if amax is not None and denom is not None:
            ctx.save_for_backward(weight_q, scale, amax, denom)
        else:
            ctx.save_for_backward(weight_q, scale)

        if x.shape[0] == 0 or not any(m_splits):
            return x.new_zeros((x.shape[0], out_features))

        w_bf16 = _resolve_dequantized_weight(
            weight_q,
            scale,
            amax,
            denom,
            quant_format=quant_format,
            out_features=out_features,
            in_features=in_features,
            m_splits=m_splits,
            scratch_pool=scratch_pool,
            owner=owner,
            mode=mode,
            dispatched_rows=int(x.shape[0]),
        )
        return grouped_gemm_bf16(x, w_bf16, m_splits, trans_w=True, grad=False)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        (grad_out,) = cast(tuple[Tensor], grad_outputs)
        saved = ctx.saved_tensors
        weight_q, scale = saved[0], saved[1]
        in_features = ctx.in_features
        out_features = ctx.out_features
        if grad_out.shape[0] == 0 or not any(ctx.m_splits):
            return (
                grad_out.new_zeros((grad_out.shape[0], in_features)),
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
        amax, denom = (
            (saved[2], saved[3]) if ctx.quant_format == "nvfp4" else (None, None)
        )
        w_bf16 = _resolve_dequantized_weight(
            weight_q,
            scale,
            amax,
            denom,
            quant_format=ctx.quant_format,
            out_features=out_features,
            in_features=in_features,
            m_splits=ctx.m_splits,
            scratch_pool=ctx.scratch_pool,
            owner=ctx.owner,
            mode=ctx.mode,
            dispatched_rows=int(grad_out.shape[0]),
        )
        grad_x = grouped_gemm_bf16(
            grad_out.contiguous(), w_bf16, ctx.m_splits, trans_w=False, grad=True
        )
        return (
            grad_x,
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


class FrozenQuantGroupedLinear(torch.nn.Module):
    def __init__(
        self,
        num_gemms: int,
        in_features: int,
        out_features: int,
        *,
        config: Any,
        quant_format: Literal["nvfp4", "mxfp8"],
        compute_dtype: torch.dtype | None = None,
        scratch_pool: StaticScratchPool | None = None,
        is_expert: bool = True,
        tp_group: Any | None = None,
        parallel_mode: str = "column",
    ) -> None:
        super().__init__()
        if quant_format not in ("nvfp4", "mxfp8"):
            raise ValueError(f"Unsupported quant_format={quant_format!r}")
        block = NVFP4_BLOCK_SIZE if quant_format == "nvfp4" else MXFP8_BLOCK_SIZE
        if in_features % block != 0:
            raise ValueError(
                f"FrozenQuantGroupedLinear ({quant_format}) requires in_features "
                f"divisible by {block}, got {in_features}."
            )
        self.config = config
        self.quant_format = quant_format
        self.num_gemms = int(num_gemms)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.input_size = self.in_features
        self.output_size = self.out_features
        self.compute_dtype = (
            compute_dtype if compute_dtype is not None else torch.bfloat16
        )
        self.is_expert = bool(is_expert)
        self.tp_group = tp_group
        self.parallel_mode = parallel_mode
        self._scratch_pool = (
            scratch_pool if scratch_pool is not None else _GLOBAL_INKLING2_SCRATCH_POOL
        )
        self._bf16_cache_tensor: Tensor | None = None
        self._bf16_cache_sig: tuple[int, int, int, int, int, int, int, int] | None = (
            None
        )
        _ALL_QUANT_LINEARS.add(self)

        if quant_format == "nvfp4":
            self._weight_q = torch.empty(
                (self.num_gemms, self.out_features, self.in_features // 2),
                dtype=torch.uint8,
            )
            self._scale = torch.zeros(
                (
                    self.num_gemms,
                    self.out_features,
                    self.in_features // NVFP4_BLOCK_SIZE,
                ),
                dtype=torch.float8_e4m3fn,
            )
            self._amax: Tensor | None = torch.ones(
                (self.num_gemms,), dtype=torch.float32
            )
            self._outer_denom: Tensor | None = torch.ones((1,), dtype=torch.float32)
        else:
            self._weight_q = torch.empty(
                (self.num_gemms, self.out_features, self.in_features),
                dtype=torch.float8_e4m3fn,
            )
            self._scale = torch.full(
                (
                    self.num_gemms,
                    self.out_features,
                    self.in_features // MXFP8_BLOCK_SIZE,
                ),
                127,
                dtype=torch.uint8,
            )
            self._amax = None
            self._outer_denom = None

        self._bind_per_expert_buffer_views()

    def _storage_dtypes(self) -> tuple[torch.dtype, torch.dtype]:
        if self.quant_format == "nvfp4":
            return torch.uint8, torch.float8_e4m3fn
        return torch.float8_e4m3fn, torch.uint8

    def validate_storage_dtypes(self) -> None:
        expected_w, expected_s = self._storage_dtypes()
        if self._weight_q.dtype != expected_w:
            raise RuntimeError(
                f"Inkling2 frozen {self.quant_format.upper()} expert weights lost "
                f"{expected_w} dtype (got {self._weight_q.dtype})."
            )
        if self._scale.dtype != expected_s:
            raise RuntimeError(
                f"Inkling2 frozen {self.quant_format.upper()} expert scales lost "
                f"{expected_s} dtype (got {self._scale.dtype})."
            )
        if self._amax is not None and self._amax.dtype != torch.float32:
            raise RuntimeError(
                f"Inkling2 frozen NVFP4 expert amax lost float32 dtype (got {self._amax.dtype})."
            )
        if self._outer_denom is not None and self._outer_denom.dtype != torch.float32:
            raise RuntimeError(
                "Inkling2 frozen NVFP4 expert outer_scale_denominator lost float32 dtype "
                f"(got {self._outer_denom.dtype})."
            )

    def _bind_per_expert_buffer_views(self) -> None:
        partition_dim = 0 if self.parallel_mode == "column" else 1
        if self._outer_denom is not None:
            setattr(self._outer_denom, "is_expert", True)
            self._buffers["outer_scale_denominator"] = self._outer_denom
            self._non_persistent_buffers_set.add("outer_scale_denominator")
        for idx in range(self.num_gemms):
            w_view = self._weight_q[idx]
            s_view = self._scale[idx]
            setattr(w_view, "is_expert", True)
            setattr(s_view, "is_expert", True)
            setattr(w_view, "partition_dim", partition_dim)
            setattr(s_view, "partition_dim", partition_dim)
            paired: list[Tensor] = [s_view]
            if self._amax is not None and self._outer_denom is not None:
                a_view = self._amax[idx : idx + 1]
                setattr(a_view, "is_expert", True)
                self._buffers[f"amax{idx}"] = a_view
                self._non_persistent_buffers_set.add(f"amax{idx}")
                paired.extend((a_view, self._outer_denom))
            setattr(w_view, "_art_paired_buffers", tuple(paired))
            self._buffers[f"weight{idx}"] = w_view
            self._buffers[f"scale{idx}"] = s_view
            self._non_persistent_buffers_set.add(f"scale{idx}")

    def clear_bf16_cache(self, *, device: torch.device | None = None) -> int:
        cached = self._bf16_cache_tensor
        if cached is None:
            return 0
        if device is not None and cached.device != device:
            return 0
        nbytes = int(cached.numel() * cached.element_size())
        self._bf16_cache_tensor = None
        self._bf16_cache_sig = None
        return nbytes

    def _get_or_populate_bf16_cache(
        self,
        weight_q: Tensor,
        scale: Tensor,
        amax: Tensor | None,
        denom: Tensor | None,
        *,
        allow_populate: bool,
    ) -> Tensor | None:
        sig = _tensor_version_sig(weight_q, scale, amax, denom)
        cached = self._bf16_cache_tensor
        if cached is not None and self._bf16_cache_sig == sig:
            return cached
        if cached is not None:
            self._bf16_cache_tensor = None
            self._bf16_cache_sig = None
        if not allow_populate or not weight_q.is_cuda:
            return None
        entry_bytes = self.num_gemms * self.out_features * self.in_features * 2
        if not _can_allocate_bf16_cache(weight_q.device, entry_bytes):
            return None
        try:
            buf = torch.empty(
                (self.num_gemms, self.out_features, self.in_features),
                dtype=torch.bfloat16,
                device=weight_q.device,
            )
            if self.quant_format == "nvfp4":
                assert amax is not None and denom is not None
                dequant_nvfp4_3d_to_bf16(
                    weight_q, scale, amax, denom, out=buf, m_splits=None, coalesced=True
                )
            else:
                dequant_mxfp8_3d_to_bf16(
                    weight_q, scale, out=buf, m_splits=None, coalesced=True
                )
        except torch.cuda.OutOfMemoryError:
            self.clear_bf16_cache()
            return None
        self._bf16_cache_tensor = buf
        self._bf16_cache_sig = sig
        return buf

    def _relocate_storage(
        self,
        *,
        target_device: torch.device,
        materialize_from_meta: bool,
    ) -> None:
        self.clear_bf16_cache()
        w_dtype, s_dtype = self._storage_dtypes()
        self._weight_q = _relocate_tensor(
            self._weight_q,
            dtype=w_dtype,
            target_device=target_device,
            materialize_from_meta=materialize_from_meta,
        )
        self._scale = _relocate_tensor(
            self._scale,
            dtype=s_dtype,
            target_device=target_device,
            materialize_from_meta=materialize_from_meta,
            fill_value=0 if self.quant_format == "nvfp4" else 127,
        )
        if self._amax is not None:
            self._amax = _relocate_tensor(
                self._amax,
                dtype=torch.float32,
                target_device=target_device,
                materialize_from_meta=materialize_from_meta,
                fill_value=1,
            )
        if self._outer_denom is not None:
            self._outer_denom = _relocate_tensor(
                self._outer_denom,
                dtype=torch.float32,
                target_device=target_device,
                materialize_from_meta=materialize_from_meta,
                fill_value=1,
            )
        self._bind_per_expert_buffer_views()

    def _apply(
        self, fn: Callable[[Tensor], Tensor], recurse: bool = True
    ) -> FrozenQuantGroupedLinear:
        """Preserve exact quantized storage dtypes across ``Float16Module.bfloat16()``."""
        if recurse:
            for module in self.children():
                module._apply(fn)

        cur_device = self._weight_q.device
        target_device = fn(
            torch.empty(0, dtype=torch.float32, device=cur_device)
        ).device
        if target_device != cur_device:
            self._relocate_storage(
                target_device=target_device,
                materialize_from_meta=cur_device.type == "meta",
            )
        return self

    def forward(self, x: Tensor, m_splits: list[int] | Tensor) -> tuple[Tensor, None]:
        splits = normalize_m_splits(
            m_splits, self.num_gemms, owner="FrozenQuantGroupedLinear"
        )
        if x.dtype != self.compute_dtype:
            x = x.to(self.compute_dtype)
        mode = resolve_quant_dequant_mode()
        out = _FrozenQuantGroupedGemm.apply(
            x,
            self._weight_q,
            self._scale,
            self._amax,
            self._outer_denom,
            self.quant_format,
            self.in_features,
            self.out_features,
            splits,
            self._scratch_pool,
            self,
            mode,
        )
        return cast(Tensor, out), None

    def backward_dw(self) -> None:
        return None


class FrozenQuantColumnParallelGroupedLinear(FrozenQuantGroupedLinear):
    def __init__(
        self,
        num_gemms: int,
        input_size: int,
        output_size: int,
        *,
        config: Any,
        quant_format: Literal["nvfp4", "mxfp8"] = "nvfp4",
        tp_group: Any | None = None,
        is_expert: bool = True,
        pg_collection: Any | None = None,
        **_: Any,
    ) -> None:
        tp_group = expert_tp_group(tp_group, pg_collection)
        local_out = _resolve_etp_shard_size(
            output_size,
            tp_group,
            label="FrozenQuantColumnParallelGroupedLinear output_size",
        )
        super().__init__(
            num_gemms=num_gemms,
            in_features=input_size,
            out_features=local_out,
            config=config,
            quant_format=quant_format,
            is_expert=is_expert,
            tp_group=tp_group,
            parallel_mode="column",
        )


class FrozenQuantRowParallelGroupedLinear(FrozenQuantGroupedLinear):
    def __init__(
        self,
        num_gemms: int,
        input_size: int,
        output_size: int,
        *,
        config: Any,
        quant_format: Literal["nvfp4", "mxfp8"] = "nvfp4",
        tp_group: Any | None = None,
        is_expert: bool = True,
        pg_collection: Any | None = None,
        **_: Any,
    ) -> None:
        tp_group = expert_tp_group(tp_group, pg_collection)
        local_in = _resolve_etp_shard_size(
            input_size,
            tp_group,
            label="FrozenQuantRowParallelGroupedLinear input_size",
        )
        super().__init__(
            num_gemms=num_gemms,
            in_features=local_in,
            out_features=output_size,
            config=config,
            quant_format=quant_format,
            is_expert=is_expert,
            tp_group=tp_group,
            parallel_mode="row",
        )


class FrozenQuantTEGroupedMLP(TEGroupedMLP):
    def __init__(
        self,
        num_local_experts: int,
        config: Any,
        submodules: Any,
        pg_collection: Any | None = None,
        name: str | None = None,
        quant_format: Literal["nvfp4", "mxfp8"] = "nvfp4",
    ) -> None:
        self.quant_format = quant_format
        q_submodules = copy(submodules)
        q_submodules.linear_fc1 = partial(
            FrozenQuantColumnParallelGroupedLinear, quant_format=quant_format
        )
        q_submodules.linear_fc2 = partial(
            FrozenQuantRowParallelGroupedLinear, quant_format=quant_format
        )
        super().__init__(
            num_local_experts,
            config,
            q_submodules,
            pg_collection=pg_collection,
            name=name,
        )


__all__ = [
    "FrozenQuantColumnParallelGroupedLinear",
    "FrozenQuantGroupedLinear",
    "FrozenQuantRowParallelGroupedLinear",
    "FrozenQuantTEGroupedMLP",
    "INKLING2_QUANT_DEQUANT_MODE_ENV",
    "QuantDequantMode",
    "clear_inkling2_bf16_weight_cache",
    "resolve_quant_dequant_mode",
]
