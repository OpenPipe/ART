from __future__ import annotations

from typing import Any, cast

import torch
from torch import Tensor
import torch.distributed as dist

from .fla_autotune import ensure_blackwell_fwd_h_configs
from .fla_tilelang import ensure_tilelang_varlen_bwd

_MAX_ALL_GATHER_SUMMARY_BYTES = 256 * 1024 * 1024
_MAX_RECOMPUTE_LOCAL_INITIAL_BYTES = 16 * 1024 * 1024


def chunk_gated_delta_rule_native_cp(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    g: Tensor,
    beta: Tensor,
    initial_state: Tensor,
    group: Any,
    output_final_state: bool,
    cu_seqlens: Tensor | None = None,
    cu_seqlens_cpu: Tensor | None = None,
    lengths_by_rank_cpu: Tensor | None = None,
    scale: float | None = None,
    precomputed_local_initial: Tensor | None = None,
    capture_local_initial: list[Tensor] | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Run FLA gated-delta recurrence on one CP-sharded logical chain.

    This is the ART-owned extension missing from FLA's public CP surface:
    parent recurrent state is injected at rank 0, FLA summary scans seed every
    rank-local shard, and chain-tail state is emitted on every rank.
    """

    if group is None:
        raise ValueError("native FLA CP GDN requires a process group")
    if not dist.is_available() or not dist.is_initialized():  # ty: ignore[possibly-missing-attribute]
        raise RuntimeError("torch.distributed must be initialized for native FLA CP")
    if q.ndim != 4 or int(q.shape[0]) != 1:
        raise ValueError(f"q must be [1, T, H, K], got {tuple(q.shape)}")
    if tuple(k.shape) != tuple(q.shape):
        raise ValueError(f"k shape must match q, got {tuple(k.shape)}")
    if v.ndim != 4 or tuple(v.shape[:3]) != tuple(q.shape[:3]):
        raise ValueError(f"v must be [1, T, H, V], got {tuple(v.shape)}")
    if tuple(g.shape) != tuple(q.shape[:3]):
        raise ValueError(f"g must be [1, T, H], got {tuple(g.shape)}")
    if tuple(beta.shape) != tuple(q.shape[:3]):
        raise ValueError(f"beta must be [1, T, H], got {tuple(beta.shape)}")
    if int(q.shape[1]) <= 0:
        raise ValueError("native FLA CP GDN currently requires non-empty rank shards")
    if initial_state.ndim != 4:
        raise ValueError(
            f"initial_state must be [N, H, K, V], got {tuple(initial_state.shape)}"
        )
    if cu_seqlens is None and int(initial_state.shape[0]) != 1:
        raise ValueError("single-chain native FLA CP requires one initial state")
    if cu_seqlens is not None:
        if cu_seqlens_cpu is None:
            raise ValueError("native FLA CP varlen requires CPU cu_seqlens metadata")
        if cu_seqlens.ndim != 1:
            raise ValueError(
                f"cu_seqlens must be rank 1, got {tuple(cu_seqlens.shape)}"
            )
        if cu_seqlens_cpu.ndim != 1:
            raise ValueError(
                f"cu_seqlens_cpu must be rank 1, got {tuple(cu_seqlens_cpu.shape)}"
            )
        if cu_seqlens_cpu.device.type != "cpu":
            raise ValueError("native FLA CP cu_seqlens_cpu must stay on CPU")
        if int(cu_seqlens.numel()) != int(initial_state.shape[0]) + 1:
            raise ValueError(
                "cu_seqlens entries must equal initial_state batch + 1, got "
                f"{int(cu_seqlens.numel())} and {int(initial_state.shape[0])}"
            )
        if int(cu_seqlens_cpu.numel()) != int(cu_seqlens.numel()):
            raise ValueError(
                "cu_seqlens_cpu entries must match cu_seqlens, got "
                f"{int(cu_seqlens_cpu.numel())} and {int(cu_seqlens.numel())}"
            )
    if tuple(initial_state.shape[1:3]) != tuple(q.shape[2:4]):
        raise ValueError(
            "initial_state H/K must match q, got "
            f"{tuple(initial_state.shape)} for q {tuple(q.shape)}"
        )
    if int(initial_state.shape[-1]) != int(v.shape[-1]):
        raise ValueError(
            "initial_state V must match v, got "
            f"{tuple(initial_state.shape)} for v {tuple(v.shape)}"
        )
    if scale is None:
        scale = float(k.shape[-1] ** -0.5)
    if lengths_by_rank_cpu is None:
        raise ValueError("native FLA CP requires static all-rank sequence lengths")
    if lengths_by_rank_cpu.device.type != "cpu":
        raise ValueError("native FLA CP lengths_by_rank_cpu must stay on CPU")
    if tuple(lengths_by_rank_cpu.shape) != (
        dist.get_world_size(group),  # ty: ignore[possibly-missing-attribute]
        int(initial_state.shape[0]),
    ):
        raise ValueError(
            "native FLA CP lengths_by_rank_cpu must be [world_size, segments], got "
            f"{tuple(lengths_by_rank_cpu.shape)}"
        )
    if not _fla_chunk_boundaries_aligned_cpu(lengths_by_rank_cpu):
        raise ValueError(
            "native FLA CP GDN requires 64-token aligned non-final rank "
            f"boundaries; lengths_by_rank={lengths_by_rank_cpu.tolist()}"
        )
    return _NativeCpChunkGatedDeltaRule.apply(
        q,
        k,
        v,
        g,
        beta,
        initial_state,
        cu_seqlens,
        cu_seqlens_cpu,
        group,
        bool(output_final_state),
        float(scale),
        precomputed_local_initial,
        capture_local_initial,
    )


def chunk_gated_delta_rule_native_cp_with_snapshots(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    g: Tensor,
    beta: Tensor,
    initial_state: Tensor,
    group: Any,
    output_final_state: bool,
    snapshot_slot_by_chunk: Tensor | None = None,
    final_snapshot_slot_by_seq: Tensor | None = None,
    num_snapshots: int = 0,
    cu_seqlens: Tensor | None = None,
    cu_seqlens_cpu: Tensor | None = None,
    lengths_by_rank_cpu: Tensor | None = None,
    scale: float | None = None,
    precomputed_local_initial: Tensor | None = None,
    capture_local_initial: list[Tensor] | None = None,
) -> tuple[Tensor, Tensor | None, Tensor]:
    """Run native FLA CP gated-delta recurrence with fused chunk-boundary FP32 snapshots."""
    if group is None:
        raise ValueError("native FLA CP GDN requires a process group")
    if not dist.is_available() or not dist.is_initialized():  # ty: ignore[possibly-missing-attribute]
        raise RuntimeError("torch.distributed must be initialized for native FLA CP")
    if q.ndim != 4 or int(q.shape[0]) != 1:
        raise ValueError(f"q must be [1, T, H, K], got {tuple(q.shape)}")
    if tuple(k.shape) != tuple(q.shape):
        raise ValueError(f"k shape must match q, got {tuple(k.shape)}")
    if v.ndim != 4 or tuple(v.shape[:3]) != tuple(q.shape[:3]):
        raise ValueError(f"v must be [1, T, H, V], got {tuple(v.shape)}")
    if tuple(g.shape) != tuple(q.shape[:3]):
        raise ValueError(f"g must be [1, T, H], got {tuple(g.shape)}")
    if tuple(beta.shape) != tuple(q.shape[:3]):
        raise ValueError(f"beta must be [1, T, H], got {tuple(beta.shape)}")
    if int(q.shape[1]) <= 0:
        raise ValueError("native FLA CP GDN currently requires non-empty rank shards")
    if initial_state.ndim != 4:
        raise ValueError(
            f"initial_state must be [N, H, K, V], got {tuple(initial_state.shape)}"
        )
    if cu_seqlens is None and int(initial_state.shape[0]) != 1:
        raise ValueError("single-chain native FLA CP requires one initial state")
    if cu_seqlens is not None:
        if cu_seqlens_cpu is None:
            raise ValueError("native FLA CP varlen requires CPU cu_seqlens metadata")
        if cu_seqlens.ndim != 1 or cu_seqlens_cpu.ndim != 1:
            raise ValueError("cu_seqlens and cu_seqlens_cpu must be rank 1")
        if cu_seqlens_cpu.device.type != "cpu":
            raise ValueError("native FLA CP cu_seqlens_cpu must stay on CPU")
        if int(cu_seqlens.numel()) != int(initial_state.shape[0]) + 1:
            raise ValueError(
                "cu_seqlens entries must equal initial_state batch + 1, got "
                f"{int(cu_seqlens.numel())} and {int(initial_state.shape[0])}"
            )
        if int(cu_seqlens_cpu.numel()) != int(cu_seqlens.numel()):
            raise ValueError(
                "cu_seqlens_cpu entries must match cu_seqlens, got "
                f"{int(cu_seqlens_cpu.numel())} and {int(cu_seqlens.numel())}"
            )
    if tuple(initial_state.shape[1:3]) != tuple(q.shape[2:4]):
        raise ValueError(
            "initial_state H/K must match q, got "
            f"{tuple(initial_state.shape)} for q {tuple(q.shape)}"
        )
    if int(initial_state.shape[-1]) != int(v.shape[-1]):
        raise ValueError(
            "initial_state V must match v, got "
            f"{tuple(initial_state.shape)} for v {tuple(v.shape)}"
        )
    if scale is None:
        scale = float(k.shape[-1] ** -0.5)
    if lengths_by_rank_cpu is None:
        raise ValueError("native FLA CP requires static all-rank sequence lengths")
    if lengths_by_rank_cpu.device.type != "cpu":
        raise ValueError("native FLA CP lengths_by_rank_cpu must stay on CPU")
    if tuple(lengths_by_rank_cpu.shape) != (
        dist.get_world_size(group),  # ty: ignore[possibly-missing-attribute]
        int(initial_state.shape[0]),
    ):
        raise ValueError(
            "native FLA CP lengths_by_rank_cpu must be [world_size, segments], got "
            f"{tuple(lengths_by_rank_cpu.shape)}"
        )
    if not _fla_chunk_boundaries_aligned_cpu(lengths_by_rank_cpu):
        raise ValueError(
            "native FLA CP GDN requires 64-token aligned non-final rank "
            f"boundaries; lengths_by_rank={lengths_by_rank_cpu.tolist()}"
        )
    return _NativeCpChunkGatedDeltaRuleWithSnapshots.apply(
        q,
        k,
        v,
        g,
        beta,
        initial_state,
        cu_seqlens,
        cu_seqlens_cpu,
        group,
        bool(output_final_state),
        float(scale),
        snapshot_slot_by_chunk,
        final_snapshot_slot_by_seq,
        int(num_snapshots),
        precomputed_local_initial,
        capture_local_initial,
    )


def _fla_chunk_boundaries_aligned_cpu(lengths_by_rank: Tensor) -> bool:
    if int(lengths_by_rank.shape[0]) <= 1:
        return True
    starts = torch.cumsum(lengths_by_rank, dim=0)[:-1]
    return bool(torch.all(starts.remainder(64) == 0).item())


class _NativeCpChunkGatedDeltaRule(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        g: Tensor,
        beta: Tensor,
        initial_state: Tensor,
        cu_seqlens: Tensor | None,
        cu_seqlens_cpu: Tensor | None,
        group: Any,
        output_final_state: bool,
        scale: float,
        precomputed_local_initial: Tensor | None = None,
        capture_local_initial: list[Tensor] | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        ensure_blackwell_fwd_h_configs()
        ensure_tilelang_varlen_bwd()
        from fla.ops.utils import chunk_local_cumsum, prepare_chunk_indices

        from .fp32_fwd import fp32_chunk_fwd_h, fp32_chunk_fwd_intra, fp32_chunk_fwd_o

        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        g = g.contiguous()
        beta = beta.contiguous()
        initial_state = initial_state.contiguous()
        if cu_seqlens is not None:
            cu_seqlens = cu_seqlens.contiguous()

        v_dtype = v.dtype
        chunk_indices = (
            prepare_chunk_indices(cu_seqlens, 64, cu_seqlens_cpu=cu_seqlens_cpu)
            if cu_seqlens is not None
            else None
        )
        chunk_local_cumsum = cast(Any, chunk_local_cumsum)
        g_cumsum = chunk_local_cumsum(
            g,
            chunk_size=64,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        w, u, a = fp32_chunk_fwd_intra(
            k=k,
            v=v,
            g=g_cumsum,
            beta=beta,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        if (
            precomputed_local_initial is not None
            and tuple(precomputed_local_initial.shape) == tuple(initial_state.shape)
            and precomputed_local_initial.device == initial_state.device
        ):
            local_initial = precomputed_local_initial.float().contiguous()
        else:
            summary = _fwd_summary(
                k=k,
                w=w,
                u=u,
                g=g_cumsum,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
            )
            local_initial = _compute_fwd_local_initial(summary, initial_state, group)
            if (
                capture_local_initial is not None
                and int(local_initial.numel()) * int(local_initial.element_size())
                <= _MAX_RECOMPUTE_LOCAL_INITIAL_BYTES
            ):
                capture_local_initial.append(local_initial.detach())
        h, v_new, local_final_state, _ = fp32_chunk_fwd_h(
            k=k,
            w=w,
            u=u,
            g=g_cumsum,
            initial_state=local_initial,
            output_final_state=output_final_state,
            save_h=True,
            save_new_value=True,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        assert h is not None and v_new is not None
        out = fp32_chunk_fwd_o(
            q=q,
            k=k,
            v_new=v_new,
            h=h,
            g=g_cumsum,
            scale=scale,
            out_dtype=v_dtype,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        final_state = (
            _broadcast_chain_final_state(local_final_state, group)
            if output_final_state
            else None
        )
        ctx.save_for_backward(
            q.to(v_dtype),
            k.to(v_dtype),
            v,
            g_cumsum,
            beta,
            a.to(v_dtype),
            local_initial,
        )
        ctx.cu_seqlens = cu_seqlens
        ctx.chunk_indices = chunk_indices
        ctx.group = group
        ctx.scale = scale
        ctx.q_dtype = q.dtype
        ctx.k_dtype = k.dtype
        ctx.output_final_state = output_final_state
        return out.to(v_dtype), final_state

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor | None) -> tuple[Any, ...]:
        ensure_tilelang_varlen_bwd()
        from fla.ops.common.chunk_o import chunk_bwd_dv_local
        from fla.ops.gated_delta_rule import chunk as fla_chunk
        from fla.ops.gated_delta_rule.wy_fast import recompute_w_u_fwd

        q, k, v, g, beta, a, local_initial = ctx.saved_tensors
        do = grad_outputs[0]
        if do is None:
            do = v.new_zeros(v.shape)
        dht = grad_outputs[1]
        do = cast(Tensor, do)
        recompute_w_u_fwd = cast(Any, recompute_w_u_fwd)
        chunk_bwd_dv_local = cast(Any, chunk_bwd_dv_local)
        chunk_gated_delta_rule_fwd_h = cast(Any, fla_chunk.chunk_gated_delta_rule_fwd_h)
        chunk_gated_delta_rule_bwd_dhu = cast(
            Any, fla_chunk.chunk_gated_delta_rule_bwd_dhu
        )
        chunk_bwd_dqkwg = cast(Any, fla_chunk.chunk_bwd_dqkwg)
        prepare_wy_repr_bwd = cast(Any, fla_chunk.prepare_wy_repr_bwd)
        chunk_local_cumsum = cast(Any, fla_chunk.chunk_local_cumsum)

        w, u = recompute_w_u_fwd(
            k=k,
            v=v,
            beta=beta,
            A=a,
            g=g,
            cu_seqlens=ctx.cu_seqlens,
            chunk_indices=ctx.chunk_indices,
            use_exp2=False,
        )
        dv_local = chunk_bwd_dv_local(
            q=q,
            k=k,
            g=g,
            do=do,
            scale=ctx.scale,
            cu_seqlens=ctx.cu_seqlens,
            chunk_indices=ctx.chunk_indices,
            use_exp2=False,
        )
        external_dht = (
            _external_final_state_grad(
                dht,
                local_initial,
                group=ctx.group,
                enabled=True,
            )
            if ctx.output_final_state
            else None
        )
        bwd_summary = _bwd_summary(
            q=q,
            k=k,
            w=w,
            g=g,
            do=do,
            dv=dv_local,
            scale=ctx.scale,
            cu_seqlens=ctx.cu_seqlens,
        )
        need_dh0 = bool(ctx.needs_input_grad[5])
        local_dht, dh0 = _compute_bwd_local_dht_and_dh0(
            bwd_summary,
            external_dht,
            reference=local_initial,
            group=ctx.group,
            need_dh0=need_dh0,
        )
        # Keep all CP ranks on the same USE_DHT=True FLA backward kernel so the
        # last rank never compiles or autotunes a slower USE_DHT=False variant.
        if local_dht is None:
            local_dht = local_initial.new_zeros(
                local_initial.shape, dtype=torch.float32
            )
        h, v_new, _ = chunk_gated_delta_rule_fwd_h(
            k=k,
            w=w,
            u=u,
            g=g,
            initial_state=local_initial,
            output_final_state=False,
            cu_seqlens=ctx.cu_seqlens,
            chunk_indices=ctx.chunk_indices,
            use_exp2=False,
        )
        dh, _dh0, dv_out = chunk_gated_delta_rule_bwd_dhu(
            q=q,
            k=k,
            w=w,
            g=g,
            h0=local_initial,
            dht=local_dht,
            do=do,
            dv=dv_local,
            scale=ctx.scale,
            cu_seqlens=ctx.cu_seqlens,
            chunk_indices=ctx.chunk_indices,
            use_exp2=False,
        )
        dq, dk, dw, dg = chunk_bwd_dqkwg(
            q=q,
            k=k,
            v=v_new,
            w=w,
            g=g,
            h=h,
            dv=dv_out,
            do=do,
            dh=dh,
            scale=ctx.scale,
            cu_seqlens=ctx.cu_seqlens,
            chunk_indices=ctx.chunk_indices,
            use_exp2=False,
        )
        dk2, dv, db, dg2 = prepare_wy_repr_bwd(
            k=k,
            v=v,
            beta=beta,
            g=g,
            A=a,
            dw=dw,
            du=dv_out,
            cu_seqlens=ctx.cu_seqlens,
            chunk_indices=ctx.chunk_indices,
            use_exp2=False,
        )
        dk.add_(dk2)
        dg.add_(dg2)
        dg = chunk_local_cumsum(
            dg,
            chunk_size=64,
            reverse=True,
            cu_seqlens=ctx.cu_seqlens,
            chunk_indices=ctx.chunk_indices,
        )
        return (
            dq.to(dtype=ctx.q_dtype),
            dk.to(dtype=ctx.k_dtype),
            dv.to(v),
            dg.to(g),
            db.to(beta),
            None if dh0 is None else dh0.to(local_initial),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _NativeCpChunkGatedDeltaRuleWithSnapshots(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        g: Tensor,
        beta: Tensor,
        initial_state: Tensor,
        cu_seqlens: Tensor | None,
        cu_seqlens_cpu: Tensor | None,
        group: Any,
        output_final_state: bool,
        scale: float,
        snapshot_slot_by_chunk: Tensor | None,
        final_snapshot_slot_by_seq: Tensor | None,
        num_snapshots: int,
        precomputed_local_initial: Tensor | None = None,
        capture_local_initial: list[Tensor] | None = None,
    ) -> tuple[Tensor, Tensor | None, Tensor]:
        ensure_blackwell_fwd_h_configs()
        ensure_tilelang_varlen_bwd()
        from fla.ops.utils import chunk_local_cumsum, prepare_chunk_indices

        from .fp32_fwd import fp32_chunk_fwd_h, fp32_chunk_fwd_intra, fp32_chunk_fwd_o

        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        g = g.contiguous()
        beta = beta.contiguous()
        initial_state = initial_state.contiguous()
        if cu_seqlens is not None:
            cu_seqlens = cu_seqlens.contiguous()

        v_dtype = v.dtype
        chunk_indices = (
            prepare_chunk_indices(cu_seqlens, 64, cu_seqlens_cpu=cu_seqlens_cpu)
            if cu_seqlens is not None
            else None
        )
        chunk_local_cumsum = cast(Any, chunk_local_cumsum)
        g_cumsum = chunk_local_cumsum(
            g,
            chunk_size=64,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        w, u, a = fp32_chunk_fwd_intra(
            k=k,
            v=v,
            g=g_cumsum,
            beta=beta,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        if (
            precomputed_local_initial is not None
            and tuple(precomputed_local_initial.shape) == tuple(initial_state.shape)
            and precomputed_local_initial.device == initial_state.device
        ):
            local_initial = precomputed_local_initial.float().contiguous()
        else:
            summary = _fwd_summary(
                k=k,
                w=w,
                u=u,
                g=g_cumsum,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
            )
            local_initial = _compute_fwd_local_initial(summary, initial_state, group)
            if (
                capture_local_initial is not None
                and int(local_initial.numel()) * int(local_initial.element_size())
                <= _MAX_RECOMPUTE_LOCAL_INITIAL_BYTES
            ):
                capture_local_initial.append(local_initial.detach())
        h, v_new, local_final_state, snapshots = fp32_chunk_fwd_h(
            k=k,
            w=w,
            u=u,
            g=g_cumsum,
            initial_state=local_initial,
            output_final_state=output_final_state,
            save_h=True,
            save_new_value=True,
            snapshot_slot_by_chunk=snapshot_slot_by_chunk,
            final_snapshot_slot_by_seq=final_snapshot_slot_by_seq,
            num_snapshots=int(num_snapshots),
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        assert h is not None and v_new is not None
        out = fp32_chunk_fwd_o(
            q=q,
            k=k,
            v_new=v_new,
            h=h,
            g=g_cumsum,
            scale=scale,
            out_dtype=v_dtype,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        final_state = (
            _broadcast_chain_final_state(local_final_state, group)
            if output_final_state
            else None
        )
        ctx.save_for_backward(
            q.to(v_dtype),
            k.to(v_dtype),
            v,
            g_cumsum,
            beta,
            a.to(v_dtype),
            local_initial,
            snapshot_slot_by_chunk,
            final_snapshot_slot_by_seq,
        )
        ctx.cu_seqlens = cu_seqlens
        ctx.chunk_indices = chunk_indices
        ctx.group = group
        ctx.scale = scale
        ctx.q_dtype = q.dtype
        ctx.k_dtype = k.dtype
        ctx.output_final_state = output_final_state
        return out.to(v_dtype), final_state, snapshots

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor | None) -> tuple[Any, ...]:
        ensure_blackwell_fwd_h_configs()
        ensure_tilelang_varlen_bwd()
        from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
        from fla.ops.common.chunk_o import chunk_bwd_dqkwg, chunk_bwd_dv_local
        from fla.ops.gated_delta_rule.wy_fast import (
            prepare_wy_repr_bwd,
            recompute_w_u_fwd,
        )
        from fla.ops.utils import chunk_local_cumsum

        from .fla_hld_kernels import (
            chunk_gated_delta_rule_bwd_dhu_with_snapshots,
            pre_process_bwd_summary_with_snapshots,
        )

        (
            q,
            k,
            v,
            g,
            beta,
            a,
            local_initial,
            snapshot_slot_by_chunk,
            final_snapshot_slot_by_seq,
        ) = ctx.saved_tensors
        do = grad_outputs[0]
        if do is None:
            do = v.new_zeros(v.shape)
        else:
            do = do.contiguous()
        dht = grad_outputs[1]
        d_snapshots = grad_outputs[2]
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

        do = cast(Tensor, do)
        recompute_w_u_fwd_any = cast(Any, recompute_w_u_fwd)
        chunk_bwd_dv_local_any = cast(Any, chunk_bwd_dv_local)
        chunk_bwd_dqkwg_any = cast(Any, chunk_bwd_dqkwg)
        prepare_wy_repr_bwd_any = cast(Any, prepare_wy_repr_bwd)
        chunk_local_cumsum_any = cast(Any, chunk_local_cumsum)

        w, u = recompute_w_u_fwd_any(
            k=k,
            v=v,
            beta=beta,
            A=a,
            g=g,
            cu_seqlens=ctx.cu_seqlens,
            chunk_indices=ctx.chunk_indices,
            use_exp2=False,
        )
        dv_local = chunk_bwd_dv_local_any(
            q=q,
            k=k,
            g=g,
            do=do,
            scale=ctx.scale,
            cu_seqlens=ctx.cu_seqlens,
            chunk_indices=ctx.chunk_indices,
            use_exp2=False,
        )
        external_dht = (
            _external_final_state_grad(
                dht,
                local_initial,
                group=ctx.group,
                enabled=True,
            )
            if ctx.output_final_state
            else None
        )
        if d_snapshots_f32 is not None:
            bwd_summary = pre_process_bwd_summary_with_snapshots(
                q=q,
                k=k,
                w=w,
                g=g,
                do=do,
                dv=dv_local,
                d_snapshots=d_snapshots_f32,
                snapshot_slot_by_chunk=snapshot_slot_by_chunk,
                final_snapshot_slot_by_seq=final_snapshot_slot_by_seq,
                cu_seqlens=ctx.cu_seqlens,
                scale=ctx.scale,
            )
        else:
            bwd_summary = _bwd_summary(
                q=q,
                k=k,
                w=w,
                g=g,
                do=do,
                dv=dv_local,
                scale=ctx.scale,
                cu_seqlens=ctx.cu_seqlens,
            )
        need_dh0 = bool(ctx.needs_input_grad[5])
        local_dht, dh0 = _compute_bwd_local_dht_and_dh0(
            bwd_summary,
            external_dht,
            reference=local_initial,
            group=ctx.group,
            need_dh0=need_dh0,
        )
        if local_dht is None:
            local_dht = local_initial.new_zeros(
                local_initial.shape, dtype=torch.float32
            )
        h, v_new, _ = chunk_gated_delta_rule_fwd_h(
            k=k,
            w=w,
            u=u,
            g=g,
            initial_state=local_initial,
            output_final_state=False,
            cu_seqlens=ctx.cu_seqlens,
            chunk_indices=ctx.chunk_indices,
            use_exp2=False,
        )
        dh, _dh0, dv = chunk_gated_delta_rule_bwd_dhu_with_snapshots(
            q=q,
            k=k,
            w=w,
            g=g,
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
            use_exp2=False,
        )
        dq, dk, dw, dg = chunk_bwd_dqkwg_any(
            q=q,
            k=k,
            v=v_new,
            w=w,
            g=g,
            h=h,
            dv=dv,
            do=do,
            dh=dh,
            scale=ctx.scale,
            cu_seqlens=ctx.cu_seqlens,
            chunk_indices=ctx.chunk_indices,
            use_exp2=False,
        )
        dk2, dv, db, dg2 = prepare_wy_repr_bwd_any(
            k=k,
            v=v,
            beta=beta,
            g=g,
            A=a,
            dw=dw,
            du=dv,
            cu_seqlens=ctx.cu_seqlens,
            chunk_indices=ctx.chunk_indices,
            use_exp2=False,
        )
        dk.add_(dk2)
        dg.add_(dg2)
        dg = chunk_local_cumsum_any(
            dg,
            chunk_size=64,
            reverse=True,
            cu_seqlens=ctx.cu_seqlens,
            chunk_indices=ctx.chunk_indices,
        )
        return (
            dq.to(dtype=ctx.q_dtype),
            dk.to(dtype=ctx.k_dtype),
            dv.to(v),
            dg.to(g),
            db.to(beta),
            None if dh0 is None else dh0.to(local_initial),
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


def _fwd_summary(
    *,
    k: Tensor,
    w: Tensor,
    u: Tensor,
    g: Tensor,
    cu_seqlens: Tensor | None = None,
    chunk_indices: Tensor | None = None,
) -> Tensor:
    from .fla_cp_kernels import fill_summary_transition
    from .fp32_fwd import fp32_chunk_fwd_h

    _, _, head_count, key_dim = k.shape
    value_dim = u.shape[-1]
    sequence_count = 1 if cu_seqlens is None else int(cu_seqlens.numel()) - 1
    summary_shape = (
        (head_count, key_dim, value_dim + key_dim)
        if cu_seqlens is None
        else (sequence_count, head_count, key_dim, value_dim + key_dim)
    )
    summary = k.new_zeros(*summary_shape, dtype=torch.float32)
    _, _, zero_init_final_state, _ = fp32_chunk_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g,
        initial_state=None,
        output_final_state=True,
        save_h=False,
        save_new_value=False,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    assert zero_init_final_state is not None
    if cu_seqlens is None:
        summary[..., :value_dim].copy_(zero_init_final_state[0])
    else:
        summary[..., :value_dim].copy_(zero_init_final_state)

    fill_summary_transition(
        summary, k=k, w=w, g=g, cu_seqlens=cu_seqlens, reverse=False
    )
    return summary


def _bwd_summary(
    *,
    q: Tensor,
    k: Tensor,
    w: Tensor,
    g: Tensor,
    do: Tensor,
    dv: Tensor,
    scale: float,
    cu_seqlens: Tensor | None = None,
) -> Tensor:
    from fla.ops.cp.chunk_delta_h import pre_process_bwd_kernel_merged
    import triton

    if cu_seqlens is not None:
        from .fla_cp_kernels import pre_process_bwd_summary_multi

        return pre_process_bwd_summary_multi(
            q=q,
            k=k,
            w=w,
            g=g,
            do=do,
            dv=dv,
            cu_seqlens=cu_seqlens,
            scale=scale,
        )

    _, token_count, head_count, key_dim = q.shape
    value_dim = do.shape[-1]
    sequence_count = 1 if cu_seqlens is None else int(cu_seqlens.numel()) - 1
    summary_shape = (
        (head_count, key_dim, value_dim + key_dim)
        if cu_seqlens is None
        else (sequence_count, head_count, key_dim, value_dim + key_dim)
    )
    summary = q.new_zeros(*summary_shape, dtype=torch.float32)
    block_size = 32 if key_dim <= 64 else 64
    grid = (
        triton.cdiv(value_dim, block_size),
        head_count,
        *(() if cu_seqlens is None else (sequence_count,)),
    )
    pre_process_bwd_kernel_merged[grid](
        q=q,
        k=k,
        w=w,
        g=g,
        gk=None,
        do=do,
        dhm=summary,
        dv=dv,
        cu_seqlens=cu_seqlens,
        scale=scale,
        T=token_count,
        H=head_count,
        HV=head_count,
        K=key_dim,
        V=value_dim,
        BT=64,
        BK1=max(16, triton.next_power_of_2(key_dim)),
        USE_BG=False,
        USE_EXP2=False,
        BLOCK_SIZE=block_size,
    )
    from .fla_cp_kernels import fill_summary_transition

    fill_summary_transition(summary, k=k, w=w, g=g, cu_seqlens=cu_seqlens, reverse=True)
    return summary


def _can_all_gather_summaries(summary: Tensor, world_size: int) -> bool:
    return (
        world_size > 1
        and int(summary.numel()) * int(summary.element_size()) * world_size
        <= _MAX_ALL_GATHER_SUMMARY_BYTES
    )


def _all_gather_summaries(summary: Tensor, group: Any) -> Tensor:
    world_size = dist.get_world_size(group)  # ty: ignore[possibly-missing-attribute]
    flat = summary.reshape(-1).contiguous()
    gathered_flat = torch.empty(
        (world_size * int(flat.numel()),),
        device=summary.device,
        dtype=summary.dtype,
    )
    dist.all_gather_into_tensor(  # ty: ignore[possibly-missing-attribute]
        gathered_flat,
        flat,
        group=group,
    )
    return gathered_flat.view(world_size, *summary.shape)


def _apply_prefix_summaries_to_state(
    gathered: Tensor,
    initial_state: Tensor,
    *,
    rank: int,
) -> Tensor:
    if rank == 0:
        return initial_state.float().contiguous()
    # B300's FP64 products dominate the packed CP8 forward. Apply the short
    # prefix in rank order with one IEEE FP32 batched affine map per peer.
    # Other model widths, longer scans and reduced-precision matmul policies
    # retain the original FP64 carry.
    if (
        gathered.is_cuda
        and gathered.dtype == initial_state.dtype == torch.float32
        and initial_state.shape[-2:] == (128, 128)
        and gathered.shape[0] <= 8
        and torch.cuda.get_device_capability(gathered.device) == (10, 3)
        and torch.backends.cuda.matmul.fp32_precision in ("none", "ieee")
    ):
        with torch.autocast(device_type="cuda", enabled=False):
            state = initial_state.reshape(-1, 128, 128)
            for peer in range(rank):
                summary = gathered[peer].reshape(-1, 128, 256)
                state = torch.baddbmm(summary[..., :128], summary[..., 128:], state)
            return state.view_as(initial_state)
    multi = gathered.ndim == 5
    state = (initial_state if multi else initial_state[0]).double()
    value_dim = int(state.shape[-1])
    for peer in range(rank):
        peer_summary = gathered[peer].double()
        he = peer_summary[..., :value_dim]
        transition = peer_summary[..., value_dim:]
        state = torch.matmul(transition, state) + he
    result = state.float()
    return (result if multi else result.unsqueeze(0)).contiguous()


def _compute_fwd_local_initial(
    summary: Tensor,
    initial_state: Tensor,
    group: Any,
) -> Tensor:
    rank = dist.get_rank(group)  # ty: ignore[possibly-missing-attribute]
    world_size = dist.get_world_size(group)  # ty: ignore[possibly-missing-attribute]
    if world_size <= 1:
        return initial_state.float().contiguous()
    if _can_all_gather_summaries(summary, world_size):
        gathered = _all_gather_summaries(summary, group)
        return _apply_prefix_summaries_to_state(gathered, initial_state, rank=rank)
    prefix_summary = _prefix_summary_exclusive(summary, group)
    return _scan_fwd_initial_state(prefix_summary, initial_state).contiguous()


def _apply_suffix_summaries_to_grad(
    gathered: Tensor,
    external_dht: Tensor | None,
    *,
    rank: int,
    world_size: int,
    need_dh0: bool,
) -> tuple[Tensor | None, Tensor | None]:
    multi = gathered.ndim == 5
    key_dim = int(gathered.shape[-2])
    value_dim = int(gathered.shape[-1]) - key_dim
    state: Tensor | None = (
        None
        if external_dht is None
        else (external_dht if multi else external_dht[0]).double()
    )
    for peer in range(world_size - 1, rank, -1):
        peer_summary = gathered[peer].double()
        he = peer_summary[..., :value_dim]
        if state is None:
            state = he
        else:
            transition = peer_summary[..., value_dim:]
            state = torch.matmul(transition, state) + he
    if state is None:
        local_dht: Tensor | None = None
    else:
        local_dht_f = state.float()
        local_dht = (local_dht_f if multi else local_dht_f.unsqueeze(0)).contiguous()
    if not need_dh0:
        return local_dht, None
    for peer in range(rank, -1, -1):
        peer_summary = gathered[peer].double()
        he = peer_summary[..., :value_dim]
        if state is None:
            state = he
        else:
            transition = peer_summary[..., value_dim:]
            state = torch.matmul(transition, state) + he
    assert state is not None
    dh0_f = state.float()
    dh0 = (dh0_f if multi else dh0_f.unsqueeze(0)).contiguous()
    return local_dht, dh0


def _compute_bwd_local_dht_and_dh0(
    bwd_summary: Tensor,
    external_dht: Tensor | None,
    *,
    reference: Tensor,
    group: Any,
    need_dh0: bool,
) -> tuple[Tensor | None, Tensor | None]:
    rank = dist.get_rank(group)  # ty: ignore[possibly-missing-attribute]
    world_size = dist.get_world_size(group)  # ty: ignore[possibly-missing-attribute]
    if world_size <= 1:
        local_dht = None if external_dht is None else external_dht.float().contiguous()
        if not need_dh0:
            return local_dht, None
        ref_dht = (
            external_dht
            if external_dht is not None
            else reference.new_zeros(reference.shape, dtype=torch.float32)
        )
        return local_dht, _scan_bwd_initial_state_grad(bwd_summary, ref_dht)
    if _can_all_gather_summaries(bwd_summary, world_size):
        gathered = _all_gather_summaries(bwd_summary, group)
        return _apply_suffix_summaries_to_grad(
            gathered,
            external_dht,
            rank=rank,
            world_size=world_size,
            need_dh0=need_dh0,
        )
    suffix_summary, full_bwd_summary = _suffix_summary_exclusive_and_full(
        bwd_summary, group
    )
    if external_dht is None and suffix_summary is None:
        local_dht = None
    else:
        ref_dht = (
            external_dht
            if external_dht is not None
            else reference.new_zeros(reference.shape, dtype=torch.float32)
        )
        local_dht = _scan_bwd_local_final_grad(suffix_summary, ref_dht)
    if not need_dh0:
        return local_dht, None
    ref_dht = (
        external_dht
        if external_dht is not None
        else reference.new_zeros(reference.shape, dtype=torch.float32)
    )
    return local_dht, _scan_bwd_initial_state_grad(full_bwd_summary, ref_dht)


def _prefix_summary_exclusive(summary: Tensor, group: Any) -> Tensor | None:
    rank = dist.get_rank(group)  # ty: ignore[possibly-missing-attribute]
    world_size = dist.get_world_size(group)  # ty: ignore[possibly-missing-attribute]
    if world_size <= 1:
        return None
    if _can_all_gather_summaries(summary, world_size):
        gathered = _all_gather_summaries(summary, group)
        if rank == 0:
            return None
        aggregate = gathered[0]
        for peer in range(1, rank):
            aggregate = _compose_summary(gathered[peer], aggregate)
        return aggregate.contiguous()
    inclusive = _prefix_summary_inclusive(summary, group)
    return _exchange_summary(
        inclusive,
        group=group,
        send_to=rank + 1 if rank + 1 < world_size else None,
        recv_from=rank - 1 if rank > 0 else None,
    )


def _prefix_summary_inclusive(summary: Tensor, group: Any) -> Tensor:
    rank = dist.get_rank(group)  # ty: ignore[possibly-missing-attribute]
    world_size = dist.get_world_size(group)  # ty: ignore[possibly-missing-attribute]
    aggregate = summary.contiguous()
    offset = 1
    while offset < world_size:
        received = _exchange_summary(
            aggregate,
            group=group,
            send_to=rank + offset if rank + offset < world_size else None,
            recv_from=rank - offset if rank >= offset else None,
        )
        if received is not None:
            aggregate = _compose_summary(aggregate, received)
        offset *= 2
    return aggregate


def _suffix_summary_exclusive_and_full(
    summary: Tensor, group: Any
) -> tuple[Tensor | None, Tensor]:
    rank = dist.get_rank(group)  # ty: ignore[possibly-missing-attribute]
    world_size = dist.get_world_size(group)  # ty: ignore[possibly-missing-attribute]
    if world_size <= 1:
        return None, summary.contiguous()
    if _can_all_gather_summaries(summary, world_size):
        gathered = _all_gather_summaries(summary, group)
        aggregate = gathered[world_size - 1]
        exclusive: Tensor | None = None
        for peer in range(world_size - 2, -1, -1):
            if peer == rank:
                exclusive = aggregate.contiguous()
            aggregate = _compose_summary(gathered[peer], aggregate)
        return exclusive, aggregate.contiguous()
    inclusive = _suffix_summary_inclusive(summary, group)
    exclusive = _exchange_summary(
        inclusive,
        group=group,
        send_to=rank - 1 if rank > 0 else None,
        recv_from=rank + 1 if rank + 1 < world_size else None,
    )
    full = inclusive if rank == 0 else torch.empty_like(summary)
    dist.broadcast(  # ty: ignore[possibly-missing-attribute]
        full,
        src=dist.get_global_rank(group, 0),  # ty: ignore[possibly-missing-attribute]
        group=group,
    )
    return exclusive, full


def _suffix_summary_inclusive(summary: Tensor, group: Any) -> Tensor:
    rank = dist.get_rank(group)  # ty: ignore[possibly-missing-attribute]
    world_size = dist.get_world_size(group)  # ty: ignore[possibly-missing-attribute]
    aggregate = summary.contiguous()
    offset = 1
    while offset < world_size:
        received = _exchange_summary(
            aggregate,
            group=group,
            send_to=rank - offset if rank >= offset else None,
            recv_from=rank + offset if rank + offset < world_size else None,
        )
        if received is not None:
            aggregate = _compose_summary(aggregate, received)
        offset *= 2
    return aggregate


def _exchange_summary(
    summary: Tensor,
    *,
    group: Any,
    send_to: int | None,
    recv_from: int | None,
) -> Tensor | None:
    world_size = dist.get_world_size(group)  # ty: ignore[possibly-missing-attribute]
    count = int(summary.numel())
    input_splits = [0] * world_size
    output_splits = [0] * world_size
    if send_to is None:
        send_buffer = summary.new_empty((0,))
    else:
        input_splits[int(send_to)] = count
        send_buffer = summary.reshape(-1).contiguous()
    if recv_from is not None:
        output_splits[int(recv_from)] = count
    recv_buffer = summary.new_empty((sum(output_splits),))
    dist.all_to_all_single(  # ty: ignore[possibly-missing-attribute]
        recv_buffer,
        send_buffer,
        output_split_sizes=output_splits,
        input_split_sizes=input_splits,
        group=group,
    )
    if recv_from is None:
        return None
    return recv_buffer.view_as(summary)


def _compose_summary(after: Tensor, before: Tensor) -> Tensor:
    value_dim = int(before.shape[-1]) - int(before.shape[-2])
    before_he = before[..., :value_dim]
    before_transition = before[..., value_dim:]
    after_he = after[..., :value_dim]
    after_transition = after[..., value_dim:]
    he = torch.matmul(after_transition.float(), before_he.float()) + after_he.float()
    transition = torch.matmul(
        after_transition.float(),
        before_transition.float(),
    )
    return torch.cat((he, transition), dim=-1).contiguous()


def _scan_fwd_initial_state(summary: Tensor | None, h0: Tensor) -> Tensor:
    if summary is None:
        return h0.float().contiguous()
    multi = summary.ndim == 4
    state = h0.float() if multi else h0[0].float()
    state = _apply_summary(summary, state)
    return (state if multi else state.unsqueeze(0)).contiguous()


def _broadcast_chain_final_state(final_state: Tensor | None, group: Any) -> Tensor:
    if final_state is None:
        raise RuntimeError("native FLA CP did not produce a local final state")
    # ``src`` is a global rank; the chain owner is the last rank *of the CP
    # group*, whose global rank only equals ``cp_size - 1`` when the group is
    # ranks 0..cp_size-1 (TP 1, DP 1). Translate explicitly.
    owner = dist.get_global_rank(  # ty: ignore[possibly-missing-attribute]
        group,
        dist.get_world_size(group) - 1,  # ty: ignore[possibly-missing-attribute]
    )
    final_state = final_state.contiguous()
    dist.broadcast(final_state, src=owner, group=group)  # ty: ignore[possibly-missing-attribute]
    return final_state


def _scan_bwd_local_final_grad(
    summary: Tensor | None,
    dht: Tensor,
) -> Tensor:
    if summary is None:
        return dht.float().contiguous()
    multi = summary.ndim == 4
    state = dht.float() if multi else dht[0].float()
    state = _apply_summary(summary, state)
    return (state if multi else state.unsqueeze(0)).contiguous()


def _scan_bwd_initial_state_grad(summary: Tensor, dht: Tensor) -> Tensor:
    multi = summary.ndim == 4
    state = dht.float() if multi else dht[0].float()
    state = _apply_summary(summary, state)
    return (state if multi else state.unsqueeze(0)).contiguous()


def _apply_summary(summary: Tensor, state: Tensor) -> Tensor:
    value_dim = state.shape[-1]
    he = summary[..., :value_dim]
    transition = summary[..., value_dim:]
    return torch.matmul(transition.float(), state.float()) + he.float()


def _external_final_state_grad(
    dht: Tensor | None,
    reference: Tensor,
    *,
    group: Any,
    enabled: bool,
) -> Tensor:
    grad = reference.new_zeros(reference.shape, dtype=torch.float32)
    if not enabled:
        return grad
    if dht is not None:
        grad = dht.contiguous().float()
    dist.all_reduce(  # ty: ignore[possibly-missing-attribute]
        grad,
        op=dist.ReduceOp.SUM,  # ty: ignore[possibly-missing-attribute]
        group=group,
    )
    return grad
