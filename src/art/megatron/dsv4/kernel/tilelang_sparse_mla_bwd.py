# ruff: noqa
# Adapted from miles_plugins/models/glm5/ops/tilelang_sparse_mla_bwd.py for DeepSeek-V4.
# Key differences from GLM-5:
#   - attn_sink: gradient computation for learnable per-head scalar
#   - Single-head KV: kv shape [B, S_kv, D] (no kv_group, no D/D_tail split)
#   - Index shape: [B, S, topk] (no kv_group dim)
#   - Outputs: dQ [B, S, H, D], dKV [B, S_kv, D], dAttnSink [H]
import torch

from art.megatron.dsv4.kernel.tilelang_import import (
    import_tilelang,
    preserve_tilelang_env,
    sanitize_tilelang_env,
)
from art.megatron.dsv4.kernel.tilelang_sparse_mla import _bwd_threads_for_heads

_tilelang, _T = import_tilelang()

tilelang = _tilelang
T = _T


@tilelang.jit(out_idx=[-1])
def preprocess(
    H,
    D,
    topk,
    sm_scale=None,
    block_size=64,
    num_stages=0,
    threads=128,
    indices_dtype=T.int32,
    dtype=T.bfloat16,
    accum_dtype=T.float32,
):
    assert topk % block_size == 0
    assert dtype == T.bfloat16
    assert accum_dtype == T.float32
    B = T.dynamic("batch")
    S = T.dynamic("seq_len")
    S_kv = T.dynamic("seq_len_kv")
    if sm_scale is None:
        sm_scale = D ** (-0.5)

    q_shape = [B, S, H, D]
    kv_shape = [B, S_kv, D]
    indices_shape = [B, S, topk]
    padded_H = max(tilelang.math.next_power_of_2(H), 16)
    block_H = min(64, padded_H)
    assert padded_H % block_H == 0
    NH = padded_H // block_H
    BS = block_size
    NS = tilelang.cdiv(topk, block_size)

    @T.prim_func
    def preprocess_kernel(
        Q: T.Tensor(q_shape, dtype),  # type: ignore
        KV: T.Tensor(kv_shape, dtype),  # type: ignore
        dO: T.Tensor(q_shape, dtype),  # type: ignore
        Indices: T.Tensor(indices_shape, indices_dtype),  # type: ignore
        Lse: T.Tensor([B, S, H], accum_dtype),  # type: ignore
        Delta: T.Tensor([B, S, H], accum_dtype),  # type: ignore
    ):
        with T.Kernel(S, B, NH, threads=threads) as (s_i, by, bz):
            Q_shared = T.alloc_shared([block_H, D], dtype)
            KV_shared = T.alloc_shared([BS, D], dtype)
            dO_shared = T.alloc_shared([block_H, D], dtype)
            P_shared_cast = T.alloc_shared([block_H, BS], dtype)
            dP_shared_cast = T.alloc_shared([block_H, BS], dtype)
            mask = T.alloc_fragment([BS], "bool")
            safe_indices = T.alloc_fragment([BS], indices_dtype)
            acc_p = T.alloc_fragment([block_H, BS], accum_dtype)
            acc_dp = T.alloc_fragment([block_H, BS], accum_dtype)
            delta = T.alloc_fragment([block_H], accum_dtype)
            delta_i = T.alloc_fragment([block_H], accum_dtype)

            T.copy(Q[by, s_i, bz * block_H : (bz + 1) * block_H, :], Q_shared)
            T.copy(dO[by, s_i, bz * block_H : (bz + 1) * block_H, :], dO_shared)
            T.clear(delta)

            for i_i in T.Pipelined(NS, num_stages=num_stages):
                for bi_i in T.Parallel(BS):
                    mask[bi_i] = Indices[by, s_i, i_i * BS + bi_i] != -1
                    safe_indices[bi_i] = T.if_then_else(
                        mask[bi_i], Indices[by, s_i, i_i * BS + bi_i], 0
                    )
                for bi_i, d_i in T.Parallel(BS, D):
                    KV_shared[bi_i, d_i] = KV[by, safe_indices[bi_i], d_i]

                T.gemm(
                    Q_shared,
                    KV_shared,
                    acc_p,
                    transpose_B=True,
                    policy=T.GemmWarpPolicy.FullCol,
                    clear_accum=True,
                )
                T.copy(acc_p, P_shared_cast)
                for h_i, bi_i in T.Parallel(block_H, BS):
                    acc_p[h_i, bi_i] = P_shared_cast[h_i, bi_i] * sm_scale
                T.copy(acc_p, P_shared_cast)
                for h_i, bi_i in T.Parallel(block_H, BS):
                    acc_p[h_i, bi_i] = T.if_then_else(
                        mask[bi_i],
                        T.exp2(
                            P_shared_cast[h_i, bi_i] * 1.44269504
                            - Lse[by, s_i, bz * block_H + h_i]
                        ),
                        0,
                    )

                T.gemm(
                    dO_shared,
                    KV_shared,
                    acc_dp,
                    transpose_B=True,
                    policy=T.GemmWarpPolicy.FullCol,
                    clear_accum=True,
                )
                T.copy(acc_dp, dP_shared_cast)
                for h_i, bi_i in T.Parallel(block_H, BS):
                    acc_dp[h_i, bi_i] = acc_p[h_i, bi_i] * dP_shared_cast[h_i, bi_i]
                T.reduce_sum(acc_dp, delta_i, dim=1)
                for h_i in T.Parallel(block_H):
                    delta[h_i] += delta_i[h_i]

            T.copy(delta, Delta[by, s_i, bz * block_H : (bz + 1) * block_H])

    return preprocess_kernel


@tilelang.jit(out_idx=[-1])
def postprocess(
    D,
    block_N=64,
    threads=128,
    dtype=T.bfloat16,
    accum_dtype=T.float32,
):
    assert dtype == T.bfloat16
    assert accum_dtype == T.float32
    B = T.dynamic("batch")
    S_kv = T.dynamic("seq_len_kv")
    dkv_shape = [B, S_kv, D]

    @T.prim_func
    def postprocess_kernel(
        dKV: T.Tensor(dkv_shape, accum_dtype),  # type: ignore
        dKV_out: T.Tensor(dkv_shape, dtype),  # type: ignore
    ):
        with T.Kernel(T.ceildiv(S_kv, block_N), B, threads=threads) as (bx, by):
            T.copy(
                dKV[by, bx * block_N : (bx + 1) * block_N, :],
                dKV_out[by, bx * block_N : (bx + 1) * block_N, :],
            )

    return postprocess_kernel


@tilelang.jit(
    out_idx=[-3],
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_ENABLE_AGGRESSIVE_SHARED_MEMORY_MERGE: True,
    },
)
def bwd(
    H,
    D,
    topk,
    sm_scale=None,
    block_size=32,
    num_stages=0,
    threads=128,
    indices_dtype=T.int32,
    dtype=T.bfloat16,
    accum_dtype=T.float32,
):
    assert topk % block_size == 0, (
        f"topk ({topk}) must be divisible by block_size ({block_size})"
    )
    assert dtype == T.bfloat16
    assert accum_dtype == T.float32
    B = T.dynamic("batch")
    S = T.dynamic("seq_len")
    S_kv = T.dynamic("seq_len_kv")

    if sm_scale is None:
        sm_scale = D ** (-0.5)

    q_shape = [B, S, H, D]
    kv_shape = [B, S_kv, D]
    o_shape = [B, S, H, D]
    indices_shape = [B, S, topk]
    delta_shape = [B, S, H]
    lse_shape = [B, S, H]
    attn_sink_shape = [H]

    padded_H = max(tilelang.math.next_power_of_2(H), 16)
    block_H = min(64, padded_H)
    assert padded_H % block_H == 0
    NH = padded_H // block_H
    BS = block_size
    NS = tilelang.cdiv(topk, block_size)

    split_store = 2

    @T.prim_func
    def sparse_mqa_bwd_kernel(
        Q: T.Tensor(q_shape, dtype),  # type: ignore
        KV: T.Tensor(kv_shape, dtype),  # type: ignore
        dO: T.Tensor(o_shape, dtype),  # type: ignore
        AttnSink: T.Tensor(attn_sink_shape, accum_dtype),  # type: ignore
        Indices: T.Tensor(indices_shape, indices_dtype),  # type: ignore
        Lse: T.Tensor(lse_shape, accum_dtype),  # type: ignore
        Delta: T.Tensor(delta_shape, accum_dtype),  # type: ignore
        dQ: T.Tensor(q_shape, dtype),  # type: ignore
        dKV: T.Tensor(kv_shape, accum_dtype),  # type: ignore
        dAttnSink: T.Tensor(attn_sink_shape, accum_dtype),  # type: ignore
    ):
        with T.Kernel(S, B, NH, threads=threads) as (s_i, by, bz):
            Q_shared = T.alloc_shared([block_H, D], dtype)
            KV_shared = T.alloc_shared([BS, D], dtype)
            dO_shared = T.alloc_shared([block_H, D], dtype)
            mask = T.alloc_fragment([BS], "bool")

            P_shared_cast = T.alloc_shared([block_H, BS], dtype)
            dP_shared_cast = T.alloc_shared([block_H, BS], dtype)
            dQ_shared = T.alloc_shared([block_H, D], dtype)

            acc_p = T.alloc_fragment([block_H, BS], accum_dtype)
            acc_dp = T.alloc_fragment([block_H, BS], accum_dtype)
            acc_dq = T.alloc_fragment([block_H, D], accum_dtype)
            acc_dq_i = T.alloc_fragment([block_H, D], accum_dtype)
            acc_dkv = T.alloc_fragment([BS, D], accum_dtype)
            acc_dkv_shared = T.alloc_shared([BS // split_store, D], accum_dtype)
            safe_indices = T.alloc_fragment([BS], indices_dtype)

            T.copy(Q[by, s_i, bz * block_H : (bz + 1) * block_H, :D], Q_shared)
            T.copy(dO[by, s_i, bz * block_H : (bz + 1) * block_H, :D], dO_shared)

            T.clear(acc_dq)

            for i_i in T.Pipelined(NS, num_stages=num_stages):
                for bi_i in T.Parallel(BS):
                    mask[bi_i] = Indices[by, s_i, i_i * BS + bi_i] != -1
                    safe_indices[bi_i] = T.if_then_else(
                        mask[bi_i], Indices[by, s_i, i_i * BS + bi_i], 0
                    )

                T.clear(acc_p)

                for bi_i, d_i in T.Parallel(BS, D):
                    KV_shared[bi_i, d_i] = KV[by, safe_indices[bi_i], d_i]

                T.gemm(
                    Q_shared,
                    KV_shared,
                    acc_p,
                    transpose_B=True,
                    policy=T.GemmWarpPolicy.FullCol,
                )
                T.copy(acc_p, P_shared_cast)
                for h_i, bi_i in T.Parallel(block_H, BS):
                    acc_p[h_i, bi_i] = P_shared_cast[h_i, bi_i] * sm_scale
                T.copy(acc_p, P_shared_cast)
                for h_i, bi_i in T.Parallel(block_H, BS):
                    acc_p[h_i, bi_i] = T.if_then_else(
                        mask[bi_i], P_shared_cast[h_i, bi_i], -T.infinity(acc_p.dtype)
                    )

                # P = exp2(scores * sm_scale_log2e - LSE)
                for h_i, bi_i in T.Parallel(block_H, BS):
                    acc_p[h_i, bi_i] = T.exp2(
                        acc_p[h_i, bi_i] * 1.44269504 - Lse[by, s_i, bz * block_H + h_i]
                    )

                T.copy(acc_p, P_shared_cast)

                # BF16 matmul in the canonical path rounds dO @ KV before the
                # FP32 softmax derivative.
                T.gemm(
                    dO_shared,
                    KV_shared,
                    acc_dp,
                    transpose_B=True,
                    policy=T.GemmWarpPolicy.FullCol,
                    clear_accum=True,
                )

                T.copy(acc_dp, dP_shared_cast)

                for h_i, bi_i in T.Parallel(block_H, BS):
                    acc_dp[h_i, bi_i] = acc_p[h_i, bi_i] * (
                        dP_shared_cast[h_i, bi_i] - Delta[by, s_i, bz * block_H + h_i]
                    )

                T.copy(acc_dp, dP_shared_cast)
                for h_i, bi_i in T.Parallel(block_H, BS):
                    acc_dp[h_i, bi_i] = dP_shared_cast[h_i, bi_i] * sm_scale
                T.copy(acc_dp, dP_shared_cast)

                # dQ += dP @ KV
                T.gemm(
                    dP_shared_cast,
                    KV_shared,
                    acc_dq_i,
                    policy=T.GemmWarpPolicy.FullCol,
                    clear_accum=True,
                )
                for h_i, d_i in T.Parallel(block_H, D):
                    acc_dq[h_i, d_i] += acc_dq_i[h_i, d_i]

                # dKV += dP^T @ Q + P^T @ dO
                T.gemm(
                    dP_shared_cast,
                    Q_shared,
                    acc_dkv,
                    transpose_A=True,
                    policy=T.GemmWarpPolicy.FullCol,
                    clear_accum=True,
                )
                T.gemm(
                    P_shared_cast,
                    dO_shared,
                    acc_dkv,
                    transpose_A=True,
                    policy=T.GemmWarpPolicy.FullCol,
                )

                # Atomic store dKV with split to reduce register pressure
                for s in range(split_store):
                    for bi_i, d_i in T.Parallel(BS, D):
                        if bi_i < BS // split_store:
                            src_i = bi_i + s * (BS // split_store)
                            acc_dkv_shared[bi_i, d_i] = acc_dkv[src_i, d_i]

                    for bi_i, d_i in T.Parallel(BS // split_store, D // 4):
                        src_i = bi_i + s * (BS // split_store)
                        T.atomic_addx4(
                            dKV[
                                by,
                                safe_indices[src_i],
                                d_i * 4,
                            ],
                            acc_dkv_shared[bi_i, d_i * 4],
                        )

            # Store dQ
            T.copy(acc_dq, dQ_shared)
            T.copy(dQ_shared, dQ[by, s_i, bz * block_H : (bz + 1) * block_H, :D])

            # dAttnSink[h] = -sum_{b,s}( Delta[b,s,h] * p_sink[b,s,h] )
            # where p_sink = exp(attn_sink[h]) / Z = exp2(attn_sink[h]*log2e - LSE)
            # attn_sink is a pre-scaled logit, so only convert to log2 base (no sm_scale)
            for h_i in T.Parallel(block_H):
                T.atomic_add(
                    dAttnSink[bz * block_H + h_i],
                    -Delta[by, s_i, bz * block_H + h_i]
                    * T.exp2(
                        AttnSink[bz * block_H + h_i] * 1.44269504
                        - Lse[by, s_i, bz * block_H + h_i]
                    ),
                )

    return sparse_mqa_bwd_kernel


sanitize_tilelang_env()


def _tilelang_input_dtype(torch_dtype):
    if torch_dtype is torch.bfloat16:
        return T.bfloat16
    raise TypeError(f"DSV4 sparse MLA TileLang launch requires bf16, got {torch_dtype}")


def sparse_mqa_bwd_interface(q, kv, attn_sink, do, topk_idxs, lse, sm_scale=None):
    """Backward interface for V4 sparse MQA attention.

    Args:
        q:         [B, S, H, D] bf16
        kv:        [B, S_kv, D] bf16
        attn_sink: [H] fp32
        do:        [B, S, H, D] bf16 (grad of output)
        topk_idxs: [B, S, topk] int32
        lse:       [B, S, H] fp32 (log-sum-exp from forward)
        sm_scale:  float or None

    Returns:
        dq:         [B, S, H, D] bf16
        dkv:        [B, S_kv, D] bf16
        d_attn_sink: [H] fp32
    """
    assert q.is_contiguous() and kv.is_contiguous()
    assert topk_idxs.is_contiguous() and lse.is_contiguous()
    B, S, H, D = q.shape
    _, S_kv, _ = kv.shape
    topk = topk_idxs.shape[-1]
    dtype = _tilelang_input_dtype(q.dtype)
    assert kv.dtype == q.dtype and do.dtype == q.dtype

    # Pad topk to next multiple of block_size (kernel requires divisibility)
    block_size = 64
    padded_topk = (topk + block_size - 1) // block_size * block_size
    if padded_topk != topk:
        pad = torch.full(
            (B, S, padded_topk - topk),
            -1,
            device=topk_idxs.device,
            dtype=topk_idxs.dtype,
        )
        topk_idxs = torch.cat([topk_idxs, pad], dim=-1).contiguous()
        topk = padded_topk

    with preserve_tilelang_env():
        # Keep sequence lengths dynamic so changing packed workloads reuse the
        # same generated kernels.  Model/tile dimensions remain static.
        preprocess_kernel = preprocess(H, D, topk, sm_scale, dtype=dtype)
        postprocess_kernel = postprocess(D, dtype=dtype)
        delta = preprocess_kernel(q, kv, do, topk_idxs, lse)
    dkv = torch.zeros_like(kv, dtype=torch.float32)
    d_attn_sink = torch.zeros_like(attn_sink)
    if topk <= block_size:
        with preserve_tilelang_env():
            bwd_kernel = bwd(
                H,
                D,
                topk,
                sm_scale,
                block_size=block_size,
                dtype=dtype,
            )
            dq = bwd_kernel(
                q,
                kv,
                do,
                attn_sink,
                topk_idxs,
                lse,
                delta,
                dkv,
                d_attn_sink,
            )
    else:
        dq_accum = torch.zeros_like(q, dtype=torch.float32)
        chunk_count = topk // block_size
        with preserve_tilelang_env():
            bwd_kernel = bwd(
                H,
                D,
                block_size,
                sm_scale,
                block_size=block_size,
                dtype=dtype,
            )
            for start in range(0, topk, block_size):
                chunk = topk_idxs[:, :, start : start + block_size].contiguous()
                dq_i = bwd_kernel(
                    q,
                    kv,
                    do,
                    attn_sink,
                    chunk,
                    lse,
                    delta,
                    dkv,
                    d_attn_sink,
                )
                dq_accum.add_(dq_i.float())
        dq = dq_accum.to(q.dtype)
        d_attn_sink.div_(chunk_count)
    with preserve_tilelang_env():
        dkv = postprocess_kernel(dkv)

    return dq, dkv, d_attn_sink


_LOG2_E = 1.4426950408889634
_DKV_SPLITS = 4
# Cap FP32 `dkv_split` at 512M elements (2.0 GiB, 4x below signed int32 max) so
# large `B * S_kv` (e.g. layer 20 with S_kv = 2 * S_global) clamps splits cleanly.
_DKV_SPLIT_MAX_ELEMS = 512 * 1024 * 1024


def _select_dkv_splits(
    batch_size: int,
    seq_len_kv: int,
    head_dim: int,
    *,
    max_splits: int = _DKV_SPLITS,
    max_elems: int = _DKV_SPLIT_MAX_ELEMS,
) -> int:
    """Choose power-of-2 `dkv_splits` in `[1, max_splits]` bounded by `max_elems`."""
    splits = max(1, int(max_splits))
    base_elems = int(batch_size) * int(seq_len_kv) * int(head_dim)
    while splits > 1 and base_elems * splits > int(max_elems):
        splits //= 2
    return splits


def _cuda_version_tuple():
    raw = torch.version.cuda or "0.0"
    parts = raw.split(".")
    return (int(parts[0]), int(parts[1])) if len(parts) >= 2 else (0, 0)


def _needs_sm100_compat(device=None):
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return major == 10 and minor >= 3 and _cuda_version_tuple() < (12, 9)


def _ensure_sm103_compat():
    """Patch tilelang nvcc wrapper for B300 (SM103) under CUDA 12.8 if needed."""
    import importlib

    with preserve_tilelang_env():
        tl_nvcc = importlib.import_module("tilelang.contrib.nvcc")
    original = getattr(tl_nvcc, "compile_cuda", None)
    if original is None or getattr(original, "_art_sm103_compat", False):
        return

    def _compile_cuda(
        code,
        target_format="ptx",
        arch=None,
        options=None,
        path_target=None,
        verbose=False,
    ):
        if _needs_sm100_compat():
            if isinstance(arch, str) and arch in ("sm_103a", "sm_100a"):
                arch = "sm_100"
            elif isinstance(arch, list):
                arch = [
                    a.replace("sm_103a", "sm_100")
                    .replace("compute_103a", "compute_100")
                    .replace("sm_100a", "sm_100")
                    .replace("compute_100a", "compute_100")
                    if isinstance(a, str)
                    else a
                    for a in arch
                ]
        return original(
            code,
            target_format=target_format,
            arch=arch,
            options=options,
            path_target=path_target,
            verbose=verbose,
        )

    setattr(_compile_cuda, "_art_sm103_compat", True)
    setattr(tl_nvcc, "compile_cuda", _compile_cuda)


@tilelang.jit(out_idx=[-1])
def preprocess_o_do(
    H,
    D,
    block_ND=32,
    num_stages=5,
    dtype=T.bfloat16,
    accum_dtype=T.float32,
):
    """Compute `Delta = sum_d (O * dO)` in FP32 without re-running Q@KV^T or dO@KV^T."""
    assert dtype == T.bfloat16
    assert accum_dtype == T.float32
    block_ND = min(int(block_ND), int(D))
    assert block_ND > 0 and D % block_ND == 0, (
        f"D ({D}) must be a positive multiple of block_ND ({block_ND})"
    )
    # TileLang 0.1.10's LoopPartitioner::Partition constructs FloorDiv(extent, int32)
    # during LayoutInference and fails with `mismatched types: int64 vs. int32` if
    # dynamic tensor extents are declared int64. Keep standard 32-bit T.dynamic here
    # (matching preprocess/postprocess/bwd above); `sparse_mqa_bwd_fast_64h_interface`
    # bounds element counts below INT32_MAX via `_select_dkv_splits` + batch chunking.
    B = T.dynamic("batch")
    S = T.dynamic("seq_len")
    shape = [B, S, H, D]

    @T.prim_func
    def preprocess_o_do_kernel(
        O: T.Tensor(shape, dtype),  # type: ignore
        dO: T.Tensor(shape, dtype),  # type: ignore
        Delta: T.Tensor([B, S, H], accum_dtype),  # type: ignore
    ):
        with T.Kernel(H, T.ceildiv(S, block_ND), B) as (bx, by, bz):
            o_frag = T.alloc_fragment([block_ND, block_ND], accum_dtype)
            do_frag = T.alloc_fragment([block_ND, block_ND], accum_dtype)
            delta = T.alloc_fragment([block_ND], accum_dtype)
            acc = T.alloc_fragment([block_ND, block_ND], accum_dtype)
            T.clear(acc)
            for k in T.Pipelined(T.ceildiv(D, block_ND), num_stages=num_stages):
                T.copy(
                    O[
                        bz,
                        by * block_ND : (by + 1) * block_ND,
                        bx,
                        k * block_ND : (k + 1) * block_ND,
                    ],
                    o_frag,
                )
                T.copy(
                    dO[
                        bz,
                        by * block_ND : (by + 1) * block_ND,
                        bx,
                        k * block_ND : (k + 1) * block_ND,
                    ],
                    do_frag,
                )
                for i, j in T.Parallel(block_ND, block_ND):
                    acc[i, j] += o_frag[i, j] * do_frag[i, j]
            T.reduce_sum(acc, delta, dim=1)
            T.copy(delta, Delta[bz, by * block_ND : (by + 1) * block_ND, bx])

    return preprocess_o_do_kernel


@tilelang.jit(out_idx=[-1])
def postprocess_split(
    D,
    dkv_splits=_DKV_SPLITS,
    block_N=16,
    threads=256,
    dtype=T.bfloat16,
    accum_dtype=T.float32,
):
    """Fuse split-dKV FP32 reduction across `dkv_splits` with FP32 -> BF16 cast."""
    assert dtype == T.bfloat16
    assert accum_dtype == T.float32
    B = T.dynamic("batch")
    S_kv = T.dynamic("seq_len_kv")

    @T.prim_func
    def postprocess_split_kernel(
        dKV: T.Tensor([B, dkv_splits, S_kv, D], accum_dtype),  # type: ignore
        dKV_out: T.Tensor([B, S_kv, D], dtype),  # type: ignore
    ):
        with T.Kernel(T.ceildiv(S_kv, block_N), B, threads=threads) as (bx, by):
            acc = T.alloc_fragment([block_N, D], accum_dtype)
            tmp = T.alloc_fragment([block_N, D], accum_dtype)
            T.clear(acc)
            for sp in T.serial(dkv_splits):
                T.copy(
                    dKV[by, sp, bx * block_N : (bx + 1) * block_N, :],
                    tmp,
                )
                for n_i, d_i in T.Parallel(block_N, D):
                    acc[n_i, d_i] += tmp[n_i, d_i]
            T.copy(acc, dKV_out[by, bx * block_N : (bx + 1) * block_N, :])

    return postprocess_split_kernel


@tilelang.jit(
    out_idx=[-2],
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    },
)
def bwd_64h(
    H,
    D,
    topk,
    sm_scale=None,
    dkv_splits=_DKV_SPLITS,
    block_size=32,
    num_stages=0,
    threads=None,
    indices_dtype=T.int32,
    dtype=T.bfloat16,
    accum_dtype=T.float32,
):
    """Single-pass 64-head TileLang sparse MQA backward across all `topk` keys.

    Key optimizations over legacy `bwd` (validated against TileLang 0.1.10 idioms):
      - Single kernel pass over all `NS = topk // 32` blocks (eliminates the
        Python chunk loop, FP32 `dq_accum` buffer, and `d_attn_sink.div_(chunks)`).
      - Uses 256 threads (8 warps) when `block_H >= 64` for 2x cp.async
        concurrency and half the per-thread register pressure.
      - Accumulates `dQ += dP @ KV` directly into `acc_dq` (removes `acc_dq_i`).
      - Keeps `acc_p` and `acc_dp` in FP32 through scaling and softmax derivative
        (eliminates 4 redundant shared-memory BF16 round-trips per block).
      - Reads raw `int32` `Indices` directly (zero extra `valid_mask`/`safe_idxs`
        HBM tensors) and guards `dKV` `atomic_addx4` to valid indices only.
      - Shards `dKV` FP32 atomic accumulation across `dkv_splits` (4x lower
        atomic contention on shared prefix-tree and SWA-128 keys) and computes
        `d_attn_sink` analytically from `(delta, lse)` with zero global atomics.
    """
    assert topk % block_size == 0, (
        f"topk ({topk}) must be divisible by block_size ({block_size})"
    )
    assert dtype == T.bfloat16
    assert accum_dtype == T.float32
    B = T.dynamic("batch")
    S = T.dynamic("seq_len")
    S_kv = T.dynamic("seq_len_kv")

    if sm_scale is None:
        sm_scale = D ** (-0.5)
    sm_scale_mul_reciprocal_log2 = sm_scale * _LOG2_E

    q_shape = [B, S, H, D]
    kv_shape = [B, S_kv, D]
    dkv_shape = [B, dkv_splits, S_kv, D]
    o_shape = [B, S, H, D]
    indices_shape = [B, S, topk]
    delta_shape = [B, S, H]
    lse_shape = [B, S, H]

    padded_H = max(tilelang.math.next_power_of_2(H), 16)
    block_H = min(64, padded_H)
    assert padded_H % block_H == 0
    if threads is None:
        threads = _bwd_threads_for_heads(block_H)
    NH = padded_H // block_H
    BS = block_size
    NS = tilelang.cdiv(topk, block_size)

    split_store = 2

    @T.prim_func
    def sparse_mqa_bwd_64h_kernel(
        Q: T.Tensor(q_shape, dtype),  # type: ignore
        KV: T.Tensor(kv_shape, dtype),  # type: ignore
        dO: T.Tensor(o_shape, dtype),  # type: ignore
        Indices: T.Tensor(indices_shape, indices_dtype),  # type: ignore
        Lse: T.Tensor(lse_shape, accum_dtype),  # type: ignore
        Delta: T.Tensor(delta_shape, accum_dtype),  # type: ignore
        dQ: T.Tensor(q_shape, dtype),  # type: ignore
        dKV: T.Tensor(dkv_shape, accum_dtype),  # type: ignore
    ):
        with T.Kernel(S, B, NH, threads=threads) as (s_i, by, bz):
            Q_shared = T.alloc_shared([block_H, D], dtype)
            KV_shared = T.alloc_shared([BS, D], dtype)
            dO_shared = T.alloc_shared([block_H, D], dtype)

            P_shared_cast = T.alloc_shared([block_H, BS], dtype)
            dP_shared_cast = T.alloc_shared([block_H, BS], dtype)

            valid_shared = T.alloc_shared([BS], indices_dtype)
            safe_indices = T.alloc_shared([BS], indices_dtype)

            acc_p = T.alloc_fragment([block_H, BS], accum_dtype)
            acc_dp = T.alloc_fragment([block_H, BS], accum_dtype)
            acc_dq = T.alloc_fragment([block_H, D], accum_dtype)
            acc_dkv = T.alloc_fragment([BS, D], accum_dtype)
            acc_dkv_shared = T.alloc_shared([BS // split_store, D], accum_dtype)

            T.copy(Q[by, s_i, bz * block_H : (bz + 1) * block_H, :D], Q_shared)
            T.copy(dO[by, s_i, bz * block_H : (bz + 1) * block_H, :D], dO_shared)
            T.clear(acc_dq)

            for i_i in T.Pipelined(NS, num_stages=num_stages):
                for bi_i in T.Parallel(BS):
                    idx = Indices[by, s_i, i_i * BS + bi_i]
                    is_valid = (idx >= 0) & (idx < S_kv)
                    valid_shared[bi_i] = T.if_then_else(is_valid, 1, 0)
                    safe_indices[bi_i] = T.if_then_else(is_valid, idx, 0)

                for bi_i, d_i in T.Parallel(BS, D):
                    KV_shared[bi_i, d_i] = KV[by, safe_indices[bi_i], d_i]

                T.gemm(
                    Q_shared,
                    KV_shared,
                    acc_p,
                    transpose_B=True,
                    policy=T.GemmWarpPolicy.FullCol,
                    clear_accum=True,
                )
                for h_i, bi_i in T.Parallel(block_H, BS):
                    acc_p[h_i, bi_i] = T.if_then_else(
                        valid_shared[bi_i] != 0,
                        T.exp2(
                            acc_p[h_i, bi_i] * sm_scale_mul_reciprocal_log2
                            - Lse[by, s_i, bz * block_H + h_i]
                        ),
                        0.0,
                    )
                T.copy(acc_p, P_shared_cast)

                T.gemm(
                    dO_shared,
                    KV_shared,
                    acc_dp,
                    transpose_B=True,
                    policy=T.GemmWarpPolicy.FullCol,
                    clear_accum=True,
                )
                for h_i, bi_i in T.Parallel(block_H, BS):
                    acc_dp[h_i, bi_i] = (
                        acc_p[h_i, bi_i]
                        * (acc_dp[h_i, bi_i] - Delta[by, s_i, bz * block_H + h_i])
                        * sm_scale
                    )
                T.copy(acc_dp, dP_shared_cast)

                # dQ += dP @ KV directly into acc_dq
                T.gemm(
                    dP_shared_cast,
                    KV_shared,
                    acc_dq,
                    policy=T.GemmWarpPolicy.FullCol,
                )

                # dKV += dP^T @ Q + P^T @ dO
                T.gemm(
                    dP_shared_cast,
                    Q_shared,
                    acc_dkv,
                    transpose_A=True,
                    policy=T.GemmWarpPolicy.FullCol,
                    clear_accum=True,
                )
                T.gemm(
                    P_shared_cast,
                    dO_shared,
                    acc_dkv,
                    transpose_A=True,
                    policy=T.GemmWarpPolicy.FullCol,
                )

                for s in range(split_store):
                    for bi_i, d_i in T.Parallel(BS, D):
                        if bi_i < BS // split_store:
                            src_i = bi_i + s * (BS // split_store)
                            acc_dkv_shared[bi_i, d_i] = acc_dkv[src_i, d_i]

                    for bi_i, d_i in T.Parallel(BS // split_store, D // 4):
                        src_i = bi_i + s * (BS // split_store)
                        if valid_shared[src_i] != 0:
                            T.atomic_addx4(
                                dKV[
                                    by,
                                    s_i % dkv_splits,
                                    safe_indices[src_i],
                                    d_i * 4,
                                ],
                                acc_dkv_shared[bi_i, d_i * 4],
                            )

            T.copy(acc_dq, dQ[by, s_i, bz * block_H : (bz + 1) * block_H, :D])

    return sparse_mqa_bwd_64h_kernel


def sparse_mqa_bwd_fast_64h_interface(
    q, kv, attn_sink, o, do, topk_idxs, lse, sm_scale=None
):
    """Single-pass 64-head backward interface for V4.1 sparse MQA attention."""
    assert q.is_contiguous() and kv.is_contiguous() and o.is_contiguous()
    assert topk_idxs.is_contiguous() and lse.is_contiguous()
    B, S, H, D = q.shape
    _, S_kv, _ = kv.shape
    topk = topk_idxs.shape[-1]
    if S == 0 or S_kv == 0 or topk == 0:
        return torch.zeros_like(q), torch.zeros_like(kv), torch.zeros_like(attn_sink)

    # Guard TileLang's 32-bit T.dynamic flat-index offsets against signed int32
    # overflow on huge multi-batch inputs by executing per-batch slices (B=1).
    _INT32_MAX = (1 << 31) - 1
    if B > 1 and (
        B * S_kv * D > _INT32_MAX
        or B * S * H * D > _INT32_MAX
        or B * S * topk > _INT32_MAX
    ):
        dq_out = torch.empty_like(q)
        dkv_out = torch.empty_like(kv)
        dsink_acc = torch.zeros(H, device=attn_sink.device, dtype=torch.float32)
        for b in range(B):
            dq_b, dkv_b, ds_b = sparse_mqa_bwd_fast_64h_interface(
                q[b : b + 1].contiguous(),
                kv[b : b + 1].contiguous(),
                attn_sink,
                o[b : b + 1].contiguous(),
                do[b : b + 1].contiguous(),
                topk_idxs[b : b + 1].contiguous(),
                lse[b : b + 1].contiguous(),
                sm_scale=sm_scale,
            )
            dq_out[b : b + 1].copy_(dq_b)
            dkv_out[b : b + 1].copy_(dkv_b)
            dsink_acc.add_(ds_b.float())
        return dq_out, dkv_out, dsink_acc.to(attn_sink.dtype)

    dtype = _tilelang_input_dtype(q.dtype)
    assert kv.dtype == q.dtype and do.dtype == q.dtype and o.dtype == q.dtype

    if topk_idxs.dtype != torch.int32:
        topk_idxs = topk_idxs.to(torch.int32).contiguous()

    block_size = 32
    padded_topk = (topk + block_size - 1) // block_size * block_size
    if padded_topk != topk:
        pad = torch.full(
            (B, S, padded_topk - topk),
            -1,
            device=topk_idxs.device,
            dtype=torch.int32,
        )
        topk_idxs = torch.cat([topk_idxs, pad], dim=-1).contiguous()
        topk = padded_topk

    padded_H = max(tilelang.math.next_power_of_2(H), 16)
    block_H = min(64, padded_H)
    threads = _bwd_threads_for_heads(block_H)
    dkv_splits = _select_dkv_splits(B, S_kv, D)

    do_c = do.contiguous()
    dkv_split = torch.zeros(
        (B, dkv_splits, S_kv, D), device=kv.device, dtype=torch.float32
    )
    if _needs_sm100_compat(q.device):
        _ensure_sm103_compat()

    with preserve_tilelang_env():
        preprocess_kernel = preprocess_o_do(H, D, dtype=dtype)
        postprocess_kernel = postprocess_split(D, dkv_splits=dkv_splits, dtype=dtype)
        bwd_kernel = bwd_64h(
            H,
            D,
            topk,
            sm_scale,
            dkv_splits=dkv_splits,
            block_size=block_size,
            threads=threads,
            dtype=dtype,
        )
        delta = preprocess_kernel(o, do_c)
        dq = bwd_kernel(
            q,
            kv,
            do_c,
            topk_idxs,
            lse,
            delta,
            dkv_split,
        )
        dkv = postprocess_kernel(dkv_split)

    # dAttnSink[h] = -sum_{b,s}(Delta[b,s,h] * p_sink[b,s,h]) with zero global atomics.
    p_sink = torch.exp2(
        attn_sink.to(dtype=torch.float32, device=lse.device).view(1, 1, H) * _LOG2_E
        - lse
    )
    d_attn_sink = (-(delta * p_sink).sum(dim=(0, 1))).to(attn_sink.dtype)

    return dq, dkv, d_attn_sink
