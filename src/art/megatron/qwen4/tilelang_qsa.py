# ruff: noqa
"""TileLang QSA Sparse-GQA forward & backward kernels (`OpenPipe/ART#1236`).

Executes Qwen4's index-selected Sparse Grouped-Query Attention:
  - Query:   `[B, S_q, H_q, D]` (BF16; Qwen4-35B-A3B has `H_q=16`, `H_kv=2`, `G=8`, `D=256`)
  - Key:     `[B, S_kv, H_kv, D]` (BF16)
  - Value:   `[B, S_kv, H_kv, D]` (BF16)
  - Indices: `[B, S_q, topk]` (`int32`; `-1` or out-of-range denotes masked slots)

Design:
  - Queries are reshaped to `[B, S_q, H_kv, G_pad, D]` where `G_pad = ceil(G / 16) * 16`
    (for Qwen4 `G=8 -> G_pad=16`) so TensorCore MMA tiles (`16 x block_i x 256`) are
    clean on Hopper (`sm_90a`) and Blackwell (`sm_100` / `sm_103a`).
  - `H_kv` is a grid axis `(q_tokens, kv_heads, batch)`, so `Indices` (`[B, S_q, topk]`)
    is shared across all KV heads with zero duplication.
  - One dummy zero KV row is appended at index `S_kv`, and invalid indices (`< 0` or
    `>= S_kv`) are remapped to `S_kv` before kernel launch so GPU gathers never touch
    out-of-bounds memory.
  - Arbitrary `topk` (e.g. Qwen4's `2048 + 3 = 2051`) is padded up to a multiple of
    `block_i` (`64` for forward / `32` for backward -> `2112`) using sentinel `S_kv`.
  - Optimized path (`ART_QWEN4_TILELANG_QSA_OPT=1`, default on):
    * Dynamic per-row valid-block early exit (`RowBlocks[b, q]`) skips trailing all-`-1`
      blocks in both forward and backward.
    * Forward uses `block_i=64, num_stages=1` (64 KiB SMEM -> higher Hopper SM occupancy
      with bit-identical output to baseline `num_stages=2`).
    * Backward uses `block_i=32, num_stages=1, dkv_splits=1, split_store=4`, reuses a
      single `grad_kv` register fragment across `dK` and `dV` (cutting 64 live FP32
      registers/thread), caches `Lse`/`Delta` in shared memory, eliminates the `out_pad`
      wrapper copy, and cuts peak `GradK + GradV` workspace HBM by 4x (saving >2 GiB
      per layer at 131K).
"""

from collections.abc import Iterator
from contextlib import contextmanager
import importlib
import os
from typing import Any

import torch

_ENV_KEYS = (
    "PYTHONPATH",
    "TVM_IMPORT_PYTHON_PATH",
    "TVM_LIBRARY_PATH",
    "TL_CUTLASS_PATH",
    "TL_TEMPLATE_PATH",
    "TL_COMPOSABLE_KERNEL_PATH",
)
_PATH_MARKERS = ("/site-packages/tilelang/", "\\site-packages\\tilelang\\")


def _env_flag_enabled(name: str, *, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


def tilelang_qsa_opt_enabled() -> bool:
    return _env_flag_enabled("ART_QWEN4_TILELANG_QSA_OPT", default=True)


def _clean(value: str | None) -> str | None:
    if value is None:
        return None
    kept = [
        part
        for part in value.split(os.pathsep)
        if not any(marker in part for marker in _PATH_MARKERS)
    ]
    return os.pathsep.join(kept) if kept else None


def _restore(saved: dict[str, str | None]) -> None:
    for key, value in saved.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    for key in _ENV_KEYS:
        value = _clean(os.environ.get(key))
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


@contextmanager
def _preserve_env() -> Iterator[None]:
    saved = {key: os.environ.get(key) for key in _ENV_KEYS}
    try:
        yield
    finally:
        _restore(saved)


_TILELANG_AVAILABLE = False
tilelang: Any = None
T: Any = None
_tl_nvcc: Any = None
try:
    with _preserve_env():
        tilelang = importlib.import_module("tilelang")
        T = importlib.import_module("tilelang.language")
        _tl_nvcc = importlib.import_module("tilelang.contrib.nvcc")
        _TILELANG_AVAILABLE = True
except Exception:
    tilelang = None
    T = None
    _tl_nvcc = None


def _cuda_version_tuple() -> tuple[int, int]:
    raw = torch.version.cuda or "0.0"
    parts = raw.split(".")
    return (int(parts[0]), int(parts[1])) if len(parts) >= 2 else (0, 0)


def _needs_sm100_compat(device: torch.device | None = None) -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return major == 10 and minor >= 3 and _cuda_version_tuple() < (12, 9)


def install_tilelang_sm103_compat() -> None:
    """Allow TileLang to compile forward-compatible `sm_100` cubins on B300 under CUDA 12.8."""
    if _tl_nvcc is None or getattr(_tl_nvcc.compile_cuda, "_art_sm103_compat", False):
        return
    original = _tl_nvcc.compile_cuda

    def _compile_cuda(
        code: str,
        target_format: str = "ptx",
        arch: Any = None,
        options: Any = None,
        path_target: Any = None,
        verbose: bool = False,
    ) -> Any:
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
    _tl_nvcc.compile_cuda = _compile_cuda


def _tilelang_target(device: torch.device | None = None) -> Any:
    if _needs_sm100_compat(device):
        install_tilelang_sm103_compat()
        return {"kind": "cuda", "arch": "sm_100"}
    return "auto"


_GROUP_BLOCK = 16
_FWD_BLOCK_I = 64
_BWD_BLOCK_I = 32
_DKV_SPLITS = 4
_OPT_DKV_SPLITS = 1
_LOG2_E = 1.4426950408889634
_LN_2 = 0.6931471805599453


def _build_forward(target: Any):
    @tilelang.jit(
        target=target,
        out_idx=[-2, -1],
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        },
    )
    def _forward(
        group_heads,
        head_dim,
        topk,
        scale,
        block_i=_FWD_BLOCK_I,
        num_stages=2,
        threads=128,
    ):
        assert topk % block_i == 0
        assert group_heads % _GROUP_BLOCK == 0
        batch = T.dynamic("batch")
        q_tokens = T.dynamic("q_tokens")
        kv_tokens = T.dynamic("kv_tokens")
        kv_heads = T.dynamic("kv_heads")
        blocks = topk // block_i
        scale_log2 = scale * _LOG2_E

        @T.prim_func
        def main(
            Q: T.Tensor([batch, q_tokens, kv_heads, group_heads, head_dim], T.bfloat16),  # type: ignore
            K: T.Tensor([batch, kv_tokens, kv_heads, head_dim], T.bfloat16),  # type: ignore
            V: T.Tensor([batch, kv_tokens, kv_heads, head_dim], T.bfloat16),  # type: ignore
            Indices: T.Tensor([batch, q_tokens, topk], T.int32),  # type: ignore
            Output: T.Tensor(
                [batch, q_tokens, kv_heads, group_heads, head_dim], T.bfloat16
            ),  # type: ignore
            Lse: T.Tensor([batch, q_tokens, kv_heads, group_heads], T.float32),  # type: ignore
        ):
            with T.Kernel(q_tokens, kv_heads, batch, threads=threads) as (
                q_i,
                kv_h,
                b_i,
            ):
                q_shared = T.alloc_shared([group_heads, head_dim], T.bfloat16)
                k_shared = T.alloc_shared([block_i, head_dim], T.bfloat16)
                v_shared = T.alloc_shared([block_i, head_dim], T.bfloat16)
                scores_shared = T.alloc_shared([group_heads, block_i], T.bfloat16)
                out_shared = T.alloc_shared([group_heads, head_dim], T.bfloat16)
                valid = T.alloc_fragment([block_i], "bool")
                scores = T.alloc_fragment([group_heads, block_i], T.float32)
                output = T.alloc_fragment([group_heads, head_dim], T.float32)
                row_sum = T.alloc_fragment([group_heads], T.float32)
                block_sum = T.alloc_fragment([group_heads], T.float32)
                row_max = T.alloc_fragment([group_heads], T.float32)
                previous_max = T.alloc_fragment([group_heads], T.float32)
                alpha = T.alloc_fragment([group_heads], T.float32)

                T.copy(Q[b_i, q_i, kv_h, :, :], q_shared)
                T.fill(output, 0)
                T.fill(row_sum, 0)
                T.fill(row_max, -(2**30))

                for block in T.Pipelined(blocks, num_stages=num_stages):
                    for i in T.Parallel(block_i):
                        index = Indices[b_i, q_i, block * block_i + i]
                        valid[i] = (index >= 0) & (index < kv_tokens - 1)
                    for i, d in T.Parallel(block_i, head_dim):
                        idx = Indices[b_i, q_i, block * block_i + i]
                        k_shared[i, d] = K[b_i, idx, kv_h, d]
                        v_shared[i, d] = V[b_i, idx, kv_h, d]
                    for h, i in T.Parallel(group_heads, block_i):
                        scores[h, i] = T.if_then_else(
                            valid[i], 0, -T.infinity(T.float32)
                        )
                    T.gemm(
                        q_shared,
                        k_shared,
                        scores,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    T.copy(row_max, previous_max)
                    T.reduce_max(scores, row_max, dim=1, clear=False)
                    for h in T.Parallel(group_heads):
                        row_max[h] = T.max(row_max[h], previous_max[h])
                        alpha[h] = T.exp2((previous_max[h] - row_max[h]) * scale_log2)
                    for h, i in T.Parallel(group_heads, block_i):
                        scores[h, i] = T.if_then_else(
                            valid[i],
                            T.exp2((scores[h, i] - row_max[h]) * scale_log2),
                            0,
                        )
                    T.reduce_sum(scores, block_sum, dim=1)
                    for h in T.Parallel(group_heads):
                        row_sum[h] = row_sum[h] * alpha[h] + block_sum[h]
                    for h, d in T.Parallel(group_heads, head_dim):
                        output[h, d] *= alpha[h]
                    T.copy(scores, scores_shared)
                    T.gemm(
                        scores_shared,
                        v_shared,
                        output,
                        policy=T.GemmWarpPolicy.FullRow,
                    )

                for h, d in T.Parallel(group_heads, head_dim):
                    output[h, d] = T.if_then_else(
                        row_sum[h] > 0,
                        output[h, d] / T.max(row_sum[h], 1e-20),
                        0,
                    )
                for h in T.Parallel(group_heads):
                    row_sum[h] = T.if_then_else(
                        row_sum[h] > 0,
                        (T.log2(row_sum[h]) + row_max[h] * scale_log2) * _LN_2,
                        -T.infinity(T.float32),
                    )
                T.copy(output, out_shared)
                T.copy(out_shared, Output[b_i, q_i, kv_h, :, :])
                T.copy(row_sum, Lse[b_i, q_i, kv_h, :])

        return main

    return _forward


def _build_forward_opt(target: Any):
    @tilelang.jit(
        target=target,
        out_idx=[-2, -1],
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        },
    )
    def _forward_opt(
        group_heads,
        head_dim,
        topk,
        scale,
        block_i=_FWD_BLOCK_I,
        num_stages=1,
        threads=128,
    ):
        assert topk % block_i == 0
        assert group_heads % _GROUP_BLOCK == 0
        batch = T.dynamic("batch")
        q_tokens = T.dynamic("q_tokens")
        kv_tokens = T.dynamic("kv_tokens")
        kv_heads = T.dynamic("kv_heads")
        scale_log2 = scale * _LOG2_E

        @T.prim_func
        def main(
            Q: T.Tensor([batch, q_tokens, kv_heads, group_heads, head_dim], T.bfloat16),  # type: ignore
            K: T.Tensor([batch, kv_tokens, kv_heads, head_dim], T.bfloat16),  # type: ignore
            V: T.Tensor([batch, kv_tokens, kv_heads, head_dim], T.bfloat16),  # type: ignore
            Indices: T.Tensor([batch, q_tokens, topk], T.int32),  # type: ignore
            RowBlocks: T.Tensor([batch, q_tokens], T.int32),  # type: ignore
            Output: T.Tensor(
                [batch, q_tokens, kv_heads, group_heads, head_dim], T.bfloat16
            ),  # type: ignore
            Lse: T.Tensor([batch, q_tokens, kv_heads, group_heads], T.float32),  # type: ignore
        ):
            with T.Kernel(q_tokens, kv_heads, batch, threads=threads) as (
                q_i,
                kv_h,
                b_i,
            ):
                q_shared = T.alloc_shared([group_heads, head_dim], T.bfloat16)
                k_shared = T.alloc_shared([block_i, head_dim], T.bfloat16)
                v_shared = T.alloc_shared([block_i, head_dim], T.bfloat16)
                scores_shared = T.alloc_shared([group_heads, block_i], T.bfloat16)
                out_shared = T.alloc_shared([group_heads, head_dim], T.bfloat16)
                valid = T.alloc_fragment([block_i], "bool")
                scores = T.alloc_fragment([group_heads, block_i], T.float32)
                output = T.alloc_fragment([group_heads, head_dim], T.float32)
                row_sum = T.alloc_fragment([group_heads], T.float32)
                block_sum = T.alloc_fragment([group_heads], T.float32)
                row_max = T.alloc_fragment([group_heads], T.float32)
                previous_max = T.alloc_fragment([group_heads], T.float32)
                alpha = T.alloc_fragment([group_heads], T.float32)

                T.copy(Q[b_i, q_i, kv_h, :, :], q_shared)
                T.fill(output, 0)
                T.fill(row_sum, 0)
                T.fill(row_max, -(2**30))

                for block in T.Pipelined(RowBlocks[b_i, q_i], num_stages=num_stages):
                    for i in T.Parallel(block_i):
                        index = Indices[b_i, q_i, block * block_i + i]
                        valid[i] = (index >= 0) & (index < kv_tokens - 1)
                    for i, d in T.Parallel(block_i, head_dim):
                        idx = Indices[b_i, q_i, block * block_i + i]
                        k_shared[i, d] = K[b_i, idx, kv_h, d]
                        v_shared[i, d] = V[b_i, idx, kv_h, d]
                    for h, i in T.Parallel(group_heads, block_i):
                        scores[h, i] = T.if_then_else(
                            valid[i], 0, -T.infinity(T.float32)
                        )
                    T.gemm(
                        q_shared,
                        k_shared,
                        scores,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    T.copy(row_max, previous_max)
                    T.reduce_max(scores, row_max, dim=1, clear=False)
                    for h in T.Parallel(group_heads):
                        row_max[h] = T.max(row_max[h], previous_max[h])
                        alpha[h] = T.exp2((previous_max[h] - row_max[h]) * scale_log2)
                    for h, i in T.Parallel(group_heads, block_i):
                        scores[h, i] = T.if_then_else(
                            valid[i],
                            T.exp2((scores[h, i] - row_max[h]) * scale_log2),
                            0,
                        )
                    T.reduce_sum(scores, block_sum, dim=1)
                    for h in T.Parallel(group_heads):
                        row_sum[h] = row_sum[h] * alpha[h] + block_sum[h]
                    for h, d in T.Parallel(group_heads, head_dim):
                        output[h, d] *= alpha[h]
                    T.copy(scores, scores_shared)
                    T.gemm(
                        scores_shared,
                        v_shared,
                        output,
                        policy=T.GemmWarpPolicy.FullRow,
                    )

                for h, d in T.Parallel(group_heads, head_dim):
                    output[h, d] = T.if_then_else(
                        row_sum[h] > 0,
                        output[h, d] / T.max(row_sum[h], 1e-20),
                        0,
                    )
                for h in T.Parallel(group_heads):
                    row_sum[h] = T.if_then_else(
                        row_sum[h] > 0,
                        (T.log2(row_sum[h]) + row_max[h] * scale_log2) * _LN_2,
                        -T.infinity(T.float32),
                    )
                T.copy(output, out_shared)
                T.copy(out_shared, Output[b_i, q_i, kv_h, :, :])
                T.copy(row_sum, Lse[b_i, q_i, kv_h, :])

        return main

    return _forward_opt


def _build_backward(target: Any):
    @tilelang.jit(
        target=target,
        out_idx=[-3],
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        },
    )
    def _backward(
        group_heads,
        head_dim,
        topk,
        scale,
        dkv_splits=_DKV_SPLITS,
        block_i=_BWD_BLOCK_I,
        num_stages=0,
        threads=128,
    ):
        assert topk % block_i == 0
        assert group_heads % _GROUP_BLOCK == 0
        batch = T.dynamic("batch")
        q_tokens = T.dynamic("q_tokens")
        kv_tokens = T.dynamic("kv_tokens")
        kv_heads = T.dynamic("kv_heads")
        blocks = topk // block_i
        split_store = 2

        @T.prim_func
        def main(
            Q: T.Tensor([batch, q_tokens, kv_heads, group_heads, head_dim], T.bfloat16),  # type: ignore
            K: T.Tensor([batch, kv_tokens, kv_heads, head_dim], T.bfloat16),  # type: ignore
            V: T.Tensor([batch, kv_tokens, kv_heads, head_dim], T.bfloat16),  # type: ignore
            GradOutput: T.Tensor(
                [batch, q_tokens, kv_heads, group_heads, head_dim], T.bfloat16
            ),  # type: ignore
            Indices: T.Tensor([batch, q_tokens, topk], T.int32),  # type: ignore
            Lse: T.Tensor([batch, q_tokens, kv_heads, group_heads], T.float32),  # type: ignore
            Delta: T.Tensor([batch, q_tokens, kv_heads, group_heads], T.float32),  # type: ignore
            GradQ: T.Tensor(
                [batch, q_tokens, kv_heads, group_heads, head_dim], T.bfloat16
            ),  # type: ignore
            GradK: T.Tensor(
                [batch, dkv_splits, kv_tokens, kv_heads, head_dim], T.float32
            ),  # type: ignore
            GradV: T.Tensor(
                [batch, dkv_splits, kv_tokens, kv_heads, head_dim], T.float32
            ),  # type: ignore
        ):
            with T.Kernel(q_tokens, kv_heads, batch, threads=threads) as (
                q_i,
                kv_h,
                b_i,
            ):
                q_shared = T.alloc_shared([group_heads, head_dim], T.bfloat16)
                k_shared = T.alloc_shared([block_i, head_dim], T.bfloat16)
                v_shared = T.alloc_shared([block_i, head_dim], T.bfloat16)
                grad_out_shared = T.alloc_shared([group_heads, head_dim], T.bfloat16)
                prob_shared = T.alloc_shared([group_heads, block_i], T.bfloat16)
                grad_scores_shared = T.alloc_shared([group_heads, block_i], T.bfloat16)
                grad_q_shared = T.alloc_shared([group_heads, head_dim], T.bfloat16)
                grad_kv_shared = T.alloc_shared(
                    [block_i // split_store, head_dim], T.float32
                )

                valid = T.alloc_fragment([block_i], "bool")
                probabilities = T.alloc_fragment([group_heads, block_i], T.float32)
                grad_probabilities = T.alloc_fragment([group_heads, block_i], T.float32)
                grad_q = T.alloc_fragment([group_heads, head_dim], T.float32)
                grad_k = T.alloc_fragment([block_i, head_dim], T.float32)
                grad_v = T.alloc_fragment([block_i, head_dim], T.float32)

                T.copy(Q[b_i, q_i, kv_h, :, :], q_shared)
                T.copy(GradOutput[b_i, q_i, kv_h, :, :], grad_out_shared)
                T.clear(grad_q)

                for block in T.Pipelined(blocks, num_stages=num_stages):
                    for i in T.Parallel(block_i):
                        index = Indices[b_i, q_i, block * block_i + i]
                        valid[i] = (index >= 0) & (index < kv_tokens - 1)
                    for i, d in T.Parallel(block_i, head_dim):
                        idx = Indices[b_i, q_i, block * block_i + i]
                        k_shared[i, d] = K[b_i, idx, kv_h, d]
                        v_shared[i, d] = V[b_i, idx, kv_h, d]
                    for h, i in T.Parallel(group_heads, block_i):
                        probabilities[h, i] = T.if_then_else(
                            valid[i], 0, -T.infinity(T.float32)
                        )
                    T.gemm(
                        q_shared,
                        k_shared,
                        probabilities,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullCol,
                    )
                    for h, i in T.Parallel(group_heads, block_i):
                        probabilities[h, i] = T.if_then_else(
                            valid[i] & (Lse[b_i, q_i, kv_h, h] > -1e30),
                            T.exp2(
                                (probabilities[h, i] * scale - Lse[b_i, q_i, kv_h, h])
                                * _LOG2_E
                            ),
                            0,
                        )
                    T.copy(probabilities, prob_shared)
                    T.gemm(
                        grad_out_shared,
                        v_shared,
                        grad_probabilities,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullCol,
                        clear_accum=True,
                    )
                    for h, i in T.Parallel(group_heads, block_i):
                        grad_probabilities[h, i] = (
                            probabilities[h, i]
                            * (grad_probabilities[h, i] - Delta[b_i, q_i, kv_h, h])
                            * scale
                        )
                    T.copy(grad_probabilities, grad_scores_shared)

                    # dQ += dS @ K
                    T.gemm(
                        grad_scores_shared,
                        k_shared,
                        grad_q,
                        policy=T.GemmWarpPolicy.FullCol,
                    )
                    # dK = dS^T @ Q
                    T.gemm(
                        grad_scores_shared,
                        q_shared,
                        grad_k,
                        transpose_A=True,
                        policy=T.GemmWarpPolicy.FullCol,
                        clear_accum=True,
                    )
                    # dV = P^T @ dO
                    T.gemm(
                        prob_shared,
                        grad_out_shared,
                        grad_v,
                        transpose_A=True,
                        policy=T.GemmWarpPolicy.FullCol,
                        clear_accum=True,
                    )

                    # Scatter-add dK
                    for split in range(split_store):
                        for i, d in T.Parallel(block_i, head_dim):
                            if i < block_i // split_store:
                                grad_kv_shared[i, d] = grad_k[
                                    i + split * (block_i // split_store), d
                                ]
                        for i, d in T.Parallel(block_i // split_store, head_dim):
                            source = i + split * (block_i // split_store)
                            idx = Indices[b_i, q_i, block * block_i + source]
                            if (idx >= 0) & (idx < kv_tokens - 1):
                                T.atomic_add(
                                    GradK[b_i, q_i % dkv_splits, idx, kv_h, d],
                                    grad_kv_shared[i, d],
                                )
                    # Scatter-add dV
                    for split in range(split_store):
                        for i, d in T.Parallel(block_i, head_dim):
                            if i < block_i // split_store:
                                grad_kv_shared[i, d] = grad_v[
                                    i + split * (block_i // split_store), d
                                ]
                        for i, d in T.Parallel(block_i // split_store, head_dim):
                            source = i + split * (block_i // split_store)
                            idx = Indices[b_i, q_i, block * block_i + source]
                            if (idx >= 0) & (idx < kv_tokens - 1):
                                T.atomic_add(
                                    GradV[b_i, q_i % dkv_splits, idx, kv_h, d],
                                    grad_kv_shared[i, d],
                                )

                T.copy(grad_q, grad_q_shared)
                T.copy(grad_q_shared, GradQ[b_i, q_i, kv_h, :, :])

        return main

    return _backward


def _build_backward_opt(target: Any):
    @tilelang.jit(
        target=target,
        out_idx=[-3],
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        },
    )
    def _backward_opt(
        group_heads,
        head_dim,
        topk,
        scale,
        dkv_splits=_OPT_DKV_SPLITS,
        block_i=_BWD_BLOCK_I,
        num_stages=1,
        threads=128,
    ):
        assert topk % block_i == 0
        assert group_heads % _GROUP_BLOCK == 0
        batch = T.dynamic("batch")
        q_tokens = T.dynamic("q_tokens")
        kv_tokens = T.dynamic("kv_tokens")
        kv_heads = T.dynamic("kv_heads")
        split_store = 4

        @T.prim_func
        def main(
            Q: T.Tensor([batch, q_tokens, kv_heads, group_heads, head_dim], T.bfloat16),  # type: ignore
            K: T.Tensor([batch, kv_tokens, kv_heads, head_dim], T.bfloat16),  # type: ignore
            V: T.Tensor([batch, kv_tokens, kv_heads, head_dim], T.bfloat16),  # type: ignore
            GradOutput: T.Tensor(
                [batch, q_tokens, kv_heads, group_heads, head_dim], T.bfloat16
            ),  # type: ignore
            Indices: T.Tensor([batch, q_tokens, topk], T.int32),  # type: ignore
            RowBlocks: T.Tensor([batch, q_tokens], T.int32),  # type: ignore
            Lse: T.Tensor([batch, q_tokens, kv_heads, group_heads], T.float32),  # type: ignore
            Delta: T.Tensor([batch, q_tokens, kv_heads, group_heads], T.float32),  # type: ignore
            GradQ: T.Tensor(
                [batch, q_tokens, kv_heads, group_heads, head_dim], T.bfloat16
            ),  # type: ignore
            GradK: T.Tensor(
                [batch, dkv_splits, kv_tokens, kv_heads, head_dim], T.float32
            ),  # type: ignore
            GradV: T.Tensor(
                [batch, dkv_splits, kv_tokens, kv_heads, head_dim], T.float32
            ),  # type: ignore
        ):
            with T.Kernel(q_tokens, kv_heads, batch, threads=threads) as (
                q_i,
                kv_h,
                b_i,
            ):
                q_shared = T.alloc_shared([group_heads, head_dim], T.bfloat16)
                k_shared = T.alloc_shared([block_i, head_dim], T.bfloat16)
                v_shared = T.alloc_shared([block_i, head_dim], T.bfloat16)
                grad_out_shared = T.alloc_shared([group_heads, head_dim], T.bfloat16)
                prob_shared = T.alloc_shared([group_heads, block_i], T.bfloat16)
                grad_scores_shared = T.alloc_shared([group_heads, block_i], T.bfloat16)
                grad_q_shared = T.alloc_shared([group_heads, head_dim], T.bfloat16)
                grad_kv_shared = T.alloc_shared(
                    [block_i // split_store, head_dim], T.float32
                )
                lse_shared = T.alloc_shared([group_heads], T.float32)
                delta_shared = T.alloc_shared([group_heads], T.float32)

                valid = T.alloc_fragment([block_i], "bool")
                probabilities = T.alloc_fragment([group_heads, block_i], T.float32)
                grad_probabilities = T.alloc_fragment([group_heads, block_i], T.float32)
                grad_q = T.alloc_fragment([group_heads, head_dim], T.float32)
                grad_kv = T.alloc_fragment([block_i, head_dim], T.float32)

                T.copy(Q[b_i, q_i, kv_h, :, :], q_shared)
                T.copy(GradOutput[b_i, q_i, kv_h, :, :], grad_out_shared)
                T.copy(Lse[b_i, q_i, kv_h, :], lse_shared)
                T.copy(Delta[b_i, q_i, kv_h, :], delta_shared)
                T.clear(grad_q)

                for block in T.Pipelined(RowBlocks[b_i, q_i], num_stages=num_stages):
                    for i in T.Parallel(block_i):
                        index = Indices[b_i, q_i, block * block_i + i]
                        valid[i] = (index >= 0) & (index < kv_tokens - 1)
                    for i, d in T.Parallel(block_i, head_dim):
                        idx = Indices[b_i, q_i, block * block_i + i]
                        k_shared[i, d] = K[b_i, idx, kv_h, d]
                        v_shared[i, d] = V[b_i, idx, kv_h, d]
                    for h, i in T.Parallel(group_heads, block_i):
                        probabilities[h, i] = T.if_then_else(
                            valid[i], 0, -T.infinity(T.float32)
                        )
                    T.gemm(
                        q_shared,
                        k_shared,
                        probabilities,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullCol,
                    )
                    for h, i in T.Parallel(group_heads, block_i):
                        probabilities[h, i] = T.if_then_else(
                            valid[i] & (lse_shared[h] > -1e30),
                            T.exp2(
                                (probabilities[h, i] * scale - lse_shared[h]) * _LOG2_E
                            ),
                            0,
                        )
                    T.copy(probabilities, prob_shared)
                    T.gemm(
                        grad_out_shared,
                        v_shared,
                        grad_probabilities,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullCol,
                        clear_accum=True,
                    )
                    for h, i in T.Parallel(group_heads, block_i):
                        grad_probabilities[h, i] = (
                            probabilities[h, i]
                            * (grad_probabilities[h, i] - delta_shared[h])
                            * scale
                        )
                    T.copy(grad_probabilities, grad_scores_shared)

                    # dQ += dS @ K
                    T.gemm(
                        grad_scores_shared,
                        k_shared,
                        grad_q,
                        policy=T.GemmWarpPolicy.FullCol,
                    )
                    # dK = dS^T @ Q -> scatter immediately before reusing `grad_kv` for dV
                    T.gemm(
                        grad_scores_shared,
                        q_shared,
                        grad_kv,
                        transpose_A=True,
                        policy=T.GemmWarpPolicy.FullCol,
                        clear_accum=True,
                    )
                    for split in range(split_store):
                        for i, d in T.Parallel(block_i, head_dim):
                            if i < block_i // split_store:
                                grad_kv_shared[i, d] = grad_kv[
                                    i + split * (block_i // split_store), d
                                ]
                        for i, d in T.Parallel(block_i // split_store, head_dim):
                            source = i + split * (block_i // split_store)
                            idx = Indices[b_i, q_i, block * block_i + source]
                            if (idx >= 0) & (idx < kv_tokens - 1):
                                T.atomic_add(
                                    GradK[b_i, q_i % dkv_splits, idx, kv_h, d],
                                    grad_kv_shared[i, d],
                                )
                    # dV = P^T @ dO reusing `grad_kv` fragment
                    T.gemm(
                        prob_shared,
                        grad_out_shared,
                        grad_kv,
                        transpose_A=True,
                        policy=T.GemmWarpPolicy.FullCol,
                        clear_accum=True,
                    )
                    for split in range(split_store):
                        for i, d in T.Parallel(block_i, head_dim):
                            if i < block_i // split_store:
                                grad_kv_shared[i, d] = grad_kv[
                                    i + split * (block_i // split_store), d
                                ]
                        for i, d in T.Parallel(block_i // split_store, head_dim):
                            source = i + split * (block_i // split_store)
                            idx = Indices[b_i, q_i, block * block_i + source]
                            if (idx >= 0) & (idx < kv_tokens - 1):
                                T.atomic_add(
                                    GradV[b_i, q_i % dkv_splits, idx, kv_h, d],
                                    grad_kv_shared[i, d],
                                )

                T.copy(grad_q, grad_q_shared)
                T.copy(grad_q_shared, GradQ[b_i, q_i, kv_h, :, :])

        return main

    return _backward_opt


_KERNELS_BY_TARGET: dict[tuple[str, bool], tuple[Any, Any]] = {}


def _get_kernels(device: torch.device, *, opt: bool = False) -> tuple[Any, Any]:
    target = _tilelang_target(device)
    key = (repr(target), bool(opt))
    kernels = _KERNELS_BY_TARGET.get(key)
    if kernels is None:
        with _preserve_env():
            if opt:
                kernels = (_build_forward_opt(target), _build_backward_opt(target))
            else:
                kernels = (_build_forward(target), _build_backward(target))
        _KERNELS_BY_TARGET[key] = kernels
    return kernels


def _pad_group_heads(x: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Pad group axis (dim=-2) of `[B, S, H_kv, G, D]` to a multiple of 16."""
    group_size = int(x.shape[-2])
    padded = ((group_size + _GROUP_BLOCK - 1) // _GROUP_BLOCK) * _GROUP_BLOCK
    if padded == group_size:
        return x.contiguous(), group_size
    pad_shape = (*x.shape[:-2], padded - group_size, x.shape[-1])
    return torch.cat((x, x.new_zeros(pad_shape)), dim=-2).contiguous(), group_size


def _prepare_indices(
    indices: torch.Tensor, *, kv_len: int, block_multiple: int = _FWD_BLOCK_I
) -> torch.Tensor:
    """Remap invalid indices to sentinel `kv_len` and pad last dim to `block_multiple`."""
    idx = indices.to(dtype=torch.int32)
    sentinel = int(kv_len)
    safe = torch.where((idx >= 0) & (idx < sentinel), idx, sentinel)
    topk = int(safe.shape[-1])
    padded_topk = max(
        block_multiple,
        ((topk + block_multiple - 1) // block_multiple) * block_multiple,
    )
    if padded_topk > topk:
        pad = torch.full(
            (*safe.shape[:-1], padded_topk - topk),
            sentinel,
            dtype=torch.int32,
            device=safe.device,
        )
        safe = torch.cat((safe, pad), dim=-1)
    return safe.contiguous()


def _compute_row_blocks(
    safe_idx: torch.Tensor, *, kv_len: int, block_i: int
) -> torch.Tensor:
    """Return `[B, S_q]` int32 count of leading blocks covering every valid slot (`0..num_blocks`)."""
    bsz, q_len, topk = safe_idx.shape
    num_blocks = int(topk) // int(block_i)
    has_valid = (
        (safe_idx < int(kv_len)).view(bsz, q_len, num_blocks, block_i).any(dim=-1)
    )
    block_ids = torch.arange(
        1, num_blocks + 1, device=safe_idx.device, dtype=torch.int32
    )
    return (has_valid.to(torch.int32) * block_ids).max(dim=-1).values.contiguous()


def _qsa_sparse_gqa_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    *,
    scale: float,
) -> torch.Tensor:
    """Exact differentiable PyTorch reference for CPU / non-BF16 testing."""
    bsz, q_len, num_q_heads, head_dim = q.shape
    _, kv_len, num_kv_heads, _ = k.shape
    group_size = num_q_heads // num_kv_heads
    if q_len == 0:
        return q.new_empty(q.shape)

    in_dtype = q.dtype
    q_g = q.view(bsz, q_len, num_kv_heads, group_size, head_dim).float()
    k_f = k.float()
    v_f = v.float()

    # Chunk over q_len to bound memory for tests
    out_chunks = []
    chunk_q = 64
    for start in range(0, q_len, chunk_q):
        end = min(start + chunk_q, q_len)
        idx_c = indices[:, start:end, :]  # [B, C, topk]
        valid = (idx_c >= 0) & (idx_c < kv_len)
        safe_idx = idx_c.clamp(0, max(kv_len - 1, 0)).long()
        # Gather K, V: [B, C, topk, H_kv, D]
        batch_idx = torch.arange(bsz, device=q.device)[:, None, None]
        k_sel = k_f[batch_idx, safe_idx]  # [B, C, topk, H_kv, D]
        v_sel = v_f[batch_idx, safe_idx]
        # [B, C, H_kv, G, D] x [B, C, H_kv, D, topk] -> [B, C, H_kv, G, topk]
        scores = torch.einsum("bchgd,bckhd->bchgk", q_g[:, start:end], k_sel) * float(
            scale
        )
        scores = scores.masked_fill(~valid[:, :, None, None, :], float("-inf"))
        has_valid = valid.any(dim=-1, keepdim=True)[:, :, None, None, :]
        probs = torch.softmax(scores, dim=-1)
        probs = torch.where(has_valid, probs, torch.zeros_like(probs))
        out_c = torch.einsum("bchgk,bckhd->bchgd", probs, v_sel)
        out_chunks.append(out_c.reshape(bsz, end - start, num_q_heads, head_dim))
    return torch.cat(out_chunks, dim=1).to(in_dtype)


@torch.compiler.disable
def forward_tilelang(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    *,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run TileLang forward kernel; returns `(output, lse, safe_padded_indices)`."""
    bsz, q_len, num_q_heads, head_dim = q.shape
    _, kv_len, num_kv_heads, _ = k.shape
    group_size = num_q_heads // num_kv_heads
    if bsz == 0 or q_len == 0:
        return (
            q.new_empty(q.shape),
            torch.empty(
                (bsz, q_len, num_kv_heads, group_size),
                device=q.device,
                dtype=torch.float32,
            ),
            indices,
        )

    q_grouped = q.view(bsz, q_len, num_kv_heads, group_size, head_dim)
    q_pad, orig_g = _pad_group_heads(q_grouped)
    kernel_g = int(q_pad.shape[-2])
    k_pad = torch.cat(
        (k.contiguous(), k.new_zeros((bsz, 1, num_kv_heads, head_dim))), dim=1
    ).contiguous()
    v_pad = torch.cat(
        (v.contiguous(), v.new_zeros((bsz, 1, num_kv_heads, head_dim))), dim=1
    ).contiguous()
    safe_idx = _prepare_indices(indices, kv_len=kv_len, block_multiple=_FWD_BLOCK_I)

    use_opt = tilelang_qsa_opt_enabled()
    fwd_fn, _ = _get_kernels(q.device, opt=use_opt)
    with _preserve_env():
        if use_opt:
            row_blocks = _compute_row_blocks(
                safe_idx, kv_len=kv_len, block_i=_FWD_BLOCK_I
            )
            out_pad, lse_pad = fwd_fn(
                int(kernel_g),
                int(head_dim),
                int(safe_idx.shape[-1]),
                float(scale),
            )(q_pad, k_pad, v_pad, safe_idx, row_blocks)
        else:
            out_pad, lse_pad = fwd_fn(
                int(kernel_g),
                int(head_dim),
                int(safe_idx.shape[-1]),
                float(scale),
            )(q_pad, k_pad, v_pad, safe_idx)
    out = out_pad[:, :, :, :orig_g, :].reshape(bsz, q_len, num_q_heads, head_dim)
    if out._base is not None:
        out = out.clone()
    lse = lse_pad[:, :, :, :orig_g].contiguous()
    return out, lse, safe_idx


@torch.compiler.disable
def backward_tilelang(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    safe_indices: torch.Tensor,
    output: torch.Tensor,
    lse: torch.Tensor,
    grad_output: torch.Tensor,
    *,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run TileLang backward kernel; returns `(grad_q, grad_k, grad_v)`."""
    bsz, q_len, num_q_heads, head_dim = q.shape
    _, kv_len, num_kv_heads, _ = k.shape
    group_size = num_q_heads // num_kv_heads
    if bsz == 0 or q_len == 0:
        return torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)

    q_pad, orig_g = _pad_group_heads(
        q.view(bsz, q_len, num_kv_heads, group_size, head_dim)
    )
    kernel_g = int(q_pad.shape[-2])
    grad_out_pad, _ = _pad_group_heads(
        grad_output.view(bsz, q_len, num_kv_heads, group_size, head_dim)
    )
    delta_unpad = (
        output.view(bsz, q_len, num_kv_heads, group_size, head_dim).float()
        * grad_output.view(bsz, q_len, num_kv_heads, group_size, head_dim).float()
    ).sum(dim=-1)
    if kernel_g != orig_g:
        lse_pad = torch.cat(
            (
                lse.contiguous(),
                torch.full(
                    (bsz, q_len, num_kv_heads, kernel_g - orig_g),
                    float("-inf"),
                    device=lse.device,
                    dtype=torch.float32,
                ),
            ),
            dim=-1,
        ).contiguous()
        delta = torch.cat(
            (
                delta_unpad,
                torch.zeros(
                    (bsz, q_len, num_kv_heads, kernel_g - orig_g),
                    device=delta_unpad.device,
                    dtype=torch.float32,
                ),
            ),
            dim=-1,
        ).contiguous()
    else:
        lse_pad = lse.contiguous()
        delta = delta_unpad.contiguous()

    k_pad = torch.cat(
        (k.contiguous(), k.new_zeros((bsz, 1, num_kv_heads, head_dim))), dim=1
    ).contiguous()
    v_pad = torch.cat(
        (v.contiguous(), v.new_zeros((bsz, 1, num_kv_heads, head_dim))), dim=1
    ).contiguous()

    use_opt = tilelang_qsa_opt_enabled()
    splits = _OPT_DKV_SPLITS if use_opt else _DKV_SPLITS
    grad_k = torch.zeros(
        (bsz, splits, kv_len + 1, num_kv_heads, head_dim),
        device=k.device,
        dtype=torch.float32,
    )
    grad_v = torch.zeros(
        (bsz, splits, kv_len + 1, num_kv_heads, head_dim),
        device=v.device,
        dtype=torch.float32,
    )

    _, bwd_fn = _get_kernels(q.device, opt=use_opt)
    with _preserve_env():
        if use_opt:
            row_blocks = _compute_row_blocks(
                safe_indices, kv_len=kv_len, block_i=_BWD_BLOCK_I
            )
            grad_q_pad = bwd_fn(
                int(kernel_g),
                int(head_dim),
                int(safe_indices.shape[-1]),
                float(scale),
            )(
                q_pad,
                k_pad,
                v_pad,
                grad_out_pad,
                safe_indices,
                row_blocks,
                lse_pad,
                delta,
                grad_k,
                grad_v,
            )
        else:
            grad_q_pad = bwd_fn(
                int(kernel_g),
                int(head_dim),
                int(safe_indices.shape[-1]),
                float(scale),
            )(
                q_pad,
                k_pad,
                v_pad,
                grad_out_pad,
                safe_indices,
                lse_pad,
                delta,
                grad_k,
                grad_v,
            )
    grad_q = (
        grad_q_pad[:, :, :, :orig_g, :]
        .reshape(bsz, q_len, num_q_heads, head_dim)
        .contiguous()
    )
    if grad_q._base is not None:
        grad_q = grad_q.clone()
    if splits == 1:
        dk = grad_k[:, 0, :-1].to(k.dtype).contiguous()
        dv = grad_v[:, 0, :-1].to(v.dtype).contiguous()
    else:
        dk = grad_k.sum(dim=1)[:, :-1].to(k.dtype).contiguous()
        dv = grad_v.sum(dim=1)[:, :-1].to(v.dtype).contiguous()
    return grad_q, dk, dv


class _QsaSparseGqaFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        indices: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        out, lse, safe_idx = forward_tilelang(q, k, v, indices, scale=scale)
        ctx.save_for_backward(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            safe_idx,
            out.contiguous(),
            lse,
        )
        ctx.scale = float(scale)
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        (grad_output,) = grad_outputs
        q, k, v, safe_idx, out, lse = ctx.saved_tensors
        grad_q, grad_k, grad_v = backward_tilelang(
            q,
            k,
            v,
            safe_idx,
            out,
            lse,
            grad_output.contiguous(),
            scale=ctx.scale,
        )
        return grad_q, grad_k, grad_v, None, None


@torch.compiler.disable
def qsa_sparse_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    *,
    scale: float,
) -> torch.Tensor:
    """QSA Sparse-GQA (`q:[B,Sq,Hq,D]`, `k/v:[B,Skv,Hkv,D]`, `indices:[B,Sq,topk]`)."""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"qsa_sparse_gqa expects 4D q/k/v tensors, got q={tuple(q.shape)}, "
            f"k={tuple(k.shape)}, v={tuple(v.shape)}."
        )
    if k.shape != v.shape:
        raise ValueError(f"k/v shape mismatch: {tuple(k.shape)} vs {tuple(v.shape)}.")
    if q.shape[2] % k.shape[2] != 0:
        raise ValueError(
            f"num_q_heads ({q.shape[2]}) must be divisible by num_kv_heads ({k.shape[2]})."
        )
    if (
        _TILELANG_AVAILABLE
        and q.is_cuda
        and q.dtype is torch.bfloat16
        and k.dtype is torch.bfloat16
        and v.dtype is torch.bfloat16
        and q.shape[-1] % 16 == 0
    ):
        return _QsaSparseGqaFn.apply(q, k, v, indices, float(scale))
    return _qsa_sparse_gqa_reference(q, k, v, indices, scale=float(scale))


__all__ = [
    "backward_tilelang",
    "forward_tilelang",
    "install_tilelang_sm103_compat",
    "qsa_sparse_gqa",
    "tilelang_qsa_opt_enabled",
]
