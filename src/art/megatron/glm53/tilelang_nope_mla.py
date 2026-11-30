# ruff: noqa
"""TileLang NoPE sparse MLA kernels for GLM-5.3-Flash (kv_lora_rank=512, qk_rope_head_dim=0).

Adapted from `art.megatron.glm52.tilelang_sparse_mla` with the RoPE branch removed
(saving 1 GEMM in forward and 3 GEMMs in backward) plus a CUDA 12.8 SM103 (B300)
nvcc architecture compatibility shim (`sm_103a`/`sm_100a` -> `sm_100`).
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


with _preserve_env():
    tilelang: Any = importlib.import_module("tilelang")
    T: Any = importlib.import_module("tilelang.language")
    _tl_nvcc: Any = importlib.import_module("tilelang.contrib.nvcc")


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
    if getattr(_tl_nvcc.compile_cuda, "_art_sm103_compat", False):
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


_LATENT = 512
_HEAD_BLOCK = 16
_DKV_SPLITS = 4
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
    def _forward(heads, topk, scale, block_i=64, num_stages=2, threads=256):
        assert topk % block_i == 0
        batch = T.dynamic("batch")
        q_tokens = T.dynamic("q_tokens")
        kv_tokens = T.dynamic("kv_tokens")
        blocks = topk // block_i
        scale_log2 = scale * _LOG2_E

        @T.prim_func
        def main(
            Q: T.Tensor([batch, q_tokens, heads, _LATENT], T.bfloat16),  # type: ignore
            KV: T.Tensor([batch, kv_tokens, _LATENT], T.bfloat16),  # type: ignore
            Indices: T.Tensor([batch, q_tokens, topk], T.int32),  # type: ignore
            Output: T.Tensor([batch, q_tokens, heads, _LATENT], T.bfloat16),  # type: ignore
            Lse: T.Tensor([batch, q_tokens, heads], T.float32),  # type: ignore
        ):
            with T.Kernel(q_tokens, batch, threads=threads) as (q_i, b_i):
                q_shared = T.alloc_shared([heads, _LATENT], T.bfloat16)
                kv_shared = T.alloc_shared([block_i, _LATENT], T.bfloat16)
                scores_shared = T.alloc_shared([heads, block_i], T.bfloat16)
                out_shared = T.alloc_shared([heads, _LATENT], T.bfloat16)
                valid = T.alloc_fragment([block_i], "bool")
                scores = T.alloc_fragment([heads, block_i], T.float32)
                output = T.alloc_fragment([heads, _LATENT], T.float32)
                row_sum = T.alloc_fragment([heads], T.float32)
                block_sum = T.alloc_fragment([heads], T.float32)
                row_max = T.alloc_fragment([heads], T.float32)
                previous_max = T.alloc_fragment([heads], T.float32)
                alpha = T.alloc_fragment([heads], T.float32)

                T.copy(Q[b_i, q_i, :, :], q_shared)
                T.fill(output, 0)
                T.fill(row_sum, 0)
                T.fill(row_max, -(2**30))

                for block in T.Pipelined(blocks, num_stages=num_stages):
                    for i in T.Parallel(block_i):
                        index = Indices[b_i, q_i, block * block_i + i]
                        valid[i] = (index >= 0) & (index < kv_tokens - 1)
                    for i, d in T.Parallel(block_i, _LATENT):
                        kv_shared[i, d] = KV[
                            b_i, Indices[b_i, q_i, block * block_i + i], d
                        ]
                    for h, i in T.Parallel(heads, block_i):
                        scores[h, i] = T.if_then_else(
                            valid[i], 0, -T.infinity(T.float32)
                        )
                    T.gemm(
                        q_shared,
                        kv_shared,
                        scores,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    T.copy(row_max, previous_max)
                    T.reduce_max(scores, row_max, dim=1, clear=False)
                    for h in T.Parallel(heads):
                        row_max[h] = T.max(row_max[h], previous_max[h])
                        alpha[h] = T.exp2((previous_max[h] - row_max[h]) * scale_log2)
                    for h, i in T.Parallel(heads, block_i):
                        scores[h, i] = T.exp2((scores[h, i] - row_max[h]) * scale_log2)
                    T.reduce_sum(scores, block_sum, dim=1)
                    for h in T.Parallel(heads):
                        row_sum[h] = row_sum[h] * alpha[h] + block_sum[h]
                    for h, d in T.Parallel(heads, _LATENT):
                        output[h, d] *= alpha[h]
                    T.copy(scores, scores_shared)
                    T.gemm(
                        scores_shared,
                        kv_shared,
                        output,
                        policy=T.GemmWarpPolicy.FullRow,
                    )

                for h, d in T.Parallel(heads, _LATENT):
                    output[h, d] /= T.max(row_sum[h], 1e-20)
                for h in T.Parallel(heads):
                    row_sum[h] = T.if_then_else(
                        row_sum[h] > 0,
                        (T.log2(row_sum[h]) + row_max[h] * scale_log2) * _LN_2,
                        -T.infinity(T.float32),
                    )
                T.copy(output, out_shared)
                T.copy(out_shared, Output[b_i, q_i, :, :])
                T.copy(row_sum, Lse[b_i, q_i, :])

        return main

    return _forward


def _build_delta(target: Any):
    @tilelang.jit(target=target, out_idx=[-1])
    def _delta(heads, block=32, num_stages=5):
        batch = T.dynamic("batch")
        tokens = T.dynamic("tokens")
        shape = [batch, tokens, heads, _LATENT]

        @T.prim_func
        def main(
            Output: T.Tensor(shape, T.bfloat16),  # type: ignore
            GradOutput: T.Tensor(shape, T.bfloat16),  # type: ignore
            Delta: T.Tensor([batch, tokens, heads], T.float32),  # type: ignore
        ):
            with T.Kernel(heads, T.ceildiv(tokens, block), batch) as (h_i, t_i, b_i):
                output = T.alloc_fragment([block, block], T.float32)
                grad = T.alloc_fragment([block, block], T.float32)
                product = T.alloc_fragment([block, block], T.float32)
                result = T.alloc_fragment([block], T.float32)
                T.clear(product)
                for d_i in T.Pipelined(
                    T.ceildiv(_LATENT, block), num_stages=num_stages
                ):
                    T.copy(
                        Output[
                            b_i,
                            t_i * block : (t_i + 1) * block,
                            h_i,
                            d_i * block : (d_i + 1) * block,
                        ],
                        output,
                    )
                    T.copy(
                        GradOutput[
                            b_i,
                            t_i * block : (t_i + 1) * block,
                            h_i,
                            d_i * block : (d_i + 1) * block,
                        ],
                        grad,
                    )
                    for i, d in T.Parallel(block, block):
                        product[i, d] += output[i, d] * grad[i, d]
                T.reduce_sum(product, result, dim=1)
                T.copy(result, Delta[b_i, t_i * block : (t_i + 1) * block, h_i])

        return main

    return _delta


def _build_backward(target: Any):
    @tilelang.jit(
        target=target,
        out_idx=[-2],
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        },
    )
    def _backward(
        heads,
        topk,
        scale,
        dkv_splits=_DKV_SPLITS,
        block_i=32,
        num_stages=0,
        threads=256,
        use_tcgen_dq=False,
    ):
        batch = T.dynamic("batch")
        q_tokens = T.dynamic("q_tokens")
        kv_tokens = T.dynamic("kv_tokens")
        assert topk % block_i == 0
        assert not use_tcgen_dq or (
            block_i in (32, 64) and threads == 256 and heads % 32 == 0
        )
        tcgen_group = 2 * block_i
        blocks = topk // block_i
        split_store = 2

        @T.macro
        def prefetch_kv(KV, Indices, shared, b_i, q_i, offset):
            for i, d in T.Parallel(
                block_i,
                _LATENT,
                prefer_async=True,
                annotations={"parallel_async_without_async_commit_wait": True},
            ):
                shared[i, d] = KV[b_i, Indices[b_i, q_i, 0, offset + i], 0, d]
            T.ptx_commit_group()

        @T.prim_func
        def main(
            Q: T.Tensor([batch, q_tokens, heads, _LATENT], T.bfloat16),  # type: ignore
            KV: T.Tensor([batch, kv_tokens, 1, _LATENT], T.bfloat16),  # type: ignore
            GradOutput: T.Tensor([batch, q_tokens, heads, _LATENT], T.bfloat16),  # type: ignore
            Indices: T.Tensor([batch, q_tokens, 1, topk], T.int32),  # type: ignore
            Lse: T.Tensor([batch, q_tokens, heads], T.float32),  # type: ignore
            Delta: T.Tensor([batch, q_tokens, heads], T.float32),  # type: ignore
            GradQ: T.Tensor([batch, q_tokens, heads, _LATENT], T.bfloat16),  # type: ignore
            GradKV: T.Tensor([batch, dkv_splits, kv_tokens, 1, _LATENT], T.float32),  # type: ignore
        ):
            with T.Kernel(q_tokens, batch, threads=threads) as (q_i, b_i):
                q_shared = T.alloc_shared([heads, _LATENT], T.bfloat16)
                kv_shared = T.alloc_shared([block_i, _LATENT], T.bfloat16)
                grad_out_shared = T.alloc_shared([heads, _LATENT], T.bfloat16)
                probabilities_shared = T.alloc_shared([heads, block_i], T.bfloat16)
                grad_scores_shared = T.alloc_shared([heads, block_i], T.bfloat16)
                grad_q_shared = T.alloc_shared([heads, _LATENT], T.bfloat16)
                if not use_tcgen_dq:
                    grad_kv_shared = T.alloc_shared(
                        [block_i // split_store, _LATENT], T.float32
                    )
                if use_tcgen_dq:
                    grad_q_tmem = T.alloc_tmem([heads, _LATENT], T.float32)
                    grad_q_barrier = T.alloc_barrier(1)
                valid = T.alloc_fragment([block_i], "bool")
                probabilities = T.alloc_fragment([heads, block_i], T.float32)
                grad_probabilities = T.alloc_fragment([heads, block_i], T.float32)
                grad_q = T.alloc_fragment([heads, _LATENT], T.float32)
                grad_kv = T.alloc_fragment([block_i, _LATENT], T.float32)
                if use_tcgen_dq:
                    grad_kv_tmem = T.alloc_tmem([block_i, _LATENT], T.float32)
                    grad_kv_barrier = T.alloc_barrier(1)
                    grad_kv_add_barrier = T.alloc_barrier(1)
                    T.annotate_layout(
                        {
                            grad_kv_tmem: T.Layout(
                                [block_i, _LATENT],
                                lambda i, j: [
                                    (j % 256) // tcgen_group * block_i + i,
                                    (j // 256) * tcgen_group + j % tcgen_group,
                                ],
                            ),
                            grad_kv: T.Fragment(
                                [block_i, _LATENT],
                                forward_fn=lambda i, j: (
                                    (j // tcgen_group) * block_i + i,
                                    j % tcgen_group,
                                ),
                            ),
                        }
                    )

                T.copy(Q[b_i, q_i, :, :], q_shared)
                T.copy(GradOutput[b_i, q_i, :, :], grad_out_shared)
                if not use_tcgen_dq:
                    T.clear(grad_q)

                if use_tcgen_dq:
                    prefetch_kv(KV, Indices, kv_shared, b_i, q_i, 0)
                for block in (
                    T.serial(blocks)
                    if use_tcgen_dq
                    else T.Pipelined(blocks, num_stages=num_stages)
                ):
                    for i in T.Parallel(block_i):
                        index = Indices[b_i, q_i, 0, block * block_i + i]
                        valid[i] = (index >= 0) & (index < kv_tokens - 1)
                    for h, i in T.Parallel(heads, block_i):
                        probabilities[h, i] = T.if_then_else(
                            valid[i], 0, -T.infinity(T.float32)
                        )
                    if use_tcgen_dq:
                        T.ptx_wait_group(0)
                        T.sync_threads()
                    else:
                        for i, d in T.Parallel(block_i, _LATENT):
                            kv_shared[i, d] = KV[
                                b_i, Indices[b_i, q_i, 0, block * block_i + i], 0, d
                            ]
                    T.gemm(
                        q_shared,
                        kv_shared,
                        probabilities,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullCol,
                    )
                    for h, i in T.Parallel(heads, block_i):
                        probabilities[h, i] = T.if_then_else(
                            valid[i] & (Lse[b_i, q_i, h] > -1e30),
                            T.exp2(
                                (probabilities[h, i] * scale - Lse[b_i, q_i, h])
                                * _LOG2_E
                            ),
                            0,
                        )
                    T.copy(probabilities, probabilities_shared)
                    if use_tcgen_dq:
                        T.tcgen05_gemm(
                            probabilities_shared,
                            grad_out_shared,
                            grad_kv_tmem,
                            transpose_A=True,
                            clear_accum=True,
                            mbar=grad_kv_barrier,
                        )
                    T.gemm(
                        grad_out_shared,
                        kv_shared,
                        grad_probabilities,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullCol,
                        clear_accum=True,
                    )
                    for h, i in T.Parallel(heads, block_i):
                        grad_probabilities[h, i] = (
                            probabilities[h, i]
                            * (grad_probabilities[h, i] - Delta[b_i, q_i, h])
                            * scale
                        )
                    if use_tcgen_dq:
                        T.mbarrier_wait_parity(grad_kv_barrier, block % 2)
                        T.copy(grad_probabilities, probabilities_shared)
                        T.tcgen05_gemm(
                            probabilities_shared,
                            kv_shared,
                            grad_q_tmem,
                            mbar=grad_q_barrier,
                            clear_accum=block == 0,
                        )
                        T.mbarrier_wait_parity(grad_q_barrier, block % 2)
                        if block + 1 < blocks:
                            prefetch_kv(
                                KV, Indices, kv_shared, b_i, q_i, (block + 1) * block_i
                            )
                        T.tcgen05_gemm(
                            probabilities_shared,
                            q_shared,
                            grad_kv_tmem,
                            transpose_A=True,
                            mbar=grad_kv_add_barrier,
                        )
                        T.mbarrier_wait_parity(grad_kv_add_barrier, block % 2)
                        T.copy(grad_kv_tmem, grad_kv)
                        for i, d in T.Parallel(block_i, _LATENT):
                            index = Indices[b_i, q_i, 0, block * block_i + i]
                            if (index >= 0) & (index < kv_tokens - 1):
                                T.atomic_add(
                                    GradKV[b_i, q_i % dkv_splits, index, 0, d],
                                    grad_kv[i, d],
                                )
                    else:
                        T.copy(grad_probabilities, grad_scores_shared)
                        T.gemm(
                            grad_scores_shared,
                            kv_shared,
                            grad_q,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                        T.gemm(
                            grad_scores_shared,
                            q_shared,
                            grad_kv,
                            transpose_A=True,
                            policy=T.GemmWarpPolicy.FullCol,
                            clear_accum=True,
                        )
                        T.gemm(
                            probabilities_shared,
                            grad_out_shared,
                            grad_kv,
                            transpose_A=True,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                        for split in range(split_store):
                            for i, d in T.Parallel(block_i, _LATENT):
                                if i < block_i // split_store:
                                    grad_kv_shared[i, d] = grad_kv[
                                        i + split * (block_i // split_store), d
                                    ]
                            for i, d in T.Parallel(block_i // split_store, _LATENT):
                                source = i + split * (block_i // split_store)
                                T.atomic_add(
                                    GradKV[
                                        b_i,
                                        q_i % dkv_splits,
                                        Indices[b_i, q_i, 0, block * block_i + source],
                                        0,
                                        d,
                                    ],
                                    grad_kv_shared[i, d],
                                )

                if use_tcgen_dq:
                    T.copy(grad_q_tmem, grad_q)
                T.copy(grad_q, grad_q_shared)
                T.copy(grad_q_shared, GradQ[b_i, q_i, :, :])
                if use_tcgen_dq:
                    if T.get_thread_binding() // 32 == 0:
                        T.deallocate_tmem(grad_kv_tmem)
                        T.deallocate_tmem(grad_q_tmem)

        return main

    return _backward


_KERNELS_BY_TARGET: dict[str, tuple[Any, Any, Any]] = {}


def _get_kernels(device: torch.device) -> tuple[Any, Any, Any]:
    target = _tilelang_target(device)
    key = repr(target)
    kernels = _KERNELS_BY_TARGET.get(key)
    if kernels is None:
        with _preserve_env():
            kernels = (
                _build_forward(target),
                _build_delta(target),
                _build_backward(target),
            )
        _KERNELS_BY_TARGET[key] = kernels
    return kernels


def forward(
    q: torch.Tensor, kv: torch.Tensor, indices: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    if int(q.shape[0]) == 0 or int(q.shape[1]) == 0:
        return (
            q.new_empty(q.shape),
            torch.empty(q.shape[:3], device=q.device, dtype=torch.float32),
        )
    heads = int(q.shape[2])
    kernel_heads = (heads + _HEAD_BLOCK - 1) // _HEAD_BLOCK * _HEAD_BLOCK
    if kernel_heads != heads:
        q = torch.cat(
            (q, q.new_zeros((*q.shape[:2], kernel_heads - heads, q.shape[3]))), dim=2
        )
    q = q.contiguous()
    kv = torch.cat(
        (kv.contiguous(), kv.new_zeros((kv.shape[0], 1, kv.shape[2]))), dim=1
    )
    indices = indices.contiguous()
    sm_major, _ = torch.cuda.get_device_capability(q.device)
    threads = 128 if sm_major == 10 and kernel_heads == 32 else 256
    fwd_fn, _, _ = _get_kernels(q.device)
    with _preserve_env():
        output, lse = fwd_fn(
            int(kernel_heads),
            int(indices.shape[-1]),
            float(scale),
            threads=threads,
        )(q, kv, indices)
    return output[:, :, :heads], lse[:, :, :heads]


def backward(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    output: torch.Tensor,
    lse: torch.Tensor,
    grad_output: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if int(q.shape[0]) == 0 or int(q.shape[1]) == 0:
        return torch.zeros_like(q), torch.zeros_like(kv)
    heads = int(q.shape[2])
    kernel_heads = (heads + _HEAD_BLOCK - 1) // _HEAD_BLOCK * _HEAD_BLOCK
    if kernel_heads != heads:
        pad_shape = (*q.shape[:2], kernel_heads - heads)
        q = torch.cat((q, q.new_zeros((*pad_shape, q.shape[3]))), dim=2)
        output = torch.cat(
            (output, output.new_zeros((*pad_shape, output.shape[3]))), dim=2
        )
        grad_output = torch.cat(
            (grad_output, grad_output.new_zeros((*pad_shape, grad_output.shape[3]))),
            dim=2,
        )
        lse = torch.cat((lse, lse.new_zeros(pad_shape)), dim=2)
    q = q.contiguous()
    output = output.contiguous()
    grad_output = grad_output.contiguous()
    lse = lse.contiguous()
    kv = torch.cat(
        (kv.contiguous(), kv.new_zeros((kv.shape[0], 1, kv.shape[2]))), dim=1
    )
    indices = indices.contiguous()
    _, delta_fn, bwd_fn = _get_kernels(q.device)
    with _preserve_env():
        delta = delta_fn(int(kernel_heads))(output, grad_output)
        kv_grouped = kv.unsqueeze(2).contiguous()
        indices_grouped = indices.unsqueeze(2).contiguous()
        grad_kv = torch.zeros(
            (kv.shape[0], _DKV_SPLITS, kv.shape[1], 1, kv.shape[2]),
            device=kv.device,
            dtype=torch.float32,
        )
        sm_major, _ = torch.cuda.get_device_capability(q.device)
        # tcgen05 requires arch-specific sm_100a / sm_103a (not sm_100 compat under CUDA 12.8).
        use_tcgen = (
            sm_major == 10
            and kernel_heads % 32 == 0
            and not _needs_sm100_compat(q.device)
        )
        grad_q = bwd_fn(
            int(kernel_heads),
            int(indices.shape[-1]),
            float(scale),
            block_i=64 if use_tcgen else 32,
            threads=256 if use_tcgen else min(256, int(kernel_heads) * 8),
            use_tcgen_dq=use_tcgen,
        )(q, kv_grouped, grad_output, indices_grouped, lse, delta, grad_kv)
    return (
        grad_q[:, :, :heads],
        grad_kv.sum(dim=1)[:, :-1].squeeze(2).to(kv.dtype),
    )


class _NoPESparseMla(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        output, lse = forward(q, kv, indices, scale)
        ctx.save_for_backward(
            q.contiguous(),
            kv.contiguous(),
            indices.contiguous(),
            output.contiguous(),
            lse.contiguous(),
        )
        ctx.scale = float(scale)
        return output

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        (grad_output,) = grad_outputs
        q, kv, indices, output, lse = ctx.saved_tensors
        grad_q, grad_kv = backward(
            q, kv, indices, output, lse, grad_output.contiguous(), ctx.scale
        )
        return grad_q, grad_kv, None, None


def nope_sparse_mla(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    *,
    scale: float,
) -> torch.Tensor:
    """Absorbed NoPE sparse MLA (`D=512`, `topk % 64 == 0`)."""
    if q.shape[-1] != _LATENT or kv.shape[-1] != _LATENT:
        raise ValueError(
            f"GLM-5.3 NoPE sparse MLA expects latent dim {_LATENT}, "
            f"got q={tuple(q.shape)}, kv={tuple(kv.shape)}."
        )
    return _NoPESparseMla.apply(q, kv, indices, float(scale))
