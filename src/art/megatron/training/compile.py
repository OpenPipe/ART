from __future__ import annotations

from copy import copy
from functools import cache
import os
import sys
from typing import TYPE_CHECKING, Any, cast

import torch
from torch._dynamo import config as dynamo_config

from art.megatron.compile_workarounds import (
    _isolate_moe_compile_cache,
    install_torch_compile_workarounds,
)

if TYPE_CHECKING:
    from art.megatron.provider import ProviderBundle
    from art.megatron.training.model_chunks import ModelChunks

_DYNAMO_CONFIG = cast(Any, dynamo_config)


def _configure_dynamo() -> None:
    """Set the process-wide Dynamo policy required by dynamic LoRA slots."""
    from megatron.core.transformer.moe.moe_layer import MoELayer

    _isolate_moe_compile_cache(MoELayer)
    # Dynamic checkpoint slots register differently shaped projection parameters
    # behind one LoRA.forward code object. Let automatic dynamic shapes generalize
    # those parameter dimensions instead of compiling once per projection site.
    _DYNAMO_CONFIG.force_parameter_static_shapes = False
    # Compile dynamic shapes from the very first call instead of specializing on
    # call #1's static sequence length and recompiling to symbolic shapes on
    # call #2 (static vs dynamic Inductor reductions can differ by ~1 BF16 ULP,
    # which amplifies across deep GDN/MoE layers into cold-start drift).
    _DYNAMO_CONFIG.assume_static_by_default = False


def compile_enabled() -> bool:
    return os.environ.get("ART_DISABLE_MEGATRON_COMPILE", "0") in {
        "0",
        "false",
        "False",
    }


def _transformer_layer_type() -> type[Any]:
    from megatron.core.transformer.transformer_layer import TransformerLayer

    return TransformerLayer


def _is_compiled_callable(fn: Any) -> bool:
    return getattr(fn, "_torchdynamo_orig_callable", None) is not None


# Keep these definitions importable in backend-only environments. The training
# driver imports this module even for CPU tests and non-Gemma providers.
try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except ImportError:
    triton = None

if triton is not None:

    @triton.jit
    def _gemma4_warp_sum(acc):
        # ATen processes float4 vectors, then reduces within one warp.
        ac, bd = tl.split(tl.reshape(acc, (32, 2, 2)))
        a, c = tl.split(ac)
        b, d = tl.split(bd)
        return tl.sum(((a + b) + c) + d, axis=0)

    @triton.jit
    def _gemma4_rms_kernel(
        X,
        W,
        Out,
        Stats,
        Grad,
        Derivative,
        Partial,
        EPS: tl.constexpr,
        H: tl.constexpr,
        BACKWARD: tl.constexpr,
    ):
        # Reproduce ATen's contiguous FP32 CUDA mean/sum reduction. Each
        # lane accumulates float4 vectors at stride 32, folds its four
        # accumulators left to right, then participates in a warp reduction.
        # An ordinary tl.sum over H or folding a multiply into the reduction
        # both change rounding, even with emulate_precision_casts.
        row = tl.program_id(0)
        col = tl.arange(0, 128)
        acc = tl.full((128,), 0, tl.float32)
        for start in tl.range(0, H, 128, loop_unroll_factor=4):
            idx = start + col
            x = tl.load(X + row * H + idx).to(tl.float32)
            if BACKWARD:
                weight = tl.load(W + idx).to(tl.float32)
                dy = tl.load(Grad + row * H + idx).to(tl.float32)
                acc += libdevice.mul_rn(x, dy * weight)
            else:
                acc += libdevice.mul_rn(x, x)
        total = _gemma4_warp_sum(acc)
        if BACKWARD:
            m = tl.load(Stats + row)
            # PyTorch scalar division multiplies by a rounded reciprocal.
            dm = total * (-0.5 * tl.load(Derivative + row)) * (1.0 / H)
        else:
            m = libdevice.mul_rn(total, 1.0 / H) + EPS
            tl.store(Stats + row, m)
        r = libdevice.rsqrt(m)
        for start in tl.range(0, H, 128, loop_unroll_factor=4):
            idx = start + col
            x = tl.load(X + row * H + idx).to(tl.float32)
            weight = tl.load(W + idx).to(tl.float32)
            if BACKWARD:
                dy = tl.load(Grad + row * H + idx).to(tl.float32)
                result = dy * weight * r
                tl.store(Partial + row * H + idx, 2.0 * x * dm)
            else:
                result = x * r * weight
            tl.store(Out + row * H + idx, result)

    @triton.jit
    def _gemma4_value_kernel(
        X, Out, Stat, Grad, EPS: tl.constexpr, H: tl.constexpr, BWD: tl.constexpr
    ):
        # The value projection uses FP32 sqrt and division with one shared cast.
        # Its derivative differs from the scaled RMSNorm used by Edge.
        row = tl.program_id(0)
        col = tl.arange(0, 128)
        acc = tl.full((128,), 0, tl.float32)
        if BWD:
            r = tl.load(Stat + row)
        for group in tl.static_range(0, H, 128):
            idx = row * H + group + col
            x = tl.load(X + idx).to(tl.float32)
            if BWD:
                dy = tl.load(Grad + idx).to(tl.float32)
                acc += libdevice.mul_rn(-dy, tl.div_rn(tl.div_rn(x, r), r))
            else:
                acc += libdevice.mul_rn(x, x)
        total = _gemma4_warp_sum(acc)
        if BWD:
            dm = tl.div_rn(total, 2.0 * r) * (1.0 / H)
        else:
            m = libdevice.mul_rn(total, 1.0 / H) + EPS
            r = tl.sqrt_rn(m)
            tl.store(Stat + row, r)
        for group in tl.static_range(0, H, 128):
            idx = row * H + group + col
            x = tl.load(X + idx).to(tl.float32)
            if BWD:
                dy = tl.load(Grad + idx).to(tl.float32)
                z = tl.div_rn(dy, r) + libdevice.mul_rn(2.0 * x, dm)
            else:
                z = tl.div_rn(x, r)
            tl.store(Out + idx, z)

    @triton.jit
    def _gemma4_geglu_kernel(
        X, Out, Grad, N, H: tl.constexpr, BACKWARD: tl.constexpr, BLOCK: tl.constexpr
    ):
        # Match MCore's standalone @jit_fuser fast_gelu (including fused
        # multiply-add), then round the gate and its incoming gradient at
        # the BF16 boundaries of the original gated multiply.
        off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = off < N
        idx = off + off // H * H
        x = tl.load(X + idx, mask, 0.0).to(tl.float32)
        value = tl.load(X + idx + H, mask, 0.0).to(tl.float32)
        k = 0.7978845608 * x
        p = 0.044715 * x
        cubic = p * x + 1.0
        tanh = libdevice.tanh(k * cubic)
        half = x * 0.5
        gelu = (half * (1.0 + tanh)).to(tl.bfloat16).to(tl.float32)
        if BACKWARD:
            dy = tl.load(Grad + off, mask, 0.0).to(tl.float32)
            g = (value * dy).to(tl.bfloat16).to(tl.float32)
            dt = (g * half) * (1.0 - tanh * tanh)
            dc = dt * k
            # Keep the derivative terms in autograd's accumulation order.
            gate = (
                dc * p
                + dc * x * 0.044715
                + dt * cubic * 0.7978845608
                + g * (1.0 + tanh) * 0.5
            )
            tl.store(Out + idx, gate, mask)
            tl.store(Out + idx + H, gelu * dy, mask)
        else:
            tl.store(Out + off, gelu * value, mask)


def _norm_forward(x: torch.Tensor, weight: torch.Tensor, eps: float):
    rows, width = x.shape
    stats = x.new_empty((rows,), dtype=torch.float32)
    y = torch.empty_like(x)
    _gemma4_rms_kernel[(rows,)](
        x,
        weight,
        y,
        stats,
        x,
        stats,
        x,
        eps,
        width,
        False,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return y, stats


def _geglu(x: torch.Tensor, dy: torch.Tensor | None = None) -> torch.Tensor:
    width = x.shape[-1] // 2
    elements = x.numel() // 2
    y = torch.empty_like(x) if dy is not None else x.new_empty((*x.shape[:-1], width))
    _gemma4_geglu_kernel[((elements + 1023) // 1024,)](
        x, y, dy, elements, width, dy is not None, 1024, num_warps=4
    )
    return y


@cache
def _compiled(fn: Any) -> Any:
    # The entire tensor-only function must compile. Never trace a collective,
    # a router, a mutable slot lookup or a control decision inside a layer.
    return torch.compile(fn, fullgraph=True, dynamic=True)


class _FrozenGemma4Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x, _second_edge, weight, eps):
        y, stats = _compiled(_norm_forward)(
            x.detach().view(-1, x.shape[-1]), weight, eps
        )
        ctx.save_for_backward(x, weight, stats)
        return y.view_as(x)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        (dy,) = grad_outputs
        x, weight, stats = ctx.saved_tensors
        direct = torch.empty_like(x)
        indirect = torch.empty_like(x)
        # libdevice.pow(x, -1.5) differs from ATen by an FP32 ULP. Keep
        # just this one value per row on ATen outside the Triton reduction.
        _gemma4_rms_kernel[(stats.numel(),)](
            x,
            weight,
            direct,
            stats,
            dy.contiguous(),
            stats.pow(-1.5),
            indirect,
            0.0,
            x.shape[-1],
            True,
            num_warps=1,
            enable_fp_fusion=False,
        )
        # Bridge casts x.float() twice. Returning a single summed gradient
        # reassociates (residual + indirect) + direct and changes LoRA grads.
        if x.dtype == torch.bfloat16:
            return indirect, direct, None, None
        return direct, indirect, None, None


class _Gemma4GeGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x):
        ctx.save_for_backward(x)
        return _compiled(_geglu)(x.detach())

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        (dy,) = grad_outputs
        return _compiled(_geglu)(ctx.saved_tensors[0].detach(), dy.contiguous())


def _value_norm_forward(x: torch.Tensor, eps: float):
    h = x.shape[-1]
    n = x.numel() // h
    s = torch.empty(n, dtype=torch.float32, device=x.device)
    y = torch.empty_like(x)
    _gemma4_value_kernel[(n,)](
        x, y, s, x, eps, h, False, num_warps=1, enable_fp_fusion=False
    )
    return y, s


class _Gemma4ValueNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x, eps):
        y, r = _compiled(_value_norm_forward)(x.detach(), eps)
        ctx.save_for_backward(x, r)
        return y

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        (dy,) = grad_outputs
        x, r = ctx.saved_tensors
        dx = torch.empty_like(x)
        _gemma4_value_kernel[(r.numel(),)](
            x,
            dx,
            r,
            dy.contiguous(),
            0.0,
            x.shape[-1],
            True,
            num_warps=1,
            enable_fp_fusion=False,
        )
        return dx, None


def _install_gemma4_value_norm(attention: Any) -> None:
    """Replace only ART's dense/MoE value normalization on this instance.

    ART takes the synthesized, pre-k_norm value projection from MCore even on
    tied global layers. Leave Edge's cross-layer KV producer and consumers alone.
    """
    from megatron.core.transformer.attention import SelfAttention

    original = getattr(attention, "get_query_key_value_tensors", None)
    if getattr(original, "__name__", "") != "_art_gemma4_get_query_key_value_tensors":
        return

    def get_qkv(
        hidden_states: torch.Tensor,
        key_value_states: torch.Tensor | None = None,
        **kwargs: Any,
    ):
        result = SelfAttention.get_query_key_value_tensors(
            attention, hidden_states, key_value_states, **kwargs
        )
        if len(result) < 3:
            return result
        value = result[2]
        width = value.shape[-1]
        eps = attention._v_norm_eps
        if (
            value.is_cuda
            and value.dtype in (torch.bfloat16, torch.float32)
            and width in (256, 512)
            and value.numel() // width >= 32
            and (not value.is_contiguous() or value.data_ptr() % 16 == 0)
            and value.numel() < 2**31
        ):
            flat = value.contiguous().view(-1, width)
            normed = _Gemma4ValueNorm.apply(flat, eps).view_as(value)
        else:
            vf = value.float()
            normed = (vf / (vf.pow(2).mean(-1, keepdim=True) + eps).sqrt()).to(
                value.dtype
            )
        return (*result[:2], normed, *result[3:])

    attention.get_query_key_value_tensors = get_qkv


def _install_frozen_norm(norm: Any) -> None:
    if not norm.with_scale or getattr(norm, "_art_compiled_norm", False):
        return
    original = norm.forward

    def forward(hidden_states: torch.Tensor):
        x, weight = hidden_states, norm.weight
        if (
            x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float32)
            and weight.dtype in (torch.bfloat16, torch.float32)
            and x.is_contiguous()
            and x.data_ptr() % 16 == 0
            and not weight.requires_grad
            and weight.is_contiguous()
            and x.shape[-1] in (256, 512, 1536, 2560, 2816, 3840)
            and x.shape[-1] == weight.numel()
            and x.numel() // x.shape[-1] >= 32
            and x.numel() < 2**31
        ):
            return _FrozenGemma4Norm.apply(x, x, weight, norm.eps)
        return original(x)

    norm.forward = forward
    norm._art_compiled_norm = True


def _install_fast_geglu(mlp: Any) -> None:
    from megatron.core.activations import fast_gelu

    cfg = mlp.config
    if (
        not _is_compiled_callable(fast_gelu)
        or cfg.activation_func is not fast_gelu
        or not cfg.gated_linear_unit
        or cfg.use_te_activation_func
        or cfg.bias_activation_fusion
        or cfg.activation_func_clamp_value is not None
        or cfg.activation_func_tanh_clamp_scale is not None
        or cfg.glu_linear_offset
    ):
        return

    def activate(x: torch.Tensor):
        if (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and 0 < x.numel() < 2**31
            and x.shape[-1] % 2 == 0
        ):
            return _Gemma4GeGLU.apply(x)
        gate, value = x.chunk(2, dim=-1)
        return fast_gelu(gate) * (value + 0.0)

    # MCore's activation-module path receives the complete [gate, up]
    # tensor. Keep routing probabilities, both GEMMs and LoRA in MCore.
    # The config can be shared with unrelated layers, so copy it locally.
    mlp.config = copy(cfg)
    mlp.config.use_te_activation_func = True
    mlp.activation_func = activate


def _supports_gemma4_fragments() -> bool:
    # The kernels depend on ATen CUDA's reduction order and on Inductor's
    # lowering of fast_gelu. Qualify new versions against the exact
    # forward/backward tests before enabling them.
    return (
        triton is not None
        and torch.cuda.is_available()
        and torch.version.cuda is not None
        and torch.__version__.startswith("2.11.")
        and triton.__version__.startswith("3.6.")
    )


def _compile_gemma4_fragments(chunk: torch.nn.Module) -> None:
    """Compile tensor operations without tracing mutable layer control flow."""
    from megatron.bridge.models.gemma.modeling_gemma4 import Gemma4RMSNorm
    from megatron.core.transformer.mlp import MLP
    from megatron.core.transformer.moe.experts import TEGroupedMLP

    for name, module in chunk.named_modules():
        if type(module) is Gemma4RMSNorm:
            _install_frozen_norm(module)
        elif name.endswith("self_attention"):
            _install_gemma4_value_norm(module)
        elif isinstance(module, (MLP, TEGroupedMLP)) and name.endswith(
            (".mlp", ".shared_experts", ".experts")
        ):
            _install_fast_geglu(module)


def _compile_transformer_layers(
    module: torch.nn.Module,
    *,
    layer_type: type[Any] | None = None,
    **compile_kwargs: Any,
) -> None:
    resolved_layer_type = (
        _transformer_layer_type() if layer_type is None else layer_type
    )
    for child in module.children():
        if isinstance(child, resolved_layer_type):
            physical_forward = getattr(child, "_art_gdn_island_physical_forward", None)
            if callable(physical_forward):
                if getattr(
                    child, "_art_gdn_island_compiled_physical_forward", None
                ) is not physical_forward and not _is_compiled_callable(
                    physical_forward
                ):
                    compiled_forward = torch.compile(physical_forward, **compile_kwargs)
                    setattr(
                        child,
                        "_art_gdn_island_physical_forward",
                        compiled_forward,
                    )
                    setattr(
                        child,
                        "_art_gdn_island_compiled_physical_forward",
                        compiled_forward,
                    )
                continue
            if getattr(child, "_compiled_call_impl", None) is None:
                # Compile the TransformerLayer in place via nn.Module.compile() so the
                # decoder retains the real TransformerLayer instance instead of an
                # OptimizedModule wrapper. megatron-core >= 0.20.1 full recompute
                # (`megatron.core.recompute.checkpointed_forward`) dispatches on
                # `isinstance(layer, TransformerLayer)`; replacing layers with
                # OptimizedModule silently routes them into the MambaLayer branch and
                # strips `attention_bias`, `padding_mask`, `context`, `context_mask`,
                # and `input_ids`.
                child.compile(**compile_kwargs)
            continue
        _compile_transformer_layers(
            child,
            layer_type=resolved_layer_type,
            **compile_kwargs,
        )


def configure_training_compile(
    *,
    model: ModelChunks,
    provider: Any,
    provider_bundle: ProviderBundle,
) -> bool:
    compile_workaround_config = provider_bundle.handler.compile_workaround_config(
        provider
    )
    handler_key = getattr(provider_bundle.handler, "key", None)
    gemma4 = handler_key in {"gemma4_dense", "gemma4_moe", "gemma4_edge"}
    transformer_layers_compiled = (
        compile_enabled()
        and not compile_workaround_config.disable_compile
        and (not gemma4 or _supports_gemma4_fragments())
    )
    flags = (
        compile_workaround_config.flags
        if transformer_layers_compiled
        else compile_workaround_config.unconditional_flags
    )
    if flags:
        install_torch_compile_workarounds(
            compile_workaround_config.model_copy(update={"flags": flags})
        )
    if gemma4:
        from art.megatron.context_parallel.core_attention import (
            install_gemma4_attention_boundary,
        )
        from art.megatron.training.gemma4_checkpoint import install_gemma4_checkpoint
        from art.megatron.training.model_chunks import unwrap_language_model

        if (
            transformer_layers_compiled
            and handler_key in {"gemma4_edge", "gemma4_moe"}
            and sys.version_info >= (3, 12)
            and torch.__version__.startswith("2.11.")
        ):
            # CPython dict watchers in 2.11 can outlive Edge and MoE layers.
            # On teardown, dict_recursive_tag_watch_callback then aborts in
            # GuardManager::unwatch_all_saved_dict_pointers. Use ordinary
            # guards for this worker, including backward and Flex kernels.
            _DYNAMO_CONFIG.use_recursive_dict_tags_for_guards = False
        for chunk in model:
            decoder = unwrap_language_model(chunk).decoder
            # Flex is independently compiled, even under the layer rollback.
            # Keep its CP1 reductions identical on cold and warm invocations.
            if transformer_layers_compiled or decoder.config.context_parallel_size == 1:
                for layer in decoder.layers:
                    install_gemma4_attention_boundary(
                        layer.self_attention.core_attention
                    )
            install_gemma4_checkpoint(
                decoder,
                edge=handler_key == "gemma4_edge",
            )
    if transformer_layers_compiled:
        _configure_dynamo()
        for chunk in model:
            if gemma4:
                _compile_gemma4_fragments(chunk)
            else:
                _compile_transformer_layers(chunk)
    return transformer_layers_compiled
