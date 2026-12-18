from __future__ import annotations

import os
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
    enabled = compile_enabled()
    flags = (
        compile_workaround_config.flags
        if enabled and not compile_workaround_config.disable_compile
        else compile_workaround_config.unconditional_flags
    )
    if flags:
        install_torch_compile_workarounds(
            compile_workaround_config.model_copy(update={"flags": flags})
        )
    transformer_layers_compiled = (
        enabled and not compile_workaround_config.disable_compile
    )
    handler_key = getattr(provider_bundle.handler, "key", None)
    compile_kwargs: dict[str, Any] = {}
    if handler_key in {"gemma4_dense", "gemma4_moe", "gemma4_edge"}:
        from art.megatron.context_parallel.core_attention import (
            install_gemma4_attention_boundary,
        )
        from art.megatron.training.gemma4_checkpoint import install_gemma4_checkpoint
        from art.megatron.training.model_chunks import unwrap_language_model

        # Preserve the intervening BF16 rounding points in fused kernels.
        compile_kwargs["options"] = {"emulate_precision_casts": True}
        for chunk in model:
            decoder = unwrap_language_model(chunk).decoder
            if transformer_layers_compiled:
                for layer in decoder.layers:
                    install_gemma4_attention_boundary(
                        layer.self_attention.core_attention
                    )
            install_gemma4_checkpoint(
                decoder,
                edge=handler_key == "gemma4_edge",
                compile_mlp=transformer_layers_compiled,
            )
    if transformer_layers_compiled:
        _configure_dynamo()
        for chunk in model:
            _compile_transformer_layers(chunk, **compile_kwargs)
    return transformer_layers_compiled
