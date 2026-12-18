from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING, Any, cast

import torch
from torch._dynamo import config as dynamo_config

from art.megatron.compile_workarounds import (
    _disable,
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


def gemma4_backend(graph: torch.fx.GraphModule, inputs: list[Any]) -> Any:
    """Use ATen for the small RMS and tanh GELU graphs, including backward.

    Dynamic Inductor reductions can round differently *before* casting back
    to BF16. The GELU forward can agree even when its backward does not.
    Keep these decisions local to Gemma layers and their replayed MLPs.
    """
    import torch._inductor

    for node in graph.graph.nodes:
        if (
            node.op == "call_method"
            and node.target == "mean"
            and isinstance(node.args[0], torch.fx.Node)
            and node.args[0].target == "pow"
        ) or (
            node.target is torch.nn.functional.gelu
            and node.kwargs.get("approximate") == "tanh"
        ):
            return graph.forward
    return torch._inductor.compile(
        graph, inputs, options={"emulate_precision_casts": True}
    )


@torch.compiler.disable
def _gemma4_fast_gelu(x: torch.Tensor) -> torch.Tensor:
    # MCore's jit_fuser compiles fast_gelu even in the eager trainer. Keep
    # that kernel intact: inlining it into the gated multiply changes BF16
    # rounding, even with an eager backend for the outer graph.
    from megatron.core.activations import fast_gelu

    return fast_gelu(x)


def _preserve_gemma4_mlp_precision(mlp: torch.nn.Module) -> None:
    """Preserve MCore's standalone rounding in dense and both expert paths."""
    from megatron.core.activations import fast_gelu

    # With fixed top-k replay, inlining the grouped expert forward changes
    # adapter gradients even when every logit agrees. Keep this boundary
    # local to the routed experts. The shared path can still be compiled.
    experts = getattr(mlp, "experts", None)
    if experts is not None:
        experts.forward = _disable(experts.forward)

    # Grouped and shared experts cache the function at construction. Updating
    # just the config misses those call sites in forward and recomputation.
    for module in mlp.modules():
        for obj in (module, getattr(module, "config", None)):
            if getattr(obj, "activation_func", None) is fast_gelu:
                setattr(obj, "activation_func", _gemma4_fast_gelu)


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

        compile_kwargs["backend"] = gemma4_backend
        if (
            transformer_layers_compiled
            and handler_key in {"gemma4_edge", "gemma4_moe"}
            and sys.version_info >= (3, 12)
            and torch.__version__.startswith("2.11.")
        ):
            # CPython dict watchers in 2.11 can outlive Edge and MoE layers.
            # On teardown, dict_recursive_tag_watch_callback then aborts in
            # GuardManager::unwatch_all_saved_dict_pointers. Use ordinary
            # guards for this worker, including backward and MLP compilation.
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
                    if transformer_layers_compiled and handler_key != "gemma4_edge":
                        _preserve_gemma4_mlp_precision(layer.mlp)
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
