"""Model-support handler for Thinking Machines Lab's Inkling 2 (`inkling2` & `inkling2_loop`)."""

from __future__ import annotations

from typing import Any, Literal, Sequence

import torch
import torch.nn.functional as F

from art.megatron.inkling2.lora_vllm import (
    MOE_PROJECTION_SPECS,
    inkling2_from_vllm_lora_tensors,
    inkling2_to_vllm_lora_tensors,
)
from art.megatron.inkling2.spec import INKLING2_ATTENTION_TARGETS
from art.megatron.model_support.handlers.default_dense import (
    DefaultMoeHandler,
    _compile_workaround_flags_for_provider,
    install_leaf_decoder_input_preprocess_patch,
)
from art.megatron.model_support.spec import (
    CompileWorkaroundConfig,
    ExpertPackedLoraGroup,
    ExpertPackedLoraSlot,
    LayerFamilyInstance,
    PrefixTreeModelStateContext,
)

_FP32_QUERY_ATTRS: tuple[str, ...] = (
    "attn_res_query",
    "mlp_res_query",
    "output_res_query",
    "message_input_query",
)


def _prepare_module_mixed_precision(
    module: Any, *, topk_router_cls: type[Any], mark_keep_in_fp32: Any
) -> None:
    if isinstance(module, topk_router_cls) and module.enable_expert_bias:
        expert_bias = module._buffers.get("expert_bias")
        if isinstance(expert_bias, torch.Tensor) and expert_bias.dtype == torch.float32:
            module._keep_fp32_buffers = ("expert_bias",)
    fp32_names = [
        attr
        for attr in _FP32_QUERY_ATTRS
        if isinstance(param := module._parameters.get(attr), torch.Tensor)
        and param.dtype == torch.float32
    ]
    if not fp32_names:
        return
    for attr in fp32_names:
        mark_keep_in_fp32(module._parameters[attr])
    existing = set(getattr(module, "_keep_fp32_parameters", ()))
    module._keep_fp32_parameters = tuple(sorted(existing.union(fp32_names)))


def _validate_module_mixed_precision(
    module: Any,
    *,
    topk_router_cls: type[Any],
    layer_cls: type[Any],
    final_norm_cls: type[Any],
    quant_linear_cls: type[Any],
) -> None:
    if isinstance(module, layer_cls):
        for attr in ("attn_res_query", "mlp_res_query"):
            param = getattr(module, attr, None)
            if param is not None and param.dtype != torch.float32:
                raise RuntimeError(
                    f"Inkling 2 AttnRes parameter {attr} must stay FP32, got {param.dtype}."
                )
    elif isinstance(module, final_norm_cls):
        if module.output_res_query.dtype != torch.float32:
            raise RuntimeError(
                f"Inkling 2 output_res_query must stay FP32, got {module.output_res_query.dtype}."
            )
    elif isinstance(module, topk_router_cls) and module.enable_expert_bias:
        expert_bias = module._buffers.get("expert_bias")
        if isinstance(expert_bias, torch.Tensor) and expert_bias.dtype != torch.float32:
            raise RuntimeError(
                f"Inkling 2 router expert_bias must stay FP32, got {expert_bias.dtype}."
            )
    elif isinstance(module, quant_linear_cls):
        module.validate_storage_dtypes()

    msg_q = getattr(module, "message_input_query", None)
    if isinstance(msg_q, torch.Tensor) and msg_q.dtype != torch.float32:
        raise RuntimeError(
            f"Inkling 2 message_input_query must stay FP32, got {msg_q.dtype}."
        )


class Inkling2Handler(DefaultMoeHandler):
    """ART Megatron model-support handler for Inkling 2 (`inkling2` & `inkling2_loop`)."""

    key = "inkling2"
    is_moe = True
    cp_supported = True
    native_vllm_lora_status = "validated"
    supports_lora_layout = True

    def default_lora_layout(self) -> Any:
        from art.megatron.lora import LoraLayout

        return LoraLayout(expert="shared_outer")

    def identity_lora_model_config(self, base_config: Any) -> Any:
        return getattr(base_config, "text_config", base_config)

    def compile_workaround_config(self, provider: Any) -> CompileWorkaroundConfig:
        ep1_alltoall = (
            int(getattr(provider, "expert_model_parallel_size", 1) or 1) == 1
            and getattr(provider, "moe_token_dispatcher_type", None) == "alltoall"
        )
        flags = ("mlp_forward", "moe_forward")
        if ep1_alltoall:
            flags = (*flags, "moe_preprocess")
        return CompileWorkaroundConfig(
            flags=_compile_workaround_flags_for_provider(provider, flags),
            shared_expert_state=self._shared_expert_compile_state(provider),
        )

    def patch_provider(self, provider: Any, bridge: Any) -> None:
        del bridge
        from art.megatron.inkling2.spec import get_inkling2_decoder_block_spec

        provider.transformer_layer_spec = get_inkling2_decoder_block_spec
        provider.experimental_attention_variant = None
        provider.position_embedding_type = "none"
        provider.activation_func = F.silu
        provider.gated_linear_unit = True
        provider.add_bias_linear = False
        provider.add_qkv_bias = False
        provider.moe_router_score_function = "sigmoid"
        provider.moe_router_pre_softmax = False
        provider.moe_router_dtype = "fp32"
        provider.moe_router_bias_update_rate = 0.0
        provider.moe_router_load_balancing_type = "none"
        provider.moe_aux_loss_coeff = 0.0
        self.configure_provider_for_runtime(provider)

    def configure_provider_for_runtime(self, provider: Any) -> None:
        provider.mtp_num_layers = None
        provider.mtp_loss_scaling_factor = None
        provider.moe_shared_expert_overlap = False
        provider.bias_activation_fusion = False
        provider.bias_dropout_fusion = False
        provider.attention_softmax_in_fp32 = True

    def context_parallel_workload_profile(self, provider: Any) -> Any:
        from art.megatron.inkling2.spec import build_inkling2_context_parallel_profile

        profile = getattr(provider, "_art_context_parallel_workload_profile", None)
        if profile is None:
            profile = build_inkling2_context_parallel_profile(provider)
            provider._art_context_parallel_workload_profile = profile
        return profile

    def prepare_model_for_mixed_precision(self, model_chunks: Sequence[Any]) -> None:
        from megatron.core.transformer.module import mark_keep_in_fp32
        from megatron.core.transformer.moe.router import TopKRouter

        for chunk in model_chunks:
            for module in chunk.modules():
                _prepare_module_mixed_precision(
                    module,
                    topk_router_cls=TopKRouter,
                    mark_keep_in_fp32=mark_keep_in_fp32,
                )

    def validate_model_mixed_precision(self, model_chunks: Sequence[Any]) -> None:
        from megatron.core.transformer.moe.router import TopKRouter

        from art.megatron.inkling2.layer import (
            Inkling2FinalNorm,
            Inkling2TransformerLayer,
        )
        from art.megatron.inkling2.quant_experts import FrozenQuantGroupedLinear

        for chunk in model_chunks:
            for module in chunk.modules():
                _validate_module_mixed_precision(
                    module,
                    topk_router_cls=TopKRouter,
                    layer_cls=Inkling2TransformerLayer,
                    final_norm_cls=Inkling2FinalNorm,
                    quant_linear_cls=FrozenQuantGroupedLinear,
                )

    def install_preprocess_patch(self, model_chunks: Sequence[Any]) -> None:
        install_leaf_decoder_input_preprocess_patch(model_chunks)

    def build_prefix_tree_model_state(
        self, context: PrefixTreeModelStateContext
    ) -> dict[str, Any]:
        from art.megatron.inkling2.prefix_tree import (
            build_inkling2_context_parallel_state,
            build_inkling2_prefix_tree_state,
        )

        if context.context_parallel_state is not None:
            return {
                "inkling2": build_inkling2_context_parallel_state(
                    group_ids=context.group_ids,
                    parent_ids=context.parent_ids,
                    context_parallel_state=context.context_parallel_state,
                    device=context.device,
                    input_pos=context.input_pos,
                )
            }
        return {
            "inkling2": build_inkling2_prefix_tree_state(
                group_ids=context.group_ids,
                parent_ids=context.parent_ids,
                device=context.device,
            )
        }

    def correctness_precision(self) -> Literal["bf16", "fp32"]:
        return "bf16"

    def correctness_use_fp32_lora_reference(self) -> bool:
        return False

    def collect_layer_families(self, provider: Any) -> list[LayerFamilyInstance]:
        spec = getattr(provider, "inkling2_spec", None)
        num_layers = int(
            getattr(provider, "num_layers", 0)
            or (spec.num_hidden_layers if spec is not None else 24)
        )
        local_layers = set(spec.local_layer_ids) if spec is not None else set()
        local_idx = next((i for i in range(num_layers) if i in local_layers), 0)
        full_idx = next((i for i in range(num_layers) if i not in local_layers), 5)
        return [
            LayerFamilyInstance(key="inkling2_local_attention", layer_index=local_idx),
            LayerFamilyInstance(key="inkling2_full_attention", layer_index=full_idx),
            LayerFamilyInstance(key="grouped_moe_mlp", layer_index=0),
        ]

    def identity_lora_target_parameters(
        self,
        model: Any,
        *,
        target_modules: list[str],
    ) -> list[str]:
        targets = set(target_modules)
        suffixes = tuple(
            f".{t}.weight" for t in targets & set(INKLING2_ATTENTION_TARGETS)
        )
        include_experts = "experts" in targets
        include_lm_head = "lm_head" in targets
        return [
            name
            for name, _ in model.named_parameters()
            if (suffixes and name.endswith(suffixes))
            or (include_experts and ".experts." in name)
            or (include_lm_head and name.endswith("output_layer.weight"))
        ]

    def apply_lora_adapters(
        self,
        model_chunks: Sequence[Any],
        provider: Any,
        *,
        target_modules: list[str],
        rank: int,
        alpha: int,
        lora_layout: Any = None,
    ) -> None:
        from megatron.core.transformer.transformer_layer import TransformerLayer

        from art.megatron.inkling2.attention import Inkling2SelfAttention
        from art.megatron.inkling2.lora import (
            apply_inkling2_attention_lora,
            apply_inkling2_lm_head_lora,
            inkling2_adapter_layer_prefix,
            wrap_inkling2_grouped_moe_experts,
        )
        from art.megatron.lora import LoRA, _is_language_transformer_layer_name

        targets = set(target_modules)
        resolved_layout = lora_layout or self.default_lora_layout()
        for chunk in model_chunks:
            for module_name, layer in chunk.named_modules():
                if not isinstance(layer, TransformerLayer) or not (
                    _is_language_transformer_layer_name(module_name)
                ):
                    continue
                prefix = inkling2_adapter_layer_prefix(layer)
                if isinstance(layer.self_attention, Inkling2SelfAttention):
                    apply_inkling2_attention_lora(
                        layer.self_attention,
                        adapter_model_prefix=prefix,
                        provider=provider,
                        target_modules=targets,
                        rank=rank,
                        alpha=alpha,
                        lora_layout=resolved_layout,
                    )
                experts = getattr(layer.mlp, "experts", None)
                if experts is not None:
                    wrap_inkling2_grouped_moe_experts(
                        experts,
                        adapter_model_prefix=prefix,
                        target_modules=targets,
                        rank=rank,
                        alpha=alpha,
                        lora_layout=resolved_layout,
                    )

        if "lm_head" in targets:
            apply_inkling2_lm_head_lora(
                model_chunks,
                rank=rank,
                alpha=alpha,
                lora_layout=resolved_layout,
            )

        for chunk in model_chunks:
            for module in chunk.modules():
                if isinstance(module, LoRA):
                    module.lora_layout = resolved_layout

    def build_adapter_weights_by_base(
        self, model_chunks: Sequence[Any]
    ) -> dict[str, list[Any]]:
        from megatron.core.transformer.transformer_layer import TransformerLayer

        from art.megatron.inkling2.attention import Inkling2SelfAttention
        from art.megatron.inkling2.lora import (
            add_inkling2_attention_adapter_weights,
        )
        from art.megatron.weights.adapter_export import (
            add_grouped_moe_adapter_weights,
            add_lm_head_adapter_weights,
            layer_base_prefix,
        )

        result: dict[str, list[Any]] = {}
        for chunk in model_chunks:
            for module_name, layer in chunk.named_modules():
                if not isinstance(layer, TransformerLayer) or not isinstance(
                    layer.self_attention, Inkling2SelfAttention
                ):
                    continue
                prefix = layer_base_prefix(layer, module_name=module_name)
                add_inkling2_attention_adapter_weights(
                    result,
                    layer_prefix=prefix,
                    attention=layer.self_attention,
                )
                experts = getattr(layer.mlp, "experts", None)
                if experts is not None:
                    add_grouped_moe_adapter_weights(
                        result, layer_prefix=prefix, experts=experts
                    )
        add_lm_head_adapter_weights(result, model_chunks=model_chunks)
        return result

    def expert_packed_lora_groups(self) -> tuple[ExpertPackedLoraGroup, ...]:
        slots = tuple(
            ExpertPackedLoraSlot(
                source_projection=art_mod,
                source_lora=lora,
                output_suffix=f"{proj}.{lora}.weight",
                pack_layout=(
                    "expert_rows" if lora == "lora_A" else "rank_major_expert_cols"
                ),
            )
            for proj, art_mod, _ in MOE_PROJECTION_SPECS
            for lora in ("lora_A", "lora_B")
        )
        return (ExpertPackedLoraGroup(art_group_suffix=".mlp.experts", slots=slots),)

    def to_vllm_lora_tensors(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        adapter_config: dict[str, Any],
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        return inkling2_to_vllm_lora_tensors(tensors, adapter_config=adapter_config)

    def from_vllm_lora_tensors(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        adapter_config: dict[str, Any],
    ) -> dict[str, torch.Tensor]:
        return inkling2_from_vllm_lora_tensors(tensors, adapter_config=adapter_config)


def ensure_inkling2_bridge_registered() -> None:
    from art.megatron.inkling2.bridge import (
        ensure_inkling2_bridge_registered as _ensure,
    )

    _ensure()


INKLING2_HANDLER = Inkling2Handler()

__all__ = [
    "INKLING2_HANDLER",
    "Inkling2Handler",
    "ensure_inkling2_bridge_registered",
]
