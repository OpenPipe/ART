"""Model-support handler for `zai-org/GLM-5.3-Flash` (`glm5_next`)."""

from __future__ import annotations

import re
from typing import Any, Literal, Sequence, cast

import torch

from art.megatron.model_support.handlers.default_dense import (
    DefaultMoeHandler,
    _compile_workaround_flags_for_provider,
)
from art.megatron.model_support.spec import (
    CompileWorkaroundConfig,
    ExpertPackedLoraGroup,
    ExpertPackedLoraSlot,
    LayerFamilyInstance,
    PrefixTreeModelStateContext,
)

_ART_LAYER_PREFIX = "base_model.model.model.layers."
_VLLM_LAYER_PREFIX = "base_model.model.model.language_model.layers."
_ART_MOE_EXPERT_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.mlp\.experts)\.(?P<expert>\d+)\."
    r"(?P<module>gate_up_proj|down_proj)\.(?P<lora>lora_[AB])\.weight$"
)
_VLLM_MOE_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.mlp\.experts)\."
    r"(?:(?P<base_layer>base_layer)\.)?(?P<lora>lora_[AB])\.weight$"
)
_PEFT_3D_MOE_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.mlp\.experts)\.(?P<proj>w1|w2|w3)\.(?P<lora>lora_[AB])\.weight$"
)


def _to_vllm_key(key: str) -> str:
    if key.startswith(_ART_LAYER_PREFIX):
        return key.replace(_ART_LAYER_PREFIX, _VLLM_LAYER_PREFIX, 1)
    return key


def _from_vllm_key(key: str) -> str:
    if key.startswith(_VLLM_LAYER_PREFIX):
        return key.replace(_VLLM_LAYER_PREFIX, _ART_LAYER_PREFIX, 1)
    return key


def _pack_vllm_3d_lora_b(blocks: list[torch.Tensor]) -> torch.Tensor:
    stacked = torch.stack(blocks, dim=0)
    return stacked.permute(1, 2, 0).reshape(stacked.shape[1], -1).contiguous()


def _unpack_vllm_3d_lora_b(
    tensor: torch.Tensor, *, num_experts: int, rank: int
) -> torch.Tensor:
    return tensor.reshape(tensor.shape[0], rank, num_experts).permute(2, 0, 1)


def _glm53_to_vllm_lora_tensors(
    tensors: dict[str, torch.Tensor],
    *,
    adapter_config: dict[str, Any],
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Convert GLM-5.3 ART canonical LoRA tensors to vLLM PEFT format (no Qwen q_proj permute)."""
    grouped: dict[str, dict[int, dict[str, dict[str, torch.Tensor]]]] = {}
    used_keys: set[str] = set()
    for key, tensor in tensors.items():
        match = _ART_MOE_EXPERT_KEY_RE.match(key)
        if match is not None:
            grouped.setdefault(match.group("prefix"), {}).setdefault(
                int(match.group("expert")), {}
            ).setdefault(match.group("module"), {})[match.group("lora")] = tensor
            used_keys.add(key)

    transformed: dict[str, torch.Tensor] = {}
    for prefix, experts in grouped.items():
        vllm_prefix = _to_vllm_key(prefix)
        blocks: dict[tuple[str, str], list[torch.Tensor]] = {
            ("gate_up_proj", "lora_A"): [],
            ("gate_up_proj", "lora_B"): [],
            ("down_proj", "lora_A"): [],
            ("down_proj", "lora_B"): [],
        }
        # The packed representation uses row position as the expert ID.
        if sorted(experts) != list(range(len(experts))):
            raise ValueError(f"{prefix}: expected consecutive expert IDs from zero")
        for expert in range(len(experts)):
            modules = experts[expert]
            try:
                for slot in blocks:
                    blocks[slot].append(modules[slot[0]][slot[1]].contiguous())
            except KeyError as exc:
                raise RuntimeError(
                    f"Incomplete GLM-5.3 MoE LoRA block for {prefix}.{expert}"
                ) from exc
        transformed[f"{vllm_prefix}.base_layer.lora_A.weight"] = torch.cat(
            blocks[("gate_up_proj", "lora_A")], dim=0
        ).contiguous()
        transformed[f"{vllm_prefix}.base_layer.lora_B.weight"] = _pack_vllm_3d_lora_b(
            blocks[("gate_up_proj", "lora_B")]
        )
        transformed[f"{vllm_prefix}.lora_A.weight"] = torch.cat(
            blocks[("down_proj", "lora_A")], dim=0
        ).contiguous()
        transformed[f"{vllm_prefix}.lora_B.weight"] = _pack_vllm_3d_lora_b(
            blocks[("down_proj", "lora_B")]
        )

    for key, tensor in tensors.items():
        if key in used_keys:
            continue
        vllm_key = _to_vllm_key(key)
        if vllm_key in transformed:
            raise RuntimeError(
                f"Duplicate GLM-5.3 LoRA tensor after vLLM export: {vllm_key}"
            )
        transformed[vllm_key] = tensor

    config = dict(adapter_config)
    return transformed, config


def _glm53_from_vllm_lora_tensors(
    tensors: dict[str, torch.Tensor],
    *,
    adapter_config: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Restore GLM-5.3 vLLM / 3D PEFT LoRA tensors to ART canonical internal format."""
    fused_groups: dict[str, dict[str, torch.Tensor]] = {}
    peft_3d_groups: dict[str, dict[tuple[str, str], torch.Tensor]] = {}
    used_keys: set[str] = set()
    for key, tensor in tensors.items():
        m_fused = _VLLM_MOE_KEY_RE.match(key)
        if m_fused is not None:
            slot = (
                f"base_layer.{m_fused.group('lora')}"
                if m_fused.group("base_layer")
                else m_fused.group("lora")
            )
            fused_groups.setdefault(m_fused.group("prefix"), {})[slot] = tensor
            used_keys.add(key)
            continue
        m_3d = _PEFT_3D_MOE_KEY_RE.match(key)
        if m_3d is not None:
            peft_3d_groups.setdefault(m_3d.group("prefix"), {})[
                (m_3d.group("proj"), m_3d.group("lora"))
            ] = tensor
            used_keys.add(key)

    transformed: dict[str, torch.Tensor] = {}
    if fused_groups:
        rank = int(adapter_config["r"])
        if rank <= 0:
            raise RuntimeError(f"GLM-5.3 LoRA rank must be positive, got {rank}.")
        for prefix, slots in fused_groups.items():
            try:
                gate_up_a = slots["base_layer.lora_A"]
                gate_up_b = slots["base_layer.lora_B"]
                down_a = slots["lora_A"]
                down_b = slots["lora_B"]
            except KeyError as exc:
                raise RuntimeError(
                    f"Incomplete GLM-5.3 fused vLLM MoE LoRA block for {prefix}"
                ) from exc
            if gate_up_a.shape[0] % rank != 0:
                raise RuntimeError(
                    f"{prefix}: gate_up lora_A rows {gate_up_a.shape[0]} not divisible by rank {rank}"
                )
            num_experts = gate_up_a.shape[0] // rank
            art_prefix = _from_vllm_key(prefix)
            gate_up_b_3d = _unpack_vllm_3d_lora_b(
                gate_up_b, num_experts=num_experts, rank=rank
            )
            down_b_3d = _unpack_vllm_3d_lora_b(
                down_b, num_experts=num_experts, rank=rank
            )
            for expert in range(num_experts):
                row = expert * rank
                transformed[f"{art_prefix}.{expert}.gate_up_proj.lora_A.weight"] = (
                    gate_up_a[row : row + rank].clone().contiguous()
                )
                transformed[f"{art_prefix}.{expert}.gate_up_proj.lora_B.weight"] = (
                    gate_up_b_3d[expert].clone().contiguous()
                )
                transformed[f"{art_prefix}.{expert}.down_proj.lora_A.weight"] = (
                    down_a[row : row + rank].clone().contiguous()
                )
                transformed[f"{art_prefix}.{expert}.down_proj.lora_B.weight"] = (
                    down_b_3d[expert].clone().contiguous()
                )

    for prefix, slots in peft_3d_groups.items():
        try:
            w1_a = slots[("w1", "lora_A")]
            w1_b = slots[("w1", "lora_B")]
            w3_b = slots[("w3", "lora_B")]
            w2_a = slots[("w2", "lora_A")]
            w2_b = slots[("w2", "lora_B")]
        except KeyError as exc:
            raise RuntimeError(
                f"Incomplete GLM-5.3 3D PEFT MoE LoRA block for {prefix}"
            ) from exc
        num_experts = max(
            int(w1_a.shape[0]),
            int(w1_b.shape[0]),
            int(w3_b.shape[0]),
            int(w2_a.shape[0]),
            int(w2_b.shape[0]),
        )
        # The fused Megatron projection has only one A factor. An omitted
        # w3 A means tied weights, but a distinct A cannot be represented.
        w3_a = slots.get(("w3", "lora_A"))
        if w3_a is not None and not (
            w1_a.ndim == 3
            and w3_a.ndim == 3
            and w1_a.dtype == w3_a.dtype
            and w1_a.shape[1:] == w3_a.shape[1:]
            and w3_a.shape[0] in (1, num_experts)
            and w1_a.shape[0] in (1, num_experts)
            and torch.equal(
                w1_a.expand(num_experts, -1, -1), w3_a.expand(num_experts, -1, -1)
            )
        ):
            raise ValueError(
                f"{prefix}: GLM-5.3 gate_up_proj requires matching w1 and w3 LoRA-A factors"
            )
        # The fused projection splits B at its midpoint, even if uneven
        # inputs happen to add up to the expected total width.
        if w1_b.shape[1] != w3_b.shape[1]:
            raise ValueError(f"{prefix}: w1 and w3 must have equal widths")
        gate_up_b_3d = torch.cat((w1_b, w3_b), dim=1).contiguous()
        art_prefix = _from_vllm_key(prefix)
        for expert in range(num_experts):
            a_idx = 0 if w1_a.shape[0] == 1 else expert
            b2_idx = 0 if w2_b.shape[0] == 1 else expert
            transformed[f"{art_prefix}.{expert}.gate_up_proj.lora_A.weight"] = (
                w1_a[a_idx].clone().contiguous()
            )
            transformed[f"{art_prefix}.{expert}.gate_up_proj.lora_B.weight"] = (
                gate_up_b_3d[expert].clone().contiguous()
            )
            transformed[f"{art_prefix}.{expert}.down_proj.lora_A.weight"] = (
                w2_a[expert].clone().contiguous()
            )
            transformed[f"{art_prefix}.{expert}.down_proj.lora_B.weight"] = (
                w2_b[b2_idx].clone().contiguous()
            )

    for key, tensor in tensors.items():
        if key in used_keys:
            continue
        art_key = _from_vllm_key(key)
        if art_key in transformed:
            raise RuntimeError(
                f"Duplicate GLM-5.3 LoRA tensor after vLLM import: {art_key}"
            )
        transformed[art_key] = tensor
    return transformed


class Glm53Handler(DefaultMoeHandler):
    """ART Megatron model-support handler for `zai-org/GLM-5.3-Flash` (`glm5_next`)."""

    key = "glm53"
    is_moe = True
    has_recurrent_layers = True
    build_gdn_execution_spec = True
    cp_supported = True
    native_vllm_lora_status = "validated"
    supports_lora_layout = True

    def identity_lora_model_config(self, base_config: Any) -> Any:
        return getattr(base_config, "text_config", base_config)

    def configure_tokenizer(
        self,
        tokenizer: Any,
        *,
        internal_config: Any,
    ) -> Any:
        if not any(
            internal_config.get(key) is not None
            for key in ("chat_template", "chat_template_path")
        ):
            from art.utils.chat_template import TOOL_CALL_ARGUMENTS_AS_MAPPING_ATTR

            setattr(tokenizer, TOOL_CALL_ARGUMENTS_AS_MAPPING_ATTR, True)
        return tokenizer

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
        from art.megatron.glm53.spec import get_glm53_decoder_block_spec

        provider.transformer_layer_spec = get_glm53_decoder_block_spec
        provider.experimental_attention_variant = None
        provider.position_embedding_type = "none"
        provider.mtp_num_layers = None
        provider.mtp_loss_scaling_factor = None
        provider.moe_router_bias_update_rate = 0.0
        provider.moe_aux_loss_coeff = 0.0
        provider.moe_shared_expert_overlap = False
        provider.attention_softmax_in_fp32 = True
        swiglu_limit = float(getattr(provider, "glm53_swiglu_limit", 10.0))
        if swiglu_limit > 0:
            provider.bias_activation_fusion = False
            provider.activation_func_clamp_value = swiglu_limit
        provider.art_pipeline_activation_multiplier = int(
            getattr(provider, "glm53_hc_mult", 4)
        )

    def configure_provider_for_runtime(self, provider: Any) -> None:
        provider.mtp_num_layers = None
        provider.mtp_loss_scaling_factor = None
        provider.moe_shared_expert_overlap = False
        provider.bias_activation_fusion = False
        provider.art_pipeline_activation_multiplier = int(
            getattr(provider, "glm53_hc_mult", 4)
        )

    def context_parallel_workload_profile(self, provider: Any) -> Any:
        from art.megatron.glm53.spec import build_glm53_context_parallel_profile

        profile = getattr(provider, "_art_context_parallel_workload_profile", None)
        if profile is None:
            profile = build_glm53_context_parallel_profile(provider)
            provider._art_context_parallel_workload_profile = profile
        return profile

    def prepare_model_for_mixed_precision(self, model_chunks: Sequence[Any]) -> None:
        from megatron.core.transformer.moe.router import TopKRouter

        for chunk in model_chunks:
            for module in chunk.modules():
                if isinstance(module, TopKRouter) and module.enable_expert_bias:
                    expert_bias = module._buffers.get("expert_bias")
                    if (
                        isinstance(expert_bias, torch.Tensor)
                        and expert_bias.dtype == torch.float32
                    ):
                        module._keep_fp32_buffers = ("expert_bias",)

    def validate_model_mixed_precision(self, model_chunks: Sequence[Any]) -> None:
        from megatron.core.transformer.moe.router import TopKRouter

        from art.megatron.glm53.kda_cp import Glm53KdaSelfAttention
        from art.megatron.glm53.layer import (
            FrozenFp8GroupedLinear,
            Glm53TransformerLayer,
        )

        for chunk in model_chunks:
            for module in chunk.modules():
                if isinstance(module, Glm53TransformerLayer):
                    for attr in (
                        "hc_attn_fn",
                        "hc_attn_base",
                        "hc_attn_scale",
                        "hc_ffn_fn",
                        "hc_ffn_base",
                        "hc_ffn_scale",
                    ):
                        param = getattr(module, attr)
                        if param.dtype != torch.float32:
                            raise RuntimeError(
                                f"GLM-5.3 mHC parameter {attr} must stay FP32, got {param.dtype}."
                            )
                elif isinstance(module, Glm53KdaSelfAttention):
                    for attr in ("A_log", "dt_bias"):
                        param = getattr(module, attr)
                        if param.dtype != torch.float32:
                            raise RuntimeError(
                                f"GLM-5.3 KDA parameter {attr} must stay FP32, got {param.dtype}."
                            )
                elif isinstance(module, TopKRouter) and module.enable_expert_bias:
                    expert_bias = module._buffers.get("expert_bias")
                    if (
                        isinstance(expert_bias, torch.Tensor)
                        and expert_bias.dtype != torch.float32
                    ):
                        raise RuntimeError(
                            f"GLM-5.3 router expert_bias must stay FP32, got {expert_bias.dtype}."
                        )
                elif isinstance(module, FrozenFp8GroupedLinear):
                    if module._weight_fp8.dtype != torch.float8_e4m3fn:
                        raise RuntimeError(
                            "GLM-5.3 frozen FP8 expert weights lost float8_e4m3fn dtype."
                        )
                    if module._scale_inv.dtype != torch.float32:
                        raise RuntimeError(
                            "GLM-5.3 frozen FP8 expert scale_inv lost float32 dtype."
                        )

    def install_preprocess_patch(self, model_chunks: Sequence[Any]) -> None:
        from art.megatron.glm53.offload import install_glm53_mhc_offload
        from art.megatron.model_support.handlers.default_dense import (
            install_leaf_decoder_input_preprocess_patch,
        )

        install_leaf_decoder_input_preprocess_patch(model_chunks)
        install_glm53_mhc_offload(model_chunks)

    def build_prefix_tree_model_state(
        self, context: PrefixTreeModelStateContext
    ) -> dict[str, Any]:
        from art.megatron.glm53.mla_attention import (
            build_glm53_context_parallel_state,
            build_glm53_prefix_tree_state,
        )

        if context.context_parallel_state is not None:
            return {
                "glm53": build_glm53_context_parallel_state(
                    group_ids=context.group_ids,
                    parent_ids=context.parent_ids,
                    context_parallel_state=context.context_parallel_state,
                    device=context.device,
                )
            }
        return {
            "glm53": build_glm53_prefix_tree_state(
                group_ids=context.group_ids,
                parent_ids=context.parent_ids,
                device=context.device,
            )
        }

    def correctness_precision(self) -> Literal["bf16", "fp32"]:
        return "bf16"

    def correctness_use_fp32_lora_reference(self) -> bool:
        return False

    def correctness_phase_pass_fns(self, oracle_harness: Any) -> dict[str, Any]:
        nonzero = {"typical_abs_scale": 0.0, "candidate_abs_scale": 0.0}
        forward = oracle_harness.MetricThresholdRule(
            limits={"mean_abs_pct": 3.0}, minimums=nonzero
        )
        grad = oracle_harness.MetricThresholdRule(
            limits={"mean_abs_pct": 5.0}, minimums=nonzero
        )
        return {
            "forward": forward,
            "outputs": forward,
            "losses": oracle_harness.MetricThresholdRule(limits={"mean_abs_pct": 0.5}),
            "grads": grad,
            "deltas": grad,
            "router_scores": forward,
            "router_topk_ids": oracle_harness.MetricThresholdRule(
                limits={"topk_mismatch_fraction": 0.0, "top1_mismatch_fraction": 0.0}
            ),
        }

    def collect_layer_families(self, provider: Any) -> list[LayerFamilyInstance]:
        layer_types = tuple(getattr(provider, "glm53_layer_types", ()))
        moe_freq = tuple(getattr(provider, "moe_layer_freq", ()))
        kda_idx = next(
            (i for i, t in enumerate(layer_types) if t == "linear_attention"), 0
        )
        mla_idx = next(
            (
                i
                for i, t in enumerate(layer_types)
                if t
                in {"deepseek_sparse_attention", "indexed_attention", "full_attention"}
            ),
            3,
        )
        dense_idx = next((i for i, m in enumerate(moe_freq) if not m), 0)
        moe_idx = next((i for i, m in enumerate(moe_freq) if m), 3)
        return [
            LayerFamilyInstance(key="glm53_kda_attention", layer_index=kda_idx),
            LayerFamilyInstance(key="glm53_nope_mla_attention", layer_index=mla_idx),
            LayerFamilyInstance(key="dense_mlp", layer_index=dense_idx),
            LayerFamilyInstance(key="grouped_moe_mlp", layer_index=moe_idx),
            LayerFamilyInstance(key="shared_experts_mlp", layer_index=moe_idx),
        ]

    def identity_lora_target_parameters(
        self,
        model: Any,
        *,
        target_modules: list[str],
    ) -> list[str]:
        targets = set(target_modules)
        suffixes = tuple(f"{target}.weight" for target in targets - {"experts"})
        return [
            name
            for name, _ in model.named_parameters()
            if ".indexer." not in name
            and not name.endswith(".kv_b_proj.weight")
            and (
                name.endswith(suffixes)
                or ("experts" in targets and ".experts." in name)
            )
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

        from art.megatron.glm53.kda_cp import Glm53KdaSelfAttention
        from art.megatron.glm53.lora import (
            apply_glm53_kda_lora,
            apply_glm53_lm_head_lora,
            apply_glm53_mla_lora,
            wrap_glm53_grouped_moe_experts,
        )
        from art.megatron.glm53.mla_attention import Glm53SelfAttention
        from art.megatron.lora import (
            LoRA,
            LoraLayout,
            _adapter_model_prefix,
            _is_language_transformer_layer_name,
            wrap_dense_mlp,
            wrap_shared_experts_mlp,
        )

        targets = set(target_modules)
        if "kv_b_proj" in targets:
            raise ValueError(
                "GLM-5.3-Flash does not support kv_b_proj LoRA because sparse MLA "
                "executes statically absorbed W_K/W_V weights."
            )
        resolved_layout = lora_layout or LoraLayout()
        for chunk in model_chunks:
            for module_name, layer in chunk.named_modules():
                if not isinstance(layer, TransformerLayer) or not (
                    _is_language_transformer_layer_name(module_name)
                ):
                    continue
                prefix = _adapter_model_prefix(layer)
                if isinstance(layer.self_attention, Glm53KdaSelfAttention):
                    apply_glm53_kda_lora(
                        layer.self_attention,
                        adapter_model_prefix=prefix,
                        provider=provider,
                        target_modules=targets,
                        rank=rank,
                        alpha=alpha,
                        lora_layout=resolved_layout,
                    )
                elif isinstance(layer.self_attention, Glm53SelfAttention):
                    apply_glm53_mla_lora(
                        layer.self_attention,
                        adapter_model_prefix=prefix,
                        provider=provider,
                        target_modules=targets,
                        rank=rank,
                        alpha=alpha,
                        lora_layout=resolved_layout,
                    )
                else:
                    raise TypeError(
                        "GLM-5.3 layer has unsupported self_attention "
                        f"{type(layer.self_attention).__name__}."
                    )

                experts = getattr(layer.mlp, "experts", None)
                if experts is None:
                    wrap_dense_mlp(
                        layer.mlp,
                        adapter_model_prefix=prefix,
                        provider=provider,
                        target_modules=targets,
                        rank=rank,
                        alpha=alpha,
                    )
                    continue

                wrap_glm53_grouped_moe_experts(
                    experts,
                    adapter_model_prefix=prefix,
                    target_modules=targets,
                    rank=rank,
                    alpha=alpha,
                    lora_layout=resolved_layout,
                )
                shared_experts = getattr(layer.mlp, "shared_experts", None)
                if shared_experts is not None:
                    # CRITICAL: GLM-5.3 uses PLURAL `mlp.shared_experts.*`!
                    wrap_shared_experts_mlp(
                        shared_experts,
                        adapter_model_prefix=prefix,
                        provider=provider,
                        target_modules=targets,
                        rank=rank,
                        alpha=alpha,
                        module_namespace="mlp.shared_experts",
                    )

        if "lm_head" in targets:
            apply_glm53_lm_head_lora(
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

        from art.megatron.glm53.kda_cp import Glm53KdaSelfAttention
        from art.megatron.glm53.lora import (
            add_glm53_attention_adapter_weights,
            add_glm53_lm_head_adapter_weights,
        )
        from art.megatron.glm53.mla_attention import Glm53SelfAttention
        from art.megatron.weights.adapter_export import (
            add_dense_mlp_adapter_weights,
            add_grouped_moe_adapter_weights,
            add_shared_experts_adapter_weights,
            layer_base_prefix,
        )

        result: dict[str, list[Any]] = {}
        for chunk in model_chunks:
            for module_name, layer in chunk.named_modules():
                if not isinstance(layer, TransformerLayer) or not isinstance(
                    layer.self_attention, (Glm53KdaSelfAttention, Glm53SelfAttention)
                ):
                    continue
                prefix = layer_base_prefix(layer, module_name=module_name)
                add_glm53_attention_adapter_weights(
                    result,
                    layer_prefix=prefix,
                    attention=layer.self_attention,
                )
                experts = getattr(layer.mlp, "experts", None)
                if experts is None:
                    add_dense_mlp_adapter_weights(
                        result, layer_prefix=prefix, mlp=layer.mlp
                    )
                    continue
                add_grouped_moe_adapter_weights(
                    result, layer_prefix=prefix, experts=experts
                )
                shared_experts = getattr(layer.mlp, "shared_experts", None)
                if shared_experts is not None:
                    add_shared_experts_adapter_weights(
                        result,
                        layer_prefix=prefix,
                        shared_experts=shared_experts,
                    )
        add_glm53_lm_head_adapter_weights(result, model_chunks=model_chunks)
        return result

    def expert_packed_lora_groups(self) -> tuple[ExpertPackedLoraGroup, ...]:
        return (
            ExpertPackedLoraGroup(
                art_group_suffix=".mlp.experts",
                slots=(
                    ExpertPackedLoraSlot(
                        source_projection="gate_up_proj",
                        source_lora="lora_A",
                        output_suffix="base_layer.lora_A.weight",
                        pack_layout="expert_rows",
                    ),
                    ExpertPackedLoraSlot(
                        source_projection="gate_up_proj",
                        source_lora="lora_B",
                        output_suffix="base_layer.lora_B.weight",
                        pack_layout="rank_major_expert_cols",
                    ),
                    ExpertPackedLoraSlot(
                        source_projection="down_proj",
                        source_lora="lora_A",
                        output_suffix="lora_A.weight",
                        pack_layout="expert_rows",
                    ),
                    ExpertPackedLoraSlot(
                        source_projection="down_proj",
                        source_lora="lora_B",
                        output_suffix="lora_B.weight",
                        pack_layout="rank_major_expert_cols",
                    ),
                ),
            ),
        )

    def to_vllm_lora_tensors(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        adapter_config: dict[str, Any],
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        return _glm53_to_vllm_lora_tensors(tensors, adapter_config=adapter_config)

    def from_vllm_lora_tensors(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        adapter_config: dict[str, Any],
    ) -> dict[str, torch.Tensor]:
        return _glm53_from_vllm_lora_tensors(tensors, adapter_config=adapter_config)


def ensure_glm53_bridge_registered() -> None:
    from art.megatron.glm53.bridge import ensure_glm53_bridge_registered as _ensure

    _ensure()


GLM53_HANDLER = Glm53Handler()

__all__ = [
    "GLM53_HANDLER",
    "Glm53Handler",
    "ensure_glm53_bridge_registered",
]
