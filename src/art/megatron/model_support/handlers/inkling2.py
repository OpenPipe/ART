"""Model-support handler for Thinking Machines Lab's Inkling 2 (`inkling2` & `inkling2_loop`)."""

from __future__ import annotations

import re
from typing import Any, Literal, Sequence, cast

import torch
import torch.nn.functional as F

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

_ART_MOE_EXPERT_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.mlp\.experts)\.(?P<expert>\d+)\."
    r"(?P<module>gate_proj|up_proj|down_proj)\.(?P<lora>lora_[AB])\.weight$"
)
_PEFT_3D_MOE_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.mlp\.experts)\.(?P<proj>w1|w2|w3)\.(?P<lora>lora_[AB])\.weight$"
)
_COMPACT_INTERNAL_MOE_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.mlp\.experts)\.(?P<kind>shared|stacked)\."
    r"(?P<module>gate_proj|up_proj|down_proj)\.(?P<lora>lora_[AB])\.weight$"
)
_UNEMBED_KEY_RE = re.compile(
    r"^base_model\.model\.model\.llm\.unembed\.(?P<lora>lora_[AB])\.weight$"
)


def _unpack_rank_major_expert_cols(
    tensor: torch.Tensor, *, num_experts: int, rank: int
) -> torch.Tensor:
    return (
        tensor.reshape(int(tensor.shape[0]), rank, num_experts)
        .permute(2, 0, 1)
        .contiguous()
    )


def _inkling2_is_shared_outer(adapter_config: dict[str, Any]) -> bool:
    layout = adapter_config.get("art_lora_layout")
    if isinstance(layout, dict):
        return str(layout.get("expert", "shared_outer")) == "shared_outer"
    return True


def _inkling2_to_vllm_lora_tensors(
    tensors: dict[str, torch.Tensor],
    *,
    adapter_config: dict[str, Any],
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Convert Inkling 2 ART internal LoRA tensors to `shared_outer_v1` 3D PEFT format."""
    shared_outer = _inkling2_is_shared_outer(adapter_config)
    packed_groups: dict[str, dict[tuple[str, str], torch.Tensor]] = {}
    per_expert_groups: dict[str, dict[int, dict[str, dict[str, torch.Tensor]]]] = {}
    used_keys: set[str] = set()

    for key, tensor in tensors.items():
        m_packed = _PEFT_3D_MOE_KEY_RE.match(key)
        if m_packed is not None:
            packed_groups.setdefault(m_packed.group("prefix"), {})[
                (m_packed.group("proj"), m_packed.group("lora"))
            ] = tensor
            used_keys.add(key)
            continue
        m_expert = _ART_MOE_EXPERT_KEY_RE.match(key)
        if m_expert is not None:
            per_expert_groups.setdefault(m_expert.group("prefix"), {}).setdefault(
                int(m_expert.group("expert")), {}
            ).setdefault(m_expert.group("module"), {})[m_expert.group("lora")] = tensor
            used_keys.add(key)

    transformed: dict[str, torch.Tensor] = {}

    if packed_groups:
        rank = int(adapter_config["r"])
        if rank <= 0:
            raise RuntimeError(f"Inkling 2 LoRA rank must be positive, got {rank}.")
        for prefix, slots in packed_groups.items():
            required = (
                ("w1", "lora_A"),
                ("w1", "lora_B"),
                ("w3", "lora_A"),
                ("w3", "lora_B"),
                ("w2", "lora_A"),
                ("w2", "lora_B"),
            )
            missing = [s for s in required if s not in slots]
            if missing:
                raise RuntimeError(
                    f"Incomplete Inkling 2 packed MoE LoRA block for {prefix}: missing {missing}"
                )
            w1_a = slots[("w1", "lora_A")]
            w1_b = slots[("w1", "lora_B")]
            w3_a = slots[("w3", "lora_A")]
            w3_b = slots[("w3", "lora_B")]
            w2_a = slots[("w2", "lora_A")]
            w2_b = slots[("w2", "lora_B")]

            if w1_a.ndim == 2:
                if int(w1_a.shape[0]) % rank != 0:
                    raise RuntimeError(
                        f"{prefix}: w1.lora_A rows {int(w1_a.shape[0])} not divisible by rank {rank}"
                    )
                num_experts = int(w1_a.shape[0]) // rank
                w1_a_3d = w1_a.reshape(num_experts, rank, int(w1_a.shape[1]))
                w3_a_3d = w3_a.reshape(num_experts, rank, int(w3_a.shape[1]))
                w2_a_3d = w2_a.reshape(num_experts, rank, int(w2_a.shape[1]))
                w1_b_3d = _unpack_rank_major_expert_cols(
                    w1_b, num_experts=num_experts, rank=rank
                )
                w3_b_3d = _unpack_rank_major_expert_cols(
                    w3_b, num_experts=num_experts, rank=rank
                )
                w2_b_3d = _unpack_rank_major_expert_cols(
                    w2_b, num_experts=num_experts, rank=rank
                )
            else:
                w1_a_3d = w1_a
                w1_b_3d = w1_b
                w3_a_3d = w3_a
                w3_b_3d = w3_b
                w2_a_3d = w2_a
                w2_b_3d = w2_b

            transformed[f"{prefix}.w1.lora_A.weight"] = (
                w1_a_3d[:1] if shared_outer else w1_a_3d
            ).contiguous()
            transformed[f"{prefix}.w1.lora_B.weight"] = w1_b_3d.contiguous()
            transformed[f"{prefix}.w3.lora_A.weight"] = (
                w3_a_3d[:1] if shared_outer else w3_a_3d
            ).contiguous()
            transformed[f"{prefix}.w3.lora_B.weight"] = w3_b_3d.contiguous()
            transformed[f"{prefix}.w2.lora_A.weight"] = w2_a_3d.contiguous()
            transformed[f"{prefix}.w2.lora_B.weight"] = (
                w2_b_3d[:1] if shared_outer else w2_b_3d
            ).contiguous()

    for prefix, experts in per_expert_groups.items():
        if prefix in packed_groups:
            raise RuntimeError(
                f"Conflicting packed and per-expert MoE LoRA tensors for {prefix}"
            )
        w1_a_list: list[torch.Tensor] = []
        w1_b_list: list[torch.Tensor] = []
        w3_a_list: list[torch.Tensor] = []
        w3_b_list: list[torch.Tensor] = []
        w2_a_list: list[torch.Tensor] = []
        w2_b_list: list[torch.Tensor] = []
        for expert in sorted(experts):
            mods = experts[expert]
            try:
                w1_a_list.append(mods["gate_proj"]["lora_A"].contiguous())
                w1_b_list.append(mods["gate_proj"]["lora_B"].contiguous())
                w3_a_list.append(mods["up_proj"]["lora_A"].contiguous())
                w3_b_list.append(mods["up_proj"]["lora_B"].contiguous())
                w2_a_list.append(mods["down_proj"]["lora_A"].contiguous())
                w2_b_list.append(mods["down_proj"]["lora_B"].contiguous())
            except KeyError as exc:
                raise RuntimeError(
                    f"Incomplete Inkling 2 MoE LoRA block for {prefix}.{expert}"
                ) from exc
        transformed[f"{prefix}.w1.lora_A.weight"] = (
            w1_a_list[0].unsqueeze(0) if shared_outer else torch.stack(w1_a_list, dim=0)
        ).contiguous()
        transformed[f"{prefix}.w1.lora_B.weight"] = torch.stack(
            w1_b_list, dim=0
        ).contiguous()
        transformed[f"{prefix}.w3.lora_A.weight"] = (
            w3_a_list[0].unsqueeze(0) if shared_outer else torch.stack(w3_a_list, dim=0)
        ).contiguous()
        transformed[f"{prefix}.w3.lora_B.weight"] = torch.stack(
            w3_b_list, dim=0
        ).contiguous()
        transformed[f"{prefix}.w2.lora_A.weight"] = torch.stack(
            w2_a_list, dim=0
        ).contiguous()
        transformed[f"{prefix}.w2.lora_B.weight"] = (
            w2_b_list[0].unsqueeze(0) if shared_outer else torch.stack(w2_b_list, dim=0)
        ).contiguous()

    for key, tensor in tensors.items():
        if key in used_keys:
            continue
        m_unembed = _UNEMBED_KEY_RE.match(key)
        out_key = (
            f"base_model.model.lm_head.{m_unembed.group('lora')}.weight"
            if m_unembed is not None
            else key
        )
        if out_key in transformed:
            raise RuntimeError(
                f"Duplicate Inkling 2 LoRA tensor after vLLM export: {out_key}"
            )
        transformed[out_key] = tensor

    return transformed, dict(adapter_config)


def _inkling2_from_vllm_lora_tensors(
    tensors: dict[str, torch.Tensor],
    *,
    adapter_config: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Restore Inkling 2 PEFT / compact / vLLM LoRA tensors to ART per-expert keys."""
    peft_3d_groups: dict[str, dict[tuple[str, str], torch.Tensor]] = {}
    compact_groups: dict[str, dict[tuple[str, str, str], torch.Tensor]] = {}
    used_keys: set[str] = set()

    for key, tensor in tensors.items():
        m_3d = _PEFT_3D_MOE_KEY_RE.match(key)
        if m_3d is not None:
            peft_3d_groups.setdefault(m_3d.group("prefix"), {})[
                (m_3d.group("proj"), m_3d.group("lora"))
            ] = tensor
            used_keys.add(key)
            continue
        m_compact = _COMPACT_INTERNAL_MOE_KEY_RE.match(key)
        if m_compact is not None:
            compact_groups.setdefault(m_compact.group("prefix"), {})[
                (
                    m_compact.group("kind"),
                    m_compact.group("module"),
                    m_compact.group("lora"),
                )
            ] = tensor
            used_keys.add(key)

    transformed: dict[str, torch.Tensor] = {}

    for prefix, slots in peft_3d_groups.items():
        required = (
            ("w1", "lora_A"),
            ("w1", "lora_B"),
            ("w3", "lora_A"),
            ("w3", "lora_B"),
            ("w2", "lora_A"),
            ("w2", "lora_B"),
        )
        missing = [s for s in required if s not in slots]
        if missing:
            raise RuntimeError(
                f"Incomplete Inkling 2 3D PEFT MoE LoRA block for {prefix}: missing {missing}"
            )
        w1_a = slots[("w1", "lora_A")]
        w1_b = slots[("w1", "lora_B")]
        w3_a = slots[("w3", "lora_A")]
        w3_b = slots[("w3", "lora_B")]
        w2_a = slots[("w2", "lora_A")]
        w2_b = slots[("w2", "lora_B")]

        if w1_a.ndim == 2:
            rank = int(adapter_config["r"])
            num_experts = int(w2_a.shape[0]) // rank
            w1_a = w1_a.reshape(num_experts, rank, int(w1_a.shape[1]))
            w3_a = w3_a.reshape(num_experts, rank, int(w3_a.shape[1]))
            w2_a = w2_a.reshape(num_experts, rank, int(w2_a.shape[1]))
            w1_b = _unpack_rank_major_expert_cols(
                w1_b, num_experts=num_experts, rank=rank
            )
            w3_b = _unpack_rank_major_expert_cols(
                w3_b, num_experts=num_experts, rank=rank
            )
            w2_b = _unpack_rank_major_expert_cols(
                w2_b, num_experts=num_experts, rank=rank
            )
        else:
            num_experts = max(
                int(w1_a.shape[0]),
                int(w1_b.shape[0]),
                int(w3_a.shape[0]),
                int(w3_b.shape[0]),
                int(w2_a.shape[0]),
                int(w2_b.shape[0]),
            )

        for expert in range(num_experts):
            a1 = w1_a[0 if int(w1_a.shape[0]) == 1 else expert]
            a3 = w3_a[0 if int(w3_a.shape[0]) == 1 else expert]
            b2 = w2_b[0 if int(w2_b.shape[0]) == 1 else expert]
            transformed[f"{prefix}.{expert}.gate_proj.lora_A.weight"] = a1.contiguous()
            transformed[f"{prefix}.{expert}.gate_proj.lora_B.weight"] = w1_b[
                expert
            ].contiguous()
            transformed[f"{prefix}.{expert}.up_proj.lora_A.weight"] = a3.contiguous()
            transformed[f"{prefix}.{expert}.up_proj.lora_B.weight"] = w3_b[
                expert
            ].contiguous()
            transformed[f"{prefix}.{expert}.down_proj.lora_A.weight"] = w2_a[
                expert
            ].contiguous()
            transformed[f"{prefix}.{expert}.down_proj.lora_B.weight"] = b2.contiguous()

    for prefix, slots in compact_groups.items():
        if prefix in peft_3d_groups:
            raise RuntimeError(
                f"Conflicting 3D PEFT and compact internal MoE LoRA tensors for {prefix}"
            )
        try:
            a1 = slots[("shared", "gate_proj", "lora_A")]
            b1 = slots[("stacked", "gate_proj", "lora_B")]
            a3 = slots[("shared", "up_proj", "lora_A")]
            b3 = slots[("stacked", "up_proj", "lora_B")]
            a2 = slots[("stacked", "down_proj", "lora_A")]
            b2 = slots[("shared", "down_proj", "lora_B")]
        except KeyError as exc:
            raise RuntimeError(
                f"Incomplete Inkling 2 compact MoE LoRA block for {prefix}"
            ) from exc
        num_experts = int(b1.shape[0])
        a1_2d = a1.squeeze(0).contiguous() if a1.ndim == 3 else a1.contiguous()
        a3_2d = a3.squeeze(0).contiguous() if a3.ndim == 3 else a3.contiguous()
        b2_2d = b2.squeeze(0).contiguous() if b2.ndim == 3 else b2.contiguous()
        for expert in range(num_experts):
            transformed[f"{prefix}.{expert}.gate_proj.lora_A.weight"] = a1_2d
            transformed[f"{prefix}.{expert}.gate_proj.lora_B.weight"] = b1[
                expert
            ].contiguous()
            transformed[f"{prefix}.{expert}.up_proj.lora_A.weight"] = a3_2d
            transformed[f"{prefix}.{expert}.up_proj.lora_B.weight"] = b3[
                expert
            ].contiguous()
            transformed[f"{prefix}.{expert}.down_proj.lora_A.weight"] = a2[
                expert
            ].contiguous()
            transformed[f"{prefix}.{expert}.down_proj.lora_B.weight"] = b2_2d

    for key, tensor in tensors.items():
        if key in used_keys:
            continue
        m_unembed = _UNEMBED_KEY_RE.match(key)
        art_key = (
            f"base_model.model.lm_head.{m_unembed.group('lora')}.weight"
            if m_unembed is not None
            else key
        )
        if art_key in transformed:
            raise RuntimeError(
                f"Duplicate Inkling 2 LoRA tensor after vLLM import: {art_key}"
            )
        transformed[art_key] = tensor

    return transformed


class Inkling2Handler(DefaultMoeHandler):
    """ART Megatron model-support handler for Inkling 2 (`inkling2` & `inkling2_loop`)."""

    key = "inkling2"
    is_moe = True
    cp_supported = True
    native_vllm_lora_status = "validated"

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
        provider.mtp_num_layers = None
        provider.mtp_loss_scaling_factor = None
        provider.moe_router_score_function = "sigmoid"
        provider.moe_router_pre_softmax = False
        provider.moe_router_dtype = "fp32"
        provider.moe_router_bias_update_rate = 0.0
        provider.moe_router_load_balancing_type = "none"
        provider.moe_aux_loss_coeff = 0.0
        provider.moe_shared_expert_overlap = False
        provider.bias_activation_fusion = False
        provider.bias_dropout_fusion = False
        provider.attention_softmax_in_fp32 = True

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
                if isinstance(module, TopKRouter) and module.enable_expert_bias:
                    expert_bias = module._buffers.get("expert_bias")
                    if (
                        isinstance(expert_bias, torch.Tensor)
                        and expert_bias.dtype == torch.float32
                    ):
                        module._keep_fp32_buffers = ("expert_bias",)
                fp32_names: list[str] = []
                for attr in (
                    "attn_res_query",
                    "mlp_res_query",
                    "output_res_query",
                    "message_input_query",
                ):
                    param = module._parameters.get(attr)
                    if isinstance(param, torch.Tensor) and param.dtype == torch.float32:
                        mark_keep_in_fp32(param)
                        fp32_names.append(attr)
                if fp32_names:
                    existing = set(getattr(module, "_keep_fp32_parameters", ()))
                    module._keep_fp32_parameters = tuple(
                        sorted(existing.union(fp32_names))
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
                if isinstance(module, Inkling2TransformerLayer):
                    for attr in ("attn_res_query", "mlp_res_query"):
                        param = getattr(module, attr, None)
                        if param is not None and param.dtype != torch.float32:
                            raise RuntimeError(
                                f"Inkling 2 AttnRes parameter {attr} must stay FP32, got {param.dtype}."
                            )
                elif isinstance(module, Inkling2FinalNorm):
                    if module.output_res_query.dtype != torch.float32:
                        raise RuntimeError(
                            f"Inkling 2 output_res_query must stay FP32, got {module.output_res_query.dtype}."
                        )
                elif isinstance(module, TopKRouter) and module.enable_expert_bias:
                    expert_bias = module._buffers.get("expert_bias")
                    if (
                        isinstance(expert_bias, torch.Tensor)
                        and expert_bias.dtype != torch.float32
                    ):
                        raise RuntimeError(
                            f"Inkling 2 router expert_bias must stay FP32, got {expert_bias.dtype}."
                        )
                elif isinstance(module, FrozenQuantGroupedLinear):
                    if module.quant_format == "nvfp4":
                        if module._weight_q.dtype != torch.uint8:
                            raise RuntimeError(
                                f"Inkling 2 NVFP4 weight lost uint8 dtype: {module._weight_q.dtype}"
                            )
                        if (
                            module._scale is not None
                            and module._scale.dtype != torch.float8_e4m3fn
                        ):
                            raise RuntimeError(
                                f"Inkling 2 NVFP4 scale lost float8_e4m3fn dtype: {module._scale.dtype}"
                            )
                        if (
                            module._amax is not None
                            and module._amax.dtype != torch.float32
                        ):
                            raise RuntimeError(
                                f"Inkling 2 NVFP4 amax lost float32 dtype: {module._amax.dtype}"
                            )
                    elif module.quant_format == "mxfp8":
                        if module._weight_q.dtype != torch.float8_e4m3fn:
                            raise RuntimeError(
                                f"Inkling 2 MXFP8 weight lost float8_e4m3fn dtype: {module._weight_q.dtype}"
                            )
                        if (
                            module._scale is not None
                            and module._scale.dtype != torch.uint8
                        ):
                            raise RuntimeError(
                                f"Inkling 2 MXFP8 scale lost uint8 dtype: {module._scale.dtype}"
                            )
                msg_q = getattr(module, "message_input_query", None)
                if isinstance(msg_q, torch.Tensor) and msg_q.dtype != torch.float32:
                    raise RuntimeError(
                        f"Inkling 2 message_input_query must stay FP32, got {msg_q.dtype}."
                    )

    def install_preprocess_patch(self, model_chunks: Sequence[Any]) -> None:
        from megatron.core.models.gpt.gpt_model import GPTModel

        for chunk in model_chunks:
            module = chunk
            while hasattr(module, "module"):
                module = module.module
            gpt = module if isinstance(module, GPTModel) else module.language_model
            preprocess = gpt._preprocess

            def preprocess_hook(*args: Any, _preprocess=preprocess, **kwargs: Any):
                output = list(_preprocess(*args, **kwargs))
                decoder_input = cast(torch.Tensor | None, output[0])
                if (
                    decoder_input is not None
                    and decoder_input.is_leaf
                    and not decoder_input.requires_grad
                ):
                    decoder_input.requires_grad_(True)
                return tuple(output)

            gpt._preprocess = preprocess_hook

    def build_prefix_tree_model_state(
        self, context: PrefixTreeModelStateContext
    ) -> dict[str, Any]:
        from art.megatron.inkling2.attention import (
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
        num_layers = int(getattr(provider, "num_layers", 24) or 24)
        local_layers = set(getattr(provider, "inkling2_local_layers", ()))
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
        attn_targets = targets & {
            "wq_du",
            "wr_du",
            "gate_attn",
            "wk_dv",
            "wv_dv",
            "wo_ud",
        }
        suffixes = tuple(f".{target}.weight" for target in attn_targets)
        matched: list[str] = []
        for name, _ in model.named_parameters():
            if suffixes and name.endswith(suffixes):
                matched.append(name)
            elif "experts" in targets and ".experts." in name:
                matched.append(name)
            elif "lm_head" in targets and name.endswith("output_layer.weight"):
                matched.append(name)
        return matched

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
        from art.megatron.lora import (
            LoRA,
            LoraLayout,
            _is_language_transformer_layer_name,
        )

        targets = set(target_modules)
        resolved_layout = lora_layout or LoraLayout(expert="shared_outer")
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
            add_inkling2_lm_head_adapter_weights,
        )
        from art.megatron.weights.adapter_export import (
            add_grouped_moe_adapter_weights,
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
        add_inkling2_lm_head_adapter_weights(result, model_chunks=model_chunks)
        return result

    def expert_packed_lora_groups(self) -> tuple[ExpertPackedLoraGroup, ...]:
        return (
            ExpertPackedLoraGroup(
                art_group_suffix=".mlp.experts",
                slots=(
                    ExpertPackedLoraSlot(
                        source_projection="gate_proj",
                        source_lora="lora_A",
                        output_suffix="w1.lora_A.weight",
                        pack_layout="expert_rows",
                    ),
                    ExpertPackedLoraSlot(
                        source_projection="gate_proj",
                        source_lora="lora_B",
                        output_suffix="w1.lora_B.weight",
                        pack_layout="rank_major_expert_cols",
                    ),
                    ExpertPackedLoraSlot(
                        source_projection="up_proj",
                        source_lora="lora_A",
                        output_suffix="w3.lora_A.weight",
                        pack_layout="expert_rows",
                    ),
                    ExpertPackedLoraSlot(
                        source_projection="up_proj",
                        source_lora="lora_B",
                        output_suffix="w3.lora_B.weight",
                        pack_layout="rank_major_expert_cols",
                    ),
                    ExpertPackedLoraSlot(
                        source_projection="down_proj",
                        source_lora="lora_A",
                        output_suffix="w2.lora_A.weight",
                        pack_layout="expert_rows",
                    ),
                    ExpertPackedLoraSlot(
                        source_projection="down_proj",
                        source_lora="lora_B",
                        output_suffix="w2.lora_B.weight",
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
        return _inkling2_to_vllm_lora_tensors(tensors, adapter_config=adapter_config)

    def from_vllm_lora_tensors(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        adapter_config: dict[str, Any],
    ) -> dict[str, torch.Tensor]:
        return _inkling2_from_vllm_lora_tensors(tensors, adapter_config=adapter_config)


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
