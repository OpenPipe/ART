"""Model-support handler for DeepSeek-V4.1-Flash (`deepseek_v41`)."""

from __future__ import annotations

from typing import Any, Literal, Mapping, Sequence

import torch

from art.megatron.dsv41.attention import (
    build_dsv41_cp_info_from_layout_index,
    build_dsv41_prefix_tree_state,
)
from art.megatron.dsv41.bridge import ensure_dsv41_bridge_registered as _ensure_bridge
from art.megatron.dsv41.layer import Dsv41HyperConnection
from art.megatron.dsv41.lora import (
    add_dsv41_adapter_weights_by_base,
    apply_dsv41_megatron_lora,
    dsv41_from_vllm_lora_tensors,
    dsv41_to_vllm_lora_tensors,
)
from art.megatron.dsv41.megatron_integration import install_dsv41_decoder_runtime
from art.megatron.dsv41.mxfp4_experts import FrozenMxfp4GroupedLinear
from art.megatron.dsv41.spec import (
    build_dsv41_megatron_context_parallel_profile,
    ensure_dsv41_hf_config_registered,
    get_dsv41_decoder_block_spec,
)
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


class Dsv41Handler(DefaultMoeHandler):
    """Handler for `deepseek-ai/DeepSeek-V4.1-Flash-1017` and `deepseek-ai/DeepSeek-V4.1-Flash`."""

    key = "dsv41"
    is_moe = True
    cp_supported = True
    native_vllm_lora_status = "validated"
    supports_lora_layout = True

    def ensure_hf_reference_registered(self) -> None:
        ensure_dsv41_hf_config_registered()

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
        provider.transformer_layer_spec = get_dsv41_decoder_block_spec
        provider.mtp_num_layers = None
        provider.mtp_loss_scaling_factor = None
        provider.moe_router_bias_update_rate = 0.0
        provider.moe_aux_loss_coeff = 0.0
        provider.moe_router_fusion = False
        provider.moe_shared_expert_overlap = False
        provider.bias_activation_fusion = False
        provider.attention_softmax_in_fp32 = True
        swiglu_limit = float(getattr(provider, "dsv41_swiglu_limit", 10.0))
        if swiglu_limit > 0:
            provider.activation_func_clamp_value = swiglu_limit
        hc_mult = int(getattr(provider, "dsv41_hc_mult", 4))
        provider.art_pipeline_activation_multiplier = hc_mult

    def configure_provider_for_runtime(self, provider: Any) -> None:
        provider.mtp_num_layers = None
        provider.mtp_loss_scaling_factor = None
        provider.moe_shared_expert_overlap = False
        provider.moe_router_fusion = False
        provider.bias_activation_fusion = False
        hc_mult = int(getattr(provider, "dsv41_hc_mult", 4))
        provider.art_pipeline_activation_multiplier = hc_mult
        provider.moe_router_enable_expert_bias = True
        provider.moe_grouped_gemm = True

    def context_parallel_workload_profile(self, provider: Any) -> Any:
        profile = getattr(provider, "_art_context_parallel_workload_profile", None)
        if profile is None:
            profile = build_dsv41_megatron_context_parallel_profile(provider)
            provider._art_context_parallel_workload_profile = profile
        return profile

    def prepare_model_for_mixed_precision(self, model_chunks: Sequence[Any]) -> None:
        """Protect FP32 mHC, attention sinks, router biases, and ratio>1 compressor weights."""
        for chunk in model_chunks:
            for module in chunk.modules():
                if isinstance(module, Dsv41HyperConnection):
                    module._keep_fp32_parameters = ("fn", "base", "scale")
                    for attr in ("fn", "base", "scale"):
                        setattr(getattr(module, attr), "_keep_fp32", True)
                elif "attn_sink" in getattr(module, "_parameters", {}):
                    sink = module._parameters["attn_sink"]
                    if isinstance(sink, torch.Tensor):
                        setattr(sink, "_keep_fp32", True)
                        module._keep_fp32_parameters = ("attn_sink",)
                elif hasattr(module, "wgate") and getattr(module, "wgate") is not None:
                    # Ratio > 1 compressor weights stay FP32 matching dsv41_ref.
                    wkv = getattr(module, "wkv", None)
                    wgate = getattr(module, "wgate", None)
                    if wkv is not None and hasattr(wkv, "weight"):
                        setattr(wkv.weight, "_keep_fp32", True)
                        wkv._keep_fp32_parameters = ("weight",)
                    if wgate is not None and hasattr(wgate, "weight"):
                        setattr(wgate.weight, "_keep_fp32", True)
                        wgate._keep_fp32_parameters = ("weight",)
                elif "e_score_correction_bias" in getattr(
                    module, "_buffers", {}
                ) or "expert_bias" in getattr(module, "_buffers", {}):
                    keep: list[str] = []
                    for buf_name in ("e_score_correction_bias", "expert_bias"):
                        buf = module._buffers.get(buf_name)
                        if isinstance(buf, torch.Tensor) and buf.dtype == torch.float32:
                            keep.append(buf_name)
                    if keep:
                        module._keep_fp32_buffers = tuple(keep)

    def validate_model_mixed_precision(self, model_chunks: Sequence[Any]) -> None:
        """Fail fast if FP32 mHC/sinks/biases or frozen MXFP4 buffers lost their dtypes."""
        expected_scale_dtype = (
            torch.float8_e8m0fnu if hasattr(torch, "float8_e8m0fnu") else torch.uint8
        )
        for chunk in model_chunks:
            for module in chunk.modules():
                if isinstance(module, Dsv41HyperConnection):
                    for attr in ("fn", "base", "scale"):
                        param = getattr(module, attr)
                        if param.dtype != torch.float32:
                            raise RuntimeError(
                                f"DSV4.1 mHC parameter {attr} must stay FP32, got {param.dtype}."
                            )
                elif hasattr(module, "attn_sink") and isinstance(
                    getattr(module, "attn_sink"), torch.Tensor
                ):
                    sink = getattr(module, "attn_sink")
                    if sink.dtype != torch.float32:
                        raise RuntimeError(
                            f"DSV4.1 attn_sink must stay FP32, got {sink.dtype}."
                        )
                elif isinstance(module, FrozenMxfp4GroupedLinear):
                    if module._weight_mxfp4.dtype != torch.uint8:
                        raise RuntimeError(
                            "DSV4.1 frozen MXFP4 expert weights lost uint8 dtype: "
                            f"got {module._weight_mxfp4.dtype}."
                        )
                    if module._scale_e8m0.dtype != expected_scale_dtype:
                        raise RuntimeError(
                            "DSV4.1 frozen MXFP4 scale lost E8M0 dtype: "
                            f"got {module._scale_e8m0.dtype}."
                        )

    def install_preprocess_patch(self, model_chunks: Sequence[Any]) -> None:
        install_dsv41_decoder_runtime(model_chunks)

    def build_prefix_tree_model_state(
        self,
        context: PrefixTreeModelStateContext,
    ) -> dict[str, Any]:
        cp_state = context.context_parallel_state
        cp_info = None
        if cp_state is not None:
            rank_plan = cp_state.rank_plan
            cp_group = cp_state.cp_group
            cp_size = int(cp_group.size()) if cp_group is not None else 1
            cp_rank = int(rank_plan.rank)
            global_seq_len = int(rank_plan.original_seq_len)
            local_seq_len = (
                int(context.input_pos.shape[-1])
                if context.input_pos is not None
                else global_seq_len
            )
            if cp_size > 1 and rank_plan.token_layout_index is not None:
                cp_info = build_dsv41_cp_info_from_layout_index(
                    token_layout_index=rank_plan.token_layout_index,
                    cp_rank=cp_rank,
                    cp_size=cp_size,
                    cp_group=cp_group,
                    global_seq_len=global_seq_len,
                    local_seq_len=local_seq_len,
                    device=context.device,
                )
            global_pos = cp_state.input_pos
            global_group_ids = cp_state.group_ids
            global_parent_ids = cp_state.parent_ids
        else:
            if context.input_pos is None:
                raise RuntimeError(
                    "DSV4.1 prefix-tree compression layouts require input_pos."
                )
            global_pos = context.input_pos
            global_group_ids = context.group_ids
            global_parent_ids = context.parent_ids

        state = build_dsv41_prefix_tree_state(
            position_ids=global_pos,
            group_ids=global_group_ids,
            parent_ids=global_parent_ids,
            sliding_window=128,
            ratios=(1, 2),
            device=context.device,
            cp_info=cp_info,
        )
        out: dict[str, Any] = {"dsv41": state}
        if cp_info is not None:
            out["dsv41_cp_info"] = cp_info
        return out

    def collect_layer_families(self, provider: Any) -> list[LayerFamilyInstance]:
        del provider
        return [
            LayerFamilyInstance(key="dsv41_swa_attention", layer_index=0),
            LayerFamilyInstance(key="dsv41_csa2_ratio2_attention", layer_index=2),
            LayerFamilyInstance(key="dsv41_csa2_ratio1_attention", layer_index=20),
            LayerFamilyInstance(key="grouped_moe_mlp", layer_index=0),
            LayerFamilyInstance(key="shared_experts_mlp", layer_index=0),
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
        apply_dsv41_megatron_lora(
            model_chunks,
            provider,
            target_modules=set(target_modules),
            rank=rank,
            alpha=alpha,
            lora_layout=lora_layout,
        )

    def build_adapter_weights_by_base(
        self, model_chunks: Sequence[Any]
    ) -> dict[str, list[Any]]:
        return add_dsv41_adapter_weights_by_base(model_chunks)

    def expert_packed_lora_groups(self) -> tuple[ExpertPackedLoraGroup, ...]:
        return (
            ExpertPackedLoraGroup(
                art_group_suffix=".ffn.experts",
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
        return dsv41_to_vllm_lora_tensors(tensors, adapter_config=adapter_config)

    def from_vllm_lora_tensors(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        adapter_config: dict[str, Any],
    ) -> dict[str, torch.Tensor]:
        return dsv41_from_vllm_lora_tensors(tensors, adapter_config=adapter_config)

    def correctness_precision(self) -> Literal["bf16", "fp32"]:
        return "bf16"

    def correctness_use_fp32_lora_reference(self) -> bool:
        return False

    def prepare_hf_reference_config(self, config: Any) -> None:
        if hasattr(config, "quantization_config"):
            delattr(config, "quantization_config")

    def to_vllm_lora_config(self, adapter_config: Mapping[str, Any]) -> dict[str, Any]:
        return dict(adapter_config)


def ensure_dsv41_bridge_registered() -> None:
    _ensure_bridge()


DSV41_HANDLER = Dsv41Handler()

__all__ = [
    "DSV41_HANDLER",
    "Dsv41Handler",
    "ensure_dsv41_bridge_registered",
]
