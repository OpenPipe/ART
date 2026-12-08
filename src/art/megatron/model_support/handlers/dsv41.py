"""Model-support handler for DeepSeek-V4.1-Flash (`deepseek_v41`)."""

from __future__ import annotations

from typing import Any, Literal, Mapping, Sequence

import torch

from art.megatron.dsv41.attention import build_dsv41_prefix_tree_state
from art.megatron.dsv41.bridge import ensure_dsv41_bridge_registered as _ensure_bridge
from art.megatron.dsv41.lora import (
    apply_dsv41_megatron_lora,
    dsv41_from_vllm_lora_tensors,
    dsv41_to_vllm_lora_tensors,
)
from art.megatron.dsv41.spec import (
    ensure_dsv41_hf_config_registered,
    get_dsv41_decoder_block_spec,
)
from art.megatron.model_support.handlers.default_dense import DefaultMoeHandler
from art.megatron.model_support.spec import PrefixTreeModelStateContext


class Dsv41Handler(DefaultMoeHandler):
    """Handler for `deepseek-ai/DeepSeek-V4.1-Flash-1017` and `deepseek-ai/DeepSeek-V4.1-Flash`."""

    key = "dsv41"
    is_moe = True
    cp_supported = True
    native_vllm_lora_status = "validated"

    def ensure_hf_reference_registered(self) -> None:
        ensure_dsv41_hf_config_registered()

    def patch_provider(self, provider: Any, bridge: Any) -> None:
        del bridge
        provider.transformer_layer_spec = get_dsv41_decoder_block_spec

    def configure_provider_for_runtime(self, provider: Any) -> None:
        provider.mtp_num_layers = None
        provider.moe_shared_expert_overlap = False
        hc_mult = int(getattr(provider, "dsv41_hc_mult", 4))
        provider.art_pipeline_activation_multiplier = hc_mult
        provider.moe_router_enable_expert_bias = True
        provider.moe_grouped_gemm = True

    def build_prefix_tree_model_state(
        self,
        context: PrefixTreeModelStateContext,
    ) -> dict[str, Any]:
        if context.input_pos is None:
            raise RuntimeError(
                "DSV4.1 prefix-tree compression layouts require input_pos."
            )
        state = build_dsv41_prefix_tree_state(
            position_ids=context.input_pos,
            group_ids=context.group_ids,
            parent_ids=context.parent_ids,
            sliding_window=128,
            ratios=(1, 2),
            device=context.device,
        )
        return {"dsv41": state}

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
