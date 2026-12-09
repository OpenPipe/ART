"""Megatron-Core model, TileLang QSA kernels, PLE, HC-4, bridge, and LoRA for Qwen4-35B-A3B (`qwen4_moe`)."""

from art.megatron.qwen4.bridge import (
    ArtQwen4MoeTextOnlyBridge,
    ensure_qwen4_bridge_registered,
)
from art.megatron.qwen4.gdn import Qwen4GatedDeltaNet
from art.megatron.qwen4.hc import (
    Qwen4FinalMixer,
    Qwen4GatedResidual,
    Qwen4RMSNorm,
    Qwen4RMSNormGatedWeight,
)
from art.megatron.qwen4.layer import Qwen4TransformerLayer
from art.megatron.qwen4.lora import apply_qwen4_lora_adapters
from art.megatron.qwen4.ple import Qwen4PLELayer
from art.megatron.qwen4.qsa_attention import (
    Qwen4QSAAttention,
    Qwen4QSAAttentionSubmodules,
)
from art.megatron.qwen4.qsa_indexer import (
    Qwen4PrefixTreeState,
    Qwen4QSAIndexer,
    build_qwen4_context_parallel_state,
    build_qwen4_prefix_tree_state,
)
from art.megatron.qwen4.spec import (
    build_qwen4_context_parallel_profile,
    get_qwen4_decoder_block_spec,
)
from art.megatron.qwen4.tilelang_qsa import qsa_sparse_gqa

__all__ = [
    "ArtQwen4MoeTextOnlyBridge",
    "Qwen4FinalMixer",
    "Qwen4GatedDeltaNet",
    "Qwen4GatedResidual",
    "Qwen4PLELayer",
    "Qwen4PrefixTreeState",
    "Qwen4QSAAttention",
    "Qwen4QSAAttentionSubmodules",
    "Qwen4QSAIndexer",
    "Qwen4RMSNorm",
    "Qwen4RMSNormGatedWeight",
    "Qwen4TransformerLayer",
    "apply_qwen4_lora_adapters",
    "build_qwen4_context_parallel_profile",
    "build_qwen4_context_parallel_state",
    "build_qwen4_prefix_tree_state",
    "ensure_qwen4_bridge_registered",
    "get_qwen4_decoder_block_spec",
    "qsa_sparse_gqa",
]
