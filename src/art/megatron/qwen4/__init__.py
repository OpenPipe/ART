"""Qwen4-35B-A3B (`qwen4_moe`) Megatron training kernels and building blocks."""

from art.megatron.qwen4.hc import (
    Qwen4FinalMixer,
    Qwen4GatedResidual,
    Qwen4RMSNorm,
    Qwen4RMSNormGatedWeight,
    apply_hc_inject,
    expand_hc_streams,
)
from art.megatron.qwen4.ple import (
    HostPleTable,
    Qwen4PLELayer,
    load_qwen4_ple_tables_from_hf,
)
from art.megatron.qwen4.qsa_indexer import (
    Qwen4PrefixTreeState,
    Qwen4QSAIndexer,
    build_qwen4_context_parallel_state,
    build_qwen4_prefix_tree_state,
)

__all__ = [
    "HostPleTable",
    "Qwen4FinalMixer",
    "Qwen4GatedResidual",
    "Qwen4PLELayer",
    "Qwen4PrefixTreeState",
    "Qwen4QSAIndexer",
    "Qwen4RMSNorm",
    "Qwen4RMSNormGatedWeight",
    "apply_hc_inject",
    "build_qwen4_context_parallel_state",
    "build_qwen4_prefix_tree_state",
    "expand_hc_streams",
    "load_qwen4_ple_tables_from_hf",
]
