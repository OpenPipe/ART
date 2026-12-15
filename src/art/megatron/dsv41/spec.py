"""DeepSeek-V4.1-Flash config parser, HF registration, and Megatron decoder block spec.

Parses `config.json` directly with zero external HF modeling-class dependency,
registers lightweight `DeepseekV41Config` / `DeepseekV41ForCausalLM` hooks into
`transformers` so `AutoConfig` and `AutoBridge` resolve natively, and constructs
the Megatron `TransformerBlockSubmodules` spec for the 40-layer CED + CSA2 +
Single-Pass mHC + Engram + MXFP4 MoE backbone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Mapping, cast

DSV41_MODEL_NAMES: tuple[str, ...] = (
    "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "deepseek-ai/DeepSeek-V4.1-Flash",
)

_HF_CONFIG_REGISTERED = False


@dataclass(frozen=True)
class Dsv41Config:
    """Canonical DeepSeek-V4.1-Flash text backbone configuration."""

    vocab_size: int = 129280
    hidden_size: int = 5120
    moe_intermediate_size: int = 2304
    num_hidden_layers: int = 40
    num_attention_heads: int = 64
    num_key_value_heads: int = 1
    head_dim: int = 512
    qk_rope_head_dim: int = 64
    q_lora_rank: int = 1280
    o_lora_rank: int = 1024
    o_groups: int = 8
    rms_norm_eps: float = 1e-20
    swiglu_limit: float = 10.0
    tie_word_embeddings: bool = False
    max_position_embeddings: int = 1048576

    # RoPE / YaRN
    rope_theta: float = 10000.0
    compress_rope_theta: float = 160000.0
    rope_scaling_factor: float = 16.0
    rope_beta_fast: float = 32.0
    rope_beta_slow: float = 1.0
    rope_original_max_position_embeddings: int = 65536

    # MoE
    n_routed_experts: int = 384
    n_shared_experts: int = 1
    num_experts_per_tok: int = 6
    scoring_func: str = "sqrtsoftplus"
    topk_method: str = "noaux_tc"
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 1.5

    # CED + CSA2 + Two-level indexer
    sliding_window: int = 128
    compress_ratios: tuple[int, ...] = field(
        default_factory=lambda: (0, 0) + (2,) * 18 + (1,) * 20
    )
    kv_source_layer_ids: tuple[int, ...] = (2, 8, 14, 20)
    index_source_layer_ids: tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    candidate_source_layer_id: int = 20
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8

    # Single-Pass mHC
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6

    # Frozen CPU-pinned Engram
    engram_layer_ids: tuple[int, ...] = (1, 14)
    engram_num_embeddings: tuple[int, ...] = (384006168, 384016682)
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 16000000
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_pad_token_id: int = 2
    engram_compressed_vocab_size: int = 99092

    # Quantization metadata
    dense_block_size: int = 32
    expert_dtype: str = "fp4"

    # Special token metadata (Stage 2 VL hooks)
    bos_token_id: int = 0
    eos_token_id: int = 1
    pad_token_id: int = 2
    image_token_id: int = 129264

    def __post_init__(self) -> None:
        if len(self.compress_ratios) != self.num_hidden_layers:
            raise ValueError(
                f"compress_ratios length ({len(self.compress_ratios)}) must match "
                f"num_hidden_layers ({self.num_hidden_layers})"
            )
        if self.num_attention_heads % self.o_groups != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible "
                f"by o_groups ({self.o_groups})"
            )
        for layer_id in self.kv_source_layer_ids:
            if not (0 <= layer_id < self.num_hidden_layers):
                raise ValueError(f"kv_source_layer_id {layer_id} out of range")
            if self.compress_ratios[layer_id] <= 0:
                raise ValueError(
                    f"kv_source_layer_id {layer_id} must have compress_ratio > 0"
                )
        for layer_id in self.index_source_layer_ids:
            if not (0 <= layer_id < self.num_hidden_layers):
                raise ValueError(f"index_source_layer_id {layer_id} out of range")
        for layer_id in self.engram_layer_ids:
            if not (0 <= layer_id < self.num_hidden_layers):
                raise ValueError(f"engram_layer_id {layer_id} out of range")

    @property
    def heads_per_o_group(self) -> int:
        return self.num_attention_heads // self.o_groups

    @property
    def wo_b_in_features(self) -> int:
        return self.o_groups * self.o_lora_rank

    @property
    def total_sparse_topk(self) -> int:
        return self.sliding_window + self.index_topk

    def kv_source_for_layer(self, layer_id: int) -> int | None:
        """Return the active KV-source layer id for `layer_id`, or None if ratio==0."""
        if self.compress_ratios[layer_id] <= 0:
            return None
        sources = [lid for lid in self.kv_source_layer_ids if lid <= layer_id]
        return sources[-1] if sources else None

    def index_source_for_layer(self, layer_id: int) -> int | None:
        """Return the active index-source layer id for `layer_id`, or None if ratio==0."""
        if self.compress_ratios[layer_id] <= 0:
            return None
        sources = [lid for lid in self.index_source_layer_ids if lid <= layer_id]
        return sources[-1] if sources else None

    def uses_candidate_blocks(self, layer_id: int) -> bool:
        """Whether `layer_id` filters its indexer scores by candidate blocks."""
        return (
            self.candidate_source_layer_id >= 0
            and layer_id in self.index_source_layer_ids
            and layer_id > self.candidate_source_layer_id
        )

    @classmethod
    def from_config_dict(cls, raw: Mapping[str, Any]) -> Dsv41Config:
        """Parse either a top-level `config.json` dict or a `text_config` dict."""
        text = raw.get("text_config", raw)
        if not isinstance(text, Mapping):
            raise TypeError(f"Expected mapping for text_config, got {type(text)}")
        rope_scaling = text.get("rope_scaling") or {}
        quant_cfg = (
            raw.get("quantization_config") or text.get("quantization_config") or {}
        )
        weight_block = quant_cfg.get("weight_block_size", [32, 32])
        dense_block_size = (
            int(weight_block[0])
            if isinstance(weight_block, (list, tuple)) and weight_block
            else 32
        )
        num_layers = int(text.get("num_hidden_layers", 40))
        raw_ratios = text.get("compress_ratios")
        if raw_ratios is None:
            compress_ratios = ((0, 0) + (2,) * 18 + (1,) * 20)[:num_layers]
        else:
            # config.json includes trailing 0s for MTP layers (40..42); slice to backbone.
            compress_ratios = tuple(int(r) for r in raw_ratios[:num_layers])

        kv_sources = tuple(
            int(i)
            for i in text.get("kv_source_layer_ids", (2, 8, 14, 20))
            if int(i) < num_layers
        )
        index_sources = tuple(
            int(i)
            for i in text.get("index_source_layer_ids", (2, 8, 14, 20, 24, 28, 32, 36))
            if int(i) < num_layers
        )
        engram_layers = tuple(
            int(i) for i in text.get("engram_layer_ids", (1, 14)) if int(i) < num_layers
        )
        raw_engram_counts = tuple(
            int(c) for c in text.get("engram_num_embeddings", (384006168, 384016682))
        )
        engram_counts = raw_engram_counts[: len(engram_layers)]
        cand_src = int(text.get("candidate_source_layer_id", 20))
        if cand_src >= num_layers:
            cand_src = -1

        return cls(
            vocab_size=int(text.get("vocab_size", 129280)),
            hidden_size=int(text.get("hidden_size", 5120)),
            moe_intermediate_size=int(text.get("moe_intermediate_size", 2304)),
            num_hidden_layers=num_layers,
            num_attention_heads=int(text.get("num_attention_heads", 64)),
            num_key_value_heads=int(text.get("num_key_value_heads", 1)),
            head_dim=int(text.get("head_dim", 512)),
            qk_rope_head_dim=int(text.get("qk_rope_head_dim", 64)),
            q_lora_rank=int(text.get("q_lora_rank", 1280)),
            o_lora_rank=int(text.get("o_lora_rank", 1024)),
            o_groups=int(text.get("o_groups", 8)),
            rms_norm_eps=float(text.get("rms_norm_eps", 1e-20)),
            swiglu_limit=float(text.get("swiglu_limit", 10.0)),
            tie_word_embeddings=bool(text.get("tie_word_embeddings", False)),
            max_position_embeddings=int(text.get("max_position_embeddings", 1048576)),
            rope_theta=float(text.get("rope_theta", 10000.0)),
            compress_rope_theta=float(text.get("compress_rope_theta", 160000.0)),
            rope_scaling_factor=float(rope_scaling.get("factor", 16.0)),
            rope_beta_fast=float(rope_scaling.get("beta_fast", 32.0)),
            rope_beta_slow=float(rope_scaling.get("beta_slow", 1.0)),
            rope_original_max_position_embeddings=int(
                rope_scaling.get("original_max_position_embeddings", 65536)
            ),
            n_routed_experts=int(text.get("n_routed_experts", 384)),
            n_shared_experts=int(text.get("n_shared_experts", 1)),
            num_experts_per_tok=int(text.get("num_experts_per_tok", 6)),
            scoring_func=str(text.get("scoring_func", "sqrtsoftplus")),
            topk_method=str(text.get("topk_method", "noaux_tc")),
            norm_topk_prob=bool(text.get("norm_topk_prob", True)),
            routed_scaling_factor=float(text.get("routed_scaling_factor", 1.5)),
            sliding_window=int(text.get("sliding_window", 128)),
            compress_ratios=compress_ratios,
            kv_source_layer_ids=kv_sources,
            index_source_layer_ids=index_sources,
            index_n_heads=int(text.get("index_n_heads", 32)),
            index_head_dim=int(text.get("index_head_dim", 128)),
            index_topk=int(text.get("index_topk", 512)),
            candidate_source_layer_id=cand_src,
            candidate_topk_blocks=int(text.get("candidate_topk_blocks", 2048)),
            candidate_block_size=int(text.get("candidate_block_size", 8)),
            hc_mult=int(text.get("hc_mult", 4)),
            hc_sinkhorn_iters=int(text.get("hc_sinkhorn_iters", 20)),
            hc_eps=float(text.get("hc_eps", 1e-6)),
            engram_layer_ids=engram_layers,
            engram_num_embeddings=engram_counts,
            engram_max_ngram_size=int(text.get("engram_max_ngram_size", 4)),
            engram_vocab_size=int(text.get("engram_vocab_size", 16000000)),
            engram_n_heads=int(text.get("engram_n_heads", 8)),
            engram_head_dim=int(text.get("engram_head_dim", 256)),
            engram_pad_token_id=int(text.get("engram_pad_token_id", 2)),
            engram_compressed_vocab_size=int(
                text.get("engram_compressed_vocab_size", 99092)
            ),
            dense_block_size=dense_block_size,
            expert_dtype=str(quant_cfg.get("expert_dtype", "fp4")),
            bos_token_id=int(raw.get("bos_token_id", 0)),
            eos_token_id=int(raw.get("eos_token_id", 1)),
            pad_token_id=int(raw.get("pad_token_id", 2)),
            image_token_id=int(raw.get("image_token_id", 129264)),
        )

    @classmethod
    def from_pretrained_dir(cls, model_dir: str | Path) -> Dsv41Config:
        config_path = Path(model_dir) / "config.json"
        with config_path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        return cls.from_config_dict(raw)

    def to_provider_attrs(self) -> dict[str, Any]:
        """Return the `dsv41_*` attribute dict attached to Megatron providers/configs."""
        return {
            "dsv41_config": self,
            "dsv41_q_lora_rank": self.q_lora_rank,
            "dsv41_o_lora_rank": self.o_lora_rank,
            "dsv41_o_groups": self.o_groups,
            "dsv41_head_dim": self.head_dim,
            "dsv41_qk_rope_head_dim": self.qk_rope_head_dim,
            "dsv41_sliding_window": self.sliding_window,
            "dsv41_compress_ratios": self.compress_ratios,
            "dsv41_kv_source_layer_ids": self.kv_source_layer_ids,
            "dsv41_index_source_layer_ids": self.index_source_layer_ids,
            "dsv41_index_n_heads": self.index_n_heads,
            "dsv41_index_head_dim": self.index_head_dim,
            "dsv41_index_topk": self.index_topk,
            "dsv41_candidate_source_layer_id": self.candidate_source_layer_id,
            "dsv41_candidate_topk_blocks": self.candidate_topk_blocks,
            "dsv41_candidate_block_size": self.candidate_block_size,
            "dsv41_hc_mult": self.hc_mult,
            "dsv41_hc_sinkhorn_iters": self.hc_sinkhorn_iters,
            "dsv41_hc_eps": self.hc_eps,
            "dsv41_swiglu_limit": self.swiglu_limit,
            "dsv41_engram_layer_ids": self.engram_layer_ids,
            "dsv41_engram_num_embeddings": self.engram_num_embeddings,
            "dsv41_engram_max_ngram_size": self.engram_max_ngram_size,
            "dsv41_engram_vocab_size": self.engram_vocab_size,
            "dsv41_engram_n_heads": self.engram_n_heads,
            "dsv41_engram_head_dim": self.engram_head_dim,
            "dsv41_engram_pad_token_id": self.engram_pad_token_id,
            "dsv41_engram_compressed_vocab_size": self.engram_compressed_vocab_size,
            "dsv41_rope_theta": self.rope_theta,
            "dsv41_compress_rope_theta": self.compress_rope_theta,
            "dsv41_rope_scaling_factor": self.rope_scaling_factor,
            "dsv41_rope_beta_fast": self.rope_beta_fast,
            "dsv41_rope_beta_slow": self.rope_beta_slow,
            "dsv41_rope_original_max_position_embeddings": (
                self.rope_original_max_position_embeddings
            ),
            "dsv41_dense_block_size": self.dense_block_size,
        }


@dataclass(frozen=True)
class Dsv41ContextParallelProfile:
    """Summary of DeepSeek-V4.1-Flash context parallelism communication points."""

    swa_halo_tokens: int
    kv_source_gather_layers: tuple[int, ...]
    engram_comm_layers: tuple[int, ...]
    local_indexer_layers: tuple[int, ...]
    prefix_tree_ratios: tuple[int, ...]


def build_dsv41_context_parallel_profile(
    config: Dsv41Config,
) -> Dsv41ContextParallelProfile:
    ratios = tuple(sorted({r for r in config.compress_ratios if r > 0}))
    return Dsv41ContextParallelProfile(
        swa_halo_tokens=config.sliding_window,
        kv_source_gather_layers=config.kv_source_layer_ids,
        engram_comm_layers=(),
        local_indexer_layers=config.index_source_layer_ids,
        prefix_tree_ratios=ratios,
    )


def ensure_dsv41_hf_config_registered() -> tuple[type[Any], type[Any]]:
    """Register synthetic `DeepseekV41Config` / `DeepseekV41ForCausalLM` with `transformers`.

    Allows `AutoConfig.from_pretrained` and `AutoBridge.from_hf_pretrained` to load
    DeepSeek-V4.1-Flash checkpoints directly from `config.json` without needing an
    upstream HF modeling class.
    """
    global _HF_CONFIG_REGISTERED
    import transformers
    from transformers.configuration_utils import PretrainedConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    if _HF_CONFIG_REGISTERED and hasattr(transformers, "DeepseekV41Config"):
        return (
            cast(type[Any], getattr(transformers, "DeepseekV41Config")),
            cast(type[Any], getattr(transformers, "DeepseekV41ForCausalLM")),
        )

    class DeepseekV41TextConfig(PretrainedConfig):
        model_type = "deepseek_v41_text"

        def __init__(self, **kwargs: Any) -> None:
            dsv41 = Dsv41Config.from_config_dict(kwargs)
            defaults: dict[str, Any] = {
                "vocab_size": dsv41.vocab_size,
                "hidden_size": dsv41.hidden_size,
                "moe_intermediate_size": dsv41.moe_intermediate_size,
                "num_hidden_layers": dsv41.num_hidden_layers,
                "num_attention_heads": dsv41.num_attention_heads,
                "num_key_value_heads": dsv41.num_key_value_heads,
                "head_dim": dsv41.head_dim,
                "qk_rope_head_dim": dsv41.qk_rope_head_dim,
                "q_lora_rank": dsv41.q_lora_rank,
                "o_lora_rank": dsv41.o_lora_rank,
                "o_groups": dsv41.o_groups,
                "rms_norm_eps": dsv41.rms_norm_eps,
                "swiglu_limit": dsv41.swiglu_limit,
                "tie_word_embeddings": dsv41.tie_word_embeddings,
                "max_position_embeddings": dsv41.max_position_embeddings,
                "n_routed_experts": dsv41.n_routed_experts,
                "n_shared_experts": dsv41.n_shared_experts,
                "num_experts_per_tok": dsv41.num_experts_per_tok,
                "scoring_func": dsv41.scoring_func,
                "topk_method": dsv41.topk_method,
                "norm_topk_prob": dsv41.norm_topk_prob,
                "routed_scaling_factor": dsv41.routed_scaling_factor,
                "sliding_window": dsv41.sliding_window,
                "compress_ratios": list(dsv41.compress_ratios),
                "kv_source_layer_ids": list(dsv41.kv_source_layer_ids),
                "index_source_layer_ids": list(dsv41.index_source_layer_ids),
                "index_n_heads": dsv41.index_n_heads,
                "index_head_dim": dsv41.index_head_dim,
                "index_topk": dsv41.index_topk,
                "candidate_source_layer_id": dsv41.candidate_source_layer_id,
                "candidate_topk_blocks": dsv41.candidate_topk_blocks,
                "candidate_block_size": dsv41.candidate_block_size,
                "hc_mult": dsv41.hc_mult,
                "hc_sinkhorn_iters": dsv41.hc_sinkhorn_iters,
                "hc_eps": dsv41.hc_eps,
                "engram_layer_ids": list(dsv41.engram_layer_ids),
                "engram_num_embeddings": list(dsv41.engram_num_embeddings),
                "engram_max_ngram_size": dsv41.engram_max_ngram_size,
                "engram_vocab_size": dsv41.engram_vocab_size,
                "engram_n_heads": dsv41.engram_n_heads,
                "engram_head_dim": dsv41.engram_head_dim,
                "engram_pad_token_id": dsv41.engram_pad_token_id,
                "engram_compressed_vocab_size": dsv41.engram_compressed_vocab_size,
            }
            merged = {**defaults, **kwargs}
            self.max_position_embeddings = dsv41.max_position_embeddings
            # Avoid transformers 5.x rope_scaling deprecation warning by keeping raw fields cleanly.
            rope_scaling = merged.pop("rope_scaling", None)
            super().__init__(**merged)
            if rope_scaling is not None:
                self.rope_scaling = rope_scaling

    class DeepseekV41Config(PretrainedConfig):
        model_type = "deepseek_v41"
        sub_configs = {"text_config": DeepseekV41TextConfig}

        def __init__(
            self,
            text_config: dict[str, Any] | DeepseekV41TextConfig | None = None,
            **kwargs: Any,
        ) -> None:
            if isinstance(text_config, DeepseekV41TextConfig):
                parsed_text = text_config
            elif isinstance(text_config, Mapping):
                parsed_text = DeepseekV41TextConfig(**dict(text_config))
            else:
                parsed_text = DeepseekV41TextConfig(**kwargs)
            self.text_config = parsed_text
            # Mirror core text attributes at top-level for Megatron Bridge helpers.
            dsv41 = Dsv41Config.from_config_dict(
                {"text_config": parsed_text.to_dict(), **kwargs}
            )
            kwargs.setdefault("tie_word_embeddings", dsv41.tie_word_embeddings)
            kwargs.setdefault("bos_token_id", dsv41.bos_token_id)
            kwargs.setdefault("eos_token_id", dsv41.eos_token_id)
            kwargs.setdefault("pad_token_id", dsv41.pad_token_id)
            super().__init__(**kwargs)
            self.vocab_size = dsv41.vocab_size
            self.hidden_size = dsv41.hidden_size
            self.num_hidden_layers = dsv41.num_hidden_layers
            self.num_attention_heads = dsv41.num_attention_heads
            self.max_position_embeddings = dsv41.max_position_embeddings

        @property
        def dsv41_config(self) -> Dsv41Config:
            return Dsv41Config.from_config_dict(
                {"text_config": self.text_config.to_dict(), **self.to_dict()}
            )

        def get_text_config(
            self, decoder: bool | None = None, encoder: bool | None = None
        ) -> DeepseekV41TextConfig:
            del decoder, encoder
            return self.text_config

    class DeepseekV41ForCausalLM:
        """Marker class for `megatron.bridge` architecture resolution."""

        config_class = DeepseekV41Config

    try:
        CONFIG_MAPPING.register("deepseek_v41_text", DeepseekV41TextConfig)
    except ValueError:
        pass
    try:
        CONFIG_MAPPING.register("deepseek_v41", DeepseekV41Config)
    except ValueError:
        pass
    setattr(transformers, "DeepseekV41TextConfig", DeepseekV41TextConfig)
    setattr(transformers, "DeepseekV41Config", DeepseekV41Config)
    setattr(transformers, "DeepseekV41ForCausalLM", DeepseekV41ForCausalLM)
    _HF_CONFIG_REGISTERED = True
    return DeepseekV41Config, DeepseekV41ForCausalLM


def build_dsv41_megatron_context_parallel_profile(config: Any) -> Any:
    """Build ART's `ContextParallelWorkloadProfile` for DeepSeek-V4.1-Flash."""
    from art.megatron.context_parallel.types import (
        ContextParallelStageWorkProfile,
        ContextParallelWorkloadProfile,
    )
    from art.megatron.dsv41.layer import parse_dsv41_mhc_offload_layers

    dsv41 = getattr(config, "dsv41_config", None)
    if not isinstance(dsv41, Dsv41Config):
        dsv41 = Dsv41Config(
            num_hidden_layers=int(getattr(config, "num_layers", 40)),
            hidden_size=int(getattr(config, "hidden_size", 5120)),
        )
    forward_executions = (
        2 if getattr(config, "recompute_granularity", None) == "full" else 1
    )
    num_layers = dsv41.num_hidden_layers
    hidden = dsv41.hidden_size
    heads = dsv41.num_attention_heads
    head_dim = dsv41.head_dim
    q_rank = dsv41.q_lora_rank
    wo_b_in = dsv41.wo_b_in_features
    inter = dsv41.moe_intermediate_size
    experts = dsv41.n_routed_experts
    hc_mult = dsv41.hc_mult
    topk = dsv41.total_sparse_topk
    idx_heads = dsv41.index_n_heads
    idx_dim = dsv41.index_head_dim
    pp_size = int(getattr(config, "pipeline_model_parallel_size", 1) or 1)
    layers_per_stage = max(1, num_layers // pp_size)

    def _flops(in_f: int, out_f: int) -> int:
        return 2 * in_f * out_f * (forward_executions + 1)

    attn_proj = (
        _flops(hidden, q_rank)
        + _flops(q_rank, heads * head_dim)
        + _flops(hidden, head_dim)
        + _flops(heads * head_dim // dsv41.o_groups, wo_b_in)
        + _flops(wo_b_in, hidden)
    )
    sparse_attn = 2 * (forward_executions + 2) * heads * topk * (2 * head_dim)
    moe_local = (
        _flops(hidden, experts) + _flops(hidden, 2 * inter) + _flops(inter, hidden)
    )
    idx_proj = (
        2 * forward_executions * (q_rank * idx_heads * idx_dim + hidden * idx_heads)
    )
    idx_pair = max(1, forward_executions * idx_heads * (2 * idx_dim + 3))

    kv_sources = set(dsv41.kv_source_layer_ids)
    idx_sources = set(dsv41.index_source_layer_ids)
    stages = []
    for pp_rank in range(pp_size):
        start = pp_rank * layers_per_stage
        end = (
            num_layers
            if pp_rank == pp_size - 1
            else min(num_layers, start + layers_per_stage)
        )
        stage_layers = end - start
        stage_kv_src = sum(1 for lid in range(start, end) if lid in kv_sources)
        stage_idx_src = sum(1 for lid in range(start, end) if lid in idx_sources)
        offloaded = parse_dsv41_mhc_offload_layers(stage_layers, is_cuda=True)
        resident = max(1, stage_layers - offloaded)
        checkpoint_bytes = resident * hc_mult * hidden * 2
        sparse_query_workspace = 4 * heads * head_dim * 2 + 2 * heads * 4 + topk * 4
        stages.append(
            ContextParallelStageWorkProfile(
                physical_pipeline_rank=pp_rank,
                query_flops_per_token=(
                    stage_layers * (attn_proj + sparse_attn + moe_local)
                    + stage_idx_src * idx_proj
                ),
                tile_pair_flops=stage_idx_src * idx_pair,
                k_hbm_bytes_per_token=stage_kv_src * head_dim * 16,
                k_fetch_bytes_per_token=stage_kv_src * (head_dim + idx_dim) * 2,
                dkv_reduce_bytes_per_token=stage_kv_src * head_dim * 2,
                query_memory_bytes_per_token=checkpoint_bytes + sparse_query_workspace,
                k_memory_bytes_per_token=head_dim * 16,
            )
        )
    return ContextParallelWorkloadProfile(
        stages=tuple(stages),
        query_tile_size=max(1, 128 // max(1, idx_heads)),
        key_tile_size=64,
        indexer_score_workspace_elements=(256 * 1024 * 1024) // 8,
        indexer_max_k_tokens=32 * 1024,
    )


def _replace_moe_submodules(builder: Any, **changes: Any) -> Any:
    """Copy a Megatron `MoELayer` builder replacing submodules (supports `ModuleSpec` & `partial`)."""
    from copy import copy
    from dataclasses import replace
    from functools import partial

    from megatron.core.transformer.spec_utils import ModuleSpec

    if isinstance(builder, ModuleSpec):
        rebuilt = copy(builder)
        rebuilt.submodules = replace(builder.submodules, **changes)
        return rebuilt
    if isinstance(builder, partial) and "submodules" in builder.keywords:
        submodules = replace(builder.keywords["submodules"], **changes)
        return partial(
            builder.func,
            *builder.args,
            **{**builder.keywords, "submodules": submodules},
        )
    raise TypeError(
        f"DeepSeek-V4.1 expects a Megatron MoELayer builder with submodules, got {builder!r}."
    )


def _retarget_experts_builder(experts: Any, target_cls: type[Any]) -> Any:
    from copy import copy
    from functools import partial

    from megatron.core.transformer.spec_utils import ModuleSpec

    if isinstance(experts, ModuleSpec):
        rebuilt = copy(experts)
        rebuilt.module = target_cls
        return rebuilt
    if isinstance(experts, partial):
        return partial(target_cls, *experts.args, **experts.keywords)
    return target_cls


def get_dsv41_decoder_block_spec(
    config: Any,
    vp_stage: int | None = None,
) -> Any:
    """Build native Megatron `TransformerBlockSubmodules` for DeepSeek-V4.1-Flash.

    Builds directly from `get_gpt_decoder_block_spec` so Megatron constructs real
    `MoELayer`s (with HybridEP / AllToAll token dispatchers, `Dsv41MegatronRouter`
    supporting `routing_replay.py`, `FrozenMxfp4MegatronTEGroupedMLP`, and clamped
    `SharedExpertMLP`) wrapped inside `Dsv41MegatronTransformerLayer` +
    `Dsv41MegatronAttention` + `Dsv41MegatronFinalNorm`.
    """
    from copy import deepcopy

    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
    from megatron.core.transformer.enums import AttnMaskType
    from megatron.core.transformer.spec_utils import ModuleSpec

    from art.megatron.dsv41.megatron_integration import get_dsv41_megatron_classes
    from art.megatron.dsv41.mxfp4_experts import (
        get_frozen_mxfp4_megatron_te_grouped_mlp_cls,
    )

    try:
        import transformer_engine  # noqa: F401

        have_te = True
    except (ImportError, ModuleNotFoundError):
        have_te = False

    config.moe_layer_freq = [1] * int(config.num_layers)
    block_spec = deepcopy(
        get_gpt_decoder_block_spec(
            config,
            use_transformer_engine=have_te,
            normalization="RMSNorm",
            vp_stage=vp_stage,
        )
    )
    classes = get_dsv41_megatron_classes()
    frozen_mxfp4_mlp_cls = get_frozen_mxfp4_megatron_te_grouped_mlp_cls()

    block_spec.layer_norm = classes["Dsv41MegatronFinalNorm"]
    block_spec.layer_specs = [
        deepcopy(layer_spec) for layer_spec in (block_spec.layer_specs or ())
    ]
    for layer_spec in block_spec.layer_specs:
        layer_spec.module = classes["Dsv41MegatronTransformerLayer"]
        submodules = cast(Any, layer_spec.submodules)
        submodules.input_layernorm = classes["Dsv41MegatronRMSNorm"]
        submodules.pre_mlp_layernorm = classes["Dsv41MegatronRMSNorm"]
        submodules.self_attention = ModuleSpec(
            module=classes["Dsv41MegatronAttention"],
            params={"attn_mask_type": AttnMaskType.causal},
            metainfo={"fuse_input_layernorm": False},
        )
        mlp_builder = submodules.mlp
        mlp_submodules = (
            mlp_builder.submodules
            if isinstance(mlp_builder, ModuleSpec)
            else mlp_builder.keywords["submodules"]
        )
        submodules.mlp = _replace_moe_submodules(
            mlp_builder,
            router=classes["Dsv41MegatronRouter"],
            experts=_retarget_experts_builder(
                mlp_submodules.experts, frozen_mxfp4_mlp_cls
            ),
        )
    return block_spec


__all__ = [
    "DSV41_MODEL_NAMES",
    "Dsv41Config",
    "Dsv41ContextParallelProfile",
    "build_dsv41_context_parallel_profile",
    "build_dsv41_megatron_context_parallel_profile",
    "ensure_dsv41_hf_config_registered",
    "get_dsv41_decoder_block_spec",
]
