"""Direct streaming safetensors loader & Megatron Bridge for DeepSeek-V4.1-Flash.

Key properties:
  - Parses `config.json` and `model.safetensors.index.json` directly with zero HF
    modeling class dependency and zero 1 TiB BF16 disk copy!
  - Streams each safetensors shard directly per EP rank:
      * Dense linears (`attn.{wq_a,wq_b,wkv,wo_a,wo_b}`, `ffn.shared_experts.{w1,w2,w3}`,
        `layers.{1,14}.engram.wkv`, `layers.{2,8,14,20,24,28,32,36}.attn.indexer.wq_b`):
        `F8_E4M3` + `[32, 32]` `F8_E8M0` `.scale` -> dequantized once at load time to
        BF16 (`12.73 GiB` total).
      * Routed experts (`layers.{0..39}.ffn.experts.{0..383}.{w1,w2,w3}.{weight,scale}`):
        loaded ONLY for this EP rank's local expert range directly into frozen MXFP4
        (`uint8` + `float8_e8m0fnu`) 3D buffers (`33.62 GiB/GPU` on EP=8, `67.24 GiB/GPU`
        on EP=4).
      * Engram tables (`layers.{1,14}.engram.embed.{weight,scale}`): loaded into ONE
        node-shared POSIX `SharedMemory` copy (`188.83 GiB` host DRAM, 0 GiB GPU HBM)
        with crash-safe unlink after local ranks attach, or in-memory CPU tensors for
        unit tests.
      * Skips `vision.*`, `aligner.*`, `image_start`, `image_end`, `image_newline`,
        `mtp.*` in Stage 1 (while loading optional `ffn.gate.bias_vl` buffer hook).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, cast

import torch
from torch import Tensor

from art.megatron.dsv41.engram import HostEngramTable
from art.megatron.dsv41.mxfp4_experts import (
    FrozenMxfp4GroupedLinear,
    dequant_block_fp8,
)
from art.megatron.dsv41.spec import (
    Dsv41Config,
    ensure_dsv41_hf_config_registered,
    get_dsv41_decoder_block_spec,
)

_SKIP_PREFIXES: tuple[str, ...] = (
    "vision.",
    "aligner.",
    "mtp.",
)
_SKIP_EXACT: frozenset[str] = frozenset(
    {
        "image_start",
        "image_end",
        "image_newline",
    }
)


def should_skip_dsv41_checkpoint_key(key: str) -> bool:
    """Return True for Stage 2 VL / MTP checkpoint tensors skipped in Stage 1 text."""
    return key in _SKIP_EXACT or key.startswith(_SKIP_PREFIXES)


def load_safetensors_weight_map(model_dir: str | Path) -> dict[str, str]:
    """Read `model.safetensors.index.json` (or fall back to single `model.safetensors`)."""
    root = Path(model_dir)
    index_path = root / "model.safetensors.index.json"
    if index_path.exists():
        with index_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return dict(data["weight_map"])
    single = root / "model.safetensors"
    if not single.exists():
        raise FileNotFoundError(
            f"Neither model.safetensors.index.json nor model.safetensors found in {root}"
        )
    from safetensors import safe_open

    with safe_open(str(single), framework="pt", device="cpu") as fh:
        return {k: "model.safetensors" for k in fh.keys()}


@dataclass
class Dsv41LoadSummary:
    loaded_dense_tensors: int = 0
    loaded_mxfp4_expert_tensors: int = 0
    loaded_engram_tables: int = 0
    skipped_keys: int = 0


def _maybe_dequant_dense(
    weight: Tensor,
    scale: Tensor | None,
    *,
    block_size: int,
    target_dtype: torch.dtype,
    target_device: torch.device,
) -> Tensor:
    if weight.dtype == torch.float8_e4m3fn:
        if scale is None:
            raise ValueError("FP8 dense weight missing paired .scale tensor")
        w_dev = weight.to(device=target_device)
        s_dev = scale.to(device=target_device)
        return dequant_block_fp8(
            w_dev, s_dev, block_size=block_size, dtype=target_dtype
        )
    return weight.to(device=target_device, dtype=target_dtype)


def load_dsv41_checkpoint_into_model(
    model: Any,
    model_dir: str | Path,
    *,
    ep_rank: int = 0,
    ep_size: int = 1,
    load_engram: bool = True,
    use_engram_shm: bool = False,
    engram_shm_names: Mapping[int, tuple[str, str]] | None = None,
    device: torch.device | None = None,
) -> tuple[Dsv41LoadSummary, dict[int, HostEngramTable]]:
    """Stream-load DeepSeek-V4.1 safetensors shards directly into `Dsv41Model` per EP rank.

    Returns `(summary, engram_tables_by_layer)`.
    """
    from safetensors import safe_open

    root = Path(model_dir)
    cfg: Dsv41Config = model.dsv41_config
    weight_map = load_safetensors_weight_map(root)
    target_device = device if device is not None else next(model.parameters()).device
    block_size = cfg.dense_block_size
    summary = Dsv41LoadSummary()

    # Determine local routed expert range for this EP rank.
    experts_per_rank = cfg.n_routed_experts // ep_size
    local_start = ep_rank * experts_per_rank
    local_end = local_start + experts_per_rank

    # Group non-skipped, non-engram-embed keys by shard so each shard opens only once!
    shard_to_keys: dict[str, list[str]] = {}
    engram_embed_keys: dict[int, tuple[str, str]] = {}
    for key, shard in weight_map.items():
        if should_skip_dsv41_checkpoint_key(key):
            summary.skipped_keys += 1
            continue
        if ".engram.embed." in key:
            parts = key.split(".")
            layer_id = int(parts[1])
            if layer_id < cfg.num_hidden_layers:
                cur_w, cur_s = engram_embed_keys.get(layer_id, ("", ""))
                if key.endswith(".weight"):
                    engram_embed_keys[layer_id] = (key, cur_s)
                elif key.endswith(".scale"):
                    engram_embed_keys[layer_id] = (cur_w, key)
            continue
        # Skip MTP or out-of-range layers cleanly.
        if key.startswith("layers."):
            layer_id = int(key.split(".")[1])
            if layer_id >= cfg.num_hidden_layers:
                summary.skipped_keys += 1
                continue
        shard_to_keys.setdefault(shard, []).append(key)

    # Helper to resolve paired `.scale` tensor even if it lives in another shard.
    open_handles: dict[str, Any] = {}

    def _get_tensor(key: str) -> Tensor:
        shard = weight_map[key]
        fh = open_handles.get(shard)
        if fh is not None:
            return fh.get_tensor(key)
        with safe_open(str(root / shard), framework="pt", device="cpu") as tmp_fh:
            return tmp_fh.get_tensor(key)

    def _copy_dense_linear(
        lin: torch.nn.Linear,
        w_key: str,
        s_key: str | None = None,
    ) -> None:
        w = _get_tensor(w_key)
        s = _get_tensor(s_key) if s_key is not None and s_key in weight_map else None
        deq = _maybe_dequant_dense(
            w,
            s,
            block_size=block_size,
            target_dtype=lin.weight.dtype,
            target_device=target_device,
        )
        with torch.no_grad():
            lin.weight.copy_(deq)
        summary.loaded_dense_tensors += 1

    # Stream shard-by-shard.
    for shard, keys in sorted(shard_to_keys.items()):
        with safe_open(str(root / shard), framework="pt", device="cpu") as fh:
            open_handles[shard] = fh
            try:
                for key in keys:
                    if key.endswith(".scale"):
                        continue
                    if key == "embed.weight":
                        with torch.no_grad():
                            model.embed.weight.copy_(
                                fh.get_tensor(key).to(
                                    device=target_device, dtype=model.embed.weight.dtype
                                )
                            )
                        summary.loaded_dense_tensors += 1
                    elif key == "norm.weight":
                        with torch.no_grad():
                            model.norm.norm.weight.copy_(
                                fh.get_tensor(key).to(
                                    device=target_device,
                                    dtype=model.norm.norm.weight.dtype,
                                )
                            )
                        summary.loaded_dense_tensors += 1
                    elif key == "head.weight":
                        with torch.no_grad():
                            model.output_layer.weight.copy_(
                                fh.get_tensor(key).to(
                                    device=target_device,
                                    dtype=model.output_layer.weight.dtype,
                                )
                            )
                        summary.loaded_dense_tensors += 1
                    elif key.startswith("layers."):
                        _load_layer_key(
                            model=model,
                            key=key,
                            local_start=local_start,
                            local_end=local_end,
                            target_device=target_device,
                            get_tensor=_get_tensor,
                            copy_dense_linear=_copy_dense_linear,
                            summary=summary,
                        )
            finally:
                open_handles.pop(shard, None)

    # Load frozen CPU-resident Engram tables (node-shared shm or in-memory CPU).
    engram_tables: dict[int, HostEngramTable] = {}
    if load_engram:
        for layer_id in cfg.engram_layer_ids:
            if layer_id not in engram_embed_keys:
                continue
            w_key, s_key = engram_embed_keys[layer_id]
            num_emb = model.engram_layout.num_embeddings_by_layer[layer_id]
            if engram_shm_names is not None and layer_id in engram_shm_names:
                w_shm, s_shm = engram_shm_names[layer_id]
                table = HostEngramTable.attach_shm(
                    w_shm, s_shm, num_emb, cfg.engram_head_dim
                )
            elif use_engram_shm:
                table = HostEngramTable.create_shm(num_emb, cfg.engram_head_dim)
                table.load_from_safetensors(root, w_key, s_key, weight_map)
            else:
                with safe_open(
                    str(root / weight_map[w_key]), framework="pt", device="cpu"
                ) as fw:
                    w_t = fw.get_tensor(w_key)
                with safe_open(
                    str(root / weight_map[s_key]), framework="pt", device="cpu"
                ) as fs:
                    s_t = fs.get_tensor(s_key)
                table = HostEngramTable.from_tensors(w_t, s_t)
            engram_tables[layer_id] = table
            summary.loaded_engram_tables += 1
        model.attach_engram_tables(engram_tables)

    return summary, engram_tables


def _load_layer_key(
    *,
    model: Any,
    key: str,
    local_start: int,
    local_end: int,
    target_device: torch.device,
    get_tensor: Any,
    copy_dense_linear: Any,
    summary: Dsv41LoadSummary,
) -> None:
    parts = key.split(".")
    layer_id = int(parts[1])
    layer = model.layers[layer_id]
    sub = ".".join(parts[2:])
    scale_key = key[:-7] + ".scale" if key.endswith(".weight") else None

    def _copy_param(param: torch.nn.Parameter) -> None:
        with torch.no_grad():
            param.copy_(get_tensor(key).to(device=target_device, dtype=param.dtype))
        summary.loaded_dense_tensors += 1

    # Norms & Single-Pass mHC parameters
    if sub == "attn_norm.weight":
        _copy_param(layer.attn_norm.weight)
    elif sub == "ffn_norm.weight":
        _copy_param(layer.ffn_norm.weight)
    elif sub == "hc_attn_fn":
        _copy_param(layer.hc_attn.fn)
    elif sub == "hc_attn_base":
        _copy_param(layer.hc_attn.base)
    elif sub == "hc_attn_scale":
        _copy_param(layer.hc_attn.scale)
    elif sub == "hc_ffn_fn":
        _copy_param(layer.hc_ffn.fn)
    elif sub == "hc_ffn_base":
        _copy_param(layer.hc_ffn.base)
    elif sub == "hc_ffn_scale":
        _copy_param(layer.hc_ffn.scale)
    # Attention
    elif sub == "attn.attn_sink":
        _copy_param(layer.self_attention.attn_sink)
    elif sub == "attn.q_norm.weight":
        _copy_param(layer.self_attention.q_norm_weight)
    elif sub == "attn.kv_norm.weight":
        _copy_param(layer.self_attention.kv_norm_weight)
    elif sub in (
        "attn.wq_a.weight",
        "attn.wq_b.weight",
        "attn.wkv.weight",
        "attn.wo_a.weight",
        "attn.wo_b.weight",
    ):
        proj = parts[3]
        copy_dense_linear(getattr(layer.self_attention, proj), key, scale_key)
    # Compressor
    elif (
        sub == "attn.compressor.wkv.weight"
        and layer.self_attention.compressor is not None
    ):
        copy_dense_linear(layer.self_attention.compressor.wkv, key, scale_key)
    elif (
        sub == "attn.compressor.wgate.weight"
        and layer.self_attention.compressor is not None
        and layer.self_attention.compressor.wgate is not None
    ):
        copy_dense_linear(layer.self_attention.compressor.wgate, key, scale_key)
    elif (
        sub == "attn.compressor.norm.weight"
        and layer.self_attention.compressor is not None
    ):
        _copy_param(layer.self_attention.compressor.norm_weight)
    # Indexer
    elif sub == "attn.indexer.wq_b.weight" and layer.self_attention.indexer is not None:
        copy_dense_linear(layer.self_attention.indexer.wq_b, key, scale_key)
    elif (
        sub == "attn.indexer.weights_proj.weight"
        and layer.self_attention.indexer is not None
    ):
        copy_dense_linear(layer.self_attention.indexer.weights_proj, key, scale_key)
    elif (
        sub == "attn.indexer.wk.weight"
        and layer.self_attention.indexer is not None
        and layer.self_attention.indexer.wk is not None
    ):
        copy_dense_linear(layer.self_attention.indexer.wk, key, scale_key)
    elif (
        sub == "attn.indexer.k_norm.weight"
        and layer.self_attention.indexer is not None
        and layer.self_attention.indexer.k_norm_weight is not None
    ):
        _copy_param(layer.self_attention.indexer.k_norm_weight)
    # Engram GPU parameters (wkv, q_weight, k_weight)
    elif sub == "engram.wkv.weight" and layer.engram is not None:
        copy_dense_linear(layer.engram.wkv, key, scale_key)
    elif sub == "engram.q_weight" and layer.engram is not None:
        _copy_param(layer.engram.q_weight)
    elif sub == "engram.k_weight" and layer.engram is not None:
        _copy_param(layer.engram.k_weight)
    # MoE Router
    elif sub == "ffn.gate.weight":
        _copy_param(layer.mlp.router.weight)
    elif sub == "ffn.gate.bias":
        _copy_param(layer.mlp.router.bias)
    elif sub == "ffn.gate.bias_vl":
        layer.mlp.router.register_buffer(
            "bias_vl",
            get_tensor(key).to(device=target_device, dtype=torch.float32),
            persistent=False,
        )
        summary.loaded_dense_tensors += 1
    # Shared Experts
    elif sub in (
        "ffn.shared_experts.w1.weight",
        "ffn.shared_experts.w2.weight",
        "ffn.shared_experts.w3.weight",
    ):
        proj = parts[4]
        copy_dense_linear(getattr(layer.mlp.shared_experts, proj), key, scale_key)
    # Routed MXFP4 Experts (stream ONLY local EP slice directly into frozen MXFP4!)
    elif sub.startswith("ffn.experts.") and key.endswith(".weight"):
        global_e = int(parts[4])
        if not (local_start <= global_e < local_end):
            return
        local_e = global_e - local_start
        proj = parts[5]
        packed = get_tensor(key)
        assert scale_key is not None
        scale = get_tensor(scale_key)
        experts = layer.mlp.experts
        inter = model.dsv41_config.moe_intermediate_size
        if proj == "w1":
            fc1 = cast(FrozenMxfp4GroupedLinear, experts.linear_fc1)
            fc1.load_expert_mxfp4(local_e, packed, scale, row_slice=slice(0, inter))
        elif proj == "w3":
            fc1 = cast(FrozenMxfp4GroupedLinear, experts.linear_fc1)
            fc1.load_expert_mxfp4(
                local_e, packed, scale, row_slice=slice(inter, 2 * inter)
            )
        elif proj == "w2":
            fc2 = cast(FrozenMxfp4GroupedLinear, experts.linear_fc2)
            fc2.load_expert_mxfp4(local_e, packed, scale)
        summary.loaded_mxfp4_expert_tensors += 1


_BRIDGE_REGISTERED = False


def ensure_dsv41_bridge_registered() -> None:
    """Register `DeepseekV41Config` and `ArtDeepSeekV41Bridge` (when `megatron.bridge` exists)."""
    global _BRIDGE_REGISTERED
    ensure_dsv41_hf_config_registered()
    if _BRIDGE_REGISTERED:
        return
    try:
        from megatron.bridge.models.conversion.mapping_registry import (
            MegatronMappingRegistry,
        )
        from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
        from megatron.bridge.models.gpt_provider import GPTModelProvider
        from megatron.core.models.gpt.gpt_model import GPTModel
    except ImportError:
        # Local macOS/CPU environments without megatron-bridge only need HF config registration.
        _BRIDGE_REGISTERED = True
        return

    @MegatronModelBridge.register_bridge(
        source="DeepseekV41ForCausalLM",
        target=GPTModel,
        model_type="deepseek_v41",
    )
    class ArtDeepSeekV41Bridge(MegatronModelBridge):
        """Megatron Bridge for DeepSeek-V4.1-Flash (`deepseek_v41`)."""

        def provider_bridge(self, hf_pretrained: Any) -> Any:
            hf_cfg = hf_pretrained.config
            dsv41 = getattr(
                hf_cfg, "dsv41_config", None
            ) or Dsv41Config.from_config_dict(hf_cfg.to_dict())
            provider = GPTModelProvider(
                num_layers=dsv41.num_hidden_layers,
                hidden_size=dsv41.hidden_size,
                ffn_hidden_size=dsv41.moe_intermediate_size,
                num_attention_heads=dsv41.num_attention_heads,
                num_query_groups=dsv41.num_key_value_heads,
                kv_channels=dsv41.head_dim,
                vocab_size=dsv41.vocab_size,
                seq_length=dsv41.max_position_embeddings,
                layernorm_epsilon=dsv41.rms_norm_eps,
                normalization="RMSNorm",
                position_embedding_type="rope",
                rotary_base=dsv41.rope_theta,
                share_embeddings_and_output_weights=dsv41.tie_word_embeddings,
                num_moe_experts=dsv41.n_routed_experts,
                moe_router_topk=dsv41.num_experts_per_tok,
                moe_ffn_hidden_size=dsv41.moe_intermediate_size,
                moe_shared_expert_intermediate_size=(
                    dsv41.moe_intermediate_size * dsv41.n_shared_experts
                ),
                moe_router_score_function=dsv41.scoring_func,
                moe_router_enable_expert_bias=True,
                moe_router_topk_scaling_factor=dsv41.routed_scaling_factor,
                moe_grouped_gemm=True,
                transformer_layer_spec=get_dsv41_decoder_block_spec,
            )
            for k, v in dsv41.to_provider_attrs().items():
                setattr(provider, k, v)
            return provider

        def mapping_registry(self) -> Any:
            # Weights are stream-loaded directly per EP rank via `load_dsv41_checkpoint_into_model`.
            return MegatronMappingRegistry()

    _ = ArtDeepSeekV41Bridge
    _BRIDGE_REGISTERED = True


__all__ = [
    "Dsv41LoadSummary",
    "ensure_dsv41_bridge_registered",
    "load_dsv41_checkpoint_into_model",
    "load_safetensors_weight_map",
    "should_skip_dsv41_checkpoint_key",
]
