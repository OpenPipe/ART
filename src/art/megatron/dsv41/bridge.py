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
from typing import Any, Mapping, Sequence, cast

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


def _unwrap_model_root(model: Any) -> Any:
    root = model
    while hasattr(root, "module"):
        root = root.module
    return getattr(root, "language_model", root)


def _resolve_dsv41_config_from_model(model: Any) -> Dsv41Config:
    root = _unwrap_model_root(model)
    cfg = getattr(root, "dsv41_config", None)
    if isinstance(cfg, Dsv41Config):
        return cfg
    mcfg = getattr(root, "config", None)
    if mcfg is not None:
        cfg = getattr(mcfg, "dsv41_config", None)
        if isinstance(cfg, Dsv41Config):
            return cfg
    decoder = getattr(root, "decoder", root)
    layers = getattr(decoder, "layers", ())
    if layers and isinstance(getattr(layers[0], "dsv41_config", None), Dsv41Config):
        return cast(Dsv41Config, layers[0].dsv41_config)
    raise ValueError(f"Cannot resolve Dsv41Config from model {type(model).__name__}")


def _resolve_model_layers(model: Any) -> dict[int, Any]:
    root = _unwrap_model_root(model)
    decoder = getattr(root, "decoder", root)
    layers = getattr(decoder, "layers", ())
    return {
        int(
            getattr(layer, "layer_id", int(getattr(layer, "layer_number", idx + 1)) - 1)
        ): layer
        for idx, layer in enumerate(layers)
    }


def _resolve_embed_weight(model: Any) -> Tensor | None:
    root = _unwrap_model_root(model)
    emb = getattr(root, "embed", None)
    if emb is not None and hasattr(emb, "weight"):
        return cast(Tensor, emb.weight)
    embedding = getattr(root, "embedding", None)
    if embedding is not None:
        we = getattr(embedding, "word_embeddings", None)
        if we is not None and hasattr(we, "weight"):
            return cast(Tensor, we.weight)
    return None


def _resolve_final_norm_weight(model: Any) -> Tensor | None:
    root = _unwrap_model_root(model)
    decoder = getattr(root, "decoder", None)
    fn = getattr(decoder, "final_layernorm", None) if decoder is not None else None
    if fn is None:
        fn = getattr(root, "norm", None)
    if fn is None:
        return None
    if hasattr(fn, "weight"):
        return cast(Tensor, fn.weight)
    inner = getattr(fn, "norm", None)
    if inner is not None and hasattr(inner, "weight"):
        return cast(Tensor, inner.weight)
    return None


def _resolve_output_layer_weight(model: Any) -> Tensor | None:
    root = _unwrap_model_root(model)
    out = getattr(root, "output_layer", None)
    if out is not None and hasattr(out, "weight"):
        return cast(Tensor, out.weight)
    return None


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
    """Stream-load DeepSeek-V4.1 safetensors shards directly into `GPTModel` or `Dsv41Model` per EP rank.

    Returns `(summary, engram_tables_by_layer)`.
    """
    from safetensors import safe_open

    from art.megatron.dsv41.engram import EngramLayout
    from art.megatron.dsv41.megatron_integration import attach_engram_tables_to_decoder

    root = Path(model_dir)
    cfg = _resolve_dsv41_config_from_model(model)
    layer_by_id = _resolve_model_layers(model)
    embed_weight = _resolve_embed_weight(model)
    final_norm_weight = _resolve_final_norm_weight(model)
    output_layer_weight = _resolve_output_layer_weight(model)
    engram_layout = getattr(_unwrap_model_root(model), "engram_layout", None)
    if not isinstance(engram_layout, EngramLayout):
        engram_layout = EngramLayout.from_config(cfg)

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
            if layer_id >= cfg.num_hidden_layers or layer_id not in layer_by_id:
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
        lin: Any,
        w_key: str,
        s_key: str | None = None,
        *,
        row_slice: slice | None = None,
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
            if row_slice is None:
                lin.weight.copy_(deq)
            else:
                lin.weight[row_slice].copy_(deq)
        summary.loaded_dense_tensors += 1

    # Stream shard-by-shard.
    for shard, keys in sorted(shard_to_keys.items()):
        with safe_open(str(root / shard), framework="pt", device="cpu") as fh:
            open_handles[shard] = fh
            try:
                for key in keys:
                    if key.endswith(".scale"):
                        continue
                    if key == "embed.weight" and embed_weight is not None:
                        with torch.no_grad():
                            embed_weight.copy_(
                                fh.get_tensor(key).to(
                                    device=target_device, dtype=embed_weight.dtype
                                )
                            )
                        summary.loaded_dense_tensors += 1
                    elif key == "norm.weight" and final_norm_weight is not None:
                        with torch.no_grad():
                            final_norm_weight.copy_(
                                fh.get_tensor(key).to(
                                    device=target_device,
                                    dtype=final_norm_weight.dtype,
                                )
                            )
                        summary.loaded_dense_tensors += 1
                    elif key == "head.weight" and output_layer_weight is not None:
                        with torch.no_grad():
                            output_layer_weight.copy_(
                                fh.get_tensor(key).to(
                                    device=target_device,
                                    dtype=output_layer_weight.dtype,
                                )
                            )
                        summary.loaded_dense_tensors += 1
                    elif key.startswith("layers."):
                        _load_layer_key(
                            cfg=cfg,
                            layer_by_id=layer_by_id,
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
            if layer_id not in engram_embed_keys or layer_id not in layer_by_id:
                continue
            w_key, s_key = engram_embed_keys[layer_id]
            num_emb = engram_layout.num_embeddings_by_layer[layer_id]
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
        if hasattr(model, "attach_engram_tables"):
            model.attach_engram_tables(engram_tables)
        else:
            attach_engram_tables_to_decoder(model, engram_tables)

    return summary, engram_tables


def _load_layer_key(
    *,
    cfg: Dsv41Config,
    layer_by_id: Mapping[int, Any],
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
    layer = layer_by_id.get(layer_id)
    if layer is None:
        return
    sub = ".".join(parts[2:])
    scale_key = key[:-7] + ".scale" if key.endswith(".weight") else None

    def _copy_param(param: Tensor) -> None:
        with torch.no_grad():
            param.copy_(get_tensor(key).to(device=target_device, dtype=param.dtype))
        summary.loaded_dense_tensors += 1

    # Norms & Single-Pass mHC parameters (supports both Megatron & standalone layer names)
    if sub == "attn_norm.weight":
        norm_mod = getattr(layer, "input_layernorm", None) or getattr(
            layer, "attn_norm"
        )
        _copy_param(norm_mod.weight)
    elif sub == "ffn_norm.weight":
        norm_mod = getattr(layer, "pre_mlp_layernorm", None) or getattr(
            layer, "ffn_norm"
        )
        _copy_param(norm_mod.weight)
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
    # MoE Router (supports both Megatron TopKRouter and standalone Dsv41Router)
    elif sub == "ffn.gate.weight":
        _copy_param(layer.mlp.router.weight)
    elif sub == "ffn.gate.bias":
        router = layer.mlp.router
        val = get_tensor(key).to(device=target_device, dtype=torch.float32)
        with torch.no_grad():
            e_bias = router._buffers.get("e_score_correction_bias")
            if isinstance(e_bias, Tensor):
                e_bias.copy_(val)
            exp_bias = router._buffers.get("expert_bias")
            if isinstance(exp_bias, Tensor):
                exp_bias.copy_(val)
            raw_bias = router._parameters.get("bias")
            if isinstance(raw_bias, Tensor):
                raw_bias.copy_(val)
        summary.loaded_dense_tensors += 1
    elif sub == "ffn.gate.bias_vl":
        layer.mlp.router.register_buffer(
            "bias_vl",
            get_tensor(key).to(device=target_device, dtype=torch.float32),
            persistent=False,
        )
        summary.loaded_dense_tensors += 1
    # Shared Experts (Megatron SharedExpertMLP uses linear_fc1=[w1;w3]/linear_fc2=w2;
    # standalone Dsv41SharedExpertMLP uses w1/w3/w2)
    elif sub in (
        "ffn.shared_experts.w1.weight",
        "ffn.shared_experts.w2.weight",
        "ffn.shared_experts.w3.weight",
    ):
        proj = parts[4]
        shared = layer.mlp.shared_experts
        inter = cfg.moe_intermediate_size
        if hasattr(shared, "linear_fc1") and hasattr(shared, "linear_fc2"):
            if proj == "w1":
                copy_dense_linear(
                    shared.linear_fc1, key, scale_key, row_slice=slice(0, inter)
                )
            elif proj == "w3":
                copy_dense_linear(
                    shared.linear_fc1, key, scale_key, row_slice=slice(inter, 2 * inter)
                )
            elif proj == "w2":
                copy_dense_linear(shared.linear_fc2, key, scale_key)
        else:
            copy_dense_linear(getattr(shared, proj), key, scale_key)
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
        inter = cfg.moe_intermediate_size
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


def _resolve_hf_pretrained_dir(hf_pretrained: Any) -> Path:
    """Resolve local checkpoint directory from Megatron-Bridge's `hf_pretrained` object."""
    state = getattr(hf_pretrained, "state", None)
    source = getattr(state, "source", None) if state is not None else None
    src_path = getattr(source, "path", None) if source is not None else None
    if src_path is not None and Path(src_path).is_dir():
        return Path(src_path)
    model_name = getattr(hf_pretrained, "model_name_or_path", None)
    if model_name is not None and Path(str(model_name)).is_dir():
        return Path(str(model_name))
    if model_name is not None:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(str(model_name), local_files_only=False))
    raise FileNotFoundError(
        "Cannot resolve local checkpoint directory from hf_pretrained for DeepSeek-V4.1."
    )


def _resolve_dsv41_tokenizer_source(hf_pretrained: Any, model_dir: Path) -> Any:
    """Resolve `tokenizer.json` (or loaded tokenizer) required for Engram n-gram hashing.

    Megatron-Bridge's weight snapshot downloads `config.json` and `*.safetensors` but
    may omit `tokenizer.json`. Fetch it once per node via `hf_hub_download` (with
    distributed barrier coordination) or reuse `hf_pretrained.tokenizer`. Never
    silently leave Engram disabled when Engram tables are loaded.
    """
    tok_json = model_dir / "tokenizer.json"
    if tok_json.is_file():
        return tok_json

    loaded_tok = getattr(hf_pretrained, "tokenizer", None)
    if loaded_tok is not None:
        return loaded_tok

    cfg = getattr(hf_pretrained, "config", None)
    repo_id = getattr(hf_pretrained, "model_name_or_path", None) or getattr(
        cfg, "_name_or_path", None
    )
    if repo_id is not None and not Path(str(repo_id)).is_dir():
        import os

        from huggingface_hub import hf_hub_download
        import torch.distributed as dist

        is_dist = (
            dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        )
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        downloaded: str | None = None
        if not is_dist or local_rank == 0:
            downloaded = hf_hub_download(str(repo_id), filename="tokenizer.json")
        if is_dist:
            dist.barrier()
            if downloaded is None:
                downloaded = hf_hub_download(
                    str(repo_id), filename="tokenizer.json", local_files_only=True
                )
        assert downloaded is not None
        return Path(downloaded)

    raise FileNotFoundError(
        f"DeepSeek-V4.1 Engram requires tokenizer.json under {model_dir} (or a resolvable "
        "HF repo_id / loaded tokenizer on hf_pretrained); refusing to silently disable Engram."
    )


def _coordinate_node_engram_shm_load(
    model_dir: Path,
    cfg: Dsv41Config,
    layer_ids: Sequence[int],
) -> dict[int, HostEngramTable]:
    """Load each Engram table ONCE per node into POSIX `SharedMemory`, attached by all local ranks."""
    import os

    import torch.distributed as dist

    from art.megatron.dsv41.engram import EngramLayout

    weight_map = load_safetensors_weight_map(model_dir)
    layout = EngramLayout.from_config(cfg)
    needed = [
        lid
        for lid in cfg.engram_layer_ids
        if lid in layer_ids
        and f"layers.{lid}.engram.embed.weight" in weight_map
        and f"layers.{lid}.engram.embed.scale" in weight_map
    ]
    if not needed:
        return {}

    is_dist = (
        dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    )
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    if not is_dist or local_world <= 1:
        tables: dict[int, HostEngramTable] = {}
        for lid in needed:
            t = HostEngramTable.create_shm(
                layout.num_embeddings_by_layer[lid], cfg.engram_head_dim
            )
            t.load_from_safetensors(
                model_dir,
                f"layers.{lid}.engram.embed.weight",
                f"layers.{lid}.engram.embed.scale",
                weight_map,
            )
            t.unlink_shm()
            tables[lid] = t
        return tables

    # Node-local shm broadcast: local rank 0 creates & populates POSIX shm; peers attach,
    # barrier ensures all attaches complete, then rank 0 unlinks paths for crash safety.
    shm_names: dict[int, tuple[str, str]] = {}
    tables = {}
    if local_rank == 0:
        for lid in needed:
            t = HostEngramTable.create_shm(
                layout.num_embeddings_by_layer[lid], cfg.engram_head_dim
            )
            t.load_from_safetensors(
                model_dir,
                f"layers.{lid}.engram.embed.weight",
                f"layers.{lid}.engram.embed.scale",
                weight_map,
            )
            assert t.shm_names is not None
            w_name, s_name = t.shm_names
            assert w_name is not None and s_name is not None
            shm_names[lid] = (w_name, s_name)
            tables[lid] = t

    node_id = os.uname().nodename
    payload = [(node_id, local_rank, shm_names)]
    gathered: list[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, payload[0])
    if local_rank != 0:
        node_map: dict[int, tuple[str, str]] = {}
        for r_node, r_local, r_names in gathered:
            if r_node == node_id and r_local == 0:
                node_map = r_names
                break
        for lid in needed:
            w_shm, s_shm = node_map[lid]
            tables[lid] = HostEngramTable.attach_shm(
                w_shm, s_shm, layout.num_embeddings_by_layer[lid], cfg.engram_head_dim
            )

    dist.barrier()
    if local_rank == 0:
        for t in tables.values():
            t.unlink_shm()
    return tables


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
            raw_dtype = getattr(hf_cfg, "torch_dtype", None) or getattr(
                hf_cfg, "dtype", None
            )
            if isinstance(raw_dtype, str):
                dtype = getattr(torch, raw_dtype, torch.bfloat16)
            elif isinstance(raw_dtype, torch.dtype):
                dtype = raw_dtype
            else:
                dtype = torch.bfloat16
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
                params_dtype=dtype,
                bf16=(dtype == torch.bfloat16),
                fp16=(dtype == torch.float16),
                position_embedding_type="rope",
                rotary_base=dsv41.rope_theta,
                add_bias_linear=False,
                add_qkv_bias=False,
                hidden_dropout=0.0,
                attention_dropout=float(getattr(hf_cfg, "attention_dropout", 0.0)),
                gated_linear_unit=True,
                activation_func=torch.nn.functional.silu,
                share_embeddings_and_output_weights=dsv41.tie_word_embeddings,
                num_moe_experts=dsv41.n_routed_experts,
                moe_router_topk=dsv41.num_experts_per_tok,
                moe_ffn_hidden_size=dsv41.moe_intermediate_size,
                moe_shared_expert_intermediate_size=(
                    dsv41.moe_intermediate_size * dsv41.n_shared_experts
                ),
                moe_router_score_function=dsv41.scoring_func,
                moe_router_dtype="fp32",
                moe_router_load_balancing_type="none",
                moe_router_enable_expert_bias=True,
                moe_router_bias_update_rate=0.0,
                moe_aux_loss_coeff=0.0,
                moe_router_fusion=False,
                moe_router_topk_scaling_factor=dsv41.routed_scaling_factor,
                moe_grouped_gemm=True,
                bias_activation_fusion=False,
                activation_func_clamp_value=(
                    dsv41.swiglu_limit if dsv41.swiglu_limit > 0 else None
                ),
                transformer_layer_spec=get_dsv41_decoder_block_spec,
            )
            for k, v in dsv41.to_provider_attrs().items():
                setattr(provider, k, v)
            return provider

        def mapping_registry(self) -> Any:
            # Weights are stream-loaded directly per EP rank via `load_weights_hf_to_megatron`.
            return MegatronMappingRegistry()

        def load_weights_hf_to_megatron(
            self,
            hf_pretrained: Any,
            megatron_model: Any,
            allowed_mismatched_params: list[str] | None = None,
        ) -> list[Any]:
            """Stream-load all 48 safetensors shards per EP rank + 1x node-shared shm Engram."""
            del allowed_mismatched_params
            from megatron.core import parallel_state as ps

            from art.megatron.dsv41.engram import (
                EngramLayout,
                NgramHashState,
                build_compressed_token_map,
            )
            from art.megatron.dsv41.megatron_integration import (
                attach_engram_tables_to_decoder,
            )

            chunks = (
                megatron_model if isinstance(megatron_model, list) else [megatron_model]
            )
            model_dir = _resolve_hf_pretrained_dir(hf_pretrained)
            ep_rank = (
                int(ps.get_expert_model_parallel_rank())
                if ps.model_parallel_is_initialized()
                else 0
            )
            ep_size = (
                int(ps.get_expert_model_parallel_world_size())
                if ps.model_parallel_is_initialized()
                else 1
            )
            cfg = _resolve_dsv41_config_from_model(chunks[0])

            # 1. Stream GPU weights (BF16 dense + local-EP frozen MXFP4 experts) per chunk.
            local_layer_ids: list[int] = []
            for chunk in chunks:
                local_layer_ids.extend(_resolve_model_layers(chunk).keys())
                load_dsv41_checkpoint_into_model(
                    chunk,
                    model_dir,
                    ep_rank=ep_rank,
                    ep_size=ep_size,
                    load_engram=False,
                )

            # 2. Load 1x node-shared POSIX shm Engram tables + tokenizer NgramHashState.
            engram_tables = _coordinate_node_engram_shm_load(
                model_dir, cfg, local_layer_ids
            )
            hasher: NgramHashState | None = None
            if engram_tables:
                tok_source = _resolve_dsv41_tokenizer_source(hf_pretrained, model_dir)
                token_map, compressed_vocab = build_compressed_token_map(tok_source)
                if compressed_vocab != cfg.engram_compressed_vocab_size:
                    raise RuntimeError(
                        f"DeepSeek-V4.1 compressed tokenizer vocab size mismatch: "
                        f"got {compressed_vocab}, expected {cfg.engram_compressed_vocab_size}"
                    )
                hasher = NgramHashState(EngramLayout.from_config(cfg), token_map)
            for chunk in chunks:
                attach_engram_tables_to_decoder(chunk, engram_tables, hasher=hasher)

            return chunks

    _ = ArtDeepSeekV41Bridge
    _BRIDGE_REGISTERED = True


__all__ = [
    "Dsv41LoadSummary",
    "ensure_dsv41_bridge_registered",
    "load_dsv41_checkpoint_into_model",
    "load_safetensors_weight_map",
    "should_skip_dsv41_checkpoint_key",
]
