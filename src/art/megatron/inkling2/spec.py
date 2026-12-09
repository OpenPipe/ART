"""CPU-safe configuration parser, visit scheduler, and Megatron block spec for Inkling 2.

Parses raw ``config.json`` and ``hf_quant_config.json`` dicts directly (as well as
``transformers`` ``PretrainedConfig`` objects when available) so CPU unit tests and
import-boundary checks do not require ``transformers>=5.24`` or ``megatron``.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass, replace
from functools import partial
import json
import os
from pathlib import Path
import re
from typing import Any, Literal, cast

INKLING2_QUANT_EXPERTS_ENV = "ART_INKLING2_QUANT_EXPERTS"
INKLING2_LAYER_PREFIX = "base_model.model.model.llm.layers."
INKLING2_UNEMBED_KEY_PREFIX = "base_model.model.lm_head"
INKLING2_IMAGE_PAD_ID = 200054
INKLING2_VISION_START_TOKEN_ID = 200005

INKLING2_ATTENTION_TARGETS: tuple[str, ...] = (
    "wq_du",
    "wr_du",
    "gate_attn",
    "wk_dv",
    "wv_dv",
    "wo_ud",
)
INKLING2_DEFAULT_TARGET_MODULES: tuple[str, ...] = (
    *INKLING2_ATTENTION_TARGETS,
    "experts",
    "lm_head",
)

Inkling2QuantFormat = Literal["nvfp4", "mxfp8", "bf16"]

_EXPERT_LAYER_RE = re.compile(
    r"^model\.llm\.layers\.(?P<layer>\d+)\.mlp\.experts\.(?:w13|w2)_weight$"
)


def inkling2_quant_experts_enabled(raw: str | None = None) -> bool:
    """Return True when frozen NVFP4/MXFP8 routed experts are enabled (default: True)."""
    value = (
        (os.environ.get(INKLING2_QUANT_EXPERTS_ENV, "1") if raw is None else raw)
        .strip()
        .lower()
    )
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(
        f"{INKLING2_QUANT_EXPERTS_ENV} must be a boolean ('1'/'0'), got {value!r}."
    )


@dataclass(frozen=True)
class Inkling2LoopSpec:
    """Validated looped-core geometry (non-null iff the model runs multi-pass looping)."""

    core_start: int
    core_end: int
    num_passes: int
    gate_rank: int = 64

    def __post_init__(self) -> None:
        if not (0 <= self.core_start < self.core_end) or self.num_passes <= 1:
            raise ValueError(
                f"Invalid Inkling2LoopSpec(core_start={self.core_start}, "
                f"core_end={self.core_end}, num_passes={self.num_passes})"
            )

    @property
    def core_length(self) -> int:
        return self.core_end - self.core_start


@dataclass(frozen=True)
class Inkling2VisitStep:
    """One logical decoder visit during forward execution."""

    visit_index: int
    layer_index: int
    pass_index: int
    loop_layer_index: int | None = None


@dataclass(frozen=True)
class Inkling2TextSpec:
    """Validated text-decoder specification for Inkling-2-Mini and Inkling-2-Small."""

    model_type: str
    hidden_size: int
    num_hidden_layers: int
    vocab_size: int
    unpadded_vocab_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    d_rel: int
    rel_extent: int
    sliding_window_size: int
    local_layer_ids: tuple[int, ...]
    sconv_kernel_size: int
    n_layers_per_attn_res_block: int
    attn_res_normalize_values: bool
    n_routed_experts: int
    num_experts_per_tok: int
    n_shared_experts: int
    moe_intermediate_size: int
    mlp_gate_softcap: float
    mlp_up_softcap: float
    route_scale: float
    use_gate_bias: bool
    qk_l2_clip_threshold: float
    rel_l2_clip_threshold: float
    use_value_norm_no_gamma: bool
    log_scaling_n_floor: float
    log_scaling_alpha: float
    rms_norm_eps: float
    final_logit_softcapping: float
    model_max_length: int = 1048576
    loop: Inkling2LoopSpec | None = None
    expert_quant_by_layer: tuple[Inkling2QuantFormat, ...] = ()

    @property
    def is_looped(self) -> bool:
        return self.loop is not None

    @property
    def loop_core_start(self) -> int | None:
        return None if self.loop is None else self.loop.core_start

    @property
    def loop_core_end(self) -> int | None:
        return None if self.loop is None else self.loop.core_end

    @property
    def loop_num_passes(self) -> int:
        return 1 if self.loop is None else self.loop.num_passes

    @property
    def loop_gate_rank(self) -> int:
        return 0 if self.loop is None else self.loop.gate_rank

    @property
    def loop_core_length(self) -> int:
        return 0 if self.loop is None else self.loop.core_length

    @property
    def num_layer_visits(self) -> int:
        if self.loop is None:
            return self.num_hidden_layers
        return (
            self.num_hidden_layers + (self.loop.num_passes - 1) * self.loop.core_length
        )

    @property
    def visit_schedule(self) -> tuple[Inkling2VisitStep, ...]:
        return inkling2_visit_schedule(
            num_layers=self.num_hidden_layers,
            core_start=self.loop_core_start,
            core_end=self.loop_core_end,
            num_passes=self.loop_num_passes,
        )

    def layer_visit_indices(self, layer_idx: int) -> tuple[int, ...]:
        """Return every logical visit index executed by physical layer ``layer_idx``."""
        if not 0 <= layer_idx < self.num_hidden_layers:
            raise IndexError(
                f"layer_idx={layer_idx} out of range for {self.num_hidden_layers} layers"
            )
        if self.loop is None:
            return (layer_idx,)
        if layer_idx < self.loop.core_start:
            return (layer_idx,)
        if layer_idx < self.loop.core_end:
            return tuple(
                layer_idx + pass_idx * self.loop.core_length
                for pass_idx in range(self.loop.num_passes)
            )
        return (layer_idx + (self.loop.num_passes - 1) * self.loop.core_length,)

    def quant_format_for_layer(self, layer_idx: int) -> Inkling2QuantFormat:
        if layer_idx < len(self.expert_quant_by_layer):
            return self.expert_quant_by_layer[layer_idx]
        return "bf16"


def require_inkling2_spec(config: Any) -> Inkling2TextSpec:
    """Return the validated ``Inkling2TextSpec`` attached to a Megatron config/provider."""
    spec = getattr(config, "inkling2_spec", None)
    if not isinstance(spec, Inkling2TextSpec):
        raise ValueError(
            "Megatron config is missing required Inkling2TextSpec (`config.inkling2_spec`)."
        )
    return spec


def inkling2_visit_schedule(
    *,
    num_layers: int,
    core_start: int | None = None,
    core_end: int | None = None,
    num_passes: int = 1,
) -> tuple[Inkling2VisitStep, ...]:
    """Return ordered execution visits ``0..num_layer_visits-1``.

    For Inkling-2-Mini (``L=24, core_start=6, core_end=18, num_passes=3``):
    - Prelude ``i in 0..5`` -> visit ``i`` (``pass_index=0``)
    - Core pass ``p in 0..2``, ``i in 6..17`` -> visit ``i + p * 12``
    - Coda ``i in 18..23`` -> visit ``i + 24`` (``pass_index=0``)
    Total = 48 visits, strictly matching ``[i, i + 12, i + 24]`` for core layers.
    """
    if core_start is None or core_end is None or num_passes <= 1:
        return tuple(
            Inkling2VisitStep(visit_index=i, layer_index=i, pass_index=0)
            for i in range(num_layers)
        )
    if not (0 <= core_start < core_end <= num_layers):
        raise ValueError(
            f"Invalid Inkling2 loop range [{core_start}, {core_end}) for num_layers={num_layers}"
        )
    core_len = core_end - core_start
    steps: list[Inkling2VisitStep] = []
    for layer_idx in range(core_start):
        steps.append(
            Inkling2VisitStep(
                visit_index=layer_idx,
                layer_index=layer_idx,
                pass_index=0,
            )
        )
    for pass_idx in range(num_passes):
        for offset, layer_idx in enumerate(range(core_start, core_end)):
            steps.append(
                Inkling2VisitStep(
                    visit_index=layer_idx + pass_idx * core_len,
                    layer_index=layer_idx,
                    pass_index=pass_idx,
                    loop_layer_index=offset,
                )
            )
    extra_visits = (num_passes - 1) * core_len
    for layer_idx in range(core_end, num_layers):
        steps.append(
            Inkling2VisitStep(
                visit_index=layer_idx + extra_visits,
                layer_index=layer_idx,
                pass_index=0,
            )
        )
    return tuple(steps)


def inkling2_expected_lora_params_per_rank(
    spec: Inkling2TextSpec,
    *,
    include_unembed: bool = True,
    expert_layout: Literal["shared_outer", "per_expert"] = "shared_outer",
) -> dict[str, int]:
    """Compute exact LoRA parameters per unit rank matching Tinker's accounting."""
    h = spec.hidden_size
    hq = spec.num_attention_heads
    hkv = spec.num_key_value_heads
    d = spec.head_dim
    d_rel = spec.d_rel
    e = spec.n_routed_experts
    inter = spec.moe_intermediate_size
    layers = spec.num_hidden_layers

    # 6 attention projections: wq_du, wr_du, gate_attn, wk_dv, wv_dv, wo_ud
    attn_per_layer = (
        (h + hq * d)  # wq_du
        + (h + hq * d_rel)  # wr_du
        + (h + hq * d)  # gate_attn
        + (h + hkv * d)  # wk_dv
        + (h + hkv * d)  # wv_dv
        + (hq * d + h)  # wo_ud
    )
    attn_total = attn_per_layer * layers

    if expert_layout == "shared_outer":
        # Two independent shared A factors (gate_proj & up_proj) + shared B (down_proj)
        mlp_per_layer = 3 * h + 3 * e * inter
    else:
        mlp_per_layer = 3 * e * (h + inter)
    mlp_total = mlp_per_layer * layers

    unembed_total = (h + spec.vocab_size) if include_unembed else 0
    return {
        "attn": attn_total,
        "mlp": mlp_total,
        "unembed": unembed_total,
        "total": attn_total + mlp_total + unembed_total,
    }


def _cfg_get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def parse_inkling2_hf_quant_config(
    quant_config: Mapping[str, Any] | str | Path | None,
    *,
    num_hidden_layers: int,
) -> tuple[Inkling2QuantFormat, ...]:
    """Parse ``hf_quant_config.json`` into per-layer routed-expert formats."""
    formats: list[Inkling2QuantFormat] = ["bf16"] * num_hidden_layers
    if quant_config is None:
        return tuple(formats)
    if isinstance(quant_config, (str, Path)):
        path = Path(quant_config)
        if path.is_dir():
            path = path / "hf_quant_config.json"
        if not path.is_file():
            return tuple(formats)
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = quant_config

    model_section = data.get("model", {}) if isinstance(data, Mapping) else {}
    groups = (
        model_section.get("parameter_groups", ())
        if isinstance(model_section, Mapping)
        else ()
    )
    for group in groups:
        if not isinstance(group, Mapping):
            continue
        compute = str(group.get("compute_dtype", "")).strip().lower()
        fmt: Inkling2QuantFormat | None = None
        if compute == "nvfp4":
            fmt = "nvfp4"
        elif compute == "mxfp8":
            fmt = "mxfp8"
        elif compute in {"bfloat16", "bf16", "float32", "fp32"}:
            fmt = "bf16"
        if fmt is None:
            continue
        for tensor_name in group.get("tensors", ()):
            match = _EXPERT_LAYER_RE.match(str(tensor_name))
            if match is None:
                continue
            layer_idx = int(match.group("layer"))
            if 0 <= layer_idx < num_hidden_layers:
                formats[layer_idx] = fmt
    return tuple(formats)


def parse_inkling2_text_spec(
    config: Mapping[str, Any] | Any,
    *,
    quant_config: Mapping[str, Any] | str | Path | None = None,
) -> Inkling2TextSpec:
    """Parse an Inkling 2 config dict, ``config.json`` path, or ``PretrainedConfig``."""
    quant_source = quant_config
    if isinstance(config, (str, Path)):
        path = Path(config)
        cfg_path = path / "config.json" if path.is_dir() else path
        if quant_source is None:
            candidate_quant = cfg_path.parent / "hf_quant_config.json"
            if candidate_quant.is_file():
                quant_source = candidate_quant
        config = json.loads(cfg_path.read_text(encoding="utf-8"))

    text = _cfg_get(config, "text_config", None)
    if text is None:
        text = config

    model_type = str(
        _cfg_get(config, "model_type", _cfg_get(text, "model_type", "inkling2"))
    )
    num_layers = int(_cfg_get(text, "num_hidden_layers"))
    local_ids_raw = _cfg_get(text, "local_layer_ids", None)
    if local_ids_raw is not None:
        local_layer_ids = tuple(int(i) for i in local_ids_raw)
    else:
        layer_types = _cfg_get(text, "layer_types", None)
        if layer_types is not None:
            local_layer_ids = tuple(
                idx
                for idx, kind in enumerate(layer_types)
                if str(kind) in {"hybrid_sliding", "sliding_attention"}
            )
        else:
            local_layer_ids = tuple(i for i in range(num_layers) if (i + 1) % 6 != 0)

    intermediate_size = _cfg_get(text, "moe_intermediate_size", None)
    if intermediate_size is None:
        intermediate_size = _cfg_get(text, "intermediate_size")

    sconv_k = _cfg_get(text, "sconv_kernel_size", None)
    if sconv_k is None:
        sconv_k = _cfg_get(text, "conv_kernel_size", 4)

    route_scale = _cfg_get(text, "route_scale", None)
    if route_scale is None:
        route_scale = _cfg_get(text, "routed_scaling_factor", 8.0)

    n_routed_experts = _cfg_get(text, "n_routed_experts", None)
    if n_routed_experts is None:
        n_routed_experts = _cfg_get(text, "num_local_experts")

    # Loop configuration (supports raw `loop_config` dict or HF flat attributes)
    loop_cfg = _cfg_get(text, "loop_config", None)
    loop_core_start: int | None = None
    loop_core_end: int | None = None
    loop_num_passes = 1
    loop_gate_rank = 0
    if loop_cfg is not None:
        loop_core_start = int(_cfg_get(loop_cfg, "core_start"))
        loop_core_end = int(_cfg_get(loop_cfg, "core_end"))
        loop_num_passes = int(_cfg_get(loop_cfg, "num_passes", 1))
        loop_gate_rank = int(_cfg_get(loop_cfg, "gate_rank", 0))
    elif _cfg_get(text, "loop_num_passes", None) is not None:
        loop_num_passes = int(_cfg_get(text, "loop_num_passes"))
        if loop_num_passes > 1:
            start_val = _cfg_get(
                text, "loop_layer_index_start", _cfg_get(text, "loop_core_start")
            )
            end_val = _cfg_get(
                text, "loop_layer_index_end", _cfg_get(text, "loop_core_end")
            )
            loop_core_start = int(start_val)
            loop_core_end = int(end_val)
            loop_gate_rank = int(_cfg_get(text, "loop_gate_rank", 64))

    quant_by_layer = parse_inkling2_hf_quant_config(
        quant_source,
        num_hidden_layers=num_layers,
    )

    head_dim = int(_cfg_get(text, "head_dim", 128))
    num_heads = int(_cfg_get(text, "num_attention_heads"))
    num_kv_heads = int(_cfg_get(text, "num_key_value_heads"))
    swa_head_dim = int(_cfg_get(text, "swa_head_dim", head_dim))
    swa_num_heads = int(_cfg_get(text, "swa_num_attention_heads", num_heads))
    swa_num_kv_heads = int(_cfg_get(text, "swa_num_key_value_heads", num_kv_heads))
    if (
        swa_head_dim != head_dim
        or swa_num_heads != num_heads
        or swa_num_kv_heads != num_kv_heads
    ):
        raise ValueError(
            "Inkling2 distinct SWA vs full attention head geometry is not supported: "
            f"full=({num_heads}, {num_kv_heads}, {head_dim}) vs "
            f"swa=({swa_num_heads}, {swa_num_kv_heads}, {swa_head_dim})"
        )

    n_shared = int(_cfg_get(text, "n_shared_experts", 0))
    if n_shared != 0:
        raise ValueError(f"Inkling2 expects n_shared_experts=0, got {n_shared}")

    return Inkling2TextSpec(
        model_type=model_type,
        hidden_size=int(_cfg_get(text, "hidden_size")),
        num_hidden_layers=num_layers,
        vocab_size=int(_cfg_get(text, "vocab_size", 201024)),
        unpadded_vocab_size=int(_cfg_get(text, "unpadded_vocab_size", 200058)),
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        d_rel=int(_cfg_get(text, "d_rel", 16)),
        rel_extent=int(_cfg_get(text, "rel_extent", 1024)),
        sliding_window_size=int(_cfg_get(text, "sliding_window_size", 1024)),
        local_layer_ids=local_layer_ids,
        sconv_kernel_size=int(sconv_k),
        n_layers_per_attn_res_block=int(
            _cfg_get(text, "n_layers_per_attn_res_block", 6)
        ),
        attn_res_normalize_values=bool(
            _cfg_get(text, "attn_res_normalize_values", True)
        ),
        n_routed_experts=int(n_routed_experts),
        num_experts_per_tok=int(_cfg_get(text, "num_experts_per_tok", 8)),
        n_shared_experts=n_shared,
        moe_intermediate_size=int(intermediate_size),
        mlp_gate_softcap=float(_cfg_get(text, "mlp_gate_softcap", 4.0)),
        mlp_up_softcap=float(_cfg_get(text, "mlp_up_softcap", 25.0)),
        route_scale=float(route_scale),
        use_gate_bias=bool(_cfg_get(text, "use_gate_bias", True)),
        qk_l2_clip_threshold=float(
            _cfg_get(text, "qk_l2_clip_threshold", 22.627416997969522)
        ),
        rel_l2_clip_threshold=float(_cfg_get(text, "rel_l2_clip_threshold", 8.0)),
        use_value_norm_no_gamma=bool(_cfg_get(text, "use_value_norm_no_gamma", True)),
        log_scaling_n_floor=float(_cfg_get(text, "log_scaling_n_floor", 8192.0)),
        log_scaling_alpha=float(_cfg_get(text, "log_scaling_alpha", 0.1)),
        rms_norm_eps=float(_cfg_get(text, "rms_norm_eps", 1e-6)),
        final_logit_softcapping=float(_cfg_get(text, "final_logit_softcapping", 30.0)),
        model_max_length=int(_cfg_get(text, "model_max_length", 1048576)),
        loop=(
            Inkling2LoopSpec(
                core_start=loop_core_start,
                core_end=loop_core_end,
                num_passes=loop_num_passes,
                gate_rank=loop_gate_rank,
            )
            if loop_core_start is not None
            and loop_core_end is not None
            and loop_num_passes > 1
            else None
        ),
        expert_quant_by_layer=quant_by_layer,
    )


def build_inkling2_context_parallel_profile(
    config: Any,
    *,
    num_pipeline_stages: int = 1,
) -> Any:
    """Build an ART ContextParallelWorkloadProfile for Inkling 2."""
    from art.megatron.context_parallel.types import (
        ContextParallelStageWorkProfile,
        ContextParallelWorkloadProfile,
    )

    spec = cast(Inkling2TextSpec | None, getattr(config, "inkling2_spec", None))
    num_layers = int(
        getattr(config, "num_layers", 0) or (spec.num_hidden_layers if spec else 0)
    )
    local_layers = set(spec.local_layer_ids) if spec is not None else set()
    full_count = sum(1 for i in range(num_layers) if i not in local_layers)
    local_count = num_layers - full_count
    if spec is not None and spec.loop is not None:
        extra_passes = spec.loop.num_passes - 1
        core_full = sum(
            1
            for i in range(spec.loop.core_start, spec.loop.core_end)
            if i not in local_layers
        )
        core_local = spec.loop.core_length - core_full
        full_count += extra_passes * core_full
        local_count += extra_passes * core_local

    h = int(getattr(config, "hidden_size", 2304))
    hq = int(getattr(config, "num_attention_heads", 24))
    hkv = int(getattr(config, "num_query_groups", 8))
    d = int(getattr(config, "kv_channels", 128))
    inter = int(getattr(config, "moe_ffn_hidden_size", 1152))
    topk = int(getattr(config, "moe_router_topk", 8))
    elem_bytes = 2  # BF16

    # Only full-attention visits do global K/V all-gather; local SWA layers use a bounded halo.
    tile = 128
    tile_pair_flops = 4 * hq * d * tile * tile * max(1, full_count)
    query_flops_per_token = (full_count + local_count) * (
        2 * h * (3 * hq * d + 2 * hkv * d) + 6 * topk * h * inter
    )
    kv_bytes_per_tok = 2 * hkv * d * elem_bytes
    stages = []
    pp = max(1, int(num_pipeline_stages))
    for pp_rank in range(pp):
        stages.append(
            ContextParallelStageWorkProfile(
                physical_pipeline_rank=pp_rank,
                query_flops_per_token=query_flops_per_token // pp,
                tile_pair_flops=tile_pair_flops // pp,
                k_hbm_bytes_per_token=kv_bytes_per_tok,
                k_fetch_bytes_per_token=kv_bytes_per_tok * max(1, full_count // pp),
                dkv_reduce_bytes_per_token=kv_bytes_per_tok * max(1, full_count // pp),
                query_memory_bytes_per_token=h
                * elem_bytes
                * max(1, (full_count + local_count) // pp),
                k_memory_bytes_per_token=kv_bytes_per_tok,
            )
        )
    return ContextParallelWorkloadProfile(
        stages=tuple(stages),
        query_tile_size=tile,
        key_tile_size=tile,
        indexer_score_workspace_elements=1,
        indexer_max_k_tokens=1,
        max_ownership_ranges_per_rank=2,
    )


def _replace_builder_submodules(builder: Any, **changes: Any) -> Any:
    if hasattr(builder, "submodules"):
        rebuilt = copy(builder)
        rebuilt.submodules = replace(builder.submodules, **changes)
        return rebuilt
    if isinstance(builder, partial) and "submodules" in builder.keywords:
        keywords = {
            **builder.keywords,
            "submodules": replace(builder.keywords["submodules"], **changes),
        }
        return partial(builder.func, *builder.args, **keywords)
    raise TypeError(
        f"Inkling2 builder {builder!r} exposes no submodules on ModuleSpec or partial."
    )


def _builder_submodules(builder: Any) -> Any:
    if hasattr(builder, "submodules"):
        return builder.submodules
    if isinstance(builder, partial) and "submodules" in builder.keywords:
        return builder.keywords["submodules"]
    raise TypeError(
        f"Inkling2 builder {builder!r} exposes no submodules on ModuleSpec or partial."
    )


def _retarget_experts_builder(
    experts: Any,
    *,
    activation_func: Any,
    quant_cls: Any | None,
    quant_format: Inkling2QuantFormat,
) -> Any:
    updated = _replace_builder_submodules(experts, activation_func=activation_func)
    if quant_cls is None:
        return updated
    if isinstance(updated, partial):
        keywords = {**updated.keywords, "quant_format": quant_format}
        return partial(quant_cls, *updated.args, **keywords)
    rebuilt = copy(updated)
    rebuilt.module = quant_cls
    rebuilt.params = {
        **(getattr(rebuilt, "params", None) or {}),
        "quant_format": quant_format,
    }
    return rebuilt


def get_inkling2_decoder_block_spec(config: Any, vp_stage: int | None = None) -> Any:
    """Build the MCore ``TransformerBlockSubmodules`` for Inkling-2-Mini / Small."""
    from megatron.core.extensions.transformer_engine import TENorm
    from megatron.core.models.gpt.gpt_layer_specs import (
        get_gpt_decoder_block_spec,
        get_gpt_layer_with_transformer_engine_spec,
    )
    from megatron.core.transformer.spec_utils import ModuleSpec
    from megatron.core.transformer.transformer_layer import (
        TransformerLayerSubmodules,
        get_transformer_layer_offset,
    )

    from art.megatron.inkling2.attention import Inkling2SelfAttention
    from art.megatron.inkling2.layer import (
        Inkling2FinalNorm,
        Inkling2SiTUActivation,
        Inkling2TransformerLayer,
    )
    from art.megatron.inkling2.quant_experts import FrozenQuantTEGroupedMLP

    spec = require_inkling2_spec(config)
    use_quant = bool(
        getattr(config, "inkling2_quant_experts", inkling2_quant_experts_enabled())
    )

    block_spec = get_gpt_decoder_block_spec(
        config,
        use_transformer_engine=True,
        vp_stage=vp_stage,
    )
    block_spec.layer_norm = Inkling2FinalNorm

    layer_offset = get_transformer_layer_offset(config, vp_stage=vp_stage)
    num_local_layers = len(block_spec.layer_specs or ()) or int(config.num_layers)
    layer_specs = []
    for local_idx in range(num_local_layers):
        layer_idx = layer_offset + local_idx
        base_spec = get_gpt_layer_with_transformer_engine_spec(
            num_experts=config.num_moe_experts,
            moe_grouped_gemm=config.moe_grouped_gemm,
            qk_layernorm=False,
        )
        mlp_spec = base_spec.submodules.mlp
        experts_spec = _builder_submodules(mlp_spec).experts
        layer_fmt = spec.quant_format_for_layer(layer_idx)
        rebuilt_experts = _retarget_experts_builder(
            experts_spec,
            activation_func=Inkling2SiTUActivation,
            quant_cls=(
                FrozenQuantTEGroupedMLP
                if use_quant and layer_fmt in ("nvfp4", "mxfp8")
                else None
            ),
            quant_format=layer_fmt,
        )
        rebuilt_mlp = _replace_builder_submodules(mlp_spec, experts=rebuilt_experts)

        layer_specs.append(
            ModuleSpec(
                module=Inkling2TransformerLayer,
                submodules=TransformerLayerSubmodules(
                    input_layernorm=TENorm,
                    self_attention=ModuleSpec(module=Inkling2SelfAttention),
                    pre_mlp_layernorm=TENorm,
                    mlp=rebuilt_mlp,
                ),
            )
        )

    block_spec.layer_specs = layer_specs
    return block_spec


__all__ = [
    "INKLING2_ATTENTION_TARGETS",
    "INKLING2_DEFAULT_TARGET_MODULES",
    "INKLING2_IMAGE_PAD_ID",
    "INKLING2_LAYER_PREFIX",
    "INKLING2_QUANT_EXPERTS_ENV",
    "INKLING2_UNEMBED_KEY_PREFIX",
    "INKLING2_VISION_START_TOKEN_ID",
    "Inkling2LoopSpec",
    "Inkling2QuantFormat",
    "Inkling2TextSpec",
    "Inkling2VisitStep",
    "build_inkling2_context_parallel_profile",
    "get_inkling2_decoder_block_spec",
    "inkling2_expected_lora_params_per_rank",
    "inkling2_quant_experts_enabled",
    "inkling2_visit_schedule",
    "parse_inkling2_hf_quant_config",
    "parse_inkling2_text_spec",
    "require_inkling2_spec",
]
