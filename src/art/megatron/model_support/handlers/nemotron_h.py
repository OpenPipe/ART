from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from copy import copy
from functools import lru_cache
from importlib.machinery import ModuleSpec
from importlib.util import find_spec
import json
from pathlib import Path
import re
import sys
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, Sequence, cast
from unittest.mock import patch

import torch

from art.megatron.mamba.plan import build_mamba_execution_plan
from art.megatron.model_support.handlers.default_dense import (
    DefaultMoeHandler,
    _compile_workaround_flags_for_provider,
    _require_moe_experts,
)
from art.megatron.model_support.internal_padding import (
    pad_dim_right,
    round_up_to_multiple,
    trim_dim_right,
    zero_lora_padding,
)
from art.megatron.model_support.spec import (
    CompileWorkaroundConfig,
    ExpertPackedLoraGroup,
    ExpertPackedLoraSlot,
    LayerFamilyInstance,
    PrefixTreeModelStateContext,
)
from art.megatron.recurrent import parse_recurrent_prefix_tree

if TYPE_CHECKING:
    from art.megatron.lora import LoraLayout

_MOE_FFN_ALIGNMENT = 128
_LOGICAL_MOE_FFN_ATTR = "art_nemotron_h_logical_moe_ffn_hidden_size"
_ART_LORA_LAYER_PREFIX = "base_model.model.backbone.layers."
_TRANSFORMERS_LORA_LAYER_PREFIX = "base_model.model.model.layers."
_OMNI_LORA_LAYER_PREFIX = "base_model.model.language_model.model.layers."
_ART_LM_HEAD_PREFIX = "base_model.model.lm_head."
_OMNI_LM_HEAD_PREFIX = "base_model.model.language_model.lm_head."
_EXPERT_MAPPING_AXES = {
    "decoder.layers.*.mlp.experts.linear_fc1.weight*": 0,
    "decoder.layers.*.mlp.experts.linear_fc2.weight*": 1,
    "decoder.layers.*.mlp.experts.local_experts.*.linear_fc1.weight": 0,
    "decoder.layers.*.mlp.experts.local_experts.*.linear_fc2.weight": 1,
}
_FP32_MAMBA_PARAM_SUFFIXES = (".A_log", ".D")

_ART_COMPACT_EXPERT_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.mixer\.experts)\.(?P<storage>shared|stacked)\."
    r"(?P<proj>up_proj|down_proj)\.(?P<lora>lora_[AB])\.weight$"
)
_ART_PACKED_EXPERT_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.mixer\.experts)\.(?P<proj>up_proj|down_proj)\."
    r"(?P<lora>lora_[AB])\.weight$"
)
_ART_PER_EXPERT_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.mixer\.experts)\.(?P<expert>\d+)\."
    r"(?P<proj>up_proj|down_proj)\.(?P<lora>lora_[AB])\.weight$"
)
_VLLM_3D_EXPERT_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.mixer\.experts)\.(?P<proj>w1|w2|w3)\.(?P<lora>lora_[AB])\.weight$"
)

_NEMOTRON_SUPER_VL_TEXT_ONLY_BRIDGE_CLS: type[Any] | None = None


def _identity_lora_rmsnorm(*args: Any, **kwargs: Any) -> None:
    raise RuntimeError("identity-LoRA Mamba shim cannot execute model math")


def _identity_lora_model_context() -> AbstractContextManager[None]:
    if find_spec("mamba_ssm") is not None:
        return nullcontext()
    modules: dict[str, ModuleType] = {}
    for name in ("mamba_ssm", "mamba_ssm.ops", "mamba_ssm.ops.triton"):
        module = ModuleType(name)
        setattr(module, "__path__", [])
        module.__spec__ = ModuleSpec(name, loader=None, is_package=True)
        modules[name] = module
    layernorm = ModuleType("mamba_ssm.ops.triton.layernorm_gated")
    layernorm.__spec__ = ModuleSpec(layernorm.__name__, loader=None)
    setattr(layernorm, "rmsnorm_fn", _identity_lora_rmsnorm)
    modules[layernorm.__name__] = layernorm
    return patch.dict(sys.modules, modules)


def _extract_language_config(config: Any) -> Any:
    """Return the language sub-config (`llm_config` / `text_config`) when composite."""
    if isinstance(config, dict):
        return config.get("llm_config") or config.get("text_config") or config
    llm_cfg = getattr(config, "llm_config", None)
    if llm_cfg is not None:
        return llm_cfg
    text_cfg = getattr(config, "text_config", None)
    if text_cfg is not None:
        return text_cfg
    return config


def _configure_moe_padding(provider: Any) -> None:
    logical = int(
        getattr(
            provider,
            _LOGICAL_MOE_FFN_ATTR,
            getattr(provider, "moe_ffn_hidden_size", 0),
        )
        or 0
    )
    if logical <= 0:
        raise RuntimeError("Nemotron-H provider is missing moe_ffn_hidden_size")
    setattr(provider, _LOGICAL_MOE_FFN_ATTR, logical)
    provider.moe_ffn_hidden_size = round_up_to_multiple(logical, _MOE_FFN_ALIGNMENT)


def _padding_sizes_from_provider(provider: Any) -> tuple[int, int]:
    logical = int(getattr(provider, _LOGICAL_MOE_FFN_ATTR, 0) or 0)
    internal = int(getattr(provider, "moe_ffn_hidden_size", 0) or 0)
    if logical <= 0 or internal != round_up_to_multiple(logical, _MOE_FFN_ALIGNMENT):
        raise RuntimeError(f"Invalid Nemotron-H expert padding: {logical}->{internal}")
    return logical, internal


def _model_config(model_chunks: Sequence[Any]) -> Any | None:
    for chunk in model_chunks:
        config = getattr(chunk, "config", None)
        if config is None:
            config = getattr(getattr(chunk, "module", None), "config", None)
        if config is not None:
            return config
    return None


def _padding_sizes_from_hf_config(config: Any) -> tuple[int, int]:
    lang_config = _extract_language_config(config)
    logical = int(
        (
            lang_config.get("moe_intermediate_size", 0)
            if isinstance(lang_config, dict)
            else getattr(lang_config, "moe_intermediate_size", 0)
        )
        or 0
    )
    if logical <= 0:
        raise RuntimeError("Nemotron-H config is missing moe_intermediate_size")
    return logical, round_up_to_multiple(logical, _MOE_FFN_ALIGNMENT)


@lru_cache(maxsize=16)
def _adapter_base_metadata(base_model: str) -> tuple[int, int, int, str, str]:
    config_path = Path(base_model) / "config.json"
    if not config_path.exists():
        from huggingface_hub import hf_hub_download

        config_path = Path(hf_hub_download(base_model, "config.json"))
    source = json.loads(config_path.read_text(encoding="utf-8"))
    is_omni = bool(
        source.get("llm_config") is not None
        or source.get("model_type") == "nemotron_h_omni"
    )
    config = source.get("llm_config") or source.get("text_config") or source
    logical, internal = _padding_sizes_from_hf_config(config)
    experts = int(config.get("n_routed_experts", 0) or 0)
    if experts <= 0:
        raise RuntimeError("Nemotron-H config is missing n_routed_experts")
    if is_omni:
        layer_prefix = _OMNI_LORA_LAYER_PREFIX
        lm_head_prefix = _OMNI_LM_HEAD_PREFIX
    elif source.get("auto_map"):
        layer_prefix = _ART_LORA_LAYER_PREFIX
        lm_head_prefix = _ART_LM_HEAD_PREFIX
    else:
        layer_prefix = _TRANSFORMERS_LORA_LAYER_PREFIX
        lm_head_prefix = _ART_LM_HEAD_PREFIX
    return logical, internal, experts, layer_prefix, lm_head_prefix


def _resolve_adapter_metadata(
    adapter_config: dict[str, Any],
) -> tuple[int, int, int, str, str]:
    base_model = adapter_config.get("base_model_name_or_path")
    if not isinstance(base_model, str) or not base_model:
        raise RuntimeError(
            "Nemotron-H LoRA conversion requires base_model_name_or_path"
        )
    return _adapter_base_metadata(base_model)


def _to_vllm_key(key: str, *, layer_prefix: str, lm_head_prefix: str) -> str:
    if key.startswith(_ART_LORA_LAYER_PREFIX):
        return layer_prefix + key.removeprefix(_ART_LORA_LAYER_PREFIX)
    if key.startswith(_ART_LM_HEAD_PREFIX):
        return lm_head_prefix + key.removeprefix(_ART_LM_HEAD_PREFIX)
    return key


def _from_vllm_key(key: str, *, layer_prefix: str, lm_head_prefix: str) -> str:
    for candidate in (
        layer_prefix,
        _OMNI_LORA_LAYER_PREFIX,
        _TRANSFORMERS_LORA_LAYER_PREFIX,
    ):
        if candidate != _ART_LORA_LAYER_PREFIX and key.startswith(candidate):
            return _ART_LORA_LAYER_PREFIX + key.removeprefix(candidate)
    for candidate in (lm_head_prefix, _OMNI_LM_HEAD_PREFIX):
        if candidate != _ART_LM_HEAD_PREFIX and key.startswith(candidate):
            return _ART_LM_HEAD_PREFIX + key.removeprefix(candidate)
    return key


def _is_shared_outer_config(adapter_config: dict[str, Any]) -> bool:
    layout = adapter_config.get("art_lora_layout")
    if isinstance(layout, dict):
        return str(layout.get("expert", "")) == "shared_outer"
    return False


def _validate_expert_axis(
    tensor: torch.Tensor, *, key: str, experts: int, outer: bool
) -> None:
    # Only up.A and down.B can be shared across experts.
    if outer and (tensor.ndim == 2 or (tensor.ndim == 3 and tensor.shape[0] == 1)):
        return
    if tensor.ndim != 3 or tensor.shape[0] != experts:
        raise ValueError(
            f"{key}: expected all {experts} routed experts, got shape {tuple(tensor.shape)}"
        )


def _maybe_fold_shared_outer(
    tensor: torch.Tensor,
    *,
    shared_outer: bool,
) -> torch.Tensor:
    if tensor.ndim == 2:
        return tensor.unsqueeze(0).contiguous()
    if tensor.shape[0] <= 1:
        return tensor.contiguous()
    if torch.equal(tensor, tensor[:1].expand_as(tensor)):
        return tensor[:1].contiguous()
    if shared_outer:
        raise ValueError(
            "Cannot fold distinct Nemotron-H expert weights into a shared outer factor"
        )
    return tensor.contiguous()


def _trim_expert_intermediate(
    tensor: torch.Tensor,
    *,
    dim: int,
    logical: int | None,
    internal: int | None,
) -> torch.Tensor:
    if logical is None or internal is None or logical == internal:
        return tensor.contiguous()
    width = int(tensor.shape[dim])
    if width == logical:
        return tensor.contiguous()
    if width != internal:
        raise RuntimeError(
            f"Nemotron-H expert LoRA expected width {internal} or {logical}, got "
            f"{tuple(tensor.shape)} along dim {dim}"
        )
    return trim_dim_right(tensor, dim=dim, size=logical)


def _pad_expert_intermediate(
    tensor: torch.Tensor,
    *,
    dim: int,
    logical: int | None,
    internal: int | None,
) -> torch.Tensor:
    if logical is None or internal is None or logical == internal:
        return tensor.contiguous()
    width = int(tensor.shape[dim])
    if width == internal:
        return tensor.contiguous()
    if width != logical:
        raise RuntimeError(
            f"Nemotron-H expert LoRA expected width {logical} or {internal}, got "
            f"{tuple(tensor.shape)} along dim {dim}"
        )
    return pad_dim_right(tensor, dim=dim, size=internal)


_PACKED_EXPERT_LORA_SLOTS = tuple(
    ExpertPackedLoraSlot(
        source_projection=projection,
        source_lora=lora,
        output_suffix=f"{projection}.{lora}.weight",
        pack_layout="compact_expert_3d",
    )
    for projection in ("up_proj", "down_proj")
    for lora in ("lora_A", "lora_B")
)


# vLLM pads the unused w3 slot for non-gated MoE, but pack_moe still needs
# complete w1 and w2 factors for every routed expert.
_EXPERT_FACTORS = {
    (slot.source_projection, slot.source_lora) for slot in _PACKED_EXPERT_LORA_SLOTS
}
_EXPERT_ERROR = "Nemotron-H vLLM export requires both up_proj and down_proj with LoRA A and B factors"


def _unpack_packed_3d_or_2d(
    value: torch.Tensor,
    *,
    key: str,
    experts: int | None,
    rank: int | None,
    is_lora_a: bool,
) -> torch.Tensor:
    if value.ndim == 3:
        return value.contiguous()
    if value.ndim != 2:
        raise RuntimeError(
            f"Invalid packed Nemotron-H LoRA tensor {key}: {value.shape}"
        )
    inferred_experts = experts
    if inferred_experts is None and is_lora_a and rank and value.shape[0] % rank == 0:
        inferred_experts = int(value.shape[0]) // rank
    if not inferred_experts or value.shape[0] % inferred_experts != 0:
        raise RuntimeError(f"Invalid packed Nemotron-H LoRA tensor: {key}")
    return value.view(
        inferred_experts, value.shape[0] // inferred_experts, value.shape[1]
    ).contiguous()


def _nemotron_to_vllm_lora_tensors(
    tensors: dict[str, torch.Tensor],
    *,
    adapter_config: dict[str, Any],
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Export Nemotron-H / Nemotron-3.5 ART LoRA tensors to vLLM PEFT format.

    - For ``shared_outer`` adapters (or inputs already in compact ``shared_outer``
      or 3D ``w1``/``w2`` form), emits non-gated 3D ``w1``/``w2`` (NO ``w3``):
      - ``w1.lora_A``: ``[1, r, H_in]``
      - ``w1.lora_B``: ``[E, logical_inter, r]`` (trimmed ``1920 -> 1856`` on Lightning)
      - ``w2.lora_A``: ``[E, r, logical_inter]`` (trimmed ``1920 -> 1856`` on Lightning)
      - ``w2.lora_B``: ``[1, H_out, r]``
    - For default ``per_expert`` adapters (``shared_outer=False``), preserves
      standard 2D per-expert keys (``...experts.{e}.{up_proj,down_proj}.lora_{A,B}.weight``)
      with ``internal -> logical`` trimming so stock vLLM and Serverless Inference
      continue to load Nemotron-3-Nano and Nemotron-3.5-Lightning adapters unchanged.
    """
    logical, internal, experts, layer_prefix, lm_head_prefix = (
        _resolve_adapter_metadata(adapter_config)
    )
    shared_outer = _is_shared_outer_config(adapter_config)
    raw_rank = adapter_config.get("r")
    rank = int(raw_rank) if isinstance(raw_rank, int) and raw_rank > 0 else None

    transformed: dict[str, torch.Tensor] = {}
    used_keys: set[str] = set()
    emitted_3d = False

    # 1. Compact `shared_outer` ART keys: `.mixer.experts.{shared,stacked}.{up_proj,down_proj}.*`
    compact_groups: dict[str, dict[tuple[str, str, str], torch.Tensor]] = {}
    for key, tensor in tensors.items():
        match = _ART_COMPACT_EXPERT_KEY_RE.match(key)
        if match is not None:
            compact_groups.setdefault(match.group("prefix"), {})[
                (match.group("storage"), match.group("proj"), match.group("lora"))
            ] = tensor
            used_keys.add(key)

    for prefix, entries in compact_groups.items():
        if entries.keys() != {
            ("shared", "up_proj", "lora_A"),
            ("stacked", "up_proj", "lora_B"),
            ("stacked", "down_proj", "lora_A"),
            ("shared", "down_proj", "lora_B"),
        }:
            raise ValueError(f"{prefix}: {_EXPERT_ERROR}")
        for (storage, proj, factor), tensor in entries.items():
            _validate_expert_axis(
                tensor,
                key=f"{prefix}.{storage}.{proj}.{factor}",
                experts=experts,
                outer=storage == "shared",
            )
        vllm_prefix = _to_vllm_key(
            prefix, layer_prefix=layer_prefix, lm_head_prefix=lm_head_prefix
        )
        w1_a = _maybe_fold_shared_outer(
            entries[("shared", "up_proj", "lora_A")], shared_outer=True
        )
        w1_b = _trim_expert_intermediate(
            entries[("stacked", "up_proj", "lora_B")],
            dim=1,
            logical=logical,
            internal=internal,
        )
        w2_a = _trim_expert_intermediate(
            entries[("stacked", "down_proj", "lora_A")],
            dim=2,
            logical=logical,
            internal=internal,
        )
        w2_b = _maybe_fold_shared_outer(
            entries[("shared", "down_proj", "lora_B")], shared_outer=True
        )
        transformed[f"{vllm_prefix}.w1.lora_A.weight"] = w1_a
        transformed[f"{vllm_prefix}.w1.lora_B.weight"] = w1_b
        transformed[f"{vllm_prefix}.w2.lora_A.weight"] = w2_a
        transformed[f"{vllm_prefix}.w2.lora_B.weight"] = w2_b
        emitted_3d = True

    # 2. Packed expert keys from `expert_packed_lora_groups()` (`compact_expert_3d` or 2D `expert_rows`)
    packed_groups: dict[str, dict[tuple[str, str], torch.Tensor]] = {}
    for key, tensor in tensors.items():
        if key in used_keys:
            continue
        match = _ART_PACKED_EXPERT_KEY_RE.match(key)
        if match is not None:
            packed_groups.setdefault(match.group("prefix"), {})[
                (match.group("proj"), match.group("lora"))
            ] = tensor
            used_keys.add(key)

    for prefix, entries in packed_groups.items():
        if entries.keys() != _EXPERT_FACTORS:
            raise ValueError(f"{prefix}: {_EXPERT_ERROR}")
        vllm_prefix = _to_vllm_key(
            prefix, layer_prefix=layer_prefix, lm_head_prefix=lm_head_prefix
        )
        unpacked = {
            (proj, factor): _unpack_packed_3d_or_2d(
                tensor,
                key=f"{prefix}.{proj}.{factor}.weight",
                experts=experts,
                rank=rank,
                is_lora_a=factor == "lora_A",
            )
            for (proj, factor), tensor in entries.items()
        }
        outer = {("up_proj", "lora_A"), ("down_proj", "lora_B")}
        for (proj, factor), tensor in unpacked.items():
            _validate_expert_axis(
                tensor,
                key=f"{prefix}.{proj}.{factor}",
                experts=experts,
                outer=(proj, factor) in outer,
            )
        is_packed_shared_outer = shared_outer or (
            experts > 1
            and any(
                key in outer and tensor.shape[0] == 1
                for key, tensor in unpacked.items()
            )
        )
        for proj, slot in (("up_proj", "w1"), ("down_proj", "w2")):
            for factor in ("lora_A", "lora_B"):
                value = unpacked[proj, factor]
                if (proj, factor) not in outer:
                    value = _trim_expert_intermediate(
                        value,
                        dim=1 if proj == "up_proj" else 2,
                        logical=logical,
                        internal=internal,
                    )
                elif is_packed_shared_outer:
                    value = _maybe_fold_shared_outer(value, shared_outer=True)
                if is_packed_shared_outer:
                    transformed[f"{vllm_prefix}.{slot}.{factor}.weight"] = value
                    emitted_3d = True
                else:
                    for expert, matrix in enumerate(value.unbind(0)):
                        transformed[
                            f"{vllm_prefix}.{expert}.{proj}.{factor}.weight"
                        ] = matrix.contiguous()

    # 3. Per-expert ART keys: `.mixer.experts.{e}.{up_proj,down_proj}.lora_{A,B}.weight`
    per_expert: dict[str, dict[int, dict[tuple[str, str], torch.Tensor]]] = {}
    for key, tensor in tensors.items():
        if key in used_keys:
            continue
        match = _ART_PER_EXPERT_KEY_RE.match(key)
        if match is not None:
            per_expert.setdefault(match.group("prefix"), {}).setdefault(
                int(match.group("expert")), {}
            )[(match.group("proj"), match.group("lora"))] = tensor
            used_keys.add(key)

    for prefix, experts_map in per_expert.items():
        if experts_map.keys() != set(range(experts)):
            raise ValueError(f"{prefix}: expected all {experts} routed experts")
        for expert, factors in experts_map.items():
            if factors.keys() != _EXPERT_FACTORS:
                raise ValueError(f"{prefix}.{expert}: {_EXPERT_ERROR}")
        vllm_prefix = _to_vllm_key(
            prefix, layer_prefix=layer_prefix, lm_head_prefix=lm_head_prefix
        )
        if shared_outer:
            w1_a = _maybe_fold_shared_outer(
                torch.stack(
                    [experts_map[e][("up_proj", "lora_A")] for e in range(experts)],
                    dim=0,
                ),
                shared_outer=True,
            )
            w1_b = _trim_expert_intermediate(
                torch.stack(
                    [experts_map[e][("up_proj", "lora_B")] for e in range(experts)],
                    dim=0,
                ),
                dim=1,
                logical=logical,
                internal=internal,
            )
            w2_a = _trim_expert_intermediate(
                torch.stack(
                    [experts_map[e][("down_proj", "lora_A")] for e in range(experts)],
                    dim=0,
                ),
                dim=2,
                logical=logical,
                internal=internal,
            )
            w2_b = _maybe_fold_shared_outer(
                torch.stack(
                    [experts_map[e][("down_proj", "lora_B")] for e in range(experts)],
                    dim=0,
                ),
                shared_outer=True,
            )
            transformed[f"{vllm_prefix}.w1.lora_A.weight"] = w1_a
            transformed[f"{vllm_prefix}.w1.lora_B.weight"] = w1_b
            transformed[f"{vllm_prefix}.w2.lora_A.weight"] = w2_a
            transformed[f"{vllm_prefix}.w2.lora_B.weight"] = w2_b
            emitted_3d = True
        else:
            for expert, entries in experts_map.items():
                for (proj, lora_name), tensor in entries.items():
                    value = tensor
                    if proj == "up_proj" and lora_name == "lora_B":
                        value = _trim_expert_intermediate(
                            value, dim=0, logical=logical, internal=internal
                        )
                    elif proj == "down_proj" and lora_name == "lora_A":
                        value = _trim_expert_intermediate(
                            value, dim=-1, logical=logical, internal=internal
                        )
                    transformed[f"{vllm_prefix}.{expert}.{proj}.{lora_name}.weight"] = (
                        value
                    )

    # 4. Already-vLLM 3D `w1`/`w2` pass-through (trim padding + translate prefix)
    vllm_3d_groups: dict[str, dict[tuple[str, str], torch.Tensor]] = {}
    for key, tensor in tensors.items():
        if key in used_keys:
            continue
        match = _VLLM_3D_EXPERT_KEY_RE.match(key)
        if match is not None:
            proj = match.group("proj")
            if proj == "w3":
                raise ValueError(
                    f"Nemotron-H non-gated MoE does not support w3 expert LoRA: {key}"
                )
            vllm_3d_groups.setdefault(match.group("prefix"), {})[
                (proj, match.group("lora"))
            ] = tensor
            used_keys.add(key)

    for prefix, entries in vllm_3d_groups.items():
        if entries.keys() != {
            ("w1", "lora_A"),
            ("w1", "lora_B"),
            ("w2", "lora_A"),
            ("w2", "lora_B"),
        }:
            raise ValueError(f"{prefix}: {_EXPERT_ERROR}")
        for (proj, factor), tensor in entries.items():
            _validate_expert_axis(
                tensor,
                key=f"{prefix}.{proj}.{factor}",
                experts=experts,
                outer=(proj, factor) in {("w1", "lora_A"), ("w2", "lora_B")},
            )
        art_prefix = _from_vllm_key(
            prefix, layer_prefix=layer_prefix, lm_head_prefix=lm_head_prefix
        )
        vllm_prefix = _to_vllm_key(
            art_prefix, layer_prefix=layer_prefix, lm_head_prefix=lm_head_prefix
        )
        transformed[f"{vllm_prefix}.w1.lora_A.weight"] = _maybe_fold_shared_outer(
            entries[("w1", "lora_A")], shared_outer=shared_outer
        )
        transformed[f"{vllm_prefix}.w1.lora_B.weight"] = _trim_expert_intermediate(
            entries[("w1", "lora_B")], dim=1, logical=logical, internal=internal
        )
        transformed[f"{vllm_prefix}.w2.lora_A.weight"] = _trim_expert_intermediate(
            entries[("w2", "lora_A")], dim=2, logical=logical, internal=internal
        )
        transformed[f"{vllm_prefix}.w2.lora_B.weight"] = _maybe_fold_shared_outer(
            entries[("w2", "lora_B")], shared_outer=shared_outer
        )
        emitted_3d = True

    # 5. All non-expert projections (`q/k/v/o_proj`, `in/out_proj`, `shared_experts.*`,
    #    `fc{1,2}_latent_proj`, `lm_head`) pass through with prefix translation.
    for key, tensor in tensors.items():
        if key in used_keys:
            continue
        vllm_key = _to_vllm_key(
            key, layer_prefix=layer_prefix, lm_head_prefix=lm_head_prefix
        )
        if vllm_key in transformed:
            raise RuntimeError(
                f"Duplicate Nemotron-H LoRA tensor after vLLM export: {vllm_key}"
            )
        transformed[vllm_key] = tensor

    vllm_config = dict(adapter_config)
    if emitted_3d:
        raw_targets = list(vllm_config.get("target_modules") or [])
        if "experts" not in raw_targets:
            raw_targets.append("experts")
        vllm_config["target_modules"] = raw_targets
    return transformed, vllm_config


def _nemotron_from_vllm_lora_tensors(
    tensors: dict[str, torch.Tensor],
    *,
    adapter_config: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Import vLLM 3D `w1`/`w2`, compact `shared_outer`, or per-expert LoRA tensors into ART."""
    logical, internal, _experts, layer_prefix, lm_head_prefix = (
        _resolve_adapter_metadata(adapter_config)
    )

    transformed: dict[str, torch.Tensor] = {}
    used_keys: set[str] = set()

    # 1. vLLM 3D `w1`/`w2` keys -> ART per-expert padded keys
    expert_3d_groups: dict[str, dict[tuple[str, str], torch.Tensor]] = {}
    for key, tensor in tensors.items():
        match = _VLLM_3D_EXPERT_KEY_RE.match(key)
        if match is not None:
            proj = match.group("proj")
            if proj == "w3":
                raise ValueError(
                    f"Nemotron-H non-gated MoE does not support w3 expert LoRA: {key}"
                )
            expert_3d_groups.setdefault(match.group("prefix"), {})[
                (proj, match.group("lora"))
            ] = tensor
            used_keys.add(key)

    for prefix, entries in expert_3d_groups.items():
        art_prefix = _from_vllm_key(
            prefix, layer_prefix=layer_prefix, lm_head_prefix=lm_head_prefix
        )
        w1_a = entries[("w1", "lora_A")]
        w1_b = _pad_expert_intermediate(
            entries[("w1", "lora_B")], dim=1, logical=logical, internal=internal
        )
        w2_a = _pad_expert_intermediate(
            entries[("w2", "lora_A")], dim=2, logical=logical, internal=internal
        )
        w2_b = entries[("w2", "lora_B")]
        num_experts = max(
            int(w1_a.shape[0]),
            int(w1_b.shape[0]),
            int(w2_a.shape[0]),
            int(w2_b.shape[0]),
        )
        shared_w1_a = w1_a[0].contiguous() if int(w1_a.shape[0]) == 1 else None
        shared_w1_b = w1_b[0].contiguous() if int(w1_b.shape[0]) == 1 else None
        shared_w2_a = w2_a[0].contiguous() if int(w2_a.shape[0]) == 1 else None
        shared_w2_b = w2_b[0].contiguous() if int(w2_b.shape[0]) == 1 else None
        for expert in range(num_experts):
            transformed[f"{art_prefix}.{expert}.up_proj.lora_A.weight"] = (
                shared_w1_a if shared_w1_a is not None else w1_a[expert].contiguous()
            )
            transformed[f"{art_prefix}.{expert}.up_proj.lora_B.weight"] = (
                shared_w1_b if shared_w1_b is not None else w1_b[expert].contiguous()
            )
            transformed[f"{art_prefix}.{expert}.down_proj.lora_A.weight"] = (
                shared_w2_a if shared_w2_a is not None else w2_a[expert].contiguous()
            )
            transformed[f"{art_prefix}.{expert}.down_proj.lora_B.weight"] = (
                shared_w2_b if shared_w2_b is not None else w2_b[expert].contiguous()
            )

    # 2. Compact `shared_outer` ART keys -> ART per-expert padded keys
    compact_groups: dict[str, dict[tuple[str, str, str], torch.Tensor]] = {}
    for key, tensor in tensors.items():
        if key in used_keys:
            continue
        match = _ART_COMPACT_EXPERT_KEY_RE.match(key)
        if match is not None:
            compact_groups.setdefault(match.group("prefix"), {})[
                (match.group("storage"), match.group("proj"), match.group("lora"))
            ] = tensor
            used_keys.add(key)

    for prefix, entries in compact_groups.items():
        art_prefix = _from_vllm_key(
            prefix, layer_prefix=layer_prefix, lm_head_prefix=lm_head_prefix
        )
        up_a = entries[("shared", "up_proj", "lora_A")]
        if up_a.ndim == 3 and up_a.shape[0] == 1:
            up_a = up_a[0]
        up_a_shared = up_a.contiguous()
        up_b = _pad_expert_intermediate(
            entries[("stacked", "up_proj", "lora_B")],
            dim=1,
            logical=logical,
            internal=internal,
        )
        down_a = _pad_expert_intermediate(
            entries[("stacked", "down_proj", "lora_A")],
            dim=2,
            logical=logical,
            internal=internal,
        )
        down_b = entries[("shared", "down_proj", "lora_B")]
        if down_b.ndim == 3 and down_b.shape[0] == 1:
            down_b = down_b[0]
        down_b_shared = down_b.contiguous()
        num_experts = int(up_b.shape[0])
        for expert in range(num_experts):
            transformed[f"{art_prefix}.{expert}.up_proj.lora_A.weight"] = up_a_shared
            transformed[f"{art_prefix}.{expert}.up_proj.lora_B.weight"] = up_b[
                expert
            ].contiguous()
            transformed[f"{art_prefix}.{expert}.down_proj.lora_A.weight"] = down_a[
                expert
            ].contiguous()
            transformed[f"{art_prefix}.{expert}.down_proj.lora_B.weight"] = (
                down_b_shared
            )

    # 3. Remaining keys (per-expert or dense/mamba/shared/latent/lm_head)
    for key, tensor in tensors.items():
        if key in used_keys:
            continue
        art_key = _from_vllm_key(
            key, layer_prefix=layer_prefix, lm_head_prefix=lm_head_prefix
        )
        value = tensor
        if ".mixer.experts." in art_key:
            if art_key.endswith(".up_proj.lora_B.weight"):
                value = _pad_expert_intermediate(
                    value, dim=0, logical=logical, internal=internal
                )
            elif art_key.endswith(".down_proj.lora_A.weight"):
                value = _pad_expert_intermediate(
                    value, dim=-1, logical=logical, internal=internal
                )
        if art_key in transformed:
            raise RuntimeError(
                f"Duplicate Nemotron-H LoRA tensor after vLLM import: {art_key}"
            )
        transformed[art_key] = value
    return transformed


def _model_bridge_hf_config(model_bridge: Any) -> Any:
    config = getattr(model_bridge, "hf_config", None)
    if config is None:
        config = getattr(getattr(model_bridge, "hf_pretrained", None), "config", None)
    if config is None:
        raise RuntimeError("Nemotron-H Bridge is missing its HF config")
    return config


def _build_fp32_column_parallel_mapping_class() -> type[Any]:
    from megatron.bridge.models.conversion.param_mapping import ColumnParallelMapping

    class Fp32ColumnParallelMapping(ColumnParallelMapping):
        """Promote BF16 Mamba ``A_log`` / ``D`` checkpoint weights to FP32 before TP scatter."""

        tp_rank0_only_hf_read = True

        def hf_to_megatron(self, hf_weights: Any, megatron_module: Any) -> Any:
            if (
                isinstance(hf_weights, torch.Tensor)
                and hf_weights.dtype != torch.float32
            ):
                hf_weights = hf_weights.to(dtype=torch.float32)
            return super().hf_to_megatron(hf_weights, megatron_module)

    return Fp32ColumnParallelMapping


def _padded_mapping_registry(
    upstream: Any,
    *,
    logical: int,
    internal: int,
) -> Any:
    from megatron.bridge.models.conversion.mapping_registry import (
        MegatronMappingRegistry,
    )
    from megatron.bridge.models.conversion.param_mapping import (
        AutoMapping,
        ColumnParallelMapping,
    )

    fp32_col_cls = _build_fp32_column_parallel_mapping_class()

    if logical == internal:
        # Zero padding required (e.g. Super-VL 2688 % 128 == 0): avoid wrapping
        # 40,960 expert AutoMappings; only ensure A_log/D promote BF16 -> FP32.
        mappings = []
        for mapping in upstream.mappings:
            name = str(getattr(mapping, "megatron_param", ""))
            if (
                isinstance(mapping, ColumnParallelMapping)
                and not isinstance(mapping, fp32_col_cls)
                and name.endswith(_FP32_MAMBA_PARAM_SUFFIXES)
            ):
                mappings.append(
                    fp32_col_cls(
                        megatron_param=name,
                        hf_param=cast(str, mapping.hf_param),
                    )
                )
            else:
                mappings.append(mapping)
        return MegatronMappingRegistry(*mappings)

    class PaddedExpertMapping(AutoMapping):
        def __init__(
            self,
            megatron_param: str,
            hf_param: str,
            axis: int,
            permute_dims: tuple[int, ...] | None = None,
        ) -> None:
            super().__init__(megatron_param, hf_param, permute_dims)
            self.axis = axis

        def resolve(self, captures: tuple[str, ...]) -> Any:
            megatron_param, hf_param = self._resolve_names(captures)
            return type(self)(
                megatron_param,
                cast(str, hf_param),
                self.axis,
                self.permute_dims,
            )

        def hf_to_megatron(self, hf_weights: torch.Tensor, megatron_module: Any):
            if int(hf_weights.shape[self.axis]) != logical:
                raise RuntimeError(
                    f"{self.hf_param}: expected expert width {logical}, got "
                    f"{tuple(hf_weights.shape)}"
                )
            return super().hf_to_megatron(
                pad_dim_right(hf_weights, dim=self.axis, size=internal),
                megatron_module,
            )

        def megatron_to_hf(self, megatron_weights: Any, megatron_module: Any):
            converted = super().megatron_to_hf(megatron_weights, megatron_module)
            return {
                key: trim_dim_right(value, dim=self.axis, size=logical)
                for key, value in converted.items()
            }

    mappings = []
    found = set()
    for mapping in upstream.mappings:
        name = str(getattr(mapping, "megatron_param", ""))
        axis = _EXPERT_MAPPING_AXES.get(name)
        if axis is None:
            if (
                isinstance(mapping, ColumnParallelMapping)
                and not isinstance(mapping, fp32_col_cls)
                and name.endswith(_FP32_MAMBA_PARAM_SUFFIXES)
            ):
                mappings.append(
                    fp32_col_cls(
                        megatron_param=name,
                        hf_param=cast(str, mapping.hf_param),
                    )
                )
            else:
                mappings.append(mapping)
            continue
        mappings.append(
            PaddedExpertMapping(
                name,
                cast(str, mapping.hf_param),
                axis,
                getattr(mapping, "permute_dims", None),
            )
        )
        found.add(name)
    if found != set(_EXPERT_MAPPING_AXES):
        raise RuntimeError(f"Nemotron-H expert mappings changed: {sorted(found)}")
    return MegatronMappingRegistry(*mappings)


def _patch_bridge_padding(model_bridge: Any) -> None:
    bridge_type = type(model_bridge)
    mapping_registry = bridge_type.mapping_registry
    if not getattr(mapping_registry, "_art_nemotron_h_padding", False):

        def padded_mapping_registry(self: Any) -> Any:
            logical, internal = _padding_sizes_from_hf_config(
                _model_bridge_hf_config(self)
            )
            return _padded_mapping_registry(
                mapping_registry(self), logical=logical, internal=internal
            )

        setattr(padded_mapping_registry, "_art_nemotron_h_padding", True)
        bridge_type.mapping_registry = padded_mapping_registry

    config_export = bridge_type.megatron_to_hf_config
    if not getattr(config_export, "_art_nemotron_h_padding", False):

        def padded_config_export(cls: type[Any], provider: Any) -> dict[str, Any]:
            del cls
            config = dict(config_export(provider))
            config["moe_intermediate_size"] = int(
                getattr(provider, _LOGICAL_MOE_FFN_ATTR)
            )
            return config

        setattr(padded_config_export, "_art_nemotron_h_padding", True)
        bridge_type.megatron_to_hf_config = classmethod(padded_config_export)


def _prefix_nemotron_h_mapping(
    mapping: Any,
    *,
    hf_prefix: str,
    fp32_col_cls: type[Any],
) -> Any | None:
    """Re-root a ``NemotronHBridge`` param mapping under ``hf_prefix`` (dropping MTP)."""
    from megatron.bridge.models.conversion.param_mapping import (
        AutoMapping,
        ColumnParallelMapping,
        MambaConv1dMapping,
        MambaInProjMapping,
        QKVMapping,
        RowParallelMapping,
    )

    megatron_param = str(getattr(mapping, "megatron_param", ""))
    if megatron_param.startswith("mtp."):
        return None
    if isinstance(mapping, QKVMapping):
        hf_dict = cast(dict[str, str], mapping.hf_param)
        return QKVMapping(
            megatron_param=megatron_param,
            q=f"{hf_prefix}{hf_dict['q']}",
            k=f"{hf_prefix}{hf_dict['k']}",
            v=f"{hf_prefix}{hf_dict['v']}",
        )
    hf_param = f"{hf_prefix}{cast(str, mapping.hf_param)}"
    if isinstance(mapping, ColumnParallelMapping):
        if megatron_param.endswith(_FP32_MAMBA_PARAM_SUFFIXES):
            return fp32_col_cls(megatron_param=megatron_param, hf_param=hf_param)
        return ColumnParallelMapping(megatron_param=megatron_param, hf_param=hf_param)
    if isinstance(mapping, RowParallelMapping):
        return RowParallelMapping(megatron_param=megatron_param, hf_param=hf_param)
    if isinstance(mapping, MambaInProjMapping):
        return MambaInProjMapping(megatron_param=megatron_param, hf_param=hf_param)
    if isinstance(mapping, MambaConv1dMapping):
        return MambaConv1dMapping(megatron_param=megatron_param, hf_param=hf_param)
    if isinstance(mapping, AutoMapping):
        return AutoMapping(
            megatron_param=megatron_param,
            hf_param=hf_param,
            permute_dims=getattr(mapping, "permute_dims", None),
        )
    raise TypeError(
        f"Unsupported NemotronHBridge mapping type for Super-VL text-only bridge: "
        f"{type(mapping).__name__}"
    )


def ensure_nemotron_super_vl_text_only_bridge_registered() -> type[Any]:
    """Register text-only ``HybridModel`` bridge for ``NemotronH_Omni_Reasoning_V3``.

    Maps ``language_model.backbone.*`` -> ``backbone.*`` and
    ``language_model.lm_head.weight`` -> ``lm_head.weight`` while skipping
    ``vision_model.*``, ``mlp1.*``, ``vision_projector.*``, and
    ``language_model.mtp.*``, and promoting BF16 ``A_log`` / ``D`` weights to
    FP32 on load. Preserves ``hf_pretrained.config`` (including ``vision_config``)
    unmutated so ``load_vision_sidecar_for_runtime`` loads the frozen C-RADIO
    sidecar cleanly.
    """
    global _NEMOTRON_SUPER_VL_TEXT_ONLY_BRIDGE_CLS
    if _NEMOTRON_SUPER_VL_TEXT_ONLY_BRIDGE_CLS is not None:
        return _NEMOTRON_SUPER_VL_TEXT_ONLY_BRIDGE_CLS

    from megatron.bridge.models.conversion.mapping_registry import (
        MegatronMappingRegistry,
    )
    from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
    from megatron.bridge.models.hybrid.hybrid_provider import HybridModelProvider
    from megatron.bridge.models.nemotronh.nemotron_h_bridge import NemotronHBridge
    from megatron.core.models.hybrid.hybrid_model import HybridModel

    # Import Megatron-Bridge's built-in Nemotron-Omni bridge first so our
    # text-only HybridModel registration cleanly overrides it instead of racing
    # with later bridge discovery.
    try:
        import megatron.bridge.models.nemotron_omni.nemotron_omni_bridge  # noqa: F401
    except ImportError:
        pass

    fp32_col_cls = _build_fp32_column_parallel_mapping_class()

    @MegatronModelBridge.register_bridge(
        source="NemotronH_Omni_Reasoning_V3",
        target=HybridModel,
        provider=HybridModelProvider,
        model_type="nemotron_h_omni",
    )
    class _ArtNemotron35SuperVLTextOnlyBridge(NemotronHBridge):
        def _llm_config(self, hf_config: Any) -> Any:
            lang = _extract_language_config(hf_config)
            if isinstance(lang, dict):
                lang = SimpleNamespace(**lang)
            else:
                lang = copy(lang)
            if (
                getattr(lang, "dtype", None) is None
                and getattr(lang, "torch_dtype", None) is None
            ):
                outer_dtype = getattr(hf_config, "dtype", None) or getattr(
                    hf_config, "torch_dtype", None
                )
                if outer_dtype is not None:
                    setattr(lang, "dtype", outer_dtype)
            # Drop MTP so the text-only HybridModel never allocates or maps MTP weights.
            setattr(lang, "num_nextn_predict_layers", 0)
            if hasattr(lang, "mtp_layers_block_type"):
                setattr(lang, "mtp_layers_block_type", [])
            mtp_prop = getattr(type(lang), "mtp_hybrid_override_pattern", None)
            if hasattr(lang, "mtp_hybrid_override_pattern") and (
                not isinstance(mtp_prop, property) or mtp_prop.fset is not None
            ):
                setattr(lang, "mtp_hybrid_override_pattern", None)
            return lang

        def provider_bridge(self, hf_pretrained: Any) -> Any:
            llm_pretrained = copy(hf_pretrained)
            llm_pretrained.config = self._llm_config(hf_pretrained.config)
            provider = super().provider_bridge(llm_pretrained)
            provider.mtp_num_layers = None
            provider.mtp_hybrid_override_pattern = None
            provider.mtp_loss_scaling_factor = None
            if getattr(provider, "moe_latent_size", None):
                provider.moe_shared_expert_overlap = False
            return provider

        def mapping_registry(self) -> Any:
            proxy = copy(self)
            proxy.hf_config = self._llm_config(_model_bridge_hf_config(self))
            base_registry = NemotronHBridge.mapping_registry(proxy)
            hf_prefix = "language_model."
            hf_state = getattr(getattr(self, "hf_pretrained", None), "state", None)
            state_source = getattr(hf_state, "source", None)
            has_singular_embedding = False
            if state_source is not None:
                hf_keys = set(state_source.get_all_keys())
                has_singular_embedding = (
                    f"{hf_prefix}backbone.embeddings.weight" not in hf_keys
                    and f"{hf_prefix}backbone.embedding.weight" in hf_keys
                )
            mappings = []
            for mapping in base_registry.mappings:
                prefixed = _prefix_nemotron_h_mapping(
                    mapping,
                    hf_prefix=hf_prefix,
                    fp32_col_cls=fp32_col_cls,
                )
                if prefixed is None:
                    continue
                if (
                    has_singular_embedding
                    and str(getattr(prefixed, "megatron_param", ""))
                    == "embedding.word_embeddings.weight"
                ):
                    from megatron.bridge.models.conversion.param_mapping import (
                        AutoMapping,
                    )

                    prefixed = AutoMapping(
                        megatron_param="embedding.word_embeddings.weight",
                        hf_param=f"{hf_prefix}backbone.embedding.weight",
                    )
                mappings.append(prefixed)
            return MegatronMappingRegistry(*mappings)

    _NEMOTRON_SUPER_VL_TEXT_ONLY_BRIDGE_CLS = _ArtNemotron35SuperVLTextOnlyBridge
    return _ArtNemotron35SuperVLTextOnlyBridge


def _zero_padded_tensor(
    parameter: torch.nn.Parameter,
    *,
    dim: int,
    start: int,
    end: int,
    grads: bool,
    params: bool,
) -> None:
    tensors = [parameter.data] if params else []
    if grads:
        for value in (parameter.grad, getattr(parameter, "main_grad", None)):
            local = getattr(value, "_local_tensor", None)
            tensor = value if torch.is_tensor(value) else local
            if torch.is_tensor(tensor):
                tensors.append(tensor)
    dim %= parameter.ndim
    for tensor in tensors:
        tensor.narrow(dim, start, end - start).zero_()


def _zero_expert_padding(
    model_chunks: Sequence[Any],
    *,
    grads: bool,
    params: bool,
) -> None:
    config = _model_config(model_chunks)
    if config is None:
        return
    logical, internal = _padding_sizes_from_provider(config)
    if logical == internal:
        return

    from megatron.core.transformer.moe.experts import TEGroupedMLP

    from art.megatron import lora

    etp_size = lora._get_shard_world_size("expert_tp")
    etp_rank = lora._get_shard_rank("expert_tp")
    if internal % etp_size:
        raise RuntimeError(
            f"Padded expert width {internal} does not divide ETP{etp_size}"
        )
    local_size = internal // etp_size
    shard_start = etp_rank * local_size
    start = max(logical, shard_start) - shard_start
    end = min(internal, shard_start + local_size) - shard_start

    with torch.no_grad():
        for chunk in model_chunks:
            for module in chunk.modules():
                if isinstance(module, TEGroupedMLP):
                    fc1 = getattr(module.linear_fc1, "linear_fc1", module.linear_fc1)
                    fc2 = getattr(module.linear_fc2, "linear_fc2", module.linear_fc2)
                    for linear, dim in ((fc1, 0), (fc2, 1)):
                        for expert in range(module.num_local_experts):
                            parameter = getattr(linear, f"weight{expert}")
                            if end > start:
                                _zero_padded_tensor(
                                    parameter,
                                    dim=dim,
                                    start=start,
                                    end=end,
                                    grads=grads,
                                    params=params,
                                )
                if not isinstance(module, lora.LoRA):
                    continue
                prefix = module.adapter_model_prefix
                if ".mixer.experts." not in prefix:
                    continue
                if prefix.endswith(".up_proj"):
                    parameter, dim = module.B_T, -1
                elif prefix.endswith(".down_proj"):
                    parameter, dim = module.A_T, -2
                else:
                    continue
                zero_lora_padding(
                    parameter,
                    dim=dim,
                    logical=logical,
                    internal=internal,
                    components=(internal,),
                    grads=grads,
                    params=params,
                )


def _canonicalize_loaded_lora_state(
    state: dict[str, Any],
    model_chunks: Sequence[Any],
) -> dict[str, Any]:
    config = _model_config(model_chunks)
    if config is None:
        return state
    logical, internal = _padding_sizes_from_provider(config)
    if logical == internal:
        return state
    result = dict(state)
    for key, value in state.items():
        if not torch.is_tensor(value) or ".mixer.experts." not in key:
            continue
        if key.endswith(".up_proj.lora_B.weight"):
            dim = 1 if value.ndim == 3 else 0
        elif key.endswith(".down_proj.lora_A.weight"):
            dim = -1
        else:
            continue
        if value.shape[dim] != internal:
            raise RuntimeError(
                f"{key}: expected padded expert width {internal}, got {tuple(value.shape)}"
            )
        result[key] = value.clone()
        result[key].narrow(dim, logical, internal - logical).zero_()
    return result


def _check_mixed_precision(model_chunks: Sequence[Any], *, mark: bool) -> None:
    from megatron.core.ssm.mamba_mixer import MambaMixer
    from megatron.core.transformer.moe.router import TopKRouter

    modules = {
        id(module): module for chunk in model_chunks for module in chunk.modules()
    }.values()
    mixer_count = router_count = 0
    for module in modules:
        if isinstance(module, MambaMixer):
            mixer_count += 1
            observed = tuple(
                getattr(module, name).dtype for name in ("A_log", "D", "dt_bias")
            )
            expected = (torch.float32, torch.float32, module.config.params_dtype)
            if observed != expected:
                raise RuntimeError(f"Nemotron-H Mamba dtypes changed: {observed}")
            if mark:
                module._keep_fp32_parameters = ("A_log", "D")
            if getattr(module, "_keep_fp32_parameters", None) != ("A_log", "D"):
                raise RuntimeError("Nemotron-H Mamba FP32 markers changed")
        elif isinstance(module, TopKRouter) and module.enable_expert_bias:
            router_count += 1
            expert_bias = module._buffers.get("expert_bias")
            if (
                not isinstance(expert_bias, torch.Tensor)
                or expert_bias.dtype != torch.float32
            ):
                raise RuntimeError("Nemotron-H router expert bias must be FP32")
            if mark:
                module._keep_fp32_buffers = ("expert_bias",)
            if getattr(module, "_keep_fp32_buffers", None) != ("expert_bias",):
                raise RuntimeError("Nemotron-H router FP32 marker changed")
    if not mixer_count:
        raise RuntimeError("Nemotron-H mixed-precision topology changed")


def apply_nemotron_lm_head_lora(
    model_chunks: Sequence[Any],
    *,
    rank: int,
    alpha: int,
    lora_layout: LoraLayout | None = None,
) -> None:
    """Attach `base_model.model.lm_head` LoRA on `output_layer` with selective_lm_head safety."""
    from megatron.core.tensor_parallel.mappings import (
        copy_to_tensor_model_parallel_region,
        gather_from_sequence_parallel_region,
    )
    from megatron.core.utils import get_pg_size

    from art.megatron.lora import build_lm_head_lora
    from art.megatron.training.model_chunks import unwrap_language_model

    for chunk in model_chunks:
        lang_model = unwrap_language_model(chunk)
        output_layer = getattr(lang_model, "output_layer", None)
        if output_layer is None:
            continue
        if hasattr(output_layer, "_stark_unembed") or hasattr(
            output_layer, "lm_head_lora"
        ):
            continue
        lm_head_lora = build_lm_head_lora(
            output_layer,
            rank=rank,
            alpha=alpha,
            lora_layout=lora_layout,
        )
        if lm_head_lora is None:
            continue
        tp_group = getattr(output_layer, "tp_group", None)
        tp_size = get_pg_size(tp_group) if tp_group is not None else 1
        output_layer.lm_head_lora = lm_head_lora

        def _hook(
            module: Any,
            args: tuple[Any, ...],
            result: Any,
            _tp_group: Any = tp_group,
            _tp_size: int = tp_size,
        ) -> Any:
            lora_mod = getattr(module, "lm_head_lora", None)
            if lora_mod is None or not args:
                return result
            inp = args[0]
            if _tp_size > 1 and _tp_group is not None:
                if bool(getattr(module, "sequence_parallel", False)):
                    inp = gather_from_sequence_parallel_region(inp, group=_tp_group)
                elif not bool(getattr(module, "disable_grad_reduce", False)):
                    inp = copy_to_tensor_model_parallel_region(inp, group=_tp_group)
            delta = lora_mod(inp)
            if isinstance(result, tuple):
                logits, bias = result
                return logits + delta.to(dtype=logits.dtype), bias
            return result + delta.to(dtype=result.dtype)

        output_layer.register_forward_hook(_hook)


def _is_nemotron_h_bridge(model_bridge: Any) -> bool:
    return any(
        base.__name__ == "NemotronHBridge" for base in type(model_bridge).__mro__
    )


class NemotronHHandler(DefaultMoeHandler):
    key = "nemotron_h_moe"
    has_recurrent_layers = True
    cp_supported = True
    supports_lora_layout = True
    native_vllm_lora_status = "validated"
    # Nemotron-3-Nano and Nemotron-3.5-Super-VL ship modeling code with the
    # checkpoint, and identity-LoRA / bridge config loading depend on it.
    trust_remote_code = True

    def identity_lora_model_config(self, base_config: Any) -> Any:
        model_config = copy(_extract_language_config(base_config))
        model_config.model_type = "art_nemotron_h_identity_lora"
        return model_config

    def identity_lora_model_context(self) -> AbstractContextManager[None]:
        return _identity_lora_model_context()

    def _identity_lora_parameter_suffixes(
        self, target_modules: list[str]
    ) -> tuple[str, ...]:
        suffixes = list(super()._identity_lora_parameter_suffixes(target_modules))
        targets = set(target_modules)
        if "in_proj" in targets:
            suffixes.append("mixer.in_proj.weight")
        if "out_proj" in targets:
            suffixes.append("mixer.out_proj.weight")
        if "fc1_latent_proj" in targets:
            suffixes.append("mixer.fc1_latent_proj.weight")
        if "fc2_latent_proj" in targets:
            suffixes.append("mixer.fc2_latent_proj.weight")
        if "lm_head" in targets:
            suffixes.append("lm_head.weight")
        return tuple(dict.fromkeys(suffixes))

    def patch_bridge(self, bridge: Any) -> None:
        model_bridge = getattr(bridge, "_model_bridge", None)
        if not _is_nemotron_h_bridge(model_bridge):
            raise TypeError(
                "Nemotron-H requires Megatron Bridge's NemotronHBridge (or subclass), got "
                f"{type(model_bridge).__name__}"
            )
        _patch_bridge_padding(model_bridge)

    def configure_provider_for_runtime(self, provider: Any) -> None:
        if type(provider).__name__ != "HybridModelProvider":
            raise TypeError(
                f"Nemotron-H requires HybridModelProvider, got {type(provider).__name__}"
            )
        if getattr(provider, "virtual_pipeline_model_parallel_size", None) is not None:
            raise ValueError("Nemotron-H does not support virtual pipeline parallelism")
        provider.mtp_num_layers = None
        provider.mtp_hybrid_override_pattern = None
        provider.mtp_loss_scaling_factor = None
        # Router bias belongs to the frozen base model, not the exported LoRA.
        provider.moe_router_bias_update_rate = 0.0
        if getattr(provider, "moe_latent_size", None):
            provider.moe_shared_expert_overlap = False
        _configure_moe_padding(provider)
        provider.use_mamba_mem_eff_path = True

    def compile_workaround_config(self, provider: Any) -> CompileWorkaroundConfig:
        return CompileWorkaroundConfig(
            flags=_compile_workaround_flags_for_provider(
                provider, ("te_triton_permute_with_mask_map",)
            )
        )

    def install_preprocess_patch(self, model_chunks: Sequence[Any]) -> None:
        from art.megatron.mamba.runtime import install_mamba_prefix_tree_hooks

        install_mamba_prefix_tree_hooks(model_chunks)

    def prepare_model_for_mixed_precision(self, model_chunks: Sequence[Any]) -> None:
        _check_mixed_precision(model_chunks, mark=True)

    def validate_model_mixed_precision(self, model_chunks: Sequence[Any]) -> None:
        _check_mixed_precision(model_chunks, mark=False)

    def apply_lora_adapters(
        self,
        model_chunks: Sequence[Any],
        provider: Any,
        *,
        target_modules: list[str],
        rank: int,
        alpha: int,
        lora_layout: LoraLayout | None = None,
    ) -> None:
        # "experts" selects both routed projections regardless of layout.
        targets = set(target_modules)
        if "experts" not in targets and ("up_proj" in targets) != (
            "down_proj" in targets
        ):
            raise ValueError(_EXPERT_ERROR)

        from megatron.core.ssm.mamba_layer import MambaLayer
        from megatron.core.transformer.transformer_layer import (
            MoETransformerLayer,
            TransformerLayer,
        )

        from art.megatron.lora import (
            _targets_include,
            wrap_grouped_moe_experts,
            wrap_latent_moe_projections,
            wrap_mamba_mixer,
            wrap_shared_experts_mlp,
            wrap_standard_self_attention,
        )

        heads = int(provider.mamba_num_heads)
        inner = heads * int(provider.mamba_head_dim)
        state = int(provider.mamba_num_groups) * int(provider.mamba_state_dim)
        components = (inner, inner, state, state, heads)
        for chunk in model_chunks:
            for module in chunk.modules():
                if not isinstance(module, (MambaLayer, TransformerLayer)):
                    continue
                prefix = f"base_model.model.backbone.layers.{module.layer_number - 1}"
                if isinstance(module, MambaLayer):
                    wrap_mamba_mixer(
                        module.mixer,
                        adapter_model_prefix=f"{prefix}.mixer",
                        provider=provider,
                        target_modules=targets,
                        component_sizes=components,
                        rank=rank,
                        alpha=alpha,
                    )
                elif isinstance(module, MoETransformerLayer):
                    wrap_grouped_moe_experts(
                        _require_moe_experts(module),
                        adapter_model_prefix=prefix,
                        target_modules=targets,
                        rank=rank,
                        alpha=alpha,
                        non_gated=True,
                        module_namespace="mixer.experts",
                        lora_layout=lora_layout,
                    )
                    wrap_latent_moe_projections(
                        module.mlp,
                        adapter_model_prefix=prefix,
                        provider=provider,
                        target_modules=targets,
                        rank=rank,
                        alpha=alpha,
                        module_namespace="mixer",
                        lora_layout=lora_layout,
                    )
                    shared = getattr(module.mlp, "shared_experts", None)
                    if shared is not None:
                        wrap_shared_experts_mlp(
                            shared,
                            adapter_model_prefix=prefix,
                            provider=provider,
                            target_modules=targets,
                            rank=rank,
                            alpha=alpha,
                            non_gated=True,
                            module_namespace="mixer.shared_experts",
                        )
                else:
                    wrap_standard_self_attention(
                        module.self_attention,
                        adapter_model_prefix=prefix,
                        provider=provider,
                        target_modules=targets,
                        rank=rank,
                        alpha=alpha,
                        projection_namespace="mixer",
                    )

        if _targets_include(targets, "lm_head"):
            apply_nemotron_lm_head_lora(
                model_chunks,
                rank=rank,
                alpha=alpha,
                lora_layout=lora_layout,
            )

    def build_adapter_weights_by_base(
        self,
        model_chunks: Sequence[Any],
    ) -> dict[str, list[Any]]:
        from art.megatron.weights.adapter_export import (
            build_mamba_stack_adapter_weights,
        )

        return build_mamba_stack_adapter_weights(model_chunks)

    def expert_packed_lora_groups(self) -> tuple[ExpertPackedLoraGroup, ...]:
        return (
            ExpertPackedLoraGroup(
                art_group_suffix=".mixer.experts",
                slots=_PACKED_EXPERT_LORA_SLOTS,
            ),
        )

    def to_vllm_lora_tensors(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        adapter_config: dict[str, Any],
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        return _nemotron_to_vllm_lora_tensors(tensors, adapter_config=adapter_config)

    def from_vllm_lora_tensors(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        adapter_config: dict[str, Any],
    ) -> dict[str, torch.Tensor]:
        return _nemotron_from_vllm_lora_tensors(tensors, adapter_config=adapter_config)

    def zero_internal_padding_grads(self, model_chunks: Sequence[Any]) -> None:
        _zero_expert_padding(model_chunks, grads=True, params=False)

    def zero_internal_padding_params(self, model_chunks: Sequence[Any]) -> None:
        _zero_expert_padding(model_chunks, grads=False, params=True)

    def canonicalize_loaded_lora_state(
        self,
        state: dict[str, Any],
        model_chunks: Sequence[Any],
    ) -> dict[str, Any]:
        return _canonicalize_loaded_lora_state(state, model_chunks)

    def build_prefix_tree_model_state(
        self,
        context: PrefixTreeModelStateContext,
    ) -> dict[str, Any]:
        tree = parse_recurrent_prefix_tree(context.group_ids, context.parent_ids)
        token_layout = context.attention_token_layout_index
        cp_size = 1 if token_layout is None else len(token_layout.token_counts_by_rank)
        cp_state = context.context_parallel_state
        cp_rank = 0 if cp_state is None else int(cp_state.rank_plan.rank)
        from art.megatron.mamba.runtime import MAMBA_STATE_KEY

        return {
            MAMBA_STATE_KEY: build_mamba_execution_plan(
                tree,
                device=torch.device(context.device),
                cp_rank=cp_rank,
                cp_size=cp_size,
                token_layout=token_layout,
            )
        }

    def get_forward_kwargs(self, model: Any, **kwargs: Any) -> dict[str, Any]:
        del model
        return {
            "attention_mask": kwargs["attention_bias"],
            "packed_seq_params": None,
        }

    def prepare_hf_reference_config(self, config: Any) -> None:
        lang_config = _extract_language_config(config)
        if int(getattr(lang_config, "num_nextn_predict_layers", 0) or 0):
            lang_config.num_nextn_predict_layers = 0
            if hasattr(lang_config, "mtp_layers_block_type"):
                lang_config.mtp_layers_block_type = []

    def prepare_hf_reference_model_class(self, model_class: type[Any]) -> type[Any]:
        if model_class.__name__ not in {
            "NemotronHForCausalLM",
            "NemotronH_Omni_Reasoning_V3",
        }:
            raise TypeError("Nemotron-H HF reference model class changed")
        strict_fp32 = tuple(
            getattr(model_class, "_keep_in_fp32_modules_strict", ()) or ()
        ) + (
            "*.mixer.A_log",
            "*.mixer.D",
            "*.mixer.gate.e_score_correction_bias",
        )

        def dtype_plan(model: Any, dtype: torch.dtype) -> dict[str, torch.dtype]:
            return {**model_class._get_dtype_plan(model, dtype), "*": dtype}

        return type(
            f"ArtStrictFp32{model_class.__name__}",
            (model_class,),
            {
                "__module__": model_class.__module__,
                "_get_dtype_plan": dtype_plan,
                "_keep_in_fp32_modules_strict": strict_fp32,
            },
        )

    def prepare_hf_reference_model(self, model: Any) -> Any:
        lang_model = getattr(model, "language_model", model)
        backbone = getattr(lang_model, "backbone", None)
        prefix = "backbone"
        if backbone is None:
            backbone = getattr(lang_model, "model", None)
            prefix = "model"
        if backbone is None:
            raise RuntimeError("Nemotron-H HF backbone changed")
        lang_config = _extract_language_config(lang_model.config)
        pattern = getattr(lang_config, "hybrid_override_pattern", None)
        if not pattern:
            layer_types = getattr(lang_config, "layers_block_type", ()) or ()
            symbol_map = {
                "mamba": "M",
                "linear_attention": "M",
                "attention": "*",
                "full_attention": "*",
                "moe": "E",
                "mlp": "-",
            }
            pattern = "".join(symbol_map[t] for t in layer_types)
        pattern = str(pattern)
        fp32_names = {
            name
            for index, symbol in enumerate(pattern)
            for name in (
                (
                    f"{prefix}.layers.{index}.mixer.A_log",
                    f"{prefix}.layers.{index}.mixer.D",
                )
                if symbol == "M"
                else (f"{prefix}.layers.{index}.mixer.gate.e_score_correction_bias",)
                if symbol == "E"
                else ()
            )
        }
        state = lang_model.state_dict()
        params_dtype = backbone.embeddings.weight.dtype
        invalid = {
            name: tensor.dtype
            for name, tensor in state.items()
            if tensor.is_floating_point()
            and tensor.dtype != (torch.float32 if name in fp32_names else params_dtype)
        }
        if missing := fp32_names - state.keys():
            raise RuntimeError(f"Nemotron-H HF reference state changed: {missing}")
        if invalid:
            raise RuntimeError(f"Nemotron-H HF reference precision changed: {invalid}")
        expected_names = [
            f"{prefix}.layers.{index}.mixer"
            for index, symbol in enumerate(pattern)
            if symbol == "M"
        ]
        mixers = [
            (name, module)
            for name, module in lang_model.named_modules()
            if type(module).__name__ == "NemotronHMamba2Mixer"
        ]
        if [name for name, _ in mixers] != expected_names:
            raise RuntimeError("Nemotron-H HF Mamba topology changed")
        if len({type(module) for _, module in mixers}) != 1 or any(
            "torch_forward" in mixer.__dict__ for _, mixer in mixers
        ):
            raise RuntimeError("Nemotron-H HF Mamba implementation changed")
        return model

    def correctness_precision(self) -> Literal["bf16", "fp32"]:
        return "fp32"

    def correctness_phase_pass_fns(self, oracle_harness: Any) -> dict[str, Any]:
        nonzero = {"typical_abs_scale": 0.0, "candidate_abs_scale": 0.0}
        strict = oracle_harness.MetricThresholdRule(
            limits={"mean_abs_pct": 0.5}, minimums=nonzero
        )
        return {
            "forward": strict,
            "outputs": strict,
            "losses": strict,
            "grads": strict,
            "deltas": strict,
        }

    def correctness_suite_topologies(self, oracle_harness: Any) -> list[Any]:
        oracle, composition = super().correctness_suite_topologies(oracle_harness)
        # TP * CP must divide both the compact fixture's 2 and Nano's 8 groups.
        return [
            oracle,
            composition.model_copy(update={"tp": 1, "dp": 2, "vpp": 1, "sp": False}),
        ]

    def collect_layer_families(self, provider: Any) -> list[LayerFamilyInstance]:
        pattern = str(provider.hybrid_layer_pattern).split("/", 1)[0]
        families = []
        for symbol, key in (
            ("M", "mamba_2"),
            ("*", "standard_attention"),
            ("E", "grouped_moe_mlp"),
        ):
            if symbol in pattern:
                families.append(
                    LayerFamilyInstance(
                        key=key,
                        count=pattern.count(symbol),
                        layer_index=pattern.index(symbol),
                    )
                )
        if int(getattr(provider, "moe_shared_expert_intermediate_size", 0) or 0):
            families.append(
                LayerFamilyInstance(
                    key="shared_experts_mlp",
                    count=pattern.count("E"),
                    layer_index=pattern.index("E"),
                )
            )
        return families


NEMOTRON_H_HANDLER = NemotronHHandler()

__all__ = [
    "NEMOTRON_H_HANDLER",
    "NemotronHHandler",
    "apply_nemotron_lm_head_lora",
    "ensure_nemotron_super_vl_text_only_bridge_registered",
]
