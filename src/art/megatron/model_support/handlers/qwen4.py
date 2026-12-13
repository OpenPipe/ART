"""ART Megatron model-support handler for `Qwen/Qwen4-35B-A3B` (`qwen4_moe`)."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
import re
from typing import TYPE_CHECKING, Any, Literal, cast

import torch

from art.megatron.model_support.handlers.default_dense import (
    DefaultMoeHandler,
    _compile_workaround_flags_for_provider,
)
from art.megatron.model_support.handlers.qwen3_5 import (
    _ensure_interleaved_mrope_rotary_embedding,
)
from art.megatron.model_support.spec import (
    CompileWorkaroundConfig,
    LayerFamilyInstance,
    PrefixTreeModelStateContext,
)

if TYPE_CHECKING:
    from art.megatron.lora import LoraLayout

_ART_LAYER_PREFIX = "base_model.model.model.layers."
_VLLM_LAYER_PREFIX = "base_model.model.model.language_model.layers."

_ART_COMPACT_EXPERT_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.mlp\.experts)\.(?P<storage>shared|stacked)\."
    r"(?P<proj>gate_up_proj|down_proj)\.(?P<lora>lora_[AB])\.weight$"
)
_INDEXED_EXPERT_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.mlp\.experts)\.(?P<expert>\d+)\."
    r"(?P<proj>gate_up_proj|gate_proj|up_proj|down_proj)\.(?P<lora>lora_[AB])\.weight$"
)
_VLLM_3D_EXPERT_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.mlp\.experts)\.(?P<proj>w1|w2|w3)\.(?P<lora>lora_[AB])\.weight$"
)
_VLLM_SLOTS = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}

type _ExpertFactors = dict[tuple[str, str], torch.Tensor]


def _to_vllm_key(key: str) -> str:
    if key.startswith(_ART_LAYER_PREFIX):
        return _VLLM_LAYER_PREFIX + key.removeprefix(_ART_LAYER_PREFIX)
    return key


def _from_vllm_key(key: str) -> str:
    if key.startswith(_VLLM_LAYER_PREFIX):
        return _ART_LAYER_PREFIX + key.removeprefix(_VLLM_LAYER_PREFIX)
    return key


def _require_complete_experts(prefix: str, projections: set[str]) -> None:
    # vLLM's pack_moe_stacked requires all three slots for gated MoE.
    if projections not in (
        {"gate_up_proj", "down_proj"},
        {"gate_proj", "up_proj", "down_proj"},
    ):
        raise ValueError(f"{prefix}: Qwen4 vLLM adapter requires w1, w2 and w3")


def _indexed_experts(
    tensors: dict[str, torch.Tensor], used_keys: set[str]
) -> dict[str, dict[int, _ExpertFactors]]:
    groups: dict[str, dict[int, _ExpertFactors]] = {}
    for key, tensor in tensors.items():
        match = _INDEXED_EXPERT_KEY_RE.match(key)
        if match is None:
            continue
        factors = groups.setdefault(match["prefix"], {}).setdefault(
            int(match["expert"]), {}
        )
        slot = (match["proj"], match["lora"])
        if slot in factors:
            raise ValueError(f"{key}: duplicate indexed expert factor")
        if tensor.ndim != 2:
            raise ValueError(f"{key}: expected a 2D indexed expert factor")
        factors[slot] = tensor
        used_keys.add(key)

    for prefix, experts in groups.items():
        if max(experts) + 1 != len(experts):
            raise ValueError(f"{prefix}: expected consecutive expert IDs from zero")
        slots = experts[0].keys()
        if any(group.keys() != slots for group in experts.values()):
            raise ValueError(f"{prefix}: expert projections differ across experts")
        projections = {proj for proj, _ in slots}
        if "gate_up_proj" in projections and projections & {"gate_proj", "up_proj"}:
            raise ValueError(f"{prefix}: mixed fused and split expert projections")
        _require_complete_experts(prefix, projections)
        for proj in projections:
            if (proj, "lora_A") not in slots or (proj, "lora_B") not in slots:
                raise ValueError(f"{prefix}.{proj}: expected both LoRA factors")
        for slot, first in experts[0].items():
            if any(
                group[slot].shape != first.shape or group[slot].dtype != first.dtype
                for group in experts.values()
            ):
                raise ValueError(
                    f"{prefix}.{slot}: inconsistent expert shapes or dtypes"
                )
    return groups


def _shared_outer(prefix: str, factor: torch.Tensor) -> torch.Tensor:
    if factor.shape[0] > 1 and not torch.equal(factor, factor[:1].expand_as(factor)):
        raise ValueError(f"{prefix}: distinct outer factors in a shared_outer adapter")
    return factor[:1].contiguous()


def _check_expert_count(
    prefix: str,
    proj: str,
    a: torch.Tensor,
    b: torch.Tensor,
    expected: int | None,
) -> int:
    # Only the outer factors (gate/up A and down B) can be shared. Expanding
    # a singleton inner factor would silently copy one expert to every slot.
    inner, outer = (a, b) if proj == "down_proj" else (b, a)
    if inner.ndim != 3 or outer.ndim != 3:
        raise ValueError(f"{prefix}.{proj}: expected 3D LoRA factors")
    count = int(inner.shape[0])
    if count < 1 or (expected is not None and count != expected):
        raise ValueError(
            f"{prefix}.{proj}: expected expert count {expected or '>= 1'}, got {count}"
        )
    if outer.shape[0] not in (1, count):
        raise ValueError(
            f"{prefix}.{proj}: expected outer expert count 1 or {count}, got {outer.shape[0]}"
        )
    return count


def _qwen4_to_vllm_lora_tensors(
    tensors: dict[str, torch.Tensor],
    *,
    adapter_config: dict[str, Any],
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Export Qwen4 routed experts for vLLM's shared or indexed MoE loader."""
    transformed: dict[str, torch.Tensor] = {}
    used_keys: set[str] = set()
    layout = adapter_config.get("art_lora_layout") or {}

    def emit_projection(
        vllm_prefix: str, proj: str, a: torch.Tensor, b: torch.Tensor, *, shared: bool
    ) -> None:
        if proj == "gate_up_proj":
            if b.size(-2) % 2:
                raise ValueError(f"{vllm_prefix}: gate and up must have equal widths")
            gate_b, up_b = b.chunk(2, dim=-2)
            pairs = (("gate_proj", a, gate_b), ("up_proj", a.clone(), up_b))
        else:
            pairs = ((proj, a, b),)
        for name, left, right in pairs:
            slot = _VLLM_SLOTS[name] if shared else name
            transformed[f"{vllm_prefix}.{slot}.lora_A.weight"] = left.contiguous()
            transformed[f"{vllm_prefix}.{slot}.lora_B.weight"] = right.contiguous()

    # 1. Compact `shared_outer` (`mlp.experts.{shared,stacked}.*`) -> canonical 3D `w1/w2/w3`
    compact_groups: dict[str, dict[tuple[str, str, str], torch.Tensor]] = {}
    for key, tensor in tensors.items():
        match = _ART_COMPACT_EXPERT_KEY_RE.match(key)
        if match is not None:
            compact_groups.setdefault(match.group("prefix"), {})[
                (match.group("storage"), match.group("proj"), match.group("lora"))
            ] = tensor
            used_keys.add(key)

    for prefix, entries in compact_groups.items():
        vllm_prefix = _to_vllm_key(prefix)
        projections = {proj for _, proj, _ in entries}
        _require_complete_experts(prefix, projections)
        num_experts = None
        for proj in sorted(projections):
            down = proj == "down_proj"
            a = entries.get(("stacked" if down else "shared", proj, "lora_A"))
            b = entries.get(("shared" if down else "stacked", proj, "lora_B"))
            if a is None or b is None:
                raise ValueError(
                    f"{prefix}.{proj}: expected shared and stacked LoRA factors"
                )
            if down:
                b = b.unsqueeze(0)
            else:
                a = a.unsqueeze(0)
            num_experts = _check_expert_count(prefix, proj, a, b, num_experts)
            emit_projection(vllm_prefix, proj, a, b, shared=True)

    # Default LoraLayout omits its metadata. Never infer sharing from identical
    # values: zero-initialized factors can diverge on the next optimizer step.
    per_expert = _indexed_experts(tensors, used_keys)
    shared = layout.get("expert") == "shared_outer"
    if compact_groups and (
        layout.get("expert") == "per_expert" or (per_expert and not shared)
    ):
        raise ValueError("Qwen4 compact experts require shared_outer")
    for prefix, experts_map in per_expert.items():
        if prefix in compact_groups:
            raise ValueError(f"{prefix}: mixed compact and indexed experts")
        vllm_prefix = _to_vllm_key(prefix)
        num_experts = len(experts_map)
        projections = {proj for proj, _ in experts_map[0]}
        for proj in sorted(projections):
            if not shared:
                for expert, factors in experts_map.items():
                    emit_projection(
                        f"{vllm_prefix}.{expert}",
                        proj,
                        factors[proj, "lora_A"],
                        factors[proj, "lora_B"],
                        shared=False,
                    )
                continue
            a = torch.stack(
                [experts_map[e][proj, "lora_A"] for e in range(num_experts)]
            )
            b = torch.stack(
                [experts_map[e][proj, "lora_B"] for e in range(num_experts)]
            )
            if proj == "down_proj":
                b = _shared_outer(prefix, b)
            else:
                a = _shared_outer(prefix, a)
            emit_projection(vllm_prefix, proj, a, b, shared=True)

    # 3. All remaining projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`,
    #    `in_proj_qkv`, `in_proj_z`, `out_proj`, `shared_expert.*`, `lm_head`)
    #    pass through with ONLY layer-prefix translation (ZERO `q_proj` permutation!).
    for key, tensor in tensors.items():
        if key in used_keys:
            continue
        vllm_key = _to_vllm_key(key)
        if vllm_key in transformed:
            raise RuntimeError(
                f"Duplicate Qwen4 LoRA tensor after vLLM export: {vllm_key}"
            )
        transformed[vllm_key] = tensor

    vllm_config = dict(adapter_config)
    raw_targets = vllm_config.get("target_modules") or []
    if isinstance(raw_targets, str):
        raw_targets = [raw_targets]
    if compact_groups or per_expert:
        filtered = [t for t in raw_targets if t != "gate_up_proj"]
        if "experts" not in filtered:
            filtered.append("experts")
        vllm_config["target_modules"] = filtered
    return transformed, vllm_config


def _qwen4_from_vllm_lora_tensors(
    tensors: dict[str, torch.Tensor],
    *,
    adapter_config: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Restore indexed, shared and legacy stacked Qwen4 expert adapters."""
    transformed: dict[str, torch.Tensor] = {}
    used_keys: set[str] = set()

    indexed = _indexed_experts(tensors, used_keys)
    expert_groups: dict[str, _ExpertFactors] = {}
    for key, tensor in tensors.items():
        match = _VLLM_3D_EXPERT_KEY_RE.match(key)
        if match is not None:
            expert_groups.setdefault(match.group("prefix"), {})[
                (match.group("proj"), match.group("lora"))
            ] = tensor
            used_keys.add(key)

    layout = adapter_config.get("art_lora_layout")
    shared = isinstance(layout, dict) and layout.get("expert") == "shared_outer"
    if indexed and expert_groups:
        raise ValueError("Qwen4 cannot mix indexed and stacked expert weights")
    # Match LoraLayout's default for a recorded layout. Only unannotated
    # adapters rely on the values of the gate and up factors to infer tying.
    parameterization = (
        layout.get("qwen_parameterization", "tied_v0")
        if isinstance(layout, dict)
        else None
    )
    targets = adapter_config.get("target_modules") or ()
    if isinstance(targets, str):
        targets = (targets,)
    require_complete = isinstance(layout, dict) or "experts" in targets
    for prefix in (*expert_groups, *indexed):
        art_prefix = _from_vllm_key(prefix)
        num_experts = None
        factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        # Apply the same checks and tying rules to both formats. Stack only
        # one layer at a time to bound peak memory when resuming training.
        if prefix in indexed:
            block = indexed[prefix]
            entries = {
                (proj, side): torch.stack(
                    [block[e][proj, side] for e in range(len(block))]
                )
                for proj, side in block[0]
            }
        else:
            entries = {
                (proj, side): expert_groups[prefix][slot, side]
                for proj, slot in _VLLM_SLOTS.items()
                for side in ("lora_A", "lora_B")
                if (slot, side) in expert_groups[prefix]
            }
        for proj in (*_VLLM_SLOTS, "gate_up_proj"):
            a = entries.get((proj, "lora_A"))
            b = entries.get((proj, "lora_B"))
            if a is None and b is None:
                continue
            if proj == "up_proj" and a is None and parameterization != "tinker_v1":
                a = entries.get(("gate_proj", "lora_A"))
            if a is None or b is None:
                slot = _VLLM_SLOTS.get(proj, proj)
                raise ValueError(f"{prefix}.{slot}: expected both LoRA factors")
            num_experts = _check_expert_count(prefix, proj, a, b, num_experts)
            if shared:
                _shared_outer(prefix, b if proj == "down_proj" else a)
            factors[proj] = (
                a.expand(num_experts, -1, -1),
                b.expand(num_experts, -1, -1),
            )

        # Equal values do not imply tied parameters. Only infer the layout
        # for external adapters that have no recorded parameterization.
        if parameterization == "tied_v0" and ("gate_proj" in factors) != (
            "up_proj" in factors
        ):
            raise ValueError(f"{prefix}: tied_v0 requires both w1 and w3 LoRA factors")
        if (
            "gate_proj" in factors
            and "up_proj" in factors
            and parameterization != "tinker_v1"
        ):
            gate_a, gate_b = factors["gate_proj"]
            up_a, up_b = factors["up_proj"]
            if gate_a.dtype == up_a.dtype and torch.equal(gate_a, up_a):
                # Export splits the fused B in half. Unequal widths would move
                # rows between gate and up even if the total shape is correct.
                if gate_b.shape[1] != up_b.shape[1]:
                    raise ValueError(f"{prefix}: w1 and w3 must have equal widths")
                del factors["gate_proj"], factors["up_proj"]
                factors["gate_up_proj"] = (gate_a, torch.cat((gate_b, up_b), dim=1))
            elif parameterization == "tied_v0":
                raise ValueError(
                    f"{prefix}: tied_v0 requires matching w1 and w3 LoRA-A factors"
                )
        if require_complete:
            _require_complete_experts(prefix, set(factors))
        for proj, (a, b) in factors.items():
            for expert in range(a.shape[0]):
                key = f"{art_prefix}.{expert}.{proj}"
                transformed[f"{key}.lora_A.weight"] = a[expert].clone().contiguous()
                transformed[f"{key}.lora_B.weight"] = b[expert].clone().contiguous()

    for key, tensor in tensors.items():
        if key in used_keys:
            continue
        art_key = _from_vllm_key(key)
        if art_key in transformed:
            raise RuntimeError(
                f"Duplicate Qwen4 LoRA tensor after vLLM import: {art_key}"
            )
        transformed[art_key] = tensor
    return transformed


def _qwen4_ple_layers(root: Any) -> tuple[Any, ...]:
    from art.megatron.qwen4.layer import Qwen4TransformerLayer

    return tuple(
        module
        for module in root.modules()
        if isinstance(module, Qwen4TransformerLayer) and module.ple is not None
    )


def _chunk_cp_size(chunk: Any) -> int:
    module: Any = chunk
    while hasattr(module, "module"):
        module = module.module
    cfg = getattr(module, "config", None)
    if cfg is None:
        cfg = getattr(getattr(module, "language_model", None), "config", None)
    return int(getattr(cfg, "context_parallel_size", 1) or 1)


def _prepared_is_cp(prepared: Any, *, chunk_cp_size: int) -> bool:
    if chunk_cp_size > 1:
        return True
    attn_state = getattr(prepared, "attention_state", None)
    if attn_state is None:
        return False
    model_state = getattr(attn_state, "model_state", None)
    if isinstance(model_state, dict):
        qwen4_state = model_state.get("qwen4")
        if getattr(qwen4_state, "context_parallel_state", None) is not None:
            return True
    rank_plan = getattr(attn_state, "rank_plan", None)
    if rank_plan is not None:
        counts = getattr(
            getattr(rank_plan, "token_layout_index", None),
            "token_counts_by_rank",
            None,
        )
        if counts is not None and len(counts) > 1:
            return True
    return False


def _qwen4_input_activator(root: Any) -> Callable[..., None]:
    ple_layers = _qwen4_ple_layers(root)

    def activate(
        input_ids: torch.Tensor | None,
        *,
        is_global: bool = False,
        expected_preprocess_ids: torch.Tensor | None = None,
        from_preprocess: bool = False,
    ) -> None:
        for layer in ple_layers:
            if (
                from_preprocess
                and input_ids is not None
                and getattr(layer, "_qwen4_input_ids_is_global", False)
                and getattr(layer, "_qwen4_expected_preprocess_ids", None) is input_ids
            ):
                # Preserve global `input_ids` already armed by the pipeline activator
                # for this exact microbatch so Layer-1 PLE skips CP `all_gather`.
                continue
            layer.set_input_ids(
                input_ids,
                is_global=is_global,
                expected_preprocess_ids=expected_preprocess_ids,
            )

    return activate


class Qwen4MoeHandler(DefaultMoeHandler):
    """ART Megatron model-support handler for `Qwen/Qwen4-35B-A3B` (`qwen4_moe`)."""

    key = "qwen4_moe"
    is_moe = True
    has_recurrent_layers = True
    build_gdn_execution_spec = True
    cp_supported = True
    supports_lora_layout = True
    native_vllm_lora_status = "validated"

    def identity_lora_model_config(self, base_config: Any) -> Any:
        return getattr(base_config, "text_config", base_config)

    def compile_workaround_config(self, provider: Any) -> CompileWorkaroundConfig:
        ep1_alltoall = (
            int(getattr(provider, "expert_model_parallel_size", 1) or 1) == 1
            and getattr(provider, "moe_token_dispatcher_type", None) == "alltoall"
        )
        flags: tuple[str, ...] = ("mlp_forward", "moe_forward")
        if ep1_alltoall:
            flags = (*flags, "moe_preprocess")
        return CompileWorkaroundConfig(
            flags=_compile_workaround_flags_for_provider(provider, flags),
            shared_expert_state=self._shared_expert_compile_state(provider),
        )

    def patch_provider(self, provider: Any, bridge: Any) -> None:
        del bridge
        from art.megatron.qwen4.spec import get_qwen4_decoder_block_spec

        provider.transformer_layer_spec = get_qwen4_decoder_block_spec
        provider.experimental_attention_variant = None
        provider.position_embedding_type = "mrope"
        provider.gdn_gated_output_norm_fusion = False
        provider.mtp_num_layers = None
        provider.mtp_loss_scaling_factor = None
        provider.moe_aux_loss_coeff = 0.0
        provider.moe_router_load_balancing_type = "none"
        provider.moe_shared_expert_gate = True
        provider.moe_shared_expert_overlap = False
        provider.bias_activation_fusion = False
        provider.attention_softmax_in_fp32 = True
        provider.art_pipeline_activation_multiplier = int(
            getattr(provider, "qwen4_hc_count", 4)
        )

    def configure_provider_for_runtime(self, provider: Any) -> None:
        provider.gdn_gated_output_norm_fusion = False
        provider.mtp_num_layers = None
        provider.mtp_loss_scaling_factor = None
        provider.moe_router_dtype = "fp32"
        provider.moe_shared_expert_gate = True
        provider.moe_shared_expert_overlap = False
        provider.bias_activation_fusion = False
        provider.art_pipeline_activation_multiplier = int(
            getattr(provider, "qwen4_hc_count", 4)
        )

    def context_parallel_workload_profile(self, provider: Any) -> Any:
        from art.megatron.qwen4.spec import build_qwen4_context_parallel_profile

        profile = getattr(provider, "_art_context_parallel_workload_profile", None)
        if profile is None:
            profile = build_qwen4_context_parallel_profile(provider)
            provider._art_context_parallel_workload_profile = profile
        return profile

    def install_preprocess_patch(self, model_chunks: Sequence[Any]) -> None:
        from megatron.core.models.gpt.gpt_model import GPTModel

        from art.megatron.gdn.operator import install_prefix_tree_gdn_hooks

        # Install per-GDN-layer prefix-tree / CP hooks (handles `[S, B, H]` at each GDN
        # submodule cleanly without hoisting across Qwen4's 4-stream HC-4 / Layer-1 PLE).
        install_prefix_tree_gdn_hooks(model_chunks)

        for chunk in model_chunks:
            module: Any = chunk
            while hasattr(module, "module"):
                module = module.module
            gpt = (
                module
                if isinstance(module, GPTModel)
                else cast(GPTModel, getattr(module, "language_model"))
            )
            _ensure_interleaved_mrope_rotary_embedding(gpt)
            preprocess = gpt._preprocess
            activate = _qwen4_input_activator(gpt.decoder)

            def preprocess_hook(
                *args: Any,
                _preprocess=preprocess,
                _activate=activate,
                _gpt=gpt,
                **kwargs: Any,
            ):
                cp_size = int(
                    getattr(getattr(_gpt, "config", None), "context_parallel_size", 1)
                    or 1
                )
                input_ids = kwargs.get("input_ids")
                if input_ids is None and len(args) > 0:
                    input_ids = args[0]
                if isinstance(input_ids, torch.Tensor):
                    _activate(
                        input_ids,
                        is_global=(cp_size <= 1),
                        from_preprocess=True,
                    )

                position_ids = kwargs.get("position_ids")
                if isinstance(position_ids, torch.Tensor) and position_ids.ndim == 2:
                    kwargs = dict(kwargs)
                    kwargs["position_ids"] = position_ids.unsqueeze(0).expand(
                        3,
                        position_ids.shape[0],
                        position_ids.shape[1],
                    )
                    position_ids = kwargs["position_ids"]

                rotary_pos_emb = getattr(_gpt, "rotary_pos_emb", None)
                rotary_cp_group = getattr(rotary_pos_emb, "cp_group", None)
                dispatched_local_cp_positions = (
                    isinstance(position_ids, torch.Tensor)
                    and position_ids.ndim in (2, 3)
                    and cp_size > 1
                    and rotary_cp_group is not None
                )
                use_thd_guard = dispatched_local_cp_positions and hasattr(
                    rotary_pos_emb, "is_thd_format"
                )
                prev_is_thd_format = (
                    getattr(rotary_pos_emb, "is_thd_format", False)
                    if use_thd_guard
                    else False
                )
                if dispatched_local_cp_positions:
                    if use_thd_guard:
                        setattr(rotary_pos_emb, "is_thd_format", True)
                    else:
                        setattr(rotary_pos_emb, "cp_group", None)
                try:
                    output = list(_preprocess(*args, **kwargs))
                finally:
                    if dispatched_local_cp_positions:
                        if use_thd_guard:
                            setattr(rotary_pos_emb, "is_thd_format", prev_is_thd_format)
                        else:
                            setattr(rotary_pos_emb, "cp_group", rotary_cp_group)

                decoder_input = cast(torch.Tensor | None, output[0])
                if (
                    decoder_input is not None
                    and decoder_input.is_leaf
                    and not decoder_input.requires_grad
                ):
                    decoder_input.requires_grad_(True)
                return tuple(output)

            setattr(gpt, "_preprocess", preprocess_hook)

    def build_pipeline_microbatch_activator(
        self,
        model_chunks: Sequence[Any],
    ) -> Callable[[Any, int], None]:
        activators = tuple(_qwen4_input_activator(chunk) for chunk in model_chunks)
        chunk_cp_sizes = tuple(_chunk_cp_size(chunk) for chunk in model_chunks)

        def activate(prepared: Any, chunk_index: int) -> None:
            # Prefer explicit global tokens (`global_input_ids`, or dual-field
            # `input_ids` + `model_tokens`) so Layer-1 PLE skips CP `all_gather`;
            # otherwise pass the dispatched local tokens with explicit `is_global`.
            global_ids = getattr(prepared, "global_input_ids", None)
            model_tokens = getattr(prepared, "model_tokens", None)
            prepared_input_ids = getattr(prepared, "input_ids", None)
            is_cp = _prepared_is_cp(prepared, chunk_cp_size=chunk_cp_sizes[chunk_index])

            if global_ids is not None:
                expected_local = (
                    model_tokens if model_tokens is not None else prepared_input_ids
                )
                activators[chunk_index](
                    global_ids,
                    is_global=True,
                    expected_preprocess_ids=expected_local,
                )
                return

            if prepared_input_ids is not None and model_tokens is not None:
                is_global = (prepared_input_ids is not model_tokens) or (not is_cp)
                activators[chunk_index](
                    prepared_input_ids,
                    is_global=is_global,
                    expected_preprocess_ids=model_tokens,
                )
                return

            local_tokens = (
                model_tokens if model_tokens is not None else prepared_input_ids
            )
            activators[chunk_index](
                local_tokens,
                is_global=not is_cp,
                expected_preprocess_ids=local_tokens,
            )

        return activate

    @contextmanager
    def preserve_pipeline_microbatch_activation(
        self,
        model_chunks: Sequence[Any],
    ) -> Iterator[None]:
        attr_names = (
            "_qwen4_input_ids",
            "_qwen4_input_ids_is_global",
            "_qwen4_expected_preprocess_ids",
        )
        states = [
            (module, name, getattr(module, name))
            for chunk in model_chunks
            for module in chunk.modules()
            for name in attr_names
            if hasattr(module, name)
        ]
        try:
            yield
        finally:
            for module, name, value in states:
                setattr(module, name, value)

    def build_prefix_tree_model_state(
        self,
        context: PrefixTreeModelStateContext,
    ) -> dict[str, Any]:
        from art.megatron.qwen4.qsa_indexer import (
            build_qwen4_context_parallel_state,
            build_qwen4_prefix_tree_state,
        )

        if context.context_parallel_state is not None:
            return {
                "qwen4": build_qwen4_context_parallel_state(
                    group_ids=context.group_ids,
                    parent_ids=context.parent_ids,
                    context_parallel_state=context.context_parallel_state,
                    device=context.device,
                )
            }
        return {
            "qwen4": build_qwen4_prefix_tree_state(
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
        from art.megatron.qwen4.spec import qwen4_layer_types_for_config

        layer_types = qwen4_layer_types_for_config(provider)
        first_gdn = next(
            (i for i, t in enumerate(layer_types) if t == "linear_attention"), None
        )
        first_qsa = next(
            (i for i, t in enumerate(layer_types) if t != "linear_attention"), None
        )
        return [
            LayerFamilyInstance(key="qwen4_gdn_attention", layer_index=first_gdn),
            LayerFamilyInstance(key="qwen4_qsa_attention", layer_index=first_qsa),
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
        lora_layout: LoraLayout | None = None,
    ) -> None:
        # Split FC1 wraps gate and up together. In tied mode only "experts"
        # selects routed weights, so individual targets can be shared-only.
        if lora_layout is not None and lora_layout.qwen_parameterization == "tinker_v1":
            targets = set(target_modules)
            if "experts" not in targets and bool(
                targets & {"gate_proj", "up_proj"}
            ) != ("down_proj" in targets):
                raise ValueError(
                    "Qwen4 vLLM export requires w1, w2 and w3. "
                    "Use 'experts' to select the full routed block."
                )

        from art.megatron.qwen4.lora import apply_qwen4_lora_adapters

        apply_qwen4_lora_adapters(
            model_chunks,
            provider,
            target_modules=target_modules,
            rank=rank,
            alpha=alpha,
            lora_layout=lora_layout,
        )

    def build_adapter_weights_by_base(
        self,
        model_chunks: Sequence[Any],
    ) -> dict[str, list[Any]]:
        from art.megatron.model_support.handlers.qwen3_5 import (
            _ensure_bridge_qwen35_adapter_name_map,
        )
        from art.megatron.qwen4.layer import Qwen4TransformerLayer
        from art.megatron.qwen4.lora import (
            add_qwen4_attention_adapter_weights,
            add_qwen4_lm_head_adapter_weights,
        )
        from art.megatron.weights.adapter_export import (
            add_grouped_moe_adapter_weights,
            add_shared_experts_adapter_weights,
            layer_base_prefix,
        )

        _ensure_bridge_qwen35_adapter_name_map()
        result: dict[str, list[Any]] = {}
        for chunk in model_chunks:
            for module_name, layer in chunk.named_modules():
                if not isinstance(layer, Qwen4TransformerLayer):
                    continue
                prefix = layer_base_prefix(layer, module_name=module_name)
                add_qwen4_attention_adapter_weights(
                    result,
                    layer_prefix=prefix,
                    attention=layer.self_attention,
                )
                experts = getattr(layer.mlp, "experts", None)
                if experts is not None:
                    add_grouped_moe_adapter_weights(
                        result,
                        layer_prefix=prefix,
                        experts=experts,
                    )
                shared_experts = getattr(layer.mlp, "shared_experts", None)
                if shared_experts is not None:
                    add_shared_experts_adapter_weights(
                        result,
                        layer_prefix=prefix,
                        shared_experts=shared_experts,
                    )
        add_qwen4_lm_head_adapter_weights(result, model_chunks=model_chunks)
        return result

    def to_vllm_lora_tensors(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        adapter_config: dict[str, Any],
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        return _qwen4_to_vllm_lora_tensors(tensors, adapter_config=adapter_config)

    def from_vllm_lora_tensors(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        adapter_config: dict[str, Any],
    ) -> dict[str, torch.Tensor]:
        return _qwen4_from_vllm_lora_tensors(tensors, adapter_config=adapter_config)


def ensure_qwen4_bridge_registered() -> None:
    from art.megatron.qwen4.bridge import (
        ensure_qwen4_bridge_registered as _ensure_qwen4_bridge_registered,
    )

    _ensure_qwen4_bridge_registered()


QWEN4_MOE_HANDLER = Qwen4MoeHandler()

__all__ = [
    "QWEN4_MOE_HANDLER",
    "Qwen4MoeHandler",
    "ensure_qwen4_bridge_registered",
]
