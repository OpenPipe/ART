from collections.abc import Callable, Sequence
import math
from typing import Any

from megatron.bridge.models.conversion.model_bridge import MegatronWeightTuple
from megatron.bridge.models.conversion.peft_bridge import AdapterWeight
from megatron.core.transformer.transformer_layer import TransformerLayer
import torch

from art.megatron.lora import (
    ComponentwiseColumnParallelLinearLoRA,
    GatedDeltaNetInProjLoRA,
    LoRA,
    MLPExpertsLinearFC1LoRA,
    MLPExpertsLinearFC2LoRA,
    ReplicatedLinearLoRA,
    RowParallelLinearLoRA,
    SelfAttentionLinearProjLoRA,
    SelfAttentionLinearQKVLoRA,
    SharedExpertsLinearFC1LoRA,
    SharedExpertsLinearFC2LoRA,
    lora_factor_view,
)
from art.megatron.weights.param_name_canonicalization import canonical_art_param_name


def _adapter_alpha_dim(lora: LoRA) -> tuple[int, int]:
    dim = int(lora.A_T.shape[-1])
    alpha = float(lora.scale) * dim
    rounded_alpha = round(alpha)
    assert math.isclose(alpha, rounded_alpha)
    return rounded_alpha, dim


def _adapter_tensors(
    lora: LoRA,
    expert_idx: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    a_t = lora_factor_view(lora.A_T, expert_idx)
    b_t = lora_factor_view(lora.B_T, expert_idx)
    return a_t.transpose(-1, -2).contiguous(), b_t.transpose(-1, -2).contiguous()


def _adapter_weight(
    *,
    base_prefix: str,
    adapter_key: str | None,
    alpha: int,
    dim: int,
    linear_in: torch.Tensor,
    linear_out: torch.Tensor,
) -> AdapterWeight:
    adapter_suffix = "" if adapter_key is None else f".{adapter_key}"
    param_prefix = f"{base_prefix}.adapter{adapter_suffix}"
    return AdapterWeight(
        global_base_prefix=base_prefix,
        adapter_key=adapter_key,
        alpha=alpha,
        dim=dim,
        linear_in_weight=MegatronWeightTuple(
            param_name=f"{param_prefix}.linear_in.weight",
            weight=linear_in,
            vp_stage=0,
        ),
        linear_out_weight=MegatronWeightTuple(
            param_name=f"{param_prefix}.linear_out.weight",
            weight=linear_out,
            vp_stage=0,
        ),
    )


def _simple_adapter_weight(
    base_prefix: str,
    lora: LoRA,
    *,
    adapter_key: str | None = None,
    expert_idx: int | None = None,
) -> AdapterWeight:
    alpha, dim = _adapter_alpha_dim(lora)
    linear_in, linear_out = _adapter_tensors(lora, expert_idx)
    return _adapter_weight(
        base_prefix=base_prefix,
        adapter_key=adapter_key,
        alpha=alpha,
        dim=dim,
        linear_in=linear_in,
        linear_out=linear_out,
    )


def _zero_adapter_weight(
    *,
    base_prefix: str,
    adapter_key: str,
    input_dim: int,
    output_dim: int,
    like: torch.Tensor,
) -> AdapterWeight:
    return _adapter_weight(
        base_prefix=base_prefix,
        adapter_key=adapter_key,
        alpha=1,
        dim=1,
        linear_in=like.new_zeros((1, input_dim)),
        linear_out=like.new_zeros((output_dim, 1)),
    )


def _fused_adapter_weight(
    base_prefix: str,
    *items: tuple[LoRA, int | None],
    adapter_key: str | None = None,
) -> AdapterWeight:
    pairs = [_adapter_tensors(lora, expert) for lora, expert in items]
    scale = float(items[0][0].scale)
    assert all(math.isclose(float(lora.scale), scale) for lora, _ in items)
    total_dim = sum(int(a.shape[0]) for a, _ in pairs)
    return _adapter_weight(
        base_prefix=base_prefix,
        adapter_key=adapter_key,
        alpha=round(scale * total_dim),
        dim=total_dim,
        linear_in=torch.cat([a for a, _ in pairs], dim=0),
        linear_out=torch.block_diag(*[b for _, b in pairs]),
    )


def _set_adapter_weights(
    out: dict[str, list[Any]],
    base_prefix: str,
    *weights: AdapterWeight,
    weight_suffix: str = ".weight",
) -> None:
    out[f"{base_prefix}{weight_suffix}"] = list(weights)


def _set_expert_adapter_weights(
    out: dict[str, list[Any]],
    base_prefix: str,
    lora: LoRA,
    build_weight: Callable[[int], AdapterWeight],
) -> None:
    for local_expert_idx, logical_expert_idx in enumerate(lora.expert_ids):
        if logical_expert_idx is None:
            continue
        _set_adapter_weights(
            out,
            base_prefix,
            build_weight(local_expert_idx),
            weight_suffix=f".weight{local_expert_idx + lora._expert_offset}",
        )


def _set_lora_weights(
    out: dict[str, list[Any]],
    base_prefix: str,
    *items: tuple[LoRA | None, str | None],
) -> None:
    weights = [
        _simple_adapter_weight(base_prefix, lora, adapter_key=adapter_key)
        for lora, adapter_key in items
        if lora is not None
    ]
    if not weights:
        return
    _set_adapter_weights(
        out,
        base_prefix,
        *weights,
    )


def layer_base_prefix(
    module: Any,
    *,
    module_name: str | None = None,
) -> str:
    if module_name is not None:
        canonical_name = canonical_art_param_name(module_name)
        if canonical_name.startswith(
            ("decoder.layers.", "language_model.decoder.layers.")
        ):
            return canonical_name
    return f"language_model.decoder.layers.{module.layer_number - 1}"


def build_mamba_stack_adapter_weights(
    model_chunks: Sequence[Any],
) -> dict[str, list[Any]]:
    from megatron.core.ssm.mamba_layer import MambaLayer
    from megatron.core.transformer.transformer_layer import MoETransformerLayer

    adapter_weights_by_base: dict[str, list[Any]] = {}
    for chunk in model_chunks:
        for module_name, module in chunk.named_modules():
            if not isinstance(module, (MambaLayer, TransformerLayer)):
                continue
            layer_prefix = layer_base_prefix(module, module_name=module_name)
            if isinstance(module, MambaLayer):
                add_mamba_mixer_adapter_weights(
                    adapter_weights_by_base,
                    layer_prefix=layer_prefix,
                    mixer=module.mixer,
                )
            elif isinstance(module, MoETransformerLayer):
                add_grouped_moe_adapter_weights(
                    adapter_weights_by_base,
                    layer_prefix=layer_prefix,
                    experts=module.mlp.experts,
                )
                add_latent_moe_adapter_weights(
                    adapter_weights_by_base,
                    layer_prefix=layer_prefix,
                    mlp=module.mlp,
                )
                shared_experts = getattr(module.mlp, "shared_experts", None)
                if shared_experts is not None:
                    add_shared_experts_adapter_weights(
                        adapter_weights_by_base,
                        layer_prefix=layer_prefix,
                        shared_experts=shared_experts,
                    )
            else:
                add_standard_self_attention_adapter_weights(
                    adapter_weights_by_base,
                    layer_prefix=layer_prefix,
                    self_attention=module.self_attention,
                )
    add_lm_head_adapter_weights(adapter_weights_by_base, model_chunks=model_chunks)
    return adapter_weights_by_base


def build_transformer_layer_adapter_weights(
    model_chunks: Sequence[Any],
    grouped_moe: bool = False,
    language_layers_only: bool = False,
) -> dict[str, list[Any]]:
    layer_filter = None
    if language_layers_only:
        from art.megatron.lora import (
            _is_language_transformer_layer_name as layer_filter,
        )

    add_mlp_adapter_weights = (
        _add_moe_mlp_adapter_weights_for_layer
        if grouped_moe
        else _add_dense_mlp_adapter_weights_for_layer
    )
    adapter_weights_by_base: dict[str, list[Any]] = {}
    for chunk in model_chunks:
        for module_name, module in chunk.named_modules():
            if not isinstance(module, TransformerLayer):
                continue
            if layer_filter is not None and not layer_filter(module_name):
                continue
            layer_prefix = layer_base_prefix(module, module_name=module_name)
            add_self_attention_adapter_weights(
                adapter_weights_by_base,
                layer_prefix=layer_prefix,
                self_attention=module.self_attention,
            )
            add_mlp_adapter_weights(adapter_weights_by_base, layer_prefix, module)
    return adapter_weights_by_base


def add_self_attention_adapter_weights(
    adapter_weights_by_base: dict[str, list[Any]],
    *,
    layer_prefix: str,
    self_attention: Any,
) -> None:
    for attr in ("linear_proj", "out_proj"):
        linear_proj = getattr(self_attention, attr, None)
        if isinstance(linear_proj, SelfAttentionLinearProjLoRA):
            base_prefix = f"{layer_prefix}.self_attention.{attr}"
            _set_lora_weights(
                adapter_weights_by_base,
                base_prefix,
                (linear_proj.lora, None),
            )

    linear_qkv = getattr(self_attention, "linear_qkv", None)
    if isinstance(linear_qkv, SelfAttentionLinearQKVLoRA):
        base_prefix = f"{layer_prefix}.self_attention.linear_qkv"
        _set_lora_weights(
            adapter_weights_by_base,
            base_prefix,
            (linear_qkv.q_proj_lora, "adapter_q"),
            (linear_qkv.k_proj_lora, "adapter_k"),
            (linear_qkv.v_proj_lora, "adapter_v"),
        )

    in_proj = getattr(self_attention, "in_proj", None)
    if isinstance(in_proj, GatedDeltaNetInProjLoRA):
        base_prefix = f"{layer_prefix}.self_attention.in_proj"
        first_lora = in_proj.q_lora if in_proj.split_qkv else in_proj.qkv_lora
        input_dim = int(first_lora.A_T.shape[-2])
        qkv_weight = (
            _fused_adapter_weight(
                base_prefix,
                *((getattr(in_proj, f"{part}_lora"), None) for part in ("q", "k", "v")),
                adapter_key="adapter_qkv",
            )
            if in_proj.split_qkv
            else _simple_adapter_weight(
                base_prefix, in_proj.qkv_lora, adapter_key="adapter_qkv"
            )
        )
        output_dim = int(in_proj.num_value_heads_per_partition)
        _set_adapter_weights(
            adapter_weights_by_base,
            base_prefix,
            qkv_weight,
            _simple_adapter_weight(
                base_prefix, in_proj.z_lora, adapter_key="adapter_z"
            ),
            *(
                _zero_adapter_weight(
                    base_prefix=base_prefix,
                    adapter_key=adapter_key,
                    input_dim=input_dim,
                    output_dim=output_dim,
                    like=first_lora.B_T,
                )
                for adapter_key in ("adapter_b", "adapter_a")
            ),
        )


def add_standard_self_attention_adapter_weights(
    adapter_weights_by_base: dict[str, list[Any]],
    *,
    layer_prefix: str,
    self_attention: Any,
) -> None:
    add_self_attention_adapter_weights(
        adapter_weights_by_base,
        layer_prefix=layer_prefix,
        self_attention=self_attention,
    )


def add_mamba_mixer_adapter_weights(
    adapter_weights_by_base: dict[str, list[Any]],
    *,
    layer_prefix: str,
    mixer: Any,
) -> None:
    in_proj = getattr(mixer, "in_proj", None)
    if isinstance(in_proj, ComponentwiseColumnParallelLinearLoRA):
        base_prefix = f"{layer_prefix}.mixer.in_proj"
        _set_adapter_weights(
            adapter_weights_by_base,
            base_prefix,
            _simple_adapter_weight(base_prefix, in_proj.lora),
        )
    out_proj = getattr(mixer, "out_proj", None)
    if isinstance(out_proj, RowParallelLinearLoRA):
        base_prefix = f"{layer_prefix}.mixer.out_proj"
        _set_adapter_weights(
            adapter_weights_by_base,
            base_prefix,
            _simple_adapter_weight(base_prefix, out_proj.lora),
        )


def _add_dense_mlp_adapter_weights_for_layer(
    adapter_weights_by_base: dict[str, list[Any]],
    layer_prefix: str,
    module: Any,
) -> None:
    from art.megatron.model_support.handlers.default_dense import _require_dense_mlp

    _require_dense_mlp(module)
    add_split_mlp_adapter_weights(
        adapter_weights_by_base,
        f"{layer_prefix}.mlp",
        module.mlp,
    )


def _add_moe_mlp_adapter_weights_for_layer(
    adapter_weights_by_base: dict[str, list[Any]],
    layer_prefix: str,
    module: Any,
) -> None:
    from art.megatron.model_support.handlers.default_dense import _require_moe_experts

    add_grouped_moe_adapter_weights(
        adapter_weights_by_base,
        layer_prefix=layer_prefix,
        experts=_require_moe_experts(module),
    )
    shared_experts = getattr(module.mlp, "shared_experts", None)
    if shared_experts is not None:
        add_split_mlp_adapter_weights(
            adapter_weights_by_base,
            f"{layer_prefix}.mlp.shared_experts",
            shared_experts,
        )


def add_grouped_moe_adapter_weights(
    adapter_weights_by_base: dict[str, list[Any]],
    *,
    layer_prefix: str,
    experts: Any,
) -> None:
    linear_fc1 = getattr(experts, "linear_fc1", None)
    base_prefix = f"{layer_prefix}.mlp.experts.linear_fc1"
    if isinstance(linear_fc1, MLPExpertsLinearFC1LoRA):
        if linear_fc1.non_gated:
            lora = linear_fc1.up_lora
            build_weight = lambda local_expert_idx: _simple_adapter_weight(
                base_prefix,
                linear_fc1.up_lora,
                expert_idx=local_expert_idx,
            )
        elif linear_fc1.fused_gate_up:
            lora = linear_fc1.lora
            build_weight = lambda local_expert_idx: _simple_adapter_weight(
                base_prefix,
                linear_fc1.lora,
                expert_idx=local_expert_idx,
            )
        else:
            lora = linear_fc1.gate_lora
            build_weight = lambda local_expert_idx: _fused_adapter_weight(
                base_prefix,
                (linear_fc1.gate_lora, local_expert_idx),
                (linear_fc1.up_lora, local_expert_idx),
            )
        _set_expert_adapter_weights(
            adapter_weights_by_base,
            base_prefix,
            lora,
            build_weight,
        )

    linear_fc2 = getattr(experts, "linear_fc2", None)
    if isinstance(linear_fc2, MLPExpertsLinearFC2LoRA):
        base_prefix = f"{layer_prefix}.mlp.experts.linear_fc2"
        _set_expert_adapter_weights(
            adapter_weights_by_base,
            base_prefix,
            linear_fc2.lora,
            lambda local_expert_idx: _simple_adapter_weight(
                base_prefix,
                linear_fc2.lora,
                expert_idx=local_expert_idx,
            ),
        )


def add_dense_mlp_adapter_weights(
    adapter_weights_by_base: dict[str, list[Any]],
    *,
    layer_prefix: str,
    mlp: Any,
) -> None:
    add_split_mlp_adapter_weights(
        adapter_weights_by_base,
        f"{layer_prefix}.mlp",
        mlp,
    )


def add_latent_moe_adapter_weights(
    adapter_weights_by_base: dict[str, list[Any]],
    *,
    layer_prefix: str,
    mlp: Any,
) -> None:
    """Export LatentMoE ``fc1_latent_proj`` / ``fc2_latent_proj`` LoRA weights."""
    for attr in ("fc1_latent_proj", "fc2_latent_proj"):
        proj = getattr(mlp, attr, None)
        if isinstance(proj, ReplicatedLinearLoRA):
            base_prefix = f"{layer_prefix}.mlp.{attr}"
            _set_adapter_weights(
                adapter_weights_by_base,
                base_prefix,
                _simple_adapter_weight(base_prefix, proj.lora),
            )


def add_shared_experts_adapter_weights(
    adapter_weights_by_base: dict[str, list[Any]],
    *,
    layer_prefix: str,
    shared_experts: Any,
) -> None:
    add_split_mlp_adapter_weights(
        adapter_weights_by_base,
        f"{layer_prefix}.mlp.shared_experts",
        shared_experts,
    )


def add_split_mlp_adapter_weights(
    adapter_weights_by_base: dict[str, list[Any]],
    base_prefix: str,
    mlp: Any,
) -> None:
    linear_fc1 = getattr(mlp, "linear_fc1", None)
    if isinstance(linear_fc1, SharedExpertsLinearFC1LoRA):
        fc1_prefix = f"{base_prefix}.linear_fc1"
        if linear_fc1.non_gated:
            _set_adapter_weights(
                adapter_weights_by_base,
                fc1_prefix,
                _simple_adapter_weight(fc1_prefix, linear_fc1.up_lora),
            )
        else:
            _set_lora_weights(
                adapter_weights_by_base,
                fc1_prefix,
                (linear_fc1.gate_lora, "adapter_gate"),
                (linear_fc1.up_lora, "adapter_up"),
            )

    linear_fc2 = getattr(mlp, "linear_fc2", None)
    if isinstance(linear_fc2, SharedExpertsLinearFC2LoRA):
        fc2_prefix = f"{base_prefix}.linear_fc2"
        _set_adapter_weights(
            adapter_weights_by_base,
            fc2_prefix,
            _simple_adapter_weight(fc2_prefix, linear_fc2.row_parallel_lora.lora),
        )


def add_lm_head_adapter_weights(
    adapter_weights_by_base: dict[str, list[Any]],
    *,
    model_chunks: Sequence[Any],
) -> None:
    """Export ``output_layer.lm_head_lora`` (or legacy ``_stark_unembed``) weights."""
    from art.megatron.training.model_chunks import unwrap_language_model

    for chunk in model_chunks:
        lang_model = unwrap_language_model(chunk)
        output_layer = getattr(lang_model, "output_layer", None)
        if output_layer is None:
            continue
        lora = getattr(output_layer, "lm_head_lora", None) or getattr(
            output_layer, "_stark_unembed", None
        )
        if lora is not None:
            adapter_weights_by_base["output_layer.weight"] = [
                _simple_adapter_weight("output_layer", lora)
            ]
