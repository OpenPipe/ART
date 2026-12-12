"""Hybrid GDN / Full-Attention / MoE selective activation recomputation.

Provides per-layer and submodule-level activation checkpointing policies for
high-HBM GPU tiers (H200 141 GiB, B200 192 GiB, B300 288 GiB) where Megatron's
built-in ``recompute_granularity="full"`` leaves large HBM headroom unused
while paying redundant forward FLOPs, and Megatron's built-in
``recompute_granularity="selective"`` lacks per-layer hybrid GDN / full-attention
control.

Supported ``ART_MEGATRON_SELECTIVE_RECOMPUTE_POLICY`` specs:
  - ``""`` / ``"none"`` / ``"off"`` / ``"default"``: disabled (stock Megatron recompute)
  - ``"core_attn_keep[:K][+ln]"``: on the last ``K`` full-attention layers
    (default: all), keep ONLY ``core_attention`` (Flash/FlexAttention + CP)
    uncheckpointed while checkpointing QKV+RoPE, output-gate+linear_proj, and
    ``mlp``; keep all GDN layers full-checkpointed.
  - ``"full_attn_only[:K][+ln]"``: on the last ``K`` full-attention layers
    (default: all), keep full ``self_attention`` uncheckpointed while
    checkpointing ``mlp``; keep all GDN layers full-checkpointed.
  - ``"skip_full_attn[:K][+moe_act][+ln]"``: skip full-layer recompute on the
    last ``K`` full-attention layers (default: all); keep all GDN layers
    full-checkpointed.
  - ``"mlp_keep_only[:M][+moe_act][+ln]"``: keep ``mlp`` uncheckpointed on the
    last ``M`` layers (default: all) while checkpointing ALL ``self_attention``
    (both GDN and full-attention).
  - ``"core_attn_plus_moe[:M][+moe_act][+ln]"``: ``core_attn_keep`` on all
    full-attention layers + keep ``mlp`` uncheckpointed on the last ``M``
    layers (default: all); GDN ``self_attention`` stays checkpointed.
  - ``"block:<N>[+moe_act][+ln]"``: full-checkpoint the first ``N`` layers and
    skip recompute on the remaining ``L - N`` layers.
  - ``"skip_attn_then_last[:K][+moe_act][+ln]"``: skip full-layer recompute on
    all full-attention layers plus the last ``K`` GDN layers (default: 0).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
import logging
from types import MethodType
from typing import TYPE_CHECKING, Any, Literal, cast

if TYPE_CHECKING:
    from torch import Tensor

_logger = logging.getLogger(__name__)

PolicyName = Literal[
    "block",
    "skip_full_attn",
    "skip_attn_then_last",
    "full_attn_only",
    "core_attn_keep",
    "core_attn_plus_moe",
    "mlp_keep_only",
]

LayerRecomputeMode = Literal[
    "full",
    "none",
    "attn_keep",
    "core_attn_keep",
    "mlp_keep",
    "core_attn_and_mlp_keep",
    "qwen4_mlp_only",
]

_NONE_POLICIES = frozenset(
    {"", "none", "null", "off", "disable", "disabled", "default"}
)
_ALLOWED_FLAGS = frozenset({"moe_act", "ln"})
_MLP_UNCHECKPOINTED_POLICIES = frozenset(
    {
        "block",
        "skip_full_attn",
        "skip_attn_then_last",
        "core_attn_plus_moe",
        "mlp_keep_only",
    }
)
_SUPPORTED_POLICY_NAMES: frozenset[str] = frozenset(
    {
        "block",
        "skip_full_attn",
        "skip_attn_then_last",
        "full_attn_only",
        "core_attn_keep",
        "core_attn_plus_moe",
        "mlp_keep_only",
    }
)


@dataclass(frozen=True)
class ParsedSelectiveRecomputePolicy:
    raw: str
    name: PolicyName
    count: int | None = None
    recompute_moe_act: bool = False
    recompute_layernorm: bool = False


@dataclass(frozen=True)
class LayerRecomputeSpec:
    mode: LayerRecomputeMode = "full"
    recompute_layernorm: bool = False
    recompute_moe_act: bool = False


@dataclass(frozen=True)
class SelectiveRecomputePlan:
    policy: str
    layer_specs: tuple[LayerRecomputeSpec, ...]

    @property
    def has_overrides(self) -> bool:
        return any(spec.mode != "full" for spec in self.layer_specs)

    def summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for spec in self.layer_specs:
            key = spec.mode
            if spec.recompute_moe_act:
                key += "+moe_act"
            if spec.recompute_layernorm:
                key += "+ln"
            counts[key] = counts.get(key, 0) + 1
        return counts


def parse_selective_recompute_policy(
    policy: str | None,
) -> ParsedSelectiveRecomputePolicy | None:
    """Parse and strictly validate a selective recompute policy string."""
    if policy is None:
        return None
    normalized = policy.strip().lower()
    if normalized in _NONE_POLICIES:
        return None

    raw_parts = normalized.split("+")
    if any(not part.strip() for part in raw_parts):
        raise ValueError(
            f"Malformed ART_MEGATRON_SELECTIVE_RECOMPUTE_POLICY (empty '+' segment): {policy!r}"
        )
    parts = [part.strip() for part in raw_parts]
    base = parts[0]
    raw_flags = parts[1:]
    flags = set(raw_flags)
    if len(flags) != len(raw_flags):
        raise ValueError(f"Duplicate selective recompute flags in {policy!r}")
    unknown_flags = flags - _ALLOWED_FLAGS
    if unknown_flags:
        raise ValueError(
            f"Unknown selective recompute flags {sorted(unknown_flags)} in {policy!r}"
        )

    colon_parts = base.split(":")
    if len(colon_parts) > 2:
        raise ValueError(
            f"Malformed ART_MEGATRON_SELECTIVE_RECOMPUTE_POLICY (multiple ':'): {policy!r}"
        )
    name = colon_parts[0].strip()
    if name not in _SUPPORTED_POLICY_NAMES:
        raise ValueError(
            f"Unsupported ART_MEGATRON_SELECTIVE_RECOMPUTE_POLICY: {policy!r}"
        )

    count: int | None = None
    if len(colon_parts) == 2:
        raw_count = colon_parts[1].strip()
        if not raw_count:
            raise ValueError(
                f"Missing layer count after ':' in selective recompute policy {policy!r}"
            )
        try:
            count = int(raw_count)
        except ValueError as exc:
            raise ValueError(
                f"Invalid layer count {raw_count!r} in selective recompute policy {policy!r}"
            ) from exc
        if count < 0:
            raise ValueError(
                f"Selective recompute layer count {count} must be >= 0 in {policy!r}"
            )
    elif name == "block":
        raise ValueError(
            f"'block' policy requires an explicit layer count 'block:<N>', got {policy!r}"
        )

    recompute_moe_act = "moe_act" in flags
    if recompute_moe_act and name not in _MLP_UNCHECKPOINTED_POLICIES:
        raise ValueError(
            f"'+moe_act' flag is not valid with {name!r} (all MLPs are checkpointed) in {policy!r}"
        )

    return ParsedSelectiveRecomputePolicy(
        raw=normalized,
        name=cast(PolicyName, name),
        count=count,
        recompute_moe_act=recompute_moe_act,
        recompute_layernorm="ln" in flags,
    )


def _resolve_count(
    count: int | None,
    *,
    default: int,
    maximum: int,
    policy: str,
) -> int:
    value = default if count is None else count
    if value < 0 or value > maximum:
        raise ValueError(
            f"Selective recompute layer count {value} out of range [0, {maximum}] "
            f"in {policy!r}"
        )
    return value


def build_selective_recompute_plan(
    policy: str | None,
    *,
    layer_is_gdn: Sequence[bool],
) -> SelectiveRecomputePlan | None:
    """Resolve a policy string into per-layer recompute specifications."""
    parsed = parse_selective_recompute_policy(policy)
    if parsed is None:
        return None

    num_layers = len(layer_is_gdn)
    if num_layers == 0:
        return None

    gdn_indices = [i for i, is_gdn in enumerate(layer_is_gdn) if is_gdn]
    full_indices = [i for i, is_gdn in enumerate(layer_is_gdn) if not is_gdn]
    specs = [LayerRecomputeSpec(mode="full") for _ in range(num_layers)]
    moe_act = parsed.recompute_moe_act
    use_ln = parsed.recompute_layernorm

    if parsed.name == "block":
        keep_ckpt = _resolve_count(
            parsed.count, default=num_layers, maximum=num_layers, policy=parsed.raw
        )
        for i in range(keep_ckpt, num_layers):
            specs[i] = LayerRecomputeSpec(
                mode="none",
                recompute_layernorm=use_ln,
                recompute_moe_act=moe_act,
            )

    elif parsed.name == "skip_full_attn":
        keep_count = _resolve_count(
            parsed.count,
            default=len(full_indices),
            maximum=len(full_indices),
            policy=parsed.raw,
        )
        if keep_count > 0:
            for i in full_indices[-keep_count:]:
                specs[i] = LayerRecomputeSpec(
                    mode="none",
                    recompute_layernorm=use_ln,
                    recompute_moe_act=moe_act,
                )

    elif parsed.name == "skip_attn_then_last":
        extra_gdn = _resolve_count(
            parsed.count, default=0, maximum=len(gdn_indices), policy=parsed.raw
        )
        for i in full_indices:
            specs[i] = LayerRecomputeSpec(
                mode="none",
                recompute_layernorm=use_ln,
                recompute_moe_act=moe_act,
            )
        if extra_gdn > 0:
            for i in gdn_indices[-extra_gdn:]:
                specs[i] = LayerRecomputeSpec(
                    mode="none",
                    recompute_layernorm=use_ln,
                    recompute_moe_act=moe_act,
                )

    elif parsed.name == "full_attn_only":
        keep_count = _resolve_count(
            parsed.count,
            default=len(full_indices),
            maximum=len(full_indices),
            policy=parsed.raw,
        )
        if keep_count > 0:
            for i in full_indices[-keep_count:]:
                specs[i] = LayerRecomputeSpec(
                    mode="attn_keep",
                    recompute_layernorm=use_ln,
                )

    elif parsed.name == "core_attn_keep":
        keep_count = _resolve_count(
            parsed.count,
            default=len(full_indices),
            maximum=len(full_indices),
            policy=parsed.raw,
        )
        if keep_count > 0:
            for i in full_indices[-keep_count:]:
                specs[i] = LayerRecomputeSpec(
                    mode="core_attn_keep",
                    recompute_layernorm=use_ln,
                )

    elif parsed.name == "core_attn_plus_moe":
        keep_mlp_count = _resolve_count(
            parsed.count, default=num_layers, maximum=num_layers, policy=parsed.raw
        )
        keep_mlp_set = set(range(num_layers - keep_mlp_count, num_layers))
        for i in range(num_layers):
            is_full = not layer_is_gdn[i]
            keep_mlp = i in keep_mlp_set
            if is_full and keep_mlp:
                specs[i] = LayerRecomputeSpec(
                    mode="core_attn_and_mlp_keep",
                    recompute_layernorm=use_ln,
                    recompute_moe_act=moe_act,
                )
            elif is_full:
                specs[i] = LayerRecomputeSpec(
                    mode="core_attn_keep",
                    recompute_layernorm=use_ln,
                )
            elif keep_mlp:
                specs[i] = LayerRecomputeSpec(
                    mode="mlp_keep",
                    recompute_layernorm=use_ln,
                    recompute_moe_act=moe_act,
                )

    elif parsed.name == "mlp_keep_only":
        keep_mlp_count = _resolve_count(
            parsed.count, default=num_layers, maximum=num_layers, policy=parsed.raw
        )
        if keep_mlp_count > 0:
            for i in range(num_layers - keep_mlp_count, num_layers):
                specs[i] = LayerRecomputeSpec(
                    mode="mlp_keep",
                    recompute_layernorm=use_ln,
                    recompute_moe_act=moe_act,
                )

    return SelectiveRecomputePlan(policy=parsed.raw, layer_specs=tuple(specs))


def _checkpoint_tensor_only_call(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    distribute_saved_activations: bool = False,
) -> Any:
    """Run ``fn(*args, **kwargs)`` through Megatron's checkpoint passing only Tensors.

    ``tensor_parallel.checkpoint`` saves all positional inputs via
    ``ctx.save_for_backward``, which rejects non-Tensor objects such as
    ``PrefixTreeAttentionState`` or ``PackedSeqParams``. Keep non-Tensors in the
    closure and forward every Tensor argument through the checkpoint boundary.
    """
    from megatron.core import tensor_parallel
    import torch

    tensor_args: list[Tensor] = []
    arg_slots: list[tuple[bool, int | Any]] = []
    for value in args:
        if isinstance(value, torch.Tensor):
            arg_slots.append((True, len(tensor_args)))
            tensor_args.append(value)
        else:
            arg_slots.append((False, value))

    kw_slots: list[tuple[str, bool, int | Any]] = []
    for key, value in kwargs.items():
        if isinstance(value, torch.Tensor):
            kw_slots.append((key, True, len(tensor_args)))
            tensor_args.append(value)
        elif isinstance(value, tuple) and any(
            isinstance(v, torch.Tensor) for v in value
        ):
            sub_slots: list[tuple[bool, int | Any]] = []
            for item in value:
                if isinstance(item, torch.Tensor):
                    sub_slots.append((True, len(tensor_args)))
                    tensor_args.append(item)
                else:
                    sub_slots.append((False, item))
            kw_slots.append((key, False, ("__tensor_tuple__", tuple(sub_slots))))
        else:
            kw_slots.append((key, False, value))

    def _reconstruct(
        tensors: tuple[Tensor, ...],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        rebuilt_args = tuple(tensors[val] if is_t else val for is_t, val in arg_slots)
        rebuilt_kwargs: dict[str, Any] = {}
        for key, is_t, val in kw_slots:
            if is_t:
                rebuilt_kwargs[key] = tensors[val]
            elif (
                isinstance(val, tuple)
                and len(val) == 2
                and val[0] == "__tensor_tuple__"
            ):
                rebuilt_kwargs[key] = tuple(
                    tensors[sub_v] if sub_t else sub_v for sub_t, sub_v in val[1]
                )
            else:
                rebuilt_kwargs[key] = val
        return rebuilt_args, rebuilt_kwargs

    none_mask_box: list[tuple[bool, ...] | None] = [None]
    is_tuple_box: list[bool] = [False]

    def _forward(*tensors: Tensor) -> Any:
        rebuilt_args, rebuilt_kwargs = _reconstruct(tensors)
        out = fn(*rebuilt_args, **rebuilt_kwargs)
        if isinstance(out, tuple):
            is_tuple_box[0] = True
            non_none = tuple(item for item in out if item is not None)
            none_mask_box[0] = tuple(item is None for item in out)
            if len(non_none) == 1:
                return non_none[0]
            return non_none
        is_tuple_box[0] = False
        return out

    result = tensor_parallel.checkpoint(
        _forward,
        distribute_saved_activations,
        *tensor_args,
    )
    if not is_tuple_box[0]:
        return result
    none_mask = none_mask_box[0]
    assert none_mask is not None
    non_none_results = result if isinstance(result, tuple) else (result,)
    it = iter(non_none_results)
    return tuple(None if is_none else next(it) for is_none in none_mask)


def _install_checkpointed_self_attention(self_attention: Any) -> None:
    """Wrap ``self_attention.forward`` with tensor-safe activation checkpointing."""
    import torch

    if getattr(self_attention, "_art_ckpt_self_attn_installed", False):
        return
    orig_forward = self_attention.forward

    @torch.compiler.disable
    def _checkpointed_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not self.training or not torch.is_grad_enabled():
            return orig_forward(*args, **kwargs)
        return _checkpoint_tensor_only_call(orig_forward, args, kwargs)

    self_attention._art_ckpt_self_attn_orig_forward = orig_forward
    self_attention.forward = MethodType(_checkpointed_forward, self_attention)
    self_attention._art_ckpt_self_attn_installed = True


def _install_core_attn_keep_forward(self_attention: Any) -> bool:
    """Checkpoint QKV+RoPE and output-gate+linear_proj while keeping core_attention live.

    Retains only ``(hidden_in, query, key, value, gate, core_attn_out, lse)`` —
    eliminating 100% of O(T^2) Flash/FlexAttention + CP recompute at minimal
    activation HBM cost.
    """
    import torch

    if getattr(self_attention, "_art_core_attn_keep_installed", False):
        return True
    try:
        from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.attention import (
            Qwen3VLSelfAttention,
            apply_rotary_pos_emb_absolute,
        )
    except ImportError:
        return False
    if not isinstance(self_attention, Qwen3VLSelfAttention):
        return False

    orig_forward = self_attention.forward

    @torch.compiler.disable
    def _core_attn_keep_forward(
        self: Any,
        hidden_states: Tensor,
        attention_mask: Tensor | None,
        key_value_states: Tensor | None = None,
        inference_context: Any = None,
        rotary_pos_emb: Any = None,
        rotary_pos_cos: Tensor | None = None,
        rotary_pos_sin: Tensor | None = None,
        attention_bias: Any = None,
        packed_seq_params: Any = None,
        sequence_len_offset: int | None = None,
        *,
        inference_params: Any = None,
        rotary_pos_cos_sin: Tensor | None = None,
        packed_sequence_cp_metadata: Any = None,
    ) -> tuple[Tensor, Tensor | None]:
        if (
            not self.training
            or not torch.is_grad_enabled()
            or inference_context is not None
            or inference_params is not None
            or key_value_states is not None
            or rotary_pos_cos is not None
            or rotary_pos_sin is not None
            or rotary_pos_cos_sin is not None
            or self.config.flash_decode
        ):
            # megatron-core 0.20.1 Attention.forward grew `packed_sequence_cp_metadata`;
            # pass it on only when set so wrapped forwards without it keep working.
            extra_kwargs: dict[str, Any] = (
                {}
                if packed_sequence_cp_metadata is None
                else {"packed_sequence_cp_metadata": packed_sequence_cp_metadata}
            )
            return orig_forward(
                hidden_states,
                attention_mask,
                key_value_states=key_value_states,
                inference_context=inference_context,
                rotary_pos_emb=rotary_pos_emb,
                rotary_pos_cos=rotary_pos_cos,
                rotary_pos_sin=rotary_pos_sin,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,
                sequence_len_offset=sequence_len_offset,
                inference_params=inference_params,
                rotary_pos_cos_sin=rotary_pos_cos_sin,
                **extra_kwargs,
            )
        if packed_sequence_cp_metadata is not None:
            # Same contract as mcore Attention.forward_pre_attn_and_core_attn.
            raise ValueError(
                "core_attn_keep does not support packed-sequence chunkwise CP metadata; "
                "megatron-core Attention requires packed_sequence_cp_metadata=None."
            )

        from megatron.core import tensor_parallel

        no_rope = (
            self.config.no_rope_freq[self.layer_number - 1]
            if self.config.no_rope_freq
            else False
        )
        rpe = None if no_rope else rotary_pos_emb
        if rpe is not None and not isinstance(rpe, tuple):
            rpe = (rpe, rpe)
        q_pos_emb, k_pos_emb = rpe if rpe is not None else (None, None)

        if packed_seq_params is not None:
            cu_seqlens_q = (
                packed_seq_params.cu_seqlens_q_padded
                if packed_seq_params.cu_seqlens_q_padded is not None
                else packed_seq_params.cu_seqlens_q
            )
            cu_seqlens_kv = (
                packed_seq_params.cu_seqlens_kv_padded
                if packed_seq_params.cu_seqlens_kv_padded is not None
                else packed_seq_params.cu_seqlens_kv
            )
        else:
            cu_seqlens_q = cu_seqlens_kv = None

        has_gate = bool(self.config.attention_output_gate)
        has_q_rpe = isinstance(q_pos_emb, torch.Tensor)
        has_k_rpe = isinstance(k_pos_emb, torch.Tensor)

        # Stage 1 (CHECKPOINTED): QKV projection + Q/K layernorm + RoPE
        def _qkv_and_rope(*tensors: Tensor) -> tuple[Tensor, ...]:
            idx = 0
            h = tensors[idx]
            idx += 1
            q_emb = tensors[idx] if has_q_rpe else None
            if has_q_rpe:
                idx += 1
            k_emb = tensors[idx] if has_k_rpe else None
            if has_gate:
                q, k, v, g = self.get_query_key_value_tensors(h, None, output_gate=True)
            else:
                q, k, v = self.get_query_key_value_tensors(h, None)
                g = None
            if packed_seq_params is not None:
                q = q.squeeze(1)
                k = k.squeeze(1)
                v = v.squeeze(1)
            if q_emb is not None:
                q = apply_rotary_pos_emb_absolute(
                    q, q_emb, config=self.config, cu_seqlens=cu_seqlens_q
                )
            if k_emb is not None:
                k = apply_rotary_pos_emb_absolute(
                    k, k_emb, config=self.config, cu_seqlens=cu_seqlens_kv
                )
            return (q, k, v, g) if g is not None else (q, k, v)

        stage1_inputs: list[Tensor] = [hidden_states]
        if has_q_rpe:
            stage1_inputs.append(cast("Tensor", q_pos_emb))
        if has_k_rpe:
            stage1_inputs.append(cast("Tensor", k_pos_emb))

        stage1_out = tensor_parallel.checkpoint(
            _qkv_and_rope,
            False,
            *stage1_inputs,
        )
        if has_gate:
            query, key, value, gate = stage1_out
        else:
            query, key, value = stage1_out
            gate = None

        # Stage 2 (UNCHECKPOINTED): O(T^2) core attention (FA4/FlexAttn + CP)
        core_attn_out = self.core_attention(
            query,
            key,
            value,
            attention_mask,
            attn_mask_type=self.attn_mask_type,
            attention_bias=attention_bias,
            packed_seq_params=packed_seq_params,
        )
        if packed_seq_params is not None and packed_seq_params.qkv_format == "thd":
            core_attn_out = core_attn_out.reshape(core_attn_out.size(0), 1, -1)

        # Stage 3 (CHECKPOINTED): output gate + linear_proj
        has_bias_box: list[bool] = [False]

        def _gate_and_proj(*tensors: Tensor) -> Any:
            ctx = tensors[0]
            if gate is not None:
                ctx = self._apply_output_gate(ctx, tensors[1])
            out, bias = self.linear_proj(ctx)
            if bias is not None:
                has_bias_box[0] = True
                return out, bias
            has_bias_box[0] = False
            return out

        stage3_inputs = (core_attn_out, gate) if gate is not None else (core_attn_out,)
        stage3_out = tensor_parallel.checkpoint(
            _gate_and_proj,
            False,
            *stage3_inputs,
        )
        if has_bias_box[0]:
            output, bias = stage3_out
        else:
            output, bias = stage3_out, None
        return output, bias

    self_attention._art_core_attn_keep_orig_forward = orig_forward
    self_attention.forward = MethodType(_core_attn_keep_forward, self_attention)
    self_attention._art_core_attn_keep_installed = True
    return True


def _enable_mlp_recompute(layer: Any, enabled: bool) -> None:
    """Configure per-layer MLP / MoE checkpointing on one TransformerLayer."""
    from megatron.core.transformer.moe.moe_layer import MoELayer

    if isinstance(layer.mlp, MoELayer):
        layer.mlp.moe_layer_recompute = enabled
    else:
        layer.recompute_mlp = enabled


def _enable_moe_act_recompute(layer: Any, enabled: bool) -> None:
    """Configure TEGroupedMLP SwiGLU output-discarding recompute on one layer."""
    from megatron.core.transformer.moe.moe_layer import MoELayer

    if not isinstance(layer.mlp, MoELayer):
        return
    experts = getattr(layer.mlp, "experts", None)
    if experts is not None and hasattr(experts, "activation_recompute"):
        experts.activation_recompute = enabled


def _enable_layernorm_recompute(layer: Any, enabled: bool) -> None:
    """Configure input_layernorm and pre_mlp_layernorm CheckpointWithoutOutput."""
    from megatron.core.transformer.identity_op import IdentityOp

    if not enabled:
        layer.recompute_input_layernorm = False
        layer.recompute_pre_mlp_layernorm = False
        return
    if not isinstance(getattr(layer, "input_layernorm", None), IdentityOp):
        layer.recompute_input_layernorm = True
    if not isinstance(getattr(layer, "pre_mlp_layernorm", None), IdentityOp):
        layer.recompute_pre_mlp_layernorm = True


_SELECTIVE_DISPATCH_FLAG = "_art_selective_recompute_dispatch"
_ACTIVE_DYNAMIC_PLAN_VAR: ContextVar[SelectiveRecomputePlan | None] = ContextVar(
    "_art_active_dynamic_selective_recompute_plan", default=None
)


def _selective_checkpointed_forward(
    self: Any,
    hidden_states: Tensor,
    attention_mask: Tensor,
    context: Tensor | None,
    context_mask: Tensor | None,
    rotary_pos_emb: Any,
    attention_bias: Any,
    packed_seq_params: Any,
    use_inner_quantization_context: bool,
    padding_mask: Tensor | None = None,
    extract_layer_indices: set[int] | None = None,
    layer_offset: int = 0,
    cp_layout_state: Any = None,
    packed_sequence_cp_metadata: Any = None,
    input_ids: Tensor | None = None,
) -> Any:
    """Per-layer twin of megatron-core 0.20.1 ``recompute.checkpointed_forward``.

    Same signature and per-layer body as upstream (dual RoPE, CP layout state,
    hash-routing ``input_ids``, mHC ``inner_layer`` wrappers, residual observation),
    but each layer's checkpoint decision comes from the decoder's selective plan
    instead of ``recompute_method``/``recompute_num_layers``.
    """
    from megatron.core import recompute as recompute_mod
    from megatron.core import tensor_parallel
    from megatron.core.fp4_utils import get_fp4_context
    from megatron.core.fp8_utils import get_fp8_context
    from megatron.core.tensor_observation import observe_layer_residuals

    # Upstream hands this only to MambaLayer slots of a HybridStack; TransformerBlock
    # layers never take it.
    del packed_sequence_cp_metadata
    dyn_plan = _ACTIVE_DYNAMIC_PLAN_VAR.get()
    plan = (
        dyn_plan
        if dyn_plan is not None
        else cast(SelectiveRecomputePlan, self._art_selective_recompute_plan)
    )
    num_layers = int(self.num_layers_per_pipeline_rank)
    if len(plan.layer_specs) != num_layers or len(self.layers) != num_layers:
        raise RuntimeError(
            "ART selective recompute plan does not match the decoder: "
            f"plan={len(plan.layer_specs)} layers, decoder={len(self.layers)} layers, "
            f"num_layers_per_pipeline_rank={num_layers}."
        )
    if extract_layer_indices is None:
        extract_layer_indices = set()
    intermediate_hidden_states: list[Tensor] = []

    # Unpack RoPE like upstream: torch checkpoints cannot save tuples for backward.
    is_dual_rope = isinstance(rotary_pos_emb, (tuple, list))
    if is_dual_rope and len(rotary_pos_emb) != 2:
        raise ValueError("Dual RoPE input length is not equal to 2")
    rotary_pos_emb_local, rotary_pos_emb_global = (
        rotary_pos_emb if is_dual_rope else (None, rotary_pos_emb)
    )

    def _make_layer_forward(
        index: int, *, checkpoint_mlp_only: bool = False
    ) -> Callable[..., tuple[Tensor, Any]]:
        def _custom_forward(
            hidden_states: Tensor,
            attention_mask: Tensor,
            context: Tensor | None,
            context_mask: Tensor | None,
            rotary_pos_emb_local: Tensor | None,
            rotary_pos_emb_global: Tensor | None,
            padding_mask: Tensor | None = None,
            input_ids: Tensor | None = None,
        ) -> tuple[Tensor, Any]:
            layer = self.layers[index]
            layer_packed_seq_params = packed_seq_params
            if cp_layout_state is not None:
                hidden_states, layer_packed_seq_params = cp_layout_state.prepare_layer(
                    index, hidden_states
                )
            residual = hidden_states
            if use_inner_quantization_context and self.config.fp8:
                inner_ctx: Any = get_fp8_context(self.config, layer.layer_number - 1)
            elif use_inner_quantization_context and self.config.fp4:
                inner_ctx = get_fp4_context(self.config, layer.layer_number - 1)
            else:
                inner_ctx = nullcontext()
            layer_kwargs: dict[str, Any] = {
                "hidden_states": hidden_states,
                "attention_mask": attention_mask,
                "context": context,
                "context_mask": context_mask,
                "rotary_pos_emb": (
                    (rotary_pos_emb_local, rotary_pos_emb_global)
                    if is_dual_rope
                    else rotary_pos_emb_global
                ),
                "attention_bias": attention_bias,
                "inference_context": None,
                "packed_seq_params": layer_packed_seq_params,
                "padding_mask": padding_mask,
            }
            if checkpoint_mlp_only:
                layer_kwargs["checkpoint_mlp_only"] = True
            inner_layer = getattr(layer, "inner_layer", None)
            router = getattr(
                getattr(inner_layer if inner_layer is not None else layer, "mlp", None),
                "router",
                None,
            )
            if input_ids is not None and getattr(router, "is_hash_layer", False):
                layer_kwargs["input_ids"] = input_ids
            if inner_layer is not None:
                # mHC wrappers take the TransformerLayer execution inputs only.
                for key in ("context", "context_mask", "attention_bias"):
                    layer_kwargs.pop(key)
            with inner_ctx:
                hidden_states, context = layer(**layer_kwargs)
            observe_layer_residuals(layer, residual, hidden_states)
            if cp_layout_state is not None:
                hidden_states = cp_layout_state.finalize_layer(index, hidden_states)
            return hidden_states, context

        return _custom_forward

    for layer_idx, spec in enumerate(plan.layer_specs):
        fn = _make_layer_forward(
            layer_idx,
            checkpoint_mlp_only=(spec.mode == "qwen4_mlp_only"),
        )
        args = (
            hidden_states,
            attention_mask,
            context,
            context_mask,
            rotary_pos_emb_local,
            rotary_pos_emb_global,
            padding_mask,
            input_ids,
        )
        if spec.mode != "full":
            hidden_states, context = fn(*args)
        elif self.config.fp8 or self.config.fp4:
            # Same precision-aware checkpoint as upstream (resolved at call time so
            # ART's TE checkpoint context hooks stay active).
            te_checkpoint = recompute_mod.te_checkpoint
            if te_checkpoint is None:
                raise RuntimeError(
                    "FP8/FP4 selective recompute requires Transformer Engine."
                )
            hidden_states, context = te_checkpoint(
                fn,
                self.config.distribute_saved_activations,
                tensor_parallel.random.get_cuda_rng_tracker,
                self.pg_collection.tp,
                *args,
            )
        else:
            hidden_states, context = tensor_parallel.checkpoint(
                fn,
                self.config.distribute_saved_activations,
                *args,
            )
        if (layer_idx + layer_offset) in extract_layer_indices:
            intermediate_hidden_states.append(hidden_states)

    if len(extract_layer_indices) > 0:
        return hidden_states, intermediate_hidden_states
    return hidden_states


def _install_selective_checkpointed_forward_dispatch() -> None:
    """Wrap megatron-core's module-level ``transformer_block.checkpointed_forward``.

    megatron-core 0.20.1 removed ``TransformerBlock._checkpointed_forward``; the block
    forward calls ``transformer_block.checkpointed_forward(self, ...)``. Decoders that
    carry an ART selective plan take the per-layer path; all others are untouched.
    """
    from megatron.core.transformer import transformer_block

    original = getattr(transformer_block, "checkpointed_forward", None)
    if not callable(original):
        raise RuntimeError(
            "ART_MEGATRON_SELECTIVE_RECOMPUTE_POLICY requires megatron.core.transformer."
            "transformer_block.checkpointed_forward (megatron-core >= 0.20.1)."
        )
    if getattr(original, _SELECTIVE_DISPATCH_FLAG, False):
        return

    def dispatch(block: Any, *args: Any, **kwargs: Any) -> Any:
        if getattr(block, "_art_selective_recompute_plan", None) is not None:
            return _selective_checkpointed_forward(block, *args, **kwargs)
        qwen4_ctrl = getattr(block, "_art_qwen4_dynamic_ac_controller", None)
        if qwen4_ctrl is not None:
            hidden_states = args[0] if args else kwargs["hidden_states"]
            modes, _ = qwen4_ctrl.resolve_modes(block, hidden_states)
            if all(mode == "full" for mode in modes):
                return original(block, *args, **kwargs)
            dyn_plan = SelectiveRecomputePlan(
                policy="qwen4_dynamic",
                layer_specs=tuple(LayerRecomputeSpec(mode=mode) for mode in modes),
            )
            token = _ACTIVE_DYNAMIC_PLAN_VAR.set(dyn_plan)
            try:
                return _selective_checkpointed_forward(block, *args, **kwargs)
            finally:
                _ACTIVE_DYNAMIC_PLAN_VAR.reset(token)
        return original(block, *args, **kwargs)

    setattr(dispatch, _SELECTIVE_DISPATCH_FLAG, True)
    setattr(dispatch, "__wrapped__", original)
    transformer_block.checkpointed_forward = dispatch


def _reject_glm53_mhc_offload_conflict(decoder: Any) -> None:
    """Selective recompute replaces the checkpointed forward wholesale, so it would
    bypass the GLM-5.3 or DSV4.1 mHC pinned-host offload scope; refuse instead."""
    import torch

    for attr, label, env_name in (
        (
            "_art_glm53_mhc_offload_controller",
            "GLM-5.3",
            "ART_GLM53_MHC_OFFLOAD_LAYERS",
        ),
        ("_art_dsv41_mhc_offload_controller", "DSV4.1", "ART_DSV41_MHC_OFFLOAD_LAYERS"),
    ):
        controller = getattr(decoder, attr, None)
        if controller is None:
            continue
        offload_layers = controller.resolve_offload_layers(
            is_cuda=torch.cuda.is_available()
        )
        if offload_layers:
            raise ValueError(
                f"ART_MEGATRON_SELECTIVE_RECOMPUTE_POLICY cannot be combined with {label} "
                f"mHC pinned-host offload ({len(offload_layers)} layers): the selective "
                f"checkpointed forward would bypass the offload scope. Set "
                f"{env_name}=0 or disable the selective policy."
            )


def _install_decoder_selective_checkpointed_forward(
    decoder: Any,
    plan: SelectiveRecomputePlan,
) -> None:
    """Route this decoder's full-recompute forward through its per-layer plan."""
    _install_selective_checkpointed_forward_dispatch()
    decoder._art_selective_recompute_plan = plan


def _install_qwen4_dynamic_selective_ac(
    model_chunks: Sequence[Any],
) -> SelectiveRecomputePlan | None:
    """Register dynamic HBM-aware selective AC on decoders made of Qwen4 layers."""
    if not model_chunks:
        return None
    try:
        from megatron.core.transformer.transformer_block import TransformerBlock

        from art.megatron.qwen4.layer import (
            Qwen4DynamicAcController,
            Qwen4TransformerLayer,
            parse_qwen4_selective_ac_policy,
        )
        from art.megatron.qwen4.qsa_attention import Qwen4QSAAttention
    except ImportError:
        return None

    installed_any = False
    layer_count = 0
    for chunk in model_chunks:
        module: Any = chunk
        while hasattr(module, "module"):
            module = module.module
        lang_model = getattr(module, "language_model", module)
        decoder = getattr(lang_model, "decoder", None)
        if not isinstance(decoder, TransformerBlock):
            continue
        layers = list(decoder.layers)
        if not layers or not all(
            isinstance(layer, Qwen4TransformerLayer) for layer in layers
        ):
            continue
        # Validate env syntax eagerly when a Qwen4 decoder is present.
        policy = parse_qwen4_selective_ac_policy()
        if policy.mode == "full":
            continue
        if getattr(decoder.config, "recompute_granularity", None) != "full":
            continue
        layer_is_qsa = tuple(
            isinstance(getattr(layer, "self_attention", None), Qwen4QSAAttention)
            for layer in layers
        )
        layer_has_ple = tuple(
            getattr(layer, "ple", None) is not None for layer in layers
        )
        _install_selective_checkpointed_forward_dispatch()
        decoder._art_qwen4_dynamic_ac_controller = Qwen4DynamicAcController(
            layer_is_qsa=layer_is_qsa,
            layer_has_ple=layer_has_ple,
        )
        installed_any = True
        layer_count = len(layers)

    if not installed_any:
        return None
    return SelectiveRecomputePlan(
        policy="qwen4_dynamic",
        layer_specs=tuple(LayerRecomputeSpec(mode="full") for _ in range(layer_count)),
    )


def install_selective_recompute(
    model_chunks: Sequence[Any],
    provider: Any,
) -> SelectiveRecomputePlan | None:
    """Install configured hybrid selective activation recompute on model chunks.

    Must be called AFTER ``install_preprocess_patch`` and BEFORE
    ``configure_training_compile`` so ``torch.compile`` traces static flags
    with zero mid-step guard failures.
    """
    raw_policy = getattr(provider, "art_selective_recompute_policy", None)
    parsed = parse_selective_recompute_policy(
        None if raw_policy is None else str(raw_policy)
    )
    if parsed is None:
        return _install_qwen4_dynamic_selective_ac(model_chunks)

    from megatron.core.ssm.gated_delta_net import GatedDeltaNet
    from megatron.core.transformer.transformer_block import TransformerBlock

    installed_plan: SelectiveRecomputePlan | None = None
    for chunk in model_chunks:
        module: Any = chunk
        while hasattr(module, "module"):
            module = module.module
        lang_model = getattr(module, "language_model", module)
        decoder = getattr(lang_model, "decoder", None)
        if not isinstance(decoder, TransformerBlock):
            continue
        layers = list(decoder.layers)
        layer_is_gdn = [
            isinstance(getattr(layer, "self_attention", None), GatedDeltaNet)
            for layer in layers
        ]
        plan = build_selective_recompute_plan(
            parsed.raw,
            layer_is_gdn=layer_is_gdn,
        )
        if plan is None or not plan.has_overrides:
            continue

        if getattr(decoder.config, "recompute_granularity", None) != "full":
            raise ValueError(
                "ART_MEGATRON_SELECTIVE_RECOMPUTE_POLICY requires "
                "recompute_granularity='full', got "
                f"{getattr(decoder.config, 'recompute_granularity', None)!r}"
            )
        _reject_glm53_mhc_offload_conflict(decoder)

        for layer, spec, is_gdn in zip(
            layers, plan.layer_specs, layer_is_gdn, strict=True
        ):
            if spec.mode == "full":
                continue
            elif spec.mode == "none":
                _enable_mlp_recompute(layer, False)
                _enable_moe_act_recompute(layer, spec.recompute_moe_act)
                _enable_layernorm_recompute(layer, spec.recompute_layernorm)
            elif spec.mode == "attn_keep":
                _enable_mlp_recompute(layer, True)
                _enable_moe_act_recompute(layer, False)
                _enable_layernorm_recompute(layer, spec.recompute_layernorm)
            elif spec.mode == "core_attn_keep":
                if not is_gdn and not _install_core_attn_keep_forward(
                    layer.self_attention
                ):
                    _logger.warning(
                        "core_attn_keep falling back to full self_attention keep on "
                        "unsupported attention module %s (layer %s)",
                        type(layer.self_attention).__name__,
                        getattr(layer, "layer_number", "?"),
                    )
                _enable_mlp_recompute(layer, True)
                _enable_moe_act_recompute(layer, False)
                _enable_layernorm_recompute(layer, spec.recompute_layernorm)
            elif spec.mode == "core_attn_and_mlp_keep":
                if not is_gdn and not _install_core_attn_keep_forward(
                    layer.self_attention
                ):
                    _logger.warning(
                        "core_attn_plus_moe falling back to full self_attention keep on "
                        "unsupported attention module %s (layer %s)",
                        type(layer.self_attention).__name__,
                        getattr(layer, "layer_number", "?"),
                    )
                _enable_mlp_recompute(layer, False)
                _enable_moe_act_recompute(layer, spec.recompute_moe_act)
                _enable_layernorm_recompute(layer, spec.recompute_layernorm)
            elif spec.mode == "mlp_keep":
                _install_checkpointed_self_attention(layer.self_attention)
                _enable_mlp_recompute(layer, False)
                _enable_moe_act_recompute(layer, spec.recompute_moe_act)
                _enable_layernorm_recompute(layer, spec.recompute_layernorm)
            else:
                raise ValueError(f"Unknown LayerRecomputeMode: {spec.mode!r}")

        _install_decoder_selective_checkpointed_forward(decoder, plan)
        installed_plan = plan

    return installed_plan
