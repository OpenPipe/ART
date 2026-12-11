"""Qwen4-35B-A3B TransformerLayer (HC-4 + optional Layer-1 PLE + hybrid GDN/QSA + MoE)."""

from __future__ import annotations

from typing import Any, cast

from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.core.utils import make_viewless_tensor
import torch
from torch import Tensor

from art.megatron.qwen4.hc import (
    Qwen4GatedResidual,
    apply_hc_inject,
    expand_hc_streams,
)
from art.megatron.qwen4.ple import Qwen4PLELayer
from art.megatron.qwen4.qsa_indexer import Qwen4PrefixTreeState


def _first_tensor(value: Any) -> Tensor:
    return value[0] if isinstance(value, tuple) else value


def _release_transient_moe_dispatcher_state(mlp: Any) -> None:
    """Release MCore `_HybridEPManager` transient tensor refs after combine."""
    dispatcher = getattr(mlp, "token_dispatcher", None)
    comm_manager = getattr(dispatcher, "_comm_manager", None)
    if comm_manager is None:
        return
    for attr in ("token_probs", "dispatched_probs", "routing_map", "tokens_per_expert"):
        if hasattr(comm_manager, attr):
            setattr(comm_manager, attr, None)


def _extract_qwen4_state(attention_bias: Any) -> Qwen4PrefixTreeState | None:
    if attention_bias is None:
        return None
    model_state = getattr(attention_bias, "model_state", None)
    if isinstance(model_state, dict):
        state = model_state.get("qwen4")
        if isinstance(state, Qwen4PrefixTreeState):
            return state
    return None


class Qwen4TransformerLayer(TransformerLayer):
    """Qwen4 decoder layer with HC-4 gated residuals and optional Layer-1 PLE."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        cfg = cast(Any, self.config)
        self.hc_count = int(getattr(cfg, "qwen4_hc_count", 4))
        self.hc_lowrank = int(getattr(cfg, "qwen4_hc_lowrank", 256))
        eps = float(getattr(cfg, "layernorm_epsilon", 1e-6))

        self.attn_hyper_connection = Qwen4GatedResidual(
            hidden_size=int(cfg.hidden_size),
            hc_count=self.hc_count,
            hc_lowrank=self.hc_lowrank,
            eps=eps,
            use_combine=True,
        )
        self.mlp_hyper_connection = Qwen4GatedResidual(
            hidden_size=int(cfg.hidden_size),
            hc_count=self.hc_count,
            hc_lowrank=self.hc_lowrank,
            eps=eps,
            use_combine=True,
        )

        # Megatron `self.layer_number` is 1-indexed; HF `ple_layer_ids` (default `[2]`) is also 1-indexed!
        ple_layer_ids = tuple(int(v) for v in getattr(cfg, "qwen4_ple_layer_ids", (2,)))
        self.ple: Qwen4PLELayer | None = None
        if self.layer_number in ple_layer_ids:
            ple_layer_index = ple_layer_ids.index(self.layer_number)
            self.ple = Qwen4PLELayer(
                layer_idx=self.layer_number - 1,
                ple_layer_index=ple_layer_index,
                hidden_size=int(cfg.hidden_size),
                hc_count=self.hc_count,
                ple_embed_dim=int(getattr(cfg, "qwen4_ple_embed_dim", 2048)),
                vocab_size=int(getattr(cfg, "qwen4_vocab_size", 248320)),
                ngram_size=int(getattr(cfg, "qwen4_ngram_size", 3)),
                heads_per_ngram=int(getattr(cfg, "qwen4_heads_per_ngram", 8)),
                ngram_vocab_size_base=int(
                    getattr(cfg, "qwen4_ngram_vocab_size_base", 10_000_000)
                ),
                make_ngram_vocab_size_divisible_by=int(
                    getattr(cfg, "qwen4_make_ngram_vocab_size_divisible_by", 128)
                ),
                seed=int(getattr(cfg, "qwen4_seed", 42)),
                eos_token_id=int(getattr(cfg, "qwen4_eos_token_id", 248044)),
                ple_conv_kernel_size=int(getattr(cfg, "qwen4_ple_conv_kernel_size", 4)),
                eps=eps,
            )

        # Populated per microbatch by `install_preprocess_patch` / `build_pipeline_microbatch_activator`
        self._qwen4_input_ids: Tensor | None = None
        self._qwen4_input_ids_is_global: bool = False
        self._qwen4_expected_preprocess_ids: Tensor | None = None

    def set_input_ids(
        self,
        input_ids: Tensor | None,
        *,
        is_global: bool = False,
        expected_preprocess_ids: Tensor | None = None,
    ) -> None:
        self._qwen4_input_ids = input_ids
        self._qwen4_input_ids_is_global = (
            bool(is_global) if input_ids is not None else False
        )
        self._qwen4_expected_preprocess_ids = (
            expected_preprocess_ids if input_ids is not None else None
        )

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor | None = None,
        context: Tensor | None = None,
        context_mask: Tensor | None = None,
        rotary_pos_emb: Tensor | None = None,
        rotary_pos_cos: Tensor | None = None,
        rotary_pos_sin: Tensor | None = None,
        rotary_pos_cos_sin: Tensor | None = None,
        attention_bias: Any = None,
        inference_context: Any = None,
        packed_seq_params: Any = None,
        sequence_len_offset: Tensor | None = None,
        padding_mask: Tensor | None = None,
        **_: Any,
    ):
        del context_mask
        if hidden_states.ndim == 3:
            hidden_states = expand_hc_streams(hidden_states, self.hc_count)

        if self.ple is not None:
            qwen4_state = _extract_qwen4_state(attention_bias)
            hidden_states = hidden_states + self.ple(
                hidden_states,
                self._qwen4_input_ids,
                qwen4_state=qwen4_state,
                input_ids_is_global=self._qwen4_input_ids_is_global,
            )

        attn_input, attn_inj = cast(
            tuple[Tensor, Tensor], self.attn_hyper_connection(hidden_states)
        )
        attn_output = _first_tensor(
            self.self_attention(
                attn_input,
                attention_mask=attention_mask,
                inference_context=inference_context,
                rotary_pos_emb=rotary_pos_emb,
                rotary_pos_cos=rotary_pos_cos,
                rotary_pos_sin=rotary_pos_sin,
                rotary_pos_cos_sin=rotary_pos_cos_sin,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,
                sequence_len_offset=sequence_len_offset,
            )
        )
        hidden_states = apply_hc_inject(hidden_states, attn_output, attn_inj)

        mlp_input, mlp_inj = cast(
            tuple[Tensor, Tensor], self.mlp_hyper_connection(hidden_states)
        )
        mlp_output = _first_tensor(self.mlp(mlp_input, padding_mask=padding_mask))
        _release_transient_moe_dispatcher_state(self.mlp)
        hidden_states = apply_hc_inject(hidden_states, mlp_output, mlp_inj)

        return make_viewless_tensor(
            inp=hidden_states,
            requires_grad=hidden_states.requires_grad,
            keep_graph=True,
        ), context


__all__ = ["Qwen4TransformerLayer"]
