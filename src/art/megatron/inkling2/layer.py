"""Inkling 2 TransformerLayer, Bank-Shared Block AttnRes, Looped Core, and Output Softcap.

Key architectural invariants:
  - **Bank-shared activation checkpointing**: Completed AttnRes blocks (4 on Mini, 8 on Small)
    live in a shared list referenced by pointer across checkpoint closures — NEVER copied or
    concatenated per layer, cutting 262K checkpoint HBM by ~5-9x.
  - **Inkling-2-Mini Looped Core**: Prelude ``0..5`` -> Core ``6..17`` x ``3`` passes
    (with cross-pass AttnRes ``message_input_query`` and rank-64 ``controllers.{attn,k,v,mlp}``)
    -> Coda ``18..23``. Single shared LoRA per physical layer accumulates gradients across all
    3 passes automatically via autograd.
  - **Per-visit R3 replay**: Every visit ``0..47`` binds its exact ``visit_index`` inside the
    activation-recompute closure via ``use_route_visit`` + ``capture_routes`` (never a FIFO
    queue, so reverse-order backward recompute replays exact pass-specific routes).
  - **Output head**: BF16 ``hidden @ unembed.T`` (+ optional ``lm_head`` LoRA) -> FP32
    ``30.0 * tanh(logits / 30.0)`` -> mask padded vocab rows ``>= 200_058`` to finite ``-1e30``.
"""

from __future__ import annotations

from collections.abc import Sequence
import copy
from types import MethodType
from typing import Any, cast

from megatron.core import tensor_parallel
from megatron.core.extensions.transformer_engine import TENorm
from megatron.core.tensor_parallel.mappings import (
    gather_from_sequence_parallel_region,
    scatter_to_sequence_parallel_region,
)
from megatron.core.transformer.module import MegatronModule, mark_keep_in_fp32
from megatron.core.transformer.transformer_layer import TransformerLayer
import torch
from torch import Tensor, nn

from art.megatron.inkling2.ops import (
    attn_res_mix,
    message_gate,
    situ_and_mul,
    static_short_conv,
)
from art.megatron.inkling2.prefix_tree import resolve_inkling2_state
from art.megatron.inkling2.spec import Inkling2TextSpec, require_inkling2_spec
from art.megatron.runtime.te_cutlass_grouped_gemm import (
    release_transient_moe_dispatcher_state,
)
from art.megatron.training.model_chunks import unwrap_language_model

INKLING2_MASKED_LOGIT = -1e30


class Inkling2SiTUActivation(nn.Module):
    """Softcapped SiTU-GLU expert activation with uncapped gate inside ``sigmoid(g)``."""

    def __init__(self, config: Any) -> None:
        super().__init__()
        spec = require_inkling2_spec(config)
        self.gate_softcap = spec.mlp_gate_softcap
        self.up_softcap = spec.mlp_up_softcap

    def forward(self, inputs: Tensor) -> Tensor:
        return situ_and_mul(inputs, self.gate_softcap, self.up_softcap)


class Inkling2MessageGate(nn.Module):
    """Rank-64 cross-pass controller gate for Inkling-2-Mini looped core layers."""

    def __init__(
        self,
        hidden_size: int,
        gate_rank: int,
        *,
        eps: float = 1e-6,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.gate_rank = int(gate_rank)
        self.eps = float(eps)
        self.down_weight = nn.Parameter(
            torch.zeros(
                (self.gate_rank, 2 * self.hidden_size), dtype=dtype, device=device
            )
        )
        self.forget_weight = nn.Parameter(
            torch.zeros((self.hidden_size, self.gate_rank), dtype=dtype, device=device)
        )
        self.gain_weight = nn.Parameter(
            torch.zeros((self.hidden_size, self.gate_rank), dtype=dtype, device=device)
        )
        for p in (self.down_weight, self.forget_weight, self.gain_weight):
            setattr(p, "sequence_parallel", True)

    def forward(self, hidden_states: Tensor, message: Tensor) -> Tensor:
        return message_gate(
            hidden_states,
            message,
            self.down_weight,
            self.forget_weight,
            self.gain_weight,
            eps=self.eps,
        )


class Inkling2FinalNorm(MegatronModule):
    """Final RMSNorm with Block Attention Residual collapse over the shared block bank."""

    def __init__(
        self,
        config: Any,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__(config=config)
        self.eps = float(eps)
        spec = cast(Inkling2TextSpec | None, getattr(config, "inkling2_spec", None))
        self.normalize_values = (
            spec.attn_res_normalize_values if spec is not None else True
        )
        self.attn_res_eps = float(getattr(config, "layernorm_epsilon", 1e-6))
        params_dtype = getattr(config, "params_dtype", torch.bfloat16)
        use_cpu_init = bool(getattr(config, "use_cpu_initialization", False))
        device = (
            torch.device("cuda", torch.cuda.current_device())
            if (not use_cpu_init and torch.cuda.is_available())
            else None
        )
        weight = nn.Parameter(
            torch.ones((hidden_size,), dtype=params_dtype, device=device)
        )
        if bool(getattr(config, "sequence_parallel", False)):
            setattr(weight, "sequence_parallel", True)
        self.register_parameter("weight", weight)
        query = nn.Parameter(
            torch.zeros((hidden_size,), dtype=torch.float32, device=device)
        )
        setattr(query, "sequence_parallel", True)
        self.register_parameter("output_res_query", mark_keep_in_fp32(query))

    def forward(
        self,
        hidden_states: Tensor,
        *,
        bank: Sequence[Tensor] | None = None,
    ) -> Tensor:
        out_dtype = hidden_states.dtype
        if bank is not None:
            normed_input = attn_res_mix(
                [*bank, hidden_states],
                self.output_res_query,
                normalize_values=self.normalize_values,
                eps=self.attn_res_eps,
            )[0]
        else:
            normed_input = hidden_states.float()
        normed = normed_input * torch.rsqrt(
            normed_input.square().mean(dim=-1, keepdim=True) + self.eps
        )
        return (normed * self.weight.float()).to(out_dtype)


class Inkling2TransformerLayer(TransformerLayer):
    """Single physical Inkling 2 decoder block with Bank-Shared AttnRes and optional loop controllers."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        cfg = cast(Any, self.config)
        spec = require_inkling2_spec(cfg)
        self.layer_idx = int(self.layer_number) - 1
        self.is_local = self.layer_idx in set(spec.local_layer_ids)
        self.block_size = spec.n_layers_per_attn_res_block
        self.is_block_boundary = self.layer_idx % self.block_size == 0
        self.normalize_values = spec.attn_res_normalize_values
        self.attn_res_eps = spec.rms_norm_eps
        self.conv_width = spec.sconv_kernel_size

        hidden = int(cfg.hidden_size)
        device = self.input_layernorm.weight.device
        dtype = cfg.params_dtype

        # Full-attention layers use 3 separate input RMSNorms (input_layernorm == q_input_norm)
        if not self.is_local:
            self.k_input_norm: nn.Module | None = TENorm(
                cfg, hidden, cfg.layernorm_epsilon
            )
            self.v_input_norm: nn.Module | None = TENorm(
                cfg, hidden, cfg.layernorm_epsilon
            )
        else:
            self.k_input_norm = None
            self.v_input_norm = None

        # AttnRes FP32 queries (layer 0 has no attn_res_query)
        if self.layer_idx > 0:
            q_shape = (hidden,) if self.is_local else (3, hidden)
            aq = nn.Parameter(torch.zeros(q_shape, dtype=torch.float32, device=device))
            setattr(aq, "sequence_parallel", True)
            self.register_parameter("attn_res_query", mark_keep_in_fp32(aq))
        else:
            self.register_parameter("attn_res_query", None)

        mq = nn.Parameter(torch.zeros((hidden,), dtype=torch.float32, device=device))
        setattr(mq, "sequence_parallel", True)
        self.register_parameter("mlp_res_query", mark_keep_in_fp32(mq))

        # Post-MLP static short convolution
        self.mlp_sconv_weight = nn.Parameter(
            torch.zeros((hidden, 1, self.conv_width), dtype=dtype, device=device)
        )

        # Optional looped-core controllers (Inkling-2-Mini layers 6..17)
        loop = spec.loop
        self.is_loop_layer = (
            loop is not None and loop.core_start <= self.layer_idx < loop.core_end
        )
        if self.is_loop_layer and loop is not None:
            gate_rank = loop.gate_rank
            self.controller_attn: Inkling2MessageGate | None = Inkling2MessageGate(
                hidden, gate_rank, eps=self.attn_res_eps, dtype=dtype, device=device
            )
            self.controller_k: Inkling2MessageGate | None = Inkling2MessageGate(
                hidden, gate_rank, eps=self.attn_res_eps, dtype=dtype, device=device
            )
            self.controller_v: Inkling2MessageGate | None = Inkling2MessageGate(
                hidden, gate_rank, eps=self.attn_res_eps, dtype=dtype, device=device
            )
            self.controller_mlp: Inkling2MessageGate | None = Inkling2MessageGate(
                hidden, gate_rank, eps=self.attn_res_eps, dtype=dtype, device=device
            )
        else:
            self.controller_attn = None
            self.controller_k = None
            self.controller_v = None
            self.controller_mlp = None

    def _mlp_sconv(
        self,
        output: Tensor,
        *,
        attention_bias: Any = None,
        packed_seq_params: Any = None,
    ) -> Tensor:
        sp = bool(getattr(self.config, "sequence_parallel", False))
        tp_group = self.pg_collection.tp if hasattr(self, "pg_collection") else None
        if sp:
            output = cast(
                Tensor,
                gather_from_sequence_parallel_region(
                    output, tensor_parallel_output_grad=False, group=tp_group
                ),
            )
        seq_len, batch = int(output.shape[0]), int(output.shape[1])
        state = resolve_inkling2_state(
            attention_bias,
            packed_seq_params,
            seq_len=seq_len,
            batch=batch,
            device=output.device,
            sconv_width=self.conv_width,
        )
        output = static_short_conv(
            output,
            self.mlp_sconv_weight.squeeze(1),
            state.positions,
            halo=state.sconv_plan,
        )
        if sp:
            output = cast(
                Tensor,
                scatter_to_sequence_parallel_region(output, group=tp_group),
            )
        return output

    def forward_with_bank(
        self,
        hidden_states: Tensor,
        bank: Sequence[Tensor],
        *,
        messages: Tensor | None = None,
        attention_bias: Any = None,
        packed_seq_params: Any = None,
        position_ids: Tensor | None = None,
    ) -> Tensor:
        dtype = hidden_states.dtype
        block_residual = hidden_states

        if self.attn_res_query is None:
            q_h = k_h = v_h = hidden_states
        else:
            mix = attn_res_mix(
                [*bank, hidden_states],
                self.attn_res_query,
                normalize_values=self.normalize_values,
                eps=self.attn_res_eps,
            )
            if self.is_local:
                q_h = k_h = v_h = mix[0]
            else:
                q_h, k_h, v_h = mix[0], mix[1], mix[2]

        mlp_msg: Tensor | None = None
        if messages is not None:
            assert (
                self.controller_attn is not None
                and self.controller_k is not None
                and self.controller_v is not None
                and self.controller_mlp is not None
            )
            q_msg, k_msg, v_msg, mlp_msg = messages.unbind(0)
            q_h = self.controller_attn(q_h, q_msg)
            k_h = self.controller_k(k_h, k_msg)
            v_h = self.controller_v(v_h, v_msg)

        q_in = self.input_layernorm(q_h.to(dtype))
        if self.is_local and messages is None:
            k_in = v_in = q_in
        else:
            k_norm = self.input_layernorm if self.is_local else self.k_input_norm
            v_norm = self.input_layernorm if self.is_local else self.v_input_norm
            assert k_norm is not None and v_norm is not None
            k_in = k_norm(k_h.to(dtype))
            v_in = v_norm(v_h.to(dtype))

        attn_out = self.self_attention(
            q_in,
            k_in,
            v_in,
            attention_bias=attention_bias,
            packed_seq_params=packed_seq_params,
            position_ids=position_ids,
        )

        if self.is_block_boundary:
            residual_f32 = attn_out.float()
            mlp_bank: list[Tensor] = [*bank, block_residual]
        else:
            residual_f32 = block_residual.float() + attn_out.float()
            mlp_bank = list(bank)

        mlp_h = attn_res_mix(
            [*mlp_bank, residual_f32],
            self.mlp_res_query,
            normalize_values=self.normalize_values,
            eps=self.attn_res_eps,
        )[0]
        if mlp_msg is not None:
            assert self.controller_mlp is not None
            mlp_h = self.controller_mlp(mlp_h, mlp_msg)

        mlp_in = self.pre_mlp_layernorm(mlp_h.to(dtype))
        mlp_out, mlp_bias = self.mlp(mlp_in)
        if mlp_bias is not None:
            mlp_out = mlp_out + mlp_bias
        release_transient_moe_dispatcher_state(self.mlp)
        mlp_out = self._mlp_sconv(
            mlp_out,
            attention_bias=attention_bias,
            packed_seq_params=packed_seq_params,
        )
        return (residual_f32 + mlp_out.float()).to(dtype)

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor | None = None,
        context: Tensor | None = None,
        context_mask: Tensor | None = None,
        rotary_pos_emb: Tensor | None = None,
        rotary_pos_cos: Tensor | None = None,
        rotary_pos_sin: Tensor | None = None,
        attention_bias: Any = None,
        inference_context: Any = None,
        packed_seq_params: Any = None,
        sequence_len_offset: Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[Tensor, Tensor | None]:
        del attention_mask, context_mask, rotary_pos_emb, rotary_pos_cos, rotary_pos_sin
        del inference_context, sequence_len_offset, kwargs
        out = self.forward_with_bank(
            hidden_states,
            bank=(),
            attention_bias=attention_bias,
            packed_seq_params=packed_seq_params,
        )
        return out, context


# ---------------------------------------------------------------------------
# Model-level installation: embed_norm, bank-shared looped decoder, output softcap
# ---------------------------------------------------------------------------


def _inkling2_decoder_forward(
    decoder: Any,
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
    **kwargs: Any,
) -> Tensor:
    """Bank-shared Block AttnRes + optional Looped Core + Per-Visit R3 checkpointed decoder."""
    del attention_mask, context, context_mask, rotary_pos_emb, rotary_pos_cos
    del rotary_pos_sin, rotary_pos_cos_sin, inference_context, sequence_len_offset
    del padding_mask, kwargs

    from art.megatron.routed_experts import capture_routes, use_route_visit

    cfg = decoder.config
    spec = require_inkling2_spec(cfg)
    layers: Sequence[Inkling2TransformerLayer] = decoder.layers
    recompute = (
        getattr(cfg, "recompute_granularity", None) == "full"
        and torch.is_grad_enabled()
    )
    distribute_saved = bool(getattr(cfg, "distribute_saved_activations", False))
    normalize_values = spec.attn_res_normalize_values
    attn_res_eps = spec.rms_norm_eps
    msg_queries: Tensor | None = getattr(decoder, "message_input_query", None)

    def _run_visit(
        layer: Inkling2TransformerLayer,
        visit_idx: int,
        h: Tensor,
        bank_snapshot: tuple[Tensor, ...],
        prev_sources: tuple[Tensor, ...] = (),
        loop_layer_idx: int | None = None,
    ) -> Tensor:
        n_bank = len(bank_snapshot)
        has_prev = len(prev_sources) > 0

        def _visit_fn(curr_h: Tensor, *extra: Tensor) -> Tensor:
            b_in = extra[:n_bank]
            msgs: Tensor | None = None
            if has_prev:
                assert msg_queries is not None and loop_layer_idx is not None
                p_in = extra[n_bank:]
                msgs = attn_res_mix(
                    p_in,
                    msg_queries[loop_layer_idx],
                    normalize_values=normalize_values,
                    eps=attn_res_eps,
                )
            return layer.forward_with_bank(
                curr_h,
                b_in,
                messages=msgs,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,
            )

        with use_route_visit(visit_idx):
            if recompute:
                # Pass shared bank and prev_sources by pointer (zero copies!) and bind
                # visit_idx inside the immutable RoutingContext closure.
                return cast(
                    Tensor,
                    tensor_parallel.checkpoint(
                        capture_routes(_visit_fn),
                        distribute_saved,
                        h,
                        *bank_snapshot,
                        *prev_sources,
                    ),
                )
            return _visit_fn(h, *bank_snapshot, *prev_sources)

    bank: list[Tensor] = []

    def _run_layer_range(
        layer_indices: Sequence[int],
        h: Tensor,
        *,
        visit_offset: int = 0,
        prev_sources: tuple[Tensor, ...] = (),
    ) -> Tensor:
        for offset, idx in enumerate(layer_indices):
            layer = layers[idx]
            prev_h = h
            h = _run_visit(
                layer,
                idx + visit_offset,
                h,
                tuple(bank),
                prev_sources=prev_sources,
                loop_layer_idx=offset if prev_sources else None,
            )
            if layer.is_block_boundary:
                bank.append(prev_h)
        return h

    if spec.loop is None:
        hidden_states = _run_layer_range(range(len(layers)), hidden_states)
    else:
        ls, le = spec.loop.core_start, spec.loop.core_end
        core_len = spec.loop.core_length

        # Prelude: 0 .. ls-1
        hidden_states = _run_layer_range(range(ls), hidden_states)
        pre_loop_hidden = hidden_states
        pre_loop_bank = list(bank)
        num_pre_loop_blocks = len(pre_loop_bank)

        # Core pass 0: ls .. le-1 (no cross-pass messages)
        hidden_states = _run_layer_range(range(ls, le), hidden_states)

        # Core passes 1 .. num_passes-1
        for pass_idx in range(1, spec.loop.num_passes):
            # Matches HF modeling_inkling2_loop.py: skip pre-loop blocks AND the
            # first loop-boundary snapshot (pre_loop_hidden appended at layer ls).
            prev_sources = (*bank[num_pre_loop_blocks + 1 :], hidden_states)
            hidden_states = pre_loop_hidden
            bank = list(pre_loop_bank)
            hidden_states = _run_layer_range(
                range(ls, le),
                hidden_states,
                visit_offset=pass_idx * core_len,
                prev_sources=prev_sources,
            )

        # Coda: le .. L-1
        hidden_states = _run_layer_range(
            range(le, len(layers)),
            hidden_states,
            visit_offset=(spec.loop.num_passes - 1) * core_len,
        )

    final_norm = getattr(decoder, "final_layernorm", None) or getattr(
        decoder, "final_norm", None
    )
    if final_norm is not None:
        if isinstance(final_norm, Inkling2FinalNorm):
            hidden_states = final_norm(hidden_states, bank=bank)
        else:
            hidden_states = final_norm(hidden_states)

    return hidden_states


def _inkling2_embedding_forward(embedding: Any, *args: Any, **kwargs: Any) -> Tensor:
    out = embedding._inkling2_original_forward(*args, **kwargs)
    return embedding.embed_norm(out)


def _inkling2_output_layer_forward(
    output_layer: Any,
    input_: Tensor,
    weight: Tensor | None = None,
    runtime_gather_output: bool | None = None,
    **kwargs: Any,
) -> tuple[Tensor, Tensor | None]:
    # Compute base BF16 projection + optional lm_head LoRA, then promote to FP32,
    # apply 30.0 * tanh(logits / 30.0), and mask padded vocab columns to finite -1e30.
    base_fn = output_layer._inkling2_original_forward
    logits, bias = base_fn(
        input_,
        weight=weight,
        runtime_gather_output=runtime_gather_output,
        **kwargs,
    )
    if bias is not None:
        logits = logits + bias
        bias = None

    lm_head_lora = getattr(output_layer, "lm_head_lora", None)
    if lm_head_lora is not None:
        lora_input = input_
        if bool(getattr(output_layer, "sequence_parallel", False)):
            lora_input = gather_from_sequence_parallel_region(
                lora_input,
                group=getattr(output_layer, "tp_group", None),
            )
        logits = logits + lm_head_lora(lora_input)

    logits = logits.float()
    spec = require_inkling2_spec(output_layer.config)
    if spec.final_logit_softcapping > 0.0:
        logits = spec.final_logit_softcapping * torch.tanh(
            logits / spec.final_logit_softcapping
        )

    unpadded_int = spec.unpadded_vocab_size
    local_vocab = int(logits.shape[-1])
    total_vocab = int(getattr(output_layer, "output_size", local_vocab))
    start = 0
    if local_vocab != total_vocab:
        tp_group = getattr(output_layer, "tp_group", None)
        if tp_group is not None and torch.distributed.is_initialized():
            start = int(torch.distributed.get_rank(tp_group)) * local_vocab
    if start + local_vocab > unpadded_int:
        cols = torch.arange(start, start + local_vocab, device=logits.device)
        logits = logits.masked_fill(cols >= unpadded_int, INKLING2_MASKED_LOGIT)

    return logits, bias


def install_inkling2_model_patches(model_chunks: Sequence[Any]) -> None:
    """Install embed_norm, bank-shared looped decoder, output softcap, and R3 visit indices."""
    for chunk in model_chunks:
        lang_model = unwrap_language_model(chunk)
        cfg = getattr(lang_model, "config", None)
        if cfg is None:
            continue
        spec = require_inkling2_spec(cfg)

        # 1) Embedding RMSNorm (applied BEFORE VLM vision_scatter in TrainerRank!)
        embedding = getattr(lang_model, "embedding", None)
        if embedding is not None and not hasattr(embedding, "embed_norm"):
            norm_cfg = copy.copy(cfg)
            emb_weight = getattr(
                getattr(embedding, "word_embeddings", None), "weight", None
            )
            if isinstance(emb_weight, Tensor):
                norm_cfg.params_dtype = emb_weight.dtype
            embed_norm = TENorm(
                norm_cfg, int(cfg.hidden_size), float(cfg.layernorm_epsilon)
            )
            if isinstance(emb_weight, Tensor):
                if embed_norm.weight.device.type == "meta":
                    if embed_norm.weight.device != emb_weight.device:
                        embed_norm = embed_norm.to_empty(device=emb_weight.device)
                        if emb_weight.device.type != "meta" and hasattr(
                            embed_norm, "reset_parameters"
                        ):
                            embed_norm.reset_parameters()
                else:
                    embed_norm = embed_norm.to(
                        device=emb_weight.device, dtype=emb_weight.dtype
                    )
            embedding.embed_norm = embed_norm
            embedding._inkling2_original_forward = embedding.forward
            embedding.forward = MethodType(_inkling2_embedding_forward, embedding)

        # 2) Bank-shared looped decoder + cross-pass message queries + R3 visit indices
        decoder = getattr(lang_model, "decoder", None)
        if decoder is not None:
            if spec.loop is not None and not hasattr(decoder, "message_input_query"):
                ref_device = (
                    decoder.layers[0].input_layernorm.weight.device
                    if len(decoder.layers) > 0
                    else torch.device("cpu")
                )
                mq = nn.Parameter(
                    torch.zeros(
                        (spec.loop.core_length, 4, int(cfg.hidden_size)),
                        dtype=torch.float32,
                        device=ref_device,
                    )
                )
                setattr(mq, "sequence_parallel", True)
                decoder.register_parameter("message_input_query", mark_keep_in_fp32(mq))

            if not getattr(decoder, "_inkling2_decoder_patched", False):
                decoder._inkling2_original_forward = decoder.forward
                decoder.forward = MethodType(_inkling2_decoder_forward, decoder)
                decoder._inkling2_decoder_patched = True

            # Bind logical visit indices to physical routers only for looped architectures
            if spec.is_looped:
                for layer in decoder.layers:
                    if not isinstance(layer, Inkling2TransformerLayer):
                        continue
                    router = getattr(getattr(layer, "mlp", None), "router", None)
                    if (
                        router is not None
                        and 0 <= layer.layer_idx < spec.num_hidden_layers
                    ):
                        router._art_route_visit_indices = spec.layer_visit_indices(
                            layer.layer_idx
                        )

        # 3) Output layer softcap + finite -1e30 padded vocab mask
        output_layer = getattr(lang_model, "output_layer", None)
        if output_layer is not None and not getattr(
            output_layer, "_inkling2_output_patched", False
        ):
            output_layer._inkling2_original_forward = output_layer.forward
            output_layer.forward = MethodType(
                _inkling2_output_layer_forward, output_layer
            )
            output_layer._inkling2_output_patched = True


__all__ = [
    "INKLING2_MASKED_LOGIT",
    "Inkling2FinalNorm",
    "Inkling2MessageGate",
    "Inkling2SiTUActivation",
    "Inkling2TransformerLayer",
    "install_inkling2_model_patches",
]
