"""Native Megatron-Core `GPTModel` / `TransformerBlock` / `MoELayer` integration for DeepSeek-V4.1-Flash.

Bridges the verified `dsv41` math/kernels (`Dsv41Attention`, `Dsv41HyperConnection`,
`Dsv41Engram`, `FrozenMxfp4MegatronTEGroupedMLP`, `Dsv41MhcOffloadController`) directly
into Megatron-Core's production `GPTModel` + `TransformerLayer` + `MoELayer` + `TopKRouter`
(HybridEP, `RouterReplay`, `DDP`, `ZeRO-1`, `selective_recompute`, `train.py`):

  - `Dsv41MegatronRMSNorm`: Megatron `(config, hidden_size, eps)` wrapper for `eps=1e-20`.
  - `Dsv41MegatronRouter`: `TopKRouter` subclass implementing FP32 `sqrtsoftplus`,
    `e_score_correction_bias`, Stage 2 `bias_vl` hook, `routed_scaling_factor=1.5`,
    and native `self.router_replay.get_replay_topk(...)` (`routing_replay.py`, `uint16`).
  - `Dsv41MegatronAttention`: `MegatronModule` wrapping `Dsv41Attention` with
    Megatron's `(config, submodules, layer_number, pg_collection)` contract and CP group.
  - `Dsv41MegatronTransformerLayer`: `TransformerLayer` subclass wrapping Megatron's
    `input_layernorm`, `self_attention`, `pre_mlp_layernorm`, and real Megatron `MoELayer`
    (HybridEP + `Dsv41MegatronRouter` + `FrozenMxfp4MegatronTEGroupedMLP` + clamped
    `SharedExpertMLP`), plus Single-Pass mHC (`hc_attn`/`hc_ffn`) and optional `Dsv41Engram`.
  - `Dsv41MegatronFinalNorm`: `MegatronModule` `(config, hidden_size, eps)` collapsing
    4-stream mHC via Layer 39's `ffn_pre` + FP32 RMSNorm (`eps=1e-20`).
  - `install_dsv41_decoder_runtime(model_chunks)`: hooks `gpt._preprocess` (pre-CP
    `engram_hashes`, `Dsv41SharedContext`, `decoder_input.requires_grad_(True)`) and
    `gpt.decoder.forward` (explicit `(x_4stream, pre_mix, compress_kv)` checkpoint
    carrier across all 40 layers with `Dsv41MhcOffloadController` + 1-layer-ahead Engram
    prefetch + exact CED autograd into Layers `0..19`!).
"""

from __future__ import annotations

from contextlib import nullcontext
from functools import wraps
from typing import Any, Sequence, cast

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from art.megatron.dsv41.attention import (
    Dsv41Attention,
    Dsv41ContextParallelInfo,
    Dsv41PrefixTreeState,
    Dsv41SharedContext,
    all_gather_to_global_nograd,
)
from art.megatron.dsv41.engram import (
    Dsv41Engram,
    EngramLayout,
    EngramPrefetchManager,
    EngramRecomputeCache,
    HostEngramTable,
    NgramHashState,
    dsv41_async_engram_enabled,
    get_shared_engram_recompute_cache,
    set_shared_engram_recompute_cache,
)
from art.megatron.dsv41.layer import (
    Dsv41AcPlan,
    Dsv41HyperConnection,
    Dsv41MhcOffloadController,
    Dsv41RMSNorm,
    _attach_backward_cache_cleanup,
    build_dsv41_ac_plan,
    is_memory_calibration_active,
    is_r3_full_recompute_required,
    parse_dsv41_ac_mode,
    query_live_free_hbm_bytes,
    resolve_collective_ac_inputs,
    resolve_in_stage_ac_sync_groups,
)
from art.megatron.dsv41.mxfp4_experts import (
    DEFAULT_SWIGLU_LIMIT,
    Dsv41MoeTailCache,
    apply_swiglu_with_limit,
    dsv41_moe_tail_cache_enabled,
    get_active_moe_tail_context,
    install_hybrid_ep_combine_skip_hook,
    moe_tail_recompute_skip_scope,
    replace_forward_value,
)
from art.megatron.dsv41.spec import Dsv41Config


def _first_tensor(value: Any) -> Tensor:
    return value[0] if isinstance(value, tuple) else value


def _dsv41_config_from_megatron(config: Any) -> Dsv41Config:
    existing = getattr(config, "dsv41_config", None)
    if isinstance(existing, Dsv41Config):
        return existing
    num_layers = int(getattr(config, "num_layers", 40))
    ratios = getattr(config, "dsv41_compress_ratios", None)
    if ratios is None:
        ratios = ((0, 0) + (2,) * 18 + (1,) * 20)[:num_layers]
    return Dsv41Config(
        vocab_size=int(getattr(config, "vocab_size", 129280)),
        hidden_size=int(getattr(config, "hidden_size", 5120)),
        moe_intermediate_size=int(
            getattr(config, "moe_ffn_hidden_size", None)
            or getattr(config, "ffn_hidden_size", 2304)
        ),
        num_hidden_layers=num_layers,
        num_attention_heads=int(getattr(config, "num_attention_heads", 64)),
        num_key_value_heads=int(getattr(config, "num_query_groups", 1) or 1),
        head_dim=int(getattr(config, "dsv41_head_dim", 512)),
        qk_rope_head_dim=int(getattr(config, "dsv41_qk_rope_head_dim", 64)),
        q_lora_rank=int(getattr(config, "dsv41_q_lora_rank", 1280)),
        o_lora_rank=int(getattr(config, "dsv41_o_lora_rank", 1024)),
        o_groups=int(getattr(config, "dsv41_o_groups", 8)),
        rms_norm_eps=float(getattr(config, "layernorm_epsilon", 1e-20)),
        swiglu_limit=float(getattr(config, "dsv41_swiglu_limit", DEFAULT_SWIGLU_LIMIT)),
        n_routed_experts=int(getattr(config, "num_moe_experts", 384) or 384),
        num_experts_per_tok=int(getattr(config, "moe_router_topk", 6) or 6),
        routed_scaling_factor=float(
            getattr(config, "moe_router_topk_scaling_factor", 1.5) or 1.5
        ),
        sliding_window=int(getattr(config, "dsv41_sliding_window", 128)),
        compress_ratios=tuple(int(r) for r in ratios[:num_layers]),
        kv_source_layer_ids=tuple(
            int(i)
            for i in getattr(config, "dsv41_kv_source_layer_ids", (2, 8, 14, 20))
            if int(i) < num_layers
        ),
        index_source_layer_ids=tuple(
            int(i)
            for i in getattr(
                config,
                "dsv41_index_source_layer_ids",
                (2, 8, 14, 20, 24, 28, 32, 36),
            )
            if int(i) < num_layers
        ),
        index_n_heads=int(getattr(config, "dsv41_index_n_heads", 32)),
        index_head_dim=int(getattr(config, "dsv41_index_head_dim", 128)),
        index_topk=int(getattr(config, "dsv41_index_topk", 512)),
        candidate_source_layer_id=(
            int(getattr(config, "dsv41_candidate_source_layer_id", 20))
            if int(getattr(config, "dsv41_candidate_source_layer_id", 20)) < num_layers
            else -1
        ),
        candidate_topk_blocks=int(getattr(config, "dsv41_candidate_topk_blocks", 2048)),
        candidate_block_size=int(getattr(config, "dsv41_candidate_block_size", 8)),
        hc_mult=int(getattr(config, "dsv41_hc_mult", 4)),
        hc_sinkhorn_iters=int(getattr(config, "dsv41_hc_sinkhorn_iters", 20)),
        hc_eps=float(getattr(config, "dsv41_hc_eps", 1e-6)),
        engram_layer_ids=tuple(
            int(i)
            for i in getattr(config, "dsv41_engram_layer_ids", (1, 14))
            if int(i) < num_layers
        ),
        engram_num_embeddings=tuple(
            int(c)
            for c in getattr(
                config, "dsv41_engram_num_embeddings", (384006168, 384016682)
            )
        )[
            : len(
                tuple(
                    i
                    for i in getattr(config, "dsv41_engram_layer_ids", (1, 14))
                    if int(i) < num_layers
                )
            )
        ],
    )


def _install_clamped_shared_expert_activation(mlp: Any, swiglu_limit: float) -> None:
    """Ensure Megatron's `SharedExpertMLP` uses exact DeepSeek-V4.1 FP32 clamped SwiGLU."""
    shared = getattr(mlp, "shared_experts", None)
    if shared is None or swiglu_limit <= 0:
        return
    if hasattr(shared, "activation_func"):
        limit = float(swiglu_limit)

        def _clamped_swiglu(x: Tensor) -> Tensor:
            return apply_swiglu_with_limit(x, limit=limit)

        shared.activation_func = _clamped_swiglu


def _release_transient_moe_dispatcher_state(mlp: Any) -> None:
    dispatcher = getattr(mlp, "token_dispatcher", None)
    if dispatcher is None:
        return
    for attr in (
        "hidden_shape",
        "hidden_shape_before_permute",
        "reversed_local_input_permutation_mapping",
    ):
        if hasattr(dispatcher, attr):
            setattr(dispatcher, attr, None)
    comm_manager = getattr(dispatcher, "_comm_manager", None)
    if comm_manager is not None:
        for attr in (
            "token_probs",
            "dispatched_probs",
            "routing_map",
            "tokens_per_expert",
        ):
            if hasattr(comm_manager, attr):
                setattr(comm_manager, attr, None)


def _build_megatron_classes() -> dict[str, type[Any]]:
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.module import MegatronModule
    from megatron.core.transformer.moe.router import TopKRouter
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.core.transformer.transformer_layer import TransformerLayer
    from megatron.core.typed_torch import apply_module
    from megatron.core.utils import make_viewless_tensor

    class Dsv41MegatronRMSNorm(MegatronModule):
        """Megatron-compatible FP32 RMSNorm (`eps=1e-20`) matching `dsv41_ref`."""

        def __init__(
            self,
            config: TransformerConfig,
            hidden_size: int,
            eps: float = 1e-20,
            **_: Any,
        ) -> None:
            super().__init__(config=config)
            self.norm = Dsv41RMSNorm(
                hidden_size,
                eps=float(eps),
                dtype=getattr(config, "params_dtype", torch.bfloat16) or torch.bfloat16,
            )

        @property
        def weight(self) -> nn.Parameter:
            return self.norm.weight

        def forward(self, x: Tensor) -> Tensor:
            return self.norm(x)

    class Dsv41MegatronRouter(TopKRouter):
        """Megatron `TopKRouter` with `sqrtsoftplus`, `e_score_correction_bias`, and R3 replay."""

        def __init__(
            self, config: TransformerConfig, *args: Any, **kwargs: Any
        ) -> None:
            super().__init__(config, *args, **kwargs)
            num_experts = int(getattr(config, "num_moe_experts", 384) or 384)
            if "e_score_correction_bias" not in self._buffers:
                self.register_buffer(
                    "e_score_correction_bias",
                    torch.zeros(num_experts, dtype=torch.float32),
                    persistent=True,
                )
            # Keep Stage 2 VL bias hook cleanly as a non-persistent optional buffer.
            if "bias_vl" not in self._buffers:
                self.register_buffer("bias_vl", None, persistent=False)
            self._keep_fp32_buffers = ("e_score_correction_bias", "expert_bias")
            self._dsv41_is_image_mask: Tensor | None = None

        def _scores(self, logits: Tensor) -> Tensor:
            score_fn = str(getattr(self, "score_function", "sqrtsoftplus"))
            if score_fn == "sqrtsoftplus":
                return F.softplus(logits.float()).sqrt()
            if score_fn == "sigmoid":
                return torch.sigmoid(logits.float())
            if score_fn == "softmax":
                return F.softmax(logits.float(), dim=-1)
            raise ValueError(f"Unsupported DSV4.1 router score function {score_fn!r}.")

        def _select_indices(
            self, selection_scores: Tensor, default_indices: Tensor
        ) -> Tensor:
            router_replay = getattr(self, "router_replay", None)
            if router_replay is None:
                return default_indices.long()

            def _default_compute_topk(
                local_scores: Tensor,
                topk: int,
                num_groups: int | None = None,
                group_topk: int | None = None,
            ) -> tuple[Tensor, Tensor]:
                del num_groups, group_topk, topk
                return local_scores.gather(1, default_indices), default_indices

            _selected_scores, indices = router_replay.get_replay_topk(
                selection_scores,
                self.topk,
                None,
                None,
                _default_compute_topk,
            )
            return indices.long()

        def routing(
            self,
            logits: Tensor,
            padding_mask: Tensor | None = None,
            input_ids: Tensor | None = None,
            packed_seq_params: Any = None,
            *,
            dense_output: bool = False,
            **_: Any,
        ) -> tuple[Tensor, Tensor]:
            del input_ids, packed_seq_params
            num_moe_experts = int(self.config.num_moe_experts)
            scores = self._scores(logits.view(-1, num_moe_experts))
            bias = self._buffers.get("e_score_correction_bias")
            if not isinstance(bias, Tensor):
                bias = getattr(self, "expert_bias", None)
            bias_vl = self._buffers.get("bias_vl")
            if (
                isinstance(bias, Tensor)
                and isinstance(bias_vl, Tensor)
                and self._dsv41_is_image_mask is not None
            ):
                eff_bias = torch.where(
                    self._dsv41_is_image_mask.reshape(-1, 1),
                    bias_vl.float().unsqueeze(0),
                    bias.float().unsqueeze(0),
                )
                selection_scores = scores + eff_bias
            elif isinstance(bias, Tensor):
                selection_scores = scores + bias.float().unsqueeze(0)
            else:
                selection_scores = scores
            default_indices = selection_scores.topk(
                self.topk, dim=-1, sorted=False
            ).indices
            indices = self._select_indices(selection_scores, default_indices)

            selected_probs = scores.gather(1, indices)
            selected_probs = selected_probs / (
                selected_probs.sum(dim=-1, keepdim=True) + 1e-20
            )
            scale = float(
                getattr(self.config, "moe_router_topk_scaling_factor", 1.5) or 1.5
            )
            selected_probs = (selected_probs * scale).to(logits.dtype)
            if dense_output:
                if padding_mask is not None:
                    valid = padding_mask.reshape(-1).bool().unsqueeze(-1)
                    selected_probs = torch.where(
                        valid, selected_probs, torch.zeros_like(selected_probs)
                    )
                return selected_probs, indices
            probs = torch.zeros(
                scores.shape, dtype=logits.dtype, device=logits.device
            ).scatter(1, indices, selected_probs)
            routing_map = (
                F.one_hot(indices, num_classes=num_moe_experts).sum(dim=1).bool()
            )
            if padding_mask is not None:
                valid = padding_mask.reshape(-1).bool()
                probs = torch.where(valid.unsqueeze(-1), probs, torch.zeros_like(probs))
                routing_map = routing_map & valid.unsqueeze(-1)
            return probs, routing_map

    class Dsv41MegatronAttention(MegatronModule):
        """Megatron `self_attention` module wrapping `Dsv41Attention` with CP support."""

        def __init__(
            self,
            config: TransformerConfig,
            submodules: Any = None,
            layer_number: int = 1,
            attn_mask_type: Any = None,
            attention_type: str | None = None,
            cp_comm_type: str | None = None,
            pg_collection: Any = None,
            **_: Any,
        ) -> None:
            del submodules, attn_mask_type, attention_type, cp_comm_type
            super().__init__(config=config)
            if pg_collection is None:
                try:
                    pg_collection = ProcessGroupCollection.use_mpu_process_groups(
                        required_pgs=["tp"]
                    )
                except Exception:
                    pg_collection = None
            self.pg_collection = pg_collection
            self.tp_group = getattr(pg_collection, "tp", None)
            self.cp_group = getattr(pg_collection, "cp", None)
            tp_size = (
                int(self.tp_group.size())
                if self.tp_group is not None and hasattr(self.tp_group, "size")
                else 1
            )
            if tp_size != 1:
                raise RuntimeError(
                    "DeepSeek-V4.1 Stage 1 trainer requires TP=1 (EP=CP=world_size); "
                    f"got TP={tp_size}."
                )
            dsv41_cfg = _dsv41_config_from_megatron(config)
            dtype = getattr(config, "params_dtype", torch.bfloat16) or torch.bfloat16
            self.layer_id = int(layer_number) - 1
            self.layer_number = int(layer_number)
            self.inner = Dsv41Attention(dsv41_cfg, layer_id=self.layer_id, dtype=dtype)

        # Expose inner projections & LoRA hooks directly for `dsv41/lora.py` & `bridge.py`.
        @property
        def dsv41_config(self) -> Dsv41Config:
            return self.inner.dsv41_config

        @property
        def wq_a(self) -> nn.Linear:
            return self.inner.wq_a

        @property
        def wq_b(self) -> nn.Linear:
            return self.inner.wq_b

        @property
        def wkv(self) -> nn.Linear:
            return self.inner.wkv

        @property
        def wo_a(self) -> nn.Linear:
            return self.inner.wo_a

        @property
        def wo_b(self) -> nn.Linear:
            return self.inner.wo_b

        @property
        def q_norm_weight(self) -> nn.Parameter:
            return self.inner.q_norm_weight

        @property
        def kv_norm_weight(self) -> nn.Parameter:
            return self.inner.kv_norm_weight

        @property
        def attn_sink(self) -> nn.Parameter:
            return self.inner.attn_sink

        @property
        def compressor(self) -> Any:
            return self.inner.compressor

        @property
        def indexer(self) -> Any:
            return self.inner.indexer

        @property
        def dim(self) -> int:
            return self.inner.dim

        @property
        def head_dim(self) -> int:
            return self.inner.head_dim

        @property
        def o_groups(self) -> int:
            return self.inner.o_groups

        @property
        def o_lora_rank(self) -> int:
            return self.inner.o_lora_rank

        @property
        def heads_per_group(self) -> int:
            return self.inner.heads_per_group

        _ATTN_LORA_ATTRS = frozenset(
            {"wq_a_lora", "wq_b_lora", "wkv_lora", "wo_a_lora", "wo_b_lora"}
        )

        def __setattr__(self, name: str, value: Any) -> None:
            # Intercept `nn.Module` assignments to attention LoRA slots BEFORE
            # `nn.Module.__setattr__` stores them in `self._modules` and shadows
            # the `@property` setters delegating into `self.inner`.
            if name in self._ATTN_LORA_ATTRS and "inner" in self._modules:
                setattr(self._modules["inner"], name, value)
                return
            super().__setattr__(name, value)

        @property
        def wq_a_lora(self) -> nn.Module | None:
            return self.inner.wq_a_lora

        @wq_a_lora.setter
        def wq_a_lora(self, mod: nn.Module | None) -> None:
            self.inner.wq_a_lora = mod

        @property
        def wq_b_lora(self) -> nn.Module | None:
            return self.inner.wq_b_lora

        @wq_b_lora.setter
        def wq_b_lora(self, mod: nn.Module | None) -> None:
            self.inner.wq_b_lora = mod

        @property
        def wkv_lora(self) -> nn.Module | None:
            return self.inner.wkv_lora

        @wkv_lora.setter
        def wkv_lora(self, mod: nn.Module | None) -> None:
            self.inner.wkv_lora = mod

        @property
        def wo_a_lora(self) -> nn.Module | None:
            return self.inner.wo_a_lora

        @wo_a_lora.setter
        def wo_a_lora(self, mod: nn.Module | None) -> None:
            self.inner.wo_a_lora = mod

        @property
        def wo_b_lora(self) -> nn.Module | None:
            return self.inner.wo_b_lora

        @wo_b_lora.setter
        def wo_b_lora(self, mod: nn.Module | None) -> None:
            self.inner.wo_b_lora = mod

        @torch.compiler.disable
        def forward_bsh(
            self,
            x: Tensor,
            compress_kv_in: Tensor,
            shared_ctx: Dsv41SharedContext,
        ) -> tuple[Tensor, Tensor]:
            return self.inner.forward_bsh(x, compress_kv_in, shared_ctx)

        @torch.compiler.disable
        def forward(
            self,
            hidden_states: Tensor,
            attention_mask: Tensor | None = None,
            **kwargs: Any,
        ) -> tuple[Tensor, None]:
            del attention_mask
            shared_ctx = kwargs.get("shared_ctx") or Dsv41SharedContext()
            compress_kv_in = kwargs.get("compress_kv_in")
            if compress_kv_in is None:
                compress_kv_in = hidden_states.new_empty(
                    (hidden_states.shape[1], 0, self.inner.head_dim)
                )
            out, _ = self.inner.forward(
                hidden_states,
                compress_kv_in=compress_kv_in,
                shared_ctx=shared_ctx,
            )
            return out, None

    class Dsv41MegatronTransformerLayer(TransformerLayer):
        """Megatron `TransformerLayer` for DeepSeek-V4.1-Flash (Engram + mHC + CSA2 + HybridEP MoE)."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.dsv41_config = _dsv41_config_from_megatron(self.config)
            self.layer_id = int(self.layer_number) - 1
            self.is_last_layer = (
                self.layer_id == self.dsv41_config.num_hidden_layers - 1
            )
            dtype = (
                getattr(self.config, "params_dtype", torch.bfloat16) or torch.bfloat16
            )
            self.hc_attn = Dsv41HyperConnection(
                hidden_size=self.dsv41_config.hidden_size,
                hc_mult=self.dsv41_config.hc_mult,
                hc_sinkhorn_iters=self.dsv41_config.hc_sinkhorn_iters,
                hc_eps=self.dsv41_config.hc_eps,
                norm_eps=self.dsv41_config.rms_norm_eps,
            )
            self.hc_ffn = Dsv41HyperConnection(
                hidden_size=self.dsv41_config.hidden_size,
                hc_mult=self.dsv41_config.hc_mult,
                hc_sinkhorn_iters=self.dsv41_config.hc_sinkhorn_iters,
                hc_eps=self.dsv41_config.hc_eps,
                norm_eps=self.dsv41_config.rms_norm_eps,
            )
            if self.layer_id in self.dsv41_config.engram_layer_ids:
                layout = EngramLayout.from_config(self.dsv41_config)
                self.engram: Dsv41Engram | None = Dsv41Engram(
                    layer_id=self.layer_id,
                    hidden_size=self.dsv41_config.hidden_size,
                    hc_mult=self.dsv41_config.hc_mult,
                    n_hash_cols=layout.n_hash_cols,
                    head_dim=layout.head_dim,
                    eps=self.dsv41_config.rms_norm_eps,
                    dtype=dtype,
                )
            else:
                self.engram = None

            _install_clamped_shared_expert_activation(
                self.mlp, self.dsv41_config.swiglu_limit
            )

        def forward_attn_bsh(
            self,
            hidden_states: Tensor,
            pre_mix: Tensor,
            compress_kv: Tensor,
            shared_ctx: Dsv41SharedContext,
        ) -> tuple[Tensor, Tensor, Tensor]:
            """Run optional Engram + Single-Pass mHC Attention sublayer on `[B, S, hc, D]`."""
            x = hidden_states
            if self.engram is not None and self.layer_id in shared_ctx.engram_hashes:
                x = self.engram(
                    x,
                    shared_ctx.engram_hashes[self.layer_id],
                    token_mask=shared_ctx.engram_mask,
                    prefetch_manager=shared_ctx.prefetch_manager,
                    recompute_cache=get_shared_engram_recompute_cache(shared_ctx),
                )

            # Attention sublayer (Single-Pass mHC).
            attn_pre, attn_post, attn_comb = self.hc_attn.mixes(x)
            attn_in = Dsv41HyperConnection.hc_pre(x, pre_mix)
            attn_normed = _first_tensor(apply_module(self.input_layernorm)(attn_in))
            attn_out, compress_kv_out = cast(Any, self.self_attention).forward_bsh(
                attn_normed, compress_kv, shared_ctx
            )
            x = Dsv41HyperConnection.hc_post(attn_out, x, attn_post, attn_comb)
            return x, attn_pre, compress_kv_out

        def forward_ffn_bsh(
            self,
            hidden_states: Tensor,
            attn_pre: Tensor,
            shared_ctx: Dsv41SharedContext,
            *,
            padding_mask: Tensor | None = None,
        ) -> tuple[Tensor, Tensor]:
            """Run Single-Pass mHC FFN/MoE sublayer on `[B, S, hc, D]` (supports `moe_tail` cache)."""
            del shared_ctx
            x = hidden_states
            # FFN / MoE sublayer (Megatron MoELayer expects `[S, B, D]`).
            ffn_pre, ffn_post, ffn_comb = self.hc_ffn.mixes(x)
            ffn_in = Dsv41HyperConnection.hc_pre(x, attn_pre)
            ffn_normed = _first_tensor(apply_module(self.pre_mlp_layernorm)(ffn_in))
            ffn_sbd = ffn_normed.transpose(0, 1).contiguous()
            tail_ctx = get_active_moe_tail_context()
            if tail_ctx is not None:
                cache, layer_id = tail_ctx
                if torch.is_grad_enabled() and cache.has(layer_id):
                    cached = cache.pop(layer_id)
                    assert cached is not None
                    with moe_tail_recompute_skip_scope():
                        recomp_sbd = _first_tensor(
                            self.mlp(ffn_sbd, padding_mask=padding_mask)
                        )
                    mlp_out_sbd = replace_forward_value(recomp_sbd, cached)
                else:
                    mlp_out_sbd = _first_tensor(
                        self.mlp(ffn_sbd, padding_mask=padding_mask)
                    )
                    cache.store(layer_id, mlp_out_sbd)
            else:
                mlp_out_sbd = _first_tensor(
                    self.mlp(ffn_sbd, padding_mask=padding_mask)
                )
            _release_transient_moe_dispatcher_state(self.mlp)
            ffn_out = mlp_out_sbd.transpose(0, 1)
            x = Dsv41HyperConnection.hc_post(ffn_out, x, ffn_post, ffn_comb)
            return x, ffn_pre

        def forward_bsh(
            self,
            hidden_states: Tensor,
            pre_mix: Tensor,
            compress_kv: Tensor,
            shared_ctx: Dsv41SharedContext,
            *,
            padding_mask: Tensor | None = None,
        ) -> tuple[Tensor, Tensor, Tensor]:
            """Run one layer on 4-stream `[B, S, hc, D]`; returns `(x, ffn_pre, compress_kv)`."""
            x, attn_pre, compress_kv_out = self.forward_attn_bsh(
                hidden_states, pre_mix, compress_kv, shared_ctx
            )
            x, ffn_pre = self.forward_ffn_bsh(
                x, attn_pre, shared_ctx, padding_mask=padding_mask
            )
            return x, ffn_pre, compress_kv_out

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
            attention_bias: Tensor | None = None,
            inference_context: Any = None,
            packed_seq_params: Any = None,
            sequence_len_offset: Tensor | None = None,
            padding_mask: Tensor | None = None,
            **kwargs: Any,
        ) -> tuple[Tensor, Tensor | None]:
            """Fallback Megatron `TransformerLayer.forward` for single-layer invocation."""
            del (
                attention_mask,
                context_mask,
                rotary_pos_emb,
                rotary_pos_cos,
                rotary_pos_sin,
                rotary_pos_cos_sin,
                attention_bias,
                inference_context,
                packed_seq_params,
                sequence_len_offset,
            )
            shared_ctx = kwargs.get("shared_ctx") or Dsv41SharedContext()
            if hidden_states.ndim == 3:
                # [S, B, D] -> [B, S, hc, D]
                x_bsh = Dsv41HyperConnection.expand(
                    hidden_states.transpose(0, 1), self.dsv41_config.hc_mult
                )
            else:
                x_bsh = hidden_states.transpose(0, 1)
            B, S = x_bsh.shape[:2]
            pre_mix = Dsv41HyperConnection.initial_pre_mix(
                (B, S), self.dsv41_config.hc_mult, device=x_bsh.device
            )
            ckv = x_bsh.new_empty((B, 0, self.dsv41_config.head_dim))
            x_out, _ffn_pre, _ckv = self.forward_bsh(
                x_bsh, pre_mix, ckv, shared_ctx, padding_mask=padding_mask
            )
            out_sbd = x_out.transpose(0, 1)
            return (
                make_viewless_tensor(
                    inp=out_sbd,
                    requires_grad=out_sbd.requires_grad,
                    keep_graph=True,
                ),
                context,
            )

    class Dsv41MegatronFinalNorm(MegatronModule):
        """Megatron final norm: collapses 4-stream `[B, S, hc, D]` via Layer 39 `ffn_pre` + RMSNorm."""

        def __init__(
            self,
            config: TransformerConfig,
            hidden_size: int,
            eps: float = 1e-20,
            **_: Any,
        ) -> None:
            super().__init__(config=config)
            self.norm = Dsv41RMSNorm(
                hidden_size,
                eps=float(eps),
                dtype=getattr(config, "params_dtype", torch.bfloat16) or torch.bfloat16,
            )

        @property
        def weight(self) -> nn.Parameter:
            return self.norm.weight

        def forward(
            self,
            hidden_states: Tensor,
            pre_mix: Tensor | None = None,
        ) -> Tensor:
            x = hidden_states
            if x.ndim == 4:
                if pre_mix is None:
                    raise ValueError(
                        "Dsv41MegatronFinalNorm received 4-stream hidden_states without final pre_mix."
                    )
                x = Dsv41HyperConnection.hc_pre(x, pre_mix)
            return self.norm(x)

    return {
        "Dsv41MegatronRMSNorm": Dsv41MegatronRMSNorm,
        "Dsv41MegatronRouter": Dsv41MegatronRouter,
        "Dsv41MegatronAttention": Dsv41MegatronAttention,
        "Dsv41MegatronTransformerLayer": Dsv41MegatronTransformerLayer,
        "Dsv41MegatronFinalNorm": Dsv41MegatronFinalNorm,
    }


_MEGATRON_CLASSES_CACHE: dict[str, type[Any]] | None = None


def get_dsv41_megatron_classes() -> dict[str, type[Any]]:
    global _MEGATRON_CLASSES_CACHE
    if _MEGATRON_CLASSES_CACHE is None:
        _MEGATRON_CLASSES_CACHE = _build_megatron_classes()
    return _MEGATRON_CLASSES_CACHE


def attach_engram_tables_to_decoder(
    model_chunk: Any,
    tables: dict[int, HostEngramTable],
    *,
    hasher: NgramHashState | None = None,
) -> None:
    """Attach frozen host `HostEngramTable`s (and optional `NgramHashState`) to a Megatron decoder."""
    root = model_chunk
    while hasattr(root, "module"):
        root = root.module
    lang = getattr(root, "language_model", root)
    decoder = getattr(lang, "decoder", lang)
    layers = getattr(decoder, "layers", ())
    for layer in layers:
        layer_id = int(
            getattr(layer, "layer_id", int(getattr(layer, "layer_number", 1)) - 1)
        )
        engram = getattr(layer, "engram", None)
        if engram is not None and layer_id in tables:
            engram.set_host_table(tables[layer_id])
    setattr(decoder, "_art_dsv41_engram_tables", dict(tables))
    if hasher is not None:
        setattr(decoder, "_art_dsv41_ngram_hasher", hasher)


def dsv41_megatron_decoder_forward(
    decoder: Any,
    hidden_states_sbd: Tensor,
    shared_ctx: Dsv41SharedContext,
    *,
    recompute: bool = False,
    offload_controller: Dsv41MhcOffloadController | None = None,
    padding_mask: Tensor | None = None,
    moe_tail_cache: Dsv41MoeTailCache | None = None,
    free_bytes_override: int | None = None,
) -> Tensor:
    """Run all `Dsv41MegatronTransformerLayer`s with explicit `(x, pre_mix, compress_kv)` carrier.

    Input `hidden_states_sbd` has Megatron `[S_local, B, D]` shape; returns normalized
    `[S_local, B, D]` ready for `GPTModel.output_layer`.
    """
    layers = list(getattr(decoder, "layers", ()))
    if not layers:
        return hidden_states_sbd

    cfg: Dsv41Config = layers[0].dsv41_config
    # Convert Megatron [S, B, D] -> [B, S, D] for CSA2/mHC.
    x_bsd = hidden_states_sbd.transpose(0, 1).contiguous()
    B, S, _ = x_bsd.shape
    x = Dsv41HyperConnection.expand(x_bsd, cfg.hc_mult)
    pre_mix = Dsv41HyperConnection.initial_pre_mix((B, S), cfg.hc_mult, device=x.device)
    compress_kv = x_bsd.new_empty((B, 0, cfg.head_dim))

    engram_by_layer = {
        layer.layer_id: layer.engram
        for layer in layers
        if getattr(layer, "engram", None) is not None
        and getattr(layer.engram, "host_table", None) is not None
    }
    prefetched_layers: set[int] = set()

    engram_recompute_cache: EngramRecomputeCache | None = None
    active_tail_cache: Dsv41MoeTailCache | None = None

    def _prefetch_engram_layer(target_id: int) -> None:
        pm = shared_ctx.prefetch_manager
        if pm is None or target_id in prefetched_layers:
            return
        eng = engram_by_layer.get(target_id)
        if (
            eng is not None
            and eng.host_table is not None
            and target_id in shared_ctx.engram_hashes
        ):
            pm.prefetch(
                target_id,
                eng.host_table,
                shared_ctx.engram_hashes[target_id],
                x.device,
                recompute_cache=engram_recompute_cache,
            )
            prefetched_layers.add(target_id)

    def _maybe_prefetch_ahead(cur_layer_id: int) -> None:
        if dsv41_async_engram_enabled():
            _prefetch_engram_layer(cur_layer_id + 2)
        _prefetch_engram_layer(cur_layer_id + 1)

    if not recompute or not torch.is_grad_enabled():
        set_shared_engram_recompute_cache(shared_ctx, None)
        pm = shared_ctx.prefetch_manager
        if pm is not None:
            pm.begin_step(cache_recompute_layers=None)
            if dsv41_async_engram_enabled():
                for lid in sorted(engram_by_layer):
                    if lid <= 2:
                        _prefetch_engram_layer(lid)
        try:
            for layer in layers:
                _maybe_prefetch_ahead(layer.layer_id)
                x, pre_mix, compress_kv = layer.forward_bsh(
                    x, pre_mix, compress_kv, shared_ctx, padding_mask=padding_mask
                )
        except BaseException:
            if pm is not None:
                pm.clear()
            raise
    else:
        cp_size = (
            int(shared_ctx.cp_info.cp_size) if shared_ctx.cp_info is not None else 1
        )
        s_global = (
            int(shared_ctx.cp_info.global_seq_len)
            if shared_ctx.cp_info is not None
            else int(S) * cp_size
        )
        req_mode = parse_dsv41_ac_mode()
        want_tail = dsv41_moe_tail_cache_enabled()
        r3_req = is_r3_full_recompute_required()
        cal_active = is_memory_calibration_active()
        needs_collective_ac = (
            req_mode != "full" and not r3_req and not cal_active
        ) or (want_tail and not cal_active)
        if needs_collective_ac:
            raw_free = (
                free_bytes_override
                if free_bytes_override is not None
                else query_live_free_hbm_bytes(x.device)
            )
            sync_groups = resolve_in_stage_ac_sync_groups(layers, shared_ctx)
            free_bytes, s_local_sync = resolve_collective_ac_inputs(
                device=x.device,
                s_local=int(S),
                free_bytes=raw_free,
                sync_group=sync_groups,
            )
        else:
            free_bytes = free_bytes_override
            s_local_sync = int(S)
        s_global_sync = max(s_global, s_local_sync * cp_size)
        plan: Dsv41AcPlan = build_dsv41_ac_plan(
            num_layers=len(layers),
            s_local=s_local_sync,
            s_global=s_global_sync,
            batch_size=int(B),
            hidden_size=cfg.hidden_size,
            moe_intermediate_size=cfg.moe_intermediate_size,
            topk=cfg.num_experts_per_tok,
            num_heads=cfg.num_attention_heads,
            head_dim=cfg.head_dim,
            qk_rope_head_dim=cfg.qk_rope_head_dim,
            q_lora_rank=cfg.q_lora_rank,
            o_lora_rank=cfg.o_lora_rank,
            hc_mult=cfg.hc_mult,
            engram_layer_ids=cfg.engram_layer_ids,
            engram_hash_cols=max(1, cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads,
            engram_head_dim=cfg.engram_head_dim,
            free_bytes=free_bytes,
            mode=req_mode,
            moe_tail_cache_requested=want_tail,
            r3_full_recompute_required=r3_req,
            calibration_active=cal_active,
        )
        setattr(decoder, "_art_dsv41_last_ac_plan", plan)

        if plan.use_moe_tail_cache:
            install_hybrid_ep_combine_skip_hook()
            active_tail_cache = (
                moe_tail_cache if moe_tail_cache is not None else Dsv41MoeTailCache()
            )
            active_tail_cache.clear()
        setattr(
            decoder,
            "_art_dsv41_last_moe_tail_cache_stats",
            active_tail_cache.stats if active_tail_cache is not None else None,
        )

        engram_cache_layers: set[int] = set()
        if plan.use_engram_recompute_cache:
            for idx, layer in enumerate(layers):
                if (
                    layer.layer_id in engram_by_layer
                    and plan.layer_modes[idx] != "none"
                ):
                    engram_cache_layers.add(layer.layer_id)
        if engram_cache_layers:
            engram_recompute_cache = EngramRecomputeCache(engram_cache_layers)
        set_shared_engram_recompute_cache(shared_ctx, engram_recompute_cache)
        setattr(
            decoder,
            "_art_dsv41_last_engram_recompute_cache_stats",
            engram_recompute_cache.stats
            if engram_recompute_cache is not None
            else None,
        )

        pm = shared_ctx.prefetch_manager
        if pm is not None:
            pm.begin_step(cache_recompute_layers=None)
            if dsv41_async_engram_enabled():
                for lid in sorted(engram_by_layer):
                    if lid <= 2:
                        _prefetch_engram_layer(lid)

        hidden_bytes = x.numel() * x.element_size()
        scope_cm: Any = (
            offload_controller.checkpointed_forward_scope(
                is_cuda=x.is_cuda, hidden_bytes=hidden_bytes
            )
            if (offload_controller is not None and plan.allow_mhc_offload)
            else nullcontext(None)
        )
        try:
            with scope_cm as session:
                for idx, layer in enumerate(layers):
                    _maybe_prefetch_ahead(layer.layer_id)
                    lmode = plan.layer_modes[idx]
                    if lmode == "none":
                        x, pre_mix, compress_kv = layer.forward_bsh(
                            x,
                            pre_mix,
                            compress_kv,
                            shared_ctx,
                            padding_mask=padding_mask,
                        )
                        continue

                    if lmode == "attn_only" and hasattr(layer, "forward_attn_bsh"):

                        def _make_attn_step(_layer: Any) -> Any:
                            def _step(
                                _x: Tensor, _pre: Tensor, _ckv: Tensor
                            ) -> tuple[Tensor, Tensor, Tensor]:
                                return _layer.forward_attn_bsh(
                                    _x, _pre, _ckv, shared_ctx
                                )

                            return _step

                        x, attn_pre, compress_kv = cast(
                            tuple[Tensor, Tensor, Tensor],
                            torch_checkpoint(
                                _make_attn_step(layer),
                                x,
                                pre_mix,
                                compress_kv,
                                use_reentrant=False,
                            ),
                        )
                        x, pre_mix = layer.forward_ffn_bsh(
                            x, attn_pre, shared_ctx, padding_mask=padding_mask
                        )
                        continue

                    if session is not None:
                        session.register_boundary(idx, x)

                    def _make_step(
                        _layer: Any, _cache: Dsv41MoeTailCache | None
                    ) -> Any:
                        def _step(
                            _x: Tensor, _pre: Tensor, _ckv: Tensor
                        ) -> tuple[Tensor, Tensor, Tensor]:
                            if _cache is not None:
                                with _cache.layer_scope(_layer.layer_id):
                                    return _layer.forward_bsh(
                                        _x,
                                        _pre,
                                        _ckv,
                                        shared_ctx,
                                        padding_mask=padding_mask,
                                    )
                            return _layer.forward_bsh(
                                _x,
                                _pre,
                                _ckv,
                                shared_ctx,
                                padding_mask=padding_mask,
                            )

                        return _step

                    try:
                        x, pre_mix, compress_kv = cast(
                            tuple[Tensor, Tensor, Tensor],
                            torch_checkpoint(
                                _make_step(layer, active_tail_cache),
                                x,
                                pre_mix,
                                compress_kv,
                                use_reentrant=False,
                            ),
                        )
                    finally:
                        if session is not None:
                            session.clear_boundary()
        except BaseException:
            if engram_recompute_cache is not None:
                engram_recompute_cache.clear()
            if active_tail_cache is not None:
                active_tail_cache.clear()
            if pm is not None:
                pm.clear()
            raise

    final_norm = getattr(decoder, "final_layernorm", None)
    if final_norm is not None:
        collapsed_bsd = final_norm(x, pre_mix=pre_mix)
    else:
        collapsed_bsd = Dsv41HyperConnection.hc_pre(x, pre_mix)
    out_sbd = collapsed_bsd.transpose(0, 1).contiguous()
    _attach_backward_cache_cleanup(out_sbd, engram_recompute_cache, active_tail_cache)
    return out_sbd


def _resolve_cp_info(
    decoder: Any, local_seq_len: int
) -> Dsv41ContextParallelInfo | None:
    layers = getattr(decoder, "layers", ())
    if not layers:
        return None
    cp_group = getattr(getattr(layers[0], "self_attention", None), "cp_group", None)
    if cp_group is None:
        return None
    cp_size = int(cp_group.size()) if hasattr(cp_group, "size") else 1
    if cp_size <= 1:
        return None
    cp_rank = int(cp_group.rank()) if hasattr(cp_group, "rank") else 0
    return Dsv41ContextParallelInfo(
        cp_rank=cp_rank,
        cp_size=cp_size,
        cp_group=cp_group,
        local_start=cp_rank * int(local_seq_len),
        global_seq_len=cp_size * int(local_seq_len),
    )


def _slice_engram_hashes_for_cp(
    engram_hashes: dict[int, Tensor],
    local_seq_len: int,
    cp_info: Dsv41ContextParallelInfo | None,
) -> dict[int, Tensor]:
    if cp_info is None or cp_info.cp_size <= 1:
        return engram_hashes
    out: dict[int, Tensor] = {}
    if cp_info.local_to_global is not None:
        l2g = cp_info.local_to_global.detach().cpu().to(torch.long)
        valid = (
            cp_info.local_valid_mask.detach().cpu()
            if cp_info.local_valid_mask is not None
            else (l2g >= 0)
        )
        l2g_clamped = l2g.clamp_min(0)
        for lid, h in engram_hashes.items():
            if int(h.shape[1]) == int(local_seq_len) and int(h.shape[1]) != int(
                cp_info.global_seq_len
            ):
                out[lid] = h
            else:
                idx = l2g_clamped.to(device=h.device)
                sliced = h.index_select(1, idx).contiguous()
                if not bool(valid.all().item()):
                    v_mask = valid.to(device=h.device).view(1, -1, 1)
                    sliced = torch.where(v_mask, sliced, torch.zeros_like(sliced))
                out[lid] = sliced
        return out
    s0 = cp_info.local_start
    s1 = s0 + int(local_seq_len)
    for lid, h in engram_hashes.items():
        if int(h.shape[1]) == int(local_seq_len):
            out[lid] = h
        else:
            out[lid] = h[:, s0:s1, :].contiguous()
    return out


def install_dsv41_decoder_runtime(
    model_chunks: Sequence[Any],
) -> list[Dsv41MhcOffloadController]:
    """Wire `_preprocess` + `decoder.forward` on Megatron `GPTModel` chunks for DeepSeek-V4.1.

    Installs:
      1. `gpt._preprocess` hook: computes Engram hashes from `input_ids` (using full
         pre-CP tokens when available), marks `decoder_input.requires_grad_(True)` so
         checkpointed backward flows through all 40 layers, and stages pending inputs on
         `decoder._art_dsv41_pending_inputs`.
      2. `decoder.forward` hook: constructs `Dsv41SharedContext` (with `prefix_tree`,
         `cp_info`, `engram_hashes`, `EngramPrefetchManager`) and runs
         `dsv41_megatron_decoder_forward` with full CED checkpointing & pinned-host mHC
         offload (`decoder._art_dsv41_mhc_offload_controller`).
    """
    if dsv41_moe_tail_cache_enabled():
        install_hybrid_ep_combine_skip_hook()
    controllers: list[Dsv41MhcOffloadController] = []
    for chunk in model_chunks:
        root = chunk
        while hasattr(root, "module"):
            root = root.module
        gpt = getattr(root, "language_model", root)
        decoder = getattr(gpt, "decoder", None)
        if decoder is None:
            raise RuntimeError(
                "DeepSeek-V4.1 decoder runtime install found no decoder on chunk "
                f"{type(root).__name__}."
            )
        layers = list(getattr(decoder, "layers", ()))
        if not layers:
            continue

        existing_ctrl = getattr(decoder, "_art_dsv41_mhc_offload_controller", None)
        if isinstance(existing_ctrl, Dsv41MhcOffloadController):
            controllers.append(existing_ctrl)
            continue

        controller = Dsv41MhcOffloadController(num_layers=len(layers))
        setattr(decoder, "_art_dsv41_mhc_offload_controller", controller)
        setattr(decoder, "_art_dsv41_prefetch_manager", EngramPrefetchManager())
        setattr(decoder, "_art_dsv41_pending_input_ids", None)
        setattr(decoder, "_art_dsv41_pending_position_ids", None)
        controllers.append(controller)

        # 1. Hook `gpt._preprocess` to capture `input_ids` / `position_ids` & ensure grad.
        orig_preprocess = getattr(gpt, "_preprocess", None)
        if callable(orig_preprocess) and not getattr(
            orig_preprocess, "_art_dsv41_preprocess_patched", False
        ):

            @wraps(orig_preprocess)
            def _dsv41_preprocess(
                *args: Any,
                _orig: Any = orig_preprocess,
                _gpt: Any = gpt,
                _decoder: Any = decoder,
                **kwargs: Any,
            ) -> Any:
                input_ids = args[0] if len(args) > 0 else kwargs.get("input_ids")
                position_ids = args[1] if len(args) > 1 else kwargs.get("position_ids")
                setattr(_decoder, "_art_dsv41_pending_input_ids", input_ids)
                setattr(_decoder, "_art_dsv41_pending_position_ids", position_ids)
                # DSV4.1 computes its own per-layer YaRN RoPE from `prefix_tree.position_ids`
                # inside `Dsv41Attention` and discards Megatron's `rotary_pos_emb`.
                # Temporarily disable `rotary_pos_emb.cp_group` during `_orig` so
                # Megatron's `get_pos_emb_on_this_cp_rank` does not reshape-crash when
                # general-CP `local_seq_len` is not even (e.g. odd/short sequences).
                rotary_pos_emb = getattr(_gpt, "rotary_pos_emb", None)
                rotary_cp_group = getattr(rotary_pos_emb, "cp_group", None)
                if rotary_cp_group is not None:
                    setattr(rotary_pos_emb, "cp_group", None)
                try:
                    output = list(_orig(*args, **kwargs))
                finally:
                    if rotary_cp_group is not None:
                        setattr(rotary_pos_emb, "cp_group", rotary_cp_group)
                decoder_input = cast(Tensor | None, output[0])
                if (
                    decoder_input is not None
                    and decoder_input.is_leaf
                    and not decoder_input.requires_grad
                ):
                    decoder_input.requires_grad_(True)
                return tuple(output)

            setattr(_dsv41_preprocess, "_art_dsv41_preprocess_patched", True)
            gpt._preprocess = _dsv41_preprocess

        # 2. Hook `decoder.forward` to run explicit CED `(x, pre_mix, compress_kv)` stack.
        orig_decoder_forward = decoder.forward
        if not getattr(orig_decoder_forward, "_art_dsv41_decoder_patched", False):

            @wraps(orig_decoder_forward)
            def _dsv41_decoder_forward(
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
                _decoder: Any = decoder,
                _controller: Dsv41MhcOffloadController = controller,
                **_: Any,
            ) -> Tensor:
                del (
                    attention_mask,
                    context,
                    context_mask,
                    rotary_pos_emb,
                    rotary_pos_cos,
                    rotary_pos_sin,
                    rotary_pos_cos_sin,
                    inference_context,
                    packed_seq_params,
                    sequence_len_offset,
                )
                S_local = int(hidden_states.shape[0])
                # Extract prefix-tree & general CP state prepared by `Dsv41Handler.build_prefix_tree_model_state`.
                prefix_tree: Dsv41PrefixTreeState | None = None
                cp_info: Dsv41ContextParallelInfo | None = None
                model_state = getattr(attention_bias, "model_state", None)
                if isinstance(model_state, dict):
                    pt = model_state.get("dsv41")
                    if isinstance(pt, Dsv41PrefixTreeState):
                        prefix_tree = pt
                    cp_from_state = model_state.get("dsv41_cp_info")
                    if isinstance(cp_from_state, Dsv41ContextParallelInfo):
                        cp_info = cp_from_state
                if cp_info is None:
                    cp_info = _resolve_cp_info(_decoder, S_local)

                # Compute Engram hashes from captured `input_ids` when hasher is attached.
                input_ids = getattr(_decoder, "_art_dsv41_pending_input_ids", None)
                setattr(_decoder, "_art_dsv41_pending_input_ids", None)
                setattr(_decoder, "_art_dsv41_pending_position_ids", None)

                engram_hashes: dict[int, Tensor] = {}
                hasher = getattr(_decoder, "_art_dsv41_ngram_hasher", None)
                if isinstance(hasher, NgramHashState) and isinstance(input_ids, Tensor):
                    group_ids = (
                        prefix_tree.group_ids
                        if prefix_tree is not None
                        else getattr(attention_bias, "group_ids", None)
                    )
                    parent_ids = (
                        prefix_tree.parent_ids
                        if prefix_tree is not None
                        else getattr(attention_bias, "parent_ids", None)
                    )
                    hash_input_ids = input_ids
                    if (
                        cp_info is not None
                        and cp_info.cp_size > 1
                        and cp_info.global_to_gathered is not None
                        and int(input_ids.shape[-1]) == S_local
                    ):
                        ids_2d = (
                            input_ids if input_ids.ndim == 2 else input_ids.unsqueeze(0)
                        )
                        hash_input_ids = all_gather_to_global_nograd(
                            ids_2d, cp_info=cp_info
                        )
                    raw_hashes = hasher.hash_batch(
                        hash_input_ids,
                        group_ids=group_ids,
                        parent_ids=parent_ids,
                    )
                    engram_hashes = _slice_engram_hashes_for_cp(
                        raw_hashes, S_local, cp_info
                    )

                pm = getattr(_decoder, "_art_dsv41_prefetch_manager", None)
                shared_ctx = Dsv41SharedContext(
                    engram_hashes=engram_hashes,
                    prefix_tree=prefix_tree,
                    cp_info=cp_info,
                    prefetch_manager=pm,
                )
                cfg_obj = getattr(_decoder, "config", None)
                recompute = getattr(cfg_obj, "recompute_granularity", None) in {
                    "full",
                    "selective",
                }
                return dsv41_megatron_decoder_forward(
                    _decoder,
                    hidden_states,
                    shared_ctx,
                    recompute=recompute,
                    offload_controller=_controller,
                    padding_mask=padding_mask,
                )

            setattr(_dsv41_decoder_forward, "_art_dsv41_decoder_patched", True)
            decoder.forward = _dsv41_decoder_forward

    return controllers


__all__ = [
    "attach_engram_tables_to_decoder",
    "dsv41_megatron_decoder_forward",
    "get_dsv41_megatron_classes",
    "install_dsv41_decoder_runtime",
]
