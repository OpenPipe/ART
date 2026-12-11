"""Qwen4 QSA Sparse-GQA self-attention module (`Qwen4QSAAttention`).

Executes the 10 `indexed_attention` layers (`layer_idx % 4 == 3`: 3, 7, ..., 39)
of `Qwen/Qwen4-35B-A3B`:
  - `q_proj`: `[H -> 16 * 512 = 8192]` column-parallel in native HF/vLLM per-head
    interleaved `(query, gate)` layout (`view(..., local_q_heads, 2 * head_dim) -> chunk(2, dim=-1)`),
    so exported `q_proj` LoRA tensors require ZERO permutation for vLLM!
  - `k_proj`, `v_proj`: `[H -> 2 * 256 = 512]` column-parallel (`H_kv=2`, `D=256`).
  - `o_proj`: `[4096 -> 2048]` row-parallel.
  - `q_norm`, `k_norm`: `Qwen4RMSNorm(256, eps=1e-6)` (`1 + weight`).
  - `indexer`: `Qwen4QSAIndexer` (replicated across TP, `index_qk_proj` + `q_layernorm` + `k_layernorm`).
  - Partial interleaved M-RoPE (`rotary_dim=64`, `mrope_section=[11, 11, 10]`, `rope_theta=1e7`).
  - Dense causal FlashAttention / FlexAttention / ART CP fast path when every query has
    `<= token_budget + compress_ratio - 1` (`<= 2051`) visible keys (`ART_QWEN4_QSA_DENSE_SHORTCUT=1`),
    eliminating indexer + TileLang sparse attention overhead completely on short/medium batches.
  - Leak-free AC recompute caching of frozen `@torch.no_grad()` `topk_indices`
    (`ART_QWEN4_CACHE_QSA_INDICES=1`), eliminating the duplicate indexer forward and CP
    stage exchange during activation recomputation.
  - Sparse attention via `art.megatron.qwen4.tilelang_qsa` (both CP=1 and CP>1 via
    ART's `cp_stage` KV exchange + backward reduction).
  - Sigmoid output gate: `attn_output = attn_output * torch.sigmoid(gate)` -> `o_proj`.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import math
import os
import sys
from typing import Any, Literal, cast

from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.mappings import (
    gather_from_sequence_parallel_region,
)
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import build_module
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import get_pg_size
import torch
from torch import Tensor
import torch.nn.functional as F

from art.megatron.context_parallel.executor import run_context_parallel
from art.megatron.context_parallel.types import ArtContextParallelState
from art.megatron.flex_attn.attention import (
    FlexAttentionWrapper,
    PrefixTreeAttentionState,
)
from art.megatron.flex_attn.compiled import flash_sparse_block_size_for_head_dim
from art.megatron.glm52.cp_stage import (
    drain_stage_fetches,
    launch_remote_stage_fetches,
    launch_remote_stage_reduce,
    reduce_local_stage_rows_,
    stage_kv_rows,
)
from art.megatron.qwen4.hc import Qwen4RMSNorm
from art.megatron.qwen4.qsa_indexer import (
    Qwen4PrefixTreeState,
    Qwen4QSAIndexer,
    apply_qwen4_rope,
)
from art.megatron.qwen4.tilelang_qsa import (
    backward_tilelang,
    forward_tilelang,
    qsa_sparse_gqa,
)

_FA4_FUNC: Any = None
_FA4_VARLEN_FUNC: Any = None
try:
    _fa4_mod = importlib.import_module("flash_attn.cute")
    _FA4_FUNC = getattr(_fa4_mod, "flash_attn_func", None)
    _FA4_VARLEN_FUNC = getattr(_fa4_mod, "flash_attn_varlen_func", None)
except Exception:
    _FA4_FUNC = None
    _FA4_VARLEN_FUNC = None


def _env_flag_enabled(name: str, *, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


def qsa_dense_shortcut_enabled() -> bool:
    return _env_flag_enabled("ART_QWEN4_QSA_DENSE_SHORTCUT", default=True)


def qsa_cache_indices_enabled() -> bool:
    return _env_flag_enabled("ART_QWEN4_CACHE_QSA_INDICES", default=True)


def _qsa_checkpoint_phase() -> Literal["none", "save", "recompute"]:
    """Detect Megatron / TransformerEngine activation checkpointing phase with zero sync."""
    tp_rand = sys.modules.get("megatron.core.tensor_parallel.random")
    if tp_rand is not None:
        is_ckpt_fn = getattr(tp_rand, "is_checkpointing", None)
        if callable(is_ckpt_fn) and bool(is_ckpt_fn()):
            return "recompute" if torch.is_grad_enabled() else "save"

    te_base = sys.modules.get("transformer_engine.pytorch.module.base")
    if te_base is not None:
        is_fp8_recomp = getattr(te_base, "is_fp8_activation_recompute_enabled", None)
        in_recomp_phase = getattr(te_base, "in_fp8_activation_recompute_phase", None)
        if callable(is_fp8_recomp) and bool(is_fp8_recomp()):
            if callable(in_recomp_phase) and bool(in_recomp_phase()):
                return "recompute"
            return "save"

    return "none"


def _can_use_fa4_dense(q: Tensor, k: Tensor, v: Tensor) -> bool:
    if not q.is_cuda or q.dtype is not torch.bfloat16:
        return False
    if k.dtype is not torch.bfloat16 or v.dtype is not torch.bfloat16:
        return False
    major, _ = torch.cuda.get_device_capability(q.device)
    return major >= 9


@dataclass
class Qwen4QSAAttentionSubmodules:
    q_proj: Any = None
    k_proj: Any = None
    v_proj: Any = None
    o_proj: Any = None


def _first_tensor(value: Any) -> Tensor:
    return value[0] if isinstance(value, tuple) else value


def _extract_qwen4_state(attention_bias: Any) -> Qwen4PrefixTreeState | None:
    if attention_bias is None:
        return None
    model_state = getattr(attention_bias, "model_state", None)
    if not isinstance(model_state, dict):
        return None
    state = model_state.get("qwen4")
    if state is None:
        return None
    if not isinstance(state, Qwen4PrefixTreeState):
        raise TypeError(
            f"Expected Qwen4PrefixTreeState in model_state['qwen4'], got {type(state).__name__}."
        )
    return state


def _combined_stage_tensor(
    local_tensor: Tensor,
    cp_state: ArtContextParallelState,
) -> tuple[Tensor, tuple[int, ...]]:
    fetches = launch_remote_stage_fetches(local_tensor, cp_state)
    parts = tuple(
        stage_kv_rows(local_tensor, stage, cp_state, fetches)
        for stage in cp_state.rank_plan.stage_plans
    )
    drain_stage_fetches(fetches)
    if not parts:
        raise RuntimeError("Qwen4 CP plan has no KV stages.")
    return (
        parts[0] if len(parts) == 1 else torch.cat(parts, dim=0),
        tuple(int(p.shape[0]) for p in parts),
    )


class _ContextParallelQsaSparseGqa(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: Tensor,  # [1, S_local, H_q, D]
        k: Tensor,  # [1, S_local, H_kv, D]
        v: Tensor,  # [1, S_local, H_kv, D]
        indices: Tensor,  # [1, S_local, topk]
        state: Qwen4PrefixTreeState,
        scale: float,
    ) -> Tensor:
        cp_state = cast(ArtContextParallelState, state.context_parallel_state)
        valid = int(sum(cp_state.rank_plan.local_valid_lengths))
        num_kv_heads = int(k.shape[2])
        head_dim = int(k.shape[3])

        kv_flat = torch.cat(
            (
                k[0, :valid].reshape(valid, num_kv_heads * head_dim),
                v[0, :valid].reshape(valid, num_kv_heads * head_dim),
            ),
            dim=-1,
        ).contiguous()
        combined_kv, _ = _combined_stage_tensor(kv_flat, cp_state)
        comb_len = int(combined_kv.shape[0])
        k_comb, v_comb = combined_kv.chunk(2, dim=-1)
        k_comb = k_comb.view(1, comb_len, num_kv_heads, head_dim).contiguous()
        v_comb = v_comb.view(1, comb_len, num_kv_heads, head_dim).contiguous()

        q_valid = q[:, :valid].contiguous()
        idx_valid = indices[:, :valid].contiguous()
        if valid == 0:
            out_valid = torch.empty_like(q_valid)
            lse_valid = torch.empty(
                (q_valid.shape[0], 0, q_valid.shape[2]),
                device=q.device,
                dtype=torch.float32,
            )
            safe_idx = idx_valid
        else:
            out_valid, lse_valid, safe_idx = forward_tilelang(
                q_valid,
                k_comb,
                v_comb,
                idx_valid,
                scale=float(scale),
            )
        ctx.save_for_backward(
            q_valid,
            kv_flat,
            safe_idx,
            out_valid.contiguous(),
            lse_valid.contiguous(),
        )
        ctx.state = state
        ctx.scale = float(scale)
        ctx.valid = valid
        ctx.q_len = int(q.shape[1])
        ctx.num_kv_heads = num_kv_heads
        ctx.head_dim = head_dim

        if valid == int(q.shape[1]):
            return out_valid
        output = q.new_zeros(q.shape)
        output[:, :valid].copy_(out_valid)
        return output

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        (grad_output,) = cast(tuple[Tensor], grad_outputs)
        q_valid, kv_flat, safe_idx, out_valid, lse_valid = ctx.saved_tensors
        state = cast(Qwen4PrefixTreeState, ctx.state)
        cp_state = cast(ArtContextParallelState, state.context_parallel_state)
        valid = int(ctx.valid)
        q_len = int(ctx.q_len)
        num_kv_heads = int(ctx.num_kv_heads)
        head_dim = int(ctx.head_dim)

        combined_kv, stage_sizes = _combined_stage_tensor(kv_flat, cp_state)
        comb_len = int(combined_kv.shape[0])
        k_comb, v_comb = combined_kv.chunk(2, dim=-1)
        k_comb = k_comb.view(1, comb_len, num_kv_heads, head_dim).contiguous()
        v_comb = v_comb.view(1, comb_len, num_kv_heads, head_dim).contiguous()

        if valid == 0:
            dq_valid = torch.zeros_like(q_valid)
            dk_comb = torch.zeros_like(k_comb)
            dv_comb = torch.zeros_like(v_comb)
        else:
            dq_valid, dk_comb, dv_comb = backward_tilelang(
                q_valid,
                k_comb,
                v_comb,
                safe_idx,
                out_valid,
                lse_valid,
                grad_output[:, :valid].contiguous(),
                scale=float(ctx.scale),
            )
        combined_dkv = torch.cat(
            (
                dk_comb[0].reshape(comb_len, num_kv_heads * head_dim),
                dv_comb[0].reshape(comb_len, num_kv_heads * head_dim),
            ),
            dim=-1,
        ).contiguous()
        dkv_local = torch.zeros_like(kv_flat)

        stage_starts = [0]
        for sz in stage_sizes:
            stage_starts.append(stage_starts[-1] + sz)
        reductions = []
        for stage_index in cp_state.rank_plan.backward_stage_indices:
            stage_plan = cp_state.rank_plan.stage_plans[int(stage_index)]
            start, end = stage_starts[int(stage_index) : int(stage_index) + 2]
            dkv_stage = combined_dkv[start:end]
            if stage_plan.is_local_stage:
                reduce_local_stage_rows_(dkv_local, dkv_stage, stage_plan, cp_state)
            else:
                reductions.append(
                    launch_remote_stage_reduce(
                        dkv_stage, stage_plan, cp_state, dkv_local
                    )
                )
        for reduction in reductions:
            reduction.wait_post_process()

        dk_valid, dv_valid = dkv_local.chunk(2, dim=-1)
        dk_valid = dk_valid.view(1, valid, num_kv_heads, head_dim)
        dv_valid = dv_valid.view(1, valid, num_kv_heads, head_dim)

        if valid == q_len:
            return dq_valid, dk_valid, dv_valid, None, None, None

        dq_pad = grad_output.new_zeros((1, q_len, q_valid.shape[2], head_dim))
        dk_pad = grad_output.new_zeros((1, q_len, num_kv_heads, head_dim))
        dv_pad = grad_output.new_zeros((1, q_len, num_kv_heads, head_dim))
        dq_pad[:, :valid].copy_(dq_valid)
        dk_pad[:, :valid].copy_(dk_valid)
        dv_pad[:, :valid].copy_(dv_valid)
        return dq_pad, dk_pad, dv_pad, None, None, None


def _rotary_cos_sin(
    rotary_pos_emb: Tensor | None,
    *,
    seq_len: int,
    bsz: int,
    device: torch.device,
    dtype: torch.dtype,
    rotary_dim: int,
    rope_theta: float,
) -> tuple[Tensor, Tensor]:
    """Convert MCore `rotary_pos_emb` (`[S, B, 1, rotary_dim]` or `[S, 1, 1, rotary_dim]`) into `[B, S, rotary_dim]` cos/sin."""
    if rotary_pos_emb is not None:
        emb = rotary_pos_emb
        if emb.ndim == 4:
            # MCore layout: [S, B_or_1, 1, rotary_dim]
            emb = emb.squeeze(2).transpose(0, 1)  # [B_or_1, S, rotary_dim]
        elif emb.ndim == 3:
            emb = (
                emb.transpose(0, 1)
                if emb.shape[0] == seq_len and emb.shape[1] == bsz
                else emb
            )
        if emb.shape[0] == 1 and bsz > 1:
            emb = emb.expand(bsz, -1, -1)
        emb_f = emb.float()
        return emb_f.cos().to(dtype=dtype), emb_f.sin().to(dtype=dtype)

    # Standalone fallback when called without GPTModel._preprocess rotary_pos_emb
    inv_freq = 1.0 / (
        rope_theta
        ** (
            torch.arange(0, rotary_dim, 2, device=device, dtype=torch.float32)
            / float(rotary_dim)
        )
    )
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1).unsqueeze(0).expand(bsz, -1, -1)
    return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


class Qwen4QSAAttention(MegatronModule):
    """Qwen4 QSA Sparse-GQA self-attention with native interleaved `(Q, gate)` projection."""

    def __init__(
        self,
        config: TransformerConfig,
        submodules: Qwen4QSAAttentionSubmodules,
        layer_number: int,
        pg_collection: ProcessGroupCollection | None = None,
        **_: Any,
    ) -> None:
        super().__init__(config=config)
        self.layer_number = int(layer_number)
        self.pg_collection = pg_collection
        self.tp_group = pg_collection.tp if pg_collection is not None else None
        self.tp_size = get_pg_size(self.tp_group) if self.tp_group is not None else 1

        self.hidden_size = int(config.hidden_size)
        self.num_attention_heads = int(config.num_attention_heads)
        self.num_query_groups = int(config.num_query_groups)
        self.head_dim = int(config.kv_channels)
        self.rotary_dim = int(
            round(self.head_dim * float(getattr(config, "rotary_percent", 0.25)))
        )
        self.rope_theta = float(getattr(config, "qwen4_rope_theta", 10_000_000.0))
        self.scaling = 1.0 / math.sqrt(float(self.head_dim))

        if self.num_attention_heads % self.tp_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by TP ({self.tp_size})."
            )
        if self.num_query_groups % self.tp_size != 0:
            raise ValueError(
                f"num_query_groups ({self.num_query_groups}) must be divisible by TP ({self.tp_size})."
            )

        self.local_q_heads = self.num_attention_heads // self.tp_size
        self.local_kv_heads = self.num_query_groups // self.tp_size
        q_out_dim = self.num_attention_heads * self.head_dim * 2
        kv_out_dim = self.num_query_groups * self.head_dim
        o_in_dim = self.num_attention_heads * self.head_dim

        self.q_proj = build_module(
            submodules.q_proj,
            self.hidden_size,
            q_out_dim,
            config=config,
            init_method=config.init_method,
            gather_output=False,
            bias=bool(getattr(config, "add_qkv_bias", False)),
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name="qsa_q",
            tp_group=self.tp_group,
        )
        self.k_proj = build_module(
            submodules.k_proj,
            self.hidden_size,
            kv_out_dim,
            config=config,
            init_method=config.init_method,
            gather_output=False,
            bias=bool(getattr(config, "add_qkv_bias", False)),
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name="qsa_k",
            tp_group=self.tp_group,
        )
        self.v_proj = build_module(
            submodules.v_proj,
            self.hidden_size,
            kv_out_dim,
            config=config,
            init_method=config.init_method,
            gather_output=False,
            bias=bool(getattr(config, "add_qkv_bias", False)),
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name="qsa_v",
            tp_group=self.tp_group,
        )
        self.o_proj = build_module(
            submodules.o_proj,
            o_in_dim,
            self.hidden_size,
            config=config,
            init_method=config.output_layer_init_method,
            bias=bool(getattr(config, "add_qkv_bias", False)),
            input_is_parallel=True,
            skip_bias_add=True,
            is_expert=False,
            tp_comm_buffer_name="qsa_o",
            tp_group=self.tp_group,
        )

        eps = float(getattr(config, "layernorm_epsilon", 1e-6))
        self.q_norm = Qwen4RMSNorm(self.head_dim, eps=eps)
        self.k_norm = Qwen4RMSNorm(self.head_dim, eps=eps)
        self.indexer = Qwen4QSAIndexer(
            hidden_size=self.hidden_size,
            index_n_heads=int(getattr(config, "qwen4_indexer_n_heads", 4)),
            index_kv_heads=int(getattr(config, "qwen4_indexer_kv_heads", 1)),
            index_head_dim=int(getattr(config, "qwen4_indexer_head_dim", 128)),
            token_budget=int(getattr(config, "qwen4_indexer_budget", 2048)),
            compress_ratio=int(getattr(config, "qwen4_indexer_compress_ratio", 4)),
            eps=eps,
        )

        # Optional LoRA sidecars attached by `apply_qwen4_qsa_lora`
        self.q_lora: Any = None
        self.k_lora: Any = None
        self.v_lora: Any = None

        # Lazy dense FlexAttention wrapper (only constructed when branching prefix-tree
        # dense shortcut triggers) and standalone AC recompute cache for `qwen4_state is None`.
        self._dense_flex_kernel: FlexAttentionWrapper | None = None
        self._standalone_topk_cache: dict[
            tuple[tuple[int, ...], torch.device], Tensor
        ] = {}

    def _get_dense_flex_kernel(self) -> FlexAttentionWrapper:
        if self._dense_flex_kernel is None:
            triton_stages_2 = (self.head_dim,) if self.head_dim >= 256 else ()
            self._dense_flex_kernel = FlexAttentionWrapper(
                triton_num_stages_2_head_dims=triton_stages_2
            )
        return self._dense_flex_kernel

    def _gather_sp(self, x: Tensor) -> Tensor:
        if not self.config.sequence_parallel or self.tp_size == 1:
            return x
        return gather_from_sequence_parallel_region(
            x, tensor_parallel_output_grad=True, group=self.tp_group
        )

    def _apply_col_proj(self, proj: Any, lora: Any, x: Tensor) -> Tensor:
        out = _first_tensor(proj(x))
        if lora is not None:
            x_in = self._gather_sp(x) if self.config.sequence_parallel else x
            out = out + lora(x_in)
        return out

    def _max_dense_logical_pos(self) -> int:
        """Maximum 0-indexed logical position where QSA selects 100% of causal keys."""
        return self.indexer.token_budget + self.indexer.compress_ratio - 2

    def _try_dense_shortcut(
        self,
        q: Tensor,  # [B, S, H_q, D]
        k: Tensor,  # [B, S, H_kv, D]
        v: Tensor,  # [B, S, H_kv, D]
        *,
        qwen4_state: Qwen4PrefixTreeState | None,
        attention_bias: Any,
    ) -> Tensor | None:
        """Run exact dense causal attention when every query has <= 2051 visible keys.

        Returns `[B, S, H_q, D]` output or `None` if sparse QSA is required.
        """
        if not qsa_dense_shortcut_enabled():
            return None

        bsz, seq_len, _, _ = q.shape
        max_dense_pos = self._max_dense_logical_pos()
        enable_gqa = self.local_q_heads != self.local_kv_heads

        # Case 1: Contiguous unpadded sequence (`qwen4_state is None`).
        if qwen4_state is None:
            if seq_len == 0:
                return q.new_empty(q.shape)
            if seq_len - 1 > max_dense_pos:
                return None
            if _FA4_FUNC is not None and _can_use_fa4_dense(q, k, v):
                res = _FA4_FUNC(q, k, v, softmax_scale=self.scaling, causal=True)
                return res[0] if isinstance(res, tuple) else res
            out_bhsd = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                is_causal=True,
                scale=self.scaling,
                enable_gqa=enable_gqa,
            )
            return out_bhsd.transpose(1, 2)

        # Prefix-tree / CP state: require known `max_logical_pos` within dense budget.
        state_max_pos = int(qwen4_state.max_logical_pos)
        if state_max_pos < 0 or state_max_pos > max_dense_pos:
            return None

        # Case 2: CP > 1 (`ArtContextParallelState`).
        if qwen4_state.context_parallel_state is not None:
            if not isinstance(attention_bias, ArtContextParallelState) or bsz != 1:
                return None
            # Verify the head-dim-matched block mask variant was prepared uniformly
            # across all CP ranks (as production `microbatches.py` does) so we never
            # trigger unprepared-mask errors or rank divergence.
            required_block_size = flash_sparse_block_size_for_head_dim(
                head_dim=self.head_dim,
                head_dim_v=self.head_dim,
                device=q.device,
            )
            prepared_variants = getattr(attention_bias, "block_mask_variants", ())
            has_prepared_variant = any(
                v.sliding_window is None
                and (
                    tuple(v.block_size)
                    if isinstance(v.block_size, tuple)
                    else (int(v.block_size), int(v.block_size))
                )
                == tuple(required_block_size)
                for v in prepared_variants
            )
            if not has_prepared_variant:
                return None
            q_sbh = q.view(seq_len, 1, self.local_q_heads, self.head_dim)
            k_sbh = k.view(seq_len, 1, self.local_kv_heads, self.head_dim)
            v_sbh = v.view(seq_len, 1, self.local_kv_heads, self.head_dim)
            out_sbh = run_context_parallel(
                query=q_sbh,
                key=k_sbh,
                value=v_sbh,
                state=attention_bias,
                scale=self.scaling,
                enable_gqa=enable_gqa,
                compile_enabled=True,
                sliding_window=None,
                triton_num_stages_2_head_dims=(
                    (self.head_dim,) if self.head_dim >= 256 else ()
                ),
            )
            return out_sbh.view(1, seq_len, self.local_q_heads, self.head_dim)

        # Case 3: CP = 1 flat non-branching packed varlen sequences (`B = 1`).
        if bsz == 1 and len(qwen4_state.rows) == 1:
            row = qwen4_state.rows[0]
            valid = int(row.valid_tokens)
            if valid == 0:
                return q.new_zeros(q.shape)
            if (
                row.is_flat_varlen
                and row.cu_seqlens is not None
                and _FA4_VARLEN_FUNC is not None
                and _can_use_fa4_dense(q, k, v)
            ):
                q_v = q[0, :valid].contiguous()
                k_v = k[0, :valid].contiguous()
                v_v = v[0, :valid].contiguous()
                res = _FA4_VARLEN_FUNC(
                    q_v,
                    k_v,
                    v_v,
                    cu_seqlens_q=row.cu_seqlens,
                    cu_seqlens_k=row.cu_seqlens,
                    max_seqlen_q=int(row.max_seqlen),
                    max_seqlen_k=int(row.max_seqlen),
                    softmax_scale=self.scaling,
                    causal=True,
                )
                out_v = res[0] if isinstance(res, tuple) else res
                if valid == seq_len:
                    return out_v.unsqueeze(0)
                return F.pad(out_v.unsqueeze(0), (0, 0, 0, 0, 0, seq_len - valid))

        # Case 4: CP = 1 branching prefix-tree (or non-FA4 fallback) via FlexAttention.
        if isinstance(attention_bias, PrefixTreeAttentionState):
            block_mask = attention_bias.block_mask_for_window(None)
            flex_kernel = self._get_dense_flex_kernel()
            out_bhsd = flex_kernel(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                block_mask=block_mask,
                scale=self.scaling,
                enable_gqa=enable_gqa,
            )
            out = out_bhsd.transpose(1, 2)
            # Zero any padding tail tokens to match TileLang QSA exact masked-row semantics.
            for row in qwen4_state.rows:
                valid = int(row.valid_tokens)
                if valid < seq_len:
                    mask = torch.arange(seq_len, device=out.device) < valid
                    if bsz == 1:
                        out = out * mask.view(1, seq_len, 1, 1)
                    else:
                        row_mask = torch.ones(
                            (bsz, seq_len, 1, 1), device=out.device, dtype=out.dtype
                        )
                        row_mask[row.row_index, valid:, 0, 0] = 0
                        out = out * row_mask
            return out

        # No dense mask object available (e.g. standalone unit test with raw Qwen4 state):
        # fall through cleanly to sparse path (whose dense-row fast path skips scoring).
        return None

    def _get_or_compute_topk_indices(
        self,
        *,
        hidden_states: Tensor,
        cos: Tensor,
        sin: Tensor,
        qwen4_state: Qwen4PrefixTreeState | None,
        bsz: int,
        seq_len: int,
    ) -> Tensor:
        """Compute frozen indexer `topk_indices`, reusing cached indices on AC recompute."""
        cache_enabled = qsa_cache_indices_enabled()
        phase = _qsa_checkpoint_phase() if cache_enabled else "none"
        shape_key = (bsz, seq_len, self.hidden_size)
        device = hidden_states.device

        if phase == "recompute":
            if qwen4_state is not None:
                entry = qwen4_state._topk_cache.pop(self.layer_number, None)
                if entry is not None and entry[0] == shape_key and entry[1] == device:
                    return entry[2]
            else:
                cached = self._standalone_topk_cache.pop((shape_key, device), None)
                if cached is not None:
                    return cached

        # Prepare indexer input in [B, S, H] without unnecessary copy for B=1.
        hs_raw = (
            self._gather_sp(hidden_states).detach()
            if self.config.sequence_parallel
            else hidden_states.detach()
        )
        if bsz == 1:
            hs_for_idx = hs_raw.view(1, seq_len, -1)
        else:
            hs_for_idx = hs_raw.transpose(0, 1).contiguous()

        if qwen4_state is not None and qwen4_state.context_parallel_state is not None:
            cp_state = qwen4_state.context_parallel_state
            valid = int(sum(cp_state.rank_plan.local_valid_lengths))
            with torch.no_grad():
                idx_q, idx_k_local = self.indexer.project_qk(hs_for_idx, cos, sin)
                idx_pack = torch.cat(
                    (
                        idx_k_local[0, :valid],
                        cos[0, :valid],
                        sin[0, :valid],
                    ),
                    dim=-1,
                ).contiguous()
                idx_comb, _idx_lens = _combined_stage_tensor(idx_pack, cp_state)
                k_dim = self.indexer.index_head_dim
                r_dim = int(cos.shape[-1])
                idx_k_comb, cos_comb, sin_comb = idx_comb.split(
                    [k_dim, r_dim, r_dim], dim=-1
                )
                topk_indices = self.indexer.forward_with_state(
                    q_local=idx_q,
                    k_combined=idx_k_comb.unsqueeze(0),
                    cos_combined=cos_comb.unsqueeze(0),
                    sin_combined=sin_comb.unsqueeze(0),
                    state=qwen4_state,
                )
        elif qwen4_state is not None:
            with torch.no_grad():
                idx_q, idx_k = self.indexer.project_qk(hs_for_idx, cos, sin)
                topk_indices = self.indexer.forward_with_state(
                    q_local=idx_q,
                    k_combined=idx_k,
                    cos_combined=cos,
                    sin_combined=sin,
                    state=qwen4_state,
                )
        else:
            topk_indices = self.indexer.forward_contiguous(hs_for_idx, cos, sin)

        if phase == "save":
            if qwen4_state is not None:
                qwen4_state._topk_cache[self.layer_number] = (
                    shape_key,
                    device,
                    topk_indices,
                )
            else:
                self._standalone_topk_cache.clear()
                self._standalone_topk_cache[(shape_key, device)] = topk_indices

        return topk_indices

    @torch.compiler.disable
    def forward(
        self,
        hidden_states: Tensor,  # [S, B, H]
        attention_mask: Tensor | None = None,
        rotary_pos_emb: Tensor | None = None,
        attention_bias: Any = None,
        packed_seq_params: Any = None,
        **_kwargs: Any,
    ) -> tuple[Tensor, Tensor | None]:
        del attention_mask, packed_seq_params, _kwargs

        # Project Q+gate, K, V in [S, B, *]
        q_and_gate = self._apply_col_proj(self.q_proj, self.q_lora, hidden_states)
        k_proj_out = self._apply_col_proj(self.k_proj, self.k_lora, hidden_states)
        v_proj_out = self._apply_col_proj(self.v_proj, self.v_lora, hidden_states)

        seq_len, bsz, _ = q_and_gate.shape
        # Native HF/vLLM layout: [S, B, local_q_heads, 2 * head_dim] -> chunk(2, dim=-1).
        # For B=1 (all packed Megatron batches), view directly as [1, S, H, D] with zero copies.
        if bsz == 1:
            q_bshd, gate_bshd = q_and_gate.view(
                1, seq_len, self.local_q_heads, self.head_dim * 2
            ).chunk(2, dim=-1)
            q = self.q_norm(q_bshd)
            k = self.k_norm(
                k_proj_out.view(1, seq_len, self.local_kv_heads, self.head_dim)
            )
            v = v_proj_out.view(1, seq_len, self.local_kv_heads, self.head_dim)
        else:
            q_sbh, gate_sbh = q_and_gate.view(
                seq_len, bsz, self.local_q_heads, self.head_dim * 2
            ).chunk(2, dim=-1)
            q = self.q_norm(q_sbh.transpose(0, 1))
            gate_bshd = gate_sbh.transpose(0, 1)
            k = self.k_norm(
                k_proj_out.view(
                    seq_len, bsz, self.local_kv_heads, self.head_dim
                ).transpose(0, 1)
            )
            v = (
                v_proj_out.view(seq_len, bsz, self.local_kv_heads, self.head_dim)
                .transpose(0, 1)
                .contiguous()
            )

        cos, sin = _rotary_cos_sin(
            rotary_pos_emb,
            seq_len=seq_len,
            bsz=bsz,
            device=q.device,
            dtype=q.dtype,
            rotary_dim=self.rotary_dim,
            rope_theta=self.rope_theta,
        )
        q = apply_qwen4_rope(q, cos.unsqueeze(2), sin.unsqueeze(2))
        k = apply_qwen4_rope(k, cos.unsqueeze(2), sin.unsqueeze(2))

        qwen4_state = _extract_qwen4_state(attention_bias)

        attn_out = self._try_dense_shortcut(
            q,
            k,
            v,
            qwen4_state=qwen4_state,
            attention_bias=attention_bias,
        )
        if attn_out is None:
            topk_indices = self._get_or_compute_topk_indices(
                hidden_states=hidden_states,
                cos=cos,
                sin=sin,
                qwen4_state=qwen4_state,
                bsz=bsz,
                seq_len=seq_len,
            )
            if (
                qwen4_state is not None
                and qwen4_state.context_parallel_state is not None
            ):
                attn_out = _ContextParallelQsaSparseGqa.apply(
                    q, k, v, topk_indices, qwen4_state, self.scaling
                )
            else:
                attn_out = qsa_sparse_gqa(q, k, v, topk_indices, scale=self.scaling)

        # Output sigmoid gate & row-parallel o_proj -> [S, B, H]
        gated = attn_out * torch.sigmoid(gate_bshd)
        if bsz == 1:
            attn_sbd = gated.reshape(seq_len, 1, self.local_q_heads * self.head_dim)
        else:
            attn_sbd = (
                gated.reshape(bsz, seq_len, self.local_q_heads * self.head_dim)
                .transpose(0, 1)
                .contiguous()
            )
        output, bias = self.o_proj(attn_sbd)
        return output, bias


__all__ = [
    "Qwen4QSAAttention",
    "Qwen4QSAAttentionSubmodules",
    "qsa_cache_indices_enabled",
    "qsa_dense_shortcut_enabled",
]
