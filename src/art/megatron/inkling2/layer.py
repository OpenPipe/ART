from __future__ import annotations

from collections.abc import Sequence
import copy
from dataclasses import dataclass
from functools import partial
import os
from types import MethodType
from typing import Any, Literal, cast

from megatron.core import tensor_parallel
from megatron.core.extensions.transformer_engine import TENorm
from megatron.core.tensor_parallel.mappings import (
    copy_to_tensor_model_parallel_region,
    gather_from_sequence_parallel_region,
    gather_from_tensor_model_parallel_region,
    scatter_to_sequence_parallel_region,
)
from megatron.core.transformer.module import MegatronModule, mark_keep_in_fp32
from megatron.core.transformer.transformer_layer import TransformerLayer
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from art.megatron.inkling2.ops import (
    _FusedMessageGateBlend,
    _FusedPairRmsNormCat,
    attn_res_mix,
    batched_message_gate,
    inkling2_fused_ops_enabled,
    message_gate,
    situ_and_mul,
    static_short_conv,
)
from art.megatron.inkling2.prefix_tree import resolve_inkling2_state
from art.megatron.inkling2.quant_experts import clear_inkling2_bf16_weight_cache
from art.megatron.inkling2.spec import (
    Inkling2TextSpec,
    require_inkling2_spec,
    validate_inkling2_pipeline_parallel,
)
from art.megatron.runtime.te_cutlass_grouped_gemm import (
    release_transient_moe_dispatcher_state,
)
from art.megatron.training.model_chunks import unwrap_language_model

INKLING2_MASKED_LOGIT = -1e30
INKLING2_SELECTIVE_AC_ENV = "ART_INKLING2_SELECTIVE_AC"
INKLING2_FUSED_SOFTCAP_ENV = "ART_INKLING2_FUSED_SOFTCAP"
# Minimum local tokens before "auto" selective AC skips recompute (guards tiny
# memory-planner probe shapes against activation-slope inflation).
_SELECTIVE_AC_AUTO_MIN_LOCAL_TOKENS = 512
_SELECTIVE_AC_MIN_SAFETY_BYTES = 16 * (1024**3)
_SELECTIVE_AC_SAFETY_FRAC = 0.15


def inkling2_fused_softcap_enabled(raw: str | None = None) -> bool:
    value = (
        (os.environ.get(INKLING2_FUSED_SOFTCAP_ENV, "1") if raw is None else raw)
        .strip()
        .lower()
    )
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(
        f"{INKLING2_FUSED_SOFTCAP_ENV} must be a boolean ('1'/'0'), got {value!r}."
    )


@dataclass(frozen=True)
class SelectiveAcPolicy:
    mode: Literal["auto", "full", "none", "last", "mlp_only"]
    keep_last: int = 0


def parse_selective_ac_policy(raw: str | None = None) -> SelectiveAcPolicy:
    value = (
        (os.environ.get(INKLING2_SELECTIVE_AC_ENV, "auto") if raw is None else raw)
        .strip()
        .lower()
    )
    if value in {"", "auto"}:
        return SelectiveAcPolicy(mode="auto")
    if value == "full":
        return SelectiveAcPolicy(mode="full")
    if value in {"none", "off", "0"}:
        return SelectiveAcPolicy(mode="none")
    if value == "mlp_only":
        return SelectiveAcPolicy(mode="mlp_only")
    if value.startswith("last:"):
        raw_k = value.split(":", 1)[1].strip()
        try:
            k = int(raw_k)
        except ValueError as exc:
            raise ValueError(
                f"Invalid {INKLING2_SELECTIVE_AC_ENV} value {value!r}: expected 'last:<K>'."
            ) from exc
        if k < 0:
            raise ValueError(
                f"Invalid {INKLING2_SELECTIVE_AC_ENV} value {value!r}: K must be >= 0."
            )
        return SelectiveAcPolicy(mode="last", keep_last=k)
    raise ValueError(
        f"Unsupported {INKLING2_SELECTIVE_AC_ENV}={value!r}; expected one of "
        "'auto', 'full', 'none', 'last:<K>', 'mlp_only'."
    )


def _available_cuda_hbm(device: torch.device) -> tuple[int, int]:
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    cached_free = max(
        0,
        int(torch.cuda.memory_reserved(device))
        - int(torch.cuda.memory_allocated(device)),
    )
    return int(free_bytes) + cached_free, int(total_bytes)


def _estimate_visit_activation_bytes(
    *,
    local_tokens: int,
    spec: Inkling2TextSpec,
    tp_size: int,
    etp_size: int,
    cp_size: int = 1,
    fused_ops: bool = True,
    mlp_checkpointed: bool = False,
) -> int:
    """Calibrated per-visit uncheckpointed activation footprint in bytes.

    Calibrated against live 4xH200 Inkling-2-Mini (CP=4, EP=4, T=65536) where
    each uncheckpointed visit averages ~6.5 GiB (fused ops) / ~9.2 GiB (eager).
    """
    h = int(spec.hidden_size)
    hq_local = max(1, int(spec.num_attention_heads) // max(1, tp_size))
    hkv_local = max(1, int(spec.num_key_value_heads) // max(1, tp_size))
    d = int(spec.head_dim)
    inter_local = max(1, int(spec.moe_intermediate_size) // max(1, etp_size))
    topk = int(spec.num_experts_per_tok)
    # Attention + norms + AttnRes + sconv + CP KV gather buffers.
    attn_bytes_per_tok = (
        28 * h + 14 * hq_local * d + (8 + 2 * max(1, cp_size)) * hkv_local * d
    ) * 2
    # MoE MLP (HybridEP dispatch/combine, SiTU inputs, grouped LoRA saved tensors).
    moe_bytes_per_tok = 0 if mlp_checkpointed else topk * (4 * h + 4 * inter_local) * 2
    loop_extra_per_tok = (8 * h * 2) if spec.is_looped else 0
    bytes_per_tok = attn_bytes_per_tok + moe_bytes_per_tok + loop_extra_per_tok
    if not fused_ops:
        bytes_per_tok = int(bytes_per_tok * 1.45)
    return int(local_tokens) * bytes_per_tok


def _r3_expects_recompute_reuse() -> bool:
    """Return True when active MoeRoutingReplayController enforces recompute reuse."""
    try:
        from art.megatron.routing_replay import _active_routing_replay_controller
    except Exception:
        return False
    ctrl = _active_routing_replay_controller()
    return ctrl is not None and bool(getattr(ctrl, "_expect_recompute_reuse", False))


def _in_fixed_slope_memory_profiling() -> bool:
    """Return True when TrainerRank is collecting fixed-slope memory profiles."""
    try:
        from art.trainer_rank._memory import _FIXED_SLOPE_PROFILES
    except Exception:
        return False
    return bool(_FIXED_SLOPE_PROFILES.get())


def _collect_mp_groups(decoder: Any) -> tuple[Any, ...]:
    layers = getattr(decoder, "layers", ())
    if not layers:
        return ()
    pg_collection = getattr(layers[0], "pg_collection", None)
    if pg_collection is None:
        return ()
    seen: set[int] = set()
    groups: list[Any] = []
    for attr in ("tp", "cp", "ep", "expt_tp"):
        pg = getattr(pg_collection, attr, None)
        if pg is not None and id(pg) not in seen:
            try:
                if int(pg.size()) > 1:
                    seen.add(id(pg))
                    groups.append(pg)
            except Exception:
                continue
    return tuple(groups)


def _sync_num_ckpt_visits(
    num_ckpt: int,
    *,
    decoder: Any,
    device: torch.device,
) -> int:
    if not torch.distributed.is_initialized():
        return num_ckpt
    groups = _collect_mp_groups(decoder)
    if not groups:
        return num_ckpt
    val = torch.tensor([num_ckpt], dtype=torch.int64, device=device)
    for pg in groups:
        torch.distributed.all_reduce(val, op=torch.distributed.ReduceOp.MAX, group=pg)
    return int(val.item())


def resolve_selective_ac_plan(
    *,
    cfg: Any,
    spec: Inkling2TextSpec,
    decoder: Any,
    hidden_states: Tensor,
    policy: SelectiveAcPolicy | None = None,
) -> tuple[int, bool]:
    """Return ``(num_ckpt_visits, checkpoint_mlp_only)`` for the current forward pass.

    Visits ``0 .. num_ckpt_visits - 1`` are full-visit checkpointed, and visits
    ``num_ckpt_visits .. total_visits - 1`` run uncheckpointed (minimizing peak
    backward recompute HBM because later visits' activations free first).
    """
    total_visits = int(spec.num_layer_visits)
    if (
        getattr(cfg, "recompute_granularity", None) != "full"
        or not torch.is_grad_enabled()
    ):
        return 0, False

    pol = parse_selective_ac_policy() if policy is None else policy
    local_tokens = int(hidden_states.shape[0]) * int(hidden_states.shape[1])
    tp_size = max(1, int(getattr(cfg, "tensor_model_parallel_size", 1) or 1))
    etp_size = max(
        1, int(getattr(cfg, "expert_tensor_parallel_size", None) or tp_size or 1)
    )
    cp_size = max(1, int(getattr(cfg, "context_parallel_size", 1) or 1))
    r3_recompute = _r3_expects_recompute_reuse()

    # Evict persistent BF16 expert cache when HBM is tight under ANY AC policy
    # (including explicit "full") so long-context 262K steps never OOM.
    avail_bytes = 0
    total_bytes = 0
    safety_margin = 0
    output_reserve = 0
    bytes_per_visit = 1
    if hidden_states.is_cuda and torch.cuda.is_available():
        device = hidden_states.device
        bytes_per_visit = _estimate_visit_activation_bytes(
            local_tokens=local_tokens,
            spec=spec,
            tp_size=tp_size,
            etp_size=etp_size,
            cp_size=cp_size,
            fused_ops=inkling2_fused_ops_enabled(),
            mlp_checkpointed=r3_recompute,
        )
        avail_bytes, total_bytes = _available_cuda_hbm(device)
        safety_margin = max(
            _SELECTIVE_AC_MIN_SAFETY_BYTES,
            int(total_bytes * _SELECTIVE_AC_SAFETY_FRAC),
        )
        local_vocab = max(1, int(spec.vocab_size) // tp_size)
        output_reserve = local_tokens * local_vocab * 4
        if avail_bytes < safety_margin + output_reserve + 2 * bytes_per_visit:
            freed = clear_inkling2_bf16_weight_cache(device=device)
            if freed > 0:
                avail_bytes, total_bytes = _available_cuda_hbm(device)

    if pol.mode == "full":
        return total_visits, False
    if pol.mode == "none":
        return 0, r3_recompute
    if pol.mode == "last":
        num_ckpt = max(0, total_visits - pol.keep_last)
        return num_ckpt, (r3_recompute and num_ckpt < total_visits)
    if pol.mode == "mlp_only":
        return 0, True

    # mode == "auto"
    if (
        local_tokens < _SELECTIVE_AC_AUTO_MIN_LOCAL_TOKENS
        or _in_fixed_slope_memory_profiling()
        or not hidden_states.is_cuda
        or not torch.cuda.is_available()
    ):
        return total_visits, False

    # Reserve 1 extra visit for backward recompute scratch when any visit is ckpt'd.
    budget = max(0, avail_bytes - safety_margin - output_reserve - bytes_per_visit)
    keep_uncheckpointed = min(total_visits, int(budget // max(1, bytes_per_visit)))
    num_ckpt = total_visits - keep_uncheckpointed
    synced_ckpt = _sync_num_ckpt_visits(
        num_ckpt, decoder=decoder, device=hidden_states.device
    )
    return synced_ckpt, (r3_recompute and synced_ckpt < total_visits)


# ---------------------------------------------------------------------------
# Fused Triton Softcap + Vocab Masking (Lever 4)
# ---------------------------------------------------------------------------

_SOFTCAP_KERNELS: dict[str, Any] | None = None


def _ensure_softcap_kernels() -> dict[str, Any]:
    global _SOFTCAP_KERNELS
    if _SOFTCAP_KERNELS is not None:
        return _SOFTCAP_KERNELS

    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    @triton.jit
    def _softcap_mask_fwd_kernel(
        in_ptr,
        out_ptr,
        n_rows,
        local_vocab,
        valid_cols,
        softcap,
        inv_softcap,
        mask_value,
        HAS_SOFTCAP: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1).to(tl.int64)
        if row >= n_rows:
            return
        cols = pid_v * BLOCK_V + tl.arange(0, BLOCK_V).to(tl.int64)
        in_bounds = cols < local_vocab
        row_off = row * local_vocab + cols
        x = tl.load(in_ptr + row_off, mask=in_bounds, other=0.0).to(tl.float32)
        if HAS_SOFTCAP:
            y = softcap * libdevice.tanh(tl.div_rn(x, softcap))
        else:
            y = x
        y = tl.where(cols < valid_cols, y, mask_value)
        tl.store(out_ptr + row_off, y, mask=in_bounds)

    @triton.jit
    def _softcap_mask_bwd_kernel(
        in_ptr,
        grad_out_ptr,
        grad_in_ptr,
        n_rows,
        local_vocab,
        valid_cols,
        softcap,
        HAS_SOFTCAP: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1).to(tl.int64)
        if row >= n_rows:
            return
        cols = pid_v * BLOCK_V + tl.arange(0, BLOCK_V).to(tl.int64)
        in_bounds = cols < local_vocab
        row_off = row * local_vocab + cols
        dout = tl.load(grad_out_ptr + row_off, mask=in_bounds, other=0.0).to(tl.float32)
        if HAS_SOFTCAP:
            x = tl.load(in_ptr + row_off, mask=in_bounds, other=0.0).to(tl.float32)
            t = libdevice.tanh(tl.div_rn(x, softcap))
            dx = dout * (1.0 - t * t)
        else:
            dx = dout
        dx = tl.where(cols < valid_cols, dx, 0.0)
        tl.store(
            grad_in_ptr + row_off, dx.to(grad_in_ptr.dtype.element_ty), mask=in_bounds
        )

    _SOFTCAP_KERNELS = {
        "triton": triton,
        "fwd": _softcap_mask_fwd_kernel,
        "bwd": _softcap_mask_bwd_kernel,
    }
    return _SOFTCAP_KERNELS


class _FusedSoftcapAndMaskVocab(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        logits: Tensor,
        softcap: float,
        valid_cols: int,
        mask_value: float,
    ) -> Tensor:
        kernels = _ensure_softcap_kernels()
        triton = kernels["triton"]
        inp = logits.contiguous()
        local_vocab = int(inp.shape[-1])
        n_rows = inp.numel() // local_vocab
        out = torch.empty(inp.shape, dtype=torch.float32, device=inp.device)
        block_v = 1024
        grid = (n_rows, triton.cdiv(local_vocab, block_v))
        has_softcap = softcap > 0.0
        with torch.cuda.device(inp.device):
            kernels["fwd"][grid](
                inp,
                out,
                n_rows,
                local_vocab,
                int(valid_cols),
                float(softcap),
                1.0 / float(softcap) if has_softcap else 0.0,
                float(mask_value),
                HAS_SOFTCAP=has_softcap,
                BLOCK_V=block_v,
                num_warps=4,
            )
        # Save BF16/input-dtype logits (2x smaller than FP32 output & immune to
        # in-place mutation of FP32 logits by VocabParallelCrossEntropy).
        ctx.save_for_backward(inp)
        ctx.softcap = float(softcap)
        ctx.valid_cols = int(valid_cols)
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        (grad_out,) = cast(tuple[Tensor], grad_outputs)
        (inp,) = ctx.saved_tensors
        kernels = _ensure_softcap_kernels()
        triton = kernels["triton"]
        go = grad_out.contiguous()
        local_vocab = int(inp.shape[-1])
        n_rows = inp.numel() // local_vocab
        grad_in = torch.empty_like(inp)
        block_v = 1024
        grid = (n_rows, triton.cdiv(local_vocab, block_v))
        has_softcap = ctx.softcap > 0.0
        with torch.cuda.device(inp.device):
            kernels["bwd"][grid](
                inp,
                go,
                grad_in,
                n_rows,
                local_vocab,
                ctx.valid_cols,
                ctx.softcap,
                HAS_SOFTCAP=has_softcap,
                BLOCK_V=block_v,
                num_warps=4,
            )
        return grad_in, None, None, None


def softcap_and_mask_vocab(
    logits: Tensor,
    *,
    softcap: float,
    valid_cols: int,
    mask_value: float = INKLING2_MASKED_LOGIT,
) -> Tensor:
    """Apply FP32 logit softcap + padded-vocab masking in a single fused pass."""
    local_vocab = int(logits.shape[-1])
    clamped_valid = max(0, min(local_vocab, int(valid_cols)))
    if inkling2_fused_softcap_enabled() and logits.is_cuda and logits.numel() > 0:
        return cast(
            Tensor,
            _FusedSoftcapAndMaskVocab.apply(
                logits, float(softcap), clamped_valid, float(mask_value)
            ),
        )
    out = logits.float()
    if softcap > 0.0:
        out = softcap * torch.tanh(out / softcap)
    if clamped_valid < local_vocab:
        cols = torch.arange(local_vocab, device=out.device)
        out = out.masked_fill(cols >= clamped_valid, mask_value)
    return out


class Inkling2SiTUActivation(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        spec = require_inkling2_spec(config)
        self.gate_softcap = spec.mlp_gate_softcap
        self.up_softcap = spec.mlp_up_softcap

    def forward(self, inputs: Tensor) -> Tensor:
        return situ_and_mul(inputs, self.gate_softcap, self.up_softcap)


class Inkling2MessageGate(nn.Module):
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
        self._fg_weight_fp32_cache: tuple[tuple[int, int, int, int], Tensor] | None = (
            None
        )

    def _get_fg_weight_fp32(self) -> Tensor:
        if self.forget_weight.requires_grad or self.gain_weight.requires_grad:
            return torch.cat((self.forget_weight, self.gain_weight), dim=0).float()
        sig = (
            int(self.forget_weight.data_ptr()),
            int(self.forget_weight._version),
            int(self.gain_weight.data_ptr()),
            int(self.gain_weight._version),
        )
        cached = self._fg_weight_fp32_cache
        if cached is not None and cached[0] == sig:
            return cached[1]
        fg_w = (
            torch.cat((self.forget_weight, self.gain_weight), dim=0)
            .float()
            .contiguous()
        )
        self._fg_weight_fp32_cache = (sig, fg_w)
        return fg_w

    def forward(self, hidden_states: Tensor, message: Tensor) -> Tensor:
        if (
            inkling2_fused_ops_enabled()
            and hidden_states.is_cuda
            and message.is_cuda
            and hidden_states.numel() > 0
        ):
            gate_in = cast(
                Tensor,
                _FusedPairRmsNormCat.apply(
                    hidden_states, message, self.down_weight.dtype, self.eps
                ),
            )
            g_hidden = F.linear(gate_in, self.down_weight).float()
            fg_logits = F.linear(g_hidden, self._get_fg_weight_fp32())
            return cast(
                Tensor,
                _FusedMessageGateBlend.apply(hidden_states, message, fg_logits),
            )
        return message_gate(
            hidden_states,
            message,
            self.down_weight,
            self.forget_weight,
            self.gain_weight,
            eps=self.eps,
        )


class Inkling2FinalNorm(MegatronModule):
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
        use_meta_init = (
            bool(getattr(config, "init_model_with_meta_device", False))
            or torch.get_default_device().type == "meta"
        )
        use_cpu_init = bool(getattr(config, "use_cpu_initialization", False))
        if use_meta_init:
            device: torch.device | None = torch.device("meta")
        elif not use_cpu_init and torch.cuda.is_available():
            device = torch.device("cuda", torch.cuda.current_device())
        else:
            device = None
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

        self.mlp_sconv_weight = nn.Parameter(
            torch.zeros((hidden, 1, self.conv_width), dtype=dtype, device=device)
        )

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
        self._qkv_ctrl_cache: tuple[tuple[int, ...], Tensor, Tensor] | None = None

    def _get_batched_qkv_controller_weights(self) -> tuple[Tensor, Tensor]:
        ctrls = (self.controller_attn, self.controller_k, self.controller_v)
        assert ctrls[0] is not None and ctrls[1] is not None and ctrls[2] is not None
        params = tuple(
            p for c in ctrls for p in (c.down_weight, c.forget_weight, c.gain_weight)
        )
        any_grad = any(p.requires_grad for p in params)
        if not any_grad:
            sig = tuple(v for p in params for v in (int(p.data_ptr()), int(p._version)))
            cached = self._qkv_ctrl_cache
            if cached is not None and cached[0] == sig:
                return cached[1], cached[2]
            down_t = torch.stack(
                [c.down_weight.transpose(0, 1) for c in ctrls], dim=0
            ).contiguous()
            fg_t = torch.stack(
                [
                    torch.cat((c.forget_weight, c.gain_weight), dim=0)
                    .float()
                    .transpose(0, 1)
                    for c in ctrls
                ],
                dim=0,
            ).contiguous()
            self._qkv_ctrl_cache = (sig, down_t, fg_t)
            return down_t, fg_t
        down_t = torch.stack(
            [c.down_weight.transpose(0, 1) for c in ctrls], dim=0
        ).contiguous()
        fg_t = torch.stack(
            [
                torch.cat((c.forget_weight, c.gain_weight), dim=0)
                .float()
                .transpose(0, 1)
                for c in ctrls
            ],
            dim=0,
        ).contiguous()
        return down_t, fg_t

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

    def _run_mlp_block(
        self,
        mlp_h: Tensor,
        *,
        dtype: torch.dtype,
        attention_bias: Any,
        packed_seq_params: Any,
    ) -> Tensor:
        mlp_in = self.pre_mlp_layernorm(mlp_h.to(dtype))
        mlp_out, mlp_bias = self.mlp(mlp_in)
        if mlp_bias is not None:
            mlp_out = mlp_out + mlp_bias
        release_transient_moe_dispatcher_state(self.mlp)
        return self._mlp_sconv(
            mlp_out,
            attention_bias=attention_bias,
            packed_seq_params=packed_seq_params,
        )

    def forward_with_bank(
        self,
        hidden_states: Tensor,
        bank: Sequence[Tensor],
        *,
        messages: Tensor | None = None,
        attention_bias: Any = None,
        packed_seq_params: Any = None,
        position_ids: Tensor | None = None,
        checkpoint_mlp_only: bool = False,
    ) -> Tensor:
        dtype = hidden_states.dtype
        block_residual = hidden_states

        qkv_mix: Tensor | None = None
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
                qkv_mix = mix.expand(3, *mix.shape[1:])
            else:
                q_h, k_h, v_h = mix[0], mix[1], mix[2]
                qkv_mix = mix

        mlp_msg: Tensor | None = None
        if messages is not None:
            assert (
                self.controller_attn is not None
                and self.controller_k is not None
                and self.controller_v is not None
                and self.controller_mlp is not None
            )
            if inkling2_fused_ops_enabled() and hidden_states.is_cuda:
                mlp_msg = messages[3]
                h_streams = (
                    qkv_mix
                    if qkv_mix is not None
                    else hidden_states.unsqueeze(0).expand(3, *hidden_states.shape)
                )
                down_t, fg_t = self._get_batched_qkv_controller_weights()
                qkv_out = batched_message_gate(
                    h_streams,
                    messages[:3],
                    down_t,
                    fg_t,
                    eps=self.attn_res_eps,
                )
                q_h, k_h, v_h = qkv_out.unbind(0)
            else:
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

        if checkpoint_mlp_only:
            from art.megatron.routed_experts import capture_routes

            mlp_fn = partial(
                self._run_mlp_block,
                dtype=dtype,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,
            )
            mlp_out = cast(
                Tensor,
                tensor_parallel.checkpoint(
                    capture_routes(mlp_fn),
                    False,
                    mlp_h,
                ),
            )
        else:
            mlp_out = self._run_mlp_block(
                mlp_h,
                dtype=dtype,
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


@dataclass(frozen=True)
class _DecoderRunConfig:
    num_ckpt_visits: int
    checkpoint_mlp_only: bool
    normalize_values: bool
    attn_res_eps: float
    msg_queries: Tensor | None
    attention_bias: Any
    packed_seq_params: Any


def _execute_layer_visit(
    curr_h: Tensor,
    *extra: Tensor,
    layer: Inkling2TransformerLayer,
    n_bank: int,
    has_prev: bool,
    loop_layer_idx: int | None,
    run_cfg: _DecoderRunConfig,
    checkpoint_mlp_only: bool = False,
) -> Tensor:
    b_in = extra[:n_bank]
    msgs: Tensor | None = None
    if has_prev:
        assert run_cfg.msg_queries is not None and loop_layer_idx is not None
        msgs = attn_res_mix(
            extra[n_bank:],
            run_cfg.msg_queries[loop_layer_idx],
            normalize_values=run_cfg.normalize_values,
            eps=run_cfg.attn_res_eps,
        )
    if checkpoint_mlp_only:
        return layer.forward_with_bank(
            curr_h,
            b_in,
            messages=msgs,
            attention_bias=run_cfg.attention_bias,
            packed_seq_params=run_cfg.packed_seq_params,
            checkpoint_mlp_only=True,
        )
    return layer.forward_with_bank(
        curr_h,
        b_in,
        messages=msgs,
        attention_bias=run_cfg.attention_bias,
        packed_seq_params=run_cfg.packed_seq_params,
    )


def _run_layer_range(
    layers: Sequence[Inkling2TransformerLayer],
    layer_indices: Sequence[int],
    h: Tensor,
    bank: list[Tensor],
    *,
    run_cfg: _DecoderRunConfig,
    visit_offset: int = 0,
    prev_sources: tuple[Tensor, ...] = (),
) -> Tensor:
    from art.megatron.routed_experts import capture_routes, use_route_visit

    has_prev = len(prev_sources) > 0
    for offset, idx in enumerate(layer_indices):
        layer = layers[idx]
        prev_h = h
        bank_snapshot = tuple(bank)
        visit_idx = idx + visit_offset
        should_ckpt_visit = visit_idx < run_cfg.num_ckpt_visits
        visit_fn = partial(
            _execute_layer_visit,
            layer=layer,
            n_bank=len(bank_snapshot),
            has_prev=has_prev,
            loop_layer_idx=offset if has_prev else None,
            run_cfg=run_cfg,
            checkpoint_mlp_only=(run_cfg.checkpoint_mlp_only and not should_ckpt_visit),
        )
        with use_route_visit(visit_idx):
            if should_ckpt_visit:
                h = cast(
                    Tensor,
                    tensor_parallel.checkpoint(
                        capture_routes(visit_fn),
                        # `h` stays live in the AttnRes `bank` / `pre_loop_hidden`
                        # across layers, so CheckpointFunction must not flatten/shard
                        # `args[0].data` in place.
                        False,
                        h,
                        *bank_snapshot,
                        *prev_sources,
                    ),
                )
            else:
                h = visit_fn(h, *bank_snapshot, *prev_sources)
        if layer.is_block_boundary:
            bank.append(prev_h)
    return h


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
    del attention_mask, context, context_mask, rotary_pos_emb, rotary_pos_cos
    del rotary_pos_sin, rotary_pos_cos_sin, inference_context, sequence_len_offset
    del padding_mask, kwargs

    cfg = decoder.config
    validate_inkling2_pipeline_parallel(cfg)
    spec = require_inkling2_spec(cfg)
    layers: Sequence[Inkling2TransformerLayer] = decoder.layers
    num_ckpt_visits, checkpoint_mlp_only = resolve_selective_ac_plan(
        cfg=cfg,
        spec=spec,
        decoder=decoder,
        hidden_states=hidden_states,
    )
    run_cfg = _DecoderRunConfig(
        num_ckpt_visits=num_ckpt_visits,
        checkpoint_mlp_only=checkpoint_mlp_only,
        normalize_values=spec.attn_res_normalize_values,
        attn_res_eps=spec.rms_norm_eps,
        msg_queries=getattr(decoder, "message_input_query", None),
        attention_bias=attention_bias,
        packed_seq_params=packed_seq_params,
    )

    bank: list[Tensor] = []
    if spec.loop is None:
        hidden_states = _run_layer_range(
            layers, range(len(layers)), hidden_states, bank, run_cfg=run_cfg
        )
    else:
        ls, le = spec.loop.core_start, spec.loop.core_end
        core_len = spec.loop.core_length

        hidden_states = _run_layer_range(
            layers, range(ls), hidden_states, bank, run_cfg=run_cfg
        )
        pre_loop_hidden = hidden_states
        pre_loop_bank = list(bank)
        num_pre_loop_blocks = len(pre_loop_bank)

        hidden_states = _run_layer_range(
            layers, range(ls, le), hidden_states, bank, run_cfg=run_cfg
        )
        for pass_idx in range(1, spec.loop.num_passes):
            prev_sources = (*bank[num_pre_loop_blocks + 1 :], hidden_states)
            hidden_states = pre_loop_hidden
            bank = list(pre_loop_bank)
            hidden_states = _run_layer_range(
                layers,
                range(ls, le),
                hidden_states,
                bank,
                run_cfg=run_cfg,
                visit_offset=pass_idx * core_len,
                prev_sources=prev_sources,
            )
        hidden_states = _run_layer_range(
            layers,
            range(le, len(layers)),
            hidden_states,
            bank,
            run_cfg=run_cfg,
            visit_offset=(spec.loop.num_passes - 1) * core_len,
        )

    final_norm = getattr(decoder, "final_layernorm", None) or getattr(
        decoder, "final_norm", None
    )
    if final_norm is None:
        return hidden_states
    if isinstance(final_norm, Inkling2FinalNorm):
        return final_norm(hidden_states, bank=bank)
    return final_norm(hidden_states)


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

    tp_group = getattr(output_layer, "tp_group", None)
    tp_size = int(tp_group.size()) if tp_group is not None else 1
    should_gather = (
        runtime_gather_output
        if runtime_gather_output is not None
        else bool(getattr(output_layer, "gather_output", False))
    )

    lm_head_lora = getattr(output_layer, "lm_head_lora", None)
    if lm_head_lora is not None:
        lora_input = input_
        if tp_size > 1:
            if bool(getattr(output_layer, "sequence_parallel", False)):
                lora_input = cast(
                    Tensor,
                    gather_from_sequence_parallel_region(
                        lora_input,
                        group=tp_group,
                    ),
                )
            elif not bool(getattr(output_layer, "disable_grad_reduce", False)):
                lora_input = cast(
                    Tensor,
                    copy_to_tensor_model_parallel_region(
                        lora_input,
                        group=tp_group,
                    ),
                )
        lora_out = lm_head_lora(lora_input)
        if should_gather and tp_size > 1:
            lora_out = cast(
                Tensor,
                gather_from_tensor_model_parallel_region(
                    lora_out,
                    group=tp_group,
                ),
            )
        logits = logits + lora_out.to(dtype=logits.dtype)

    spec = require_inkling2_spec(output_layer.config)
    unpadded_int = spec.unpadded_vocab_size
    local_vocab = int(logits.shape[-1])
    total_vocab = int(getattr(output_layer, "output_size", local_vocab))
    start = 0
    if not should_gather and local_vocab != total_vocab:
        if tp_group is not None and torch.distributed.is_initialized():
            start = int(torch.distributed.get_rank(tp_group)) * local_vocab
    valid_local_cols = max(0, min(local_vocab, unpadded_int - start))
    logits = softcap_and_mask_vocab(
        logits,
        softcap=spec.final_logit_softcapping,
        valid_cols=valid_local_cols,
        mask_value=INKLING2_MASKED_LOGIT,
    )
    return logits, bias


def _install_embed_norm(embedding: Any, cfg: Any) -> None:
    if embedding is None or hasattr(embedding, "embed_norm"):
        return
    norm_cfg = copy.copy(cfg)
    emb_weight = getattr(getattr(embedding, "word_embeddings", None), "weight", None)
    if isinstance(emb_weight, Tensor):
        norm_cfg.params_dtype = emb_weight.dtype
    embed_norm = TENorm(norm_cfg, int(cfg.hidden_size), float(cfg.layernorm_epsilon))
    if isinstance(emb_weight, Tensor):
        if embed_norm.weight.device.type != "meta":
            embed_norm = embed_norm.to(device=emb_weight.device, dtype=emb_weight.dtype)
        elif embed_norm.weight.device != emb_weight.device:
            embed_norm = embed_norm.to_empty(device=emb_weight.device)
            if emb_weight.device.type != "meta" and hasattr(
                embed_norm, "reset_parameters"
            ):
                embed_norm.reset_parameters()
    embedding.embed_norm = embed_norm
    embedding._inkling2_original_forward = embedding.forward
    embedding.forward = MethodType(_inkling2_embedding_forward, embedding)


def _install_decoder_patches(decoder: Any, cfg: Any, spec: Inkling2TextSpec) -> None:
    if decoder is None:
        return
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

    if not spec.is_looped:
        return
    for layer in decoder.layers:
        if not isinstance(layer, Inkling2TransformerLayer):
            continue
        router = getattr(getattr(layer, "mlp", None), "router", None)
        if router is not None and 0 <= layer.layer_idx < spec.num_hidden_layers:
            router._art_route_visit_indices = spec.layer_visit_indices(layer.layer_idx)


def _install_output_patch(output_layer: Any) -> None:
    if output_layer is None or getattr(output_layer, "_inkling2_output_patched", False):
        return
    output_layer._inkling2_original_forward = output_layer.forward
    output_layer.forward = MethodType(_inkling2_output_layer_forward, output_layer)
    output_layer._inkling2_output_patched = True


def install_inkling2_model_patches(model_chunks: Sequence[Any]) -> None:
    for chunk in model_chunks:
        lang_model = unwrap_language_model(chunk)
        cfg = getattr(lang_model, "config", None)
        if cfg is None:
            continue
        spec = require_inkling2_spec(cfg)
        _install_embed_norm(getattr(lang_model, "embedding", None), cfg)
        _install_decoder_patches(getattr(lang_model, "decoder", None), cfg, spec)
        _install_output_patch(getattr(lang_model, "output_layer", None))


__all__ = [
    "INKLING2_FUSED_SOFTCAP_ENV",
    "INKLING2_MASKED_LOGIT",
    "INKLING2_SELECTIVE_AC_ENV",
    "Inkling2FinalNorm",
    "Inkling2MessageGate",
    "Inkling2SiTUActivation",
    "Inkling2TransformerLayer",
    "SelectiveAcPolicy",
    "inkling2_fused_softcap_enabled",
    "install_inkling2_model_patches",
    "parse_selective_ac_policy",
    "resolve_selective_ac_plan",
    "softcap_and_mask_vocab",
]
