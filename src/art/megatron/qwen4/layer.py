"""Qwen4-35B-A3B TransformerLayer (HC-4 + optional Layer-1 PLE + hybrid GDN/QSA + MoE)
and dynamic selective activation checkpointing controller."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Any, Literal, Sequence, cast

from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.core.utils import make_viewless_tensor
import torch
from torch import Tensor

from art.megatron.qwen4.hc import (
    Qwen4GatedResidual,
    apply_hc_inject,
    expand_hc_streams,
    qwen4_fused_hc_enabled,
)
from art.megatron.qwen4.ple import Qwen4PLELayer
from art.megatron.qwen4.qsa_indexer import Qwen4PrefixTreeState

QWEN4_SELECTIVE_AC_ENV = "ART_QWEN4_SELECTIVE_AC"
# Minimum CP-local tokens before "auto" selective AC skips recompute (guards
# tiny shapes against slope distortion while still joining MP MAX reduction).
_QWEN4_SELECTIVE_AC_AUTO_MIN_CP_TOKENS = 512
# Target global packed context horizon divided by cp_size (131K @ CP<=4,
# 262K @ CP>=8 -> 32,768 tok/GPU on 4x/8xH200) to cap per-token activation
# slope so TrainerRank's linear memory planner (fit_points/predict) never
# over-predicts OOM at 65K/131K/262K or sees a non-monotone peak at 35K.
_QWEN4_SELECTIVE_AC_SLOPE_HORIZON_131K = 131072
_QWEN4_SELECTIVE_AC_SLOPE_HORIZON_262K = 262144
# Guarantee >= 18 GiB free NVML HBM headroom at every length up to 131K/4xH200
# and 262K/8xH200 (22 GiB min floor + 16% GPU fraction covers allocator reserve).
_QWEN4_SELECTIVE_AC_MIN_SAFETY_BYTES = 22 * (1024**3)
_QWEN4_SELECTIVE_AC_SAFETY_FRAC = 0.16

Qwen4AcMode = Literal["auto", "full", "none", "last", "qsa", "mlp_only"]
Qwen4LayerExecMode = Literal["full", "none", "qwen4_mlp_only"]


@dataclass(frozen=True)
class Qwen4SelectiveAcPolicy:
    mode: Qwen4AcMode = "auto"
    keep_last: int = 0


def parse_qwen4_selective_ac_policy(raw: str | None = None) -> Qwen4SelectiveAcPolicy:
    """Parse `ART_QWEN4_SELECTIVE_AC` (default `'1'` / `'auto'`).

    Supported values:
      - `'1'`, `''`, `'auto'`, `'true'`, `'yes'`, `'on'`: HBM-aware dynamic selective AC
      - `'0'`, `'false'`, `'no'`, `'off'`, `'full'`, `'disabled'`: escape hatch (full 40-layer AC)
      - `'none'`: skip full-layer AC on all layers (or `mlp_only` under R3 replay)
      - `'qsa'`: skip full-layer AC on QSA full-attention layers only
      - `'mlp_only'`: keep attention/HC-4/PLE live, checkpoint only `self.mlp`
      - `'last:<K>'`: skip full-layer AC on the last `K` layers
    """
    value = (
        (os.environ.get(QWEN4_SELECTIVE_AC_ENV, "1") if raw is None else raw)
        .strip()
        .lower()
    )
    if value in {"", "1", "auto", "true", "yes", "on"}:
        return Qwen4SelectiveAcPolicy(mode="auto")
    if value in {"0", "false", "no", "off", "full", "disabled"}:
        return Qwen4SelectiveAcPolicy(mode="full")
    if value == "none":
        return Qwen4SelectiveAcPolicy(mode="none")
    if value == "qsa":
        return Qwen4SelectiveAcPolicy(mode="qsa")
    if value == "mlp_only":
        return Qwen4SelectiveAcPolicy(mode="mlp_only")
    if value.startswith("last:"):
        raw_k = value.split(":", 1)[1].strip()
        try:
            keep_last = int(raw_k)
        except ValueError as exc:
            raise ValueError(
                f"Invalid {QWEN4_SELECTIVE_AC_ENV} value {value!r}: expected 'last:<K>'."
            ) from exc
        if keep_last < 0:
            raise ValueError(
                f"Invalid {QWEN4_SELECTIVE_AC_ENV} value {value!r}: K must be >= 0."
            )
        return Qwen4SelectiveAcPolicy(mode="last", keep_last=keep_last)
    raise ValueError(
        f"Unsupported {QWEN4_SELECTIVE_AC_ENV}={value!r}; expected one of "
        "'1'/'auto', '0'/'full', 'none', 'qsa', 'mlp_only', 'last:<K>'."
    )


def _available_cuda_hbm(device: torch.device) -> tuple[int, int]:
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    cached_free = max(
        0,
        int(torch.cuda.memory_reserved(device))
        - int(torch.cuda.memory_allocated(device)),
    )
    return int(free_bytes) + cached_free, int(total_bytes)


def _r3_expects_recompute_reuse() -> bool:
    """Return True when an active MoeRoutingReplayController expects 2 router calls/layer."""
    from art.megatron.routing_replay import _active_routing_replay_controller

    ctrl = _active_routing_replay_controller()
    return ctrl is not None and bool(ctrl._expect_recompute_reuse)


def _collect_qwen4_mp_sync_groups(decoder: Any) -> tuple[Any, ...]:
    """Return alternating MP/EP/CP groups covering the connected model-parallel mesh.

    Never touches unrelated DP replicas when `ep == 1` and `expt_tp == 1`
    (preventing hangs on uneven TrainerRank DP waves), while running
    `min(P, E) // gcd(P, E)` alternating `(primary, expert)` passes when
    attention and expert meshes overlap, and collapsing identical rank sets
    (such as `CP=EP=4`) to a single collective pass.
    """
    layers = getattr(decoder, "layers", ())
    if not layers:
        return ()
    pg_collection = getattr(layers[0], "pg_collection", None)
    if pg_collection is None:
        pg_collection = getattr(decoder, "pg_collection", None)
    if pg_collection is None:
        return ()

    def _active(attr: str) -> Any | None:
        pg = getattr(pg_collection, attr, None)
        if pg is not None and hasattr(pg, "size") and int(pg.size()) > 1:
            return pg
        return None

    tp_cp_pg = _active("tp_cp")
    primary: list[Any] = []
    if tp_cp_pg is not None:
        primary.append(tp_cp_pg)
    else:
        for attr in ("tp", "cp"):
            pg = _active(attr)
            if pg is not None and all(id(pg) != id(g) for g in primary):
                primary.append(pg)

    expert: list[Any] = []
    for attr in ("ep", "expt_tp"):
        pg = _active(attr)
        if pg is not None and all(id(pg) != id(g) for g in expert):
            expert.append(pg)

    def _group_ranks(pg: Any) -> tuple[int, ...] | None:
        if hasattr(pg, "ranks"):
            return tuple(int(r) for r in pg.ranks)
        if hasattr(torch.distributed, "get_process_group_ranks"):
            try:
                return tuple(
                    int(r) for r in torch.distributed.get_process_group_ranks(pg)
                )
            except Exception:
                return None
        return None

    if not primary:
        return tuple(expert)
    if not expert:
        return tuple(primary)

    primary_ids = {id(g) for g in primary}
    primary_rank_sets = {r for g in primary if (r := _group_ranks(g)) is not None}
    if all(
        id(g) in primary_ids
        or ((gr := _group_ranks(g)) is not None and gr in primary_rank_sets)
        for g in expert
    ):
        return tuple(primary)

    p_size = 1
    for g in primary:
        p_size *= int(g.size())
    e_size = 1
    for g in expert:
        e_size *= int(g.size())
    rounds = max(1, min(p_size, e_size) // math.gcd(p_size, e_size))
    return (*primary, *expert) * rounds


def _sync_qwen4_upgrade_level(
    level: int,
    *,
    decoder: Any,
    device: torch.device,
) -> int:
    if not torch.distributed.is_initialized():
        return level
    groups = _collect_qwen4_mp_sync_groups(decoder)
    if not groups:
        return level
    val = torch.tensor([level], dtype=torch.int64, device=device)
    for pg in groups:
        torch.distributed.all_reduce(val, op=torch.distributed.ReduceOp.MIN, group=pg)
    return int(val.item())


def _qwen4_upgrade_priority_order(
    layer_is_qsa: Sequence[bool],
    layer_has_ple: Sequence[bool],
) -> tuple[int, ...]:
    """Deterministic layer upgrade order maximizing compute saved per byte of HBM.

    1. QSA full-attention layers (highest compute/byte ROI, deepest first).
    2. Layer-1 PLE layer (avoids PLE recompute).
    3. Remaining GDN layers (deepest first).
    """
    num_layers = len(layer_is_qsa)
    qsa = [i for i in range(num_layers - 1, -1, -1) if layer_is_qsa[i]]
    ple = [
        i
        for i in range(num_layers - 1, -1, -1)
        if layer_has_ple[i] and not layer_is_qsa[i]
    ]
    gdn = [
        i
        for i in range(num_layers - 1, -1, -1)
        if not layer_is_qsa[i] and not layer_has_ple[i]
    ]
    return tuple(qsa + ple + gdn)


def _estimate_qwen4_layer_activation_bytes_per_cp_tok(
    *,
    cfg: Any,
    is_qsa: bool,
    has_ple: bool,
    tp_size: int,
    etp_size: int,
    sequence_parallel: bool,
    fused_hc: bool,
    mlp_checkpointed: bool,
) -> int:
    """Calibrated per-layer activation footprint per CP-local token (live 4xH200 fit).

    Empirically verified on Qwen4-35B-A3B (`CP=4, EP=4, TP=1`) across 8K–131K:
    - `qwen4_mlp_only` (Attn + HC-4 + PLE live, MLP checkpointed): ~203 KB/layer/tok
    - incremental MoE MLP (`none` minus `qwen4_mlp_only`): ~87 KB/layer/tok
    - full uncheckpointed layer (`none`): ~242 KB (QSA) / ~306 KB (GDN) / ~285 KB avg
    Applies an ~8% safety margin over measured allocation.
    """
    h = int(getattr(cfg, "hidden_size", 2048))
    hc = int(getattr(cfg, "qwen4_hc_count", 4))
    tp = max(1, tp_size)
    etp = max(1, etp_size)
    sp_div = tp if sequence_parallel else 1

    # 2x HC-4 gated residual + 2x HC inject streams (~64 KB fused, ~93 KB eager)
    hc_bytes = (4 * hc * h * 2) // sp_div
    if not fused_hc:
        hc_bytes = int(hc_bytes * 1.45)

    # Attention saved activations (~94 KB QSA, ~152 KB GDN)
    if is_qsa:
        q_heads = max(1, int(getattr(cfg, "num_attention_heads", 16)) // tp)
        kv_heads = max(1, int(getattr(cfg, "num_query_groups", 2)) // tp)
        d = int(getattr(cfg, "kv_channels", 256))
        topk = int(getattr(cfg, "qwen4_indexer_budget", 2048))
        idx_heads = int(getattr(cfg, "qwen4_indexer_n_heads", 4))
        idx_dim = int(getattr(cfg, "qwen4_indexer_head_dim", 128))
        attn_bytes = (
            5 * q_heads * d + 4 * kv_heads * d + 4 * idx_heads * idx_dim + 8 * h
        ) * 2 + topk * 4
    else:
        k_dim = max(
            1,
            (
                int(getattr(cfg, "linear_num_key_heads", 16))
                * int(getattr(cfg, "linear_key_head_dim", 128))
            )
            // tp,
        )
        v_dim = max(
            1,
            (
                int(getattr(cfg, "linear_num_value_heads", 32))
                * int(getattr(cfg, "linear_value_head_dim", 128))
            )
            // tp,
        )
        attn_bytes = (8 * k_dim + 12 * v_dim + 6 * h) * 2

    ple_bytes = ((4 * hc * h + 4 * h) * 2) if has_ple else 0

    if mlp_checkpointed:
        moe_bytes = 0
    else:
        topk_exp = int(getattr(cfg, "moe_router_topk", 8) or 8)
        moe_inter = max(1, int(getattr(cfg, "moe_ffn_hidden_size", 512) or 512) // etp)
        shared_inter = max(
            1,
            int(getattr(cfg, "moe_shared_expert_intermediate_size", 512) or 512) // tp,
        )
        moe_per_row = topk_exp * (2 * h + 2 * moe_inter) * 2
        moe_bytes = (moe_per_row * etp) // sp_div + (2 * h + 2 * shared_inter) * 2

    return int((hc_bytes + attn_bytes + ple_bytes + moe_bytes) * 1.08)


def resolve_qwen4_selective_ac_plan(
    *,
    cfg: Any,
    decoder: Any,
    hidden_states: Tensor,
    layer_is_qsa: Sequence[bool],
    layer_has_ple: Sequence[bool],
    policy: Qwen4SelectiveAcPolicy | None = None,
) -> tuple[tuple[Qwen4LayerExecMode, ...], bool]:
    """Return `(per_layer_modes, any_mlp_only)` for one Qwen4 decoder forward."""
    num_layers = len(layer_is_qsa)
    if num_layers == 0:
        return (), False
    if (
        getattr(cfg, "recompute_granularity", None) != "full"
        or not torch.is_grad_enabled()
    ):
        return ("none",) * num_layers, False

    pol = parse_qwen4_selective_ac_policy() if policy is None else policy
    r3_recompute = _r3_expects_recompute_reuse()
    unckpt_mode: Qwen4LayerExecMode = "qwen4_mlp_only" if r3_recompute else "none"

    if pol.mode == "full":
        return ("full",) * num_layers, False
    if pol.mode == "none":
        return (unckpt_mode,) * num_layers, r3_recompute
    if pol.mode == "mlp_only":
        return ("qwen4_mlp_only",) * num_layers, True
    if pol.mode == "qsa":
        modes = tuple(unckpt_mode if is_qsa else "full" for is_qsa in layer_is_qsa)
        any_unckpt = any(m != "full" for m in modes)
        return modes, (r3_recompute and any_unckpt)
    if pol.mode == "last":
        num_ckpt = max(0, num_layers - pol.keep_last)
        modes = tuple(
            "full" if i < num_ckpt else unckpt_mode for i in range(num_layers)
        )
        return modes, (r3_recompute and num_ckpt < num_layers)

    # mode == "auto": two-tier HBM-aware planner
    #   Tier 1 (levels 1..N): upgrade `full` -> `qwen4_mlp_only` (11.7 ms/GiB ROI)
    #   Tier 2 (levels N+1..2N, when R3 inactive): upgrade `qwen4_mlp_only` -> `none`
    if not hidden_states.is_cuda or not torch.cuda.is_available():
        return ("full",) * num_layers, False

    device = hidden_states.device
    tp_size = max(1, int(getattr(cfg, "tensor_model_parallel_size", 1) or 1))
    sp = bool(getattr(cfg, "sequence_parallel", False))
    local_tokens = int(hidden_states.shape[0]) * int(hidden_states.shape[1])
    cp_tokens = local_tokens * tp_size if sp else local_tokens
    priority_order = _qwen4_upgrade_priority_order(layer_is_qsa, layer_has_ple)

    if cp_tokens < _QWEN4_SELECTIVE_AC_AUTO_MIN_CP_TOKENS:
        local_level = 0
    else:
        cp_size = max(1, int(getattr(cfg, "context_parallel_size", 1) or 1))
        etp_size = max(
            1, int(getattr(cfg, "expert_tensor_parallel_size", None) or tp_size or 1)
        )
        fused_hc = qwen4_fused_hc_enabled()
        mlp_only_per_tok = [
            _estimate_qwen4_layer_activation_bytes_per_cp_tok(
                cfg=cfg,
                is_qsa=layer_is_qsa[i],
                has_ple=layer_has_ple[i],
                tp_size=tp_size,
                etp_size=etp_size,
                sequence_parallel=sp,
                fused_hc=fused_hc,
                mlp_checkpointed=True,
            )
            for i in range(num_layers)
        ]
        full_layer_per_tok = [
            max(
                mlp_only_per_tok[i],
                _estimate_qwen4_layer_activation_bytes_per_cp_tok(
                    cfg=cfg,
                    is_qsa=layer_is_qsa[i],
                    has_ple=layer_has_ple[i],
                    tp_size=tp_size,
                    etp_size=etp_size,
                    sequence_parallel=sp,
                    fused_hc=fused_hc,
                    mlp_checkpointed=False,
                ),
            )
            for i in range(num_layers)
        ]

        avail_bytes, total_bytes = _available_cuda_hbm(device)
        safety_margin = max(
            _QWEN4_SELECTIVE_AC_MIN_SAFETY_BYTES,
            int(total_bytes * _QWEN4_SELECTIVE_AC_SAFETY_FRAC),
        )
        local_vocab = max(
            1, int(getattr(cfg, "qwen4_vocab_size", 248320) or 248320) // tp_size
        )

        def _plan_upgrade_level(plan_tokens: int) -> int:
            mlp_only_bytes = [
                max(1, plan_tokens * per_tok) for per_tok in mlp_only_per_tok
            ]
            full_layer_bytes = [
                max(mlp_only_bytes[i], plan_tokens * full_layer_per_tok[i])
                for i in range(num_layers)
            ]
            mlp_extra_bytes = [
                max(0, full_layer_bytes[i] - mlp_only_bytes[i])
                for i in range(num_layers)
            ]
            # Transient baseline peak above static pre-forward HBM:
            # chunked fp32 logits + loss scratch + HybridEP/active-layer workspace + reserve.
            transient_reserve = (
                min(plan_tokens, 8192) * local_vocab * 4
                + plan_tokens * local_vocab
                + plan_tokens * 1_050_000
                + 2 * (1024**3)
            )
            base_budget = max(0, avail_bytes - safety_margin - transient_reserve)
            if not r3_recompute and sum(full_layer_bytes) <= base_budget:
                return 2 * num_layers
            # Reserve 1 active layer's recompute scratch when any checkpoint remains.
            scratch = max(mlp_only_bytes)
            budget = max(0, base_budget - scratch)
            used = 0
            level = 0
            # Tier 1: `full` -> `qwen4_mlp_only` (keeps QSA/GDN/HC/PLE live)
            for idx in priority_order:
                cost = mlp_only_bytes[idx]
                if used + cost <= budget:
                    used += cost
                    level += 1
                else:
                    break
            # Tier 2: if all layers fit in `qwen4_mlp_only` and R3 is inactive,
            # upgrade `qwen4_mlp_only` -> `none` (also keeps MoE MLP live).
            if level == num_layers and not r3_recompute:
                for idx in priority_order:
                    extra = mlp_extra_bytes[idx]
                    if used + extra <= budget:
                        used += extra
                        level += 1
                    else:
                        break
            return level

        horizon_global = (
            _QWEN4_SELECTIVE_AC_SLOPE_HORIZON_262K
            if cp_size >= 8
            else _QWEN4_SELECTIVE_AC_SLOPE_HORIZON_131K
        )
        horizon_cp_tokens = max(1, horizon_global // cp_size)
        level_by_hbm = _plan_upgrade_level(cp_tokens)
        level_by_slope = _plan_upgrade_level(horizon_cp_tokens)
        local_level = min(level_by_hbm, level_by_slope)

    synced_level = _sync_qwen4_upgrade_level(
        local_level, decoder=decoder, device=device
    )
    modes_list: list[Qwen4LayerExecMode] = ["full"] * num_layers
    for step in range(min(synced_level, num_layers)):
        modes_list[priority_order[step]] = "qwen4_mlp_only"
    if not r3_recompute and synced_level > num_layers:
        for step in range(min(synced_level - num_layers, num_layers)):
            modes_list[priority_order[step]] = "none"
    modes = tuple(modes_list)
    return modes, any(m == "qwen4_mlp_only" for m in modes)


@dataclass
class Qwen4DynamicAcStats:
    calls: int = 0
    last_num_ckpt: int = 0
    last_num_mlp_only: int = 0
    last_num_unckpt: int = 0
    last_mlp_only: bool = False
    last_cp_tokens: int = 0


class Qwen4DynamicAcController:
    """Dynamic per-forward-pass selective AC planner attached to a Qwen4 decoder."""

    def __init__(
        self,
        *,
        layer_is_qsa: Sequence[bool],
        layer_has_ple: Sequence[bool],
        policy: Qwen4SelectiveAcPolicy | None = None,
    ) -> None:
        self.layer_is_qsa = tuple(bool(v) for v in layer_is_qsa)
        self.layer_has_ple = tuple(bool(v) for v in layer_has_ple)
        self._explicit_policy = policy
        self.stats = Qwen4DynamicAcStats()

    def resolve_modes(
        self,
        decoder: Any,
        hidden_states: Tensor,
    ) -> tuple[tuple[Qwen4LayerExecMode, ...], bool]:
        modes, mlp_only = resolve_qwen4_selective_ac_plan(
            cfg=decoder.config,
            decoder=decoder,
            hidden_states=hidden_states,
            layer_is_qsa=self.layer_is_qsa,
            layer_has_ple=self.layer_has_ple,
            policy=self._explicit_policy,
        )
        num_ckpt = sum(1 for m in modes if m == "full")
        num_mlp_only = sum(1 for m in modes if m == "qwen4_mlp_only")
        num_none = sum(1 for m in modes if m == "none")
        tp_size = max(
            1, int(getattr(decoder.config, "tensor_model_parallel_size", 1) or 1)
        )
        sp = bool(getattr(decoder.config, "sequence_parallel", False))
        local_tokens = int(hidden_states.shape[0]) * int(hidden_states.shape[1])
        self.stats.calls += 1
        self.stats.last_num_ckpt = num_ckpt
        self.stats.last_num_mlp_only = num_mlp_only
        self.stats.last_num_unckpt = num_none + num_mlp_only
        self.stats.last_mlp_only = mlp_only
        self.stats.last_cp_tokens = local_tokens * tp_size if sp else local_tokens
        return modes, mlp_only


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

    @torch.compiler.disable
    def _run_checkpointed_mlp(
        self,
        mlp_input: Tensor,
        padding_mask: Tensor | None = None,
    ) -> Tensor:
        """Checkpoint only `self.mlp` (preserves R3 routing-replay double router calls)."""
        from megatron.core import tensor_parallel

        if not self.training or not torch.is_grad_enabled():
            out = _first_tensor(self.mlp(mlp_input, padding_mask=padding_mask))
            _release_transient_moe_dispatcher_state(self.mlp)
            return out

        def _mlp_fwd(*tensors: Tensor) -> Tensor:
            x = tensors[0]
            mask = tensors[1] if len(tensors) > 1 else None
            out = _first_tensor(self.mlp(x, padding_mask=mask))
            _release_transient_moe_dispatcher_state(self.mlp)
            return out

        from art.megatron.routed_experts import capture_routes

        inputs: tuple[Tensor, ...] = (
            (mlp_input, padding_mask) if padding_mask is not None else (mlp_input,)
        )
        return cast(
            Tensor, tensor_parallel.checkpoint(capture_routes(_mlp_fwd), False, *inputs)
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
        checkpoint_mlp_only: bool = False,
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
        if checkpoint_mlp_only:
            mlp_output = self._run_checkpointed_mlp(
                mlp_input, padding_mask=padding_mask
            )
        else:
            mlp_output = _first_tensor(self.mlp(mlp_input, padding_mask=padding_mask))
            _release_transient_moe_dispatcher_state(self.mlp)
        hidden_states = apply_hc_inject(hidden_states, mlp_output, mlp_inj)

        return make_viewless_tensor(
            inp=hidden_states,
            requires_grad=hidden_states.requires_grad,
            keep_graph=True,
        ), context


__all__ = [
    "QWEN4_SELECTIVE_AC_ENV",
    "Qwen4AcMode",
    "Qwen4DynamicAcController",
    "Qwen4DynamicAcStats",
    "Qwen4LayerExecMode",
    "Qwen4SelectiveAcPolicy",
    "Qwen4TransformerLayer",
    "parse_qwen4_selective_ac_policy",
    "resolve_qwen4_selective_ac_plan",
]
