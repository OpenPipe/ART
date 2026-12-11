from __future__ import annotations

import importlib.util
import sys
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest
import torch

from art.megatron.inkling2 import ops as ops_mod
from art.megatron.inkling2.quant_dequant import (
    _resolve_active_expert_ids,
    dequant_mxfp8_3d_to_bf16,
    dequant_mxfp8_reference,
    dequant_nvfp4_3d_to_bf16,
    dequant_nvfp4_reference,
)
from art.megatron.inkling2.spec import Inkling2LoopSpec, Inkling2TextSpec
from art.megatron.routed_experts import (
    CURRENT_ROUTES,
    RoutingContext,
    use_routes,
)


@pytest.fixture
def stub_megatron(monkeypatch: pytest.MonkeyPatch):
    if importlib.util.find_spec("megatron") is not None:
        yield
        return
    before_art = {k for k in sys.modules if k.startswith("art.megatron")}
    pkgs = [
        "megatron",
        "megatron.core",
        "megatron.core.extensions",
        "megatron.core.extensions.transformer_engine",
        "megatron.core.tensor_parallel",
        "megatron.core.tensor_parallel.mappings",
        "megatron.core.transformer",
        "megatron.core.transformer.module",
        "megatron.core.transformer.moe",
        "megatron.core.transformer.moe.experts",
        "megatron.core.transformer.transformer_layer",
        "megatron.core.utils",
    ]
    for name in pkgs:
        monkeypatch.setitem(sys.modules, name, ModuleType(name))

    class _StubModule(torch.nn.Module):
        def __init__(self, config: Any = None, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            super().__init__()
            self.config = config

    tp_mod = sys.modules["megatron.core.tensor_parallel"]
    setattr(tp_mod, "checkpoint", lambda fn, distribute_saved, *args: fn(*args))
    setattr(sys.modules["megatron.core"], "tensor_parallel", tp_mod)
    tp_map = sys.modules["megatron.core.tensor_parallel.mappings"]
    for fn_name in (
        "copy_to_tensor_model_parallel_region",
        "gather_from_sequence_parallel_region",
        "gather_from_tensor_model_parallel_region",
        "scatter_to_sequence_parallel_region",
    ):
        setattr(tp_map, fn_name, lambda x, *a, **kw: x)
    setattr(
        sys.modules["megatron.core.extensions.transformer_engine"],
        "TENorm",
        torch.nn.Identity,
    )
    t_mod = sys.modules["megatron.core.transformer.module"]
    setattr(t_mod, "MegatronModule", _StubModule)
    setattr(t_mod, "mark_keep_in_fp32", lambda p: p)
    setattr(
        sys.modules["megatron.core.transformer.moe.experts"],
        "TEGroupedMLP",
        _StubModule,
    )
    setattr(
        sys.modules["megatron.core.transformer.transformer_layer"],
        "TransformerLayer",
        _StubModule,
    )
    setattr(
        sys.modules["megatron.core.utils"],
        "get_pg_size",
        lambda pg: int(pg.size()) if pg is not None and hasattr(pg, "size") else 1,
    )
    try:
        yield
    finally:
        for k in list(sys.modules):
            if k.startswith("art.megatron") and k not in before_art:
                sys.modules.pop(k, None)
                parent_name, _, attr = k.rpartition(".")
                parent = sys.modules.get(parent_name)
                if parent is not None and hasattr(parent, attr):
                    delattr(parent, attr)


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    a = actual.detach().float()
    b = expected.detach().float()
    denom = float(torch.linalg.vector_norm(b).item())
    num = float(torch.linalg.vector_norm(a - b).item())
    if denom == 0.0:
        return num
    return num / denom


def _mini_spec() -> Inkling2TextSpec:
    return Inkling2TextSpec(
        model_type="inkling2_loop",
        hidden_size=2304,
        num_hidden_layers=24,
        vocab_size=201024,
        unpadded_vocab_size=200058,
        num_attention_heads=24,
        num_key_value_heads=8,
        head_dim=128,
        d_rel=16,
        rel_extent=1024,
        sliding_window_size=1024,
        local_layer_ids=tuple(i for i in range(24) if (i + 1) % 6 != 0),
        sconv_kernel_size=4,
        n_layers_per_attn_res_block=6,
        attn_res_normalize_values=True,
        n_routed_experts=128,
        num_experts_per_tok=8,
        n_shared_experts=0,
        moe_intermediate_size=1152,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        route_scale=8.0,
        use_gate_bias=True,
        qk_l2_clip_threshold=22.627416997969522,
        rel_l2_clip_threshold=8.0,
        use_value_norm_no_gamma=True,
        log_scaling_n_floor=8192.0,
        log_scaling_alpha=0.1,
        rms_norm_eps=1e-6,
        final_logit_softcapping=30.0,
        loop=Inkling2LoopSpec(core_start=6, core_end=18, num_passes=3, gate_rank=64),
    )


class _FakeCudaTensor:
    is_cuda = True
    device = torch.device("cpu")

    def __init__(self, seq: int) -> None:
        self.shape = (seq, 1, 2304)


def test_selective_ac_policy_parser_auto_planner_and_sp_reserve(
    stub_megatron: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del stub_megatron
    import art.megatron.inkling2.layer as layer_mod

    assert layer_mod.parse_selective_ac_policy("auto").mode == "auto"
    assert layer_mod.parse_selective_ac_policy("full").mode == "full"
    assert layer_mod.parse_selective_ac_policy("none").mode == "none"
    assert layer_mod.parse_selective_ac_policy("mlp_only").mode == "mlp_only"
    pol_last = layer_mod.parse_selective_ac_policy("last:16")
    assert pol_last.mode == "last" and pol_last.keep_last == 16
    with pytest.raises(ValueError):
        layer_mod.parse_selective_ac_policy("last:-1")
    with pytest.raises(ValueError):
        layer_mod.parse_selective_ac_policy("bogus")

    spec = _mini_spec()
    cfg = SimpleNamespace(
        recompute_granularity="full",
        tensor_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        context_parallel_size=4,
        sequence_parallel=False,
    )
    decoder = SimpleNamespace(layers=[])

    h_small = torch.zeros((2048, 1, 2304), requires_grad=True)
    with torch.enable_grad():
        assert layer_mod.resolve_selective_ac_plan(
            cfg=cfg,
            spec=spec,
            decoder=decoder,
            hidden_states=h_small,
            policy=layer_mod.parse_selective_ac_policy("full"),
        ) == (48, False)
        assert layer_mod.resolve_selective_ac_plan(
            cfg=cfg,
            spec=spec,
            decoder=decoder,
            hidden_states=h_small,
            policy=layer_mod.parse_selective_ac_policy("none"),
        ) == (0, False)
        assert layer_mod.resolve_selective_ac_plan(
            cfg=cfg,
            spec=spec,
            decoder=decoder,
            hidden_states=h_small,
            policy=layer_mod.parse_selective_ac_policy("last:20"),
        ) == (28, False)
        assert layer_mod.resolve_selective_ac_plan(
            cfg=cfg,
            spec=spec,
            decoder=decoder,
            hidden_states=h_small,
            policy=layer_mod.parse_selective_ac_policy("mlp_only"),
        ) == (0, True)

    # Simulate H200 (141 GiB total, 130 GiB free) under "auto":
    # - Tiny probe (<512) stays full-checkpointed (48/48)
    # - 8K and 65K respect the 65K linear slope ceiling (consistent ckpt count)
    # - 262K ramps to full 48/48 recompute so it never OOMs.
    total_h200 = 141 * (1024**3)
    free_h200 = 130 * (1024**3)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        layer_mod, "_available_cuda_hbm", lambda dev: (free_h200, total_h200)
    )

    with torch.enable_grad():
        ckpt_tiny, _ = layer_mod.resolve_selective_ac_plan(
            cfg=cfg,
            spec=spec,
            decoder=decoder,
            hidden_states=cast(Any, _FakeCudaTensor(256)),
            policy=layer_mod.parse_selective_ac_policy("auto"),
        )
        ckpt_8k, _ = layer_mod.resolve_selective_ac_plan(
            cfg=cfg,
            spec=spec,
            decoder=decoder,
            hidden_states=cast(Any, _FakeCudaTensor(2048)),
            policy=layer_mod.parse_selective_ac_policy("auto"),
        )
        ckpt_65k, _ = layer_mod.resolve_selective_ac_plan(
            cfg=cfg,
            spec=spec,
            decoder=decoder,
            hidden_states=cast(Any, _FakeCudaTensor(16384)),
            policy=layer_mod.parse_selective_ac_policy("auto"),
        )
        ckpt_262k, _ = layer_mod.resolve_selective_ac_plan(
            cfg=cfg,
            spec=spec,
            decoder=decoder,
            hidden_states=cast(Any, _FakeCudaTensor(65536)),
            policy=layer_mod.parse_selective_ac_policy("auto"),
        )
    assert ckpt_tiny == 48
    assert 0 < ckpt_8k < 48
    assert ckpt_8k == ckpt_65k
    assert ckpt_262k == 48

    # Compare equal cp_tokens=16384:
    # 1) Under TP=4, ETP=4, SP=True (local=4096 -> cp=16384), MoE gathers ETP=4 shards
    #    back to cp_tokens while loop gates stay sharded -> ckpt_sp <= ckpt_nosp.
    # 2) Under TP=2, ETP=3, SP=True (local=8192 -> cp=16384), ETP gather produces 3/2 * cp_tokens
    #    expert rows, requiring strictly more checkpoints than TP=2, ETP=2, SP=True!
    cfg_tp4_nosp = SimpleNamespace(
        recompute_granularity="full",
        tensor_model_parallel_size=4,
        expert_tensor_parallel_size=4,
        context_parallel_size=4,
        sequence_parallel=False,
    )
    cfg_tp4_sp = SimpleNamespace(
        recompute_granularity="full",
        tensor_model_parallel_size=4,
        expert_tensor_parallel_size=4,
        context_parallel_size=4,
        sequence_parallel=True,
    )
    cfg_tp2_etp2_sp = SimpleNamespace(
        recompute_granularity="full",
        tensor_model_parallel_size=2,
        expert_tensor_parallel_size=2,
        context_parallel_size=4,
        sequence_parallel=True,
    )
    cfg_tp2_etp3_sp = SimpleNamespace(
        recompute_granularity="full",
        tensor_model_parallel_size=2,
        expert_tensor_parallel_size=3,
        context_parallel_size=4,
        sequence_parallel=True,
    )
    with torch.enable_grad():
        ckpt_nosp, _ = layer_mod.resolve_selective_ac_plan(
            cfg=cfg_tp4_nosp,
            spec=spec,
            decoder=decoder,
            hidden_states=cast(Any, _FakeCudaTensor(16384)),
            policy=layer_mod.parse_selective_ac_policy("auto"),
        )
        ckpt_sp, _ = layer_mod.resolve_selective_ac_plan(
            cfg=cfg_tp4_sp,
            spec=spec,
            decoder=decoder,
            hidden_states=cast(Any, _FakeCudaTensor(4096)),
            policy=layer_mod.parse_selective_ac_policy("auto"),
        )
        ckpt_etp2, _ = layer_mod.resolve_selective_ac_plan(
            cfg=cfg_tp2_etp2_sp,
            spec=spec,
            decoder=decoder,
            hidden_states=cast(Any, _FakeCudaTensor(8192)),
            policy=layer_mod.parse_selective_ac_policy("auto"),
        )
        ckpt_etp3, _ = layer_mod.resolve_selective_ac_plan(
            cfg=cfg_tp2_etp3_sp,
            spec=spec,
            decoder=decoder,
            hidden_states=cast(Any, _FakeCudaTensor(8192)),
            policy=layer_mod.parse_selective_ac_policy("auto"),
        )
    assert ckpt_sp <= ckpt_nosp
    assert ckpt_etp3 > ckpt_etp2

    # TP=1, CP=3, EP=1, ETP=3 with SP=False still gathers across ETP=3 shards!
    cfg_tp1_etp1 = SimpleNamespace(
        recompute_granularity="full",
        tensor_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        context_parallel_size=3,
        sequence_parallel=False,
    )
    cfg_tp1_etp3 = SimpleNamespace(
        recompute_granularity="full",
        tensor_model_parallel_size=1,
        expert_tensor_parallel_size=3,
        context_parallel_size=3,
        sequence_parallel=False,
    )
    with torch.enable_grad():
        ckpt_tp1_etp1, _ = layer_mod.resolve_selective_ac_plan(
            cfg=cfg_tp1_etp1,
            spec=spec,
            decoder=decoder,
            hidden_states=cast(Any, _FakeCudaTensor(16384)),
            policy=layer_mod.parse_selective_ac_policy("auto"),
        )
        ckpt_tp1_etp3, _ = layer_mod.resolve_selective_ac_plan(
            cfg=cfg_tp1_etp3,
            spec=spec,
            decoder=decoder,
            hidden_states=cast(Any, _FakeCudaTensor(16384)),
            policy=layer_mod.parse_selective_ac_policy("auto"),
        )
    assert ckpt_tp1_etp3 > ckpt_tp1_etp1

    # CP-aware slope horizon: CP=2 (32K cp_tokens @ 65K global) caps tighter than CP=8 (8K).
    cfg_cp2 = SimpleNamespace(
        recompute_granularity="full",
        tensor_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        context_parallel_size=2,
        sequence_parallel=False,
    )
    cfg_cp8 = SimpleNamespace(
        recompute_granularity="full",
        tensor_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        context_parallel_size=8,
        sequence_parallel=False,
    )
    with torch.enable_grad():
        ckpt_cp2, _ = layer_mod.resolve_selective_ac_plan(
            cfg=cfg_cp2,
            spec=spec,
            decoder=decoder,
            hidden_states=cast(Any, _FakeCudaTensor(2048)),
            policy=layer_mod.parse_selective_ac_policy("auto"),
        )
        ckpt_cp8, _ = layer_mod.resolve_selective_ac_plan(
            cfg=cfg_cp8,
            spec=spec,
            decoder=decoder,
            hidden_states=cast(Any, _FakeCudaTensor(2048)),
            policy=layer_mod.parse_selective_ac_policy("auto"),
        )
    assert ckpt_cp2 > ckpt_cp8


def test_selective_ac_mp_sync_convergence_and_dp_wave_isolation(
    stub_megatron: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify multi-rank MAX convergence across non-aligned grids and zero collectives for DP-only."""
    del stub_megatron
    import art.megatron.inkling2.layer as layer_mod

    spec = _mini_spec()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        layer_mod,
        "_available_cuda_hbm",
        lambda dev: (130 * (1024**3), 141 * (1024**3)),
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    # 1) DP=2 with TP=CP=EP=ETP=1 on B300 (288 GiB): singleton MP groups must NOT
    #    issue any all_reduce (prevents hangs when an idle DP replica skips the decoder).
    monkeypatch.setattr(
        layer_mod,
        "_available_cuda_hbm",
        lambda dev: (270 * (1024**3), 288 * (1024**3)),
    )
    singleton_pg = SimpleNamespace(size=lambda: 1)
    dp_only_decoder = SimpleNamespace(
        layers=[
            SimpleNamespace(
                pg_collection=SimpleNamespace(
                    tp=singleton_pg,
                    cp=singleton_pg,
                    tp_cp=singleton_pg,
                    ep=singleton_pg,
                    expt_tp=singleton_pg,
                )
            )
        ]
    )
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("DP-only singleton must not call all_reduce")
        ),
    )
    with torch.enable_grad():
        ckpt_dp, _ = layer_mod.resolve_selective_ac_plan(
            cfg=SimpleNamespace(
                recompute_granularity="full",
                tensor_model_parallel_size=1,
                expert_tensor_parallel_size=1,
                context_parallel_size=1,
                sequence_parallel=False,
            ),
            spec=spec,
            decoder=dp_only_decoder,
            hidden_states=cast(Any, _FakeCudaTensor(2048)),
            policy=layer_mod.parse_selective_ac_policy("auto"),
        )
    assert 0 < ckpt_dp < 48
    monkeypatch.setattr(
        layer_mod,
        "_available_cuda_hbm",
        lambda dev: (130 * (1024**3), 141 * (1024**3)),
    )

    # 2) Simulate all ranks synchronously for non-aligned overlapping grids:
    #    - 6 ranks: TP=2, CP=1, EP=1, ETP=3 (Codex case)
    #    - 12 ranks: TP=1, CP=4, EP=6, ETP=1 (Gemini case)
    #    - 24 ranks: TP=1, CP=8, EP=12, ETP=1 (Claude case)
    #    - 2 ranks: CP=2 uneven 512/388 split (tiny rank participates!)
    def _simulate_grid(
        world: int,
        p_size: int,
        e_size: int,
        proposals: list[int],
        *,
        use_etp: bool = False,
    ) -> list[int]:
        p_pg = SimpleNamespace(size=lambda: p_size, kind="primary")
        e_pg = SimpleNamespace(size=lambda: e_size, kind="expert")
        pg_coll = SimpleNamespace(
            tp=p_pg if use_etp else None,
            cp=None,
            tp_cp=None if use_etp else p_pg,
            ep=None if use_etp else e_pg,
            expt_tp=e_pg if use_etp else None,
        )
        dec = SimpleNamespace(layers=[SimpleNamespace(pg_collection=pg_coll)])
        schedule = layer_mod._collect_mp_sync_groups(dec)
        vals = list(proposals)
        for pg in schedule:
            gsize = int(pg.size())
            for start in range(0, world, gsize):
                m = max(vals[start : start + gsize])
                for r in range(start, start + gsize):
                    vals[r] = m
        return vals

    assert _simulate_grid(6, 2, 3, [48, 48, 36, 36, 36, 36], use_etp=True) == [48] * 6
    assert _simulate_grid(12, 4, 6, [48] + [38] * 11) == [48] * 12
    assert _simulate_grid(24, 8, 12, [48] + [20] * 23) == [48] * 24

    # Distinct ProcessGroup handles covering identical ranks (CP=EP=4) collapse to 1 pass.
    tp_cp_h = SimpleNamespace(size=lambda: 4, ranks=(0, 1, 2, 3))
    ep_h = SimpleNamespace(size=lambda: 4, ranks=(0, 1, 2, 3))
    aligned_dec = SimpleNamespace(
        layers=[
            SimpleNamespace(
                pg_collection=SimpleNamespace(
                    tp=None, cp=None, tp_cp=tp_cp_h, ep=ep_h, expt_tp=None
                )
            )
        ]
    )
    assert layer_mod._collect_mp_sync_groups(aligned_dec) == (tp_cp_h,)

    # Uneven CP=2 (512 vs 388 tokens): verify BOTH ranks enter all_reduce with same group!
    cp2_pg = SimpleNamespace(size=lambda: 2)
    cp2_dec = SimpleNamespace(
        layers=[
            SimpleNamespace(
                pg_collection=SimpleNamespace(
                    tp=None, cp=cp2_pg, tp_cp=cp2_pg, ep=None, expt_tp=None
                )
            )
        ]
    )
    seen: list[int] = []

    def _rec_ar(tensor: torch.Tensor, op: Any = None, group: Any = None):
        assert op == torch.distributed.ReduceOp.MAX
        assert group is cp2_pg
        seen.append(int(tensor.item()))
        tensor.fill_(max(seen))

    monkeypatch.setattr(torch.distributed, "all_reduce", _rec_ar)
    cfg_cp2 = SimpleNamespace(
        recompute_granularity="full",
        tensor_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        context_parallel_size=2,
        sequence_parallel=False,
    )
    with torch.enable_grad():
        layer_mod.resolve_selective_ac_plan(
            cfg=cfg_cp2,
            spec=spec,
            decoder=cp2_dec,
            hidden_states=cast(Any, _FakeCudaTensor(512)),
            policy=layer_mod.parse_selective_ac_policy("auto"),
        )
        ckpt_r1, _ = layer_mod.resolve_selective_ac_plan(
            cfg=cfg_cp2,
            spec=spec,
            decoder=cp2_dec,
            hidden_states=cast(Any, _FakeCudaTensor(388)),
            policy=layer_mod.parse_selective_ac_policy("auto"),
        )
    assert len(seen) == 2 and seen[0] < 48 and seen[1] == 48 and ckpt_r1 == 48


def test_selective_ac_r3_routing_replay_and_recompute_reuse_guard(
    stub_megatron: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R3 visit_index replay and MoeRoutingReplayController._expect_recompute_reuse stay exact."""
    del stub_megatron
    import art.megatron.inkling2.layer as layer_mod
    import art.megatron.routing_replay as rr_mod

    spec = Inkling2TextSpec(
        model_type="inkling2_loop",
        hidden_size=16,
        num_hidden_layers=6,
        vocab_size=32,
        unpadded_vocab_size=28,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        d_rel=4,
        rel_extent=16,
        sliding_window_size=8,
        local_layer_ids=(0, 1, 2, 3, 4),
        sconv_kernel_size=4,
        n_layers_per_attn_res_block=2,
        attn_res_normalize_values=True,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=0,
        moe_intermediate_size=16,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        route_scale=1.0,
        use_gate_bias=True,
        qk_l2_clip_threshold=22.0,
        rel_l2_clip_threshold=8.0,
        use_value_norm_no_gamma=True,
        log_scaling_n_floor=8192.0,
        log_scaling_alpha=0.1,
        rms_norm_eps=1e-6,
        final_logit_softcapping=30.0,
        loop=Inkling2LoopSpec(core_start=2, core_end=4, num_passes=3, gate_rank=8),
    )
    assert spec.num_layer_visits == 10

    seen_visits: list[int] = []
    recompute_closures: list[Any] = []

    def _rec_ckpt(fn, distribute_saved, *args):
        assert distribute_saved is False
        recompute_closures.append((fn, args))
        return fn(*args)

    monkeypatch.setattr(layer_mod.tensor_parallel, "checkpoint", _rec_ckpt)

    class _RouteCheckLayer:
        def __init__(self, idx: int) -> None:
            self.layer_idx = idx
            self.is_block_boundary = idx % 2 == 0

        def forward_with_bank(
            self,
            h: torch.Tensor,
            bank: Any,
            *,
            checkpoint_mlp_only: bool = False,
            **kw: Any,
        ) -> torch.Tensor:
            del bank, kw
            if checkpoint_mlp_only:
                from art.megatron.routed_experts import capture_routes

                def _mlp_step(inp: torch.Tensor) -> torch.Tensor:
                    cur = CURRENT_ROUTES.get()
                    assert cur is not None and cur.visit_index is not None
                    seen_visits.append(int(cur.visit_index))
                    return inp + 1.0

                return layer_mod.tensor_parallel.checkpoint(
                    capture_routes(_mlp_step), False, h
                )
            cur = CURRENT_ROUTES.get()
            assert cur is not None and cur.visit_index is not None
            seen_visits.append(int(cur.visit_index))
            return h + 1.0

    cfg = SimpleNamespace(
        inkling2_spec=spec,
        pipeline_model_parallel_size=1,
        virtual_pipeline_model_parallel_size=None,
        recompute_granularity="full",
    )
    decoder = SimpleNamespace(
        config=cfg,
        layers=[_RouteCheckLayer(i) for i in range(6)],
        message_input_query=torch.zeros((2, 4, 16), dtype=torch.float32),
        final_layernorm=None,
    )
    ctx = RoutingContext(targets={}, visit_targets={})

    for mode, expected_ckpts in (
        ("full", 10),
        ("last:4", 6),
        ("none", 0),
        ("mlp_only", 10),
    ):
        seen_visits.clear()
        recompute_closures.clear()
        monkeypatch.setenv(layer_mod.INKLING2_SELECTIVE_AC_ENV, mode)
        with use_routes(ctx), torch.enable_grad():
            h_in = torch.zeros((4, 1, 16), requires_grad=True)
            out = layer_mod._inkling2_decoder_forward(decoder, h_in)
        assert out.shape == (4, 1, 16)
        assert seen_visits == list(range(10)), f"mode={mode}: {seen_visits}"
        assert len(recompute_closures) == expected_ckpts
        seen_visits.clear()
        for fn, args in reversed(recompute_closures):
            fn(*args)
        expected_replayed = (
            list(reversed(range(expected_ckpts)))
            if mode != "mlp_only"
            else list(reversed(range(10)))
        )
        assert seen_visits == expected_replayed

    # Active MoeRoutingReplayController with _expect_recompute_reuse=True forces
    # MLP checkpointing on uncheckpointed visits so finalize_step(expect_recompute=True) passes.
    fake_ctrl = SimpleNamespace(_expect_recompute_reuse=True)
    monkeypatch.setattr(rr_mod, "_active_routing_replay_controller", lambda: fake_ctrl)
    seen_visits.clear()
    recompute_closures.clear()
    monkeypatch.setenv(layer_mod.INKLING2_SELECTIVE_AC_ENV, "last:4")
    with use_routes(ctx), torch.enable_grad():
        layer_mod._inkling2_decoder_forward(
            decoder, torch.zeros((4, 1, 16), requires_grad=True)
        )
    # 6 full-visit checkpoints + 4 MLP-only checkpoints = 10 total router recomputes.
    assert len(recompute_closures) == 10

    # Real Inkling2TransformerLayer.forward_with_bank(..., checkpoint_mlp_only=True)
    # driven through real PyTorch autograd checkpoint recomputation on .backward().
    from torch.utils.checkpoint import checkpoint as torch_ckpt

    mlp_seen_visits: list[int] = []

    def _real_reentrant_ckpt(fn, distribute_saved, *args):
        assert distribute_saved is False
        return torch_ckpt(fn, *args, use_reentrant=True)

    monkeypatch.setattr(layer_mod.tensor_parallel, "checkpoint", _real_reentrant_ckpt)

    real_layer = object.__new__(layer_mod.Inkling2TransformerLayer)
    torch.nn.Module.__init__(real_layer)
    real_layer.config = SimpleNamespace(sequence_parallel=False)
    real_layer.is_local = True
    real_layer.is_block_boundary = False
    real_layer.normalize_values = True
    real_layer.attn_res_eps = 1e-6
    real_layer.conv_width = 4
    real_layer.attn_res_query = None
    real_layer.mlp_res_query = torch.nn.Parameter(torch.zeros(16, dtype=torch.float32))
    real_layer.mlp_sconv_weight = torch.nn.Parameter(torch.zeros((16, 1, 4)))
    real_layer.input_layernorm = torch.nn.Identity()
    real_layer.pre_mlp_layernorm = torch.nn.Identity()
    real_layer.self_attention = cast(Any, lambda q, k, v, **kw: q)

    def _stub_mlp(inp: torch.Tensor) -> tuple[torch.Tensor, None]:
        cur = CURRENT_ROUTES.get()
        assert cur is not None and cur.visit_index is not None
        mlp_seen_visits.append(int(cur.visit_index))
        return inp * 2.0, None

    real_layer.mlp = cast(Any, _stub_mlp)
    real_layer._mlp_sconv = cast(Any, lambda out, **kw: out)

    from art.megatron.routed_experts import use_route_visit

    h_req = torch.randn(4, 1, 16, requires_grad=True)
    with use_routes(ctx):
        with use_route_visit(7):
            out_real = real_layer.forward_with_bank(
                h_req, bank=(), checkpoint_mlp_only=True
            )
    assert mlp_seen_visits == [7]
    # Backprop AFTER exiting both use_routes and use_route_visit to verify autograd
    # recomputation restores visit_index=7 inside _stub_mlp.
    out_real.sum().backward()
    assert mlp_seen_visits == [7, 7]
    assert h_req.grad is not None


def test_active_only_dequant_including_192_experts_and_mode_parser(
    stub_megatron: None,
) -> None:
    del stub_megatron
    from art.megatron.inkling2.quant_experts import resolve_quant_dequant_mode

    assert resolve_quant_dequant_mode("coalesced") == "coalesced"
    assert resolve_quant_dequant_mode("baseline") == "baseline"
    with pytest.raises(ValueError):
        resolve_quant_dequant_mode("cache")
    with pytest.raises(ValueError):
        resolve_quant_dequant_mode("auto")

    # Dense dispatch returns None (zero H2D copy path).
    ids_dense, n_dense = _resolve_active_expert_ids(
        4, [1, 2, 3, 4], device=torch.device("cpu")
    )
    assert ids_dense is None and n_dense == 4

    # Sparse dispatch works above 128 experts (e.g. Inkling-2-Small @ EP=2 -> 192 local experts).
    splits_192 = [0] * 192
    for idx in (0, 31, 64, 128, 191):
        splits_192[idx] = 7
    ids_192, n_192 = _resolve_active_expert_ids(
        192, splits_192, device=torch.device("cpu")
    )
    assert ids_192 is not None and n_192 == 5
    assert ids_192.tolist() == [0, 31, 64, 128, 191]

    # CPU active-only NVFP4 & MXFP8 dequant skips inactive expert slices cleanly.
    torch.manual_seed(0)
    packed = torch.randint(0, 256, (4, 8, 16), dtype=torch.uint8)
    scale = torch.randn((4, 8, 2)).clamp(-4, 4).to(torch.float8_e4m3fn)
    amax = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    denom = torch.tensor([6.0], dtype=torch.float32)
    sentinel = torch.full((4, 8, 32), -99.0, dtype=torch.bfloat16)
    dequant_nvfp4_3d_to_bf16(
        packed, scale, amax, denom, out=sentinel, m_splits=[4, 0, 2, 0]
    )
    ref = dequant_nvfp4_reference(packed, scale, amax, denom).to(torch.bfloat16)
    assert torch.equal(sentinel[0], ref[0])
    assert torch.equal(sentinel[2], ref[2])
    assert torch.all(sentinel[1] == -99.0)
    assert torch.all(sentinel[3] == -99.0)

    w_mx = torch.randn((4, 8, 32)).clamp(-4, 4).to(torch.float8_e4m3fn)
    s_mx = torch.randint(120, 134, (4, 8, 1), dtype=torch.uint8)
    sentinel_mx = torch.full((4, 8, 32), -99.0, dtype=torch.bfloat16)
    dequant_mxfp8_3d_to_bf16(w_mx, s_mx, out=sentinel_mx, m_splits=[0, 3, 0, 1])
    ref_mx = dequant_mxfp8_reference(w_mx, s_mx).to(torch.bfloat16)
    assert torch.equal(sentinel_mx[1], ref_mx[1])
    assert torch.equal(sentinel_mx[3], ref_mx[3])
    assert torch.all(sentinel_mx[0] == -99.0)
    assert torch.all(sentinel_mx[2] == -99.0)


def test_batched_message_gate_cpu_empty_and_escape_hatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(13)
    h_dim, rank = 32, 8
    downs = [torch.randn(rank, 2 * h_dim, dtype=torch.bfloat16) * 0.1 for _ in range(3)]
    forgets = [torch.randn(h_dim, rank, dtype=torch.bfloat16) * 0.1 for _ in range(3)]
    gains = [torch.randn(h_dim, rank, dtype=torch.bfloat16) * 0.1 for _ in range(3)]
    down_t = torch.stack([w.transpose(0, 1) for w in downs], dim=0).contiguous()
    fg_t = torch.stack(
        [
            torch.cat((fw, gw), dim=0).float().transpose(0, 1)
            for fw, gw in zip(forgets, gains, strict=True)
        ],
        dim=0,
    ).contiguous()

    # Empty tensor must return empty FP32 tensor of matching shape without crashing.
    h_empty = torch.empty((3, 0, 1, h_dim), dtype=torch.float32)
    m_empty = torch.empty((3, 0, 1, h_dim), dtype=torch.float32)
    out_empty = ops_mod.batched_message_gate(h_empty, m_empty, down_t, fg_t)
    assert out_empty.shape == (3, 0, 1, h_dim) and out_empty.dtype == torch.float32

    # CPU execution and ART_INKLING2_FUSED_OPS=0 match reference message_gate.
    hs = torch.randn(3, 5, 1, h_dim, dtype=torch.float32, requires_grad=True)
    ms = torch.randn(3, 5, 1, h_dim, dtype=torch.float32, requires_grad=True)
    monkeypatch.setenv(ops_mod.INKLING2_FUSED_OPS_ENV, "0")
    y_batched = ops_mod.batched_message_gate(hs, ms, down_t, fg_t)
    y_ref = torch.stack(
        [
            ops_mod._message_gate_reference(
                hs[i], ms[i], downs[i], forgets[i], gains[i]
            )
            for i in range(3)
        ],
        dim=0,
    )
    assert torch.allclose(y_batched, y_ref, atol=1e-5)


def test_cp_sconv_fp32_gradient_reduction_avoids_bf16_double_rounding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CP halo gradient reduction accumulates parent + child in FP32 before single BF16 cast."""
    # Reproduces Codex's exact cancellation case:
    # parent scaled grad = 1.3671875 / sqrt(5), child scaled grad = -1.1484375 / sqrt(5).
    inv_sqrt5 = 5.0**-0.5
    parent_g = 1.3671875 * inv_sqrt5
    child_g = -1.1484375 * inv_sqrt5
    grad_ext_fp32 = torch.tensor([[[parent_g]], [[child_g]]], dtype=torch.float32)

    def _fake_a2a(output, input_, output_split_sizes, input_split_sizes, group):
        del output_split_sizes, input_split_sizes, group
        output.copy_(input_)

    monkeypatch.setattr(torch.distributed, "all_to_all_single", _fake_a2a)
    plan = ops_mod.PrefixTreeSconvPlan(
        lag_sources=torch.zeros((4, 1, 1), dtype=torch.int64),
        cp_group=object(),
        send_indices=torch.tensor([0], dtype=torch.int64),
        send_splits=(1,),
        recv_splits=(1,),
    )
    got = ops_mod._cp_reduce_sconv_grad_fp32(
        grad_ext_fp32, local_rows=1, plan=plan, out_dtype=torch.bfloat16
    )
    expected = torch.tensor([[[parent_g + child_g]]], dtype=torch.float32).to(
        torch.bfloat16
    )
    assert torch.equal(got, expected)


def test_softcap_and_mask_vocab_cpu_fwd_bwd(
    stub_megatron: None,
) -> None:
    del stub_megatron
    from art.megatron.inkling2.layer import (
        INKLING2_MASKED_LOGIT,
        softcap_and_mask_vocab,
    )

    torch.manual_seed(42)
    x = torch.randn(4, 1, 32, dtype=torch.bfloat16, requires_grad=True)
    out = softcap_and_mask_vocab(x, softcap=30.0, valid_cols=28)
    assert out.dtype == torch.float32
    assert torch.all(out[..., 28:] == INKLING2_MASKED_LOGIT)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)
    assert x.grad is not None and x.grad.dtype == torch.bfloat16

    x_ref = x.detach().clone().requires_grad_(True)
    y_ref = 30.0 * torch.tanh(x_ref.float() / 30.0)
    cols = torch.arange(32)
    y_ref = y_ref.masked_fill(cols >= 28, INKLING2_MASKED_LOGIT)
    y_ref.backward(grad_out)
    assert torch.allclose(out, y_ref, atol=1e-6)
    assert x_ref.grad is not None and torch.allclose(x.grad, x_ref.grad, atol=1e-5)


# ---------------------------------------------------------------------------
# CUDA Triton kernel fwd + bwd numerical parity tests
# ---------------------------------------------------------------------------

_CUDA_ONLY = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for Triton kernel parity tests"
)


@_CUDA_ONLY
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("caps", [(4.0, 25.0), (0.0, 0.0)])
def test_triton_situ_and_mul_fwd_bwd_parity(
    dtype: torch.dtype, caps: tuple[float, float]
) -> None:
    torch.manual_seed(11)
    x_f = torch.randn(512, 2304, device="cuda", dtype=dtype, requires_grad=True)
    x_r = x_f.detach().clone().requires_grad_(True)
    go = torch.randn(512, 1152, device="cuda", dtype=dtype)

    y_f = ops_mod.situ_and_mul(x_f, gate_softcap=caps[0], up_softcap=caps[1])
    y_r = ops_mod._situ_and_mul_reference(x_r, gate_softcap=caps[0], up_softcap=caps[1])
    y_f.backward(go)
    y_r.backward(go)

    tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
    assert float((y_f - y_r).abs().max().item()) < tol
    assert x_f.grad is not None and x_r.grad is not None
    assert _rel_l2(x_f.grad, x_r.grad) < 1e-3


@_CUDA_ONLY
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("dim", [16, 128])
@pytest.mark.parametrize("with_scales", [False, True])
def test_triton_l2_clip_fwd_bwd_parity(
    dtype: torch.dtype, dim: int, with_scales: bool
) -> None:
    torch.manual_seed(22)
    x_f = (torch.randn(64, 2, 8, dim, device="cuda", dtype=dtype) * 4.0).requires_grad_(
        True
    )
    x_r = x_f.detach().clone().requires_grad_(True)
    sc_f = (
        torch.randn(8, dim, device="cuda", dtype=dtype).requires_grad_(True)
        if with_scales
        else None
    )
    sc_r = sc_f.detach().clone().requires_grad_(True) if sc_f is not None else None
    osc_f = (
        (1.0 + 0.1 * torch.rand(64, 2, device="cuda", dtype=torch.float32))
        if with_scales
        else None
    )
    osc_r = osc_f.detach().clone() if osc_f is not None else None
    go = torch.randn_like(x_f)

    threshold = 8.0 if dim == 16 else 22.627416997969522
    y_f = ops_mod.l2_clip(x_f, threshold, scale=sc_f, output_scale=osc_f)
    y_r = ops_mod._l2_clip_reference(x_r, threshold, scale=sc_r, output_scale=osc_r)
    y_f.backward(go)
    y_r.backward(go)

    tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
    assert float((y_f - y_r).abs().max().item()) < tol
    assert x_f.grad is not None and x_r.grad is not None
    assert _rel_l2(x_f.grad, x_r.grad) < 1e-3
    if sc_f is not None and sc_r is not None:
        assert sc_f.grad is not None and sc_r.grad is not None
        assert _rel_l2(sc_f.grad, sc_r.grad) < 1e-3


@_CUDA_ONLY
@pytest.mark.parametrize("n_src", [2, 5, 9])
@pytest.mark.parametrize("n_q", [1, 3, 4])
@pytest.mark.parametrize("normalize_values", [True, False])
@pytest.mark.parametrize("mixed_last_fp32", [False, True])
def test_triton_attn_res_mix_fwd_bwd_parity(
    n_src: int,
    n_q: int,
    normalize_values: bool,
    mixed_last_fp32: bool,
) -> None:
    torch.manual_seed(33 + n_src + n_q)
    srcs_f = [
        torch.randn(
            64,
            1,
            2304,
            device="cuda",
            dtype=torch.float32
            if (mixed_last_fp32 and i == n_src - 1)
            else torch.bfloat16,
            requires_grad=True,
        )
        for i in range(n_src)
    ]
    srcs_r = [s.detach().clone().requires_grad_(True) for s in srcs_f]
    q_f = torch.randn(n_q, 2304, device="cuda", dtype=torch.float32, requires_grad=True)
    q_r = q_f.detach().clone().requires_grad_(True)
    go = torch.randn(n_q, 64, 1, 2304, device="cuda", dtype=torch.float32)

    y_f = ops_mod.attn_res_mix(srcs_f, q_f, normalize_values=normalize_values)
    y_r = ops_mod._attn_res_mix_reference(
        srcs_r, q_r, normalize_values=normalize_values
    )
    y_f.backward(go)
    y_r.backward(go)

    assert float((y_f - y_r).abs().max().item()) < 1e-4
    assert q_f.grad is not None and q_r.grad is not None
    assert _rel_l2(q_f.grad, q_r.grad) < 1e-3
    for sf, sr in zip(srcs_f, srcs_r, strict=True):
        assert sf.grad is not None and sr.grad is not None
        assert _rel_l2(sf.grad, sr.grad) < 1e-3


@_CUDA_ONLY
def test_triton_message_gate_and_batched_fwd_bwd_parity() -> None:
    torch.manual_seed(44)
    h_dim, rank = 2304, 64
    hs_f = torch.randn(
        3, 64, 1, h_dim, device="cuda", dtype=torch.float32, requires_grad=True
    )
    ms_f = torch.randn(
        3, 64, 1, h_dim, device="cuda", dtype=torch.float32, requires_grad=True
    )
    hs_r = hs_f.detach().clone().requires_grad_(True)
    ms_r = ms_f.detach().clone().requires_grad_(True)

    downs_f = [
        (
            torch.randn(rank, 2 * h_dim, device="cuda", dtype=torch.bfloat16) * 0.02
        ).requires_grad_(True)
        for _ in range(3)
    ]
    forgets_f = [
        (
            torch.randn(h_dim, rank, device="cuda", dtype=torch.bfloat16) * 0.02
        ).requires_grad_(True)
        for _ in range(3)
    ]
    gains_f = [
        (
            torch.randn(h_dim, rank, device="cuda", dtype=torch.bfloat16) * 0.02
        ).requires_grad_(True)
        for _ in range(3)
    ]
    downs_r = [w.detach().clone().requires_grad_(True) for w in downs_f]
    forgets_r = [w.detach().clone().requires_grad_(True) for w in forgets_f]
    gains_r = [w.detach().clone().requires_grad_(True) for w in gains_f]

    down_t = torch.stack([w.transpose(0, 1) for w in downs_f], dim=0).contiguous()
    fg_t = torch.stack(
        [
            torch.cat((fw, gw), dim=0).float().transpose(0, 1)
            for fw, gw in zip(forgets_f, gains_f, strict=True)
        ],
        dim=0,
    ).contiguous()
    y_batched = ops_mod.batched_message_gate(hs_f, ms_f, down_t, fg_t)

    y_ref = torch.stack(
        [
            ops_mod._message_gate_reference(
                hs_r[i], ms_r[i], downs_r[i], forgets_r[i], gains_r[i]
            )
            for i in range(3)
        ],
        dim=0,
    )
    go = torch.randn_like(y_batched)
    y_batched.backward(go)
    y_ref.backward(go)

    assert float((y_batched - y_ref).abs().max().item()) < 2e-3
    assert hs_f.grad is not None and hs_r.grad is not None
    assert ms_f.grad is not None and ms_r.grad is not None
    assert _rel_l2(hs_f.grad, hs_r.grad) < 1e-3
    assert _rel_l2(ms_f.grad, ms_r.grad) < 1e-3
    for wf, wr in zip(
        downs_f + forgets_f + gains_f, downs_r + forgets_r + gains_r, strict=True
    ):
        assert wf.grad is not None and wr.grad is not None
        assert _rel_l2(wf.grad, wr.grad) < 5e-3


@_CUDA_ONLY
@pytest.mark.parametrize("use_tree", [False, True])
@pytest.mark.parametrize("batch", [1, 2])
def test_triton_static_short_conv_fwd_bwd_parity(use_tree: bool, batch: int) -> None:
    torch.manual_seed(55 + batch)
    seq, channels, width = 96, 2304, 4
    x_f = torch.randn(
        seq, batch, channels, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    x_r = x_f.detach().clone().requires_grad_(True)
    w_f = (
        torch.randn(channels, width, device="cuda", dtype=torch.bfloat16) * 0.2
    ).requires_grad_(True)
    w_r = w_f.detach().clone().requires_grad_(True)
    go = torch.randn_like(x_f)

    if use_tree:
        g_row = [0] * 16 + [1] * 16 + [2] * 16 + [3] * 16 + [4] * 16 + [-1] * 16
        p_row = [-1] * 16 + [0] * 16 + [0] * 16 + [0] * 16 + [1] * 16 + [-1] * 16
        group_ids = torch.tensor([g_row] * batch, dtype=torch.int64)
        parent_ids = torch.tensor([p_row] * batch, dtype=torch.int64)
        plan, positions = ops_mod.build_prefix_tree_sconv_plan(
            group_ids=group_ids,
            parent_ids=parent_ids,
            width=width,
            device=torch.device("cuda"),
        )
    else:
        plan = None
        # Non-zero starting offset exercises t < lag <= pos boundary safely.
        positions = (
            (torch.arange(seq, device="cuda", dtype=torch.int64) + 10)
            .unsqueeze(1)
            .expand(seq, batch)
            .contiguous()
        )

    y_f = ops_mod.static_short_conv(x_f, w_f, positions, halo=plan)
    y_r = ops_mod._static_short_conv_reference(x_r, w_r, positions, halo=plan)
    y_f.backward(go)
    y_r.backward(go)

    assert float((y_f - y_r).abs().max().item()) < 2e-2
    assert x_f.grad is not None and x_r.grad is not None
    assert w_f.grad is not None and w_r.grad is not None
    assert _rel_l2(x_f.grad, x_r.grad) < 1e-3
    assert _rel_l2(w_f.grad, w_r.grad) < 1e-3


@_CUDA_ONLY
@pytest.mark.parametrize("use_tree", [False, True])
@pytest.mark.parametrize("batch", [1, 2])
def test_triton_dynamic_short_conv_fwd_bwd_parity(use_tree: bool, batch: int) -> None:
    torch.manual_seed(66 + batch)
    seq, heads, head_dim, width = 96, 8, 128, 4
    channels = heads * head_dim
    x_f = torch.randn(
        seq, batch, channels, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    x_r = x_f.detach().clone().requires_grad_(True)
    sw_f = (
        torch.randn(width, channels, device="cuda", dtype=torch.bfloat16) * 0.2
    ).requires_grad_(True)
    sw_r = sw_f.detach().clone().requires_grad_(True)
    dw_f = (
        torch.randn(seq, batch, heads, width, device="cuda", dtype=torch.bfloat16) * 0.2
    ).requires_grad_(True)
    dw_r = dw_f.detach().clone().requires_grad_(True)
    go = torch.randn_like(x_f)

    if use_tree:
        g_row = [0] * 16 + [1] * 16 + [2] * 16 + [3] * 16 + [4] * 16 + [-1] * 16
        p_row = [-1] * 16 + [0] * 16 + [0] * 16 + [0] * 16 + [1] * 16 + [-1] * 16
        group_ids = torch.tensor([g_row] * batch, dtype=torch.int64)
        parent_ids = torch.tensor([p_row] * batch, dtype=torch.int64)
        plan, positions = ops_mod.build_prefix_tree_sconv_plan(
            group_ids=group_ids,
            parent_ids=parent_ids,
            width=width,
            device=torch.device("cuda"),
        )
    else:
        plan = None
        positions = (
            (torch.arange(seq, device="cuda", dtype=torch.int64) + 10)
            .unsqueeze(1)
            .expand(seq, batch)
            .contiguous()
        )

    y_f = ops_mod.dynamic_short_conv(x_f, sw_f, dw_f, positions, halo=plan)
    y_r = ops_mod._dynamic_short_conv_reference(x_r, sw_r, dw_r, positions, halo=plan)
    y_f.backward(go)
    y_r.backward(go)

    assert float((y_f - y_r).abs().max().item()) < 2e-2
    assert x_f.grad is not None and x_r.grad is not None
    assert sw_f.grad is not None and sw_r.grad is not None
    assert dw_f.grad is not None and dw_r.grad is not None
    assert _rel_l2(x_f.grad, x_r.grad) < 1e-3
    assert _rel_l2(sw_f.grad, sw_r.grad) < 1e-3
    assert _rel_l2(dw_f.grad, dw_r.grad) < 1e-3


@_CUDA_ONLY
def test_triton_dequant_nvfp4_and_mxfp8_coalesced_active_only_parity() -> None:
    torch.manual_seed(77)
    # 192 local experts exercises Inkling-2-Small @ EP=2 active-only dispatch.
    e, n_out, k_in = 192, 64, 256
    packed = torch.randint(
        0, 256, (e, n_out, k_in // 2), device="cuda", dtype=torch.uint8
    )
    scale = (
        torch.randn((e, n_out, k_in // 16), device="cuda")
        .clamp(-4, 4)
        .to(torch.float8_e4m3fn)
    )
    amax = (torch.rand((e,), device="cuda", dtype=torch.float32) + 0.5) * 4.0
    denom = torch.tensor([6.0], device="cuda", dtype=torch.float32)

    ref_nv = dequant_nvfp4_reference(packed, scale, amax, denom).to(torch.bfloat16)
    out_all = dequant_nvfp4_3d_to_bf16(packed, scale, amax, denom, coalesced=True)
    assert torch.equal(out_all, ref_nv)

    splits = [10 if idx in (0, 31, 64, 128, 191) else 0 for idx in range(e)]
    out_active = torch.full_like(ref_nv, -77.0)
    dequant_nvfp4_3d_to_bf16(
        packed, scale, amax, denom, out=out_active, m_splits=splits, coalesced=True
    )
    for idx, cnt in enumerate(splits):
        if cnt > 0:
            assert torch.equal(out_active[idx], ref_nv[idx])
        else:
            assert torch.all(out_active[idx] == -77.0)

    w_mx = (
        torch.randn((e, n_out, k_in), device="cuda")
        .clamp(-4, 4)
        .to(torch.float8_e4m3fn)
    )
    s_mx = torch.randint(
        120, 134, (e, n_out, k_in // 32), device="cuda", dtype=torch.uint8
    )
    ref_mx = dequant_mxfp8_reference(w_mx, s_mx).to(torch.bfloat16)
    out_mx = dequant_mxfp8_3d_to_bf16(w_mx, s_mx, coalesced=True)
    assert torch.equal(out_mx, ref_mx)

    out_mx_active = torch.full_like(ref_mx, -77.0)
    dequant_mxfp8_3d_to_bf16(
        w_mx, s_mx, out=out_mx_active, m_splits=splits, coalesced=True
    )
    for idx, cnt in enumerate(splits):
        if cnt > 0:
            assert torch.equal(out_mx_active[idx], ref_mx[idx])
        else:
            assert torch.all(out_mx_active[idx] == -77.0)


@_CUDA_ONLY
def test_triton_softcap_and_mask_vocab_fwd_bwd_parity(
    stub_megatron: None,
) -> None:
    del stub_megatron
    import art.megatron.inkling2.layer as layer_mod

    torch.manual_seed(88)
    x_f = (
        torch.randn(128, 1, 201024, device="cuda", dtype=torch.bfloat16) * 20.0
    ).requires_grad_(True)
    x_r = x_f.detach().clone().requires_grad_(True)
    go = torch.randn(128, 1, 201024, device="cuda", dtype=torch.float32)

    y_f = layer_mod.softcap_and_mask_vocab(x_f, softcap=30.0, valid_cols=200058)
    y_r = 30.0 * torch.tanh(x_r.float() / 30.0)
    cols = torch.arange(201024, device="cuda")
    y_r = y_r.masked_fill(cols >= 200058, layer_mod.INKLING2_MASKED_LOGIT)

    y_f.backward(go)
    y_r.backward(go)

    assert float((y_f - y_r).abs().max().item()) < 1e-4
    assert torch.all(y_f[..., 200058:] == layer_mod.INKLING2_MASKED_LOGIT)
    assert x_f.grad is not None and x_r.grad is not None
    assert _rel_l2(x_f.grad, x_r.grad) < 1e-3
