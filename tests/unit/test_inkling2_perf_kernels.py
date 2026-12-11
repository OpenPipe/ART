from __future__ import annotations

import importlib.util
import inspect
import sys
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest
import torch

from art.megatron.inkling2 import ops as ops_mod
from art.megatron.inkling2.quant_dequant import (
    _pack_active_expert_masks,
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


def test_ops_public_signatures_preserved_for_attention() -> None:
    expected_params = {
        "unweighted_rms_norm": ("x", "eps"),
        "attn_res_mix": ("sources", "queries", "normalize_values", "eps"),
        "message_gate": (
            "hidden_states",
            "message",
            "down_weight",
            "forget_weight",
            "gain_weight",
            "eps",
        ),
        "l2_clip": ("x", "threshold", "scale", "output_scale"),
        "length_scaling_tau": ("positions", "n_floor", "alpha"),
        "situ_and_mul": ("inputs", "gate_softcap", "up_softcap"),
        "static_short_conv": ("x", "weight", "positions", "halo"),
        "dynamic_short_conv": (
            "x",
            "static_weight",
            "dynamic_weight",
            "positions",
            "halo",
        ),
    }
    for fn_name, params in expected_params.items():
        fn = getattr(ops_mod, fn_name)
        sig = tuple(inspect.signature(fn).parameters.keys())
        assert sig == params, f"{fn_name} signature drifted: {sig} != {params}"


def test_selective_ac_policy_parser_and_auto_planner(
    stub_megatron: None,  # noqa: F811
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
    )
    decoder = SimpleNamespace(layers=[])

    # Explicit overrides work without CUDA.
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

    # Simulate H200 (141 GiB total, 102 GiB free) under "auto":
    # 1) Tiny probe (local_tokens=256 < 512) stays full-checkpointed (no slope poisoning!).
    # 2) 8K global @ CP4 (local_tokens=2048) skips recompute on ALL 48 visits!
    # 3) 65K global @ CP4 (local_tokens=16384) partially checkpoints cleanly.
    # 4) 262K global @ CP4 (local_tokens=65536) ramps to full 48-visit recompute (never OOM!).
    total_h200 = 141 * (1024**3)
    free_h200 = 102 * (1024**3)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        layer_mod, "_available_cuda_hbm", lambda dev: (free_h200, total_h200)
    )
    monkeypatch.setattr(
        layer_mod, "clear_inkling2_bf16_weight_cache", lambda device=None: 0
    )

    class _FakeCudaTensor:
        is_cuda = True
        device = torch.device("cpu")

        def __init__(self, seq: int) -> None:
            self.shape = (seq, 1, 2304)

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
    assert ckpt_8k == 0
    assert 0 < ckpt_65k < 48
    assert ckpt_262k == 48


def test_selective_ac_r3_routing_replay_exact_across_modes(
    stub_megatron: None,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R3 visit_index replay is exact under full, last:K, none, and mlp_only modes."""
    del stub_megatron
    import art.megatron.inkling2.layer as layer_mod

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
    # 6 physical layers, core [2, 4) x 3 passes = 10 total visits (0..9).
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
        # Replay captured checkpoint closures in reverse (simulating backward)
        # outside `use_route_visit` to prove each closure pinned its exact visit_index!
        replayed_indices: list[int] = []
        seen_visits.clear()
        for fn, args in reversed(recompute_closures):
            fn(*args)
        replayed_indices.extend(seen_visits)
        expected_replayed = (
            list(reversed(range(expected_ckpts)))
            if mode != "mlp_only"
            else list(reversed(range(10)))
        )
        assert replayed_indices == expected_replayed, (
            f"mode={mode}: replayed {replayed_indices} != {expected_replayed}"
        )


def test_pack_active_expert_masks_and_cpu_active_only_dequant() -> None:
    use_mask, *_ = _pack_active_expert_masks(4, [1, 2, 3, 4])
    assert use_mask is False

    use_mask, m0, m1, m2, m3 = _pack_active_expert_masks(4, [5, 0, 3, 0])
    assert use_mask is True
    assert m0 == 0b0101 and m1 == 0 and m2 == 0 and m3 == 0

    # Test bit 31 signed int32 boundary and word 1 (>32 experts)
    splits_48 = [0] * 48
    splits_48[0] = 1
    splits_48[31] = 2
    splits_48[32] = 3
    splits_48[47] = 4
    use_mask, m0, m1, m2, m3 = _pack_active_expert_masks(48, splits_48)
    assert use_mask is True
    assert ((m0 >> 0) & 1) == 1
    assert ((m0 >> 31) & 1) == 1
    assert ((m1 >> 0) & 1) == 1
    assert ((m1 >> 15) & 1) == 1
    assert m2 == 0 and m3 == 0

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


def test_softcap_and_mask_vocab_cpu_fwd_bwd(
    stub_megatron: None,  # noqa: F811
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
    # Use scale=4.0 so roughly half the rows hit the clip threshold!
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
        # Multi-branch prefix tree: shared prompt [0..15], 5 branches sharing root 15!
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
            torch.arange(seq, device="cuda", dtype=torch.int64)
            .remainder(32)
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
            torch.arange(seq, device="cuda", dtype=torch.int64)
            .remainder(32)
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
    e, n_out, k_in = 32, 256, 256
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

    splits = [10 if idx % 3 == 0 else 0 for idx in range(e)]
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
    stub_megatron: None,  # noqa: F811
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


def test_selective_ac_preserves_r3_recompute_reuse_and_fixed_slope_calibration(
    monkeypatch: pytest.MonkeyPatch,
    stub_megatron: None,  # noqa: F811
) -> None:
    """R3 recompute reuse requires MLP checkpointing; fixed-slope profiling forces full AC."""
    del stub_megatron
    import art.megatron.inkling2.layer as layer_mod

    spec = _mini_spec()
    cfg = SimpleNamespace(
        recompute_granularity="full",
        tensor_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        context_parallel_size=1,
    )
    decoder = SimpleNamespace(layers=[])
    hidden = torch.zeros((1024, 1, spec.hidden_size))

    # Active R3 controller expecting recompute reuse must enable checkpoint_mlp_only
    # whenever any visit skips full-visit checkpointing.
    monkeypatch.setattr(layer_mod, "_r3_expects_recompute_reuse", lambda: True)
    assert layer_mod.resolve_selective_ac_plan(
        cfg=cfg,
        spec=spec,
        decoder=decoder,
        hidden_states=hidden,
        policy=layer_mod.SelectiveAcPolicy(mode="none"),
    ) == (0, True)
    assert layer_mod.resolve_selective_ac_plan(
        cfg=cfg,
        spec=spec,
        decoder=decoder,
        hidden_states=hidden,
        policy=layer_mod.SelectiveAcPolicy(mode="last", keep_last=8),
    ) == (spec.num_layer_visits - 8, True)
    assert layer_mod.resolve_selective_ac_plan(
        cfg=cfg,
        spec=spec,
        decoder=decoder,
        hidden_states=hidden,
        policy=layer_mod.SelectiveAcPolicy(mode="full"),
    ) == (spec.num_layer_visits, False)

    # Fixed-slope profiling must force full AC under "auto" even when CUDA HBM is abundant.
    monkeypatch.setattr(layer_mod, "_r3_expects_recompute_reuse", lambda: False)
    monkeypatch.setattr(layer_mod, "_in_fixed_slope_memory_profiling", lambda: True)
    assert layer_mod.resolve_selective_ac_plan(
        cfg=cfg,
        spec=spec,
        decoder=decoder,
        hidden_states=hidden,
        policy=layer_mod.SelectiveAcPolicy(mode="auto"),
    ) == (spec.num_layer_visits, False)
