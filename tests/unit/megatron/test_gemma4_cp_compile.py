from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("torch")

import torch
import torch.utils.checkpoint

from art.megatron.selective_recompute import (
    _ACTIVE_DYNAMIC_PLAN_VAR,
    LayerRecomputeSpec,
    SelectiveRecomputePlan,
)
from art.megatron.training import gemma4_checkpoint as ac


def _decoder():
    config = SimpleNamespace(
        hidden_size=2560,
        tensor_model_parallel_size=1,
        context_parallel_size=4,
        sequence_parallel=False,
        ffn_hidden_size=10240,
        per_layer_embed_dim=256,
        pipeline_model_parallel_size=1,
        distribute_saved_activations=False,
        recompute_granularity="full",
        recompute_method="uniform",
        recompute_num_layers=1,
        fp4=False,
        fp8=False,
    )
    layers = []
    for window in (512, None, 512):
        attention = SimpleNamespace(
            core_attention=SimpleNamespace(
                art_sliding_window=window,
                num_attention_heads_per_partition=8,
                num_query_groups_per_partition=2,
            ),
            config=SimpleNamespace(kv_channels=256 if window else 512),
            store_full_length_kv=bool(window),
        )
        layers.append(SimpleNamespace(self_attention=attention, _forward_mlp=torch.sin))
    return SimpleNamespace(config=config, layers=layers, parameters=lambda: [])


def test_rank_minimum_and_bucket_fallback(monkeypatch):
    pytest.importorskip("megatron.core")
    from megatron.core import parallel_state
    import torch.distributed as dist

    ctrl = ac.Gemma4Checkpoint(_decoder(), ac.Gemma4Budget(0, 0, 0))
    monkeypatch.setattr(ac, "_reusable_blocks", lambda device: 0)
    hidden: Any = SimpleNamespace(is_cuda=True, device="cpu", shape=(8192, 1, 2560))
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda device: (90 << 30, 140 << 30)
    )
    monkeypatch.setattr(
        parallel_state, "get_tensor_and_context_parallel_group", lambda: "cp"
    )

    def reduce(limit, op, group):
        assert group == "cp" and op == dist.ReduceOp.MIN and limit.item() == 6
        limit.fill_(1)

    monkeypatch.setattr(dist, "all_reduce", reduce)
    plan = ctrl.resolve(hidden)
    assert [s.mode for s in plan.layer_specs] == ["full", "attn_keep", "full"]
    assert ctrl.last_retained == 1
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1 << 30, 140 << 30))

    def exhausted(limit, op, group):
        assert limit.item() == 0

    monkeypatch.setattr(dist, "all_reduce", exhausted)
    assert not ctrl.resolve(hidden).has_overrides
    assert ctrl.last_estimated_bytes == 0


@pytest.mark.parametrize("field", ["slots", "gradients", "graphs"])
def test_growth_and_live_allocations_each_reduce_budget(field):
    base = ac.Gemma4Checkpoint(_decoder(), ac.Gemma4Budget(0, 0, 0))
    assert base.order[0] == 1
    assert base.admits(0, 100 << 30, 140 << 30) == 0
    assert base.admits(8192, 100 << 30, 140 << 30) == 6
    assert base.admits(8192, 30 << 30, 140 << 30) == 0
    costs = dict(slots=0, gradients=0, graphs=0)
    costs[field] = 70 << 30
    ctrl = ac.Gemma4Checkpoint(_decoder(), ac.Gemma4Budget(**costs))
    assert ctrl.admits(8192, 100 << 30, 140 << 30) == 0
    assert ctrl.budget.available(100, 100, 0) == 0
    total = 140 << 30
    required = (
        (total * 15 + 99) // 100
        + (8 << 30)
        + 8192 * (base.baseline_per_token + base.costs[1])
    )
    assert base.admits(8192, required, total) == 1
    assert base.admits(8192, required - 1, total) == 0
    assert base.admits(8193, required, total) == 0
    all_attention = required + 8192 * (base.costs[0] + base.costs[2])
    first_mlp = all_attention + 8192 * base.mlp_cost
    assert base.admits(8192, first_mlp - 1, total) == 3
    assert base.admits(8192, first_mlp, total) == 4


def test_dense_budget_charges_gather_only_for_vision(monkeypatch):
    decoder = _decoder()
    decoder.config.per_layer_embed_dim = 0
    decoder.config.params_dtype = torch.bfloat16
    ctrl = ac.Gemma4Checkpoint(decoder, ac.Gemma4Budget(0, 0, 0))
    assert ctrl.text_costs[1] == 4 * 4 * 2560 + 2 * 3 * (8 + 2 * 2) * 512
    assert ctrl.costs[1] == 4 * 6 * 2560 + 2 * 4 * (8 + 2 * 2) * 512
    conservative = 4 * 6 * 2560 + 2 * 4 * (8 + 2 * 2) * 256
    assert ctrl.costs[0] - conservative == 4 * 4 * (2 * 256 * 2)
    total = 140 << 30
    n = 8192
    free = (
        (total * 15 + 99) // 100
        + (8 << 30)
        + n * (ctrl.baseline_per_token + ctrl.text_costs[1] + ctrl.text_costs[0])
    )
    assert ctrl.admits(n, free, total) == 1
    assert ctrl.admits(n, free, total, vision=False) == 2
    # Exercise the cache decision without initializing a process group.
    ctrl.cp = 1
    monkeypatch.setattr(ac, "_reusable_blocks", lambda device: 0)
    hidden: Any = SimpleNamespace(is_cuda=True, device="cpu", shape=(n, 1, 2560))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free, total))
    cache = SimpleNamespace(block_masks={})
    bias = SimpleNamespace(execution_cache=cache)
    ctrl.resolve(hidden, bias)
    assert ctrl.last_retained == 2
    cache.block_masks["vision", 1024] = object()
    ctrl.resolve(hidden, bias)
    assert ctrl.last_retained == 1
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (100 << 30, total))
    plan = ctrl.resolve(hidden, bias)
    assert [s.mode for s in plan.layer_specs] == ["none"] * 3
    assert ctrl.last_retained == ctrl.last_mlp_retained == 3


def test_routed_mlp_always_replays():
    decoder = _decoder()
    decoder.config.num_moe_experts = 128
    decoder.config.moe_router_topk = 8
    decoder.config.moe_ffn_hidden_size = 2048
    decoder.config.per_layer_embed_dim = 0
    ctrl = ac.Gemma4Checkpoint(decoder, ac.Gemma4Budget(0, 0, 0))
    assert ctrl.admits(1024, 100 << 30, 140 << 30) == len(decoder.layers)


def test_only_large_idle_blocks_on_current_stream_count(monkeypatch):
    size = 128 << 20
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 5 << 30)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 2 << 30)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=42)
    )
    segment = dict(
        device=1,
        stream=42,
        segment_pool_id=(0, 0),
        blocks=[
            dict(state="inactive", size=size),
            dict(state="active_awaiting_free", size=size),
            dict(state="active_allocated", size=size),
            dict(state="inactive", size=1024),
        ],
    )
    monkeypatch.setattr(
        torch.cuda,
        "memory_snapshot",
        lambda **kw: [
            segment,
            dict(segment, stream=43),
            dict(segment, device=0),
            dict(segment, segment_pool_id=(0, 1)),
        ],
    )
    assert ac._reusable_blocks(torch.device("cuda:1")) == size


@pytest.mark.parametrize("offload", [False, True])
def test_replay_drops_only_inactive_mlp_manager(monkeypatch, offload):
    layer = SimpleNamespace()
    calls = []

    def mlp(x):
        calls.append(torch.is_grad_enabled())
        layer.mlp_norm_manager = SimpleNamespace(offload=offload, tensor=x)
        return x.sin()

    layer._forward_mlp = mlp
    ac._install_mlp_checkpoint(layer)
    monkeypatch.setattr(
        ac,
        "_checkpoint_tensor_only_call",
        lambda fn, args, kwargs: torch.utils.checkpoint.checkpoint(
            fn, *args, use_reentrant=True
        ),
    )
    x = torch.randn(4, requires_grad=True)
    layer._forward_mlp(x)
    assert (layer.mlp_norm_manager is not None) == offload
    plan = SelectiveRecomputePlan("gemma4", (LayerRecomputeSpec(mode="attn_keep"),))
    with ac.activate_gemma4_plan(plan):
        y = layer._forward_mlp(x)
    assert (layer.mlp_norm_manager is not None) == offload
    y.sum().backward()
    assert calls == [True, False, True]
    assert (layer.mlp_norm_manager is not None) == offload
    torch.testing.assert_close(x.grad, x.cos())
    calls.clear()
    x.grad = None
    with ac.activate_gemma4_plan(
        SelectiveRecomputePlan("gemma4", (LayerRecomputeSpec(mode="none"),))
    ):
        layer._forward_mlp(x).sum().backward()
    assert calls == [True]
    torch.testing.assert_close(x.grad, x.cos())


@pytest.mark.parametrize(
    "key,disabled,recursive",
    [
        ("gemma4_edge", False, False),
        ("gemma4_edge", True, True),
        ("gemma4_moe", False, False),
        ("gemma4_moe", True, True),
        ("gemma4_dense", False, True),
    ],
)
def test_guard_workaround_only_applies_to_compiled_edge_and_moe(
    monkeypatch, key, disabled, recursive
):
    pytest.importorskip("megatron.core")
    from art.megatron.training import compile as compiler

    policy = SimpleNamespace(use_recursive_dict_tags_for_guards=True)
    monkeypatch.setattr(compiler, "_DYNAMO_CONFIG", policy)
    monkeypatch.setattr(compiler, "_configure_dynamo", lambda: None)
    monkeypatch.setattr(compiler, "_supports_gemma4_fragments", lambda: True)
    monkeypatch.setattr(compiler, "sys", SimpleNamespace(version_info=(3, 12)))
    monkeypatch.setattr(torch, "__version__", "2.11.0+cu128")
    monkeypatch.setenv("ART_DISABLE_MEGATRON_COMPILE", str(int(disabled)))
    cfg = SimpleNamespace(disable_compile=False, flags=(), unconditional_flags=())
    handler = SimpleNamespace(key=key, compile_workaround_config=lambda _: cfg)
    bundle: Any = SimpleNamespace(handler=handler)
    assert (
        compiler.configure_training_compile(
            model=[], provider=None, provider_bundle=bundle
        )
        is not disabled
    )
    assert policy.use_recursive_dict_tags_for_guards is recursive


@pytest.mark.parametrize(
    "unsupported",
    [
        {},
        {"gated_linear_unit": False},
        {"use_te_activation_func": True},
        {"bias_activation_fusion": True},
        {"activation_func_clamp_value": 1.0},
        {"activation_func_tanh_clamp_scale": 2.0},
        {"glu_linear_offset": 0.5},
        {"activation_func": torch.nn.functional.gelu},
    ],
)
def test_fast_geglu_is_instance_local_and_preserves_other_activations(unsupported):
    pytest.importorskip("megatron.core")
    from megatron.core.activations import fast_gelu

    from art.megatron.training.compile import _install_fast_geglu

    config = SimpleNamespace(
        activation_func=fast_gelu,
        gated_linear_unit=True,
        use_te_activation_func=False,
        bias_activation_fusion=False,
        activation_func_clamp_value=None,
        activation_func_tanh_clamp_scale=None,
        glu_linear_offset=0.0,
    )
    vars(config).update(unsupported)
    mlp = SimpleNamespace(config=config, activation_func=config.activation_func)
    _install_fast_geglu(mlp)
    if unsupported:
        assert mlp.config is config
        assert mlp.activation_func is config.activation_func
        return
    assert mlp.config is not config
    assert not config.use_te_activation_func and mlp.config.use_te_activation_func
    activate = mlp.activation_func
    _install_fast_geglu(mlp)
    assert mlp.activation_func is activate
    x = torch.randn(4, 16, requires_grad=True)
    gate, value = x.chunk(2, dim=-1)
    actual, expected = activate(x), fast_gelu(gate) * value
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), x),
        torch.autograd.grad(expected.sum(), x),
        rtol=0,
        atol=0,
    )


def test_gemma4_unsupported_runtime_keeps_full_recompute_available(monkeypatch):
    pytest.importorskip("megatron.core")
    from art.megatron.training import compile as compiler

    monkeypatch.setattr(compiler, "_supports_gemma4_fragments", lambda: False)
    monkeypatch.setenv("ART_DISABLE_MEGATRON_COMPILE", "0")
    monkeypatch.setenv("ART_GEMMA4_SELECTIVE_AC", "0")
    cfg = SimpleNamespace(
        disable_compile=False, flags=("unused",), unconditional_flags=()
    )
    handler = SimpleNamespace(
        key="gemma4_dense", compile_workaround_config=lambda _: cfg
    )
    bundle: Any = SimpleNamespace(handler=handler)
    assert not compiler.configure_training_compile(
        model=[], provider=None, provider_bundle=bundle
    )


def test_value_norm_wraps_only_the_art_tied_value_projection(monkeypatch):
    pytest.importorskip("megatron.core")
    from megatron.core.transformer.attention import SelfAttention

    from art.megatron.training.compile import _install_gemma4_value_norm

    # Edge's shared-KV path must never be replaced by the dense path.
    def original(*args):
        return None

    attention = SimpleNamespace(get_query_key_value_tensors=original, _v_norm_eps=1e-6)
    _install_gemma4_value_norm(attention)
    assert attention.get_query_key_value_tensors is original

    def _art_gemma4_get_query_key_value_tensors(*args):
        raise AssertionError(
            "the original wrapper should run exactly one normalization"
        )

    attention.get_query_key_value_tensors = _art_gemma4_get_query_key_value_tensors
    _install_gemma4_value_norm(attention)
    installed = attention.get_query_key_value_tensors
    _install_gemma4_value_norm(attention)
    assert attention.get_query_key_value_tensors is installed
    q, k, v = [torch.randn(5, 256, requires_grad=True) for _ in range(3)]
    aux = object()
    monkeypatch.setattr(
        SelfAttention,
        "get_query_key_value_tensors",
        lambda *args, **kwargs: (q, k, v, aux),
    )
    out = installed(q)
    assert out[0] is q and out[1] is k and out[3] is aux
    expected = v / (v.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()
    torch.testing.assert_close(out[2], expected, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(out[2].sum(), v),
        torch.autograd.grad(expected.sum(), v),
        rtol=0,
        atol=0,
    )
    monkeypatch.setattr(
        SelfAttention, "get_query_key_value_tensors", lambda *args, **kwargs: (q, k)
    )
    reduced = installed(q)
    assert reduced[0] is q and reduced[1] is k and len(reduced) == 2


def test_compile_only_tensor_functions_without_graph_breaks(monkeypatch):
    from art.megatron.training.compile import _compiled

    calls = []

    def compile_fn(fn, **opts):
        calls.append(opts)
        return fn

    def tensor_fn(x):
        return x.cos()

    monkeypatch.setattr(torch, "compile", compile_fn)
    assert _compiled(tensor_fn) is tensor_fn
    assert _compiled(tensor_fn) is tensor_fn
    assert calls == [{"fullgraph": True, "dynamic": True}]


def test_scaled_norm_falls_back_for_cpu_and_trainable_weights():
    from art.megatron.training.compile import _install_frozen_norm

    norm = SimpleNamespace(
        with_scale=True,
        weight=torch.nn.Parameter(torch.ones(256)),
        forward=lambda x: x * 2,
    )
    _install_frozen_norm(norm)
    installed = norm.forward
    _install_frozen_norm(norm)
    assert installed is norm.forward
    x = torch.ones(32, 256)
    torch.testing.assert_close(norm.forward(x), x * 2)
    norm.weight.requires_grad_(False)
    torch.testing.assert_close(norm.forward(x), x * 2)


def test_vision_compaction_preserves_position_windows_and_tile_order():
    pytest.importorskip("megatron.core")
    from art.megatron.context_parallel.core_attention import _vision_key_indices

    # Two branches have the same logical positions. Keys are rank major,
    # with collective padding and a final incomplete block.
    pos = np.tile(np.arange(2048), 2)
    keys = torch.cat((torch.arange(2048, 4096), torch.tensor([-1]), torch.arange(2048)))
    queries = torch.tensor([2400, 353, -1])
    idx = _vision_key_indices(keys, queries, pos, window=64, block_size=32)
    assert idx is not None and idx.numel() < keys.numel() // 2
    assert torch.all(idx[1:] > idx[:-1])
    assert torch.equal(idx % 32, torch.arange(len(idx)) % 32)
    relevant = (
        torch.from_numpy(pos)[keys, None] - torch.tensor([352, 353])
    ).abs().amin(1) < 64
    assert torch.isin(torch.where(relevant)[0], idx).all()
    assert _vision_key_indices(keys, torch.arange(2048), pos, 64, 32) is None
    assert _vision_key_indices(keys, torch.tensor([-1]), pos, 64, 32) is None


def test_opt_in_and_no_grad_fallback(monkeypatch):
    decoder = _decoder()
    monkeypatch.delenv("ART_GEMMA4_SELECTIVE_AC", raising=False)
    ac.install_gemma4_checkpoint(decoder, edge=True)
    assert not hasattr(decoder, "_art_gemma4_checkpoint")
    monkeypatch.setenv("ART_GEMMA4_SELECTIVE_AC", "1")
    decoder.config.fp8 = True
    ac.install_gemma4_checkpoint(decoder, edge=True)
    assert not hasattr(decoder, "_art_gemma4_checkpoint")
    decoder.config.fp8 = False
    ac.install_gemma4_checkpoint(decoder, edge=True)
    ctrl = decoder._art_gemma4_checkpoint
    ac.install_gemma4_checkpoint(decoder, edge=True)
    assert decoder._art_gemma4_checkpoint is ctrl
    assert not ctrl.resolve(torch.empty(7, 1, 1)).has_overrides
    with (
        pytest.raises(ValueError),
        ac.activate_gemma4_plan(ctrl.resolve(torch.empty(4, 1, 1))),
    ):
        raise ValueError
    assert _ACTIVE_DYNAMIC_PLAN_VAR.get() is None


def test_core_dispatch_restores_original_path_and_plan(monkeypatch):
    pytest.importorskip("megatron.core")
    from megatron.core.transformer import transformer_block

    decoder = _decoder()
    decoder.training = True
    hidden = torch.zeros(2, 1, 1)
    plan = SelectiveRecomputePlan("gemma4", (LayerRecomputeSpec(mode="attn_keep"),) * 3)

    def original(block, hidden_states):
        assert _ACTIVE_DYNAMIC_PLAN_VAR.get() is None
        return hidden_states

    def selective(block, hidden_states):
        assert _ACTIVE_DYNAMIC_PLAN_VAR.get() is plan
        return hidden_states + 1

    monkeypatch.setattr(transformer_block, "checkpointed_forward", original)
    monkeypatch.setattr(ac, "_selective_checkpointed_forward", selective)
    monkeypatch.setenv("ART_GEMMA4_SELECTIVE_AC", "1")
    ac.install_gemma4_checkpoint(decoder, edge=False)
    forward: Any = transformer_block.checkpointed_forward
    # No CUDA budget. Even an installed controller must delegate unchanged.
    assert forward(decoder, hidden_states=hidden) is hidden
    decoder._art_gemma4_checkpoint = SimpleNamespace(resolve=lambda x, bias: plan)
    torch.testing.assert_close(forward(decoder, hidden), hidden + 1)
    assert _ACTIVE_DYNAMIC_PLAN_VAR.get() is None
    decoder.config.recompute_num_layers = 2
    assert forward(decoder, hidden) is hidden
    decoder.config.recompute_num_layers = 1
    decoder.training = False
    assert forward(decoder, hidden) is hidden


@pytest.mark.parametrize("dense_name", ["dense_kernel", "flex_attention"])
def test_dynamic_axes_exclude_head_geometry(dense_name):
    pytest.importorskip("megatron.core")
    from art.megatron.context_parallel.core_attention import (
        install_gemma4_attention_boundary,
    )

    class Kernel(torch.nn.Module):
        def forward(self, q, k, v, **kwargs):
            if dense_name == "flex_attention":
                assert not torch._dynamo.config.assume_static_by_default
            return q

    core = torch.nn.Identity()
    kernel = Kernel()
    setattr(core, dense_name, kernel)
    install_gemma4_attention_boundary(core)
    install_gemma4_attention_boundary(core)
    assert len(kernel._forward_pre_hooks) == 1
    for dim in (256, 512):
        q = torch.empty(1, 8, 77, dim)
        k = torch.empty(1, 2, 119, dim)
        v = torch.empty_like(k)
        table = torch.empty(1, 1, 3, 7)
        positions = torch.arange(77)
        block = SimpleNamespace(
            shape=(1, 1, 77, 119),
            as_tuple=lambda: (77, 119, table),
            mask_mod=lambda b, h, i, j: positions[i] >= j,
        )
        # Core wraps CP1 in a static-shape context. Override only inside
        # the Flex kernel, then restore even for eager Transformer layers.
        with torch._dynamo.config.patch(assume_static_by_default=True):
            kernel(q, k, v, block_mask=block, enable_gqa=True)
            assert torch._dynamo.config.assume_static_by_default
        for tensor in (q, k, v):
            assert getattr(tensor, "_dynamo_dynamic_indices") == {2}
        assert getattr(table, "_dynamo_dynamic_indices") == {2, 3}
        assert getattr(positions, "_dynamo_dynamic_indices") == {0}


@pytest.mark.parametrize(
    "window,vision", [(None, False), (512, False), (1024, False), (1024, True)]
)
def test_no_window_scalar_capture_and_backward_abi(window, vision):
    pytest.importorskip("megatron.core")
    from art.megatron.context_parallel.block_mask import _build_interval_mask_mod

    n = 1200
    pos = np.arange(n)
    spans = np.ones(n) if vision else None
    mask = _build_interval_mask_mod(
        q_abs=pos,
        k_abs=pos,
        q_enter=pos * 0,
        k_enter=pos * 0,
        k_exit=pos * 0 + 1,
        q_pos=pos,
        k_pos=pos,
        sliding_window=window,
        device=torch.device("cpu"),
        q_image=spans,
        k_image=spans,
    )
    assert all(
        cell.cell_contents is None or isinstance(cell.cell_contents, torch.Tensor)
        for cell in mask.__closure__
    )
    assert mask._art_sliding_window == window
    assert len(mask._art_interval_mask_buffers) == (
        10 if vision else 7 if window else 5
    )
    q = torch.tensor([1024, 1024, 0, 0])
    k = torch.tensor([1024 - (window or 1024), 1025 - (window or 1024), 1, 1024])
    assert mask(0, 0, q, k).tolist() == [window is None, True, vision, False]


def test_compiled_projections_do_not_trace_cp_state():
    pytest.importorskip("megatron.core")
    from torch._dynamo.testing import CompileCounter

    from art.megatron.context_parallel.core_attention import (
        install_gemma4_attention_boundary,
    )

    class Core(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dense_kernel = torch.nn.Identity()

        def forward(self, x, state):
            assert not torch.compiler.is_compiling()
            return x + state.bias

    core = Core()
    install_gemma4_attention_boundary(core)
    install_gemma4_attention_boundary(core)
    counter = CompileCounter()

    @torch.compile(backend=counter, dynamic=True)
    def layer(x, state):
        return core(x.sin(), state).cos()

    torch._dynamo.reset()
    try:
        for i, n in enumerate(
            (8192, 41980, 25193, 31119, 41786, 18540, 47274, 24730, 19139, 37499, 49668)
        ):
            x = torch.randn(n, 1, requires_grad=True)
            result = layer(
                x,
                SimpleNamespace(bias=torch.tensor(i), segments=tuple(range(i % 7 + 2))),
            )
            torch.testing.assert_close(result, (x.sin() + i).cos())
            result.sum().backward()
            torch.testing.assert_close(x.grad, -(x.sin() + i).sin() * x.cos())
            assert counter.frame_count == 2
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("first", [15, 24])
def test_selective_edge_ple_and_both_kv_owners(first, monkeypatch):
    pytest.importorskip("megatron.bridge")
    from art.megatron.model_support.handlers.gemma4_edge import _edge_decoder_forward

    # Alternate which side of each shared edge is retained. Backward runs
    # after two live forwards, so an owner lookup on the block would be stale.
    modules: list[Any] = []

    class Layer:
        def __init__(self, i):
            self.layer_number = i + 1
            owner = first - 2 + i % 2
            self.self_attention = SimpleNamespace(
                is_gemma4_sliding_layer=i % 2 == 0,
                is_kv_shared_layer=i >= first,
                store_full_length_kv=first - 2 <= i < first,
                kv_shared_layer_index=owner,
                _kv_source_ref=lambda: modules[owner].self_attention,
            )
            self.replays = 0
            ac._install_mlp_checkpoint(self)

        def _forward_mlp(self, x):
            self.replays += 1
            return x.sin()

        def __call__(self, hidden_states, per_layer_input, **kwargs):
            a = self.self_attention
            assert kwargs["rotary_pos_emb"].item() == int(a.is_gemma4_sliding_layer)
            x = hidden_states + per_layer_input
            if a.store_full_length_kv:
                a._stored_kv = (x.sin(), x.cos())
            if a.is_kv_shared_layer:
                k, v = a._kv_source_ref()._stored_kv
                x = x + k + v
            return self._forward_mlp(x), None

    def checkpoint(fn, args, kwargs):
        return torch.utils.checkpoint.checkpoint(
            fn, *args, use_reentrant=True, **kwargs
        )

    monkeypatch.setattr(ac, "_checkpoint_tensor_only_call", checkpoint)
    modules.extend(Layer(i) for i in range(first + 4))
    block = SimpleNamespace(
        layers=modules,
        training=True,
        config=_decoder().config,
        final_layernorm=lambda x: x,
    )
    plan = SelectiveRecomputePlan(
        "gemma4",
        tuple(
            LayerRecomputeSpec(
                mode="attn_keep" if i in (first - 2, first, first + 1) else "full"
            )
            for i in range(len(modules))
        ),
    )
    ple = torch.randn(2, 1, 3, len(modules), 2, dtype=torch.float64, requires_grad=True)

    def run():
        outputs = [
            _edge_decoder_forward(
                block,
                torch.zeros(3, 1, 2, dtype=ple.dtype),
                ((torch.tensor(1), torch.tensor(0)), p),
            )
            for p in ple
        ]
        assert all(m.self_attention._stored_kv is None for m in modules[:first])
        loss = torch.stack(outputs).square().sum()
        loss.backward()
        assert ple.grad is not None
        return loss.detach(), ple.grad.clone()

    reference = run()
    ple.grad = None
    block._art_gemma4_checkpoint = SimpleNamespace(resolve=lambda _: plan)
    actual = run()
    torch.testing.assert_close(actual, reference, atol=1e-14, rtol=1e-14)
    assert all(m.replays == 8 for m in modules)
