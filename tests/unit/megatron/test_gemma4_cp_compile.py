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
    hidden: Any = SimpleNamespace(is_cuda=True, device="cpu", shape=(8192, 1, 2560))
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda device: (90 << 30, 140 << 30)
    )
    monkeypatch.setattr(
        parallel_state, "get_tensor_and_context_parallel_group", lambda: "cp"
    )

    def reduce(limit, op, group):
        assert group == "cp" and op == dist.ReduceOp.MIN and limit.item() == 3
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
    assert base.admits(8192, 100 << 30, 140 << 30) == 3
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


def test_opt_in_and_no_grad_fallback(monkeypatch):
    decoder = _decoder()
    monkeypatch.delenv("ART_GEMMA4_SELECTIVE_AC", raising=False)
    ac.install_gemma4_checkpoint(decoder, edge=True, compile_mlp=False)
    assert not hasattr(decoder, "_art_gemma4_checkpoint")
    monkeypatch.setenv("ART_GEMMA4_SELECTIVE_AC", "1")
    decoder.config.fp8 = True
    ac.install_gemma4_checkpoint(decoder, edge=True, compile_mlp=False)
    assert not hasattr(decoder, "_art_gemma4_checkpoint")
    decoder.config.fp8 = False
    ac.install_gemma4_checkpoint(decoder, edge=True, compile_mlp=False)
    ctrl = decoder._art_gemma4_checkpoint
    ac.install_gemma4_checkpoint(decoder, edge=True, compile_mlp=False)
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
    ac.install_gemma4_checkpoint(decoder, edge=False, compile_mlp=False)
    forward: Any = transformer_block.checkpointed_forward
    # No CUDA budget. Even an installed controller must delegate unchanged.
    assert forward(decoder, hidden_states=hidden) is hidden
    decoder._art_gemma4_checkpoint = SimpleNamespace(resolve=lambda x: plan)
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
        kernel(q, k, v, block_mask=block, enable_gqa=True)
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
            ac._install_mlp_checkpoint(self, False)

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
