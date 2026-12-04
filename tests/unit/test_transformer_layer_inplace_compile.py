"""Unit tests for in-place TransformerLayer compilation and recompute dispatch."""

from __future__ import annotations

from collections.abc import Sequence
from types import MethodType, SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402
from torch._dynamo.eval_frame import OptimizedModule  # noqa: E402
from torch._dynamo.testing import CompileCounter  # noqa: E402
import torch.utils.checkpoint as torch_ckpt  # noqa: E402

from art.megatron.training import compile as compile_module  # noqa: E402


class _FakeTransformerLayer(nn.Module):
    def __init__(self, hidden_size: int = 8, layer_number: int = 1) -> None:
        super().__init__()
        self.layer_number = layer_number
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.calls: list[dict[str, Any]] = []

    @torch.compiler.disable
    def _record_call(
        self,
        *,
        attention_bias: Any,
        padding_mask: Any,
        context: Any,
        context_mask: Any,
        input_ids: Any,
        grad_enabled: bool,
    ) -> None:
        self.calls.append(
            {
                "attention_bias": attention_bias,
                "padding_mask": padding_mask,
                "context": context,
                "context_mask": context_mask,
                "input_ids": input_ids,
                "grad_enabled": grad_enabled,
            }
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        context: torch.Tensor | None = None,
        context_mask: torch.Tensor | None = None,
        rotary_pos_emb: Any = None,
        attention_bias: Any = None,
        inference_context: Any = None,
        packed_seq_params: Any = None,
        padding_mask: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
        **_: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        del attention_mask, rotary_pos_emb, inference_context, packed_seq_params
        self._record_call(
            attention_bias=attention_bias,
            padding_mask=padding_mask,
            context=context,
            context_mask=context_mask,
            input_ids=input_ids,
            grad_enabled=torch.is_grad_enabled(),
        )
        return self.proj(hidden_states), context


class _FakeDecoder(nn.Module):
    def __init__(self, layers: Sequence[nn.Module], hidden_size: int = 8) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.final_norm = nn.LayerNorm(hidden_size)


class _FakeChunk(nn.Module):
    def __init__(self, layers: Sequence[nn.Module], hidden_size: int = 8) -> None:
        super().__init__()
        self.decoder = _FakeDecoder(layers, hidden_size=hidden_size)


def _mcore_style_checkpointed_forward(
    decoder: _FakeDecoder,
    *,
    layer_type: type[nn.Module],
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    context: torch.Tensor | None = None,
    context_mask: torch.Tensor | None = None,
    rotary_pos_emb: Any = None,
    attention_bias: Any = None,
    packed_seq_params: Any = None,
    padding_mask: torch.Tensor | None = None,
    input_ids: torch.Tensor | None = None,
    use_reentrant: bool = False,
) -> torch.Tensor:
    """Faithful replica of megatron-core 0.20.1 `recompute.checkpointed_forward` dispatch."""
    for layer in decoder.layers:

        def _custom_forward(
            h: torch.Tensor,
            attn_mask: torch.Tensor | None,
            ctx: torch.Tensor | None,
            ctx_mask: torch.Tensor | None,
            rope: Any,
            pad_mask: torch.Tensor | None,
            tok_ids: torch.Tensor | None,
            _layer: nn.Module = layer,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            # Mirrors megatron/core/recompute.py:131-161: dispatches on
            # `isinstance(layer, TransformerLayer)`. Any OptimizedModule wrapper
            # silently falls into the MambaLayer `else` branch and drops
            # `attention_bias`, `padding_mask`, `context`, `context_mask`, and `input_ids`.
            if isinstance(_layer, layer_type):
                return _layer(
                    hidden_states=h,
                    attention_mask=attn_mask,
                    context=ctx,
                    context_mask=ctx_mask,
                    rotary_pos_emb=rope,
                    attention_bias=attention_bias,
                    inference_context=None,
                    packed_seq_params=packed_seq_params,
                    padding_mask=pad_mask,
                    input_ids=tok_ids,
                )
            output = _layer(
                hidden_states=h,
                attention_mask=attn_mask,
                inference_context=None,
                packed_seq_params=packed_seq_params,
            )
            if isinstance(output, tuple):
                return output[0], output[1]
            return output, ctx

        hidden_states, context = torch_ckpt.checkpoint(
            _custom_forward,
            hidden_states,
            attention_mask,
            context,
            context_mask,
            rotary_pos_emb,
            padding_mask,
            input_ids,
            use_reentrant=use_reentrant,
        )
    return hidden_states


def test_compile_transformer_layers_compiles_in_place_and_preserves_isinstance() -> (
    None
):
    torch._dynamo.reset()
    counter = CompileCounter()
    orig_layers = [_FakeTransformerLayer(8, layer_number=i + 1) for i in range(2)]
    chunk = _FakeChunk(orig_layers, hidden_size=8)

    try:
        with torch._dynamo.config.patch(
            assume_static_by_default=False,
            force_parameter_static_shapes=False,
        ):
            compile_module._compile_transformer_layers(
                chunk,
                layer_type=_FakeTransformerLayer,
                backend=counter,
            )

            for idx, (layer, original) in enumerate(
                zip(chunk.decoder.layers, orig_layers, strict=True)
            ):
                assert layer is original, f"layer {idx} must be compiled in place"
                assert isinstance(layer, _FakeTransformerLayer)
                assert not isinstance(layer, OptimizedModule)
                assert getattr(layer, "_compiled_call_impl", None) is not None

            assert (
                getattr(chunk.decoder.final_norm, "_compiled_call_impl", None) is None
            )
            param_names = [name for name, _ in chunk.named_parameters()]
            assert all("_orig_mod" not in name for name in param_names)

            # Varying sequence lengths share the compiled graph with zero recompiles.
            frames_after_first: int | None = None
            for seq_len in (4, 7, 11):
                bias = SimpleNamespace(tag=f"step-{seq_len}")
                x = torch.randn(seq_len, 1, 8, requires_grad=True)
                y = x
                for layer in chunk.decoder.layers:
                    y, _ = layer(y, attention_bias=bias)
                y.sum().backward()
                assert x.grad is not None
                if frames_after_first is None:
                    frames_after_first = counter.frame_count
                    assert frames_after_first >= 1
                else:
                    assert counter.frame_count == frames_after_first

            for layer in orig_layers:
                assert [c["attention_bias"].tag for c in layer.calls] == [
                    "step-4",
                    "step-7",
                    "step-11",
                ]
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_compile_transformer_layers_recompute_preserves_attention_bias_and_hooks(
    use_reentrant: bool,
) -> None:
    torch._dynamo.reset()
    try:
        with torch._dynamo.config.patch(
            assume_static_by_default=False,
            force_parameter_static_shapes=False,
        ):
            # 1. Contrast check: replacing a layer with torch.compile(layer) produces an
            # OptimizedModule where isinstance(..., TransformerLayer) is False, so full
            # recompute silently drops attention_bias / padding_mask / context.
            broken_layer = _FakeTransformerLayer(8, layer_number=1)
            broken_decoder = _FakeDecoder(
                [torch.compile(broken_layer, backend="eager")], hidden_size=8
            )
            assert not isinstance(broken_decoder.layers[0], _FakeTransformerLayer)
            assert isinstance(broken_decoder.layers[0], OptimizedModule)
            bias_sentinel = SimpleNamespace(name="prefix-tree-cp-state")
            pad_mask = torch.ones(1, 5, dtype=torch.bool)
            ctx_tensor = torch.randn(2, 1, 8)
            ctx_mask = torch.ones(1, 2, dtype=torch.bool)
            tok_ids = torch.arange(5).view(1, 5)

            x_broken = torch.randn(5, 1, 8, requires_grad=True)
            out_broken = _mcore_style_checkpointed_forward(
                broken_decoder,
                layer_type=_FakeTransformerLayer,
                hidden_states=x_broken,
                context=ctx_tensor,
                context_mask=ctx_mask,
                attention_bias=bias_sentinel,
                padding_mask=pad_mask,
                input_ids=tok_ids,
                use_reentrant=use_reentrant,
            )
            out_broken.sum().backward()
            assert len(broken_layer.calls) == 2  # forward + backward recompute
            assert all(call["attention_bias"] is None for call in broken_layer.calls)
            assert all(call["padding_mask"] is None for call in broken_layer.calls)

            # 2. Fixed path: in-place compilation keeps isinstance == True and preserves
            # all kwargs across forward, backward recompute, and post-compile hooks.
            counter = CompileCounter()
            layers = [_FakeTransformerLayer(8, layer_number=i + 1) for i in range(2)]
            chunk = _FakeChunk(layers, hidden_size=8)
            compile_module._compile_transformer_layers(
                chunk,
                layer_type=_FakeTransformerLayer,
                backend=counter,
            )

            pre_hook_biases: list[Any] = []

            @torch.compiler.disable
            def _pre_hook(
                _mod: nn.Module, _args: tuple[Any, ...], kwargs: dict[str, Any]
            ) -> None:
                pre_hook_biases.append(kwargs.get("attention_bias"))

            handles = [
                layer.register_forward_pre_hook(_pre_hook, with_kwargs=True)
                for layer in chunk.decoder.layers
            ]
            try:
                x_fixed = torch.randn(5, 1, 8, requires_grad=True)
                out_fixed = _mcore_style_checkpointed_forward(
                    chunk.decoder,
                    layer_type=_FakeTransformerLayer,
                    hidden_states=x_fixed,
                    context=ctx_tensor,
                    context_mask=ctx_mask,
                    attention_bias=bias_sentinel,
                    padding_mask=pad_mask,
                    input_ids=tok_ids,
                    use_reentrant=use_reentrant,
                )
                assert [len(layer.calls) for layer in layers] == [1, 1]
                out_fixed.sum().backward()
            finally:
                for handle in handles:
                    handle.remove()

            assert x_fixed.grad is not None
            assert counter.frame_count >= 1
            for layer in layers:
                assert len(layer.calls) == 2, "expected forward + backward recompute"
                if use_reentrant:
                    assert [c["grad_enabled"] for c in layer.calls] == [False, True]
                for call in layer.calls:
                    assert call["attention_bias"] is bias_sentinel
                    assert call["padding_mask"] is not None
                    assert torch.equal(call["padding_mask"], pad_mask)
                    assert call["context"] is not None
                    assert torch.equal(call["context"], ctx_tensor)
                    assert call["context_mask"] is not None
                    assert torch.equal(call["context_mask"], ctx_mask)
                    assert call["input_ids"] is not None
                    assert torch.equal(call["input_ids"], tok_ids)
            assert len(pre_hook_biases) == 4  # 2 layers x (forward + recompute)
            assert all(b is bias_sentinel for b in pre_hook_biases)
    finally:
        torch._dynamo.reset()


def test_compile_transformer_layers_is_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch._dynamo.reset()
    compile_calls: list[Any] = []
    real_torch_compile = torch.compile

    def _tracking_compile(fn: Any, *args: Any, **kwargs: Any) -> Any:
        compile_calls.append(fn)
        return real_torch_compile(fn, *args, **kwargs)

    monkeypatch.setattr(torch, "compile", _tracking_compile)

    plain_layer = _FakeTransformerLayer(8, layer_number=1)
    gdn_layer = _FakeTransformerLayer(8, layer_number=2)
    setattr(gdn_layer, "_art_gdn_island_physical_forward", gdn_layer.forward)
    setattr(
        gdn_layer,
        "forward",
        MethodType(
            lambda self, *a, **k: self._art_gdn_island_physical_forward(*a, **k),
            gdn_layer,
        ),
    )
    chunk = _FakeChunk([plain_layer, gdn_layer], hidden_size=8)

    try:
        compile_module._compile_transformer_layers(
            chunk,
            layer_type=_FakeTransformerLayer,
            backend="eager",
        )
        assert len(compile_calls) == 2
        first_compiled_call_impl = plain_layer._compiled_call_impl
        first_compiled_physical = getattr(gdn_layer, "_art_gdn_island_physical_forward")
        assert first_compiled_call_impl is not None
        assert getattr(gdn_layer, "_compiled_call_impl", None) is None

        # Second call must be a complete no-op for both plain and GDN-island layers.
        compile_module._compile_transformer_layers(
            chunk,
            layer_type=_FakeTransformerLayer,
            backend="eager",
        )
        assert len(compile_calls) == 2
        assert plain_layer._compiled_call_impl is first_compiled_call_impl
        assert (
            getattr(gdn_layer, "_art_gdn_island_physical_forward")
            is first_compiled_physical
        )
        assert getattr(gdn_layer, "_compiled_call_impl", None) is None
    finally:
        torch._dynamo.reset()


def test_compile_transformer_layers_preserves_gdn_island_path() -> None:
    torch._dynamo.reset()
    counter = CompileCounter()
    gdn_layer = _FakeTransformerLayer(8, layer_number=1)
    wrapper_events: list[Any] = []

    setattr(gdn_layer, "_art_gdn_island_physical_forward", gdn_layer.forward)

    def _gdn_island_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        wrapper_events.append(kwargs.get("attention_bias"))
        return self._art_gdn_island_physical_forward(*args, **kwargs)

    setattr(gdn_layer, "forward", MethodType(_gdn_island_forward, gdn_layer))
    chunk = _FakeChunk([gdn_layer], hidden_size=8)

    try:
        compile_module._compile_transformer_layers(
            chunk,
            layer_type=_FakeTransformerLayer,
            backend=counter,
        )
        assert chunk.decoder.layers[0] is gdn_layer
        assert isinstance(chunk.decoder.layers[0], _FakeTransformerLayer)
        assert getattr(gdn_layer, "_compiled_call_impl", None) is None
        assert (
            getattr(
                getattr(gdn_layer, "_art_gdn_island_physical_forward"),
                "_torchdynamo_orig_callable",
                None,
            )
            is not None
        )

        sentinel = SimpleNamespace(kind="gdn-state")
        x = torch.randn(4, 1, 8, requires_grad=True)
        out, _ = gdn_layer(x, attention_bias=sentinel)
        out.sum().backward()
        assert x.grad is not None
        assert counter.frame_count >= 1
        assert wrapper_events == [sentinel]
        assert len(gdn_layer.calls) == 1
        assert gdn_layer.calls[0]["attention_bias"] is sentinel
    finally:
        torch._dynamo.reset()


def test_compile_transformer_layers_with_real_megatron_recompute_checkpointed_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end verification against real megatron-core 0.20.1 `recompute.checkpointed_forward`."""
    recompute = pytest.importorskip("megatron.core.recompute")
    from megatron.core import tensor_parallel
    from megatron.core.transformer.transformer_block import TransformerBlock
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.core.transformer.transformer_layer import TransformerLayer

    torch._dynamo.reset()

    class _RealSubclassLayer(TransformerLayer):
        def __init__(self, hidden_size: int, layer_number: int) -> None:
            nn.Module.__init__(self)
            self.layer_number = layer_number
            self.mlp = None
            self.proj = nn.Linear(hidden_size, hidden_size)
            self.calls: list[dict[str, Any]] = []

        @torch.compiler.disable
        def _record(
            self,
            *,
            attention_bias: Any,
            padding_mask: Any,
            grad_enabled: bool,
        ) -> None:
            self.calls.append(
                {
                    "attention_bias": attention_bias,
                    "padding_mask": padding_mask,
                    "grad_enabled": grad_enabled,
                }
            )

        def forward(  # type: ignore[override]
            self,
            hidden_states: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            context: torch.Tensor | None = None,
            context_mask: torch.Tensor | None = None,
            rotary_pos_emb: Any = None,
            attention_bias: Any = None,
            inference_context: Any = None,
            packed_seq_params: Any = None,
            padding_mask: torch.Tensor | None = None,
            **_: Any,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            del attention_mask, context_mask, rotary_pos_emb
            del inference_context, packed_seq_params
            self._record(
                attention_bias=attention_bias,
                padding_mask=padding_mask,
                grad_enabled=torch.is_grad_enabled(),
            )
            return self.proj(hidden_states), context

    def _cpu_checkpoint(fn: Any, _distribute: bool, *args: Any) -> Any:
        return torch_ckpt.checkpoint(fn, *args, use_reentrant=True)

    monkeypatch.setattr(tensor_parallel, "checkpoint", _cpu_checkpoint)
    if getattr(recompute, "checkpoint", None) is not None:
        monkeypatch.setattr(recompute, "checkpoint", _cpu_checkpoint)

    def _make_block(layers: Sequence[nn.Module]) -> Any:
        block = TransformerBlock.__new__(TransformerBlock)
        nn.Module.__init__(block)
        block.config = TransformerConfig(
            num_layers=len(layers),
            hidden_size=8,
            num_attention_heads=2,
            recompute_granularity="full",
            recompute_method="uniform",
            recompute_num_layers=1,
        )
        block.pg_collection = SimpleNamespace(tp=None)
        block.num_layers_per_pipeline_rank = len(layers)
        block.layers = nn.ModuleList(layers)
        return block

    sentinel_bias = SimpleNamespace(tag="real-mcore-cp-state")
    padding_mask = torch.ones(1, 6, dtype=torch.bool)

    try:
        with torch._dynamo.config.patch(
            assume_static_by_default=False,
            force_parameter_static_shapes=False,
        ):
            # 1. Prove OptimizedModule triggers the silent stripping bug in real mcore.
            raw_layer = _RealSubclassLayer(8, layer_number=1)
            broken_block = _make_block([torch.compile(raw_layer, backend="eager")])
            assert not isinstance(broken_block.layers[0], TransformerLayer)
            x_broken = torch.randn(6, 1, 8, requires_grad=True)
            out_broken = recompute.checkpointed_forward(
                broken_block,
                hidden_states=x_broken,
                attention_mask=None,
                context=None,
                context_mask=None,
                rotary_pos_emb=None,
                attention_bias=sentinel_bias,
                packed_seq_params=None,
                use_inner_quantization_context=False,
                padding_mask=padding_mask,
            )
            out_broken.sum().backward()
            assert len(raw_layer.calls) == 2
            assert all(call["attention_bias"] is None for call in raw_layer.calls)

            # 2. Prove _compile_transformer_layers keeps isinstance == True and
            # preserves attention_bias + padding_mask across forward & recompute.
            counter = CompileCounter()
            layers = [_RealSubclassLayer(8, layer_number=i + 1) for i in range(2)]
            block = _make_block(layers)
            compile_module._compile_transformer_layers(block, backend=counter)

            for layer, orig in zip(block.layers, layers, strict=True):
                assert layer is orig
                assert isinstance(layer, TransformerLayer)
                assert getattr(layer, "_compiled_call_impl", None) is not None

            x = torch.randn(6, 1, 8, requires_grad=True)
            out = recompute.checkpointed_forward(
                block,
                hidden_states=x,
                attention_mask=None,
                context=None,
                context_mask=None,
                rotary_pos_emb=None,
                attention_bias=sentinel_bias,
                packed_seq_params=None,
                use_inner_quantization_context=False,
                padding_mask=padding_mask,
            )
            assert [len(layer.calls) for layer in layers] == [1, 1]
            out.sum().backward()
            assert x.grad is not None
            assert counter.frame_count >= 1
            for layer in layers:
                assert len(layer.calls) == 2
                assert [c["grad_enabled"] for c in layer.calls] == [False, True]
                for call in layer.calls:
                    assert call["attention_bias"] is sentinel_bias
                    assert call["padding_mask"] is not None
                    assert torch.equal(call["padding_mask"], padding_mask)
    finally:
        torch._dynamo.reset()
