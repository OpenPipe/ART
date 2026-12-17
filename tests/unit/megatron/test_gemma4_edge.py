from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("megatron.bridge")

import torch
from transformers import Gemma4Config, Gemma4TextConfig

from art.megatron.model_support.handlers import gemma4_edge as edge
from art.megatron.model_support.handlers.gemma4 import (
    ensure_gemma4_text_only_bridge_registered,
)
from art.megatron.model_support.registry import get_model_support_spec
from art.megatron.provider import prepare_provider_bundle


@pytest.mark.parametrize(
    ("name", "layers", "period", "shared", "groups"),
    [
        ("E2B", 35, 5, 20, 1),
        ("E4B", 42, 6, 18, 2),
    ],
)
def test_edge_bundle_after_core_registration(
    tmp_path, name, layers, period, shared, groups
):
    from megatron.bridge import AutoBridge
    from megatron.bridge.models.gemma.gemma4_provider import Gemma4DenseProvider
    from megatron.bridge.models.gemma.modeling_gemma4 import (
        _gemma4_dense_ffn_hidden_size,
    )

    ensure_gemma4_text_only_bridge_registered()
    text = Gemma4TextConfig(
        num_hidden_layers=layers,
        layer_types=[
            "full_attention" if (i + 1) % period == 0 else "sliding_attention"
            for i in range(layers)
        ],
        num_key_value_heads=groups,
        num_kv_shared_layers=shared,
        use_double_wide_mlp=name == "E2B",
        final_logit_softcapping=30.0,
    )
    config = Gemma4Config(
        text_config=text, architectures=["Gemma4ForConditionalGeneration"]
    )
    config.save_pretrained(tmp_path)
    core_type = type(AutoBridge.from_hf_config(config)._model_bridge)
    for suffix in ("", "-it"):
        assert (
            get_model_support_spec(f"google/gemma-4-{name}{suffix}").key
            == "gemma4_edge"
        )
    bundle = prepare_provider_bundle(
        str(tmp_path), load_weights=False, model_support_key="gemma4_edge"
    )
    assert type(AutoBridge.from_hf_config(config)._model_bridge) is core_type
    assert isinstance(bundle.provider, Gemma4DenseProvider)
    p = bundle.provider
    assert (p.num_query_groups, p.num_global_query_groups) == (groups, groups)
    assert p.art_flex_head_dims_by_window == {512: 256, None: 512}
    assert (
        p.sliding_window_rope_base,
        p.full_attention_rope_base,
        p.full_attention_rope_partial_factor,
    ) == (10000, 1000000, 0.25)
    registry = bundle.bridge._model_bridge.mapping_registry()
    for i in range(layers):
        mapping = registry.megatron_to_hf_lookup(
            f"decoder.layers.{i}.self_attention.linear_qkv.weight"
        )
        assert set(mapping.hf_param) == (
            {"q"} if i >= layers - shared else {"q", "k", "v"}
        )
        assert (
            mapping.hf_param["q"]
            == f"model.language_model.layers.{i}.self_attn.q_proj.weight"
        )
        expected = 2 if i >= layers - shared and name == "E2B" else 1
        assert (
            _gemma4_dense_ffn_hidden_size(p, i + 1) == expected * text.intermediate_size
        )
    assert (
        registry.megatron_to_hf_lookup("per_layer_embedding.weight").hf_param
        == "model.language_model.embed_tokens_per_layer.weight"
    )
    assert registry.megatron_to_hf_lookup("vision_tower.weight") is None


def test_identity_adapter_respects_tied_unembedding_target():
    model = torch.nn.Module()
    model.embed_tokens = torch.nn.Embedding(10, 4)
    model.lm_head = torch.nn.Linear(4, 10, bias=False)
    model.lm_head.weight = model.embed_tokens.weight
    select = edge.GEMMA4_EDGE_HANDLER.identity_lora_target_parameters
    assert select(model, target_modules=["q_proj"]) == []
    assert select(model, target_modules=["lm_head"]) == ["lm_head.weight"]


def test_ple_placeholder_inside_vocab():
    config = SimpleNamespace(
        art_image_token_id=258880, art_pad_token_id=0, per_layer_embed_vocab_size=262144
    )
    ids = torch.tensor([[258879, 258880, 262143, 262144]])
    assert edge._ple_ids(config, ids).tolist() == [[258879, 0, 262143, 0]]


@pytest.mark.parametrize(
    ("sequence", "disabled", "gather", "expected"),
    [
        (False, False, True, ["copy", "gather"]),
        (True, False, False, ["sequence"]),
        (False, True, False, []),
    ],
)
def test_pre_softcap_tp(monkeypatch, sequence, disabled, gather, expected):
    calls = []
    for op, event in (
        ("gather_from_sequence_parallel_region", "sequence"),
        ("copy_to_tensor_model_parallel_region", "copy"),
        ("gather_from_tensor_model_parallel_region", "gather"),
    ):

        def collective(x, group, _event=event):
            calls.append(_event)
            return x

        monkeypatch.setattr(edge, op, collective)
    head = SimpleNamespace(
        _edge_raw_forward=lambda x, **kwargs: (x, None),
        config=SimpleNamespace(final_logit_softcapping=30.0),
        tp_group=SimpleNamespace(size=lambda: 2),
        sequence_parallel=sequence,
        disable_grad_reduce=disabled,
        gather_output=not gather,
        lm_head_lora=lambda x: x * 0.25,
    )
    x = torch.tensor([-120.0, -30.0, 30.0, 120.0], requires_grad=True)
    y, bias = edge._edge_output_forward(head, x, runtime_gather_output=gather)
    assert calls == expected and bias is None
    reference = 30 * torch.tanh(x * 1.25 / 30)
    torch.testing.assert_close(y, reference)
    torch.testing.assert_close(
        torch.autograd.grad(y.sum(), x)[0], torch.autograd.grad(reference.sum(), x)[0]
    )


@pytest.mark.parametrize(("layers", "period", "first"), [(42, 6, 24), (35, 5, 15)])
def test_shared_kv_recompute_multiple_live_graphs(layers, period, first):
    # Isolate cross-checkpoint edges: only consumers use the source tensors.
    weights = torch.randn(2, 2, dtype=torch.float64, requires_grad=True)
    modules: list[Any] = []

    class Layer:
        def __init__(self, i):
            self.layer_number = i + 1
            self.index = first - 2 + int((i + 1) % period == 0)
            self.self_attention = SimpleNamespace(
                is_kv_shared_layer=i >= first,
                store_full_length_kv=i in (first - 2, first - 1),
                kv_shared_layer_index=self.index,
                _kv_source_ref=lambda: modules[self.index].self_attention,
            )

        def __call__(self, hidden_states, per_layer_input, **kwargs):
            attn = self.self_attention
            if attn.store_full_length_kv:
                attn._stored_kv = tuple(
                    weights[self.index - first + 2].sin() * per_layer_input.squeeze()
                )
            if attn.is_kv_shared_layer:
                k, v = attn._kv_source_ref()._stored_kv
                hidden_states = hidden_states + k + 2 * v
            return hidden_states, None

    modules.extend(Layer(i) for i in range(layers))
    block = SimpleNamespace(
        layers=modules,
        training=True,
        config=SimpleNamespace(recompute_granularity="full"),
        final_layernorm=lambda x: x,
    )
    inputs = torch.randn(2, 1, 1, layers, 1, dtype=torch.float64)
    outputs = [
        edge._edge_decoder_forward(
            block,
            torch.zeros((), dtype=torch.float64),
            ((torch.empty(0), torch.empty(0)), ple),
        )
        for ple in inputs
    ]
    assert all(m.self_attention._stored_kv is None for m in modules[:first])
    counts = torch.tensor(
        [layers - first - (layers - first) // period, (layers - first) // period]
    )
    reference = (
        (weights.sin() @ weights.new_tensor([1.0, 2.0]))
        * counts
        * inputs[:, 0, 0, first - 2 : first, 0].sum(0)
    )
    sum(outputs).backward()
    torch.testing.assert_close(
        weights.grad, torch.autograd.grad(reference.sum(), weights)[0]
    )
