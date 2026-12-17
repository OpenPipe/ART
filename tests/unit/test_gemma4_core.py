"""Gemma 4 text-only Bridge, LoRA and replay contracts."""

import json
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("megatron.core")
from megatron.bridge.models.gemma.modeling_gemma4 import (
    Gemma4OutputLayer,
    Gemma4TopKRouter,
    Gemma4TransformerLayer,
)

from art.megatron import lora, routed_experts
from art.megatron.model_support.handlers import gemma4
from art.megatron.model_support.registry import (
    GEMMA4_DENSE_SPEC,
    GEMMA4_MOE_SPEC,
    get_model_support_spec,
)
from art.megatron.weights import lora_publish

MOE = gemma4.GEMMA4_MOE_HANDLER
DENSE = gemma4.GEMMA4_DENSE_HANDLER
LAYOUT = lora.LoraLayout(expert="shared_outer")
PREFIX = "base_model.model.model.layers.0.mlp.experts"


@pytest.fixture(autouse=True)
def local_parallel_state(monkeypatch):
    for name in (
        "get_expert_model_parallel_rank",
        "get_expert_data_parallel_rank",
        "get_data_parallel_rank",
    ):
        monkeypatch.setattr(lora.ps, name, lambda **_: 0)
    monkeypatch.setattr(lora.ps, "get_tensor_model_parallel_world_size", lambda: 1)


def test_unified_bridge_and_defaults():
    from megatron.bridge.models.conversion.model_bridge import get_model_bridge
    from transformers import Gemma4UnifiedConfig

    for suffix in ("", "-it"):
        assert (
            get_model_support_spec(f"google/gemma-4-12B{suffix}") is GEMMA4_DENSE_SPEC
        )
    assert MOE.default_lora_layout() == lora.LoraLayout()
    assert "lm_head" not in GEMMA4_DENSE_SPEC.default_target_modules
    assert GEMMA4_MOE_SPEC.default_target_modules == (
        *GEMMA4_DENSE_SPEC.default_target_modules,
        "experts",
    )
    gemma4.ensure_gemma4_text_only_bridge_registered()
    config = Gemma4UnifiedConfig(
        text_config=dict(
            num_hidden_layers=48,
            hidden_size=3840,
            intermediate_size=15360,
            num_attention_heads=16,
            num_key_value_heads=8,
            num_global_key_value_heads=1,
            attention_k_eq_v=True,
            layer_types=(["sliding_attention"] * 5 + ["full_attention"]) * 8,
        )
    )
    bridge = get_model_bridge("Gemma4UnifiedForConditionalGeneration", hf_config=config)
    provider = bridge.provider_bridge(SimpleNamespace(config=config))
    assert provider.num_global_key_value_heads == 1
    assert provider.num_query_groups == 8
    assert provider.num_moe_experts is None
    assert provider.num_layers == 48


class _Projection(torch.nn.Module):
    def forward(self, x, weight=None, runtime_gather_output=None):
        return x @ (self.weight if weight is None else weight).T, None


class _Head(Gemma4OutputLayer, _Projection):
    def __init__(self, weight=None, group=None):
        super().__init__()
        self.weight = weight
        self.config = SimpleNamespace(final_logit_softcapping=30.0)
        self.tp_group = group
        self.sequence_parallel = False
        self.gather_output = False


@pytest.mark.parametrize("handler", [DENSE, MOE])
@pytest.mark.parametrize("tied", [True, False])
def test_lm_head_before_softcap(handler, tied):
    model: Any = torch.nn.Module()
    weight = torch.tensor([[30.0, -4.0], [-30.0, 3.0]])
    model.output_layer = head = _Head(None if tied else weight)
    model.shared_embedding_or_output_weight = lambda: weight
    x = torch.tensor([[1.0, 0.0], [-2.0, 1.0]], requires_grad=True)
    base = head(x, weight=weight)[0]
    handler.apply_lora_adapters(
        [model], None, target_modules=["q_proj"], rank=1, alpha=1
    )
    assert not hasattr(head, "lm_head_lora")
    handler.apply_lora_adapters(
        [model], None, target_modules=["lm_head"], rank=1, alpha=1
    )
    adapter = head.lm_head_lora
    assert adapter.adapter_model_prefix == "base_model.model.lm_head"
    assert "output_layer.weight" in handler.build_adapter_weights_by_base([model])
    assert not weight.requires_grad
    with torch.no_grad():
        adapter.A_T.fill_(2)
        adapter.B_T.copy_(torch.tensor([[6.0, -7.0]]))
    logits, bias = head(x, weight=weight)
    assert bias is None
    expected = 30 * torch.tanh((x @ weight.T + x @ adapter.A_T @ adapter.B_T) / 30)
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)
    args = (x, adapter.A_T, adapter.B_T)
    actual_grads = torch.autograd.grad(logits.sum(), args)
    expected_grads = torch.autograd.grad(expected.sum(), args)
    torch.testing.assert_close(actual_grads, expected_grads, rtol=0, atol=0)
    with lora.use_lora_slot(lora.LoRASlotRef("lora", None)):
        assert torch.equal(head(x, weight=weight)[0], base)


def _selective_worker(rank, rendezvous):
    import torch.distributed as dist
    from trainer_rank_test_support import process_group

    from art.megatron.selective_lm_head import LmHeadTokenSelection, _select_output_rows

    with process_group(rank, rendezvous), pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
        patch.setattr(lora.ps, "get_expert_model_parallel_rank", lambda: 0)
        patch.setattr(
            lora.ps, "get_tensor_model_parallel_group", lambda **_: dist.group.WORLD
        )
        head = _Head(torch.zeros(1, 1), dist.group.WORLD)
        gemma4._apply_gemma4_lm_head_lora(
            [SimpleNamespace(output_layer=head)], rank=1, alpha=1, lora_layout=None
        )
        with torch.no_grad():
            head.lm_head_lora.A_T.fill_(1)
            head.lm_head_lora.B_T.fill_(rank + 1)
        x = torch.ones(2, 1, 1, requires_grad=True)
        gathered = head(x, runtime_gather_output=True)[0]
        torch.testing.assert_close(
            gathered, 30 * (torch.tensor([1.0, 2.0]).expand(2, 1, 2) / 30).tanh()
        )
        head.sequence_parallel = True
        selection = LmHeadTokenSelection.from_labels(torch.tensor([[0, -100, -100, 1]]))
        with _select_output_rows(head, selection):
            head(x)[0].sum().backward()
        slopes = torch.tensor([1.0, 2.0])
        expected = (slopes * (1 - (slopes / 30).tanh().square())).sum()
        grad = torch.zeros_like(x)
        grad[rank] = expected
        torch.testing.assert_close(x.grad, grad)


def test_selective_projection_reduces_once(tmp_path):
    from trainer_rank_test_support import spawn_and_join

    spawn_and_join(
        _selective_worker,
        ((tmp_path / "gloo").as_uri(),),
        timeout=120,
        failure="Gemma TP timed out",
    )


@pytest.fixture
def adapter_config(tmp_path):
    config = dict(
        enable_moe_block=True, hidden_size=8, num_experts=3, moe_intermediate_size=704
    )
    (tmp_path / "config.json").write_text(json.dumps({"text_config": config}))
    return LAYOUT.record_config(dict(base_model_name_or_path=str(tmp_path), r=2))


def test_shared_outer_publish_and_padding(adapter_config):
    modules: Any = torch.nn.ModuleList()
    modules.config = SimpleNamespace(
        moe_ffn_hidden_size=768, art_gemma4_logical_moe_ffn_hidden_size=704
    )
    for projection in ("gate_proj", "up_proj", "down_proj"):
        down = projection == "down_proj"
        module = lora.LoRA(
            f"{PREFIX}.{{expert}}.{projection}",
            768 if down else 8,
            8 if down else 768,
            2,
            2,
            torch.float32,
            torch.device("cpu"),
            num_local_experts=3,
            lora_layout=LAYOUT,
        )
        modules.append(module)
        with torch.no_grad():
            for param in module.parameters():
                param.normal_()
                param.grad = torch.ones_like(param)
    ref = lora.LoRASlotRef("lora", "train")
    gate = modules[0]
    assert gate.load_lora_slot(ref, gate.sharded_lora_state_dict(), requires_grad=True)
    slot = gate._slot(ref)
    slot.B_T.main_grad = torch.ones_like(slot.B_T)
    MOE.zero_internal_padding_params([modules])
    MOE.zero_internal_padding_grads([modules])
    for param in (modules[0].B_T, modules[1].B_T, modules[2].A_T.transpose(1, 2)):
        assert not param[..., 704:].count_nonzero()
    assert not slot.B_T[..., 704:].count_nonzero()
    assert not slot.B_T.main_grad[..., 704:].count_nonzero()
    assert slot.B_T.main_grad[..., :704].all()
    assert not modules[0].B_T.grad[..., 704:].count_nonzero()
    assert not modules[2].A_T.grad[:, 704:].count_nonzero()
    values, entries = lora_publish.collect_local_packed_expert_entries(
        modules, {}, owner_rank=0, packed_expert_groups=MOE.expert_packed_lora_groups()
    )
    packed = lora_publish.merge_packed_expert_adapter_entries(
        entries, {(0, k): v for k, v in values.items()}
    )
    expected = {k: v for m in modules for k, v in m.sharded_lora_state_dict().items()}
    shared = (
        "base_model.model.model.layers.0.mlp.shared_experts.gate_proj.lora_A.weight"
    )
    expected[shared] = packed[shared] = torch.randn(2, 8)
    wire, config = MOE.to_vllm_lora_tensors(packed, adapter_config=adapter_config)
    prefix = PREFIX.replace(".mlp.", ".moe.")
    for slot in ("w1", "w3"):
        assert wire[f"{prefix}.{slot}.lora_A.weight"].shape == (1, 2, 8)
        assert wire[f"{prefix}.{slot}.lora_B.weight"].shape == (3, 704, 2)
    assert wire[f"{prefix}.w2.lora_A.weight"].shape == (3, 2, 704)
    assert wire[f"{prefix}.w2.lora_B.weight"].shape == (1, 8, 2)
    actual = MOE.from_vllm_lora_tensors(wire, adapter_config=config)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        MOE.to_vllm_lora_tensors(actual, adapter_config=config)[0], wire, rtol=0, atol=0
    )
    with pytest.raises(ValueError, match="require shared_outer"):
        MOE.from_vllm_lora_tensors(wire, adapter_config={})
    del wire[f"{prefix}.w1.lora_A.weight"]
    with pytest.raises(ValueError, match="incomplete"):
        MOE.from_vllm_lora_tensors(wire, adapter_config=config)
    actual[f"{PREFIX}.1.gate_proj.lora_A.weight"] = torch.randn(2, 8)
    with pytest.raises(ValueError, match="distinct"):
        MOE.to_vllm_lora_tensors(actual, adapter_config=config)


def test_layer_spec_uses_late_bound_layout():
    from megatron.core.transformer.transformer_layer import TransformerLayer

    provider = SimpleNamespace(
        num_moe_experts=128,
        transformer_layer_spec=lambda *a, **kw: SimpleNamespace(
            layer_specs=[SimpleNamespace(module=Gemma4TransformerLayer)]
        ),
    )
    gemma4._configure_gemma4_training_layers(provider)
    assert (
        provider.transformer_layer_spec(provider).layer_specs[0].module._forward_mlp
        is TransformerLayer._forward_mlp
    )
    provider._art_lora_layout = LAYOUT
    assert (
        provider.transformer_layer_spec(provider).layer_specs[0].module
        is Gemma4TransformerLayer
    )


def test_uint8_replay_retains_per_expert_scale_on_recompute():
    from megatron.core.transformer.transformer_config import TransformerConfig
    from torch.utils import checkpoint

    from art.megatron.prefix_tree_packing import prefix_tree_pack

    config = TransformerConfig(
        num_layers=30,
        num_attention_heads=1,
        hidden_size=8,
        num_moe_experts=128,
        moe_router_topk=8,
        moe_router_pre_softmax=True,
        moe_router_fusion=False,
        moe_aux_loss_coeff=0.0,
    )
    groups = SimpleNamespace(tp=None, expt_tp=None, cp=None, tp_cp=None, tp_dp_cp=None)
    layers = torch.nn.ModuleList()
    for index in range(30):
        layer = Gemma4TransformerLayer.__new__(Gemma4TransformerLayer)
        torch.nn.Module.__init__(layer)
        layer.layer_number = index + 1
        layer.router = Gemma4TopKRouter(config, pg_collection=groups)
        with torch.no_grad():
            layer.router.per_expert_scale.copy_(torch.linspace(0.5, 2, 128))
        layers.append(layer)

    bindings = routed_experts.router_bindings([layers])
    assert [index for _, index in bindings] == list(range(30))
    routes = (torch.arange(3 * 30 * 8).view(3, 30, 8) % 120).to(torch.uint8)
    context = routed_experts.prepare_routes(
        [SimpleNamespace(routed_experts=routes)],
        prefix_tree_pack([torch.arange(3)], max_depth=3),
        SimpleNamespace(token_uids=None, attention_state=None),
        bindings,
        "cpu",
    )
    logits = torch.linspace(-1, 1, 128).repeat(3, 1, 1).requires_grad_()
    expected = []
    actual = []
    with routed_experts.use_routes(context):
        for router, index in bindings:
            probs, selected = checkpoint.checkpoint(
                router.routing, logits, use_reentrant=True
            )
            idx = routes[:, index].long()
            mask = torch.zeros_like(selected).scatter_(1, idx, True)
            assert torch.equal(selected, mask)
            scores = logits[:, 0].softmax(-1) * mask
            expected.append(
                scores / scores.sum(-1, keepdim=True) * router.per_expert_scale
            )
            actual.append(probs)
    torch.testing.assert_close(actual, expected)
    # An unrouted call between forward and backward must not replace the saved routes.
    assert bindings[0][0].routing(logits)[1][:, 120:].all()

    torch.stack(actual).square().sum().backward()
    reference = torch.autograd.grad(torch.stack(expected).square().sum(), logits)[0]
    torch.testing.assert_close(logits.grad, reference)


def test_sliding_mask_keeps_static_window_inside_dynamic_layer():
    class Attention(torch.nn.Module):
        def __init__(self, config, layer_number):
            super().__init__()

        def forward(self, x):
            # Stand-in for Flex's independently compiled FLASH kernel.
            assert torch._dynamo.config.assume_static_by_default
            return x + self.art_sliding_window

    provider = SimpleNamespace(
        context_parallel_size=1, window_size=1024, interleaved_attn_pattern=(5, 1)
    )
    cls = gemma4._gemma4_flex_core_attention_wrapper(provider, Attention)
    attention = cls(provider, 1)
    with torch._dynamo.config.patch(assume_static_by_default=False):
        assert attention(torch.tensor(1)) == 1025
        assert not torch._dynamo.config.assume_static_by_default
