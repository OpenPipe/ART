"""Unit tests for hybrid GDN / Full-Attention / MoE selective recompute planning."""

from __future__ import annotations

from typing import Any

import pytest

from art.megatron.selective_recompute import (
    LayerRecomputeSpec,
    ParsedSelectiveRecomputePolicy,
    build_selective_recompute_plan,
    parse_selective_recompute_policy,
)


def _qwen36_35b_pattern() -> list[bool]:
    # 40 layers: 3 GDN + 1 Full-Attn repeated 10 times
    return [(i % 4) != 3 for i in range(40)]


def _qwen38_27b_pattern() -> list[bool]:
    # 64 layers: 3 GDN + 1 Full-Attn repeated 16 times
    return [(i % 4) != 3 for i in range(64)]


def test_disabled_policies_return_none() -> None:
    pattern = _qwen36_35b_pattern()
    for raw in (
        None,
        "",
        "none",
        "null",
        "off",
        "disable",
        "disabled",
        "default",
        "  NONE  ",
    ):
        assert parse_selective_recompute_policy(raw) is None
        assert build_selective_recompute_plan(raw, layer_is_gdn=pattern) is None


def test_parse_valid_policies() -> None:
    assert parse_selective_recompute_policy(
        "  CORE_ATTN_KEEP:8+ln  "
    ) == ParsedSelectiveRecomputePolicy(
        raw="core_attn_keep:8+ln",
        name="core_attn_keep",
        count=8,
        recompute_moe_act=False,
        recompute_layernorm=True,
    )
    assert parse_selective_recompute_policy(
        "core_attn_plus_moe:20+moe_act"
    ) == ParsedSelectiveRecomputePolicy(
        raw="core_attn_plus_moe:20+moe_act",
        name="core_attn_plus_moe",
        count=20,
        recompute_moe_act=True,
        recompute_layernorm=False,
    )
    assert parse_selective_recompute_policy(
        "block:24+moe_act+ln"
    ) == ParsedSelectiveRecomputePolicy(
        raw="block:24+moe_act+ln",
        name="block",
        count=24,
        recompute_moe_act=True,
        recompute_layernorm=True,
    )


def test_skip_full_attn_targets_only_full_attention_layers() -> None:
    pattern = _qwen36_35b_pattern()
    plan = build_selective_recompute_plan("skip_full_attn", layer_is_gdn=pattern)
    assert plan is not None
    assert plan.has_overrides
    assert plan.summary() == {"full": 30, "none": 10}
    for i, spec in enumerate(plan.layer_specs):
        expected = "full" if pattern[i] else "none"
        assert spec.mode == expected

    partial = build_selective_recompute_plan("skip_full_attn:4", layer_is_gdn=pattern)
    assert partial is not None
    assert partial.summary() == {"full": 36, "none": 4}
    full_indices = [i for i, is_gdn in enumerate(pattern) if not is_gdn]
    for i, spec in enumerate(partial.layer_specs):
        expected = "none" if i in full_indices[-4:] else "full"
        assert spec.mode == expected


def test_core_attn_keep_and_full_attn_only() -> None:
    pattern = _qwen38_27b_pattern()
    plan = build_selective_recompute_plan("core_attn_keep", layer_is_gdn=pattern)
    assert plan is not None
    assert plan.summary() == {"full": 48, "core_attn_keep": 16}
    for i, spec in enumerate(plan.layer_specs):
        if pattern[i]:
            assert spec == LayerRecomputeSpec(mode="full")
        else:
            assert spec == LayerRecomputeSpec(
                mode="core_attn_keep", recompute_layernorm=False
            )

    partial = build_selective_recompute_plan(
        "core_attn_keep:5", layer_is_gdn=_qwen36_35b_pattern()
    )
    assert partial is not None
    assert partial.summary() == {"full": 35, "core_attn_keep": 5}

    full_only = build_selective_recompute_plan(
        "full_attn_only:6+ln", layer_is_gdn=_qwen36_35b_pattern()
    )
    assert full_only is not None
    assert full_only.summary() == {"full": 34, "attn_keep+ln": 6}


def test_core_attn_plus_moe_and_mlp_keep_only() -> None:
    pattern = _qwen36_35b_pattern()
    plan = build_selective_recompute_plan(
        "core_attn_plus_moe:20+moe_act", layer_is_gdn=pattern
    )
    assert plan is not None
    # First 20 layers: 15 GDN (full) + 5 Full-Attn (core_attn_keep)
    # Last 20 layers: 15 GDN (mlp_keep+moe_act) + 5 Full-Attn (core_attn_and_mlp_keep+moe_act)
    assert plan.summary() == {
        "full": 15,
        "core_attn_keep": 5,
        "mlp_keep+moe_act": 15,
        "core_attn_and_mlp_keep+moe_act": 5,
    }

    mlp_only = build_selective_recompute_plan(
        "mlp_keep_only:12+moe_act", layer_is_gdn=pattern
    )
    assert mlp_only is not None
    assert mlp_only.summary() == {"full": 28, "mlp_keep+moe_act": 12}


def test_block_and_skip_attn_then_last() -> None:
    pattern = _qwen36_35b_pattern()
    block = build_selective_recompute_plan("block:24", layer_is_gdn=pattern)
    assert block is not None
    assert block.summary() == {"full": 24, "none": 16}
    assert all(s.mode == "full" for s in block.layer_specs[:24])
    assert all(s.mode == "none" for s in block.layer_specs[24:])

    hybrid = build_selective_recompute_plan(
        "skip_attn_then_last:10", layer_is_gdn=pattern
    )
    assert hybrid is not None
    assert hybrid.summary() == {"full": 20, "none": 20}
    for i, is_gdn in enumerate(pattern):
        if not is_gdn:
            assert hybrid.layer_specs[i].mode == "none"


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ("bogus_policy", "Unsupported"),
        ("gdn_fla_keep", "Unsupported"),
        ("gdn_fla_plus_moe:10", "Unsupported"),
        ("block", "requires an explicit layer count"),
        ("block:99", "out of range"),
        ("block:-1", "must be >= 0"),
        ("core_attn_keep:", "Missing layer count"),
        ("core_attn_keep:abc", "Invalid layer count"),
        ("core_attn_keep:1:2", "multiple ':'"),
        ("core_attn_keep+", "empty '\\+' segment"),
        ("core_attn_keep+invalid_flag", "Unknown selective recompute flags"),
        ("core_attn_keep+ln+ln", "Duplicate selective recompute flags"),
        ("core_attn_keep+moe_act", "not valid with 'core_attn_keep'"),
        ("full_attn_only+moe_act", "not valid with 'full_attn_only'"),
    ],
)
def test_invalid_policy_raises(raw: str, match: str) -> None:
    pattern = _qwen36_35b_pattern()
    with pytest.raises(ValueError, match=match):
        build_selective_recompute_plan(raw, layer_is_gdn=pattern)


def test_provider_env_parses_and_validates_selective_recompute_policy() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("megatron")
    from art.megatron.provider import _ProviderRuntimeEnv

    env = _ProviderRuntimeEnv.from_environ(
        {"ART_MEGATRON_SELECTIVE_RECOMPUTE_POLICY": "CORE_ATTN_KEEP:8"}
    )
    assert env.is_set("art_selective_recompute_policy")
    assert env.art_selective_recompute_policy == "core_attn_keep:8"

    env_none = _ProviderRuntimeEnv.from_environ(
        {"ART_MEGATRON_SELECTIVE_RECOMPUTE_POLICY": "none"}
    )
    assert env_none.is_set("art_selective_recompute_policy")
    assert env_none.art_selective_recompute_policy is None

    with pytest.raises(ValueError, match="Unsupported"):
        _ProviderRuntimeEnv.from_environ(
            {"ART_MEGATRON_SELECTIVE_RECOMPUTE_POLICY": "gdn_fla_keep"}
        )


def test_checkpoint_tensor_only_call_preserves_non_tensor_args(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from art.megatron import selective_recompute

    class _FakeTP:
        @staticmethod
        def checkpoint(fn, _distribute, *args):
            return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)

    import sys
    import types

    fake_megatron = types.ModuleType("megatron")
    fake_core = types.ModuleType("megatron.core")
    setattr(fake_core, "tensor_parallel", _FakeTP)
    setattr(fake_megatron, "core", fake_core)
    monkeypatch.setitem(sys.modules, "megatron", fake_megatron)
    monkeypatch.setitem(sys.modules, "megatron.core", fake_core)

    class _SentinelState:
        scale = 2.5

    torch.manual_seed(0)  # `(x * 2.5 + 1) - 0.5` vs `x * 2.5 + 0.5` rounds near zero
    x = torch.randn(4, 8, requires_grad=True)
    rpe = (torch.ones(4, 8), torch.full((4, 8), 0.5))
    state = _SentinelState()

    def fn(h, *, rotary_pos_emb, attention_bias, flag=True):
        assert flag is True
        return (h * attention_bias.scale + rotary_pos_emb[0] - rotary_pos_emb[1], None)

    out, bias = selective_recompute._checkpoint_tensor_only_call(
        fn,
        (x,),
        {"rotary_pos_emb": rpe, "attention_bias": state, "flag": True},
    )
    assert bias is None
    expected = x * 2.5 + 0.5
    assert torch.allclose(out, expected, atol=1e-6)
    out.sum().backward()
    assert x.grad is not None
    assert torch.allclose(x.grad, torch.full_like(x, 2.5))


def test_install_selective_recompute_requires_full_recompute_granularity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch")
    import sys
    import types

    from art.megatron import selective_recompute

    class _FakeGDN:
        pass

    class _FakeAttn:
        pass

    class _FakeBlock:
        def __init__(self, granularity: str | None) -> None:
            self.config = types.SimpleNamespace(recompute_granularity=granularity)
            self.layers = [
                types.SimpleNamespace(self_attention=_FakeGDN()),
                types.SimpleNamespace(self_attention=_FakeAttn()),
            ]

        def _checkpointed_forward(self, *args, **kwargs):
            raise NotImplementedError

    fake_mcore = types.ModuleType("megatron.core")
    fake_ssm = types.ModuleType("megatron.core.ssm")
    fake_gdn = types.ModuleType("megatron.core.ssm.gated_delta_net")
    setattr(fake_gdn, "GatedDeltaNet", _FakeGDN)
    fake_transformer = types.ModuleType("megatron.core.transformer")
    fake_tb = types.ModuleType("megatron.core.transformer.transformer_block")
    setattr(fake_tb, "TransformerBlock", _FakeBlock)
    for name, mod in (
        ("megatron", types.ModuleType("megatron")),
        ("megatron.core", fake_mcore),
        ("megatron.core.ssm", fake_ssm),
        ("megatron.core.ssm.gated_delta_net", fake_gdn),
        ("megatron.core.transformer", fake_transformer),
        ("megatron.core.transformer.transformer_block", fake_tb),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    chunk = types.SimpleNamespace(decoder=_FakeBlock(granularity=None))
    provider = types.SimpleNamespace(art_selective_recompute_policy="skip_full_attn")
    with pytest.raises(ValueError, match="requires recompute_granularity='full'"):
        selective_recompute.install_selective_recompute([chunk], provider)


# ---------------------------------------------------------------------------
# megatron-core 0.20.1: module-level `transformer_block.checkpointed_forward`
# ---------------------------------------------------------------------------


def _fake_mcore_recompute_modules(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Torch-only stand-ins for the mcore modules the selective dispatch imports."""
    import sys
    import types

    from torch import nn

    def module(name: str, **attrs: Any) -> types.ModuleType:
        mod = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(mod, key, value)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    def unavailable(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("not expected in this test")

    class TransformerBlock(nn.Module):
        pass

    tensor_parallel = module(
        "megatron.core.tensor_parallel",
        checkpoint=unavailable,
        random=types.SimpleNamespace(get_cuda_rng_tracker=lambda: None),
    )
    recompute = module("megatron.core.recompute", te_checkpoint=None)
    transformer_block = module(
        "megatron.core.transformer.transformer_block",
        TransformerBlock=TransformerBlock,
        checkpointed_forward=unavailable,
    )
    module("megatron.core.transformer", transformer_block=transformer_block)
    module(
        "megatron.core",
        tensor_parallel=tensor_parallel,
        recompute=recompute,
    )
    module("megatron")
    module("megatron.core.fp8_utils", get_fp8_context=unavailable)
    module("megatron.core.fp4_utils", get_fp4_context=unavailable)
    module(
        "megatron.core.tensor_observation",
        observe_layer_residuals=lambda layer, residual, output: None,
    )
    return {
        "tensor_parallel": tensor_parallel,
        "recompute": recompute,
        "transformer_block": transformer_block,
    }


def _assert_selective_checkpointed_forward_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    *,
    tensor_parallel: Any,
    recompute: Any,
    transformer_block: Any,
) -> None:
    import contextvars
    from types import SimpleNamespace

    import torch
    from torch import nn

    from art.megatron import selective_recompute

    upstream_calls: list[tuple[Any, dict[str, Any]]] = []

    def upstream(block: Any, *args: Any, **kwargs: Any) -> Any:
        upstream_calls.append((block, kwargs))
        return kwargs["hidden_states"]

    monkeypatch.setattr(transformer_block, "checkpointed_forward", upstream)
    in_checkpoint = contextvars.ContextVar("in_checkpoint", default=False)
    checkpoint_calls: list[int] = []

    def fake_checkpoint(fn: Any, distribute: bool, *args: Any) -> Any:
        assert distribute is False
        checkpoint_calls.append(len(args))
        token = in_checkpoint.set(True)
        try:
            return fn(*args)
        finally:
            in_checkpoint.reset(token)

    monkeypatch.setattr(tensor_parallel, "checkpoint", fake_checkpoint)

    class _Layer(nn.Module):
        def __init__(self, index: int, *, hash_layer: bool) -> None:
            super().__init__()
            self.layer_number = index + 1
            self.mlp = SimpleNamespace(router=SimpleNamespace(is_hash_layer=hash_layer))
            self.calls: list[tuple[bool, dict[str, Any]]] = []

        def forward(self, **kwargs: Any) -> tuple[torch.Tensor, Any]:
            self.calls.append((in_checkpoint.get(), kwargs))
            return kwargs["hidden_states"] * 2 + self.layer_number, kwargs["context"]

    def decoder(num_layers: int) -> Any:
        block = transformer_block.TransformerBlock.__new__(
            transformer_block.TransformerBlock
        )
        nn.Module.__init__(block)
        block.config = SimpleNamespace(
            fp8=None, fp4=None, distribute_saved_activations=False
        )
        block.pg_collection = SimpleNamespace(tp="tp-group")
        block.num_layers_per_pipeline_rank = num_layers
        block.layers = nn.ModuleList(
            _Layer(i, hash_layer=i == 0) for i in range(num_layers)
        )
        return block

    # GDN, full attention, GDN: `skip_full_attn` keeps only the attention layer eager.
    plan = selective_recompute.build_selective_recompute_plan(
        "skip_full_attn", layer_is_gdn=[True, False, True]
    )
    assert plan is not None
    assert [spec.mode for spec in plan.layer_specs] == ["full", "none", "full"]
    block = decoder(3)
    selective_recompute._install_decoder_selective_checkpointed_forward(block, plan)
    dispatch = transformer_block.checkpointed_forward
    assert getattr(dispatch, "__wrapped__", None) is upstream
    assert "_checkpointed_forward" not in vars(block)
    selective_recompute._install_decoder_selective_checkpointed_forward(block, plan)
    assert transformer_block.checkpointed_forward is dispatch  # no double wrap

    x = torch.ones(2, 1, 4)
    rope = (torch.zeros(1), torch.ones(1))  # dual RoPE (local, global)
    packed = object()
    input_ids = torch.arange(2).view(1, 2)
    call_kwargs: dict[str, Any] = {
        "hidden_states": x,
        "attention_mask": None,
        "context": None,
        "context_mask": None,
        "rotary_pos_emb": rope,
        "attention_bias": None,
        "packed_seq_params": packed,
        "use_inner_quantization_context": False,
        "padding_mask": None,
        "extract_layer_indices": {1},
        "layer_offset": 0,
    }
    out, intermediates = transformer_block.checkpointed_forward(
        block,
        **call_kwargs,
        cp_layout_state=None,
        packed_sequence_cp_metadata=None,
        input_ids=input_ids,
    )
    assert torch.equal(intermediates[0], (x * 2 + 1) * 2 + 2)
    assert torch.equal(out, intermediates[0] * 2 + 3)
    # The plan decides per layer: layers 0 and 2 checkpointed, layer 1 eager.
    assert [layer.calls[0][0] for layer in block.layers] == [True, False, True]
    assert checkpoint_calls == [8, 8]
    for layer in block.layers:
        ((_, kwargs),) = layer.calls
        assert kwargs["rotary_pos_emb"] == rope
        assert kwargs["packed_seq_params"] is packed
        assert kwargs["inference_context"] is None
        # Upstream hands token ids only to hash-routed MoE layers.
        assert ("input_ids" in kwargs) is (layer.layer_number == 1)
    assert not upstream_calls

    # Decoders without a plan (or other models) keep the upstream path.
    other = decoder(2)
    transformer_block.checkpointed_forward(other, **call_kwargs)
    assert upstream_calls == [(other, call_kwargs)]

    # FP8 full layers use megatron.core.recompute.te_checkpoint, resolved at call time.
    block.config.fp8 = "hybrid"
    monkeypatch.setattr(recompute, "te_checkpoint", None)
    with pytest.raises(RuntimeError, match="requires Transformer Engine"):
        transformer_block.checkpointed_forward(block, **call_kwargs)
    te_calls: list[tuple[Any, ...]] = []

    def te_checkpoint(fn: Any, distribute: bool, rng: Any, tp: Any, *args: Any) -> Any:
        te_calls.append((distribute, tp))
        return fn(*args)

    monkeypatch.setattr(recompute, "te_checkpoint", te_checkpoint)
    transformer_block.checkpointed_forward(block, **call_kwargs)
    assert te_calls == [(False, "tp-group"), (False, "tp-group")]

    # A plan that does not match the decoder fails loudly.
    block.num_layers_per_pipeline_rank = 2
    with pytest.raises(RuntimeError, match="plan does not match the decoder"):
        transformer_block.checkpointed_forward(block, **call_kwargs)


def test_selective_dispatch_hooks_module_level_checkpointed_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch")
    modules = _fake_mcore_recompute_modules(monkeypatch)
    _assert_selective_checkpointed_forward_dispatch(monkeypatch, **modules)


def test_selective_dispatch_matches_megatron_core_checkpointed_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch")
    recompute = pytest.importorskip("megatron.core.recompute")
    import inspect

    from megatron.core import tensor_parallel
    from megatron.core.transformer import transformer_block

    from art.megatron import selective_recompute

    # megatron-core 0.20.1 removed the per-instance hook ART used to patch.
    assert not hasattr(transformer_block.TransformerBlock, "_checkpointed_forward")
    upstream = transformer_block.checkpointed_forward
    while hasattr(upstream, "__wrapped__"):
        upstream = upstream.__wrapped__
    assert upstream is recompute.checkpointed_forward

    # The per-layer twin keeps upstream's exact parameters, kinds and defaults.
    def params(fn: Any) -> list[tuple[str, Any, Any]]:
        return [
            (name, param.kind, param.default)
            for name, param in inspect.signature(fn).parameters.items()
        ]

    assert params(selective_recompute._selective_checkpointed_forward) == params(
        upstream
    )
    _assert_selective_checkpointed_forward_dispatch(
        monkeypatch,
        tensor_parallel=tensor_parallel,
        recompute=recompute,
        transformer_block=transformer_block,
    )


def test_install_selective_recompute_rejects_active_glm53_mhc_offload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selective recompute replaces the checkpointed forward wholesale; combined with
    GLM-5.3 mHC offload it must raise instead of silently dropping the offload scope."""
    pytest.importorskip("torch")
    import sys
    import types

    from art.megatron import selective_recompute
    from art.megatron.glm53.offload import Glm53MhcOffloadController

    class _FakeGDN:
        pass

    class _FakeBlock:
        def __init__(self) -> None:
            self._art_glm53_mhc_offload_controller: Any = None
            self.config = types.SimpleNamespace(recompute_granularity="full")
            self.layers = [
                types.SimpleNamespace(self_attention=_FakeGDN()),
                types.SimpleNamespace(self_attention=object()),
            ]

    for name, mod in (
        ("megatron", types.ModuleType("megatron")),
        ("megatron.core", types.ModuleType("megatron.core")),
        ("megatron.core.ssm", types.ModuleType("megatron.core.ssm")),
        (
            "megatron.core.ssm.gated_delta_net",
            types.SimpleNamespace(GatedDeltaNet=_FakeGDN),
        ),
        ("megatron.core.transformer", types.ModuleType("megatron.core.transformer")),
        (
            "megatron.core.transformer.transformer_block",
            types.SimpleNamespace(TransformerBlock=_FakeBlock),
        ),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    decoder = _FakeBlock()
    decoder._art_glm53_mhc_offload_controller = Glm53MhcOffloadController(
        num_layers=2, offload_layers_override=1
    )
    provider = types.SimpleNamespace(art_selective_recompute_policy="skip_full_attn")
    with pytest.raises(ValueError, match="cannot be combined with GLM-5.3 mHC"):
        selective_recompute.install_selective_recompute(
            [types.SimpleNamespace(decoder=decoder)], provider
        )
    # No offload layers resolved: no conflict.
    selective_recompute._reject_glm53_mhc_offload_conflict(
        types.SimpleNamespace(
            _art_glm53_mhc_offload_controller=Glm53MhcOffloadController(
                num_layers=2, offload_layers_override=0
            )
        )
    )


def test_core_attn_keep_forward_accepts_packed_sequence_cp_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """megatron-core 0.20.1 `Attention.forward` grew `packed_sequence_cp_metadata`."""
    torch = pytest.importorskip("torch")
    import sys
    import types

    from art.megatron import selective_recompute

    class _FakeQwen3VLSelfAttention(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(flash_decode=False)
            self.calls: list[dict[str, Any]] = []

        def forward(
            self, hidden_states: Any, attention_mask: Any, **kwargs: Any
        ) -> Any:
            self.calls.append(kwargs)
            return hidden_states, None

    attention_mod = types.ModuleType(
        "megatron.bridge.models.qwen_vl.modelling_qwen3_vl.attention"
    )
    setattr(attention_mod, "Qwen3VLSelfAttention", _FakeQwen3VLSelfAttention)
    setattr(attention_mod, "apply_rotary_pos_emb_absolute", lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, attention_mod.__name__, attention_mod)

    attn = _FakeQwen3VLSelfAttention()
    assert selective_recompute._install_core_attn_keep_forward(attn)
    hidden = torch.ones(2, 1, 4)
    metadata = object()

    attn.eval()  # non-training calls fall through to the original forward
    attn(hidden, None, packed_sequence_cp_metadata=metadata)
    assert attn.calls[-1]["packed_sequence_cp_metadata"] is metadata
    attn(hidden, None)
    # Left out when unset so pre-0.20.1 attention forwards keep working.
    assert "packed_sequence_cp_metadata" not in attn.calls[-1]

    attn.train()
    with torch.enable_grad(), pytest.raises(ValueError, match="packed_sequence_cp"):
        attn(hidden, None, packed_sequence_cp_metadata=metadata)
