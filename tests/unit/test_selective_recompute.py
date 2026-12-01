"""Unit tests for hybrid GDN / Full-Attention / MoE selective recompute planning."""

from __future__ import annotations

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
    assert torch.allclose(out, expected)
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
