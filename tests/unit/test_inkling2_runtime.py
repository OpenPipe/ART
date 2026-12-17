from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import re
import sys
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest
import torch
import torch.nn.functional as F

from art.megatron.inkling2.ops import attn_res_mix
from art.megatron.inkling2.spec import (
    Inkling2LoopSpec,
    Inkling2TextSpec,
    get_inkling2_decoder_block_spec,
)
from art.megatron.inkling2.vision import (
    _decode_preserving_alpha_image,
    _remap_inkling2_visual_state_dict,
)
from art.megatron.prefix_tree_packing import prefix_tree_pack
from art.megatron.routed_experts import (
    capture_routes,
    prepare_routes,
    use_route_visit,
    use_routes,
    validate_routes,
)


class _FakeTEColumnParallelLinear(torch.nn.Module):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        config: Any = None,
        tp_group: Any = None,
        is_expert: bool = False,
        **kwargs: Any,
    ) -> None:
        del kwargs
        super().__init__()
        tp_size = int(tp_group.size()) if tp_group is not None else 1
        local_out = output_size // tp_size
        dtype = getattr(config, "params_dtype", torch.float32)
        self.in_features = int(input_size)
        self.out_features = int(local_out)
        self.input_size = int(input_size)
        self.output_size = int(output_size)
        self.is_expert = bool(is_expert)
        self.tp_group = tp_group
        self.sequence_parallel = bool(getattr(config, "sequence_parallel", False))
        self.weight = torch.nn.Parameter(
            torch.zeros((local_out, input_size), dtype=dtype)
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return F.linear(x, self.weight.to(x.dtype)), None


class _FakeTERowParallelLinear(torch.nn.Module):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        config: Any = None,
        tp_group: Any = None,
        is_expert: bool = False,
        **kwargs: Any,
    ) -> None:
        del kwargs
        super().__init__()
        tp_size = int(tp_group.size()) if tp_group is not None else 1
        local_in = input_size // tp_size
        dtype = getattr(config, "params_dtype", torch.float32)
        self.in_features = int(local_in)
        self.out_features = int(output_size)
        self.input_size = int(input_size)
        self.output_size = int(output_size)
        self.is_expert = bool(is_expert)
        self.tp_group = tp_group
        self.sequence_parallel = bool(getattr(config, "sequence_parallel", False))
        self.weight = torch.nn.Parameter(
            torch.zeros((output_size, local_in), dtype=dtype)
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return F.linear(x, self.weight.to(x.dtype)), None


def _install_stub_megatron(monkeypatch: pytest.MonkeyPatch) -> None:
    if importlib.util.find_spec("megatron") is not None:
        return

    class _StubMegatronModule(torch.nn.Module):
        def __init__(self, config=None, *args, **kwargs):
            super().__init__()
            self.config = config

    class _StubTransformerLayer(_StubMegatronModule):
        pass

    class _StubTENorm(torch.nn.Module):
        def __new__(cls, *args, **kwargs):
            # Mimics Megatron-Core's TENorm.__new__ factory returning an unrelated module.
            return torch.nn.Identity()

    class _StubTEGroupedMLP(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

    class _StubParamMapping:
        def __init__(self, megatron_param: str, hf_param: Any) -> None:
            self.megatron_param = megatron_param
            self.hf_param = hf_param
            self.tp_size = 1
            self.tp_rank = 0
            self.ep_size = 1
            self.ep_rank = 0
            self.is_expert = ".experts." in megatron_param

        def _normalize_expert_param_name(self, name: str) -> str:
            return name

    class _StubAutoMapping(_StubParamMapping):
        @classmethod
        def register_module_type(cls, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

    class _StubMappingRegistry:
        def __init__(self, *mappings: Any) -> None:
            self.mappings = mappings

    class _StubModelBridge:
        @classmethod
        def register_bridge(cls, *args: Any, **kwargs: Any):
            del args, kwargs
            return lambda bridge_cls: bridge_cls

        def mapping_registry(self) -> Any:
            raise NotImplementedError

        def build_conversion_tasks(
            self,
            hf_pretrained: Any,
            megatron_model: Any,
            weight_dtype: Any = None,
        ) -> Any:
            del megatron_model, weight_dtype
            self.hf_pretrained = hf_pretrained
            self.hf_config = getattr(hf_pretrained, "config", hf_pretrained)
            return self.mapping_registry()

    def _stub_get_module_and_param(module: Any, name: str) -> tuple[Any, Any]:
        parts = name.split(".")
        cur = module
        for part in parts[:-1]:
            cur = getattr(cur, part)
        return cur, getattr(cur, parts[-1])

    def _stub_extract_expert_num(name: str) -> int:
        m = re.search(r"(\d+)$", name)
        if m is None:
            raise ValueError(f"No expert index in {name!r}")
        return int(m.group(1))

    def _stub_mark_keep_in_fp32(param: torch.nn.Parameter) -> torch.nn.Parameter:
        setattr(param, "_keep_in_fp32", True)
        return param

    pkgs = [
        "megatron",
        "megatron.bridge",
        "megatron.bridge.models",
        "megatron.bridge.models.common",
        "megatron.bridge.models.common.unimodal",
        "megatron.bridge.models.conversion",
        "megatron.bridge.models.conversion.mapping_registry",
        "megatron.bridge.models.conversion.model_bridge",
        "megatron.bridge.models.conversion.param_mapping",
        "megatron.bridge.models.conversion.utils",
        "megatron.bridge.models.gpt_provider",
        "megatron.bridge.models.model_provider",
        "megatron.bridge.utils",
        "megatron.bridge.utils.common_utils",
        "megatron.core",
        "megatron.core.distributed",
        "megatron.core.enums",
        "megatron.core.extensions",
        "megatron.core.extensions.transformer_engine",
        "megatron.core.models",
        "megatron.core.models.gpt",
        "megatron.core.models.gpt.gpt_model",
        "megatron.core.parallel_state",
        "megatron.core.process_groups_config",
        "megatron.core.ssm",
        "megatron.core.ssm.gated_delta_net",
        "megatron.core.tensor_parallel",
        "megatron.core.tensor_parallel.layers",
        "megatron.core.tensor_parallel.mappings",
        "megatron.core.transformer",
        "megatron.core.transformer.attention",
        "megatron.core.transformer.module",
        "megatron.core.transformer.moe",
        "megatron.core.transformer.moe.experts",
        "megatron.core.transformer.moe.router",
        "megatron.core.transformer.transformer_layer",
        "megatron.core.utils",
    ]
    for name in pkgs:
        monkeypatch.setitem(sys.modules, name, ModuleType(name))

    te_mod = sys.modules["megatron.core.extensions.transformer_engine"]
    setattr(te_mod, "TEColumnParallelLinear", _FakeTEColumnParallelLinear)
    setattr(te_mod, "TERowParallelLinear", _FakeTERowParallelLinear)
    setattr(te_mod, "TELayerNormColumnParallelLinear", _FakeTEColumnParallelLinear)
    setattr(te_mod, "TEColumnParallelGroupedLinear", None)
    setattr(te_mod, "TERowParallelGroupedLinear", None)
    setattr(te_mod, "TENorm", _StubTENorm)

    ps_mod = sys.modules["megatron.core.parallel_state"]
    setattr(ps_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    setattr(ps_mod, "get_tensor_model_parallel_rank", lambda: 0)
    setattr(ps_mod, "get_expert_model_parallel_world_size", lambda: 1)
    setattr(ps_mod, "get_expert_model_parallel_rank", lambda: 0)
    setattr(ps_mod, "get_expert_tensor_parallel_world_size", lambda: 1)
    setattr(ps_mod, "get_expert_tensor_parallel_rank", lambda: 0)
    setattr(ps_mod, "get_data_parallel_rank", lambda **kw: 0)
    setattr(ps_mod, "get_expert_data_parallel_rank", lambda **kw: 0)
    setattr(sys.modules["megatron.core"], "parallel_state", ps_mod)

    tp_mod = sys.modules["megatron.core.tensor_parallel"]
    setattr(tp_mod, "checkpoint", lambda fn, distribute_saved, *args: fn(*args))
    setattr(sys.modules["megatron.core"], "tensor_parallel", tp_mod)

    setattr(
        sys.modules["megatron.core.process_groups_config"],
        "ProcessGroupCollection",
        object,
    )
    setattr(
        sys.modules["megatron.core.tensor_parallel.layers"],
        "set_tensor_model_parallel_attributes",
        lambda *a, **kw: None,
    )
    tp_map = sys.modules["megatron.core.tensor_parallel.mappings"]
    setattr(tp_map, "copy_to_tensor_model_parallel_region", lambda x, *a, **kw: x)
    setattr(tp_map, "gather_from_sequence_parallel_region", lambda x, *a, **kw: x)
    setattr(tp_map, "gather_from_tensor_model_parallel_region", lambda x, *a, **kw: x)
    setattr(tp_map, "reduce_from_tensor_model_parallel_region", lambda x, *a, **kw: x)
    setattr(tp_map, "reduce_scatter_to_sequence_parallel_region", lambda x, *a, **kw: x)
    setattr(tp_map, "scatter_to_sequence_parallel_region", lambda x, *a, **kw: x)

    t_mod = sys.modules["megatron.core.transformer.module"]
    setattr(t_mod, "MegatronModule", _StubMegatronModule)
    setattr(t_mod, "Float16Module", _StubMegatronModule)
    setattr(t_mod, "mark_keep_in_fp32", _stub_mark_keep_in_fp32)
    setattr(sys.modules["megatron.core.transformer.attention"], "SelfAttention", object)
    setattr(
        sys.modules["megatron.core.transformer.moe.experts"],
        "TEGroupedMLP",
        _StubTEGroupedMLP,
    )
    setattr(sys.modules["megatron.core.transformer.moe.router"], "TopKRouter", object)
    setattr(
        sys.modules["megatron.core.transformer.transformer_layer"],
        "TransformerLayer",
        _StubTransformerLayer,
    )
    setattr(sys.modules["megatron.core.ssm.gated_delta_net"], "GatedDeltaNet", object)
    setattr(sys.modules["megatron.core.models.gpt.gpt_model"], "GPTModel", object)
    setattr(
        sys.modules["megatron.core.distributed"],
        "DistributedDataParallelConfig",
        object,
    )
    setattr(
        sys.modules["megatron.core.enums"],
        "ModelType",
        SimpleNamespace(encoder_or_decoder="encoder_or_decoder"),
    )
    setattr(
        sys.modules["megatron.core.utils"],
        "get_pg_size",
        lambda pg: int(pg.size()) if pg is not None and hasattr(pg, "size") else 1,
    )
    setattr(
        sys.modules["megatron.core.utils"],
        "get_model_config",
        lambda m: getattr(m, "config", None),
    )

    setattr(
        sys.modules["megatron.bridge.models.gpt_provider"],
        "GPTModelProvider",
        type(
            "GPTModelProvider",
            (),
            {"__init__": lambda self, **kw: self.__dict__.update(kw)},
        ),
    )
    setattr(
        sys.modules["megatron.bridge.models.model_provider"],
        "ModelProviderMixin",
        object,
    )
    setattr(
        sys.modules["megatron.bridge.models.common.unimodal"],
        "to_empty_if_meta_device",
        lambda m, *a, **kw: m,
    )
    setattr(
        sys.modules["megatron.bridge.models.conversion.mapping_registry"],
        "MegatronMappingRegistry",
        _StubMappingRegistry,
    )
    setattr(
        sys.modules["megatron.bridge.models.conversion.model_bridge"],
        "MegatronModelBridge",
        _StubModelBridge,
    )
    pm_mod = sys.modules["megatron.bridge.models.conversion.param_mapping"]
    for pm_name in (
        "ColumnParallelMapping",
        "RowParallelMapping",
        "ReplicatedMapping",
        "FusedExpertMapping",
        "FusedGatedExpertMapping",
        "MegatronParamMapping",
    ):
        setattr(pm_mod, pm_name, type(pm_name, (_StubParamMapping,), {}))
    setattr(pm_mod, "AutoMapping", _StubAutoMapping)
    setattr(pm_mod, "get_module_and_param_from_name", _stub_get_module_and_param)
    setattr(pm_mod, "extract_expert_number_from_param", _stub_extract_expert_num)
    setattr(
        sys.modules["megatron.bridge.models.conversion.utils"],
        "get_module_and_param_from_name",
        _stub_get_module_and_param,
    )
    setattr(
        sys.modules["megatron.bridge.models.conversion.utils"],
        "unwrap_model",
        lambda m: m,
    )
    setattr(
        sys.modules["megatron.bridge.utils.common_utils"],
        "extract_expert_number_from_param",
        _stub_extract_expert_num,
    )

    if (
        importlib.util.find_spec("triton") is None
        or importlib.util.find_spec("quack") is None
    ):
        quack_stub = ModuleType("art.megatron.kernels.cute_grouped_lora_quack")
        setattr(quack_stub, "quack_grouped_lora", lambda *a, **kw: None)
        setattr(quack_stub, "quack_grouped_lora_dual", lambda *a, **kw: None)
        monkeypatch.setitem(
            sys.modules, "art.megatron.kernels.cute_grouped_lora_quack", quack_stub
        )


@pytest.fixture
def stub_megatron(monkeypatch: pytest.MonkeyPatch):
    if importlib.util.find_spec("megatron") is not None:
        yield
        return
    before_art = {k for k in sys.modules if k.startswith("art.megatron")}
    _install_stub_megatron(monkeypatch)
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


def _tiny_inkling2_spec(**overrides: Any) -> Inkling2TextSpec:
    defaults: dict[str, Any] = dict(
        model_type="inkling2",
        hidden_size=16,
        num_hidden_layers=2,
        vocab_size=32,
        unpadded_vocab_size=28,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        d_rel=4,
        rel_extent=16,
        sliding_window_size=8,
        local_layer_ids=(0,),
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
    )
    defaults.update(overrides)
    return Inkling2TextSpec(**defaults)


@pytest.mark.parametrize("moe_layer_freq", [[1] * 24, None])
@pytest.mark.parametrize("total_layers", [48, None])
def test_per_visit_r3_validation_and_context_replay(
    moe_layer_freq: list[int] | None, total_layers: int | None
) -> None:
    spec = _tiny_inkling2_spec(
        num_hidden_layers=24,
        loop=Inkling2LoopSpec(core_start=6, core_end=18, num_passes=3),
    )
    config = SimpleNamespace(
        num_layers=spec.num_hidden_layers,
        moe_layer_freq=moe_layer_freq,
        num_moe_experts=128,
        sequence_parallel=False,
    )
    routers = [
        (
            SimpleNamespace(
                topk=8,
                config=config,
                _art_route_visit_indices=spec.layer_visit_indices(layer),
            ),
            layer,
        )
        for layer in range(spec.num_hidden_layers)
    ]
    tokens = torch.arange(4)
    packed = prefix_tree_pack([tokens], max_depth=2)
    prepared = SimpleNamespace(token_uids=None, attention_state=None)
    # Distinct expert IDs per token and visit expose physical-layer aliasing.
    routes = (torch.arange(4 * 48).view(4, 48, 1) % 120 + torch.arange(8)).byte()
    validated = validate_routes(routes, 4, total_layers, routers)
    assert validated.shape == (4, 48, 8)
    assert validated.dtype == torch.uint8

    def prepare(values: torch.Tensor):
        return prepare_routes(
            [SimpleNamespace(routed_experts=values)],
            packed,
            prepared,
            routers,
            "cpu",
            total_layers=total_layers,
        )

    ctx = prepare(validated)
    assert ctx is not None and ctx.visit_targets is not None
    for step in spec.visit_schedule:
        router = routers[step.layer_index][0]
        if step.loop_layer_index is None:
            layouts = ctx.targets[id(router)]
        else:
            layouts = ctx.visit_targets[id(router)][step.visit_index]
        torch.testing.assert_close(
            layouts["attention"], routes[:, step.visit_index].long()
        )

    for width in (24, 47, 49):
        bad = routes[:, :1].expand(4, width, 8)
        expected = rf"accepted layer counts: \[48\], got {width}"
        with pytest.raises(ValueError, match=expected):
            validate_routes(bad, 4, total_layers, routers)
        with pytest.raises(ValueError, match=expected):
            prepare(bad)

    with pytest.raises(IndexError):
        validate_routes(routes[:, :24], 4, 24, routers)

    router_obj = routers[6][0]
    closures = []
    with use_routes(ctx):
        for v in (6, 18, 30):
            with use_route_visit(v):

                @capture_routes
                def _step(target_router=router_obj):
                    from art.megatron.routed_experts import CURRENT_ROUTES

                    cur = CURRENT_ROUTES.get()
                    assert (
                        cur is not None
                        and cur.visit_targets is not None
                        and cur.visit_index is not None
                    )
                    return cur.visit_targets[id(target_router)][int(cur.visit_index)][
                        cur.layout
                    ]

                closures.append(_step)

    assert int(closures[2]()[0, 0]) == 30
    assert int(closures[1]()[0, 0]) == 18
    assert int(closures[0]()[0, 0]) == 6


def test_vision_alpha_preservation_and_checkpoint_key_remap() -> None:
    from PIL import Image

    img = Image.new("RGBA", (40, 40), (10, 20, 30, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    decoded = _decode_preserving_alpha_image(buf.getvalue())
    assert decoded.mode == "RGBA"

    raw = {
        "backbone.embeddings.class_embedding": torch.zeros(1),
        "backbone.embeddings.cls_position_embedding": torch.zeros(1),
        "backbone.embeddings.patch_embedding.weight": torch.zeros(1),
        "backbone.embeddings.position_embedding": torch.zeros(1),
        "backbone.ln_pre.weight": torch.zeros(1),
        "backbone.layers.0.ln_1.weight": torch.zeros(1),
        "backbone.layers.0.ln_2.weight": torch.zeros(1),
        "backbone.layers.0.ls_1.gamma": torch.zeros(1),
        "backbone.layers.0.ls_2.gamma": torch.zeros(1),
        "backbone.layers.0.mlp.c_fc.weight": torch.zeros(1),
        "backbone.layers.0.mlp.c_proj.weight": torch.zeros(1),
        "backbone.layers.0.self_attn.q_proj.weight": torch.zeros(1),
        "proj_in.weight": torch.zeros(1),
        "proj_out.weight": torch.zeros(1),
    }
    remapped = _remap_inkling2_visual_state_dict(raw)
    assert set(remapped) == {
        "embeddings.class_embedding",
        "embeddings.cls_position_embedding",
        "embeddings.patch_embedding.weight",
        "embeddings.position_embedding.weight",
        "pre_layernorm.weight",
        "layers.0.layernorm_before.weight",
        "layers.0.layernorm_after.weight",
        "layers.0.lambda_1",
        "layers.0.lambda_2",
        "layers.0.mlp.fc1.weight",
        "layers.0.mlp.fc2.weight",
        "layers.0.self_attn.q_proj.weight",
        "merger.linear_1.weight",
        "merger.linear_2.weight",
    }


def test_final_norm_is_megatron_module_and_applies_attn_res_mix(
    stub_megatron: None,
) -> None:
    del stub_megatron
    from art.megatron.inkling2.layer import Inkling2FinalNorm

    cfg = SimpleNamespace(
        layernorm_epsilon=1e-6,
        params_dtype=torch.bfloat16,
        use_cpu_initialization=True,
        sequence_parallel=False,
    )
    fnorm = Inkling2FinalNorm(cfg, hidden_size=16, eps=1e-6)
    assert isinstance(fnorm, Inkling2FinalNorm)
    assert fnorm.output_res_query.dtype == torch.float32
    assert getattr(fnorm.output_res_query, "_keep_in_fp32", False) is True

    torch.manual_seed(7)
    with torch.no_grad():
        fnorm.weight.copy_(torch.randn(16, dtype=torch.bfloat16))
        fnorm.output_res_query.copy_(torch.randn(16, dtype=torch.float32))
    bank = [
        torch.randn(5, 1, 16, dtype=torch.bfloat16),
        torch.randn(5, 1, 16, dtype=torch.bfloat16),
    ]
    h = torch.randn(5, 1, 16, dtype=torch.bfloat16)
    actual = fnorm(h, bank=bank)
    mixed = attn_res_mix(
        [*bank, h], fnorm.output_res_query, normalize_values=True, eps=1e-6
    )[0]
    expected = (
        mixed
        * torch.rsqrt(mixed.square().mean(dim=-1, keepdim=True) + 1e-6)
        * fnorm.weight.float()
    ).to(torch.bfloat16)
    assert torch.equal(actual, expected)


def test_frozen_quant_storage_dtype_validation(
    stub_megatron: None,
) -> None:
    del stub_megatron
    from art.megatron.inkling2.quant_experts import FrozenQuantGroupedLinear

    mod = FrozenQuantGroupedLinear(
        num_gemms=2,
        in_features=32,
        out_features=16,
        config=SimpleNamespace(),
        quant_format="nvfp4",
    )
    mod.validate_storage_dtypes()
    mod._outer_denom = torch.ones((1,), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="outer_scale_denominator"):
        mod.validate_storage_dtypes()


def test_fast_weight_loader_expert_sliced_companion_prefetch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from safetensors.torch import save_file

    from art.megatron.runtime._fast_weight_loader import (
        fast_load_prepared_weights_hf_to_megatron,
    )

    num_experts = 8
    ep_start, ep_stop = 4, 8
    w_key = "model.llm.layers.0.mlp.experts.w13_weight"
    s_key = f"{w_key}_scale"
    a_key = f"{w_key}_amax"
    d_key = f"{w_key}_outer_scale_denominator"

    w_full = torch.arange(num_experts * 4 * 8, dtype=torch.uint8).reshape(
        num_experts, 4, 8
    )
    s_full = torch.full((num_experts, 4, 1), 1.5, dtype=torch.float8_e4m3fn)
    a_full = torch.arange(1, num_experts + 1, dtype=torch.float32)
    d_full = torch.tensor(6.0, dtype=torch.float32)

    save_file({w_key: w_full}, str(tmp_path / "shard-0.safetensors"))
    save_file(
        {s_key: s_full, a_key: a_full, d_key: d_full},
        str(tmp_path / "shard-1.safetensors"),
    )
    key_to_filename = {
        w_key: "shard-0.safetensors",
        s_key: "shard-1.safetensors",
        a_key: "shard-1.safetensors",
        d_key: "shard-1.safetensors",
    }

    class _NoFallbackStateDict(dict):
        def __getitem__(self, key: str):
            raise AssertionError(f"Unexpected fallback disk read for {key!r}")

    state = _NoFallbackStateDict({k: None for k in key_to_filename})

    class _FakeExpertSlice:
        def __init__(self, tensor, *, global_start, global_stop, physical_to_logical):
            self.tensor = tensor
            self.global_start = global_start
            self.global_stop = global_stop

        def __getitem__(self, idx: int):
            assert self.global_start <= idx < self.global_stop
            return self.tensor[idx - self.global_start]

    class _FakeCachedLookup:
        def __init__(self, *, cache, source, device=None):
            self._cache = cache
            self._source = source

        def keys(self):
            return self._source.keys()

        def __contains__(self, key: object) -> bool:
            return key in self._cache or key in self._source

        def __getitem__(self, key: str):
            if key in self._cache:
                return self._cache[key]
            return self._source[key]

    fake_br = ModuleType("art.megatron.runtime.bridge_runtime")
    setattr(fake_br, "ExpertTensorSlice", _FakeExpertSlice)
    setattr(fake_br, "_CachedStateLookup", _FakeCachedLookup)
    setattr(
        fake_br,
        "_iter_hf_param_names",
        lambda p: (p,) if isinstance(p, str) else tuple(p.values()),
    )
    setattr(
        fake_br,
        "_planned_hf_weight_source",
        lambda bridge, key, task=None: SimpleNamespace(kind="direct", logical_key=key),
    )
    setattr(
        fake_br,
        "_select_physical_key_option",
        lambda src, st: (src.logical_key,),
    )
    setattr(fake_br, "_needs_local_hf_prefetch", lambda task: False)
    setattr(fake_br, "_needs_expert_slice_prefetch", lambda task: True)
    setattr(fake_br, "_expert_slice_range", lambda task: (ep_start, ep_stop))
    setattr(fake_br, "get_expert_parallel_layout", lambda cfg: None)
    setattr(fake_br, "_shared_embedding_broadcast_model", lambda m: m)

    fake_ps = ModuleType("megatron.core.parallel_state")
    setattr(fake_ps, "get_data_parallel_group", lambda **kw: None)
    setattr(fake_ps, "get_expert_data_parallel_group", lambda **kw: None)
    setattr(fake_ps, "get_tensor_model_parallel_group", lambda **kw: None)
    setattr(fake_ps, "get_expert_tensor_parallel_group", lambda **kw: None)

    observed_cache: list[dict] = []
    loaded_scales: dict[int, torch.Tensor] = {}
    loaded_amaxes: dict[int, float] = {}
    loaded_denoms: list[float] = []

    class _FakeMapping:
        is_expert = True
        tp_size = 1
        tp_rank = 0

        def __init__(self, expert_idx: int) -> None:
            self.hf_param = w_key
            self.megatron_param = (
                f"decoder.layers.0.mlp.experts.linear_fc1.weight{expert_idx - ep_start}"
            )
            self.expert_idx = expert_idx

        def hf_to_megatron(self, hf_weights, megatron_module):
            w_slice, s_slice, a_slice, d_ten = hf_weights
            assert isinstance(w_slice, _FakeExpertSlice)
            assert isinstance(s_slice, _FakeExpertSlice)
            assert isinstance(a_slice, _FakeExpertSlice)
            assert isinstance(d_ten, torch.Tensor) and d_ten.ndim == 0
            loaded_scales[self.expert_idx] = s_slice[self.expert_idx].clone()
            loaded_amaxes[self.expert_idx] = float(a_slice[self.expert_idx].item())
            loaded_denoms.append(float(d_ten.item()))
            return w_slice[self.expert_idx].clone()

    class _FakeBridge:
        def art_hf_companion_keys(self, keys, hf_state_dict):
            return {
                k: ((f"{k}_scale", f"{k}_amax"), (f"{k}_outer_scale_denominator",))
                for k in keys
                if k == w_key
            }

        def maybe_modify_loaded_hf_weight(self, hf_param, cached_state):
            observed_cache.append(cached_state._cache)
            return (
                cached_state[hf_param],
                cached_state[f"{hf_param}_scale"],
                cached_state[f"{hf_param}_amax"],
                cached_state[f"{hf_param}_outer_scale_denominator"],
            )

        def _broadcast_shared_embeddings(self, m):
            return None

    targets = [
        torch.nn.Parameter(torch.empty((4, 8), dtype=torch.uint8), requires_grad=False)
        for _ in range(ep_start, ep_stop)
    ]
    tasks = [
        SimpleNamespace(
            mapping=_FakeMapping(e),
            megatron_module=SimpleNamespace(config=None),
            param_weight=targets[e - ep_start],
            param_name=f"weight{e - ep_start}",
        )
        for e in range(ep_start, ep_stop)
    ]

    import art.megatron.runtime as runtime_pkg

    with monkeypatch.context() as mp:
        mp.setenv("ART_MEGATRON_FAST_WEIGHT_LOAD_WAVE_SIZE", "1")
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setitem(sys.modules, "art.megatron.runtime.bridge_runtime", fake_br)
        mp.setattr(runtime_pkg, "bridge_runtime", fake_br, raising=False)
        fake_megatron = ModuleType("megatron")
        fake_core = ModuleType("megatron.core")
        setattr(fake_megatron, "core", fake_core)
        setattr(fake_core, "parallel_state", fake_ps)
        mp.setitem(sys.modules, "megatron", fake_megatron)
        mp.setitem(sys.modules, "megatron.core", fake_core)
        mp.setitem(sys.modules, "megatron.core.parallel_state", fake_ps)

        fast_load_prepared_weights_hf_to_megatron(
            _FakeBridge(),
            SimpleNamespace(model_name_or_path=str(tmp_path), state=state),
            [object()],
            tasks,
            key_to_filename=key_to_filename,
            source_path=tmp_path,
        )

    for idx, e in enumerate(range(ep_start, ep_stop)):
        assert torch.equal(targets[idx].data, w_full[e])
        assert torch.equal(loaded_scales[e].float(), s_full[e].float())
        assert loaded_amaxes[e] == float(a_full[e].item())
    assert loaded_denoms == [6.0] * (ep_stop - ep_start)
    assert observed_cache and observed_cache[-1] == {}


def test_default_lora_layout_consistency_and_adapter_config_roundtrip(
    tmp_path: Path,
    stub_megatron: None,
) -> None:
    del stub_megatron
    import ast

    from art.megatron.lora import LoraLayout
    from art.megatron.model_support.handlers.inkling2 import INKLING2_HANDLER
    from art.megatron.model_support.lora_disk import (
        load_lora_tensors_for_megatron,
        save_vllm_lora_tensors,
    )

    default_layout = INKLING2_HANDLER.default_lora_layout()
    assert default_layout == LoraLayout(expert="shared_outer")

    # Verify build_training_runtime resolves `lora_layout or provider_bundle.handler.default_lora_layout()`
    # and reuses that resolved variable for provider._art_lora_layout,
    # _register_trainable_parameter_mode, and TrainingRuntime.
    train_src = (
        Path(__file__).resolve().parents[2] / "src/art/megatron/train.py"
    ).read_text(encoding="utf-8")
    tree = ast.parse(train_src)
    build_fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "build_training_runtime"
    )
    build_text = ast.get_source_segment(train_src, build_fn) or ""
    assert (
        "resolved_lora_layout = lora_layout or provider_bundle.handler.default_lora_layout()"
        in build_text
    )
    assert "provider._art_lora_layout = resolved_lora_layout" in build_text
    assert build_text.count("lora_layout=resolved_lora_layout") == 2
    assert "lora_layout or LoraLayout()" not in build_text

    # Save with resolved_layout.record_config and validate roundtrip on disk.
    rank, hidden, inter, num_experts = 4, 8, 6, 2
    prefix = "base_model.model.model.llm.layers.0"
    w1_a = torch.randn(1, rank, hidden)
    w3_a = torch.randn(1, rank, hidden)
    w1_b = torch.randn(num_experts, inter, rank)
    w3_b = torch.randn(num_experts, inter, rank)
    w2_a = torch.randn(num_experts, rank, inter)
    w2_b = torch.randn(1, hidden, rank)
    tensors = {
        f"{prefix}.mlp.experts.w1.lora_A.weight": w1_a,
        f"{prefix}.mlp.experts.w1.lora_B.weight": w1_b,
        f"{prefix}.mlp.experts.w3.lora_A.weight": w3_a,
        f"{prefix}.mlp.experts.w3.lora_B.weight": w3_b,
        f"{prefix}.mlp.experts.w2.lora_A.weight": w2_a,
        f"{prefix}.mlp.experts.w2.lora_B.weight": w2_b,
    }
    recorded_cfg = default_layout.record_config(
        {"r": rank, "base_model_name_or_path": "thinkingmachines/Inkling-2-Mini"}
    )
    assert recorded_cfg["art_lora_layout"]["expert"] == "shared_outer"
    save_vllm_lora_tensors(tmp_path, tensors, recorded_cfg)

    loaded = load_lora_tensors_for_megatron(
        tmp_path,
        handler=INKLING2_HANDLER,
        provider=SimpleNamespace(_art_lora_layout=default_layout),
    )
    assert torch.equal(
        loaded[f"{prefix}.mlp.experts.0.gate_proj.lora_A.weight"], w1_a[0]
    )
    assert torch.equal(
        loaded[f"{prefix}.mlp.experts.1.gate_proj.lora_A.weight"], w1_a[0]
    )

    with pytest.raises(ValueError, match="LoRA layout mismatch"):
        load_lora_tensors_for_megatron(
            tmp_path,
            handler=INKLING2_HANDLER,
            provider=SimpleNamespace(_art_lora_layout=LoraLayout()),
        )


def test_wo_ud_lora_under_tp2_sequence_parallel_uses_all_reduce_and_preserves_shape(
    stub_megatron: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del stub_megatron
    import art.megatron.inkling2.attention as attn_mod
    import art.megatron.inkling2.lora as ink_lora
    import art.megatron.lora as lora_mod

    tp_group = SimpleNamespace(size=lambda: 2)
    pg_collection = SimpleNamespace(tp=tp_group, cp=None)
    monkeypatch.setattr(attn_mod, "TEColumnParallelLinear", _FakeTEColumnParallelLinear)
    monkeypatch.setattr(attn_mod, "TERowParallelLinear", _FakeTERowParallelLinear)
    monkeypatch.setattr(ink_lora, "TERowParallelLinear", _FakeTERowParallelLinear)
    monkeypatch.setattr(lora_mod.ps, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(lora_mod.ps, "get_tensor_model_parallel_rank", lambda: 0)

    spec = _tiny_inkling2_spec()
    cfg = SimpleNamespace(
        inkling2_spec=spec,
        hidden_size=spec.hidden_size,
        num_attention_heads=spec.num_attention_heads,
        num_query_groups=spec.num_key_value_heads,
        kv_channels=spec.head_dim,
        params_dtype=torch.float32,
        sequence_parallel=True,
        tensor_model_parallel_size=2,
        init_method=lambda w: w,
        output_layer_init_method=lambda w: w,
    )
    attn = attn_mod.Inkling2SelfAttention(
        cfg, layer_number=1, pg_collection=pg_collection
    )
    assert attn.linear_config.sequence_parallel is False
    assert attn.linear_config.tensor_model_parallel_size == 2

    ink_lora.apply_inkling2_attention_lora(
        attn,
        adapter_model_prefix="base_model.model.model.llm.layers.0",
        provider=cfg,
        target_modules={"wo_ud"},
        rank=4,
    )
    wo_ud = cast(lora_mod.SelfAttentionLinearProjLoRA, attn.wo_ud)
    assert wo_ud.provider.sequence_parallel is False
    assert wo_ud.provider.tensor_model_parallel_size == 2

    calls: list[str] = []
    monkeypatch.setattr(
        lora_mod,
        "reduce_from_tensor_model_parallel_region",
        lambda t: (calls.append("all_reduce"), t)[1],
    )
    monkeypatch.setattr(
        lora_mod,
        "reduce_scatter_to_sequence_parallel_region",
        lambda t: (calls.append("reduce_scatter"), t[: t.shape[0] // 2])[1],
    )

    x = torch.randn(6, 2, spec.num_attention_heads * spec.head_dim // 2)
    out, bias = wo_ud(x)
    assert bias is None
    assert out.shape == (6, 2, spec.hidden_size)
    assert calls == ["all_reduce"]

    # Even if provider has sequence_parallel=True, SelfAttentionLinearProjLoRA respects
    # linear_proj.sequence_parallel=False and never mismatches base_output shape.
    calls.clear()
    wo_ud.provider = cfg
    assert wo_ud.provider.sequence_parallel is True
    assert wo_ud.linear_proj.sequence_parallel is False
    out2, _ = wo_ud(x)
    assert out2.shape == (6, 2, spec.hidden_size)
    assert calls == ["all_reduce"]


def test_tp2_attention_column_lora_and_lm_head_lora_collectives(
    stub_megatron: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del stub_megatron
    import art.megatron.inkling2.attention as attn_mod
    import art.megatron.inkling2.layer as layer_mod

    tp_group = SimpleNamespace(size=lambda: 2)
    pg_collection = SimpleNamespace(tp=tp_group, cp=None)
    monkeypatch.setattr(attn_mod, "TEColumnParallelLinear", _FakeTEColumnParallelLinear)
    monkeypatch.setattr(attn_mod, "TERowParallelLinear", _FakeTERowParallelLinear)
    spec = _tiny_inkling2_spec()
    cfg = SimpleNamespace(
        inkling2_spec=spec,
        hidden_size=spec.hidden_size,
        num_attention_heads=spec.num_attention_heads,
        num_query_groups=spec.num_key_value_heads,
        kv_channels=spec.head_dim,
        params_dtype=torch.float32,
        sequence_parallel=False,
        tensor_model_parallel_size=2,
        init_method=lambda w: w,
        output_layer_init_method=lambda w: w,
    )

    # 1) Attention column LoRAs: local layer (xq is xk is xv) coalesces to ONE copy call.
    copy_calls: list[tuple[int, Any]] = []

    def _rec_copy(t: torch.Tensor, group: Any = None) -> torch.Tensor:
        copy_calls.append((id(t), group))
        return t.clone()

    monkeypatch.setattr(attn_mod, "copy_to_tensor_model_parallel_region", _rec_copy)

    local_attn = attn_mod.Inkling2SelfAttention(
        cfg, layer_number=1, pg_collection=pg_collection
    )
    seen_lora_inputs: dict[str, int] = {}

    def _make_stub_lora(name: str, out_dim: int):
        def _fn(inp: torch.Tensor) -> torch.Tensor:
            seen_lora_inputs[name] = id(inp)
            return torch.zeros((*inp.shape[:-1], out_dim), dtype=inp.dtype)

        return _fn

    local_attn.wq_du_lora = cast(Any, _make_stub_lora("q", 8))
    local_attn.wk_dv_lora = cast(Any, _make_stub_lora("k", 4))
    local_attn.wv_dv_lora = cast(Any, _make_stub_lora("v", 4))
    local_attn.wr_du_lora = cast(Any, _make_stub_lora("r", 8))
    local_attn.gate_attn_lora = cast(Any, _make_stub_lora("g", 8))

    x = torch.randn(4, 1, spec.hidden_size)
    out = local_attn(x, x, x)
    assert out.shape == (4, 1, spec.hidden_size)
    assert len(copy_calls) == 1
    assert copy_calls[0] == (id(x), tp_group)
    assert len(set(seen_lora_inputs.values())) == 1

    # Full layer with distinct (xq, xk, xv): wraps each unique source once for column LoRAs.
    copy_calls.clear()
    seen_lora_inputs.clear()
    full_attn = attn_mod.Inkling2SelfAttention(
        cfg, layer_number=2, pg_collection=pg_collection
    )
    full_attn.wq_du_lora = cast(Any, _make_stub_lora("q", 8))
    full_attn.wk_dv_lora = cast(Any, _make_stub_lora("k", 4))
    full_attn.wv_dv_lora = cast(Any, _make_stub_lora("v", 4))
    full_attn.wr_du_lora = cast(Any, _make_stub_lora("r", 8))
    full_attn.gate_attn_lora = cast(Any, _make_stub_lora("g", 8))

    xq, xk, xv = (
        torch.randn(4, 1, spec.hidden_size),
        torch.randn(4, 1, spec.hidden_size),
        torch.randn(4, 1, spec.hidden_size),
    )
    full_out = full_attn(xq, xk, xv)
    assert full_out.shape == (4, 1, spec.hidden_size)
    assert seen_lora_inputs["q"] == seen_lora_inputs["r"] == seen_lora_inputs["g"]
    assert (
        len({seen_lora_inputs["q"], seen_lora_inputs["k"], seen_lora_inputs["v"]}) == 3
    )
    # First 3 copy calls are the column LoRA inputs for (xq, xk, xv); the next 2 are _dynamic_conv.
    assert copy_calls[:3] == [
        (id(xq), tp_group),
        (id(xk), tp_group),
        (id(xv), tp_group),
    ]

    # 2) _inkling2_output_layer_forward across SP=True, SP=False, disable_grad_reduce=True, gather_output=True.
    layer_events: list[str] = []
    monkeypatch.setattr(
        layer_mod,
        "gather_from_sequence_parallel_region",
        lambda t, group=None: (
            layer_events.append("gather_sp"),
            torch.cat((t, t), dim=0),
        )[1],
    )
    monkeypatch.setattr(
        layer_mod,
        "copy_to_tensor_model_parallel_region",
        lambda t, group=None: (layer_events.append("copy_tp"), t)[1],
    )
    monkeypatch.setattr(
        layer_mod,
        "gather_from_tensor_model_parallel_region",
        lambda t, group=None: (
            layer_events.append("gather_tp"),
            torch.cat((t, t), dim=-1),
        )[1],
    )

    def _make_output_layer(
        *,
        sequence_parallel: bool,
        disable_grad_reduce: bool,
        gather_output: bool,
    ) -> Any:
        def _base_fwd(inp, weight=None, runtime_gather_output=None, **kw):
            del weight, kw
            do_gather = (
                runtime_gather_output
                if runtime_gather_output is not None
                else gather_output
            )
            seq = int(inp.shape[0]) * (2 if sequence_parallel else 1)
            vocab = spec.vocab_size if do_gather else spec.vocab_size // 2
            return torch.zeros(
                (seq, int(inp.shape[1]), vocab), dtype=torch.bfloat16
            ), None

        return SimpleNamespace(
            config=cfg,
            tp_group=tp_group,
            sequence_parallel=sequence_parallel,
            disable_grad_reduce=disable_grad_reduce,
            gather_output=gather_output,
            output_size=spec.vocab_size,
            _inkling2_original_forward=_base_fwd,
            lm_head_lora=lambda inp: torch.ones(
                (int(inp.shape[0]), int(inp.shape[1]), spec.vocab_size // 2),
                dtype=torch.bfloat16,
            ),
        )

    # Case A: SP=True
    layer_events.clear()
    ol_sp = _make_output_layer(
        sequence_parallel=True, disable_grad_reduce=False, gather_output=False
    )
    logits_sp, _ = layer_mod._inkling2_output_layer_forward(
        ol_sp, torch.randn(2, 1, spec.hidden_size, dtype=torch.bfloat16)
    )
    assert logits_sp.shape == (4, 1, spec.vocab_size // 2)
    assert layer_events == ["gather_sp"]

    # Case B: SP=False, disable_grad_reduce=False
    layer_events.clear()
    ol_nosp = _make_output_layer(
        sequence_parallel=False, disable_grad_reduce=False, gather_output=False
    )
    logits_nosp, _ = layer_mod._inkling2_output_layer_forward(
        ol_nosp, torch.randn(4, 1, spec.hidden_size, dtype=torch.bfloat16)
    )
    assert logits_nosp.shape == (4, 1, spec.vocab_size // 2)
    assert layer_events == ["copy_tp"]

    # Case C: SP=False, disable_grad_reduce=True (selective_lm_head)
    layer_events.clear()
    ol_sel = _make_output_layer(
        sequence_parallel=False, disable_grad_reduce=True, gather_output=False
    )
    logits_sel, _ = layer_mod._inkling2_output_layer_forward(
        ol_sel, torch.randn(4, 1, spec.hidden_size, dtype=torch.bfloat16)
    )
    assert logits_sel.shape == (4, 1, spec.vocab_size // 2)
    assert layer_events == []

    # Case D: gather_output=True + simulated TP rank 1 verifies gather_tp AND vocab_start=0 masking!
    layer_events.clear()
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 1)
    ol_gather = _make_output_layer(
        sequence_parallel=False, disable_grad_reduce=False, gather_output=True
    )
    logits_g, _ = layer_mod._inkling2_output_layer_forward(
        ol_gather, torch.randn(4, 1, spec.hidden_size, dtype=torch.bfloat16)
    )
    assert logits_g.shape == (4, 1, spec.vocab_size)
    assert layer_events == ["copy_tp", "gather_tp"]
    # Columns [0..27] unmasked, columns [28..31] masked to INKLING2_MASKED_LOGIT!
    assert (logits_g[..., : spec.unpadded_vocab_size] > 0).all()
    assert (
        logits_g[..., spec.unpadded_vocab_size :] == layer_mod.INKLING2_MASKED_LOGIT
    ).all()

    # Case E: runtime_gather_output=True overrides gather_output=False.
    layer_events.clear()
    logits_rt_g, _ = layer_mod._inkling2_output_layer_forward(
        ol_nosp,
        torch.randn(4, 1, spec.hidden_size, dtype=torch.bfloat16),
        runtime_gather_output=True,
    )
    assert logits_rt_g.shape == (4, 1, spec.vocab_size)
    assert layer_events == ["copy_tp", "gather_tp"]
    assert (logits_rt_g[..., : spec.unpadded_vocab_size] > 0).all()
    assert (
        logits_rt_g[..., spec.unpadded_vocab_size :] == layer_mod.INKLING2_MASKED_LOGIT
    ).all()

    # Case F: sharded output (gather_output=False) on TP rank 1 masks global [28..31] -> local [12..15].
    layer_events.clear()
    logits_r1, _ = layer_mod._inkling2_output_layer_forward(
        ol_nosp, torch.randn(4, 1, spec.hidden_size, dtype=torch.bfloat16)
    )
    assert logits_r1.shape == (4, 1, spec.vocab_size // 2)
    assert layer_events == ["copy_tp"]
    assert (logits_r1[..., :12] > 0).all()
    assert (logits_r1[..., 12:] == layer_mod.INKLING2_MASKED_LOGIT).all()


def test_decoder_forward_disables_distribute_saved_activations_and_guards_pp_vp(
    stub_megatron: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del stub_megatron
    import art.megatron.inkling2.layer as layer_mod

    spec = _tiny_inkling2_spec()

    # 1) PP > 1 and VP > 1 raise NotImplementedError in both decoder block spec and forward.
    for pp, vp in ((2, 1), (1, 2)):
        bad_cfg = SimpleNamespace(
            inkling2_spec=spec,
            pipeline_model_parallel_size=pp,
            virtual_pipeline_model_parallel_size=vp,
        )
        with pytest.raises(NotImplementedError, match="pipeline parallelism"):
            get_inkling2_decoder_block_spec(bad_cfg)
        with pytest.raises(NotImplementedError, match="pipeline parallelism"):
            layer_mod._inkling2_decoder_forward(
                SimpleNamespace(config=bad_cfg, layers=[]),
                torch.zeros(2, 1, spec.hidden_size),
            )

    # 2) Full recompute with distribute_saved_activations=True must still pass False to checkpoint.
    seen_distribute_flags: list[bool] = []

    def _rec_ckpt(fn, distribute_saved, *args):
        seen_distribute_flags.append(bool(distribute_saved))
        return fn(*args)

    monkeypatch.setattr(layer_mod.tensor_parallel, "checkpoint", _rec_ckpt)

    class _DummyLayer:
        is_block_boundary = True

        def forward_with_bank(self, h, bank, **kw):
            del bank, kw
            return h + 1.0

    cfg = SimpleNamespace(
        inkling2_spec=spec,
        pipeline_model_parallel_size=1,
        virtual_pipeline_model_parallel_size=None,
        recompute_granularity="full",
        distribute_saved_activations=True,
    )
    decoder = SimpleNamespace(
        config=cfg,
        layers=[_DummyLayer(), _DummyLayer()],
        final_layernorm=None,
    )
    with torch.enable_grad():
        out = layer_mod._inkling2_decoder_forward(
            decoder,
            torch.zeros(2, 1, spec.hidden_size, requires_grad=True),
        )
    assert torch.allclose(out, torch.full((2, 1, spec.hidden_size), 2.0))
    assert seen_distribute_flags == [False, False]


def test_final_norm_meta_init_and_quant_experts_meta_materialization(
    stub_megatron: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del stub_megatron
    from art.megatron.inkling2.layer import Inkling2FinalNorm
    from art.megatron.inkling2.quant_experts import FrozenQuantGroupedLinear

    # Even if CUDA reports available and use_cpu_initialization=False, meta init stays on meta.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    cfg_meta_flag = SimpleNamespace(
        layernorm_epsilon=1e-6,
        params_dtype=torch.bfloat16,
        use_cpu_initialization=False,
        init_model_with_meta_device=True,
        sequence_parallel=False,
    )
    fnorm1 = Inkling2FinalNorm(cfg_meta_flag, hidden_size=16)
    assert fnorm1.weight.device.type == "meta"
    assert fnorm1.output_res_query.device.type == "meta"

    cfg_default_meta = SimpleNamespace(
        layernorm_epsilon=1e-6,
        params_dtype=torch.bfloat16,
        use_cpu_initialization=False,
        init_model_with_meta_device=False,
        sequence_parallel=False,
    )
    with torch.device("meta"):
        fnorm2 = Inkling2FinalNorm(cfg_default_meta, hidden_size=16)
    assert fnorm2.weight.device.type == "meta"
    assert fnorm2.output_res_query.device.type == "meta"

    # FrozenQuantGroupedLinear deterministic materialization from meta device.
    with torch.device("meta"):
        nv_mod = FrozenQuantGroupedLinear(
            num_gemms=2,
            in_features=32,
            out_features=16,
            config=SimpleNamespace(),
            quant_format="nvfp4",
        )
        mx_mod = FrozenQuantGroupedLinear(
            num_gemms=2,
            in_features=32,
            out_features=16,
            config=SimpleNamespace(),
            quant_format="mxfp8",
        )
    assert nv_mod._weight_q.device.type == "meta"
    nv_mod.to_empty(device=torch.device("cpu"))
    mx_mod.to_empty(device=torch.device("cpu"))
    nv_mod.validate_storage_dtypes()
    mx_mod.validate_storage_dtypes()
    assert torch.equal(nv_mod._scale.float(), torch.zeros_like(nv_mod._scale.float()))
    assert nv_mod._amax is not None and torch.equal(nv_mod._amax, torch.ones(2))
    assert nv_mod._outer_denom is not None and torch.equal(
        nv_mod._outer_denom, torch.ones(1)
    )
    assert torch.equal(mx_mod._scale, torch.full_like(mx_mod._scale, 127))


def test_bridge_bf16_experts_quant_formats_and_tp_rank0_broadcast(
    tmp_path: Path,
    stub_megatron: None,
) -> None:
    del stub_megatron
    from art.megatron.inkling2.bridge import (
        ArtInkling2TextOnlyBridge,
        _Bf16DownExpertMapping,
        _extract_hf_quant_formats,
        _Inkling2FrozenQuantDownMapping,
        _Inkling2FrozenQuantGateUpMapping,
        _Inkling2MessageQueriesMapping,
        _InterleavedBf16GateUpMapping,
        _layer_mappings,
        _load_frozen_quant_expert,
        _QuantExpertPayload,
        _split_row_tp,
    )
    from art.megatron.inkling2.quant_experts import FrozenQuantGroupedLinear

    # 1) _extract_hf_quant_formats reads hf_quant_config.json via state.source.path.
    qcfg = {
        "model": {
            "parameter_groups": [
                {
                    "compute_dtype": "nvfp4",
                    "tensors": ["model.llm.layers.0.mlp.experts.w13_weight"],
                },
                {
                    "compute_dtype": "mxfp8",
                    "tensors": ["model.llm.layers.1.mlp.experts.w13_weight"],
                },
            ]
        }
    }
    (tmp_path / "hf_quant_config.json").write_text(json.dumps(qcfg), encoding="utf-8")
    spec = _tiny_inkling2_spec(num_hidden_layers=3)
    hf_pretrained = SimpleNamespace(
        state=SimpleNamespace(source=SimpleNamespace(path=tmp_path))
    )
    formats = _extract_hf_quant_formats(hf_pretrained, spec)
    assert formats == ("nvfp4", "mxfp8", "bf16")

    # 2) _layer_mappings gates quant expert mappings per-layer even when quant_experts=True.
    spec_mixed = _tiny_inkling2_spec(num_hidden_layers=3, expert_quant_by_layer=formats)
    m0 = _layer_mappings(0, spec_mixed, is_local=True, quant_experts=True)
    m1 = _layer_mappings(1, spec_mixed, is_local=True, quant_experts=True)
    m2 = _layer_mappings(2, spec_mixed, is_local=True, quant_experts=True)
    assert any(isinstance(m, _Inkling2FrozenQuantGateUpMapping) for m in m0)
    assert any(isinstance(m, _Inkling2FrozenQuantDownMapping) for m in m0)
    assert any(isinstance(m, _Inkling2FrozenQuantGateUpMapping) for m in m1)
    assert any(isinstance(m, _Inkling2FrozenQuantDownMapping) for m in m1)
    assert any(isinstance(m, _InterleavedBf16GateUpMapping) for m in m2)
    assert any(isinstance(m, _Bf16DownExpertMapping) for m in m2)
    assert not any(isinstance(m, _Inkling2FrozenQuantGateUpMapping) for m in m2)
    assert not any(isinstance(m, _Inkling2FrozenQuantDownMapping) for m in m2)

    # 3) maybe_modify_loaded_hf_weight returns raw tensor when fmt is None (BF16 layer).
    bridge = ArtInkling2TextOnlyBridge()
    bridge._inkling2_quant_experts = True
    bf16_w = torch.randn(4, 16, 16, dtype=torch.bfloat16)
    bf16_key = "model.llm.layers.2.mlp.experts.w13_weight"
    got = bridge.maybe_modify_loaded_hf_weight(bf16_key, {bf16_key: bf16_w})
    assert got is bf16_w

    # 4) _load_frozen_quant_expert resolves parameter-backed AND buffer-backed modules,
    #    and broadcasts amax / outer_denom from tp_rank=0 to tp_rank=1.
    class _ParamLinear(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_gemms = 2
            self.weight0 = torch.nn.Parameter(torch.zeros((4, 8), dtype=torch.bfloat16))

    param_root = torch.nn.Module()
    param_root.linear_fc2 = _ParamLinear()
    m_bf16 = SimpleNamespace(
        megatron_param="linear_fc2.weight0",
        tp_size=1,
        tp_rank=0,
        _normalize_expert_param_name=lambda n: n,
    )
    w_src = torch.randn(2, 4, 8, dtype=torch.bfloat16)
    loaded_param = _load_frozen_quant_expert(
        m_bf16, w_src, param_root, split_fn=_split_row_tp
    )
    assert torch.equal(loaded_param, w_src[0])

    # Simulated TP=2 broadcast for NVFP4 buffer-backed module (rank 0 -> rank 1 with hf_weights=None).
    q_r0 = FrozenQuantGroupedLinear(
        num_gemms=2,
        in_features=32,
        out_features=4,
        config=SimpleNamespace(),
        quant_format="nvfp4",
    )
    q_r1 = FrozenQuantGroupedLinear(
        num_gemms=2,
        in_features=32,
        out_features=4,
        config=SimpleNamespace(),
        quant_format="nvfp4",
    )
    root_r0, root_r1 = torch.nn.Module(), torch.nn.Module()
    root_r0.linear_fc2, root_r1.linear_fc2 = q_r0, q_r1

    sent_scatters: list[list[torch.Tensor]] = []
    sent_bcasts: list[torch.Tensor] = []

    class _SimTpMapping:
        def __init__(self, tp_rank: int) -> None:
            self.megatron_param = "linear_fc2.weight1"
            self.tp_size = 2
            self.tp_rank = tp_rank

        def _normalize_expert_param_name(self, n: str) -> str:
            return n

        def scatter_to_tp_ranks(self, splits, shape, dtype, device, output_tensor=None):
            del shape, dtype, device
            if self.tp_rank == 0:
                sent_scatters.append([s.clone() for s in splits])
                chosen = splits[0]
            else:
                chosen = sent_scatters.pop(0)[1]
            if output_tensor is not None:
                output_tensor.copy_(chosen)
                return output_tensor
            return chosen

        def broadcast_tensor_to_tp_ranks(self, tensor: torch.Tensor, src_rank: int = 0):
            assert src_rank == 0
            if self.tp_rank == 0:
                sent_bcasts.append(tensor.clone())
                return tensor
            tensor.copy_(sent_bcasts.pop(0))
            return tensor

    w_q = torch.arange(2 * 4 * 32, dtype=torch.uint8).reshape(2, 4, 32)
    s_q = torch.full((2, 4, 4), 1.5, dtype=torch.float8_e4m3fn)
    a_q = torch.tensor([2.5, 7.25], dtype=torch.float32)
    d_q = torch.tensor(6.0, dtype=torch.float32)
    payload = _QuantExpertPayload(
        fmt="nvfp4", weight=w_q, scale=s_q, amax=a_q, outer_denom=d_q
    )

    out_r0 = _load_frozen_quant_expert(
        _SimTpMapping(0), payload, root_r0, split_fn=_split_row_tp
    )
    out_r1 = _load_frozen_quant_expert(
        _SimTpMapping(1), None, root_r1, split_fn=_split_row_tp
    )
    assert torch.equal(out_r0, w_q[1, :, :16])
    assert torch.equal(out_r1, w_q[1, :, 16:])
    assert q_r1._amax is not None and float(q_r1._amax[1].item()) == pytest.approx(7.25)
    assert q_r1._outer_denom is not None and float(
        q_r1._outer_denom[0].item()
    ) == pytest.approx(6.0)

    # 5) _needs_expert_slice_prefetch skips tp_rank != 0 for tp_rank0_only_hf_read mappings.
    from art.megatron.runtime.bridge_runtime import _needs_expert_slice_prefetch

    for cls in (
        _Inkling2FrozenQuantGateUpMapping,
        _Inkling2FrozenQuantDownMapping,
        _InterleavedBf16GateUpMapping,
        _Bf16DownExpertMapping,
        _Inkling2MessageQueriesMapping,
    ):
        assert getattr(cls, "tp_rank0_only_hf_read", False) is True

    # 6) _Bf16DownExpertMapping delegates tp_rank != 0 with hf_weights=None to inner mapping.
    down_calls: list[Any] = []
    bf16_down = _Bf16DownExpertMapping(
        "decoder.layers.2.mlp.experts.linear_fc2.weight0",
        "model.llm.layers.2.mlp.experts.w2_weight",
    )
    bf16_down.tp_size = 2
    bf16_down.tp_rank = 1
    bf16_down._mapping = None
    bf16_down._detect_parallelism_type = lambda mod: "row"
    bf16_down._get_or_create_mapping = lambda kind: SimpleNamespace(
        hf_to_megatron=lambda w, mod: (
            down_calls.append((kind, w)),
            torch.full((4, 8), 3.0, dtype=torch.bfloat16),
        )[1]
    )
    down_out = bf16_down.hf_to_megatron(None, torch.nn.Module())
    assert down_calls == [("row", None)]
    assert torch.equal(down_out, torch.full((4, 8), 3.0, dtype=torch.bfloat16))

    # 7) _Inkling2MessageQueriesMapping handles tp_rank != 0 for both leaf and root modules.
    msg_map = _Inkling2MessageQueriesMapping(
        "decoder.message_input_query",
        {"q_mlp": "model.llm.q_mlp", "kv": "model.llm.kv"},
    )
    msg_map.tp_size = 2
    msg_map.tp_rank = 1
    super_seen: list[torch.Size] = []
    msg_base = _Inkling2MessageQueriesMapping.__mro__[1]
    prev_super_fwd = getattr(msg_base, "hf_to_megatron", None)
    setattr(
        msg_base,
        "hf_to_megatron",
        lambda self, w, mod: (super_seen.append(w.shape), w)[1],
    )
    try:
        leaf_decoder = torch.nn.Module()
        leaf_decoder.register_parameter(
            "message_input_query",
            torch.nn.Parameter(torch.zeros((3, 4, 8), dtype=torch.float32)),
        )
        root_model = torch.nn.Module()
        root_model.decoder = leaf_decoder
        msg_map.hf_to_megatron(None, leaf_decoder)
        msg_map.hf_to_megatron(None, root_model)
    finally:
        if prev_super_fwd is None:
            delattr(msg_base, "hf_to_megatron")
        else:
            setattr(msg_base, "hf_to_megatron", prev_super_fwd)
    assert super_seen == [torch.Size([3, 4, 8]), torch.Size([3, 4, 8])]

    ep_m_r0 = SimpleNamespace(
        ep_size=2,
        tp_size=2,
        tp_rank=0,
        is_expert=True,
        is_grouped_export=True,
        tp_rank0_only_hf_read=True,
        hf_param="model.llm.layers.0.mlp.experts.w13_weight",
    )
    ep_m_r1 = SimpleNamespace(**{**vars(ep_m_r0), "tp_rank": 1})
    assert _needs_expert_slice_prefetch(SimpleNamespace(mapping=ep_m_r0)) is True
    assert _needs_expert_slice_prefetch(SimpleNamespace(mapping=ep_m_r1)) is False


def test_fast_weight_loader_tp_rank1_skips_hf_reads_and_scopes_legacy_extra_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from safetensors.torch import save_file

    from art.megatron.runtime._fast_weight_loader import (
        _tp_non_zero_skips_hf_read,
        fast_load_prepared_weights_hf_to_megatron,
    )

    # 1) Custom mapping with tp_rank0_only_hf_read=True skips HF read on tp_rank != 0.
    class _Rank0OnlyExpertMapping:
        tp_rank0_only_hf_read = True
        is_expert = True
        is_grouped_export = True

        def __init__(self, *, tp_size: int, tp_rank: int, ep_size: int = 1) -> None:
            self.tp_size = tp_size
            self.tp_rank = tp_rank
            self.ep_size = ep_size
            self.hf_param = "model.llm.layers.0.mlp.experts.w13_weight"
            self.megatron_param = "decoder.layers.0.mlp.experts.linear_fc1.weight0"

        def hf_to_megatron(self, hf_weights, megatron_module):
            del megatron_module
            assert hf_weights is None
            return torch.full((4, 8), 7, dtype=torch.uint8)

    task_r1 = SimpleNamespace(
        mapping=_Rank0OnlyExpertMapping(tp_size=2, tp_rank=1, ep_size=1),
        megatron_module=SimpleNamespace(config=None),
        param_weight=torch.nn.Parameter(
            torch.zeros((4, 8), dtype=torch.uint8), requires_grad=False
        ),
        param_name="weight0",
    )
    task_r0 = SimpleNamespace(
        mapping=_Rank0OnlyExpertMapping(tp_size=2, tp_rank=0, ep_size=1),
        megatron_module=SimpleNamespace(config=None),
        param_weight=None,
        param_name="weight0",
    )
    assert _tp_non_zero_skips_hf_read(task_r1) is True
    assert _tp_non_zero_skips_hf_read(task_r0) is False

    w_key = "model.llm.layers.0.mlp.experts.w13_weight"
    s_key = f"{w_key}_scale"
    save_file(
        {
            w_key: torch.ones((4, 4, 8), dtype=torch.uint8),
            s_key: torch.ones((4, 4, 1), dtype=torch.uint8),
        },
        str(tmp_path / "s0.safetensors"),
    )

    class _FailOnAccessState(dict):
        def __getitem__(self, key: str):
            raise AssertionError(f"tp_rank=1 must not read HF key {key!r}")

    class _FailBridge:
        def art_hf_companion_keys(self, keys, hf_state_dict):
            del hf_state_dict
            return {k: ((f"{k}_scale",), ()) for k in keys}

        def maybe_modify_loaded_hf_weight(self, hf_param, cached_state):
            raise AssertionError(
                f"tp_rank=1 must not call maybe_modify_loaded_hf_weight({hf_param!r})"
            )

        def _broadcast_shared_embeddings(self, m):
            return None

    fake_br = ModuleType("art.megatron.runtime.bridge_runtime")
    setattr(fake_br, "ExpertTensorSlice", object)
    setattr(
        fake_br,
        "_CachedStateLookup",
        lambda *, cache, source, device=None: source,
    )
    setattr(fake_br, "_iter_hf_param_names", lambda p: (p,))
    setattr(
        fake_br,
        "_planned_hf_weight_source",
        lambda bridge, key, task=None: SimpleNamespace(kind="direct", logical_key=key),
    )
    setattr(fake_br, "_select_physical_key_option", lambda src, st: (src.logical_key,))
    setattr(fake_br, "_needs_local_hf_prefetch", lambda task: task.mapping.tp_rank == 0)
    setattr(fake_br, "_needs_expert_slice_prefetch", lambda task: False)
    setattr(fake_br, "get_expert_parallel_layout", lambda cfg: None)
    setattr(fake_br, "_shared_embedding_broadcast_model", lambda m: m)

    fake_ps = ModuleType("megatron.core.parallel_state")
    for fn_name in (
        "get_data_parallel_group",
        "get_expert_data_parallel_group",
        "get_tensor_model_parallel_group",
        "get_expert_tensor_parallel_group",
    ):
        setattr(fake_ps, fn_name, lambda **kw: None)

    open_count = 0

    def _fail_safe_open(*args: Any, **kwargs: Any):
        nonlocal open_count
        open_count += 1
        raise AssertionError("tp_rank=1 must not open safetensors shards")

    import art.megatron.runtime as runtime_pkg

    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setitem(sys.modules, "art.megatron.runtime.bridge_runtime", fake_br)
        mp.setattr(runtime_pkg, "bridge_runtime", fake_br, raising=False)
        fake_megatron = ModuleType("megatron")
        fake_core = ModuleType("megatron.core")
        setattr(fake_megatron, "core", fake_core)
        setattr(fake_core, "parallel_state", fake_ps)
        mp.setitem(sys.modules, "megatron", fake_megatron)
        mp.setitem(sys.modules, "megatron.core", fake_core)
        mp.setitem(sys.modules, "megatron.core.parallel_state", fake_ps)
        mp.setattr("safetensors.safe_open", _fail_safe_open)

        fast_load_prepared_weights_hf_to_megatron(
            _FailBridge(),
            SimpleNamespace(
                model_name_or_path=str(tmp_path),
                state=_FailOnAccessState({w_key: None, s_key: None}),
            ),
            [object()],
            [task_r1],
            key_to_filename={w_key: "s0.safetensors", s_key: "s0.safetensors"},
            source_path=tmp_path,
        )

    assert open_count == 0
    assert torch.equal(
        task_r1.param_weight.data, torch.full((4, 8), 7, dtype=torch.uint8)
    )

    # 2) Legacy art_extra_hf_prefetch_keys fallback is scoped to rank-local prefetch keys.
    k_keep = "layer.0.norm.weight"
    k_skip = "layer.0.proj.weight"
    k_extra_keep = "layer.0.norm.scale"
    k_extra_skip = "layer.0.proj.scale"
    save_file(
        {
            k_keep: torch.ones(4),
            k_skip: torch.ones(4),
            k_extra_keep: torch.full((4,), 2.0),
            k_extra_skip: torch.full((4,), 9.0),
        },
        str(tmp_path / "legacy.safetensors"),
    )
    key_map = {
        k_keep: "legacy.safetensors",
        k_skip: "legacy.safetensors",
        k_extra_keep: "legacy.safetensors",
        k_extra_skip: "legacy.safetensors",
    }

    class _KeepMapping:
        is_expert = False
        tp_size = 2
        tp_rank = 1
        hf_param = k_keep
        megatron_param = "keep.weight"

        def hf_to_megatron(self, hf_weights, megatron_module):
            del megatron_module
            return hf_weights

    class _SkipMapping:
        tp_rank0_only_hf_read = True
        is_expert = False
        tp_size = 2
        tp_rank = 1
        hf_param = k_skip
        megatron_param = "skip.weight"

        def hf_to_megatron(self, hf_weights, megatron_module):
            del megatron_module
            assert hf_weights is None
            return torch.zeros(4)

    extra_calls: list[tuple[str, ...]] = []
    prefetched_keys: list[str] = []

    class _LegacyBridge:
        def art_extra_hf_prefetch_keys(self, keys, hf_state_dict):
            del hf_state_dict
            key_tuple = tuple(keys)
            extra_calls.append(key_tuple)
            out = []
            if k_keep in key_tuple:
                out.append(k_extra_keep)
            if k_skip in key_tuple:
                out.append(k_extra_skip)
            return out

        def maybe_modify_loaded_hf_weight(self, hf_param, cached_state):
            prefetched_keys.extend(sorted(cached_state._cache.keys()))
            return cached_state[hf_param]

        def _broadcast_shared_embeddings(self, m):
            return None

    class _Lookup:
        def __init__(self, *, cache, source, device=None):
            self._cache = cache
            self._source = source

        def __contains__(self, k):
            return k in self._cache or k in self._source

        def __getitem__(self, k):
            return self._cache[k]

    fake_br2 = ModuleType("art.megatron.runtime.bridge_runtime")
    setattr(fake_br2, "ExpertTensorSlice", object)
    setattr(fake_br2, "_CachedStateLookup", _Lookup)
    setattr(fake_br2, "_iter_hf_param_names", lambda p: (p,))
    setattr(
        fake_br2,
        "_planned_hf_weight_source",
        lambda bridge, key, task=None: SimpleNamespace(kind="direct", logical_key=key),
    )
    setattr(fake_br2, "_select_physical_key_option", lambda src, st: (src.logical_key,))
    setattr(
        fake_br2,
        "_needs_local_hf_prefetch",
        lambda task: not getattr(task.mapping, "tp_rank0_only_hf_read", False),
    )
    setattr(fake_br2, "_needs_expert_slice_prefetch", lambda task: False)
    setattr(fake_br2, "get_expert_parallel_layout", lambda cfg: None)
    setattr(fake_br2, "_shared_embedding_broadcast_model", lambda m: m)

    t_keep = SimpleNamespace(
        mapping=_KeepMapping(),
        megatron_module=SimpleNamespace(config=None),
        param_weight=torch.nn.Parameter(torch.zeros(4), requires_grad=False),
        param_name="keep.weight",
    )
    t_skip = SimpleNamespace(
        mapping=_SkipMapping(),
        megatron_module=SimpleNamespace(config=None),
        param_weight=torch.nn.Parameter(torch.zeros(4), requires_grad=False),
        param_name="skip.weight",
    )

    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setitem(sys.modules, "art.megatron.runtime.bridge_runtime", fake_br2)
        mp.setattr(runtime_pkg, "bridge_runtime", fake_br2, raising=False)
        fake_megatron = ModuleType("megatron")
        fake_core = ModuleType("megatron.core")
        setattr(fake_megatron, "core", fake_core)
        setattr(fake_core, "parallel_state", fake_ps)
        mp.setitem(sys.modules, "megatron", fake_megatron)
        mp.setitem(sys.modules, "megatron.core", fake_core)
        mp.setitem(sys.modules, "megatron.core.parallel_state", fake_ps)

        fast_load_prepared_weights_hf_to_megatron(
            _LegacyBridge(),
            SimpleNamespace(
                model_name_or_path=str(tmp_path),
                state={k: None for k in key_map},
            ),
            [object()],
            [t_keep, t_skip],
            key_to_filename=key_map,
            source_path=tmp_path,
        )

    assert (k_keep,) in extra_calls
    assert k_extra_keep in prefetched_keys
    assert k_extra_skip not in prefetched_keys


def test_sequential_weight_loader_tp_rank1_skips_hf_reads(
    stub_megatron: None,
) -> None:
    del stub_megatron
    from art.megatron.runtime.bridge_runtime import (
        _sequential_load_weights_hf_to_megatron,
    )

    class _Rank0OnlyExpertMapping:
        tp_rank0_only_hf_read = True
        is_expert = True
        is_grouped_export = True
        tp_size = 2
        tp_rank = 1
        ep_size = 1
        hf_param = "model.llm.layers.0.mlp.experts.w13_weight"
        megatron_param = "decoder.layers.0.mlp.experts.linear_fc1.weight0"

        def hf_to_megatron(self, hf_weights: Any, megatron_module: Any) -> torch.Tensor:
            del megatron_module
            assert hf_weights is None
            return torch.full((4, 8), 5, dtype=torch.uint8)

    class _FailOnAccessState(dict):
        def __getitem__(self, key: str) -> Any:
            raise AssertionError(f"tp_rank=1 must not read HF key {key!r}")

    class _SeqBridge:
        def _with_progress_tracking(self, tasks: Any, desc: str) -> Any:
            del desc
            return tasks

        def maybe_modify_loaded_hf_weight(
            self, hf_param: Any, cached_state: Any
        ) -> Any:
            del cached_state
            raise AssertionError(
                f"tp_rank=1 must not call maybe_modify_loaded_hf_weight({hf_param!r})"
            )

        def _broadcast_shared_embeddings(self, model: Any) -> None:
            del model

    task_r1 = SimpleNamespace(
        mapping=_Rank0OnlyExpertMapping(),
        megatron_module=SimpleNamespace(config=None),
        param_weight=torch.nn.Parameter(
            torch.zeros((4, 8), dtype=torch.uint8), requires_grad=False
        ),
        param_name="weight0",
    )
    _sequential_load_weights_hf_to_megatron(
        cast(Any, _SeqBridge()),
        SimpleNamespace(
            model_name_or_path="dummy",
            state=_FailOnAccessState(
                {"model.llm.layers.0.mlp.experts.w13_weight": None}
            ),
        ),
        [object()],
        [task_r1],
    )
    assert torch.equal(
        task_r1.param_weight.data, torch.full((4, 8), 5, dtype=torch.uint8)
    )


def test_inkling2_fresh_bridge_instance_resolves_quant_mappings_and_model_config(
    stub_megatron: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: AutoBridge._model_bridge creates a fresh bridge per access."""
    del stub_megatron
    from art.megatron.inkling2.bridge import (
        ArtInkling2LoopTextOnlyBridge,
        _Bf16DownExpertMapping,
        _Inkling2FrozenQuantDownMapping,
        _Inkling2FrozenQuantGateUpMapping,
        _InterleavedBf16GateUpMapping,
        _LazyBf16DequantExperts,
        _QuantExpertPayload,
    )

    cfg = SimpleNamespace(
        model_type="inkling2_loop",
        hidden_size=32,
        num_hidden_layers=3,
        vocab_size=64,
        unpadded_vocab_size=60,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        d_rel=4,
        rel_extent=16,
        sliding_window_size=8,
        local_layer_ids=[0, 2],
        sconv_kernel_size=4,
        n_layers_per_attn_res_block=3,
        attn_res_normalize_values=True,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=0,
        moe_intermediate_size=32,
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
    )
    hf_state = {
        "model.llm.layers.0.mlp.experts.w13_weight": torch.zeros(
            (4, 64, 16), dtype=torch.uint8
        ),
        "model.llm.layers.0.mlp.experts.w13_weight_scale": torch.zeros(
            (4, 64, 2), dtype=torch.float8_e4m3fn
        ),
        "model.llm.layers.0.mlp.experts.w13_weight_amax": torch.ones(
            (4,), dtype=torch.float32
        ),
        "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator": torch.ones(
            (1,), dtype=torch.float32
        ),
        "model.llm.layers.0.mlp.experts.w2_weight": torch.zeros(
            (4, 32, 16), dtype=torch.uint8
        ),
        "model.llm.layers.0.mlp.experts.w2_weight_scale": torch.zeros(
            (4, 32, 2), dtype=torch.float8_e4m3fn
        ),
        "model.llm.layers.0.mlp.experts.w2_weight_amax": torch.ones(
            (4,), dtype=torch.float32
        ),
        "model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator": torch.ones(
            (1,), dtype=torch.float32
        ),
        "model.llm.layers.1.mlp.experts.w13_weight": torch.zeros(
            (4, 64, 32), dtype=torch.float8_e4m3fn
        ),
        "model.llm.layers.1.mlp.experts.w13_weight_scale": torch.full(
            (4, 64, 1), 127, dtype=torch.uint8
        ),
        "model.llm.layers.1.mlp.experts.w2_weight": torch.zeros(
            (4, 32, 32), dtype=torch.float8_e4m3fn
        ),
        "model.llm.layers.1.mlp.experts.w2_weight_scale": torch.full(
            (4, 32, 1), 127, dtype=torch.uint8
        ),
        "model.llm.layers.2.mlp.experts.w13_weight": torch.zeros(
            (4, 64, 32), dtype=torch.bfloat16
        ),
        "model.llm.layers.2.mlp.experts.w2_weight": torch.zeros(
            (4, 32, 32), dtype=torch.bfloat16
        ),
    }
    hf_pretrained = SimpleNamespace(
        model_name_or_path="thinkingmachines/Inkling-2-Mini",
        config=cfg,
        state=hf_state,
    )

    monkeypatch.setenv("ART_INKLING2_QUANT_EXPERTS", "1")
    provider = ArtInkling2LoopTextOnlyBridge().provider_bridge(hf_pretrained)
    assert provider.params_dtype == torch.bfloat16
    assert provider.logit_dtype == torch.float32

    # Fresh instance without provider_bridge() — matches AutoBridge._model_bridge.
    fresh_bridge = ArtInkling2LoopTextOnlyBridge()
    fresh_bridge.hf_pretrained = hf_pretrained
    fresh_bridge.hf_config = cfg
    reg = fresh_bridge.mapping_registry()
    by_param = {m.megatron_param: m for m in reg.mappings}
    assert isinstance(
        by_param["decoder.layers.0.mlp.experts.linear_fc1.weight*"],
        _Inkling2FrozenQuantGateUpMapping,
    )
    assert isinstance(
        by_param["decoder.layers.0.mlp.experts.linear_fc2.weight*"],
        _Inkling2FrozenQuantDownMapping,
    )
    assert isinstance(
        by_param["decoder.layers.1.mlp.experts.linear_fc1.weight*"],
        _Inkling2FrozenQuantGateUpMapping,
    )
    assert isinstance(
        by_param["decoder.layers.1.mlp.experts.linear_fc2.weight*"],
        _Inkling2FrozenQuantDownMapping,
    )
    assert isinstance(
        by_param["decoder.layers.2.mlp.experts.linear_fc1.weight*"],
        _InterleavedBf16GateUpMapping,
    )
    assert isinstance(
        by_param["decoder.layers.2.mlp.experts.linear_fc2.weight*"],
        _Bf16DownExpertMapping,
    )

    # Fresh instance entering build_conversion_tasks with a model built as BF16
    # (quant_experts=False) must sync from megatron_model.config even if env is "1".
    bf16_spec = _tiny_inkling2_spec(
        num_hidden_layers=3,
        local_layer_ids=(0, 2),
        n_layers_per_attn_res_block=3,
        expert_quant_by_layer=("nvfp4", "mxfp8", "bf16"),
    )
    bf16_model = [
        SimpleNamespace(
            config=SimpleNamespace(
                inkling2_spec=bf16_spec,
                inkling2_quant_experts=False,
            )
        )
    ]
    bf16_bridge = ArtInkling2LoopTextOnlyBridge()
    bf16_reg = bf16_bridge.build_conversion_tasks(hf_pretrained, bf16_model)
    bf16_by_param = {m.megatron_param: m for m in bf16_reg.mappings}
    assert isinstance(
        bf16_by_param["decoder.layers.0.mlp.experts.linear_fc1.weight*"],
        _InterleavedBf16GateUpMapping,
    )
    assert isinstance(
        bf16_bridge.maybe_modify_loaded_hf_weight(
            "model.llm.layers.0.mlp.experts.w13_weight", hf_state
        ),
        _LazyBf16DequantExperts,
    )

    # And when the model was built with quant_experts=True, build_conversion_tasks
    # yields frozen quant mappings and _QuantExpertPayload for quantized layers.
    quant_model = [
        SimpleNamespace(
            config=SimpleNamespace(
                inkling2_spec=bf16_spec,
                inkling2_quant_experts=True,
            )
        )
    ]
    quant_bridge = ArtInkling2LoopTextOnlyBridge()
    quant_reg = quant_bridge.build_conversion_tasks(hf_pretrained, quant_model)
    quant_by_param = {m.megatron_param: m for m in quant_reg.mappings}
    assert isinstance(
        quant_by_param["decoder.layers.0.mlp.experts.linear_fc1.weight*"],
        _Inkling2FrozenQuantGateUpMapping,
    )
    assert isinstance(
        quant_bridge.maybe_modify_loaded_hf_weight(
            "model.llm.layers.0.mlp.experts.w13_weight", hf_state
        ),
        _QuantExpertPayload,
    )


def test_load_frozen_quant_expert_etp_gt1_does_not_overwrite_weight0(
    stub_megatron: None,
) -> None:
    """Regression: ETP>1 in-place scatter must target local_expert, not weight0."""
    del stub_megatron
    from art.megatron.inkling2.bridge import (
        _Inkling2FrozenQuantGateUpMapping,
        _QuantExpertPayload,
    )
    from art.megatron.inkling2.quant_experts import FrozenQuantGroupedLinear

    linear = FrozenQuantGroupedLinear(
        num_gemms=3,
        in_features=32,
        out_features=4,  # 8 full rows / ETP=2 -> 4 local rows
        config=SimpleNamespace(),
        quant_format="nvfp4",
        parallel_mode="column",
    )

    class _Etp2Mapping(_Inkling2FrozenQuantGateUpMapping):
        def __init__(self, megatron_param: str, hf_param: str) -> None:
            super().__init__(megatron_param, hf_param)
            self.tp_size = 2
            self.tp_rank = 0

        def _normalize_expert_param_name(self, name: str) -> str:
            return re.sub(r"\d+$", "0", name)

        def scatter_to_tp_ranks(
            self,
            splits: list[torch.Tensor] | None,
            output_shape: torch.Size,
            dtype: torch.dtype,
            device: torch.device,
            output_tensor: torch.Tensor | None = None,
        ) -> torch.Tensor:
            del output_shape, dtype, device
            assert splits is not None and output_tensor is not None
            output_tensor.copy_(splits[0])
            return output_tensor

        def broadcast_tensor_to_tp_ranks(
            self, tensor: torch.Tensor, src_rank: int = 0
        ) -> torch.Tensor:
            del src_rank
            return tensor

    hf_w = torch.stack(
        [
            torch.full((8, 16), 11, dtype=torch.uint8),
            torch.full((8, 16), 22, dtype=torch.uint8),
            torch.full((8, 16), 33, dtype=torch.uint8),
        ]
    )
    hf_s = torch.stack(
        [
            torch.full((8, 2), 1.0, dtype=torch.float8_e4m3fn),
            torch.full((8, 2), 2.0, dtype=torch.float8_e4m3fn),
            torch.full((8, 2), 3.0, dtype=torch.float8_e4m3fn),
        ]
    )
    payload = _QuantExpertPayload(
        fmt="nvfp4",
        weight=hf_w,
        scale=hf_s,
        amax=torch.tensor([1.5, 2.5, 3.5], dtype=torch.float32),
        outer_denom=torch.tensor([6.0], dtype=torch.float32),
    )

    for expert_idx in range(3):
        mapping = _Etp2Mapping(
            f"weight{expert_idx}",
            "model.llm.layers.0.mlp.experts.w13_weight",
        )
        out = mapping.hf_to_megatron(payload, linear)
        assert out.data_ptr() == linear._weight_q[expert_idx].data_ptr()

    assert torch.all(linear._weight_q[0] == 11)
    assert torch.all(linear._weight_q[1] == 22)
    assert torch.all(linear._weight_q[2] == 33)
    assert linear._amax is not None
    assert torch.allclose(linear._amax, torch.tensor([1.5, 2.5, 3.5]))
