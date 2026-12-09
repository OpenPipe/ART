"""CPU unit tests for Inkling 2 R3 replay, vision sidecar, FinalNorm, quant validation, and fast weight load."""

from __future__ import annotations

import importlib.util
import io
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from art.megatron.inkling2.ops import attn_res_mix
from art.megatron.inkling2.vision import (
    _decode_preserving_alpha_image,
    _remap_inkling2_visual_state_dict,
)
from art.megatron.routed_experts import (
    RoutingContext,
    capture_routes,
    use_route_visit,
    use_routes,
    validate_routes,
)


def _ensure_stub_megatron(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide minimal `megatron.core` stubs on CPU hosts without Megatron installed."""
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

    def _stub_mark_keep_in_fp32(param: torch.nn.Parameter) -> torch.nn.Parameter:
        setattr(param, "_keep_in_fp32", True)
        return param

    pkgs = [
        "megatron",
        "megatron.core",
        "megatron.core.extensions",
        "megatron.core.extensions.transformer_engine",
        "megatron.core.process_groups_config",
        "megatron.core.tensor_parallel",
        "megatron.core.tensor_parallel.layers",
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

    te_mod = sys.modules["megatron.core.extensions.transformer_engine"]
    setattr(te_mod, "TEColumnParallelLinear", torch.nn.Linear)
    setattr(te_mod, "TERowParallelLinear", torch.nn.Linear)
    setattr(te_mod, "TENorm", _StubTENorm)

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
    setattr(tp_map, "scatter_to_sequence_parallel_region", lambda x, *a, **kw: x)

    t_mod = sys.modules["megatron.core.transformer.module"]
    setattr(t_mod, "MegatronModule", _StubMegatronModule)
    setattr(t_mod, "mark_keep_in_fp32", _stub_mark_keep_in_fp32)
    setattr(
        sys.modules["megatron.core.transformer.moe.experts"],
        "TEGroupedMLP",
        _StubTEGroupedMLP,
    )
    setattr(
        sys.modules["megatron.core.transformer.transformer_layer"],
        "TransformerLayer",
        _StubTransformerLayer,
    )
    setattr(sys.modules["megatron.core.utils"], "get_pg_size", lambda pg: 1)


def test_per_visit_r3_validation_and_context_replay() -> None:
    routers = []
    for phys in range(24):
        if phys < 6:
            visits: tuple[int, ...] = (phys,)
        elif phys < 18:
            visits = (phys, phys + 12, phys + 24)
        else:
            visits = (phys + 24,)
        r = SimpleNamespace(
            topk=8,
            config=SimpleNamespace(num_moe_experts=128),
            _art_route_visit_indices=visits,
        )
        routers.append((r, phys))

    routes = torch.arange(8, dtype=torch.uint8).view(1, 1, 8).expand(4, 48, 8).clone()
    validated = validate_routes(routes, 4, 48, routers)
    assert validated.shape == (4, 48, 8)
    assert validated.dtype == torch.uint8

    with pytest.raises(IndexError):
        validate_routes(routes[:, :24], 4, 24, routers)

    router_obj = routers[6][0]
    visit_map = {
        id(router_obj): {
            6: {"attention": torch.full((4, 8), 11, dtype=torch.int64)},
            18: {"attention": torch.full((4, 8), 22, dtype=torch.int64)},
            30: {"attention": torch.full((4, 8), 33, dtype=torch.int64)},
        }
    }
    ctx = RoutingContext(
        targets={id(router_obj): visit_map[id(router_obj)][6]},
        visit_targets=visit_map,
    )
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

    assert int(closures[2]()[0, 0]) == 33
    assert int(closures[1]()[0, 0]) == 22
    assert int(closures[0]()[0, 0]) == 11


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
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inkling2FinalNorm must NOT inherit TENorm.__new__ factory and must run attn_res_mix."""
    _ensure_stub_megatron(monkeypatch)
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
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """validate_storage_dtypes catches corrupted weight, scale, amax, or outer_denom dtypes."""
    _ensure_stub_megatron(monkeypatch)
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
    """Expert-sliced companions (`_scale`, `_amax`) & scalar `_outer_scale_denominator`
    must be prefetched in shard waves with zero fallback disk reads and immediate eviction.
    """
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

    with monkeypatch.context() as mp:
        mp.setenv("ART_MEGATRON_FAST_WEIGHT_LOAD_WAVE_SIZE", "1")
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setitem(sys.modules, "art.megatron.runtime.bridge_runtime", fake_br)
        mp.setitem(sys.modules, "megatron", ModuleType("megatron"))
        mp.setitem(sys.modules, "megatron.core", ModuleType("megatron.core"))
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
