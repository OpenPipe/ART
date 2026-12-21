from __future__ import annotations

from dataclasses import dataclass
import importlib
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest
import torch

from art.megatron.model_support.internal_padding import zero_lora_padding
from art.trainer_rank._impl import (
    AdamParams,
    TrainerRank,
    TrainerRankSlotStateError,
    _CheckpointSlot,
    _detach_slot_fp32_grad_hooks,
    _effective_param_grad,
    _install_slot_fp32_grad_hooks,
    _param_fp32_grad,
)


def _main_grad(param: torch.nn.Parameter) -> torch.Tensor:
    grad = getattr(param, "main_grad", None)
    assert isinstance(grad, torch.Tensor)
    return grad


def _make_fake_rank(slot_name: str, slot: _CheckpointSlot) -> TrainerRank:
    trainer = TrainerRank.__new__(TrainerRank)
    trainer.device = torch.device("cpu")
    trainer._checkpoint_slots = {slot_name: slot}
    trainer._slot_stack = []
    trainer._default_slot_ref = None
    trainer._slot_graph_outputs = {}
    trainer.runtime = cast(
        Any,
        SimpleNamespace(
            model=[],
            optimizer=None,
            model_support_handler=SimpleNamespace(
                zero_internal_padding_grads=lambda _model: None
            ),
        ),
    )
    return trainer


@pytest.mark.parametrize("micro_batches", [16, 256])
def test_bf16_lora_grad_accumulation_matches_fp32_reference(
    micro_batches: int,
) -> None:
    generator = torch.Generator().manual_seed(42)
    init = torch.randn(32, 64, generator=generator, dtype=torch.bfloat16)

    bf16_param = torch.nn.Parameter(init.clone())
    hooked_param = torch.nn.Parameter(init.clone())
    slot = _CheckpointSlot(params=(hooked_param,))
    _install_slot_fp32_grad_hooks(slot)

    fp32_reference = torch.zeros_like(init, dtype=torch.float32)

    for _ in range(micro_batches):
        upstream = torch.randn(32, 64, generator=generator, dtype=torch.bfloat16) * 0.05
        # Single micro-batch gradient is produced in BF16 (matching autograd on a BF16 leaf).
        (bf16_param * upstream).sum().backward()
        (hooked_param * upstream).sum().backward()
        fp32_reference.add_(upstream.float())

        assert hooked_param.grad is None
        assert _main_grad(hooked_param).dtype == torch.float32

    assert bf16_param.grad is not None
    bf16_err = (
        (bf16_param.grad.float() - fp32_reference).norm() / fp32_reference.norm()
    ).item()
    hooked_err = (
        (_main_grad(hooked_param) - fp32_reference).norm() / fp32_reference.norm()
    ).item()

    assert bf16_err > 1e-3
    assert hooked_err < 1e-6


def test_small_micro_batch_updates_are_not_swamped_in_fp32_main_grad() -> None:
    bf16_param = torch.nn.Parameter(torch.ones(16, dtype=torch.bfloat16))
    hooked_param = torch.nn.Parameter(torch.ones(16, dtype=torch.bfloat16))
    slot = _CheckpointSlot(params=(hooked_param,))
    _install_slot_fp32_grad_hooks(slot)

    large = torch.full((16,), 16.0, dtype=torch.bfloat16)
    small = torch.full((16,), 0.05, dtype=torch.bfloat16)

    (bf16_param * large).sum().backward()
    (hooked_param * large).sum().backward()
    for _ in range(200):
        (bf16_param * small).sum().backward()
        (hooked_param * small).sum().backward()

    expected = large.float() + 200 * small.float()
    # BF16 ULP at 16.0 is 0.125, so +0.05 rounds to 0 on every micro-batch.
    assert bf16_param.grad is not None
    assert torch.allclose(bf16_param.grad.float(), large.float())
    assert torch.allclose(_main_grad(hooked_param), expected, rtol=1e-5, atol=1e-5)


def test_slot_guards_zero_grad_and_optim_step_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    param = torch.nn.Parameter(torch.ones(8, 8, dtype=torch.bfloat16))
    slot = _CheckpointSlot(params=(param,))
    _install_slot_fp32_grad_hooks(slot)
    trainer = _make_fake_rank("policy", slot)

    assert trainer._checkpoint_grad_flags(["policy"]) == (False,)
    (param * 0.25).sum().backward()
    assert param.grad is None
    assert trainer._checkpoint_grad_flags(["policy"]) == (True,)

    with pytest.raises(TrainerRankSlotStateError, match="accumulated gradients"):
        trainer._guard_slot_can_load(cast(Any, SimpleNamespace(name="policy")))

    trainer.zero_grad()
    assert param.grad is None
    assert getattr(param, "main_grad", None) is None
    assert trainer._checkpoint_grad_flags(["policy"]) == (False,)

    # Accumulate again and run dynamic optim_step (both finite and non-finite paths).
    (param * 0.5).sum().backward()
    (param * 0.5).sum().backward()
    assert torch.allclose(
        _param_fp32_grad(param, scale_grads=0.5),
        torch.full((8, 8), 0.5, dtype=torch.float32),
    )

    monkeypatch.setattr(
        trainer,
        "_reduce_dynamic_grads",
        lambda params, *, scale_grads: tuple(
            _param_fp32_grad(p, scale_grads=scale_grads) for p in params
        ),
    )
    metrics = trainer._dynamic_optim_step(
        ["policy"],
        params={"policy": AdamParams(learning_rate=1e-2, grad_clip_norm=0.0)},
        scale_grads={"policy": 1.0},
    )
    assert metrics["update_successful"] == 1.0
    assert param.grad is None
    assert getattr(param, "main_grad", None) is None
    assert not torch.equal(param.detach(), torch.ones(8, 8, dtype=torch.bfloat16))

    # Non-finite gradient must also clear main_grad without stepping weights.
    before_nan = param.detach().clone()
    (param * float("nan")).sum().backward()
    assert trainer._checkpoint_grad_flags(["policy"]) == (True,)
    nan_metrics = trainer._dynamic_optim_step(
        ["policy"],
        params={"policy": AdamParams(learning_rate=1e-2, grad_clip_norm=0.0)},
        scale_grads={"policy": 1.0},
    )
    assert nan_metrics["update_successful"] == 0.0
    assert param.grad is None
    assert getattr(param, "main_grad", None) is None
    assert torch.equal(param.detach(), before_nan)


def test_padding_zeroing_operates_on_fp32_main_grad() -> None:
    param = torch.nn.Parameter(torch.ones(2, 6, dtype=torch.bfloat16))
    slot = _CheckpointSlot(params=(param,))
    _install_slot_fp32_grad_hooks(slot)

    param.sum().backward()
    assert param.grad is None
    main_grad = _main_grad(param)

    zero_lora_padding(
        param,
        dim=-1,
        logical=4,
        internal=6,
        components=(6,),
        grads=True,
        params=False,
    )
    assert torch.equal(main_grad[:, :4], torch.ones(2, 4, dtype=torch.float32))
    assert torch.equal(main_grad[:, 4:], torch.zeros(2, 2, dtype=torch.float32))


def test_hook_filtering_and_detach_preserve_custom_fp32_and_snapshot_params() -> None:
    bf16_lora = torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
    fp32_lora = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))
    custom_bf16 = torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
    setattr(custom_bf16, "_art_custom_checkpoint_param", True)

    snapshot_param = torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
    snapshot_slot = _CheckpointSlot(params=(snapshot_param,), snapshot=True)
    _install_slot_fp32_grad_hooks(snapshot_slot)
    assert not snapshot_slot.grad_hook_handles
    assert not getattr(snapshot_param, "_art_fp32_grad_accum", False)

    slot = _CheckpointSlot(params=(bf16_lora, fp32_lora, custom_bf16))
    _install_slot_fp32_grad_hooks(slot)
    assert len(slot.grad_hook_handles) == 1
    assert getattr(bf16_lora, "_art_fp32_grad_accum", False) is True
    assert not getattr(fp32_lora, "_art_fp32_grad_accum", False)
    assert not getattr(custom_bf16, "_art_fp32_grad_accum", False)

    (bf16_lora.sum() + fp32_lora.sum() + custom_bf16.sum()).backward()
    assert bf16_lora.grad is None and _main_grad(bf16_lora) is not None
    assert fp32_lora.grad is not None and not hasattr(fp32_lora, "main_grad")
    assert custom_bf16.grad is not None and not hasattr(custom_bf16, "main_grad")

    # Manual param.grad alongside main_grad is summed defensively in FP32.
    bf16_lora.grad = torch.full((4,), 2.0, dtype=torch.bfloat16)
    combined = _param_fp32_grad(bf16_lora, scale_grads=0.5)
    assert torch.allclose(combined, torch.full((4,), 1.5, dtype=torch.float32))

    _detach_slot_fp32_grad_hooks(slot)
    assert not slot.grad_hook_handles
    assert not hasattr(bf16_lora, "main_grad")
    assert not getattr(bf16_lora, "_art_fp32_grad_accum", False)
    bf16_lora.grad = None
    bf16_lora.sum().backward()
    assert bf16_lora.grad is not None and not hasattr(bf16_lora, "main_grad")


def test_pending_adapter_gradient_bytes_prices_fp32_staging_until_allocated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @dataclass(frozen=True)
    class FakeSlotRef:
        kind: str
        name: str

    class FakeLoRA(torch.nn.Module):
        def __init__(self, slot_ref: FakeSlotRef, param: torch.nn.Parameter) -> None:
            super().__init__()
            self._slot_keys = {slot_ref: "slot_0"}
            self._param = param

        def lora_slot_params(self, ref: Any) -> tuple[torch.nn.Parameter, ...]:
            return (self._param,) if ref in self._slot_keys else ()

    fake_lora_mod = ModuleType("art.megatron.lora")
    setattr(fake_lora_mod, "LoRA", FakeLoRA)
    monkeypatch.setitem(sys.modules, "art.megatron.lora", fake_lora_mod)

    policy_ref = FakeSlotRef(kind="checkpoint", name="policy")
    bf16_param = torch.nn.Parameter(torch.empty(100, dtype=torch.bfloat16))
    unhooked_param = torch.nn.Parameter(torch.empty(100, dtype=torch.bfloat16))
    slot = _CheckpointSlot(params=(bf16_param,))
    _install_slot_fp32_grad_hooks(slot)

    layer0 = FakeLoRA(policy_ref, bf16_param)
    layer1 = FakeLoRA(policy_ref, unhooked_param)
    decoder = torch.nn.Module()
    decoder.layers = torch.nn.ModuleList([layer0, layer1])
    chunk = torch.nn.Module()
    chunk.embedding = torch.nn.Module()
    chunk.decoder = decoder

    trainer = _make_fake_rank("policy", slot)
    trainer.runtime = cast(Any, SimpleNamespace(model=[chunk]))
    refs = cast(Any, [policy_ref])

    # Hooked BF16 LoRA params price FP32 (4 bytes/elem); unhooked BF16 stays 2 bytes/elem.
    assert trainer._pending_adapter_gradient_bytes(refs) == (400, 200, 0)

    bf16_param.sum().backward()
    assert bf16_param.grad is None
    assert _main_grad(bf16_param).dtype == torch.float32
    assert trainer._pending_adapter_gradient_bytes(refs) == (0, 200, 0)

    unhooked_param.sum().backward()
    assert trainer._pending_adapter_gradient_bytes(refs) == ()


def _load_dev_module(
    monkeypatch: pytest.MonkeyPatch, name: str, filename: str
) -> ModuleType:
    path = Path(__file__).resolve().parents[2] / "dev" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def test_dev_gradient_readers_use_effective_grad_and_distinguish_absent_from_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "dev"))
    check_mod = _load_dev_module(
        monkeypatch, "_test_dev_trainer_rank_check", "trainer_rank_check.py"
    )
    landing_mod = _load_dev_module(
        monkeypatch,
        "_test_dev_trainer_rank_landing",
        "trainer_rank_landing_acceptance.py",
    )
    recompute_mod = _load_dev_module(
        monkeypatch,
        "_test_dev_trainer_rank_recompute",
        "trainer_rank_recompute_memory.py",
    )

    param = torch.nn.Parameter(torch.ones(4, 4, dtype=torch.bfloat16))
    slot = _CheckpointSlot(params=(param,))
    _install_slot_fp32_grad_hooks(slot)
    trainer = _make_fake_rank("policy", slot)

    # Absent gradient before backward: effective grad is None, recompute reports 0 tensors.
    assert _effective_param_grad(param) is None
    assert recompute_mod._slot_gradient_tensors(trainer, "policy") == []
    assert torch.equal(
        landing_mod._lora_gradients(trainer, "policy")[0],
        torch.zeros(4, 4, dtype=torch.float32),
    )

    # Hooked backward drains .grad into FP32 main_grad; all three readers see it.
    scale = torch.full((4, 4), 0.75, dtype=torch.bfloat16)
    setattr(
        trainer,
        "dp_rank_forward",
        lambda _requests: [
            SimpleNamespace(
                target_logprobs=None,
                top_k=None,
                logits=None,
                hidden_states=(param * scale).float(),
            )
        ],
    )
    slot_grads = check_mod._slot_gradients(trainer, [], ["policy"])
    assert param.grad is None
    eff_after_bw = _effective_param_grad(param)
    assert eff_after_bw is not None
    assert bool(slot_grads["policy"][0].count_nonzero())
    assert torch.allclose(slot_grads["policy"][0], eff_after_bw.cpu())

    landing_grads = landing_mod._lora_gradients(trainer, "policy")
    assert len(landing_grads) == 1
    assert torch.allclose(landing_grads[0], eff_after_bw.cpu())

    recompute_grads = recompute_mod._slot_gradient_tensors(trainer, "policy")
    assert len(recompute_grads) == 1
    assert torch.allclose(recompute_grads[0], eff_after_bw)

    # After zero_grad(), effective grad is absent (None) again.
    trainer.zero_grad()
    assert _effective_param_grad(param) is None
    assert recompute_mod._slot_gradient_tensors(trainer, "policy") == []
    assert torch.equal(
        landing_mod._lora_gradients(trainer, "policy")[0],
        torch.zeros(4, 4, dtype=torch.float32),
    )

    # Explicit zero gradient stays distinct from absent (None).
    (param * 0.0).sum().backward()
    assert param.grad is None
    zero_eff = _effective_param_grad(param)
    assert zero_eff is not None
    assert not bool(zero_eff.count_nonzero())
    zero_recompute = recompute_mod._slot_gradient_tensors(trainer, "policy")
    assert len(zero_recompute) == 1
    assert not bool(zero_recompute[0].count_nonzero())


def _load_real_lora_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Import ``art.megatron.lora``, stubbing missing GPU deps on CPU-only CI."""
    if (
        importlib.util.find_spec("megatron") is not None
        and importlib.util.find_spec("megatron.bridge") is not None
        and importlib.util.find_spec("megatron.core") is not None
        and importlib.util.find_spec("quack") is not None
    ):
        return importlib.import_module("art.megatron.lora")

    class _DummyBase(torch.nn.Module):
        pass

    def _pkg(name: str) -> ModuleType:
        mod: Any = ModuleType(name)
        mod.__path__ = []
        return cast(ModuleType, mod)

    ps_mod: Any = ModuleType("megatron.core.parallel_state")
    ps_mod.get_expert_model_parallel_rank = lambda: 0
    ps_mod.get_expert_data_parallel_rank = lambda: 0
    ps_mod.get_data_parallel_rank = lambda **_kwargs: 0
    ps_mod.get_tensor_model_parallel_world_size = lambda: 1
    ps_mod.get_tensor_model_parallel_rank = lambda: 0
    ps_mod.get_expert_tensor_parallel_group = lambda **_kwargs: None
    ps_mod.get_expert_tensor_and_model_parallel_group = lambda **_kwargs: None
    ps_mod.get_pipeline_model_parallel_world_size = lambda: 1

    te_mod = ModuleType("megatron.core.extensions.transformer_engine")
    for cls_name in (
        "TEColumnParallelGroupedLinear",
        "TEColumnParallelLinear",
        "TELayerNormColumnParallelLinear",
        "TERowParallelGroupedLinear",
        "TERowParallelLinear",
    ):
        setattr(te_mod, cls_name, _DummyBase)

    gdn_mod: Any = ModuleType("megatron.core.ssm.gated_delta_net")
    gdn_mod.GatedDeltaNet = _DummyBase

    mappings_mod = ModuleType("megatron.core.tensor_parallel.mappings")
    for fn_name in (
        "copy_to_tensor_model_parallel_region",
        "gather_from_sequence_parallel_region",
        "reduce_from_tensor_model_parallel_region",
        "reduce_scatter_to_sequence_parallel_region",
    ):
        setattr(mappings_mod, fn_name, lambda x: x)

    attn_mod: Any = ModuleType("megatron.core.transformer.attention")
    attn_mod.SelfAttention = _DummyBase

    experts_mod: Any = ModuleType("megatron.core.transformer.moe.experts")
    experts_mod.TEGroupedMLP = _DummyBase

    router_mod: Any = ModuleType("megatron.core.transformer.moe.router")
    router_mod.TopKRouter = _DummyBase

    layer_mod: Any = ModuleType("megatron.core.transformer.transformer_layer")
    layer_mod.TransformerLayer = _DummyBase

    provider_mod: Any = ModuleType("megatron.bridge.models.gpt_provider")
    provider_mod.GPTModelProvider = object

    class _AutoMapping:
        @staticmethod
        def register_module_type(*_args: Any, **_kwargs: Any) -> None:
            return None

    param_mapping_mod: Any = ModuleType(
        "megatron.bridge.models.conversion.param_mapping"
    )
    param_mapping_mod.AutoMapping = _AutoMapping

    quack_mod: Any = ModuleType("art.megatron.kernels.cute_grouped_lora_quack")
    quack_mod.quack_grouped_lora = lambda *args, **kwargs: None
    quack_mod.quack_grouped_lora_dual = lambda *args, **kwargs: None

    stubs: dict[str, ModuleType] = {
        "megatron": _pkg("megatron"),
        "megatron.bridge": _pkg("megatron.bridge"),
        "megatron.bridge.models": _pkg("megatron.bridge.models"),
        "megatron.bridge.models.gpt_provider": provider_mod,
        "megatron.bridge.models.conversion": _pkg("megatron.bridge.models.conversion"),
        "megatron.bridge.models.conversion.param_mapping": param_mapping_mod,
        "megatron.core": _pkg("megatron.core"),
        "megatron.core.parallel_state": ps_mod,
        "megatron.core.extensions": _pkg("megatron.core.extensions"),
        "megatron.core.extensions.transformer_engine": te_mod,
        "megatron.core.ssm": _pkg("megatron.core.ssm"),
        "megatron.core.ssm.gated_delta_net": gdn_mod,
        "megatron.core.tensor_parallel": _pkg("megatron.core.tensor_parallel"),
        "megatron.core.tensor_parallel.mappings": mappings_mod,
        "megatron.core.transformer": _pkg("megatron.core.transformer"),
        "megatron.core.transformer.attention": attn_mod,
        "megatron.core.transformer.moe": _pkg("megatron.core.transformer.moe"),
        "megatron.core.transformer.moe.experts": experts_mod,
        "megatron.core.transformer.moe.router": router_mod,
        "megatron.core.transformer.transformer_layer": layer_mod,
        "art.megatron.kernels.cute_grouped_lora_quack": quack_mod,
    }
    for name, mod in stubs.items():
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, "art.megatron.lora", raising=False)
    monkeypatch.delitem(sys.modules, "art.megatron.expert_parallel", raising=False)
    lora_mod = importlib.import_module("art.megatron.lora")
    monkeypatch.setitem(sys.modules, "art.megatron.lora", lora_mod)
    return lora_mod


def test_lora_overwrite_guard_detects_live_fp32_main_grad(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lm = _load_real_lora_module(monkeypatch)
    monkeypatch.setattr(lm.ps, "get_expert_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(lm.ps, "get_tensor_model_parallel_world_size", lambda: 1)

    prefix = "base_model.model.model.layers.0.self_attn.q_proj"
    lora = lm.LoRA(
        prefix,
        in_features=6,
        out_features=4,
        rank=2,
        alpha=4.0,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
    )
    ref = lm.LoRASlotRef("checkpoint", "policy")
    adapter_v1 = {
        f"{prefix}.lora_A.weight": torch.ones(2, 6, dtype=torch.bfloat16),
        f"{prefix}.lora_B.weight": torch.full((4, 2), 0.5, dtype=torch.bfloat16),
    }
    adapter_v2 = {
        f"{prefix}.lora_A.weight": torch.full((2, 6), 2.0, dtype=torch.bfloat16),
        f"{prefix}.lora_B.weight": torch.full((4, 2), 1.5, dtype=torch.bfloat16),
    }

    assert lora.load_lora_slot(ref, adapter_v1, alpha=4.0, requires_grad=True)
    slot_params = tuple(lora.lora_slot_params(ref))
    slot = _CheckpointSlot(params=slot_params)
    _install_slot_fp32_grad_hooks(slot)
    trainer = _make_fake_rank("policy", slot)

    assert not lora._has_live_slot_grads(ref)

    # Accumulate gradient into FP32 main_grad on A_T; param.grad is drained to None.
    slot_params[0].sum().backward()
    assert all(param.grad is None for param in slot_params)
    assert _main_grad(slot_params[0]).dtype == torch.float32
    assert lora._has_live_slot_grads(ref)

    with pytest.raises(RuntimeError, match="Cannot overwrite live LoRA slot"):
        lora.load_lora_slot(ref, adapter_v2, alpha=4.0, requires_grad=True)
    assert tuple(lora.lora_slot_params(ref)) == slot_params

    # Clearing grads via zero_grad() re-enables slot overwrite.
    trainer.zero_grad()
    assert not lora._has_live_slot_grads(ref)
    assert lora.load_lora_slot(ref, adapter_v2, alpha=4.0, requires_grad=True)

    # Also verify B_T alone holding FP32 main_grad triggers the overwrite guard.
    slot_params_v2 = tuple(lora.lora_slot_params(ref))
    slot_v2 = _CheckpointSlot(params=slot_params_v2)
    _install_slot_fp32_grad_hooks(slot_v2)
    slot_params_v2[1].sum().backward()
    assert all(param.grad is None for param in slot_params_v2)
    assert _main_grad(slot_params_v2[1]).dtype == torch.float32
    assert lora._has_live_slot_grads(ref)
    with pytest.raises(RuntimeError, match="Cannot overwrite live LoRA slot"):
        lora.load_lora_slot(ref, adapter_v1, alpha=4.0, requires_grad=True)
