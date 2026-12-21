from __future__ import annotations

from dataclasses import dataclass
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
