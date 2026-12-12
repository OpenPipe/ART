"""Exercise the actual output hook with CPU stand-ins for Megatron collectives."""

import sys
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from art.megatron.lm_head_lora import apply_lm_head_lora  # noqa: E402


def test_lm_head_lora_respects_dynamic_selective_projection(monkeypatch):
    calls = []

    def gather(x, group):
        calls.append("gather")
        return x

    def copy(x, group):
        calls.append("copy")
        return x

    captured_prefixes: list[str] = []

    def fake_build_lm_head_lora(*args: Any, **kwargs: Any) -> torch.nn.Module:
        captured_prefixes.append(kwargs["adapter_model_prefix"])
        return torch.nn.Identity()

    modules = {
        "megatron.core.tensor_parallel.mappings": SimpleNamespace(
            gather_from_sequence_parallel_region=gather,
            copy_to_tensor_model_parallel_region=copy,
        ),
        "megatron.core.utils": SimpleNamespace(get_pg_size=lambda group: 2),
        "art.megatron.lora": SimpleNamespace(
            build_lm_head_lora=fake_build_lm_head_lora,
        ),
        "art.megatron.training.model_chunks": SimpleNamespace(
            unwrap_language_model=lambda model: model,
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    output: Any = torch.nn.Identity()
    output.tp_group = object()
    model = SimpleNamespace(output_layer=output)
    apply_lm_head_lora([model], rank=2, alpha=4)
    assert captured_prefixes == ["base_model.model.lm_head"]
    x = torch.ones(3, 1, 4, requires_grad=True)
    for sp, disabled, expected in (
        (True, False, ["gather"]),
        (False, True, []),
        (False, False, ["copy"]),
    ):
        calls.clear()
        output.sequence_parallel = sp
        output.disable_grad_reduce = disabled
        result = output(x)
        assert calls == expected
        torch.testing.assert_close(result, 2 * x)
        torch.testing.assert_close(
            torch.autograd.grad(result.sum(), x)[0], 2 * torch.ones_like(x)
        )


def test_dsv41_megatron_lora_uses_shared_lm_head_selective_guard(monkeypatch):
    from art.megatron.dsv41.lora import apply_dsv41_megatron_lora

    calls: list[str] = []
    captured_prefixes: list[str] = []

    def gather(x: torch.Tensor, group: Any) -> torch.Tensor:
        calls.append("gather")
        return x

    def copy(x: torch.Tensor, group: Any) -> torch.Tensor:
        calls.append("copy")
        return x

    class _FakeLoRA(torch.nn.Identity):
        def __init__(self, *, lora_layout: Any = None) -> None:
            super().__init__()
            self.lora_layout = lora_layout

    def fake_build_lm_head_lora(*args: Any, **kwargs: Any) -> torch.nn.Module:
        captured_prefixes.append(kwargs["adapter_model_prefix"])
        return _FakeLoRA(lora_layout=kwargs.get("lora_layout"))

    class _FakeLayout:
        def __init__(self, *, expert: str = "per_expert") -> None:
            self.expert = expert

    modules = {
        "megatron.core.tensor_parallel.mappings": SimpleNamespace(
            gather_from_sequence_parallel_region=gather,
            copy_to_tensor_model_parallel_region=copy,
        ),
        "megatron.core.utils": SimpleNamespace(get_pg_size=lambda group: 2),
        "art.megatron.lora": SimpleNamespace(
            GRAD_SYNC_OP_SUM="sum",
            TP_DEFAULT_GRAD_SYNC_DOMAIN="tp_default",
            LoRA=_FakeLoRA,
            LoraLayout=_FakeLayout,
            LoRAParallelSpec=SimpleNamespace,
            MLPExpertsLinearFC1LoRA=object,
            MLPExpertsLinearFC2LoRA=object,
            SharedExpertsLinearFC1LoRA=object,
            SharedExpertsLinearFC2LoRA=object,
            _bind_expert_lora_layout=lambda *args, **kwargs: None,
            _unwrap_attr=lambda value, *_args, **_kwargs: value,
            build_lm_head_lora=fake_build_lm_head_lora,
        ),
        "art.megatron.training.model_chunks": SimpleNamespace(
            unwrap_language_model=lambda model: model,
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    output: Any = torch.nn.Identity()
    output.tp_group = object()
    chunk = torch.nn.Module()
    chunk.decoder = SimpleNamespace(layers=())  # type: ignore[assignment]
    chunk.output_layer = output

    apply_dsv41_megatron_lora(
        [chunk],
        provider=None,
        target_modules={"lm_head"},
        rank=2,
        alpha=4,
        language_model_only=False,
    )
    assert captured_prefixes == ["base_model.model.language_model.lm_head"]

    x = torch.ones(3, 1, 4, requires_grad=True)
    for sp, disabled, expected in (
        (True, False, ["gather"]),
        (False, True, []),
        (False, False, ["copy"]),
    ):
        calls.clear()
        output.sequence_parallel = sp
        output.disable_grad_reduce = disabled
        result = output(x)
        assert calls == expected
        torch.testing.assert_close(result, 2 * x)
