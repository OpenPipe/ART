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

    modules = {
        "megatron.core.tensor_parallel.mappings": SimpleNamespace(
            gather_from_sequence_parallel_region=gather,
            copy_to_tensor_model_parallel_region=copy,
        ),
        "megatron.core.utils": SimpleNamespace(get_pg_size=lambda group: 2),
        "art.megatron.lora": SimpleNamespace(
            build_lm_head_lora=lambda *args, **kwargs: torch.nn.Identity(),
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
