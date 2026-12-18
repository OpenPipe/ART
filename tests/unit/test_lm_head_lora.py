"""Check the output hook's routing and its numerical gradient across two ranks."""

import sys
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from art.megatron.lm_head_lora import apply_lm_head_lora  # noqa: E402


def _selective_gradient_worker(rank, rendezvous):
    from megatron.core import parallel_state as ps
    import torch.distributed as dist
    from trainer_rank_test_support import process_group

    from art.megatron.selective_lm_head import LmHeadTokenSelection, _select_output_rows

    torch.set_num_threads(1)
    with process_group(rank, rendezvous), pytest.MonkeyPatch.context() as patch:
        # Keep Megatron's real collective adjoints, but allocate on CPU for Gloo.
        patch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
        patch.setattr(ps, "get_expert_model_parallel_rank", lambda: 0)
        patch.setattr(
            ps, "get_tensor_model_parallel_group", lambda **_: dist.group.WORLD
        )
        output: Any = torch.nn.Linear(1, 1, bias=False)
        output.tp_group = dist.group.WORLD
        output.sequence_parallel = True
        output.disable_grad_reduce = False
        apply_lm_head_lora([SimpleNamespace(output_layer=output)], rank=1, alpha=1)
        with torch.no_grad():
            output.weight.zero_()
            output.lm_head_lora.A_T.fill_(1)
            output.lm_head_lora.B_T.fill_(rank + 1)

        x = torch.ones(2, 1, 1, requires_grad=True)
        rows = LmHeadTokenSelection.from_labels(torch.tensor([[0, -100, -100, 1]]))
        with _select_output_rows(output, rows):
            output(x).sum().backward()
        # Each selected row receives 1 + 2 exactly once. An extra TP sum gives 6.
        expected = torch.tensor([3.0, 0.0] if rank == 0 else [0.0, 3.0])
        torch.testing.assert_close(x.grad, expected.view_as(x))


def test_selective_lm_head_sums_lora_gradients_once(tmp_path):
    pytest.importorskip("megatron.core")
    from trainer_rank_test_support import spawn_and_join

    spawn_and_join(
        _selective_gradient_worker,
        ((tmp_path / "gloo").as_uri(),),
        timeout=90,
        failure="selective LM head collective timed out",
    )


@pytest.mark.parametrize("tied", [False, True])
def test_lm_head_lora_respects_dynamic_selective_projection(monkeypatch, tied):
    calls = []

    def gather(x, group):
        calls.append("gather")
        return x

    def copy(x, group):
        calls.append("copy")
        return x

    captured_prefixes: list[str] = []

    def fake_build_lm_head_lora(source: Any, **kwargs: Any) -> torch.nn.Module:
        assert source.weight is weight
        assert source.tp_group is output.tp_group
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
    weight = torch.nn.Parameter(torch.empty(4, 4))
    output.weight = None if tied else weight
    model = SimpleNamespace(
        output_layer=output,
        share_embeddings_and_output_weights=tied,
        shared_embedding_or_output_weight=lambda: weight,
    )
    apply_lm_head_lora([model], rank=2, alpha=4)
    if tied:
        assert output.weight is None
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
