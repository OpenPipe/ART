"""Unit tests for Perf-8-ART fast slot loading.

Covers:
1. Compact distributed key-set validation & caching in
   ``TrainerRank._prepare_adapter_model``,
   ``TrainerRank._validate_checkpoint_consistency``, and
   ``_checkpoint._load_checkpoint`` across replicated (EP=1) and
   EP-sharded multi-rank topologies (real Gloo + in-process).
2. View/identity deduplication during ``_prepare_adapter_model`` tensor
   device/dtype normalization.
3. ``LoRA._adapter_weight`` short-circuiting synchronous ``torch.equal``
   checks on shared-outer aliases/views while still rejecting genuine
   mismatches, plus ``LoRA.load_lora_slot`` non-aliasing guarantees.
4. Synthetic 40,960-key 4-rank EP-sharded Gloo payload-reduction benchmark.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import timedelta
import importlib
import importlib.util
import json
from pathlib import Path
import pickle
import sys
import threading
import time
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from art.trainer_rank import TrainerRank, TrainerRankSlotStateError, _impl
from art.trainer_rank._checkpoint import PreparedCheckpoint, _load_checkpoint


class _FakeLoRASite(torch.nn.Module):
    """Minimal LoRA-like module matching TrainerRank's slot bookkeeping contract."""

    def __init__(
        self,
        prefix: str,
        *,
        expert_ids: tuple[int | None, ...] = (),
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.prefix = prefix
        self.expert_ids = expert_ids
        self.A_T = torch.nn.Parameter(torch.zeros(2, 3, dtype=dtype))
        self.B_T = torch.nn.Parameter(torch.zeros(3, 2, dtype=dtype))
        self._slots: dict[object, list[tuple[str, torch.nn.Parameter]]] = {}

    def _expected_weight_keys(self, suffix: str) -> list[str]:
        if "{expert}" in self.prefix:
            return [
                f"{self.prefix.format(expert=expert)}.{suffix}.weight"
                for expert in self.expert_ids
                if expert is not None
            ]
        return [f"{self.prefix}.{suffix}.weight"]

    def install_slot(self, ref: object) -> None:
        self._slots[ref] = [
            ("lora_A.weight", torch.nn.Parameter(torch.zeros_like(self.A_T))),
            ("lora_B.weight", torch.nn.Parameter(torch.zeros_like(self.B_T))),
        ]

    def _lora_params(self, ref: object) -> list[tuple[str, torch.nn.Parameter]]:
        return list(self._slots.get(ref, ()))

    def lora_slot_params(self, ref: object) -> list[torch.nn.Parameter]:
        return [param for _suffix, param in self._slots.get(ref, ())]


def _make_trainer(
    *modules: torch.nn.Module,
    templates: Mapping[str, torch.Tensor] | None = None,
    loaded_keys_by_slot: dict[str, set[str]] | None = None,
) -> TrainerRank:
    """Create a lightweight TrainerRank suitable for CPU / multi-rank Gloo tests."""
    trainer = TrainerRank.__new__(TrainerRank)
    trainer_any = cast(Any, trainer)
    handler = SimpleNamespace(
        canonicalize_loaded_lora_state=lambda state, _model: state,
    )
    trainer_any.runtime = SimpleNamespace(
        model=list(modules),
        model_support_handler=handler,
        model_identifier=None,
        model_support_spec=None,
        provider=SimpleNamespace(),
    )
    trainer._checkpoint_process_group = None
    trainer._checkpoint_finalize_process_group = None
    trainer._checkpoint_group_lock = threading.Lock()
    trainer._global_lora_adapter_keys_cache = None
    trainer._checkpoint_slots = {}
    trainer._checkpoint_sources = {}
    trainer._checkpoint_slot_writes = {}
    trainer._checkpoint_prefetch_lock = threading.Lock()
    trainer._slot_stack = []
    trainer._default_slot_ref = None
    trainer._pending_slot_graphs = {}

    if templates is not None:
        trainer_any._local_lora_adapter_templates = lambda: dict(templates)
    if loaded_keys_by_slot is not None:
        slot_params: dict[str, tuple[torch.nn.Parameter, ...]] = {}

        def _iter_params(ref: object) -> Any:
            slot_name = cast(Any, ref).name
            if slot_name not in loaded_keys_by_slot:
                return iter(())
            return iter(
                slot_params.setdefault(slot_name, (torch.nn.Parameter(torch.zeros(1)),))
            )

        trainer_any._iter_slot_parameters = _iter_params
        trainer_any._local_parameter_key_groups = lambda name: (
            (tuple(sorted(loaded_keys_by_slot[name])),)
            if name in loaded_keys_by_slot
            else ()
        )
    return trainer


def _load_real_lora_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Import the real ``art.megatron.lora`` module, stubbing missing GPU deps if needed."""
    if (
        importlib.util.find_spec("megatron") is not None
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
    # Ensure stubbed modules do not leak past this test.
    monkeypatch.setitem(sys.modules, "art.megatron.lora", lora_mod)
    return lora_mod


def _make_key_sets(
    *,
    num_layers: int,
    num_experts: int,
    world_size: int,
    ep_sharded: bool,
) -> tuple[list[set[str]], set[str]]:
    """Build realistic Qwen3.6-style MoE + dense key sets per rank."""
    dense_keys = {
        f"base_model.model.model.layers.{layer}.self_attn.{proj}.{factor}.weight"
        for layer in range(num_layers)
        for proj in ("q_proj", "o_proj")
        for factor in ("lora_A", "lora_B")
    }
    experts_per_rank = num_experts // world_size
    per_rank: list[set[str]] = []
    for rank in range(world_size):
        expert_range = (
            range(rank * experts_per_rank, (rank + 1) * experts_per_rank)
            if ep_sharded
            else range(num_experts)
        )
        expert_keys = {
            f"base_model.model.model.layers.{layer}.mlp.experts.{expert}.{proj}.{factor}.weight"
            for layer in range(num_layers)
            for expert in expert_range
            for proj in ("gate_up_proj", "down_proj")
            for factor in ("lora_A", "lora_B")
        }
        per_rank.append(dense_keys | expert_keys)
    global_keys = set().union(*per_rank)
    return per_rank, global_keys


# ---------------------------------------------------------------------------
# 1. Multi-rank real-Gloo equivalence & payload-size tests
# ---------------------------------------------------------------------------


def _multi_rank_equivalence_worker(
    rank: int,
    world_size: int,
    init_method: str,
    scenarios: tuple[str, ...],
    result_path: str,
) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=init_method,
        timeout=timedelta(seconds=60),
    )
    recorded_bytes: list[int] = []
    original_gather = dist.all_gather_object

    def spying_gather(
        output: list[object], value: object, group: dist.ProcessGroup | None = None
    ) -> None:
        recorded_bytes.append(len(pickle.dumps(value)))
        original_gather(output, value, group=group)

    dist.all_gather_object = spying_gather  # type: ignore[assignment]
    try:
        all_results: dict[str, object] = {}
        for scenario in scenarios:
            ep_sharded = scenario.startswith("ep_")
            per_rank_keys, global_keys = _make_key_sets(
                num_layers=2,
                num_experts=8,
                world_size=world_size,
                ep_sharded=ep_sharded,
            )
            local_keys = per_rank_keys[rank]
            templates = {k: torch.zeros(1) for k in local_keys}
            loaded_by_slot: dict[str, set[str]] = {}
            trainer = _make_trainer(
                templates=templates, loaded_keys_by_slot=loaded_by_slot
            )
            adapter_all = {k: torch.zeros(1) for k in global_keys}

            if scenario in ("replicated_valid", "ep_valid"):
                # Cold call #1
                recorded_bytes.clear()
                prepared_1 = trainer._prepare_adapter_model("slot_1", adapter_all)
                assert set(prepared_1) == local_keys
                cold_prepare_bytes = list(recorded_bytes)

                loaded_by_slot["slot_1"] = set(local_keys)
                recorded_bytes.clear()
                params_1 = trainer._validate_checkpoint_consistency(
                    "slot_1", 1, global_keys
                )
                assert len(params_1) == 1
                cold_validate_bytes = list(recorded_bytes)

                # Warm call #2 (same model templates, new slot)
                recorded_bytes.clear()
                prepared_2 = trainer._prepare_adapter_model("slot_2", adapter_all)
                assert set(prepared_2) == local_keys
                warm_prepare_bytes = list(recorded_bytes)

                loaded_by_slot["slot_2"] = set(local_keys)
                recorded_bytes.clear()
                params_2 = trainer._validate_checkpoint_consistency(
                    "slot_2", 1, global_keys
                )
                assert len(params_2) == 1
                warm_validate_bytes = list(recorded_bytes)

                # Extra unknown key rejected with exact message
                bad_adapter = {
                    **adapter_all,
                    "base_model.model.nonexistent.lora_A.weight": torch.zeros(1),
                }
                with pytest.raises(
                    ValueError, match="do not match installed LoRA wrapper sites"
                ):
                    trainer._prepare_adapter_model("slot_bad", bad_adapter)

                # Warm prepare must make ZERO Gloo collectives!
                assert warm_prepare_bytes == []
                # Cold & warm validate must make ONE compact collective (<128 bytes)!
                assert len(cold_validate_bytes) == 1 and cold_validate_bytes[0] < 128
                assert len(warm_validate_bytes) == 1 and warm_validate_bytes[0] < 128
                if scenario == "replicated_valid":
                    # Replicated cold prepare also needs only ONE compact digest!
                    assert len(cold_prepare_bytes) == 1 and cold_prepare_bytes[0] < 128

                payload: object = {
                    "cold_prepare_bytes": cold_prepare_bytes,
                    "cold_validate_bytes": cold_validate_bytes,
                    "warm_prepare_bytes": warm_prepare_bytes,
                    "warm_validate_bytes": warm_validate_bytes,
                }

            elif scenario == "ep_missing_on_one_rank":
                trainer._prepare_adapter_model("slot", adapter_all)
                rank_loaded = set(local_keys)
                if rank == 2:
                    # Drop an expert key exclusively owned by rank 2.
                    victim = next(
                        k for k in sorted(rank_loaded) if ".mlp.experts." in k
                    )
                    rank_loaded.remove(victim)
                loaded_by_slot["slot"] = rank_loaded
                with pytest.raises(
                    TrainerRankSlotStateError, match="inconsistent distributed coverage"
                ):
                    trainer._validate_checkpoint_consistency("slot", 1, global_keys)
                payload = {"raised": True}

            elif scenario == "ep_extra_key_loaded":
                trainer._prepare_adapter_model("slot", adapter_all)
                rank_loaded = set(local_keys)
                if rank == 1:
                    rank_loaded.add("base_model.model.unexpected_loaded.lora_A.weight")
                loaded_by_slot["slot"] = rank_loaded
                with pytest.raises(
                    TrainerRankSlotStateError, match="inconsistent distributed coverage"
                ):
                    trainer._validate_checkpoint_consistency("slot", 1, global_keys)
                payload = {"raised": True}

            elif scenario == "ep_expected_has_extra_key":
                trainer._prepare_adapter_model("slot", adapter_all)
                loaded_by_slot["slot"] = set(local_keys)
                expected_with_extra = global_keys | {
                    "base_model.model.extra_expected.lora_A.weight"
                }
                recorded_bytes.clear()
                with pytest.raises(
                    TrainerRankSlotStateError, match="inconsistent distributed coverage"
                ):
                    trainer._validate_checkpoint_consistency(
                        "slot", 1, expected_with_extra
                    )
                # Even this rejection completes on the compact fast path (<128 bytes).
                assert len(recorded_bytes) == 1 and recorded_bytes[0] < 128
                payload = {"raised": True, "bytes": recorded_bytes}

            elif scenario == "ep_asymmetric_expected_keys":
                trainer._prepare_adapter_model("slot", adapter_all)
                loaded_by_slot["slot"] = set(local_keys)
                if rank == 3:
                    with pytest.raises(
                        TrainerRankSlotStateError,
                        match="inconsistent distributed coverage",
                    ):
                        trainer._validate_checkpoint_consistency(
                            "slot",
                            1,
                            global_keys - {next(iter(sorted(global_keys)))},
                        )
                else:
                    params = trainer._validate_checkpoint_consistency(
                        "slot", 1, global_keys
                    )
                    assert len(params) == 1
                payload = {"ok": True}

            elif scenario in ("replicated_partial_subset", "ep_partial_subset"):
                trainer._prepare_adapter_model("slot", adapter_all)
                # Only load q_proj + gate_up_proj (strict subset of installed templates).
                subset_local = {
                    k for k in local_keys if ".q_proj." in k or ".gate_up_proj." in k
                }
                subset_global = {
                    k for k in global_keys if ".q_proj." in k or ".gate_up_proj." in k
                }
                loaded_by_slot["slot"] = subset_local
                recorded_bytes.clear()
                params = trainer._validate_checkpoint_consistency(
                    "slot", 1, subset_global
                )
                assert len(params) == 1
                if scenario == "replicated_partial_subset":
                    assert len(recorded_bytes) == 1 and recorded_bytes[0] < 128
                # Dropping one key from subset_global must still raise.
                with pytest.raises(
                    TrainerRankSlotStateError, match="inconsistent distributed coverage"
                ):
                    trainer._validate_checkpoint_consistency(
                        "slot", 1, subset_global - {next(iter(sorted(subset_global)))}
                    )
                payload = {"bytes": recorded_bytes}

            elif scenario == "ep_uncached_direct_validate":
                # Call _validate_checkpoint_consistency directly without prior _prepare_adapter_model.
                loaded_by_slot["slot"] = set(local_keys)
                params = trainer._validate_checkpoint_consistency(
                    "slot", 1, global_keys
                )
                assert len(params) == 1
                # And loaded_sites < 1 must still raise.
                with pytest.raises(
                    TrainerRankSlotStateError, match="inconsistent distributed coverage"
                ):
                    trainer._validate_checkpoint_consistency("slot", 0, global_keys)
                payload = {"ok": True}

            else:
                raise AssertionError(f"Unknown scenario {scenario!r}")

            all_results[scenario] = payload
            dist.barrier()

        if rank == 0:
            Path(result_path).write_text(json.dumps(all_results))
    finally:
        dist.all_gather_object = original_gather  # type: ignore[assignment]
        dist.destroy_process_group()


def _run_spawn_test(
    fn: Any, args: tuple[Any, ...], *, nprocs: int, timeout_s: float = 60.0
) -> None:
    context = mp.spawn(fn, args=args, nprocs=nprocs, join=False)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if context.join(timeout=0.5):
            return
    for proc in context.processes:
        proc.terminate()
    pytest.fail(f"multi-rank Gloo test timed out after {timeout_s}s")


def test_distributed_key_validation_equivalence_across_topologies(
    tmp_path: Path,
) -> None:
    scenarios = (
        "replicated_valid",
        "ep_valid",
        "ep_missing_on_one_rank",
        "ep_extra_key_loaded",
        "ep_expected_has_extra_key",
        "ep_asymmetric_expected_keys",
        "replicated_partial_subset",
        "ep_partial_subset",
        "ep_uncached_direct_validate",
    )
    result_file = tmp_path / "equivalence.json"
    _run_spawn_test(
        _multi_rank_equivalence_worker,
        args=(
            4,
            f"file://{tmp_path / 'rdv-equivalence'}",
            scenarios,
            str(result_file),
        ),
        nprocs=4,
    )
    results = json.loads(result_file.read_text())
    assert set(results) == set(scenarios)


def test_prepare_adapter_model_invalidates_cache_when_templates_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    current_templates: dict[str, torch.Tensor] = {
        "layer.0.q_proj.lora_A.weight": torch.zeros(1),
    }
    trainer = _make_trainer()
    monkeypatch.setattr(
        trainer, "_local_lora_adapter_templates", lambda: dict(current_templates)
    )

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    group = cast(dist.ProcessGroup, object())
    trainer._checkpoint_process_group = group
    trainer._checkpoint_finalize_process_group = cast(dist.ProcessGroup, object())

    gather_calls: list[object] = []

    def fake_gather(
        output: list[object], value: object, *, group: object | None = None
    ) -> None:
        gather_calls.append(value)
        output[:] = [value, value]

    monkeypatch.setattr(dist, "all_gather_object", fake_gather)

    # First call populates cache (1 compact digest gather).
    trainer._prepare_adapter_model(
        "s1", {"layer.0.q_proj.lora_A.weight": torch.zeros(1)}
    )
    assert len(gather_calls) == 1

    # Second call with unchanged templates hits cache (0 gathers!).
    trainer._prepare_adapter_model(
        "s2", {"layer.0.q_proj.lora_A.weight": torch.zeros(1)}
    )
    assert len(gather_calls) == 1

    # Mutating local templates invalidates cache and re-gathers.
    current_templates["layer.0.v_proj.lora_A.weight"] = torch.zeros(1)
    trainer._prepare_adapter_model(
        "s3",
        {
            "layer.0.q_proj.lora_A.weight": torch.zeros(1),
            "layer.0.v_proj.lora_A.weight": torch.zeros(1),
        },
    )
    assert len(gather_calls) == 2


def test_prepare_adapter_model_preserves_legacy_set_mock_compatibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trainer = _make_trainer(templates={"local.lora_A.weight": torch.zeros(1)})
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    group = cast(dist.ProcessGroup, object())
    trainer._checkpoint_process_group = group
    trainer._checkpoint_finalize_process_group = cast(dist.ProcessGroup, object())

    def legacy_gather(
        values: list[object], local: object, *, group: object | None = None
    ) -> None:
        assert group is trainer._checkpoint_process_group
        values[:] = [local, {"remote.lora_A.weight"}]

    monkeypatch.setattr(dist, "all_gather_object", legacy_gather)

    prepared = trainer._prepare_adapter_model(
        "student",
        {
            "local.lora_A.weight": torch.ones(1),
            "remote.lora_A.weight": torch.ones(1),
        },
    )
    assert set(prepared) == {"local.lora_A.weight"}


def test_prepare_adapter_model_deduplicates_shared_tensor_conversions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keys = [
        f"base_model.model.layers.0.mlp.experts.{e}.gate_up_proj.lora_A.weight"
        for e in range(64)
    ]
    templates = {k: torch.zeros(2, 4, dtype=torch.bfloat16) for k in keys}
    trainer = _make_trainer(templates=templates)

    shared_src = torch.randn(4, 2, dtype=torch.float32)
    # Mix exact same tensor object and alias views of the exact same storage.
    adapter = {
        k: (shared_src if i % 2 == 0 else shared_src.view_as(shared_src))
        for i, k in enumerate(keys)
    }

    to_calls = 0
    original_to = torch.Tensor.to

    def counting_to(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal to_calls
        to_calls += 1
        return original_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", counting_to)

    prepared = trainer._prepare_adapter_model("shared", adapter, canonicalized=True)

    # All 64 shared keys should be converted ONCE and preserve tensor identity!
    assert to_calls == 1
    first = prepared[keys[0]]
    assert first.dtype == torch.bfloat16
    assert all(prepared[k] is first for k in keys[1:])

    # Distinct tensors with different values are converted independently.
    other = torch.randn(4, 2, dtype=torch.float32)
    adapter[keys[-1]] = other
    to_calls = 0
    prepared2 = trainer._prepare_adapter_model("mixed", adapter, canonicalized=True)
    assert to_calls == 2
    assert prepared2[keys[-1]] is not prepared2[keys[0]]
    torch.testing.assert_close(prepared2[keys[-1]], other.to(torch.bfloat16))


def test_load_checkpoint_slot_skips_redundant_prepare_when_already_prepared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trainer = _make_trainer(templates={"k": torch.zeros(1)})
    prepare_calls = 0

    def fail_prepare(*_args: Any, **_kwargs: Any) -> dict[str, torch.Tensor]:
        nonlocal prepare_calls
        prepare_calls += 1
        return {"k": torch.zeros(1)}

    monkeypatch.setattr(trainer, "_prepare_adapter_model", fail_prepare)
    monkeypatch.setattr(trainer, "_guard_slot_can_load", lambda *_args: None)
    monkeypatch.setattr(trainer, "_compact_lora_slot_keys", lambda: None)

    fake_lora: Any = ModuleType("art.megatron.lora")
    seen_adapter: dict[str, torch.Tensor] = {}

    def fake_load_into(
        _model: object,
        _ref: object,
        adapter_model: dict[str, torch.Tensor],
        **_kwargs: Any,
    ) -> int:
        seen_adapter.update(adapter_model)
        return 1

    fake_lora.load_lora_slot_into_model = fake_load_into
    fake_lora.LoRASlotRef = lambda kind, name: SimpleNamespace(kind=kind, name=name)
    monkeypatch.setitem(sys.modules, "art.megatron.lora", fake_lora)

    loaded = trainer._load_checkpoint_slot(
        "slot", {"k": torch.ones(2)}, alpha=1.0, _prepared=True
    )
    assert loaded == 1
    assert prepare_calls == 0
    torch.testing.assert_close(seen_adapter["k"], torch.ones(2))


def test_checkpoint_load_uses_compact_key_union_instead_of_string_tuple_gather(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keys = {f"layer.0.q_proj.lora_{f}.weight" for f in ("A", "B")}
    templates: dict[str, torch.Tensor] = {k: torch.zeros(2, 2) for k in keys}
    loaded_by_slot: dict[str, set[str]] = {}
    trainer = _make_trainer(templates=templates, loaded_keys_by_slot=loaded_by_slot)
    monkeypatch.setattr(trainer, "_guard_slot_can_load", lambda *_args: None)
    monkeypatch.setattr(
        trainer, "_validate_loaded_checkpoint_config", lambda *_args: None
    )

    def fake_load_slot(
        name: str,
        adapter_model: Mapping[str, torch.Tensor],
        *,
        alpha: float,
        _prepared: bool = False,
    ) -> int:
        assert _prepared is True
        loaded_by_slot[name] = set(adapter_model)
        return 1

    monkeypatch.setattr(trainer, "_load_checkpoint_slot", fake_load_slot)
    monkeypatch.setattr("art.trainer_rank._checkpoint._slot_snapshot", lambda _t: ())
    monkeypatch.setattr("art.trainer_rank._checkpoint._commit_slot", lambda *_a: None)
    monkeypatch.setattr(
        "art.trainer_rank._checkpoint._load_adapter",
        lambda _t, _s, local: {k: torch.ones(2, 2) for k in local},
    )

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda *_a: 2)
    group = cast(dist.ProcessGroup, object())
    trainer._checkpoint_process_group = group
    trainer._checkpoint_finalize_process_group = cast(dist.ProcessGroup, object())

    gathered_values: list[object] = []

    def fake_gather(
        output: list[object], value: object, *, group: object | None = None
    ) -> None:
        gathered_values.append(value)
        output[:] = [value, value]

    monkeypatch.setattr(dist, "all_gather_object", fake_gather)

    source = PreparedCheckpoint(
        path=tmp_path,
        config={
            "base_model_name_or_path": "test/model",
            "r": 2,
            "lora_alpha": 4,
            "target_modules": ["q_proj"],
        },
        keys=tuple(sorted(keys)),
        manifest=None,
        digest="digest-same",
    )
    _load_checkpoint(trainer, source, "student")

    # Never gathered a tuple/set of raw key strings!
    for value in gathered_values:
        if isinstance(value, (tuple, list, set)):
            assert not any(isinstance(x, str) and "lora_A" in x for x in value), (
                f"unexpected raw key-string gather payload: {value!r}"
            )


# ---------------------------------------------------------------------------
# 2. LoRA._adapter_weight & LoRA.load_lora_slot unit tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "projection,shared_suffix", [("gate_up_proj", "lora_A"), ("down_proj", "lora_B")]
)
def test_lora_adapter_weight_short_circuits_torch_equal_on_aliases_and_catches_mismatch(
    monkeypatch: pytest.MonkeyPatch,
    projection: str,
    shared_suffix: str,
) -> None:
    lm = _load_real_lora_module(monkeypatch)
    num_experts = 64
    layout = lm.LoraLayout(expert="shared_outer")
    prefix = f"base_model.model.model.layers.0.mlp.experts.{{expert}}.{projection}"
    lora = lm.LoRA(
        prefix,
        in_features=8,
        out_features=6,
        rank=4,
        alpha=8.0,
        dtype=torch.float32,
        device=torch.device("cpu"),
        num_local_experts=num_experts,
        lora_layout=layout,
    )

    keys = lora._expected_weight_keys(shared_suffix)
    assert len(keys) == num_experts
    shape = (4, 8) if shared_suffix == "lora_A" else (6, 4)
    base = torch.randn(*shape)

    equal_calls = 0
    original_equal = torch.equal

    def counting_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
        nonlocal equal_calls
        equal_calls += 1
        return original_equal(a, b)

    monkeypatch.setattr(torch, "equal", counting_equal)

    # Case 1: Same Tensor object (`weight is first`) -> 0 torch.equal calls!
    same_obj_adapter = {k: base for k in keys}
    out = lora._adapter_weight(same_obj_adapter, suffix=shared_suffix)
    assert equal_calls == 0
    assert tuple(out.shape) == (1, shape[1], shape[0])
    torch.testing.assert_close(out[0], base.T, rtol=0, atol=0)

    # Case 2: Distinct Tensor objects that are identical strided views -> 0 torch.equal calls!
    backing = torch.randn(shape[0] + 2, shape[1])
    sliced = backing[1 : shape[0] + 1]
    alias_view_adapter = {k: backing[1 : shape[0] + 1] for k in keys}
    assert alias_view_adapter[keys[0]] is not alias_view_adapter[keys[1]]
    out_alias = lora._adapter_weight(alias_view_adapter, suffix=shared_suffix)
    assert equal_calls == 0
    torch.testing.assert_close(out_alias[0], sliced.T, rtol=0, atol=0)

    # Case 3: Different storage offset into SAME backing tensor -> must NOT alias, must reject!
    offset_mismatch = dict(alias_view_adapter)
    offset_mismatch[keys[-1]] = backing[2 : shape[0] + 2]
    with pytest.raises(ValueError, match="cannot load independent"):
        lora._adapter_weight(offset_mismatch, suffix=shared_suffix)
    assert equal_calls == 1

    # Case 4: Negated view of same tensor -> must NOT alias, must reject!
    equal_calls = 0
    neg_mismatch = dict(same_obj_adapter)
    neg_mismatch[keys[10]] = base.neg()
    with pytest.raises(ValueError, match="cannot load independent"):
        lora._adapter_weight(neg_mismatch, suffix=shared_suffix)
    assert equal_calls == 1

    # Case 5: Cloned identical tensors -> checks equality and succeeds!
    equal_calls = 0
    cloned_same = {k: base.clone() for k in keys}
    out_cloned = lora._adapter_weight(cloned_same, suffix=shared_suffix)
    assert equal_calls == num_experts - 1
    torch.testing.assert_close(out_cloned[0], base.T, rtol=0, atol=0)

    # Case 6: Genuinely different weight in one expert -> must raise ValueError!
    equal_calls = 0
    perturbed = dict(same_obj_adapter)
    diff = base.clone()
    diff[0, 0] += 1e-3
    perturbed[keys[37]] = diff
    with pytest.raises(ValueError, match="cannot load independent"):
        lora._adapter_weight(perturbed, suffix=shared_suffix)
    assert equal_calls == 1

    # Case 7: Different shape in one expert -> must raise ValueError!
    equal_calls = 0
    bad_shape = dict(same_obj_adapter)
    bad_shape[keys[1]] = torch.zeros(shape[0] + 1, shape[1])
    with pytest.raises(ValueError, match="cannot load independent"):
        lora._adapter_weight(bad_shape, suffix=shared_suffix)
    assert equal_calls == 1


def test_same_tensor_view_and_batched_shared_weight_equality_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lm = _load_real_lora_module(monkeypatch)
    t = torch.randn(4, 8)
    assert lm._same_tensor_view(t, t)
    assert lm._same_tensor_view(t, t.view(4, 8))
    assert not lm._same_tensor_view(t, t.clone())
    assert not lm._same_tensor_view(t, t.T)
    assert not lm._same_tensor_view(t, t.neg())
    # Distinct meta tensors both have data_ptr() == 0 and must NOT be treated as aliases.
    m1 = torch.empty(4, 8, device="meta")
    m2 = torch.empty(4, 8, device="meta")
    assert lm._same_tensor_view(m1, m1)
    assert not lm._same_tensor_view(m1, m2)
    # Empty tensors with identical metadata match.
    e1 = torch.empty(0, 8)
    e2 = torch.empty(0, 8)
    assert lm._same_tensor_view(e1, e2)
    # NaN in distinct cloned tensors is rejected.
    nan_t = torch.tensor([[float("nan"), 1.0]])
    assert not lm._all_shared_weights_equal(nan_t, [nan_t.clone()])


@pytest.mark.parametrize("rank", [1, 4])
@pytest.mark.parametrize("expert_layout", ["per_expert", "shared_outer"])
def test_load_lora_slot_owns_independent_storage_without_aliasing_input(
    monkeypatch: pytest.MonkeyPatch,
    rank: int,
    expert_layout: str,
) -> None:
    lm = _load_real_lora_module(monkeypatch)
    layout = lm.LoraLayout(expert=expert_layout)
    lora = lm.LoRA(
        "base_model.model.layers.0.mlp.experts.{expert}.gate_up_proj",
        in_features=6,
        out_features=5,
        rank=rank,
        alpha=2.0,
        dtype=torch.float32,
        device=torch.device("cpu"),
        num_local_experts=4,
        lora_layout=layout,
    )
    shared_a = torch.randn(rank, 6)
    adapter: dict[str, torch.Tensor] = {}
    for e in range(4):
        adapter[
            f"base_model.model.layers.0.mlp.experts.{e}.gate_up_proj.lora_A.weight"
        ] = shared_a if expert_layout == "shared_outer" else torch.randn(rank, 6)
        adapter[
            f"base_model.model.layers.0.mlp.experts.{e}.gate_up_proj.lora_B.weight"
        ] = torch.randn(5, rank)

    expected_a = {
        k: v.clone() for k, v in adapter.items() if k.endswith(".lora_A.weight")
    }
    expected_b = {
        k: v.clone() for k, v in adapter.items() if k.endswith(".lora_B.weight")
    }

    ref = lm.LoRASlotRef("checkpoint", "s1")
    assert lora.load_lora_slot(ref, adapter, alpha=2.0, requires_grad=True)
    slot = lora._slot(ref)
    assert slot is not None

    # Mutating caller's input tensors must NOT alter loaded slot parameters.
    for tensor in adapter.values():
        tensor.fill_(999.0)
    if expert_layout == "shared_outer":
        first_key = next(iter(expected_a))
        torch.testing.assert_close(slot.A_T.data[0], expected_a[first_key].T)
    else:
        for e in range(4):
            key = (
                f"base_model.model.layers.0.mlp.experts.{e}.gate_up_proj.lora_A.weight"
            )
            torch.testing.assert_close(slot.A_T.data[e], expected_a[key].T)
    for e in range(4):
        key = f"base_model.model.layers.0.mlp.experts.{e}.gate_up_proj.lora_B.weight"
        torch.testing.assert_close(slot.B_T.data[e], expected_b[key].T)

    # Also verify dense (non-expert) LoRA non-aliasing, including rank=1 contiguous .T
    # and expanded 0-stride views.
    dense = lm.LoRA(
        "base_model.model.layers.0.self_attn.q_proj",
        in_features=6,
        out_features=5,
        rank=rank,
        alpha=2.0,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    dense_a = torch.randn(rank, 6)
    dense_b = torch.tensor(3.0).expand(5, rank)
    dense_adapter = {
        "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": dense_a,
        "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": dense_b,
    }
    expected_dense_a = dense_a.clone()
    assert dense.load_lora_slot(ref, dense_adapter, alpha=2.0, requires_grad=True)
    dense_slot = dense._slot(ref)
    assert dense_slot is not None
    dense_a.fill_(-123.0)
    torch.testing.assert_close(dense_slot.A_T.data, expected_dense_a.T)
    torch.testing.assert_close(dense_slot.B_T.data, torch.full((rank, 5), 3.0))


def test_lora_expected_weight_keys_cache_tracks_prefix_and_expert_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lm = _load_real_lora_module(monkeypatch)
    lora = lm.LoRA(
        "layer.0.experts.{expert}.down_proj",
        in_features=4,
        out_features=4,
        rank=2,
        alpha=4.0,
        dtype=torch.float32,
        device=torch.device("cpu"),
        num_local_experts=3,
    )
    first = lora._expected_weight_keys_tuple("lora_A")
    second = lora._expected_weight_keys_tuple("lora_A")
    assert first is second
    assert first == (
        "layer.0.experts.0.down_proj.lora_A.weight",
        "layer.0.experts.1.down_proj.lora_A.weight",
        "layer.0.experts.2.down_proj.lora_A.weight",
    )

    lora.bind_expert_layout((10, None, 12), ())
    rebound = lora._expected_weight_keys_tuple("lora_A")
    assert rebound == (
        "layer.0.experts.10.down_proj.lora_A.weight",
        "layer.0.experts.12.down_proj.lora_A.weight",
    )

    lora.adapter_model_prefix = "layer.1.experts.{expert}.down_proj"
    renamed = lora._expected_weight_keys_tuple("lora_A")
    assert renamed == (
        "layer.1.experts.10.down_proj.lora_A.weight",
        "layer.1.experts.12.down_proj.lora_A.weight",
    )


# ---------------------------------------------------------------------------
# 3. Synthetic 40,960-key 4-rank EP-sharded Gloo payload-reduction benchmark
# ---------------------------------------------------------------------------


def _benchmark_40k_worker(
    rank: int,
    world_size: int,
    init_method: str,
    result_path: str,
) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=init_method,
        timeout=timedelta(seconds=60),
    )
    try:
        # 40 layers x 256 experts x 2 projections x 2 factors = 40,960 expert keys
        # + 40 layers x 2 dense projections x 2 factors = 160 dense keys = 41,120 global keys.
        per_rank_keys, global_keys = _make_key_sets(
            num_layers=40,
            num_experts=256,
            world_size=world_size,
            ep_sharded=True,
        )
        local_keys = per_rank_keys[rank]
        shared_dummy = torch.zeros(1)
        templates = dict.fromkeys(local_keys, shared_dummy)
        adapter_global = dict.fromkeys(global_keys, shared_dummy)
        loaded_by_slot = {"slot": set(local_keys)}
        trainer = _make_trainer(templates=templates, loaded_keys_by_slot=loaded_by_slot)
        group = trainer._checkpoint_group()

        # Baseline: old 40K-key all_gather_object (2 gathers: prepare + validate).
        dist.barrier(group=group)
        baseline_payload_bytes = len(pickle.dumps(set(local_keys))) * 2
        t0 = time.perf_counter()
        g1: list[set[str] | None] = [None] * world_size
        dist.all_gather_object(g1, set(local_keys), group=group)
        _ = set().union(*(v for v in g1 if v is not None))
        g2: list[set[str] | None] = [None] * world_size
        dist.all_gather_object(g2, set(local_keys), group=group)
        _ = set().union(*(v for v in g2 if v is not None))
        baseline_ms = (time.perf_counter() - t0) * 1e3

        # Spy on optimized Gloo payload bytes.
        bytes_log: list[int] = []
        original_gather = dist.all_gather_object

        def spying_gather(
            output: list[object], value: object, group: dist.ProcessGroup | None = None
        ) -> None:
            bytes_log.append(len(pickle.dumps(value)))
            original_gather(output, value, group=group)

        dist.all_gather_object = spying_gather  # type: ignore[assignment]
        try:
            # Cold load (populates global template cache once).
            dist.barrier(group=group)
            bytes_log.clear()
            t0 = time.perf_counter()
            prepared_cold = trainer._prepare_adapter_model(
                "slot", adapter_global, canonicalized=True
            )
            params_cold = trainer._validate_checkpoint_consistency(
                "slot", 1, global_keys
            )
            cold_ms = (time.perf_counter() - t0) * 1e3
            cold_bytes = sum(bytes_log)
            assert len(prepared_cold) == len(local_keys) and len(params_cold) == 1

            # Warm load (steady-state load_active_slot).
            dist.barrier(group=group)
            bytes_log.clear()
            t0 = time.perf_counter()
            prepared_warm = trainer._prepare_adapter_model(
                "slot", adapter_global, canonicalized=True
            )
            params_warm = trainer._validate_checkpoint_consistency(
                "slot", 1, global_keys
            )
            warm_ms = (time.perf_counter() - t0) * 1e3
            warm_bytes = sum(bytes_log)
            warm_calls = len(bytes_log)
            assert len(prepared_warm) == len(local_keys) and len(params_warm) == 1
        finally:
            dist.all_gather_object = original_gather  # type: ignore[assignment]

        if rank == 0:
            Path(result_path).write_text(
                json.dumps(
                    {
                        "total_global_keys": len(global_keys),
                        "local_keys_per_rank": len(local_keys),
                        "baseline_bytes_per_rank": baseline_payload_bytes,
                        "cold_bytes_per_rank": cold_bytes,
                        "warm_bytes_per_rank": warm_bytes,
                        "warm_collective_calls": warm_calls,
                        "baseline_ms": baseline_ms,
                        "cold_ms": cold_ms,
                        "warm_ms": warm_ms,
                    }
                )
            )
    finally:
        dist.destroy_process_group()


def test_synthetic_40k_4rank_gloo_payload_reduction(tmp_path: Path) -> None:
    result_file = tmp_path / "bench_40k.json"
    _run_spawn_test(
        _benchmark_40k_worker,
        args=(4, f"file://{tmp_path / 'rdv-bench-40k'}", str(result_file)),
        nprocs=4,
        timeout_s=90.0,
    )
    metrics = json.loads(result_file.read_text())
    assert metrics["total_global_keys"] == 41_120
    assert metrics["local_keys_per_rank"] == 10_400
    # Baseline pickled ~1.5 MB per rank across the 2 all_gather_object calls.
    assert metrics["baseline_bytes_per_rank"] > 1_400_000
    # Cold load compresses by >20x even when populating the EP cache once.
    assert metrics["cold_bytes_per_rank"] < metrics["baseline_bytes_per_rank"] // 20
    # Warm load uses 1 tiny ~70-byte collective (>10,000x payload reduction!).
    assert metrics["warm_collective_calls"] == 1
    assert metrics["warm_bytes_per_rank"] < 128
    assert _impl._key_set_digest({"a", "b"})[0] == 2


def test_5040_shared_outer_expert_checks_make_zero_torch_equal_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulate Qwen3.6-35B-A3B EP=4: 40 layers x 64 local experts x 2 shared factors."""
    lm = _load_real_lora_module(monkeypatch)
    layout = lm.LoraLayout(expert="shared_outer")
    equal_calls = 0
    original_equal = torch.equal

    def counting_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
        nonlocal equal_calls
        equal_calls += 1
        return original_equal(a, b)

    monkeypatch.setattr(torch, "equal", counting_equal)

    shared_a = torch.randn(4, 8)
    shared_b = torch.randn(8, 4)
    checked_pairs = 0
    for layer in range(40):
        for proj, suffix, shared in (
            ("gate_up_proj", "lora_A", shared_a),
            ("down_proj", "lora_B", shared_b),
        ):
            lora = lm.LoRA(
                f"base_model.model.layers.{layer}.mlp.experts.{{expert}}.{proj}",
                in_features=8,
                out_features=8,
                rank=4,
                alpha=8.0,
                dtype=torch.float32,
                device=torch.device("cpu"),
                num_local_experts=64,
                lora_layout=layout,
            )
            keys = lora._expected_weight_keys_tuple(suffix)
            adapter = dict.fromkeys(keys, shared)
            out = lora._adapter_weight(adapter, suffix=suffix)
            assert out.shape == (1, 8, 4) if suffix == "lora_A" else (1, 4, 8)
            checked_pairs += len(keys) - 1

    assert checked_pairs == 40 * 2 * 63 == 5_040
    assert equal_calls == 0
