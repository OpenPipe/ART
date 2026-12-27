"""TrainerRank checkpoint-slot bookkeeping: prefetch registry, slot
loading and validation, the slot stack, and slot-graph liveness guards.

These are ``TrainerRank`` method bodies moved out of ``_impl`` verbatim: each
function takes the owning rank as ``self`` and ``TrainerRank`` binds them as
methods, so ``self._x(...)`` dispatch and per-instance overrides keep working.

Module globals the bodies used to read from ``_impl`` (``torch``, ``dist``,
sibling helpers) are still resolved through ``_impl`` at call time, so tests
that patch ``_impl.torch`` and friends keep intercepting them; only pure
stdlib helpers are imported here directly. Referencing ``_impl`` as a module
also lets the circular import resolve lazily.
"""

from __future__ import annotations

import asyncio
from collections.abc import (
    Callable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from collections.abc import (
    Set as AbstractSet,
)
from concurrent.futures import Future
from contextlib import AbstractContextManager, ExitStack, contextmanager
from copy import deepcopy
from typing import TYPE_CHECKING, Literal, cast
import weakref

from art.trainer_rank import _impl

if TYPE_CHECKING:
    import torch
    import torch.distributed as dist

    from art.megatron.lora import LoRASlotRef
    from art.trainer_rank._checkpoint import PreparedCheckpoint
    from art.trainer_rank._impl import (
        AdapterSelection,
        AnyForwardInput,
        AnyForwardOutput,
        MaterializedCheckpoint,
        TrainerRank,
        _AdapterConfig,
    )


def _resolve_custom_checkpoint(self: TrainerRank, checkpoint: AdapterSelection) -> str:
    if checkpoint is _impl.Unset:
        ref = self._slot_stack[-1] if self._slot_stack else self._default_slot_ref
        name = None if ref is None else ref.name
    else:
        name = cast(str | None, checkpoint)
    if name is None:
        raise _impl.TrainerRankSlotStateError(
            "Custom checkpoint objects require a loaded named checkpoint"
        )
    self._ensure_checkpoint_slots((name,))
    if name not in self._checkpoint_slots:
        raise _impl.TrainerRankSlotStateError(f"Unknown checkpoint: {name!r}")
    return name


def prefetch_checkpoints(
    self: TrainerRank, *checkpoints: str | MaterializedCheckpoint
) -> asyncio.Task[None]:
    futures = []
    for checkpoint in checkpoints:
        logical, source = self._checkpoint_source(checkpoint)
        assert logical is not None and source is not None
        with self._checkpoint_prefetch_lock:
            remembered = logical in self._checkpoint_sources
        if remembered:
            # Already admitted; demand owns preparation and its disk lease.
            if isinstance(checkpoint, _impl.MaterializedCheckpoint):
                raise self._slot_state_error(
                    "Cannot replace an immutable checkpoint source"
                )
            continue
        futures.append(self._register_checkpoint_prefetch(logical, source))

    async def prefetch() -> None:
        await asyncio.gather(
            *(self._await_checkpoint_prefetch(future) for future in futures)
        )

    return asyncio.create_task(prefetch())


def _register_checkpoint_prefetch(
    self: TrainerRank,
    checkpoint: str,
    source: str,
    prepare: Callable[[], PreparedCheckpoint] | None = None,
) -> Future[PreparedCheckpoint] | Future[None]:
    key = self._checkpoint_source_key(source)
    with self._checkpoint_prefetch_lock:
        if checkpoint in self._checkpoint_sources:
            admitted: Future[None] = Future()
            admitted.set_result(None)
            return admitted
        previous = self._checkpoint_prefetch_sources.get(checkpoint)
        self._checkpoint_prefetch_sources[checkpoint] = key
        if (
            previous is not None
            and previous != key
            and previous not in self._checkpoint_prefetch_sources.values()
        ):
            self._checkpoint_prefetches.pop(previous, None)
        future = self._checkpoint_prefetches.get(key)
        if future is None or (
            future.done() and (future.cancelled() or future.exception() is not None)
        ):
            if prepare is None:
                from ._checkpoint import prepare_checkpoint

                prepare = lambda: prepare_checkpoint(key)
            future = _impl._checkpoint_prefetch_executor().submit(prepare)
            self._checkpoint_prefetches[key] = future
        return future


@contextmanager
def _checkpoint_slot_write(
    self: TrainerRank, checkpoint: str, owner: object = None
) -> Iterator[
    tuple[str, Callable[[], AbstractContextManager[PreparedCheckpoint]], bool] | None
]:
    """Reserve slot publication without holding a lock over I/O or collectives."""
    with self._checkpoint_prefetch_lock:
        descriptor = self._checkpoint_sources.get(checkpoint)
        if owner is not _impl.Unset and descriptor is not owner:
            raise self._slot_state_error(
                f"Checkpoint {checkpoint!r} belongs to an immutable source"
            )
        self._checkpoint_slot_writes[checkpoint] = (
            self._checkpoint_slot_writes.get(checkpoint, 0) + 1
        )
    try:
        yield descriptor
    finally:
        with self._checkpoint_prefetch_lock:
            remaining = self._checkpoint_slot_writes[checkpoint] - 1
            if remaining:
                self._checkpoint_slot_writes[checkpoint] = remaining
            else:
                del self._checkpoint_slot_writes[checkpoint]


def _register_checkpoint_source(
    self: TrainerRank,
    checkpoint: str,
    source: str,
    prepare: Callable[[], AbstractContextManager[PreparedCheckpoint]],
    *,
    forward_only: bool = True,
) -> None:
    """Remember immutable state without preparing tensors or entering collectives.

    The preparation context owns its backing files through transactional loading.
    Unlike a prefetch result, this small descriptor survives cache eviction.
    """
    if not checkpoint or not source or not callable(prepare):
        raise ValueError("Checkpoint source requires a name, identity and preparation")
    with self._checkpoint_prefetch_lock:
        previous = self._checkpoint_sources.get(checkpoint)
        if previous is None and checkpoint in self._checkpoint_slot_writes:
            raise self._slot_state_error(
                f"Checkpoint {checkpoint!r} has an in-flight slot publication"
            )
        if previous is not None and (previous[0], previous[2]) != (
            source,
            forward_only,
        ):
            raise self._slot_state_error("Immutable checkpoint source changed")
        slot = self._checkpoint_slots.get(checkpoint)
        if slot is not None and (
            previous is None or forward_only and not slot.snapshot
        ):
            raise self._slot_state_error(
                f"Checkpoint {checkpoint!r} is already loaded with different ownership"
            )
        if previous is None:
            self._checkpoint_sources[checkpoint] = (source, prepare, forward_only)
        key = self._checkpoint_prefetch_sources.pop(checkpoint, None)
        if key is not None and key not in self._checkpoint_prefetch_sources.values():
            # Controls/workers retain their own Future and pin custody.
            self._checkpoint_prefetches.pop(key, None)


def _checkpoint_prefetch_waiter(
    self: TrainerRank, *checkpoints: str
) -> asyncio.Task[None]:
    with self._checkpoint_prefetch_lock:
        futures = [
            self._checkpoint_prefetches[self._checkpoint_prefetch_sources[name]]
            for name in checkpoints
            if name not in self._checkpoint_sources
        ]

    async def wait() -> None:
        await asyncio.gather(
            *(self._await_checkpoint_prefetch(future) for future in futures)
        )

    return asyncio.create_task(wait())


def _prefetched_checkpoint(self: TrainerRank, checkpoint: str) -> PreparedCheckpoint:
    with self._checkpoint_prefetch_lock:
        key = self._checkpoint_prefetch_sources.get(checkpoint)
        future = None if key is None else self._checkpoint_prefetches.get(key)
    if future is None:
        raise _impl.TrainerRankSlotStateError(
            f"Checkpoint {checkpoint!r} has not been prefetched"
        )
    return future.result()


def _load_registered_checkpoint(self: TrainerRank, checkpoint: str) -> None:
    from . import _checkpoint

    group = _checkpoint._ensure_group(self)
    with ExitStack() as backing:
        # Freeze ownership before an eager load can publish a resident slot.
        descriptor = backing.enter_context(
            self._checkpoint_slot_write(checkpoint, _impl.Unset)
        )
        identity = None if descriptor is None else (descriptor[0], descriptor[2])
        if any(value != identity for value in _checkpoint._gather(identity, group)):
            raise self._slot_state_error("Checkpoint source differs across ranks")
        source: PreparedCheckpoint | None = None
        error: BaseException | None = None
        try:
            slot = self._checkpoint_slots.get(checkpoint)
            if (
                descriptor is not None
                and descriptor[2]
                and slot is not None
                and not slot.snapshot
            ):
                raise self._slot_state_error(
                    f"Immutable checkpoint {checkpoint!r} has a mutable resident slot"
                )
            source = (
                self._prefetched_checkpoint(checkpoint)
                if descriptor is None
                else backing.enter_context(descriptor[1]())
            )
        except BaseException as exc:
            error = exc
        _checkpoint.raise_distributed(error, "prepare checkpoint", group)
        assert source is not None
        forward_only = (
            checkpoint in self._snapshot_checkpoint_names
            if descriptor is None
            else descriptor[2]
        )
        if forward_only:
            _checkpoint.load_checkpoint(
                self,
                source,
                checkpoint,
                forward_only=True,
                **({"_source_owner": descriptor} if descriptor is not None else {}),
            )
            self._snapshot_checkpoint_names.add(checkpoint)
        else:
            _checkpoint.load_checkpoint(
                self,
                source,
                checkpoint,
                **({"_source_owner": descriptor} if descriptor is not None else {}),
            )


def _checkpoint_snapshot_state(
    self: TrainerRank, requested: Sequence[str]
) -> tuple[set[str], tuple[str, ...], set[str], int]:
    """Collect cache status alongside the existing request-name gather."""
    protected: set[str | None] = set(requested)
    protected.update(ref.name for ref in self._slot_stack)
    if self._default_slot_ref is not None:
        protected.add(self._default_slot_ref.name)
    with self._checkpoint_prefetch_lock:
        remembered = {
            name
            for name in (*requested, *self._checkpoint_snapshot_lru)
            if (descriptor := self._checkpoint_sources.get(name)) is not None
            and descriptor[2]
        }
    resident = {
        name
        for name in remembered
        if (slot := self._checkpoint_slots.get(name)) is not None and slot.snapshot
    }
    eligible = tuple(
        name
        for name in self._checkpoint_snapshot_lru
        if name in resident
        and name not in protected
        # Custom objects can escape to callers without a live autograd graph.
        # Until handles have explicit liveness tracking, retain these slots.
        and not self._checkpoint_slots[name].custom
        and not self._has_live_slot_graph(self._slot_ref(name))
    )
    return (
        resident,
        eligible,
        set(requested) & remembered,
        self._checkpoint_snapshot_cache_size,
    )


def _trim_checkpoint_snapshots(
    self: TrainerRank,
    states: Sequence[tuple[set[str], tuple[str, ...], set[str], int]],
) -> None:
    """Bound reloadable snapshot residency, preserving selected or held state."""
    retained = set.union(
        *(resident | requested for resident, _, requested, _ in states)
    )
    limit = min(limit for _, _, _, limit in states)
    for name in states[0][1]:
        if len(retained) <= limit:
            break
        if all(
            name in names and name in candidates for names, candidates, _, _ in states
        ):
            self._discard_snapshot_checkpoint(name)
            self._checkpoint_snapshot_lru.pop(name, None)
            retained.discard(name)


def _ensure_checkpoint_slots(self: TrainerRank, checkpoints: Iterable[str]) -> None:
    from . import _checkpoint

    requested = tuple(dict.fromkeys(checkpoints))
    with self._checkpoint_mutation_lock:
        group = _checkpoint._ensure_group(self)
        choices = _checkpoint._gather(
            (requested, self._checkpoint_snapshot_state(requested)), group
        )
        names = sorted({name for rank_names, _cache in choices for name in rank_names})
        self._trim_checkpoint_snapshots([cache for _names, cache in choices])
        for name in names:
            with self._checkpoint_prefetch_lock:
                descriptor = self._checkpoint_sources.get(name)
                state = (
                    name in self._checkpoint_slots,
                    name in self._checkpoint_prefetch_sources or descriptor is not None,
                    None if descriptor is None else (descriptor[0], descriptor[2]),
                )
            states = _checkpoint._gather(state, group)
            if len({identity for _loaded, _prefetched, identity in states}) != 1:
                raise self._slot_state_error(
                    f"Checkpoint {name!r} source differs across ranks"
                )
            if all(loaded for loaded, _prefetched, _identity in states):
                error = (
                    self._slot_state_error(
                        f"Immutable checkpoint {name!r} has a mutable resident slot"
                    )
                    if descriptor is not None
                    and descriptor[2]
                    and not self._checkpoint_slots[name].snapshot
                    else None
                )
                if descriptor is not None:
                    _checkpoint.raise_distributed(
                        error, "validate checkpoint source", group
                    )
            elif any(loaded for loaded, _prefetched, _identity in states):
                if descriptor is None or not descriptor[2]:
                    raise _impl.TrainerRankSlotStateError(
                        f"Checkpoint {name!r} is not loaded consistently across ranks"
                    )
                slot = self._checkpoint_slots.get(name)
                _checkpoint.raise_distributed(
                    self._slot_state_error(
                        f"Cannot reload checkpoint {name!r} with retained custom objects"
                    )
                    if slot is not None and slot.custom
                    else None,
                    "reload checkpoint source",
                    group,
                )
                _checkpoint.discard_snapshot_checkpoint(self, name, allow_missing=True)
                self._load_registered_checkpoint(name)
            elif not all(prefetched for _loaded, prefetched, _identity in states):
                raise _impl.TrainerRankSlotStateError(
                    f"Explicit selection references unloaded checkpoint {name!r}; "
                    "it has not been prefetched on every rank"
                )
            else:
                self._load_registered_checkpoint(name)
            if (
                name in self._checkpoint_sources
                and self._checkpoint_slots[name].snapshot
            ):
                self._checkpoint_snapshot_lru.pop(name, None)
                self._checkpoint_snapshot_lru[name] = None


def load_checkpoint(
    self: TrainerRank, checkpoint: str | MaterializedCheckpoint | None
) -> None:
    from . import _checkpoint

    self._guard_forward_collective("load_checkpoint")
    logical, source = self._checkpoint_source(checkpoint)
    with self._checkpoint_mutation_lock, ExitStack() as publication:
        if self._slot_stack:
            raise RuntimeError("Cannot load a checkpoint while one is pushed")
        descriptor = (
            None
            if logical is None
            else publication.enter_context(
                self._checkpoint_slot_write(logical, _impl.Unset)
            )
        )
        state = (
            logical,
            None if descriptor is None else (descriptor[0], descriptor[2]),
            isinstance(checkpoint, _impl.MaterializedCheckpoint),
        )
        if any(
            value != state
            for value in _checkpoint._gather(state, self._checkpoint_group())
        ):
            raise self._slot_state_error("Checkpoint source differs across ranks")
        if logical is None:
            self._set_default_slot(self._slot_ref(None))
            return
        assert source is not None
        if descriptor is not None:
            if isinstance(checkpoint, _impl.MaterializedCheckpoint):
                raise self._slot_state_error(
                    "Cannot replace an immutable checkpoint source"
                )
            self._ensure_checkpoint_slots((logical,))
            self._set_default_slot(self._slot_ref(logical))
            return
        if (
            isinstance(checkpoint, _impl.MaterializedCheckpoint)
            or logical not in self._checkpoint_prefetch_sources
        ):
            self._register_checkpoint_prefetch(logical, source)
        self._load_registered_checkpoint(logical)
        self._set_default_slot(self._slot_ref(logical))


def _discard_snapshot_checkpoint(self: TrainerRank, checkpoint: str) -> None:
    """Discard a forward-only resident snapshot."""
    from . import _checkpoint

    _checkpoint.discard_snapshot_checkpoint(self, checkpoint)
    self._checkpoint_snapshot_lru.pop(checkpoint, None)


def _push_checkpoint(
    self: TrainerRank, checkpoint: str | MaterializedCheckpoint | None
) -> None:
    logical, source = self._checkpoint_source(checkpoint)
    self._push_checkpoint_sync(logical, source)


def _push_checkpoint_sync(
    self: TrainerRank, logical_path: str | None, source_path: str | None
) -> None:
    self._guard_forward_collective("push_checkpoint")
    with self._checkpoint_mutation_lock:
        if source_path is not None:
            assert logical_path is not None
            if (
                logical_path not in self._checkpoint_slots
                and logical_path not in self._checkpoint_prefetch_sources
                and logical_path not in self._checkpoint_sources
            ):
                self._register_checkpoint_prefetch(logical_path, source_path)
            self._ensure_checkpoint_slots((logical_path,))
        self._slot_stack.append(self._slot_ref(logical_path))


def pop_checkpoint(self: TrainerRank) -> None:
    with self._checkpoint_mutation_lock:
        if not self._slot_stack:
            raise RuntimeError("No pushed checkpoint to pop")
        self._slot_stack.pop()


def _resolve_checkpoint_name(
    self: TrainerRank, checkpoint_path: str | Literal["active"]
) -> str:
    if checkpoint_path != "active":
        self._ensure_checkpoint_slots((checkpoint_path,))
        return checkpoint_path
    ref = self._slot_stack[-1] if self._slot_stack else self._default_slot_ref
    if ref is None or ref.name is None:
        raise _impl.TrainerRankSlotStateError("No active trainable checkpoint")
    return ref.name


def _checkpoint_group(self: TrainerRank) -> dist.ProcessGroup | None:
    from ._checkpoint import _ensure_group

    return _ensure_group(self)


def _validate_checkpoint_adapter_config(
    self: TrainerRank,
    name: str,
    adapter_config: Mapping[str, object] | None,
    *,
    alpha: float | None,
) -> _AdapterConfig | None:
    config = None if adapter_config is None else deepcopy(dict(adapter_config))
    if config is not None and "art_lora_native_config" in config:
        from art.megatron.model_support.lora_disk import training_adapter_config

        config = training_adapter_config(config)
    if _impl.dist.is_available() and _impl.dist.is_initialized():
        gathered: list[dict[str, object] | None] = [None] * _impl.dist.get_world_size()
        _impl.dist.all_gather_object(gathered, config, group=self._checkpoint_group())
        if any(value != config for value in gathered):
            raise ValueError(
                f"Adapter config for checkpoint slot {name!r} differs across ranks"
            )
    if config is None:
        return None
    required = {"base_model_name_or_path", "r", "lora_alpha", "target_modules"}
    if missing := sorted(required - config.keys()):
        raise ValueError(
            f"Adapter config for checkpoint slot {name!r} is missing {missing}"
        )
    base_model = config["base_model_name_or_path"]
    rank = config["r"]
    config_alpha_value = config["lora_alpha"]
    target_modules = config["target_modules"]
    if not isinstance(base_model, str):
        raise TypeError("adapter_config['base_model_name_or_path'] must be a string")
    if base_model.startswith(("Qwen/Qwen3.5-", "Qwen/Qwen3.6-", "Qwen/Qwen3.8-")):
        from art.megatron.model_support.lora_disk import (
            model_attention_dimensions,
        )

        config.update(model_attention_dimensions(self.runtime.provider))
    if not isinstance(rank, int) or isinstance(rank, bool):
        raise TypeError("adapter_config['r'] must be an integer")
    if not isinstance(config_alpha_value, int | float) or isinstance(
        config_alpha_value, bool
    ):
        raise TypeError("adapter_config['lora_alpha'] must be numeric")
    if not isinstance(target_modules, str | list) or (
        isinstance(target_modules, list)
        and not all(isinstance(module, str) for module in target_modules)
    ):
        raise TypeError(
            "adapter_config['target_modules'] must be a string or list of strings"
        )
    if rank < 1:
        raise ValueError("adapter_config['r'] must be >= 1")
    config_alpha = float(config_alpha_value)
    if alpha is not None and float(alpha) != config_alpha:
        raise ValueError(
            f"alpha={alpha} conflicts with adapter_config lora_alpha={config_alpha}"
        )
    layout = getattr(self.runtime, "lora_layout", None)
    if layout is not None:
        config = layout.record_config(config)
    elif "art_lora_layout" in config:
        from art.megatron.lora import LoraLayout

        LoraLayout().validate_config(config)
    return cast(_impl._AdapterConfig, config)


def _validate_loaded_checkpoint_config(
    self: TrainerRank, name: str, config: _AdapterConfig
) -> None:
    from art.megatron.lora import LoRA

    ref = self._slot_ref(name)
    slots = [
        slot
        for chunk in self.runtime.model
        for module in chunk.modules()
        if isinstance(module, LoRA)
        if (slot := module._slot(ref)) is not None
    ]
    expected = (int(config["r"]), float(config["lora_alpha"]))
    actual = {(slot.rank, slot.alpha) for slot in slots}
    if actual != {expected}:
        raise ValueError(
            f"Adapter config for checkpoint slot {name!r} declares "
            f"rank/alpha={expected}, loaded weights use {sorted(actual)}"
        )


def _load_checkpoint_slot(
    self: TrainerRank,
    name: str,
    adapter_model: Mapping[str, torch.Tensor],
    *,
    alpha: float,
    _prepared: bool = False,
) -> int:
    if self._slot_stack:
        raise RuntimeError("Cannot load a checkpoint while one is pushed")
    prepared_model: dict[str, torch.Tensor] = (
        (
            cast("dict[str, torch.Tensor]", adapter_model)
            if isinstance(adapter_model, dict)
            else dict(adapter_model)
        )
        if _prepared
        else self._prepare_adapter_model(name, adapter_model)
    )
    from art.megatron.lora import load_lora_slot_into_model

    ref = self._slot_ref(name)
    self._guard_slot_can_load(ref)
    self._compact_lora_slot_keys()
    return load_lora_slot_into_model(
        self.runtime.model,
        ref,
        prepared_model,
        alpha=alpha,
        requires_grad=True,
    )


def _iter_slot_parameters(
    self: TrainerRank, ref: "LoRASlotRef"
) -> Iterator[torch.nn.Parameter]:
    from art.megatron.lora import iter_lora_slot_parameters

    return iter_lora_slot_parameters(self.runtime.model, ref)


def _validate_checkpoint_consistency(
    self: TrainerRank,
    name: str,
    loaded_sites: int,
    expected_keys: AbstractSet[str],
) -> tuple[torch.nn.Parameter, ...]:
    params = tuple(self._iter_slot_parameters(self._slot_ref(name)))
    local_keys: set[str] = set()
    for key_group in self._local_parameter_key_groups(name):
        local_keys.update(key_group)
    distributed = _impl.dist.is_available() and _impl.dist.is_initialized()
    covered = self._gather_distributed_key_union(
        local_keys,
        group=self._checkpoint_group() if distributed else None,
    )
    if loaded_sites < 1 or covered != expected_keys:
        raise _impl.TrainerRankSlotStateError(
            f"Checkpoint {name!r} has inconsistent distributed coverage"
        )
    return params


def _set_default_slot(self: TrainerRank, ref: "LoRASlotRef") -> None:
    if self._slot_stack:
        raise RuntimeError("Cannot select a checkpoint while one is pushed")
    self._default_slot_ref = ref


def _resolve_slot_ref(
    self: TrainerRank,
    request: AnyForwardInput,
    *,
    checkpoint: AdapterSelection = _impl.Unset,
) -> "LoRASlotRef | None":
    selection = (
        request.checkpoint if request.checkpoint is not _impl.Unset else checkpoint
    )
    if selection is not _impl.Unset:
        name = cast(str | None, selection)
        if name is not None and name not in self._checkpoint_slots:
            raise _impl.TrainerRankSlotStateError(
                f"Forward selects unloaded checkpoint {name!r}"
            )
        return self._slot_ref(name)
    if self._slot_stack:
        return self._slot_stack[-1]
    if self._default_slot_ref is not None:
        return self._default_slot_ref
    return self._slot_ref(None)


def _selected_dynamic_checkpoints(
    self: TrainerRank,
    checkpoints: Sequence[str] | None,
) -> tuple[str, ...]:
    if checkpoints is not None:
        self._ensure_checkpoint_slots(checkpoints)
    loaded = set(self._checkpoint_slots)
    if not loaded:
        raise _impl.TrainerRankSlotStateError(
            "TrainerRank.optim_step requires a loaded checkpoint slot. Call "
            "load_checkpoint(...) and run backward on outputs produced by "
            "that slot before stepping."
        )
    requested = (
        tuple(
            sorted(name for name in loaded if not self._checkpoint_slots[name].snapshot)
        )
        if checkpoints is None
        else tuple(dict.fromkeys(checkpoints))
    )
    if not requested:
        if checkpoints is None:
            raise _impl.TrainerRankSlotStateError(
                "TrainerRank.optim_step requires a loaded trainable checkpoint "
                "slot. Call load_checkpoint(...) and run backward on outputs "
                "produced by that slot before stepping."
            )
        raise _impl.TrainerRankSlotStateError(
            "TrainerRank.optim_step(checkpoints=...) received no checkpoint "
            "names. Pass at least one loaded checkpoint slot."
        )
    if unknown := set(requested) - loaded:
        raise ValueError(f"Unknown checkpoint slots: {sorted(unknown)}")
    if snapshots := [
        name for name in requested if self._checkpoint_slots[name].snapshot
    ]:
        raise _impl.TrainerRankSlotStateError(
            f"Snapshot checkpoints are forward-only and cannot be stepped: {snapshots}"
        )
    flags = self._checkpoint_grad_flags(requested)
    selected = tuple(
        name for name, has_grad in zip(requested, flags, strict=True) if has_grad
    )
    if checkpoints is None:
        if selected:
            return selected
        raise _impl.TrainerRankSlotStateError(
            "TrainerRank.optim_step found loaded checkpoint slots, but none "
            "have gradients on any rank. Call loss.backward() first."
        )
    if missing := [
        name for name, has_grad in zip(requested, flags, strict=True) if not has_grad
    ]:
        raise _impl.TrainerRankSlotStateError(
            "TrainerRank.optim_step was asked to step checkpoint slots with no "
            f"gradients on any rank: {missing}. Call loss.backward() for those "
            "slots first, or omit them from checkpoints=[...]."
        )
    return selected


def _checkpoint_grad_flags(self: TrainerRank, names: Sequence[str]) -> tuple[bool, ...]:
    flags = _impl.torch.tensor(
        [
            any(param.grad is not None for param in self._checkpoint_slots[name].params)
            or (
                self._expert_schedule is not None
                and self._expert_schedule.has_gradient(name)
            )
            for name in names
        ],
        device=self.device,
        dtype=_impl.torch.int32,
    )
    if _impl.dist.is_available() and _impl.dist.is_initialized():
        _impl.dist.all_reduce(flags, op=_impl.dist.ReduceOp.MAX)
    return tuple(bool(flag) for flag in flags.tolist())


def _ensure_checkpoint_slots_for(
    self: TrainerRank,
    requests: Sequence[AnyForwardInput],
    *,
    checkpoint: AdapterSelection,
) -> None:
    self._ensure_checkpoint_slots(
        cast(str, selection)
        for request in requests
        if (
            request.target_tokens is not None
            or request.logits
            or request.top_k is not None
            or request.hidden_states
        )
        if (
            selection := (
                request.checkpoint
                if request.checkpoint is not _impl.Unset
                else checkpoint
            )
        )
        is not _impl.Unset
        and selection is not None
    )


def _track_slot_graph_outputs(
    self: TrainerRank,
    ref: "LoRASlotRef | None",
    outputs: Sequence[AnyForwardOutput],
) -> list[AnyForwardOutput]:
    track_slot = ref is not None and ref.name is not None
    track_hybridep = bool(getattr(self, "_hybridep_graph_tracking", False))
    if not track_slot and not track_hybridep:
        return list(outputs)

    marker: torch.Tensor | None = None

    def track(tensor: torch.Tensor | None) -> torch.Tensor | None:
        nonlocal marker
        if tensor is None or not tensor.requires_grad:
            return tensor
        if marker is None:
            marker = tensor.new_empty(0)
        return cast(_impl.torch.Tensor, _impl._SlotGraphSentinel.apply(tensor, marker))

    tracked_outputs = [
        _impl.ForwardOutput(
            target_logprobs=track(output.target_logprobs),
            top_k=(
                None
                if output.top_k is None
                else _impl.TopK(
                    logprobs=cast(_impl.torch.Tensor, track(output.top_k.logprobs)),
                    tokens=output.top_k.tokens,
                )
            ),
            logits=track(output.logits),
            hidden_states=track(output.hidden_states),
            checkpoint=output.checkpoint,
            no_grad=output.no_grad,
        )
        for output in outputs
    ]
    if marker is not None:
        marker_ref = weakref.ref(marker)
        if track_slot:
            self._slot_graphs().setdefault(ref, []).append(marker_ref)
        if track_hybridep:
            self._hybridep_graphs().append(marker_ref)
    return tracked_outputs


def _slot_graphs(
    self: TrainerRank,
) -> dict["LoRASlotRef", list[weakref.ReferenceType[torch.Tensor]]]:
    graphs = getattr(self, "_pending_slot_graphs", None)
    if graphs is None:
        graphs = {}
        self._pending_slot_graphs = graphs
    return graphs


def _prune_slot_graphs(self: TrainerRank, ref: "LoRASlotRef | None" = None) -> None:
    graphs = self._slot_graphs()
    refs = tuple(graphs) if ref is None else (ref,)
    for current in refs:
        live = [
            marker
            for marker in graphs.get(current, ())
            if _impl._graph_marker_is_live(marker)
        ]
        if live:
            graphs[current] = live
        else:
            graphs.pop(current, None)


def _has_live_slot_graph(self: TrainerRank, ref: "LoRASlotRef") -> bool:
    self._prune_slot_graphs(ref)
    return bool(self._slot_graphs().get(ref))


def _guard_slot_can_load(self: TrainerRank, ref: "LoRASlotRef") -> None:
    slot = None if ref.name is None else self._checkpoint_slots.get(ref.name)
    if slot is not None and slot.snapshot:
        raise _impl.TrainerRankSlotStateError(
            f"Cannot load over forward-only snapshot checkpoint {ref.name!r}"
        )
    if slot is not None and any(param.grad is not None for param in slot.params):
        raise _impl.TrainerRankSlotStateError(
            f"Cannot load checkpoint {ref.name!r} while it has accumulated "
            "gradients. Call optim_step() or zero_grad() before replacing it."
        )
    if not self._has_live_slot_graph(ref):
        return
    raise _impl.TrainerRankSlotStateError(
        f"Cannot load checkpoint {ref.name!r} while outputs from an "
        "earlier forward using that slot still have a live backward graph. "
        "Activation checkpoint recompute resolves slots by name, so replacing "
        "the slot before backward can compute gradients with different LoRA "
        "weights than the original forward. Finish backward first; if the "
        "forward was abandoned, release all references to its outputs; or load "
        "the new weights under a different slot name."
    )


def _guard_checkpoint_can_step(self: TrainerRank, name: str) -> None:
    if not self._has_live_slot_graph(self._slot_ref(name)):
        return
    raise _impl.TrainerRankSlotStateError(
        f"Cannot optim_step checkpoint slot {name!r} while outputs from an "
        "earlier forward using that slot have not been backpropagated. Call "
        "loss.backward() without retaining the graph before optim_step(); if "
        "the forward was abandoned, release all references to its outputs."
    )


def _guard_checkpoints_can_step(self: TrainerRank, names: Sequence[str]) -> None:
    local_live = [self._has_live_slot_graph(self._slot_ref(name)) for name in names]
    if _impl.dist.is_available() and _impl.dist.is_initialized():
        live = _impl.torch.tensor(
            local_live,
            device=self.device,
            dtype=_impl.torch.int32,
        )
        _impl.dist.all_reduce(live, op=_impl.dist.ReduceOp.MAX)
        live_flags = live.tolist()
    else:
        live_flags = local_live
    blocked = [name for name, is_live in zip(names, live_flags, strict=True) if is_live]
    if not blocked:
        return
    raise _impl.TrainerRankSlotStateError(
        f"Cannot optim_step checkpoint slots {blocked!r} while outputs from an "
        "earlier forward using those slots have a live backward graph on at "
        "least one rank. Call loss.backward() without retaining the graph "
        "before optim_step(); if the forward was abandoned, release all "
        "references to its outputs; or pass on_live_graphs='allow' to accept "
        "responsibility for any retained graphs."
    )
