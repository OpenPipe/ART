"""Graph-owned expert replay for TrainerRank, including activation recompute."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import wraps
from types import MethodType
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class RoutingContext:
    targets: dict[int, dict[str, torch.Tensor]]
    layout: str = "attention"
    visit_index: int | None = None
    visit_targets: dict[int, dict[int, dict[str, torch.Tensor]]] | None = None


CURRENT_ROUTES: ContextVar[RoutingContext | None] = ContextVar(
    "art_routed_experts", default=None
)


@contextmanager
def use_routes(context: RoutingContext | None):
    token = CURRENT_ROUTES.set(context)
    try:
        yield
    finally:
        CURRENT_ROUTES.reset(token)


@contextmanager
def use_route_visit(visit_index: int):
    context = CURRENT_ROUTES.get()
    if context is None:
        yield
        return
    token = CURRENT_ROUTES.set(replace(context, visit_index=int(visit_index)))
    try:
        yield
    finally:
        CURRENT_ROUTES.reset(token)


def set_routing_layout(layout: str) -> None:
    if (context := CURRENT_ROUTES.get()) is not None:
        # Checkpoint closures retain this immutable layout snapshot.
        CURRENT_ROUTES.set(replace(context, layout=layout))


def capture_routes(function):
    context = CURRENT_ROUTES.get()

    @wraps(function)
    def wrapped(*args, **kwargs):
        with use_routes(context):
            return function(*args, **kwargs)

    return wrapped


@torch.compiler.disable
def _routing(router: Any, logits: torch.Tensor, *args: Any, **kwargs: Any):
    context = CURRENT_ROUTES.get()
    original = router._art_rank_original_routing
    if context is None:
        return original(logits, *args, **kwargs)
    from megatron.core.transformer.moe.router_replay import RouterReplayAction

    if context.visit_targets is not None and id(router) in context.visit_targets:
        if context.visit_index is None:
            raise ValueError(
                "routed_experts visit_targets require an active use_route_visit(visit_index)"
            )
        indices = context.visit_targets[id(router)][int(context.visit_index)][
            context.layout
        ]
    else:
        indices = context.targets[id(router)][context.layout]
    if indices.shape != (logits.numel() // logits.shape[-1], router.topk):
        raise ValueError("routed_experts do not match local router input rows")
    replay = router.router_replay
    previous = replay.target_topk_idx, replay.router_replay_action
    # Do not append to MCore's global/FIFO backward state. The checkpoint
    # closure selects this graph's exact indices for every recomputation.
    replay.target_topk_idx = indices
    replay.router_replay_action = RouterReplayAction.REPLAY_FORWARD
    try:
        return original(logits, *args, **kwargs)
    finally:
        replay.target_topk_idx, replay.router_replay_action = previous


def router_bindings(model: list[Any]) -> list[tuple[Any, int]]:
    from megatron.core.transformer.moe.router import TopKRouter
    from megatron.core.transformer.moe.router_replay import RouterReplay

    from .routing_replay import _global_layer_prefixes

    bindings = []
    for chunk in model:
        prefixes = _global_layer_prefixes(chunk)
        for name, router in chunk.named_modules():
            if not isinstance(router, TopKRouter):
                continue
            if (
                router.config.moe_router_fusion
                or router.routing_type == "sinkhorn"
                or getattr(router, "_art_routing_replay_target_patched", False)
            ):
                raise ValueError("routed_experts requires unfused top-k routing")
            layer = next(
                (index for prefix, index in prefixes if name.startswith(prefix + ".")),
                None,
            )
            if layer is None:
                raise ValueError(f"Cannot identify routed_experts layer for {name}")
            if not hasattr(router, "_art_rank_original_routing"):
                if router.router_replay is None:
                    router.router_replay = RouterReplay()
                router._art_rank_original_routing = router.routing
                router.routing = MethodType(_routing, router)
            bindings.append((router, layer))
    if not bindings:
        raise ValueError("routed_experts requires a supported MoE model")
    return bindings


_UNSIGNED_INTEGER_DTYPES = frozenset(
    dtype
    for name in ("uint8", "uint16", "uint32", "uint64")
    if (dtype := getattr(torch, name, None)) is not None
)
_NO_CPU_COMPARISON_DTYPES = frozenset(
    dtype
    for name in ("uint16", "uint32", "uint64")
    if (dtype := getattr(torch, name, None)) is not None
)
_COMPACT_PRESERVED_DTYPES = frozenset(
    dtype
    for dtype in (
        torch.uint8,
        getattr(torch, "uint16", None),
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    )
    if dtype is not None
)


def _select_layers(
    routes: torch.Tensor, layer_indices: list[int], total_layers: int
) -> torch.Tensor:
    if len(layer_indices) == total_layers:
        return routes
    if len(layer_indices) == 1:
        layer = layer_indices[0]
        return routes[:, layer : layer + 1]
    if layer_indices[-1] - layer_indices[0] + 1 == len(layer_indices):
        return routes[:, layer_indices[0] : layer_indices[-1] + 1]
    return routes.index_select(1, torch.tensor(layer_indices, dtype=torch.long))


def _tensor_max_int(values: torch.Tensor) -> int:
    if values.dtype in _NO_CPU_COMPARISON_DTYPES:
        return int(values.numpy().max())
    return int(values.max().item())


_SWAR_U64_LO = np.uint64(0x0101010101010101)
_SWAR_U64_HI = np.uint64(0x8080808080808080)
_SWAR_U32_LO = np.uint32(0x01010101)
_SWAR_U32_HI = np.uint32(0x80808080)
_ROUTE_PREFIX_KEY_TOKENS = 64


def _routes_equal(left: torch.Tensor, right: torch.Tensor) -> bool:
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    if left.numel() == 0:
        return True
    if (
        left.device.type == "cpu"
        and right.device.type == "cpu"
        and left.is_contiguous()
        and right.is_contiguous()
    ):
        left_np = left.numpy()
        right_np = right.numpy()
        if left_np.nbytes % 8 == 0:
            return bool(
                np.array_equal(
                    left_np.reshape(-1).view(np.uint64),
                    right_np.reshape(-1).view(np.uint64),
                )
            )
        return bool(np.array_equal(left_np, right_np))
    return bool(torch.equal(left, right))


def _has_duplicate_routes_swar_u8(values: torch.Tensor) -> bool | None:
    """Exact duplicate check for CPU uint8 routes with topk in {4, 8}.

    Packs each token-layer top-k tuple into a single uint32/uint64 word and
    uses circular byte-shift XOR + Mycroft zero-byte detection to test every
    distinct expert pair without sorting or allocating int64 sort-index buffers.
    Returns ``None`` when the fast path does not apply.
    """
    if values.dtype != torch.uint8 or values.device.type != "cpu":
        return None
    topk = values.shape[-1]
    if topk not in (4, 8):
        return None
    arr = values.numpy()
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
    if topk == 8:
        words = arr.reshape(-1, 8).view(np.uint64)[:, 0]
        with np.errstate(over="ignore"):
            for shift in (8, 16, 24, 32):
                s = np.uint64(shift)
                rs = np.uint64(64 - shift)
                diff = words ^ ((words << s) | (words >> rs))
                if bool(np.any((diff - _SWAR_U64_LO) & (~diff) & _SWAR_U64_HI)):
                    return True
        return False
    words = arr.reshape(-1, 4).view(np.uint32)[:, 0]
    with np.errstate(over="ignore"):
        for shift in (8, 16):
            s = np.uint32(shift)
            rs = np.uint32(32 - shift)
            diff = words ^ ((words << s) | (words >> rs))
            if bool(np.any((diff - _SWAR_U32_LO) & (~diff) & _SWAR_U32_HI)):
                return True
    return False


def _has_duplicate_routes(values: torch.Tensor) -> bool:
    topk = values.shape[-1]
    if topk <= 1 or values.numel() == 0:
        return False
    if values.device.type == "cpu" and values.dtype in _NO_CPU_COMPARISON_DTYPES:
        arr = values.numpy()
        if topk == 2:
            return bool(np.any(arr[..., 0] == arr[..., 1]))
        if bool(np.all(arr[:1, :, 1:] > arr[:1, :, :-1])) and bool(
            np.all(arr[..., 1:] > arr[..., :-1])
        ):
            return False
        ordered = np.sort(arr, axis=-1)
        return bool(np.any(ordered[..., 1:] == ordered[..., :-1]))
    if values.dtype in _NO_CPU_COMPARISON_DTYPES:
        values = values.to(dtype=torch.int32)
    if topk == 2:
        return bool((values[..., 0] == values[..., 1]).any())
    swar_result = _has_duplicate_routes_swar_u8(values)
    if swar_result is not None:
        return swar_result
    # Pre-sorted routes (e.g. from sorted router outputs or route caches) are
    # strictly increasing when valid. Probe the first row first so unsorted
    # inputs skip the full scan and go straight to vectorized sort.
    if bool((values[:1, :, 1:] > values[:1, :, :-1]).all()) and bool(
        (values[..., 1:] > values[..., :-1]).all()
    ):
        return False
    ordered = values.sort(dim=-1).values
    return bool((ordered[..., 1:] == ordered[..., :-1]).any())


def route_prefix_cache_lookup(
    prefix_cache: dict[
        tuple[bytes, torch.dtype, tuple[int, ...], int], tuple[np.ndarray, torch.Tensor]
    ],
    *,
    input_ids: torch.Tensor,
    routes: torch.Tensor,
    bindings_id: int,
) -> tuple[
    tuple[bytes, torch.dtype, tuple[int, ...], int] | None,
    np.ndarray | None,
    tuple[torch.Tensor, int] | None,
]:
    """Find a previously validated route prefix sharing a token LCP with ``input_ids``."""
    if (
        input_ids.device.type != "cpu"
        or input_ids.numel() == 0
        or routes.ndim != 3
        or routes.dtype not in _COMPACT_PRESERVED_DTYPES
    ):
        return None, None, None
    toks_np = input_ids.detach().numpy()
    key = (
        toks_np[:_ROUTE_PREFIX_KEY_TOKENS].tobytes(),
        routes.dtype,
        tuple(int(d) for d in routes.shape[1:]),
        bindings_id,
    )
    cached = prefix_cache.get(key)
    if cached is None:
        return key, toks_np, None
    ref_toks_np, ref_owned = cached
    n_min = min(len(toks_np), len(ref_toks_np))
    if n_min <= 0:
        return key, toks_np, None
    mismatch = np.nonzero(toks_np[:n_min] != ref_toks_np[:n_min])[0]
    lcp = int(mismatch[0]) if mismatch.size > 0 else n_min
    if lcp <= 0:
        return key, toks_np, None
    return key, toks_np, (ref_owned, lcp)


def _router_target_indices(router: Any, layer: int) -> tuple[int, ...]:
    visit_indices = getattr(router, "_art_route_visit_indices", None)
    if visit_indices is not None:
        return tuple(int(v) for v in visit_indices)
    return (int(layer),)


def _clean_hybrid_pattern(config: Any) -> str | None:
    pattern = getattr(config, "hybrid_layer_pattern", None) or getattr(
        config, "hybrid_override_pattern", None
    )
    if not isinstance(pattern, str) or not pattern:
        return None
    clean = pattern.split("/", 1)[0].replace("|", "")
    return clean or None


def _inferred_total_layers(bindings, explicit_total: int | None) -> int | None:
    if explicit_total is not None:
        return int(explicit_total)
    for router, _layer in bindings:
        config = getattr(router, "config", None)
        if config is None:
            continue
        pattern = _clean_hybrid_pattern(config)
        if pattern is not None:
            return len(pattern)
        num_layers = getattr(config, "num_layers", None)
        if isinstance(num_layers, int) and num_layers > 0:
            return int(num_layers)
    return None


def _global_moe_layer_indices(bindings, total_layers: int | None) -> tuple[int, ...]:
    """Return sorted global half-layer indices that contain MoE routers."""
    for router, _layer in bindings:
        config = getattr(router, "config", None)
        if config is None:
            continue
        pattern = _clean_hybrid_pattern(config)
        if pattern is not None and "E" in pattern:
            if total_layers is None or len(pattern) == total_layers:
                return tuple(
                    index for index, symbol in enumerate(pattern) if symbol == "E"
                )
        moe_layer_freq = getattr(config, "moe_layer_freq", None)
        if isinstance(moe_layer_freq, (list, tuple)) and moe_layer_freq:
            if total_layers is None or len(moe_layer_freq) == total_layers:
                return tuple(
                    index for index, flag in enumerate(moe_layer_freq) if bool(flag)
                )

    bound_indices: set[int] = set()
    for router, layer in bindings:
        for target_idx in _router_target_indices(router, layer):
            normalized = (
                target_idx
                if target_idx >= 0 or total_layers is None
                else total_layers + target_idx
            )
            bound_indices.add(int(normalized))
    return tuple(sorted(bound_indices))


def _resolve_route_layer_map(
    route_layers: int,
    total_layers: int | None,
    bindings,
) -> dict[int, int]:
    """Map router target layer indices into axis-1 indices of ``routes``.

    Looped routers index the full visit schedule directly. Pass the global
    visit count as ``total_layers`` or on the router config if the bindings
    omit the last visit.

    Physical-layer routers accept both:
      - Full-layer-indexed routes: ``routes.shape[1] == total_layers``
        (indexed directly by ``layer_number - 1``).
      - MoE-only compacted routes: ``routes.shape[1] == len(moe_layers)``
        (mapped in ascending global half-layer order, e.g. ``23`` for
        Nemotron-3.5-Lightning and ``40`` for Nemotron-3.5-Super-VL).
    """
    all_targets = [
        target_idx
        for router, layer in bindings
        for target_idx in _router_target_indices(router, layer)
    ]
    if any(
        getattr(router, "_art_route_visit_indices", None) is not None
        for router, _ in bindings
    ):
        # Looped routers address the replay tensor by execution visit. Physical
        # num_layers and moe_layer_freq cannot describe or compact that axis.
        inferred_total = total_layers
        if inferred_total is None:
            # Stark's five-argument call may only see a partial pipeline stage.
            # Standalone callers with the full schedule can use the last visit.
            for router, _ in bindings:
                visits = getattr(
                    getattr(router, "config", None), "art_num_route_layers", None
                )
                if isinstance(visits, int) and visits > 0:
                    inferred_total = visits
                    break
            else:
                inferred_total = max(all_targets) + 1
        moe_layers = ()
    else:
        inferred_total = _inferred_total_layers(bindings, total_layers)
        moe_layers = _global_moe_layer_indices(bindings, inferred_total)

    if inferred_total is not None and route_layers == inferred_total:
        layer_map: dict[int, int] = {}
        for target_idx in all_targets:
            normalized = target_idx if target_idx >= 0 else inferred_total + target_idx
            if not 0 <= normalized < inferred_total:
                raise IndexError(
                    f"routed_experts layer index {target_idx} out of range for "
                    f"{inferred_total} layers"
                )
            layer_map[target_idx] = normalized
        return layer_map

    if moe_layers and route_layers == len(moe_layers):
        moe_pos = {
            global_idx: compact_idx for compact_idx, global_idx in enumerate(moe_layers)
        }
        layer_map = {}
        for target_idx in all_targets:
            normalized = (
                target_idx
                if target_idx >= 0 or inferred_total is None
                else inferred_total + target_idx
            )
            compact_idx = moe_pos.get(normalized)
            if compact_idx is None:
                raise IndexError(
                    f"routed_experts layer index {target_idx} is not in compacted "
                    f"MoE layers {moe_layers}"
                )
            layer_map[target_idx] = compact_idx
        return layer_map

    if inferred_total is None and all_targets:
        layer_map = {}
        valid = True
        for target_idx in all_targets:
            normalized = target_idx if target_idx >= 0 else route_layers + target_idx
            if not 0 <= normalized < route_layers:
                valid = False
                break
            layer_map[target_idx] = normalized
        if valid:
            return layer_map

    expected_counts = sorted(
        {
            count
            for count in (inferred_total, len(moe_layers) if moe_layers else None)
            if count is not None
        }
    )
    raise ValueError(
        "routed_experts must have shape [input_tokens, model_layers, top-k] "
        f"(accepted layer counts: {expected_counts}, got {route_layers})"
    )


def validate_routes(
    routes: torch.Tensor,
    length: int,
    layers: int | None,
    bindings,
    *,
    reference_prefix: tuple[torch.Tensor, int] | None = None,
) -> torch.Tensor:
    if (
        routes.dtype == torch.bool
        or routes.dtype.is_floating_point
        or routes.dtype.is_complex
        or routes.is_quantized
    ):
        raise ValueError("routed_experts must contain integer expert IDs")
    if routes.ndim != 3 or int(routes.shape[0]) != length:
        raise ValueError(
            "routed_experts must have shape [input_tokens, model_layers, top-k]"
        )
    route_layers = int(routes.shape[1])
    layer_map = _resolve_route_layer_map(route_layers, layers, bindings)
    # Take a single owned contiguous CPU snapshot in the compact input integer
    # dtype instead of widening uint8/uint16 to int64 and cloning a second time.
    owned = routes.detach().to(
        device="cpu",
        dtype=routes.dtype,
        copy=True,
        memory_format=torch.contiguous_format,
    )
    topk = owned.shape[2]
    experts_by_layer: dict[int, int] = {}
    for router, layer in bindings:
        if topk != router.topk:
            raise ValueError("routed_experts does not match model expert count/top-k")
        num_experts = int(router.config.num_moe_experts)
        for target_layer in _router_target_indices(router, layer):
            layer_index = layer_map[target_layer]
            previous = experts_by_layer.get(layer_index)
            experts_by_layer[layer_index] = (
                num_experts if previous is None else min(previous, num_experts)
            )

    # Check whether the leading prefix of our owned snapshot is byte-identical
    # to an already-validated snapshot from the same batch (e.g. shared GRPO
    # prompt routes). Comparison runs on `owned` after copying so concurrent
    # caller mutation cannot race validation.
    validated_prefix = 0
    if reference_prefix is not None:
        ref_owned, candidate_rows = reference_prefix
        if (
            0 < candidate_rows <= length
            and candidate_rows <= ref_owned.shape[0]
            and ref_owned.dtype == owned.dtype
            and ref_owned.shape[1:] == owned.shape[1:]
            and _routes_equal(owned[:candidate_rows], ref_owned[:candidate_rows])
        ):
            validated_prefix = candidate_rows

    unvalidated = owned[validated_prefix:] if validated_prefix > 0 else owned
    if (
        unvalidated.dtype not in _UNSIGNED_INTEGER_DTYPES
        and unvalidated.numel() > 0
        and int(unvalidated.min().item()) < 0
    ):
        raise ValueError("routed_experts contains missing or negative expert IDs")

    if experts_by_layer and owned.numel() > 0:
        layers_by_experts: dict[int, list[int]] = {}
        for layer_index, num_experts in experts_by_layer.items():
            layers_by_experts.setdefault(num_experts, []).append(layer_index)

        dtype_max = torch.iinfo(owned.dtype).max
        if len(layers_by_experts) == 1:
            ((num_experts, _),) = layers_by_experts.items()
            if num_experts <= 0:
                raise ValueError(
                    "routed_experts does not match model expert count/top-k"
                )
        else:
            for num_experts in layers_by_experts:
                if num_experts <= 0:
                    raise ValueError(
                        "routed_experts does not match model expert count/top-k"
                    )

        if unvalidated.numel() > 0:
            all_bound_layers = sorted(experts_by_layer)
            bound_values = _select_layers(unvalidated, all_bound_layers, route_layers)
            if len(layers_by_experts) == 1:
                ((num_experts, _),) = layers_by_experts.items()
                if (
                    num_experts <= dtype_max
                    and _tensor_max_int(bound_values) >= num_experts
                ):
                    raise ValueError(
                        "routed_experts does not match model expert count/top-k"
                    )
            else:
                for num_experts, group_layers in layers_by_experts.items():
                    if num_experts <= dtype_max:
                        group_values = _select_layers(
                            unvalidated, sorted(group_layers), route_layers
                        )
                        if _tensor_max_int(group_values) >= num_experts:
                            raise ValueError(
                                "routed_experts does not match model expert count/top-k"
                            )

            if _has_duplicate_routes(bound_values):
                raise ValueError("routed_experts contains duplicate expert IDs")

    if owned.dtype not in _COMPACT_PRESERVED_DTYPES:
        owned = owned.to(dtype=torch.int64)
    return owned


def prepare_routes(
    items, packed, prepared, bindings, device, *, total_layers: int | None = None
) -> RoutingContext | None:
    """Prepare replay using logical visits when supplied.

    Looped routers use the configured visit count or the full visit schedule
    when the caller omits the count. Physical routers retain MoE compaction.
    """
    if not items or items[0].routed_experts is None:
        return None
    from .routing_replay import MoeRoutingReplayController
    from .training.trace import _routing_replay_token_uid_sets

    # Shared prefixes deliberately use the first sequence's routes, matching
    # the training packer. Different routes do not split a shared token prefix.
    segments = [
        items[segment.sequence_indices[0]].routed_experts[segment.start : segment.end]
        for segment in packed.segments
    ]
    if len({segment.dtype for segment in segments}) > 1:
        segments = [segment.to(dtype=torch.int64) for segment in segments]
    routes = torch.cat(segments, dim=0)
    layer_map = _resolve_route_layer_map(int(routes.shape[1]), total_layers, bindings)
    uid_sets = _routing_replay_token_uid_sets(
        prepared.token_uids
        if prepared.token_uids is not None
        else torch.arange(packed.tokens.numel()).unsqueeze(0),
        attention_state=prepared.attention_state,
    )
    route_count = len(routes)
    local_indices_cache: dict[
        tuple[bool, str], tuple[torch.Tensor, torch.Tensor | None]
    ] = {}
    placeholder_by_topk: dict[int, torch.Tensor] = {}
    targets = {}
    visit_targets: dict[int, dict[int, dict[str, torch.Tensor]]] = {}
    for router, layer in bindings:
        sp = bool(router.config.sequence_parallel)
        placeholder = placeholder_by_topk.get(router.topk)
        if placeholder is None:
            placeholder = torch.arange(router.topk, dtype=torch.int64)
            placeholder_by_topk[router.topk] = placeholder
        target_indices = _router_target_indices(router, layer)
        multi_visit = len(target_indices) > 1
        for target_idx in target_indices:
            layer_routes = routes[:, layer_map[target_idx]]
            layouts = {}
            for layout, uids in uid_sets.items():
                assert uids is not None
                cache_key = (sp, layout)
                cached_local = local_indices_cache.get(cache_key)
                if cached_local is None:
                    local = MoeRoutingReplayController._token_uids_for_router_binding(
                        uids, sequence_parallel=sp
                    )
                    valid = (local >= 0) & (local < route_count)
                    clamped = local.clamp(0, route_count - 1)
                    invalid = None if bool(valid.all()) else ~valid
                    cached_local = (clamped, invalid)
                    local_indices_cache[cache_key] = cached_local
                clamped, invalid = cached_local
                # Convert only the compact packed/local slice to int64 for
                # Megatron's router replay target_topk_idx.
                indices = layer_routes.index_select(0, clamped).to(dtype=torch.int64)
                # Only physical TP/CP padding may use placeholder routes.
                if invalid is not None:
                    indices[invalid] = placeholder
                layouts[layout] = indices.to(device=device)
            if multi_visit:
                visit_targets.setdefault(id(router), {})[target_idx] = layouts
            else:
                targets[id(router)] = layouts
    return RoutingContext(
        targets,
        visit_targets=visit_targets or None,
    )
