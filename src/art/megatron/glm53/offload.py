"""Selective pinned-host mHC boundary activation offload for GLM-5.3-Flash.

Under `full/uniform/1` activation checkpointing, each of the 44 four-stream
`Glm53TransformerLayer` boundaries (`layers 1..44`) saves a `[S_local, B, 4, 4096]`
BF16 input tensor (`1.0 GiB/layer` at `S_local=32,768`, `2.0 GiB/layer` at
`S_local=65,536`).

This module selectively offloads `K` evenly-spaced four-stream boundary inputs to
reusable pinned host buffers over a dedicated CUDA copy stream:
  - Forward (`pack_hook`): overlaps non-blocking D2H copy with the next layer's
    compute (`record_stream(copy_stream)` returns GPU memory to PyTorch's caching
    allocator as soon as D2H completes, with zero host sync).
  - Backward (`on_layer_enter` + `unpack_hook`): prefetches offloaded layer `L - 1`
    on `copy_stream` while layer `L` recomputes & backpropagates (~350-800 ms),
    allocating the destination GPU buffer on the compute stream to avoid stream-pool
    fragmentation and hiding ~20-40 ms PCIe H2D behind compute.
  - Numerics: raw unmodified BF16 bit-for-bit copy -> 0.000000 bitwise exact match
    vs GPU-resident checkpoints in both forward and backward.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
import ctypes
from dataclasses import dataclass
import os
import time
from typing import Any
import weakref

import torch
from torch import Tensor

GLM53_MHC_OFFLOAD_LAYERS_ENV = "ART_GLM53_MHC_OFFLOAD_LAYERS"
# Default auto offload layer counts for full-depth (45L) GLM-5.3-Flash on CUDA:
#   - High-HBM GPUs (> 160 GiB, e.g. B200/B300): offload 22 of 44 four-stream
#     boundary layers (~42 GiB/GPU saved on 4xB300 262K; exact 176 GiB pod host
#     RAM via cudaHostRegister, fitting cleanly inside 448 GiB 4-GPU cgroups).
#   - Compact-HBM GPUs (<= 160 GiB, e.g. H200 141 GiB): offload 32 of 44 layers
#     (~31 GiB/GPU saved on 8xH200 262K; 256 GiB out of 896 GiB 8-GPU cgroup).
DEFAULT_GLM53_MHC_OFFLOAD_LAYERS = 22
DEFAULT_GLM53_MHC_OFFLOAD_LAYERS_COMPACT_HBM = 32
_COMPACT_HBM_BYTES_THRESHOLD = 160 * (1024**3)
_AUTO_MIN_NUM_LAYERS = 16
_CUDA_HOST_REGISTER_MIN_BYTES = 128 * 1024
_OFF_VALUES = frozenset({"0", "false", "no", "off", "none"})
_AUTO_VALUES = frozenset({"", "auto"})

_CUDART_LIB: Any = None
_CUDART_LOOKUP_DONE = False


def _get_cudart() -> Any:
    global _CUDART_LIB, _CUDART_LOOKUP_DONE
    if _CUDART_LOOKUP_DONE:
        return _CUDART_LIB
    _CUDART_LOOKUP_DONE = True
    for lib_name in ("libcudart.so", "libcudart.so.12", "libcudart.so.13"):
        try:
            lib = ctypes.CDLL(lib_name)
            lib.cudaHostRegister.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_uint,
            ]
            lib.cudaHostRegister.restype = ctypes.c_int
            lib.cudaHostUnregister.argtypes = [ctypes.c_void_p]
            lib.cudaHostUnregister.restype = ctypes.c_int
            _CUDART_LIB = lib
            return lib
        except OSError:
            continue
    return None


_ACTIVE_FORWARD_SESSION: ContextVar[_MhcOffloadSession | None] = ContextVar(
    "art_glm53_mhc_offload_session", default=None
)


@dataclass
class Glm53MhcOffloadStats:
    """Lightweight diagnostic counters for GLM-5.3 mHC boundary offload."""

    steps: int = 0
    last_offloaded_layers: int = 0
    last_offloaded_bytes: int = 0
    total_packs: int = 0
    total_unpacks: int = 0
    prefetch_hits: int = 0
    prefetch_misses: int = 0
    total_unpack_host_ms: float = 0.0


def parse_glm53_mhc_offload_layers(
    num_layers: int,
    *,
    raw: str | None = None,
    is_cuda: bool = True,
    gpu_total_bytes: int | None = None,
) -> int:
    """Resolve how many 4-stream boundary layers to offload to pinned host RAM."""
    if num_layers <= 1:
        return 0
    env_val = (
        os.environ.get(GLM53_MHC_OFFLOAD_LAYERS_ENV, "auto") if raw is None else raw
    )
    cleaned = env_val.strip().lower()
    if cleaned in _OFF_VALUES:
        return 0
    max_offloadable = num_layers - 1
    if cleaned in _AUTO_VALUES:
        if not is_cuda or num_layers < _AUTO_MIN_NUM_LAYERS:
            return 0
        total_b = gpu_total_bytes
        if total_b is None and torch.cuda.is_available():
            try:
                total_b = int(
                    torch.cuda.get_device_properties(
                        torch.cuda.current_device()
                    ).total_memory
                )
            except Exception:
                total_b = None
        default_layers = (
            DEFAULT_GLM53_MHC_OFFLOAD_LAYERS_COMPACT_HBM
            if total_b is not None and 0 < total_b <= _COMPACT_HBM_BYTES_THRESHOLD
            else DEFAULT_GLM53_MHC_OFFLOAD_LAYERS
        )
        return min(default_layers, max_offloadable)
    try:
        count = int(cleaned)
    except ValueError as exc:
        raise ValueError(
            f"{GLM53_MHC_OFFLOAD_LAYERS_ENV} must be 'auto', '0'/'off', or a "
            f"non-negative integer, got {env_val!r}."
        ) from exc
    if count < 0:
        raise ValueError(f"{GLM53_MHC_OFFLOAD_LAYERS_ENV} must be >= 0, got {count}.")
    return min(count, max_offloadable)


def select_mhc_offload_layer_indices(
    num_layers: int,
    offload_count: int,
) -> frozenset[int]:
    """Select the earliest `offload_count` 4-stream boundary layer indices (`1..K`).

    Offloading the earliest `K` 4-stream layers (`1..K`) strictly dominates any
    other subset of size `K` at every layer `L` during both forward and backward,
    because saved checkpoint memory at layer `L` is cumulative over `0..L`:
      `|{1..K} ∩ {1..L}| = min(K, L) >= |A ∩ {1..L}|` for every `|A| = K`.
    - Layer `0` is never selected because its input is 3D `[S, B, D]` (1/4 size).
    - When `offload_count < num_layers - 1`, the final layer `num_layers - 1`
      stays GPU-resident so backward starts instantaneously while overlapping
      1-layer-ahead H2D prefetch for layers `K, K-1, ..., 1`.
    """
    if offload_count <= 0 or num_layers <= 1:
        return frozenset()
    max_offloadable = num_layers - 1
    effective = min(int(offload_count), max_offloadable)
    return frozenset(range(1, 1 + effective))


class _PinnedHostSlot:
    """One reusable 1D byte buffer in host RAM (exact-size pinned via cudaHostRegister)."""

    __slots__ = (
        "buf",
        "capacity_bytes",
        "pinned",
        "reuse_event",
        "_host_registered",
        "_registered_ptr",
    )

    def __init__(self, nbytes: int, *, pinned: bool) -> None:
        self.capacity_bytes = int(nbytes)
        self.pinned = bool(pinned)
        self.reuse_event: Any = None
        self._host_registered = False
        self._registered_ptr = 0

        if pinned and nbytes >= _CUDA_HOST_REGISTER_MIN_BYTES:
            cudart = _get_cudart()
            if cudart is not None:
                buf = torch.empty(nbytes, dtype=torch.uint8, device="cpu")
                ptr = int(buf.data_ptr())
                if (
                    cudart.cudaHostRegister(
                        ctypes.c_void_p(ptr),
                        ctypes.c_size_t(nbytes),
                        ctypes.c_uint(0),
                    )
                    == 0
                ):
                    self.buf = buf
                    self._host_registered = True
                    self._registered_ptr = ptr
                    return

        self.buf = torch.empty(
            nbytes,
            dtype=torch.uint8,
            device="cpu",
            pin_memory=pinned,
        )

    def view(self, shape: tuple[int, ...], dtype: torch.dtype, nbytes: int) -> Tensor:
        return self.buf[:nbytes].view(dtype).view(shape)

    def destroy(self) -> None:
        """Synchronize pending DMA and unregister pinned pages so OS RSS is reclaimed."""
        if self.reuse_event is not None:
            try:
                self.reuse_event.synchronize()
            except Exception:
                pass
            self.reuse_event = None
        if self._host_registered and self._registered_ptr:
            cudart = _get_cudart()
            if cudart is not None:
                try:
                    cudart.cudaHostUnregister(ctypes.c_void_p(self._registered_ptr))
                except Exception:
                    pass
            self._host_registered = False
            self._registered_ptr = 0
        self.buf = torch.empty(0, dtype=torch.uint8, device="cpu")

    def __del__(self) -> None:
        if getattr(self, "_host_registered", False):
            self.destroy()


class _PinnedHostBufferPool:
    """Reusable best-fit pool of exact-size pinned host byte buffers."""

    def __init__(self) -> None:
        self._free: list[_PinnedHostSlot] = []

    def acquire(self, nbytes: int, *, pinned: bool) -> _PinnedHostSlot:
        best_idx = -1
        best_cap = 1 << 62
        smallest_idx = -1
        smallest_cap = 1 << 62
        for idx, slot in enumerate(self._free):
            if slot.pinned != pinned:
                continue
            if slot.capacity_bytes < smallest_cap:
                smallest_cap = slot.capacity_bytes
                smallest_idx = idx
            if nbytes <= slot.capacity_bytes < best_cap:
                best_cap = slot.capacity_bytes
                best_idx = idx
        if best_idx >= 0:
            return self._free.pop(best_idx)
        # Unregister & free an undersized slot before growing so host RAM stays
        # strictly bounded across anchor/training sequence-length transitions.
        if smallest_idx >= 0:
            old_slot = self._free.pop(smallest_idx)
            old_slot.destroy()
        return _PinnedHostSlot(nbytes, pinned=pinned)

    def release(self, slot: _PinnedHostSlot, *, reuse_event: Any = None) -> None:
        slot.reuse_event = reuse_event
        self._free.append(slot)

    def clear(self) -> None:
        for slot in self._free:
            slot.destroy()
        self._free.clear()

    @property
    def free_count(self) -> int:
        return len(self._free)

    @property
    def free_bytes(self) -> int:
        return sum(slot.capacity_bytes for slot in self._free)


def _release_slot_on_gc(
    pool: _PinnedHostBufferPool,
    slot_box: list[_PinnedHostSlot | None],
    evt_box: list[Any],
) -> None:
    slot = slot_box[0]
    if slot is not None:
        slot_box[0] = None
        evt = evt_box[0]
        evt_box[0] = None
        pool.release(slot, reuse_event=evt)


class _OffloadedMhcHandle:
    """Saved-tensor handle owning one offloaded 4-stream mHC boundary tensor."""

    __slots__ = (
        "__weakref__",
        "layer_idx",
        "shape",
        "dtype",
        "device",
        "nbytes",
        "_slot_box",
        "_evt_box",
        "_pool",
        "_copy_stream",
        "_d2h_done_evt",
        "_session",
        "_finalizer",
        "prefetched_gpu",
        "h2d_done_evt",
        "unpacked",
    )

    def __init__(
        self,
        *,
        layer_idx: int,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        nbytes: int,
        slot: _PinnedHostSlot,
        pool: _PinnedHostBufferPool,
        copy_stream: Any,
        d2h_done_evt: Any,
        session: _MhcOffloadSession,
    ) -> None:
        self.layer_idx = int(layer_idx)
        self.shape = shape
        self.dtype = dtype
        self.device = device
        self.nbytes = int(nbytes)
        self._slot_box: list[_PinnedHostSlot | None] = [slot]
        self._evt_box: list[Any] = [d2h_done_evt]
        self._pool = pool
        self._copy_stream = copy_stream
        self._d2h_done_evt = d2h_done_evt
        self._session: _MhcOffloadSession | None = session
        self.prefetched_gpu: Tensor | None = None
        self.h2d_done_evt: Any = None
        self.unpacked = False
        self._finalizer = weakref.finalize(
            self, _release_slot_on_gc, pool, self._slot_box, self._evt_box
        )

    def start_prefetch(self, compute_stream: Any) -> None:
        if self.unpacked or self.prefetched_gpu is not None:
            return
        slot = self._slot_box[0]
        if slot is None:
            return
        cpu_view = slot.view(self.shape, self.dtype, self.nbytes)
        if self.device.type != "cuda":
            self.prefetched_gpu = cpu_view.clone()
            return

        # Allocate on the compute stream so PyTorch's caching allocator reuses
        # the primary stream pool (zero extra copy-stream pool fragmentation!).
        gpu_buf = torch.empty(self.shape, dtype=self.dtype, device=self.device)
        alloc_evt = torch.cuda.Event()
        alloc_evt.record(compute_stream)
        with torch.cuda.stream(self._copy_stream):
            if self._d2h_done_evt is not None:
                self._copy_stream.wait_event(self._d2h_done_evt)
            self._copy_stream.wait_event(alloc_evt)
            gpu_buf.copy_(cpu_view, non_blocking=True)
            h2d_evt = torch.cuda.Event()
            h2d_evt.record(self._copy_stream)
        gpu_buf.record_stream(self._copy_stream)
        self.prefetched_gpu = gpu_buf
        self.h2d_done_evt = h2d_evt
        self._evt_box[0] = h2d_evt

    def unpack(self) -> Tensor:
        if self.unpacked:
            raise RuntimeError(
                f"GLM-5.3 mHC offloaded boundary tensor at layer {self.layer_idx} "
                "cannot be unpacked more than once (disable offload for retain_graph=True)."
            )
        t0 = time.perf_counter()
        self.unpacked = True
        was_prefetched = self.prefetched_gpu is not None
        if not was_prefetched:
            compute_stream = (
                torch.cuda.current_stream(self.device)
                if self.device.type == "cuda"
                else None
            )
            self.start_prefetch(compute_stream)

        gpu_buf = self.prefetched_gpu
        assert gpu_buf is not None
        self.prefetched_gpu = None
        h2d_evt = self.h2d_done_evt
        self.h2d_done_evt = None
        self._d2h_done_evt = None

        if self.device.type == "cuda" and h2d_evt is not None:
            compute_stream = torch.cuda.current_stream(self.device)
            compute_stream.wait_event(h2d_evt)

        slot = self._slot_box[0]
        if slot is not None:
            self._slot_box[0] = None
            self._finalizer.detach()
            self._pool.release(slot, reuse_event=h2d_evt)

        wait_ms = (time.perf_counter() - t0) * 1000.0
        session = self._session
        self._session = None
        if session is not None:
            session.on_handle_unpacked(
                self.layer_idx,
                was_prefetched=was_prefetched,
                wait_ms=wait_ms,
            )
        return gpu_buf


class _MhcOffloadSession:
    """Per-forward-pass offload state connecting pack, prefetch, and unpack."""

    def __init__(
        self,
        *,
        controller: Glm53MhcOffloadController,
        offload_layers: frozenset[int],
    ) -> None:
        self.controller = controller
        self.offload_layers = offload_layers
        self.candidates: dict[
            int, tuple[int, tuple[int, ...], torch.dtype, torch.device]
        ] = {}
        self.pending_handles: dict[int, weakref.ref[_OffloadedMhcHandle]] = {}
        self.packed_count = 0
        self.packed_bytes = 0
        self._last_d2h_evt: Any = None

    def flush_inflight_d2h(self) -> None:
        """Ensure the previous offloaded tensor's D2H copy completed so its GPU block is reclaimable."""
        evt = self._last_d2h_evt
        if evt is not None:
            evt.synchronize()
            self._last_d2h_evt = None

    def note_layer_input(self, layer_idx: int, hidden_states: Tensor) -> None:
        ptr = int(hidden_states.data_ptr())
        if layer_idx in self.offload_layers:
            self.candidates[ptr] = (
                layer_idx,
                tuple(hidden_states.shape),
                hidden_states.dtype,
                hidden_states.device,
            )
        else:
            self.candidates.pop(ptr, None)

    def pack_hook(self, tensor: Tensor) -> Any:
        if tensor.ndim != 4 or tensor.numel() == 0 or not tensor.is_floating_point():
            return tensor
        ptr = int(tensor.data_ptr())
        candidate = self.candidates.get(ptr)
        if candidate is None:
            return tensor
        layer_idx, exp_shape, exp_dtype, exp_device = candidate
        if (
            tuple(tensor.shape) != exp_shape
            or tensor.dtype is not exp_dtype
            or tensor.device != exp_device
        ):
            return tensor
        self.candidates.pop(ptr, None)

        src = tensor if tensor.is_contiguous() else tensor.contiguous()
        nbytes = int(src.numel() * src.element_size())
        is_cuda = src.device.type == "cuda"
        slot = self.controller.pool.acquire(nbytes, pinned=is_cuda)
        cpu_view = slot.view(exp_shape, exp_dtype, nbytes)

        copy_stream: Any = None
        d2h_done_evt: Any = None
        if is_cuda:
            # Cap in-flight D2H copies to 1 so PyTorch's caching allocator can
            # immediately reclaim the previous offloaded layer's GPU memory block
            # (normally already completed during intervening layer compute).
            self.flush_inflight_d2h()
            compute_stream = torch.cuda.current_stream(src.device)
            copy_stream = self.controller.get_copy_stream(src.device)
            d2h_start_evt = torch.cuda.Event()
            d2h_start_evt.record(compute_stream)
            with torch.cuda.stream(copy_stream):
                if slot.reuse_event is not None:
                    copy_stream.wait_event(slot.reuse_event)
                    slot.reuse_event = None
                copy_stream.wait_event(d2h_start_evt)
                cpu_view.copy_(src, non_blocking=True)
                d2h_done_evt = torch.cuda.Event()
                d2h_done_evt.record(copy_stream)
            src.record_stream(copy_stream)
            self._last_d2h_evt = d2h_done_evt
        else:
            cpu_view.copy_(src)

        handle = _OffloadedMhcHandle(
            layer_idx=layer_idx,
            shape=exp_shape,
            dtype=exp_dtype,
            device=exp_device,
            nbytes=nbytes,
            slot=slot,
            pool=self.controller.pool,
            copy_stream=copy_stream,
            d2h_done_evt=d2h_done_evt,
            session=self,
        )
        self.pending_handles[layer_idx] = weakref.ref(handle)
        self.packed_count += 1
        self.packed_bytes += nbytes
        self.controller.stats.total_packs += 1
        return handle

    def unpack_hook(self, saved: Any) -> Tensor:
        if isinstance(saved, _OffloadedMhcHandle):
            return saved.unpack()
        return saved

    def maybe_prefetch_for_recompute(self, recomputing_layer_idx: int) -> None:
        target_idx = recomputing_layer_idx - 1
        handle_ref = self.pending_handles.get(target_idx)
        if handle_ref is None:
            return
        handle = handle_ref()
        if handle is None or handle.unpacked or handle.prefetched_gpu is not None:
            return
        compute_stream = (
            torch.cuda.current_stream(handle.device)
            if handle.device.type == "cuda"
            else None
        )
        handle.start_prefetch(compute_stream)

    def on_handle_unpacked(
        self,
        layer_idx: int,
        *,
        was_prefetched: bool,
        wait_ms: float,
    ) -> None:
        self.pending_handles.pop(layer_idx, None)
        stats = self.controller.stats
        stats.total_unpacks += 1
        stats.total_unpack_host_ms += wait_ms
        if was_prefetched:
            stats.prefetch_hits += 1
        else:
            stats.prefetch_misses += 1
        if not self.pending_handles:
            self.controller.prune_dead_sessions()


class Glm53MhcOffloadController:
    """Manages reusable pinned host buffers, copy stream, and sessions for one decoder."""

    def __init__(
        self,
        *,
        num_layers: int,
        offload_layers_override: int | None = None,
    ) -> None:
        self.num_layers = int(num_layers)
        self.offload_layers_override = offload_layers_override
        self.pool = _PinnedHostBufferPool()
        self._copy_streams: dict[torch.device, Any] = {}
        self._active_sessions: list[weakref.ref[_MhcOffloadSession]] = []
        self.stats = Glm53MhcOffloadStats()

    def get_copy_stream(self, device: torch.device) -> Any:
        stream = self._copy_streams.get(device)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            self._copy_streams[device] = stream
        return stream

    def resolve_offload_layers(self, *, is_cuda: bool) -> frozenset[int]:
        if self.offload_layers_override is not None:
            count = min(
                max(0, int(self.offload_layers_override)), max(0, self.num_layers - 1)
            )
        else:
            count = parse_glm53_mhc_offload_layers(self.num_layers, is_cuda=is_cuda)
        return select_mhc_offload_layer_indices(self.num_layers, count)

    def prune_dead_sessions(self) -> list[_MhcOffloadSession]:
        alive: list[_MhcOffloadSession] = []
        kept_refs: list[weakref.ref[_MhcOffloadSession]] = []
        for ref in self._active_sessions:
            sess = ref()
            if sess is not None and sess.pending_handles:
                alive.append(sess)
                kept_refs.append(ref)
        self._active_sessions = kept_refs
        return alive

    @torch.compiler.disable
    def on_layer_enter(self, local_layer_idx: int, hidden_states: Tensor) -> None:
        if hidden_states.ndim != 4:
            return
        if not torch.is_grad_enabled():
            session = _ACTIVE_FORWARD_SESSION.get()
            if session is not None and session.controller is self:
                session.note_layer_input(local_layer_idx, hidden_states)
            return
        # Recompute pass during backward: prefetch the next offloaded layer (L - 1)
        # asynchronously while layer L computes, only when a single session is live
        # so multi-microbatch queues can never prefetch the wrong microbatch.
        alive = self.prune_dead_sessions()
        if len(alive) == 1:
            alive[0].maybe_prefetch_for_recompute(local_layer_idx)

    @torch.compiler.disable
    @contextmanager
    def checkpointed_forward_scope(
        self, *, is_cuda: bool
    ) -> Iterator[_MhcOffloadSession | None]:
        if not torch.is_grad_enabled():
            yield None
            return
        offload_layers = self.resolve_offload_layers(is_cuda=is_cuda)
        if not offload_layers:
            yield None
            return
        session = _MhcOffloadSession(
            controller=self,
            offload_layers=offload_layers,
        )
        self.prune_dead_sessions()
        self._active_sessions.append(weakref.ref(session))
        token = _ACTIVE_FORWARD_SESSION.set(session)
        try:
            with torch.autograd.graph.saved_tensors_hooks(
                session.pack_hook, session.unpack_hook
            ):
                yield session
        finally:
            session.flush_inflight_d2h()
            session.candidates.clear()
            _ACTIVE_FORWARD_SESSION.reset(token)
            self.stats.steps += 1
            self.stats.last_offloaded_layers = session.packed_count
            self.stats.last_offloaded_bytes = session.packed_bytes
            if not session.pending_handles:
                self.prune_dead_sessions()


@torch.compiler.disable
def notify_glm53_mhc_layer_enter(layer: Any, hidden_states: Tensor) -> None:
    """Zero-guard Dynamo-safe entry hook called from `Glm53TransformerLayer.forward`.

    Reads `_mhc_offload_controller` and `_mhc_offload_local_idx` inside a
    `@torch.compiler.disable` boundary so `torch._dynamo` never specializes or
    guards on per-layer integer attributes (`self._mhc_offload_local_idx == k`).
    """
    if hidden_states.ndim != 4:
        return
    controller = getattr(layer, "_mhc_offload_controller", None)
    if controller is None:
        return
    local_idx = getattr(layer, "_mhc_offload_local_idx", None)
    if local_idx is None:
        local_idx = int(getattr(layer, "layer_number", 1)) - 1
    controller.on_layer_enter(int(local_idx), hidden_states)


@contextmanager
def glm53_mhc_offload_context(
    layers: Sequence[Any],
    *,
    is_cuda: bool,
    offload_layers: int | None = None,
    controller: Glm53MhcOffloadController | None = None,
) -> Iterator[Glm53MhcOffloadController]:
    """Attach an offload controller to `layers` for one checkpointed forward scope."""
    ctrl = (
        controller
        if controller is not None
        else Glm53MhcOffloadController(
            num_layers=len(layers),
            offload_layers_override=offload_layers,
        )
    )
    prev = [
        (
            layer,
            getattr(layer, "_mhc_offload_controller", None),
            getattr(layer, "_mhc_offload_local_idx", None),
        )
        for layer in layers
    ]
    for idx, layer in enumerate(layers):
        setattr(layer, "_mhc_offload_controller", ctrl)
        setattr(layer, "_mhc_offload_local_idx", idx)
    try:
        with ctrl.checkpointed_forward_scope(is_cuda=is_cuda):
            yield ctrl
    finally:
        # Leave controller attached when caller supplied a persistent controller
        # so backward recompute hooks can still prefetch across layers.
        if controller is None:
            for layer, old_ctrl, old_idx in prev:
                if old_ctrl is None and hasattr(layer, "_mhc_offload_controller"):
                    setattr(layer, "_mhc_offload_controller", None)
                else:
                    setattr(layer, "_mhc_offload_controller", old_ctrl)
                if old_idx is None and hasattr(layer, "_mhc_offload_local_idx"):
                    setattr(layer, "_mhc_offload_local_idx", None)
                else:
                    setattr(layer, "_mhc_offload_local_idx", old_idx)


_MHC_OFFLOAD_DISPATCH_FLAG = "_art_glm53_mhc_offload_dispatch"


def _install_glm53_checkpointed_forward_dispatch() -> None:
    """Route full-recompute `checkpointed_forward` through each decoder's controller.

    megatron-core 0.20.1 removed `TransformerBlock._checkpointed_forward`; the block
    forward now calls the module-level `transformer_block.checkpointed_forward(self, ...)`
    (re-exported from `megatron.core.recompute`). Wrap that module global, as the Gemma4
    full-recompute patch does, and open the offload scope only for decoders carrying a
    GLM-5.3 controller.
    """
    from megatron.core.transformer import transformer_block

    original = getattr(transformer_block, "checkpointed_forward", None)
    if not callable(original):
        raise RuntimeError(
            "GLM-5.3 mHC offload requires megatron.core.transformer.transformer_block."
            "checkpointed_forward (megatron-core >= 0.20.1); it is missing, so the "
            "pinned-host offload cannot hook full activation recompute."
        )
    if getattr(original, _MHC_OFFLOAD_DISPATCH_FLAG, False):
        return

    def dispatch(block: Any, *args: Any, **kwargs: Any) -> Any:
        controller = getattr(block, "_art_glm53_mhc_offload_controller", None)
        if not isinstance(controller, Glm53MhcOffloadController):
            return original(block, *args, **kwargs)
        active = _ACTIVE_FORWARD_SESSION.get()
        if active is not None and active.controller is controller:
            # Already inside this decoder's scope (e.g. the dispatch was wrapped twice).
            return original(block, *args, **kwargs)
        hidden_states = args[0] if args else kwargs.get("hidden_states")
        is_cuda = bool(isinstance(hidden_states, Tensor) and hidden_states.is_cuda)
        with controller.checkpointed_forward_scope(is_cuda=is_cuda):
            return original(block, *args, **kwargs)

    setattr(dispatch, _MHC_OFFLOAD_DISPATCH_FLAG, True)
    setattr(dispatch, "__wrapped__", original)
    transformer_block.checkpointed_forward = dispatch


def install_glm53_mhc_offload(
    model_chunks: Sequence[Any],
) -> list[Glm53MhcOffloadController]:
    """Install selective pinned-host mHC boundary offload on GLM-5.3 Megatron decoders.

    Returns one controller per decoder with layers. Raises instead of silently skipping
    when a chunk has no decoder or the full-recompute hook point is missing.
    """
    controllers: list[Glm53MhcOffloadController] = []
    for chunk in model_chunks:
        module = chunk
        while hasattr(module, "module"):
            module = module.module
        gpt = getattr(module, "language_model", module)
        decoder = getattr(gpt, "decoder", None)
        if decoder is None:
            raise RuntimeError(
                "GLM-5.3 mHC offload found no decoder on model chunk "
                f"{type(module).__name__}; refusing to silently skip offload install."
            )
        existing = getattr(decoder, "_art_glm53_mhc_offload_controller", None)
        if isinstance(existing, Glm53MhcOffloadController):
            _install_glm53_checkpointed_forward_dispatch()
            controllers.append(existing)
            continue
        layers = list(getattr(decoder, "layers", ()))
        if not layers:
            # A pipeline stage without decoder layers has no mHC boundaries to offload.
            continue
        _install_glm53_checkpointed_forward_dispatch()
        controller = Glm53MhcOffloadController(num_layers=len(layers))
        for local_idx, layer in enumerate(layers):
            setattr(layer, "_mhc_offload_controller", controller)
            setattr(layer, "_mhc_offload_local_idx", local_idx)
        decoder._art_glm53_mhc_offload_controller = controller
        controllers.append(controller)
    return controllers


__all__ = [
    "DEFAULT_GLM53_MHC_OFFLOAD_LAYERS",
    "DEFAULT_GLM53_MHC_OFFLOAD_LAYERS_COMPACT_HBM",
    "GLM53_MHC_OFFLOAD_LAYERS_ENV",
    "Glm53MhcOffloadController",
    "Glm53MhcOffloadStats",
    "glm53_mhc_offload_context",
    "install_glm53_mhc_offload",
    "notify_glm53_mhc_layer_enter",
    "parse_glm53_mhc_offload_layers",
    "select_mhc_offload_layer_indices",
]
