"""Private TrainerRank implementation."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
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
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from dataclasses import field as dataclass_field
from functools import lru_cache, partial
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import struct
import threading
import time
import traceback
from types import TracebackType
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Literal,
    NamedTuple,
    NotRequired,
    Self,
    SupportsIndex,
    TypedDict,
    TypeVar,
    cast,
    overload,
)
import weakref
import zlib

import torch
from torch.autograd.function import FunctionCtx
import torch.distributed as dist
from typing_extensions import TypeIs

from art.megatron.prefix_tree_packing import (
    PrefixTreePack,
    _local_position_pairs,
    estimate_prefix_tree_packed_tokens,  # noqa: F401  # read as ``_impl.X`` by _memory / _micro_batch_planner
)
from art.megatron.vision import (
    ImageInput,
    VisionSidecar,
    load_vision_sidecar_for_runtime,
    packed_image_span_ids,
    validate_sequence_images,
)
from art.trainer_rank import (  # noqa: F401  # ``_gdn_memory`` is read as ``_impl.X`` by _memory / _micro_batch_planner
    _gdn_memory,
    _planner_evidence,
    _planner_misses,
)
from art.trainer_rank._backward_work import BackwardWork
from art.trainer_rank._backward_work import region as _backward_region
from art.trainer_rank._expert_schedule import ExpertSchedule
from art.trainer_rank._planner_cost import (
    ModelGeometry,
    ParallelShape,
    ScoringSelection,
    select_scoring,
)
from art.trainer_rank._prefix_tree_materializer import (  # noqa: F401  # read as ``_impl.X`` by _memory / _micro_batch_planner
    materialize_prefix_tree_layout,
)
from art.trainer_rank._prefix_tree_planner import (
    CanonicalPrefixTree,
    PrefixTreeLayout,
    canonical_token_rows_fingerprint,
)
from art.trainer_rank._targets import gather_target_logits
from art.trainer_rank._telemetry import phase as _telemetry_phase

if TYPE_CHECKING:
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.packed_seq_params import PackedSeqParams

    from art.megatron.context_parallel.types import (
        ArtContextParallelState,
        ParallelTopology,
    )
    from art.megatron.lora import LoRASlotRef
    from art.megatron.prefix_tree_state import PrefixTreeAttentionState
    from art.megatron.train import TrainingRuntime
    from art.trainer_rank._checkpoint import (
        CustomOptimizerState,
        PreparedCheckpoint,
        PreparedCustomPayload,
        _FinalizedSave,
        _PreparedSave,
        _SnapshotSpill,
    )
    from art.trainer_rank._lora_export import _PreparedLoraExport


@dataclass(frozen=True)
class AdamParams:
    learning_rate: float
    beta1: float = 0.9
    beta2: float = 0.99
    weight_decay: float = 0.1
    grad_clip_norm: float = 0.1


@dataclass(frozen=True)
class TopK:
    logprobs: torch.Tensor
    tokens: torch.Tensor


LogprobsT = TypeVar("LogprobsT", bound=torch.Tensor | None, covariant=True)
TopKT = TypeVar("TopKT", bound=TopK | None, covariant=True)
LogitsT = TypeVar("LogitsT", bound=torch.Tensor | None, covariant=True)
HiddenStatesT = TypeVar("HiddenStatesT", bound=torch.Tensor | None, covariant=True)
T = TypeVar("T")
ModuleT = TypeVar("ModuleT", bound=torch.nn.Module)

_MEMORY_PROFILE_TRUST_GROWTH = 8

# Internal calibrated planner policy. These are deliberately not user knobs:
# prefix sharing, head chunking, and memory margins are planner decisions.
_MEMORY_SAFETY_FACTOR = 1.10
_MEMORY_RESERVE_FRACTION = 0.03
_HEAD_CHUNK_TOKENS = 512
# An unprofiled full-recompute gradient wave's first execution keeps two fixed
# 32 MiB transients live at its peak (Qwen3.6-35B-A3B CP2: the RoPE frequencies
# and a frozen linear's output, at 2k to 20k tokens); warm waves do not.
_COLD_RECOMPUTE_TRANSIENT_BYTES = 64 * 2**20
# The TP x SP traces (dense Qwen3.8-27B, TP2 and TP4) held a third: TE's 32 MiB
# cuBLAS workspace, allocated by the process's first wave.
_SEQUENCE_PARALLEL_COLD_TRANSIENT_BYTES = 3 * 32 * 2**20
_PLANNER_REFINEMENT_BUDGET = 2_000
_LAYOUT_SELECTION_CACHE_LIMIT = 64

# Test-only layout anchor forcing for paired acceptance measurement. Both
# variables must be set; the hook is inert in production.
logger = logging.getLogger(__name__)

_TEST_HOOKS_ENV = "ART_TRAINER_RANK_TEST_HOOKS"
_TEST_ANCHOR_ENV = "ART_TRAINER_RANK_TEST_ANCHOR"
# Test-only usable-memory cap (bytes) for split/decline acceptance cells.
_TEST_MEMORY_LIMIT_ENV = "ART_TRAINER_RANK_TEST_MEMORY_LIMIT_BYTES"

_U64_STRUCT = struct.Struct("<Q")

# Layout selected when the cost-optimal layout cannot be admitted: full sharing
# minimizes packed tokens, and its packed count is monotone in wave width, so
# it is the feasibility predicate the width search relies on.
_MEMORY_MINIMAL_ANCHOR = "full_sharing"
_CHECKPOINT_PREFETCH_EXECUTOR: tuple[int, ThreadPoolExecutor] | None = None
_CHECKPOINT_PREFETCH_EXECUTOR_LOCK = threading.Lock()


def _checkpoint_prefetch_executor() -> ThreadPoolExecutor:
    global _CHECKPOINT_PREFETCH_EXECUTOR
    pid = os.getpid()
    with _CHECKPOINT_PREFETCH_EXECUTOR_LOCK:
        if (
            _CHECKPOINT_PREFETCH_EXECUTOR is None
            or _CHECKPOINT_PREFETCH_EXECUTOR[0] != pid
        ):
            _CHECKPOINT_PREFETCH_EXECUTOR = (
                pid,
                ThreadPoolExecutor(thread_name_prefix="art-checkpoint-prefetch"),
            )
        return _CHECKPOINT_PREFETCH_EXECUTOR[1]


class _AdapterConfig(TypedDict):
    base_model_name_or_path: str
    revision: NotRequired[str | None]
    r: int
    lora_alpha: float
    target_modules: str | list[str]
    num_attention_heads: NotRequired[int]
    num_key_value_heads: NotRequired[int]
    head_dim: NotRequired[int]
    hidden_size: NotRequired[int]


class _Unset:
    pass


Unset = _Unset()
type AdapterSelection = str | None | _Unset


@dataclass(frozen=True)
class _LocalLoRASlotRef:
    name: str | None


@dataclass(frozen=True)
class ForwardOutput(Generic[LogprobsT, TopKT, LogitsT, HiddenStatesT]):
    """Per-request tensors in flattened input order, replicated across TP/CP."""

    target_logprobs: LogprobsT
    top_k: TopKT
    logits: LogitsT
    hidden_states: HiddenStatesT
    checkpoint: str | None = None
    no_grad: bool = False


@dataclass(slots=True)
class ForwardInput(Generic[LogprobsT, TopKT, LogitsT, HiddenStatesT]):
    """Flattened inputs with optional [tokens, model layers, top-k] expert IDs.

    Routes align with input tokens without a shift and must contain no missing
    (-1) IDs. Shared token prefixes use the first sequence's routes. Omit routes
    for normal model routing. Forward logprobs always describe raw model scores.
    Optional ``images`` carry multimodal image spans aligned to expanded
    ``input_tokens`` offsets; when empty (default), the zero-overhead text-only
    path executes unchanged.
    """

    input_tokens: torch.Tensor
    routed_experts: torch.Tensor | None = None
    target_tokens: torch.Tensor | None = None
    top_k: int | None = None
    logits: bool = False
    hidden_states: bool = False
    no_grad: bool | None = None
    checkpoint: AdapterSelection = Unset
    images: tuple[ImageInput, ...] = ()

    @overload
    def __new__(
        cls,
        *,
        input_tokens: torch.Tensor,
        routed_experts: torch.Tensor | None = None,
        target_tokens: None = None,
        top_k: None = None,
        logits: Literal[False] = False,
        hidden_states: Literal[False] = False,
        no_grad: bool | None = None,
        checkpoint: AdapterSelection = Unset,
        images: tuple[ImageInput, ...] = (),
    ) -> "ForwardInput[None, None, None, None]": ...

    @overload
    def __new__(
        cls,
        *,
        input_tokens: torch.Tensor,
        routed_experts: torch.Tensor | None = None,
        target_tokens: torch.Tensor,
        top_k: None = None,
        logits: Literal[False] = False,
        hidden_states: Literal[False] = False,
        no_grad: bool | None = None,
        checkpoint: AdapterSelection = Unset,
        images: tuple[ImageInput, ...] = (),
    ) -> "ForwardInput[torch.Tensor, None, None, None]": ...

    @overload
    def __new__(
        cls,
        *,
        input_tokens: torch.Tensor,
        routed_experts: torch.Tensor | None = None,
        target_tokens: None = None,
        top_k: int,
        logits: Literal[False] = False,
        hidden_states: Literal[False] = False,
        no_grad: bool | None = None,
        checkpoint: AdapterSelection = Unset,
        images: tuple[ImageInput, ...] = (),
    ) -> "ForwardInput[None, TopK, None, None]": ...

    @overload
    def __new__(
        cls,
        *,
        input_tokens: torch.Tensor,
        routed_experts: torch.Tensor | None = None,
        target_tokens: None = None,
        top_k: None = None,
        logits: Literal[True],
        hidden_states: Literal[False] = False,
        no_grad: bool | None = None,
        checkpoint: AdapterSelection = Unset,
        images: tuple[ImageInput, ...] = (),
    ) -> "ForwardInput[None, None, torch.Tensor, None]": ...

    @overload
    def __new__(
        cls,
        *,
        input_tokens: torch.Tensor,
        routed_experts: torch.Tensor | None = None,
        target_tokens: None = None,
        top_k: None = None,
        logits: Literal[False] = False,
        hidden_states: Literal[True],
        no_grad: bool | None = None,
        checkpoint: AdapterSelection = Unset,
        images: tuple[ImageInput, ...] = (),
    ) -> "ForwardInput[None, None, None, torch.Tensor]": ...

    @overload
    def __new__(
        cls,
        *,
        input_tokens: torch.Tensor,
        routed_experts: torch.Tensor | None = None,
        target_tokens: torch.Tensor,
        top_k: int,
        logits: Literal[False] = False,
        hidden_states: Literal[False] = False,
        no_grad: bool | None = None,
        checkpoint: AdapterSelection = Unset,
        images: tuple[ImageInput, ...] = (),
    ) -> "ForwardInput[torch.Tensor, TopK, None, None]": ...

    @overload
    def __new__(
        cls,
        *,
        input_tokens: torch.Tensor,
        routed_experts: torch.Tensor | None = None,
        target_tokens: torch.Tensor,
        top_k: None = None,
        logits: Literal[True],
        hidden_states: Literal[False] = False,
        no_grad: bool | None = None,
        checkpoint: AdapterSelection = Unset,
        images: tuple[ImageInput, ...] = (),
    ) -> "ForwardInput[torch.Tensor, None, torch.Tensor, None]": ...

    @overload
    def __new__(
        cls,
        *,
        input_tokens: torch.Tensor,
        routed_experts: torch.Tensor | None = None,
        target_tokens: torch.Tensor,
        top_k: None = None,
        logits: Literal[False] = False,
        hidden_states: Literal[True],
        no_grad: bool | None = None,
        checkpoint: AdapterSelection = Unset,
        images: tuple[ImageInput, ...] = (),
    ) -> "ForwardInput[torch.Tensor, None, None, torch.Tensor]": ...

    @overload
    def __new__(
        cls,
        *,
        input_tokens: torch.Tensor,
        routed_experts: torch.Tensor | None = None,
        target_tokens: None = None,
        top_k: int,
        logits: Literal[True],
        hidden_states: Literal[False] = False,
        no_grad: bool | None = None,
        checkpoint: AdapterSelection = Unset,
        images: tuple[ImageInput, ...] = (),
    ) -> "ForwardInput[None, TopK, torch.Tensor, None]": ...

    @overload
    def __new__(
        cls,
        *,
        input_tokens: torch.Tensor,
        routed_experts: torch.Tensor | None = None,
        target_tokens: None = None,
        top_k: int,
        logits: Literal[False] = False,
        hidden_states: Literal[True],
        no_grad: bool | None = None,
        checkpoint: AdapterSelection = Unset,
        images: tuple[ImageInput, ...] = (),
    ) -> "ForwardInput[None, TopK, None, torch.Tensor]": ...

    @overload
    def __new__(
        cls,
        *,
        input_tokens: torch.Tensor,
        routed_experts: torch.Tensor | None = None,
        target_tokens: None = None,
        top_k: None = None,
        logits: Literal[True],
        hidden_states: Literal[True],
        no_grad: bool | None = None,
        checkpoint: AdapterSelection = Unset,
        images: tuple[ImageInput, ...] = (),
    ) -> "ForwardInput[None, None, torch.Tensor, torch.Tensor]": ...

    @overload
    def __new__(
        cls,
        *,
        input_tokens: torch.Tensor,
        routed_experts: torch.Tensor | None = None,
        target_tokens: torch.Tensor,
        top_k: int,
        logits: Literal[True],
        hidden_states: Literal[False] = False,
        no_grad: bool | None = None,
        checkpoint: AdapterSelection = Unset,
        images: tuple[ImageInput, ...] = (),
    ) -> "ForwardInput[torch.Tensor, TopK, torch.Tensor, None]": ...

    @overload
    def __new__(
        cls,
        *,
        input_tokens: torch.Tensor,
        routed_experts: torch.Tensor | None = None,
        target_tokens: torch.Tensor,
        top_k: int,
        logits: Literal[False] = False,
        hidden_states: Literal[True],
        no_grad: bool | None = None,
        checkpoint: AdapterSelection = Unset,
        images: tuple[ImageInput, ...] = (),
    ) -> "ForwardInput[torch.Tensor, TopK, None, torch.Tensor]": ...

    @overload
    def __new__(
        cls,
        *,
        input_tokens: torch.Tensor,
        routed_experts: torch.Tensor | None = None,
        target_tokens: torch.Tensor,
        top_k: None = None,
        logits: Literal[True],
        hidden_states: Literal[True],
        no_grad: bool | None = None,
        checkpoint: AdapterSelection = Unset,
        images: tuple[ImageInput, ...] = (),
    ) -> "ForwardInput[torch.Tensor, None, torch.Tensor, torch.Tensor]": ...

    @overload
    def __new__(
        cls,
        *,
        input_tokens: torch.Tensor,
        routed_experts: torch.Tensor | None = None,
        target_tokens: None = None,
        top_k: int,
        logits: Literal[True],
        hidden_states: Literal[True],
        no_grad: bool | None = None,
        checkpoint: AdapterSelection = Unset,
        images: tuple[ImageInput, ...] = (),
    ) -> "ForwardInput[None, TopK, torch.Tensor, torch.Tensor]": ...

    @overload
    def __new__(
        cls,
        *,
        input_tokens: torch.Tensor,
        routed_experts: torch.Tensor | None = None,
        target_tokens: torch.Tensor,
        top_k: int,
        logits: Literal[True],
        hidden_states: Literal[True],
        no_grad: bool | None = None,
        checkpoint: AdapterSelection = Unset,
        images: tuple[ImageInput, ...] = (),
    ) -> "ForwardInput[torch.Tensor, TopK, torch.Tensor, torch.Tensor]": ...

    @overload
    def __new__(
        cls,
        *,
        input_tokens: torch.Tensor,
        routed_experts: torch.Tensor | None = None,
        target_tokens: torch.Tensor | None = None,
        top_k: int | None = None,
        logits: bool = False,
        hidden_states: bool = False,
        no_grad: bool | None = None,
        checkpoint: AdapterSelection = Unset,
        images: tuple[ImageInput, ...] = (),
    ) -> "ForwardInput[torch.Tensor | None, TopK | None, torch.Tensor | None, torch.Tensor | None]": ...

    def __new__(
        cls,
        *,
        input_tokens: torch.Tensor,
        routed_experts: torch.Tensor | None = None,
        target_tokens: torch.Tensor | None = None,
        top_k: int | None = None,
        logits: bool = False,
        hidden_states: bool = False,
        no_grad: bool | None = None,
        checkpoint: AdapterSelection = Unset,
        images: tuple[ImageInput, ...] = (),
    ) -> Self:
        return object.__new__(cls)

    def __init__(
        self,
        *,
        input_tokens: torch.Tensor,
        routed_experts: torch.Tensor | None = None,
        target_tokens: torch.Tensor | None = None,
        top_k: int | None = None,
        logits: bool = False,
        hidden_states: bool = False,
        no_grad: bool | None = None,
        checkpoint: AdapterSelection = Unset,
        images: tuple[ImageInput, ...] = (),
    ) -> None:
        self.routed_experts = routed_experts
        self.input_tokens = input_tokens
        self.target_tokens = target_tokens
        self.top_k = top_k
        self.logits = logits
        self.hidden_states = hidden_states
        self.no_grad = no_grad
        self.checkpoint = checkpoint
        self.images = images if isinstance(images, tuple) else tuple(images)
        self.__post_init__()

    def __post_init__(self) -> None:
        if self.top_k is not None and self.top_k < 1:
            raise ValueError("top_k must be >= 1")


type AnyForwardInput = ForwardInput[
    torch.Tensor | None,
    TopK | None,
    torch.Tensor | None,
    torch.Tensor | None,
]
type AnyForwardOutput = ForwardOutput[
    torch.Tensor | None,
    TopK | None,
    torch.Tensor | None,
    torch.Tensor | None,
]
type ForwardInputs = AnyForwardInput | Iterable["ForwardInputs"]
type ForwardOutputs = AnyForwardOutput | Sequence["ForwardOutputs"]
ForwardInputsT = TypeVar("ForwardInputsT", bound=ForwardInputs)
ForwardOutputsT = TypeVar("ForwardOutputsT", bound=ForwardOutputs)
MicroBatchInputsT = TypeVar("MicroBatchInputsT", bound=ForwardInputs, covariant=True)
MicroBatchOutputsT = TypeVar("MicroBatchOutputsT", bound=ForwardOutputs, covariant=True)


@dataclass(frozen=True)
class MicroBatch(Generic[MicroBatchInputsT, MicroBatchOutputsT]):
    inputs: Sequence[MicroBatchInputsT]
    outputs: Sequence[MicroBatchOutputsT]
    indices: Sequence[int]
    stats: "MicroBatchStats"

    def select(self, xs: Sequence[T]) -> Sequence[T]:
        return [xs[i] for i in self.indices]


@dataclass(frozen=True)
class MicroBatchStats:
    global_start: int
    global_stop: int
    global_count: int
    local_count: int
    packed_tokens: int
    logical_tokens: int
    estimated_required_bytes: int
    available_bytes: int
    rejected_candidates: int
    cold_start: bool
    subforward_count: int = 1


class TrainerRankMemoryError(RuntimeError):
    """Bounded conservative planning could not safely admit this call.

    This is not an infeasibility proof: it means the planner's bounded search
    and conservative admission margin found no plan predicted to fit. The
    error reports only what the caller can act on.
    """

    predicted_peak_bytes: int
    usable_limit_bytes: int
    suggestion: str

    def __init__(
        self,
        message: str,
        *,
        predicted_peak_bytes: int = 0,
        usable_limit_bytes: int = 0,
        suggestion: str = "",
    ) -> None:
        super().__init__(message)
        self.predicted_peak_bytes = predicted_peak_bytes
        self.usable_limit_bytes = usable_limit_bytes
        self.suggestion = suggestion

    def __reduce__(self) -> tuple[object, ...]:
        # Keyword-only fields do not survive the default Exception reduce;
        # carry them as state so pickling across process boundaries keeps the
        # actionable numbers.
        return (
            type(self),
            (self.args[0] if self.args else "",),
            {
                "predicted_peak_bytes": self.predicted_peak_bytes,
                "usable_limit_bytes": self.usable_limit_bytes,
                "suggestion": self.suggestion,
            },
        )


class TrainerRankRuntimeSupportError(RuntimeError):
    """The current topology or runtime capability is not yet supported."""


class TrainerRankPartialExecutionError(TrainerRankMemoryError):
    """A subforward of an admitted split failed while executing.

    Distinct from an up-front refusal: model execution already began, so the
    call cannot transparently choose another split. Any earlier subforwards'
    graphs were released; runtime state (e.g. RNG) may have advanced.
    """


class TrainerRankSlotStateError(RuntimeError):
    pass


@dataclass
class _CacheRecoveryState:
    # Local, lifetime measurements; reductions never replace these ledgers.
    cost: float = 0.0
    work: float = 0.0
    high: float = 0.0
    # Episode wall-clock totals split by synchronization scope so SUM across
    # parallel ranks measures wall-clock seconds instead of multiplying shared
    # collective pauses by group size, while still summing disjoint DP-local
    # episodes across DP replicas.
    world_cost: float = 0.0
    world_high: float = 0.0
    local_cost: float = 0.0
    local_high: float = 0.0
    recorded_cost: float = 0.0
    recorded_high: float = 0.0
    first_consumed: bool = False
    invalid: bool = False
    owner: object | None = None
    backward: BackwardWork | None = None
    lock: Any = dataclass_field(default_factory=threading.RLock)


class _PlannerObservation(dict[str, Any]):
    """Weakly track retained execution/OOM context until execution cleanup."""


@dataclass(frozen=True)
class _MemoryCheck:
    estimated_required_bytes: int
    available_bytes: int
    fits: bool
    sample: _planner_evidence.MemorySample | None = dataclass_field(
        default=None, compare=False, repr=False
    )
    decision: dict[str, Any] | None = dataclass_field(
        default=None, compare=False, repr=False
    )
    # Extrema above are diagnostics; fits is the conjunction of local fits.
    # Keep each local producer through refreshes of different DP items.
    local_required_bytes: int | None = dataclass_field(
        default=None, compare=False, repr=False
    )
    local_available_bytes: int | None = dataclass_field(
        default=None, compare=False, repr=False
    )


@dataclass(frozen=True)
class _MemoryProfile:
    bytes_per_token: float
    packed_tokens: int
    # Active execution rows only; total-input telemetry can include inactive rows.
    logical_per_packed: float = 1.0
    # Historical forward-retained/forward-peak ratio for calibration telemetry,
    # max-merged only from forward-return observations. Admission uses the
    # independent retained compute rate below, not this ratio of past peaks.
    retained_fraction: float | None = None
    # Separate the retained compute rate from the peak, which also learns
    # caller-owned backward workspace. Requested outputs are charged explicitly.
    retained_compute_bytes_per_token: float | None = None
    # A signature's first executed plan also pays one-time costs (compilation,
    # first-use workspaces), which a small first wave spreads over few tokens.
    # Admission uses the lower of the fit over every observation and the same
    # fit over later flat waves' whole caller-phase peaks (forward plus the
    # caller's loss and backward in the yield), which prices a wave smaller
    # than the smallest of them as if it were that large.
    warm_bytes_per_token: float | None = None
    warm_packed_tokens: int | None = None
    warm_logical_per_packed: float | None = None
    caller_plans: int = 0
    # Read defaults are class attributes, not serialized v1 dataclass fields.
    # Only versioned subclasses store the enabled model's state.
    peak_model_version = 1
    compute_observations = cast(tuple[tuple[int, int], ...], ())
    fixed_compute_bytes = 0
    compute_slope = (0, 1)
    legacy_bytes_per_token = 0.0
    profile_format_version = 1
    rate_floor_tokens = 0
    rate_observations = cast(tuple[tuple[int, int], ...] | None, None)
    absolute_compute_floor = 0
    eligible_packed_tokens = 0
    subfloor_packed_tokens = 0
    retained_rate_tokens = 0
    retained_compute_peaks = cast(tuple[tuple[int, int], ...], ())

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Earlier v2 pickles used the legacy class name. Promote their tagged
        # state on load so dataclass/report encoders cannot drop those fields.
        from ._memory import _memory_profile_from_values

        restored = _memory_profile_from_values(state)
        object.__setattr__(self, "__class__", type(restored))
        self.__dict__.update(vars(restored))


@dataclass(frozen=True)
class _MemoryProfileV2(_MemoryProfile):
    peak_model_version: int = 2
    compute_observations: tuple[tuple[int, int], ...] = ()
    fixed_compute_bytes: int = 0
    compute_slope: tuple[int, int] = (0, 1)
    # A v1 scalar has lost its observations. Never silently discard its bound
    # on update; a fresh calibration/cache key is needed to remove poisoning.
    legacy_bytes_per_token: float = 0.0
    # Fresh collection writes format 5. Earlier formats remain readable; independent
    # token extents and retained floors cannot be recovered from their hulls.
    profile_format_version: int = 2
    rate_floor_tokens: int = 0
    rate_observations: tuple[tuple[int, int], ...] | None = None
    absolute_compute_floor: int = 0
    eligible_packed_tokens: int = 0
    subfloor_packed_tokens: int = 0
    retained_rate_tokens: int = 0
    retained_compute_peaks: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class _CandidateMicroBatch(Generic[ForwardInputsT]):
    inputs: Sequence[ForwardInputsT]
    indices: tuple[int, ...]
    plan: "_AnyForwardPlan"
    check: _MemoryCheck
    stats_global_count: int
    rejected_candidates: int
    cold_start: bool
    fallback: _CandidateMicroBatch[ForwardInputsT] | None = None


class _SlotGraphSentinel(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx,
        tensor: torch.Tensor,
        marker: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(marker)
        return tensor

    @staticmethod
    def backward(
        ctx: FunctionCtx, *grad_outputs: torch.Tensor
    ) -> tuple[torch.Tensor, None]:
        return grad_outputs[0], None


class _GatherContextParallelRows(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx,
        tensor: torch.Tensor,
        positions: torch.Tensor,
        length: int,
        group: dist.ProcessGroup,
    ) -> torch.Tensor:
        ctx.save_for_backward(positions)
        # Each source row has one owner. Scatter + SUM handles unequal/empty
        # shards without padded all-gather buffers, including for full logits.
        output = tensor.new_zeros((length, *tensor.shape[1:]))
        output.index_copy_(0, positions, tensor)
        dist.all_reduce(output, group=group)
        return output

    @staticmethod
    def backward(
        ctx: FunctionCtx, *grad_outputs: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None]:
        (positions,) = cast(tuple[torch.Tensor, ...], getattr(ctx, "saved_tensors"))
        # The caller's loss is replicated over CP, just as over TP after the
        # sequence-parallel gather with tensor_parallel_output_grad=False.
        # Route one copy to its owner, without summing CP copies of the loss.
        return grad_outputs[0].index_select(0, positions), None, None, None


class _CustomSlotGraphSentinel(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx,
        tensor: torch.Tensor,
        marker: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(marker)
        return tensor

    @staticmethod
    def backward(
        ctx: FunctionCtx, *grad_outputs: torch.Tensor
    ) -> tuple[torch.Tensor, None]:
        saved_tensors = cast(tuple[torch.Tensor, ...], getattr(ctx, "saved_tensors"))
        (marker,) = saved_tensors

        def finish() -> None:
            try:
                getattr(ctx, "saved_tensors")
            except RuntimeError:
                marker.fill_(True)

        torch.autograd.Variable._execution_engine.queue_callback(finish)
        return grad_outputs[0], None


@dataclass(eq=False)
class _CustomTensorTracker:
    trainer: weakref.ReferenceType[TrainerRank]
    ref: LoRASlotRef
    name: str
    generation: object
    active: bool = False

    def validate(self) -> TrainerRank:
        trainer = self.trainer()
        slot = (
            None
            if trainer is None or self.ref.name is None
            else trainer._checkpoint_slots.get(self.ref.name)
        )
        current = None if slot is None else slot.custom.get(self.name)
        if self.active and (
            current is None or current.generation is not self.generation
        ):
            raise TrainerRankSlotStateError(
                f"Custom checkpoint object {self.name!r} is stale because checkpoint "
                f"{self.ref.name!r} was replaced. Register it again from the current "
                "checkpoint before use."
            )
        if trainer is None:
            raise TrainerRankSlotStateError(
                f"Custom checkpoint object {self.name!r} no longer has a TrainerRank"
            )
        return trainer

    def record(self, marker: torch.Tensor) -> None:
        trainer = self.validate()
        trainer._slot_graphs().setdefault(self.ref, []).append(weakref.ref(marker))


class _TrackedTensor(torch.Tensor):
    _art_tracker: _CustomTensorTracker

    @staticmethod
    def __new__(
        cls,
        data: torch.Tensor,
        tracker: _CustomTensorTracker,
    ) -> Self:
        value = torch.Tensor._make_subclass(cls, data, require_grad=False)
        value._art_tracker = tracker
        return value

    def __deepcopy__(self, memo: dict[int, object]) -> torch.Tensor:
        existing = memo.get(id(self))
        if isinstance(existing, torch.Tensor):
            return existing
        with torch._C.DisableTorchFunctionSubclass():
            result = self.as_subclass(torch.Tensor).detach().clone()
        memo[id(self)] = result
        return result

    def __reduce_ex__(self, proto: SupportsIndex) -> str | tuple[Any, ...]:
        with torch._C.DisableTorchFunctionSubclass():
            plain = self.as_subclass(torch.Tensor).detach().clone()
        return cast(str | tuple[Any, ...], plain.__reduce_ex__(proto))

    @classmethod
    def __torch_function__(
        cls,
        func: Callable[..., object],
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        return _tracked_tensor_function(func, types, args, kwargs or {})


class _TrackedParameter(torch.nn.Parameter):
    _art_tracker: _CustomTensorTracker

    def __new__(
        cls,
        data: torch.Tensor,
        tracker: _CustomTensorTracker,
        requires_grad: bool = True,
    ) -> Self:
        value = super().__new__(cls, data, requires_grad=requires_grad)
        value._art_tracker = tracker
        return value

    def __init__(
        self,
        data: torch.Tensor,
        tracker: _CustomTensorTracker,
        requires_grad: bool = True,
    ) -> None:
        del data, tracker, requires_grad

    def __setattr__(self, name: str, value: object) -> None:
        if name == "grad":
            with torch._C.DisableTorchFunctionSubclass():
                super().__setattr__(name, value)
            return
        super().__setattr__(name, value)

    def __deepcopy__(self, memo: dict[int, object]) -> torch.nn.Parameter:
        existing = memo.get(id(self))
        if isinstance(existing, torch.nn.Parameter):
            return existing
        with torch._C.DisableTorchFunctionSubclass():
            data = self.as_subclass(torch.Tensor).detach().clone()
            requires_grad = self.requires_grad
        result = torch.nn.Parameter(data, requires_grad=requires_grad)
        memo[id(self)] = result
        return result

    def __reduce_ex__(self, proto: SupportsIndex) -> str | tuple[Any, ...]:
        with torch._C.DisableTorchFunctionSubclass():
            data = self.as_subclass(torch.Tensor).detach().clone()
            requires_grad = self.requires_grad
        return cast(
            str | tuple[Any, ...],
            torch.nn.Parameter(data, requires_grad=requires_grad).__reduce_ex__(proto),
        )

    @classmethod
    def __torch_function__(
        cls,
        func: Callable[..., object],
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        return _tracked_tensor_function(func, types, args, kwargs or {})


@dataclass(frozen=True)
class _DynamicOptimizer:
    optimizer: torch.optim.Optimizer
    master_params: tuple[torch.nn.Parameter, ...]


@dataclass(frozen=True)
class _CustomObject:
    kind: Literal["module", "parameter", "buffer"]
    value: torch.nn.Module | torch.nn.Parameter | torch.Tensor
    generation: object


@dataclass
class _CheckpointSlot:
    params: tuple[torch.nn.Parameter, ...] = ()
    config: _AdapterConfig | None = None
    optimizer: _DynamicOptimizer | None = None
    revision: int = 0
    custom: dict[str, _CustomObject] = dataclass_field(default_factory=dict)
    custom_payload: "PreparedCustomPayload | None" = None
    snapshot: bool = False


_KeySetDigest = tuple[int, bytes]


@dataclass(frozen=True)
class _GlobalAdapterKeysCache:
    group: object
    world_size: int
    local_keys: frozenset[str]
    local_digest: _KeySetDigest
    global_keys: frozenset[str]
    rank_digests: tuple[_KeySetDigest, ...]
    rank_digests_tag: bytes


def _key_set_digest(keys: AbstractSet[str]) -> _KeySetDigest:
    encoded = json.dumps(sorted(keys), separators=(",", ":")).encode("utf-8")
    return (len(keys), hashlib.sha256(encoded).digest())


def _rank_digests_tag(rank_digests: Sequence[_KeySetDigest]) -> bytes:
    hasher = hashlib.sha256()
    for count, digest in rank_digests:
        hasher.update(struct.pack("<Q", count))
        hasher.update(digest)
    return hasher.digest()[:16]


def _compress_key_set(keys: AbstractSet[str]) -> bytes:
    encoded = json.dumps(sorted(keys), separators=(",", ":")).encode("utf-8")
    return zlib.compress(encoded, level=1)


def _decompress_key_set(payload: bytes) -> list[str]:
    return cast(list[str], json.loads(zlib.decompress(payload).decode("utf-8")))


def _tensor_view_dedup_key(tensor: torch.Tensor) -> tuple[object, ...]:
    if (
        type(tensor) in (torch.Tensor, torch.nn.Parameter)
        and tensor.layout == torch.strided
        and not tensor.is_meta
        and tensor.numel() > 0
    ):
        return (
            "view",
            tensor.device,
            tensor.dtype,
            tensor.data_ptr(),
            tensor.shape,
            tensor.stride(),
            tensor.is_conj(),
            tensor.is_neg(),
            tensor.requires_grad,
        )
    return ("id", id(tensor))


@dataclass(frozen=True)
class MaterializedCheckpoint:
    """A logical checkpoint and its rank-local materialized directory."""

    path: str
    directory: str


@dataclass
class PushedCheckpoint:
    _trainer: "TrainerRank"
    _path: str | None
    _directory: str | None
    _entered: bool = False
    _closed: bool = False

    def __enter__(self) -> "PushedCheckpoint":
        if self._entered or self._closed:
            raise RuntimeError("Pushed checkpoint context cannot be entered twice")
        self._trainer._push_checkpoint_sync(self._path, self._directory)
        self._entered = True
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        self._exit(exception)
        return False

    def _exit(self, body_error: BaseException | None) -> None:
        try:
            self._pop()
        except BaseException as pop_error:
            if body_error is not None:
                raise BaseExceptionGroup(
                    "checkpoint context body and cleanup both failed",
                    [body_error, pop_error],
                ) from None
            raise

    def _pop(self) -> None:
        if not self._entered:
            return
        ref = self._trainer._slot_ref(self._path)
        if not self._trainer._slot_stack or self._trainer._slot_stack[-1] != ref:
            raise RuntimeError("Pushed checkpoint stack changed before context exit")
        self._trainer.pop_checkpoint()
        self._entered = False
        self._closed = True


@dataclass(frozen=True)
class _ForwardItem:
    request: AnyForwardInput
    input_ids: torch.Tensor
    labels: torch.Tensor | None
    routed_experts: torch.Tensor | None = None
    images: tuple[ImageInput, ...] = ()


@dataclass(frozen=True)
class _PreparedVisionScatter:
    packed_embeddings: torch.Tensor
    dst_rows: torch.Tensor
    src_rows: torch.Tensor


@dataclass(frozen=True)
class _PreparedPackedForward:
    tokens: torch.Tensor
    position_ids: torch.Tensor
    attention_state: "PrefixTreeAttentionState | ArtContextParallelState"
    packed_seq_params: "PackedSeqParams | None"
    positions_by_item: tuple[torch.Tensor, ...]
    source_positions_by_item: tuple[torch.Tensor, ...]
    context_parallel_group: dist.ProcessGroup | None = None
    token_uids: torch.Tensor | None = None
    vision_scatter: _PreparedVisionScatter | None = None
    global_positions_by_item: tuple[torch.Tensor, ...] | None = None
    packed_token_count: int = 0


type _RowMatch = tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]


@dataclass(frozen=True)
class _DeduplicatedTargets:
    """Deduplicated valid ``(row, label)`` targets across items sharing packed rows."""

    row_offsets: torch.Tensor
    labels: torch.Tensor
    chunk_bounds: tuple[int, ...]
    rows_ascending: tuple[bool, ...]
    table_size: int
    has_ignored: bool
    item_indices: torch.Tensor
    item_slices: tuple[tuple[int, tuple[int, ...], int, int, bool], ...]
    local_to_global: torch.Tensor | None = None


@dataclass(frozen=True)
class _MemorySignature:
    topology: tuple[int, int, int, int]
    # (coefficient version, calibrated table id): the score that planned it.
    planner_coefficients: tuple[int, str | None]
    slot_group_count: int
    request_mix: tuple[str, ...]
    grad_enabled: bool
    grad_modes: tuple[bool, ...]
    slot_shapes: tuple[tuple[bool, tuple[tuple[int, ...], ...]], ...] = ()
    # Short single-target requests keep the logical extrapolation, but share
    # the profile learned from longer requests of the same signature.
    short_requests: bool = dataclass_field(default=False, compare=False)


@dataclass(frozen=True)
class _ForwardGroupPlan:
    slot_ref: "LoRASlotRef | None"
    grad_enabled: bool
    request_indices: tuple[int, ...]
    items: tuple[_ForwardItem, ...]
    packed: PrefixTreePack
    layout: PrefixTreeLayout | None = None
    input_row_fingerprints: tuple[tuple[int, str], ...] = ()


@dataclass(frozen=True)
class _FlatForwardPlan:
    request_count: int
    output_metadata: tuple[tuple[str | None, bool], ...]
    groups: tuple[_ForwardGroupPlan, ...]
    # Physical token count: every group's packed length rounded up to the TP
    # multiple that execution pads it to (see ``_physical_tokens``).
    packed_tokens: int
    logical_tokens: int
    output_bytes: int
    signature: _MemorySignature
    selected_max_depth: int = 0
    inactive_logical_tokens: int = 0
    caller_cp_workload: _memory._CPWorkload | None = None
    expert_groups: tuple[_ForwardGroupPlan, ...] | None = None
    expert_extra_bytes: int = 0

    @property
    def active_logical_tokens(self) -> int:
        # Keep total-input telemetry while pricing only executed requests.
        return self.logical_tokens - self.inactive_logical_tokens

    @property
    def grad_segment_count(self) -> int:
        return sum(
            len(group.packed.segments) for group in self.groups if group.grad_enabled
        )

    @property
    def subforward_count(self) -> int:
        return 1


@dataclass(frozen=True)
class _SplitForwardPlan:
    """One public forward executed as sequential subforwards.

    All returned graphs stay live together, so each subforward was admitted
    against the retained memory of the ones before it. ``request_indices``
    maps every subforward's outputs back to the caller's flat request order.
    """

    subforwards: tuple[_FlatForwardPlan, ...]
    request_indices: tuple[tuple[int, ...], ...]
    request_count: int

    @property
    def subforward_count(self) -> int:
        return len(self.subforwards)

    @property
    def groups(self) -> tuple[_ForwardGroupPlan, ...]:
        return tuple(group for plan in self.subforwards for group in plan.groups)

    @property
    def packed_tokens(self) -> int:
        return sum(plan.packed_tokens for plan in self.subforwards)

    @property
    def logical_tokens(self) -> int:
        return sum(plan.logical_tokens for plan in self.subforwards)

    @property
    def output_bytes(self) -> int:
        return sum(plan.output_bytes for plan in self.subforwards)

    @property
    def selected_max_depth(self) -> int:
        return max(plan.selected_max_depth for plan in self.subforwards)

    @property
    def signature(self) -> _MemorySignature:
        return self.subforwards[0].signature


_AnyForwardPlan = _FlatForwardPlan | _SplitForwardPlan


@dataclass(frozen=True)
class _SubforwardCost:
    """Memory terms of one candidate subforward while all graphs stay live.

    ``required`` is its transient peak while running (the planner estimate);
    ``retained`` is what stays allocated after it returns because its graph
    is kept for backward; ``ephemeral`` is the difference.
    """

    required: int
    retained: int
    # Before the safety factor, separate from observed forward retention.
    checkpoint_retained: int = 0
    checkpoint_workspace: int = 0
    checkpoint_input_gradient: int = 0
    # Already in required; backward allowance must not reorder forward execution.
    checkpoint_peak_increment: int = 0
    # HybridEP buffer growth before the safety factor. It is in required, not
    # retained, and persists across a split, which charges the largest once.
    hybridep_growth: int = 0
    # Adapter gradients the recompute backward holds beyond the boundaries it
    # has released (``_checkpoint_adapter_gradient_bytes``), before the safety
    # factor. Split children training the same slots share them, so a split
    # charges the largest once; ``..._slots`` names those slots (sorted JSON
    # of kind/name pairs, "" when none), keeping the cost JSON-serializable.
    checkpoint_adapter_gradient: int = 0
    checkpoint_adapter_gradient_slots: str = ""

    @property
    def ephemeral(self) -> int:
        return self.required - self.retained


_MEMORY_ERROR_SUGGESTION = (
    "Use smaller top-level items, reduce output requests, or call "
    "dp_rank_forward with already-DP-local smaller inputs."
)


def _memory_error(
    *,
    context: str,
    message: str,
    packed_tokens: int,
    logical_tokens: int,
    check: _MemoryCheck,
) -> TrainerRankMemoryError:
    # Peak and limit are group extrema (largest demand, smallest budget) that may
    # come from different ranks; the rank_* pair is this rank's own comparison.
    local = (
        ""
        if check.local_required_bytes is None or check.local_available_bytes is None
        else f"rank_required_gb={check.local_required_bytes / 1024**3:.3f} "
        f"rank_available_gb={check.local_available_bytes / 1024**3:.3f} "
    )
    return TrainerRankMemoryError(
        f"{context}: {message}. "
        f"packed_tokens={packed_tokens} "
        f"logical_tokens={logical_tokens} "
        f"predicted_peak_gb={check.estimated_required_bytes / 1024**3:.3f} "
        f"usable_limit_gb={check.available_bytes / 1024**3:.3f}. "
        f"{local}{_MEMORY_ERROR_SUGGESTION}",
        predicted_peak_bytes=check.estimated_required_bytes,
        usable_limit_bytes=check.available_bytes,
        suggestion=_MEMORY_ERROR_SUGGESTION,
    )


@dataclass(frozen=True)
class _ForwardRefusal:
    """Why admission failed, with the last relevant local plan and check."""

    plan: _AnyForwardPlan
    check: _MemoryCheck
    message: str
    overridable: bool = True
    candidate: Any = None
    check_matches_plan: bool = True

    def error(self, context: str) -> TrainerRankMemoryError:
        return _memory_error(
            context=context,
            message=self.message,
            packed_tokens=self.plan.packed_tokens,
            logical_tokens=self.plan.logical_tokens,
            check=self.check,
        )


def _wave_geometry(item_count: int, start: int, dp_size: int) -> tuple[int, int, int]:
    """Return (remaining, min_width, granularity) for a wave starting at start."""

    remaining = item_count - start
    min_width = min(dp_size, remaining)
    base_granularity = 1 if remaining < 64 else 8 if remaining < 256 else 32
    granularity = max(1, ((base_granularity + dp_size - 1) // dp_size) * dp_size)
    return remaining, min_width, granularity


def _normalize_wave_width(
    width: int, min_width: int, remaining: int, granularity: int
) -> int:
    width = max(min_width, min(width, remaining))
    if width in (min_width, remaining) or granularity <= 1:
        return width
    if width < granularity:
        return width
    return max(min_width, (width // granularity) * granularity)


def _local_wave_indices(
    start: int, width: int, dp_rank: int, dp_size: int
) -> tuple[int, ...]:
    """This DP rank's strided share of the global wave [start, start + width)."""

    return tuple(range(start + dp_rank, start + width, dp_size))


class _PlannerFacts(NamedTuple):
    """Topology and model facts the layout scorer prices against."""

    cp_size: int
    tp_size: int
    layers: int
    gdn_layers: int
    uses_gdn: bool
    # Expert parallelism (MoE models): EP and expert-TP sizes. Not priced by
    # the current terms, but part of the execution class and the cache key.
    ep_size: int
    etp_size: int
    # Score for this runtime: a fitted table inside its calibrated execution
    # class (version 2, identified by table id), the fallback outside it
    # (version 1); see select_scoring. Training (grad_enabled=True) and
    # forward-only (grad_enabled=False) groups are calibrated separately and
    # cached under their own identity.
    coefficient_version: int
    coefficient_table: str | None
    grad_enabled: bool = True


# Content hash, planner facts (including the score identity), anchor.
_LayoutKey = tuple[str, _PlannerFacts, str | None]


def _gdn_layer_count(model: torch.nn.Module) -> int:
    """Number of gated-delta-net layers in the model (0 when unavailable)."""

    try:
        from megatron.core.ssm.gated_delta_net import GatedDeltaNet
    except ImportError:
        return 0
    return sum(isinstance(module, GatedDeltaNet) for module in model.modules())


def _mixer_top_gaps(model: torch.nn.Module) -> tuple[int | None, int | None] | None:
    """Layers between the top decoder layer and the highest attention / GDN layer.

    ``None`` for a mixer kind the decoder lacks; ``None`` overall when the
    decoder layers are unreadable.
    """
    try:
        from megatron.core.ssm.gated_delta_net import GatedDeltaNet
    except ImportError:
        return None
    try:
        layers = list(_language_model(model).decoder.layers)
    except (AttributeError, RuntimeError, TypeError):
        return None
    gdn = [
        any(isinstance(module, GatedDeltaNet) for module in layer.modules())
        for layer in layers
    ]
    top = len(layers) - 1
    return (
        next((top - index for index in range(top, -1, -1) if not gdn[index]), None),
        next((top - index for index in range(top, -1, -1) if gdn[index]), None),
    )


def _lora_modules_per_layer(model: torch.nn.Module) -> int:
    """The most LoRA modules any one decoder layer holds (0 when unreadable)."""
    try:
        from art.megatron.lora import LoRA

        layers = list(_language_model(model).decoder.layers)
    except (AttributeError, ImportError, RuntimeError, TypeError):
        return 0
    return max(
        (
            sum(isinstance(module, LoRA) for module in layer.modules())
            for layer in layers
        ),
        default=0,
    )


def _moe_layer_count(model: torch.nn.Module) -> int:
    """Number of mixture-of-experts layers in the model (0 when unavailable)."""

    try:
        from megatron.core.transformer.moe.moe_layer import BaseMoELayer
    except ImportError:
        return 0
    return sum(isinstance(module, BaseMoELayer) for module in model.modules())


def _dense_fc1_adapted(model: torch.nn.Module) -> bool:
    """Whether every decoder layer's MLP FC1 is ART's gated LoRA wrapper, which
    keeps a 2F adapter output and the sum beside the 2F base output, even for
    inactive slots."""

    try:
        from art.megatron.lora import SharedExpertsLinearFC1LoRA

        layers = _language_model(model).decoder.layers
    except (AttributeError, ImportError, RuntimeError):
        return False
    fc1s = [
        getattr(getattr(layer, "mlp", None), "linear_fc1", None) for layer in layers
    ]
    return len(fc1s) > 0 and all(
        type(fc1) is SharedExpertsLinearFC1LoRA
        and getattr(fc1, "non_gated", True) is False
        for fc1 in fc1s
    )


def _expert_parallel_shape(provider: object) -> tuple[int, int]:
    """(EP, ETP) of the initialized runtime, else the provider's configuration."""

    try:
        from megatron.core import parallel_state as ps

        if ps.model_parallel_is_initialized():
            return (
                int(ps.get_expert_model_parallel_world_size()),
                int(ps.get_expert_tensor_parallel_world_size()),
            )
    except (AssertionError, AttributeError, ImportError, RuntimeError):
        pass
    return (
        int(getattr(provider, "expert_model_parallel_size", 1) or 1),
        int(getattr(provider, "expert_tensor_parallel_size", 1) or 1),
    )


def _split_chunks(
    order: Sequence[int],
    requests: Sequence[AnyForwardInput],
    count: int,
) -> tuple[tuple[int, ...], ...]:
    """Cut an ordered request list into ``count`` contiguous, token-balanced chunks."""

    count = max(1, min(count, len(order)))
    masses = [int(requests[index].input_tokens.numel()) for index in order]
    total = sum(masses)
    chunks: list[list[int]] = []
    current: list[int] = []
    cumulative = 0
    for position, index in enumerate(order):
        current.append(index)
        cumulative += masses[position]
        remaining_chunks = count - len(chunks) - 1
        remaining_items = len(order) - position - 1
        boundary = cumulative * count >= total * (len(chunks) + 1)
        if remaining_chunks > 0 and (boundary or remaining_items <= remaining_chunks):
            chunks.append(current)
            current = []
    if current:
        chunks.append(current)
    return tuple(tuple(chunk) for chunk in chunks)


def _moe_dispatch_preprocess(
    dispatcher: Any,
    hidden_states: torch.Tensor,
    routing_map: torch.Tensor,
    probs: torch.Tensor,
):
    result = type(dispatcher).dispatch_preprocess(
        dispatcher, hidden_states, routing_map, probs
    )
    # MCore uses this cache only for dtype. Keep the real routing outputs
    # differentiable without retaining their checkpoint graph.
    dispatcher.probs = probs.new_empty(0)
    return result


def _moe_combine_postprocess(dispatcher: Any, hidden_states: torch.Tensor):
    result = type(dispatcher).combine_postprocess(dispatcher, hidden_states)
    # Backward saves its own maps; the next dispatch recreates these caches.
    dispatcher.routing_map = None
    dispatcher.reversed_local_input_permutation_mapping = None
    return result


def _release_hybridep_state(manager: Any) -> None:
    # The dispatched probabilities hold this layer's checkpoint graph, with its
    # recomputed input and that input's gradient, until the next dispatch.
    manager.routing_map = manager.token_probs = manager.dispatched_probs = None


def _hybridep_combine_postprocess(dispatcher: Any, hidden_states: torch.Tensor):
    result = type(dispatcher).combine_postprocess(dispatcher, hidden_states)
    # Backward saves its own; the next setup and dispatch recreate these.
    _release_hybridep_state(dispatcher._comm_manager)
    return result


def _configure_moe_dispatcher_caches(model: Sequence[torch.nn.Module]) -> None:
    for chunk in model:
        for module in chunk.modules():
            dispatcher = getattr(module, "token_dispatcher", None)
            if dispatcher is None:
                continue
            from megatron.core.transformer.moe.token_dispatcher import (
                MoEAlltoAllTokenDispatcher,
                MoEFlexTokenDispatcher,
                _HybridEPManager,
            )

            if (
                type(dispatcher) is MoEFlexTokenDispatcher
                and type(getattr(dispatcher, "_comm_manager", None)) is _HybridEPManager
                and "combine_postprocess" not in vars(dispatcher)
                and getattr(dispatcher.config, "cuda_graph_impl", "none") == "none"
            ):
                # HybridEP keeps its routing inputs and dispatched probabilities
                # after combine; CUDA graph capture reads them back instead.
                setattr(
                    dispatcher,
                    "combine_postprocess",
                    partial(_hybridep_combine_postprocess, dispatcher),
                )
                _release_hybridep_state(dispatcher._comm_manager)
                continue
            if type(dispatcher) is not MoEAlltoAllTokenDispatcher or (
                "dispatch_preprocess" in vars(dispatcher)
            ):
                continue

            # Persist through caller-owned backward/checkpoint recomputation;
            # other dispatcher instances and custom implementations stay intact.
            setattr(
                dispatcher,
                "dispatch_preprocess",
                partial(_moe_dispatch_preprocess, dispatcher),
            )
            if (probs := getattr(dispatcher, "probs", None)) is not None:
                dispatcher.probs = probs.new_empty(0)
            if (
                "combine_postprocess" not in vars(dispatcher)
                and getattr(dispatcher.config, "cuda_graph_impl", "none") == "none"
            ):
                # CUDA graph capture exposes these maps as explicit outputs.
                setattr(
                    dispatcher,
                    "combine_postprocess",
                    partial(_moe_combine_postprocess, dispatcher),
                )


def _shared_expert_output_bytes_per_token(layer: torch.nn.Module) -> int:
    """One supported shared return held across routed compute, not all saves.

    Gated backward can also save a distinct pre-gate result. This mode-neutral
    component intentionally omits that separate term; compiled storage may alias.
    """
    from megatron.core.extensions.transformer_engine import (
        TEColumnParallelLinear,
        TELayerNormColumnParallelLinear,
        TERowParallelLinear,
    )
    from megatron.core.transformer.moe.shared_experts import SharedExpertMLP

    from art.megatron.lora import (
        LoRA,
        SelfAttentionLinearProjLoRA,
        SharedExpertsLinearFC1LoRA,
        SharedExpertsLinearFC2LoRA,
    )

    shared = getattr(layer, "shared_experts", None)
    if shared is None or type(shared) is not SharedExpertMLP:
        return 0
    config = getattr(layer, "config", None)
    shared_config = getattr(shared, "config", None)
    expected = {
        "params_dtype": torch.bfloat16,
        "moe_shared_expert_overlap": False,
        "sequence_parallel": False,
        "add_bias_linear": False,
        "use_te_activation_func": False,
        "bias_activation_fusion": False,
        "gated_linear_unit": True,
        "cuda_graph_impl": "none",
    }
    if (
        getattr(layer, "use_shared_expert", None) is not True
        or getattr(layer, "shared_expert_overlap", None) is not False
        or getattr(layer, "shared_experts_recompute", None) is not False
        or getattr(layer, "moe_layer_recompute", None) is not False
        or getattr(layer, "fwd_execution_map", None)
        != ["route", "expert_compute", "postprocess"]
        or any(
            name in vars(layer)
            for name in (
                "shared_experts_compute",
                "route",
                "preprocess",
                "dispatch",
                "routed_experts_compute",
                "combine",
                "postprocess",
            )
        )
        or any(
            type(getattr(c, "fp32_residual_connection", None)) is not bool
            for c in (config, shared_config)
        )
        or getattr(config, "fp32_residual_connection", None)
        is not getattr(shared_config, "fp32_residual_connection", None)
        or any(
            type(getattr(c, name, None)) is not type(value) or getattr(c, name) != value
            for c in (config, shared_config)
            for name, value in expected.items()
        )
        or any(
            getattr(c, name, None)
            for c in (config, shared_config)
            for name in ("fp8", "fp4", "moe_latent_size")
        )
        or any(
            (type(getattr(config, name, None)) is not int or getattr(config, name) != 1)
            for name in (
                "tensor_model_parallel_size",
                "pipeline_model_parallel_size",
                "expert_tensor_parallel_size",
            )
        )
        # CP shards rows and shared experts are not expert-parallel, so each
        # local token returns the same shared output; Qwen3.6-35B-A3B traces
        # show the same gated pair per token at CP1, CP2 and EP2.
        or any(
            (type(getattr(config, name, None)) is not int or getattr(config, name) < 1)
            for name in ("context_parallel_size", "expert_model_parallel_size")
        )
    ):
        return 0
    hidden = getattr(config, "hidden_size", None)
    width = getattr(config, "moe_shared_expert_intermediate_size", None)
    if (
        type(hidden) is not int
        or hidden <= 0
        or type(width) is not int
        or width <= 0
        or getattr(shared_config, "hidden_size", None) != hidden
        or getattr(shared_config, "ffn_hidden_size", None) != width
        or getattr(shared_config, "moe_shared_expert_intermediate_size", None) != width
        or getattr(shared_config, "activation_func", None)
        is not torch.nn.functional.silu
        or getattr(shared, "activation_func", None) is not torch.nn.functional.silu
        or type(getattr(shared, "use_shared_expert_gate", None)) is not bool
    ):
        return 0
    fc1, fc2 = getattr(shared, "linear_fc1", None), getattr(shared, "linear_fc2", None)
    row = getattr(fc2, "row_parallel_lora", None)
    lora = getattr(row, "lora", None)
    base1, base2 = getattr(fc1, "linear_fc1", None), getattr(row, "linear_proj", None)
    sites = (
        (shared, SharedExpertMLP),
        (fc1, SharedExpertsLinearFC1LoRA),
        (fc2, SharedExpertsLinearFC2LoRA),
        (row, SelfAttentionLinearProjLoRA),
        (lora, LoRA),
        (base2, TERowParallelLinear),
        (getattr(fc1, "gate_lora", None), LoRA),
        (getattr(fc1, "up_lora", None), LoRA),
    )
    if (
        type(base1) not in (TEColumnParallelLinear, TELayerNormColumnParallelLinear)
        or any(type(site) is not cls for site, cls in sites)
        or any(
            "forward" in vars(site)
            or cast(Any, site)._forward_hooks
            or cast(Any, site)._forward_pre_hooks
            for site in (base1, *(site for site, _ in sites))
        )
        or getattr(fc1, "non_gated", None) is not False
        or getattr(fc1, "out_features", None) != 2 * width
        or getattr(getattr(row, "provider", None), "tensor_model_parallel_size", None)
        != 1
        or getattr(getattr(row, "provider", None), "sequence_parallel", None)
        is not False
    ):
        return 0
    weights = (
        (getattr(base1, "weight", None), (2 * width, hidden)),
        (getattr(base2, "weight", None), (hidden, width)),
    )
    for adapter, inputs, outputs in (
        (cast(Any, fc1).gate_lora, hidden, width),
        (cast(Any, fc1).up_lora, hidden, width),
        (lora, width, hidden),
    ):
        a, b = getattr(adapter, "A_T", None), getattr(adapter, "B_T", None)
        if (
            not isinstance(a, torch.Tensor)
            or not isinstance(b, torch.Tensor)
            or a.ndim != 2
            or b.ndim != 2
            or a.shape[1] <= 0
            or a.shape[1] != b.shape[0]
        ):
            return 0
        weights += ((a, (inputs, a.shape[1])), (b, (a.shape[1], outputs)))
    if shared.use_shared_expert_gate:
        weights += ((getattr(shared, "gate_weight", None), (1, hidden)),)
    if any(
        not isinstance(weight, torch.Tensor)
        or weight.dtype is not torch.bfloat16
        or tuple(weight.shape) != shape
        for weight, shape in weights
    ):
        return 0
    return hidden * 2


def _slot_lora_tensors(
    lora: Any, slot_ref: "LoRASlotRef | None" = None
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Read the selected owner directly, without changing the execution context."""
    if slot_ref is None:
        return lora.A_T, lora.B_T
    if slot_ref.name is None:
        return None
    from art.megatron.lora import LoRA

    slot = LoRA._slot(lora, slot_ref)
    return None if slot is None else (slot.A_T, slot.B_T)


def _expert_lora_weight_storage(
    lora: Any, slot_ref: "LoRASlotRef | None" = None
) -> tuple[int, int, int] | None:
    """New padded weights, transposes and effective rank for the Quack path.

    Original contiguous parameters are already in the allocator baseline. This
    excludes padding-concatenation temporaries and all backward GEMM workspace.
    """
    from art.megatron.lora import LoRA

    if type(lora) is not LoRA or "_slot" in vars(lora):
        return None
    tensors = _slot_lora_tensors(lora, slot_ref)
    if tensors is None:
        return None
    a, b = tensors
    if (
        "forward" in vars(lora)
        or "active_lora_tensors" in vars(lora)
        or lora._forward_hooks
        or lora._forward_pre_hooks
        or not isinstance(a, torch.Tensor)
        or not isinstance(b, torch.Tensor)
        or a.ndim != 3
        or b.ndim != 3
        or a.dtype not in (torch.float16, torch.bfloat16)
        or b.dtype != a.dtype
        or not a.is_contiguous()
        or not b.is_contiguous()
        or a.shape[0] != b.shape[0]
        or a.shape[2] != b.shape[1]
        or min(*a.shape, *b.shape) <= 0
        or min(a.shape[1], b.shape[2]) <= 1
        or (a.shape[2] >= 8 and a.shape[2] % 8)
    ):
        return None
    effective = max(8, a.shape[2])
    transposes = a.shape[0] * effective * (a.shape[1] + b.shape[2]) * a.element_size()
    return (transposes if a.shape[2] < 8 else 0, transposes, effective)


# Routed rows per rank at EP>1, relative to balanced routing (see below).
_EP_ROUTED_ROW_ALLOWANCE = 1.5


def _moe_dispatcher_supported(
    dispatcher: Any, ep: int, *, alltoall: type, flex: type, hybridep: type
) -> bool:
    """EP1 all-to-all, or ART's HybridEP flex dispatcher across the EP group."""
    if ep == 1:
        return type(dispatcher) is alltoall
    return (
        type(dispatcher) is flex
        and type(getattr(dispatcher, "_comm_manager", None)) is hybridep
        and getattr(dispatcher, "ep_size", None) == ep
        and getattr(dispatcher, "tp_size", None) == 1
    )


def _hybridep_rows_per_rank(capacity: int, ranks: int) -> int:
    """HybridEP's allocated rows per rank: TMA-aligned, at least 512, padded to
    the 64-row combine chunk."""
    multiple = 4 // math.gcd(4, ranks)
    rows = max(-(-capacity // multiple) * multiple, 512)
    return -(-rows // 64) * 64


def _hybridep_buffer_bytes(capacity: int, ranks: int, hidden: int, experts: int) -> int:
    """Intranode HybridEP buffers for a per-rank token capacity.

    ``ranks`` is the ETPxEP communication group and ``experts`` its expert
    columns. Dispatch outputs alias the combine inputs (the shared-buffer
    default), sized for every rank's tokens routed to one rank: BF16 tokens,
    FP32 probabilities over the columns and FP32 FP8 scaling factors, which are
    allocated even without FP8. The routing-map allgather keeps one byte per
    column.
    """
    if capacity <= 0:
        return 0
    tokens = _hybridep_rows_per_rank(capacity, ranks) * ranks
    return tokens * (2 * hidden + 5 * experts + 4 * (hidden // 128))


def _moe_output_bytes_per_token(
    model: Sequence[torch.nn.Module],
    shape: ParallelShape,
    *,
    checkpoint_grad: bool = False,
    converted_stages: list[tuple[int, int]] | None = None,
    slot_ref: "LoRASlotRef | None" = None,
) -> int:
    """Known routed-expert working set, not a complete model/compiled bound."""
    # CP shards rows, not the per-token working set. At EP>1 only ART's
    # HybridEP flex dispatcher is modeled; TP and ETP are not.
    if (shape.tp, shape.etp) != (1, 1):
        return 0
    from megatron.core.extensions.transformer_engine import (
        TEColumnParallelGroupedLinear,
        TERowParallelGroupedLinear,
    )
    from megatron.core.transformer.moe.experts import TEGroupedMLP
    from megatron.core.transformer.moe.moe_layer import BaseMoELayer, MoELayer
    from megatron.core.transformer.moe.router import TopKRouter
    from megatron.core.transformer.moe.token_dispatcher import (
        MoEAlltoAllTokenDispatcher,
        MoEFlexTokenDispatcher,
        _HybridEPManager,
    )

    from art.megatron.lora import LoRA, MLPExpertsLinearFC1LoRA, MLPExpertsLinearFC2LoRA

    # HybridEP hands each rank the pairs routed to its local experts, already
    # permuted. Balanced routing gives local tokens x top-k, as at EP1; a
    # pretrained CP2/EP2 run put about 1.35x that on one rank.
    routed_allowance = _EP_ROUTED_ROW_ALLOWANCE if shape.ep > 1 else 1
    coefficient = 0
    for chunk in model:
        for layer in chunk.modules():
            if not isinstance(layer, BaseMoELayer):
                continue
            experts = getattr(layer, "experts", None)
            fc2: Any = getattr(experts, "linear_fc2", None)
            lora: Any = getattr(fc2, "lora", None)
            dispatcher: Any = getattr(layer, "token_dispatcher", None)
            sites = (
                (layer, MoELayer),
                (experts, TEGroupedMLP),
                (fc2, MLPExpertsLinearFC2LoRA),
                (lora, LoRA),
                (getattr(fc2, "linear_fc2", None), TERowParallelGroupedLinear),
                (getattr(layer, "router", None), TopKRouter),
            )
            if any(
                type(site) is not expected
                or "forward" in vars(site)
                or getattr(site, "_forward_hooks", None)
                or getattr(site, "_forward_pre_hooks", None)
                for site, expected in sites
            ) or not _moe_dispatcher_supported(
                dispatcher,
                shape.ep,
                alltoall=MoEAlltoAllTokenDispatcher,
                flex=MoEFlexTokenDispatcher,
                hybridep=_HybridEPManager,
            ):
                return 0
            config = layer.config
            if (
                config.moe_expert_capacity_factor is not None
                or config.moe_pad_expert_input_to_capacity
                or config.moe_router_padding_for_quantization
                or config.fp8
                or config.fp4
                or config.moe_latent_size is not None
                or config.cuda_graph_impl != "none"
                or any(
                    name in vars(dispatcher)
                    for name in ("preprocess", "dispatch_postprocess")
                )
                or (
                    "dispatch_preprocess" in vars(dispatcher)
                    and not (
                        slot_ref is not None
                        and slot_ref.name is not None
                        and type(dispatcher.dispatch_preprocess) is partial
                        and dispatcher.dispatch_preprocess.func
                        is _moe_dispatch_preprocess
                        and dispatcher.dispatch_preprocess.args == (dispatcher,)
                        and not dispatcher.dispatch_preprocess.keywords
                    )
                )
                or (
                    "routing" in vars(layer.router)
                    and not hasattr(layer.router, "_art_rank_original_routing")
                )
            ):
                return 0
            tensors = _slot_lora_tensors(lora, slot_ref)
            # Enclosing row storage is still charged for an inactive adapter;
            # only selected tensors create converted weights.
            inputs, weights = tensors if tensors is not None else (lora.A_T, lora.B_T)
            if (
                weights.dtype not in (torch.float16, torch.bfloat16)
                or weights.shape[-1] != fc2.out_features
                or fc2.out_features != config.hidden_size
                or getattr(layer.router, "topk", None) != config.moe_router_topk
            ):
                return 0
            features = 2 * fc2.out_features
            enclosing_fc1 = None
            if (
                isinstance(inputs, torch.Tensor)
                and inputs.ndim == weights.ndim == 3
                and inputs.dtype == weights.dtype
                and inputs.shape[0] == weights.shape[0]
                and inputs.shape[-1] == weights.shape[-2]
                and inputs.shape[-2] > 0
            ):
                # Eager FC2 keeps x, base_out and adapter_out while producing
                # their sum. Compilers may reuse storage; other workspace is
                # not covered. Unknown input metadata keeps the prior pair.
                features = inputs.shape[-2] + 3 * fc2.out_features
                fc1 = getattr(experts, "linear_fc1", None)
                if (
                    type(fc1) is MLPExpertsLinearFC1LoRA
                    and "forward" not in vars(fc1)
                    and not getattr(fc1, "_forward_hooks", None)
                    and not getattr(fc1, "_forward_pre_hooks", None)
                    and fc1.fused_gate_up
                    and not fc1.non_gated
                    and fc1.out_features == 2 * inputs.shape[-2]
                    # HybridEP keeps one dispatched H-wide input where the
                    # EP1 all-to-all keeps two; charging two is conservative.
                    and getattr(dispatcher, "ep_size", None) == shape.ep
                    and getattr(dispatcher, "tp_size", None) == 1
                    and getattr(dispatcher, "num_local_experts", 0) > 1
                    and getattr(config, "moe_permute_fusion", False)
                    and getattr(experts, "offload_expert_fc1", None) is False
                    and getattr(experts, "offload_moe_act", None) is False
                    and getattr(experts, "activation_recompute", None) is False
                ):
                    # The two dispatched H-wide inputs and FC1 gate/up sum
                    # remain live at the FC2 sum, including in the observed
                    # compiled path. This is one stage, not a backward bound.
                    features += 2 * fc2.out_features + fc1.out_features
                    enclosing_fc1 = fc1
            shared = _shared_expert_output_bytes_per_token(layer)
            if (
                checkpoint_grad
                and shared
                and getattr(layer.shared_experts, "use_shared_expert_gate", False)
                is True
            ):
                # Gate-score backward saves a distinct pre-gate X. Charge it
                # beside this layer's returned X, not another layer's maximum.
                shared += shared
            routed_rows = math.ceil(config.moe_router_topk * routed_allowance)
            row_bytes = routed_rows * features * weights.element_size() + shared
            coefficient = max(coefficient, row_bytes)
            storage = _expert_lora_weight_storage(lora, slot_ref)
            if converted_stages is not None and storage is not None:
                padded, transposes, effective = storage
                saved_fc1, rank_fc1 = 0, 0
                routed_size = routed_rows * weights.element_size()
                if enclosing_fc1 is not None:
                    adapter = getattr(enclosing_fc1, "lora", None)
                    base = getattr(enclosing_fc1, "linear_fc1", None)
                    first = _expert_lora_weight_storage(adapter, slot_ref)
                    first_tensors = (
                        _slot_lora_tensors(adapter, slot_ref)
                        if first is not None
                        else None
                    )
                    if (
                        first is not None
                        and adapter is not None
                        and base is not None
                        and type(base) is TEColumnParallelGroupedLinear
                        and "forward" not in vars(base)
                        and not base._forward_hooks
                        and not base._forward_pre_hooks
                        and first_tensors is not None
                        and first_tensors[0].dtype == weights.dtype
                        and first_tensors[0].shape[:2]
                        == (weights.shape[0], fc2.out_features)
                        and first_tensors[1].shape[2] == enclosing_fc1.out_features
                    ):
                        first_padding, first_transposes, first_rank = first
                        # FC1 retains both routed H inputs and its base O1
                        # while producing adapter O1. Its sum is not live yet.
                        converted_stages.append(
                            (
                                routed_size
                                * (
                                    2 * fc2.out_features
                                    + 2 * enclosing_fc1.out_features
                                    + first_rank
                                )
                                + shared,
                                first_padding + first_transposes,
                            )
                        )
                        # At the subsequent sum, only grad-enabled execution
                        # retains padding/tmp; the two transposes have died.
                        converted_stages.append(
                            (
                                routed_size
                                * (
                                    2 * fc2.out_features
                                    + 3 * enclosing_fc1.out_features
                                    + (first_rank if checkpoint_grad else 0)
                                )
                                + shared,
                                first_padding if checkpoint_grad else 0,
                            )
                        )
                        if checkpoint_grad:
                            saved_fc1, _, rank_fc1 = first
                # At the second GEMM, the FC2 sum does not exist yet: replace
                # that H with tmp. Both weight transposes are still local.
                converted_stages.append(
                    (
                        row_bytes
                        + routed_size * (effective + rank_fc1 - fc2.out_features),
                        padded + transposes + saved_fc1,
                    )
                )
                if checkpoint_grad:
                    # The transposes die at return, but padding/tmp are saved
                    # through backward. Exact fused FC1 saves also remain live.
                    converted_stages.append(
                        (
                            row_bytes + routed_size * (effective + rank_fc1),
                            padded + saved_fc1,
                        )
                    )
                    if rank_fc1 and inputs is not None and inputs.shape[2] < effective:
                        # At FC2 backward return, nominal gradient copies
                        # coexist with effective gradients and FC1 saves.
                        # Unpadded returns alias; original parameters are not
                        # new storage. This is a checkpoint eager-stage floor.
                        experts_count, input_width, rank = inputs.shape
                        nominal = experts_count * rank * weights.element_size()
                        copies = nominal * (
                            input_width + (fc2.out_features if experts_count > 1 else 0)
                        )
                        converted_stages.append(
                            (
                                routed_size
                                * (
                                    2 * input_width
                                    + 2 * fc2.out_features
                                    + 2 * effective
                                    + rank_fc1
                                ),
                                padded
                                + transposes
                                + copies
                                + saved_fc1
                                + 2 * (experts_count + 1) * 4,
                            )
                        )
    return coefficient


# ``_memory``, ``_micro_batch_planner``, ``_optimizer`` and ``_slots`` hold
# TrainerRank method bodies and read ``_impl`` names such as ``Unset`` at
# definition time, so they are imported once those exist and before the class
# body binds their functions.
from art.trainer_rank import _memory, _micro_batch_planner, _optimizer, _slots


class TrainerRank:
    _expert_schedule: ExpertSchedule | None = None
    _forward_item_cache: dict[int, _ForwardItem] | None

    def __init__(self, runtime: TrainingRuntime) -> None:
        self._forward_replica_group: dist.ProcessGroup | None = None
        options = _planner_misses.parse_options(os.environ)
        self._allow_oversized_batches = options.allow_oversized_batches
        self._planner_reporter = _planner_misses.Reporter(options.threshold_pct)
        self._planner_observation_context: ContextVar[dict[str, Any] | None] = (
            ContextVar("trainer_rank_planner_observation", default=None)
        )
        self._planner_observation_generation = 0
        self._planner_active_observations: weakref.WeakValueDictionary[
            int, _PlannerObservation
        ] = weakref.WeakValueDictionary()
        self._planner_overlap_generation = 0
        self._planner_observation: dict[str, Any] | None = None
        pp_size = int(getattr(runtime.provider, "pipeline_model_parallel_size", 1) or 1)
        if pp_size > 1 or len(runtime.model) > 1:
            raise TrainerRankRuntimeSupportError(
                "TrainerRank does not use the MCore forward/backward schedule and "
                "therefore requires PP=1 with exactly one local model chunk; "
                f"got pp={pp_size}, chunks={len(runtime.model)}"
            )
        # Tensor parallelism is admitted: the vocab-parallel head, sequence-
        # parallel gather, TP padding of packed batches and sharded LoRA
        # gradient reduction pre-date the planner, memory checks all-reduce
        # within the TP x CP group, the memory profile is keyed by topology so
        # TP calibrates itself online, and the fitted layout cost model prices
        # TP explicitly. The cold retained-activation floor also distinguishes
        # tensor/sequence-parallel storage from gathered LoRA inputs.
        self.runtime: TrainingRuntime = runtime
        self.device: torch.device = next(runtime.model[0].parameters()).device
        self._param_dtype_size = _dtype_size(next(runtime.model[0].parameters()).dtype)
        try:
            metadata_model = _language_model(runtime.model[0])
        except RuntimeError:
            metadata_model = None
        self._hidden_size = _hidden_size(metadata_model, runtime.provider)
        self._padded_vocab_size = (
            None if metadata_model is None else _padded_vocab_size(metadata_model)
        )
        self._num_layers = int(
            getattr(getattr(metadata_model, "config", None), "num_layers", 0)
            or getattr(runtime.provider, "num_layers", 1)
            or 1
        )
        memory_config = getattr(metadata_model, "config", None) or runtime.provider

        def memory_field(name: str, default: Any = None) -> Any:
            return getattr(
                memory_config, name, getattr(runtime.provider, name, default)
            )

        self._recompute_granularity = memory_field("recompute_granularity", None)
        self._recompute_method = memory_field("recompute_method", None)
        self._recompute_num_layers = memory_field("recompute_num_layers", None)
        self._recompute_modules: frozenset[str] = frozenset(
            memory_field("recompute_modules", ()) or ()
        )
        self._sequence_parallel = bool(memory_field("sequence_parallel", False))
        self._attention_output_gate = bool(memory_field("attention_output_gate", False))
        # Native fused SwiGLU retains gate/up and the output (3F). Eager
        # unfused SwiGLU also retains SiLU and offset tensors (5F). Compilation
        # may fall back, so only the native fusion setting earns this discount.
        self._mlp_activation_factor = (
            3
            if memory_field("bias_activation_fusion", False)
            and not memory_field("use_te_activation_func", False)
            else 5 + 2 * (memory_field("activation_func_clamp_value", None) is not None)
        )
        # Layers that run the gated-delta-net path (Qwen3.5-4B: 24 of 32); the
        # cost model prices GDN state hand-offs per GDN layer, not per layer.
        self._gdn_layers = _gdn_layer_count(runtime.model[0])
        self._mixer_top_gaps = _mixer_top_gaps(runtime.model[0])
        if self._gdn_layers == 0 and bool(
            getattr(runtime.model_support_handler, "build_gdn_execution_spec", False)
        ):
            self._gdn_layers = self._num_layers
            self._mixer_top_gaps = (None, 0)
        self._lora_modules_per_layer = _lora_modules_per_layer(runtime.model[0])
        # A fitted layout cost table applies only to the execution classes it
        # was calibrated on (device class, dtype, model geometry, parallel
        # shape); other runtimes keep the previous score.
        parameter = next(runtime.model[0].parameters())
        capability: tuple[int, int] | None = None
        device_memory: int | None = None
        if parameter.device.type == "cuda":
            capability = torch.cuda.get_device_capability(parameter.device)
            device_memory = int(
                torch.cuda.get_device_properties(parameter.device).total_memory
            )
        self._planner_device_identity = {
            "capability": capability,
            "total_memory_bytes": device_memory,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        }
        spec = getattr(runtime, "model_support_spec", None)
        self._moe_layers = _moe_layer_count(runtime.model[0])
        self._dense_fc1_adapted = _dense_fc1_adapted(runtime.model[0])
        self._checkpointed_moe_layers = sum(
            getattr(module, "moe_layer_recompute", False) is True
            for module in runtime.model[0].modules()
        )
        is_moe = bool(
            self._moe_layers
            or getattr(spec, "is_moe", False)
            or getattr(runtime.model_support_handler, "is_moe", False)
        )
        self._geometry = ModelGeometry.from_config(
            getattr(metadata_model, "config", None) or runtime.provider,
            has_gdn=self._gdn_layers > 0,
            has_moe=is_moe,
        )
        _dp, tp_size, cp_size, _pp = self._topology_key()
        ep_size, etp_size = _expert_parallel_shape(runtime.provider)
        self._parallel_shape = ParallelShape(
            tp=tp_size, cp=cp_size, ep=ep_size, etp=etp_size
        )
        if ep_size > 1 and _dp > 1 and tp_size == cp_size == etp_size == _pp == 1:
            self._expert_schedule = ExpertSchedule()
        forward_stages: list[tuple[int, int]] = []
        gradient_stages: list[tuple[int, int]] = []
        self._moe_output_bytes_per_token = (
            _moe_output_bytes_per_token(
                runtime.model, self._parallel_shape, converted_stages=forward_stages
            )
            if self._moe_layers
            else 0
        )
        # A declined component is distinct from a qualified cache later damaged.
        self._moe_memory_supported = self._moe_output_bytes_per_token > 0
        # Both modes inspect original owners before dispatcher caches are installed.
        self._moe_checkpoint_grad_bytes_per_token = (
            _moe_output_bytes_per_token(
                runtime.model,
                self._parallel_shape,
                checkpoint_grad=True,
                converted_stages=gradient_stages,
            )
            if self._moe_layers
            else 0
        )
        # Discard partial walks if a later layer has an unsupported owner.
        self._moe_forward_stages = (
            tuple(forward_stages) if self._moe_output_bytes_per_token else ()
        )
        self._moe_gradient_stages = (
            tuple(gradient_stages) if self._moe_checkpoint_grad_bytes_per_token else ()
        )
        forward_only_selection = select_scoring(
            device_capability=capability,
            device_memory_bytes=device_memory,
            param_dtype=str(parameter.dtype),
            geometry=self._geometry,
            shape=self._parallel_shape,
            grad_enabled=False,
        )
        selection = select_scoring(
            device_capability=capability,
            device_memory_bytes=device_memory,
            param_dtype=str(parameter.dtype),
            geometry=self._geometry,
            shape=self._parallel_shape,
        )
        self._validate_planner_cohort(
            selection,
            forward_only_selection=forward_only_selection,
            device_capability=capability,
            device_memory_bytes=device_memory,
            param_dtype=str(parameter.dtype),
        )
        # The cohort check above proves either containment or coordinated
        # scheduling. Don't silently accept a changed runtime topology.
        self._verified_expert_dp = _dp if ep_size > 1 else 1
        self._coefficient_version = selection.version
        self._coefficient_table = selection.table_id
        self._planner_coefficients = selection.coefficients
        # Two-stage selection on re-ranked shapes (part of the table identity).
        self._planner_reranker = selection.reranker
        self._forward_only_coefficient_version = forward_only_selection.version
        self._forward_only_coefficient_table = forward_only_selection.table_id
        self._forward_only_planner_coefficients = forward_only_selection.coefficients
        self._forward_only_planner_reranker = forward_only_selection.reranker
        if selection.table_id is None:
            logger.warning(
                "TrainerRank layout cost model: runtime (capability=%s, device "
                "memory=%s, dtype=%s, geometry=%s, shape=%s) matches no calibrated "
                "execution class; using the version-%d score",
                capability,
                device_memory,
                parameter.dtype,
                self._geometry,
                self._parallel_shape,
                self._coefficient_version,
            )
        self._default_slot_ref: LoRASlotRef | None = None
        self._slot_stack: list[LoRASlotRef] = []
        self._checkpoint_slots: dict[str, _CheckpointSlot] = {}
        self._snapshot_checkpoint_names: set[str] = set()
        self._checkpoint_sources: dict[
            str,
            tuple[str, Callable[[], AbstractContextManager[PreparedCheckpoint]], bool],
        ] = {}
        self._checkpoint_snapshot_lru: OrderedDict[str, None] = OrderedDict()
        self._checkpoint_snapshot_cache_size = 2
        self._checkpoint_slot_writes: dict[str, int] = {}
        self._prepared_lora_exports: dict[str, tuple[str, _PreparedLoraExport]] = {}
        self._checkpoint_prefetches: dict[str, Future[PreparedCheckpoint]] = {}
        self._checkpoint_prefetch_sources: dict[str, str] = {}
        self._checkpoint_prefetch_lock = threading.Lock()
        self._checkpoint_mutation_lock = threading.RLock()
        self._checkpoint_process_group: dist.ProcessGroup | None = None
        self._checkpoint_finalize_process_group: dist.ProcessGroup | None = None
        self._checkpoint_group_lock = threading.Lock()
        self._global_lora_adapter_keys_cache: _GlobalAdapterKeysCache | None = None
        self._checkpoint_snapshot_spill: _SnapshotSpill | None = None
        self._checkpoint_prepare_lock = threading.Lock()
        self._checkpoint_finalize_lock = threading.Lock()
        self._checkpoint_save_condition = threading.Condition()
        self._checkpoint_save_sequence = 0
        self._checkpoint_save_next = 0
        self._checkpoint_save_skipped: set[int] = set()
        self._checkpoint_preparing_saves: set[str] = set()
        self._checkpoint_finalizing_saves: dict[str, Literal["finish", "abort"]] = {}
        self._checkpoint_save_outcomes: dict[str, Literal["finish", "abort"]] = {}
        self._prepared_checkpoint_saves: dict[str, _PreparedSave] = {}
        self._finalized_checkpoint_saves: dict[str, _FinalizedSave] = {}
        self._pending_slot_graphs: dict[
            LoRASlotRef, list[weakref.ReferenceType[torch.Tensor]]
        ] = {}
        self._pending_hybridep_graphs: list[weakref.ReferenceType[torch.Tensor]] = []
        self._hybridep_graph_tracking = False
        self._hybridep_buffer_id: int | None = None
        self._hybridep_rows_high_water = 0
        self._cache_recovery_state = _CacheRecoveryState()
        self._memory_profiles: dict[_MemorySignature, _MemoryProfile] = {}
        # Tracked peak-counter resets, and the latest (resets, peak) reading.
        self._peak_resets = 0
        self._peak_reading: tuple[int, int] | None = None
        self._suppressed_caller_memory_samples = 0
        self._caller_memory_sample_warning_logged = False
        self._split_memory_floors: dict[bytes, int] = {}
        self._split_memory_floor_status = "not_observed"
        self._last_global_micro_batch_size: int | None = None
        self._skipped_forward_waves: dict[object, tuple[int, int, int]] = {}
        # Bounded LRU: steady-state hits are temporally local (identical
        # content on consecutive calls); fresh-token training steps must not
        # accumulate entries for the lifetime of the rank.
        self._layout_selection_cache: OrderedDict[
            _LayoutKey,
            tuple[CanonicalPrefixTree, PrefixTreeLayout],
        ] = OrderedDict()
        self._tree_cache: OrderedDict[str, CanonicalPrefixTree] = OrderedDict()
        self._layout_cache_lock = threading.Lock()
        self._vision_sidecar: VisionSidecar | None = None
        self._vision_sidecar_loaded: bool = False
        if os.environ.get(
            "ART_MEGATRON_EAGER_LOAD_VISION_SIDECAR", ""
        ).strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            self.load_vision_sidecar()
        self._speculative_planner: ThreadPoolExecutor | None = None
        self._speculative_planning_future: Future[None] | None = None
        self._planning_seconds_accum = 0.0
        self._speculative_planning_seconds = 0.0
        self._last_forward_telemetry_snapshot: dict[str, Any] | None = None
        _configure_moe_dispatcher_caches(runtime.model)
        self.zero_grad()

    def _expert_admission_scope_error(
        self, cohort: dist.ProcessGroup | None
    ) -> str | None:
        shape = self._parallel_shape
        if shape.ep == shape.etp == 1:
            return None
        message = (
            "TrainerRank requires the expert tensor/model group "
            f"(EP={shape.ep}, ETP={shape.etp}) to be contained in the TP x CP "
            f"forward-memory admission group (TP={shape.tp}, CP={shape.cp})"
        )
        if dist.is_available() and dist.is_initialized():
            try:
                from megatron.core import parallel_state as ps

                expert = ps.get_expert_tensor_and_model_parallel_group(
                    check_initialized=False
                )
                if expert is not None:
                    expert_ranks = dist.get_process_group_ranks(expert)
                    cohort_ranks = dist.get_process_group_ranks(
                        cohort if cohort is not None else dist.group.WORLD
                    )
                    if set(expert_ranks) <= set(cohort_ranks):
                        return None
                    return (
                        f"{message}; got expert ranks={expert_ranks}, "
                        f"admission ranks={cohort_ranks}"
                    )
            except (
                AssertionError,
                AttributeError,
                ImportError,
                KeyError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
            ):
                pass
        return f"{message}; group membership is unavailable"

    def _global_aux_admission_scope_error(
        self, cohort: dist.ProcessGroup | None
    ) -> str | None:
        message = (
            "TrainerRank requires the global auxiliary loss TP x DP x CP group "
            "to be contained in the forward-memory admission group"
        )
        try:
            modules = tuple(
                module for chunk in self.runtime.model for module in chunk.modules()
            )
            routers = []
            if modules:
                try:
                    from megatron.core.transformer.moe.router import Router
                except ImportError:
                    pass
                else:
                    routers = [
                        module for module in modules if isinstance(module, Router)
                    ]
            # Native routers execute their own layer settings. Provider/parent
            # values may have been overridden and are only a fallback.
            configs = (
                [getattr(router, "config", None) for router in routers]
                if routers
                else [
                    self.runtime.provider,
                    *(getattr(module, "config", None) for module in modules),
                ]
            )
            has_moe = bool(
                routers
                or self._geometry.moe_experts
                or self._moe_layers
                or getattr(self.runtime.model_support_handler, "is_moe", False)
                or getattr(
                    getattr(self.runtime, "model_support_spec", None), "is_moe", False
                )
                or any(getattr(config, "num_moe_experts", None) for config in configs)
            )
            configured = enabled = False
            for config in configs:
                kind = getattr(config, "moe_router_load_balancing_type", None)
                coefficient = getattr(config, "moe_aux_loss_coeff", None)
                if kind is None and coefficient is None:
                    if routers:
                        raise ValueError(
                            "router auxiliary loss configuration is unavailable"
                        )
                    continue
                configured = True
                # Explicit zero disables every aux loss, even without a type.
                if coefficient == 0 and not isinstance(kind, list):
                    continue
                if isinstance(kind, str):
                    if kind != "global_aux_loss":
                        continue
                elif isinstance(kind, list) and all(isinstance(k, str) for k in kind):
                    if "global_aux_loss" not in kind:
                        continue
                    if not isinstance(coefficient, list) or len(coefficient) != len(
                        kind
                    ):
                        raise ValueError(
                            "auxiliary loss types and coefficients must align"
                        )
                    coefficient = coefficient[kind.index("global_aux_loss")]
                else:
                    raise ValueError("auxiliary loss type is unknown")
                if not isinstance(coefficient, (int, float)) or not math.isfinite(
                    coefficient
                ):
                    raise ValueError("global auxiliary loss coefficient is unknown")
                enabled |= coefficient != 0
            # Native TransformerConfig exposes its aux_loss/0.0 defaults.
            # Missing custom MoE settings cannot establish a disabled loss.
            if not configured and has_moe:
                raise ValueError("MoE auxiliary loss configuration is unavailable")
            if not enabled:
                return None
            if dist.is_available() and dist.is_initialized():
                from megatron.core import parallel_state as ps

                group = ps.get_tensor_and_data_parallel_group(
                    with_context_parallel=True
                )
                if group is not None:
                    router_ranks = dist.get_process_group_ranks(group)
                    cohort_ranks = dist.get_process_group_ranks(
                        cohort if cohort is not None else dist.group.WORLD
                    )
                    if set(router_ranks) <= set(cohort_ranks):
                        return None
                    return (
                        f"{message}; got router ranks={router_ranks}, "
                        f"admission ranks={cohort_ranks}"
                    )
            return f"{message}; group membership is unavailable"
        except (
            AssertionError,
            AttributeError,
            ImportError,
            KeyError,
            OSError,
            OverflowError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as error:
            return f"{message}; {error}"

    def _validate_planner_cohort(
        self,
        selection: ScoringSelection,
        *,
        forward_only_selection: ScoringSelection | None = None,
        device_capability: tuple[int, int] | None,
        device_memory_bytes: int | None,
        param_dtype: str,
    ) -> None:
        # Agree once, before layout selection, slot setup or model execution.
        # A local scope error joins the exchange so no cohort peer waits alone.
        local_cohort = self._forward_memory_group()
        # Cross-DP dispatch has a second, collective admission check after
        # independent DP planning. Do not add WORLD votes inside local retries.
        cohort = dist.group.WORLD if self._expert_schedule is not None else local_cohort
        scope_error = (
            "; ".join(
                error
                for error in (
                    self._expert_admission_scope_error(cohort),
                    self._global_aux_admission_scope_error(local_cohort),
                    self._expert_schedule.scope_error(self, local_cohort)
                    if self._expert_schedule is not None
                    else None,
                )
                if error is not None
            )
            or None
        )
        identity_payload: dict[str, Any] = {
            "scoring": asdict(selection),
            "device_capability": device_capability,
            "device_memory_bytes": device_memory_bytes,
            "param_dtype": param_dtype,
            "geometry": asdict(self._geometry),
            "shape": asdict(self._parallel_shape),
        }
        if forward_only_selection is not None:
            identity_payload["forward_only_scoring"] = asdict(forward_only_selection)
        identity = json.dumps(
            identity_payload,
            sort_keys=True,
            separators=(",", ":"),
        )
        local = (identity, scope_error)
        peers = [local]
        if dist.is_available() and dist.is_initialized():
            peers = [local] * dist.get_world_size(cohort)
            # Pin the model device for every CUDA backend spelling. Gloo
            # object transport remains on CPU even inside this context.
            with (
                torch.cuda.device(self.device)
                if self.device.type == "cuda"
                else nullcontext()
            ):
                dist.all_gather_object(peers, local, group=cohort)
        errors = sorted({error for _, error in peers if error is not None})
        if errors:
            raise TrainerRankRuntimeSupportError("; ".join(errors))
        identities = sorted({value for value, _ in peers})
        if len(identities) != 1:
            raise TrainerRankRuntimeSupportError(
                "TrainerRank requires identical layout-scoring identities and "
                "accelerator facts within the TP x CP forward-memory admission "
                f"group; got {identities}"
            )

    def zero_grad(self) -> None:
        if self._expert_schedule is not None:
            for graph in self._expert_schedule.pending:
                graph.grad = None
        for chunk in self.runtime.model:
            zero_grad_buffer = getattr(chunk, "zero_grad_buffer", None)
            if callable(zero_grad_buffer):
                zero_grad_buffer()
        optimizer = self.runtime.optimizer
        if optimizer is not None:
            optimizer.zero_grad()
        for slot in self._checkpoint_slots.values():
            for param in slot.params:
                param.grad = None
        self._prune_slot_graphs()

    def module(
        self,
        name: str,
        factory: Callable[[], ModuleT],
        *,
        checkpoint: AdapterSelection = Unset,
    ) -> ModuleT:
        """Return a checkpoint-owned module, registering it on first access.

        Registration is collective across TrainerRank processes. The returned module is
        bound to the resolved checkpoint and is not selected by later push/pop calls.
        """
        value = self._custom_object(name, "module", factory, checkpoint=checkpoint)
        return cast(ModuleT, value)

    def parameter(
        self,
        name: str,
        factory: Callable[[], torch.Tensor | torch.nn.Parameter],
        *,
        checkpoint: AdapterSelection = Unset,
    ) -> torch.nn.Parameter:
        """Return a replicated checkpoint-owned trainable parameter."""
        value = self._custom_object(name, "parameter", factory, checkpoint=checkpoint)
        return cast(torch.nn.Parameter, value)

    def buffer(
        self,
        name: str,
        factory: Callable[[], torch.Tensor],
        *,
        checkpoint: AdapterSelection = Unset,
    ) -> torch.Tensor:
        """Return a replicated checkpoint-owned persistent tensor."""
        value = self._custom_object(name, "buffer", factory, checkpoint=checkpoint)
        return cast(torch.Tensor, value)

    def _custom_object(
        self,
        name: str,
        kind: Literal["module", "parameter", "buffer"],
        factory: Callable[[], object],
        *,
        checkpoint: AdapterSelection,
    ) -> object:
        self._guard_forward_collective(kind)
        from . import _checkpoint

        group = self._checkpoint_group()
        error: BaseException | None = None
        checkpoint_name: str | None = None
        try:
            if not isinstance(name, str) or not name or "." in name or "/" in name:
                raise ValueError(
                    "Custom checkpoint object name must be non-empty and contain "
                    "neither '.' nor '/'"
                )
            if not callable(factory):
                raise TypeError("Custom checkpoint object factory must be callable")
            checkpoint_name = self._resolve_custom_checkpoint(checkpoint)
        except BaseException as exc:
            error = exc
        _checkpoint.raise_distributed(
            error, "validate custom object registration", group
        )
        assert checkpoint_name is not None
        identity = (checkpoint_name, name, kind)
        if any(value != identity for value in _checkpoint._gather(identity, group)):
            raise TrainerRankSlotStateError(
                "Custom checkpoint object registration differs across ranks"
            )
        slot = self._checkpoint_slots[checkpoint_name]
        existing = slot.custom.get(name)
        registered = None if existing is None else existing.kind
        if any(value != registered for value in _checkpoint._gather(registered, group)):
            raise TrainerRankSlotStateError(
                f"Custom checkpoint object {name!r} is not registered consistently "
                "across ranks"
            )
        if existing is not None:
            if existing.kind != kind:
                raise TrainerRankSlotStateError(
                    f"Checkpoint {checkpoint_name!r} already registers {name!r} "
                    f"as a {existing.kind}, not a {kind}"
                )
            return existing.value
        custom: _CustomObject | None = None
        try:
            value = factory()
            generation = object()
            if kind == "module":
                if not isinstance(value, torch.nn.Module):
                    raise TypeError("module() factory must return torch.nn.Module")
                value = value.to(device=self.device)
                if slot.snapshot:
                    value.requires_grad_(False)
            elif kind == "parameter":
                if not isinstance(value, torch.Tensor):
                    raise TypeError("parameter() factory must return torch.Tensor")
                value = torch.nn.Parameter(
                    value.detach().to(device=self.device).clone(),
                    requires_grad=not slot.snapshot,
                )
            else:
                if not isinstance(value, torch.Tensor):
                    raise TypeError("buffer() factory must return torch.Tensor")
                value = value.detach().to(device=self.device).clone()
            custom = _CustomObject(kind, value, generation)
        except BaseException as exc:
            error = exc
        _checkpoint.raise_distributed(error, f"construct custom object {name!r}", group)
        assert custom is not None
        self._initialize_custom_object(checkpoint_name, name, custom)
        tracker: _CustomTensorTracker | None = None
        named_params: tuple[tuple[str, torch.nn.Parameter], ...] = ()
        new_params: tuple[torch.nn.Parameter, ...] = ()
        extended_optimizer: _DynamicOptimizer | None = None
        error = None
        try:
            tracker = _CustomTensorTracker(
                weakref.ref(self),
                self._slot_ref(checkpoint_name),
                name,
                custom.generation,
            )
            custom = _track_custom_object(custom, tracker)
            named_params = tuple(
                (key, parameter)
                for key, parameter in _custom_named_parameters(name, custom)
                if parameter.requires_grad
            )
            new_params = tuple(parameter for _key, parameter in named_params)
            self._tag_custom_parameters(new_params)
            if slot.optimizer is not None and new_params:
                extended_optimizer = self._extend_dynamic_optimizer(
                    checkpoint_name, named_params
                )
        except BaseException as exc:
            error = exc
        _checkpoint.raise_distributed(
            error, f"stage custom checkpoint object {name!r}", group
        )
        assert tracker is not None
        if extended_optimizer is not None:
            slot.optimizer = extended_optimizer
        slot.custom[name] = custom
        slot.params += new_params
        tracker.active = True
        return custom.value

    def _initialize_custom_object(
        self,
        checkpoint: str,
        name: str,
        custom: _CustomObject,
    ) -> None:
        from . import _checkpoint

        slot = self._checkpoint_slots[checkpoint]
        group = self._checkpoint_group()
        error: BaseException | None = None
        values: dict[str, torch.Tensor] = {}
        try:
            loaded = _checkpoint.load_custom_tensors(
                slot.custom_payload, name, custom.kind
            )
            if loaded is not None:
                record, tensors = loaded
                _validate_custom_schema(name, custom, record)
                _load_custom_state(custom, tensors)
            values = _custom_state(custom)
        except BaseException as exc:
            error = exc
        _checkpoint.raise_distributed(
            error, f"initialize custom object {name!r}", group
        )
        signature = _custom_signature(name, custom, values)
        signatures = _checkpoint._gather(signature, group)
        if any(value != signatures[0] for value in signatures):
            raise TrainerRankSlotStateError(
                f"Custom checkpoint object {name!r} differs across ranks"
            )
        payloads = _checkpoint._gather(
            {key: value.detach().cpu() for key, value in values.items()}, group
        )
        _load_custom_state(custom, payloads[0])

    @staticmethod
    def _tag_custom_parameters(params: Sequence[torch.nn.Parameter]) -> None:
        for param in params:
            setattr(param, "_art_custom_checkpoint_param", True)
            setattr(param, "allreduce", True)
            setattr(param, "lora_tp_sharded", False)
            setattr(param, "lora_shard_domain", "tp")
            setattr(param, "grad_sync_domain", "tp_default")
            setattr(param, "grad_sync_op", "avg")

    @staticmethod
    async def _await_checkpoint_prefetch(
        future: Future[T],
    ) -> T:
        return await asyncio.shield(asyncio.wrap_future(future))

    def snapshot_checkpoint(self, source: str, destination: str) -> bool:
        """Clone a loaded checkpoint into a forward-only resident snapshot."""
        self._guard_forward_collective("snapshot_checkpoint")
        from . import _checkpoint

        self._ensure_checkpoint_slots((source,))
        return _checkpoint.snapshot_checkpoint(self, source, destination)

    def push_checkpoint(
        self, checkpoint: str | MaterializedCheckpoint | None
    ) -> PushedCheckpoint:
        logical, directory = self._checkpoint_source(checkpoint)
        return PushedCheckpoint(self, logical, directory)

    def save_checkpoint(
        self,
        output_dir: str,
        checkpoint_path: str | Literal["active"] = "active",
    ) -> None:
        self.prepare_checkpoint_save(output_dir, checkpoint_path)
        self.finish_checkpoint_save(output_dir)

    def prepare_checkpoint_save(
        self,
        output_dir: str,
        checkpoint_path: str | Literal["active"] = "active",
    ) -> None:
        self._guard_forward_collective("prepare_checkpoint_save")
        from . import _checkpoint

        _checkpoint.prepare_checkpoint_save(
            self, output_dir, self._resolve_checkpoint_name(checkpoint_path)
        )

    def finish_checkpoint_save(self, output_dir: str) -> None:
        self._guard_forward_collective("finish_checkpoint_save")
        from . import _checkpoint

        _checkpoint.finish_checkpoint_save(self, output_dir)

    def abort_checkpoint_save(self, output_dir: str) -> None:
        self._guard_forward_collective("abort_checkpoint_save")
        from . import _checkpoint

        _checkpoint.abort_checkpoint_save(self, output_dir)

    def export_lora(
        self,
        output_dir: str,
        checkpoint_path: str | Literal["active"] = "active",
    ) -> int:
        self._guard_forward_collective("export_lora")
        from . import _lora_export

        return _lora_export.export_lora(
            self, output_dir, self._resolve_checkpoint_name(checkpoint_path)
        )

    def _prepare_lora_export(
        self,
        export_id: str,
        checkpoint_path: str | Literal["active"] = "active",
        *,
        owner_id: str,
    ) -> tuple[int, dict[str, float]]:
        from . import _lora_export

        return _lora_export.prepare_lora_export(
            self,
            export_id,
            self._resolve_checkpoint_name(checkpoint_path),
            owner_id=owner_id,
        )

    def _finish_lora_export(
        self, export_id: str, output_dir: str, *, owner_id: str
    ) -> dict[str, float]:
        from . import _lora_export

        return _lora_export.finish_lora_export(
            self, export_id, output_dir, owner_id=owner_id
        )

    def _abort_lora_export(self, export_id: str, *, owner_id: str) -> None:
        from . import _lora_export

        _lora_export.abort_lora_export(self, export_id, owner_id=owner_id)

    @staticmethod
    def _checkpoint_source_key(path: str) -> str:
        return str(Path(path).resolve())

    @staticmethod
    def _checkpoint_source(
        checkpoint: str | MaterializedCheckpoint | None,
    ) -> tuple[str | None, str | None]:
        if isinstance(checkpoint, MaterializedCheckpoint):
            return checkpoint.path, checkpoint.directory
        return checkpoint, checkpoint

    @staticmethod
    def _slot_state_error(message: str) -> TrainerRankSlotStateError:
        return TrainerRankSlotStateError(message)

    @overload
    def forward_micro_batches(
        self,
        inputs: Iterable[ForwardInput[LogprobsT, TopKT, LogitsT, HiddenStatesT]],
        *,
        checkpoint: AdapterSelection = Unset,
        no_grad: bool | None = None,
        yield_empty: bool = False,
    ) -> Iterator[
        MicroBatch[
            ForwardInput[LogprobsT, TopKT, LogitsT, HiddenStatesT],
            ForwardOutput[LogprobsT, TopKT, LogitsT, HiddenStatesT],
        ]
    ]: ...

    @overload
    def forward_micro_batches(
        self,
        inputs: Iterable[
            Iterable[ForwardInput[LogprobsT, TopKT, LogitsT, HiddenStatesT]]
        ],
        *,
        checkpoint: AdapterSelection = Unset,
        no_grad: bool | None = None,
        yield_empty: bool = False,
    ) -> Iterator[
        MicroBatch[
            Sequence[ForwardInput[LogprobsT, TopKT, LogitsT, HiddenStatesT]],
            Sequence[ForwardOutput[LogprobsT, TopKT, LogitsT, HiddenStatesT]],
        ]
    ]: ...

    @overload
    def forward_micro_batches(
        self,
        inputs: Iterable[
            Iterable[Iterable[ForwardInput[LogprobsT, TopKT, LogitsT, HiddenStatesT]]]
        ],
        *,
        checkpoint: AdapterSelection = Unset,
        no_grad: bool | None = None,
        yield_empty: bool = False,
    ) -> Iterator[
        MicroBatch[
            Sequence[Sequence[ForwardInput[LogprobsT, TopKT, LogitsT, HiddenStatesT]]],
            Sequence[Sequence[ForwardOutput[LogprobsT, TopKT, LogitsT, HiddenStatesT]]],
        ]
    ]: ...

    @overload
    def forward_micro_batches(
        self,
        inputs: Iterable[
            Iterable[
                Iterable[
                    Iterable[ForwardInput[LogprobsT, TopKT, LogitsT, HiddenStatesT]]
                ]
            ]
        ],
        *,
        checkpoint: AdapterSelection = Unset,
        no_grad: bool | None = None,
        yield_empty: bool = False,
    ) -> Iterator[
        MicroBatch[
            Sequence[
                Sequence[
                    Sequence[ForwardInput[LogprobsT, TopKT, LogitsT, HiddenStatesT]]
                ]
            ],
            Sequence[
                Sequence[
                    Sequence[ForwardOutput[LogprobsT, TopKT, LogitsT, HiddenStatesT]]
                ]
            ],
        ]
    ]: ...

    def forward_micro_batches(
        self,
        inputs: Iterable[ForwardInputs],
        *,
        checkpoint: AdapterSelection = Unset,
        no_grad: bool | None = None,
        yield_empty: bool = False,
    ) -> Iterator[MicroBatch[ForwardInputs, ForwardOutputs]]:
        """Yield admitted micro-batches; the caller runs its loss and backward.

        Admission learns each call's whole peak, including the caller's loss
        and backward. For grad-enabled single-target and bounded multi-column
        target requests (1 <= K <= 16 columns) of at least 64 tokens under
        one-layer full recompute, it prices model memory by packed rows and
        charges 6 KiB plus 512 B per extra target column per logical token for
        the head plus the caller's loss saves and backward transients. A caller
        whose per-token head and
        loss memory peaks above that is unsupported: shared plans can exceed
        their estimate. For pure no-grad forwards without dense logits or wide
        targets (K > 16), decoder activations scale with packed rows up to 16x
        beyond the profile's observed sharing ratio while logical outputs are
        priced separately. Backward is learned only when it runs inside the yield;
        a backward deferred past it is not. A wave with another TrainerRank
        forward inside its yield cannot lower later estimates below the
        signature's first wave.

        Close this iterator on early exit to release its local references.
        Closing never samples memory or performs a profiling collective.
        Non-device post-yield sampling/update exceptions skip learning for that local
        sample, are counted, and warn once per trainer instance. They do not
        interrupt the next wave; device faults and process-control exceptions
        still propagate.
        The caller coordinates errors before starting another replicated wave.
        """
        if not isinstance(yield_empty, bool):
            raise TypeError("yield_empty must be a bool")
        enabled = torch.is_grad_enabled() if no_grad is None else not no_grad
        batches = self._forward_micro_batches(
            inputs, checkpoint=checkpoint, yield_empty=yield_empty
        )
        token = object()
        try:
            while True:
                self._guard_forward_collective("forward_micro_batches")
                with torch.set_grad_enabled(enabled):
                    try:
                        batch = next(batches)
                    except StopIteration:
                        return
                if not yield_empty and not batch.outputs:
                    continue
                if (
                    not yield_empty
                    and batch.stats.global_count < self._dp_rank_and_size()[1]
                ):
                    self._skipped_forward_waves[token] = (
                        threading.get_ident(),
                        batch.stats.global_start,
                        batch.stats.global_stop,
                    )
                try:
                    yield batch
                finally:
                    self._skipped_forward_waves.pop(token, None)
                    del batch
        finally:
            batches.close()

    def _guard_forward_collective(self, operation: str, *, flush: bool = True) -> None:
        for thread, start, stop in tuple(self._skipped_forward_waves.values()):
            if thread == threading.get_ident():
                raise RuntimeError(
                    f"{operation} cannot run during forward_micro_batches wave "
                    f"[{start}, {stop}): yield_empty=False skips some data-parallel "
                    "ranks. Move collective calls after the iterator or use "
                    "yield_empty=True on every rank."
                )

        if flush and self._expert_schedule is not None:
            self._expert_schedule.flush(self.device)

    @_backward_region
    def _release_cached_memory_for_backward(
        self, plan: _AnyForwardPlan, *, error: BaseException | None = None
    ) -> None:
        # Every WORLD wave reaches this before the public iterator skips empty
        # outputs. Forward has already executed: never replan or retry here.
        with self._cache_recovery_episode(error=error, sync_across_dp=True) as (
            owner,
            started,
        ):
            exchange_error: BaseException | None = None
            try:
                failed, gradients = self._recovery_reduce(
                    [
                        float(error is not None),
                        float(any(group.grad_enabled for group in plan.groups)),
                    ],
                    op="MAX",
                    sync_across_dp=True,
                )
            except BaseException as exc:
                if error is None:
                    raise
                exchange_error = exc
            if error is not None:
                raise self._memory_error_with_reduction_note(error, exchange_error)
            if failed:
                raise RuntimeError("Forward failed on another rank before handoff")
            if not gradients:
                return
            self._try_cache_recovery(
                None,
                sync_across_dp=True,
                owner=owner,
                started=started,
                handoff_grad=any(group.grad_enabled for group in plan.groups),
            )

    @overload
    def dp_rank_forward(
        self,
        inputs: Iterable[ForwardInput[LogprobsT, TopKT, LogitsT, HiddenStatesT]],
        *,
        checkpoint: AdapterSelection = Unset,
        no_grad: bool | None = None,
    ) -> Sequence[ForwardOutput[LogprobsT, TopKT, LogitsT, HiddenStatesT]]: ...

    @overload
    def dp_rank_forward(
        self,
        inputs: Iterable[
            Iterable[ForwardInput[LogprobsT, TopKT, LogitsT, HiddenStatesT]]
        ],
        *,
        checkpoint: AdapterSelection = Unset,
        no_grad: bool | None = None,
    ) -> Sequence[
        Sequence[ForwardOutput[LogprobsT, TopKT, LogitsT, HiddenStatesT]]
    ]: ...

    @overload
    def dp_rank_forward(
        self,
        inputs: Iterable[
            Iterable[Iterable[ForwardInput[LogprobsT, TopKT, LogitsT, HiddenStatesT]]]
        ],
        *,
        checkpoint: AdapterSelection = Unset,
        no_grad: bool | None = None,
    ) -> Sequence[
        Sequence[Sequence[ForwardOutput[LogprobsT, TopKT, LogitsT, HiddenStatesT]]]
    ]: ...

    @overload
    def dp_rank_forward(
        self,
        inputs: Iterable[
            Iterable[
                Iterable[
                    Iterable[ForwardInput[LogprobsT, TopKT, LogitsT, HiddenStatesT]]
                ]
            ]
        ],
        *,
        checkpoint: AdapterSelection = Unset,
        no_grad: bool | None = None,
    ) -> Sequence[
        Sequence[
            Sequence[Sequence[ForwardOutput[LogprobsT, TopKT, LogitsT, HiddenStatesT]]]
        ]
    ]: ...

    def dp_rank_forward(
        self,
        inputs: ForwardInputs,
        *,
        checkpoint: AdapterSelection = Unset,
        no_grad: bool | None = None,
    ) -> ForwardOutputs:
        self._guard_forward_collective("dp_rank_forward")
        backward = self._backward_work()
        if backward is not None:
            backward.harvest()
        enabled = torch.is_grad_enabled() if no_grad is None else not no_grad
        with (
            torch.set_grad_enabled(enabled),
            _memory.direct_forward_profile()
            if _memory._BOUNDED_FORWARD_PEAKS.get()
            else nullcontext(),
        ):
            self._reset_planning_telemetry()
            materialized = _materialize(inputs)
            requests = list(_flatten(materialized))
            with self._planning_status(self._expert_schedule is not None):
                plan, check = self._plan_admissible_forward(
                    requests, checkpoint=checkpoint, context="dp_rank_forward"
                )
            if self._expert_schedule is not None:
                # DP-local admission can retry asymmetrically. Join only once
                # every rank has a plan. Internal splitting is disabled for EP.
                assert isinstance(plan, _FlatForwardPlan)
                plan = self._expert_schedule.align(self, plan)
                required = check.local_required_bytes
                check = self._memory_check_required(
                    (check.estimated_required_bytes if required is None else required)
                    + plan.expert_extra_bytes,
                    sync_across_dp=True,
                )
                if not check.fits:
                    raise _memory_error(
                        context="dp_rank_forward",
                        message="aligned expert wave exceeds available memory",
                        packed_tokens=plan.packed_tokens,
                        logical_tokens=plan.logical_tokens,
                        check=check,
                    )
            tracked_outputs = self._execute_admitted_plan(
                plan, check=check, context="dp_rank_forward"
            )
            if backward is not None:
                backward.attach(tracked_outputs)
            return _unflatten(materialized, iter(tracked_outputs))

    def _execute_admitted_plan(
        self, plan: _AnyForwardPlan, *, check: _MemoryCheck, context: str
    ) -> list[AnyForwardOutput]:
        if isinstance(plan, _FlatForwardPlan):
            outputs, _baseline = self._run_flat_plan_with_memory_tracking(
                plan, check=check, context=context
            )
        else:
            outputs, _baseline, _peak = self._execute_split_plan_with_memory_tracking(
                plan, check=check, context=context
            )
        # This API calibrates only forward, unlike the yielded microbatch API.
        self._complete_planner_observation(phase="forward")
        return outputs

    @_backward_region
    def _execute_split_plan_with_memory_tracking(
        self, plan: _SplitForwardPlan, *, check: _MemoryCheck, context: str
    ) -> tuple[list[AnyForwardOutput], int | None, int]:
        state = self._recovery_state()
        work_before = state.work
        self._begin_planner_observation(plan, check)
        self._planner_observing_split = True
        try:
            baseline, peak = None, 0
            merged: list[AnyForwardOutput | None] = [None] * plan.request_count
            for ordinal, (subforward, indices) in enumerate(
                zip(plan.subforwards, plan.request_indices, strict=True)
            ):
                try:
                    outputs, child_baseline = self._run_flat_plan_with_memory_tracking(
                        subforward, check=check, context=context
                    )
                    if child_baseline is not None:
                        if baseline is None:
                            baseline = child_baseline
                        peak = max(
                            peak, int(torch.cuda.max_memory_allocated(self.device))
                        )
                except TrainerRankMemoryError as error:
                    # Model execution already began, so no replanning is possible
                    # and the caller must not mistake this for an up-front refusal.
                    raise TrainerRankPartialExecutionError(
                        f"{context}: subforward {ordinal + 1} of "
                        f"{plan.subforward_count} failed during execution "
                        f"({ordinal} of {plan.subforward_count} completed). {error}",
                        predicted_peak_bytes=error.predicted_peak_bytes,
                        usable_limit_bytes=error.usable_limit_bytes,
                        suggestion=error.suggestion,
                    ) from error
                for index, output in zip(indices, outputs, strict=True):
                    merged[index] = output
            if any(output is None for output in merged):
                raise AssertionError("split execution did not cover every request")
            return cast(list[AnyForwardOutput], merged), baseline, peak
        except BaseException:
            state.work = work_before
            raise
        finally:
            self._planner_observing_split = False

    def _expert_parallel_active(self) -> bool:
        try:
            from megatron.core import parallel_state as ps

            return int(ps.get_expert_model_parallel_world_size()) > 1
        except (AssertionError, ImportError, RuntimeError, ValueError):
            return False

    def _head_projection_rows(
        self,
        requests: Sequence[AnyForwardInput],
        *,
        positions: Sequence[torch.Tensor] | None = None,
        lower_bound: bool = False,
        uncapped: bool = False,
    ) -> int:
        """Per-group logical bounds or exact packed union; no device-label read.

        Capped at one head chunk unless ``uncapped`` (every projected row, for
        pricing each chunk's statistics path).

        A single sequence's valid rows cannot alias each other. Across requests
        they may share: max is a lower bound, sum an upper bound. Ignore labels
        only when every label on that input row is -100, as projection does.
        Device-label validity is unknown: use all rows for capacity, zero only
        for the rejection lower bound; never copy labels from the device here.
        """
        if not self._head_workspace_bytes(1):
            return 0
        if positions is not None and any(row.device.type != "cpu" for row in positions):
            positions = None  # Capacity bound without reading device positions.
        counts: list[int] = []
        projected: set[int] = set()
        for index, request in enumerate(requests):
            offsets = None
            if request.logits or request.top_k is not None:
                count = int(request.input_tokens.numel())
            elif request.target_tokens is not None:
                count = int(request.input_tokens.numel())
                if request.target_tokens.device.type != "cpu":
                    if lower_bound:
                        count = 0
                else:
                    labels = request.target_tokens.to(dtype=torch.long)
                    valid = (labels != -100).reshape(count, -1).any(dim=1)
                    offsets = torch.nonzero(valid, as_tuple=False).reshape(-1)
                    count = int(offsets.numel())
            else:
                continue
            if positions is None:
                counts.append(count)
            else:
                row = positions[index]
                if offsets is not None:
                    row = row.index_select(0, offsets)
                for position in row.tolist():
                    projected.add(int(position))
                    if len(projected) >= _HEAD_CHUNK_TOKENS and not uncapped:
                        return _HEAD_CHUNK_TOKENS
        rows = (
            (max(counts, default=0) if lower_bound else sum(counts))
            if positions is None
            else len(projected)
        )
        return rows if uncapped else min(_HEAD_CHUNK_TOKENS, rows)

    def _head_target_chunk_rows(
        self,
        requests: Sequence[AnyForwardInput],
        *,
        positions: Sequence[torch.Tensor] | None = None,
        lower_bound: bool = False,
    ) -> int:
        """Largest projected chunk reached by labelled rows, or row bounds.

        Mixed outputs do not remove target backward. Its saved logits and
        gradient span the whole projected chunk, including rows requested only
        as logits or top-k. Ignored labels still execute backward if another
        output projects their rows. Without a layout, valid rows give a
        rejection lower bound; possible overlap with any labelled request gives
        capacity.
        """
        targets = tuple(
            replace(request, logits=False, top_k=None) for request in requests
        )
        if positions is None or any(row.device.type != "cpu" for row in positions):
            if lower_bound:
                return self._head_projection_rows(targets, lower_bound=True)
            return (
                self._head_projection_rows(requests)
                if any(
                    request.target_tokens is not None and request.input_tokens.numel()
                    for request in requests
                )
                else 0
            )
        projected: set[int] = set()
        labelled: set[int] = set()
        for request, row in zip(requests, positions, strict=True):
            target_row = row[:0]
            if request.target_tokens is not None and int(row.numel()):
                labelled.update(row.tolist())
                labels = request.target_tokens
                if labels.device.type == "cpu":
                    valid = (
                        (labels.to(dtype=torch.long) != -100)
                        .reshape(len(row), -1)
                        .any(dim=1)
                    )
                    target_row = row.index_select(
                        0, torch.nonzero(valid, as_tuple=False).reshape(-1)
                    )
                elif not lower_bound:
                    target_row = row
            projected.update(
                (
                    row if request.logits or request.top_k is not None else target_row
                ).tolist()
            )
        targeted = labelled & projected
        if not targeted:
            return 0
        first_target = min(targeted)
        first_index = sum(position < first_target for position in projected)
        chunk_start = first_index // _HEAD_CHUNK_TOKENS * _HEAD_CHUNK_TOKENS
        return min(_HEAD_CHUNK_TOKENS, len(projected) - chunk_start)

    def _sequence_parallel_floor_covered(self, tp: int, cp: int) -> bool:
        """Whether the explicit TP x SP checkpoint floor applies to this model.

        Traced on dense Qwen3.8-27B (64 layers, GDN and gated attention) at
        TP4 and at TP2 with sequence parallelism and CP1. The floor covers
        each rank's boundary shards and the recomputed layer's measured
        workspace with explicit terms (``_sequence_parallel_workspace_bytes``),
        so it needs readable mixer geometry but, unlike the earlier repeated-
        boundary cover, no depth/width bound: shallower and wider dense models
        are now eligible and priced by the same terms (untraced). Other TP
        sizes, CP, MoE and replicated QKV (KV groups below TP) keep today's
        pricing.
        """
        geometry = self._geometry
        if tp not in (2, 4) or cp != 1 or self._moe_layers or geometry.moe_experts:
            return False
        if self._num_layers > self._gdn_layers and (
            geometry.num_attention_heads <= 0
            or geometry.kv_channels <= 0
            # Replicated QKV keeps a global QKV output on every rank.
            or not tp <= geometry.num_query_groups
        ):
            return False
        gdn_widths = (
            geometry.gdn_key_heads,
            geometry.gdn_key_head_dim,
            geometry.gdn_value_heads,
            geometry.gdn_value_head_dim,
            geometry.gdn_conv_kernel,  # Prices each segment's conv history.
        )
        return not (self._gdn_layers and min(gdn_widths) <= 0)

    def _subforward_cost(
        self,
        *,
        packed_tokens: int,
        output_bytes: int,
        signature: _MemorySignature,
        logical_tokens: int,
        gdn_segments: int = 0,
        group_rows: tuple[tuple[int, bool], ...] = (),
        slot_refs: tuple["LoRASlotRef | None", ...] | None = None,
        head_workspace_bytes: int = 0,
        checkpoint_floor: tuple[int, int] = (0, 0),
        retained_tokens: int | None = None,
        hybridep_growth_bytes: int = 0,
        caller_cp_workload: _memory._CPWorkload | None = None,
    ) -> _SubforwardCost:
        checkpoint_memory = self._sequence_parallel_lora_floor(
            self._checkpoint_memory_floor(group_rows, slot_refs, gdn_segments),
            group_rows,
            signature,
        )
        required = self._estimate_required_memory_bytes_from_values(
            packed_tokens=packed_tokens,
            output_bytes=output_bytes,
            signature=signature,
            logical_tokens=logical_tokens,
            gdn_segments=gdn_segments,
            group_rows=group_rows,
            slot_refs=slot_refs,
            head_workspace_bytes=head_workspace_bytes,
            checkpoint_floor=checkpoint_floor,
            retained_tokens=retained_tokens,
            include_checkpoint_input_gradient=False,
            checkpoint_memory=checkpoint_memory,
            caller_cp_workload=caller_cp_workload,
            include_cold_extrapolation=False,
        )
        checkpoint_retained, checkpoint_workspace = checkpoint_memory
        retained = self._retained_memory_bytes(
            signature,
            packed_tokens=packed_tokens,
            logical_tokens=logical_tokens,
            output_bytes=output_bytes,
            required=required,
            checkpoint_retained_bytes=max(
                checkpoint_retained,
                checkpoint_floor[0],
            ),
        )
        # One logical BF16 input gradient per eligible full/uniform/1 boundary
        # (TP x SP: one input-gradient shard; the workspace is explicit).
        # This partial peak allowance is not evidence of simultaneous distinct
        # backing stores, nor a bound for compiler saves or other backward work.
        # Keep it out of forward retention, including the cold fallback above.
        gradient = self._checkpoint_input_gradient_bytes(
            group_rows, checkpoint_retained
        )
        gradient_slots = self._gradient_slots(group_rows, slot_refs)
        adapter_gradient = (
            self._checkpoint_adapter_gradient_bytes(
                self._checkpoint_gradient_groups(group_rows, slot_refs)
            )
            if gradient
            else 0
        )
        checkpoint_retained = output_bytes + max(
            checkpoint_retained, checkpoint_floor[0]
        )
        checkpoint_workspace = max(
            checkpoint_workspace, head_workspace_bytes, checkpoint_floor[1]
        )
        if gradient and self._memory_profiles.get(signature) is None:
            checkpoint_workspace += self._cold_recompute_transient_bytes()
        forward_required = required
        if gradient:
            required = max(
                required,
                int(
                    (
                        checkpoint_retained
                        + checkpoint_workspace
                        + gradient
                        + adapter_gradient
                    )
                    * _MEMORY_SAFETY_FACTOR
                ),
            )
        # HybridEP buffer growth stays allocated through the forward and
        # backward peaks, but is not forward retention.
        cold = _memory._cold_extrapolation_factor(
            self._memory_profiles.get(signature), packed_tokens
        )
        return _SubforwardCost(
            required=math.ceil(
                (required + int(hybridep_growth_bytes * _MEMORY_SAFETY_FACTOR)) * cold
            ),
            retained=math.ceil(retained * cold),
            checkpoint_retained=math.ceil(checkpoint_retained * cold),
            checkpoint_workspace=math.ceil(checkpoint_workspace * cold),
            checkpoint_input_gradient=math.ceil(gradient * cold),
            checkpoint_peak_increment=math.ceil((required - forward_required) * cold),
            hybridep_growth=math.ceil(hybridep_growth_bytes * cold),
            checkpoint_adapter_gradient=math.ceil(adapter_gradient * cold),
            checkpoint_adapter_gradient_slots=json.dumps(
                [
                    [ref.kind, ref.name]
                    for ref in sorted(
                        gradient_slots,
                        key=lambda ref: (
                            ref.kind,
                            ref.name is not None,
                            ref.name or "",
                        ),
                    )
                ]
            )
            if adapter_gradient
            else "",
        )

    def last_forward_telemetry(self) -> dict[str, Any]:
        """Concise planner telemetry for the most recent planned forward.

        ``planning_ms`` is critical-path planning accumulated across the whole
        public call (all waves of ``forward_micro_batches``, including the
        synchronous cost of submitting speculative work);
        ``speculative_planning_ms`` is worker CPU time hidden under the
        caller's GPU work; ``selected_max_depth`` describes the most recently
        materialized plan; ``predicted_peak_bytes`` / ``usable_limit_bytes``
        are the admitted plan's memory check (for a split: every retained
        graph plus the largest subforward's ephemeral share). A call refused
        with ``TrainerRankMemoryError`` is still reflected, with the binding
        check that refused it.

        ``packing_plan_sha256`` commits to ordered local prefix-pack geometry
        and TP padding, before CP dispatch. ``subforward_packing_plan_sha256``
        lists the child commitments in execution order, with
        ``subforward_request_indices`` supplying the outer mapping. These are
        not unique event IDs: identical child geometries share a digest.
        ``input_tokens_sha256`` recomposes existing row hashes in original flat
        request order, independent of packing; it is unavailable if any request
        was inactive. These are planning-time commitments, not model/target
        label/caller loss-mask fingerprints or evidence of completed execution.
        """

        if self._last_forward_telemetry_snapshot is None:
            raise RuntimeError("no forward has completed planning yet")
        return dict(self._last_forward_telemetry_snapshot)

    def dp_reduce(
        self,
        tensor: torch.Tensor,
        *,
        op: dist.ReduceOp.RedOpType = dist.ReduceOp.SUM,
    ) -> None:
        self._guard_forward_collective("dp_reduce")
        from megatron.core import parallel_state as ps

        # Public outputs are CP-replicated; internal shard reductions still include CP.
        dist.all_reduce(
            tensor,
            op=op,
            group=ps.get_data_parallel_group(with_context_parallel=False),
        )

    def _compact_lora_slot_keys(self) -> None:
        from art.megatron.lora import LoRA

        for chunk in self.runtime.model:
            for module in chunk.modules():
                if not isinstance(module, LoRA):
                    continue
                slots = [
                    (ref, module._slot_modules[key])
                    for ref, key in module._slot_keys.items()
                ]
                module._slot_keys = {
                    ref: f"slot_{index}" for index, (ref, _slot) in enumerate(slots)
                }
                module._slot_modules = torch.nn.ModuleDict(
                    {f"slot_{index}": slot for index, (_ref, slot) in enumerate(slots)}
                )

    def _global_lora_adapter_keys(
        self, templates: Mapping[str, torch.Tensor]
    ) -> AbstractSet[str]:
        if not (dist.is_available() and dist.is_initialized()):
            return templates.keys()
        group = self._checkpoint_group()
        world_size = dist.get_world_size()
        cache = getattr(self, "_global_lora_adapter_keys_cache", None)
        if (
            cache is not None
            and cache.group is group
            and cache.world_size == world_size
            and templates.keys() == cache.local_keys
        ):
            return cache.global_keys

        local_keys = frozenset(templates)
        local_digest = _key_set_digest(local_keys)
        gathered: list[object] = [None] * world_size
        dist.all_gather_object(gathered, local_digest, group=group)
        if any(isinstance(item, set) for item in gathered):
            union: set[str] = set(local_keys)
            for item in gathered:
                if isinstance(item, set):
                    union.update(cast(set[str], item))
            return union

        rank_digests = tuple(
            cast(_KeySetDigest, item) for item in gathered if item is not None
        )
        if rank_digests and all(item == local_digest for item in rank_digests):
            global_keys = local_keys
        else:
            compressed = _compress_key_set(local_keys)
            gathered_blobs: list[bytes | None] = [None] * world_size
            dist.all_gather_object(gathered_blobs, compressed, group=group)
            union_keys: set[str] = set(local_keys)
            seen_blobs: set[bytes] = {compressed}
            for blob in gathered_blobs:
                if blob is None or blob in seen_blobs:
                    continue
                seen_blobs.add(blob)
                union_keys.update(_decompress_key_set(blob))
            global_keys = frozenset(union_keys)

        if len(rank_digests) == world_size:
            self._global_lora_adapter_keys_cache = _GlobalAdapterKeysCache(
                group=group,
                world_size=world_size,
                local_keys=local_keys,
                local_digest=local_digest,
                global_keys=global_keys,
                rank_digests=rank_digests,
                rank_digests_tag=_rank_digests_tag(rank_digests),
            )
        return global_keys

    def _gather_distributed_key_union(
        self,
        local_keys: AbstractSet[str],
        *,
        group: dist.ProcessGroup | None,
    ) -> frozenset[str]:
        if not (dist.is_available() and dist.is_initialized()):
            return (
                cast(frozenset[str], local_keys)
                if isinstance(local_keys, frozenset)
                else frozenset(local_keys)
            )
        world_size = dist.get_world_size()
        cache = getattr(self, "_global_lora_adapter_keys_cache", None)
        cache_valid = (
            cache is not None
            and cache.group is group
            and cache.world_size == world_size
        )
        if cache_valid and local_keys == cache.local_keys:
            local_digest = cache.local_digest
            cache_tag: bytes | None = cache.rank_digests_tag
        else:
            local_digest = _key_set_digest(local_keys)
            cache_tag = None

        summary = (local_digest[0], local_digest[1], cache_tag)
        gathered: list[object] = [None] * world_size
        dist.all_gather_object(gathered, summary, group=group)
        if any(isinstance(item, set) for item in gathered):
            union: set[str] = set(local_keys)
            for item in gathered:
                if isinstance(item, set):
                    union.update(cast(set[str], item))
            return frozenset(union)

        summaries = [
            cast(tuple[int, bytes, bytes | None], item)
            for item in gathered
            if item is not None
        ]
        rank_digests = tuple((count, digest) for count, digest, _tag in summaries)
        first_tag = summaries[0][2] if summaries else None
        if (
            first_tag is not None
            and len(summaries) == world_size
            and all(tag == first_tag for _count, _digest, tag in summaries)
            and cache_valid
            and cache.rank_digests_tag == first_tag
            and rank_digests == cache.rank_digests
        ):
            return cache.global_keys
        if rank_digests and all(digest == local_digest for digest in rank_digests):
            return (
                cast(frozenset[str], local_keys)
                if isinstance(local_keys, frozenset)
                else frozenset(local_keys)
            )

        compressed = _compress_key_set(local_keys)
        gathered_blobs: list[bytes | None] = [None] * world_size
        dist.all_gather_object(gathered_blobs, compressed, group=group)
        union_keys: set[str] = set(local_keys)
        seen_blobs: set[bytes] = {compressed}
        for blob in gathered_blobs:
            if blob is None or blob in seen_blobs:
                continue
            seen_blobs.add(blob)
            union_keys.update(_decompress_key_set(blob))
        return frozenset(union_keys)

    def _prepare_adapter_model(
        self,
        name: str,
        adapter_model: Mapping[str, torch.Tensor],
        *,
        canonicalized: bool = False,
    ) -> dict[str, torch.Tensor]:
        templates = self._local_lora_adapter_templates()
        expected = self._global_lora_adapter_keys(templates)
        if not (adapter_model.keys() <= expected):
            unknown = sorted(adapter_model.keys() - expected)
            preview = ", ".join(repr(key) for key in unknown[:8])
            more = "" if len(unknown) <= 8 else f", ... +{len(unknown) - 8} more"
            raise ValueError(
                f"Checkpoint {name!r} contains keys that do not match installed "
                f"LoRA wrapper sites: {preview}{more}. Configure the Megatron "
                "runtime with matching LoRA target modules before loading."
            )
        if adapter_model.keys() <= templates.keys():
            local_state = dict(adapter_model)
        else:
            local_state = {
                key: tensor for key, tensor in adapter_model.items() if key in templates
            }
        adapter_model = (
            local_state
            if canonicalized
            else self.runtime.model_support_handler.canonicalize_loaded_lora_state(
                local_state, self.runtime.model
            )
        )
        if (
            adapter_model is not local_state
            and adapter_model.keys() != local_state.keys()
        ):
            raise TrainerRankSlotStateError(
                "Model-specific LoRA canonicalization changed the adapter key set "
                f"for checkpoint {name!r}."
            )
        converted: dict[
            tuple[tuple[object, ...], torch.device, torch.dtype], torch.Tensor
        ] = {}
        prepared: dict[str, torch.Tensor] = {}
        for key, tensor in adapter_model.items():
            template = templates[key]
            target_device = template.device
            target_dtype = template.dtype
            if tensor.device == target_device and tensor.dtype == target_dtype:
                prepared[key] = tensor
                continue
            dedup_key = (_tensor_view_dedup_key(tensor), target_device, target_dtype)
            moved = converted.get(dedup_key)
            if moved is None:
                moved = tensor.to(
                    device=target_device,
                    dtype=target_dtype,
                    non_blocking=True,
                )
                converted[dedup_key] = moved
            prepared[key] = moved
        return prepared

    def _local_lora_adapter_templates(self) -> dict[str, torch.Tensor]:
        templates: dict[str, torch.Tensor] = {}
        for chunk in self.runtime.model:
            for module in chunk.modules():
                expected_tuple = getattr(module, "_expected_weight_keys_tuple", None)
                expected_weight_keys = getattr(module, "_expected_weight_keys", None)
                if not callable(expected_tuple) and not callable(expected_weight_keys):
                    continue
                for suffix, parameter_name in (
                    ("lora_A", "A_T"),
                    ("lora_B", "B_T"),
                ):
                    parameter = getattr(module, parameter_name, None)
                    if not isinstance(parameter, torch.Tensor):
                        continue
                    if callable(expected_tuple):
                        templates.update(
                            dict.fromkeys(expected_tuple(suffix), parameter)
                        )
                    else:
                        assert callable(expected_weight_keys)
                        templates.update(
                            (str(key), parameter)
                            for key in expected_weight_keys(suffix)
                        )
        return templates

    def _local_parameter_key_groups(self, name: str) -> tuple[tuple[str, ...], ...]:
        ref = self._slot_ref(name)
        groups: list[tuple[str, ...]] = []
        for chunk in self.runtime.model:
            for module in chunk.modules():
                lora_params = getattr(module, "_lora_params", None)
                if lora_params is None:
                    continue
                expected_tuple = getattr(module, "_expected_weight_keys_tuple", None)
                expected = getattr(module, "_expected_weight_keys", None)
                if not callable(expected_tuple) and not callable(expected):
                    continue
                for suffix, _param in lora_params(ref):
                    clean_suffix = str(suffix).removesuffix(".weight")
                    if callable(expected_tuple):
                        groups.append(expected_tuple(clean_suffix))
                    else:
                        assert callable(expected)
                        groups.append(tuple(str(key) for key in expected(clean_suffix)))
        return tuple(groups)

    @staticmethod
    def _slot_ref(name: str | None) -> "LoRASlotRef":
        try:
            from art.megatron.lora import LoRASlotRef
        except ModuleNotFoundError as exc:
            if exc.name is None or not exc.name.startswith("megatron"):
                raise

            return cast("LoRASlotRef", _LocalLoRASlotRef(name=name))

        return LoRASlotRef(kind="checkpoint", name=name)

    def _reduce_dynamic_grads(
        self,
        params: Sequence[torch.nn.Parameter],
        *,
        scale_grads: float,
    ) -> tuple[torch.Tensor, ...]:
        from megatron.core import parallel_state as ps

        from art.megatron.training.finalize_grads import (
            coalesced_all_reduce,
            tensor_parallel_grad_sync,
        )

        buckets: dict[
            tuple[int, str, torch.dtype, torch.device],
            tuple[dist.ProcessGroup, dist.ReduceOp.RedOpType, list[torch.Tensor]],
        ] = {}

        def add(
            group: dist.ProcessGroup,
            op: dist.ReduceOp.RedOpType,
            grad: torch.Tensor,
        ) -> None:
            key = (id(group), str(op), grad.dtype, grad.device)
            buckets.setdefault(key, (group, op, []))[2].append(grad)

        grads = tuple(
            (
                torch.zeros_like(param, dtype=torch.float32)
                if param.grad is None
                else param.grad.detach().float().mul(scale_grads)
            )
            for param in params
        )
        for param, grad in zip(params, grads, strict=True):
            if bool(getattr(param, "allreduce", True)):
                group = ps.get_data_parallel_group(with_context_parallel=True)
                if getattr(param, "_art_custom_checkpoint_param", False):
                    # Custom heads consume replicated full-sequence outputs;
                    # average their CP copies while still summing DP batches.
                    grad.div_(ps.get_context_parallel_world_size())
            else:
                group = ps.get_expert_data_parallel_group()
            replica = getattr(self, "_forward_replica_group", None)
            if replica is not None:
                group = replica
            if group is not None and group.size() > 1:
                add(group, dist.ReduceOp.SUM, grad)

            sync = tensor_parallel_grad_sync(param, name="dynamic LoRA")
            if sync is not None:
                group, reduce_op = sync
                add(group, reduce_op, grad)

        for group, op, bucket_grads in buckets.values():
            coalesced_all_reduce(bucket_grads, group=group, op=op)
        return grads

    @property
    def forward_replica_group(self) -> dist.ProcessGroup | None:
        return getattr(self, "_forward_replica_group", None)

    def set_forward_replica_group(self, group: dist.ProcessGroup | None) -> None:
        """Scope admission, input distribution and gradient sums to a DP replica.

        Configure only while this trainer is idle, on every replica member.
        All TP/CP/EP sizes must be one. Global optimizer norm collectives still
        require every model rank; this is not an independent optimizer instance.
        None restores WORLD admission and Megatron DP assignment.
        A Gloo group uses CPU admission votes even for a CUDA model.
        """
        if group is not None:
            if any(
                getattr(self._parallel_shape, key) != 1
                for key in ("tp", "cp", "ep", "etp")
            ):
                raise ValueError("forward replica groups require TP1/CP1/EP1")
            if dist.get_rank(group) < 0:
                raise ValueError("rank is not a member of the forward replica group")
        self._forward_replica_group = group

    def _forward_collective_device(self) -> torch.device | str:
        group = getattr(self, "_forward_replica_group", None)
        if group is not None and dist.get_backend(group) == "gloo":
            return "cpu"
        return self.device if self.device.type == "cuda" else "cpu"

    def _validate_replicated_top_level_count(
        self, count: int, *, yield_empty: bool
    ) -> None:
        if not (dist.is_available() and dist.is_initialized()):
            return
        configurations: list[tuple[int, bool] | None] = [
            None
            for _ in range(
                dist.get_world_size(getattr(self, "_forward_replica_group", None))
            )
        ]
        dist.all_gather_object(
            configurations,
            (int(count), yield_empty),
            group=getattr(self, "_forward_replica_group", None),
        )
        if len(set(configurations)) == 1:
            return
        raise ValueError(
            "forward_micro_batches requires the same top-level input count and "
            "yield_empty setting on every "
            "distributed rank. Pass already-DP-local inputs to dp_rank_forward instead. "
            f"Observed (count, yield_empty) by rank: {configurations}."
        )

    def _dp_rank_and_size(self) -> tuple[int, int]:
        group = getattr(self, "_forward_replica_group", None)
        if group is not None:
            return dist.get_rank(group), dist.get_world_size(group)
        try:
            from megatron.core import parallel_state as ps

            return int(ps.get_data_parallel_rank()), int(
                ps.get_data_parallel_world_size()
            )
        except (AssertionError, ImportError, RuntimeError, ValueError):
            return 0, 1

    def _forced_test_anchor(self) -> str | None:
        if os.environ.get(_TEST_HOOKS_ENV) != "1":
            return None
        return os.environ.get(_TEST_ANCHOR_ENV) or None

    def _group_active_request_indices(
        self,
        requests: Sequence[AnyForwardInput],
        *,
        checkpoint: AdapterSelection = Unset,
        ensure_slots: bool = True,
    ) -> tuple[tuple[tuple["LoRASlotRef | None", bool], tuple[int, ...]], ...]:
        if ensure_slots:
            self._ensure_checkpoint_slots_for(requests, checkpoint=checkpoint)
        groups: dict[
            tuple[LoRASlotRef | None, bool, tuple[int, ...] | None], list[int]
        ] = {}
        for index, request in enumerate(requests):
            if (
                request.target_tokens is not None
                or request.logits
                or request.top_k is not None
                or request.hidden_states
            ):
                groups.setdefault(
                    (
                        self._resolve_slot_ref(request, checkpoint=checkpoint),
                        (
                            torch.is_grad_enabled()
                            if request.no_grad is None
                            else not request.no_grad
                        ),
                        # Packed segments concatenate on the token axis only.
                        tuple(request.routed_experts.shape[1:])
                        if request.routed_experts is not None
                        else None,
                    ),
                    [],
                ).append(index)
        return tuple(
            ((slot, grad), tuple(indices))
            for (slot, grad, _route_shape), indices in groups.items()
        )

    @_backward_region
    def _run_flat_plan_with_memory_tracking(
        self,
        plan: _FlatForwardPlan,
        *,
        check: _MemoryCheck,
        context: str,
    ) -> tuple[list[AnyForwardOutput], int | None]:
        if not getattr(self, "_planner_observing_split", False):
            self._begin_planner_observation(plan, check)
        if torch.cuda.is_available() and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            baseline = int(torch.cuda.memory_allocated(self.device))
            torch.cuda.reset_peak_memory_stats(self.device)
            self._peak_resets = self.__dict__.get("_peak_resets", 0) + 1
        else:
            baseline = None
        observation = getattr(self, "_planner_observation", None)
        if observation is not None:
            if observation["baseline"] is None:
                observation["baseline"] = baseline
            observation["phase"] = "forward"
        started = self._recovery_clock() if baseline is not None else None
        try:
            with _telemetry_phase(
                "forward",
                self._telemetry_signature(plan),
                dedup_signature=self._telemetry_plan_signature(plan),
                synchronized=torch.cuda.is_available() and self.device.type == "cuda",
            ):
                outputs = self._execute_flat_plan(plan)
                if torch.cuda.is_available() and self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
        except torch.cuda.OutOfMemoryError as exc:
            self.report_planner_oom(exc)
            raise _memory_error(
                context=context,
                message="CUDA OOM occurred despite the planner estimate",
                packed_tokens=plan.packed_tokens,
                logical_tokens=plan.logical_tokens,
                # Preserve the selected admission, including the whole rung's
                # budget for a split. Rechecking here observes failed state and
                # can enter collectives that successful peers never reach.
                check=check,
            ) from exc
        finished = self._recovery_clock() if baseline is not None else None
        seconds = None if started is None or finished is None else finished - started
        if baseline is not None:
            self._update_peak_memory_profile(
                plan, baseline, int(torch.cuda.memory_allocated(self.device))
            )
        if seconds is not None and plan.packed_tokens > 0:
            try:
                self._record_recovery_work(context, seconds)
            except Exception:
                self._recovery_state().invalid = True
        if observation is not None:
            observation["phase"] = "forward_and_caller"
        return outputs, baseline

    def _begin_planner_observation(
        self, plan: _AnyForwardPlan, check: _MemoryCheck
    ) -> None:
        reporter = getattr(self, "_planner_reporter", None)
        if reporter is None or reporter.threshold_pct is None:
            return
        self.finish_planner_observation()
        self._planner_observation_generation += 1
        if self._planner_active_observations:
            # Both the suspended caller and the newly entered forward share
            # allocator counters; neither interval may claim a completed peak.
            self._planner_overlap_generation = self._planner_observation_generation
        # A snapshot failure must still leave a durable minimal OOM report.
        observation = _PlannerObservation(
            {
                "predicted": check.estimated_required_bytes,
                "admission": check.estimated_required_bytes,
                "replay": lambda: {
                    "incomplete_reasons": ["planner_snapshot_unavailable"]
                },
                "baseline": None,
                "peak": 0,
                "phase": "forward",
                "comparable": False,
                "generation": self._planner_observation_generation,
                "window_open": True,
                "decision": check.decision,
            }
        )
        self._planner_observation = observation
        self._planner_active_observations[observation["generation"]] = observation
        self._fill_planner_snapshot(plan, check, observation)

    @property
    def _planner_observation(self) -> dict[str, Any] | None:
        variable = getattr(self, "_planner_observation_context", None)
        context = None if variable is None else variable.get()
        return (
            getattr(self, "_planner_unscoped_observation", None)
            if context is None
            else context.get("observation")
        )

    @_planner_observation.setter
    def _planner_observation(self, value: dict[str, Any] | None) -> None:
        variable = getattr(self, "_planner_observation_context", None)
        context = None if variable is None else variable.get()
        if context is None:
            self._planner_unscoped_observation = value
        else:
            context["observation"] = value

    @contextmanager
    def planner_observation_scope(self, context: dict[str, Any]) -> Iterator[None]:
        """Use one holder per execution, retaining it across async-generator steps.

        A scope changes only diagnostic ownership. It does not serialize model
        work or make the process-wide CUDA peak counter execution-local.
        """
        token = self._planner_observation_context.set(context)
        try:
            yield
        finally:
            self._planner_observation_context.reset(token)

    @staticmethod
    def _telemetry_plan_signature(plan: _AnyForwardPlan) -> dict[str, object]:
        return {
            "topology": plan.signature.topology,
            "planner_coefficients": plan.signature.planner_coefficients,
            "slot_group_count": plan.signature.slot_group_count,
            "request_mix": plan.signature.request_mix,
            "grad_enabled": plan.signature.grad_enabled,
            "grad_modes": plan.signature.grad_modes,
        }

    @classmethod
    def _telemetry_signature(cls, plan: _AnyForwardPlan) -> dict[str, object]:
        return {
            **cls._telemetry_plan_signature(plan),
            **cls._packing_fingerprints(plan),
            "request_count": plan.request_count,
            "packed_tokens": plan.packed_tokens,
            "logical_tokens": plan.logical_tokens,
            "group_packed_tokens": tuple(
                int(group.packed.tokens.numel()) for group in plan.groups
            ),
            "group_segment_counts": tuple(
                len(group.packed.segments) for group in plan.groups
            ),
        }

    @staticmethod
    def _packing_fingerprints(plan: _AnyForwardPlan) -> dict[str, object]:
        """Host metadata only: never copy/read tensor values or query CUDA.

        Geometry excludes content, checkpoint names and later CP kernel plans.
        Input hashes reuse canonical little-endian int64 row commitments; no
        additional token hashing is done, including for rejected candidates.
        Keep this high-cardinality evidence outside compile-plan deduplication.
        """

        def digest(value: object) -> str:
            return hashlib.sha256(
                json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
            ).hexdigest()

        split = isinstance(plan, _SplitForwardPlan)
        children = plan.subforwards if split else (plan,)
        mappings = (
            plan.request_indices if split else (tuple(range(plan.request_count)),)
        )
        rows: list[tuple[int, str] | None] = [None] * plan.request_count
        fingerprints = []
        for child, mapping in zip(children, mappings, strict=True):
            groups = []
            tp = child.signature.topology[1]
            for group in child.groups:
                length = int(group.packed.tokens.numel())
                groups.append(
                    (
                        group.request_indices,
                        group.grad_enabled,
                        length,
                        ((length + tp - 1) // tp) * tp,
                        tuple(
                            (
                                segment.sequence_indices,
                                segment.start,
                                segment.end,
                                segment.packed_start,
                                segment.group_id,
                                segment.parent_id,
                            )
                            for segment in group.packed.segments
                        ),
                    )
                )
                for index, row in zip(
                    group.request_indices, group.input_row_fingerprints, strict=False
                ):
                    rows[mapping[index]] = row
            fingerprints.append(
                digest(
                    (
                        "art.prefix-pack/v1",
                        child.signature.topology,
                        child.request_count,
                        groups,
                    )
                )
            )
        complete_rows = tuple(row for row in rows if row is not None)
        return {
            "packing_fingerprint_schema": "art.prefix-pack/v1",
            "packing_plan_sha256": digest(
                (
                    "art.prefix-pack-split/v1",
                    plan.request_count,
                    tuple(zip(mappings, fingerprints, strict=True)),
                )
            )
            if split
            else fingerprints[0],
            "subforward_packing_plan_sha256": tuple(fingerprints),
            "input_tokens_sha256": canonical_token_rows_fingerprint(complete_rows)
            if len(complete_rows) == plan.request_count
            else None,
        }

    def _execute_flat_plan(self, plan: _FlatForwardPlan) -> list[AnyForwardOutput]:
        if getattr(plan, "expert_groups", None) is not None:
            plan = replace(plan, groups=plan.expert_groups)
        outputs = [
            ForwardOutput(None, None, None, None, checkpoint, no_grad)
            for checkpoint, no_grad in plan.output_metadata
        ]
        self._validate_hybridep_topology()
        hybridep = (
            self._configure_hybridep(
                tuple(group.packed for group in plan.groups), topology=self._topology()
            )
            if plan.groups
            else None
        )
        try:
            wave_vision_embeds: dict[str, torch.Tensor] | None = None
            wave_images = [
                img
                for group in plan.groups
                for item in group.items
                for img in item.images
            ]
            if wave_images:
                sidecar = self._ensure_vision_sidecar()
                model_dtype = next(self.runtime.model[0].parameters()).dtype
                wave_vision_embeds = sidecar.encode_images(
                    wave_images,
                    device=self.device,
                    dtype=model_dtype,
                )
            for group_index, group in enumerate(plan.groups):
                from art.megatron.lora import use_lora_slot

                if hybridep is not None:
                    self._set_hybridep_rows(hybridep[0][group_index])
                with torch.set_grad_enabled(group.grad_enabled):
                    with use_lora_slot(group.slot_ref):
                        if wave_vision_embeds is not None:
                            prepared = self._prepare_packed_forward(
                                group.packed,
                                items=group.items,
                                vision_embeddings=wave_vision_embeds,
                            )
                        else:
                            prepared = self._prepare_packed_forward(group.packed)
                        from art.megatron.routed_experts import (
                            prepare_routes,
                            use_routes,
                        )

                        routes = None
                        if group.items and group.items[0].routed_experts is not None:
                            routes = prepare_routes(
                                group.items,
                                group.packed,
                                prepared,
                                self._routing_bindings,
                                self.device,
                                total_layers=self._num_route_layers(),
                            )
                        with use_routes(routes):
                            if self._expert_schedule is None:
                                item_outputs = self._forward_packed(
                                    group.items, prepared
                                )
                            else:
                                slot = (
                                    None
                                    if group.slot_ref is None
                                    else group.slot_ref.name
                                )
                                item_outputs = self._forward_packed(
                                    group.items, prepared, expert_slot=slot
                                )
                    if not group.request_indices:
                        # A dispatch-only row has no public output or caller loss.
                        del item_outputs
                        continue
                    item_outputs = [
                        replace(
                            output,
                            checkpoint=(
                                None if group.slot_ref is None else group.slot_ref.name
                            ),
                            no_grad=not group.grad_enabled,
                        )
                        for output in item_outputs
                    ]
                    item_outputs = self._track_slot_graph_outputs(
                        group.slot_ref, item_outputs
                    )
                for index, output in zip(
                    group.request_indices, item_outputs, strict=True
                ):
                    outputs[index] = output
        finally:
            if hybridep is not None:
                self._set_hybridep_rows(hybridep[1])
        return outputs

    def _forward_output_metadata(
        self,
        request: AnyForwardInput,
        *,
        checkpoint: AdapterSelection,
    ) -> tuple[str | None, bool]:
        selection = (
            request.checkpoint if request.checkpoint is not Unset else checkpoint
        )
        if selection is Unset:
            ref = self._slot_stack[-1] if self._slot_stack else self._default_slot_ref
            name = None if ref is None else ref.name
        else:
            name = cast(str | None, selection)
        enabled = (
            torch.is_grad_enabled() if request.no_grad is None else not request.no_grad
        )
        return name, not enabled

    def _hybridep_graphs(self) -> list[weakref.ReferenceType[torch.Tensor]]:
        graphs = getattr(self, "_pending_hybridep_graphs", None)
        if graphs is None:
            graphs = []
            self._pending_hybridep_graphs = graphs
        return graphs

    def _has_live_hybridep_graphs(self) -> bool:
        graphs = self._hybridep_graphs()
        graphs[:] = [marker for marker in graphs if marker() is not None]
        return bool(graphs)

    def _topology_key(self) -> tuple[int, int, int, int]:
        try:
            topology = self._topology()
            return cast(
                tuple[int, int, int, int],
                tuple(
                    int(getattr(topology, name)) for name in ("dp", "tp", "cp", "pp")
                ),
            )
        except (AssertionError, AttributeError, ImportError, RuntimeError, ValueError):
            return (1, 1, 1, 1)

    def _physical_tokens(self, packed_tokens: int) -> int:
        """Physical length of one packed group: padded to a multiple of TP.

        Execution pads every group independently (``_pad_packed_batch``), so
        admission, the cheap bounds and the memory profile all count tokens
        the same way; the omission would otherwise grow with the number of
        groups, not stay below TP.
        """

        multiple = max(1, self._topology_key()[1])
        return packed_tokens + (-packed_tokens % multiple)

    @contextmanager
    def _cache_recovery_episode(
        self, *, error: BaseException | None = None, sync_across_dp: bool = False
    ) -> Iterator[tuple[object, float | None]]:
        state = None
        started = None
        owner = None
        primary = error
        try:
            try:
                state = self._recovery_state()
                started = self._recovery_clock()
                owner = object()
                with state.lock:
                    if state.owner is None:
                        state.owner = owner
            except BaseException:
                # A saved forward failure must still reach the WORLD status
                # vote. Unknown accounting cost cannot enable later recovery.
                if state is None:
                    state = getattr(self, "_cache_recovery_state", None)
                    if state is None:
                        state = self._cache_recovery_state = _CacheRecoveryState()
                state.invalid = True
                if error is None:
                    raise
            yield owner, started
        except BaseException as exc:
            primary = exc
            raise
        finally:
            if state is not None:
                # Includes control, release, resample and repeated search; no idle.
                try:
                    finished = self._recovery_clock()
                    elapsed = (
                        None
                        if started is None or finished is None
                        else finished - started
                    )
                    with state.lock:
                        if (
                            elapsed is None
                            or not math.isfinite(elapsed)
                            or elapsed <= 0
                            or not math.isfinite(state.cost + elapsed)
                        ):
                            state.invalid = True
                        else:
                            state.cost += elapsed
                            state.high = max(state.high, elapsed)
                            if sync_across_dp:
                                state.world_cost += elapsed
                                state.world_high = max(state.world_high, elapsed)
                            else:
                                state.local_cost += elapsed
                                state.local_high = max(state.local_high, elapsed)
                            state.recorded_cost += elapsed
                            state.recorded_high = max(state.recorded_high, elapsed)
                        _planner_evidence.record(
                            self,
                            "recovery",
                            "accounted",
                            elapsed_seconds=elapsed,
                            local_cumulative_seconds=state.cost,
                            local_forward_work_seconds=state.work,
                            local_high_seconds=state.high,
                            invalid=state.invalid,
                        )
                except Exception:
                    state.invalid = True
                except BaseException as exc:
                    state.invalid = True
                    if primary is None:
                        primary = exc
                        raise
                finally:
                    try:
                        with state.lock:
                            if state.owner is owner:
                                state.owner = None
                    except Exception:
                        state.invalid = True
                    except BaseException:
                        state.invalid = True
                        if primary is None:
                            raise

    def _recovery_clock(self) -> float | None:
        try:
            value = time.perf_counter()
            if type(value) is float and math.isfinite(value):
                return value
        except Exception:
            pass
        self._recovery_state().invalid = True
        return None

    def _record_recovery_work(self, context: str, seconds: float) -> None:
        if context not in ("forward_micro_batches", "dp_rank_forward"):
            return
        state = self._recovery_state()
        try:
            with state.lock:
                if (
                    not math.isfinite(seconds)
                    or seconds < 0
                    or not math.isfinite(state.work + seconds)
                ):
                    state.invalid = True
                else:
                    state.work += seconds
        except Exception:
            state.invalid = True

    def _recovery_state(self) -> _CacheRecoveryState:
        state = getattr(self, "_cache_recovery_state", None)
        if state is None:
            state = self._cache_recovery_state = _CacheRecoveryState()
        return state

    def _backward_work(self) -> BackwardWork | None:
        state = None
        started = None
        primary = False
        try:
            state = self._recovery_state()
            started = time.perf_counter_ns()
            with state.lock:
                if state.backward is None and not state.invalid:
                    state.backward = BackwardWork(state.lock, self.device)
                return state.backward
        except BaseException as exc:
            # Unknown accounting cost must never become free recovery budget,
            # including a failure before state lookup returned.
            if state is None:
                state = getattr(self, "_cache_recovery_state", None)
                if state is None:
                    state = self._cache_recovery_state = _CacheRecoveryState()
            state.invalid = True
            if isinstance(exc, Exception):
                return None
            primary = True
            raise
        finally:
            if state is not None and state.backward is not None:
                # Includes lazy setup and lock wait; constructor overlap is an
                # intentional conservative charge, not an exact subtraction.
                state.backward._charge(started, primary=primary)

    def _recovery_reduce(
        self,
        values: list[float],
        *,
        op: Literal["MAX", "MIN", "SUM"],
        sync_across_dp: bool,
    ) -> list[float]:
        if not (dist.is_available() and dist.is_initialized()):
            return values
        tensor = torch.tensor(
            values,
            device=self._forward_collective_device() if sync_across_dp else self.device,
            dtype=torch.float64,
        )
        dist.all_reduce(
            tensor,
            op=getattr(dist.ReduceOp, op),
            group=getattr(self, "_forward_replica_group", None)
            if sync_across_dp
            else self._forward_memory_group(),
        )
        return [float(value) for value in tensor.tolist()]

    @staticmethod
    def _memory_error_with_reduction_note(
        error: BaseException, exchange_error: BaseException | None
    ) -> BaseException:
        # Raise outside the exchange handler to preserve the local error's chain.
        # A secondary poisoned-communicator failure is diagnostic, not the primary.
        if exchange_error is not None and exchange_error is not error:
            try:
                BaseException.add_note(
                    error,
                    "Secondary memory reduction failure:\n"
                    + "".join(traceback.format_exception(exchange_error)),
                )
            except BaseException:
                # Exception rendering must never replace the original failure.
                pass
        return error

    def _try_cache_recovery(
        self,
        check: _MemoryCheck | None,
        *,
        sync_across_dp: bool,
        owner: object,
        started: float | None,
        handoff_grad: bool = False,
    ) -> bool:
        state = self._recovery_state()
        backward = self._backward_work()
        if backward is not None:
            backward.harvest()
        now = self._recovery_clock()
        elapsed = None if now is None or started is None else now - started
        group_invalid = False
        local_group_size = 1
        world_group_size = 1
        dist_mod = globals().get("dist")
        if (
            dist_mod is not None
            and dist_mod.is_available()
            and dist_mod.is_initialized()
        ):
            get_world_size = getattr(dist_mod, "get_world_size", None)
            if callable(get_world_size):
                try:
                    local_group = self._forward_memory_group()
                    local_group_size = int(
                        get_world_size(local_group)
                        if local_group is not None
                        else get_world_size()
                    )
                    if sync_across_dp:
                        world_group = getattr(self, "_forward_replica_group", None)
                        world_group_size = int(
                            get_world_size(world_group)
                            if world_group is not None
                            else get_world_size()
                        )
                    else:
                        world_group_size = local_group_size
                    if local_group_size < 1 or world_group_size < local_group_size:
                        group_invalid = True
                except Exception:
                    group_invalid = True
        with state.lock:
            invalid = (
                state.invalid
                or group_invalid
                or (backward is not None and backward.invalid)
                or state.owner is not owner
                or elapsed is None
                or not math.isfinite(elapsed)
                or elapsed < 0
            )
            projected = state.cost if elapsed is None else state.cost + elapsed
            # B survives forward rollback. O deliberately includes observer spans
            # also covered by recovery; reductions retain the original topology.
            work = state.work + (0.0 if backward is None else backward.work_ns / 1e9)
            observer_cost = 0.0 if backward is None else backward.cost_ns / 1e9
            accounted_cost = projected + observer_cost
            # Normalize synchronized collective episodes by their participating
            # group size before SUM so parallel ranks do not multiply the same
            # wall-clock barrier pause by world_size (e.g. 8x on CP=8), while
            # disjoint DP-local episodes still sum across DP replicas.
            if local_group_size == 1 and world_group_size == 1:
                cost_share = accounted_cost
                high_share = state.high
            else:
                manual_cost = max(0.0, state.cost - state.recorded_cost)
                elapsed_val = 0.0 if elapsed is None else elapsed
                if sync_across_dp:
                    cost_share = (
                        state.world_cost / world_group_size
                        + state.local_cost / local_group_size
                        + manual_cost
                        + (elapsed_val + observer_cost) / world_group_size
                    )
                    high_share = (
                        max(
                            state.world_high / world_group_size,
                            state.local_high / local_group_size,
                        )
                        if state.high == state.recorded_high
                        else state.high
                    )
                else:
                    cost_share = (
                        state.world_cost
                        + state.local_cost
                        + elapsed_val
                        + observer_cost
                    ) / local_group_size + manual_cost
                    high_share = (
                        max(state.world_high, state.local_high) / local_group_size
                        if state.high == state.recorded_high
                        else state.high
                    )
            invalid |= any(
                not math.isfinite(value) or value < 0
                for value in (
                    projected,
                    state.work,
                    work,
                    state.high,
                    projected + state.high,
                    accounted_cost + state.high,
                    cost_share,
                    high_share,
                    cost_share + high_share,
                )
            )
            local_cost = [0.0, 0.0] if invalid else [cost_share, high_share]
        # SUM of scope-normalized shares measures wall-clock seconds for shared
        # episodes while still summing disjoint DP-local episodes across ranks.
        costs = self._recovery_reduce(
            local_cost, op="SUM", sync_across_dp=sync_across_dp
        )
        invalid |= any(not math.isfinite(value) for value in (*costs, sum(costs)))
        values = self._recovery_reduce(
            [
                float(check.estimated_required_bytes) if check is not None else 0.0,
                0.0 if invalid else work,
                float(state.first_consumed),
                float(invalid),
            ],
            op="MAX",
            sync_across_dp=sync_across_dp,
        )
        required = int(values[0])
        state.first_consumed = bool(values[2])
        state.invalid |= bool(values[3])
        _planner_evidence.record(
            self,
            "recovery",
            "budget_observed",
            local_projected_seconds=accounted_cost,
            local_high_seconds=state.high,
            local_work_seconds=work,
            local_recovery_seconds=projected,
            local_forward_work_seconds=state.work,
            reduced_cost_seconds=costs[0],
            reduced_high_seconds=costs[1],
            reduced_work_seconds=values[1],
            required_bytes=required,
            first_consumed=state.first_consumed,
            budget_fraction=0.05,
            invalid=state.invalid,
        )
        if state.invalid:
            _planner_evidence.record(
                self, "recovery", "skipped", reason="invalid_budget_or_owner"
            )
            return False
        error: BaseException | None = None
        needed = False
        cap_blocks = False
        try:
            available = self._available_memory_bytes() if check is not None else 0
            if (
                (available < required if check is not None else handoff_grad)
                and self.device.type == "cuda"
                and torch.cuda.is_available()
                and torch.cuda.get_allocator_backend() == "native"
            ):
                free, total = torch.cuda.mem_get_info(self.device)
                needed = int(free) < required + int(total * _MEMORY_RESERVE_FRACTION)
                if check is None:
                    needed &= int(torch.cuda.memory_reserved(self.device)) > int(
                        torch.cuda.memory_allocated(self.device)
                    )
                elif os.environ.get(_TEST_HOOKS_ENV) == "1":
                    limit = os.environ.get(_TEST_MEMORY_LIMIT_ENV)
                    if limit:
                        cap_blocks = required > max(
                            0,
                            int(limit) - int(torch.cuda.memory_allocated(self.device)),
                        )
        except BaseException as exc:
            error, available = exc, -1
        exchange_error: BaseException | None = None
        try:
            sampled = self._recovery_reduce(
                [
                    float(available),
                    -float(needed),
                    float(not cap_blocks),
                    float(not state.invalid),
                ],
                op="MIN",
                sync_across_dp=sync_across_dp,
            )
        except BaseException as exc:
            if error is None:
                raise
            exchange_error = exc
        if error is not None:
            _planner_evidence.record(
                self, "recovery", "failed", reason="sampling_or_reduction"
            )
            raise self._memory_error_with_reduction_note(error, exchange_error)
        if sampled[0] < 0:
            raise RuntimeError("Memory recovery sampling failed on another rank")
        state.invalid |= not bool(sampled[3])
        _planner_evidence.record(
            self,
            "recovery",
            "sampled",
            local_available_bytes=available if check is not None else None,
            reduced_available_bytes=sampled[0] if check is not None else None,
            local_needed=needed,
            any_needed=bool(-sampled[1]),
            local_cap_blocks=cap_blocks,
            cap_permits=bool(sampled[2]),
            invalid=state.invalid,
        )
        if check is not None and required <= sampled[0]:
            _planner_evidence.record(
                self, "recovery", "skipped", reason="fresh_sample_fits"
            )
            return True
        if sampled[1] == 0 or sampled[2] == 0 or state.invalid:
            _planner_evidence.record(
                self, "recovery", "skipped", reason="native_recovery_not_permitted"
            )
            return False
        if state.first_consumed and not (
            costs[1] > 0 and sum(costs) <= 0.05 * values[1]
        ):
            _planner_evidence.record(
                self, "recovery", "refused", reason="recovery_budget"
            )
            return False
        # Every peer enters this block. Only locally deficient native ranks call
        # the process-wide allocator operation. Test-only caps cannot trigger it.
        state.first_consumed = True
        attempted = False
        before_available = available
        try:
            if needed:
                # The control exchange can change allocator state. Check the
                # physical condition again immediately before the sole call.
                free, total = torch.cuda.mem_get_info(self.device)
                if int(free) < required + int(total * _MEMORY_RESERVE_FRACTION):
                    if check is not None:
                        attempted = True
                        _planner_evidence.record(
                            self,
                            "cache_release",
                            "attempted",
                            physical_free_bytes=int(free),
                            physical_total_bytes=int(total),
                            required_bytes=required,
                            reserve_bytes=int(total * _MEMORY_RESERVE_FRACTION),
                        )
                        torch.cuda.empty_cache()
                        _planner_evidence.record(self, "cache_release", "completed")
                    else:
                        allocated = int(torch.cuda.memory_allocated(self.device))
                        reserved = int(torch.cuda.memory_reserved(self.device))
                        if reserved > allocated:
                            # A soft trigger, not calibrated library demand. The
                            # native release affects unused caches process-wide.
                            evidence = dict(
                                device=str(self.device),
                                reserve_trigger_bytes=int(
                                    total * _MEMORY_RESERVE_FRACTION
                                ),
                                physical_free_before_bytes=int(free),
                                allocated_bytes=allocated,
                                reserved_before_bytes=reserved,
                            )
                            with _telemetry_phase(
                                "gradient_handoff_cache_release", evidence
                            ):
                                attempted = True
                                with torch.cuda.device(self.device):
                                    torch.cuda.empty_cache()
                                evidence["physical_free_after_bytes"] = int(
                                    torch.cuda.mem_get_info(self.device)[0]
                                )
                                evidence["reserved_after_bytes"] = int(
                                    torch.cuda.memory_reserved(self.device)
                                )
            available = self._available_memory_bytes() if check is not None else 0
        except BaseException as exc:
            error, available = exc, -1
        exchange_error: BaseException | None = None
        try:
            sampled = self._recovery_reduce(
                [float(available), -float(attempted)],
                op="MIN",
                sync_across_dp=sync_across_dp,
            )
        except BaseException as exc:
            if error is None:
                raise
            exchange_error = exc
        else:
            state.first_consumed |= bool(sampled[1])
        if error is not None:
            _planner_evidence.record(
                self,
                "recovery",
                "failed",
                reason="release_or_resample",
                attempted=attempted,
            )
            raise self._memory_error_with_reduction_note(error, exchange_error)
        if sampled[0] < 0:
            raise RuntimeError("Memory recovery failed on another rank")
        # Admission rebuilds pure search caches even when the sample decreased.
        # Handoff ignores this return: denied/insufficient recovery still yields
        # the completed outputs, with no claim that backward will fit.
        _planner_evidence.record(
            self,
            "recovery",
            "completed",
            attempted=attempted,
            local_before_available_bytes=before_available
            if check is not None
            else None,
            local_after_available_bytes=available if check is not None else None,
            observed_available_delta_bytes=(
                available - before_available if check is not None else None
            ),
            reduced_available_bytes=sampled[0] if check is not None else None,
        )
        return True

    def _one_layer_recompute(self) -> bool:
        """ART's default full/uniform/1 recompute, which Megatron runs in training.

        Forward keeps only layer inputs and backward recomputes one layer at a
        time. Megatron checks the decoder's own mode and config, and eval mode
        skips recompute even with gradients enabled, so read both live.
        """
        recorded = self.__dict__.get("_recorded_one_layer_recompute")
        if recorded is not None:
            return recorded  # Planner-report replay has no live model.
        target = ("full", "uniform", 1)
        names = ("recompute_granularity", "recompute_method", "recompute_num_layers")

        def active(chunk: torch.nn.Module) -> bool:
            try:
                decoder = _language_model(chunk).decoder
                config = decoder.config
            except (AttributeError, RuntimeError):
                # No decoder config (stub or non-GPT chunk): stored settings,
                # and every module must be training.
                stored = tuple(getattr(self, "_" + name) for name in names)
                return stored == target and all(m.training for m in chunk.modules())
            settings = tuple(getattr(config, name, None) for name in names)
            return settings == target and decoder.training is True

        return all(active(chunk) for chunk in self.runtime.model)

    def _all_ranks_true(self, local: bool) -> bool:
        if not (dist.is_available() and dist.is_initialized()):
            return local
        value = torch.tensor(
            int(local),
            device=self._forward_collective_device(),
            dtype=torch.int32,
        )
        dist.all_reduce(
            value,
            op=dist.ReduceOp.MIN,
            group=getattr(self, "_forward_replica_group", None),
        )
        return bool(value.item())

    def _num_route_layers(self) -> int:
        # Looped models index replay by logical visits, even on partial PP stages.
        provider = self.runtime.provider
        return int(
            getattr(provider, "art_num_route_layers", None) or provider.num_layers
        )

    def _forward_item(self, request: AnyForwardInput) -> _ForwardItem:
        if request.top_k is not None:
            _validate_top_k(request.top_k, _language_model(self.runtime.model[0]))
        input_ids = request.input_tokens.reshape(-1).to(dtype=torch.long)
        if int(input_ids.numel()) == 0:
            raise ValueError("input_tokens must not be empty")
        labels = None
        if request.target_tokens is not None:
            labels = request.target_tokens.to(dtype=torch.long)
            if int(labels.numel()) == 0:
                raise ValueError("target_tokens must not be empty")
            input_shape = tuple(request.input_tokens.shape)
            if tuple(labels.shape) == input_shape:
                labels = labels.reshape(-1)
            elif (
                labels.ndim > request.input_tokens.ndim
                and tuple(labels.shape[: request.input_tokens.ndim]) == input_shape
            ):
                labels = labels.reshape(
                    int(input_ids.numel()), *labels.shape[request.input_tokens.ndim :]
                )
            elif labels.ndim < 1 or int(labels.shape[0]) != int(input_ids.numel()):
                raise ValueError(
                    "target_tokens must match input_tokens or add trailing target "
                    f"dimensions: input_tokens={input_shape} "
                    f"target_tokens={tuple(labels.shape)}"
                )
        routes = request.routed_experts
        if routes is not None:
            from art.megatron.routed_experts import (
                route_prefix_cache_lookup,
                router_bindings,
                validate_routes,
            )

            if not hasattr(self, "_routing_bindings"):
                self._routing_bindings = router_bindings(self.runtime.model)
            prefix_cache = getattr(self, "_route_prefix_cache", None)
            prefix_key = None
            toks_np = None
            ref_prefix = None
            if prefix_cache is not None:
                prefix_key, toks_np, ref_prefix = route_prefix_cache_lookup(
                    prefix_cache,
                    input_ids=input_ids,
                    routes=routes,
                    bindings_id=id(self._routing_bindings),
                )
            validate_kwargs = (
                {"reference_prefix": ref_prefix} if ref_prefix is not None else {}
            )
            routes = validate_routes(
                routes,
                int(input_ids.numel()),
                self._num_route_layers(),
                self._routing_bindings,
                **validate_kwargs,
            )
            if (
                prefix_cache is not None
                and prefix_key is not None
                and toks_np is not None
            ):
                existing = prefix_cache.get(prefix_key)
                if existing is None or len(toks_np) > len(existing[0]):
                    prefix_cache[prefix_key] = (toks_np, routes)
        images = (
            validate_sequence_images(request.images, int(input_ids.numel()))
            if request.images
            else ()
        )
        return _ForwardItem(
            request=request,
            input_ids=input_ids,
            labels=labels,
            routed_experts=routes,
            images=images,
        )

    def _forward_packed(
        self,
        items: Sequence[_ForwardItem],
        prepared: _PreparedPackedForward,
        *,
        expert_slot: str | None = None,
    ) -> list[AnyForwardOutput]:
        hidden = self._decoder_hidden(prepared)
        if self._expert_schedule is not None:
            hidden = self._expert_schedule.capture(hidden, expert_slot)
        hidden_by_row = self._gather_sequence_parallel_hidden(hidden)
        group = prepared.context_parallel_group
        if group is None:
            return self._project_head(items, prepared, hidden_by_row)

        global_positions_by_item = getattr(prepared, "global_positions_by_item", None)
        token_uids = getattr(prepared, "token_uids", None)
        packed_token_count = int(getattr(prepared, "packed_token_count", 0))
        cp_target_sink: list[tuple[torch.Tensor, _DeduplicatedTargets]] | None = None
        if (
            global_positions_by_item is not None
            and token_uids is not None
            and packed_token_count > 0
            and _has_shared_labelled_positions(
                global_positions_by_item, items, packed_token_count
            )
        ):
            cp_target_sink = []
            self._cp_target_bundle_sink = cp_target_sink
        try:
            outputs = self._project_head(items, prepared, hidden_by_row)
        finally:
            self._cp_target_bundle_sink = None

        cp_target_bundle = cp_target_sink[0] if cp_target_sink else None
        tensors: list[torch.Tensor] = []
        if cp_target_bundle is not None:
            tensors.append(cp_target_bundle[0])
        for output in outputs:
            for tensor in (
                output.target_logprobs,
                output.logits,
                output.hidden_states,
                None if output.top_k is None else output.top_k.logprobs,
                None if output.top_k is None else output.top_k.tokens,
            ):
                if tensor is not None:
                    tensors.append(tensor)
        grad_flags = [False for _ in tensors]
        if torch.is_grad_enabled() and tensors:
            flags = torch.tensor(
                [
                    tensor.is_floating_point()
                    and (tensor.requires_grad or hidden_by_row.requires_grad)
                    for tensor in tensors
                ],
                device=hidden_by_row.device,
                dtype=torch.int32,
            )
            dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=group)
            grad_flags = flags.tolist()
        needs_grad = iter(grad_flags)

        gathered_target_logprobs: list[torch.Tensor | None] | None = None
        if cp_target_bundle is not None:
            local_unique_logprobs, dedup = cp_target_bundle
            assert dedup.local_to_global is not None
            if next(needs_grad) and not local_unique_logprobs.requires_grad:
                # Empty shards must still enter decoder backward collectives.
                # A frozen decoder with a trainable head only needs a leaf.
                local_unique_logprobs = (
                    local_unique_logprobs + hidden_by_row.reshape(-1)[:1].sum() * 0.0
                )
                local_unique_logprobs.requires_grad_(True)
            global_unique_logprobs = cast(
                torch.Tensor,
                _GatherContextParallelRows.apply(
                    local_unique_logprobs,
                    dedup.local_to_global,
                    dedup.table_size,
                    group,
                ),
            )
            gathered_target_logprobs = [None for _ in items]
            _scatter_deduplicated_logprobs(
                global_unique_logprobs,
                dedup,
                gathered_target_logprobs,
                device=hidden_by_row.device,
            )
            gathered_target_logprobs, _ = _anchor_disconnected_outputs(
                gathered_target_logprobs,
                [],
                hidden_by_row,
            )
            if not any(
                output.logits is not None
                or output.hidden_states is not None
                or output.top_k is not None
                for output in outputs
            ):
                return [
                    replace(output, target_logprobs=gathered_target_logprobs[index])
                    for index, output in enumerate(outputs)
                ]

        def gather(
            tensor: torch.Tensor | None, positions: torch.Tensor, length: int
        ) -> torch.Tensor | None:
            if tensor is None:
                return None
            if next(needs_grad) and not tensor.requires_grad:
                # Empty shards must still enter decoder backward collectives.
                # A frozen decoder with a trainable head only needs a leaf.
                tensor = tensor + hidden_by_row.reshape(-1)[:1].sum() * 0.0
                tensor.requires_grad_(True)
            return _GatherContextParallelRows.apply(tensor, positions, length, group)

        for index, (item, output, source_positions) in enumerate(
            zip(items, outputs, prepared.source_positions_by_item, strict=True)
        ):
            if (
                output.target_logprobs is None
                and output.logits is None
                and output.hidden_states is None
                and output.top_k is None
            ):
                if gathered_target_logprobs is not None:
                    outputs[index] = replace(
                        output,
                        target_logprobs=gathered_target_logprobs[index],
                    )
                continue
            positions = source_positions.to(device=hidden_by_row.device)
            length = int(item.input_ids.numel())
            outputs[index] = replace(
                output,
                target_logprobs=(
                    gathered_target_logprobs[index]
                    if gathered_target_logprobs is not None
                    else gather(output.target_logprobs, positions, length)
                ),
                logits=gather(output.logits, positions, length),
                hidden_states=gather(output.hidden_states, positions, length),
                top_k=(
                    TopK(
                        cast(
                            torch.Tensor,
                            gather(output.top_k.logprobs, positions, length),
                        ),
                        cast(
                            torch.Tensor,
                            gather(output.top_k.tokens, positions, length),
                        ),
                    )
                    if output.top_k is not None
                    else None
                ),
            )
        return outputs

    def _decoder_hidden(
        self,
        prepared: _PreparedPackedForward,
    ) -> torch.Tensor:
        from art.megatron.train import _placeholder_attention_mask

        handler = self.runtime.model_support_handler
        model = _language_model(self.runtime.model[0])
        attention_mask = _placeholder_attention_mask(self.device)
        forward_kwargs = handler.get_forward_kwargs(
            self.runtime.model[0],
            attention_bias=prepared.attention_state,
        )
        extra_block_kwargs = cast(
            dict[str, object] | None,
            forward_kwargs.pop("extra_block_kwargs", None),
        )
        decoder_attention_mask = forward_kwargs.get("attention_mask", attention_mask)
        decoder_packed_seq_params = forward_kwargs.get(
            "packed_seq_params", prepared.packed_seq_params
        )
        if not hasattr(model, "_preprocess"):
            if getattr(model, "rotary_pos_emb", None) is not None:
                raise NotImplementedError(
                    f"{type(model).__name__} defines rotary_pos_emb without "
                    "_preprocess(); RoPE HybridModel forward is not supported "
                    "in _decoder_hidden"
                )
            embed_pos = (
                prepared.position_ids
                if getattr(
                    getattr(model, "embedding", None), "add_position_embedding", False
                )
                else None
            )
            decoder_input = (
                model.embedding(
                    input_ids=prepared.tokens,
                    position_ids=embed_pos,
                )
                if getattr(model, "pre_process", True)
                else None
            )
            if prepared.vision_scatter is not None and decoder_input is not None:
                scatter = prepared.vision_scatter
                if int(scatter.dst_rows.numel()) > 0:
                    vision_rows = (
                        scatter.packed_embeddings.index_select(0, scatter.src_rows)
                        .to(dtype=decoder_input.dtype)
                        .unsqueeze(1)
                    )
                    decoder_input = decoder_input.index_copy(
                        0, scatter.dst_rows, vision_rows
                    )
            if (
                decoder_input is not None
                and torch.is_grad_enabled()
                and decoder_input.is_leaf
                and not decoder_input.requires_grad
            ):
                decoder_input.requires_grad_(True)
            return cast(
                torch.Tensor,
                model.decoder(
                    hidden_states=decoder_input,
                    attention_mask=decoder_attention_mask,
                    rotary_pos_emb=None,
                    packed_seq_params=decoder_packed_seq_params,
                    **(extra_block_kwargs or {}),
                ),
            )
        if prepared.vision_scatter is not None:
            embed_pos = (
                prepared.position_ids
                if getattr(
                    getattr(model, "embedding", None), "add_position_embedding", False
                )
                else None
            )
            decoder_input_override = model.embedding(
                input_ids=prepared.tokens,
                position_ids=embed_pos,
            )
            scatter = prepared.vision_scatter
            if int(scatter.dst_rows.numel()) > 0:
                vision_rows = (
                    scatter.packed_embeddings.index_select(0, scatter.src_rows)
                    .to(dtype=decoder_input_override.dtype)
                    .unsqueeze(1)
                )
                decoder_input_override = decoder_input_override.index_copy(
                    0, scatter.dst_rows, vision_rows
                )
            if (
                torch.is_grad_enabled()
                and decoder_input_override.is_leaf
                and not decoder_input_override.requires_grad
            ):
                decoder_input_override.requires_grad_(True)
            preprocessed = model._preprocess(
                input_ids=prepared.tokens,
                position_ids=prepared.position_ids,
                decoder_input=decoder_input_override,
                packed_seq_params=cast("PackedSeqParams", prepared.packed_seq_params),
            )
        else:
            preprocessed = model._preprocess(
                input_ids=prepared.tokens,
                position_ids=prepared.position_ids,
                packed_seq_params=cast("PackedSeqParams", prepared.packed_seq_params),
            )
        (
            decoder_input,
            rotary_pos_emb,
            rotary_pos_cos,
            rotary_pos_sin,
            sequence_len_offset,
            padding_mask,
        ) = preprocessed[:6]
        rotary_pos_cos_sin = preprocessed[6] if len(preprocessed) == 7 else None
        return cast(
            torch.Tensor,
            model.decoder(
                hidden_states=decoder_input,
                attention_mask=decoder_attention_mask,
                rotary_pos_emb=rotary_pos_emb,
                rotary_pos_cos=rotary_pos_cos,
                rotary_pos_sin=rotary_pos_sin,
                rotary_pos_cos_sin=rotary_pos_cos_sin,
                packed_seq_params=decoder_packed_seq_params,
                sequence_len_offset=sequence_len_offset,
                padding_mask=padding_mask,
                **(extra_block_kwargs or {}),
            ),
        )

    def _project_head(
        self,
        items: Sequence[_ForwardItem],
        prepared: _PreparedPackedForward,
        hidden_by_row: torch.Tensor,
    ) -> list[AnyForwardOutput]:
        model = _language_model(self.runtime.model[0])
        output_weight = (
            model.shared_embedding_or_output_weight()
            if bool(model.share_embeddings_and_output_weights)
            else None
        )
        device = hidden_by_row.device
        target_logprobs: list[torch.Tensor | None] = [None for _ in items]
        logits: list[torch.Tensor | None] = [None for _ in items]
        top_k: list[TopK | None] = [None for _ in items]

        cp_sink = getattr(self, "_cp_target_bundle_sink", None)
        dedup_result: tuple[torch.Tensor, _DeduplicatedTargets] | None = None
        if cp_sink is not None:
            global_positions_by_item = cast(
                Sequence[torch.Tensor],
                getattr(prepared, "global_positions_by_item"),
            )
            token_uids = cast(torch.Tensor, getattr(prepared, "token_uids"))
            packed_token_count = int(getattr(prepared, "packed_token_count"))
            extra_local = [
                prepared.positions_by_item[index].to(device=device)
                for index, item in enumerate(items)
                if item.request.logits or item.request.top_k is not None
            ]
            extra_global = [
                global_positions_by_item[index]
                for index, item in enumerate(items)
                if item.request.logits or item.request.top_k is not None
            ]
            dedup_result = _build_deduplicated_targets(
                positions_by_item=global_positions_by_item,
                labels_by_item=[item.labels for item in items],
                device=device,
                extra_local_positions=extra_local,
                local_token_uids=token_uids,
                packed_token_count=packed_token_count,
                extra_global_positions=extra_global,
            )
        elif _has_shared_labelled_positions(
            prepared.positions_by_item,
            items,
            int(getattr(prepared, "packed_token_count", 0)),
        ):
            local_labels = [
                _select_item_labels(item.labels, source_positions)
                if item.labels is not None
                else None
                for item, source_positions in zip(
                    items, prepared.source_positions_by_item, strict=True
                )
            ]
            extra_local = [
                prepared.positions_by_item[index].to(device=device)
                for index, item in enumerate(items)
                if item.request.logits or item.request.top_k is not None
            ]
            dedup_result = _build_deduplicated_targets(
                positions_by_item=prepared.positions_by_item,
                labels_by_item=local_labels,
                device=device,
                extra_local_positions=extra_local,
            )

        if dedup_result is not None:
            row_tensor, dedup = dedup_result
            any_logits = False
            any_topk = False
            for index, (item, positions_cpu) in enumerate(
                zip(items, prepared.positions_by_item, strict=True)
            ):
                if item.request.logits:
                    any_logits = True
                    logits[index] = torch.empty(
                        (int(positions_cpu.numel()), _padded_vocab_size(model)),
                        device=device,
                        dtype=hidden_by_row.dtype,
                    )
                if item.request.top_k is not None:
                    any_topk = True
                    shape = (int(positions_cpu.numel()), item.request.top_k)
                    top_k[index] = TopK(
                        logprobs=torch.empty(shape, device=device, dtype=torch.float32),
                        tokens=torch.empty(shape, device=device, dtype=torch.long),
                    )
            local_unique_logprobs = torch.empty(0, device=device, dtype=torch.float32)
            if int(row_tensor.numel()):
                num_chunks = (
                    int(row_tensor.numel()) + _HEAD_CHUNK_TOKENS - 1
                ) // _HEAD_CHUNK_TOKENS
                if any_logits or any_topk:
                    rows_cpu = row_tensor.detach().cpu()
                    cpu_matches_opt: tuple[_RowMatch | None, ...] = tuple(
                        _row_match(
                            positions.cpu(),
                            rows_cpu,
                            chunk_tokens=_HEAD_CHUNK_TOKENS,
                        )
                        if item.request.logits or item.request.top_k is not None
                        else None
                        for item, positions in zip(
                            items, prepared.positions_by_item, strict=True
                        )
                    )
                    local_row_matches_opt: tuple[_RowMatch | None, ...] = tuple(
                        (match[0].to(device), match[1].to(device), match[2])
                        if match is not None
                        else None
                        for match in cpu_matches_opt
                    )
                    logit_rows_cpu = torch.cat(
                        tuple(
                            match[1]
                            for item, match in zip(items, cpu_matches_opt, strict=True)
                            if item.request.logits and match is not None
                        )
                        or (torch.empty(0, dtype=torch.long),)
                    ).unique(sorted=True)
                    logit_rows = logit_rows_cpu.to(device)
                    logit_bounds = _chunk_boundaries(
                        logit_rows_cpu,
                        end=int(row_tensor.numel()),
                        chunk_tokens=_HEAD_CHUNK_TOKENS,
                    )
                else:
                    local_row_matches_opt = (None,) * len(items)
                    logit_rows = torch.empty(0, dtype=torch.long, device=device)
                    logit_bounds = (0,) * (num_chunks + 1)
                projected_unique = self._project_vocab_parallel(
                    items,
                    hidden_by_row,
                    row_tensor,
                    row_matches=local_row_matches_opt,
                    distinct_rows=(),
                    logit_rows=logit_rows,
                    logit_bounds=logit_bounds,
                    output_weight=output_weight,
                    target_logprobs=target_logprobs,
                    top_k=top_k,
                    logits=logits,
                    label_rows=[None for _ in items],
                    dedup_targets=dedup,
                )
                if projected_unique is not None:
                    local_unique_logprobs = projected_unique
            if cp_sink is not None:
                cp_sink.append((local_unique_logprobs, dedup))
            else:
                _scatter_deduplicated_logprobs(
                    local_unique_logprobs,
                    dedup,
                    target_logprobs,
                    device=device,
                )
            target_logprobs, top_k = _anchor_disconnected_outputs(
                target_logprobs,
                top_k,
                hidden_by_row,
            )
            return [
                ForwardOutput(
                    target_logprobs=target_logprobs[index],
                    top_k=top_k[index],
                    logits=logits[index],
                    hidden_states=(
                        _select_positions(hidden_by_row, positions)
                        if item.request.hidden_states
                        else None
                    ),
                )
                for index, (item, positions) in enumerate(
                    zip(items, prepared.positions_by_item, strict=True)
                )
            ]

        label_rows: list[torch.Tensor | None] = [None for _ in items]
        projected_rows: list[torch.Tensor] = []

        for index, (item, positions_cpu) in enumerate(
            zip(items, prepared.positions_by_item, strict=True)
        ):
            positions = positions_cpu.to(device=device)
            if item.request.logits or item.request.top_k is not None:
                projected_rows.append(positions)
            if item.labels is not None:
                source_positions = prepared.source_positions_by_item[index].to(device)
                labels = item.labels.to(device=device).index_select(0, source_positions)
                label_rows[index] = labels
                target_logprobs[index] = torch.zeros(
                    tuple(labels.shape),
                    device=device,
                    dtype=torch.float32,
                )
                if item.request.top_k is None and not item.request.logits:
                    if int(labels.shape[0]):
                        valid = labels != -100
                        if labels.ndim > 1:
                            valid = valid.reshape(int(labels.shape[0]), -1).any(dim=1)
                        valid_offsets = torch.nonzero(valid, as_tuple=False).reshape(-1)
                        if int(valid_offsets.numel()):
                            projected_rows.append(
                                positions.index_select(0, valid_offsets)
                            )
            if item.request.logits:
                logits[index] = torch.empty(
                    (int(positions.numel()), _padded_vocab_size(model)),
                    device=hidden_by_row.device,
                    dtype=hidden_by_row.dtype,
                )
            if item.request.top_k is not None:
                shape = (int(positions.numel()), item.request.top_k)
                top_k[index] = TopK(
                    logprobs=torch.empty(shape, device=device, dtype=torch.float32),
                    tokens=torch.empty(shape, device=device, dtype=torch.long),
                )

        row_tensor = (
            torch.cat(projected_rows).unique(sorted=True)
            if projected_rows
            else torch.empty(0, dtype=torch.long, device=device)
        )
        if int(row_tensor.numel()):
            rows_cpu = row_tensor.detach().cpu()
            cpu_matches = tuple(
                _row_match(
                    positions.cpu(),
                    rows_cpu,
                    chunk_tokens=_HEAD_CHUNK_TOKENS,
                )
                for positions in prepared.positions_by_item
            )
            local_row_matches = tuple(
                (source.to(device), row.to(device), bounds)
                for source, row, bounds in cpu_matches
            )
            logit_rows_cpu = torch.cat(
                tuple(
                    match[1]
                    for item, match in zip(items, cpu_matches, strict=True)
                    if item.request.logits
                )
                or (torch.empty(0, dtype=torch.long),)
            ).unique(sorted=True)
            self._project_vocab_parallel(
                items,
                hidden_by_row,
                row_tensor,
                row_matches=local_row_matches,
                distinct_rows=tuple(
                    bool((row[1:] > row[:-1]).all()) for _, row, _ in cpu_matches
                ),
                logit_rows=logit_rows_cpu.to(device),
                logit_bounds=_chunk_boundaries(
                    logit_rows_cpu,
                    end=int(row_tensor.numel()),
                    chunk_tokens=_HEAD_CHUNK_TOKENS,
                ),
                output_weight=output_weight,
                target_logprobs=target_logprobs,
                top_k=top_k,
                logits=logits,
                label_rows=label_rows,
            )

        target_logprobs, top_k = _anchor_disconnected_outputs(
            target_logprobs,
            top_k,
            hidden_by_row,
        )
        return [
            ForwardOutput(
                target_logprobs=target_logprobs[index],
                top_k=top_k[index],
                logits=logits[index],
                hidden_states=(
                    _select_positions(hidden_by_row, positions)
                    if item.request.hidden_states
                    else None
                ),
            )
            for index, (item, positions) in enumerate(
                zip(items, prepared.positions_by_item, strict=True)
            )
        ]

    def _project_vocab_parallel(
        self,
        items: Sequence[_ForwardItem],
        hidden_by_row: torch.Tensor,
        rows: torch.Tensor,
        *,
        row_matches: Sequence[_RowMatch | None],
        distinct_rows: Sequence[bool],
        logit_rows: torch.Tensor,
        logit_bounds: tuple[int, ...],
        output_weight: torch.Tensor | None,
        target_logprobs: list[torch.Tensor | None],
        top_k: list[TopK | None],
        logits: list[torch.Tensor | None],
        label_rows: list[torch.Tensor | None],
        dedup_targets: _DeduplicatedTargets | None = None,
    ) -> torch.Tensor | None:
        model = _language_model(self.runtime.model[0])
        max_top_k = max((int(item.request.top_k or 0) for item in items), default=0)
        need_log_z = any(
            item.labels is not None or item.request.top_k is not None for item in items
        )
        unique_logprob_chunks: list[torch.Tensor] = []
        extra_item_indices = (
            tuple(
                index
                for index, item in enumerate(items)
                if logits[index] is not None or item.request.top_k is not None
            )
            if dedup_targets is not None
            else ()
        )
        for chunk_index, start in enumerate(
            range(0, int(rows.numel()), _HEAD_CHUNK_TOKENS)
        ):
            chunk_rows = rows[start : start + _HEAD_CHUNK_TOKENS]
            chunk_u_rows: torch.Tensor | None = None
            selections: list[tuple[torch.Tensor, torch.Tensor]] = []
            chunk_labels: list[torch.Tensor | None] = []
            if dedup_targets is not None:
                u_start, u_end = dedup_targets.chunk_bounds[
                    chunk_index : chunk_index + 2
                ]
                if u_end > u_start:
                    chunk_u_rows = dedup_targets.row_offsets[u_start:u_end] - start
                    chunk_targets: tuple[torch.Tensor, torch.Tensor] | None = (
                        chunk_u_rows,
                        dedup_targets.labels[u_start:u_end],
                    )
                else:
                    chunk_targets = None
                rows_ascending = dedup_targets.rows_ascending[chunk_index]
            else:
                for match in row_matches:
                    assert match is not None
                    offsets, row_offsets, bounds = match
                    begin, finish = bounds[chunk_index : chunk_index + 2]
                    selections.append(
                        (offsets[begin:finish], row_offsets[begin:finish] - start)
                    )
                chunk_labels = [
                    labels.index_select(0, offsets)
                    if labels is not None
                    and item_logprobs is not None
                    and int(offsets.numel())
                    else None
                    for (offsets, _), labels, item_logprobs in zip(
                        selections, label_rows, target_logprobs, strict=True
                    )
                ]
                labelled = [
                    (labels, distinct)
                    for labels, distinct in zip(
                        chunk_labels, distinct_rows, strict=True
                    )
                    if labels is not None
                ]
                # One item's single labels on distinct rows: the targets' rows
                # ascend, which the kernels' backward groups without sorting.
                rows_ascending = (
                    len(labelled) == 1
                    and labelled[0][1]
                    and int(labelled[0][0].numel()) == int(labelled[0][0].shape[0])
                )
                chunk_targets = _chunk_targets(selections, chunk_labels)
            # Recompute vocabulary-sized intermediates one chunk at a time in
            # backward; chunking alone otherwise retains every chunk's logits.
            local_logits, log_z, local_topk, target_logits = (
                self._checkpointed_head_stats(
                    model,
                    _select_positions(hidden_by_row, chunk_rows),
                    output_weight=output_weight,
                    need_log_z=need_log_z,
                    max_top_k=max_top_k,
                    targets=chunk_targets,
                    rows_ascending=rows_ascending,
                )
            )
            if target_logits is not None:
                target_logits = _all_reduce_tensor_parallel_sum(target_logits)
            if dedup_targets is not None and chunk_u_rows is not None:
                if log_z is None or target_logits is None:
                    raise RuntimeError("target logprobs require logsumexp")
                if rows_ascending and int(chunk_u_rows.numel()) == int(
                    chunk_rows.numel()
                ):
                    selected_log_z = log_z
                else:
                    selected_log_z = log_z.index_select(0, chunk_u_rows)
                unique_logprob_chunks.append(target_logits - selected_log_z)
                del selected_log_z
            target_start = 0
            logit_start, logit_end = logit_bounds[chunk_index : chunk_index + 2]
            logit_chunk_offsets = logit_rows[logit_start:logit_end] - start
            chunk_logits: torch.Tensor | None = None
            if int(logit_chunk_offsets.numel()):
                chunk_logits = _batch_seq_logits(
                    self._gather_tensor_parallel_logits(
                        local_logits.index_select(0, logit_chunk_offsets).unsqueeze(1)
                    ),
                    seq_len=int(logit_chunk_offsets.numel()),
                ).squeeze(0)

            iter_indices: Iterable[int] = (
                extra_item_indices if dedup_targets is not None else range(len(items))
            )
            for index in iter_indices:
                item = items[index]
                if dedup_targets is not None:
                    match = row_matches[index]
                    assert match is not None
                    offsets_all, row_offsets_all, bounds = match
                    begin, finish = bounds[chunk_index : chunk_index + 2]
                    offsets = offsets_all[begin:finish]
                    chunk_offsets = row_offsets_all[begin:finish] - start
                else:
                    offsets, chunk_offsets = selections[index]
                if int(offsets.numel()) == 0:
                    continue
                item_logits = logits[index]
                if item_logits is not None:
                    if chunk_logits is None:
                        raise RuntimeError("logits output requires gathered logits")
                    item_logits[offsets] = chunk_logits.index_select(
                        0,
                        torch.searchsorted(logit_chunk_offsets, chunk_offsets),
                    )
                if dedup_targets is None:
                    labels = chunk_labels[index]
                    item_logprobs = target_logprobs[index]
                    if item_logprobs is not None and labels is not None:
                        if log_z is None or target_logits is None:
                            raise RuntimeError("target logprobs require logsumexp")
                        target_end = target_start + int(labels.numel())
                        item_logprobs[offsets] = _target_logprobs(
                            target_logits[target_start:target_end],
                            labels,
                            log_z.index_select(0, chunk_offsets),
                        )
                        target_start = target_end
                k = item.request.top_k
                if k is not None:
                    if log_z is None or local_topk is None:
                        raise RuntimeError("top_k requires logsumexp")
                    selected_log_z = log_z.index_select(0, chunk_offsets)
                    local_values, local_tokens = local_topk
                    selected_values = local_values.index_select(0, chunk_offsets)
                    selected_tokens = local_tokens.index_select(0, chunk_offsets)
                    values = _vocab_parallel_topk_from_local(
                        selected_values,
                        selected_tokens,
                        k=k,
                        log_z=selected_log_z,
                        vocab_start=_vocab_range(local_logits)[0],
                    )
                    current = top_k[index]
                    if current is None:
                        raise RuntimeError("top_k output was not allocated")
                    current.logprobs[offsets] = values.logprobs
                    current.tokens[offsets] = values.tokens
                    del local_values, local_tokens, selected_values, selected_tokens
                    del selected_log_z, values
            # Do not retain prior chunk buffers while the next stats RHS runs.
            del local_logits, chunk_logits, log_z, local_topk, target_logits

        if dedup_targets is None:
            return None
        if not unique_logprob_chunks:
            return torch.empty(0, device=hidden_by_row.device, dtype=torch.float32)
        if len(unique_logprob_chunks) == 1:
            return unique_logprob_chunks[0]
        return torch.cat(unique_logprob_chunks, dim=0)

    def _checkpointed_head_stats(
        self,
        model: "GPTModel",
        hidden: torch.Tensor,
        *,
        output_weight: torch.Tensor | None,
        need_log_z: bool,
        max_top_k: int,
        targets: tuple[torch.Tensor, torch.Tensor] | None = None,
        rows_ascending: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        tuple[torch.Tensor, torch.Tensor] | None,
        torch.Tensor | None,
    ]:
        """One chunk's head statistics under non-reentrant checkpointing.

        The recompute must save what the forward saved, so it replays the
        statistics path the forward chose (``path``) instead of attempting
        the kernels again.
        """
        from torch.utils.checkpoint import checkpoint

        local_logits, normalizer, local_topk, target_logits = checkpoint(
            self._local_head_stats_parts,
            model,
            hidden,
            output_weight=output_weight,
            need_log_z=need_log_z,
            max_top_k=max_top_k,
            targets=targets,
            rows_ascending=rows_ascending,
            path=[],
            use_reentrant=False,
        )
        # Saving row normalization outside the checkpoint lets its backward
        # run without replaying and retaining another chunk's dense logits.
        log_z = _head_log_z(normalizer) if normalizer else None
        return local_logits, log_z, local_topk, target_logits

    def _local_head_stats(
        self,
        model: "GPTModel",
        hidden: torch.Tensor,
        *,
        output_weight: torch.Tensor | None,
        need_log_z: bool,
        max_top_k: int,
        targets: tuple[torch.Tensor, torch.Tensor] | None = None,
        rows_ascending: bool = False,
        path: list[str] | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        tuple[torch.Tensor, torch.Tensor] | None,
        torch.Tensor | None,
    ]:
        local_logits, normalizer, local_topk, target_logits = (
            self._local_head_stats_parts(
                model,
                hidden,
                output_weight=output_weight,
                need_log_z=need_log_z,
                max_top_k=max_top_k,
                targets=targets,
                rows_ascending=rows_ascending,
                path=path,
            )
        )
        log_z = _head_log_z(normalizer) if normalizer else None
        return local_logits, log_z, local_topk, target_logits

    def _local_head_stats_parts(
        self,
        model: "GPTModel",
        hidden: torch.Tensor,
        *,
        output_weight: torch.Tensor | None,
        need_log_z: bool,
        max_top_k: int,
        targets: tuple[torch.Tensor, torch.Tensor] | None = None,
        rows_ascending: bool = False,
        path: list[str] | None = None,
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None,
        tuple[torch.Tensor, torch.Tensor] | None,
        torch.Tensor | None,
    ]:
        """Local logits, normalization parts, local top-k and FP32 target logits.

        ``targets`` holds (chunk row, label) pairs. Every statistics path
        gathers their logits, and any top-k values, inside its autograd
        function: in backward their gradients join the softmax gradient in
        FP32 before one store in the logits' dtype. Gathered separately, both
        terms would round to BF16 first, and the target's ``p - 1`` would
        cancel to zero once ``p`` rounds to one. ``rows_ascending`` promises
        one target per row, in ascending rows.
        """
        local_logits = self._local_logits_from_hidden_rows(
            model,
            hidden,
            output_weight=output_weight,
        )
        normalizer: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None
        local_topk: tuple[torch.Tensor, torch.Tensor] | None = None
        target_logits: torch.Tensor | None = None
        if need_log_z:
            # ``path`` holds the forward's statistics path; a checkpoint
            # recompute replays it rather than attempting the kernels again.
            recorded = path[0] if path else None
            gathered = _local_targets(local_logits, targets)
            topk_stats = (
                _try_triton_local_topk_stats(
                    local_logits,
                    k=max_top_k,
                    targets=gathered,
                    rows_ascending=rows_ascending,
                    required=recorded == "topk",
                )
                if recorded in (None, "topk")
                else None
            )
            topk_tokens: torch.Tensor | None = None
            if topk_stats is None and max_top_k > 0:
                # The fused kernel did not select the top-k: select tokens
                # here and gather their values with the targets.
                with torch.no_grad():
                    topk_tokens = torch.topk(
                        local_logits,
                        k=min(max_top_k, int(local_logits.shape[1])),
                        dim=-1,
                    ).indices
                gathered = _with_topk_targets(gathered, topk_tokens)
            logsumexp_stats = (
                cast(
                    tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
                    _try_triton_stats(
                        "local_logsumexp_stats",
                        local_logits,
                        targets=gathered,
                        # Appended top-k tokens revisit every row.
                        rows_ascending=rows_ascending and topk_tokens is None,
                        required=recorded == "logsumexp",
                    ),
                )
                if topk_stats is None and recorded in (None, "logsumexp")
                else None
            )
            shape = (int(local_logits.shape[0]), int(local_logits.shape[1]))
            if recorded is None:
                if topk_stats is not None or logsumexp_stats is not None:
                    # A kernel ran at this chunk shape: admission may price it.
                    getattr(self, "_triton_head_stats_failures", set()).discard(shape)
                elif _triton_stats_enabled(local_logits.is_cuda, shape[0]):
                    # An attempted kernel failed at this chunk shape. Admission
                    # priced the kernel's buffers, so compute the same
                    # statistics eagerly within them; later admissions price
                    # the shape for the eager fallback (_triton_head_stats)
                    # until a kernel succeeds at it again.
                    if not hasattr(self, "_triton_head_stats_failures"):
                        self._triton_head_stats_failures = set()
                    self._triton_head_stats_failures.add(shape)
                    logsumexp_stats = _eager_local_logsumexp_stats(
                        local_logits, gathered
                    )
                    recorded = "bounded"
                if path is not None:
                    path.append(
                        recorded
                        or (
                            "topk"
                            if topk_stats is not None
                            else "logsumexp"
                            if logsumexp_stats is not None
                            else "eager"
                        )
                    )
            elif recorded == "bounded":
                logsumexp_stats = _eager_local_logsumexp_stats(local_logits, gathered)
            elif recorded in ("topk", "logsumexp") and (
                topk_stats is None and logsumexp_stats is None
            ):
                raise RuntimeError(
                    "the head statistics kernel failed in a checkpoint recompute "
                    "after it succeeded in the forward"
                )
            stats = topk_stats if topk_stats is not None else logsumexp_stats
            if stats is not None:
                local_max, local_sum = stats[:2]
                gathered_logits = stats[-1]
                local_max = local_max.detach()
                global_max = _all_reduce_tensor_parallel_max(local_max)
                normalizer = (global_max, local_sum, torch.exp(local_max - global_max))
            else:
                # No kernel attempted (non-CUDA, disabled, short chunk):
                # admission prices this FP32 fallback's seven buffers.
                normalizer, gathered_logits = _vocab_parallel_log_z_parts(
                    local_logits, gathered
                )

            target_count = 0 if targets is None else int(targets[0].numel())
            if targets is not None:
                target_logits = gathered_logits[:target_count]
            if topk_stats is not None:
                _, _, local_values, local_tokens, _ = topk_stats
                local_topk = (local_values, local_tokens)
            elif topk_tokens is not None:
                local_values = gathered_logits[target_count:]
                local_topk = (local_values.reshape(topk_tokens.shape), topk_tokens)
        return local_logits, normalizer, local_topk, target_logits

    def _local_logits_from_hidden_rows(
        self,
        model: "GPTModel",
        hidden: torch.Tensor,
        *,
        output_weight: torch.Tensor | None,
    ) -> torch.Tensor:
        output_layer = model.output_layer
        sequence_parallel = bool(getattr(output_layer, "sequence_parallel", False))
        if sequence_parallel:
            output_layer.sequence_parallel = False
        try:
            logits, _ = output_layer(
                hidden.unsqueeze(1),
                weight=output_weight,
                runtime_gather_output=None,
            )
        finally:
            if sequence_parallel:
                output_layer.sequence_parallel = True
        return _batch_seq_logits(
            model._scale_logits(logits),
            seq_len=int(hidden.shape[0]),
        ).squeeze(0)

    def _gather_sequence_parallel_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        from megatron.core import parallel_state as ps

        if int(ps.get_tensor_model_parallel_world_size()) <= 1:
            return hidden.squeeze(1)
        from megatron.core import tensor_parallel

        gathered = tensor_parallel.gather_from_sequence_parallel_region(
            hidden,
            tensor_parallel_output_grad=False,
            group=ps.get_tensor_model_parallel_group(check_initialized=False),
        )
        return cast(torch.Tensor, gathered).squeeze(1)

    @property
    def vision_sidecar(self) -> VisionSidecar | None:
        return self._vision_sidecar

    def set_vision_sidecar(self, sidecar: VisionSidecar | None) -> None:
        self._vision_sidecar = sidecar
        self._vision_sidecar_loaded = True

    def load_vision_sidecar(self) -> VisionSidecar | None:
        if not self._vision_sidecar_loaded:
            self._vision_sidecar = load_vision_sidecar_for_runtime(
                self.runtime,
                device=self.device,
            )
            self._vision_sidecar_loaded = True
        return self._vision_sidecar

    def _ensure_vision_sidecar(self) -> VisionSidecar:
        sidecar = self.load_vision_sidecar()
        if sidecar is None:
            raise RuntimeError(
                "Received multimodal ForwardInput with images, but this runtime has "
                "no VisionSidecar (HF config has no vision_config)."
            )
        return sidecar

    def _model_uses_mrope(self) -> bool:
        if self._vision_sidecar is not None:
            return bool(self._vision_sidecar.uses_mrope)
        try:
            model = _language_model(self.runtime.model[0])
        except RuntimeError:
            model = None
        if getattr(model, "position_embedding_type", None) == "mrope":
            return True
        return (
            getattr(self.runtime.provider, "position_embedding_type", None) == "mrope"
        )

    def _vision_spatial_merge_size(self) -> int:
        if self._vision_sidecar is not None:
            return int(self._vision_sidecar.spatial_merge_size)
        bundle = getattr(self.runtime, "provider_bundle", None)
        bridge = getattr(bundle, "bridge", None)
        hf_pretrained = getattr(bridge, "hf_pretrained", None)
        hf_config = getattr(hf_pretrained, "config", None)
        vision_config = getattr(hf_config, "vision_config", None)
        if vision_config is not None:
            return int(getattr(vision_config, "spatial_merge_size", 2))
        return 2

    def _prepare_packed_forward(
        self,
        batch: PrefixTreePack,
        *,
        items: Sequence[_ForwardItem] | None = None,
        vision_embeddings: Mapping[str, torch.Tensor] | None = None,
    ) -> _PreparedPackedForward:
        topology = self._topology()
        batch = _pad_packed_batch(batch, multiple=int(topology.tp))
        image_span_id = None
        if items and getattr(
            self.vision_sidecar, "use_vision_bidirectional_sliding_attention", False
        ):
            image_span_id = packed_image_span_ids(
                batch.positions_by_sequence,
                [item.images for item in items],
                batch.tokens.numel(),
            )
        if int(topology.cp) > 1:
            return self._prepare_context_parallel_forward(
                batch,
                topology=topology,
                image_span_id=image_span_id,
                items=items,
                vision_embeddings=vision_embeddings,
            )
        from art.megatron.prefix_tree_state import create_prefix_tree_state
        from art.megatron.training.microbatches import (
            _art_flex_sliding_windows,
            _gdn_planner_config_for_provider,
        )

        handler = self.runtime.model_support_handler
        provider = self.runtime.provider
        token_uids = torch.arange(batch.tokens.numel(), dtype=torch.int64).unsqueeze(0)
        model_position_ids = (
            batch.mrope_position_ids
            if batch.mrope_position_ids is not None
            else batch.position_ids
        )
        vision_scatter = (
            _build_vision_scatter(
                batch=batch,
                items=items,
                vision_embeddings=vision_embeddings,
                local_token_uids=token_uids,
                sequence_parallel=self._sequence_parallel,
                tp_rank=_tp_rank_for_scatter(int(topology.tp)),
                tp_size=int(topology.tp),
                device=self.device,
            )
            if vision_embeddings is not None
            and items is not None
            and any(item.images for item in items)
            else None
        )
        return _PreparedPackedForward(
            tokens=batch.tokens.to(self.device),
            token_uids=token_uids,
            position_ids=model_position_ids.to(self.device),
            attention_state=create_prefix_tree_state(
                group_ids=batch.group_ids,
                parent_ids=batch.parent_ids,
                target_device=self.device,
                input_pos=batch.position_ids,
                image_span_id=image_span_id,
                sliding_windows=_art_flex_sliding_windows(provider),
                build_gdn_execution_spec=handler.build_gdn_execution_spec,
                model_support_handler=handler,
                attention_head_dim=provider.kv_channels,
                attention_value_head_dim=provider.kv_channels,
                gdn_planner_config=_gdn_planner_config_for_provider(provider, handler),
            ),
            packed_seq_params=None,
            positions_by_item=batch.positions_by_sequence,
            source_positions_by_item=tuple(
                torch.arange(
                    int(positions.numel()),
                    dtype=torch.long,
                    device=positions.device,
                )
                for positions in batch.positions_by_sequence
            ),
            vision_scatter=vision_scatter,
            global_positions_by_item=batch.positions_by_sequence,
            packed_token_count=int(batch.tokens.shape[1]),
        )

    def _configure_hybridep(
        self,
        batches: Sequence[PrefixTreePack],
        *,
        topology: "ParallelTopology",
    ) -> tuple[tuple[int, ...], int] | None:
        from megatron.core import parallel_state as ps

        expert_parallel_size = int(ps.get_expert_model_parallel_world_size())
        if expert_parallel_size <= 1:
            self._hybridep_graph_tracking = False
            return None
        self._validate_hybridep_topology(topology)
        if not batches:
            return None
        from megatron.core.transformer.moe import fused_a2a

        from art.megatron.hybridep_capacity import resolve_hybridep_token_capacity
        from art.megatron.train import (
            _ensure_hybridep_capacity,
            _hybridep_max_supported_capacity,
            _hybridep_token_capacity,
        )

        padded = tuple(
            _pad_packed_batch(batch, multiple=int(topology.tp)) for batch in batches
        )
        sequence_length = max(int(batch.tokens.shape[1]) for batch in padded)
        rows = tuple(
            self._max_rank_model_tokens(batch, topology=topology) for batch in padded
        )
        current = fused_a2a._hybrid_ep_buffer
        live = self._has_live_hybridep_graphs()
        if self._expert_schedule is not None:
            rows, sequence_length, live = self._expert_schedule.dimensions(
                self.device,
                rows,
                sequence_length,
                current,
                live or bool(self._expert_schedule.pending),
                getattr(self, "_hybridep_buffer_id", None),
            )
        max_rows = max(rows)
        # The buffer must hold the busiest rank's planned rows: cost-aware CP
        # plans (few long histories, shared prefixes) can put more than the
        # near-balanced extent on one rank, and every rank sizes the buffer
        # identically because the planned counts are the same on all ranks.
        resolved_capacity = resolve_hybridep_token_capacity(
            _hybridep_token_capacity(sequence_length, int(topology.cp)),
            max_rows,
            max_capacity=_hybridep_max_supported_capacity(current_buffer=current),
        )
        if live and (
            current is None
            or id(current) != getattr(self, "_hybridep_buffer_id", None)
            or int(current.configurer.buffer_config.max_num_of_tokens_per_rank)
            < resolved_capacity
        ):
            raise TrainerRankSlotStateError(
                "Cannot grow or replace the HybridEP buffer while an earlier "
                "TrainerRank forward still has a live backward graph. Finish "
                "backward or release those outputs before forwarding a larger batch."
            )
        _ensure_hybridep_capacity(
            self.runtime,
            packed_sequence_length=sequence_length,
            context_parallel_size=int(topology.cp),
            required_capacity=max_rows,
        )
        current = fused_a2a._hybrid_ep_buffer
        if current is None:
            raise RuntimeError("HybridEP buffer was not initialized")
        if live:
            high_water = max(*rows, int(getattr(self, "_hybridep_rows_high_water", 0)))
        else:
            high_water = max(rows)
        self._hybridep_buffer_id = id(current)
        self._hybridep_rows_high_water = high_water
        self._hybridep_graph_tracking = True
        return rows, high_water

    def _validate_hybridep_topology(
        self,
        topology: "ParallelTopology | None" = None,
    ) -> None:
        if topology is None:
            configured_ep = int(
                getattr(self.runtime.provider, "expert_model_parallel_size", 1) or 1
            )
            if configured_ep <= 1:
                return
            topology = self._topology()
        # Contained EP groups already share a TP x CP plan. An overlapping
        # group must have passed the coordinated schedule's construction checks.
        if int(topology.dp) > 1 and not (
            dist.is_available()
            and dist.is_initialized()
            and int(topology.dp) == getattr(self, "_verified_expert_dp", 1)
        ):
            raise NotImplementedError(
                "HybridEP requires the DP process groups verified at construction. "
                "Use DP=1 without distributed initialization."
            )

    @staticmethod
    def _set_hybridep_rows(rows: int) -> None:
        from art.megatron.train import _set_hybridep_token_count

        _set_hybridep_token_count(rows)

    def _max_rank_model_tokens(
        self,
        batch: PrefixTreePack,
        *,
        topology: "ParallelTopology",
    ) -> int:
        sequence_length = int(batch.tokens.shape[1])
        if int(topology.cp) <= 1:
            return sequence_length
        if int(topology.cp) > 1:
            from art.megatron.context_parallel.runtime import (
                context_parallel_rank_model_token_counts,
            )
            from art.megatron.training.microbatches import (
                _context_parallel_config_for_provider,
                _gdn_planner_config_for_provider,
            )

            handler = self.runtime.model_support_handler
            return max(
                context_parallel_rank_model_token_counts(
                    group_ids=batch.group_ids,
                    parent_ids=batch.parent_ids,
                    topology=topology,
                    config=_context_parallel_config_for_provider(
                        self.runtime.provider,
                        self.device,
                        handler,
                    ),
                    original_seq_len=sequence_length,
                    build_gdn_execution_spec=handler.build_gdn_execution_spec,
                    gdn_planner_config=_gdn_planner_config_for_provider(
                        self.runtime.provider, handler
                    ),
                )
            )
        raise AssertionError("unreachable")

    def _prepare_context_parallel_forward(
        self,
        batch: PrefixTreePack,
        *,
        topology: "ParallelTopology",
        image_span_id: torch.Tensor | None = None,
        items: Sequence[_ForwardItem] | None = None,
        vision_embeddings: Mapping[str, torch.Tensor] | None = None,
    ) -> _PreparedPackedForward:
        from megatron.core import parallel_state as ps

        from art.megatron.context_parallel.runtime import (
            _dispatch_tensor,
            prepare_cp_micro,
        )
        from art.megatron.training.microbatches import (
            _art_flex_cp_block_mask_variants,
            _context_parallel_config_for_provider,
            _gdn_planner_config_for_provider,
        )
        from art.preprocessing.pack import PackedTensors

        assistant_mask = torch.ones_like(batch.tokens, dtype=torch.bool)
        sparse_micro: PackedTensors = {
            "tokens": batch.tokens,
            "group_ids": batch.group_ids,
            "parent_ids": batch.parent_ids,
            "input_pos": batch.position_ids,
            "assistant_mask": assistant_mask,
            "logprobs": torch.full_like(
                batch.tokens, float("nan"), dtype=torch.float32
            ),
            "advantages": torch.zeros_like(batch.tokens, dtype=torch.float32),
            "weights": assistant_mask.to(dtype=torch.float32),
            "pixel_values": [None],
            "image_grid_thw": [None],
            "moe_routing_replay": None,
        }
        handler = self.runtime.model_support_handler
        provider = self.runtime.provider
        variants = _art_flex_cp_block_mask_variants(provider, self.device)
        prepared = prepare_cp_micro(
            micro=sparse_micro,
            topology=topology,
            config=_context_parallel_config_for_provider(
                provider,
                self.device,
                handler,
            ),
            cp_group=ps.get_context_parallel_group(check_initialized=False),
            cp_rank=ps.get_context_parallel_rank(),
            build_gdn_execution_spec=handler.build_gdn_execution_spec,
            gdn_planner_config=_gdn_planner_config_for_provider(provider, handler),
            block_mask_variants=variants
            if image_span_id is None
            else tuple(
                variant for variant in variants if variant.sliding_window is None
            ),
            target_device=self.device,
            model_support_handler=handler,
            attention_head_dim=provider.kv_channels,
            attention_value_head_dim=provider.kv_channels,
        )
        if prepared.rank_plan is None:
            raise RuntimeError("CP forward preparation did not return a rank plan")
        local_positions = _dispatch_tensor(
            torch.arange(
                int(batch.tokens.shape[1]),
                dtype=torch.long,
            ).unsqueeze(0),
            rank_plan=prepared.rank_plan,
            pad_value=-1,
            pad_multiple=prepared.pad_multiple,
        )
        if image_span_id is not None:
            from art.megatron.context_parallel.core_attention import (
                prepare_vision_sliding_masks,
            )

            prepared.attention_state.block_mask_variants = variants
            prepare_vision_sliding_masks(
                prepared.attention_state, image_span_id, local_positions, self.device
            )
        local_position_pairs = tuple(
            _local_position_pairs(local_positions, positions)
            for positions in batch.positions_by_sequence
        )
        if batch.mrope_position_ids is not None:
            local_position_ids = _dispatch_tensor(
                batch.mrope_position_ids,
                rank_plan=prepared.rank_plan,
                pad_value=0,
                pad_multiple=prepared.pad_multiple,
            ).to(device=self.device, non_blocking=True)
        else:
            local_position_ids = prepared.tensors.input_pos
        vision_scatter = (
            _build_vision_scatter(
                batch=batch,
                items=items,
                vision_embeddings=vision_embeddings,
                local_token_uids=local_positions,
                sequence_parallel=self._sequence_parallel,
                tp_rank=_tp_rank_for_scatter(int(topology.tp)),
                tp_size=int(topology.tp),
                device=self.device,
            )
            if vision_embeddings is not None
            and items is not None
            and any(item.images for item in items)
            else None
        )
        return _PreparedPackedForward(
            tokens=prepared.tensors.tokens,
            token_uids=local_positions,
            position_ids=local_position_ids,
            attention_state=cast("ArtContextParallelState", prepared.attention_state),
            packed_seq_params=prepared.packed_seq_params,
            positions_by_item=tuple(pair[0] for pair in local_position_pairs),
            source_positions_by_item=tuple(pair[1] for pair in local_position_pairs),
            context_parallel_group=ps.get_context_parallel_group(),
            vision_scatter=vision_scatter,
            global_positions_by_item=batch.positions_by_sequence,
            packed_token_count=int(batch.tokens.shape[1]),
        )

    def _topology(self) -> "ParallelTopology":
        from art.megatron.train import _infer_parallel_topology

        return _infer_parallel_topology(self.runtime.model)

    def _gather_tensor_parallel_logits(self, logits: torch.Tensor) -> torch.Tensor:
        from megatron.core import parallel_state as ps

        if int(ps.get_tensor_model_parallel_world_size()) <= 1:
            return logits
        from megatron.core import tensor_parallel

        return cast(
            torch.Tensor,
            tensor_parallel.gather_from_tensor_model_parallel_region(logits),
        )

    # Memory estimation, profiling and admission accounting live in
    # ``_memory``; binding the functions here keeps ``self._x(...)`` dispatch
    # and per-instance overrides (tests monkeypatch these) behaving as before.
    _split_required_memory = staticmethod(_memory._split_required_memory)
    _split_memory_key = staticmethod(_memory._split_memory_key)
    _record_split_memory_floor = _memory._record_split_memory_floor
    _split_plan_memory_check = _memory._split_plan_memory_check
    _head_workspace_bytes = _memory._head_workspace_bytes
    _group_head_workspace_bytes = _memory._group_head_workspace_bytes
    _plan_head_workspace_bytes = _memory._plan_head_workspace_bytes
    _plan_hybridep_growth_bytes = _memory._plan_hybridep_growth_bytes
    _checkpoint_moe_bytes_per_token = _memory._checkpoint_moe_bytes_per_token
    _moe_workspace_bytes = _memory._moe_workspace_bytes
    _checkpoint_memory_floor = _memory._checkpoint_memory_floor
    _gradient_slots = staticmethod(_memory._gradient_slots)
    _pending_adapter_gradient_bytes = _memory._pending_adapter_gradient_bytes
    _checkpoint_gradient_groups = _memory._checkpoint_gradient_groups
    _checkpoint_adapter_gradient_bytes = _memory._checkpoint_adapter_gradient_bytes
    _adapter_gradient_walk = staticmethod(_memory._adapter_gradient_walk)
    _retained_memory_bytes = _memory._retained_memory_bytes
    _estimate_flat_forward = _memory._estimate_flat_forward
    _update_peak_memory_profile = _memory._update_peak_memory_profile
    _estimate_group_request_output_bytes = _memory._estimate_group_request_output_bytes
    _memory_signature_from_requests = _memory._memory_signature_from_requests
    _slot_memory_shapes = _memory._slot_memory_shapes
    _memory_check = _memory._memory_check
    _refresh_memory_check = _memory._refresh_memory_check
    _memory_check_required = _memory._memory_check_required
    _forward_memory_group = staticmethod(_memory._forward_memory_group)
    _estimate_required_memory_bytes_from_values = (
        _memory._estimate_required_memory_bytes_from_values
    )
    _gdn_segment_layer_bytes = _memory._gdn_segment_layer_bytes
    _sequence_parallel_workspace_bytes = _memory._sequence_parallel_workspace_bytes
    _sequence_parallel_lora_floor = _memory._sequence_parallel_lora_floor
    _cold_recompute_transient_bytes = _memory._cold_recompute_transient_bytes
    _checkpoint_input_gradient_bytes = _memory._checkpoint_input_gradient_bytes
    _available_memory_bytes = _memory._available_memory_bytes
    _all_ranks_have_memory_profile = _memory._all_ranks_have_memory_profile
    _update_memory_profile = _memory._update_memory_profile

    # Micro-batch planning, split search and admission live in
    # ``_micro_batch_planner``; binding the functions here keeps ``self._x(...)``
    # dispatch and per-instance overrides (tests monkeypatch these) behaving as
    # before.
    _forward_micro_batches = _micro_batch_planner._forward_micro_batches
    _order_micro_batch_items = _micro_batch_planner._order_micro_batch_items
    _plan_admissible_forward = _micro_batch_planner._plan_admissible_forward
    _find_admissible_forward = _micro_batch_planner._find_admissible_forward
    _admit_split_rung = _micro_batch_planner._admit_split_rung
    _split_rung_check = _micro_batch_planner._split_rung_check
    _split_chunk_lower_cost = _micro_batch_planner._split_chunk_lower_cost
    _plan_group_rows = _micro_batch_planner._plan_group_rows
    _plan_cost = _micro_batch_planner._plan_cost
    _split_request_order = _micro_batch_planner._split_request_order
    _reset_planning_telemetry = _micro_batch_planner._reset_planning_telemetry
    _snapshot_planning_telemetry = _micro_batch_planner._snapshot_planning_telemetry
    _select_next_micro_batch = _micro_batch_planner._select_next_micro_batch
    _search_next_micro_batch = _micro_batch_planner._search_next_micro_batch
    _planner_topology_facts = _micro_batch_planner._planner_topology_facts
    _layout_anchor = _micro_batch_planner._layout_anchor
    _layout_cache_key = _micro_batch_planner._layout_cache_key
    _cached_group_layout = _micro_batch_planner._cached_group_layout
    _compute_group_layout = _micro_batch_planner._compute_group_layout
    _plan_structure = _micro_batch_planner._plan_structure
    _select_group_layout = _micro_batch_planner._select_group_layout
    _speculative_planning_executor = _micro_batch_planner._speculative_planning_executor
    _submit_speculative_wave_planning = (
        _micro_batch_planner._submit_speculative_wave_planning
    )
    _plan_flat_forward = _micro_batch_planner._plan_flat_forward
    _fill_planner_snapshot = _micro_batch_planner._fill_planner_snapshot
    _complete_planner_observation = _micro_batch_planner._complete_planner_observation
    finish_planner_observation = _micro_batch_planner.finish_planner_observation
    report_planner_oom = _micro_batch_planner.report_planner_oom
    discard_planner_observation = _micro_batch_planner.discard_planner_observation
    _admission_outcome = _micro_batch_planner._admission_outcome
    _recover_admission = _micro_batch_planner._recover_admission
    _report_planning_failure = _micro_batch_planner._report_planning_failure
    _recover_admission_impl = _micro_batch_planner._recover_admission_impl
    _plan_retained_tokens = _micro_batch_planner._plan_retained_tokens
    _planning_status = _micro_batch_planner._planning_status

    # Checkpoint-slot bookkeeping lives in ``_slots``; binding the
    # functions here keeps ``self._x(...)`` dispatch and per-instance
    # overrides (tests monkeypatch these) behaving as before.
    _resolve_custom_checkpoint = _slots._resolve_custom_checkpoint
    prefetch_checkpoints = _slots.prefetch_checkpoints
    _register_checkpoint_prefetch = _slots._register_checkpoint_prefetch
    _register_checkpoint_source = _slots._register_checkpoint_source
    _checkpoint_slot_write = _slots._checkpoint_slot_write
    _checkpoint_snapshot_state = _slots._checkpoint_snapshot_state
    _trim_checkpoint_snapshots = _slots._trim_checkpoint_snapshots
    _checkpoint_prefetch_waiter = _slots._checkpoint_prefetch_waiter
    _prefetched_checkpoint = _slots._prefetched_checkpoint
    _load_registered_checkpoint = _slots._load_registered_checkpoint
    _ensure_checkpoint_slots = _slots._ensure_checkpoint_slots
    load_checkpoint = _slots.load_checkpoint
    _discard_snapshot_checkpoint = _slots._discard_snapshot_checkpoint
    _push_checkpoint = _slots._push_checkpoint
    _push_checkpoint_sync = _slots._push_checkpoint_sync
    pop_checkpoint = _slots.pop_checkpoint
    _resolve_checkpoint_name = _slots._resolve_checkpoint_name
    _checkpoint_group = _slots._checkpoint_group
    _validate_checkpoint_adapter_config = _slots._validate_checkpoint_adapter_config
    _validate_loaded_checkpoint_config = _slots._validate_loaded_checkpoint_config
    _load_checkpoint_slot = _slots._load_checkpoint_slot
    _iter_slot_parameters = _slots._iter_slot_parameters
    _validate_checkpoint_consistency = _slots._validate_checkpoint_consistency
    _set_default_slot = _slots._set_default_slot
    _resolve_slot_ref = _slots._resolve_slot_ref
    _selected_dynamic_checkpoints = _slots._selected_dynamic_checkpoints
    _checkpoint_grad_flags = _slots._checkpoint_grad_flags
    _ensure_checkpoint_slots_for = _slots._ensure_checkpoint_slots_for
    _track_slot_graph_outputs = _slots._track_slot_graph_outputs
    _slot_graphs = _slots._slot_graphs
    _prune_slot_graphs = _slots._prune_slot_graphs
    _has_live_slot_graph = _slots._has_live_slot_graph
    _guard_slot_can_load = _slots._guard_slot_can_load
    _guard_checkpoint_can_step = _slots._guard_checkpoint_can_step
    _guard_checkpoints_can_step = _slots._guard_checkpoints_can_step

    # Dynamic-optimizer management lives in ``_optimizer``; binding the
    # functions here keeps ``self._x(...)`` dispatch and per-instance
    # overrides (tests monkeypatch these) behaving as before.
    _extend_dynamic_optimizer = _optimizer._extend_dynamic_optimizer
    optim_step = _optimizer.optim_step
    _guard_optim_step_configuration = _optimizer._guard_optim_step_configuration
    _dynamic_optim_step = _optimizer._dynamic_optim_step
    _dynamic_param_step_flags = _optimizer._dynamic_param_step_flags
    _dynamic_optimizer = _optimizer._dynamic_optimizer
    _new_dynamic_optimizer = _optimizer._new_dynamic_optimizer
    _restore_canonical_optimizer = _optimizer._restore_canonical_optimizer
    _zero_dynamic_optimizer_padding = _optimizer._zero_dynamic_optimizer_padding
    _dynamic_optimizer_padding_masks = _optimizer._dynamic_optimizer_padding_masks


def _validate_top_k(top_k: int, model: object) -> None:
    vocab_size = _padded_vocab_size(model)
    if top_k > vocab_size:
        raise ValueError(f"top_k={top_k} exceeds vocabulary size {vocab_size}")


def _active_logical_tokens(requests: Sequence[AnyForwardInput]) -> int:
    return sum(
        int(request.input_tokens.numel())
        for request in requests
        if request.target_tokens is not None
        or request.logits
        or request.top_k is not None
        or request.hidden_states
    )


# Grad-enabled single-target and bounded multi-column target training (1 <= K <=
# 16, e.g. stable_reinforce's ``target:(9,)``) measured flat per packed row
# across sharing ratios. MoE routing replay (``target:single+routes`` and
# ``target:(K,)+routes``) shares the same packed-row activation scaling because
# ``prepare_routes`` indexes packed rows and ``_estimate_group_request_output_bytes``
# accounts for the replay tensors separately. Wide labels (K > 16), dense or
# top-k grad outputs keep the logical/packed ratio extrapolation.
_PACKED_PRICED_MIXES = frozenset({"target:single", "target:single+routes", "inactive"})
_PACKED_PRICED_MAX_TARGET_COLUMNS = 16
# Packed pricing charges head and caller memory per active logical row: label
# copies, positions, row-match vectors, saved masks and the caller's loss saves
# and backward transients. Each request's buffers are separate allocations
# rounded up to 512 B blocks; on an H200, a fully shared one-token request's
# head peaked at eight blocks plus 22 B (4,118 B). Callers whose head and loss
# memory peaks above this charge per token are unsupported.
_PACKED_PRICED_LOGICAL_ROW_BYTES = 12 * 512
# Extra per-logical-row charge for each additional target column beyond 1 in a
# bounded multi-column target mix (``target:(K,)``, 2 <= K <= 16): covers extra
# int64 labels, checkpointed (row, label) pairs, target-logit/mask/gradient
# buffers and caller per-column saves with conservative allocator margin.
_PACKED_PRICED_TARGET_COLUMN_ROW_BYTES = 512
# Shorter packed-priced requests keep the logical extrapolation, so each
# packed-priced request brings at least 384 KiB for per-request constants.
_PACKED_PRICED_MIN_REQUEST_TOKENS = 64
# Pure no_grad forwards without dense logits or wide targets (K > 16) have no
# caller backward graph or checkpointed head chunks; decoder activations scale
# with packed rows. Bound unmeasured sharing extrapolation at 16x beyond the
# profile's observed logical/packed ratio so 10x-16x compressed forward_only
# batches anchored at R=1.0x are not inflated back up to logical_tokens.
_NO_GRAD_PACKED_PRICED_TRUST_GROWTH = 16


def _packed_priced_target_columns(mix_key: str) -> int | None:
    """Target column count for a pure target(+routes)/inactive mix, or None if unsupported."""
    if mix_key == "inactive":
        return 0
    base = mix_key[: -len("+routes")] if mix_key.endswith("+routes") else mix_key
    if base == "target:single":
        return 1
    if base.startswith("target:(") and base.endswith(",)"):
        body = base[len("target:(") : -2]
        if body.isascii() and body.isdigit() and str(int(body)) == body:
            width = int(body)
            if 1 <= width <= _PACKED_PRICED_MAX_TARGET_COLUMNS:
                return width
    return None


def _packed_priced_target_width(signature: "_MemorySignature") -> int | None:
    """Max target width across ``signature.request_mix``, or None if unsupported."""
    width = 0
    for mix_key in signature.request_mix:
        columns = _packed_priced_target_columns(mix_key)
        if columns is None:
            return None
        width = max(width, columns)
    return width


def _packed_priced_logical_row_bytes(signature: "_MemorySignature") -> int:
    """Per-logical-row head and caller charge for a grad packed-priced signature."""
    width = _packed_priced_target_width(signature)
    extra_columns = 0 if width is None or width <= 1 else width - 1
    return (
        _PACKED_PRICED_LOGICAL_ROW_BYTES
        + extra_columns * _PACKED_PRICED_TARGET_COLUMN_ROW_BYTES
    )


def _no_grad_mix_packed_priced(mix_key: str) -> bool:
    """Whether a no_grad request mix has packed-scaling decoder activations.

    Dense full-vocab logits and wide multi-column targets (K > 16) stay on the
    conservative logical/packed extrapolation.
    """
    if mix_key == "inactive":
        return True
    for part in mix_key.split("+"):
        if part == "logits":
            return False
        if part.startswith("target:") and _packed_priced_target_columns(part) is None:
            return False
    return True


def _no_grad_packed_priced(signature: "_MemorySignature") -> bool:
    return (
        bool(signature.grad_modes)
        and all(not mode for mode in signature.grad_modes)
        and all(_no_grad_mix_packed_priced(mix) for mix in signature.request_mix)
        and not signature.short_requests
    )


def _packed_priced(signature: "_MemorySignature", one_layer_recompute: bool) -> bool:
    # Measured only under one-layer full recompute: other recompute modes keep
    # more GDN states and activations live per segment and logical row.
    return (
        one_layer_recompute
        and bool(signature.grad_modes)
        and all(signature.grad_modes)
        and _packed_priced_target_width(signature) is not None
        and not signature.short_requests
    )


def _request_mix_key(request: AnyForwardInput) -> str:
    parts = []
    if request.target_tokens is not None:
        target, inputs = request.target_tokens, request.input_tokens
        # Match _forward_item: trailing target dims follow the input shape or a
        # flattened token axis.
        tail_shape = tuple(
            target.shape[inputs.ndim :]
            if target.shape[: inputs.ndim] == inputs.shape
            else target.shape[1:]
        )
        parts.append(f"target:{tail_shape or 'single'}")
    if request.top_k is not None:
        parts.append(f"topk:{int(request.top_k)}")
    if request.logits:
        parts.append("logits")
    if request.hidden_states:
        parts.append("hidden")
    if request.routed_experts is not None:
        parts.append("routes")
    if request.images:
        parts.append("images")
    return "+".join(parts) if parts else "inactive"


def _short_request(request: AnyForwardInput, *, no_grad: bool = False) -> bool:
    """Too short for packed pricing: a duplicate adds no packed row, and caller
    or per-request buffer rounding can outgrow its few logical-row charges."""
    mix_key = _request_mix_key(request)
    if mix_key == "inactive":
        return False
    columns = _packed_priced_target_columns(mix_key)
    eligible = (columns is not None and columns > 0) or (
        (no_grad or request.no_grad is True) and _no_grad_mix_packed_priced(mix_key)
    )
    return (
        eligible
        and int(request.input_tokens.numel()) < _PACKED_PRICED_MIN_REQUEST_TOKENS
    )


def _tp_rank_for_scatter(tp_size: int) -> int:
    if tp_size <= 1:
        return 0
    from megatron.core import parallel_state as ps

    return int(ps.get_tensor_model_parallel_rank())


def _build_vision_scatter(
    *,
    batch: PrefixTreePack,
    items: Sequence[_ForwardItem],
    vision_embeddings: Mapping[str, torch.Tensor],
    local_token_uids: torch.Tensor,
    sequence_parallel: bool,
    tp_rank: int,
    tp_size: int,
    device: torch.device,
) -> _PreparedVisionScatter:
    """Build local (CP/TP/SP-aware) vision embedding scatter indices on CPU."""
    packed_seq_len = int(batch.tokens.shape[1])
    sha_base_offset: dict[str, int] = {}
    embed_parts: list[torch.Tensor] = []
    embed_cursor = 0
    for item in items:
        for img in item.images:
            if img.sha256 in sha_base_offset:
                continue
            embed = vision_embeddings.get(img.sha256)
            if embed is None:
                raise RuntimeError(
                    f"Missing encoded vision embeddings for sha256={img.sha256!r}"
                )
            if int(embed.shape[0]) != img.num_tokens:
                raise ValueError(
                    f"Vision embedding length mismatch for sha256={img.sha256!r}: "
                    f"got {int(embed.shape[0])}, expected {img.num_tokens}"
                )
            sha_base_offset[img.sha256] = embed_cursor
            embed_parts.append(embed)
            embed_cursor += int(embed.shape[0])

    packed_embed_index = torch.full((packed_seq_len,), -1, dtype=torch.int64)
    for seg in batch.segments:
        rep_item = items[seg.sequence_indices[0]]
        if not rep_item.images:
            continue
        for img in rep_item.images:
            overlap_start = max(seg.start, img.offset)
            overlap_end = min(seg.end, img.offset + img.num_tokens)
            if overlap_start < overlap_end:
                span_len = overlap_end - overlap_start
                packed_pos_start = seg.packed_start + (overlap_start - seg.start)
                embed_pos_start = sha_base_offset[img.sha256] + (
                    overlap_start - img.offset
                )
                packed_embed_index[packed_pos_start : packed_pos_start + span_len] = (
                    torch.arange(
                        embed_pos_start,
                        embed_pos_start + span_len,
                        dtype=torch.int64,
                    )
                )

    flat_uids = local_token_uids.detach().cpu().reshape(-1).to(dtype=torch.int64)
    if sequence_parallel and tp_size > 1:
        local_len = int(flat_uids.numel())
        if local_len % tp_size != 0:
            raise RuntimeError(
                f"Local sequence length {local_len} must be divisible by TP={tp_size} "
                "for sequence-parallel vision embedding scatter."
            )
        sp_len = local_len // tp_size
        sp_offset = tp_rank * sp_len
        sp_uids = flat_uids[sp_offset : sp_offset + sp_len]
    else:
        sp_uids = flat_uids

    valid_uid_mask = (sp_uids >= 0) & (sp_uids < packed_seq_len)
    safe_uids = sp_uids.clamp(0, max(packed_seq_len - 1, 0))
    mapped = torch.where(
        valid_uid_mask,
        packed_embed_index.index_select(0, safe_uids)
        if packed_seq_len > 0
        else torch.full_like(sp_uids, -1),
        torch.full_like(sp_uids, -1),
    )
    dst_rows = torch.nonzero(mapped >= 0, as_tuple=False).reshape(-1)
    src_rows = mapped.index_select(0, dst_rows)
    packed_embeddings = (
        torch.cat(embed_parts, dim=0)
        if embed_parts
        else torch.empty((0, 0), device=device)
    )
    return _PreparedVisionScatter(
        packed_embeddings=packed_embeddings,
        dst_rows=dst_rows.to(device=device, non_blocking=True),
        src_rows=src_rows.to(device=device, non_blocking=True),
    )


def _pad_packed_batch(
    batch: PrefixTreePack,
    *,
    multiple: int,
) -> PrefixTreePack:
    if multiple <= 1:
        return batch
    seq_len = int(batch.tokens.shape[1])
    pad = -seq_len % multiple
    if pad == 0:
        return batch

    device = batch.tokens.device
    next_group = (
        int(batch.group_ids.max().item()) + 1 if int(batch.group_ids.numel()) else 1
    )
    pad_group_ids = torch.arange(
        next_group,
        next_group + pad,
        dtype=batch.group_ids.dtype,
        device=device,
    ).unsqueeze(0)
    pos_pad_shape = (*batch.position_ids.shape[:-1], pad)
    padded_position_ids = torch.cat(
        (batch.position_ids, batch.position_ids.new_zeros(pos_pad_shape)),
        dim=-1,
    )
    padded_mrope = (
        None
        if batch.mrope_position_ids is None
        else torch.cat(
            (
                batch.mrope_position_ids,
                batch.mrope_position_ids.new_zeros(
                    (*batch.mrope_position_ids.shape[:-1], pad)
                ),
            ),
            dim=-1,
        )
    )
    return PrefixTreePack(
        tokens=torch.cat((batch.tokens, batch.tokens.new_zeros((1, pad))), dim=1),
        group_ids=torch.cat((batch.group_ids, pad_group_ids), dim=1),
        parent_ids=torch.cat((batch.parent_ids, pad_group_ids), dim=1),
        position_ids=padded_position_ids,
        positions_by_sequence=batch.positions_by_sequence,
        segments=batch.segments,
        mrope_position_ids=padded_mrope,
    )


def _language_model(model: torch.nn.Module) -> "GPTModel":
    module: object = model
    while hasattr(module, "module"):
        module = getattr(module, "module")
    if (hasattr(module, "_preprocess") or hasattr(module, "embedding")) and hasattr(
        module, "decoder"
    ):
        return cast("GPTModel", module)
    language_model = getattr(module, "language_model", None)
    if language_model is not None:
        return cast("GPTModel", language_model)
    raise RuntimeError("expected a Megatron GPT model")


def _padded_vocab_size(model: object) -> int:
    vocab_size = getattr(getattr(model, "config", None), "padded_vocab_size", None)
    if vocab_size is None:
        vocab_size = getattr(model, "vocab_size", None)
    if vocab_size is None:
        raise RuntimeError("could not determine full padded vocabulary size")
    return int(vocab_size)


def _hidden_size(model: "GPTModel | None", provider: object) -> int:
    for source in (getattr(model, "config", None), model, provider):
        if source is None:
            continue
        hidden_size = getattr(source, "hidden_size", None)
        if hidden_size is not None:
            return int(hidden_size)
    raise RuntimeError("could not determine hidden size")


def _dtype_size(dtype: torch.dtype) -> int:
    return torch.empty((), dtype=dtype).element_size()


def _distributed_grad_norm(
    params: Sequence[torch.nn.Parameter],
    grads: Sequence[torch.Tensor],
) -> float:
    return _distributed_grad_norms([(params, grads)])[0]


def _distributed_grad_norms(
    groups: Sequence[tuple[Sequence[torch.nn.Parameter], Sequence[torch.Tensor]]],
) -> tuple[float, ...]:
    if any(len(params) != len(grads) for params, grads in groups):
        raise ValueError("params and grads must have matching lengths")
    device = next(
        (grad.device for _params, grads in groups for grad in grads),
        torch.device("cpu"),
    )
    squared = torch.zeros(len(groups), device=device, dtype=torch.float32)
    for index, (params, grads) in enumerate(groups):
        for param, grad in zip(params, grads, strict=True):
            if _include_in_distributed_grad_norm(param):
                squared[index].add_(grad.float().square().sum())
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(squared, op=dist.ReduceOp.SUM)
    return tuple(torch.sqrt(squared).tolist())


def _include_in_distributed_grad_norm(param: torch.nn.Parameter) -> bool:
    if not (dist.is_available() and dist.is_initialized()):
        return True
    from megatron.core import parallel_state as ps

    replica_group = (
        ps.get_data_parallel_group(with_context_parallel=True)
        if bool(getattr(param, "allreduce", True))
        else ps.get_expert_data_parallel_group()
    )
    if replica_group is not None and replica_group.size() > 1:
        if replica_group.rank() != 0:
            return False
    if getattr(param, "lora_shared_expert", False):
        group = ps.get_expert_tensor_and_model_parallel_group(check_initialized=False)
        return group is None or group.rank() == 0
    if bool(getattr(param, "lora_tp_sharded", False)):
        return True
    shard_group = (
        ps.get_tensor_model_parallel_group(check_initialized=False)
        if getattr(param, "lora_shard_domain", "tp") == "tp"
        else ps.get_expert_tensor_parallel_group(check_initialized=False)
    )
    return shard_group is None or shard_group.size() <= 1 or shard_group.rank() == 0


def _custom_parameters(custom: _CustomObject) -> Iterator[torch.nn.Parameter]:
    if custom.kind == "module":
        yield from cast(torch.nn.Module, custom.value).parameters()
    elif custom.kind == "parameter":
        yield cast(torch.nn.Parameter, custom.value)


def _walk_objects(value: object) -> Iterator[object]:
    if isinstance(value, Mapping):
        for item in value.values():
            yield from _walk_objects(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _walk_objects(item)
    else:
        yield value


def _tracked_tensor_function(
    func: Callable[..., object],
    types: tuple[type, ...],
    args: tuple[object, ...],
    kwargs: dict[str, object],
) -> object:
    del types
    tracked = tuple(
        value
        for value in _walk_objects((args, kwargs))
        if isinstance(value, _TrackedParameter | _TrackedTensor)
    )
    trackers = {id(value._art_tracker): value._art_tracker for value in tracked}
    for tracker in trackers.values():
        tracker.validate()
    if getattr(func, "__name__", "") in {
        "__format__",
        "__get__",
        "__hash__",
        "__len__",
        "__repr__",
        "__str__",
    }:
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **kwargs)

    markers: dict[int, torch.Tensor] = {}
    replacements: dict[int, torch.Tensor] = {}

    def replace(value: object) -> object:
        if isinstance(value, _TrackedParameter | _TrackedTensor):
            cached = replacements.get(id(value))
            if cached is not None:
                return cached
            tracker = value._art_tracker
            with torch._C.DisableTorchFunctionSubclass():
                if (
                    tracker.active
                    and isinstance(value, _TrackedParameter)
                    and value.requires_grad
                    and torch.is_grad_enabled()
                ):
                    marker = markers.get(id(tracker))
                    if marker is None:
                        marker = torch.zeros((), dtype=torch.bool)
                        markers[id(tracker)] = marker
                        tracker.record(marker)
                    result = _CustomSlotGraphSentinel.apply(
                        value.as_subclass(torch.Tensor), marker
                    )
                else:
                    result = value.as_subclass(torch.Tensor)
            replacements[id(value)] = result
            return result
        if isinstance(value, tuple):
            values = tuple(replace(item) for item in value)
            return type(value)(*values) if hasattr(value, "_fields") else values
        if isinstance(value, list):
            return [replace(item) for item in value]
        if isinstance(value, dict):
            return {key: replace(item) for key, item in value.items()}
        return value

    result = func(
        *cast(tuple[object, ...], replace(args)),
        **cast(dict[str, object], replace(kwargs)),
    )
    if markers and not any(
        isinstance(value, torch.Tensor) and value.requires_grad
        for value in _walk_objects(result)
    ):
        for marker in markers.values():
            marker.fill_(True)
    return result


def _graph_marker_is_live(
    marker_ref: weakref.ReferenceType[torch.Tensor],
) -> bool:
    marker = marker_ref()
    return marker is not None and (marker.numel() == 0 or not bool(marker.item()))


def _track_custom_object(
    custom: _CustomObject,
    tracker: _CustomTensorTracker,
) -> _CustomObject:
    if custom.kind == "parameter":
        source = cast(torch.nn.Parameter, custom.value)
        with torch.no_grad():
            value = _TrackedParameter(
                source.detach().clone(), tracker, source.requires_grad
            )
        value.__dict__.update(
            (key, item)
            for key, item in source.__dict__.items()
            if key != "_art_tracker"
        )
        value._art_tracker = tracker
        return _CustomObject(custom.kind, value, custom.generation)
    if custom.kind == "buffer":
        source = cast(torch.Tensor, custom.value)
        with torch.no_grad():
            value = _TrackedTensor(source.detach().clone(), tracker)
        return _CustomObject(custom.kind, value, custom.generation)

    module = cast(torch.nn.Module, custom.value)
    parameters: dict[int, torch.nn.Parameter] = {}
    buffers: dict[int, torch.Tensor] = {}
    for child in module.modules():
        for key, source in child._parameters.items():
            if source is None:
                continue
            value = parameters.get(id(source))
            if value is None:
                with torch.no_grad():
                    value = _TrackedParameter(
                        source.detach().clone(), tracker, source.requires_grad
                    )
                value.__dict__.update(
                    (attribute, item)
                    for attribute, item in source.__dict__.items()
                    if attribute != "_art_tracker"
                )
                value._art_tracker = tracker
                parameters[id(source)] = value
            child._parameters[key] = value
        for key, source in child._buffers.items():
            if source is None:
                continue
            value = buffers.get(id(source))
            if value is None:
                with torch.no_grad():
                    value = _TrackedTensor(source.detach().clone(), tracker)
                buffers[id(source)] = value
            child._buffers[key] = value
    return custom


def _custom_layout(
    name: str,
    custom: _CustomObject,
) -> tuple[
    tuple[tuple[str, ...], ...],
    tuple[tuple[str, ...], ...],
    tuple[str, ...],
    tuple[str, ...],
]:
    if custom.kind == "parameter":
        parameter = cast(torch.nn.Parameter, custom.value)
        return ((name,),), (), (), (name,) if parameter.requires_grad else ()
    if custom.kind == "buffer":
        return (), ((name,),), (name,), ()

    module = cast(torch.nn.Module, custom.value)
    parameter_groups: dict[int, list[str]] = {}
    trainable: list[str] = []
    for key, parameter in module.named_parameters(remove_duplicate=False):
        full_key = f"{name}.{key}"
        aliases = parameter_groups.setdefault(id(parameter), [])
        if not aliases and parameter.requires_grad:
            trainable.append(full_key)
        aliases.append(full_key)
    buffer_groups: dict[int, list[str]] = {}
    persistent: list[str] = []
    for prefix, child in module.named_modules():
        for key, buffer in child._buffers.items():
            if buffer is None:
                continue
            local_key = f"{prefix}.{key}" if prefix else key
            full_key = f"{name}.{local_key}"
            buffer_groups.setdefault(id(buffer), []).append(full_key)
            if key not in child._non_persistent_buffers_set:
                persistent.append(full_key)

    def normalize(groups: Mapping[int, Sequence[str]]) -> tuple[tuple[str, ...], ...]:
        return tuple(sorted(tuple(sorted(group)) for group in groups.values()))

    return (
        normalize(parameter_groups),
        normalize(buffer_groups),
        tuple(sorted(persistent)),
        tuple(sorted(trainable)),
    )


def _validate_custom_schema(
    name: str,
    custom: _CustomObject,
    record: Mapping[str, object],
) -> None:
    actual = (
        tuple(
            tuple(group) for group in cast(list[list[str]], record["parameter_aliases"])
        ),
        tuple(
            tuple(group) for group in cast(list[list[str]], record["buffer_aliases"])
        ),
        tuple(cast(list[str], record["persistent_buffer_keys"])),
        tuple(cast(list[str], record["trainable_keys"])),
    )
    if actual != _custom_layout(name, custom):
        raise TrainerRankSlotStateError(
            f"Custom checkpoint object {name!r} schema differs from its factory"
        )


def _custom_signature(
    name: str,
    custom: _CustomObject,
    values: Mapping[str, torch.Tensor],
) -> tuple[object, ...]:
    state = tuple(
        (key, tuple(value.shape), str(value.dtype)) for key, value in values.items()
    )
    return name, custom.kind, state, *_custom_layout(name, custom)


def _custom_named_parameters(
    name: str, custom: _CustomObject
) -> Iterator[tuple[str, torch.nn.Parameter]]:
    if custom.kind == "module":
        for key, parameter in cast(torch.nn.Module, custom.value).named_parameters():
            yield f"{name}.{key}", parameter
    elif custom.kind == "parameter":
        yield name, cast(torch.nn.Parameter, custom.value)


def _custom_state(custom: _CustomObject) -> dict[str, torch.Tensor]:
    if custom.kind == "module":
        return dict(cast(torch.nn.Module, custom.value).state_dict())
    return {"": cast(torch.Tensor, custom.value)}


def _load_custom_state(
    custom: _CustomObject,
    values: Mapping[str, torch.Tensor],
) -> None:
    if custom.kind == "module":
        module = cast(torch.nn.Module, custom.value)
        expected = module.state_dict()
        if set(values) != set(expected):
            raise TrainerRankSlotStateError(
                "Custom module tensor keys differ from checkpoint: "
                f"missing={sorted(set(expected) - set(values))[:8]} "
                f"unexpected={sorted(set(values) - set(expected))[:8]}"
            )
        for key, tensor in values.items():
            target = expected[key]
            if (
                tuple(tensor.shape) != tuple(target.shape)
                or tensor.dtype != target.dtype
            ):
                raise TrainerRankSlotStateError(
                    f"Custom module tensor {key!r} has shape/dtype "
                    f"{tuple(tensor.shape)}/{tensor.dtype}; expected "
                    f"{tuple(target.shape)}/{target.dtype}"
                )
        module.load_state_dict(values, strict=True)
        return
    if set(values) != {""}:
        raise TrainerRankSlotStateError(
            f"Custom {custom.kind} checkpoint must contain exactly one tensor"
        )
    target = cast(torch.Tensor, custom.value)
    tensor = values[""]
    if tuple(tensor.shape) != tuple(target.shape) or tensor.dtype != target.dtype:
        raise TrainerRankSlotStateError(
            f"Custom {custom.kind} has shape/dtype {tuple(target.shape)}/{target.dtype}; "
            f"checkpoint contains {tuple(tensor.shape)}/{tensor.dtype}"
        )
    with torch.no_grad():
        target.copy_(tensor.to(device=target.device))


def _validate_custom_optimizer_state(
    checkpoint: str,
    key: str,
    parameter: torch.nn.Parameter,
    state: "CustomOptimizerState",
) -> None:
    expected_shape = tuple(parameter.shape)
    tensors = {
        "master": state.master,
        "exp_avg": state.exp_avg,
        "exp_avg_sq": state.exp_avg_sq,
    }
    invalid = [
        name
        for name, tensor in tensors.items()
        if tuple(tensor.shape) != expected_shape or tensor.dtype != torch.float32
    ]
    if invalid or not math.isfinite(state.step) or state.step < 0:
        raise TrainerRankSlotStateError(
            f"Custom optimizer state for {checkpoint!r}/{key!r} is invalid; "
            f"expected FP32 tensors with shape {expected_shape} and a nonnegative "
            f"finite step (invalid={invalid}, step={state.step})."
        )


def _has_shared_labelled_positions(
    positions_by_item: Sequence[torch.Tensor],
    items: Sequence[_ForwardItem],
    packed_token_count: int = 0,
) -> bool:
    """True iff labelled items share any packed row (or repeat a row).

    Zero-overhead O(B log B) interval check on CPU in the disjoint ``R = 1.0x``
    case, with no GPU synchronization.
    """
    labelled_pos = [
        positions
        for item, positions in zip(items, positions_by_item, strict=True)
        if item.labels is not None and int(positions.numel()) > 0
    ]
    if len(labelled_pos) <= 1:
        return False
    total = sum(int(pos.numel()) for pos in labelled_pos)
    if packed_token_count > 0 and total > packed_token_count:
        return True
    if all(pos.device.type == "cpu" for pos in labelled_pos):
        seen_first: set[int] = set()
        intervals: list[tuple[int, int]] = []
        all_monotonic = True
        for pos in labelled_pos:
            first = int(pos[0])
            if first in seen_first:
                return True
            seen_first.add(first)
            last = int(pos[-1])
            length = int(pos.numel())
            if length > 1:
                if (
                    last - first + 1 == length and bool((pos[1:] == pos[:-1] + 1).all())
                ) or bool((pos[1:] > pos[:-1]).all()):
                    intervals.append((first, last))
                else:
                    all_monotonic = False
                    break
            else:
                intervals.append((first, last))
        if all_monotonic:
            intervals.sort()
            if all(
                intervals[index][0] > intervals[index - 1][1]
                for index in range(1, len(intervals))
            ):
                return False
        joined = torch.cat(labelled_pos)
        return int(joined.unique().numel()) < int(joined.numel())
    device = labelled_pos[0].device
    joined = torch.cat([pos.to(device=device) for pos in labelled_pos])
    return int(joined.unique().numel()) < int(joined.numel())


def _select_item_labels(
    labels: torch.Tensor,
    source_positions: torch.Tensor,
) -> torch.Tensor:
    length = int(source_positions.numel())
    if length == 0:
        return labels[:0]
    if (
        length == int(labels.shape[0])
        and source_positions.device.type == "cpu"
        and int(source_positions[0]) == 0
        and int(source_positions[-1]) == length - 1
        and (
            length == 1
            or bool((source_positions[1:] == source_positions[:-1] + 1).all())
        )
    ):
        return labels
    return labels.index_select(0, source_positions.to(device=labels.device))


def _cat_to_device(
    tensors: Sequence[torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    if not tensors:
        return torch.empty(0, dtype=torch.long, device=device)
    if len(tensors) == 1:
        return tensors[0].to(device=device, dtype=torch.long)
    first_device = tensors[0].device
    if all(tensor.device == first_device for tensor in tensors):
        return torch.cat(list(tensors)).to(device=device, dtype=torch.long)
    return torch.cat([tensor.to(device=device, dtype=torch.long) for tensor in tensors])


def _build_deduplicated_targets(
    *,
    positions_by_item: Sequence[torch.Tensor],
    labels_by_item: Sequence[torch.Tensor | None],
    device: torch.device,
    extra_local_positions: Sequence[torch.Tensor],
    local_token_uids: torch.Tensor | None = None,
    packed_token_count: int = 0,
    extra_global_positions: Sequence[torch.Tensor] = (),
) -> tuple[torch.Tensor, _DeduplicatedTargets] | None:
    """Deduplicate identical ``(packed_row, label)`` pairs across all labelled items.

    When ``local_token_uids`` is provided (CP > 1), deduplication runs in global
    packed coordinates so all CP ranks share one deterministic target table,
    allowing a single fused CP ``all_reduce`` over unique targets.
    """
    pos_parts: list[torch.Tensor] = []
    label_parts: list[torch.Tensor] = []
    item_meta: list[tuple[int, tuple[int, ...], int, int]] = []
    cursor = 0
    for index, (positions, labels) in enumerate(
        zip(positions_by_item, labels_by_item, strict=True)
    ):
        if labels is None:
            continue
        shape = tuple(labels.shape)
        numel = int(labels.numel())
        rows_n = int(labels.shape[0])
        item_meta.append((index, shape, cursor, cursor + numel))
        cursor += numel
        if numel == 0:
            continue
        cols = numel // rows_n
        if cols == 1:
            flat_pos = positions.reshape(-1)
        else:
            flat_pos = positions.reshape(-1, 1).expand(rows_n, cols).reshape(-1)
        pos_parts.append(flat_pos)
        label_parts.append(labels.reshape(-1))

    if not label_parts:
        return None

    all_pos = _cat_to_device(pos_parts, device)
    all_labels = _cat_to_device(label_parts, device)
    max_label = (1 << 32) - 1
    in_range = (all_labels >= 0) & (all_labels < max_label)
    norm_labels = torch.where(in_range, all_labels, -1)
    # Encode non-ignored (pos, label) into non-negative int64 keys and ignored
    # (-100) labels into -1, which sorts uniquely to index 0 when present.
    keys = torch.where(
        all_labels != -100,
        (all_pos << 32) | (norm_labels + 1),
        -1,
    )
    del all_pos, all_labels, in_range, norm_labels

    unique_keys, item_indices = torch.unique(keys, sorted=True, return_inverse=True)
    del keys

    has_ignored = bool(
        int(unique_keys.numel()) > 0 and int(unique_keys[0].item()) == -1
    )
    valid_unique_keys = unique_keys[1:] if has_ignored else unique_keys
    table_size = int(valid_unique_keys.numel())
    if table_size == 0:
        return None
    unique_pos = valid_unique_keys >> 32
    unique_labels = (valid_unique_keys & 0xFFFFFFFF) - 1
    del unique_keys, valid_unique_keys

    if not has_ignored:
        item_slices = tuple(
            (index, shape, start, end, end > start)
            for index, shape, start, end in item_meta
        )
    else:
        item_has_valid = torch.stack(
            [
                (item_indices[start:end] != 0).any()
                if end > start
                else torch.tensor(False, device=device)
                for _, _, start, end in item_meta
            ]
        ).tolist()
        projected_set: torch.Tensor | None = None
        slices_list: list[tuple[int, tuple[int, ...], int, int, bool]] = []
        for (index, shape, start, end), has_valid in zip(
            item_meta, item_has_valid, strict=True
        ):
            if end == start:
                overlaps = False
            elif has_valid:
                overlaps = True
            else:
                if projected_set is None:
                    extra = (
                        extra_global_positions
                        if local_token_uids is not None
                        else extra_local_positions
                    )
                    proj_parts = [
                        unique_pos,
                        *[
                            p.to(device=device, dtype=torch.long)
                            for p in extra
                            if int(p.numel()) > 0
                        ],
                    ]
                    projected_set = torch.cat(proj_parts).unique(sorted=True)
                item_pos = positions_by_item[index].to(device=device, dtype=torch.long)
                overlaps = bool(torch.isin(item_pos, projected_set).any().item())
            slices_list.append((index, shape, start, end, overlaps))
        item_slices = tuple(slices_list)

    if local_token_uids is not None:
        flat_uids = local_token_uids.reshape(-1).to(device=device, dtype=torch.long)
        valid_uid_local = torch.nonzero(flat_uids >= 0, as_tuple=False).reshape(-1)
        valid_uid_global = flat_uids.index_select(0, valid_uid_local)
        global_to_local = torch.full(
            (packed_token_count,), -1, dtype=torch.long, device=device
        )
        if int(valid_uid_global.numel()):
            global_to_local.index_copy_(0, valid_uid_global, valid_uid_local)
        mapped_local_rows = global_to_local.index_select(0, unique_pos)
        local_to_global: torch.Tensor | None = torch.nonzero(
            mapped_local_rows >= 0, as_tuple=False
        ).reshape(-1)
        local_unique_rows = mapped_local_rows.index_select(0, local_to_global)
        local_unique_labels = unique_labels.index_select(0, local_to_global)
        del (
            flat_uids,
            valid_uid_local,
            valid_uid_global,
            global_to_local,
            mapped_local_rows,
        )
        if int(local_unique_rows.numel()) > 1:
            order = local_unique_rows.argsort(stable=True)
            local_unique_rows = local_unique_rows.index_select(0, order)
            local_unique_labels = local_unique_labels.index_select(0, order)
            local_to_global = local_to_global.index_select(0, order)
            del order
    else:
        local_to_global = None
        local_unique_rows = unique_pos
        local_unique_labels = unique_labels

    non_empty_extra = [p for p in extra_local_positions if int(p.numel()) > 0]
    if not non_empty_extra:
        if int(local_unique_rows.numel()):
            row_tensor, row_offsets = torch.unique_consecutive(
                local_unique_rows, return_inverse=True
            )
        else:
            row_tensor = torch.empty(0, dtype=torch.long, device=device)
            row_offsets = torch.empty(0, dtype=torch.long, device=device)
    else:
        parts = (
            [local_unique_rows, *non_empty_extra]
            if int(local_unique_rows.numel())
            else non_empty_extra
        )
        row_tensor = torch.cat(parts).unique(sorted=True)
        row_offsets = (
            torch.searchsorted(row_tensor, local_unique_rows)
            if int(local_unique_rows.numel())
            else torch.empty(0, dtype=torch.long, device=device)
        )

    num_rows = int(row_tensor.numel())
    num_chunks = (num_rows + _HEAD_CHUNK_TOKENS - 1) // _HEAD_CHUNK_TOKENS
    if int(row_offsets.numel()) == 0:
        chunk_bounds = (0,) * (num_chunks + 1)
        rows_ascending = (True,) * num_chunks
    else:
        edges = torch.arange(
            0, num_rows, _HEAD_CHUNK_TOKENS, dtype=torch.long, device=device
        )
        edges = torch.cat(
            (edges, torch.tensor((num_rows,), dtype=torch.long, device=device))
        )
        bounds_t = torch.searchsorted(row_offsets, edges)
        dup = torch.zeros(int(row_offsets.numel()), dtype=torch.long, device=device)
        if int(row_offsets.numel()) > 1:
            dup[1:] = (row_offsets[1:] == row_offsets[:-1]).to(torch.long)
        dup_cs = dup.cumsum(0)
        starts_t = bounds_t[:-1]
        ends_t = bounds_t[1:]
        max_idx = int(row_offsets.numel()) - 1
        dup_at_end = dup_cs.index_select(0, (ends_t - 1).clamp(min=0, max=max_idx))
        dup_at_start = dup_cs.index_select(0, starts_t.clamp(min=0, max=max_idx))
        chunk_has_dup = (ends_t - starts_t > 1) & (dup_at_end > dup_at_start)
        meta_cpu = torch.cat((bounds_t, (~chunk_has_dup).to(torch.long))).tolist()
        chunk_bounds = tuple(meta_cpu[: num_chunks + 1])
        rows_ascending = tuple(bool(v) for v in meta_cpu[num_chunks + 1 :])

    return row_tensor, _DeduplicatedTargets(
        row_offsets=row_offsets,
        labels=local_unique_labels,
        chunk_bounds=chunk_bounds,
        rows_ascending=rows_ascending,
        table_size=table_size,
        has_ignored=has_ignored,
        item_indices=item_indices,
        item_slices=item_slices,
        local_to_global=local_to_global,
    )


def _scatter_deduplicated_logprobs(
    unique_logprobs: torch.Tensor,
    dedup: _DeduplicatedTargets,
    target_logprobs: list[torch.Tensor | None],
    *,
    device: torch.device,
) -> None:
    if dedup.has_ignored:
        table = torch.cat(
            (unique_logprobs.new_zeros((1,)), unique_logprobs),
            dim=0,
        )
    else:
        table = unique_logprobs

    all_active = all(
        overlaps and end > start for _, _, start, end, overlaps in dedup.item_slices
    )
    if all_active:
        all_selected = table.index_select(0, dedup.item_indices)
        lengths = [end - start for _, _, start, end, _ in dedup.item_slices]
        for (item_index, shape, _, _, _), part in zip(
            dedup.item_slices, all_selected.split(lengths), strict=True
        ):
            target_logprobs[item_index] = part.reshape(shape)
        return

    for item_index, shape, start, end, overlaps in dedup.item_slices:
        if not overlaps or end == start:
            target_logprobs[item_index] = torch.zeros(
                shape, device=device, dtype=torch.float32
            )
        else:
            target_logprobs[item_index] = table.index_select(
                0, dedup.item_indices[start:end]
            ).reshape(shape)


def _chunk_targets(
    selections: Sequence[tuple[torch.Tensor, torch.Tensor]],
    labels: Sequence[torch.Tensor | None],
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """(chunk row, label) pairs of every item's labels on a head chunk.

    Items follow in order, each row's labels (``labels.reshape(rows, -1)``)
    in row-major order, so each item's target logits are one contiguous run.
    """
    pair_rows, pair_labels = [], []
    for (_, chunk_offsets), item_labels in zip(selections, labels, strict=True):
        if item_labels is None:
            continue
        flat = item_labels.reshape(int(item_labels.shape[0]), -1)
        pair_rows.append(chunk_offsets.reshape(-1, 1).expand_as(flat).reshape(-1))
        pair_labels.append(flat.reshape(-1))
    if not pair_rows:
        return None
    return torch.cat(pair_rows), torch.cat(pair_labels)


def _local_targets(
    local_logits: torch.Tensor,
    targets: tuple[torch.Tensor, torch.Tensor] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(chunk row, local column) pairs; column -1 for an ignored (-100) label or
    one in another tensor-parallel rank's vocabulary shard."""
    if targets is None:
        empty = torch.empty(0, dtype=torch.long, device=local_logits.device)
        return empty, empty
    rows, labels = targets
    start, _ = _vocab_range(local_logits)
    columns = labels - start
    owned = (labels != -100) & (columns >= 0) & (columns < int(local_logits.shape[1]))
    return rows, columns.masked_fill(~owned, -1)


def _with_topk_targets(
    targets: tuple[torch.Tensor, torch.Tensor],
    tokens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``targets`` followed by every row's local top-k ``tokens``, row-major."""
    rows = torch.arange(int(tokens.shape[0]), device=tokens.device)
    return (
        torch.cat((targets[0], rows.repeat_interleave(int(tokens.shape[1])))),
        torch.cat((targets[1], tokens.reshape(-1))),
    )


def _target_logprobs(
    target_logits: torch.Tensor,
    labels: torch.Tensor,
    log_z: torch.Tensor,
) -> torch.Tensor:
    target_logits = target_logits.reshape(labels.shape)
    log_z = log_z.reshape(int(log_z.shape[0]), *((1,) * (int(labels.ndim) - 1)))
    return (target_logits - log_z).masked_fill(labels == -100, 0.0)


def _anchor_disconnected_outputs(
    target_logprobs: list[torch.Tensor | None],
    top_k: list[TopK | None],
    hidden_by_row: torch.Tensor,
) -> tuple[list[torch.Tensor | None], list[TopK | None]]:
    if not hidden_by_row.requires_grad:
        return target_logprobs, top_k
    anchor: torch.Tensor | None = None

    def anchor_tensor(tensor: torch.Tensor) -> torch.Tensor:
        nonlocal anchor
        if tensor.requires_grad:
            return tensor
        if anchor is None:
            anchor = hidden_by_row.reshape(-1)[:1].float().sum() * 0.0
        return tensor + anchor

    for index, logprobs in enumerate(target_logprobs):
        if logprobs is not None:
            target_logprobs[index] = anchor_tensor(logprobs)
    for index, item in enumerate(top_k):
        if item is not None:
            top_k[index] = TopK(anchor_tensor(item.logprobs), item.tokens)
    return target_logprobs, top_k


def _try_triton_local_topk_stats(
    local_logits: torch.Tensor,
    *,
    k: int,
    targets: tuple[torch.Tensor, torch.Tensor],
    rows_ascending: bool = False,
    required: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    if k <= 0 or k > int(
        os.environ.get("ART_TRAINER_RANK_TRITON_FUSED_TOPK_MAX", "10")
    ):
        return None
    return cast(
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        | None,
        _try_triton_stats(
            "local_topk_stats",
            local_logits,
            k=min(k, int(local_logits.shape[1])),
            targets=targets,
            rows_ascending=rows_ascending,
            required=required,
        ),
    )


def _triton_stats_enabled(cuda: bool, rows: int) -> bool:
    """Whether ``_try_triton_stats`` attempts the kernel for a ``rows`` chunk."""
    return (
        cuda
        and os.environ.get("ART_TRAINER_RANK_TRITON_TOPK", "1").lower()
        not in {"0", "false"}
        and rows >= int(os.environ.get("ART_TRAINER_RANK_TRITON_MIN_ROWS", "64"))
    )


@lru_cache(maxsize=None)
def _triton_stats_importable() -> bool:
    try:
        from art.trainer_rank import topk  # noqa: F401
    except Exception:
        return False
    return True


def _triton_head_stats_available(rank: Any) -> bool:
    """Whether the head statistics kernels can run on this rank at all."""
    return (
        _triton_stats_enabled(rank.device.type == "cuda", 1 << 62)
        and _triton_stats_importable()
    )


def _triton_head_stats(rank: Any, rows: int, vocabulary: int) -> bool:
    """The head statistics path a ``rows`` x ``vocabulary`` chunk takes, for admission.

    Mirrors ``_try_triton_stats``'s attempt predicate plus kernel
    importability. A kernel that imports but fails at run time falls back
    (unless ART_TRAINER_RANK_TRITON_TOPK=strict makes that fatal); the first
    such wave was priced for the kernel, and ``_local_head_stats`` then
    records that chunk shape, priced for the fallback until a kernel succeeds
    at it again.
    """
    return (
        _triton_stats_enabled(rank.device.type == "cuda", rows)
        and (rows, vocabulary) not in getattr(rank, "_triton_head_stats_failures", ())
        and _triton_stats_importable()
    )


def _try_triton_stats(
    name: str,
    local_logits: torch.Tensor,
    *,
    required: bool = False,
    **kwargs: object,
) -> object | None:
    if not _triton_stats_enabled(local_logits.is_cuda, int(local_logits.shape[0])):
        return None
    try:
        from art.trainer_rank import topk

        return getattr(topk, name)(local_logits, **kwargs)
    except Exception:
        # A recorded kernel must replay without fallback, including letting
        # checkpoint's early-stop exception reach its recomputation hook.
        if (
            required
            or os.environ.get("ART_TRAINER_RANK_TRITON_TOPK", "1").lower() == "strict"
        ):
            raise
        return None


def _vocab_parallel_topk_from_local(
    local_values: torch.Tensor,
    local_tokens: torch.Tensor,
    *,
    k: int,
    log_z: torch.Tensor,
    vocab_start: int,
) -> TopK:
    local_k = min(k, int(local_values.shape[1]))
    local_values = local_values[:, :local_k]
    local_tokens = local_tokens[:, :local_k] + vocab_start

    from megatron.core import parallel_state as ps

    tp_size = int(ps.get_tensor_model_parallel_world_size())
    if tp_size <= 1:
        return TopK(
            logprobs=local_values - log_z.unsqueeze(1),
            tokens=local_tokens,
        )

    from megatron.core import tensor_parallel

    group = ps.get_tensor_model_parallel_group(check_initialized=False)
    values = cast(
        torch.Tensor,
        tensor_parallel.gather_from_tensor_model_parallel_region(
            local_values,
            group=group,
        ),
    )
    gathered_tokens = [torch.empty_like(local_tokens) for _ in range(tp_size)]
    dist.all_gather(gathered_tokens, local_tokens, group=group)
    tokens = torch.cat(gathered_tokens, dim=1)
    top_values, top_offsets = torch.topk(values, k=k, dim=-1)
    return TopK(
        logprobs=top_values - log_z.unsqueeze(1),
        tokens=tokens.gather(1, top_offsets),
    )


# Row sub-chunks per head chunk for the bounded eager statistics: one FP32
# sub-chunk is 2 * ceil(rows / 64) / rows of a BF16 chunk buffer: 1/32 when the
# rows divide by 64, more otherwise (the estimator prices the ceiling).
_EAGER_STATS_SUBCHUNKS = 64


class _EagerLocalStats(torch.autograd.Function):
    """The statistics kernel's (local max, local sum, target logits) contract,
    computed eagerly.

    The logits are processed in up to ``_EAGER_STATS_SUBCHUNKS`` row sub-chunks
    of ceil(rows / 64) rows each through one owned FP32 work buffer, beside
    the logits in forward and beside the logits and their gradient in
    backward: the kernel path's buffers (topk._LocalStatsFunction) plus that
    buffer, instead of the unchunked fallback's seven. The logits are never
    written. Rows are independent; the caller's rescale of local sums to the
    global maximum equals the unchunked fallback in exact arithmetic, and
    FP32 rounding may differ when ranks' local maxima differ.
    """

    @staticmethod
    def forward(
        ctx: Any,
        logits: torch.Tensor,
        target_rows: torch.Tensor,
        target_columns: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = int(logits.shape[0])
        step = max(1, -(-rows // _EAGER_STATS_SUBCHUNKS))
        local_max = logits.max(dim=-1).values.float()
        local_sum = torch.empty_like(local_max)
        work = torch.empty(
            (min(step, rows), int(logits.shape[1])),
            dtype=torch.float32,
            device=logits.device,
        )
        for start in range(0, rows, step):
            stop = min(start + step, rows)
            block = work[: stop - start]
            block.copy_(logits[start:stop])  # owned: FP32 logits stay intact
            block.sub_(local_max[start:stop, None]).exp_()
            local_sum[start:stop] = block.sum(dim=-1)
        del work
        target_logits = gather_target_logits(logits, target_rows, target_columns)
        ctx.save_for_backward(logits, local_max, target_rows, target_columns)
        ctx.step = step
        return local_max, local_sum, target_logits

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        # As the kernel: the local max is a detached shift; the sum carries
        # exp(logits - local max) per row, each target logit its own gradient.
        _grad_local_max, grad_local_sum, grad_targets = grad_outputs
        logits, local_max, target_rows, target_columns = ctx.saved_tensors
        if grad_local_sum is None and grad_targets is None:
            return torch.zeros_like(logits), None, None
        rows, step = int(logits.shape[0]), int(ctx.step)
        # Grouped before the gradient exists: the grouping's sort workspace
        # never coincides with it.
        targets = _summed_target_gradients(
            logits.shape, target_rows, target_columns, grad_targets
        )
        grad, flat = _gradient_with_sink(logits, logits.dtype)
        work = torch.empty(
            (min(step, rows), int(logits.shape[1])),
            dtype=torch.float32,
            device=logits.device,
        )
        for start in range(0, rows, step):
            stop = min(start + step, rows)
            block = work[: stop - start]
            if grad_local_sum is None:
                block.zero_()
            else:
                block.copy_(logits[start:stop])  # owned: the saved logits stay intact
                block.sub_(local_max[start:stop, None]).exp_()
                block.mul_(grad_local_sum[start:stop, None])
            grad[start:stop] = block
            del block  # a view: it would keep the work buffer alive
        # Target slots per piece: their transient vectors (under 32 B per
        # slot) fit in the work buffer's place.
        piece = max(1, work.numel() // 8)
        del work
        if targets is not None:
            offsets, summed = targets
            del targets
            for low in range(0, int(offsets.numel()), piece):
                _store_target_gradients(
                    flat,
                    logits,
                    local_max,
                    grad_local_sum,
                    offsets[low : low + piece],
                    summed[low : low + piece],
                )
        return grad, None, None


def _eager_local_logsumexp_stats(
    local_logits: torch.Tensor,
    targets: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if targets is None:
        targets = _local_targets(local_logits, None)
    stats = _EagerLocalStats.apply(local_logits, *targets)
    return cast(tuple[torch.Tensor, torch.Tensor, torch.Tensor], stats)


class _LocalExpSum(torch.autograd.Function):
    """The unchunked FP32 fallback's (global max, local exp sum, target logits).

    Forward keeps the fallback's FP32 copy, subtraction and exponential
    (admission prices its seven buffers). Backward forms the sum's gradient,
    exp(logits - global max) per row, in one owned FP32 buffer, adds each
    target logit's gradient there and stores once in the logits' dtype.
    """

    @staticmethod
    def forward(
        ctx: Any,
        logits: torch.Tensor,
        target_rows: torch.Tensor,
        target_columns: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        values = logits.float()
        global_max = _all_reduce_tensor_parallel_max(values.max(dim=-1).values)
        local_sum = _local_vocab_exp_sum(values, global_max)
        target_logits = gather_target_logits(values, target_rows, target_columns)
        ctx.save_for_backward(logits, global_max, target_rows, target_columns)
        ctx.mark_non_differentiable(global_max)
        return global_max, local_sum, target_logits

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        _grad_global_max, grad_local_sum, grad_targets = grad_outputs
        logits, global_max, target_rows, target_columns = ctx.saved_tensors
        targets = _summed_target_gradients(
            logits.shape, target_rows, target_columns, grad_targets
        )
        grad, flat = _gradient_with_sink(logits, torch.float32)
        if grad_local_sum is None:
            grad.zero_()
        else:
            grad.copy_(logits)  # owned: FP32 logits stay intact
            grad.sub_(global_max[:, None]).exp_().mul_(grad_local_sum[:, None])
        if targets is not None:
            offsets, summed = targets
            flat.index_put_((offsets,), summed, accumulate=True)
        return grad.to(logits.dtype), None, None


def _vocab_parallel_log_z(
    local_logits: torch.Tensor,
    targets: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The FP32 fallback's log-normalizer and FP32 target logits (``targets``
    holds chunk rows and local columns, as ``_local_targets`` returns)."""
    normalizer, target_logits = _vocab_parallel_log_z_parts(local_logits, targets)
    return _head_log_z(normalizer), target_logits


def _head_log_z(
    normalizer: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
) -> torch.Tensor:
    global_max, local_sum, scale = normalizer
    global_sum = _all_reduce_tensor_parallel_sum(
        local_sum if scale is None else local_sum * scale
    )
    return global_max + torch.log(global_sum)


def _vocab_parallel_log_z_parts(
    local_logits: torch.Tensor,
    targets: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None], torch.Tensor]:
    if targets is None:
        targets = _local_targets(local_logits, None)
    global_max, local_sum, target_logits = _LocalExpSum.apply(local_logits, *targets)
    return (global_max, local_sum, None), target_logits


def _summed_target_gradients(
    shape: torch.Size,
    target_rows: torch.Tensor,
    target_columns: torch.Tensor,
    gradients: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The owned targets of a ``shape`` gradient as (flat offsets, FP32
    gradients summed per offset), or None without target gradients.

    One slot per target, without a host synchronization: the distinct
    offsets ascend, each beside its repeats' sum (accumulated in a
    deterministic order), and the remaining slots hold ``shape.numel()``,
    one past the gradient, as do unowned (-1) columns."""
    if gradients is None or not int(target_rows.numel()):
        return None
    numel, vocab = shape.numel(), int(shape[1])
    flat = torch.where(target_columns >= 0, target_rows * vocab + target_columns, numel)
    flat, order = flat.sort(stable=True)
    segments = torch.zeros_like(flat)
    torch.cumsum(flat[1:] != flat[:-1], dim=0, out=segments[1:])
    summed = torch.zeros(flat.shape, dtype=torch.float32, device=flat.device)
    summed.index_put_((segments,), gradients.float()[order], accumulate=True)
    del order
    offsets = torch.full_like(flat, numel).scatter_(0, segments, flat)
    return offsets, summed


def _store_target_gradients(
    flat: torch.Tensor,
    logits: torch.Tensor,
    local_max: torch.Tensor,
    grad_local_sum: torch.Tensor | None,
    offsets: torch.Tensor,
    summed: torch.Tensor,
) -> None:
    """Store each target element of the bounded statistics' gradient again:
    its FP32 softmax gradient, formed as the row sub-chunk formed it, plus
    the targets' summed FP32 gradient, rounded once into ``flat``."""
    positions = offsets.clamp(max=logits.numel() - 1)
    values = logits.reshape(-1)[positions].float()
    rows = positions.div_(int(logits.shape[1]), rounding_mode="floor")
    if grad_local_sum is None:
        values.zero_()
    else:
        values.sub_(local_max[rows]).exp_().mul_(grad_local_sum[rows])
    del positions, rows
    flat.index_put_((offsets,), values.add_(summed).to(flat.dtype))


def _gradient_with_sink(
    logits: torch.Tensor, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """An uninitialized ``logits``-shaped gradient, and its flat storage with
    one more element, where the unused target slots write."""
    numel = logits.numel()
    flat = torch.empty(numel + 1, dtype=dtype, device=logits.device)
    return flat[:numel].view(logits.shape), flat


def _local_vocab_exp_sum(
    local_logits: torch.Tensor,
    global_max: torch.Tensor,
) -> torch.Tensor:
    return torch.exp(local_logits.float() - global_max.unsqueeze(1)).sum(dim=-1)


def _vocab_range(local_logits: torch.Tensor) -> tuple[int, int]:
    from megatron.core import parallel_state as ps

    local_size = int(local_logits.shape[1])
    rank = int(ps.get_tensor_model_parallel_rank())
    start = rank * local_size
    return start, start + local_size


def _all_reduce_tensor_parallel_sum(tensor: torch.Tensor) -> torch.Tensor:
    from megatron.core import parallel_state as ps

    if int(ps.get_tensor_model_parallel_world_size()) <= 1:
        return tensor
    from megatron.core import tensor_parallel

    return cast(
        torch.Tensor,
        tensor_parallel.reduce_from_tensor_model_parallel_region(
            tensor,
            group=ps.get_tensor_model_parallel_group(check_initialized=False),
        ),
    )


def _all_reduce_tensor_parallel_max(tensor: torch.Tensor) -> torch.Tensor:
    from megatron.core import parallel_state as ps

    if int(ps.get_tensor_model_parallel_world_size()) <= 1:
        return tensor
    output = tensor.clone()
    dist.all_reduce(
        output,
        op=dist.ReduceOp.MAX,
        group=ps.get_tensor_model_parallel_group(check_initialized=False),
    )
    return output


def _row_match(
    positions: torch.Tensor,
    rows: torch.Tensor,
    *,
    chunk_tokens: int,
) -> _RowMatch:
    row_offsets = torch.searchsorted(rows, positions)
    in_bounds = row_offsets < int(rows.numel())
    source_offsets = torch.arange(
        int(positions.numel()), device=positions.device, dtype=torch.long
    )[in_bounds]
    row_offsets = row_offsets[in_bounds]
    keep = rows.index_select(0, row_offsets) == positions.index_select(
        0, source_offsets
    )
    source_offsets, row_offsets = source_offsets[keep], row_offsets[keep]
    if int(row_offsets.numel()) > 1:
        order = row_offsets.argsort()
        source_offsets = source_offsets.index_select(0, order)
        row_offsets = row_offsets.index_select(0, order)
    return (
        source_offsets,
        row_offsets,
        _chunk_boundaries(
            row_offsets,
            end=int(rows.numel()),
            chunk_tokens=chunk_tokens,
        ),
    )


def _chunk_boundaries(
    offsets: torch.Tensor,
    *,
    end: int,
    chunk_tokens: int,
) -> tuple[int, ...]:
    edges = torch.arange(0, end, chunk_tokens, dtype=torch.long)
    edges = torch.cat((edges, torch.tensor((end,), dtype=torch.long)))
    return tuple(torch.searchsorted(offsets, edges).tolist())


def _select_positions(values: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    if int(positions.numel()) == 0:
        return values[:0]
    return values.index_select(0, positions.to(device=values.device))


def _batch_seq_logits(logits: torch.Tensor, *, seq_len: int) -> torch.Tensor:
    if int(logits.ndim) != 3:
        raise RuntimeError(
            f"expected logits with shape [B, S, V] or [S, B, V], got {tuple(logits.shape)}"
        )
    if int(logits.shape[0]) == 1 and int(logits.shape[1]) == seq_len:
        return logits
    if int(logits.shape[0]) == seq_len and int(logits.shape[1]) == 1:
        return logits.transpose(0, 1).contiguous()
    raise RuntimeError(
        f"logits do not match sequence length {seq_len}: {tuple(logits.shape)}"
    )


def _materialize(inputs: ForwardInputs) -> ForwardInputs:
    if isinstance(inputs, ForwardInput):
        return inputs
    return [_materialize(item) for item in _nested_forward_children(inputs)]


def _is_forward_input(inputs: ForwardInputs) -> TypeIs[AnyForwardInput]:
    return isinstance(inputs, ForwardInput)


def _flatten(inputs: ForwardInputs) -> Iterator[AnyForwardInput]:
    if _is_forward_input(inputs):
        yield inputs
        return
    for item in _nested_forward_children(inputs):
        yield from _flatten(item)


def _unflatten(
    template: ForwardInputs, outputs: Iterator[AnyForwardOutput]
) -> ForwardOutputs:
    if isinstance(template, ForwardInput):
        return next(outputs)
    return [_unflatten(item, outputs) for item in _nested_forward_children(template)]


def _nested_forward_children(inputs: ForwardInputs) -> Iterator[ForwardInputs]:
    if isinstance(inputs, Mapping):
        raise TypeError(
            "dict was passed directly to TrainerRank; gather or materialize the "
            "values into a list/tuple so nested forward output ordering is explicit"
        )
    if isinstance(inputs, str | bytes):
        raise TypeError(
            "TrainerRank forward inputs must be ForwardInput objects or nested "
            "iterables of ForwardInput objects, not strings"
        )
    try:
        return iter(cast(Iterable[ForwardInputs], inputs))
    except TypeError as exc:
        raise TypeError(
            "TrainerRank forward inputs must be ForwardInput objects or nested "
            "iterables of ForwardInput objects"
        ) from exc


__all__ = [
    "AdamParams",
    "ForwardInput",
    "ForwardOutput",
    "MicroBatch",
    "MicroBatchStats",
    "TopK",
    "TrainerRank",
    "TrainerRankMemoryError",
    "TrainerRankSlotStateError",
]
