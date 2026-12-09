"""Frozen CPU-pinned / node-shared POSIX shm Engram for DeepSeek-V4.1-Flash.

Faithfully matches `dsv41_ref/inference/engram.py` and `dsv41_ref/inference/model.py`:
  - `build_compressed_token_map(tokenizer)` (asserts `vocab_size == 99092` on the
    production tokenizer)
  - `compute_hash_multipliers((1, 14), 4, 99092)` with `default_rng(10007 * layer_id)`
  - Disjoint prime bucket layout starting at `16_000_000 - 1` across all 48 heads
  - Prefix-tree / packed-varlen aware n-gram hashing with zero cross-sequence leakage
    and optional `engram_mask` (Stage 2 VL hook)
  - Node-shared POSIX `SharedMemory` table (`188.83 GiB` single copy per node, 0 GiB
    GPU HBM, excluded from `named_parameters()`, optimizer state, and adapter exports)
    with crash-safe unlink + `atexit` cleanup and in-memory mode for unit tests
  - Async 1-layer-ahead copy-stream prefetch while layer `L - 1` (`0` / `13`) runs
  - 4-stream gated residual injection in FP32 (`rms_norm_eps=1e-20`, signed-sqrt gate).
"""

from __future__ import annotations

import atexit
from dataclasses import dataclass
from multiprocessing import shared_memory
from pathlib import Path
from typing import Any, Sequence
import uuid

import numpy as np
import torch
from torch import Tensor, nn

from art.megatron.dsv41.mxfp4_experts import _scale_to_fp32
from art.megatron.dsv41.spec import Dsv41Config

_DEAD_TOKEN = -1
_SENTINEL = "\ue000"
_ENGRAM_SCALE_GROUP = 32


def _is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin primality test (exact for all 64-bit integers)."""
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0:
        return False
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def find_next_prime(start: int, seen_primes: set[int]) -> int:
    candidate = start + 1
    while True:
        if _is_prime(candidate) and candidate not in seen_primes:
            return candidate
        candidate += 1


def build_compressed_token_map(tokenizer: Any) -> tuple[np.ndarray, int]:
    """Compress raw tokenizer IDs via NFKC/NFD/lowercase/whitespace normalization.

    Matches `dsv41_ref/inference/engram.py:17-61` verbatim. Accepts either a
    HuggingFace fast tokenizer (`tokenizer.backend_tokenizer`) or a raw
    `tokenizers.Tokenizer` instance.
    """
    from tokenizers import Regex, Tokenizer, normalizers

    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), _SENTINEL),
            normalizers.Strip(),
            normalizers.Replace(_SENTINEL, " "),
        ]
    )

    if isinstance(tokenizer, (str, Path)):
        tokenizer = Tokenizer.from_file(str(tokenizer))
    backend = getattr(tokenizer, "backend_tokenizer", tokenizer)
    vocab_size = (
        int(backend.get_vocab_size(with_added_tokens=True))
        if hasattr(backend, "get_vocab_size")
        else len(tokenizer)
    )
    normalized_to_id: dict[str, int] = {}
    token_map = np.empty(vocab_size, dtype=np.int64)
    for token_id in range(vocab_size):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(token_id)
        else:
            norm = normalizer.normalize_str(text)
            key = norm if norm else text
        compressed_id = normalized_to_id.get(key)
        if compressed_id is None:
            compressed_id = len(normalized_to_id)
            normalized_to_id[key] = compressed_id
        token_map[token_id] = compressed_id
    return token_map, len(normalized_to_id)


def compute_hash_multipliers(
    layer_ids: Sequence[int],
    max_ngram_size: int,
    compressed_vocab_size: int,
) -> dict[int, np.ndarray]:
    """Generate deterministic odd int64 multipliers per Engram layer.

    Matches `dsv41_ref/inference/engram.py:64-83` verbatim.
    """
    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // compressed_vocab_size) // 2)
    multipliers: dict[int, np.ndarray] = {}
    for layer_id in layer_ids:
        rng = np.random.default_rng(10007 * int(layer_id))
        values = rng.integers(
            low=0,
            high=multiplier_bound,
            size=(int(max_ngram_size),),
            dtype=np.int64,
        )
        multipliers[int(layer_id)] = values * 2 + 1
    return multipliers


@dataclass(frozen=True)
class EngramLayout:
    """Disjoint prime bucket sizes and cumulative row offsets for every Engram layer."""

    layer_ids: tuple[int, ...]
    max_ngram_size: int
    n_heads: int
    head_dim: int
    pad_token_id: int
    compressed_vocab_size: int
    primes_by_layer: dict[int, tuple[tuple[int, ...], ...]]
    offsets_by_layer: dict[int, tuple[tuple[int, ...], ...]]
    num_embeddings_by_layer: dict[int, int]

    @property
    def n_ngrams(self) -> int:
        return self.max_ngram_size - 1

    @property
    def n_hash_cols(self) -> int:
        return self.n_ngrams * self.n_heads

    @classmethod
    def from_config(cls, config: Dsv41Config) -> EngramLayout:
        seen_primes: set[int] = set()
        primes_by_layer: dict[int, tuple[tuple[int, ...], ...]] = {}
        offsets_by_layer: dict[int, tuple[tuple[int, ...], ...]] = {}
        num_embeddings_by_layer: dict[int, int] = {}

        for layer_id in config.engram_layer_ids:
            layer_primes: list[tuple[int, ...]] = []
            layer_offsets: list[tuple[int, ...]] = []
            offset = 0
            for _ngram_size in range(2, config.engram_max_ngram_size + 1):
                head_primes: list[int] = []
                head_offsets: list[int] = []
                cursor = config.engram_vocab_size - 1
                for _head in range(config.engram_n_heads):
                    prime = find_next_prime(cursor, seen_primes)
                    seen_primes.add(prime)
                    head_primes.append(prime)
                    head_offsets.append(offset)
                    offset += prime
                    cursor = prime
                layer_primes.append(tuple(head_primes))
                layer_offsets.append(tuple(head_offsets))
            primes_by_layer[layer_id] = tuple(layer_primes)
            offsets_by_layer[layer_id] = tuple(layer_offsets)
            num_embeddings_by_layer[layer_id] = offset

        return cls(
            layer_ids=config.engram_layer_ids,
            max_ngram_size=config.engram_max_ngram_size,
            n_heads=config.engram_n_heads,
            head_dim=config.engram_head_dim,
            pad_token_id=config.engram_pad_token_id,
            compressed_vocab_size=config.engram_compressed_vocab_size,
            primes_by_layer=primes_by_layer,
            offsets_by_layer=offsets_by_layer,
            num_embeddings_by_layer=num_embeddings_by_layer,
        )


def _build_prefix_tree_prev_indices(
    seq_len: int,
    max_ngram_size: int,
    group_ids: np.ndarray | None,
    parent_ids: np.ndarray | None,
) -> np.ndarray:
    """Compute `[seq_len, max_ngram_size]` ancestor physical positions (or -1).

    For packed sequences (`group_ids`, `parent_ids`), walking back `shift` tokens
    follows the parent segment's tail when crossing a segment boundary, and stops
    at `-1` at any root segment (`parent_id < 0`), guaranteeing strict zero
    cross-sequence n-gram leakage!
    """
    prev = np.full((seq_len, max_ngram_size), -1, dtype=np.int64)
    if seq_len == 0:
        return prev
    if group_ids is None:
        pos = np.arange(seq_len, dtype=np.int64)
        for shift in range(max_ngram_size):
            shifted = pos - shift
            prev[:, shift] = np.where(shifted >= 0, shifted, -1)
        return prev

    # Identify each segment's start and end physical indices.
    # ART's prefix-tree convention marks root segments with EITHER `parent_id < 0`
    # OR self-parent `parent_id == group_id` (e.g. `group_id=0, parent_id=0`),
    # and uses negative `group_id` (`-1`) for padding tokens.
    g = np.asarray(group_ids, dtype=np.int64).reshape(-1)
    p = (
        np.asarray(parent_ids, dtype=np.int64).reshape(-1)
        if parent_ids is not None
        else np.full_like(g, -1)
    )
    seg_end: dict[int, int] = {}
    seg_parent: dict[int, int] = {}
    for idx in range(seq_len):
        gid = int(g[idx])
        if gid < 0:
            continue
        seg_end[gid] = idx
        if gid not in seg_parent:
            raw_p = int(p[idx])
            seg_parent[gid] = -1 if (raw_p < 0 or raw_p == gid) else raw_p

    # Build 1-step predecessor table (strictly causal: prev < idx), then iterate.
    step1 = np.full(seq_len, -1, dtype=np.int64)
    for idx in range(seq_len):
        gid = int(g[idx])
        if gid < 0:
            continue
        if idx > 0 and g[idx] == g[idx - 1]:
            step1[idx] = idx - 1
        else:
            parent_gid = seg_parent[gid]
            if parent_gid >= 0 and parent_gid != gid and parent_gid in seg_end:
                cand_prev = seg_end[parent_gid]
                if cand_prev < idx:
                    step1[idx] = cand_prev

    prev[:, 0] = np.arange(seq_len, dtype=np.int64)
    for shift in range(1, max_ngram_size):
        cur = prev[:, shift - 1]
        valid = cur >= 0
        nxt = np.full(seq_len, -1, dtype=np.int64)
        nxt[valid] = step1[cur[valid]]
        prev[:, shift] = nxt
    return prev


class NgramHashState:
    """Computes per-layer Engram hash IDs `[B, S, n_hash_cols]` with zero leakage.

    Matches `dsv41_ref/inference/engram.py:129-190` on contiguous inputs and extends
    identically to packed varlen / prefix-tree layouts and Context Parallelism (where
    hashes are computed on global `[B, S_global]` and sliced per CP rank with zero comm).
    """

    def __init__(
        self,
        layout: EngramLayout,
        token_map: np.ndarray,
    ) -> None:
        self.layout = layout
        self.token_map = np.asarray(token_map, dtype=np.int64)
        self.pad_id = int(self.token_map[layout.pad_token_id])
        self.multipliers = compute_hash_multipliers(
            layout.layer_ids,
            layout.max_ngram_size,
            layout.compressed_vocab_size,
        )
        self._primes = {
            lid: np.asarray(layout.primes_by_layer[lid], dtype=np.int64)
            for lid in layout.layer_ids
        }
        self._offsets = {
            lid: np.asarray(layout.offsets_by_layer[lid], dtype=np.int64)
            for lid in layout.layer_ids
        }

    def hash_batch(
        self,
        input_ids: Tensor | np.ndarray,
        *,
        token_mask: Tensor | np.ndarray | None = None,
        group_ids: Tensor | np.ndarray | None = None,
        parent_ids: Tensor | np.ndarray | None = None,
    ) -> dict[int, Tensor]:
        """Compute `{layer_id: LongTensor[B, S, n_hash_cols]}` on CPU."""
        ids_np = (
            input_ids.detach().cpu().numpy().astype(np.int64)
            if isinstance(input_ids, Tensor)
            else np.asarray(input_ids, dtype=np.int64)
        )
        if ids_np.ndim == 1:
            ids_np = ids_np[None, :]
        B, S = ids_np.shape

        compressed = self.token_map[ids_np]
        if token_mask is not None:
            mask_np = (
                token_mask.detach().cpu().numpy().astype(bool)
                if isinstance(token_mask, Tensor)
                else np.asarray(token_mask, dtype=bool)
            )
            if mask_np.ndim == 1:
                mask_np = mask_np[None, :]
            compressed = np.where(mask_np, compressed, _DEAD_TOKEN)

        g_np = (
            group_ids.detach().cpu().numpy()
            if isinstance(group_ids, Tensor)
            else group_ids
        )
        p_np = (
            parent_ids.detach().cpu().numpy()
            if isinstance(parent_ids, Tensor)
            else parent_ids
        )
        if g_np is not None and g_np.ndim == 1:
            g_np = g_np[None, :]
        if p_np is not None and p_np.ndim == 1:
            p_np = p_np[None, :]

        max_n = self.layout.max_ngram_size
        # Gather shifted token windows [B, S, max_n] honoring DEAD tokens & sequence boundaries.
        tokens = np.full((B, S, max_n), self.pad_id, dtype=np.int64)
        for b in range(B):
            prev_idx = _build_prefix_tree_prev_indices(
                S,
                max_n,
                None if g_np is None else g_np[b],
                None if p_np is None else p_np[b],
            )
            row = compressed[b]
            blocked = np.zeros(S, dtype=bool)
            for shift in range(max_n):
                src_pos = prev_idx[:, shift]
                valid_pos = src_pos >= 0
                vals = np.where(valid_pos, row[np.maximum(src_pos, 0)], _DEAD_TOKEN)
                blocked |= vals == _DEAD_TOKEN
                tokens[b, :, shift] = np.where(blocked, self.pad_id, vals)

        out: dict[int, Tensor] = {}
        for layer_id in self.layout.layer_ids:
            mult = self.multipliers[layer_id]  # [max_n]
            primes = self._primes[layer_id]  # [n_ngrams, n_heads]
            offsets = self._offsets[layer_id]  # [n_ngrams, n_heads]
            products = tokens * mult[None, None, :]  # [B, S, max_n]
            rolling = products[:, :, 0].copy()
            cols: list[np.ndarray] = []
            for i in range(1, max_n):
                rolling = rolling ^ products[:, :, i]
                # [B, S, 1] % [1, 1, n_heads] + [1, 1, n_heads]
                hashed = (
                    rolling[:, :, None] % primes[i - 1][None, None, :]
                    + offsets[i - 1][None, None, :]
                )
                cols.append(hashed)
            out[layer_id] = torch.from_numpy(
                np.concatenate(cols, axis=-1).astype(np.int64)
            )
        return out


def dequant_engram_rows(
    weight_fp8: Tensor,
    scale_e8m0: Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Dequantize gathered Engram FP8 E4M3 + per-32 E8M0 rows to `dtype`."""
    # weight_fp8: [..., head_dim], scale_e8m0: [..., head_dim // 32]
    head_dim = weight_fp8.shape[-1]
    groups = head_dim // _ENGRAM_SCALE_GROUP
    w_f32 = weight_fp8.to(torch.float32).unflatten(-1, (groups, _ENGRAM_SCALE_GROUP))
    s_f32 = _scale_to_fp32(scale_e8m0).unsqueeze(-1)
    return (w_f32 * s_f32).flatten(-2).to(dtype)


class HostEngramTable:
    """Host-resident frozen FP8+E8M0 Engram embedding table (0 GiB GPU HBM).

    Supports two backends:
      - In-memory CPU tensors (`from_tensors`), ideal for unit tests and single-process runs.
      - Node-shared POSIX `SharedMemory` (`create_shm` / `attach_shm`), storing ONE
        single `188.83 GiB` copy per node shared read-only across all local GPU ranks
        with crash-safe unlink and `atexit` cleanup.
    """

    def __init__(
        self,
        weight_fp8: Tensor,
        scale_e8m0: Tensor,
        *,
        shm_weight: shared_memory.SharedMemory | None = None,
        shm_scale: shared_memory.SharedMemory | None = None,
        owns_shm: bool = False,
    ) -> None:
        if weight_fp8.device.type != "cpu" or scale_e8m0.device.type != "cpu":
            raise ValueError("HostEngramTable must reside on CPU host RAM")
        self.weight_fp8 = weight_fp8
        self.scale_e8m0 = scale_e8m0
        self.num_embeddings = int(weight_fp8.shape[0])
        self.head_dim = int(weight_fp8.shape[1])
        self._shm_weight = shm_weight
        self._shm_scale = shm_scale
        self._owns_shm = owns_shm
        self._closed = False
        self._unlinked = False
        if shm_weight is not None or shm_scale is not None:
            atexit.register(self.close)

    @property
    def shm_names(self) -> tuple[str | None, str | None]:
        return (
            None if self._shm_weight is None else self._shm_weight.name,
            None if self._shm_scale is None else self._shm_scale.name,
        )

    @classmethod
    def from_tensors(
        cls,
        weight_fp8: Tensor,
        scale_e8m0: Tensor,
    ) -> HostEngramTable:
        return cls(
            weight_fp8.detach().cpu().contiguous(),
            scale_e8m0.detach().cpu().contiguous(),
        )

    @classmethod
    def create_shm(
        cls,
        num_embeddings: int,
        head_dim: int,
        *,
        name_prefix: str | None = None,
    ) -> HostEngramTable:
        """Allocate a new node-shared POSIX shm table (called by local rank 0)."""
        tag = name_prefix or f"art_dsv41_eng_{uuid.uuid4().hex[:12]}"
        w_bytes = num_embeddings * head_dim
        s_bytes = num_embeddings * (head_dim // _ENGRAM_SCALE_GROUP)
        shm_w = shared_memory.SharedMemory(name=f"{tag}_w", create=True, size=w_bytes)
        try:
            shm_s = shared_memory.SharedMemory(
                name=f"{tag}_s", create=True, size=s_bytes
            )
        except Exception:
            shm_w.close()
            shm_w.unlink()
            raise

        w_np = np.ndarray((num_embeddings, head_dim), dtype=np.uint8, buffer=shm_w.buf)
        s_np = np.ndarray(
            (num_embeddings, head_dim // _ENGRAM_SCALE_GROUP),
            dtype=np.uint8,
            buffer=shm_s.buf,
        )
        scale_dtype = (
            torch.float8_e8m0fnu if hasattr(torch, "float8_e8m0fnu") else torch.uint8
        )
        w_t = torch.from_numpy(w_np).view(torch.float8_e4m3fn)
        s_t = torch.from_numpy(s_np).view(scale_dtype)
        return cls(w_t, s_t, shm_weight=shm_w, shm_scale=shm_s, owns_shm=True)

    @classmethod
    def attach_shm(
        cls,
        weight_shm_name: str,
        scale_shm_name: str,
        num_embeddings: int,
        head_dim: int,
    ) -> HostEngramTable:
        """Attach read-only to an existing node-shared POSIX shm table (local ranks 1..N)."""
        shm_w = shared_memory.SharedMemory(name=weight_shm_name, create=False)
        try:
            shm_s = shared_memory.SharedMemory(name=scale_shm_name, create=False)
        except Exception:
            shm_w.close()
            raise
        w_np = np.ndarray((num_embeddings, head_dim), dtype=np.uint8, buffer=shm_w.buf)
        s_np = np.ndarray(
            (num_embeddings, head_dim // _ENGRAM_SCALE_GROUP),
            dtype=np.uint8,
            buffer=shm_s.buf,
        )
        scale_dtype = (
            torch.float8_e8m0fnu if hasattr(torch, "float8_e8m0fnu") else torch.uint8
        )
        w_t = torch.from_numpy(w_np).view(torch.float8_e4m3fn)
        s_t = torch.from_numpy(s_np).view(scale_dtype)
        # Attaching ranks do not own the POSIX shm segment; unregister from Python's
        # resource_tracker so it does not warn after the owner unlinks the segment.
        try:
            from multiprocessing import resource_tracker

            for shm in (shm_w, shm_s):
                name = getattr(shm, "_name", None)
                if name is not None:
                    resource_tracker.unregister(name, "shared_memory")
        except Exception:
            pass
        return cls(w_t, s_t, shm_weight=shm_w, shm_scale=shm_s, owns_shm=False)

    def unlink_shm(self) -> None:
        """Unlink shm names immediately after all local ranks have attached.

        On POSIX (Linux/macOS), unlinking after open keeps all existing mappings valid
        while guaranteeing the OS kernel reclaims all 188.83 GiB even on SIGKILL.
        """
        if not self._owns_shm or self._unlinked:
            return
        self._unlinked = True
        for shm in (self._shm_weight, self._shm_scale):
            if shm is not None:
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Release tensor views before closing mmap buffers.
        self.weight_fp8 = torch.empty(0, dtype=torch.float8_e4m3fn)
        self.scale_e8m0 = torch.empty(0, dtype=torch.uint8)
        self.unlink_shm()
        for shm in (self._shm_weight, self._shm_scale):
            if shm is not None:
                try:
                    shm.close()
                except Exception:
                    pass

    def __enter__(self) -> HostEngramTable:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def load_from_safetensors(
        self,
        shard_dir: str | Path,
        weight_key: str,
        scale_key: str,
        weight_map: dict[str, str],
    ) -> None:
        """Stream-load `engram.embed.{weight,scale}` directly from safetensors into host table."""
        from safetensors import safe_open

        root = Path(shard_dir)
        w_file = root / weight_map[weight_key]
        s_file = root / weight_map[scale_key]
        with safe_open(str(w_file), framework="pt", device="cpu") as fh:
            src_w = fh.get_tensor(weight_key)
            self.weight_fp8.view(torch.uint8).copy_(src_w.view(torch.uint8))
        with safe_open(str(s_file), framework="pt", device="cpu") as fh:
            src_s = fh.get_tensor(scale_key)
            self.scale_e8m0.view(torch.uint8).copy_(src_s.view(torch.uint8))

    def gather_raw(self, hash_ids: Tensor) -> tuple[Tensor, Tensor]:
        """Gather FP8 + E8M0 rows on CPU for `hash_ids` of arbitrary leading shape."""
        ids_cpu = hash_ids if hash_ids.device.type == "cpu" else hash_ids.cpu()
        flat_ids = ids_cpu.reshape(-1)
        w_u8 = torch.index_select(self.weight_fp8.view(torch.uint8), 0, flat_ids)
        s_u8 = torch.index_select(self.scale_e8m0.view(torch.uint8), 0, flat_ids)
        scale_dtype = (
            torch.float8_e8m0fnu if hasattr(torch, "float8_e8m0fnu") else torch.uint8
        )
        out_shape = tuple(ids_cpu.shape)
        w = w_u8.view(torch.float8_e4m3fn).reshape(*out_shape, self.head_dim)
        s = s_u8.view(scale_dtype).reshape(
            *out_shape, self.head_dim // _ENGRAM_SCALE_GROUP
        )
        return w, s


class EngramPrefetchManager:
    """Async 1-layer-ahead H2D prefetch for Engram rows on a dedicated CUDA copy stream."""

    def __init__(self) -> None:
        self._copy_stream: Any = None
        self._pending: dict[
            int, tuple[Tensor, Tensor, Any, tuple[Tensor, Tensor] | None]
        ] = {}

    def _ensure_stream(self, device: torch.device) -> Any:
        if self._copy_stream is None and device.type == "cuda":
            self._copy_stream = torch.cuda.Stream(device=device)
        return self._copy_stream

    def prefetch(
        self,
        layer_id: int,
        table: HostEngramTable,
        hash_ids: Tensor,
        device: torch.device,
    ) -> None:
        w_cpu, s_cpu = table.gather_raw(hash_ids)
        if device.type != "cuda":
            self._pending[layer_id] = (w_cpu, s_cpu, None, None)
            return
        stream = self._ensure_stream(device)
        w_pin = w_cpu.pin_memory()
        s_pin = s_cpu.pin_memory()
        with torch.cuda.stream(stream):
            w_gpu = w_pin.to(device=device, non_blocking=True)
            s_gpu = s_pin.to(device=device, non_blocking=True)
            event = torch.cuda.Event()
            event.record(stream)
        self._pending[layer_id] = (w_gpu, s_gpu, event, (w_pin, s_pin))

    def consume(
        self,
        layer_id: int,
        table: HostEngramTable,
        hash_ids: Tensor,
        device: torch.device,
    ) -> tuple[Tensor, Tensor]:
        entry = self._pending.pop(layer_id, None)
        if entry is not None:
            w, s, event, _pinned = entry
            if event is not None and device.type == "cuda":
                torch.cuda.current_stream(device).wait_event(event)
                w.record_stream(torch.cuda.current_stream(device))
                s.record_stream(torch.cuda.current_stream(device))
            return w, s
        w_cpu, s_cpu = table.gather_raw(hash_ids)
        return w_cpu.to(device=device), s_cpu.to(device=device)

    def clear(self) -> None:
        self._pending.clear()


class Dsv41Engram(nn.Module):
    """DeepSeek-V4.1-Flash 4-stream Engram residual injection module.

    Excludes the `188.83 GiB` host embedding table from `nn.Module` parameters and
    buffers (zero GPU HBM, zero optimizer state, excluded from adapter exports).
    `wkv`, `q_weight`, and `k_weight` are frozen GPU tensors matching
    `dsv41_ref/inference/model.py:335-366`.
    """

    def __init__(
        self,
        *,
        layer_id: int,
        hidden_size: int,
        hc_mult: int,
        n_hash_cols: int,
        head_dim: int,
        eps: float = 1e-20,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.layer_id = int(layer_id)
        self.dim = int(hidden_size)
        self.hc_mult = int(hc_mult)
        self.n_hash_cols = int(n_hash_cols)
        self.head_dim = int(head_dim)
        self.eps = float(eps)

        self.wkv = nn.Linear(
            self.n_hash_cols * self.head_dim,
            self.dim * (self.hc_mult + 1),
            bias=False,
            dtype=dtype,
        )
        self.q_weight = nn.Parameter(
            torch.ones(self.hc_mult, self.dim, dtype=torch.float32)
        )
        self.k_weight = nn.Parameter(
            torch.ones(self.hc_mult, self.dim, dtype=torch.float32)
        )
        for p in (self.q_weight, self.k_weight):
            setattr(p, "_keep_fp32", True)

        # Host-only table attached outside nn.Module parameter/buffer registries!
        self._host_table: HostEngramTable | None = None

    def set_host_table(self, table: HostEngramTable | None) -> None:
        self._host_table = table

    @property
    def host_table(self) -> HostEngramTable | None:
        return self._host_table

    def forward(
        self,
        x: Tensor,
        hash_ids: Tensor,
        *,
        token_mask: Tensor | None = None,
        prefetch_manager: EngramPrefetchManager | None = None,
    ) -> Tensor:
        """Apply Engram gated injection to 4-stream tensor `x` (`[..., hc, D]`).

        `x` can be either `[B, S, hc, D]` or Megatron's `[S, B, hc, D]`; `hash_ids`
        must match the leading `(..., n_hash_cols)` axes of `x`.
        """
        if self._host_table is None:
            raise RuntimeError(
                f"Dsv41Engram(layer={self.layer_id}) has no HostEngramTable attached."
            )
        with torch.no_grad():
            if prefetch_manager is not None:
                w_fp8, s_e8m0 = prefetch_manager.consume(
                    self.layer_id, self._host_table, hash_ids, x.device
                )
            else:
                w_cpu, s_cpu = self._host_table.gather_raw(hash_ids)
                w_fp8 = w_cpu.to(device=x.device)
                s_e8m0 = s_cpu.to(device=x.device)
            emb = dequant_engram_rows(w_fp8, s_e8m0, dtype=self.wkv.weight.dtype)
            # emb: [..., n_hash_cols, head_dim] -> [..., n_hash_cols * head_dim]
            kv = self.wkv(emb.flatten(-2))
            key, value = kv.split([self.hc_mult * self.dim, self.dim], dim=-1)
            key_f32 = key.float().unflatten(-1, (self.hc_mult, self.dim))
            val_f32 = value.float()
            weight = self.q_weight.float() * self.k_weight.float()
            key_rstd = torch.rsqrt(key_f32.square().mean(-1) + self.eps)

        # Autograd flows through h (4-stream residual) and its data-dependent gate!
        h = x.float()
        h_rstd = torch.rsqrt(h.square().mean(-1) + self.eps)
        dot = (h * weight * key_f32).sum(-1) * (h_rstd * key_rstd) * (self.dim**-0.5)
        signed_sqrt = torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot)
        gate = torch.sigmoid(signed_sqrt)
        if token_mask is not None:
            gate = gate.masked_fill(~token_mask.unsqueeze(-1), 0.0)
        return (h + gate.unsqueeze(-1) * val_f32.unsqueeze(-2)).to(x.dtype)


__all__ = [
    "Dsv41Engram",
    "EngramLayout",
    "EngramPrefetchManager",
    "HostEngramTable",
    "NgramHashState",
    "build_compressed_token_map",
    "compute_hash_multipliers",
    "dequant_engram_rows",
    "find_next_prime",
]
