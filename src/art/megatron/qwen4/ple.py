"""Qwen4 Per-Layer Embedding (PLE) with CPU-hosted 38.15 GiB n-gram table.

Matches HuggingFace `transformers==5.26.0` `Qwen4MoeTextPLELayer` and
`Qwen4MoeTextNGramEmbedding` bit-for-bit:
  - Runs ONLY on layer 1 (`ple_layer_ids = [2]` 1-indexed).
  - Frozen 38.15 GiB n-gram table (`[160_003_584, 128]` BF16 across 128 HF shards)
    lives strictly in host CPU RAM (node-shared POSIX `SharedMemory` across local
    GPU ranks — 1× `38.15 GiB` per node, 0.00 GiB GPU VRAM, NOT an `nn.Parameter`
    or `nn.Buffer`, with crash-safe unlink after attach + `atexit` cleanup).
  - Exact n-gram hashing (`ngram_size=3`, `heads_per_ngram=8` -> `16` heads × `128`
    = `2048`) honoring EOS (`248044`), packed document boundaries, prefix-tree
    ancestors, and CP global token histories.
  - Exact `key_proj` (`2048 -> 8192`), `value_proj` (`2048 -> 2048`), grouped
    `Qwen4RMSNorm` (`norm_key`, `norm_query`, `norm_conv`), signed-sqrt gate,
    and 4-tap dilated (`dilation=3`) depthwise causal conv1d + SiLU (honoring
    packed document / prefix-tree / CP boundaries).
"""

from __future__ import annotations

import atexit
import json
import math
from multiprocessing import shared_memory
import os
from pathlib import Path
from typing import Any
import uuid

import numpy as np
from safetensors import safe_open
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from art.megatron.qwen4.hc import Qwen4RMSNorm
from art.megatron.qwen4.qsa_indexer import Qwen4PrefixTreeState

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007
_OWNED_SHM_NAMES: set[str] = set()


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _build_layer_multipliers(
    unigram_vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int
) -> Tensor:
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return torch.tensor(multipliers, dtype=torch.long)


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


def _resolve_hf_file(model_name_or_path: str, filename: str) -> Path | None:
    local_dir = Path(model_name_or_path)
    if local_dir.is_dir():
        candidate = local_dir / filename
        return candidate if candidate.exists() else None
    from huggingface_hub import hf_hub_download

    try:
        return Path(
            hf_hub_download(
                repo_id=model_name_or_path,
                filename=filename,
                local_files_only=True,
            )
        )
    except Exception:
        return None


def _dtype_to_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def _dtype_from_name(name: str) -> torch.dtype:
    resolved = getattr(torch, name, None)
    if not isinstance(resolved, torch.dtype):
        raise ValueError(f"Unsupported PLE torch dtype name: {name!r}")
    return resolved


class HostPleTable:
    """Host-resident frozen Qwen4 PLE n-gram table (0 GiB GPU VRAM).

    Supports two backends:
      - In-memory CPU tensor (`from_tensor`) for unit tests and single-process runs.
      - Node-shared POSIX `SharedMemory` (`create_shm` / `attach_shm`), storing ONE
        single `38.15 GiB` copy per node shared read-only across all local GPU ranks
        with crash-safe unlink after attach and `atexit` cleanup.
    """

    def __init__(
        self,
        table: Tensor,
        *,
        shm: shared_memory.SharedMemory | None = None,
        owns_shm: bool = False,
    ) -> None:
        if table.device.type != "cpu" or table.ndim != 2:
            raise ValueError(
                f"HostPleTable must be a 2D CPU tensor, got {table.device}/{tuple(table.shape)}"
            )
        self.table = table
        self.num_rows = int(table.shape[0])
        self.head_dim = int(table.shape[1])
        self.dtype = table.dtype
        self._shm = shm
        self._owns_shm = owns_shm
        self._closed = False
        self._unlinked = False
        if shm is not None:
            atexit.register(self.close)

    @property
    def shm_name(self) -> str | None:
        return None if self._shm is None else self._shm.name

    @classmethod
    def from_tensor(cls, table: Tensor) -> HostPleTable:
        return cls(table.detach().to(device="cpu").contiguous())

    @staticmethod
    def _tensor_view_from_shm(
        shm: shared_memory.SharedMemory,
        num_rows: int,
        head_dim: int,
        dtype: torch.dtype,
    ) -> Tensor:
        elem_size = torch.empty((), dtype=dtype).element_size()
        raw_np = np.ndarray(
            (num_rows, head_dim * elem_size),
            dtype=np.uint8,
            buffer=shm.buf,
        )
        return torch.from_numpy(raw_np).view(dtype).view(num_rows, head_dim)

    @classmethod
    def create_shm(
        cls,
        num_rows: int,
        head_dim: int,
        dtype: torch.dtype,
        *,
        name_prefix: str | None = None,
    ) -> HostPleTable:
        """Allocate a new node-shared POSIX shm table (called by node leader)."""
        elem_size = torch.empty((), dtype=dtype).element_size()
        nbytes = max(1, int(num_rows) * int(head_dim) * elem_size)
        name = name_prefix or f"art_qwen4_ple_{uuid.uuid4().hex[:12]}"
        shm = shared_memory.SharedMemory(name=name, create=True, size=nbytes)
        tracked_name = getattr(shm, "_name", None)
        if tracked_name is not None:
            _OWNED_SHM_NAMES.add(tracked_name)
        try:
            tensor = cls._tensor_view_from_shm(shm, num_rows, head_dim, dtype)
        except Exception:
            if tracked_name is not None:
                _OWNED_SHM_NAMES.discard(tracked_name)
            shm.close()
            shm.unlink()
            raise
        return cls(tensor, shm=shm, owns_shm=True)

    @classmethod
    def attach_shm(
        cls,
        shm_name: str,
        num_rows: int,
        head_dim: int,
        dtype: torch.dtype,
    ) -> HostPleTable:
        """Attach read-only to an existing node-shared POSIX shm table (local peers)."""
        shm = shared_memory.SharedMemory(name=shm_name, create=False)
        try:
            tensor = cls._tensor_view_from_shm(shm, num_rows, head_dim, dtype)
        except Exception:
            shm.close()
            raise
        # Attaching ranks do not own the POSIX shm segment; unregister from Python's
        # resource_tracker so it does not warn after the leader unlinks the segment
        # (skip when the same process created the segment, e.g. in threaded unit tests).
        try:
            from multiprocessing import resource_tracker

            tracked_name = getattr(shm, "_name", None)
            if tracked_name is not None and tracked_name not in _OWNED_SHM_NAMES:
                resource_tracker.unregister(tracked_name, "shared_memory")
        except Exception:
            pass
        return cls(tensor, shm=shm, owns_shm=False)

    def unlink_shm(self) -> None:
        """Unlink shm name immediately after all local ranks have attached.

        On POSIX (Linux/macOS), unlinking after open keeps all existing mappings valid
        while guaranteeing the OS kernel reclaims the full 38.15 GiB even on SIGKILL.
        """
        if not self._owns_shm or self._unlinked:
            return
        self._unlinked = True
        if self._shm is not None:
            tracked_name = getattr(self._shm, "_name", None)
            if tracked_name is not None:
                _OWNED_SHM_NAMES.discard(tracked_name)
            try:
                self._shm.unlink()
            except FileNotFoundError:
                pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        atexit.unregister(self.close)
        # Release tensor view (and underlying numpy buffer export) before closing shm.
        self.table = torch.empty((0, 0), dtype=self.dtype)
        self.unlink_shm()
        if self._shm is not None:
            try:
                self._shm.close()
            except Exception:
                pass

    def __enter__(self) -> HostPleTable:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class Qwen4PLELayer(nn.Module):
    """Per-Layer Embedding with CPU-hosted frozen n-gram table and GPU projections."""

    def __init__(
        self,
        *,
        layer_idx: int,
        ple_layer_index: int = 0,
        hidden_size: int = 2048,
        hc_count: int = 4,
        ple_embed_dim: int = 2048,
        vocab_size: int = 248320,
        ngram_size: int = 3,
        heads_per_ngram: int = 8,
        ngram_vocab_size_base: int = 10_000_000,
        make_ngram_vocab_size_divisible_by: int = 128,
        seed: int = 42,
        eos_token_id: int = 248044,
        ple_conv_kernel_size: int = 4,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.ple_layer_index = int(ple_layer_index)
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        self.ple_embed_dim = int(ple_embed_dim)
        self.vocab_size = int(vocab_size)
        self.ngram_size = int(ngram_size)
        self.heads_per_ngram = int(heads_per_ngram)
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.head_dim_per_ngram = self.ple_embed_dim // self.ngram_heads
        self.ngram_vocab_size_base = int(ngram_vocab_size_base)
        self.ngram_vocab_divisor = int(make_ngram_vocab_size_divisible_by)
        self.seed = int(seed)
        self.eos_token_id = int(eos_token_id)
        self.conv_kernel_size = int(ple_conv_kernel_size)
        self.conv_dilation = self.ngram_size
        self.short_conv_state_len = (self.conv_kernel_size - 1) * self.conv_dilation

        # Deterministic CPU hash tables (always kept as plain CPU tensors, safe under meta init!)
        self._init_hash_metadata()

        # Frozen CPU n-gram table `[padded_vocab_size, head_dim_per_ngram]` BF16.
        # Stored as a plain Python attribute (NOT parameter/buffer) so it stays in CPU RAM
        # (backed by node-shared POSIX SharedMemory across local GPU ranks)!
        self._host_table: HostPleTable | None = None
        self._ngram_table_cpu: Tensor | None = None
        self._ngram_table_source: str | None = None

        hc_hidden_size = self.hidden_size * self.hc_count
        self.key_proj = nn.Linear(self.ple_embed_dim, hc_hidden_size, bias=False)
        self.value_proj = nn.Linear(self.ple_embed_dim, self.hidden_size, bias=False)
        self.norm_key = Qwen4RMSNorm(
            hc_hidden_size, group_size=self.hidden_size, eps=eps
        )
        self.norm_query = Qwen4RMSNorm(
            hc_hidden_size, group_size=self.hidden_size, eps=eps
        )
        self.norm_conv = Qwen4RMSNorm(
            hc_hidden_size, group_size=self.hidden_size, eps=eps
        )
        self.conv1d = nn.Conv1d(
            hc_hidden_size,
            hc_hidden_size,
            kernel_size=self.conv_kernel_size,
            groups=hc_hidden_size,
            dilation=self.conv_dilation,
            bias=False,
        )

    def _init_hash_metadata(self) -> None:
        head_vocab_sizes: list[int] = []
        head_offsets: list[int] = []
        total_vocab_size = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = self.ple_layer_index * self.ngram_heads + head_idx
            size = _find_nth_prime_after(
                self.ngram_vocab_size_base - 1, global_head_idx + 1
            )
            head_vocab_sizes.append(size)
            head_offsets.append(total_vocab_size)
            total_vocab_size += size
        self.total_vocab_size = total_vocab_size
        self.padded_vocab_size = (
            math.ceil(total_vocab_size / self.ngram_vocab_divisor)
            * self.ngram_vocab_divisor
        )
        self._layer_multipliers_cpu = _build_layer_multipliers(
            self.vocab_size, self.ngram_size, self.ple_layer_index, self.seed
        )
        self._head_vocab_sizes_cpu = torch.tensor(head_vocab_sizes, dtype=torch.long)
        self._head_offsets_cpu = torch.tensor(head_offsets, dtype=torch.long)

    def _set_host_table(self, host_table: HostPleTable, *, source: str) -> None:
        prev = self._host_table
        self._host_table = host_table
        self._ngram_table_cpu = host_table.table
        self._ngram_table_source = source
        if prev is not None and prev is not host_table:
            prev.close()

    def set_ngram_table_cpu(self, table: Tensor, *, source: str = "manual") -> None:
        """Attach an explicit CPU n-gram embedding table (e.g., for unit tests)."""
        if table.ndim != 2 or int(table.shape[1]) != self.head_dim_per_ngram:
            raise ValueError(
                f"Expected n-gram table [V, {self.head_dim_per_ngram}], got {tuple(table.shape)}."
            )
        self._set_host_table(HostPleTable.from_tensor(table), source=source)

    def _load_hf_ple_table(
        self,
        model_name_or_path: str,
        *,
        hf_prefix: str,
        create_shm: bool,
    ) -> HostPleTable:
        """Inspect headers (zero copy) and stream-load PLE table into CPU RAM or POSIX shm."""
        ple_prefix = f"{hf_prefix}.layers.{self.layer_idx}.ple.ple_embedding"
        shard_prefix = f"{ple_prefix}.ngram_embedding.shard_"
        unsharded_key = f"{ple_prefix}.ngram_embedding.weight"

        def _allocate(num_rows: int, dim: int, dtype: torch.dtype) -> HostPleTable:
            if create_shm:
                return HostPleTable.create_shm(num_rows, dim, dtype)
            return HostPleTable.from_tensor(
                torch.empty((num_rows, dim), dtype=dtype, device="cpu")
            )

        index_path = _resolve_hf_file(
            model_name_or_path, "model.safetensors.index.json"
        )
        if index_path is not None:
            weight_map: dict[str, str] = json.loads(index_path.read_text())[
                "weight_map"
            ]
            shard_keys = [
                k
                for k in weight_map
                if k.startswith(shard_prefix) and k.endswith(".weight")
            ]
            if shard_keys:
                shard_keys.sort(
                    key=lambda k: int(
                        k.removeprefix(shard_prefix).removesuffix(".weight")
                    )
                )
                files_to_keys: dict[str, list[tuple[int, str]]] = {}
                for order_idx, key in enumerate(shard_keys):
                    files_to_keys.setdefault(weight_map[key], []).append(
                        (order_idx, key)
                    )

                # Determine shard row counts & dtype from safetensors slices (no full shard copy)
                shard_shapes: list[tuple[int, int]] = [(0, 0)] * len(shard_keys)
                shard_dtype: torch.dtype | None = None
                for fname, entries in files_to_keys.items():
                    fpath = _resolve_hf_file(model_name_or_path, fname)
                    if fpath is None:
                        raise FileNotFoundError(
                            f"Missing safetensors shard {fname!r} in {model_name_or_path!r}"
                        )
                    with safe_open(fpath, framework="pt", device="cpu") as handle:
                        for order_idx, key in entries:
                            sl = handle.get_slice(key)
                            shape = tuple(int(d) for d in sl.get_shape())
                            shard_shapes[order_idx] = (shape[0], shape[1])
                            if shard_dtype is None:
                                shard_dtype = sl[:1].dtype

                total_rows = sum(r for r, _ in shard_shapes)
                dim = shard_shapes[0][1]
                assert shard_dtype is not None
                host_table = _allocate(total_rows, dim, shard_dtype)
                try:
                    offsets = [0] * len(shard_keys)
                    cur = 0
                    for idx, (rows, _) in enumerate(shard_shapes):
                        offsets[idx] = cur
                        cur += rows

                    for fname, entries in files_to_keys.items():
                        fpath = _resolve_hf_file(model_name_or_path, fname)
                        assert fpath is not None
                        with safe_open(fpath, framework="pt", device="cpu") as handle:
                            for order_idx, key in entries:
                                rows = shard_shapes[order_idx][0]
                                off = offsets[order_idx]
                                host_table.table[off : off + rows].copy_(
                                    handle.get_tensor(key)
                                )

                    for buf_name, attr in (
                        ("layer_multipliers", "_layer_multipliers_cpu"),
                        ("ngram_heads_vocab_sizes", "_head_vocab_sizes_cpu"),
                        ("ngram_heads_offsets", "_head_offsets_cpu"),
                    ):
                        full_key = f"{ple_prefix}.{buf_name}"
                        if full_key in weight_map:
                            fpath = _resolve_hf_file(
                                model_name_or_path, weight_map[full_key]
                            )
                            if fpath is not None:
                                with safe_open(
                                    fpath, framework="pt", device="cpu"
                                ) as handle:
                                    setattr(
                                        self, attr, handle.get_tensor(full_key).long()
                                    )
                except Exception:
                    host_table.close()
                    raise
                return host_table

            if unsharded_key in weight_map:
                fpath = _resolve_hf_file(model_name_or_path, weight_map[unsharded_key])
                if fpath is not None:
                    with safe_open(fpath, framework="pt", device="cpu") as handle:
                        sl = handle.get_slice(unsharded_key)
                        rows, dim = (int(d) for d in sl.get_shape())
                        dtype = sl[:1].dtype
                        host_table = _allocate(rows, dim, dtype)
                        try:
                            host_table.table.copy_(handle.get_tensor(unsharded_key))
                        except Exception:
                            host_table.close()
                            raise
                    return host_table

        single_path = _resolve_hf_file(model_name_or_path, "model.safetensors")
        if single_path is not None:
            with safe_open(single_path, framework="pt", device="cpu") as handle:
                if unsharded_key in handle.keys():
                    sl = handle.get_slice(unsharded_key)
                    rows, dim = (int(d) for d in sl.get_shape())
                    dtype = sl[:1].dtype
                    host_table = _allocate(rows, dim, dtype)
                    try:
                        host_table.table.copy_(handle.get_tensor(unsharded_key))
                    except Exception:
                        host_table.close()
                        raise
                    return host_table

        raise FileNotFoundError(
            f"Could not find PLE n-gram table ({shard_prefix}* or {unsharded_key}) "
            f"in {model_name_or_path!r}."
        )

    def load_ngram_table_from_hf(
        self,
        model_name_or_path: str,
        *,
        hf_prefix: str = "model.language_model",
        use_shm: bool = True,
        process_group: Any = None,
    ) -> None:
        """Load 128-sharded (or unsharded) PLE table once per node into POSIX shm.

        On multi-rank nodes (`torch.distributed` initialized with >1 rank on the same
        host), only the lowest rank on each node opens the HF safetensors shards and
        populates a single node-shared POSIX `SharedMemory` segment (`1× 38.15 GiB`
        per node). Local peer ranks attach zero-copy, synchronize at a barrier, and the
        node leader unlinks the shm path immediately so the kernel reclaims all 38.15 GiB
        even on SIGKILL.

        For pipeline-parallel (`PP > 1`) models where only a subset of ranks instantiate
        `Qwen4PLELayer`, call `load_qwen4_ple_tables_from_hf(model_chunks, ...)` from
        every rank instead so non-PLE stages participate cleanly without deadlocking.
        """
        load_qwen4_ple_tables_from_hf(
            [self],
            model_name_or_path,
            hf_prefix=hf_prefix,
            use_shm=use_shm,
            process_group=process_group,
        )

    def _ensure_table_ready(self, dtype: torch.dtype) -> Tensor:
        if self._ngram_table_cpu is None:
            # Random-init fallback for small synthetic unit tests
            self._ngram_table_cpu = torch.zeros(
                (self.padded_vocab_size, self.head_dim_per_ngram),
                dtype=dtype,
                device="cpu",
            )
            self._ngram_table_source = "zero_init"
        return self._ngram_table_cpu

    def _compute_ngram_ids_contiguous(self, input_ids_cpu: Tensor) -> Tensor:
        """Exact HF `_shift_right_ignore_eos` + XOR hash for contiguous `[B, S]` input_ids."""
        bsz, seq_len = input_ids_cpu.shape
        context_len = self.ngram_size - 1
        prev = input_ids_cpu.new_full((bsz, context_len), self.eos_token_id)
        history = torch.cat((prev, input_ids_cpu), dim=-1)
        hist_len = int(history.shape[1])

        positions = torch.arange(hist_len, dtype=torch.long)
        eos_pos = torch.where(history == self.eos_token_id, positions, -1)
        prev_eos_incl = torch.cummax(eos_pos, dim=1).values
        prev_eos = torch.cat(
            (eos_pos.new_full((bsz, 1), -1), prev_eos_incl[:, :-1]), dim=1
        )
        seg_start = prev_eos + 1
        pos_in_seg = positions.unsqueeze(0) - seg_start

        shifted: list[Tensor] = [history]
        for shift in range(1, self.ngram_size):
            src_pos = positions - shift
            gather_pos = src_pos.clamp_min(0).unsqueeze(0).expand(bsz, -1)
            s_tok = history.gather(dim=1, index=gather_pos)
            valid = (pos_in_seg >= shift) & (src_pos.unsqueeze(0) >= 0)
            shifted.append(
                torch.where(valid, s_tok, history.new_full((), self.eos_token_id))
            )

        blocks: list[Tensor] = []
        for ngram in range(2, self.ngram_size + 1):
            start_idx = (ngram - 2) * self.heads_per_ngram
            end_idx = start_idx + self.heads_per_ngram
            mixed = shifted[0] * self._layer_multipliers_cpu[0]
            for pos_i in range(1, ngram):
                mixed = torch.bitwise_xor(
                    mixed, shifted[pos_i] * self._layer_multipliers_cpu[pos_i]
                )
            vocab_sizes = self._head_vocab_sizes_cpu[start_idx:end_idx]
            offsets = self._head_offsets_cpu[start_idx:end_idx]
            ids = torch.remainder(mixed.unsqueeze(-1), vocab_sizes.view(1, 1, -1))
            blocks.append(ids + offsets.view(1, 1, -1))

        return torch.cat(blocks, dim=-1)[:, -seq_len:]

    def _compute_ngram_ids_prefix_tree(
        self,
        global_input_ids_cpu: Tensor,  # [B, S_global] (or [1, S_local] under CP)
        state: Qwen4PrefixTreeState,
        local_seq_len: int,
        device: torch.device,
        *,
        input_ids_is_global: bool = False,
    ) -> Tensor:
        """Exact prefix-tree & EOS-respecting n-gram hashing for packed/CP batches."""
        bsz = int(global_input_ids_cpu.shape[0])
        out = torch.zeros(
            (bsz, local_seq_len, self.ngram_heads), dtype=torch.long, device="cpu"
        )
        eos = self.eos_token_id

        cp_state = state.context_parallel_state
        cp_size = (
            len(cp_state.rank_plan.token_layout_index.token_counts_by_rank)
            if cp_state is not None
            else 1
        )
        if cp_state is not None and cp_size > 1:
            row_plan = state.rows[0]
            assert row_plan.ple_local_to_global is not None
            global_seq_len = row_plan.ple_global_seq_len
            if input_ids_is_global:
                if int(global_input_ids_cpu.shape[1]) < global_seq_len:
                    raise ValueError(
                        "Qwen4PLELayer received input_ids_is_global=True with "
                        f"seq_len={int(global_input_ids_cpu.shape[1])} < "
                        f"ple_global_seq_len={global_seq_len}."
                    )
            else:
                cp_group = cp_state.cp_group
                valid_n = int(row_plan.ple_local_to_global.shape[0])
                valid_t = torch.tensor([valid_n], dtype=torch.int64, device=device)
                all_valid = [torch.empty_like(valid_t) for _ in range(cp_size)]
                torch.distributed.all_gather(all_valid, valid_t, group=cp_group)
                max_n = int(max(int(m[0].item()) for m in all_valid))
                local_ids_gpu = global_input_ids_cpu[0, :valid_n].to(
                    device=device, dtype=torch.int64
                )
                local_g_gpu = row_plan.ple_local_to_global.to(
                    device=device, dtype=torch.int64
                )
                pad_ids = torch.full((max_n,), eos, dtype=torch.int64, device=device)
                pad_g = torch.full((max_n,), -1, dtype=torch.int64, device=device)
                if valid_n > 0:
                    pad_ids[:valid_n].copy_(local_ids_gpu)
                    pad_g[:valid_n].copy_(local_g_gpu)
                g_ids_list = [torch.empty_like(pad_ids) for _ in range(cp_size)]
                g_pos_list = [torch.empty_like(pad_g) for _ in range(cp_size)]
                torch.distributed.all_gather(g_ids_list, pad_ids, group=cp_group)
                torch.distributed.all_gather(g_pos_list, pad_g, group=cp_group)
                rebuilt = torch.full(
                    (global_seq_len,), eos, dtype=torch.int64, device=device
                )
                for r_ids, r_pos in zip(g_ids_list, g_pos_list, strict=True):
                    mask = r_pos >= 0
                    if bool(mask.any()):
                        rebuilt[r_pos[mask]] = r_ids[mask]
                global_input_ids_cpu = rebuilt.unsqueeze(0).to(device="cpu")

        for row_plan in state.rows:
            b = row_plan.row_index
            anc = row_plan.ple_ngram_ancestors
            assert anc is not None
            # anc: [S_local, ngram_size] where anc[:, lag] is global token index at lag (or -1)
            row_ids = global_input_ids_cpu[b]
            n_tok = min(local_seq_len, int(anc.shape[0]))
            if n_tok == 0:
                continue
            anc_slice = anc[:n_tok]  # [n_tok, ngram_size]
            valid = anc_slice >= 0
            safe_anc = anc_slice.clamp_min(0)
            toks = torch.where(
                valid,
                row_ids[safe_anc],
                torch.full_like(safe_anc, eos),
            )
            # EOS reset along the lag chain: if lag 1 is EOS, lag 2 is masked to EOS!
            # (Note: lag 0 being EOS does NOT mask lag 0 itself, matching HF where
            # `previous_eos` is strictly `< position`!)
            for lag in range(2, self.ngram_size):
                prev_was_eos = toks[:, lag - 1] == eos
                toks[:, lag] = torch.where(
                    prev_was_eos,
                    torch.full_like(toks[:, lag], eos),
                    toks[:, lag],
                )

            blocks: list[Tensor] = []
            for ngram in range(2, self.ngram_size + 1):
                start_idx = (ngram - 2) * self.heads_per_ngram
                end_idx = start_idx + self.heads_per_ngram
                mixed = toks[:, 0] * self._layer_multipliers_cpu[0]
                for pos_i in range(1, ngram):
                    mixed = torch.bitwise_xor(
                        mixed, toks[:, pos_i] * self._layer_multipliers_cpu[pos_i]
                    )
                vocab_sizes = self._head_vocab_sizes_cpu[start_idx:end_idx]
                offsets = self._head_offsets_cpu[start_idx:end_idx]
                ids = torch.remainder(mixed.unsqueeze(-1), vocab_sizes.view(1, -1))
                blocks.append(ids + offsets.view(1, -1))
            out[b, :n_tok] = torch.cat(blocks, dim=-1)

        return out

    def _short_conv_contiguous(self, x_bsd: Tensor) -> Tensor:
        """Exact causal dilated depthwise conv1d + SiLU on contiguous `[B, S, C]`."""
        x_bcs = x_bsd.transpose(1, 2)
        x_padded = F.pad(x_bcs, (self.short_conv_state_len, 0))
        conv_out = F.conv1d(
            x_padded,
            self.conv1d.weight.to(dtype=x_bcs.dtype),
            bias=None,
            stride=1,
            padding=0,
            dilation=self.conv_dilation,
            groups=x_bcs.shape[1],
        )
        return F.silu(conv_out).transpose(1, 2)

    def _short_conv_prefix_tree(
        self,
        x_bsd: Tensor,  # [B, S_local, C]
        state: Qwen4PrefixTreeState,
    ) -> Tensor:
        """Exact 4-tap dilated causal conv1d + SiLU honoring prefix-tree & CP boundaries."""
        bsz, local_seq_len, channels = x_bsd.shape
        weight = self.conv1d.weight.squeeze(1).to(dtype=x_bsd.dtype)  # [C, 4]
        cp_state = state.context_parallel_state
        cp_size = (
            len(cp_state.rank_plan.token_layout_index.token_counts_by_rank)
            if cp_state is not None
            else 1
        )

        if cp_state is not None and cp_size > 1:
            # Gather global sequence across CP ranks for this single PLE layer so
            # cross-chunk dilated conv1d taps (`t-3`, `t-6`, `t-9`) are 100% exact
            # in both forward and backward!
            import torch.distributed.nn.functional as dist_nn

            row_plan = state.rows[0]
            assert row_plan.ple_local_to_global is not None
            assert row_plan.ple_conv_ancestors is not None
            cp_group = cp_state.cp_group
            valid_n = int(row_plan.ple_local_to_global.shape[0])
            len_t = torch.tensor(
                [local_seq_len], dtype=torch.int64, device=x_bsd.device
            )
            all_lens = [torch.empty_like(len_t) for _ in range(cp_size)]
            torch.distributed.all_gather(all_lens, len_t, group=cp_group)
            max_len = int(max(int(t.item()) for t in all_lens))
            if local_seq_len < max_len:
                x_pad = F.pad(x_bsd[0].contiguous(), (0, 0, 0, max_len - local_seq_len))
            else:
                x_pad = x_bsd[0].contiguous()
            g_pad = torch.full((max_len,), -1, dtype=torch.int64, device=x_bsd.device)
            if valid_n > 0:
                g_pad[:valid_n].copy_(row_plan.ple_local_to_global)
            gathered_x = dist_nn.all_gather(x_pad, group=cp_group)
            gathered_g = [torch.empty_like(g_pad) for _ in range(cp_size)]
            torch.distributed.all_gather(gathered_g, g_pad, group=cp_group)
            # Anchor every gathered shard in the autograd graph with a zero-valued
            # dependency so every CP rank (including 0-valid-token ranks) executes
            # `dist_nn.all_gather`'s backward `reduce_scatter` symmetrically with
            # non-None grad tensors for all ranks.
            all_gather_dep = gathered_x[0].reshape(-1)[:1].sum() * 0
            for shard in gathered_x[1:]:
                all_gather_dep = all_gather_dep + shard.reshape(-1)[:1].sum() * 0
            global_seq_len = row_plan.ple_global_seq_len
            # Reassemble global `[S_global + 1, C]` with sentinel zero row at end
            global_x = x_bsd.new_zeros((global_seq_len + 1, channels))
            for rank_x, rank_g in zip(gathered_x, gathered_g, strict=True):
                valid = rank_g >= 0
                if bool(valid.any()):
                    global_x = global_x.index_put((rank_g[valid],), rank_x[valid])

            anc = row_plan.ple_conv_ancestors
            n_tok = min(local_seq_len, int(anc.shape[0]))
            acc = x_bsd.new_zeros((n_tok, channels))
            if n_tok > 0:
                safe_anc = torch.where(anc[:n_tok] >= 0, anc[:n_tok], global_seq_len)
                for k_idx in range(self.conv_kernel_size):
                    acc = acc + global_x[safe_anc[:, k_idx]] * weight[:, k_idx]
            out_valid = F.silu(acc)
            if n_tok < local_seq_len:
                out_valid = F.pad(out_valid, (0, 0, 0, local_seq_len - n_tok))
            out_valid = out_valid + all_gather_dep.to(dtype=out_valid.dtype)
            return out_valid.unsqueeze(0)

        # CP=1 packed / prefix-tree path (zero communication!)
        out_rows: list[Tensor] = []
        zero_row = x_bsd.new_zeros((1, channels))
        for row_plan in state.rows:
            b = row_plan.row_index
            anc = row_plan.ple_conv_ancestors
            assert anc is not None
            x_with_zero = torch.cat((x_bsd[b], zero_row), dim=0)  # [S+1, C]
            safe_anc = torch.where(
                anc[:local_seq_len] >= 0, anc[:local_seq_len], local_seq_len
            )
            acc = x_bsd.new_zeros((local_seq_len, channels))
            for k_idx in range(self.conv_kernel_size):
                acc = acc + x_with_zero[safe_anc[:, k_idx]] * weight[:, k_idx]
            out_rows.append(F.silu(acc))
        return torch.stack(out_rows, dim=0)

    @torch.compiler.disable
    def forward(
        self,
        hidden_streams: Tensor,  # [S, B, hc_count, H]
        input_ids: Tensor | None,  # [B, S_global] (or [B, S])
        *,
        qwen4_state: Qwen4PrefixTreeState | None = None,
        input_ids_is_global: bool = False,
    ) -> Tensor:
        """Compute `[S, B, hc_count, H]` PLE delta to add to `hidden_streams`."""
        if input_ids is None:
            raise RuntimeError(
                "Qwen4PLELayer requires `input_ids` (propagate via install_preprocess_patch "
                "or build_pipeline_microbatch_activator)."
            )

        seq_len, bsz, hc_count, hidden_size = hidden_streams.shape
        device = hidden_streams.device
        dtype = hidden_streams.dtype
        table_cpu = self._ensure_table_ready(dtype)

        with torch.no_grad():
            ids_cpu = input_ids.detach().to(device="cpu", dtype=torch.long)
            if ids_cpu.ndim == 1:
                ids_cpu = ids_cpu.unsqueeze(0)
            if qwen4_state is not None:
                ngram_ids = self._compute_ngram_ids_prefix_tree(
                    ids_cpu,
                    qwen4_state,
                    local_seq_len=seq_len,
                    device=device,
                    input_ids_is_global=input_ids_is_global,
                )
            else:
                ngram_ids = self._compute_ngram_ids_contiguous(ids_cpu)
            # Gather on CPU (`[B, S, 16, 128]` -> `[B, S, 2048]`) and transfer small tensor to GPU
            emb_cpu = table_cpu[ngram_ids].flatten(-2)
            embeddings = emb_cpu.to(device=device, dtype=dtype, non_blocking=True)

        # Transpose hidden_streams `[S, B, 4, H]` -> `[B, S, 4*H]`
        hs_bsd = hidden_streams.transpose(0, 1).flatten(-2)
        key_normed = self.norm_key(self.key_proj(embeddings)).unflatten(
            -1, (hc_count, hidden_size)
        )
        value = self.value_proj(embeddings)
        query_normed = self.norm_query(hs_bsd).unflatten(-1, (hc_count, hidden_size))

        gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(
            float(hidden_size)
        )
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)
        gated_value_flat = gated_value.flatten(-2)
        gated_value_normed = self.norm_conv(gated_value_flat)

        if qwen4_state is not None:
            conv_out = self._short_conv_prefix_tree(gated_value_normed, qwen4_state)
        else:
            conv_out = self._short_conv_contiguous(gated_value_normed)

        output = gated_value_flat + conv_out  # [B, S, 4*H]
        return (
            output.unflatten(-1, (hc_count, hidden_size)).transpose(0, 1).contiguous()
        )


def load_qwen4_ple_tables_from_hf(
    model_chunks: Any,
    model_name_or_path: str,
    *,
    hf_prefix: str = "model.language_model",
    use_shm: bool = True,
    process_group: Any = None,
) -> None:
    """Load all local `Qwen4PLELayer` CPU tables once per node (PP-safe).

    Every rank in `process_group` (default WORLD) participates in the lightweight
    metadata gather even on pipeline stages without a PLE layer so `PP > 1` never
    deadlocks while sharing one POSIX `SharedMemory` segment per node per PLE layer.
    """
    chunks = (
        list(model_chunks)
        if isinstance(model_chunks, (list, tuple))
        else [model_chunks]
    )
    local_ples: dict[int, Qwen4PLELayer] = {}
    for chunk in chunks:
        if isinstance(chunk, Qwen4PLELayer):
            local_ples[chunk.layer_idx] = chunk
        elif isinstance(chunk, nn.Module):
            for mod in chunk.modules():
                if isinstance(mod, Qwen4PLELayer):
                    local_ples[mod.layer_idx] = mod

    needed_local: dict[int, Qwen4PLELayer] = {
        lid: ple
        for lid, ple in local_ples.items()
        if ple._ngram_table_cpu is None or ple._ngram_table_source != model_name_or_path
    }

    dist = torch.distributed
    is_dist = (
        use_shm
        and dist.is_available()
        and dist.is_initialized()
        and dist.get_world_size(group=process_group) > 1
    )
    if not is_dist:
        for ple in needed_local.values():
            host_table = ple._load_hf_ple_table(
                model_name_or_path,
                hf_prefix=hf_prefix,
                create_shm=False,
            )
            ple._set_host_table(host_table, source=model_name_or_path)
        return

    node_id = os.uname().nodename
    group_rank = dist.get_rank(group=process_group)
    group_size = dist.get_world_size(group=process_group)
    gathered_nodes: list[Any] = [None] * group_size
    dist.all_gather_object(
        gathered_nodes,
        (node_id, group_rank, sorted(needed_local.keys())),
        group=process_group,
    )
    all_layer_ids = sorted({lid for _, _, lids in gathered_nodes for lid in lids})

    for layer_idx in all_layer_ids:
        need_ranks = sorted(
            r for n, r, lids in gathered_nodes if n == node_id and layer_idx in lids
        )
        ple = needed_local.get(layer_idx)
        use_node_shm = len(need_ranks) > 1
        is_node_leader = bool(need_ranks) and group_rank == need_ranks[0]
        is_node_peer = use_node_shm and group_rank in need_ranks[1:]

        host_table: HostPleTable | None = None
        payload: dict[str, Any] = {
            "node_id": node_id,
            "is_leader": is_node_leader,
            "error": None,
        }
        if is_node_leader:
            assert ple is not None
            try:
                host_table = ple._load_hf_ple_table(
                    model_name_or_path,
                    hf_prefix=hf_prefix,
                    create_shm=use_node_shm,
                )
                if use_node_shm:
                    payload.update(
                        {
                            "shm_name": host_table.shm_name,
                            "num_rows": host_table.num_rows,
                            "head_dim": host_table.head_dim,
                            "dtype_name": _dtype_to_name(host_table.dtype),
                            "layer_multipliers": ple._layer_multipliers_cpu.tolist(),
                            "head_vocab_sizes": ple._head_vocab_sizes_cpu.tolist(),
                            "head_offsets": ple._head_offsets_cpu.tolist(),
                        }
                    )
            except Exception as exc:
                if host_table is not None:
                    host_table.close()
                    host_table = None
                payload["error"] = f"{type(exc).__name__}: {exc}"

        gathered_payloads: list[Any] = [None] * group_size
        dist.all_gather_object(gathered_payloads, payload, group=process_group)

        any_error = next(
            (
                item["error"]
                for item in gathered_payloads
                if isinstance(item, dict) and item.get("error") is not None
            ),
            None,
        )
        if any_error is not None:
            if host_table is not None:
                host_table.close()
            dist.barrier(group=process_group)
            raise RuntimeError(
                f"Failed to load node-shared Qwen4 PLE table (layer {layer_idx}) "
                f"on {node_id!r}: {any_error}"
            )

        attach_err: Exception | None = None
        if is_node_peer:
            assert ple is not None
            leader_payload = next(
                (
                    item
                    for item in gathered_payloads
                    if isinstance(item, dict)
                    and item.get("node_id") == node_id
                    and item.get("is_leader")
                ),
                None,
            )
            if leader_payload is None:
                attach_err = RuntimeError(
                    f"Missing node leader payload for Qwen4 PLE layer {layer_idx} "
                    f"on {node_id!r}"
                )
            else:
                try:
                    host_table = HostPleTable.attach_shm(
                        str(leader_payload["shm_name"]),
                        int(leader_payload["num_rows"]),
                        int(leader_payload["head_dim"]),
                        _dtype_from_name(str(leader_payload["dtype_name"])),
                    )
                    ple._layer_multipliers_cpu = torch.tensor(
                        leader_payload["layer_multipliers"], dtype=torch.long
                    )
                    ple._head_vocab_sizes_cpu = torch.tensor(
                        leader_payload["head_vocab_sizes"], dtype=torch.long
                    )
                    ple._head_offsets_cpu = torch.tensor(
                        leader_payload["head_offsets"], dtype=torch.long
                    )
                except Exception as exc:
                    attach_err = exc

        dist.barrier(group=process_group)
        if is_node_leader and host_table is not None:
            host_table.unlink_shm()
        if attach_err is not None:
            raise attach_err
        if (is_node_leader or is_node_peer) and ple is not None:
            assert host_table is not None
            ple._set_host_table(host_table, source=model_name_or_path)


__all__ = ["HostPleTable", "Qwen4PLELayer", "load_qwen4_ple_tables_from_hf"]
