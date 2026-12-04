"""Unit tests verifying batched NCCL P2P (batch_isend_irecv) across ART Megatron."""

from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass
from datetime import timedelta
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any, cast

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. Static regression guard (zero optional deps; runs in every CI suite)
# ---------------------------------------------------------------------------


def _dist_receiver_name(expr: ast.expr) -> str | None:
    parts: list[str] = []
    cur: ast.expr = expr
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    else:
        return None
    parts.reverse()
    return ".".join(parts)


def test_no_unbatched_nccl_p2p_calls_in_megatron_src() -> None:
    """Forbid direct dist.{send,recv,isend,irecv}(...) calls in src/art/megatron."""
    megatron_root = REPO_ROOT / "src" / "art" / "megatron"
    violations: list[str] = []
    forbidden_methods = {"send", "recv", "isend", "irecv"}
    dist_suffixes = ("dist", "_DIST", "distributed")

    for path in sorted(megatron_root.rglob("*.py")):
        if "_hybrid_ep" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr not in forbidden_methods:
                continue
            receiver = _dist_receiver_name(node.func.value)
            if receiver is None:
                continue
            last_part = receiver.rsplit(".", 1)[-1]
            if last_part in dist_suffixes:
                rel = path.relative_to(REPO_ROOT)
                violations.append(
                    f"{rel}:{node.lineno}: {receiver}.{node.func.attr}(...)"
                )

    assert not violations, (
        "Found unbatched torch.distributed P2P call(s) in src/art/megatron "
        "(use torch.distributed.batch_isend_irecv with P2POp instead):\n"
        + "\n".join(violations)
    )


# ---------------------------------------------------------------------------
# 2. Multi-rank in-process batched P2P simulator (strict PyTorch P2POp parity)
# ---------------------------------------------------------------------------


@dataclass
class _RecordedOp:
    op_name: str
    peer: int
    group_peer: int
    group: Any
    shape: tuple[int, ...]
    dtype: Any


class _FakeWork:
    def __init__(self, on_wait: Any) -> None:
        self._on_wait = on_wait
        self.waited = False

    def wait(self) -> None:
        if not self.waited:
            self._on_wait()
            self.waited = True


class _FakeBatchedP2PDist:
    """Thread-safe torch.distributed simulator that enforces batch_isend_irecv."""

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self._tls = threading.local()
        self._queues: dict[tuple[Any, int, int], queue.Queue[Any]] = defaultdict(
            queue.Queue
        )
        self._lock = threading.Lock()
        self.batch_calls: dict[int, list[list[_RecordedOp]]] = {
            r: [] for r in range(world_size)
        }
        self.works: list[_FakeWork] = []

        # Store isend/irecv as function objects (not bound methods) so `op is dist.isend`
        # matches real module-level torch.distributed.{isend,irecv} identity semantics.
        def isend(*_args: Any, **_kwargs: Any) -> None:
            raise AssertionError("unbatched dist.isend is forbidden")

        def irecv(*_args: Any, **_kwargs: Any) -> None:
            raise AssertionError("unbatched dist.irecv is forbidden")

        self.isend = isend
        self.irecv = irecv

    def set_thread_rank(self, rank: int) -> None:
        self._tls.rank = int(rank)

    def is_available(self) -> bool:
        return True

    def is_initialized(self) -> bool:
        return True

    def get_rank(self, group: Any = None) -> int:
        r = int(self._tls.rank)
        if group is None:
            return r
        return tuple(group).index(r)

    def get_world_size(self, group: Any = None) -> int:
        return self.world_size if group is None else len(tuple(group))

    def get_global_rank(self, group: Any, group_rank: int) -> int:
        ranks = tuple(range(self.world_size)) if group is None else tuple(group)
        return int(ranks[int(group_rank)])

    def get_group_rank(self, group: Any, global_rank: int) -> int:
        ranks = tuple(range(self.world_size)) if group is None else tuple(group)
        if int(global_rank) not in ranks:
            raise ValueError(f"Global rank {global_rank} is not part of group {ranks}")
        return ranks.index(int(global_rank))

    def send(self, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("unbatched dist.send is forbidden")

    def recv(self, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("unbatched dist.recv is forbidden")

    def P2POp(
        self,
        op: Any,
        tensor: Any,
        peer: int | None = None,
        group: Any = None,
        tag: int = 0,
        group_peer: int | None = None,
    ) -> Any:
        if op not in (self.isend, self.irecv):
            raise ValueError(f"Expected isend or irecv, got {op!r}")
        if group_peer is not None and peer is not None:
            raise ValueError("Can't specify both group_peer and peer")
        if group_peer is None and peer is None:
            raise ValueError("Must specify peer or group_peer")
        if group_peer is not None:
            resolved_group_peer = int(group_peer)
            resolved_peer = self.get_global_rank(group, resolved_group_peer)
        else:
            assert peer is not None
            resolved_peer = int(peer)
            resolved_group_peer = self.get_group_rank(group, resolved_peer)
        return SimpleNamespace(
            op=op,
            tensor=tensor,
            peer=resolved_peer,
            group=group,
            tag=tag,
            group_peer=resolved_group_peer,
        )

    def batch_isend_irecv(self, p2p_op_list: list[Any]) -> list[_FakeWork]:
        if not isinstance(p2p_op_list, list) or not p2p_op_list:
            raise ValueError("p2p_op_list must be a non-empty list of P2POp")
        group = p2p_op_list[0].group
        if not all(op.group == group for op in p2p_op_list):
            raise ValueError("All ops in batch_isend_irecv must share the same group")

        rank = int(self._tls.rank)
        group_key = None if group is None else tuple(group)
        recorded: list[_RecordedOp] = []
        works: list[_FakeWork] = []

        for op in p2p_op_list:
            recorded.append(
                _RecordedOp(
                    op_name=op.op.__name__,
                    peer=op.peer,
                    group_peer=op.group_peer,
                    group=op.group,
                    shape=tuple(op.tensor.shape),
                    dtype=op.tensor.dtype,
                )
            )
            if op.op is self.isend:
                payload = op.tensor.detach().clone()
                self._queues[(group_key, rank, op.peer)].put(payload)
                work = _FakeWork(lambda: None)
            else:
                target = op.tensor
                q = self._queues[(group_key, op.peer, rank)]

                def _receive(dst_tensor: Any = target, src_q: Any = q) -> None:
                    received = src_q.get(timeout=15.0)
                    assert tuple(received.shape) == tuple(dst_tensor.shape)
                    assert received.dtype == dst_tensor.dtype
                    dst_tensor.copy_(received)

                work = _FakeWork(_receive)
            works.append(work)

        with self._lock:
            self.batch_calls[rank].append(recorded)
            self.works.extend(works)
        return works


def _run_threaded_ranks(world_size: int, fn: Any) -> list[Any]:
    results: list[Any] = [None] * world_size
    errors: list[BaseException] = []

    def _worker(rank: int) -> None:
        try:
            results[rank] = fn(rank)
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(world_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30.0)
        assert not t.is_alive(), "worker thread timed out"
    if errors:
        raise errors[0]
    return results


# ---------------------------------------------------------------------------
# 3. _scatter_to_tp_ranks tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tp_groups", "src_rank"),
    [
        (((0, 1), (2, 3)), 0),
        (((0, 1), (2, 3)), 1),
        (((0, 1, 2, 3),), 0),
        (((0, 1, 2, 3),), 2),
    ],
)
@pytest.mark.parametrize("provide_output_tensor", [False, True])
def test_scatter_to_tp_ranks_uses_batch_isend_irecv_and_global_peer_ranks(
    monkeypatch: pytest.MonkeyPatch,
    tp_groups: tuple[tuple[int, ...], ...],
    src_rank: int,
    provide_output_tensor: bool,
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("megatron.bridge")
    from art.megatron.runtime.bridge_runtime import _scatter_to_tp_ranks

    world_size = sum(len(g) for g in tp_groups)
    sim = _FakeBatchedP2PDist(world_size)
    monkeypatch.setattr(torch, "distributed", sim)

    # Distinct per-group tensors with non-contiguous dim=1 splits and fp32->bf16 cast.
    torch.manual_seed(1234 + src_rank)
    group_for_rank: dict[int, tuple[int, ...]] = {r: g for g in tp_groups for r in g}
    full_by_group: dict[tuple[int, ...], Any] = {
        g: torch.randn(7, 4 * len(g), dtype=torch.float32) + 10.0 * idx
        for idx, g in enumerate(tp_groups)
    }

    def _run_rank(rank: int) -> Any:
        sim.set_thread_rank(rank)
        tp_group = group_for_rank[rank]
        tp_rank = tp_group.index(rank)
        tp_size = len(tp_group)
        mapping = SimpleNamespace(
            tp_size=tp_size,
            tp_rank=tp_rank,
            tp_group=tp_group,
        )
        splits = (
            list(torch.chunk(full_by_group[tp_group], tp_size, dim=1))
            if tp_rank == src_rank
            else None
        )
        # Confirm splits are genuinely non-contiguous along dim=1.
        if splits is not None:
            assert not splits[0].is_contiguous()
        out_shape = torch.Size((7, 4))
        out_buf = (
            torch.full(out_shape, -999.0, dtype=torch.bfloat16)
            if provide_output_tensor
            else None
        )
        res = _scatter_to_tp_ranks(
            cast(Any, mapping),
            splits,
            out_shape,
            torch.bfloat16,
            torch.device("cpu"),
            src_rank=src_rank,
            output_tensor=out_buf,
        )
        if out_buf is not None:
            assert res.data_ptr() == out_buf.data_ptr()
        return res

    outputs = _run_threaded_ranks(world_size, _run_rank)

    # Verify bit-exact tensor contents on every rank and exact P2POp semantics.
    assert sim.works and all(w.waited for w in sim.works)
    for rank in range(world_size):
        tp_group = group_for_rank[rank]
        tp_rank = tp_group.index(rank)
        expected = list(torch.chunk(full_by_group[tp_group], len(tp_group), dim=1))[
            tp_rank
        ].to(dtype=torch.bfloat16)
        assert outputs[rank].dtype == torch.bfloat16
        assert torch.equal(outputs[rank], expected)

        calls = sim.batch_calls[rank]
        assert len(calls) == 1
        ops = calls[0]
        if tp_rank == src_rank:
            expected_peers = [
                (tp_group[pr], pr) for pr in range(len(tp_group)) if pr != src_rank
            ]
            assert [(op.op_name, op.peer, op.group_peer, op.group) for op in ops] == [
                ("isend", global_peer, group_peer, tp_group)
                for global_peer, group_peer in expected_peers
            ]
        else:
            assert len(ops) == 1
            op = ops[0]
            assert op.op_name == "irecv"
            assert op.peer == tp_group[src_rank]
            assert op.group_peer == src_rank
            assert op.group == tp_group


# ---------------------------------------------------------------------------
# 4. _exchange_batched_tensors tests
# ---------------------------------------------------------------------------


def test_exchange_batched_tensors_uses_batch_isend_irecv_multi_rank_and_multi_dtype(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("megatron.core")
    from art.megatron.lora import LoraShardMeta
    from art.megatron.weights import lora_publish

    world_size = 4
    sim = _FakeBatchedP2PDist(world_size)
    monkeypatch.setattr(torch, "distributed", sim)
    monkeypatch.setattr(lora_publish, "_distributed_ready", lambda: True)

    torch.manual_seed(42)
    local_by_rank: list[dict[str, Any]] = []
    metadata: list[LoraShardMeta] = []
    for owner in range(world_size):
        # Mix bfloat16 & float32, including a non-contiguous transposed view.
        bf16_a = (torch.randn(5, 3, dtype=torch.bfloat16) + owner).T
        assert not bf16_a.is_contiguous()
        bf16_b = torch.randn(4, 2, dtype=torch.bfloat16) - owner
        fp32_c = torch.randn(2, 6, dtype=torch.float32) * (owner + 1)
        tensors = {
            f"layer.{owner}.lora_A": bf16_a,
            f"layer.{owner}.lora_B": bf16_b,
            f"layer.{owner}.norm": fp32_c,
        }
        local_by_rank.append(tensors)
        for key, tensor in tensors.items():
            metadata.append(
                LoraShardMeta(
                    key=key,
                    owner_rank=owner,
                    shape=tuple(int(d) for d in tensor.shape),
                    dtype_name="bfloat16"
                    if tensor.dtype == torch.bfloat16
                    else "float32",
                    manifest={"sharded": False, "shard_world_size": 1},
                    block=f"layer.{owner}",
                )
            )

    outputs = _run_threaded_ranks(
        world_size,
        lambda r: (
            sim.set_thread_rank(r),
            lora_publish._exchange_batched_tensors(
                metadata,
                local_tensors=local_by_rank[r],
                rank=r,
                device=torch.device("cpu"),
            ),
        )[1],
    )

    assert sim.works and all(w.waited for w in sim.works)

    # Rank 0 receives all tensors bit-exactly; non-zero ranks return empty dict.
    rank0_received = outputs[0]
    assert len(rank0_received) == len(metadata)
    for owner in range(world_size):
        for key, expected in local_by_rank[owner].items():
            got = rank0_received[(owner, key)]
            assert got.dtype == expected.dtype
            assert got.shape == expected.shape
            assert torch.equal(got, expected.contiguous())
    for r in range(1, world_size):
        assert outputs[r] == {}

    # Rank 0 issues 1 coalesced batch_isend_irecv with 6 irecv ops in sorted
    # (owner_rank, dtype_name) order; each sender issues 1 batch with 2 isends.
    assert len(sim.batch_calls[0]) == 1
    assert [(op.op_name, op.peer, op.dtype) for op in sim.batch_calls[0][0]] == [
        ("irecv", 1, torch.bfloat16),
        ("irecv", 1, torch.float32),
        ("irecv", 2, torch.bfloat16),
        ("irecv", 2, torch.float32),
        ("irecv", 3, torch.bfloat16),
        ("irecv", 3, torch.float32),
    ]
    for r in range(1, world_size):
        assert len(sim.batch_calls[r]) == 1
        assert [(op.op_name, op.peer, op.dtype) for op in sim.batch_calls[r][0]] == [
            ("isend", 0, torch.bfloat16),
            ("isend", 0, torch.float32),
        ]


def test_exchange_batched_tensors_subset_rank_owners_and_empty_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("megatron.core")
    from art.megatron.lora import LoraShardMeta
    from art.megatron.weights import lora_publish

    world_size = 4
    sim = _FakeBatchedP2PDist(world_size)
    monkeypatch.setattr(torch, "distributed", sim)
    monkeypatch.setattr(lora_publish, "_distributed_ready", lambda: True)

    # Empty metadata -> zero batch_isend_irecv calls on any rank.
    empty_out = _run_threaded_ranks(
        world_size,
        lambda r: (
            sim.set_thread_rank(r),
            lora_publish._exchange_batched_tensors(
                [],
                local_tensors={},
                rank=r,
                device=torch.device("cpu"),
            ),
        )[1],
    )
    assert empty_out == [{}, {}, {}, {}]
    assert all(len(sim.batch_calls[r]) == 0 for r in range(world_size))

    # Subset-rank ownership: only ranks 0 and 2 own canonical shards (ranks 1 & 3 idle).
    t0 = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
    t2 = torch.arange(10, 22, dtype=torch.float32).reshape(3, 4)
    local_by_rank = [
        {"k0": t0},
        {},
        {"k2": t2},
        {},
    ]
    metadata = [
        LoraShardMeta(
            key="k0",
            owner_rank=0,
            shape=(2, 3),
            dtype_name="bfloat16",
            manifest={"sharded": False, "shard_world_size": 1},
            block="b0",
        ),
        LoraShardMeta(
            key="k2",
            owner_rank=2,
            shape=(3, 4),
            dtype_name="float32",
            manifest={"sharded": False, "shard_world_size": 1},
            block="b2",
        ),
    ]
    out = _run_threaded_ranks(
        world_size,
        lambda r: (
            sim.set_thread_rank(r),
            lora_publish._exchange_batched_tensors(
                metadata,
                local_tensors=local_by_rank[r],
                rank=r,
                device=torch.device("cpu"),
            ),
        )[1],
    )
    assert torch.equal(out[0][(0, "k0")], t0)
    assert torch.equal(out[0][(2, "k2")], t2)
    assert out[1] == {} and out[2] == {} and out[3] == {}
    assert len(sim.batch_calls[0]) == 1
    assert len(sim.batch_calls[1]) == 0
    assert len(sim.batch_calls[2]) == 1
    assert len(sim.batch_calls[3]) == 0
    assert sim.batch_calls[0][0][0].peer == 2
    assert sim.batch_calls[2][0][0].peer == 0
    assert all(w.waited for w in sim.works)


# ---------------------------------------------------------------------------
# 5. Real multi-process PyTorch Gloo end-to-end verification
# ---------------------------------------------------------------------------


def _gloo_worker(rank: int, world_size: int, rendezvous: str) -> None:
    import torch
    import torch.distributed as dist

    from art.megatron.lora import LoraShardMeta
    from art.megatron.runtime.bridge_runtime import _scatter_to_tp_ranks
    from art.megatron.weights import lora_publish

    dist.init_process_group(
        backend="gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        # Pre-create TP subgroups BEFORE forbidding unbatched send/recv.
        tp2_groups = [dist.new_group(ranks=[0, 1]), dist.new_group(ranks=[2, 3])]
        tp4_group = dist.new_group(ranks=[0, 1, 2, 3])
        # Initialize WORLD with a collective (mirrors _canonical_global_metadata).
        gathered: list[int | None] = [None] * world_size
        dist.all_gather_object(gathered, rank)
        assert gathered == list(range(world_size))

        # Forbid any unbatched dist.send / dist.recv during execution.
        def _forbid(*_args: Any, **_kwargs: Any) -> None:
            raise AssertionError("unbatched dist.send/recv called in real Gloo worker")

        orig_send, orig_recv = dist.send, dist.recv
        dist.send = _forbid  # type: ignore[assignment]
        dist.recv = _forbid  # type: ignore[assignment]
        try:
            # A. _scatter_to_tp_ranks on 2-rank subgroups [0, 1] and [2, 3]
            # for both src_rank=0 and src_rank=1.
            my_tp2 = tp2_groups[rank // 2]
            tp2_rank = dist.get_rank(my_tp2)
            for src_rank in (0, 1):
                base = torch.arange(48, dtype=torch.float32).reshape(6, 8) + (
                    100.0 * (rank // 2) + src_rank
                )
                splits = (
                    list(torch.chunk(base, 2, dim=1)) if tp2_rank == src_rank else None
                )
                mapping = SimpleNamespace(tp_size=2, tp_rank=tp2_rank, tp_group=my_tp2)
                out = _scatter_to_tp_ranks(
                    cast(Any, mapping),
                    splits,
                    torch.Size((6, 4)),
                    torch.bfloat16,
                    torch.device("cpu"),
                    src_rank=src_rank,
                )
                expected = list(torch.chunk(base, 2, dim=1))[tp2_rank].to(
                    dtype=torch.bfloat16
                )
                assert torch.equal(out, expected), (rank, src_rank, out, expected)

            # B. _scatter_to_tp_ranks on 4-rank TP group [0, 1, 2, 3], src_rank=2.
            base4 = torch.arange(80, dtype=torch.float32).reshape(5, 16)
            tp4_rank = dist.get_rank(tp4_group)
            mapping4 = SimpleNamespace(tp_size=4, tp_rank=tp4_rank, tp_group=tp4_group)
            out4 = _scatter_to_tp_ranks(
                cast(Any, mapping4),
                list(torch.chunk(base4, 4, dim=1)) if tp4_rank == 2 else None,
                torch.Size((5, 4)),
                torch.bfloat16,
                torch.device("cpu"),
                src_rank=2,
            )
            expected4 = list(torch.chunk(base4, 4, dim=1))[tp4_rank].to(
                dtype=torch.bfloat16
            )
            assert torch.equal(out4, expected4)

            # C. _exchange_batched_tensors: all 4 ranks, multi-dtype (bf16 + fp32).
            local_tensors = {
                f"k_bf16_{rank}": (
                    torch.arange(12, dtype=torch.bfloat16).reshape(3, 4) + rank * 10
                ).T,
                f"k_fp32_{rank}": torch.arange(10, dtype=torch.float32).reshape(2, 5)
                + rank * 100.0,
            }
            all_meta = []
            for r in range(world_size):
                all_meta.append(
                    LoraShardMeta(
                        key=f"k_bf16_{r}",
                        owner_rank=r,
                        shape=(4, 3),
                        dtype_name="bfloat16",
                        manifest={"sharded": False, "shard_world_size": 1},
                        block=f"b{r}",
                    )
                )
                all_meta.append(
                    LoraShardMeta(
                        key=f"k_fp32_{r}",
                        owner_rank=r,
                        shape=(2, 5),
                        dtype_name="float32",
                        manifest={"sharded": False, "shard_world_size": 1},
                        block=f"b{r}",
                    )
                )
            received = lora_publish._exchange_batched_tensors(
                all_meta,
                local_tensors=local_tensors,
                rank=rank,
                device=torch.device("cpu"),
            )
            if rank == 0:
                for r in range(world_size):
                    exp_bf16 = (
                        torch.arange(12, dtype=torch.bfloat16).reshape(3, 4) + r * 10
                    ).T.contiguous()
                    exp_fp32 = (
                        torch.arange(10, dtype=torch.float32).reshape(2, 5) + r * 100.0
                    )
                    assert torch.equal(received[(r, f"k_bf16_{r}")], exp_bf16)
                    assert torch.equal(received[(r, f"k_fp32_{r}")], exp_fp32)
            else:
                assert received == {}

            # D. _exchange_batched_tensors: subset-rank owners (ranks 0 and 2 only).
            subset_meta = [m for m in all_meta if m.owner_rank in (0, 2)]
            subset_received = lora_publish._exchange_batched_tensors(
                subset_meta,
                local_tensors=local_tensors if rank in (0, 2) else {},
                rank=rank,
                device=torch.device("cpu"),
            )
            if rank == 0:
                assert set(subset_received) == {
                    (0, "k_bf16_0"),
                    (0, "k_fp32_0"),
                    (2, "k_bf16_2"),
                    (2, "k_fp32_2"),
                }
                assert torch.equal(
                    subset_received[(2, "k_fp32_2")],
                    torch.arange(10, dtype=torch.float32).reshape(2, 5) + 200.0,
                )
            else:
                assert subset_received == {}
        finally:
            dist.send = orig_send  # type: ignore[assignment]
            dist.recv = orig_recv  # type: ignore[assignment]
    finally:
        dist.destroy_process_group()


def test_real_gloo_scatter_to_tp_ranks_and_exchange_batched_tensors(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("megatron.bridge")
    pytest.importorskip("megatron.core")
    if not torch.distributed.is_gloo_available():
        pytest.skip("PyTorch was built without Gloo")

    world_size = 4
    rendezvous = f"file://{tmp_path / 'gloo_rendezvous'}"
    children: list[subprocess.Popen[Any]] = []
    logs: list[Any] = []
    deadline = time.monotonic() + 90.0
    try:
        for rank in range(world_size):
            log_file = (tmp_path / f"rank-{rank}.log").open("w", encoding="utf-8")
            logs.append(log_file)
            children.append(
                subprocess.Popen(
                    [sys.executable, __file__, str(rank), str(world_size), rendezvous],
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    env=os.environ
                    | {
                        "PYTHONPATH": os.pathsep.join(
                            (
                                str(REPO_ROOT / "src"),
                                os.environ.get("PYTHONPATH", ""),
                            )
                        ),
                        "CUDA_VISIBLE_DEVICES": "",
                        "OMP_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1",
                        "MKL_NUM_THREADS": "1",
                    },
                )
            )
        for rank, child in enumerate(children):
            rc = child.wait(timeout=max(0.1, deadline - time.monotonic()))
            assert rc == 0, (tmp_path / f"rank-{rank}.log").read_text(encoding="utf-8")
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                child.kill()
        for log_file in logs:
            log_file.close()


if __name__ == "__main__":
    _gloo_worker(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
