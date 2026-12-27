"""Context-parallel group means must keep distinct group ids distinct.

``_distributed_group_mean`` used to cast ids to float32, which cannot represent
every integer above 2**24, so neighbouring ids merged into one group
(OpenPipe/ART#1102). The non-distributed ``group_aggregate`` keeps the native
dtype; both paths must agree.
"""

from __future__ import annotations

from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from art.megatron.context_parallel.loss_inputs import _distributed_group_mean
from art.utils.group_aggregate import group_aggregate

BASE = 2**24


def test_distributed_group_mean_keeps_large_ids_distinct(tmp_path) -> None:
    mp.spawn(
        _worker,
        args=(f"file://{tmp_path / 'init'}",),
        nprocs=2,
        join=True,
    )


def _worker(rank: int, init_method: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    try:
        # Each CP rank holds half of every sequence: ids BASE and BASE + 1 span
        # both ranks, and BASE + 2 appears only on rank 1.
        by = torch.tensor([[BASE, BASE + 1], [BASE + 1, BASE + 2]])[rank : rank + 1]
        values = torch.tensor([[1.0, 3.0], [5.0, 7.0]])[rank : rank + 1]

        result = _distributed_group_mean(values, by=by, group=dist.group.WORLD)

        all_by = torch.tensor([[BASE, BASE + 1, BASE + 1, BASE + 2]])
        all_values = torch.tensor([[1.0, 3.0, 5.0, 7.0]])
        expected = group_aggregate(all_values, by=all_by, reduce="mean")
        expected = expected.reshape(2, 2)[rank : rank + 1]
        torch.testing.assert_close(result, expected)
    finally:
        dist.destroy_process_group()
