import asyncio

import pytest

from art.utils import limit_concurrency


@pytest.mark.parametrize("keyed", [False, True])
def test_limit_concurrency_across_event_loops(keyed: bool) -> None:
    active: set[str] = set()
    peak = 0

    @limit_concurrency(1, derive_key=str if keyed else None)
    async def run(key: str) -> None:
        nonlocal peak
        assert key not in active
        active.add(key)
        peak = max(peak, len(active))
        await asyncio.sleep(0)
        active.remove(key)

    async def batch() -> None:
        await asyncio.gather(run("a"), run("a"), run("b"))

    # Contend for the same limit in two independent event loops.
    for _ in range(2):
        peak = 0
        asyncio.run(batch())
        assert peak == (2 if keyed else 1)
