import asyncio
import sys
from unittest.mock import patch

import pytest

from art.utils.s3 import S3SyncError, s3_sync


@pytest.mark.asyncio
async def test_cancelled_sync_reaps_the_transfer_process() -> None:
    child = await asyncio.create_subprocess_exec(
        sys.executable, "-c", "import time; time.sleep(60)"
    )
    started = asyncio.Event()

    async def launch(*args: str, **kwargs: object) -> asyncio.subprocess.Process:
        started.set()
        return child

    try:
        with patch("art.utils.s3.asyncio.create_subprocess_exec", launch):
            transfer = asyncio.create_task(s3_sync("source", "s3://bucket/path"))
            await asyncio.wait_for(started.wait(), timeout=5)
            transfer.cancel()
            with pytest.raises(asyncio.CancelledError):
                await transfer
            assert child.returncode is not None
    finally:
        if child.returncode is None:
            child.kill()
            await child.wait()


@pytest.mark.asyncio
async def test_unsuccessful_sync_preserves_exit_status() -> None:
    child = await asyncio.create_subprocess_exec(
        sys.executable, "-c", "raise SystemExit(7)"
    )
    with patch("art.utils.s3.asyncio.create_subprocess_exec", return_value=child):
        with pytest.raises(S3SyncError, match="exited with status 7"):
            await s3_sync("source", "s3://bucket/path")
