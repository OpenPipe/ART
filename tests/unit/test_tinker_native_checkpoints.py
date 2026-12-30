from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from tinker.types.checkpoint import Checkpoint, ParsedCheckpointTinkerPath

from art.tinker_native.backend import TinkerNativeBackend


def _checkpoint(tinker_path: str) -> Checkpoint:
    parsed = ParsedCheckpointTinkerPath.from_tinker_path(tinker_path)
    return Checkpoint(
        checkpoint_id=parsed.checkpoint_id,
        checkpoint_type=parsed.checkpoint_type,
        time=datetime.now(timezone.utc),
        tinker_path=tinker_path,
    )


@pytest.mark.asyncio
async def test_list_checkpoints_finds_training_and_sampler_checkpoints(
    tmp_path,
) -> None:
    backend = TinkerNativeBackend(tinker_api_key="test-key", path=str(tmp_path))
    checkpoints = [
        _checkpoint("tinker://run-1/sampler_weights/step_000000"),
        _checkpoint("tinker://run-1/sampler_weights/step_000001"),
        _checkpoint("tinker://run-1/weights/step_000001"),
        _checkpoint("tinker://run-1/sampler_weights/final"),
        _checkpoint("tinker://run-1/external_weights/step_000001"),
    ]

    async def list_checkpoints_async(run_id: str) -> SimpleNamespace:
        assert run_id == "run-1"
        return SimpleNamespace(checkpoints=checkpoints)

    training_paths, sampler_paths = await backend._list_checkpoints(
        SimpleNamespace(list_checkpoints_async=list_checkpoints_async), ["run-1"]
    )

    assert training_paths == {1: "tinker://run-1/weights/step_000001"}
    assert sampler_paths == {
        0: "tinker://run-1/sampler_weights/step_000000",
        1: "tinker://run-1/sampler_weights/step_000001",
    }
