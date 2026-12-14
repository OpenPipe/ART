"""Unit tests for SFT utilities."""

import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from art import ServerlessBackend, TrainableModel
from art.utils import wandb_sdk
from art.utils.sft import (
    create_lr_schedule,
    create_sft_dataset_iterator,
    iterate_file,
    train_sft_from_file,
)


# Helper to create a temporary JSONL file
def create_temp_jsonl(num_trajectories: int) -> Path:
    """Create a temporary JSONL file with dummy trajectories."""
    temp_file = tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False)
    for i in range(num_trajectories):
        data = {
            "messages": [
                {"role": "user", "content": f"Message {i}"},
                {"role": "assistant", "content": f"Response {i}"},
            ],
        }
        temp_file.write(json.dumps(data) + "\n")
    temp_file.close()
    return Path(temp_file.name)


def test_iterate_file():
    """Test iterate_file reads trajectories correctly."""
    jsonl_file = create_temp_jsonl(10)

    try:
        trajectories = list(iterate_file(str(jsonl_file), epochs=1))

        assert len(trajectories) == 10

    finally:
        jsonl_file.unlink()


def test_iterate_file_multiple_epochs():
    """Test iterate_file with multiple epochs."""
    jsonl_file = create_temp_jsonl(10)

    try:
        trajectories = list(iterate_file(str(jsonl_file), epochs=3))

        # Should have 30 trajectories (10 * 3 epochs)
        assert len(trajectories) == 30

    finally:
        jsonl_file.unlink()


def test_iterate_file_with_initial_skip():
    """Test iterate_file with initial_skip for resuming."""
    jsonl_file = create_temp_jsonl(10)

    try:
        # Skip first 5 trajectories
        trajectories = list(iterate_file(str(jsonl_file), epochs=1, initial_skip=5))

        assert len(trajectories) == 5

    finally:
        jsonl_file.unlink()


def test_iterate_file_deterministic():
    """Test that iterate_file is deterministic with same seed."""
    jsonl_file = create_temp_jsonl(20)

    try:
        traj1 = list(iterate_file(str(jsonl_file), epochs=1, seed=42))
        traj2 = list(iterate_file(str(jsonl_file), epochs=1, seed=42))

        # Should get same order
        for t1, t2 in zip(traj1, traj2):
            assert t1.messages_and_choices == t2.messages_and_choices

    finally:
        jsonl_file.unlink()


@pytest.mark.asyncio
async def test_train_sft_from_file_forwards_assistant_turns():
    """Test that file-based SFT can train only on the final assistant turn."""
    jsonl_file = create_temp_jsonl(2)
    train_sft = AsyncMock()
    model = cast(
        TrainableModel[Any, dict[str, Any]],
        SimpleNamespace(train_sft=train_sft),
    )

    try:
        await train_sft_from_file(
            model=model,
            file_path=str(jsonl_file),
            batch_size=2,
            assistant_turns="last",
        )
    finally:
        jsonl_file.unlink()

    await_args = train_sft.await_args
    assert await_args is not None
    config = await_args.args[1]
    assert config.assistant_turns == "last"


def _mock_model(
    **attributes: Any,
) -> tuple[TrainableModel[Any, dict[str, Any]], AsyncMock]:
    train_sft = AsyncMock()
    model = cast(
        TrainableModel[Any, dict[str, Any]],
        SimpleNamespace(train_sft=train_sft, **attributes),
    )
    return model, train_sft


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("initial_step", "final_step"), [(0, 0), (1, 1), (2, 1), (4, None)]
)
async def test_train_sft_from_file_skips_empty_window(
    tmp_path: Path, initial_step: int, final_step: int | None
):
    data = tmp_path / "train.jsonl"
    shutil.move(create_temp_jsonl(6), data)
    model, train_sft = _mock_model()

    await train_sft_from_file(
        model, str(data), batch_size=2, initial_step=initial_step, final_step=final_step
    )

    train_sft.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("initial_step", "final_step"), [(-1, 2), (0, -1)])
async def test_train_sft_from_file_rejects_negative_steps(
    tmp_path: Path, initial_step: int, final_step: int
):
    data = tmp_path / "train.jsonl"
    shutil.move(create_temp_jsonl(6), data)
    model, train_sft = _mock_model()

    with pytest.raises(ValueError, match="non-negative"):
        await train_sft_from_file(
            model,
            str(data),
            batch_size=2,
            initial_step=initial_step,
            final_step=final_step,
        )
    train_sft.assert_not_awaited()


@pytest.mark.asyncio
async def test_train_sft_from_file_stops_at_exclusive_step(tmp_path: Path):
    data = tmp_path / "train.jsonl"
    shutil.move(create_temp_jsonl(6), data)
    model, train_sft = _mock_model()

    await train_sft_from_file(
        model,
        str(data),
        batch_size=2,
        initial_step=1,
        final_step=2,
        shuffle_buffer_size=1,
    )

    args = train_sft.await_args
    assert args is not None
    assert [t.messages()[0]["content"] for t in args.args[0]] == [
        "Message 2",
        "Message 3",
    ]
    assert args.args[1].learning_rate == pytest.approx([1e-4])


@pytest.mark.asyncio
async def test_train_sft_from_file_records_dataset_artifact():
    jsonl_file = create_temp_jsonl(2)
    model, train_sft = _mock_model()

    try:
        await train_sft_from_file(
            model=model,
            file_path=str(jsonl_file),
            dataset_artifact="wandb-registry-datasets/sft-data:latest",
        )
    finally:
        jsonl_file.unlink()

    await_args = train_sft.await_args
    assert await_args is not None
    assert await_args.kwargs["input_artifacts"] == [
        "wandb-registry-datasets/sft-data:latest"
    ]


@pytest.mark.asyncio
async def test_train_sft_from_file_without_dataset_artifact_records_nothing():
    jsonl_file = create_temp_jsonl(2)
    model, train_sft = _mock_model()

    try:
        await train_sft_from_file(model=model, file_path=str(jsonl_file))
    finally:
        jsonl_file.unlink()

    await_args = train_sft.await_args
    assert await_args is not None
    assert await_args.kwargs["input_artifacts"] is None


@pytest.mark.asyncio
async def test_train_sft_from_file_downloads_dataset_artifact(tmp_path: Path):
    jsonl_file = create_temp_jsonl(4)
    (tmp_path / "nested").mkdir()
    jsonl_file.rename(tmp_path / "nested" / "train.jsonl")
    dataset = SimpleNamespace(name="sft-data:v0", download=lambda: str(tmp_path))
    model, train_sft = _mock_model()

    await train_sft_from_file(
        model=model,
        dataset_artifact=dataset,  # type: ignore[arg-type]
        batch_size=2,
    )

    await_args = train_sft.await_args
    assert await_args is not None
    assert len(list(await_args.args[0])) == 4
    assert await_args.kwargs["input_artifacts"] == [dataset]


@pytest.mark.asyncio
async def test_train_sft_from_file_rejects_ambiguous_dataset_artifact(
    tmp_path: Path,
):
    (tmp_path / "a.jsonl").write_text("")
    (tmp_path / "b.jsonl").write_text("")
    dataset = SimpleNamespace(name="sft-data:v0", download=lambda: str(tmp_path))
    model, train_sft = _mock_model()

    with pytest.raises(ValueError, match="found a.jsonl, b.jsonl"):
        await train_sft_from_file(model=model, dataset_artifact=dataset)  # type: ignore[arg-type]
    train_sft.assert_not_awaited()


@pytest.mark.asyncio
async def test_train_sft_from_file_prefers_train_jsonl(tmp_path: Path):
    create_temp_jsonl(4).rename(tmp_path / "train.jsonl")
    create_temp_jsonl(2).rename(tmp_path / "val.jsonl")
    dataset = SimpleNamespace(name="sft-data:v0", download=lambda: str(tmp_path))
    model, train_sft = _mock_model()

    await train_sft_from_file(
        model=model,
        dataset_artifact=dataset,  # type: ignore[arg-type]
        batch_size=2,
    )

    await_args = train_sft.await_args
    assert await_args is not None
    assert len(list(await_args.args[0])) == 4


@pytest.mark.asyncio
async def test_train_sft_from_file_records_the_version_it_downloads(tmp_path: Path):
    create_temp_jsonl(2).rename(tmp_path / "train.jsonl")
    # "latest" resolves to v3 here; lineage must name v3 even if latest moves on.
    resolved = SimpleNamespace(name="sft-data:v3", download=lambda: str(tmp_path))
    api = MagicMock()
    api.artifact.return_value = resolved
    model, train_sft = _mock_model(entity="entity", project="project")

    with patch("art.utils.wandb_sdk.api", return_value=api) as make_api:
        await train_sft_from_file(
            model=model,
            dataset_artifact="wandb-artifact:///entity/project/sft-data:latest",
        )

    api.artifact.assert_called_once_with("entity/project/sft-data:latest")
    assert make_api.call_args.kwargs == {
        "api_key": None,
        "overrides": {"entity": "entity", "project": "project"},
    }
    await_args = train_sft.await_args
    assert await_args is not None
    assert await_args.kwargs["input_artifacts"] == [resolved]


@pytest.mark.asyncio
async def test_train_sft_from_file_downloads_with_the_serverless_api_key(
    tmp_path: Path,
):
    create_temp_jsonl(2).rename(tmp_path / "train.jsonl")
    api = MagicMock()
    api.artifact.return_value = SimpleNamespace(
        name="sft-data:v0", download=lambda: str(tmp_path)
    )
    with patch("art.serverless.backend.Client") as client_cls:
        client_cls.return_value = MagicMock(
            api_key="backend-key", base_url="http://serverless.test/v1"
        )
        backend = ServerlessBackend(api_key="backend-key")
    model, _ = _mock_model(entity=None, project="project", _backend=backend)

    with patch("art.utils.wandb_sdk.api", return_value=api) as make_api:
        await train_sft_from_file(model=model, dataset_artifact="sft-data:v0")

    assert make_api.call_args.kwargs == {
        "api_key": "backend-key",
        "overrides": {"project": "project"},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("final_step", [None, 0])
async def test_train_sft_from_file_requires_a_data_source(final_step: int | None):
    model, train_sft = _mock_model()

    with pytest.raises(ValueError, match="file_path or dataset_artifact"):
        await train_sft_from_file(model=model, final_step=final_step)
    train_sft.assert_not_awaited()


@pytest.mark.parametrize(
    ("ref", "path"),
    [
        ("wandb-artifact:///entity/project/data:v0", "entity/project/data:v0"),
        ("wandb-artifact://entity/project/data:v0", "entity/project/data:v0"),
        ("wandb-registry-datasets/data:latest", "wandb-registry-datasets/data:latest"),
    ],
)
def test_artifact_path_accepts_wandb_artifact_urls(ref: str, path: str):
    assert wandb_sdk.artifact_path(ref) == path


def test_lr_schedule_warmup_not_zero():
    """Test that warmup doesn't start at lr=0."""
    lrs = create_lr_schedule(
        total_steps=10,
        peak_lr=1e-4,
        method="constant",
        warmup_steps=5,
        min_lr=0.0,
    )

    # First step should NOT be 0
    assert lrs[0] > 0
    # Should reach peak_lr by end of warmup
    assert lrs[4] == pytest.approx(1e-4)
    # After warmup, should stay at peak_lr (constant schedule)
    assert lrs[5] == pytest.approx(1e-4)


def test_lr_schedule_edge_cases():
    """Test LR schedule edge cases."""
    # Empty schedule
    lrs = create_lr_schedule(total_steps=0, peak_lr=1e-4)
    assert lrs == []

    # Single step
    lrs = create_lr_schedule(total_steps=1, peak_lr=1e-4)
    assert len(lrs) == 1
    assert lrs[0] == pytest.approx(1e-4)

    # Warmup steps >= total_steps (edge case)
    lrs = create_lr_schedule(total_steps=5, peak_lr=1e-4, warmup_steps=10)
    assert len(lrs) == 5
    # Should not crash and should produce valid learning rates
    assert all(lr > 0 for lr in lrs)


def test_lr_schedule_decay_methods():
    """Test that cosine and linear decay work correctly."""
    peak_lr = 1e-4
    min_lr = 1e-5

    # Linear decay: should go from peak_lr to min_lr
    lrs = create_lr_schedule(
        total_steps=5, peak_lr=peak_lr, method="linear", min_lr=min_lr
    )
    assert lrs[0] == pytest.approx(peak_lr)  # Start at peak
    assert lrs[-1] == pytest.approx(min_lr)  # End at min
    # Should be monotonically decreasing
    for i in range(len(lrs) - 1):
        assert lrs[i] >= lrs[i + 1]

    # Cosine decay: should go from peak_lr to min_lr
    lrs = create_lr_schedule(
        total_steps=5, peak_lr=peak_lr, method="cosine", min_lr=min_lr
    )
    assert lrs[0] == pytest.approx(peak_lr)  # Start at peak
    assert lrs[-1] == pytest.approx(min_lr)  # End at min


def test_lr_schedule_no_warmup():
    """Test schedule with warmup_steps=0."""
    lrs = create_lr_schedule(
        total_steps=5, peak_lr=1e-4, method="linear", warmup_steps=0, min_lr=0
    )
    assert len(lrs) == 5
    assert lrs[0] == pytest.approx(1e-4)  # Start at peak (no warmup)
    assert lrs[-1] == pytest.approx(0)  # End at min_lr


def _make_trajectories(n: int):
    """Create n dummy trajectories."""
    from art.trajectories import Trajectory

    return [
        Trajectory(
            messages_and_choices=[
                {"role": "user", "content": f"Message {i}"},
                {"role": "assistant", "content": f"Response {i}"},
            ],
        )
        for i in range(n)
    ]


def test_create_sft_dataset_iterator_lr_schedule_continuity():
    """Test that concatenated chunk LRs match the full schedule from create_lr_schedule."""
    trajs = _make_trajectories(100)

    # Compute the expected full schedule directly
    import math

    total_batches = math.ceil(len(trajs) / 2) * 2  # 2 epochs
    warmup_steps = int(total_batches * 0.1)
    expected_lrs = create_lr_schedule(
        total_steps=total_batches,
        peak_lr=2e-4,
        method="linear",
        warmup_steps=warmup_steps,
    )

    chunks = list(
        create_sft_dataset_iterator(
            trajs,
            chunk_size=15,
            epochs=2,
            batch_size=2,
            peak_lr=2e-4,
            seed=42,
            show_progress=False,
        )
    )

    all_lrs: list[float] = []
    for chunk in chunks:
        lr = chunk.config.learning_rate
        if isinstance(lr, list):
            all_lrs.extend(lr)
        else:
            all_lrs.append(lr)

    assert expected_lrs == all_lrs


def test_create_sft_dataset_iterator_step_tracking():
    """Test that step, epoch, and epoch_step are correct on each chunk."""
    trajs = _make_trajectories(20)
    chunks = list(
        create_sft_dataset_iterator(
            trajs,
            chunk_size=5,  # 5 batches * 2 batch_size = 10 trajectories per chunk
            epochs=2,
            batch_size=2,
            peak_lr=1e-4,
            show_progress=False,
        )
    )

    # 20 trajs, chunk_size=5 batches -> 10 trajs/chunk -> 2 chunks per epoch, 2 epochs -> 4 chunks
    assert len(chunks) == 4

    assert chunks[0].step == 0
    assert chunks[0].epoch == 0
    assert chunks[0].epoch_step == 0

    assert chunks[1].step == 5  # 10 trajs / batch_size 2 = 5 batches
    assert chunks[1].epoch == 0
    assert chunks[1].epoch_step == 5

    assert chunks[2].step == 10
    assert chunks[2].epoch == 1
    assert chunks[2].epoch_step == 0

    assert chunks[3].step == 15
    assert chunks[3].epoch == 1
    assert chunks[3].epoch_step == 5


def test_create_sft_dataset_iterator_initial_step():
    """Test that initial_step skips completed chunks."""
    trajs = _make_trajectories(100)
    all_chunks = list(
        create_sft_dataset_iterator(
            trajs,
            chunk_size=25,  # 25 batches * 2 batch_size = 50 trajectories per chunk
            epochs=1,
            batch_size=2,
            peak_lr=2e-4,
            show_progress=False,
        )
    )

    # Resume from step 25 (after first chunk of 25 batches)
    resumed_chunks = list(
        create_sft_dataset_iterator(
            trajs,
            chunk_size=25,
            epochs=1,
            batch_size=2,
            peak_lr=2e-4,
            initial_step=25,
            show_progress=False,
        )
    )

    assert len(all_chunks) == 2
    assert len(resumed_chunks) == 1
    # Resumed chunk should have the same LRs as the second full chunk
    assert resumed_chunks[0].config.learning_rate == all_chunks[1].config.learning_rate


def test_create_sft_dataset_iterator_deterministic():
    """Test that create_sft_dataset_iterator is deterministic with the same seed."""
    trajs = _make_trajectories(50)

    chunks1 = list(
        create_sft_dataset_iterator(
            trajs, chunk_size=10, epochs=2, batch_size=2, seed=42, show_progress=False
        )
    )
    chunks2 = list(
        create_sft_dataset_iterator(
            trajs, chunk_size=10, epochs=2, batch_size=2, seed=42, show_progress=False
        )
    )

    assert len(chunks1) == len(chunks2)
    for c1, c2 in zip(chunks1, chunks2):
        assert c1.config.learning_rate == c2.config.learning_rate
        assert c1.step == c2.step
        for t1, t2 in zip(c1.trajectories, c2.trajectories):
            assert t1.messages_and_choices == t2.messages_and_choices


def test_create_sft_dataset_iterator_empty_input():
    """Test that empty trajectories yields no chunks."""
    chunks = list(create_sft_dataset_iterator([], chunk_size=10, show_progress=False))
    assert chunks == []


def test_create_sft_dataset_iterator_single_chunk():
    """Test that chunk_size >= dataset produces one chunk with full schedule."""
    import math

    trajs = _make_trajectories(10)

    chunks = list(
        create_sft_dataset_iterator(
            trajs,
            chunk_size=100,  # larger than dataset
            epochs=1,
            batch_size=2,
            peak_lr=1e-4,
            seed=42,
            show_progress=False,
        )
    )

    total_batches = math.ceil(10 / 2)
    warmup_steps = int(total_batches * 0.1)
    expected_lrs = create_lr_schedule(
        total_steps=total_batches,
        peak_lr=1e-4,
        method="linear",
        warmup_steps=warmup_steps,
    )

    assert len(chunks) == 1
    assert chunks[0].config.learning_rate == expected_lrs
    assert chunks[0].config.batch_size == 2
    assert len(chunks[0].trajectories) == 10


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
