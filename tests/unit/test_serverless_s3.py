from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from art import TrainableModel
from art.serverless.backend import ServerlessBackend


@pytest.mark.parametrize("fail_sync", [False, True])
async def test_checkpoint_push_isolated_from_local_downloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_sync: bool
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    model = TrainableModel(
        name="model",
        run_name="run",
        project="project",
        base_model="base",
        entity="entity",
        id="model-id",
    )
    with patch("art.serverless.backend.Client") as client:
        checkpoints = client.return_value.models.checkpoints
        checkpoints.list.return_value.__aiter__.return_value = [SimpleNamespace(step=7)]
        backend = ServerlessBackend(api_key="test-key")

    def download(root: str) -> None:
        (Path(root) / "adapter.safetensors").touch()

    uploaded: list[Path] = []

    async def sync(source: str, destination: str, **kwargs: object) -> None:
        uploaded.append(Path(source))
        assert [p.name for p in Path(source).iterdir()] == ["adapter.safetensors"]
        if fail_sync:
            raise RuntimeError("upload interrupted")

    with (
        patch("art.serverless.backend.wandb_sdk.api") as api,
        patch("art.utils.s3.ensure_bucket_exists"),
        patch("art.utils.s3.s3_sync", sync),
    ):
        api.return_value.artifact.return_value.download.side_effect = download
        # A direct download may already contain files outside the artifact.
        local = Path(await backend._experimental_pull_model_checkpoint(model, step=7))
        notes = local / "notes.txt"
        notes.touch()

        if fail_sync:
            with pytest.raises(RuntimeError, match="upload interrupted"):
                await backend._experimental_push_to_s3(model, s3_bucket="bucket")
        else:
            await backend._experimental_push_to_s3(model, s3_bucket="bucket")

    assert len(uploaded) == 1
    assert not uploaded[0].exists()
    assert notes.exists()
