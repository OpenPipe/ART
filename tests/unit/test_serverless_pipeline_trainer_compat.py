from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from art import TrainableModel, Trajectory, TrajectoryGroup
from art.serverless.backend import ServerlessBackend
from art.types import TrainConfig, TrainSFTConfig


def _make_group() -> TrajectoryGroup:
    return TrajectoryGroup(
        [
            Trajectory(
                reward=1.0,
                messages_and_choices=[
                    {"role": "user", "content": "prompt"},
                    {"role": "assistant", "content": "answer"},
                ],
            )
        ]
    )


def _make_backend() -> ServerlessBackend:
    with patch("art.serverless.backend.Client") as client_cls:
        client = MagicMock()
        client.base_url = "http://serverless.test/v1"
        client_cls.return_value = client
        return ServerlessBackend(api_key="test-key")


@pytest.mark.asyncio
async def test_serverless_train_accepts_pipeline_trainer_kwargs() -> None:
    backend = _make_backend()
    model = TrainableModel(
        run_name="serverless-pipeline-compat",
        name="serverless-pipeline-compat",
        project="pipeline-tests",
        base_model="test-model",
    )
    model.id = "model-id"
    model.entity = "entity"

    seen: dict[str, Any] = {}

    async def fake_train_model(
        _model: TrainableModel,
        _groups: list[TrajectoryGroup],
        config: TrainConfig,
        dev_config: dict[str, Any],
        verbose: bool = False,
    ):
        seen["config"] = config
        seen["dev_config"] = dev_config
        seen["verbose"] = verbose
        yield {"loss": 0.25}

    setattr(backend, "_train_model", fake_train_model)
    backend._get_step = AsyncMock(return_value=3)  # type: ignore[method-assign]

    with patch.object(model, "_get_wandb_run", return_value=None):
        result = await backend.train(
            model,
            [_make_group()],
            learning_rate=2e-5,
            loss_fn="ppo",
            normalize_advantages=False,
            save_checkpoint=False,
            optimizer_save_interval=7,
            packed_sequence_length=4096,
            kl_penalty_coef=0.1,
            kl_ref_adapter_path="/tmp/ref-adapter",
            allow_training_without_logprobs=True,
            plot_tensors=True,
            truncated_importance_sampling=2.0,
            scale_learning_rate_by_reward_std_dev=True,
            logprob_calculation_chunk_size=512,
            num_trajectories_learning_rate_multiplier_power=0.5,
            verbose=True,
        )

    assert result.step == 3
    assert (
        result.artifact_name == "entity/pipeline-tests/serverless-pipeline-compat:step3"
    )
    assert seen["config"].learning_rate == 2e-5
    assert seen["config"].kl_penalty_coef == 0.1
    assert seen["verbose"] is True
    assert seen["dev_config"] == {
        "advantage_balance": 0.0,
        "allow_training_without_logprobs": True,
        "importance_sampling_level": "token",
        "kl_penalty_coef": 0.1,
        "kl_penalty_source": "sample",
        "kl_ref_adapter_path": "/tmp/ref-adapter",
        "logprob_calculation_chunk_size": 512,
        "mask_prob_ratio": False,
        "num_trajectories_learning_rate_multiplier_power": 0.5,
        "packed_sequence_length": 4096,
        "plot_tensors": True,
        "ppo": True,
        "precalculate_logprobs": False,
        "scale_learning_rate_by_reward_std_dev": True,
        "scale_rewards": False,
        "truncated_importance_sampling": 2.0,
    }


@pytest.mark.asyncio
async def test_serverless_train_rejects_unsupported_pipeline_kwargs() -> None:
    backend = _make_backend()
    model = TrainableModel(
        run_name="serverless-pipeline-rejects",
        name="serverless-pipeline-rejects",
        project="pipeline-tests",
        base_model="test-model",
    )

    with pytest.raises(ValueError, match="loss_fn_config=None"):
        await backend.train(model, [_make_group()], loss_fn_config={"clip": 0.2})

    with pytest.raises(ValueError, match="adam_params=None"):
        await backend.train(model, [_make_group()], adam_params=object())

    with pytest.raises(ValueError, match="conflicting loss_fn and ppo"):
        await backend.train(model, [_make_group()], loss_fn="ppo", ppo=False)

    with pytest.raises(ValueError, match="kl_penalty_step_lag must be >= 1"):
        await backend.train(model, [_make_group()], kl_penalty_step_lag=0)

    with pytest.raises(ValueError, match="Only one of"):
        await backend.train(
            model,
            [_make_group()],
            kl_penalty_reference_step=0,
            kl_penalty_step_lag=1,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("sft", [False, True])
async def test_poll_resumes_after_training_started(sft: bool) -> None:
    backend = _make_backend()
    model = TrainableModel(
        name="event-cursor",
        run_name="event-cursor",
        project="pipeline-tests",
        base_model="test-model",
    )
    model.id = "model-id"
    model.entity = "entity"
    jobs = backend._client.sft_training_jobs if sft else backend._client.training_jobs
    cursors: list[Any] = []

    async def events_list(*, training_job_id: str, after: Any):
        cursors.append(after)
        if len(cursors) == 1:
            yield SimpleNamespace(
                id="start", type="training_started", data={"num_sequences": 1}
            )
        else:
            yield SimpleNamespace(id="end", type="training_ended", data={})

    with (
        patch.object(jobs, "create", AsyncMock(return_value=SimpleNamespace(id="job"))),
        patch.object(jobs.events, "list", events_list),
        patch("art.serverless.backend.asyncio.sleep", AsyncMock()),
        patch("art.serverless.backend.wandb_sdk.settings"),
        patch("art.serverless.backend.wandb_sdk.init"),
        patch("art.serverless.backend.wandb_sdk.artifact"),
        patch.object(model, "_get_wandb_run", return_value=None),
    ):
        group = _make_group()
        events = (
            backend._train_sft(model, group.trajectories, TrainSFTConfig(), {})
            if sft
            else backend._train_model(model, [group], TrainConfig(), {})
        )
        async for _ in events:
            pass

    assert cursors[1:] == ["start"]


@pytest.mark.asyncio
async def test_serverless_train_model_forwards_experimental_config() -> None:
    backend = _make_backend()
    model = TrainableModel(
        run_name="serverless-config-payload",
        name="serverless-config-payload",
        project="pipeline-tests",
        base_model="test-model",
    )
    model.id = "model-id"

    captured: dict[str, Any] = {}
    backend._client.training_jobs.create = AsyncMock(  # type: ignore[attr-defined]
        side_effect=lambda **kwargs: (
            captured.update(kwargs) or SimpleNamespace(id="training-job-id")
        )
    )

    async def events_list(**_kwargs: Any):
        yield SimpleNamespace(id="event-id", type="training_ended", data={})

    setattr(backend._client.training_jobs.events, "list", events_list)  # type: ignore[attr-defined]

    async def no_sleep(_seconds: float) -> None:
        return None

    with patch("art.serverless.backend.asyncio.sleep", no_sleep):
        async for _ in backend._train_model(
            model,
            [_make_group()],
            TrainConfig(learning_rate=7e-6, kl_penalty_coef=0.2),
            {
                "advantage_balance": 0.3,
                "allow_training_without_logprobs": True,
                "epsilon": 0.1,
                "epsilon_high": 0.2,
                "importance_sampling_level": "sequence",
                "kimi_k2_tau": 0.4,
                "kl_penalty_coef": 0.2,
                "kl_penalty_reference_step": 0,
                "kl_penalty_source": "sample",
                "kl_ref_adapter_path": "/tmp/ref",
                "logprob_calculation_chunk_size": 512,
                "mask_prob_ratio": True,
                "max_negative_advantage_importance_sampling_weight": 3.0,
                "num_trajectories_learning_rate_multiplier_power": 0.5,
                "packed_sequence_length": 4096,
                "plot_tensors": True,
                "ppo": True,
                "precalculate_logprobs": True,
                "scale_learning_rate_by_reward_std_dev": True,
                "scale_rewards": False,
                "truncated_importance_sampling": 2.0,
            },
        ):
            pass

    payload = captured["experimental_config"]
    assert payload["learning_rate"] == 7e-6
    assert payload["loss_fn"] == "ppo"
    assert payload["normalize_advantages"] is False
    assert payload["packed_sequence_length"] == 4096
    assert payload["kl_penalty_coef"] == 0.2
    assert payload["kl_penalty_reference_step"] == 0
    assert payload["kl_penalty_source"] == "sample"
    assert payload["kl_ref_adapter_path"] == "/tmp/ref"
    assert payload["allow_training_without_logprobs"] is True
    assert payload["scale_learning_rate_by_reward_std_dev"] is True


@pytest.mark.asyncio
async def test_serverless_train_sft_forwards_config() -> None:
    backend = _make_backend()
    model = TrainableModel(
        run_name="serverless-sft-config-payload",
        name="serverless-sft-config-payload",
        project="pipeline-tests",
        base_model="test-model",
    )
    model.id = "model-id"
    model.entity = "entity"
    model.run_id = "canonical-run-id"

    captured: dict[str, Any] = {}
    backend._client.sft_training_jobs.create = AsyncMock(  # type: ignore[attr-defined]
        side_effect=lambda **kwargs: (
            captured.update(kwargs) or SimpleNamespace(id="sft-training-job-id")
        )
    )

    async def events_list(**_kwargs: Any):
        yield SimpleNamespace(id="event-id", type="training_ended", data={})

    setattr(backend._client.sft_training_jobs.events, "list", events_list)  # type: ignore[attr-defined]

    async def no_sleep(_seconds: float) -> None:
        return None

    class FakeArtifact:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def add_file(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def wait(self):
            return self

    class FakeRun:
        def log_artifact(self, artifact):
            return artifact

        def finish(self) -> None:
            pass

    trajectory = Trajectory(
        messages_and_choices=[
            {"role": "user", "content": "prompt"},
            {"role": "assistant", "content": "answer"},
        ],
    )

    with patch.object(model, "_get_wandb_run", return_value=None):
        with (
            patch("art.serverless.backend.wandb_sdk.artifact", FakeArtifact),
            patch("art.serverless.backend.wandb_sdk.init", return_value=FakeRun()),
            patch("art.serverless.backend.wandb_sdk.settings", lambda **kwargs: kwargs),
        ):
            with patch("art.serverless.backend.asyncio.sleep", no_sleep):
                async for _ in backend._train_sft(
                    model,
                    [trajectory],
                    TrainSFTConfig(
                        learning_rate=[1e-4],
                        batch_size=2,
                        assistant_turns="last",
                    ),
                    {
                        "metric_logging": {
                            "enabled": True,
                            "target_training_step": 1,
                        },
                    },
                ):
                    pass

    config = captured["config"]
    metric_logging = config["metric_logging"]
    assert config["learning_rate"] == [1e-4]
    assert config["batch_size"] == 2
    assert config["assistant_turns"] == "last"
    assert metric_logging["enabled"] is True
    assert metric_logging["target_training_step"] == 1


@pytest.mark.asyncio
async def test_serverless_train_forwards_kl_step_lag() -> None:
    backend = _make_backend()
    model = TrainableModel(
        run_name="serverless-kl-step-lag",
        name="serverless-kl-step-lag",
        project="pipeline-tests",
        base_model="test-model",
    )
    model.id = "model-id"

    seen: dict[str, Any] = {}

    async def fake_train_model(
        _model: TrainableModel,
        _groups: list[TrajectoryGroup],
        _config: TrainConfig,
        dev_config: dict[str, Any],
        verbose: bool = False,
    ):
        del verbose
        seen["dev_config"] = dev_config
        yield {}

    setattr(backend, "_train_model", fake_train_model)
    backend._get_step = AsyncMock(return_value=1)  # type: ignore[method-assign]

    with patch.object(model, "_get_wandb_run", return_value=None):
        await backend.train(
            model,
            [_make_group()],
            kl_penalty_coef=0.2,
            kl_penalty_source="sample",
            kl_penalty_step_lag=3,
        )

    assert seen["dev_config"]["kl_penalty_coef"] == 0.2
    assert seen["dev_config"]["kl_penalty_source"] == "sample"
    assert seen["dev_config"]["kl_penalty_step_lag"] == 3


@pytest.mark.asyncio
async def test_serverless_train_sft_records_input_artifacts() -> None:
    backend = _make_backend()
    model = TrainableModel(
        run_name="serverless-sft-lineage",
        name="serverless-sft-lineage",
        project="pipeline-tests",
        base_model="test-model",
    )
    model.id = "model-id"
    model.entity = "entity"
    model.run_id = "canonical-run-id"

    backend._client.sft_training_jobs.create = AsyncMock(  # type: ignore[attr-defined]
        return_value=SimpleNamespace(id="sft-training-job-id")
    )

    async def events_list(**_kwargs: Any):
        yield SimpleNamespace(id="event-id", type="training_ended", data={})

    setattr(backend._client.sft_training_jobs.events, "list", events_list)  # type: ignore[attr-defined]

    async def no_sleep(_seconds: float) -> None:
        return None

    class FakeArtifact:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def add_file(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def wait(self):
            return self

    source_artifact = FakeArtifact()
    calls: list[tuple[str, Any]] = []

    class FakeRun:
        def use_artifact(self, artifact):
            calls.append(("use_artifact", artifact))

        def log_artifact(self, artifact):
            calls.append(("log_artifact", artifact))
            return artifact

        def finish(self) -> None:
            pass

    trajectory = Trajectory(
        messages_and_choices=[
            {"role": "user", "content": "prompt"},
            {"role": "assistant", "content": "answer"},
        ],
    )

    with (
        patch.object(model, "_get_wandb_run", return_value=None),
        patch("art.serverless.backend.wandb_sdk.artifact", FakeArtifact),
        patch("art.serverless.backend.wandb_sdk.init", return_value=FakeRun()) as init,
        patch("art.serverless.backend.wandb_sdk.settings", lambda **kwargs: kwargs),
        patch("art.serverless.backend.asyncio.sleep", no_sleep),
    ):
        async for _ in backend._train_sft(
            model,
            [trajectory],
            TrainSFTConfig(learning_rate=[1e-4], batch_size=2),
            {
                "input_artifacts": [
                    "wandb-artifact:///entity/pipeline-tests/sft-data:v3",
                    "wandb-registry-datasets/sft-data:latest",
                    source_artifact,  # type: ignore[list-item]
                ],
            },
        ):
            pass

    assert init.call_args.kwargs["id"] == "canonical-run-id"
    assert calls[:3] == [
        ("use_artifact", "entity/pipeline-tests/sft-data:v3"),
        ("use_artifact", "wandb-registry-datasets/sft-data:latest"),
        ("use_artifact", source_artifact),
    ]
    assert calls[3][0] == "log_artifact"
