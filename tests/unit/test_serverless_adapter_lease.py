import pytest

import art
from art.serverless.backend import ServerlessBackend


async def test_serverless_adapter_lease_pins_inference_step() -> None:
    backend = ServerlessBackend(api_key="test-api-key")
    model = art.TrainableModel(
        run_name="test-model",
        name="serving-model",
        project="test-project",
        entity="test-entity",
        base_model="test-base-model",
    )
    model._backend = backend

    assert (
        model.get_inference_name()
        == "wandb-artifact:///test-entity/test-project/test-model"
    )

    async with backend.adapter_lease(model, 3):
        assert (
            model.get_inference_name()
            == "wandb-artifact:///test-entity/test-project/test-model:step3"
        )
        assert (
            model.get_inference_name(step=4)
            == "wandb-artifact:///test-entity/test-project/test-model:step4"
        )

    assert (
        model.get_inference_name()
        == "wandb-artifact:///test-entity/test-project/test-model"
    )


async def test_serverless_adapter_lease_is_model_scoped() -> None:
    backend = ServerlessBackend(api_key="test-api-key")
    model_a = art.TrainableModel(
        run_name="model-a",
        name="model-a",
        project="test-project",
        entity="test-entity",
        base_model="test-base-model",
    )
    model_b = art.TrainableModel(
        run_name="model-b",
        name="model-b",
        project="test-project",
        entity="test-entity",
        base_model="test-base-model",
    )
    model_a._backend = backend
    model_b._backend = backend

    async with backend.adapter_lease(model_a, 2):
        assert (
            model_a.get_inference_name()
            == "wandb-artifact:///test-entity/test-project/model-a:step2"
        )
        assert (
            model_b.get_inference_name()
            == "wandb-artifact:///test-entity/test-project/model-b"
        )


@pytest.mark.parametrize(
    ("entity", "project"), [("other", "project"), ("team", "other")]
)
async def test_serverless_leases_isolate_same_named_runs(
    entity: str, project: str
) -> None:
    backend = ServerlessBackend(api_key="test-api-key")

    def model_for(owner: str, workspace: str) -> art.TrainableModel:
        model = art.TrainableModel(
            name="model",
            run_name="run",
            project=workspace,
            entity=owner,
            base_model="test-base-model",
        )
        model._backend = backend
        return model

    first = model_for("team", "project")
    second = model_for(entity, project)
    first_uri = first.get_inference_name()
    second_uri = second.get_inference_name()

    async with backend.adapter_lease(first, 2):
        assert second.get_inference_name() == second_uri
        async with backend.exact_adapter_lease(second, 5):
            assert first.get_inference_name() == f"{first_uri}:step2"
            assert second.get_inference_name() == f"{second_uri}:step5"
        assert second.get_inference_name() == second_uri
