from datetime import datetime
from unittest.mock import patch

import pytest

from art import Model, Trajectory, TrajectoryGroup
from art.utils.benchmarking.aggregate_trajectories import load_aggregated_trajectories
from art.utils.benchmarking.load_trajectories import load_trajectories
from art.utils.trajectory_logging import write_trajectory_groups_parquet


@pytest.mark.asyncio
async def test_load_trajectories_group_columns(tmp_path):
    project_name = "proj"
    model_name = "model"
    traj_dir = tmp_path / project_name / "models" / model_name / "trajectories" / "val"
    traj_dir.mkdir(parents=True)

    groups = [
        TrajectoryGroup(
            trajectories=[
                Trajectory(
                    reward=1.0,
                    messages_and_choices=[{"role": "user", "content": "hi"}],
                )
            ],
            metadata={"scenario_id": "abc"},
            metrics={"judge_score": 0.9},
            logs=["group log"],
            exceptions=[],
        )
    ]
    write_trajectory_groups_parquet(groups, traj_dir / "0000.parquet")

    df = await load_trajectories(
        project_name=project_name,
        models=[model_name],
        art_path=str(tmp_path),
    )

    assert "group_metric_judge_score" in df.columns
    assert "group_metadata_scenario_id" in df.columns
    assert df["group_metric_judge_score"][0] == 0.9
    assert df["group_metadata_scenario_id"][0] == "abc"


@pytest.mark.asyncio
async def test_aggregated_trajectories_keep_latest_history_timestamp(tmp_path):
    model = Model(
        name="test-model",
        project="test-project",
        base_path=str(tmp_path),
        report_metrics=[],
    )
    dates = [datetime(2026, 1, 1, 12, minute) for minute in (1, 2, 3)]
    with patch("art.model.datetime") as clock:
        clock.now.side_effect = dates
        for step, score in ((0, 0.25), (1, 0.5), (0, 0.75)):
            await model.log(
                [
                    Trajectory(
                        reward=score,
                        metrics={"accuracy": score},
                        messages_and_choices=[{"role": "user", "content": "hi"}],
                    )
                ],
                split="val",
                step=step,
            )

    aggregated = await load_aggregated_trajectories(
        project_name="test-project", art_path=str(tmp_path), include_history=True
    )

    assert aggregated.select("step", "metric_accuracy", "recorded_at").rows() == [
        (0, 0.75, dates[2].isoformat()),
        (1, 0.5, dates[1].isoformat()),
    ]
