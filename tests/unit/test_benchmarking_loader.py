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
async def test_load_aggregated_trajectories_includes_reward(tmp_path):
    from art.utils.benchmarking.aggregate_trajectories import (
        load_aggregated_trajectories,
        load_latest_metrics,
    )

    traj_dir = tmp_path / "proj" / "models" / "model" / "trajectories" / "val"
    traj_dir.mkdir(parents=True)

    def trajectory(reward: float) -> Trajectory:
        return Trajectory(
            reward=reward,
            messages_and_choices=[{"role": "user", "content": "hi"}],
            metrics={"accuracy": 1.0},
        )

    groups = [
        TrajectoryGroup([trajectory(0.0), trajectory(1.0)]),
        TrajectoryGroup([trajectory(0.5), trajectory(0.5), trajectory(0.8)]),
        TrajectoryGroup([trajectory(0.2)]),
    ]
    write_trajectory_groups_parquet(groups, traj_dir / "0000.parquet")

    df = await load_aggregated_trajectories(project_name="proj", art_path=str(tmp_path))

    assert df["metric_reward"][0] == pytest.approx((0.5 + 0.6 + 0.2) / 3)
    # Same convention as the reward_std_dev that Model.log() records: population
    # std per group, averaged over groups with more than one trajectory.
    assert df["metric_reward_std_dev"][0] == pytest.approx((0.5 + 0.02**0.5) / 2)
    assert df["metric_accuracy"][0] == 1.0

    rewards_only = await load_aggregated_trajectories(
        project_name="proj", metrics=["reward"], art_path=str(tmp_path)
    )
    assert rewards_only["metric_reward"][0] == pytest.approx((0.5 + 0.6 + 0.2) / 3)

    latest = await load_latest_metrics(project_name="proj", art_path=str(tmp_path))
    assert latest["metric_reward"][0] == pytest.approx((0.5 + 0.6 + 0.2) / 3)

    singles_dir = tmp_path / "proj" / "models" / "singles" / "trajectories" / "val"
    singles_dir.mkdir(parents=True)
    write_trajectory_groups_parquet(
        [TrajectoryGroup([trajectory(0.2)])], singles_dir / "0000.parquet"
    )
    singles = await load_aggregated_trajectories(
        project_name="proj", models=["singles"], art_path=str(tmp_path)
    )
    assert singles["metric_reward_std_dev"][0] == 0.0


@pytest.mark.asyncio
async def test_load_aggregated_trajectories_reward_metric_override(tmp_path):
    from art.utils.benchmarking.aggregate_trajectories import (
        load_aggregated_trajectories,
    )

    def trajectory(reward: float, metrics: dict[str, float]) -> Trajectory:
        return Trajectory(
            reward=reward,
            messages_and_choices=[{"role": "user", "content": "hi"}],
            metrics=metrics,
        )

    # A "reward" metric overrides the mean, like load_benchmarked_models, but the
    # std uses the trajectory rewards [0, 2] (population std 1), like Model.log().
    cases = {
        "one": [trajectory(0.0, {"reward": 10.0}), trajectory(2.0, {})],
        "both": [
            trajectory(0.0, {"reward": 10.0}),
            trajectory(2.0, {"reward": 10.0}),
        ],
    }
    for model, trajectories in cases.items():
        traj_dir = tmp_path / "proj" / "models" / model / "trajectories" / "val"
        traj_dir.mkdir(parents=True)
        write_trajectory_groups_parquet(
            [TrajectoryGroup(trajectories)], traj_dir / "0000.parquet"
        )

    df = await load_aggregated_trajectories(
        project_name="proj", metrics=["reward"], art_path=str(tmp_path)
    )
    rows = {row["model"]: row for row in df.iter_rows(named=True)}

    assert rows["one"]["metric_reward"] == pytest.approx(6.0)
    assert rows["both"]["metric_reward"] == pytest.approx(10.0)
    assert rows["one"]["metric_reward_std_dev"] == pytest.approx(1.0)
    assert rows["both"]["metric_reward_std_dev"] == pytest.approx(1.0)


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
