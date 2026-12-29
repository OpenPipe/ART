import pytest

from art import Trajectory, TrajectoryGroup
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

    std_only = await load_latest_metrics(
        project_name="proj", metrics=["reward_std_dev"], art_path=str(tmp_path)
    )
    assert std_only["metric_reward_std_dev"][0] == pytest.approx((0.5 + 0.02**0.5) / 2)
    assert "metric_reward" not in std_only.columns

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
async def test_reward_std_dev_uses_group_rewards_over_logged_metric(tmp_path):
    from art.utils.benchmarking.aggregate_trajectories import (
        load_aggregated_trajectories,
    )

    traj_dir = tmp_path / "proj" / "models" / "model" / "trajectories" / "val"
    traj_dir.mkdir(parents=True)
    trajectories = [
        Trajectory(
            reward=reward,
            messages_and_choices=[{"role": "user", "content": "hi"}],
            metrics={"reward_std_dev": 99.0, "accuracy": 0.5},
        )
        for reward in (0.0, 2.0)
    ]
    write_trajectory_groups_parquet(
        [TrajectoryGroup(trajectories)], traj_dir / "0000.parquet"
    )

    df = await load_aggregated_trajectories(project_name="proj", art_path=str(tmp_path))
    assert df["metric_reward_std_dev"][0] == pytest.approx(1.0)
    assert "metric_reward_std_dev_right" not in df.columns

    filtered = await load_aggregated_trajectories(
        project_name="proj", metrics=["accuracy"], art_path=str(tmp_path)
    )
    assert filtered["metric_accuracy"][0] == 0.5
    assert "metric_reward_std_dev" not in filtered.columns
