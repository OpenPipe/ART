import pytest
import torch

from art.utils.group_aggregate import Reduction, group_aggregate

ALL_REDUCTIONS: tuple[Reduction, ...] = (
    "sum",
    "mean",
    "var",
    "std",
    "count",
    "min",
    "max",
)


@pytest.mark.parametrize("trailing_shape", [(1,), (1, 1)])
@pytest.mark.parametrize("reduce", ALL_REDUCTIONS)
@pytest.mark.parametrize("broadcast", [True, False])
def test_group_aggregate_accepts_trailing_singleton_dims_on_by(
    trailing_shape: tuple[int, ...],
    reduce: Reduction,
    broadcast: bool,
) -> None:
    values = torch.tensor(
        [
            [1.0, 3.0, 2.0, 6.0],
            [4.0, 8.0, 5.0, 5.0],
        ]
    )
    by_2d = torch.tensor(
        [
            [0, 0, 1, 1],
            [2, 2, 3, 3],
        ]
    )
    by_expanded = by_2d.reshape(*by_2d.shape, *trailing_shape)

    expected = group_aggregate(values, by=by_2d, reduce=reduce, broadcast=broadcast)
    actual = group_aggregate(values, by=by_expanded, reduce=reduce, broadcast=broadcast)

    assert actual.shape == expected.shape
    torch.testing.assert_close(actual, expected)


def test_group_aggregate_trailing_singleton_by_with_3d_values() -> None:
    values = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    by_2d = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 1]])
    by_3d = by_2d.unsqueeze(-1)

    expected = group_aggregate(values, by=by_2d, reduce="mean", broadcast=True)
    actual = group_aggregate(values, by=by_3d, reduce="mean", broadcast=True)

    assert actual.shape == values.shape
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("bad_trailing_shape", [(2,), (1, 2), (0,)])
def test_group_aggregate_rejects_non_singleton_trailing_dims_on_by(
    bad_trailing_shape: tuple[int, ...],
) -> None:
    values = torch.ones(2, 4)
    by = torch.zeros(2, 4, *bad_trailing_shape, dtype=torch.long)

    with pytest.raises(ValueError, match="trailing dimensions"):
        group_aggregate(values, by=by)


def test_group_aggregate_rejects_1d_by() -> None:
    values = torch.ones(2, 4)
    by = torch.zeros(2, dtype=torch.long)

    with pytest.raises(ValueError, match="first two dimensions"):
        group_aggregate(values, by=by)


def test_group_aggregate_empty_values_with_trailing_singleton_by() -> None:
    values = torch.empty(2, 0, 3)
    by = torch.empty(2, 0, 1, dtype=torch.long)

    out_broadcast = group_aggregate(values, by=by, broadcast=True)
    out_compact = group_aggregate(values, by=by, broadcast=False)

    assert out_broadcast.shape == (2, 0, 3)
    assert out_compact.shape == (2, 0, 3)
