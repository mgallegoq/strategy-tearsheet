from datetime import date

import numpy as np
import polars as pl
import pytest

from qdtear.drawdowns import (
    drawdown_frame,
    drawdown_periods,
    equity_curve_frame,
    max_drawdown,
    top_drawdowns,
)


def test_equity_curve_frame() -> None:
    df = pl.DataFrame(
        {
            "date": [
                date(2024, 1, 1),
                date(2024, 1, 2),
            ],
            "return": [0.10, -0.10],
        },
    )

    result = equity_curve_frame(df, initial_value=100.0)

    expected = np.array([110.0, 99.0])

    np.testing.assert_allclose(result["equity"].to_numpy(), expected)


def test_drawdown_frame_uses_initial_value_as_first_peak() -> None:
    df = pl.DataFrame(
        {
            "date": [
                date(2024, 1, 1),
                date(2024, 1, 2),
                date(2024, 1, 3),
            ],
            "return": [-0.10, 0.0, 0.20],
        },
    )

    result = drawdown_frame(df, initial_value=100.0)

    expected_drawdowns = np.array([-0.10, -0.10, 0.0])

    np.testing.assert_allclose(
        result["drawdown"].to_numpy(),
        expected_drawdowns,
    )


def test_max_drawdown() -> None:
    df = pl.DataFrame(
        {
            "date": [
                date(2024, 1, 1),
                date(2024, 1, 2),
                date(2024, 1, 3),
            ],
            "return": [0.10, -0.20, 0.05],
        },
    )

    result = max_drawdown(df)

    assert result == pytest.approx(-0.20)


def test_drawdown_periods_detects_recovered_periods() -> None:
    df = pl.DataFrame(
        {
            "date": [
                date(2024, 1, 1),
                date(2024, 1, 2),
                date(2024, 1, 3),
                date(2024, 1, 4),
                date(2024, 1, 5),
            ],
            "return": [0.10, -0.20, 0.25, -0.10, 0.20],
        },
    )

    result = drawdown_periods(df)

    assert result.height == 2

    assert result["start_date"][0] == date(2024, 1, 1)
    assert result["valley_date"][0] == date(2024, 1, 2)
    assert result["recovery_date"][0] == date(2024, 1, 3)
    assert result["max_drawdown"][0] == pytest.approx(-0.20)
    assert result["recovered"][0] is True

    assert result["start_date"][1] == date(2024, 1, 3)
    assert result["valley_date"][1] == date(2024, 1, 4)
    assert result["recovery_date"][1] == date(2024, 1, 5)
    assert result["max_drawdown"][1] == pytest.approx(-0.10)
    assert result["recovered"][1] is True


def test_drawdown_periods_detects_unrecovered_period() -> None:
    df = pl.DataFrame(
        {
            "date": [
                date(2024, 1, 1),
                date(2024, 1, 2),
                date(2024, 1, 3),
            ],
            "return": [0.10, -0.20, 0.05],
        },
    )

    result = drawdown_periods(df)

    assert result.height == 1

    assert result["start_date"][0] == date(2024, 1, 1)
    assert result["valley_date"][0] == date(2024, 1, 2)
    assert result["recovery_date"][0] is None
    assert result["max_drawdown"][0] == pytest.approx(-0.20)
    assert result["recovered"][0] is False


def test_top_drawdowns_returns_worst_first() -> None:
    df = pl.DataFrame(
        {
            "date": [
                date(2024, 1, 1),
                date(2024, 1, 2),
                date(2024, 1, 3),
                date(2024, 1, 4),
                date(2024, 1, 5),
            ],
            "return": [0.10, -0.20, 0.25, -0.10, 0.20],
        },
    )

    result = top_drawdowns(df, n=2)

    assert result.height == 2
    assert result["max_drawdown"][0] == pytest.approx(-0.20)
    assert result["max_drawdown"][1] == pytest.approx(-0.10)


def test_invalid_return_below_minus_one_raises_error() -> None:
    df = pl.DataFrame(
        {
            "date": [
                date(2024, 1, 1),
                date(2024, 1, 2),
            ],
            "return": [0.01, -1.20],
        },
    )

    with pytest.raises(ValueError):
        drawdown_frame(df)