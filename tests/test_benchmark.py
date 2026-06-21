from datetime import date

import numpy as np
import polars as pl
import pytest

from qdtear.benchmark import (
    align_returns,
    alpha,
    benchmark_summary,
    beta,
    correlation,
    down_capture,
    excess_return,
    information_ratio,
    tracking_error,
    up_capture,
)


def test_align_returns_keeps_overlapping_dates_only() -> None:
    strategy = pl.DataFrame(
        {
            "date": [
                date(2024, 1, 1),
                date(2024, 1, 2),
                date(2024, 1, 3),
            ],
            "return": [0.01, 0.02, 0.03],
        },
    )

    benchmark = pl.DataFrame(
        {
            "date": [
                date(2024, 1, 2),
                date(2024, 1, 3),
                date(2024, 1, 4),
            ],
            "return": [0.04, 0.05, 0.06],
        },
    )

    result = align_returns(strategy, benchmark)

    assert result.height == 2
    assert result["date"].to_list() == [
        date(2024, 1, 2),
        date(2024, 1, 3),
    ]
    assert result["strategy_return"].to_list() == [0.02, 0.03]
    assert result["benchmark_return"].to_list() == [0.04, 0.05]


def test_beta_for_scaled_strategy() -> None:
    benchmark = np.array([0.01, -0.02, 0.03, -0.01])
    strategy = 2.0 * benchmark

    result = beta(strategy, benchmark)

    assert result == pytest.approx(2.0)


def test_correlation_for_scaled_strategy() -> None:
    benchmark = np.array([0.01, -0.02, 0.03, -0.01])
    strategy = 2.0 * benchmark

    result = correlation(strategy, benchmark)

    assert result == pytest.approx(1.0)


def test_alpha_is_near_zero_for_scaled_strategy_with_zero_intercept() -> None:
    benchmark = np.array([0.01, -0.02, 0.03, -0.01])
    strategy = 2.0 * benchmark

    result = alpha(strategy, benchmark, risk_free_rate=0.0)

    assert result == pytest.approx(0.0)


def test_tracking_error_is_finite() -> None:
    benchmark = np.array([0.01, -0.02, 0.03, -0.01])
    strategy = np.array([0.02, -0.01, 0.04, -0.02])

    result = tracking_error(strategy, benchmark)

    assert np.isfinite(result)
    assert result > 0.0


def test_information_ratio_is_finite() -> None:
    benchmark = np.array([0.01, -0.02, 0.03, -0.01])
    strategy = np.array([0.03, -0.01, 0.04, -0.005])

    result = information_ratio(strategy, benchmark)

    assert np.isfinite(result)


def test_excess_return_is_finite() -> None:
    benchmark = np.array([0.01, -0.02, 0.03, -0.01])
    strategy = np.array([0.02, -0.01, 0.04, -0.005])

    result = excess_return(strategy, benchmark)

    assert np.isfinite(result)


def test_up_and_down_capture_for_scaled_strategy() -> None:
    benchmark = np.array([0.01, -0.02, 0.03, -0.01])
    strategy = 2.0 * benchmark

    assert up_capture(strategy, benchmark) == pytest.approx(2.0)
    assert down_capture(strategy, benchmark) == pytest.approx(2.0)


def test_benchmark_summary_contains_expected_keys() -> None:
    strategy = pl.DataFrame(
        {
            "date": [
                date(2024, 1, 1),
                date(2024, 1, 2),
                date(2024, 1, 3),
                date(2024, 1, 4),
            ],
            "return": [0.02, -0.01, 0.03, 0.01],
        },
    )

    benchmark = pl.DataFrame(
        {
            "date": [
                date(2024, 1, 1),
                date(2024, 1, 2),
                date(2024, 1, 3),
                date(2024, 1, 4),
            ],
            "return": [0.01, -0.02, 0.02, 0.005],
        },
    )

    result = benchmark_summary(strategy, benchmark)

    expected_keys = {
        "excess_return",
        "alpha",
        "beta",
        "correlation",
        "tracking_error",
        "information_ratio",
        "up_capture",
        "down_capture",
    }

    assert set(result.keys()) == expected_keys


def test_mismatched_array_lengths_raise_error() -> None:
    strategy = [0.01, 0.02]
    benchmark = [0.01]

    with pytest.raises(ValueError):
        beta(strategy, benchmark)


def test_invalid_return_below_minus_one_raises_error() -> None:
    strategy = [0.01, -1.2]
    benchmark = [0.01, 0.02]

    with pytest.raises(ValueError):
        beta(strategy, benchmark)