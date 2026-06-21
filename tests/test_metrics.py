import numpy as np
import pytest

from qdtear.metrics import (
    annualized_return,
    annualized_volatility,
    calmar_ratio,
    equity_curve,
    hit_ratio,
    max_drawdown,
    sharpe_ratio,
    summary_metrics,
    total_return,
)


def test_total_return() -> None:
    returns = [0.10, -0.10]

    result = total_return(returns)

    assert result == pytest.approx(-0.01)


def test_annualized_return_constant_positive() -> None:
    returns = [0.01] * 252

    result = annualized_return(returns)

    assert result == pytest.approx((1.01**252) - 1.0)


def test_annualized_volatility_constant_returns() -> None:
    returns = [0.01] * 252

    result = annualized_volatility(returns)

    assert result == pytest.approx(0.0)


def test_sharpe_ratio_positive_returns() -> None:
    returns = [0.01, 0.02, -0.01, 0.015]

    result = sharpe_ratio(returns)

    assert np.isfinite(result)


def test_equity_curve() -> None:
    returns = [0.10, -0.10]

    result = equity_curve(returns, initial_value=100.0)

    expected = np.array([110.0, 99.0])

    np.testing.assert_allclose(result, expected)


def test_max_drawdown() -> None:
    returns = [0.10, -0.20, 0.05]

    result = max_drawdown(returns)

    assert result == pytest.approx(-0.20)


def test_calmar_ratio_is_finite() -> None:
    returns = [0.10, -0.05, 0.03, 0.02]

    result = calmar_ratio(returns)

    assert np.isfinite(result)


def test_hit_ratio() -> None:
    returns = [0.01, -0.02, 0.03, 0.0]

    result = hit_ratio(returns)

    assert result == pytest.approx(0.5)


def test_summary_metrics_contains_expected_keys() -> None:
    returns = [0.01, -0.02, 0.03, 0.01]

    result = summary_metrics(returns)

    expected_keys = {
        "total_return",
        "annualized_return",
        "annualized_volatility",
        "sharpe_ratio",
        "sortino_ratio",
        "calmar_ratio",
        "max_drawdown",
        "hit_ratio",
        "skewness",
        "excess_kurtosis",
    }

    assert set(result.keys()) == expected_keys


def test_invalid_returns_below_minus_one_raise_error() -> None:
    returns = [0.01, -1.2]

    with pytest.raises(ValueError):
        total_return(returns)