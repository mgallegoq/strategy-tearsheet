"""
Performance and risk metrics for strategy return series.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl


ArrayLike = Sequence[float] | np.ndarray | pl.Series


def _to_numpy(returns: ArrayLike) -> np.ndarray:
    """
    Convert an input return series to a clean NumPy array.

    Null, NaN, and infinite values are removed.
    """
    if isinstance(returns, pl.Series):
        arr = returns.to_numpy()
    else:
        arr = np.asarray(returns, dtype=float)

    arr = arr.astype(float)
    arr = arr[np.isfinite(arr)]

    if np.any(arr < -1.0):
        raise ValueError("Simple returns cannot be smaller than -100%.")

    return arr


def total_return(returns: ArrayLike) -> float:
    """
    Compute the total compounded return.

    Parameters
    ----------
    returns:
        Periodic simple returns, for example daily returns.

    Returns
    -------
    float
        Total compounded return.
    """
    r = _to_numpy(returns)

    if len(r) == 0:
        return np.nan

    return float(np.prod(1.0 + r) - 1.0)


def annualized_return(
    returns: ArrayLike,
    periods_per_year: int = 252,
) -> float:
    """
    Compute the annualized compounded return.
    """
    r = _to_numpy(returns)

    if len(r) == 0:
        return np.nan

    total = total_return(r)

    if total <= -1.0:
        return -1.0

    return float((1.0 + total) ** (periods_per_year / len(r)) - 1.0)


def annualized_volatility(
    returns: ArrayLike,
    periods_per_year: int = 252,
) -> float:
    """
    Compute annualized volatility using the sample standard deviation.
    """
    r = _to_numpy(returns)

    if len(r) < 2:
        return np.nan

    return float(np.std(r, ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(
    returns: ArrayLike,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> float:
    """
    Compute the annualized Sharpe ratio.

    The risk-free rate is assumed to be annualized.
    """
    r = _to_numpy(returns)

    if len(r) < 2:
        return np.nan

    period_rf = risk_free_rate / periods_per_year
    excess_returns = r - period_rf

    volatility = np.std(excess_returns, ddof=1)

    if volatility == 0.0:
        return np.nan

    return float(
        np.mean(excess_returns) / volatility * np.sqrt(periods_per_year)
    )


def sortino_ratio(
    returns: ArrayLike,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> float:
    """
    Compute the annualized Sortino ratio.

    Unlike the Sharpe ratio, the Sortino ratio only penalizes downside
    volatility.
    """
    r = _to_numpy(returns)

    if len(r) == 0:
        return np.nan

    period_rf = risk_free_rate / periods_per_year
    excess_returns = r - period_rf

    downside_returns = np.minimum(excess_returns, 0.0)
    downside_deviation = np.sqrt(np.mean(downside_returns**2))

    if downside_deviation == 0.0:
        return np.nan

    return float(
        np.mean(excess_returns) / downside_deviation * np.sqrt(periods_per_year)
    )


def equity_curve(returns: ArrayLike, initial_value: float = 1.0) -> np.ndarray:
    """
    Compute the compounded equity curve from a return series.
    """
    r = _to_numpy(returns)

    if initial_value <= 0.0:
        raise ValueError("initial_value must be positive.")

    return initial_value * np.cumprod(1.0 + r)


def drawdown_series(returns: ArrayLike) -> np.ndarray:
    """
    Compute the drawdown series from a return series.
    """
    equity = equity_curve(returns)

    if len(equity) == 0:
        return np.array([], dtype=float)

    running_peak = np.maximum.accumulate(equity)

    return equity / running_peak - 1.0


def max_drawdown(returns: ArrayLike) -> float:
    """
    Compute the maximum drawdown.
    """
    drawdowns = drawdown_series(returns)

    if len(drawdowns) == 0:
        return np.nan

    return float(np.min(drawdowns))


def calmar_ratio(
    returns: ArrayLike,
    periods_per_year: int = 252,
) -> float:
    """
    Compute the Calmar ratio.

    Calmar ratio = annualized return / absolute maximum drawdown.
    """
    ann_return = annualized_return(returns, periods_per_year)
    mdd = max_drawdown(returns)

    if np.isnan(ann_return) or np.isnan(mdd) or mdd == 0.0:
        return np.nan

    return float(ann_return / abs(mdd))


def hit_ratio(returns: ArrayLike) -> float:
    """
    Compute the fraction of periods with positive returns.
    """
    r = _to_numpy(returns)

    if len(r) == 0:
        return np.nan

    return float(np.mean(r > 0.0))


def skewness(returns: ArrayLike) -> float:
    """
    Compute the skewness of the return distribution.
    """
    r = _to_numpy(returns)

    if len(r) < 2:
        return np.nan

    std = np.std(r, ddof=0)

    if std == 0.0:
        return np.nan

    z = (r - np.mean(r)) / std

    return float(np.mean(z**3))


def excess_kurtosis(returns: ArrayLike) -> float:
    """
    Compute excess kurtosis of the return distribution.

    A normal distribution has excess kurtosis equal to zero.
    """
    r = _to_numpy(returns)

    if len(r) < 2:
        return np.nan

    std = np.std(r, ddof=0)

    if std == 0.0:
        return np.nan

    z = (r - np.mean(r)) / std

    return float(np.mean(z**4) - 3.0)


def summary_metrics(
    returns: ArrayLike,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> dict[str, float]:
    """
    Compute a standard summary of strategy performance metrics.
    """
    return {
        "total_return": total_return(returns),
        "annualized_return": annualized_return(returns, periods_per_year),
        "annualized_volatility": annualized_volatility(
            returns,
            periods_per_year,
        ),
        "sharpe_ratio": sharpe_ratio(
            returns,
            periods_per_year,
            risk_free_rate,
        ),
        "sortino_ratio": sortino_ratio(
            returns,
            periods_per_year,
            risk_free_rate,
        ),
        "calmar_ratio": calmar_ratio(returns, periods_per_year),
        "max_drawdown": max_drawdown(returns),
        "hit_ratio": hit_ratio(returns),
        "skewness": skewness(returns),
        "excess_kurtosis": excess_kurtosis(returns),
    }