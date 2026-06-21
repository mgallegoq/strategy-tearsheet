"""
Benchmark-comparison metrics for strategy return series.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl

from qdtear.metrics import annualized_return


ArrayLike = Sequence[float] | np.ndarray | pl.Series


def _to_numpy_pair(
    strategy_returns: ArrayLike,
    benchmark_returns: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert two return series to aligned NumPy arrays.

    Non-finite observations are removed pairwise.
    """
    if isinstance(strategy_returns, pl.Series):
        strategy = strategy_returns.to_numpy()
    else:
        strategy = np.asarray(strategy_returns, dtype=float)

    if isinstance(benchmark_returns, pl.Series):
        benchmark = benchmark_returns.to_numpy()
    else:
        benchmark = np.asarray(benchmark_returns, dtype=float)

    strategy = strategy.astype(float)
    benchmark = benchmark.astype(float)

    if len(strategy) != len(benchmark):
        raise ValueError("Strategy and benchmark returns must have the same length.")

    valid = np.isfinite(strategy) & np.isfinite(benchmark)

    strategy = strategy[valid]
    benchmark = benchmark[valid]

    if np.any(strategy < -1.0) or np.any(benchmark < -1.0):
        raise ValueError("Simple returns cannot be smaller than -100%.")

    return strategy, benchmark


def _prepare_returns_frame(
    df: pl.DataFrame,
    date_col: str,
    return_col: str,
    output_return_col: str,
) -> pl.DataFrame:
    """
    Validate and standardize a return DataFrame.
    """
    missing_cols = {date_col, return_col} - set(df.columns)

    if missing_cols:
        raise ValueError(f"Missing required columns: {sorted(missing_cols)}")

    out = (
        df.select(
            pl.col(date_col).alias("date"),
            pl.col(return_col).cast(pl.Float64).alias(output_return_col),
        )
        .drop_nulls()
        .filter(pl.col(output_return_col).is_finite())
        .sort("date")
    )

    if out.is_empty():
        raise ValueError("Input DataFrame does not contain valid returns.")

    if (out[output_return_col] < -1.0).any():
        raise ValueError("Simple returns cannot be smaller than -100%.")

    return out


def align_returns(
    strategy_df: pl.DataFrame,
    benchmark_df: pl.DataFrame,
    date_col: str = "date",
    strategy_return_col: str = "return",
    benchmark_return_col: str = "return",
) -> pl.DataFrame:
    """
    Align strategy and benchmark returns by date.

    The alignment uses an inner join, so only dates present in both series are
    kept.
    """
    strategy = _prepare_returns_frame(
        df=strategy_df,
        date_col=date_col,
        return_col=strategy_return_col,
        output_return_col="strategy_return",
    )

    benchmark = _prepare_returns_frame(
        df=benchmark_df,
        date_col=date_col,
        return_col=benchmark_return_col,
        output_return_col="benchmark_return",
    )

    aligned = strategy.join(benchmark, on="date", how="inner").sort("date")

    if aligned.is_empty():
        raise ValueError("Strategy and benchmark returns have no overlapping dates.")

    return aligned


def excess_return(
    strategy_returns: ArrayLike,
    benchmark_returns: ArrayLike,
    periods_per_year: int = 252,
) -> float:
    """
    Compute annualized strategy return minus annualized benchmark return.
    """
    strategy, benchmark = _to_numpy_pair(strategy_returns, benchmark_returns)

    if len(strategy) == 0:
        return np.nan

    return float(
        annualized_return(strategy, periods_per_year)
        - annualized_return(benchmark, periods_per_year)
    )


def correlation(
    strategy_returns: ArrayLike,
    benchmark_returns: ArrayLike,
) -> float:
    """
    Compute the linear correlation between strategy and benchmark returns.
    """
    strategy, benchmark = _to_numpy_pair(strategy_returns, benchmark_returns)

    if len(strategy) < 2:
        return np.nan

    if np.std(strategy) == 0.0 or np.std(benchmark) == 0.0:
        return np.nan

    return float(np.corrcoef(strategy, benchmark)[0, 1])


def beta(
    strategy_returns: ArrayLike,
    benchmark_returns: ArrayLike,
) -> float:
    """
    Compute strategy beta relative to the benchmark.

    Beta is defined as

        cov(strategy, benchmark) / var(benchmark).
    """
    strategy, benchmark = _to_numpy_pair(strategy_returns, benchmark_returns)

    if len(strategy) < 2:
        return np.nan

    benchmark_var = np.var(benchmark, ddof=1)

    if benchmark_var == 0.0:
        return np.nan

    covariance = np.cov(strategy, benchmark, ddof=1)[0, 1]

    return float(covariance / benchmark_var)


def alpha(
    strategy_returns: ArrayLike,
    benchmark_returns: ArrayLike,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> float:
    """
    Compute annualized CAPM-style alpha.

    The risk-free rate is assumed to be annualized.
    """
    strategy, benchmark = _to_numpy_pair(strategy_returns, benchmark_returns)

    if len(strategy) < 2:
        return np.nan

    period_rf = risk_free_rate / periods_per_year

    strategy_excess = strategy - period_rf
    benchmark_excess = benchmark - period_rf

    b = beta(strategy_excess, benchmark_excess)

    if np.isnan(b):
        return np.nan

    period_alpha = np.mean(strategy_excess) - b * np.mean(benchmark_excess)

    return float(period_alpha * periods_per_year)


def tracking_error(
    strategy_returns: ArrayLike,
    benchmark_returns: ArrayLike,
    periods_per_year: int = 252,
) -> float:
    """
    Compute annualized tracking error.

    Tracking error is the volatility of active returns:

        strategy returns - benchmark returns.
    """
    strategy, benchmark = _to_numpy_pair(strategy_returns, benchmark_returns)

    if len(strategy) < 2:
        return np.nan

    active_returns = strategy - benchmark

    return float(np.std(active_returns, ddof=1) * np.sqrt(periods_per_year))


def information_ratio(
    strategy_returns: ArrayLike,
    benchmark_returns: ArrayLike,
    periods_per_year: int = 252,
) -> float:
    """
    Compute the annualized information ratio.

    Information ratio is defined as

        mean(active returns) / std(active returns).
    """
    strategy, benchmark = _to_numpy_pair(strategy_returns, benchmark_returns)

    if len(strategy) < 2:
        return np.nan

    active_returns = strategy - benchmark
    active_volatility = np.std(active_returns, ddof=1)

    if active_volatility == 0.0:
        return np.nan

    return float(
        np.mean(active_returns)
        / active_volatility
        * np.sqrt(periods_per_year)
    )


def up_capture(
    strategy_returns: ArrayLike,
    benchmark_returns: ArrayLike,
) -> float:
    """
    Compute up-market capture.

    This is the ratio between average strategy return and average benchmark
    return during periods where the benchmark return is positive.
    """
    strategy, benchmark = _to_numpy_pair(strategy_returns, benchmark_returns)

    mask = benchmark > 0.0

    if not np.any(mask):
        return np.nan

    benchmark_mean = np.mean(benchmark[mask])

    if benchmark_mean == 0.0:
        return np.nan

    return float(np.mean(strategy[mask]) / benchmark_mean)


def down_capture(
    strategy_returns: ArrayLike,
    benchmark_returns: ArrayLike,
) -> float:
    """
    Compute down-market capture.

    This is the ratio between average strategy return and average benchmark
    return during periods where the benchmark return is negative.
    """
    strategy, benchmark = _to_numpy_pair(strategy_returns, benchmark_returns)

    mask = benchmark < 0.0

    if not np.any(mask):
        return np.nan

    benchmark_mean = np.mean(benchmark[mask])

    if benchmark_mean == 0.0:
        return np.nan

    return float(np.mean(strategy[mask]) / benchmark_mean)


def benchmark_summary(
    strategy_df: pl.DataFrame,
    benchmark_df: pl.DataFrame,
    date_col: str = "date",
    strategy_return_col: str = "return",
    benchmark_return_col: str = "return",
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> dict[str, float]:
    """
    Compute a standard benchmark-comparison summary.

    Strategy and benchmark returns are first aligned by date.
    """
    aligned = align_returns(
        strategy_df=strategy_df,
        benchmark_df=benchmark_df,
        date_col=date_col,
        strategy_return_col=strategy_return_col,
        benchmark_return_col=benchmark_return_col,
    )

    strategy = aligned["strategy_return"]
    benchmark = aligned["benchmark_return"]

    return {
        "excess_return": excess_return(
            strategy,
            benchmark,
            periods_per_year,
        ),
        "alpha": alpha(
            strategy,
            benchmark,
            periods_per_year,
            risk_free_rate,
        ),
        "beta": beta(strategy, benchmark),
        "correlation": correlation(strategy, benchmark),
        "tracking_error": tracking_error(
            strategy,
            benchmark,
            periods_per_year,
        ),
        "information_ratio": information_ratio(
            strategy,
            benchmark,
            periods_per_year,
        ),
        "up_capture": up_capture(strategy, benchmark),
        "down_capture": down_capture(strategy, benchmark),
    }