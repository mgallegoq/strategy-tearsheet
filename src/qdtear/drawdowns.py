"""
Drawdown analysis for strategy return series.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl


def _prepare_returns_frame(
    df: pl.DataFrame,
    date_col: str,
    return_col: str,
) -> pl.DataFrame:
    """
    Validate and standardize a return DataFrame.
    """
    missing_cols = {date_col, return_col} - set(df.columns)

    if missing_cols:
        raise ValueError(f"Missing required columns: {sorted(missing_cols)}")

    out = (
        df.select(
            pl.col(date_col),
            pl.col(return_col).cast(pl.Float64),
        )
        .drop_nulls()
        .filter(pl.col(return_col).is_finite())
        .sort(date_col)
    )

    if out.is_empty():
        raise ValueError("Input DataFrame does not contain valid returns.")

    if (out[return_col] < -1.0).any():
        raise ValueError("Simple returns cannot be smaller than -100%.")

    return out


def equity_curve_frame(
    df: pl.DataFrame,
    date_col: str = "date",
    return_col: str = "return",
    initial_value: float = 1.0,
) -> pl.DataFrame:
    """
    Compute the compounded equity curve from a return DataFrame.

    Parameters
    ----------
    df:
        DataFrame containing dates and simple returns.

    date_col:
        Name of the date column.

    return_col:
        Name of the return column.

    initial_value:
        Initial portfolio value.

    Returns
    -------
    pl.DataFrame
        DataFrame with date, return, and equity columns.
    """
    if initial_value <= 0.0:
        raise ValueError("initial_value must be positive.")

    out = _prepare_returns_frame(df, date_col, return_col)

    returns = out[return_col].to_numpy()
    equity = initial_value * np.cumprod(1.0 + returns)

    return out.with_columns(
        pl.Series("equity", equity),
    )


def drawdown_frame(
    df: pl.DataFrame,
    date_col: str = "date",
    return_col: str = "return",
    initial_value: float = 1.0,
) -> pl.DataFrame:
    """
    Compute equity, running peak, and drawdown series.

    Drawdown is defined as

        equity / running_peak - 1.

    The initial portfolio value is included as the first possible peak, even
    though it is not inserted as an extra row in the output.
    """
    out = equity_curve_frame(
        df=df,
        date_col=date_col,
        return_col=return_col,
        initial_value=initial_value,
    )

    equity = out["equity"].to_numpy()

    running_peak = np.maximum.accumulate(
        np.concatenate(([initial_value], equity)),
    )[1:]

    drawdown = equity / running_peak - 1.0

    return out.with_columns(
        pl.Series("running_peak", running_peak),
        pl.Series("drawdown", drawdown),
    )


def max_drawdown(
    df: pl.DataFrame,
    date_col: str = "date",
    return_col: str = "return",
    initial_value: float = 1.0,
) -> float:
    """
    Compute the maximum drawdown from a return DataFrame.
    """
    out = drawdown_frame(
        df=df,
        date_col=date_col,
        return_col=return_col,
        initial_value=initial_value,
    )

    return float(out["drawdown"].min())


def _days_between(start: Any, end: Any) -> int | None:
    """
    Compute calendar days between two temporal values when possible.
    """
    if start is None or end is None:
        return None

    try:
        delta = end - start
    except TypeError:
        return None

    days = getattr(delta, "days", None)

    if days is not None:
        return int(days)

    try:
        return int(delta / np.timedelta64(1, "D"))
    except (TypeError, ValueError):
        return None


def drawdown_periods(
    df: pl.DataFrame,
    date_col: str = "date",
    return_col: str = "return",
    initial_value: float = 1.0,
) -> pl.DataFrame:
    """
    Identify complete drawdown periods.

    A drawdown period starts when the equity curve falls below its previous
    peak and ends when the previous peak is recovered.

    Returns
    -------
    pl.DataFrame
        DataFrame with one row per drawdown episode.
    """
    out = drawdown_frame(
        df=df,
        date_col=date_col,
        return_col=return_col,
        initial_value=initial_value,
    )

    dates = out[date_col].to_list()
    drawdowns = out["drawdown"].to_numpy()

    rows: list[dict[str, Any]] = []
    n_obs = len(drawdowns)
    idx = 0
    tol = 1e-12

    while idx < n_obs:
        while idx < n_obs and drawdowns[idx] >= -tol:
            idx += 1

        if idx >= n_obs:
            break

        start_idx = idx if idx == 0 else idx - 1
        valley_idx = idx
        worst_drawdown = float(drawdowns[idx])

        idx += 1

        while idx < n_obs and drawdowns[idx] < -tol:
            if drawdowns[idx] < worst_drawdown:
                worst_drawdown = float(drawdowns[idx])
                valley_idx = idx

            idx += 1

        recovery_idx = idx if idx < n_obs else None
        end_idx = recovery_idx if recovery_idx is not None else n_obs - 1

        start_date = dates[start_idx]
        valley_date = dates[valley_idx]
        recovery_date = dates[recovery_idx] if recovery_idx is not None else None
        end_date = dates[end_idx]

        rows.append(
            {
                "start_date": start_date,
                "valley_date": valley_date,
                "recovery_date": recovery_date,
                "max_drawdown": worst_drawdown,
                "duration_periods": end_idx - start_idx,
                "duration_days": _days_between(start_date, end_date),
                "recovered": recovery_idx is not None,
            },
        )

    return pl.DataFrame(rows)


def top_drawdowns(
    df: pl.DataFrame,
    n: int = 5,
    date_col: str = "date",
    return_col: str = "return",
    initial_value: float = 1.0,
) -> pl.DataFrame:
    """
    Return the worst drawdown periods sorted by drawdown depth.
    """
    if n <= 0:
        raise ValueError("n must be positive.")

    periods = drawdown_periods(
        df=df,
        date_col=date_col,
        return_col=return_col,
        initial_value=initial_value,
    )

    if periods.is_empty():
        return periods

    return periods.sort("max_drawdown").head(n)