"""
Plotting utilities for strategy tear sheets.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import polars as pl

from qdtear.benchmark import align_returns
from qdtear.drawdowns import drawdown_frame


def _ensure_output_path(output_path: str | Path) -> Path:
    """
    Ensure the output directory exists and return the path.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _cumulative_returns(returns: np.ndarray) -> np.ndarray:
    """
    Compute cumulative compounded returns.
    """
    return np.cumprod(1.0 + returns) - 1.0


def cumulative_returns_frame(
    df: pl.DataFrame,
    date_col: str = "date",
    return_col: str = "return",
) -> pl.DataFrame:
    """
    Compute cumulative returns from a return DataFrame.

    Parameters
    ----------
    df:
        DataFrame containing dates and simple returns.

    date_col:
        Name of the date column.

    return_col:
        Name of the return column.

    Returns
    -------
    pl.DataFrame
        DataFrame with date and cumulative_return columns.
    """
    out = drawdown_frame(
        df=df,
        date_col=date_col,
        return_col=return_col,
        initial_value=1.0,
    )

    return out.select(
        pl.col(date_col),
        (pl.col("equity") - 1.0).alias("cumulative_return"),
    )


def plot_cumulative_returns(
    strategy_df: pl.DataFrame,
    output_path: str | Path,
    benchmark_df: pl.DataFrame | None = None,
    date_col: str = "date",
    strategy_return_col: str = "return",
    benchmark_return_col: str = "return",
    strategy_name: str = "Strategy",
    benchmark_name: str = "Benchmark",
    figsize: tuple[float, float] = (10.0, 5.0),
    dpi: int = 150,
) -> Path:
    """
    Plot cumulative strategy returns, optionally against a benchmark.

    When a benchmark is provided, both return series are aligned by date before
    cumulative returns are computed.
    """
    output_path = _ensure_output_path(output_path)

    fig, ax = plt.subplots(figsize=figsize)

    if benchmark_df is None:
        cumulative = cumulative_returns_frame(
            df=strategy_df,
            date_col=date_col,
            return_col=strategy_return_col,
        )

        ax.plot(
            cumulative[date_col].to_list(),
            cumulative["cumulative_return"].to_numpy(),
            label=strategy_name,
        )

    else:
        aligned = align_returns(
            strategy_df=strategy_df,
            benchmark_df=benchmark_df,
            date_col=date_col,
            strategy_return_col=strategy_return_col,
            benchmark_return_col=benchmark_return_col,
        )

        dates = aligned["date"].to_list()

        strategy_cumulative = _cumulative_returns(
            aligned["strategy_return"].to_numpy(),
        )
        benchmark_cumulative = _cumulative_returns(
            aligned["benchmark_return"].to_numpy(),
        )

        ax.plot(
            dates,
            strategy_cumulative,
            label=strategy_name,
        )
        ax.plot(
            dates,
            benchmark_cumulative,
            label=benchmark_name,
        )

    ax.axhline(0.0, linewidth=1.0, linestyle="--")
    ax.set_title("Cumulative returns")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative return")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0))
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    return output_path


def plot_drawdowns(
    strategy_df: pl.DataFrame,
    output_path: str | Path,
    date_col: str = "date",
    return_col: str = "return",
    strategy_name: str = "Strategy",
    figsize: tuple[float, float] = (10.0, 4.0),
    dpi: int = 150,
) -> Path:
    """
    Plot the strategy drawdown curve.
    """
    output_path = _ensure_output_path(output_path)

    out = drawdown_frame(
        df=strategy_df,
        date_col=date_col,
        return_col=return_col,
        initial_value=1.0,
    )

    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(
        out[date_col].to_list(),
        out["drawdown"].to_numpy(),
        label=strategy_name,
    )

    ax.axhline(0.0, linewidth=1.0, linestyle="--")
    ax.set_title("Drawdowns")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0))
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    return output_path