from datetime import date
from pathlib import Path

import polars as pl
import pytest

from qdtear.plots import (
    cumulative_returns_frame,
    plot_cumulative_returns,
    plot_drawdowns,
)


def test_cumulative_returns_frame() -> None:
    df = pl.DataFrame(
        {
            "date": [
                date(2024, 1, 1),
                date(2024, 1, 2),
            ],
            "return": [0.10, -0.10],
        },
    )

    result = cumulative_returns_frame(df)

    assert result["cumulative_return"][0] == pytest.approx(0.10)
    assert result["cumulative_return"][1] == pytest.approx(-0.01)


def test_plot_cumulative_returns_creates_file(tmp_path: Path) -> None:
    strategy = pl.DataFrame(
        {
            "date": [
                date(2024, 1, 1),
                date(2024, 1, 2),
                date(2024, 1, 3),
            ],
            "return": [0.01, -0.02, 0.03],
        },
    )

    output_path = tmp_path / "cumulative_returns.png"

    result = plot_cumulative_returns(
        strategy_df=strategy,
        output_path=output_path,
    )

    assert result == output_path
    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_plot_cumulative_returns_with_benchmark_creates_file(
    tmp_path: Path,
) -> None:
    strategy = pl.DataFrame(
        {
            "date": [
                date(2024, 1, 1),
                date(2024, 1, 2),
                date(2024, 1, 3),
            ],
            "return": [0.01, -0.02, 0.03],
        },
    )

    benchmark = pl.DataFrame(
        {
            "date": [
                date(2024, 1, 1),
                date(2024, 1, 2),
                date(2024, 1, 3),
            ],
            "return": [0.005, -0.01, 0.02],
        },
    )

    output_path = tmp_path / "cumulative_returns_vs_benchmark.png"

    result = plot_cumulative_returns(
        strategy_df=strategy,
        benchmark_df=benchmark,
        output_path=output_path,
        strategy_name="Test Strategy",
        benchmark_name="Test Benchmark",
    )

    assert result == output_path
    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_plot_drawdowns_creates_file(tmp_path: Path) -> None:
    strategy = pl.DataFrame(
        {
            "date": [
                date(2024, 1, 1),
                date(2024, 1, 2),
                date(2024, 1, 3),
            ],
            "return": [0.10, -0.20, 0.05],
        },
    )

    output_path = tmp_path / "drawdowns.png"

    result = plot_drawdowns(
        strategy_df=strategy,
        output_path=output_path,
    )

    assert result == output_path
    assert output_path.exists()
    assert output_path.stat().st_size > 0