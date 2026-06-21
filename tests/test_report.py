from datetime import date
from pathlib import Path

import polars as pl

from qdtear.report import create_tearsheet


def test_create_tearsheet_without_benchmark(tmp_path: Path) -> None:
    strategy = pl.DataFrame(
        {
            "date": [
                date(2024, 1, 1),
                date(2024, 1, 2),
                date(2024, 1, 3),
                date(2024, 1, 4),
            ],
            "return": [0.01, -0.02, 0.03, 0.01],
        },
    )

    output_path = tmp_path / "strategy_report.html"

    result = create_tearsheet(
        strategy_df=strategy,
        output_path=output_path,
        strategy_name="Test Strategy",
    )

    assert result == output_path
    assert output_path.exists()

    html = output_path.read_text(encoding="utf-8")

    assert "Test Strategy Tear Sheet" in html
    assert "Summary Metrics" in html
    assert "Cumulative Returns" in html
    assert "Drawdowns" in html
    assert "Worst Drawdowns" in html

    assets_dir = tmp_path / "strategy_report_assets"

    assert (assets_dir / "cumulative_returns.png").exists()
    assert (assets_dir / "drawdowns.png").exists()


def test_create_tearsheet_with_benchmark(tmp_path: Path) -> None:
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

    output_path = tmp_path / "strategy_report.html"

    result = create_tearsheet(
        strategy_df=strategy,
        benchmark_df=benchmark,
        output_path=output_path,
        strategy_name="Test Strategy",
        benchmark_name="Test Benchmark",
    )

    assert result == output_path
    assert output_path.exists()

    html = output_path.read_text(encoding="utf-8")

    assert "Benchmark Comparison" in html
    assert "Test Benchmark" in html
    assert "Alpha" in html
    assert "Beta" in html
    assert "Information ratio" in html