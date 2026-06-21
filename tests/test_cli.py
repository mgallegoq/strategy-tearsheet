from datetime import date
from pathlib import Path

import polars as pl
from typer.testing import CliRunner

from qdtear.cli import app, read_returns


runner = CliRunner()


def test_read_returns_from_parquet(tmp_path: Path) -> None:
    df = pl.DataFrame(
        {
            "date": [date(2024, 1, 1), date(2024, 1, 2)],
            "return": [0.01, -0.02],
        },
    )

    path = tmp_path / "returns.parquet"
    df.write_parquet(path)

    result = read_returns(path)

    assert result.height == 2
    assert result.columns == ["date", "return"]


def test_read_returns_from_csv(tmp_path: Path) -> None:
    path = tmp_path / "returns.csv"
    path.write_text(
        "date,return\n"
        "2024-01-01,0.01\n"
        "2024-01-02,-0.02\n",
        encoding="utf-8",
    )

    result = read_returns(path)

    assert result.height == 2
    assert result.columns == ["date", "return"]


def test_report_command_creates_html_report(tmp_path: Path) -> None:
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

    strategy_path = tmp_path / "strategy.parquet"
    output_path = tmp_path / "report.html"

    strategy.write_parquet(strategy_path)

    result = runner.invoke(
        app,
        [
            "report",
            "--strategy",
            str(strategy_path),
            "--output",
            str(output_path),
            "--strategy-name",
            "CLI Strategy",
        ],
    )

    assert result.exit_code == 0
    assert output_path.exists()

    html = output_path.read_text(encoding="utf-8")

    assert "CLI Strategy Tear Sheet" in html
    assert "Summary Metrics" in html
    assert "Cumulative Returns" in html
    assert "Drawdowns" in html


def test_report_command_with_benchmark_creates_html_report(
    tmp_path: Path,
) -> None:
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

    strategy_path = tmp_path / "strategy.parquet"
    benchmark_path = tmp_path / "benchmark.parquet"
    output_path = tmp_path / "report.html"

    strategy.write_parquet(strategy_path)
    benchmark.write_parquet(benchmark_path)

    result = runner.invoke(
        app,
        [
            "report",
            "--strategy",
            str(strategy_path),
            "--benchmark",
            str(benchmark_path),
            "--output",
            str(output_path),
            "--strategy-name",
            "CLI Strategy",
            "--benchmark-name",
            "CLI Benchmark",
        ],
    )

    assert result.exit_code == 0
    assert output_path.exists()

    html = output_path.read_text(encoding="utf-8")

    assert "CLI Strategy Tear Sheet" in html
    assert "Benchmark Comparison" in html
    assert "CLI Benchmark" in html