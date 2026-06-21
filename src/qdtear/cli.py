"""
Command-line interface for qdtear.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import polars as pl
import typer
from rich import print

from qdtear.report import create_tearsheet


app = typer.Typer(
    name="qdtear",
    help="Generate strategy tear sheets from return series.",
    no_args_is_help=True,
)


@app.callback()
def main() -> None:
    """
    Generate strategy tear sheets from return series.
    """


def read_returns(path: Path) -> pl.DataFrame:
    """
    Read a return series from CSV or Parquet.
    """
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()

    if suffix == ".parquet":
        return pl.read_parquet(path)

    if suffix == ".csv":
        return pl.read_csv(path, try_parse_dates=True)

    raise ValueError(
        "Unsupported file format. Expected a .csv or .parquet file."
    )


@app.command()
def report(
    strategy: Annotated[
        Path,
        typer.Option(
            "--strategy",
            "-s",
            help="Path to the strategy input file.",
        ),
    ],
    output: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help="Path where the HTML report will be written.",
        ),
    ],
    benchmark: Annotated[
        Path | None,
        typer.Option(
            "--benchmark",
            "-b",
            help="Optional path to the benchmark input file.",
        ),
    ] = None,
    date_col: Annotated[
        str,
        typer.Option(
            "--date-col",
            help="Name of the date column.",
        ),
    ] = "date",
    strategy_return_col: Annotated[
        str,
        typer.Option(
            "--strategy-return-col",
            help="Backward-compatible name of the strategy return column.",
        ),
    ] = "return",
    benchmark_return_col: Annotated[
        str,
        typer.Option(
            "--benchmark-return-col",
            help="Backward-compatible name of the benchmark return column.",
        ),
    ] = "return",
    strategy_value_col: Annotated[
        str | None,
        typer.Option(
            "--strategy-value-col",
            help="Name of the strategy value column. Defaults to --strategy-return-col.",
        ),
    ] = None,
    benchmark_value_col: Annotated[
        str | None,
        typer.Option(
            "--benchmark-value-col",
            help="Name of the benchmark value column. Defaults to --benchmark-return-col.",
        ),
    ] = None,
    strategy_input_kind: Annotated[
        str,
        typer.Option(
            "--strategy-input-kind",
            help="Strategy input type: returns, return, equity, or price.",
        ),
    ] = "returns",
    benchmark_input_kind: Annotated[
        str,
        typer.Option(
            "--benchmark-input-kind",
            help="Benchmark input type: returns, return, equity, or price.",
        ),
    ] = "returns",
    strategy_name: Annotated[
        str,
        typer.Option(
            "--strategy-name",
            help="Display name of the strategy.",
        ),
    ] = "Strategy",
    benchmark_name: Annotated[
        str,
        typer.Option(
            "--benchmark-name",
            help="Display name of the benchmark.",
        ),
    ] = "Benchmark",
    periods_per_year: Annotated[
        int,
        typer.Option(
            "--periods-per-year",
            help="Number of return periods per year.",
        ),
    ] = 252,
    risk_free_rate: Annotated[
        float,
        typer.Option(
            "--risk-free-rate",
            help="Annualized risk-free rate, expressed as a decimal.",
        ),
    ] = 0.0,
    n_drawdowns: Annotated[
        int,
        typer.Option(
            "--n-drawdowns",
            help="Number of worst drawdowns shown in the report.",
        ),
    ] = 5,
) -> None:
    """
    Generate an HTML strategy tear sheet.
    """
    strategy_df = read_returns(strategy)

    benchmark_df = None
    if benchmark is not None:
        benchmark_df = read_returns(benchmark)

    output_path = create_tearsheet(
        strategy_df=strategy_df,
        benchmark_df=benchmark_df,
        output_path=output,
        date_col=date_col,
        strategy_return_col=strategy_return_col,
        benchmark_return_col=benchmark_return_col,
        strategy_value_col=strategy_value_col,
        benchmark_value_col=benchmark_value_col,
        strategy_input_kind=strategy_input_kind,
        benchmark_input_kind=benchmark_input_kind,
        strategy_name=strategy_name,
        benchmark_name=benchmark_name,
        periods_per_year=periods_per_year,
        risk_free_rate=risk_free_rate,
        n_drawdowns=n_drawdowns,
    )

    print(f"[green]Created tear sheet:[/green] {output_path}")