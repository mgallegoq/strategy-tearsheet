"""
Return-series normalization utilities.

This module converts different financial time series formats into a standard
return DataFrame with columns:

    date
    return
"""

from __future__ import annotations

from typing import Literal

import polars as pl


InputKind = Literal["returns", "return", "equity", "price"]


def _normalize_input_kind(input_kind: str) -> InputKind:
    """
    Normalize and validate the input kind.
    """
    normalized = input_kind.lower().strip()

    if normalized in {"returns", "return"}:
        return "returns"

    if normalized == "equity":
        return "equity"

    if normalized == "price":
        return "price"

    raise ValueError(
        "input_kind must be one of: 'returns', 'return', 'equity', or 'price'."
    )


def _check_required_columns(
    df: pl.DataFrame,
    date_col: str,
    value_col: str,
) -> None:
    """
    Check that the required columns exist.
    """
    missing_cols = {date_col, value_col} - set(df.columns)

    if missing_cols:
        raise ValueError(f"Missing required columns: {sorted(missing_cols)}")


def _check_unique_dates(df: pl.DataFrame, date_col: str) -> None:
    """
    Check that dates are unique.
    """
    if df[date_col].n_unique() != df.height:
        raise ValueError("Date column contains duplicate values.")


def normalize_returns(
    df: pl.DataFrame,
    date_col: str = "date",
    value_col: str = "return",
    input_kind: str = "returns",
    output_col: str = "return",
) -> pl.DataFrame:
    """
    Normalize a return, equity, or price series into simple returns.

    Parameters
    ----------
    df:
        Input DataFrame.

    date_col:
        Name of the date column.

    value_col:
        Name of the input value column.

        If input_kind is 'returns', this column is interpreted as simple
        returns.

        If input_kind is 'equity' or 'price', this column is converted to
        simple returns using percentage changes.

    input_kind:
        Type of input data. Allowed values are:

        - 'returns'
        - 'return'
        - 'equity'
        - 'price'

    output_col:
        Name of the output return column.

    Returns
    -------
    pl.DataFrame
        DataFrame with columns date and output_col.

    Examples
    --------
    Equity input:

    date        equity
    2024-01-01  100.0
    2024-01-02  110.0
    2024-01-03   99.0

    becomes:

    date        return
    2024-01-02  0.10
    2024-01-03 -0.10
    """
    kind = _normalize_input_kind(input_kind)

    _check_required_columns(
        df=df,
        date_col=date_col,
        value_col=value_col,
    )

    out = (
        df.select(
            pl.col(date_col).alias("date"),
            pl.col(value_col).cast(pl.Float64).alias("_value"),
        )
        .drop_nulls()
        .filter(pl.col("_value").is_finite())
        .sort("date")
    )

    if out.is_empty():
        raise ValueError("Input DataFrame does not contain valid observations.")

    _check_unique_dates(out, "date")

    if kind == "returns":
        returns_df = out.select(
            pl.col("date"),
            pl.col("_value").alias(output_col),
        )

        if (returns_df[output_col] < -1.0).any():
            raise ValueError("Simple returns cannot be smaller than -100%.")

        return returns_df

    if (out["_value"] <= 0.0).any():
        raise ValueError(f"{kind.capitalize()} values must be positive.")

    returns_df = (
        out.with_columns(
            (pl.col("_value") / pl.col("_value").shift(1) - 1.0).alias(output_col),
        )
        .select("date", output_col)
        .drop_nulls()
        .filter(pl.col(output_col).is_finite())
    )

    if returns_df.is_empty():
        raise ValueError(
            f"At least two valid observations are required to compute {kind} returns."
        )

    if (returns_df[output_col] < -1.0).any():
        raise ValueError("Simple returns cannot be smaller than -100%.")

    return returns_df