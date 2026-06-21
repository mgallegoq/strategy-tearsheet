from datetime import date

import polars as pl
import pytest

from qdtear.returns import normalize_returns


def test_normalize_returns_from_return_column() -> None:
    df = pl.DataFrame(
        {
            "date": [
                date(2024, 1, 1),
                date(2024, 1, 2),
            ],
            "return": [0.01, -0.02],
        },
    )

    result = normalize_returns(df)

    assert result.columns == ["date", "return"]
    assert result["return"].to_list() == [0.01, -0.02]


def test_normalize_returns_accepts_return_alias() -> None:
    df = pl.DataFrame(
        {
            "date": [
                date(2024, 1, 1),
                date(2024, 1, 2),
            ],
            "ret": [0.01, -0.02],
        },
    )

    result = normalize_returns(
        df,
        value_col="ret",
        input_kind="return",
    )

    assert result.columns == ["date", "return"]
    assert result["return"].to_list() == [0.01, -0.02]


def test_normalize_returns_from_equity_column() -> None:
    df = pl.DataFrame(
        {
            "date": [
                date(2024, 1, 1),
                date(2024, 1, 2),
                date(2024, 1, 3),
            ],
            "equity": [100.0, 110.0, 99.0],
        },
    )

    result = normalize_returns(
        df,
        value_col="equity",
        input_kind="equity",
    )

    assert result.columns == ["date", "return"]
    assert result["date"].to_list() == [
        date(2024, 1, 2),
        date(2024, 1, 3),
    ]
    assert result["return"][0] == pytest.approx(0.10)
    assert result["return"][1] == pytest.approx(-0.10)


def test_normalize_returns_from_price_column() -> None:
    df = pl.DataFrame(
        {
            "date": [
                date(2024, 1, 1),
                date(2024, 1, 2),
                date(2024, 1, 3),
            ],
            "price": [50.0, 55.0, 60.5],
        },
    )

    result = normalize_returns(
        df,
        value_col="price",
        input_kind="price",
    )

    assert result["return"][0] == pytest.approx(0.10)
    assert result["return"][1] == pytest.approx(0.10)


def test_normalize_returns_sorts_by_date() -> None:
    df = pl.DataFrame(
        {
            "date": [
                date(2024, 1, 3),
                date(2024, 1, 1),
                date(2024, 1, 2),
            ],
            "equity": [99.0, 100.0, 110.0],
        },
    )

    result = normalize_returns(
        df,
        value_col="equity",
        input_kind="equity",
    )

    assert result["date"].to_list() == [
        date(2024, 1, 2),
        date(2024, 1, 3),
    ]
    assert result["return"][0] == pytest.approx(0.10)
    assert result["return"][1] == pytest.approx(-0.10)


def test_negative_equity_raises_error() -> None:
    df = pl.DataFrame(
        {
            "date": [
                date(2024, 1, 1),
                date(2024, 1, 2),
            ],
            "equity": [100.0, -90.0],
        },
    )

    with pytest.raises(ValueError):
        normalize_returns(
            df,
            value_col="equity",
            input_kind="equity",
        )


def test_return_below_minus_one_raises_error() -> None:
    df = pl.DataFrame(
        {
            "date": [
                date(2024, 1, 1),
                date(2024, 1, 2),
            ],
            "return": [0.01, -1.20],
        },
    )

    with pytest.raises(ValueError):
        normalize_returns(df)


def test_duplicate_dates_raise_error() -> None:
    df = pl.DataFrame(
        {
            "date": [
                date(2024, 1, 1),
                date(2024, 1, 1),
            ],
            "return": [0.01, 0.02],
        },
    )

    with pytest.raises(ValueError):
        normalize_returns(df)


def test_invalid_input_kind_raises_error() -> None:
    df = pl.DataFrame(
        {
            "date": [
                date(2024, 1, 1),
                date(2024, 1, 2),
            ],
            "return": [0.01, 0.02],
        },
    )

    with pytest.raises(ValueError):
        normalize_returns(
            df,
            input_kind="volume",
        )