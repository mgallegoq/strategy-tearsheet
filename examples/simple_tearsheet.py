from datetime import date

import polars as pl

from qdtear.report import create_tearsheet


strategy = pl.DataFrame(
    {
        "date": [
            date(2024, 1, 1),
            date(2024, 1, 2),
            date(2024, 1, 3),
            date(2024, 1, 4),
            date(2024, 1, 5),
            date(2024, 1, 6),
            date(2024, 1, 7),
            date(2024, 1, 8),
        ],
        "return": [0.01, -0.02, 0.03, -0.01, 0.02, 0.005, -0.015, 0.025],
    },
)

benchmark = pl.DataFrame(
    {
        "date": [
            date(2024, 1, 1),
            date(2024, 1, 2),
            date(2024, 1, 3),
            date(2024, 1, 4),
            date(2024, 1, 5),
            date(2024, 1, 6),
            date(2024, 1, 7),
            date(2024, 1, 8),
        ],
        "return": [0.005, -0.01, 0.02, -0.015, 0.01, 0.002, -0.01, 0.015],
    },
)

create_tearsheet(
    strategy_df=strategy,
    benchmark_df=benchmark,
    output_path="reports/example_tearsheet.html",
    strategy_name="Example Strategy",
    benchmark_name="Example Benchmark",
)