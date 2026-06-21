from datetime import date

import polars as pl

from qdtear.plots import plot_cumulative_returns, plot_drawdowns


strategy = pl.DataFrame(
    {
        "date": [
            date(2024, 1, 1),
            date(2024, 1, 2),
            date(2024, 1, 3),
            date(2024, 1, 4),
            date(2024, 1, 5),
        ],
        "return": [0.01, -0.02, 0.03, -0.01, 0.02],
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
        ],
        "return": [0.005, -0.01, 0.02, -0.015, 0.01],
    },
)

plot_cumulative_returns(
    strategy_df=strategy,
    benchmark_df=benchmark,
    output_path="reports/figures/cumulative_returns.png",
    strategy_name="Example Strategy",
    benchmark_name="Example Benchmark",
)

plot_drawdowns(
    strategy_df=strategy,
    output_path="reports/figures/drawdowns.png",
    strategy_name="Example Strategy",
)