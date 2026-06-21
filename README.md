# qdtear

`qdtear` is a strategy tear-sheet generator for analyzing trading and investment strategy returns.

The package computes standard performance, risk, drawdown, and benchmark-comparison metrics, and will generate standardized strategy reports.

## Current features

- Total return
- Annualized return
- Annualized volatility
- Sharpe ratio
- Sortino ratio
- Calmar ratio
- Maximum drawdown
- Hit ratio
- Skewness
- Excess kurtosis

## Example

```python
from qdtear.metrics import summary_metrics

returns = [0.01, -0.02, 0.03, 0.01]

metrics = summary_metrics(returns)

print(metrics)