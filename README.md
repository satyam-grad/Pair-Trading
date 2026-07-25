# Pair Trading

Statistical arbitrage on mean-reverting pairs — trading the spread
between two cointegrated assets rather than taking directional bets
on either one individually.

Pair trading is a market-neutral, quantitative trading strategy used to profit when two historically correlated assets temporarily diverge by going long on the underperforming asset and short on the overperforming asset, betting they will converge back to their mean.


## Project Layout

This project has two phases:

1. **Research / backtester** (in progress) —> screen a universe of
   assets for cointegrated pairs, model the spread, and backtest
   entry/exit rules to see if the strategy is viable before risking
   any capital or building anything live.
2. **Execution layer** (future) —> a low-latency live trading system,
   written in C++, that acts on signals produced by phase 1.

## Status

**Phase 1** : pair screening — building the cointegration screen over
an initial universe.

## Methodology

- **Pair screening**: Engle-Granger cointegration test across all
  candidate pairs in the universe; keep pairs below a p-value
  threshold.
- **Spread construction**: `spread = price_a - beta * price_b`,
  where beta is the OLS hedge ratio between the two assets.
- **Mean-reversion speed**: fit an Ornstein-Uhlenbeck / AR(1) model
  to the spread to estimate its half-life - pairs that revert too
  slowly aren't tradeable regardless of cointegration strength.
- **Signal generation**: rolling z-score of the spread; enter at a
  threshold (e.g. ±2σ), exit at 0 (or another threshold).
- **Risk/evaluation**: track PnL per trade alongside maximum adverse
  excursion (MAE) - how much a trade moves against the position
  before it works out, which matters as much as final PnL.

## Repo Structure

```
pair-trading/
├── README.md
├── config.yaml
├── requirements.txt
├── src/
│   ├── data/
│   │   └── loader.py          # fetch/cache price data
│   ├── screening/
│   │   └── cointegration.py   # pair screening, half-life calc
│   ├── backtest/
│   │   ├── spread.py          # hedge ratio, z-score
│   │   └── engine.py          # entry/exit logic, PnL, MAE tracking
│   └── utils/
├── notebooks/                  # exploratory analysis, plots
├── tests/
└── execution/                  # placeholder for the future C++ layer
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

1. **Statistical Arbitrage**: Quantitative funds deploy automated algorithms to scan thousands of equities, commodities, or currencies for pricing inefficiencies using z-scores or standard deviations.
## Roadmap

- [ ] Define initial universe and pull historical price data
- [ ] Cointegration screen across all pairs
- [ ] Half-life estimation for surviving pairs
- [ ] Spread z-score + entry/exit backtest engine
- [ ] Evaluate results (PnL, MAE, drawdown)
- [ ] Design and build C++ execution layer