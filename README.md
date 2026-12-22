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

**Phase 1: complete research pipeline.** Data ingestion → cointegration
screening → half-life filter → rolling z-score signals → backtest engine
with PnL/MAE/drawdown/Sharpe → tests → notebook. Run it end to end with
`python -m src.pipeline`.

**Phase 2** (C++ execution layer) not started.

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
├── config.yaml             # every threshold used by src/ lives here
├── requirements.txt
├── pytest.ini
├── src/
│   ├── pipeline.py         # end-to-end CLI: load → screen → backtest → report
│   ├── data/
│   │   └── loader.py       # fetch/cache price data (parquet cache, integrity guard)
│   ├── screening/
│   │   └── cointegration.py# Engle-Granger matrix screening + half-life filter
│   ├── backtest/
│   │   ├── spread.py       # rolling hedge ratio, rolling z-score
│   │   ├── engine.py       # entry/exit state machine, PnL, MAE, drawdown, Sharpe
│   │   └── plots.py        # screening scatter, pair diagnostics, equity curves
│   └── utils/
│       ├── config.py       # YAML config loader
│       └── quant.py        # OLS, Engle-Granger, OU half-life, rolling z-score
├── notebooks/
│   └── 01_pair_research.ipynb   # executed walkthrough with plots
├── tests/                  # 40 pytest tests (incl. lookahead guards)
├── outputs/                # screening.csv, summary.csv, trade logs, PNGs
└── execution/              # placeholder for the future C++ layer
```

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
```

## Usage

```bash
python -m src.pipeline            # full run: screen + backtest + plots (outputs/)
python -m src.pipeline --no-plots # without PNG generation
pytest                            # run the test suite
jupyter notebook notebooks/01_pair_research.ipynb
```

Every run writes to `outputs/`: `screening.csv` (all pairs with p-values
and half-lives), `summary.csv` / `summary.json` (per-pair metrics),
`trades/<PAIR>.csv` (trade logs) and `plots/*.png`.

## Results (2020–2025, 15 tickers, 105 pairs)

- 5 pairs pass Engle-Granger at p < 0.05; 3 of those also revert within
  the configured 40-day half-life cap (fastest pair ≈ 22 days, universe
  median ≈ 137 days — hence the cap is not 20).
- Backtest of the survivors shows the usual spread-trading trade-off:
  one pair compounds strongly but with a deep drawdown, one is roughly
  flat, one breaks down and hits the engine's margin floor (losses
  capped at initial capital) — which is exactly why MAE tracking and
  stop-losses are part of the design.
- Known limitation: screening and backtesting share the same sample
  (in-sample selection bias). Walk-forward validation is the next step
  before trusting any of these numbers.
## Roadmap

- [x] Define initial universe and pull historical price data
- [x] Cointegration screen across all pairs
- [x] Half-life estimation for surviving pairs
- [x] Spread z-score + entry/exit backtest engine
- [x] Evaluate results (PnL, MAE, drawdown)
- [ ] Walk-forward validation (screen on train window, trade on test window)
- [ ] Position sizing / portfolio-level risk across correlated pairs
- [ ] Design and build C++ execution layer