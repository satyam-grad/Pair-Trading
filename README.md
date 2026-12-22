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
with PnL/MAE/drawdown/Sharpe → **walk-forward out-of-sample validation**
→ tests → notebooks. Run it end to end with
`python -m src.pipeline --walk-forward`.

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
- **Walk-forward validation**: screen pairs on a *train* window, backtest
  the survivors on the *following* test window, repeat across folds and
  compound the returns. This is the only performance number that is not
  inflated by selecting and testing on the same data.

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
│   │   ├── walkforward.py  # screen-on-train / trade-on-test OOS validation
│   │   └── plots.py        # screening scatter, pair diagnostics, equity curves
│   └── utils/
│       ├── config.py       # YAML config loader
│       └── quant.py        # OLS, Engle-Granger, OU half-life, rolling z-score
├── notebooks/
│   ├── 01_pair_research.ipynb   # executed walkthrough with plots
│   └── 02_walkforward.ipynb     # out-of-sample validation walkthrough
├── tests/                  # 48 pytest tests (incl. lookahead guards)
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
python -m src.pipeline                    # in-sample: screen + backtest + plots
python -m src.pipeline --walk-forward     # + out-of-sample fold validation
python -m src.pipeline --no-plots         # without PNG generation
pytest                                    # run the test suite
jupyter notebook notebooks/01_pair_research.ipynb
jupyter notebook notebooks/02_walkforward.ipynb
```

Every run writes to `outputs/`: `screening.csv` (all pairs with p-values
and half-lives), `summary.csv` / `summary.json` (per-pair metrics),
`trades/<PAIR>.csv` (trade logs) and `plots/*.png`. With
`--walk-forward` it also writes `walkforward_folds.csv`,
`walkforward_selection.csv`, `walkforward_trades.csv`,
`walkforward_summary.json` and two walk-forward plots.

## Results (2020–2025, 15 tickers, 105 pairs)

**Screening** (in-sample): 5 pairs pass Engle-Granger at p < 0.05; 3 of
those also revert within the configured 40-day half-life cap (fastest
pair ≈ 22 days, universe median ≈ 137 days — hence the cap is not 20).

**In-sample backtest** (biased — same data as the screen): AAPL/PG
+87.9% but −43.7% max drawdown; GOOGL/JPM +4.6%; CVX/PEP −100% (hits
the engine's margin floor). Cherry-picking the best pair is exactly the
mistake the next number corrects for.

**Walk-forward** (`--walk-forward`, expanding, 2y train / 1y test, 3 folds):

| view | return | Sharpe | max DD |
|---|---|---|---|
| in-sample, cherry-picked best pair | +87.9% | 0.52 | −43.7% |
| in-sample, all selected pairs | −2.5% | 0.05 | −100% |
| **walk-forward out-of-sample** | **+4.6%** | **0.20** | **−18.4%** |

- Fold returns: +2.5% (2022), +18.2% (2023), −13.7% (2024) — high variance
  across only 3 folds.
- **Selection churns**: 12 selections → 11 unique pairs; only PFE/PEP was
  picked twice. "Cointegration" here is regime-specific, not structural.
- Walk-forward is the number to trust: screening and testing on the same
  data is the classic pairs-trading backtest trap.
## Roadmap

- [x] Define initial universe and pull historical price data
- [x] Cointegration screen across all pairs
- [x] Half-life estimation for surviving pairs
- [x] Spread z-score + entry/exit backtest engine
- [x] Evaluate results (PnL, MAE, drawdown)
- [x] Walk-forward validation (screen on train window, trade on test window)
- [ ] Selection stability filter (require a pair in k of n folds)
- [ ] Position sizing / portfolio-level risk across correlated pairs
- [ ] Design and build C++ execution layer