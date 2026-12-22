"""Walk-forward validation: screen on TRAIN, trade on TEST (out-of-sample).

The in-sample pipeline screens pairs and backtests them on the same data,
which inflates results (selection bias). This module fixes that:

    for each fold:
        selection  <- screen_pairs(prices[train window])   # past only
        trading    <- run_backtest(signals[test window])   # future only

Signals for a test window are built from the full history up to the *end*
of that test window, so rolling beta/z-score values at the first test bar
use only pre-test data (warm-up) — no lookahead in either direction.
Fold returns are compounded into one out-of-sample equity curve; each fold
starts from `backtest.initial_capital`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.backtest.engine import BacktestResult, run_backtest
from src.backtest.spread import PairSignals, build_signals
from src.screening.cointegration import screen_pairs

logger = logging.getLogger(__name__)

__all__ = ["Fold", "FoldResult", "WalkforwardResult", "make_folds", "run_walkforward"]


@dataclass(frozen=True)
class Fold:
    """One train/test split. Positions are half-open slices of the price index.

    Attributes:
        number: 1-based fold number.
        train_start_i: First bar of the train window (inclusive).
        train_end_i: First bar of the test window (exclusive end of train).
        test_end_i: First bar after the test window (exclusive).
    """

    number: int
    train_start_i: int
    train_end_i: int
    test_end_i: int

    @property
    def train_slice(self) -> slice:
        return slice(self.train_start_i, self.train_end_i)

    @property
    def test_slice(self) -> slice:
        return slice(self.train_end_i, self.test_end_i)

    @property
    def n_train(self) -> int:
        return self.train_end_i - self.train_start_i

    @property
    def n_test(self) -> int:
        return self.test_end_i - self.train_end_i

    def labels(self, index: pd.Index) -> dict[str, Any]:
        """Human-readable window boundaries for reports."""
        return {
            "fold": self.number,
            "train_start": index[self.train_start_i],
            "train_end": index[self.train_end_i - 1],
            "test_start": index[self.train_end_i],
            "test_end": index[self.test_end_i - 1],
            "n_train": self.n_train,
            "n_test": self.n_test,
        }


@dataclass
class FoldResult:
    """Screening + backtest outcome for a single fold.

    Attributes:
        fold: The train/test split this result belongs to.
        n_screened: Number of pairs the train-window screen evaluated.
        candidates: Pairs that passed the screen (before persistence filter).
        selected: Pairs actually traded (candidates that also survived the
            cross-fold persistence filter).
        results: Backtest result per traded pair, keyed ``"A/B"``.
    """

    fold: Fold
    n_screened: int
    candidates: list[tuple[str, str]] = field(default_factory=list)
    selected: list[tuple[str, str]] = field(default_factory=list)
    results: dict[str, BacktestResult] = field(default_factory=dict)

    @property
    def total_pnl(self) -> float:
        return float(sum(res.summary["total_pnl"] for res in self.results.values()))

    @property
    def n_trades(self) -> int:
        return int(sum(res.summary["n_trades"] for res in self.results.values()))


@dataclass
class WalkforwardResult:
    """Aggregated out-of-sample validation output.

    Attributes:
        folds: Per-fold detail (selected pairs + their backtests).
        fold_summary: One row per fold (periods, selection counts, metrics).
        selection_counts: How often each pair was offered by the screen
            across folds (pre-persistence; used to judge selection churn).
        oos_trades: All test-window trades, tagged with their fold.
        equity: Compounded out-of-sample equity curve across folds.
        returns: Per-bar OOS returns (fold boundaries chained, no jumps).
        summary: Aggregate OOS metrics.
    """

    folds: list[FoldResult]
    fold_summary: pd.DataFrame
    selection_counts: pd.Series
    oos_trades: pd.DataFrame
    equity: pd.Series
    returns: pd.Series
    summary: dict[str, Any]


def make_folds(index: pd.Index, cfg: dict[str, Any]) -> list[Fold]:
    """Build train/test splits from ``walkforward`` config.

    Expanding mode anchors the train window at the first bar and grows it by
    ``step_bars`` each fold; rolling mode slides a fixed ``train_bars`` window.
    A trailing partial test window is kept only when it is at least
    ``min_test_bars`` long.

    Args:
        index: Price index (assumed unique and sorted).
        cfg: Full config dict.

    Returns:
        List of :class:`Fold` (at least one, else ``ValueError``).

    Raises:
        ValueError: On invalid mode/step sizes, when ``train_bars`` is smaller
            than ``screening.min_observations`` (nothing could be screened),
            or when no fold fits in the data.
    """
    wf = cfg["walkforward"]
    mode = str(wf["mode"])
    train = int(wf["train_bars"])
    test = int(wf["test_bars"])
    step = int(wf["step_bars"])
    min_test = int(wf["min_test_bars"])
    n = len(index)

    if mode not in ("expanding", "rolling"):
        raise ValueError(f"walkforward.mode must be 'expanding' or 'rolling', got {mode!r}")
    if min(train, test, step, min_test) <= 0:
        raise ValueError("walkforward bar counts must all be positive")
    if train < int(cfg["screening"]["min_observations"]):
        raise ValueError(
            f"walkforward.train_bars ({train}) < screening.min_observations "
            f"({cfg['screening']['min_observations']}) — no pair could be screened"
        )

    folds: list[Fold] = []
    k = 0
    while True:
        if mode == "expanding":
            train_start_i, train_end_i = 0, train + k * step
        else:
            train_start_i, train_end_i = k * step, k * step + train
        if train_end_i >= n:
            break
        test_end_i = min(train_end_i + test, n)
        if test_end_i - train_end_i < min_test:
            break
        folds.append(Fold(k + 1, train_start_i, train_end_i, test_end_i))
        k += 1

    if not folds:
        raise ValueError(
            f"walk-forward produced no folds for {n} bars "
            f"(train={train}, test={test}, step={step}, min_test={min_test})"
        )
    return folds


def run_walkforward(prices: pd.DataFrame, cfg: dict[str, Any]) -> WalkforwardResult:
    """Screen on train windows, backtest survivors on the next test window.

    Args:
        prices: Aligned price matrix (no NaNs), one column per ticker.
        cfg: Full config dict.

    Returns:
        :class:`WalkforwardResult` with per-fold detail, a compounded OOS
        equity curve and aggregate metrics.
    """
    folds = make_folds(prices.index, cfg)
    initial = float(cfg["backtest"]["initial_capital"])
    top_n = int(cfg["screening"]["top_n_pairs"])
    persist_min = int(cfg["walkforward"]["persistence_min"])
    persist_window = int(cfg["walkforward"]["persistence_window"])
    if persist_min < 0 or persist_window < 1:
        raise ValueError(
            "walkforward.persistence_min must be >= 0 and "
            "walkforward.persistence_window >= 1"
        )
    logger.info(
        "Walk-forward: %d folds (%s mode, train=%d, test=%d, persistence>=%d of last %d)",
        len(folds),
        cfg["walkforward"]["mode"],
        cfg["walkforward"]["train_bars"],
        cfg["walkforward"]["test_bars"],
        persist_min,
        persist_window,
    )

    fold_results: list[FoldResult] = []
    fold_rows: list[dict[str, Any]] = []
    trade_frames: list[pd.DataFrame] = []
    equity_parts: list[pd.Series] = []
    return_parts: list[pd.Series] = []
    selection_counter: dict[str, int] = {}
    candidates_history: list[list[str]] = []  # screen offers per fold (causal)
    factor = 1.0  # compounding multiplier applied to each fold's equity

    for fold in folds:
        labels = fold.labels(prices.index)

        # --- selection: sees the train window only -------------------------
        train_prices = prices.iloc[fold.train_slice]
        screening = screen_pairs(train_prices, cfg)
        chosen = screening[screening["tradeable"]].head(top_n)
        candidates = [(row.stockA, row.stockB) for row in chosen.itertuples(index=False)]
        candidate_names = [f"{a}/{b}" for a, b in candidates]

        # --- cross-fold persistence: only pairs the screen keeps offering ---
        # Causal: uses earlier folds only. Before enough history exists the
        # threshold is min(persist_min, folds_seen) so early folds still trade.
        selected = candidates
        n_dropped = 0
        if persist_min > 0 and candidates_history:
            window = candidates_history[-persist_window:]
            threshold = min(persist_min, len(window))
            counts: dict[str, int] = {}
            for past in window:
                for name in past:
                    counts[name] = counts.get(name, 0) + 1
            keep = {name for name, c in counts.items() if c >= threshold}
            selected = [p for p in candidates if f"{p[0]}/{p[1]}" in keep]
            n_dropped = len(candidates) - len(selected)
            if n_dropped:
                logger.info(
                    "Fold %d: persistence dropped %d/%d candidates "
                    "(needed >= %d of last %d folds)",
                    fold.number, n_dropped, len(candidates), threshold, len(window),
                )
        candidates_history.append(candidate_names)
        for name in candidate_names:
            selection_counter[name] = selection_counter.get(name, 0) + 1

        # --- trading: the test window only ---------------------------------
        results: dict[str, BacktestResult] = {}
        for a, b in selected:
            # Build signals from everything up to the end of the test window
            # (rolling warm-up may use train data — legitimate history), then
            # keep only the test rows so the engine starts flat at test start.
            sig = build_signals(prices.iloc[: fold.test_end_i], a, b, cfg)
            frame = sig.ready()
            start_label = prices.index[fold.train_end_i]
            end_label = prices.index[fold.test_end_i - 1]
            test_frame = frame.loc[start_label:end_label]
            if test_frame.empty:
                logger.warning("No signal rows for %s/%s in fold %d test window", a, b, fold.number)
                continue
            results[f"{a}/{b}"] = run_backtest(
                PairSignals(ticker_a=a, ticker_b=b, frame=test_frame), cfg
            )

        # --- fold-level accounting -----------------------------------------
        # Each pair's engine runs an independent account of `initial` capital;
        # averaging the curves models the capital split equally across the
        # fold's selected pairs (fold equity starts at `initial`).
        if results:
            fold_equity = pd.concat([res.equity for res in results.values()], axis=1).mean(axis=1)
        else:
            fold_equity = pd.Series(initial, index=prices.index[fold.test_slice])

        fold_ret = float(fold_equity.iloc[-1] / initial - 1.0)
        fold_returns = fold_equity.pct_change().dropna()
        # Chain into dollars: fold equity already starts at `initial`, so
        # multiplying by the running factor keeps fold boundaries continuous.
        equity_parts.append(fold_equity * factor)
        return_parts.append(fold_returns)
        factor *= 1.0 + fold_ret

        n_trades = sum(res.summary["n_trades"] for res in results.values())
        pnl = sum(res.summary["total_pnl"] for res in results.values())
        n_blown = sum(1 for res in results.values() if res.summary.get("blown_up"))
        win = [
            res.trades["pnl"] > 0 for res in results.values() if not res.trades.empty
        ]
        win_rate = float(np.concatenate(win).mean()) if win else 0.0
        if results and len(fold_returns) > 1 and fold_returns.std(ddof=1) > 0:
            sharpe = float(
                fold_returns.mean() / fold_returns.std(ddof=1) * np.sqrt(int(cfg["backtest"]["annualization"]))
            )
        else:
            sharpe = 0.0
        dd = float((fold_equity / fold_equity.cummax() - 1).min()) if len(fold_equity) else 0.0

        fold_rows.append(
            {
                **labels,
                "n_screened": len(screening),
                "n_candidates": len(candidates),
                "n_selected": len(selected),
                "n_dropped_persistence": n_dropped,
                "pairs": ", ".join(f"{a}/{b}" for a, b in selected) or "-",
                "n_trades": n_trades,
                "pnl": pnl,
                "return_pct": fold_ret * 100.0,
                "win_rate": win_rate,
                "sharpe": sharpe,
                "max_drawdown_pct": dd * 100.0,
                "blown_up": n_blown,
            }
        )
        fold_results.append(
            FoldResult(
                fold=fold,
                n_screened=len(screening),
                candidates=candidates,
                selected=selected,
                results=results,
            )
        )
        logger.info(
            "Fold %d [%s -> %s | test %s -> %s]: %d/%d screened -> %d candidates -> "
            "%d traded, %d trades, PnL %.0f",
            fold.number,
            labels["train_start"].date(),
            labels["train_end"].date(),
            labels["test_start"].date(),
            labels["test_end"].date(),
            len(candidates),
            len(screening),
            len(candidates),
            len(selected),
            n_trades,
            pnl,
        )

    fold_summary = pd.DataFrame(fold_rows)
    selection_counts = pd.Series(selection_counter, dtype=int).sort_values(ascending=False)

    trades_df = pd.concat(
        [
            res.trades.assign(fold=res_fld.fold.number, pair=name)
            for res_fld in fold_results
            for name, res in res_fld.results.items()
            if not res.trades.empty
        ],
        ignore_index=True,
    ) if any(fr.results for fr in fold_results) else pd.DataFrame()

    equity = pd.concat(equity_parts).sort_index()
    returns = pd.concat(return_parts).sort_index()
    summary = _aggregate(
        fold_summary, selection_counts, equity, returns, initial, len(folds),
        int(cfg["backtest"]["annualization"]),
    )

    return WalkforwardResult(
        folds=fold_results,
        fold_summary=fold_summary,
        selection_counts=selection_counts,
        oos_trades=trades_df,
        equity=equity,
        returns=returns,
        summary=summary,
    )


def _aggregate(
    fold_summary: pd.DataFrame,
    selection_counts: pd.Series,
    equity: pd.Series,
    returns: pd.Series,
    initial: float,
    n_folds: int,
    annualization: int,
) -> dict[str, Any]:
    """Chain fold performance into headline out-of-sample metrics."""
    total_return_pct = float(equity.iloc[-1] / initial * 100.0 - 100.0) if len(equity) else 0.0

    if len(returns) > 1 and returns.std(ddof=1) > 0:
        sharpe = float(returns.mean() / returns.std(ddof=1) * np.sqrt(annualization))
    else:
        sharpe = 0.0

    dd = float((equity / equity.cummax() - 1).min()) if len(equity) else 0.0
    n_trades = int(fold_summary["n_trades"].sum()) if len(fold_summary) else 0

    # Trade-weighted win rate over folds that actually traded (a no-trade
    # fold must not drag the win rate towards 0).
    traded = fold_summary[fold_summary["n_trades"] > 0] if len(fold_summary) else fold_summary
    if n_trades > 0 and len(traded):
        win_rate = float((traded["win_rate"] * traded["n_trades"]).sum() / n_trades)
    else:
        win_rate = 0.0

    return {
        "folds": n_folds,
        "oos_total_return_pct": total_return_pct,
        "oos_sharpe": sharpe,
        "oos_max_drawdown_pct": dd * 100.0,
        "total_trades": n_trades,
        "mean_win_rate": win_rate,
        "mean_pairs_per_fold": float(fold_summary["n_selected"].mean()) if len(fold_summary) else 0.0,
        "worst_fold_return_pct": float(fold_summary["return_pct"].min()) if len(fold_summary) else 0.0,
        "best_fold_return_pct": float(fold_summary["return_pct"].max()) if len(fold_summary) else 0.0,
        "pairs_selected_total": int(selection_counts.sum()),
        "pairs_selected_unique": int(len(selection_counts)),
        "most_selected_pair": str(selection_counts.index[0]) if len(selection_counts) else "-",
    }
