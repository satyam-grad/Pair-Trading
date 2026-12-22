"""Matplotlib reporting: screening scatter, pair diagnostics, equity curves.

Figures are returned as ``Figure`` objects (notebooks display them inline);
pass ``path`` to also save a PNG under ``output.dir``. The CLI pipeline
forces the headless Agg backend before importing this module.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.backtest.engine import BacktestResult
from src.backtest.spread import PairSignals

__all__ = [
    "plot_screening",
    "plot_pair_diagnostics",
    "plot_equity",
    "save_summary_chart",
    "plot_walkforward_equity",
    "plot_walkforward_folds",
]


def _save(fig: plt.Figure, path: str | Path | None) -> plt.Figure:
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def plot_screening(results: pd.DataFrame, cfg: dict[str, Any], path: str | Path | None = None) -> plt.Figure:
    """Scatter EG p-value vs half-life, highlighting tradeable pairs.

    Args:
        results: Output of :func:`src.screening.cointegration.screen_pairs`.
        cfg: Config dict (threshold lines come from ``screening``).
        path: Optional PNG destination.

    Returns:
        The figure, for inline display in notebooks.
    """
    scr = cfg["screening"]
    fig, ax = plt.subplots(figsize=(9, 6))

    if results.empty:
        ax.text(0.5, 0.5, "No pairs screened", ha="center", va="center")
        return _save(fig, path)

    good = results[results["tradeable"]]
    bad = results[~results["tradeable"]]
    ax.scatter(bad["pvalue"], bad["half_life"], s=28, c="#bbbbbb", label="rejected", alpha=0.8)
    ax.scatter(good["pvalue"], good["half_life"], s=55, c="#2ca02c", label="tradeable", zorder=3)

    ax.axvline(scr["pvalue_threshold"], color="#d62728", ls="--", lw=1, label=f"p={scr['pvalue_threshold']}")
    ax.axhline(scr["max_half_life_days"], color="#1f77b4", ls="--", lw=1, label=f"HL max={scr['max_half_life_days']}")
    ax.axhline(scr["min_half_life_days"], color="#1f77b4", ls=":", lw=1)

    for _, row in good.iterrows():
        ax.annotate(f"{row['stockA']}/{row['stockB']}", (row["pvalue"], row["half_life"]),
                    fontsize=7, xytext=(4, 4), textcoords="offset points")

    ax.set_xlabel("Engle-Granger p-value")
    ax.set_ylabel("Half-life (days)")
    ax.set_title("Pair screening: cointegration strength vs mean-reversion speed")
    ax.set_xscale("log")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    return _save(fig, path)


def plot_pair_diagnostics(
    signals: PairSignals,
    result: BacktestResult,
    cfg: dict[str, Any],
    path: str | Path | None = None,
) -> plt.Figure:
    """Three-panel diagnostic: prices, spread, and z-score with trade markers.

    Args:
        signals: Signal frame for the pair.
        result: Backtest output (trade log provides entry/exit markers).
        cfg: Config dict (entry/exit z-thresholds are drawn on the z panel).
        path: Optional PNG destination.

    Returns:
        The figure.
    """
    frame = signals.frame
    fig, axes = plt.subplots(
        3, 1, figsize=(12, 9), sharex=True, gridspec_kw={"height_ratios": [2, 2, 2]}
    )

    ax = axes[0]
    ax.plot(frame.index, frame["price_a"], label=signals.ticker_a, lw=1)
    ax.plot(frame.index, frame["beta"] * frame["price_b"], label=f"beta x {signals.ticker_b}", lw=1, alpha=0.85)
    ax.set_ylabel("Price")
    ax.set_title(f"{signals.ticker_a}/{signals.ticker_b} — spread diagnostics")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(frame.index, frame["spread"], color="#1f77b4", lw=1)
    ax.set_ylabel("Spread")
    ax.grid(alpha=0.3)

    ax = axes[2]
    ax.plot(frame.index, frame["zscore"], color="#9467bd", lw=1, label="z-score")
    entry_z = float(cfg["backtest"]["entry_z"])
    exit_z = float(cfg["backtest"]["exit_z"])
    for level, ls in ((entry_z, "--"), (-entry_z, "--"), (exit_z, ":"), (-exit_z, ":")):
        ax.axhline(level, color="gray", ls=ls, lw=0.8)
    if not result.trades.empty:
        t = result.trades
        ax.scatter(t["entry_time"], t["entry_z"], marker="^", s=45, c="#2ca02c", zorder=4, label="entry")
        ax.scatter(t["exit_time"], t["exit_z"], marker="v", s=45, c="#d62728", zorder=4, label="exit")
    ax.set_ylabel("Z-score")
    ax.set_xlabel("Date")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    return _save(fig, path)


def plot_equity(result: BacktestResult, cfg: dict[str, Any], path: str | Path | None = None) -> plt.Figure:
    """Equity curve plus underwater drawdown curve for one pair.

    Args:
        result: Backtest output.
        cfg: Config dict (uses ``backtest.initial_capital``).
        path: Optional PNG destination.

    Returns:
        The figure.
    """
    equity = result.equity
    initial = float(cfg["backtest"]["initial_capital"])
    drawdown = equity / equity.cummax() - 1.0

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    axes[0].plot(equity.index, equity, color="#1f77b4", lw=1.2, label="equity")
    axes[0].axhline(initial, color="gray", ls="--", lw=0.8)
    axes[0].set_ylabel("Equity ($)")
    axes[0].set_title(f"{result.summary.get('pair', '')} — backtest equity")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].fill_between(drawdown.index, drawdown * 100, 0, color="#d62728", alpha=0.5)
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].set_xlabel("Date")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    return _save(fig, path)


def save_summary_chart(summaries: pd.DataFrame, path: str | Path | None = None) -> plt.Figure:
    """Bar chart comparing total PnL across backtested pairs.

    Args:
        summaries: One row per pair (the pipeline's summary table).
        path: Optional PNG destination.

    Returns:
        The figure.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    if not summaries.empty:
        labels = summaries["pair"].tolist()
        values = summaries["total_pnl"].to_numpy(dtype=float)
        colors = np.where(values >= 0, "#2ca02c", "#d62728")
        ax.barh(labels[::-1], values[::-1], color=colors[::-1])
        ax.set_xlabel("Total PnL ($)")
        ax.axvline(0, color="black", lw=0.8)
    ax.set_title("Backtest PnL by pair")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    return _save(fig, path)


def plot_walkforward_equity(
    equity: pd.Series,
    fold_summary: pd.DataFrame,
    cfg: dict[str, Any],
    path: str | Path | None = None,
) -> plt.Figure:
    """Compounded out-of-sample equity with each fold's test window shaded.

    Args:
        equity: Chained OOS equity curve from :class:`WalkforwardResult`.
        fold_summary: Per-fold rows (needs ``train_end``/``test_end`` columns).
        cfg: Config dict (uses ``backtest.initial_capital``).
        path: Optional PNG destination.

    Returns:
        The figure.
    """
    initial = float(cfg["backtest"]["initial_capital"])
    fig, ax = plt.subplots(figsize=(11, 5.5))

    for row in fold_summary.itertuples(index=False):
        ax.axvspan(row.train_end, row.test_end, color="#1f77b4", alpha=0.08)
        ax.axvline(row.train_end, color="#999999", ls=":", lw=0.8)

    ax.plot(equity.index, equity, color="#1f77b4", lw=1.3, label="OOS equity")
    ax.axhline(initial, color="gray", ls="--", lw=1, label="initial capital")
    ax.set_ylabel("Equity ($)")
    ax.set_title("Walk-forward out-of-sample equity (shaded = traded test windows)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return _save(fig, path)


def plot_walkforward_folds(fold_summary: pd.DataFrame, path: str | Path | None = None) -> plt.Figure:
    """Bar chart of per-fold out-of-sample return with selection counts.

    Args:
        fold_summary: Per-fold rows from :class:`WalkforwardResult`.
        path: Optional PNG destination.

    Returns:
        The figure.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    if fold_summary.empty:
        ax.text(0.5, 0.5, "No folds", ha="center", va="center")
        return _save(fig, path)

    labels = [
        f"Fold {r.fold}\n{r.test_start:%y-%m}→{r.test_end:%y-%m}"
        for r in fold_summary.itertuples(index=False)
    ]
    values = fold_summary["return_pct"].to_numpy(dtype=float)
    colors = np.where(values >= 0, "#2ca02c", "#d62728")
    bars = ax.bar(labels, values, color=colors)

    for bar, (_, row) in zip(bars, fold_summary.iterrows()):
        ax.annotate(
            f"{int(row['n_selected'])} pairs\n{int(row['n_trades'])} trades",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom" if bar.get_height() >= 0 else "top",
            fontsize=7,
        )

    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Test-window return (%)")
    ax.set_title("Out-of-sample return by fold")
    ax.margins(y=0.18)  # room for the pair/trade annotations
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    return _save(fig, path)
