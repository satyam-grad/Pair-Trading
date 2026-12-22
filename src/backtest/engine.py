"""Backtest engine: entry/exit state machine, PnL, MAE/MFE, drawdown, Sharpe.

Execution model
---------------
Signals are *decided* from the z-score at bar ``t`` (which only uses data
up to ``t``) and *executed* at the close of bar ``t + 1``. This removes
the last realistic lookahead gap: you cannot trade on a close you have
not seen yet.

Position construction
---------------------
One "unit of spread" costs ``price_a + beta * price_b`` to hold (long
``units`` of A, short ``units * beta`` of B), so sizing a trade with
``units = notional / (price_a + beta * price_b)`` gives the trade a gross
dollar exposure of ``notional``. The hedge ratio is fixed at entry, as it
would be for a real pair trade (no intra-trade rebalancing).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.backtest.spread import PairSignals

__all__ = ["BacktestResult", "run_backtest"]


@dataclass
class BacktestResult:
    """Container for one pair's backtest output.

    Attributes:
        trades: One row per completed trade (see :func:`run_backtest`
            for the column list); empty DataFrame if no trade fired.
        equity: Mark-to-market equity curve, one value per backtested bar.
        summary: Aggregate metrics (PnL, win rate, MAE, drawdown, Sharpe...).
        pair: ``(ticker_a, ticker_b)`` that was backtested.
    """

    pair: tuple[str, str]
    trades: pd.DataFrame
    equity: pd.Series
    summary: dict[str, Any] = field(default_factory=dict)


def _summarize(
    trades: pd.DataFrame,
    equity: pd.Series,
    initial_capital: float,
    annualization: int,
) -> dict[str, Any]:
    """Aggregate trade-level and equity-level metrics into one dict."""
    n_trades = len(trades)
    total_pnl = float(equity.iloc[-1] - initial_capital) if len(equity) else 0.0

    if n_trades:
        wins = trades.loc[trades["pnl"] > 0, "pnl"]
        losses = trades.loc[trades["pnl"] <= 0, "pnl"]
        profit_factor = float(wins.sum() / abs(losses.sum())) if len(losses) and losses.sum() else float("inf")
        avg_mae = float(trades["mae"].mean())
        worst_mae = float(trades["mae"].min())
        avg_bars = float(trades["bars_held"].mean())
        win_rate = float((trades["pnl"] > 0).mean())
        avg_pnl = float(trades["pnl"].mean())
        total_costs = float(trades["costs"].sum())
    else:
        profit_factor = 0.0
        avg_mae = worst_mae = avg_bars = win_rate = avg_pnl = total_costs = 0.0

    # Drawdown on the equity curve: min of (equity / running peak - 1).
    if len(equity):
        drawdown = equity / equity.cummax() - 1.0
        max_drawdown = float(drawdown.min())
    else:
        max_drawdown = 0.0

    # Sharpe from per-bar equity returns (risk-free rate omitted).
    returns = equity.pct_change().dropna()
    if len(returns) > 1 and returns.std(ddof=1) > 0:
        sharpe = float(returns.mean() / returns.std(ddof=1) * np.sqrt(annualization))
    else:
        sharpe = 0.0

    return {
        "pair": "-",
        "n_trades": n_trades,
        "win_rate": win_rate,
        "total_pnl": total_pnl,
        "total_return_pct": total_pnl / initial_capital * 100.0,
        "avg_pnl": avg_pnl,
        "profit_factor": profit_factor,
        "avg_mae": avg_mae,
        "worst_mae": worst_mae,
        "avg_bars_held": avg_bars,
        "max_drawdown_pct": max_drawdown * 100.0,
        "sharpe": sharpe,
        "total_costs": total_costs,
        "final_equity": float(equity.iloc[-1]) if len(equity) else initial_capital,
    }


def run_backtest(signals: PairSignals, cfg: dict[str, Any]) -> BacktestResult:
    """Simulate entry/exit rules on a pair's z-score and track every trade.

    State machine (decisions from z at bar ``t``, fills at bar ``t + 1``)::

        FLAT   z <= -entry_z  -> open LONG spread   (long A, short B)
        FLAT   z >= +entry_z  -> open SHORT spread  (short A, long B)
        LONG   z >= -exit_z   -> close (target)
        LONG   z <= -stop_z   -> close (stop, only if stop_z > 0)
        SHORT  z <= +exit_z   -> close (target)
        SHORT  z >= +stop_z   -> close (stop, only if stop_z > 0)

    Any position still open on the final bar is force-closed (``eod``).
    If mark-to-market equity reaches zero the position is liquidated
    immediately (``margin_call``) and no further trades are opened —
    realised losses are capped at the initial capital.

    Args:
        signals: Output of :func:`src.backtest.spread.build_signals`.
        cfg: Full config dict; uses the ``backtest`` section.

    Returns:
        :class:`BacktestResult` with a trade log (columns: ``side,
        entry_time, exit_time, entry_z, exit_z, price_a_entry, price_b_entry,
        price_a_exit, price_b_exit, beta, units, notional, gross_pnl, costs,
        pnl, return_pct, mae, mfe, bars_held, exit_reason``), the equity
        curve, and a summary dict.

    Raises:
        ValueError: If config thresholds are inconsistent (e.g.
            ``exit_z >= entry_z``) or no usable signal rows exist.
    """
    bt = cfg["backtest"]
    entry_z = float(bt["entry_z"])
    exit_z = float(bt["exit_z"])
    stop_z = float(bt["stop_z"])
    allocation = float(bt["allocation"])
    cost_bps = float(bt["transaction_cost_bps"])
    initial_capital = float(bt["initial_capital"])
    annualization = int(bt["annualization"])

    if exit_z >= entry_z:
        raise ValueError(f"exit_z ({exit_z}) must be strictly below entry_z ({entry_z})")
    if stop_z and stop_z <= entry_z:
        raise ValueError(f"stop_z ({stop_z}) must be above entry_z ({entry_z})")
    if not 0 < allocation <= 1:
        raise ValueError(f"allocation must be in (0, 1], got {allocation}")

    frame = signals.ready()
    if frame.empty:
        raise ValueError(f"No usable signal rows for {signals.pair} — increase history or shrink windows")

    a = frame["price_a"].to_numpy(dtype=float)
    b = frame["price_b"].to_numpy(dtype=float)
    beta_col = frame["beta"].to_numpy(dtype=float)
    z = frame["zscore"].to_numpy(dtype=float)
    index = frame.index

    cost_rate = cost_bps / 10_000.0
    realized = initial_capital  # equity starts at the configured capital
    blown_up = {"value": False}  # set when losses hit the account floor
    equity_values = np.empty(len(frame), dtype=float)
    trades: list[dict[str, Any]] = []

    position = 0  # +1 long spread, -1 short spread, 0 flat
    open_trade: dict[str, Any] | None = None
    # Decision taken on the previous bar: (action, reason) filled at this close.
    pending: tuple[str, str] | None = None

    def _unrealized(i: int) -> float:
        if open_trade is None:
            return 0.0
        t = open_trade
        return t["units"] * ((a[i] - t["price_a_entry"]) - t["beta"] * (b[i] - t["price_b_entry"]))

    def _open(i: int, side: int) -> None:
        nonlocal realized, open_trade, position
        equity_now = realized + _unrealized(i)
        if equity_now <= 0:
            return  # account wiped out — never open a new position
        notional = equity_now * allocation
        beta = float(beta_col[i])
        unit_cost = a[i] + beta * b[i]
        if not np.isfinite(unit_cost) or unit_cost <= 0:
            return
        units = notional / unit_cost
        entry_cost = notional * cost_rate
        realized -= entry_cost
        position = side
        open_trade = {
            "side": "long" if side == 1 else "short",
            "entry_time": index[i],
            "entry_z": float(z[i]),
            "price_a_entry": float(a[i]),
            "price_b_entry": float(b[i]),
            "beta": beta,
            "units": units,
            "notional": notional,
            "costs": entry_cost,
            "mae": 0.0,
            "mfe": 0.0,
            "entry_i": i,
        }

    def _close(i: int, reason: str) -> None:
        nonlocal realized, open_trade, position
        t = open_trade
        assert t is not None
        gross = t["units"] * ((a[i] - t["price_a_entry"]) - t["beta"] * (b[i] - t["price_b_entry"]))
        exit_cost = t["notional"] * cost_rate
        realized += gross - exit_cost
        if realized < 0:
            # Limited liability: losses are capped at the account balance
            # (a real account would be liquidated at zero by margin rules).
            realized = 0.0
            blown_up["value"] = True
        costs = t["costs"] + exit_cost
        pnl = gross - costs
        trades.append(
            {
                "side": t["side"],
                "entry_time": t["entry_time"],
                "exit_time": index[i],
                "entry_z": t["entry_z"],
                "exit_z": float(z[i]),
                "price_a_entry": t["price_a_entry"],
                "price_b_entry": t["price_b_entry"],
                "price_a_exit": float(a[i]),
                "price_b_exit": float(b[i]),
                "beta": t["beta"],
                "units": t["units"],
                "notional": t["notional"],
                "gross_pnl": gross,
                "costs": costs,
                "pnl": pnl,
                "return_pct": pnl / t["notional"] * 100.0 if t["notional"] else 0.0,
                "mae": t["mae"],
                "mfe": t["mfe"],
                "bars_held": i - t["entry_i"],
                "exit_reason": reason,
            }
        )
        open_trade = None
        position = 0

    for i in range(len(frame)):
        # 1) Fill the decision taken on the previous bar, at this close.
        if pending is not None:
            action, reason = pending
            if action == "open_long" and position == 0:
                _open(i, +1)
            elif action == "open_short" and position == 0:
                _open(i, -1)
            elif action == "close" and position != 0:
                _close(i, reason)
            pending = None

        # 2) Mark to market, including the entry cost already booked.
        unreal = _unrealized(i)
        if open_trade is not None:
            net = unreal - open_trade["costs"]
            open_trade["mae"] = min(open_trade["mae"], net)
            open_trade["mfe"] = max(open_trade["mfe"], net)
            if realized + unreal <= 0.0:
                # Margin call: liquidate at zero and stop trading this account.
                _close(i, "margin_call")
                unreal = 0.0
        equity_values[i] = realized + unreal

        # 3) Decide from this bar's z-score; it fills next bar.
        z_i = z[i]
        if np.isnan(z_i) or np.isnan(beta_col[i]):
            continue
        if position == 0:
            if z_i <= -entry_z:
                pending = ("open_long", "entry")
            elif z_i >= entry_z:
                pending = ("open_short", "entry")
        elif position == 1:
            if stop_z and z_i <= -stop_z:
                pending = ("close", "stop")
            elif z_i >= -exit_z:
                pending = ("close", "target")
        else:  # short spread
            if stop_z and z_i >= stop_z:
                pending = ("close", "stop")
            elif z_i <= exit_z:
                pending = ("close", "target")

    # Force-close anything left open on the final bar.
    if open_trade is not None:
        _close(len(frame) - 1, "eod")
        # The final bar was marked to market before this fill; rewrite it so
        # the equity curve ends on the realised (post-close) value.
        equity_values[-1] = realized

    trades_df = pd.DataFrame(trades)
    equity = pd.Series(equity_values, index=index, name="equity")
    summary = _summarize(trades_df, equity, initial_capital, annualization)
    summary["pair"] = f"{signals.ticker_a}/{signals.ticker_b}"
    summary["blown_up"] = bool(blown_up["value"])

    return BacktestResult(pair=signals.pair, trades=trades_df, equity=equity, summary=summary)
