"""Tests for the backtest engine: state machine, PnL, MAE, edge cases."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest.engine import run_backtest
from src.backtest.spread import build_signals

EXPECTED_TRADE_COLUMNS = [
    "side",
    "entry_time",
    "exit_time",
    "entry_z",
    "exit_z",
    "price_a_entry",
    "price_b_entry",
    "price_a_exit",
    "price_b_exit",
    "beta",
    "units",
    "notional",
    "gross_pnl",
    "costs",
    "pnl",
    "return_pct",
    "mae",
    "mfe",
    "bars_held",
    "exit_reason",
]


def test_produces_trades_on_mean_reverting_pair(mean_reverting_pair: pd.DataFrame, cfg: dict) -> None:
    signals = build_signals(mean_reverting_pair, "AAA", "BBB", cfg)
    result = run_backtest(signals, cfg)

    assert not result.trades.empty, "a strongly mean-reverting pair should trade"
    assert list(result.trades.columns) == EXPECTED_TRADE_COLUMNS
    assert set(result.trades["side"]) <= {"long", "short"}
    assert set(result.trades["exit_reason"]) <= {"target", "stop", "eod"}
    assert (result.trades["bars_held"] >= 1).all()


def test_equity_reconciles_with_trade_pnl(mean_reverting_pair: pd.DataFrame, cfg: dict) -> None:
    signals = build_signals(mean_reverting_pair, "AAA", "BBB", cfg)
    result = run_backtest(signals, cfg)
    initial = cfg["backtest"]["initial_capital"]

    expected_final = initial + result.trades["pnl"].sum()
    assert result.equity.iloc[-1] == pytest.approx(expected_final, rel=1e-9, abs=1e-6)
    assert len(result.equity) == len(signals.ready())


def test_no_signals_yields_empty_flat_result(mean_reverting_pair: pd.DataFrame, cfg: dict) -> None:
    """An unreachable entry threshold must produce zero trades and a flat curve."""
    cfg["backtest"]["entry_z"] = 50.0  # nothing will ever be 50 sigma away
    signals = build_signals(mean_reverting_pair, "AAA", "BBB", cfg)
    result = run_backtest(signals, cfg)

    assert result.trades.empty
    assert (result.equity == cfg["backtest"]["initial_capital"]).all()
    assert result.summary["n_trades"] == 0
    assert result.summary["total_pnl"] == 0.0
    assert result.summary["sharpe"] == 0.0


def test_mae_is_never_positive(mean_reverting_pair: pd.DataFrame, cfg: dict) -> None:
    signals = build_signals(mean_reverting_pair, "AAA", "BBB", cfg)
    result = run_backtest(signals, cfg)

    assert not result.trades.empty
    assert (result.trades["mae"] <= 0).all(), "MAE is the worst (most negative) unrealized PnL"


def test_max_drawdown_is_non_positive(mean_reverting_pair: pd.DataFrame, cfg: dict) -> None:
    signals = build_signals(mean_reverting_pair, "AAA", "BBB", cfg)
    result = run_backtest(signals, cfg)

    assert result.summary["max_drawdown_pct"] <= 0.0
    # Equity never runs below the running peak by construction of drawdown.
    dd = result.equity / result.equity.cummax() - 1
    assert dd.min() == pytest.approx(result.summary["max_drawdown_pct"] / 100.0)


def test_entries_execute_on_the_next_bar(mean_reverting_pair: pd.DataFrame, cfg: dict) -> None:
    """No lookahead: the decision bar (z crossing entry) precedes the fill bar."""
    signals = build_signals(mean_reverting_pair, "AAA", "BBB", cfg)
    frame = signals.ready()
    result = run_backtest(signals, cfg)
    entry_z = cfg["backtest"]["entry_z"]

    for trade in result.trades.itertuples(index=False):
        decision_idx = frame.index.get_loc(trade.entry_time) - 1
        z_at_decision = frame["zscore"].iloc[decision_idx]
        if trade.side == "long":
            assert z_at_decision <= -entry_z
        else:
            assert z_at_decision >= entry_z


def test_costs_are_charged(mean_reverting_pair: pd.DataFrame, cfg: dict) -> None:
    signals = build_signals(mean_reverting_pair, "AAA", "BBB", cfg)
    result = run_backtest(signals, cfg)

    assert (result.trades["costs"] > 0).all()
    bps = cfg["backtest"]["transaction_cost_bps"] / 10_000.0
    # Entry + exit cost ~= bps * notional (notional is constant per trade here).
    assert result.trades["costs"].iloc[0] == pytest.approx(
        2 * bps * result.trades["notional"].iloc[0], rel=1e-6
    )
    assert (result.trades["pnl"] <= result.trades["gross_pnl"]).all()


def test_summary_metrics_are_internally_consistent(mean_reverting_pair: pd.DataFrame, cfg: dict) -> None:
    signals = build_signals(mean_reverting_pair, "AAA", "BBB", cfg)
    result = run_backtest(signals, cfg)
    s = result.summary

    assert s["n_trades"] == len(result.trades)
    assert 0.0 <= s["win_rate"] <= 1.0
    assert s["total_return_pct"] == pytest.approx(
        s["total_pnl"] / cfg["backtest"]["initial_capital"] * 100.0
    )
    assert s["final_equity"] == pytest.approx(
        cfg["backtest"]["initial_capital"] + s["total_pnl"], abs=1e-6
    )


def test_rejects_inconsistent_thresholds(mean_reverting_pair: pd.DataFrame, cfg: dict) -> None:
    cfg["backtest"]["exit_z"] = 3.0  # >= entry_z
    signals = build_signals(mean_reverting_pair, "AAA", "BBB", cfg)
    with pytest.raises(ValueError, match="exit_z"):
        run_backtest(signals, cfg)


def test_rejects_stop_below_entry(mean_reverting_pair: pd.DataFrame, cfg: dict) -> None:
    cfg["backtest"]["stop_z"] = 1.5  # <= entry_z
    signals = build_signals(mean_reverting_pair, "AAA", "BBB", cfg)
    with pytest.raises(ValueError, match="stop_z"):
        run_backtest(signals, cfg)


def test_wipeout_caps_losses_at_zero() -> None:
    """A catastrophic adverse move must floor equity at 0 (limited liability)
    and open no further positions afterwards."""
    from src.backtest.spread import PairSignals

    cfg_blown = {
        "backtest": {
            "hedge_ratio_window": 20,
            "zscore_window": 20,
            "entry_z": 2.0,
            "exit_z": 0.0,
            "stop_z": 0.0,  # no stop: the position rides the whole disaster
            "allocation": 1.0,
            "transaction_cost_bps": 0.0,
            "initial_capital": 100_000.0,
            "annualization": 252,
        }
    }
    n = 60
    idx = pd.bdate_range("2020-01-01", periods=n)
    # Hand-crafted signal frame: flat, then a long-spread entry at bar 10,
    # then price_b quadruples at bar 12 while the position is held to the end.
    price_a = np.full(n, 250.0)
    price_b = np.full(n, 100.0)
    price_b[12:] = 1100.0  # short leg explodes -> spread collapses
    z = np.zeros(n)
    z[10] = -2.0  # decision bar: opens the long spread on the next close
    z[11:] = -5.0  # never reverts to 0 -> no target exit, no stop configured

    frame = pd.DataFrame(
        {
            "price_a": price_a,
            "price_b": price_b,
            "alpha": np.zeros(n),
            "beta": np.full(n, 2.0),
            "spread": price_a - 2.0 * price_b,
            "zscore": z,
        },
        index=idx,
    )
    signals = PairSignals(ticker_a="AAA", ticker_b="BBB", frame=frame)
    result = run_backtest(signals, cfg_blown)

    # Loss on the trade: units = 100k / (250 + 2*100) = 222.2 units,
    # adverse move = 2 * (1100 - 100) = 2000 per unit -> -444k, way past 100k.
    assert len(result.trades) == 1
    assert result.trades.iloc[0]["exit_reason"] == "margin_call"
    assert result.summary["blown_up"] is True
    assert (result.equity >= 0).all(), "equity must never go below zero"
    assert result.equity.iloc[-1] == 0.0
    assert result.summary["total_pnl"] == pytest.approx(-cfg_blown["backtest"]["initial_capital"])


def test_stop_loss_exits_at_stop() -> None:
    """A spread that jumps and keeps diverging must exit via the stop."""
    cfg_stop = {
        "backtest": {
            "hedge_ratio_window": 20,
            "zscore_window": 20,
            "entry_z": 1.5,
            "exit_z": 0.0,
            "stop_z": 3.0,
            "allocation": 0.5,
            "transaction_cost_bps": 0.0,
            "initial_capital": 100_000.0,
            "annualization": 252,
        }
    }
    n = 400
    idx = pd.bdate_range("2020-01-01", periods=n)
    rng = np.random.default_rng(1)
    b = 100.0 + np.cumsum(rng.normal(0, 1, n))
    # Mean-reverting noise, then a sudden upward jump: the z-score spikes far
    # past stop_z, so any open short-spread position is stopped out.
    spread = rng.normal(0, 1.0, n)
    spread[250:] += 6.0
    a = 50.0 + 2.0 * b + spread

    signals = build_signals(pd.DataFrame({"AAA": a, "BBB": b}, index=idx), "AAA", "BBB", cfg_stop)
    result = run_backtest(signals, cfg_stop)

    assert not result.trades.empty
    assert "stop" in set(result.trades["exit_reason"])
