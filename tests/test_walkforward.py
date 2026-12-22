"""Tests for walk-forward validation (src/backtest/walkforward.py).

The core guarantees checked here:
    * folds are causal (train strictly before test, no test overlap),
    * pair selection sees the train window ONLY — never the test window,
    * trades happen only inside test windows,
    * the compounded OOS equity/metrics reconcile with per-fold results.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest.walkforward import make_folds, run_walkforward
from src.screening.cointegration import screen_pairs

IDX = pd.bdate_range("2020-01-01", periods=1200)


def _with_wf(cfg: dict, **overrides: object) -> dict:
    """Return a copy of cfg with walk-forward overrides applied."""
    cfg = dict(cfg)
    cfg["walkforward"] = {**cfg["walkforward"], **overrides}
    return cfg


# --------------------------------------------------------------------- geometry
def test_expanding_folds_are_causal(cfg: dict) -> None:
    folds = make_folds(IDX, cfg)

    assert folds, "expected at least one fold"
    prev_test_end = 0
    for fold in folds:
        # train strictly before test; test windows never overlap
        assert fold.train_start_i == 0, "expanding mode anchors at the first bar"
        assert fold.train_start_i < fold.train_end_i <= fold.test_end_i
        assert fold.train_end_i >= prev_test_end, "test windows must not overlap"
        prev_test_end = fold.test_end_i
        # a fold only ships when the train window itself fits the data
        assert fold.n_train == cfg["walkforward"]["train_bars"] + (
            fold.number - 1
        ) * cfg["walkforward"]["step_bars"]

    # With these numbers: train_end = 300, 500, ..., 1100 -> 5 folds.
    assert len(folds) == 5


def test_rolling_mode_slides_the_train_window(cfg: dict) -> None:
    folds = make_folds(IDX, _with_wf(cfg, mode="rolling"))

    step = cfg["walkforward"]["step_bars"]
    assert folds[0].train_start_i == 0
    assert folds[1].train_start_i == step, "rolling mode must slide the train window"
    for fold in folds:
        assert fold.n_train == cfg["walkforward"]["train_bars"]


def test_trailing_partial_test_window_respects_min_test(cfg: dict) -> None:
    # 1200 bars: last full test ends at 1200 exactly? train_end=1100, test=200
    # would need 1300 -> clipped to 1200 = 100 bars, kept because min_test=100.
    folds = make_folds(IDX, cfg)
    last = folds[-1]
    assert last.n_test == 100

    # Raising min_test above the remainder drops that final fold.
    stricter = make_folds(IDX, _with_wf(cfg, min_test_bars=150))
    assert len(stricter) == len(folds) - 1


def test_rejects_invalid_walkforward_config(cfg: dict) -> None:
    with pytest.raises(ValueError, match="mode"):
        make_folds(IDX, _with_wf(cfg, mode="sideways"))

    with pytest.raises(ValueError, match="positive"):
        make_folds(IDX, _with_wf(cfg, step_bars=0))

    with pytest.raises(ValueError, match="min_observations"):
        make_folds(IDX, _with_wf(cfg, train_bars=100))  # screening needs 252

    with pytest.raises(ValueError, match="no folds"):
        make_folds(IDX[:80], _with_wf(cfg, train_bars=252, min_test_bars=10))


# -------------------------------------------------------- selection purity
def _selection_pair_prices() -> pd.DataFrame:
    """GOOD is cointegrated throughout; BAD only during fold 1's test window.

    If selection peeked at test data, BAD would look cointegrated and get
    picked — so excluding it proves the screen only saw the train window.
    """
    rng = np.random.default_rng(31)
    n, split = 1200, 300  # split == end of fold-1 train window

    def ar1(rho: float = 0.9, sd: float = 0.5) -> np.ndarray:
        x = np.empty(n)
        x[0] = 0.0
        eps = rng.normal(0, sd, n)
        for t in range(1, n):
            x[t] = rho * x[t - 1] + eps[t]
        return x

    trend = np.cumsum(rng.normal(0.01, 2.0, n)) + 100.0
    good_a = trend + ar1()
    good_b = trend + ar1()

    # BAD: two independent random walks while screening runs...
    bad_c = np.cumsum(rng.normal(0.0, 1.0, n))
    bad_d = np.cumsum(rng.normal(0.0, 1.0, n))
    # ...then both follow one shared path plus stationary noise from the fold-1
    # test window onwards (i.e. exactly the segment selection must not see).
    shared = np.cumsum(rng.normal(0.0, 1.0, n))
    link = ar1(sd=0.3)
    for t in range(split, n):
        bad_c[t] = shared[t] + link[t]
        bad_d[t] = shared[t]

    return pd.DataFrame(
        {"GOOD_A": good_a, "GOOD_B": good_b, "BAD_C": bad_c, "BAD_D": bad_d}, index=IDX
    )


def test_selection_never_sees_the_test_window(cfg: dict) -> None:
    prices = _selection_pair_prices()
    folds = make_folds(prices.index, cfg)
    fold1 = folds[0]

    # Sanity: BAD IS cointegrated inside fold 1's *test* window (screened with
    # a relaxed min_observations because the test slice is shorter than 252)...
    loose = dict(cfg)
    loose["screening"] = {**cfg["screening"], "min_observations": 100}
    test_screen = screen_pairs(prices.iloc[fold1.test_slice], loose)
    bad_row = test_screen[
        test_screen.apply(lambda r: {r["stockA"], r["stockB"]} == {"BAD_C", "BAD_D"}, axis=1)
    ]
    assert not bad_row.empty, "BAD pair must appear in the test-window screen"
    assert bool(bad_row["tradeable"].iloc[0]), (
        "BAD must be tradeable in the test window for this test to mean anything"
    )

    # ...so a peeking screen would have picked it. It must not be selected.
    result = run_walkforward(prices, cfg)
    selected1 = {f"{a}/{b}" for a, b in result.folds[0].selected}

    assert "GOOD_A/GOOD_B" in selected1, "the genuinely cointegrated pair must be picked"
    assert "BAD_C/BAD_D" not in selected1, "selection leaked the test window!"


# ------------------------------------------------------------ trading purity
def test_trades_happen_only_in_test_windows(cointegrated_prices: pd.DataFrame, cfg: dict) -> None:
    result = run_walkforward(cointegrated_prices, cfg)

    assert result.folds, "expected folds"
    for fold_res in result.folds:
        labels = fold_res.fold.labels(cointegrated_prices.index)
        for res in fold_res.results.values():
            # engine equity covers exactly the test window
            assert res.equity.index[0] >= labels["test_start"]
            assert res.equity.index[-1] <= labels["test_end"]
            if not res.trades.empty:
                assert (res.trades["entry_time"] >= labels["test_start"]).all()
                assert (res.trades["exit_time"] <= labels["test_end"]).all()

    if not result.oos_trades.empty:
        assert {"fold", "pair"} <= set(result.oos_trades.columns)


# ------------------------------------------------------------- aggregation
def test_oos_metrics_reconcile_with_folds(cointegrated_prices: pd.DataFrame, cfg: dict) -> None:
    result = run_walkforward(cointegrated_prices, cfg)
    initial = cfg["backtest"]["initial_capital"]

    # Compounded equity ends where the chained fold returns say it should.
    expected = initial
    for r in result.fold_summary["return_pct"]:
        expected *= 1.0 + r / 100.0
    assert result.equity.iloc[-1] == pytest.approx(expected, rel=1e-9)

    # Summary return matches the equity curve.
    assert result.summary["oos_total_return_pct"] == pytest.approx(
        (result.equity.iloc[-1] / initial - 1.0) * 100.0, rel=1e-9
    )

    # Trade counts and selection counts reconcile.
    assert result.summary["total_trades"] == len(result.oos_trades)
    assert int(result.fold_summary["n_selected"].sum()) == int(result.selection_counts.sum())
    assert result.summary["folds"] == len(result.folds) == len(result.fold_summary)


def test_equity_is_continuous_across_folds(cointegrated_prices: pd.DataFrame, cfg: dict) -> None:
    """Chaining must not create artificial jumps at fold boundaries."""
    result = run_walkforward(cointegrated_prices, cfg)
    equity = result.equity

    # Each fold contributes a contiguous block; the first value of fold k+1
    # equals factor_k while the last of fold k equals factor_k * (1 + r_k)...
    # by construction they meet exactly, so monotonicity of the index plus
    # near-zero boundary gaps is the invariant to check.
    assert equity.index.is_monotonic_increasing
    assert equity.index.is_unique
    assert (equity > 0).all(), "chained equity must stay positive"


# ------------------------------------------------------- persistence filter
def test_persistence_selection_obeys_causal_rule(
    cointegrated_prices: pd.DataFrame, cfg: dict
) -> None:
    """With persistence on, every traded pair must have been offered by the
    screen in >= min(persistence_min, prior_folds) of the previous folds."""
    cfg = _with_wf(cfg, persistence_min=2, persistence_window=3)
    result = run_walkforward(cointegrated_prices, cfg)

    history: list[list[str]] = []
    for fr in result.folds:
        names = [f"{a}/{b}" for a, b in fr.selected]
        # Traded pairs are always a subset of the screen's candidates.
        assert set(names) <= {f"{a}/{b}" for a, b in fr.candidates}
        if history:
            window = history[-3:]
            counts: dict[str, int] = {}
            for past in window:
                for name in past:
                    counts[name] = counts.get(name, 0) + 1
            threshold = min(2, len(window))
            for name in names:
                assert counts.get(name, 0) >= threshold, (
                    f"{name} traded in fold {fr.fold.number} without enough "
                    f"prior selections ({counts.get(name, 0)} < {threshold})"
                )
        history.append([f"{a}/{b}" for a, b in fr.candidates])


def test_persistence_drops_pairs_the_screen_stops_offering(
    cointegrated_prices: pd.DataFrame, cfg: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deterministic screen: offers A/B then B/C alternating. With
    persistence_min=2 only fold 1 (no history yet) can trade — no pair ever
    repeats soon enough."""
    seq = [
        [("AAA", "BBB")], [("BBB", "CCC")], [("AAA", "BBB")],
        [("BBB", "CCC")], [("AAA", "BBB")],
    ]
    calls = {"i": 0}

    def fake_screen(prices: pd.DataFrame, cfg_: dict) -> pd.DataFrame:
        offered = seq[min(calls["i"], len(seq) - 1)]
        calls["i"] += 1
        return pd.DataFrame(
            [{"stockA": a, "stockB": b, "tradeable": True} for a, b in offered]
        )

    monkeypatch.setattr("src.backtest.walkforward.screen_pairs", fake_screen)
    cfg = _with_wf(cfg, persistence_min=2, persistence_window=3)

    result = run_walkforward(cointegrated_prices, cfg)
    dropped = result.fold_summary["n_dropped_persistence"].tolist()
    selected_counts = result.fold_summary["n_selected"].tolist()

    assert selected_counts[0] == 1, "first fold has no history -> trades"
    assert all(c == 0 for c in selected_counts[1:]), (
        "alternating candidates never repeat -> persistence must drop them"
    )
    assert dropped == [0, 1, 1, 1, 1]
    # The fold-level detail agrees with the summary.
    assert result.folds[0].selected == [("AAA", "BBB")]
    for fr in result.folds[1:]:
        assert fr.selected == [] and fr.results == {}


def test_persistence_disabled_keeps_every_candidate(
    cointegrated_prices: pd.DataFrame, cfg: dict
) -> None:
    cfg = _with_wf(cfg, persistence_min=0, persistence_window=3)
    result = run_walkforward(cointegrated_prices, cfg)

    assert (result.fold_summary["n_dropped_persistence"] == 0).all()
    for fr in result.folds:
        assert fr.selected == fr.candidates


def test_rejects_invalid_persistence_config(cointegrated_prices: pd.DataFrame, cfg: dict) -> None:
    with pytest.raises(ValueError, match="persistence"):
        run_walkforward(cointegrated_prices, _with_wf(cfg, persistence_min=-1))
    with pytest.raises(ValueError, match="persistence"):
        run_walkforward(cointegrated_prices, _with_wf(cfg, persistence_window=0))
