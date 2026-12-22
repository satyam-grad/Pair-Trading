"""Tests for universe-level pair screening (src/screening/cointegration.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.screening.cointegration import cointegration_test, screen_pairs
from src.utils.quant import CointegrationResult


def test_screen_pairs_flags_cointegrated_pair(cointegrated_prices: pd.DataFrame, cfg: dict) -> None:
    results = screen_pairs(cointegrated_prices, cfg)

    assert not results.empty
    assert set(results.columns) >= {
        "stockA",
        "stockB",
        "pvalue",
        "half_life",
        "tradeable",
        "correlation",
        "observations",
    }

    # AAA/BBB share a trend -> should be the best (lowest p-value) pair.
    top = results.iloc[0]
    assert {top["stockA"], top["stockB"]} == {"AAA", "BBB"}
    assert bool(top["tradeable"]) is True
    assert top["pvalue"] < cfg["screening"]["pvalue_threshold"]
    assert cfg["screening"]["min_half_life_days"] <= top["half_life"] <= cfg["screening"]["max_half_life_days"]


def test_screen_pairs_rejects_random_walk_pair(cointegrated_prices: pd.DataFrame, cfg: dict) -> None:
    results = screen_pairs(cointegrated_prices, cfg)

    # Every pair involving CCC (independent random walk) must fail.
    involving_ccc = results[(results["stockA"] == "CCC") | (results["stockB"] == "CCC")]
    assert len(involving_ccc) == 2
    assert not involving_ccc["tradeable"].any()


def test_screen_pairs_counts_all_combinations(cointegrated_prices: pd.DataFrame, cfg: dict) -> None:
    results = screen_pairs(cointegrated_prices, cfg)
    n = cointegrated_prices.shape[1]
    assert len(results) == n * (n - 1) // 2  # 3 tickers -> 3 pairs

    # Sorted by p-value ascending.
    assert results["pvalue"].is_monotonic_increasing


def test_screen_pairs_respects_min_observations(cointegrated_prices: pd.DataFrame, cfg: dict) -> None:
    # Shrink the frame below screening.min_observations -> nothing survives.
    tiny = cointegrated_prices.iloc[:100]
    results = screen_pairs(tiny, cfg)
    assert results.empty


def test_cointegration_test_returns_consistent_parts(cointegrated_prices: pd.DataFrame) -> None:
    res = cointegration_test(cointegrated_prices["AAA"], cointegrated_prices["BBB"])

    assert 0.0 <= res.pvalue <= 1.0
    assert len(res.spread) == len(cointegrated_prices)
    assert res.spread.mean() == pytest_approx_zero()
    # Hedge ratio must reproduce the OLS fit exactly.
    assert res.spread.equals(
        cointegrated_prices["AAA"] - res.intercept - res.hedge_ratio * cointegrated_prices["BBB"]
    )


def pytest_approx_zero(tol: float = 1e-9):
    class _Approx:
        def __eq__(self, other) -> bool:
            return abs(other) < tol

    return _Approx()


# --------------------------------------------------------------- stability gate
def _with_stability(cfg: dict, **overrides: object) -> dict:
    """Copy of cfg with screening stability knobs overridden."""
    cfg = dict(cfg)
    cfg["screening"] = {**cfg["screening"], **overrides}
    return cfg


def test_stability_column_present_and_gates_pair(
    cointegrated_prices: pd.DataFrame, cfg: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pair cointegrated only in half the sub-windows must be rejected
    even when the full-window test passes."""
    prices = cointegrated_prices[["AAA", "BBB"]]
    n = len(prices)
    chunks = 4
    bounds = np.linspace(0, n, chunks + 1, dtype=int)
    # Start of the 3rd chunk (0-based index 2): from there EG fails.
    fail_start = prices.index[bounds[2]]

    def fake(y: pd.Series, x: pd.Series) -> CointegrationResult:
        full_window = len(y) == n
        p = 0.01 if full_window or y.index[0] < fail_start else 0.5
        return CointegrationResult(
            pvalue=p, adf_stat=-3.0, hedge_ratio=1.0, intercept=0.0,
            half_life=5.0, spread=y - x,
            critical_values={"1%": -3.5, "5%": -3.0, "10%": -2.8},
        )

    monkeypatch.setattr("src.screening.cointegration.engle_granger", fake)

    # Chunks 0,1 pass and chunks 2,3 fail -> stability = 0.5 < 0.75: REJECTED
    # even though the full-window p-value (0.01) passes.
    cfg_loose = _with_stability(
        cfg, stability_chunks=chunks, min_stability=0.75,
        stability_min_observations=100,
    )
    row = screen_pairs(prices, cfg_loose).iloc[0]
    assert row["pvalue"] < cfg_loose["screening"]["pvalue_threshold"]
    assert row["stability"] == pytest.approx(0.5)
    assert bool(row["tradeable"]) is False

    # Relaxing min_stability to 0.5 lets the same pair through.
    cfg_relaxed = _with_stability(cfg_loose, min_stability=0.5)
    row = screen_pairs(prices, cfg_relaxed).iloc[0]
    assert bool(row["tradeable"]) is True


def test_stability_partial_breakdown_can_still_pass(
    cointegrated_prices: pd.DataFrame, cfg: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failing exactly one of four chunks (stability 0.75) still meets a
    0.75 threshold."""
    prices = cointegrated_prices[["AAA", "BBB"]]
    n = len(prices)
    bounds = np.linspace(0, n, 5, dtype=int)
    fail_start = prices.index[bounds[3]]  # only the last chunk fails

    def fake(y: pd.Series, x: pd.Series) -> CointegrationResult:
        p = 0.01 if len(y) == n or y.index[0] < fail_start else 0.5
        return CointegrationResult(
            pvalue=p, adf_stat=-3.0, hedge_ratio=1.0, intercept=0.0,
            half_life=5.0, spread=y - x,
            critical_values={"1%": -3.5, "5%": -3.0, "10%": -2.8},
        )

    monkeypatch.setattr("src.screening.cointegration.engle_granger", fake)

    cfg_stable = _with_stability(
        cfg, stability_chunks=4, min_stability=0.75, stability_min_observations=100
    )
    row = screen_pairs(prices, cfg_stable).iloc[0]
    assert row["stability"] == pytest.approx(0.75)
    assert bool(row["tradeable"]) is True


def test_stability_untested_when_chunks_too_short(
    cointegrated_prices: pd.DataFrame, cfg: dict
) -> None:
    """Chunks below stability_min_observations are skipped; with none
    testable, stability is NaN and does not gate the pair."""
    cfg_short = _with_stability(
        cfg, stability_chunks=4, min_stability=0.75, stability_min_observations=10_000
    )
    row = screen_pairs(cointegrated_prices, cfg_short).iloc[0]
    assert np.isnan(row["stability"])
    # Untested stability must not reject the genuinely cointegrated pair.
    assert bool(row["tradeable"]) is True


def test_stability_disabled_by_zero_chunks(
    cointegrated_prices: pd.DataFrame, cfg: dict
) -> None:
    cfg_off = _with_stability(cfg, stability_chunks=0)
    results = screen_pairs(cointegrated_prices, cfg_off)
    assert results["stability"].isna().all()
    # Tradeability matches the no-stability column behaviour.
    assert bool(results.iloc[0]["tradeable"]) is True


def test_stability_real_data_cointegrated_pair_passes(
    cointegrated_prices: pd.DataFrame, cfg: dict
) -> None:
    """Without mocks: a genuinely stable pair must survive the real
    4-chunk EG stability gate."""
    cfg_on = _with_stability(
        cfg, stability_chunks=4, min_stability=0.75, stability_min_observations=100
    )
    results = screen_pairs(cointegrated_prices[["AAA", "BBB"]], cfg_on)
    row = results.iloc[0]
    assert not np.isnan(row["stability"])
    assert row["stability"] >= 0.75
    assert bool(row["tradeable"]) is True
