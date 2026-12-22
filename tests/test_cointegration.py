"""Tests for universe-level pair screening (src/screening/cointegration.py)."""

from __future__ import annotations

import pandas as pd

from src.screening.cointegration import cointegration_test, screen_pairs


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
