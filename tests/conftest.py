"""Shared pytest fixtures: a small config dict and synthetic price series."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def cfg() -> dict:
    """Minimal but complete config dict matching config.yaml's shape."""
    return {
        "data": {
            "start": "2020-01-01",
            "end": "2025-01-01",
            "fill_method": "ffill",
            "cache_dir": "data/cache",
        },
        "universe": ["AAA", "BBB", "CCC"],
        "screening": {
            "pvalue_threshold": 0.05,
            "adf_alpha": 0.05,
            "min_half_life_days": 1.0,
            "max_half_life_days": 20.0,
            "min_observations": 252,
            "top_n_pairs": 5,
            "stability_chunks": 0,        # disabled unless a test opts in
            "stability_pvalue": 0.10,
            "min_stability": 0.75,
            "stability_min_observations": 100,
        },
        "backtest": {
            "hedge_ratio_window": 20,
            "zscore_window": 20,
            "entry_z": 2.0,
            "exit_z": 0.0,
            "stop_z": 0.0,
            "allocation": 0.5,
            "transaction_cost_bps": 5.0,
            "initial_capital": 100_000.0,
            "annualization": 252,
        },
        "walkforward": {
            "mode": "expanding",
            "train_bars": 300,
            "test_bars": 200,
            "step_bars": 200,
            "min_test_bars": 100,
            "persistence_min": 0,         # disabled unless a test opts in
            "persistence_window": 3,
        },
        "output": {"dir": "outputs", "plots": False, "top_n_plots": 2},
    }


def _dates(n: int) -> pd.DatetimeIndex:
    return pd.bdate_range("2020-01-01", periods=n)


def _ar1(n: int, rho: float, rng: np.random.Generator, sd: float) -> np.ndarray:
    """Stationary AR(1) noise (|rho| < 1) — the building block of cointegration."""
    x = np.empty(n)
    x[0] = 0.0
    eps = rng.normal(0.0, sd, n)
    for t in range(1, n):
        x[t] = rho * x[t - 1] + eps[t]
    return x


@pytest.fixture
def cointegrated_prices() -> pd.DataFrame:
    """Three tickers: AAA/BBB cointegrated (shared trend + stationary noise),
    CCC an unrelated random walk."""
    rng = np.random.default_rng(42)
    n = 1200
    # A dominant common trend plus *weak* stationary deviations is the classic
    # cointegrated setup (trend variance must dwarf the noise variance).
    trend = np.cumsum(rng.normal(0.01, 2.0, n)) + 100.0
    aaa = trend + _ar1(n, 0.9, rng, sd=0.5)
    bbb = trend + _ar1(n, 0.9, rng, sd=0.5)
    ccc = np.cumsum(rng.normal(0.01, 2.0, n)) + 50.0  # independent random walk

    return pd.DataFrame(
        {"AAA": aaa, "BBB": bbb, "CCC": ccc}, index=_dates(n)
    )


@pytest.fixture
def mean_reverting_pair() -> pd.DataFrame:
    """Pair whose spread is strongly mean-reverting (tradeable by construction).

    BBB follows a random walk; AAA = 50 + 2 * BBB + OU noise with fast
    reversion, so z-score entries should fire repeatedly.
    """
    rng = np.random.default_rng(7)
    n = 1500
    b = 100.0 + np.cumsum(rng.normal(0.0, 1.0, n))

    # OU noise: x_t = 0.85 * x_{t-1} + eps  (half-life ~ 4 bars)
    noise = np.empty(n)
    noise[0] = 0.0
    eps = rng.normal(0, 2.0, n)
    for t in range(1, n):
        noise[t] = 0.85 * noise[t - 1] + eps[t]

    a = 50.0 + 2.0 * b + noise
    return pd.DataFrame({"AAA": a, "BBB": b}, index=_dates(n))
