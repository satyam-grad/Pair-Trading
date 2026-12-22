"""Unit tests for src/utils/quant.py (OLS, half-life, z-score, Engle-Granger)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.utils.quant import (
    engle_granger,
    half_life,
    ols_hedge_ratio,
    rolling_hedge_ratio,
    rolling_zscore,
)


def _series(values: np.ndarray, name: str = "x") -> pd.Series:
    return pd.Series(values, index=pd.bdate_range("2020-01-01", periods=len(values)), name=name)


# --------------------------------------------------------------------------- OLS
def test_ols_recovers_known_hedge_ratio() -> None:
    rng = np.random.default_rng(0)
    x = 100 + np.cumsum(rng.normal(0, 1, 5000))
    y = 3.0 + 1.5 * x + rng.normal(0, 0.01, 5000)  # near-noiseless: beta = 1.5
    alpha, beta = ols_hedge_ratio(_series(y, "A"), _series(x, "B"))

    assert beta == pytest.approx(1.5, abs=0.01)
    assert alpha == pytest.approx(3.0, abs=0.1)


def test_ols_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError):
        ols_hedge_ratio(_series(np.arange(10)), _series(np.arange(9)))


# --------------------------------------------------------------------- half-life
def test_half_life_matches_synthetic_ar1() -> None:
    """OU/AR(1) with rho = 0.95 -> half-life ~= ln2 / -ln(0.95) ~= 13.5 bars."""
    rng = np.random.default_rng(1)
    rho = 0.95
    n = 20_000
    values = np.empty(n)
    values[0] = 0.0
    eps = rng.normal(0, 1.0, n)
    for t in range(1, n):
        values[t] = rho * values[t - 1] + eps[t]

    hl = half_life(_series(values))
    expected = np.log(2) / -np.log(rho)

    assert np.isfinite(hl)
    assert hl == pytest.approx(expected, rel=0.15)


def test_half_life_is_infinite_for_explosive_series() -> None:
    """A series that diverges has no mean reversion -> no finite half-life."""
    values = np.exp(np.arange(300) * 0.1)  # phi > 0 in the AR(1) on deltas
    assert half_life(_series(values)) == float("inf")


def test_half_life_is_infinite_for_too_short_series() -> None:
    assert half_life(_series(np.array([1.0, 2.0]))) == float("inf")


# -------------------------------------------------------------------- z-scores
def test_rolling_zscore_uses_only_past_data() -> None:
    """Truncating the future must not change any earlier z-score (no lookahead)."""
    rng = np.random.default_rng(3)
    s = _series(np.cumsum(rng.normal(0, 1, 400)) + rng.normal(0, 5, 400))

    full = rolling_zscore(s, window=30)
    cut = 250
    truncated = rolling_zscore(s.iloc[:cut], window=30)

    pd.testing.assert_series_equal(full.iloc[:cut], truncated, check_names=False)


def test_rolling_zscore_zero_variance_gives_zero_not_nan() -> None:
    flat = _series(np.full(60, 42.0))
    z = rolling_zscore(flat, window=10)

    assert np.isfinite(z.iloc[9:]).all()
    assert (z.iloc[9:] == 0.0).all()


def test_rolling_zscore_rejects_tiny_window() -> None:
    with pytest.raises(ValueError):
        rolling_zscore(_series(np.arange(10.0)), window=1)


# --------------------------------------------------------- rolling hedge ratio
def test_rolling_hedge_ratio_matches_full_sample_ols_on_window() -> None:
    rng = np.random.default_rng(5)
    x = 100 + np.cumsum(rng.normal(0, 1, 300))
    y = 7.0 + 0.6 * x + rng.normal(0, 0.5, 300)
    ys, xs = _series(y, "A"), _series(x, "B")

    window = 60
    hb = rolling_hedge_ratio(ys, xs, window=window)
    t = 150  # a bar well inside the series

    # Reference: plain OLS over the same trailing window ending at t.
    ref_alpha, ref_beta = ols_hedge_ratio(
        ys.iloc[t - window + 1 : t + 1], xs.iloc[t - window + 1 : t + 1]
    )

    assert hb["beta"].iloc[t] == pytest.approx(ref_beta, rel=1e-9)
    assert hb["alpha"].iloc[t] == pytest.approx(ref_alpha, rel=1e-9)
    assert hb["beta"].iloc[: window - 1].isna().all(), "partial windows must be NaN"


def test_rolling_hedge_ratio_ignores_the_future() -> None:
    rng = np.random.default_rng(6)
    x = 100 + np.cumsum(rng.normal(0, 1, 200))
    y = 2.0 + 1.1 * x + rng.normal(0, 1, 200)
    ys, xs = _series(y, "A"), _series(x, "B")

    full = rolling_hedge_ratio(ys, xs, window=40)
    cut = 120
    trunc = rolling_hedge_ratio(ys.iloc[:cut], xs.iloc[:cut], window=40)

    pd.testing.assert_frame_equal(full.iloc[:cut], trunc, check_names=False)


# ------------------------------------------------------------ Engle-Granger
def test_engle_granger_detects_cointegrated_pair() -> None:
    rng = np.random.default_rng(11)
    n = 1500
    trend = np.cumsum(rng.normal(0.01, 2.0, n))  # dominant common trend

    def ar1(rho: float = 0.9) -> np.ndarray:
        x = np.empty(n)
        x[0] = 0.0
        eps = rng.normal(0, 0.5, n)
        for t in range(1, n):
            x[t] = rho * x[t - 1] + eps[t]
        return x

    a = trend + ar1()  # weak stationary deviations from the common trend
    b = trend + ar1()

    res = engle_granger(_series(a, "A"), _series(b, "B"))

    assert res.pvalue < 0.05
    assert res.spread is not None and len(res.spread) == n
    assert np.isfinite(res.half_life)


def test_engle_granger_rejects_independent_series() -> None:
    rng = np.random.default_rng(12)
    n = 1500
    a = 100 + np.cumsum(rng.normal(0, 1, n))
    b = 50 + np.cumsum(rng.normal(0, 1, n))

    res = engle_granger(_series(a, "A"), _series(b, "B"))

    assert res.pvalue > 0.05


def test_engle_granger_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError):
        engle_granger(_series(np.arange(50.0)), _series(np.arange(40.0)))
