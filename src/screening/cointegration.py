"""Pair screening: Engle-Granger cointegration matrix and half-life filtering.

Thin wrappers around :mod:`src.utils.quant` plus the universe-level screen.
All thresholds come from ``config.yaml`` — nothing is hardcoded here.
"""

from __future__ import annotations

import itertools
import logging
from typing import Any

import numpy as np
import pandas as pd

from src.utils.quant import (
    CointegrationResult,
    engle_granger,
    half_life,
    rolling_zscore,
)

logger = logging.getLogger(__name__)

__all__ = [
    "adfuller_test",
    "cointegration_test",
    "z_score",
    "half_life",
    "screen_pairs",
]


def adfuller_test(series: pd.Series) -> None:
    """Print a plain Augmented Dickey-Fuller stationarity check (EDA helper).

    Note: for *residual* spreads prefer :func:`cointegration_test`, which
    uses the correct Engle-Granger critical values.

    Args:
        series: Series to test for a unit root.
    """
    from statsmodels.tsa.stattools import adfuller

    result = adfuller(series.dropna(), autolag="AIC")
    print(f"ADF statistic : {result[0]:.4f}")
    print(f"p-value : {result[1]:.4f}")
    print(f"critical-value : {result[4]['5%']:.4f}")
    verdict = "likely Stationary" if result[1] < 0.05 else "likely Non-Stationary"
    print(f"Series is {verdict}")


def cointegration_test(stockA: pd.Series, stockB: pd.Series) -> CointegrationResult:
    """Engle-Granger two-step test for a single (A, B) pair.

    Args:
        stockA: Price series of the dependent asset.
        stockB: Price series of the independent asset.

    Returns:
        :class:`CointegrationResult` with p-value, hedge ratio, spread and
        half-life.
    """
    return engle_granger(stockA, stockB)


def z_score(spread: pd.Series, window: int = 60) -> pd.Series:
    """Rolling z-score of the spread (wrapper over :func:`src.utils.quant.rolling_zscore`)."""
    return rolling_zscore(spread, window)


def _stability(pair: pd.DataFrame, a: str, b: str, cfg: dict[str, Any]) -> float:
    """Fraction of contiguous sub-windows in which the pair stays cointegrated.

    Splits the pair's rows into ``screening.stability_chunks`` equal,
    contiguous chunks and runs Engle-Granger on each, counting chunks with
    p-value below ``screening.stability_pvalue`` (relaxed vs the full-window
    threshold — sub-samples have less statistical power). Chunks shorter than
    ``screening.stability_min_observations`` are skipped (too noisy to test);
    if no chunk is testable the stability is ``NaN`` (untested).

    Args:
        pair: Two-column price frame for the pair (already aligned).
        a: Dependent column name.
        b: Independent column name.
        cfg: Full config dict; ``screening`` section supplies the knobs.

    Returns:
        Stability in ``[0, 1]``, or ``NaN`` when no chunk was testable.
        A chunk that raises counts as a failure (conservative).
    """
    scr = cfg["screening"]
    chunks = int(scr["stability_chunks"])
    min_obs = int(scr["stability_min_observations"])
    chunk_p_thr = float(scr["stability_pvalue"])
    if chunks <= 1:
        return float("nan")

    bounds = np.linspace(0, len(pair), chunks + 1, dtype=int)
    passed = testable = 0
    for i in range(chunks):
        seg = pair.iloc[bounds[i] : bounds[i + 1]]
        if len(seg) < min_obs:
            continue
        testable += 1
        try:
            res = engle_granger(seg[a], seg[b])
        except Exception:  # pragma: no cover - defensive: degenerate inputs
            logger.warning("Stability chunk %d failed for %s/%s", i, a, b, exc_info=True)
            continue
        if res.pvalue < chunk_p_thr:
            passed += 1

    if testable == 0:
        return float("nan")
    return passed / testable


def screen_pairs(prices: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Run the Engle-Granger test over every unique pair in the universe.

    For n tickers this evaluates ``n * (n - 1) / 2`` pairs. Each pair is
    rejected early when it has fewer than ``screening.min_observations``
    overlapping rows. Pairs are flagged ``tradeable`` only when the EG
    p-value passes ``screening.pvalue_threshold``, the spread half-life falls
    inside ``[min_half_life_days, max_half_life_days]``, **and** the pair
    passes ``screening.min_stability`` of the ``screening.stability_chunks``
    contiguous sub-windows at p < ``screening.stability_pvalue``
    (sub-window stability — see :func:`_stability`).

    Args:
        prices: Aligned price DataFrame (no NaNs), one column per ticker.
        cfg: Full config dict; ``screening`` section supplies thresholds.

    Returns:
        DataFrame sorted by p-value with columns:
        ``stockA, stockB, pvalue, adf_stat, hedge_ratio, intercept,
        half_life, correlation, observations, stability, tradeable``.
        ``stability`` is the sub-window pass fraction (``NaN`` = untested).
    """
    scr = cfg["screening"]
    p_thr = float(scr["pvalue_threshold"])
    hl_min = float(scr["min_half_life_days"])
    hl_max = float(scr["max_half_life_days"])
    min_obs = int(scr["min_observations"])
    min_stability = float(scr["min_stability"])

    rows: list[dict[str, Any]] = []
    pairs = list(itertools.combinations(prices.columns, 2))
    logger.info("Screening %d pairs from %d tickers", len(pairs), prices.shape[1])

    for a, b in pairs:
        pair = prices[[a, b]].dropna()
        if len(pair) < min_obs:
            logger.debug("Skipping %s/%s: only %d observations", a, b, len(pair))
            continue

        try:
            res: CointegrationResult = engle_granger(pair[a], pair[b])
        except Exception:  # pragma: no cover - defensive: degenerate inputs
            logger.warning("Test failed for %s/%s", a, b, exc_info=True)
            continue

        stability = _stability(pair, a, b, cfg)
        # NaN = untested (chunks too short) -> does not gate the pair.
        stable_ok = bool(np.isnan(stability) or stability >= min_stability)

        rows.append(
            {
                "stockA": a,
                "stockB": b,
                "pvalue": res.pvalue,
                "adf_stat": res.adf_stat,
                "hedge_ratio": res.hedge_ratio,
                "intercept": res.intercept,
                "half_life": res.half_life,
                "correlation": float(pair[a].corr(pair[b])),
                "observations": len(pair),
                "stability": stability,
                "tradeable": bool(
                    res.pvalue < p_thr
                    and hl_min <= res.half_life <= hl_max
                    and stable_ok
                ),
            }
        )

    results = pd.DataFrame(rows)
    if results.empty:
        logger.warning("No pairs screened — check universe/dates in config.yaml")
        return results

    return results.sort_values("pvalue").reset_index(drop=True)


if __name__ == "__main__":
    from src.data.loader import load_prices
    from src.utils.config import load_config

    config = load_config()
    data_cfg = config["data"]

    tickers = ["KO", "PEP"]
    prices = load_prices(
        tickers, data_cfg["start"], data_cfg["end"], fill_method=data_cfg["fill_method"]
    )

    result = cointegration_test(prices[tickers[0]], prices[tickers[1]])
    print(result)

    if result.pvalue > config["screening"]["pvalue_threshold"]:
        print(f"{tickers[0]}/{tickers[1]}: not cointegrated (test failed)")
    else:
        print(f"half life of mean reversion: {result.half_life:.1f} days")
        window = config["backtest"]["zscore_window"]
        print(f"Z-score tail:\n{z_score(result.spread, window).tail(10)}")

    # Full-universe screen demo
    universe = config["universe"]
    all_prices = load_prices(
        universe, data_cfg["start"], data_cfg["end"], fill_method=data_cfg["fill_method"]
    )
    table = screen_pairs(all_prices, config)
    print(table.head(10).to_string())
    print(f"\n{int(table['tradeable'].sum())} tradeable pairs of {len(table)} screened")
