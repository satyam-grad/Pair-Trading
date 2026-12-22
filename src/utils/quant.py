"""Core statistical routines, deliberately decoupled from execution logic.

Contains:
    * OLS hedge-ratio estimation (closed-form rolling version included).
    * Engle-Granger two-step cointegration test (proper EG p-values).
    * Ornstein-Uhlenbeck / AR(1) half-life of mean reversion.
    * Rolling z-score with lookahead-safe, zero-variance-safe behaviour.

References :

    Spread (log or price space):  s_t = y_t - alpha - beta * x_t
    AR(1) on the spread:         ds_t = theta_bar * s_{t-1} + c + eps_t
    OU half-life:                tau = -ln(2) / lambda,  lambda = -theta_bar
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint as _sm_coint

__all__ = [
    "CointegrationResult",
    "ols_hedge_ratio",
    "rolling_hedge_ratio",
    "rolling_zscore",
    "engle_granger",
    "half_life",
]


@dataclass(frozen=True)
class CointegrationResult:
    """Outcome of an Engle-Granger test on a single pair.

    Attributes:
        pvalue: EG p-value for the null hypothesis "no cointegration".
        adf_stat: Test statistic of the residual-based ADF test.
        critical_values: EG critical values at 1%, 5%, 10%.
        hedge_ratio: OLS slope beta of ``y ~ x``.
        intercept: OLS intercept alpha of ``y ~ x``.
        half_life: OU/AR(1) half-life of the residual spread, in bars.
            ``inf`` when the spread is not mean-reverting (lambda <= 0).
        spread: Residual series ``y - alpha - beta * x``.
    """

    pvalue: float
    adf_stat: float
    critical_values: dict[str, float]
    hedge_ratio: float
    intercept: float
    half_life: float
    spread: pd.Series


def ols_hedge_ratio(y: pd.Series, x: pd.Series) -> tuple[float, float]:
    """Full-sample OLS of ``y`` on ``x`` (research use only).

    Args:
        y: Dependent series (asset A prices).
        x: Independent series (asset B prices).

    Returns:
        ``(alpha, beta)`` where ``y = alpha + beta * x + e``.

    Raises:
        ValueError: If the inputs have differing lengths or are empty.
    """
    if len(y) == 0 or len(y) != len(x):
        raise ValueError(f"ols_hedge_ratio needs equal non-empty inputs, got {len(y)} and {len(x)}")

    X = sm.add_constant(x.to_numpy(dtype=float))
    model = sm.OLS(np.asarray(y.to_numpy(dtype=float), dtype=float), X).fit()
    alpha, beta = float(model.params[0]), float(model.params[1])
    return alpha, beta


def rolling_hedge_ratio(
    y: pd.Series,
    x: pd.Series,
    window: int,
    min_periods: int | None = None,
) -> pd.DataFrame:
    """Rolling OLS hedge ratio using only data up to each timestamp.

    Closed form for the rolling regression of ``y`` on ``x``:

        beta_t  = cov_t(y, x) / var_t(x)
        alpha_t = mean_t(y) - beta_t * mean_t(x)

    All windows end *at* ``t`` (inclusive), so no future information leaks.

    Args:
        y: Dependent series (asset A).
        x: Independent series (asset B).
        window: Rolling window length in bars.
        min_periods: Minimum observations required; defaults to ``window``
            so partial windows do not produce unstable betas.

    Returns:
        DataFrame with columns ``alpha``, ``beta`` indexed like the inputs.
    """
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}")
    min_periods = window if min_periods is None else min_periods

    cov = y.rolling(window, min_periods=min_periods).cov(x)
    var = x.rolling(window, min_periods=min_periods).var()
    beta = cov / var
    alpha = y.rolling(window, min_periods=min_periods).mean() - beta * x.rolling(
        window, min_periods=min_periods
    ).mean()

    return pd.DataFrame({"alpha": alpha, "beta": beta}, index=y.index)


def rolling_zscore(series: pd.Series, window: int, min_periods: int | None = None) -> pd.Series:
    """Rolling z-score of ``series``, using only past and current values.

    ``z_t = (s_t - mean_t) / std_t`` over a window ending at ``t``.
    Where the rolling standard deviation is exactly 0 the z-score is 0.0
    instead of +/-inf (degenerate flat spread).

    Args:
        series: Series to standardize (usually the spread).
        window: Rolling window length in bars.
        min_periods: Minimum observations; defaults to ``window``.

    Returns:
        Z-score series (NaN while the window is still filling).
    """
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}")
    min_periods = window if min_periods is None else min_periods

    mean = series.rolling(window, min_periods=min_periods).mean()
    std = series.rolling(window, min_periods=min_periods).std(ddof=1)
    z = (series - mean) / std
    # Only degenerate (exactly zero variance) windows are forced to 0;
    # warm-up rows keep their NaN so callers can drop them.
    return z.mask(std == 0, 0.0)


def half_life(spread: pd.Series) -> float:
    """OU/AR(1) half-life of mean reversion for a spread series.

    Fits the AR(1)    ``ds_t = c + phi * s_{t-1} + eps_t``
    where ``ds_t = s_t - s_{t-1}``. The OU mean-reversion speed is
    ``lambda = -phi`` and the half-life is ``tau = -ln(2) / lambda``.

    Args:
        spread: Spread series (should already be approximately mean-reverting).

    Returns:
        Half-life in bars. ``float('inf')`` when ``phi >= 0`` (the spread
        does not mean-revert, so no finite half-life exists).
    """
    lag = spread.shift(1)
    delta = spread.diff()
    valid = lag.notna() & delta.notna()
    lag, delta = lag[valid], delta[valid]

    if len(lag) < 3:
        return float("inf")

    X = sm.add_constant(lag.to_numpy(dtype=float))
    model = sm.OLS(delta.to_numpy(dtype=float), X).fit()
    phi = float(model.params[1])

    if not np.isfinite(phi) or phi >= 0:
        return float("inf")

    return float(np.log(2) / -phi)


def engle_granger(y: pd.Series, x: pd.Series) -> CointegrationResult:
    """Engle-Granger two-step cointegration test for one pair.

    Step 1: OLS ``y = alpha + beta * x + e``.
    Step 2: ADF test on residuals ``e_t`` using Engle-Granger critical
    values (``statsmodels.tsa.stattools.coint``), which are the correct
    distribution for residual-based tests (the ordinary ADF table is not).

    Args:
        y: Dependent series (asset A prices).
        x: Independent series (asset B prices).

    Returns:
        :class:`CointegrationResult` including spread, beta and half-life.
    """
    if len(y) != len(x):
        raise ValueError(f"series length mismatch: {len(y)} vs {len(x)}")

    adf_stat, pvalue, crit = _sm_coint(y.to_numpy(dtype=float), x.to_numpy(dtype=float))
    # statsmodels returns the EG critical values as an ndarray (1%, 5%, 10%);
    # older versions returned a dict — accept both.
    if hasattr(crit, "items"):
        critical_values = {str(k): float(v) for k, v in crit.items()}
    else:
        critical_values = dict(zip(("1%", "5%", "10%"), (float(v) for v in crit)))
    alpha, beta = ols_hedge_ratio(y, x)
    spread = y - alpha - beta * x
    spread = spread.rename(f"{y.name}_minus_{x.name}_spread")

    return CointegrationResult(
        pvalue=float(pvalue),
        adf_stat=float(adf_stat),
        critical_values=critical_values,
        hedge_ratio=beta,
        intercept=alpha,
        half_life=half_life(spread),
        spread=spread,
    )
