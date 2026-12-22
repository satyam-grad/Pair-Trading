"""Rolling hedge-ratio and z-score signal generation for a single pair.

Strict lookahead prevention: every value at time ``t`` (rolling beta,
alpha, spread mean/std, z-score) is computed from a window that ends *at*
``t`` and never touches data after ``t``. No full-sample standardisation
is used anywhere. The engine additionally executes each decision on the
*next* bar's close.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.utils.quant import rolling_hedge_ratio, rolling_zscore

__all__ = ["PairSignals", "build_signals"]


@dataclass(frozen=True)
class PairSignals:
    """Signal frame for one pair.

    Attributes:
        ticker_a: Ticker on the dependent side (long side of the spread).
        ticker_b: Ticker on the independent side.
        frame: DataFrame indexed by date with columns
            ``price_a, price_b, alpha, beta, spread, zscore``.
            Leading warm-up rows (where beta/zscore are NaN) are kept so
            callers can inspect them; drop them before backtesting.
    """

    ticker_a: str
    ticker_b: str
    frame: pd.DataFrame

    @property
    def pair(self) -> tuple[str, str]:
        return (self.ticker_a, self.ticker_b)

    def ready(self) -> pd.DataFrame:
        """Return rows where beta and z-score are both available."""
        return self.frame.dropna(subset=["beta", "zscore"])


def build_signals(prices: pd.DataFrame, ticker_a: str, ticker_b: str, cfg: dict[str, Any]) -> PairSignals:
    """Build the rolling spread and z-score for one pair.

    Args:
        prices: Aligned price DataFrame containing both tickers.
        ticker_a: Dependent asset column (spread = A - alpha - beta * B).
        ticker_b: Independent asset column.
        cfg: Full config dict; ``backtest.hedge_ratio_window`` and
            ``backtest.zscore_window`` control the lookbacks.

    Returns:
        :class:`PairSignals` whose frame is ready for the engine.

    Raises:
        KeyError: If either ticker is missing from ``prices``.
    """
    if ticker_a not in prices.columns or ticker_b not in prices.columns:
        raise KeyError(f"prices must contain {ticker_a!r} and {ticker_b!r}")

    bt = cfg["backtest"]
    window_beta = int(bt["hedge_ratio_window"])
    window_z = int(bt["zscore_window"])

    a = prices[ticker_a].astype(float)
    b = prices[ticker_b].astype(float)

    hb = rolling_hedge_ratio(a, b, window=window_beta)
    spread = (a - hb["alpha"] - hb["beta"] * b).rename("spread")
    zscore = rolling_zscore(spread, window=window_z).rename("zscore")

    frame = pd.DataFrame(
        {
            "price_a": a,
            "price_b": b,
            "alpha": hb["alpha"],
            "beta": hb["beta"],
            "spread": spread,
            "zscore": zscore,
        }
    )
    return PairSignals(ticker_a=ticker_a, ticker_b=ticker_b, frame=frame)
