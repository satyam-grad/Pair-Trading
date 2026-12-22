"""Data fetching and local caching. Strictly loads data, returns clean frames."""

from __future__ import annotations

import logging
import os
from typing import Literal

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

CACHE_DIR = "data/cache"
FillMethod = Literal["ffill", "drop"]


def _cache_path(ticker: str, start: str, end: str, cache_dir: str = CACHE_DIR) -> str:
    return os.path.join(cache_dir, f"{ticker}_{start}_{end}.parquet")


def _load_single_ticker(ticker: str, start: str, end: str, cache_dir: str = CACHE_DIR) -> pd.Series:
    """Return one ticker's adjusted close series, downloading only on a cache miss."""
    os.makedirs(cache_dir, exist_ok=True)
    path = _cache_path(ticker, start, end, cache_dir)

    if os.path.exists(path):
        series = pd.read_parquet(path)[ticker]
        # Integrity guard: a bad parquet round-trip (e.g. datetime unit
        # mismatch) shows up as duplicate/non-monotonic dates — refetch.
        if series.index.has_duplicates or not series.index.is_monotonic_increasing:
            logger.warning("Corrupt cache for %s, re-downloading (%s)", ticker, path)
            series = None
    else:
        series = None

    if series is None:
        data = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
        if data.empty:
            raise ValueError(f"No data returned for {ticker} in range {start}–{end}")

        series = data["Close"].squeeze("columns").rename(ticker)
        series.to_frame().to_parquet(path)

    # Parquet round-trips name the index "index" while fresh downloads may
    # say "Date" — normalise so cache hits are identical to fresh loads.
    series.index.name = None
    return series


def load_prices(
    tickers: list[str],
    start: str,
    end: str,
    fill_method: FillMethod = "ffill",
    cache_dir: str = CACHE_DIR,
) -> pd.DataFrame:
    """Load adjusted close prices for several tickers into one aligned DataFrame.

    Args:
        tickers: Ticker symbols to load (must be unique and non-empty).
        start: Inclusive start date, ``YYYY-MM-DD``.
        end: Exclusive end date, ``YYYY-MM-DD``.
        fill_method: ``"ffill"`` forward-fills missing sessions then drops
            remaining NaNs; ``"drop"`` drops any row with a missing value.
        cache_dir: Directory holding per-ticker parquet caches.

    Returns:
        DataFrame of prices indexed by date with one column per ticker,
        containing no missing values.

    Raises:
        ValueError: On empty/duplicated tickers, unknown ``fill_method``,
            or when a ticker returns no data.
    """
    if not tickers:
        raise ValueError("tickers must be a non-empty list")
    if len(set(tickers)) != len(tickers):
        raise ValueError(f"duplicate tickers in request: {tickers}")

    series_list = [_load_single_ticker(t, start, end, cache_dir) for t in tickers]
    df = pd.concat(series_list, axis=1)[tickers]

    n_missing = int(df.isna().sum().sum())
    if n_missing > 0:
        logger.warning(
            "%d missing values across %d tickers (%s–%s)", n_missing, len(tickers), start, end
        )

    if fill_method == "ffill":
        df = df.ffill().dropna()
    elif fill_method == "drop":
        df = df.dropna()
    else:
        raise ValueError(f"Unknown fill_method: {fill_method}")

    return df


if __name__ == "__main__":
    prices = load_prices(["KO", "PEP"], "2020-01-01", "2025-01-01")
    print(prices.head())
    print(prices.shape)
