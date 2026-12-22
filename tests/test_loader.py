"""Tests for src/data/loader.py using a mocked yfinance (no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import loader


def _fake_download(ticker: str, start: str, end: str, **kwargs) -> pd.DataFrame:
    """Build a yfinance-shaped frame: MultiIndex columns (price, ticker)."""
    idx = pd.bdate_range(start, end)
    n = len(idx)
    rng = np.random.default_rng(abs(hash(ticker)) % (2**32))
    close = 100.0 + np.cumsum(rng.normal(0, 1, n))
    columns = pd.MultiIndex.from_product(
        [["Open", "High", "Low", "Close", "Volume"], [ticker]]
    )
    values = np.column_stack([close, close, close, close, np.full(n, 1e6)])
    return pd.DataFrame(values, index=idx, columns=columns)


def test_load_prices_returns_clean_frame(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(loader.yf, "download", _fake_download)

    prices = loader.load_prices(["AAA", "BBB"], "2020-01-01", "2021-01-01", cache_dir=str(tmp_path))

    assert list(prices.columns) == ["AAA", "BBB"]
    assert prices.index.is_monotonic_increasing
    assert prices.notna().all().all()
    assert len(prices) > 200  # a year of business days


def test_cache_prevents_second_download(monkeypatch, tmp_path) -> None:
    calls: list[str] = []

    def counting_download(ticker: str, *args, **kwargs) -> pd.DataFrame:
        calls.append(ticker)
        return _fake_download(ticker, *args, **kwargs)

    monkeypatch.setattr(loader.yf, "download", counting_download)

    first = loader.load_prices(["AAA"], "2020-01-01", "2021-01-01", cache_dir=str(tmp_path))
    second = loader.load_prices(["AAA"], "2020-01-01", "2021-01-01", cache_dir=str(tmp_path))

    assert calls == ["AAA"], "second load must be served from the parquet cache"
    pd.testing.assert_series_equal(first["AAA"], second["AAA"], check_freq=False)
    assert list(tmp_path.glob("*.parquet")), "cache file should exist"


def test_rejects_duplicate_tickers(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(loader.yf, "download", _fake_download)
    with pytest.raises(ValueError, match="duplicate"):
        loader.load_prices(["AAA", "AAA"], "2020-01-01", "2021-01-01", cache_dir=str(tmp_path))


def test_rejects_empty_ticker_list(tmp_path) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        loader.load_prices([], "2020-01-01", "2021-01-01", cache_dir=str(tmp_path))


def test_rejects_unknown_fill_method(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(loader.yf, "download", _fake_download)
    with pytest.raises(ValueError, match="fill_method"):
        loader.load_prices(
            ["AAA"], "2020-01-01", "2021-01-01", fill_method="spline", cache_dir=str(tmp_path)  # type: ignore[arg-type]
        )


def test_drop_fill_removes_misaligned_rows(monkeypatch, tmp_path) -> None:
    """Two tickers with disjoint calendars -> 'drop' keeps only overlap."""
    base = _fake_download("AAA", "2020-01-01", "2020-06-01")
    other = _fake_download("BBB", "2020-01-01", "2020-06-01")

    # BBB only exists in the second half of the range.
    shifted = other.iloc[len(other) // 2 :].copy()
    shifted.columns = pd.MultiIndex.from_product(
        [["Open", "High", "Low", "Close", "Volume"], ["BBB"]]
    )

    def side_effect(ticker: str, *args, **kwargs) -> pd.DataFrame:
        return base if ticker == "AAA" else shifted

    monkeypatch.setattr(loader.yf, "download", side_effect)

    prices = loader.load_prices(
        ["AAA", "BBB"], "2020-01-01", "2020-06-01", fill_method="drop", cache_dir=str(tmp_path)
    )
    assert prices.notna().all().all()
    assert len(prices) == len(shifted)
