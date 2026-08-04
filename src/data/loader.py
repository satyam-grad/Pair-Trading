import os
import pandas as pd
import yfinance as yf
import fastparquet

CACHE_DIR = "data/cache"


def _cache_path(ticker: str, start: str, end: str) -> str:
    return os.path.join(CACHE_DIR, f"{ticker}_{start}_{end}.parquet")


def _load_single_ticker(ticker: str, start: str, end: str) -> pd.Series:
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = _cache_path(ticker, start, end)

    if os.path.exists(path):
        series = pd.read_parquet(path)[ticker]
        return series

    data = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if data.empty:
        raise ValueError(f"No data returned for {ticker} in range {start}–{end}")

    series = data["Close"].squeeze("columns").rename(ticker)
    series.to_frame().to_parquet(path)
    return series


def load_prices(
    tickers: list[str],
    start: str,
    end: str,
    fill_method: str = "ffill" or "drop",
) -> pd.DataFrame:
    
    series_list = [_load_single_ticker(t, start, end) for t in tickers]
    df = pd.concat(series_list, axis=1)

    n_missing = df.isna().sum().sum()
    if n_missing > 0:
        print(f"[loader] {n_missing} missing values found across {len(tickers)} tickers")

    if fill_method == "ffill":
        df = df.ffill().dropna() 
    elif fill_method == "drop":
        df = df.dropna()
    else:
        raise ValueError(f"Unknown fill_method: {fill_method}")

    return df


if __name__ == "__main__":
    prices = load_prices(["AAPL", "MSFT", "GOOGL"], "2020-01-01", "2025-01-01")
    print(prices.head())
    print(prices.shape)