"""Download raw prices (Yahoo Finance) and series (FRED), cached in data/raw/."""

import os

import pandas as pd
import yfinance as yf
from dotenv import load_dotenv
from fredapi import Fred

from cvar import config


def fetch_prices(ticker: str, refresh: bool = False) -> pd.DataFrame:
    """Daily adjusted OHLCV for one ticker, indexed by date."""
    path = config.RAW_DIR / f"{ticker}.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)

    # yfinance treats `end` as exclusive.
    end = pd.Timestamp(config.END) + pd.Timedelta(days=1)
    df = yf.download(ticker, start=config.START, end=end, auto_adjust=True,
                     progress=False, multi_level_index=False)
    if df.empty:
        raise RuntimeError(f"yfinance returned no data for {ticker}")
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df.columns = df.columns.str.lower()
    df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
    df.index.name = "date"

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df


def fetch_fred(series_id: str, refresh: bool = False) -> pd.Series:
    """One FRED series, indexed by observation date. Holidays come back as NaN."""
    path = config.RAW_DIR / f"{series_id}.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)[series_id]

    load_dotenv(config.ROOT / ".env")
    key = os.environ.get("FRED_API_KEY")
    if not key:
        raise RuntimeError("FRED_API_KEY is not set; add it to .env")
    s = Fred(api_key=key).get_series(series_id, observation_start=config.START,
                                     observation_end=config.END)
    s = s.rename(series_id).astype(float)
    s.index = pd.DatetimeIndex(s.index).normalize()
    s.index.name = "date"

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    s.to_frame().to_parquet(path)
    return s
