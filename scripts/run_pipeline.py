"""Fetch, clean and save the asset tables to data/processed/<TICKER>.parquet.

Usage: python scripts/run_pipeline.py [--refresh] [TICKER ...]
"""

import argparse

import pandas as pd

from cvar import config
from cvar.data.calendar import nyse_sessions
from cvar.data.clean import align_fred, clean_prices
from cvar.data.fetch import fetch_fred, fetch_prices, fetch_series


def print_report(title: str, report: dict) -> None:
    print(f"  {title}")
    for key, value in report.items():
        if isinstance(value, list):
            shown = value if len(value) <= 5 else value[:5] + ["..."]
            value = f"{len(value)} {shown if value else ''}"
        print(f"    {key}: {value}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("tickers", nargs="*", default=config.TICKERS + list(config.SWAPS.values()),
                        help="default: the main tickers and the sensitivity swaps")
    parser.add_argument("--refresh", action="store_true", help="re-download raw data")
    args = parser.parse_args()

    sessions = nyse_sessions(config.START, config.END)
    print(f"NYSE sessions: {len(sessions)} ({sessions[0].date()} to {sessions[-1].date()})")

    macro = {}
    for name, series_id in config.MACRO.items():
        macro[name], report = align_fred(fetch_fred(series_id, args.refresh), sessions,
                                         config.FRED_FFILL_LIMIT)
        print_report(series_id, report)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for ticker in args.tickers:
        print(f"\n{ticker}")
        prices, report = clean_prices(fetch_prices(ticker, args.refresh), sessions)
        print_report("prices", report)
        if ticker in config.KNOWN_ISSUES:
            print(f"  KNOWN ISSUE: {config.KNOWN_ISSUES[ticker]}")

        iv_id = config.IMPLIED_VOL[ticker]
        iv, report = align_fred(fetch_series(iv_id, args.refresh), sessions,
                                config.FRED_FFILL_LIMIT)
        print_report(iv_id, report)

        table = prices.assign(iv=iv, **macro)
        path = config.PROCESSED_DIR / f"{ticker}.parquet"
        table.to_parquet(path)
        print(f"  saved {path.relative_to(config.ROOT)}: {table.shape}")


if __name__ == "__main__":
    pd.set_option("display.width", 120)
    main()
