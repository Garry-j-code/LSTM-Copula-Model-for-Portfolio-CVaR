"""Compute and cache out-of-sample forecasts: LSTM feature sets F0-F3 and monthly GARCH.

Each (model, asset) pair runs the walk-forward folds of one period and is saved to
data/cache/forecasts/<period>/<model>/<TICKER>.parquet. Pairs run in parallel and
finished ones are skipped, so an interrupted run can be repeated.

The "test" period (2019 on) must be run once, after the configuration is frozen, and
needs --frozen to say so.

Usage: python scripts/oos_forecasts.py --period selection [--models F0 GARCH] [--workers 8] [TICKER ...]
"""

import argparse
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

from cvar import config
from cvar.evaluation import runs


def work(period: str, model: str, ticker: str, refresh: bool) -> tuple[str, str, float]:
    import torch
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    start = time.time()
    runs.make_forecasts(period, model, ticker, refresh=refresh)
    return model, ticker, time.time() - start


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("tickers", nargs="*",
                        default=config.TICKERS + list(config.SWAPS.values()))
    parser.add_argument("--period", choices=runs.PERIODS, required=True)
    parser.add_argument("--models", nargs="+", default=list(runs.FORECAST_MODELS),
                        choices=runs.FORECAST_MODELS)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--frozen", action="store_true",
                        help="confirm the configuration is frozen (required for the test period)")
    args = parser.parse_args()
    if args.period == "test" and not args.frozen:
        parser.error("the test period is run once, after the configuration is frozen; "
                     "pass --frozen to confirm")

    jobs = [(m, t) for m in args.models for t in args.tickers]
    print(f"{args.period}: {len(jobs)} jobs on {args.workers} workers", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(work, args.period, m, t, args.refresh) for m, t in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            model, ticker, seconds = future.result()
            print(f"[{done}/{len(jobs)}] {model} {ticker} {seconds:.0f}s", flush=True)


if __name__ == "__main__":
    main()
