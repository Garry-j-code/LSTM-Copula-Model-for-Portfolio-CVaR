"""Run the 13 portfolio VaR/CVaR models of a period and cache their results.

Models: B1 historical simulation, B2 and B3 with a Gaussian or t copula, and the LSTM
feature sets F0-F3 with both copulas. Needs the cached forecasts from
scripts/oos_forecasts.py. The "test" period needs --frozen.

Usage: python scripts/portfolio_risk.py --period selection [--portfolio main|swap] [--workers 8]
"""

import argparse
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

from cvar import config
from cvar.evaluation import runs


def portfolio_tickers(portfolio: str) -> list[str]:
    """The ten ETFs, or with the sensitivity swaps (DBC for USO) applied."""
    if portfolio == "main":
        return list(config.TICKERS)
    return [config.SWAPS.get(t, t) for t in config.TICKERS]


def work(period: str, portfolio: str, model: str) -> tuple[str, float]:
    import torch
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    start = time.time()
    tickers = portfolio_tickers(portfolio)
    periods = ["selection"] if period == "selection" else ["selection", "test"]
    returns = runs.load_returns(tickers)
    forecasts = {m: runs.load_forecasts(m, tickers, periods) for m in runs.FORECAST_MODELS}
    dates = runs.risk_dates(period, forecasts["F0"])
    risk = runs.run_model(model, returns, dates, forecasts)
    runs.save_risk(runs.risk_path(period, portfolio, model), risk)
    return model, time.time() - start


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--period", choices=runs.PERIODS, required=True)
    parser.add_argument("--portfolio", choices=["main", "swap"], default="main")
    parser.add_argument("--models", nargs="+", default=runs.MODELS, choices=runs.MODELS)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--frozen", action="store_true")
    args = parser.parse_args()
    if args.period == "test" and not args.frozen:
        parser.error("the test period is run once, after the configuration is frozen; "
                     "pass --frozen to confirm")

    print(f"{args.period}/{args.portfolio}: {len(args.models)} models "
          f"on {portfolio_tickers(args.portfolio)}", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(work, args.period, args.portfolio, m) for m in args.models]
        for done, future in enumerate(as_completed(futures), 1):
            model, seconds = future.result()
            print(f"[{done}/{len(args.models)}] {model} {seconds:.0f}s", flush=True)


if __name__ == "__main__":
    main()
