"""Sanity check: the reference paper's setup (2013-2023, one 80/20 split, no refits).

Per asset, one F0 LSTM and one GARCH(1,1)-skewed-t are fit once. A t copula is fit once
on their in-sample PITs and used for the whole test sample, as in the paper. Historical
simulation (500-day window) is the comparison that needs no model. Supplementary: it runs
after the main test period and nothing in the main study depends on it.

Writes docs/results/paper_setup/. Usage: python scripts/paper_setup.py [--workers 9]
"""

import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from cvar import config
from cvar.evaluation import paper_setup, runs, scoring
from cvar.evaluation.metrics import dm_test
from cvar.models.benchmarks import historical_simulation
from cvar.models.copula import Forecasts, static_risk
from cvar.models.train import TrainConfig
from cvar.report import md_table, provenance, results_dir, write_page


def work(ticker: str) -> str:
    import torch
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    table = pd.read_parquet(config.PROCESSED_DIR / f"{ticker}.parquet")
    split = paper_setup.paper_split(table.index)
    lstm = paper_setup.lstm_paper_forecasts(table, split, TrainConfig())
    garch = paper_setup.garch_paper_forecasts(table, split, lstm.index)
    for name, frame in (("LSTM", lstm), ("GARCH", garch)):
        path = config.CACHE_DIR / "paper" / name / f"{ticker}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path)
    return ticker


def flat(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.index = pd.Index([", ".join(map(str, i)) for i in df.index], name=" ".join(df.index.names))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    tickers = list(config.TICKERS)

    todo = [t for t in tickers if args.refresh or
            not (config.CACHE_DIR / "paper" / "LSTM" / f"{t}.parquet").exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        for ticker in pool.map(work, todo):
            print("fit", ticker, flush=True)

    load = lambda name: Forecasts.from_assets(                                    # noqa: E731
        {t: pd.read_parquet(config.CACHE_DIR / "paper" / name / f"{t}.parquet") for t in tickers})
    fc = {"LSTM": load("LSTM"), "GARCH": load("GARCH")}
    index = pd.read_parquet(config.PROCESSED_DIR / f"{tickers[0]}.parquet").index
    split = paper_setup.paper_split(index)
    returns = runs.load_returns(tickers).loc[config.PAPER_START:config.PAPER_END]
    days = fc["LSTM"].sigma.index
    fit_dates, dates = days[days <= split.stop_end], days[days >= split.test_start]

    risks = {"B1": historical_simulation(returns, dates, keep_draws=True)}
    for name, label in (("LSTM", "F0 LSTM + static t copula (paper)"),
                        ("GARCH", "GARCH + static t copula")):
        risks[label] = static_risk(returns, dates, "t", fc[name], fit_dates, keep_draws=True)
    names = list(risks)

    backtests = scoring.backtest_table(risks)
    pairs = [(names[1], names[2]), (names[1], "B1"), (names[2], "B1")]
    comparisons = scoring.fz0_comparisons(risks, pairs)

    daily = {m: scoring.marginal_daily(returns, fc[m], dates) for m in ("LSTM", "GARCH")}
    nll = pd.DataFrame({m: d["nll"].mean() for m, d in daily.items()})
    nll["LSTM - GARCH"] = nll["LSTM"] - nll["GARCH"]
    nll.loc["all assets"] = [daily[m]["nll"].mean(axis=1).mean() for m in ("LSTM", "GARCH")] + [None]
    diff, t = dm_test(daily["LSTM"]["nll"].mean(axis=1).to_numpy(),
                      daily["GARCH"]["nll"].mean(axis=1).to_numpy())
    nll.loc["all assets", "LSTM - GARCH"] = diff
    nll.index.name = "asset"

    settings = pd.DataFrame({"value": {
        "sample": f"{config.PAPER_START} to {config.PAPER_END}, 80/20 chronological",
        "LSTM trained to": str(split.train_end.date()), "LSTM early-stopped on to": str(split.stop_end.date()),
        "test sample": f"{dates[0].date()} to {dates[-1].date()} ({len(dates)} days)",
        "copula": "t, fit once on in-sample PITs", "joint draws per day": config.N_SIM,
    }}).rename_axis("setting")

    outdir = results_dir("paper_setup")
    page = f"""# Sanity check: the reference paper's setup

{provenance()}

The reference paper uses 2013-2023 with one chronological 80/20 split, an LSTM per asset
and a t copula fit once. This reruns that design with our F0 LSTM, on the same ten-ETF
equal-weight portfolio and the same backtests. It is **supplementary**: it was run after the
main test period and nothing in the main study depends on it. Unlike the main study there are
no yearly refits and no rolling copula.

Choices the paper does not specify, and ours: the LSTM trains on the first 90% of the
training sample and early-stops on the last 10%; the copula is fit on the in-sample PITs of
both marginals' fits; portfolio returns average simple returns.

## Settings

{md_table(settings)}

## Marginal forecasts on the test sample

Mean negative log-likelihood per day (lower is better). All-assets DM t-statistic for
LSTM - GARCH: {t:+.2f}.

{md_table(nll)}

## Portfolio backtests

{md_table(flat(backtests), '.4g')}

### FZ0 comparisons

{md_table(flat(comparisons), '.4g')}

`a - b` < 0 means a has the lower FZ0 (is better).
"""
    write_page(outdir / "README.md", page)
    print(f"wrote {outdir.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
