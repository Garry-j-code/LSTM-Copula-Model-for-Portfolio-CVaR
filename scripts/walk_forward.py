"""Walk-forward validation of the skewed-t LSTM against GARCH(1,1)-skewed-t.

For each year from config.WALKFORWARD_FIRST_YEAR to the end of validation, the
LSTM (several seeds) trains on all years up to two before it, early-stops on
the year before it, and forecasts it one day ahead. GARCH fits on all years
before it. Scores are pooled across years. The test period is never touched.

Writes docs/results/walkforward_<features>/.
Usage: python scripts/walk_forward.py [--features F0 ...] [--seeds 0 1 2] [TICKER ...]
"""

import argparse
from dataclasses import asdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cvar import config
from cvar.data.features import resolve
from cvar.evaluation.metrics import (average_forecast, daily_nll, dm_test, pit,
                                     residual_diagnostics)
from cvar.evaluation.walkforward import Fold, fold_splits, make_folds
from cvar.models.garch import garch_forecasts
from cvar.models.train import History, TrainConfig, predict, train
from cvar.report import md_table, provenance, results_dir, write_page


def run_fold(table: pd.DataFrame, spec: list[str], fold: Fold,
             cfg: TrainConfig) -> tuple[dict, pd.DataFrame, History]:
    splits = fold_splits(table, spec, fold)
    models, history = train(splits["train"], splits["stop"], cfg)

    score = splits["score"]
    per_seed = [predict(m, score) for m in models]
    lstm = average_forecast(per_seed)
    garch = garch_forecasts(table, score.dates)
    nll_lstm = np.mean([daily_nll(score.y, f) for f in per_seed], axis=0)
    nll_garch = daily_nll(score.y, garch)
    diff, tstat = dm_test(nll_lstm, nll_garch)

    row = {
        "train from": str(splits["train"].dates[0].date()), "n train": len(splits["train"].y),
        "best epoch": history.best_epoch,
        "NLL LSTM": nll_lstm.mean(), "NLL GARCH": nll_garch.mean(),
        "LSTM - GARCH": diff, "DM t-stat": tstat,
        "nu LSTM": lstm["nu"], "lam LSTM": lstm["lam"],
        "nu GARCH": garch["nu"], "lam GARCH": garch["lam"],
    }
    daily = pd.DataFrame({"year": fold.score_year, "y": score.y,
                          "nll_lstm": nll_lstm, "nll_garch": nll_garch}, index=score.dates)
    for name, f in (("lstm", lstm), ("garch", garch)):
        daily[f"sigma_{name}"] = f["sigma"]
        daily[f"z_{name}"] = (score.y - f["mu"]) / f["sigma"]
        daily[f"pit_{name}"] = pit(score.y, f)
    return row, daily, history


def plot_summary(ticker, years, daily, path) -> None:
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))

    diff = years["LSTM - GARCH"].to_numpy(float)
    se = np.abs(diff / years["DM t-stat"].to_numpy(float))
    ax[0, 0].bar(years.index.astype(str), diff, yerr=1.96 * se, capsize=4)
    ax[0, 0].axhline(0, color="black", lw=0.8)
    ax[0, 0].set_title("LSTM - GARCH NLL per scored year (< 0: LSTM better; 95% CI)")

    ax[0, 1].plot(daily.index, daily["y"].abs(), color="lightgrey", lw=0.6, label="|return|")
    ax[0, 1].plot(daily.index, daily["sigma_lstm"], lw=1, label="LSTM sigma (seed mean)")
    ax[0, 1].plot(daily.index, daily["sigma_garch"], lw=1, label="GARCH sigma")
    ax[0, 1].set_ylim(0, daily["y"].abs().quantile(0.995))
    ax[0, 1].set_title("Forecast volatility (%), each year from its own fold")
    ax[0, 1].legend(fontsize=8)

    for a, name in ((ax[1, 0], "lstm"), (ax[1, 1], "garch")):
        a.hist(daily[f"pit_{name}"], bins=20, range=(0, 1), density=True, alpha=0.7)
        a.axhline(1, color="red", lw=1)
        a.set_title(f"PIT histogram, all scored years: {name.upper()} (flat = calibrated)")

    fig.suptitle(f"{ticker}: walk-forward {years.index[0]}-{years.index[-1]}")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_curves(ticker, histories: dict[int, History], path) -> None:
    n = len(histories)
    cols = 3
    fig, axes = plt.subplots(-(-n // cols), cols, figsize=(12, 3.2 * -(-n // cols)),
                             squeeze=False)
    for a, (year, h) in zip(axes.flat, histories.items()):
        epochs = np.arange(len(h.val_nll))
        for name, curves in (("train", h.train_nll), ("stop year", h.val_nll)):
            line, = a.plot(epochs, curves.mean(axis=1), label=name)
            a.fill_between(epochs, curves.min(axis=1), curves.max(axis=1),
                           color=line.get_color(), alpha=0.2)
        a.axvline(h.best_epoch, color="grey", ls="--", lw=1)
        a.set_title(f"score {year}: stop on {year - 1}", fontsize=10)
    for a in list(axes.flat)[n:]:
        a.axis("off")
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(f"{ticker}: NLL by epoch, seed mean (band = min-max), dashed = chosen epoch")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("tickers", nargs="*", default=config.TICKERS)
    parser.add_argument("--features", nargs="+", default=["F0"],
                        help='feature spec, e.g. F0 or F1 iv (see cvar.data.features)')
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()

    spec = resolve(args.features)
    cfg = TrainConfig(seeds=tuple(args.seeds))
    folds = make_folds(config.WALKFORWARD_FIRST_YEAR, int(config.VAL_END[:4]))
    outdir = results_dir("walkforward_" + "_".join(args.features))

    per_year, pooled, diag = {}, {}, {}
    for ticker in args.tickers:
        table = pd.read_parquet(config.PROCESSED_DIR / f"{ticker}.parquet")
        rows, days, histories = {}, [], {}
        for fold in folds:
            rows[fold.score_year], daily, histories[fold.score_year] = \
                run_fold(table, spec, fold, cfg)
            days.append(daily)
            r = rows[fold.score_year]
            print(f"{ticker} {fold.score_year}: LSTM - GARCH {r['LSTM - GARCH']:+.4f} "
                  f"(t = {r['DM t-stat']:+.2f}), best epoch {r['best epoch']}", flush=True)

        years = pd.DataFrame(rows).T.rename_axis("year")
        daily = pd.concat(days)
        diff, tstat = dm_test(daily["nll_lstm"].to_numpy(), daily["nll_garch"].to_numpy())
        wins = int((years["LSTM - GARCH"] < 0).sum())
        pooled[ticker] = {
            "years": f"{years.index[0]}-{years.index[-1]}", "n days": len(daily),
            "NLL LSTM": daily["nll_lstm"].mean(), "NLL GARCH": daily["nll_garch"].mean(),
            "LSTM - GARCH": diff, "DM t-stat": tstat,
            "years LSTM better": f"{wins} of {len(years)}",
        }
        for name in ("lstm", "garch"):
            diag[f"{ticker} {name.upper()}"] = residual_diagnostics(
                daily[f"z_{name}"].to_numpy(), daily[f"pit_{name}"].to_numpy())
        for year, row in rows.items():
            per_year[f"{ticker} {year}"] = row

        plot_summary(ticker, years, daily, outdir / f"{ticker}.png")
        plot_curves(ticker, histories, outdir / f"{ticker}_curves.png")

    pooled = pd.DataFrame(pooled).T.rename_axis("asset")
    per_year = pd.DataFrame(per_year).T.rename_axis("asset, scored year")
    diag = pd.DataFrame(diag).T.rename_axis("model")
    settings = pd.DataFrame({"value": {
        "features": ", ".join(spec), "lookback": config.LOOKBACK,
        "scored years": f"{folds[0].score_year}-{folds[-1].score_year}", **asdict(cfg),
    }}).rename_axis("setting")
    print(pooled.to_string(), diag.to_string(), sep="\n\n")

    figures = "\n\n".join(f"### {t}\n\n![{t}]({t}.png)\n\n![{t} training curves]({t}_curves.png)"
                          for t in args.tickers)
    page = f"""# Walk-forward validation: LSTM ({" + ".join(args.features)}) vs GARCH-skewed-t

{provenance()}

Each year from {folds[0].score_year} to {folds[-1].score_year} is scored out of sample. For scored
year Y, the LSTM ({len(cfg.seeds)} seeds) trains on data up to the end of Y-2 and early-stops on
year Y-1, using the validation loss averaged across seeds. GARCH(1,1) with skewed-t errors fits
on all data up to the end of Y-1. Both then forecast every day of Y one day ahead with fixed
parameters. The scaler is refit in each fold on that fold's training rows. The test period
(after {config.VAL_END}) is never used.

This replaces the proposal's single 2017-2018 validation split: scoring several years, none
of which is used to choose its own stopping epoch, gives a less noisy and less biased
comparison.

## Settings

{md_table(settings)}

## Pooled over all scored years

{md_table(pooled)}

NLL is the mean negative log-likelihood per day (lower is better); the LSTM's is averaged
across seeds. "LSTM - GARCH" < 0 means the LSTM forecasts better. The DM t-statistic is a
Diebold-Mariano test with Newey-West standard errors on the pooled daily differences
(|t| > 1.96 is significant at 5%).

## Per scored year

{md_table(per_year)}

## Residual diagnostics, all scored years

{md_table(diag)}

Large p-values are good: no autocorrelation left (Ljung-Box on z), no volatility clustering
left (Ljung-Box on z^2, ARCH-LM), and probability transforms consistent with uniform (KS).
The LSTM rows use the seed-averaged forecast (mean of mu, sigma, nu and lambda across seeds).

## Figures

{figures}
"""
    write_page(outdir / "README.md", page)
    print(f"\nwrote {outdir.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
