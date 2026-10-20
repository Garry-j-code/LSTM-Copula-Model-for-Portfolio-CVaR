"""Train the skewed-t LSTM per asset and compare it with GARCH(1,1)-skewed-t on validation.

Both models are fit on the training sample only and scored one day ahead on
the validation sample (2017-2018). The test period is not touched.

Writes docs/results/lstm_<features>/ and saves weights to runs/ (not committed).
Usage: python scripts/train_lstm.py [--features F0 ...] [--seeds 0 1 2] [TICKER ...]
"""

import argparse
from dataclasses import asdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch
from arch import arch_model
from arch.univariate import SkewStudent
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

from cvar import config
from cvar.data.dataset import load_splits
from cvar.data.features import resolve
from cvar.models.skewt import skewt_nll
from cvar.models.train import TrainConfig, predict, train
from cvar.report import md_table, provenance, results_dir, write_page

LAGS = 10


def garch_forecasts(table: pd.DataFrame, dates: pd.DatetimeIndex) -> dict:
    """GARCH(1,1)-skewed-t fit on training data, filtered one day ahead over `dates`."""
    r = table["ret"].loc[:dates[-1]].dropna()
    am = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="skewt")
    params = am.fit(last_obs=dates[0], disp="off").params
    sigma = am.fix(params).conditional_volatility.reindex(dates).to_numpy()
    return {"mu": np.full(len(dates), params["mu"]), "sigma": sigma,
            "nu": params["eta"], "lam": params["lambda"]}


def average_forecast(forecasts: list[dict]) -> dict:
    """Seed-averaged LSTM forecast: the mean of each parameter across seeds."""
    return {k: np.mean([f[k] for f in forecasts], axis=0) for k in forecasts[0]}


def daily_nll(y: np.ndarray, f: dict) -> np.ndarray:
    t = lambda v: torch.as_tensor(v, dtype=torch.float64)  # noqa: E731
    return skewt_nll(t(y), t(f["mu"]), t(f["sigma"]), t(f["nu"]), t(f["lam"])).numpy()


def diagnostics(y: np.ndarray, f: dict) -> tuple[dict, np.ndarray]:
    """Filter checks from section 8 on the standardized residuals."""
    z = (y - f["mu"]) / f["sigma"]
    u = SkewStudent().cdf(z, [f["nu"], f["lam"]])
    row = {
        f"LB({LAGS}) z p": acorr_ljungbox(z, lags=[LAGS])["lb_pvalue"].iloc[0],
        f"LB({LAGS}) z^2 p": acorr_ljungbox(z ** 2, lags=[LAGS])["lb_pvalue"].iloc[0],
        f"ARCH-LM({LAGS}) p": het_arch(z, nlags=LAGS, result_object=False)[1],
        "PIT KS p": stats.kstest(u, "uniform").pvalue,
    }
    return row, u


def nll_difference(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Mean of a - b with a Newey-West t-statistic (a Diebold-Mariano test on log scores)."""
    fit = sm.OLS(a - b, np.ones(len(a))).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    return float(fit.params[0]), float(fit.tvalues[0])


def run(ticker: str, spec: list[str], cfg: TrainConfig, outdir, runs_dir) -> dict:
    table = pd.read_parquet(config.PROCESSED_DIR / f"{ticker}.parquet")
    splits, _ = load_splits(table, spec)
    tr, va = splits["train"], splits["val"]

    models, history = train(tr, va, cfg)
    for seed, model in zip(cfg.seeds, models):
        torch.save(model.state_dict(), runs_dir / f"{ticker}_seed{seed}.pt")

    per_seed = [predict(m, va) for m in models]
    lstm = average_forecast(per_seed)
    garch = garch_forecasts(table, va.dates)
    seed_nll = np.array([daily_nll(va.y, f) for f in per_seed])  # (seeds, days)
    nll = {"LSTM": seed_nll.mean(axis=0), "GARCH": daily_nll(va.y, garch)}
    diff, tstat = nll_difference(nll["LSTM"], nll["GARCH"])
    seed_sd = seed_nll.mean(axis=1).std(ddof=1) if len(models) > 1 else 0.0

    diag, pit = {}, {}
    for name, f in (("LSTM", lstm), ("GARCH", garch)):
        diag[name], pit[name] = diagnostics(va.y, f)

    plot(ticker, history, va, lstm, garch, pit, outdir / f"{ticker}.png")
    return {
        "summary": {
            "train start": str(tr.dates[0].date()), "n train": len(tr.y), "n val": len(va.y),
            "best epoch": history.best_epoch,
            "train NLL": history.train_nll[history.best_epoch].mean(),
            "val NLL LSTM": nll["LSTM"].mean(), "seed sd": seed_sd,
            "val NLL GARCH": nll["GARCH"].mean(),
            "LSTM - GARCH": diff, "DM t-stat": tstat,
            "nu LSTM": lstm["nu"], "lam LSTM": lstm["lam"],
            "nu GARCH": garch["nu"], "lam GARCH": garch["lam"],
        },
        "diag": {f"{ticker} {name}": row for name, row in diag.items()},
    }


def plot(ticker, history, va, lstm, garch, pit, path) -> None:
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))

    epochs = np.arange(len(history.val_nll))
    for name, curves in (("train", history.train_nll), ("validation", history.val_nll)):
        line, = ax[0, 0].plot(epochs, curves.mean(axis=1), label=f"{name} (seed mean)")
        ax[0, 0].fill_between(epochs, curves.min(axis=1), curves.max(axis=1),
                              color=line.get_color(), alpha=0.2)
    ax[0, 0].axvline(history.best_epoch, color="grey", ls="--", lw=1, label="best epoch")
    ax[0, 0].set_xlabel("epoch")
    ax[0, 0].set_title(f"Mean NLL over {history.val_nll.shape[1]} seeds (band = min-max)")
    ax[0, 0].legend()

    ax[0, 1].plot(va.dates, np.abs(va.y), color="lightgrey", lw=0.8, label="|return|")
    ax[0, 1].plot(va.dates, lstm["sigma"], label="LSTM sigma (seed mean)")
    ax[0, 1].plot(va.dates, garch["sigma"], label="GARCH sigma")
    ax[0, 1].set_title("Validation: forecast volatility (%)")
    ax[0, 1].legend()

    for a, name in ((ax[1, 0], "LSTM"), (ax[1, 1], "GARCH")):
        a.hist(pit[name], bins=20, range=(0, 1), density=True, alpha=0.7)
        a.axhline(1, color="red", lw=1)
        a.set_title(f"Validation PIT histogram: {name} (flat = well calibrated)")

    fig.suptitle(f"{ticker}")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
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
    name = "lstm_" + "_".join(args.features)
    outdir = results_dir(name)
    runs_dir = config.ROOT / "runs" / name
    runs_dir.mkdir(parents=True, exist_ok=True)

    summary, diag = {}, {}
    for ticker in args.tickers:
        out = run(ticker, spec, cfg, outdir, runs_dir)
        summary[ticker] = out["summary"]
        diag.update(out["diag"])

    summary = pd.DataFrame(summary).T.rename_axis("asset")
    diag = pd.DataFrame(diag).T.rename_axis("model")
    settings = pd.DataFrame({"value": {"features": ", ".join(spec), "lookback": config.LOOKBACK,
                                       **asdict(cfg)}}).rename_axis("setting")
    print(summary.to_string(), diag.to_string(), sep="\n\n")

    figures = "\n\n".join(f"### {t}\n\n![{t}]({t}.png)" for t in args.tickers)
    page = f"""# LSTM ({" + ".join(args.features)}) vs GARCH-skewed-t

{provenance()}

Each asset's LSTM is trained on {config.START[:4]}-{config.TRAIN_END[:4]} with
{len(cfg.seeds)} random seeds. The seeds train side by side and stop together at the epoch
with the lowest validation loss ({int(config.TRAIN_END[:4]) + 1}-{config.VAL_END[:4]}) averaged across
seeds. GARCH(1,1) with skewed-t errors is fit on the same training data. Both are scored one
day ahead on the validation sample; the test period is not used.

## Settings

{md_table(settings)}

## Validation log-likelihood

{md_table(summary)}

NLL is the mean negative log-likelihood per day (lower is better). The LSTM's NLL is
averaged across seeds; "seed sd" is the standard deviation of the per-seed means. "LSTM -
GARCH" < 0 means the LSTM forecasts better; the DM t-statistic uses Newey-West standard errors (|t| > 1.96 is
significant at 5%). Training starts later than {config.START[:4]} because rolling features
and the {config.LOOKBACK}-day window need history.

## Residual diagnostics (validation)

{md_table(diag)}

Large p-values are good: no autocorrelation left (Ljung-Box on z), no volatility clustering
left (Ljung-Box on z^2, ARCH-LM), and probability transforms consistent with uniform (KS).
The LSTM diagnostics and figures use the seed-averaged forecast (mean of mu, sigma, nu and
lambda across seeds).

## Figures

{figures}
"""
    write_page(outdir / "README.md", page)
    print(f"\nwrote {outdir.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
