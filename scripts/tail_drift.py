"""Is the tail shape drifting? Diagnostics for the constant nu and lambda (proposal section 5.2).

Uses the cached out-of-sample forecasts of both periods (selection 2013-2018 and test 2019 on);
nothing is refit and nothing here changes the frozen configuration. For each asset and model:
the nu and lambda in use each year, a likelihood-ratio test per year of whether that year's
standardized residuals still follow the shape in use (with the scale freed), and how often the
PIT lands in each tail.

Writes docs/results/tail_drift/. Usage: python scripts/tail_drift.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from cvar import config
from cvar.evaluation import runs, scoring, tails
from cvar.report import md_table, provenance, results_dir, write_page

PROBS = (0.01, 0.05)
FOCUS = ("F0", "GARCH")     # same information, so the clean comparison of constant vs adaptive shape


def lr_tests(model: str, fc, z: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """One row per asset and year: the shape in use, the LR statistic and p-value."""
    rows = []
    for asset in tickers:
        shape = tails.shape_by_year(pd.DataFrame({"nu": fc.nu[asset], "lam": fc.lam[asset]}))
        for year, zy in z[asset].groupby(z.index.year):
            fit = tails.shape_lr_fit(zy.to_numpy(), *shape.loc[year])
            rows.append({"model": model, "asset": asset, "year": year, "n": len(zy),
                         "nu": shape.loc[year, "nu"], "lam": shape.loc[year, "lam"],
                         "nu_hat": fit["nu_hat"], "lam_hat": fit["lam_hat"],
                         "LR": fit["stat"], "p": fit["pvalue"]})
    return pd.DataFrame(rows)


def rate_table(u: pd.DataFrame, mask: np.ndarray | None = None) -> dict:
    """Pooled tail shares of the PIT values (all assets), and the binomial p-values."""
    values = (u if mask is None else u[mask]).to_numpy().ravel()
    out = {}
    for name, rate in tails.tail_rates(values, PROBS).items():
        side, p = name.split()
        out[name] = rate
        out[f"{name} ratio"] = rate / (float(p.rstrip("%")) / 100)
    return out


def plot_shape(shapes: pd.DataFrame, path) -> None:
    """nu by year for each asset, F0 LSTM against GARCH."""
    fig, axes = plt.subplots(2, 5, figsize=(14, 5), sharex=True)
    for ax, asset in zip(axes.flat, config.TICKERS):
        for model in FOCUS:
            s = shapes[(shapes["model"] == model) & (shapes["asset"] == asset)]
            ax.plot(s["year"], s["nu"], marker="o", ms=3, lw=1, label=model)
        ax.axvline(config.TEST_FIRST_YEAR - 0.5, color="grey", ls="--", lw=0.8)
        ax.set_title(asset, fontsize=9)
        ax.tick_params(labelsize=7)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("nu in use each year (dashed line: start of the test period)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_rates(by_year: pd.DataFrame, path) -> None:
    """Pooled lower-5% and upper-5% PIT tail shares by year, against the nominal 5%."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
    for ax, tail in zip(axes, ("lower 5%", "upper 5%")):
        for model in FOCUS:
            s = by_year[by_year["model"] == model]
            ax.plot(s["year"], s[tail], marker="o", ms=3, lw=1, label=model)
        ax.axhline(0.05, color="black", lw=0.8)
        ax.axvline(config.TEST_FIRST_YEAR - 0.5, color="grey", ls="--", lw=0.8)
        ax.set_title(f"Share of PIT values in the {tail} tail (all assets)", fontsize=10)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main() -> None:
    tickers = list(config.TICKERS)
    periods = ["selection", "test"]
    returns = runs.load_returns(tickers)
    lr_frames, rate_rows, year_rows, shape_frames = [], [], [], []
    for model in runs.FORECAST_MODELS:
        fc = runs.load_forecasts(model, tickers, periods)
        dates = fc.sigma.index
        daily = scoring.marginal_daily(returns, fc, dates)
        z, u = daily["z"], daily["u"]
        lr = lr_tests(model, fc, z, tickers)
        lr["period"] = np.where(lr["year"] >= config.TEST_FIRST_YEAR, "test", "selection")
        lr_frames.append(lr)
        for period in ("selection", "test"):
            mask = (dates.year >= config.TEST_FIRST_YEAR) == (period == "test")
            rate_rows.append({"model": model, "period": period, **rate_table(u, mask)})
        for year in sorted(set(dates.year)):
            year_rows.append({"model": model, "year": year,
                              **tails.tail_rates(u[dates.year == year].to_numpy().ravel(), PROBS)})
        shape_frames.append(lr[["model", "asset", "year", "nu", "lam"]])
    lr = pd.concat(lr_frames, ignore_index=True)
    rates = pd.DataFrame(rate_rows)
    by_year = pd.DataFrame(year_rows)
    shapes = pd.concat(shape_frames, ignore_index=True)

    summary = {}
    for (model, period), g in lr.groupby(["model", "period"]):
        k = int((g["p"] < 0.05).sum())
        rej = g[g["p"] < 0.05]
        summary[(model, period)] = {"asset-years": len(g), "rejected at 5%": k,
                                    "expected if no drift": 0.05 * len(g),
                                    "share": k / len(g),
                                    "binomial p": stats.binomtest(k, len(g), 0.05).pvalue,
                                    "rejections with heavier tails": int((rej["nu_hat"] < rej["nu"]).sum()),
                                    "median nu_hat / nu in use": float((g["nu_hat"] / g["nu"]).median())}
    summary = pd.DataFrame(summary).T.rename_axis(["model", "period"])
    summary.index = pd.Index([f"{m}, {p}" for m, p in summary.index], name="model, period")
    order = [f"{m}, {p}" for m in runs.FORECAST_MODELS for p in ("selection", "test")]
    summary = summary.loc[order]

    per_asset = (lr[lr["model"].isin(FOCUS)].assign(rej=lambda d: d["p"] < 0.05)
                 .pivot_table(index="asset", columns="model", values="rej", aggfunc=["sum", "count"]))
    per_asset = pd.DataFrame({f"{m} rejections of {int(per_asset['count'][m].iloc[0])} years":
                              per_asset["sum"][m].astype(int) for m in FOCUS}).reindex(tickers)

    def pivot(col, model):
        s = shapes[shapes["model"] == model]
        return s.pivot(index="asset", columns="year", values=col).reindex(tickers)

    shape_tables = "\n\n".join(
        f"**{model}, {name}**\n\n{md_table(pivot(col, model), '.2f')}"
        for model in FOCUS for name, col in (("nu", "nu"), ("lambda", "lam")))

    rate_cols = ["model", "period", "lower 1%", "lower 5%", "upper 5%", "upper 1%"]
    rate_view = rates[rate_cols].copy()
    rate_view.index = pd.Index([f"{m}, {p}" for m, p in zip(rate_view["model"], rate_view["period"])],
                               name="model, period")
    rate_view = rate_view.drop(columns=["model", "period"]).loc[order]

    year_view = {}
    for model in FOCUS:
        v = by_year[by_year["model"] == model].set_index("year").drop(columns="model")
        year_view[model] = v[["lower 1%", "lower 5%", "upper 5%", "upper 1%"]].rename_axis("year")

    outdir = results_dir("tail_drift")
    plot_shape(shapes, outdir / "nu_by_year.png")
    plot_rates(by_year, outdir / "tail_rates_by_year.png")
    lr.to_csv(outdir / "lr_tests.csv", index=False)
    rates.to_csv(outdir / "tail_rates.csv", index=False)

    page = f"""# Is the tail shape drifting? (proposal section 5.2)

{provenance()}

The proposal keeps nu and lambda as single constants per asset and lets them vary over time
only if the diagnostics show the tail shape drifting. This page checks that on the out-of-sample
forecasts of both periods (selection 2013-2018, test 2019 to June 2026). It only reads cached
forecasts: nothing is refit, and **nothing here changes the frozen configuration**. If it points
to drift, that would be a follow-up, labelled as exploratory.

In use: the LSTM learns one nu and lambda per asset at each yearly fold; GARCH refits monthly,
so its yearly value here is the mean over the year.

## 1. The shape in use, year by year

Each cell is the value in use in that calendar year (a different fit each year, not the same
model re-estimated on that year's data).

{shape_tables}

![nu by year](nu_by_year.png)

## 2. Do the residuals still follow the shape in use?

For each asset and calendar year, a likelihood-ratio test of the standardized residuals
against the skewed-t shape in use, with the scale freed so that a volatility error is not read
as a tail-shape error (chi-squared, 2 degrees of freedom). If the shape were right in every
year, about 5% of asset-years would reject.

{md_table(summary, '.3g')}

"Heavier tails" counts the rejections where the year's own fit has a smaller nu than the one in use.
**A rejection does not by itself mean the tail shape drifted.** Residuals whose volatility is
mistimed within a year (clustering the model left behind) look heavier-tailed than the shape in
use even if the true shape never changes, and the filter diagnostics show the LSTMs leave more of
that than GARCH. The test also has modest power against small shifts, with about 250 days per
asset-year (124 for 2026). Per asset, the number of years rejected (selection and test together):

{md_table(per_asset)}

Every test is in [lr_tests.csv](lr_tests.csv).

## 3. How often the PIT lands in each tail

Share of PIT values (all assets pooled) below 1% or 5% or above 95% or 99%. A calibrated forecast
gives exactly the nominal 1% and 5%.

{md_table(rate_view, '.4f')}

Pooled over ten correlated assets, so a deviation counts for less than the sample size suggests.
By year, F0 and GARCH:

**F0**

{md_table(year_view['F0'], '.4f')}

**GARCH**

{md_table(year_view['GARCH'], '.4f')}

![Tail shares by year](tail_rates_by_year.png)
"""
    write_page(outdir / "README.md", page)
    print(summary.to_string())
    print(rate_view.to_string())
    print(f"wrote {outdir.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
