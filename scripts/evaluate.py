"""Score the cached forecasts and portfolio risk results of a period.

Marginal level: out-of-sample NLL, Diebold-Mariano comparisons and filter diagnostics
for each asset. Portfolio level: Kupiec, Christoffersen, Acerbi-Szekely Z2 and FZ0 for
all 13 models at 95% and 99%, with Diebold-Mariano comparisons of FZ0. The test period
also reports the Feb-Apr 2020 stress window separately.

Writes docs/results/<period>[_swap]/. Usage: python scripts/evaluate.py --period selection
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cvar import config
from cvar.evaluation import runs, scoring
from cvar.evaluation.backtests import fz0_loss
from cvar.models.copula import level_tag
from cvar.report import md_table, provenance, results_dir, write_page


def tickers_for(portfolio: str) -> list[str]:
    return list(config.TICKERS) if portfolio == "main" else \
        [config.SWAPS.get(t, t) for t in config.TICKERS]


def dm_pivot(dm: pd.DataFrame) -> pd.DataFrame:
    """One row per asset, one column per comparison, cells 'NLL diff (t-stat)'."""
    cells = dm.apply(lambda r: f"{r['NLL diff']:+.3f} ({r['DM t-stat']:+.1f})", axis=1)
    out = cells.unstack("comparison")
    return out[list(dict.fromkeys(dm.index.get_level_values("comparison")))].reindex(
        list(dict.fromkeys(dm.index.get_level_values("asset"))))


def flat(df: pd.DataFrame) -> pd.DataFrame:
    """Join a two-level index into one label per row, e.g. 'B1, 95%', for the Markdown table."""
    out = df.copy()
    out.index = pd.Index([", ".join(map(str, i)) for i in df.index], name=" ".join(df.index.names))
    return out


def diagnostics_summary(diag: pd.DataFrame) -> pd.DataFrame:
    """Number of assets (of all) whose residual test rejects at 5%, per model."""
    return (diag < 0.05).groupby(level="model").sum().astype(int).reindex(
        [m for m in runs.FORECAST_MODELS if m in diag.index.get_level_values("model")])


def plot_losses(risks, path, level=0.99) -> None:
    tag = level_tag(level)
    names = [m for m in ("B1", "B3-t", "F0-t", "F2-t") if m in risks]
    fig, axes = plt.subplots(len(names), 1, figsize=(12, 2.6 * len(names)), sharex=True)
    for ax, name in zip(np.atleast_1d(axes), names):
        t = risks[name].table
        ax.plot(t.index, t["loss"], color="lightgrey", lw=0.6, label="portfolio loss")
        ax.plot(t.index, t[f"var{tag}"], lw=1, label=f"VaR {tag}%")
        ax.plot(t.index, t[f"es{tag}"], lw=1, label=f"CVaR {tag}%")
        breach = t["loss"] > t[f"var{tag}"]
        ax.scatter(t.index[breach], t["loss"][breach], color="red", s=10, zorder=3)
        ax.set_title(f"{name}: {int(breach.sum())} breaches of {len(t)} days", fontsize=10)
        ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_pit_histograms(daily: dict, tickers: list[str], path) -> None:
    """PIT histogram per asset (rows) and model (columns), with all assets pooled at the bottom.

    A flat histogram means calibrated forecasts. The red line is the uniform density.
    """
    models = list(daily)
    rows = tickers + ["all assets"]
    fig, axes = plt.subplots(len(rows), len(models), figsize=(2.4 * len(models), 1.6 * len(rows)),
                             sharex=True, sharey=True)
    for i, row in enumerate(rows):
        for j, model in enumerate(models):
            u = daily[model]["u"]
            values = u.to_numpy().ravel() if row == "all assets" else u[row].to_numpy()
            ax = axes[i, j]
            ax.hist(values, bins=20, range=(0, 1), density=True, color="#4c78a8")
            ax.axhline(1, color="red", lw=0.8)
            ax.set_ylim(0, 2.2)
            ax.tick_params(labelsize=6)
            if i == 0:
                ax.set_title(model, fontsize=9)
            if j == 0:
                ax.set_ylabel(row, fontsize=8)
    fig.suptitle("PIT histograms (flat = calibrated); lower tail on the left, upper tail on the right",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def plot_cumulative_fz0(risks, path) -> None:
    """Cumulative FZ0 of each model minus B3-t (below zero: better than GARCH-copula)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, level in zip(axes, config.VAR_LEVELS):
        tag = level_tag(level)
        score = lambda m: fz0_loss(risks[m].table["loss"], risks[m].table[f"var{tag}"],  # noqa: E731
                                   risks[m].table[f"es{tag}"], level)
        for name in ("B1", "B2-t", "F0-t", "F1-t", "F2-t", "F3-t"):
            if name in risks:
                ax.plot(risks[name].table.index, (score(name) - score("B3-t")).cumsum(),
                        lw=1, label=name)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"Cumulative FZ0 minus B3-t, {tag}% (< 0: better)", fontsize=10)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--period", choices=runs.PERIODS, required=True)
    parser.add_argument("--portfolio", choices=["main", "swap"], default="main")
    args = parser.parse_args()

    tickers = tickers_for(args.portfolio)
    periods = ["selection"] if args.period == "selection" else ["selection", "test"]
    risks = {m: runs.load_risk(runs.risk_path(args.period, args.portfolio, m)) for m in runs.MODELS}
    dates = risks["F0-t"].table.index
    returns = runs.load_returns(tickers)
    daily = {m: scoring.marginal_daily(returns, runs.load_forecasts(m, tickers, periods), dates)
             for m in runs.FORECAST_MODELS}
    marginal = scoring.marginal_tables(daily)

    sections = {"full period": None}
    if args.period == "test":
        sections["Feb-Apr 2020 stress window"] = config.STRESS_WINDOW
    pieces = []
    for label, window in sections.items():
        bt = scoring.backtest_table(risks, window=window)
        cmp = scoring.fz0_comparisons(risks, scoring.model_pairs(), window=window)
        primary = cmp.loc[[(f"{config.PRIMARY_MODEL} - {config.PRIMARY_REFERENCE}", f"{level_tag(l)}%")
                           for l in config.VAR_LEVELS]]
        pieces.append(f"## Primary comparison, {label}\n\n"
                      f"The headline test, fixed before the test period: {config.PRIMARY_MODEL} "
                      f"against {config.PRIMARY_REFERENCE} on FZ0 (negative = {config.PRIMARY_MODEL} "
                      f"is better).\n\n{md_table(flat(primary), '.4g')}\n\n"
                      f"## Portfolio backtests, {label}\n\n"
                      f"{md_table(flat(bt), '.4g')}\n\n"
                      f"Kupiec and Christoffersen p-values are for the right number of breaches "
                      f"and for breaches not clustering; a small p-value rejects the model. "
                      f"Z2 > 0 means CVaR is too small on breach days (small Z2 p rejects). "
                      f"FZ0 is the joint VaR-CVaR score, lower is better.\n\n"
                      f"### FZ0 comparisons, {label}\n\n{md_table(flat(cmp), '.4g')}\n\n"
                      f"`a - b` < 0 means a has the lower FZ0 (is better). The t-statistic is "
                      f"Diebold-Mariano with Newey-West errors.")

    outdir = results_dir(args.period + ("" if args.portfolio == "main" else "_swap"))
    plot_losses(risks, outdir / "losses.png")
    plot_cumulative_fz0(risks, outdir / "fz0_cumulative.png")
    plot_pit_histograms(daily, tickers, outdir / "pit_histograms.png")
    settings = pd.DataFrame({"value": {
        "portfolio": ", ".join(tickers) + " (equal weight, rebalanced daily)",
        "scored days": f"{len(dates)} ({dates[0].date()} to {dates[-1].date()})",
        "copula window": f"{config.COPULA_WINDOW} days, refit monthly",
        "joint draws per day": config.N_SIM, "levels": ", ".join(f"{l:.0%}" for l in config.VAR_LEVELS),
        "Z2 Monte Carlo replications": config.Z2_MC_REPS,
    }}).rename_axis("setting")

    page = f"""# Portfolio CVaR: {args.period} period{'' if args.portfolio == 'main' else ' (DBC replaces USO)'}

{provenance()}

LSTM feature sets F0-F3 (3 seeds, parameters averaged across seeds) and benchmarks B1
(historical simulation), B2 (copula on empirical marginals) and B3 (GARCH-copula), each with
a Gaussian and a Student-t copula where a copula is used. Every forecast for day t uses only
data up to the close of t-1. Marginal forecasts come from walk-forward folds: each scored
year's LSTM trains up to two years earlier and early-stops on the year before it, and GARCH is
refit monthly. Portfolio returns average simple returns (log returns converted first).

## Settings

{md_table(settings)}

## Marginal forecasts

Mean negative log-likelihood per day (lower is better).

{md_table(marginal['nll'])}

Pairwise comparisons, `NLL diff (DM t-stat)`, a - b < 0 means a is better:

{md_table(dm_pivot(marginal['dm']))}

### Filter diagnostics

Number of the {len(tickers)} assets whose test rejects at 5% (Ljung-Box on z and z^2,
ARCH-LM, and PIT uniformity), per model. Fewer is better.

{md_table(diagnostics_summary(marginal['diagnostics']))}

The p-values for every asset and model are in [marginal_diagnostics.csv](marginal_diagnostics.csv).

![PIT histograms per asset and model](pit_histograms.png)

{chr(10).join(pieces)}

## Figures

![Portfolio losses and VaR/CVaR at 99%](losses.png)

![Cumulative FZ0 relative to B3-t](fz0_cumulative.png)
"""
    write_page(outdir / "README.md", page)
    full = outdir / "marginal_diagnostics.csv"
    marginal["diagnostics"].to_csv(full)
    print(f"wrote {outdir.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
