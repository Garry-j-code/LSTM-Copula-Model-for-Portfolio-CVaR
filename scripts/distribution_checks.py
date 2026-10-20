"""Section 5.3 checks: is the skewed Student-t the right shock distribution?

On the training sample of each asset:
1. Describe raw returns: skewness, kurtosis, QQ plot, autocorrelation of r^2.
2. Fit GARCH(1,1) with normal errors (quasi-maximum likelihood).
3. Fit normal, Student-t and Hansen skewed-t to the standardized residuals,
   and test lambda = 0 with a likelihood-ratio test.

Writes docs/results/distribution_checks/.
Usage: python scripts/distribution_checks.py [TICKER ...]
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arch import arch_model
from arch.univariate import Normal, SkewStudent, StudentsT
from scipy import optimize, stats
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox

from cvar import config
from cvar.report import md_table, provenance, results_dir, write_page

LB_LAGS = 10


def fit_shocks(z: np.ndarray) -> dict:
    """Maximum-likelihood fits of standardized shock distributions to z."""
    ones = np.ones_like(z)
    out = {"normal_ll": Normal().loglikelihood([], z, ones)}

    def nll(dist):
        return lambda p: -dist.loglikelihood(np.atleast_1d(p), z, ones)

    t = optimize.minimize_scalar(nll(StudentsT()), bounds=(2.05, 100), method="bounded")
    out["t_nu"], out["t_ll"] = t.x, -t.fun

    st = optimize.minimize(nll(SkewStudent()), x0=[t.x, 0.0], method="L-BFGS-B",
                           bounds=[(2.05, 100), (-0.99, 0.99)])
    out["skewt_nu"], out["skewt_lambda"] = st.x
    out["skewt_ll"] = -st.fun

    lr = 2 * (out["skewt_ll"] - out["t_ll"])
    out["lr_stat"], out["lr_pvalue"] = lr, stats.chi2.sf(max(lr, 0), df=1)
    return out


def analyze(ticker: str, outdir) -> tuple[dict, dict, dict]:
    table = pd.read_parquet(config.PROCESSED_DIR / f"{ticker}.parquet")
    r = table["ret"].loc[:config.TRAIN_END].dropna()

    raw = {
        "n": len(r),
        "start": str(r.index[0].date()),
        "mean": r.mean(),
        "std": r.std(),
        "skew": stats.skew(r),
        "excess_kurt": stats.kurtosis(r),
        "jarque_bera_p": stats.jarque_bera(r).pvalue,
        f"LB({LB_LAGS}) r^2 p": acorr_ljungbox(r ** 2, lags=[LB_LAGS])["lb_pvalue"].iloc[0],
    }

    garch = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="normal").fit(disp="off")
    p = garch.params
    z = (garch.resid / garch.conditional_volatility).to_numpy()
    garch_row = {
        "mu": p["mu"], "omega": p["omega"], "alpha": p["alpha[1]"], "beta": p["beta[1]"],
        "alpha+beta": p["alpha[1]"] + p["beta[1]"],
        "z mean": z.mean(), "z std": z.std(),
        f"LB({LB_LAGS}) z^2 p": acorr_ljungbox(z ** 2, lags=[LB_LAGS])["lb_pvalue"].iloc[0],
    }

    shocks = fit_shocks(z)
    plot(ticker, r, z, shocks, outdir / f"{ticker}.png")
    return raw, garch_row, shocks


def plot(ticker, r, z, shocks, path) -> None:
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))

    stats.probplot(r, dist="norm", plot=ax[0, 0])
    ax[0, 0].set_title("Raw returns vs normal (QQ)")

    plot_acf(r ** 2, lags=40, ax=ax[0, 1], zero=False)
    ax[0, 1].set_title("ACF of squared returns")

    params = [shocks["skewt_nu"], shocks["skewt_lambda"]]
    grid = np.linspace(-6, 6, 400)
    ax[1, 0].hist(z, bins=80, density=True, alpha=0.5, label="GARCH residuals")
    ax[1, 0].plot(grid, stats.norm.pdf(grid), label="normal")
    skewt_pdf = np.exp([SkewStudent().loglikelihood(params, np.array([g]), np.ones(1))
                        for g in grid])
    ax[1, 0].plot(grid, skewt_pdf, label=f"skewed-t (nu={params[0]:.1f}, lambda={params[1]:.2f})")
    ax[1, 0].set_yscale("log")
    ax[1, 0].set_ylim(1e-4, 1)
    ax[1, 0].set_title("Standardized residuals (log density)")
    ax[1, 0].legend(fontsize=8)

    probs = (np.arange(1, len(z) + 1) - 0.5) / len(z)
    theory = SkewStudent().ppf(probs, params)
    ax[1, 1].scatter(theory, np.sort(z), s=4)
    lim = [min(theory[0], z.min()), max(theory[-1], z.max())]
    ax[1, 1].plot(lim, lim, color="red", lw=1)
    ax[1, 1].set_xlabel("Skewed-t quantiles")
    ax[1, 1].set_ylabel("Residual quantiles")
    ax[1, 1].set_title("Residuals vs fitted skewed-t (QQ)")

    fig.suptitle(f"{ticker}: training sample to {config.TRAIN_END}")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("tickers", nargs="*", default=config.TICKERS)
    args = parser.parse_args()

    outdir = results_dir("distribution_checks")
    raw, garch, shocks = {}, {}, {}
    for ticker in args.tickers:
        raw[ticker], garch[ticker], shocks[ticker] = analyze(ticker, outdir)

    raw = pd.DataFrame(raw).T.rename_axis("asset")
    garch = pd.DataFrame(garch).T.rename_axis("asset")
    shocks = pd.DataFrame(shocks).T.rename_axis("asset")
    print(raw.to_string(), garch.to_string(), shocks.to_string(), sep="\n\n")

    figures = "\n\n".join(f"### {t}\n\n![{t}]({t}.png)" for t in args.tickers)
    page = f"""# Distribution checks (proposal section 5.3)

{provenance()}

Training sample only (up to {config.TRAIN_END}), daily log returns in percent.

## 1. Raw returns

{md_table(raw)}

Jarque-Bera tests normality; LB({LB_LAGS}) r^2 is a Ljung-Box test on squared
returns (small p = volatility clustering).

## 2. GARCH(1,1) with normal errors

{md_table(garch, ".4f")}

z are the standardized residuals. LB({LB_LAGS}) z^2 checks that GARCH removed
the volatility clustering (large p = none left).

## 3. Shock distribution fitted to z

{md_table(shocks)}

Log-likelihoods of the normal, Student-t and Hansen skewed-t fitted to z. The
likelihood-ratio test compares skewed-t with Student-t (H0: lambda = 0),
chi-squared with 1 degree of freedom.

## Figures

{figures}
"""
    write_page(outdir / "README.md", page)
    print(f"\nwrote {outdir.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
