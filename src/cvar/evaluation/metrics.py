"""Scores and diagnostics for one-day-ahead skewed-t forecasts.

A forecast is a dict with arrays mu, sigma and scalars nu, lam, as returned by
cvar.models.train.predict and cvar.models.garch.garch_forecasts.
"""

import numpy as np
import statsmodels.api as sm
import torch
from arch.univariate import SkewStudent
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

from cvar.models.skewt import skewt_nll

LAGS = 10


def average_forecast(forecasts: list[dict]) -> dict:
    """Seed-averaged forecast: the mean of each parameter across seeds."""
    return {k: np.mean([f[k] for f in forecasts], axis=0) for k in forecasts[0]}


def daily_nll(y: np.ndarray, f: dict) -> np.ndarray:
    """Negative log-likelihood of each realized return under its forecast."""
    t = lambda v: torch.as_tensor(v, dtype=torch.float64)  # noqa: E731
    return skewt_nll(t(y), t(f["mu"]), t(f["sigma"]), t(f["nu"]), t(f["lam"])).numpy()


def dm_test(a: np.ndarray, b: np.ndarray, maxlags: int = 5) -> tuple[float, float]:
    """Mean of a - b with a Newey-West t-statistic (Diebold-Mariano on daily losses)."""
    fit = sm.OLS(a - b, np.ones(len(a))).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    return float(fit.params[0]), float(fit.tvalues[0])


def pit(y: np.ndarray, f: dict) -> np.ndarray:
    """Probability integral transform: each return's percentile under its forecast."""
    z = (y - f["mu"]) / f["sigma"]
    return SkewStudent().cdf(z, [float(f["nu"]), float(f["lam"])])


def residual_diagnostics(z: np.ndarray, u: np.ndarray) -> dict:
    """Section 8 filter checks on standardized residuals z and their PIT values u."""
    return {
        f"LB({LAGS}) z p": acorr_ljungbox(z, lags=[LAGS])["lb_pvalue"].iloc[0],
        f"LB({LAGS}) z^2 p": acorr_ljungbox(z ** 2, lags=[LAGS])["lb_pvalue"].iloc[0],
        f"ARCH-LM({LAGS}) p": het_arch(z, nlags=LAGS, result_object=False)[1],
        "PIT KS p": stats.kstest(u, "uniform").pvalue,
    }
