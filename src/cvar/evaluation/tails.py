"""Is the tail shape drifting? Diagnostics for the proposal's constant nu and lambda (section 5.2).

The LSTM and GARCH each use one skewed-t shape (nu, lambda) per asset, refit at each yearly
fold (LSTM) or month (GARCH). The proposal lets the shape vary over time only if
diagnostics show it drifting. Three checks, all on out-of-sample standardized residuals:
how the fitted shape moves from year to year, a likelihood-ratio test of whether each
year's residuals still follow the shape in use, and how often the PIT lands in each tail.
"""

import numpy as np
import pandas as pd
from arch.univariate import SkewStudent
from scipy import optimize, stats

NU_BOUNDS = (2.05, 100.0)
LAM_BOUNDS = (-0.99, 0.99)


def shape_by_year(frame: pd.DataFrame) -> pd.DataFrame:
    """Mean nu and lambda in use for each calendar year of a forecast frame."""
    return frame[["nu", "lam"]].groupby(frame.index.year).mean()


def _neg_loglik(z: np.ndarray, log_scale: float, nu: float, lam: float) -> float:
    return -SkewStudent().loglikelihood([nu, lam], z, np.full_like(z, np.exp(2 * log_scale)))


def shape_lr_fit(z: np.ndarray, nu: float, lam: float) -> dict[str, float]:
    """Likelihood-ratio test that z follows the skewed-t shape (nu, lambda), up to scale.

    The null fits only a scale to z; the alternative also fits nu and lambda (returned as
    nu_hat and lam_hat). Freeing the scale means a wrong volatility level is not mistaken
    for a wrong tail shape. The statistic is chi-squared with 2 degrees of freedom.
    """
    z = np.asarray(z, dtype=float)
    null = optimize.minimize_scalar(lambda s: _neg_loglik(z, s, nu, lam), bounds=(-3, 3),
                                    method="bounded")
    full = optimize.minimize(lambda p: _neg_loglik(z, p[0], p[1], p[2]),
                             x0=[null.x, nu, lam], method="L-BFGS-B",
                             bounds=[(-3, 3), NU_BOUNDS, LAM_BOUNDS])
    stat = max(0.0, 2 * (null.fun - full.fun))
    return {"stat": float(stat), "pvalue": float(stats.chi2.sf(stat, 2)),
            "nu_hat": float(full.x[1]), "lam_hat": float(full.x[2])}


def shape_lr_test(z: np.ndarray, nu: float, lam: float) -> tuple[float, float]:
    """The statistic and p-value of shape_lr_fit."""
    fit = shape_lr_fit(z, nu, lam)
    return fit["stat"], fit["pvalue"]


def tail_rates(u: np.ndarray, probs: tuple[float, ...] = (0.01, 0.05)) -> dict[str, float]:
    """Share of PIT values in each tail: lower <p and upper >1-p. Calibrated = the nominal p."""
    u = np.asarray(u, dtype=float)
    return {**{f"lower {p:.0%}": float(np.mean(u < p)) for p in probs},
            **{f"upper {p:.0%}": float(np.mean(u > 1 - p)) for p in probs}}


def tail_rate_pvalue(u: np.ndarray, p: float, side: str) -> float:
    """Two-sided binomial p-value that a tail holds a share p of the PIT values."""
    u = np.asarray(u, dtype=float)
    hits = int(np.sum(u < p) if side == "lower" else np.sum(u > 1 - p))
    return float(stats.binomtest(hits, len(u), p).pvalue)
