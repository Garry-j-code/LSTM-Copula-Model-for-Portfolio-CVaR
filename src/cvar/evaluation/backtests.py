"""Backtests for 1-day portfolio VaR and CVaR forecasts (proposal "Evaluation").

Everything works on losses, the negative of the return, so VaR and CVaR are
positive numbers. A day is a breach (hit) when the loss exceeds that day's VaR.
`level` is the confidence level, e.g. 0.99, so breaches are expected with
probability 1 - level. To rank models, take the daily FZ0 losses of two models
and pass them to cvar.evaluation.metrics.dm_test.
"""

from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.special import xlogy

from cvar import config
from cvar.risk import var_es


@dataclass(frozen=True)
class BacktestResult:
    stat: float
    pvalue: float


def hits(losses: np.ndarray, var: np.ndarray) -> np.ndarray:
    """True on days the loss exceeds the VaR forecast."""
    return np.asarray(losses) > np.asarray(var)


def _bernoulli_loglik(x: float, n: float, p: float) -> float:
    return xlogy(n - x, 1 - p) + xlogy(x, p)


def kupiec_pof(hit: np.ndarray, level: float) -> BacktestResult:
    """Kupiec (1995) proportion-of-failures test: is the breach rate 1 - level?

    The likelihood-ratio statistic is chi-squared with 1 degree of freedom.
    """
    hit = np.asarray(hit, dtype=bool)
    n, x = len(hit), int(hit.sum())
    if n == 0:
        raise ValueError("no observations")
    lr = max(0.0, 2 * (_bernoulli_loglik(x, n, x / n) - _bernoulli_loglik(x, n, 1 - level)))
    return BacktestResult(lr, float(stats.chi2.sf(lr, 1)))


def transition_counts(hit: np.ndarray) -> tuple[int, int, int, int]:
    """Counts (n00, n01, n10, n11) of day-to-day moves: n01 = no breach, then breach."""
    prev, cur = np.asarray(hit, dtype=bool)[:-1], np.asarray(hit, dtype=bool)[1:]
    return (int((~prev & ~cur).sum()), int((~prev & cur).sum()),
            int((prev & ~cur).sum()), int((prev & cur).sum()))


def christoffersen_independence(hit: np.ndarray) -> BacktestResult:
    """Christoffersen (1998) test that breaches do not cluster.

    Compares a first-order Markov chain for breaches with an independent
    Bernoulli. The statistic is chi-squared with 1 degree of freedom, and 0 when
    there are no breaches to cluster. The chi-squared approximation is poor when
    breaches are rare (a handful of consecutive-day breaches at most), as at 99%, so
    read its p-value with care there.
    """
    n00, n01, n10, n11 = transition_counts(hit)
    if n00 + n01 + n10 + n11 == 0:
        raise ValueError("need at least two observations")
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    independent = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    markov = (xlogy(n00, 1 - pi01) + xlogy(n01, pi01)
              + xlogy(n10, 1 - pi11) + xlogy(n11, pi11))
    lr = max(0.0, 2 * (markov - independent))
    return BacktestResult(lr, float(stats.chi2.sf(lr, 1)))


def christoffersen_conditional_coverage(hit: np.ndarray, level: float) -> BacktestResult:
    """Christoffersen's joint test of the right breach rate and no clustering.

    The statistic is Kupiec's plus the independence statistic, chi-squared with 2
    degrees of freedom.
    """
    lr = kupiec_pof(hit, level).stat + christoffersen_independence(hit).stat
    return BacktestResult(lr, float(stats.chi2.sf(lr, 2)))


def acerbi_szekely_z2(losses: np.ndarray, var: np.ndarray, es: np.ndarray,
                      level: float) -> float:
    """Acerbi-Szekely (2014) Z2 statistic: the realized-to-forecast CVaR ratio on breach days, minus 1.

    Its expectation is 0 when CVaR (and VaR) are right. It is positive when CVaR is
    too small, so risk is understated, and negative when it is too large.
    """
    losses, var, es = (np.asarray(v, dtype=float) for v in (losses, var, es))
    return float(np.mean(losses * (losses > var) / ((1 - level) * es)) - 1)


def z2_test(losses: np.ndarray, draws: np.ndarray, level: float,
            n_sim: int = config.Z2_MC_REPS, seed: int = 0) -> BacktestResult:
    """Z2 with a one-sided Monte Carlo p-value (H1: CVaR is understated).

    draws: (days, n) simulated losses behind each day's forecast; VaR and CVaR
    are taken from them. The null distribution of Z2 comes from replacing the
    realized losses with losses drawn from those same daily forecast distributions.
    """
    losses, draws = np.asarray(losses, dtype=float), np.asarray(draws, dtype=float)
    days, n = draws.shape
    var, es = var_es(draws, level)
    z2 = acerbi_szekely_z2(losses, var, es, level)

    rng = np.random.default_rng(seed)
    scale = 1 / ((1 - level) * es)
    sims = np.empty(n_sim)
    chunk = max(1, 2_000_000 // days)
    for start in range(0, n_sim, chunk):
        m = min(chunk, n_sim - start)
        sim = draws[np.arange(days), rng.integers(0, n, (m, days))]
        sims[start:start + m] = (sim * (sim > var) * scale).mean(axis=1) - 1
    return BacktestResult(z2, float((1 + (sims >= z2).sum()) / (n_sim + 1)))


def fz0_loss(losses: np.ndarray, var: np.ndarray, es: np.ndarray, level: float) -> np.ndarray:
    """Daily FZ0 loss of a joint (VaR, CVaR) forecast (Patton, Ziegel and Chen 2019).

    A strictly consistent score for the pair: its expected value is lowest at the
    true VaR and CVaR, so lower is better. It needs positive CVaR forecasts.
    """
    losses, var, es = (np.asarray(v, dtype=float) for v in (losses, var, es))
    if np.any(es <= 0):
        raise ValueError("FZ0 needs positive CVaR forecasts")
    return (losses > var) * (losses - var) / ((1 - level) * es) + var / es + np.log(es) - 1
