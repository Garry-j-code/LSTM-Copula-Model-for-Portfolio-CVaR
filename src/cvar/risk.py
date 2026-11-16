"""VaR and CVaR of a loss distribution represented by Monte Carlo draws."""

import numpy as np


def var_es(draws: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """VaR and CVaR (expected shortfall) of each row of simulated losses.

    draws: (days, n) losses, i.e. negative returns. VaR is the `level` quantile
    and CVaR the mean of the draws at or beyond it, so both are positive for a
    portfolio that can lose money, as in the proposal's CVaR formula.
    """
    var = np.quantile(draws, level, axis=1)
    tail = draws >= var[:, None]
    return var, (draws * tail).sum(axis=1) / tail.sum(axis=1)
