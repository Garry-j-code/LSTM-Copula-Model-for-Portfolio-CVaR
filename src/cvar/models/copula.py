"""Copula stage: rolling-window copula on PITs, then Monte Carlo portfolio VaR and CVaR.

For day t the copula is fit on the PITs of days before t (each day's realized
return under that day's forecast marginal), draws are pushed through day t's
forecast marginals, and the equal-weight portfolio's simulated losses give VaR
and CVaR (proposal 5.1, steps 2 and 3). Nothing at or after day t enters the fit.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from copulae import GaussianCopula, StudentCopula
from scipy import stats

from cvar import config
from cvar.models.skewt import skewt_cdf, skewt_ppf
from cvar.risk import var_es

FAMILIES = ("gaussian", "t")
PARAMS = ("mu", "sigma", "nu", "lam")
PIT_CLIP = 1e-6      # keeps window PITs strictly inside (0, 1) for the copula likelihood
DRAW_CLIP = 1e-12    # keeps simulated uniforms finite when inverted


@dataclass
class Forecasts:
    """One-day-ahead skewed-t forecasts for each asset: every frame is dates x assets."""

    mu: pd.DataFrame
    sigma: pd.DataFrame
    nu: pd.DataFrame
    lam: pd.DataFrame

    @classmethod
    def from_assets(cls, frames: dict[str, pd.DataFrame]) -> "Forecasts":
        """frames[ticker] has columns mu, sigma, nu, lam indexed by forecast date.

        Only dates present for every asset are kept.
        """
        panel = pd.concat(frames, axis=1, join="inner")
        return cls(**{p: panel.xs(p, axis=1, level=1)[list(frames)] for p in PARAMS})

    def aligned(self, index: pd.DatetimeIndex, columns: pd.Index) -> dict[str, np.ndarray]:
        """Each parameter as an array on `index` x `columns`, NaN where there is no forecast."""
        return {p: getattr(self, p).reindex(index=index, columns=columns).to_numpy(float)
                for p in PARAMS}


def forecast_frame(dates: pd.DatetimeIndex, f: dict) -> pd.DataFrame:
    """One asset's forecast dict (arrays mu, sigma; scalars nu, lam) as a frame."""
    return pd.DataFrame({"mu": f["mu"], "sigma": f["sigma"], "nu": f["nu"], "lam": f["lam"]},
                        index=dates)


def pits(returns: np.ndarray, f: dict[str, np.ndarray]) -> np.ndarray:
    """Each return's percentile under its own day's skewed-t forecast."""
    return skewt_cdf((returns - f["mu"]) / f["sigma"], f["nu"], f["lam"])


def pseudo_observations(x: np.ndarray) -> np.ndarray:
    """Ranks scaled into (0, 1): the empirical-CDF PITs used when marginals are empirical."""
    return stats.rankdata(x, axis=0) / (len(x) + 1)


def fit_copula(u: np.ndarray, family: str):
    """Fit a Gaussian or Student-t copula to PITs u (days x assets) by maximum likelihood.

    u is used as given, not re-ranked: the PITs are already the copula's uniform
    margins. For the t copula the degrees of freedom are estimated too.
    """
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}")
    copula = (GaussianCopula if family == "gaussian" else StudentCopula)(u.shape[1])
    copula.fit(np.clip(u, PIT_CLIP, 1 - PIT_CLIP), to_pobs=False, verbose=0)
    return copula


def empirical_ppf(u: np.ndarray, window: np.ndarray) -> np.ndarray:
    """Inverse empirical CDF of each column of `window`, by linear interpolation.

    Plotting positions are rank / (n + 1), matching pseudo_observations. Draws
    beyond the window's extremes are capped at them, so the marginal has no tail
    beyond the observed data.
    """
    grid = np.arange(1, len(window) + 1) / (len(window) + 1)
    return np.column_stack([np.interp(u[:, j], grid, np.sort(window[:, j]))
                            for j in range(u.shape[1])])


def portfolio_loss(returns: np.ndarray) -> np.ndarray:
    """Loss, in percent, of the equal-weight portfolio for each row of log returns in percent.

    Log returns are turned into simple returns before averaging, which is exact for
    a portfolio rebalanced to equal weights every day. The proposal writes R = w'r
    on returns directly; this is a documented departure.
    """
    return -100 * np.expm1(returns / 100).mean(axis=1)


@dataclass
class RiskForecasts:
    table: pd.DataFrame            # realized loss, then var<level> and es<level> per level
    draws: np.ndarray | None       # (days, n_sim) simulated losses, if kept


def level_tag(level: float) -> str:
    return str(round(level * 100))


def _day_risk(copula, R: np.ndarray, p: int, f: dict[str, np.ndarray] | None, window: int,
              n_sim: int, levels: tuple[float, ...], seed: int, label: str
              ) -> tuple[list[float], np.ndarray]:
    """Realized loss, then VaR and CVaR per level, and the simulated losses, for day p.

    Draws come from the fitted copula. They go through day p's forecast marginals f,
    or through the empirical marginals of the `window` returns before p if f is None.
    """
    u_sim = np.clip(copula.random(n_sim, seed=seed + int(p)), DRAW_CLIP, 1 - DRAW_CLIP)
    if f is None:
        sim = empirical_ppf(u_sim, R[p - window:p])
    else:
        day = {name: v[p] for name, v in f.items()}
        if np.isnan(list(day.values())).any():
            raise ValueError(f"no forecast for {label}")
        sim = day["mu"] + day["sigma"] * skewt_ppf(u_sim, day["nu"], day["lam"])
    loss = portfolio_loss(sim)
    row = [portfolio_loss(R[p][None, :])[0]]
    for level in levels:
        var, es = var_es(loss[None, :], level)
        row += [var[0], es[0]]
    return row, loss


def _columns(levels: tuple[float, ...]) -> list[str]:
    return ["loss"] + [f"{kind}{level_tag(level)}" for level in levels for kind in ("var", "es")]


def rolling_risk(returns: pd.DataFrame, dates: pd.DatetimeIndex, family: str,
                 forecasts: Forecasts | None = None, window: int = config.COPULA_WINDOW,
                 n_sim: int = config.N_SIM, levels: tuple[float, ...] = config.VAR_LEVELS,
                 seed: int = config.SIM_SEED, keep_draws: bool = False) -> RiskForecasts:
    """One-day equal-weight portfolio VaR and CVaR for each of `dates`.

    returns: realized log returns in percent (trading days x assets), covering
    `window` days before dates[0] through dates[-1].
    forecasts: skewed-t marginal forecasts for the window and for `dates`; the
    copula is fit on their PITs and draws are inverted through them. With None the
    marginals are empirical: the last `window` returns, and the copula is fit on
    their ranks (benchmark B2).

    The copula is refit on the first day of each month using only earlier days and
    kept for that month; fresh draws and the day's marginals are used every day.
    """
    R = returns.to_numpy(float)
    pos = returns.index.get_indexer(dates)
    if (pos < 0).any():
        raise ValueError("every date must be in the returns index")
    if pos.min() < window:
        raise ValueError(f"need {window} days of returns before {dates[0].date()}")
    f = None if forecasts is None else forecasts.aligned(returns.index, returns.columns)
    U = None if f is None else pits(R, f)

    months = dates.to_period("M")
    table = np.empty((len(dates), 1 + 2 * len(levels)))
    draws = np.empty((len(dates), n_sim), np.float32) if keep_draws else None
    copula, month = None, None
    for k, p in enumerate(pos):
        if months[k] != month:
            month = months[k]
            u = pseudo_observations(R[p - window:p]) if U is None else U[p - window:p]
            if np.isnan(u).any():
                raise ValueError(f"missing forecasts in the copula window before {dates[k].date()}")
            copula = fit_copula(u, family)
        table[k], loss = _day_risk(copula, R, p, f, window, n_sim, levels, seed,
                                   str(dates[k].date()))
        if draws is not None:
            draws[k] = loss
    return RiskForecasts(pd.DataFrame(table, index=dates, columns=_columns(levels)), draws)


def static_risk(returns: pd.DataFrame, dates: pd.DatetimeIndex, family: str,
                forecasts: Forecasts, fit_dates: pd.DatetimeIndex,
                n_sim: int = config.N_SIM, levels: tuple[float, ...] = config.VAR_LEVELS,
                seed: int = config.SIM_SEED, keep_draws: bool = False) -> RiskForecasts:
    """Like rolling_risk, but the copula is fit once, on the PITs of `fit_dates`.

    This is the reference paper's setup: one copula for the whole test sample.
    `fit_dates` must all be earlier than `dates`, and the marginal forecasts for them
    are typically in-sample.
    """
    if fit_dates.max() >= dates.min():
        raise ValueError("fit_dates must all be before dates")
    R = returns.to_numpy(float)
    pos, fit_pos = returns.index.get_indexer(dates), returns.index.get_indexer(fit_dates)
    if (pos < 0).any() or (fit_pos < 0).any():
        raise ValueError("every date must be in the returns index")
    f = forecasts.aligned(returns.index, returns.columns)
    u = pits(R, f)[fit_pos]
    if np.isnan(u).any():
        raise ValueError("missing forecasts on the copula fit dates")
    copula = fit_copula(u, family)
    table = np.empty((len(dates), 1 + 2 * len(levels)))
    draws = np.empty((len(dates), n_sim), np.float32) if keep_draws else None
    for k, p in enumerate(pos):
        table[k], loss = _day_risk(copula, R, p, f, 0, n_sim, levels, seed, str(dates[k].date()))
        if draws is not None:
            draws[k] = loss
    return RiskForecasts(pd.DataFrame(table, index=dates, columns=_columns(levels)), draws)
