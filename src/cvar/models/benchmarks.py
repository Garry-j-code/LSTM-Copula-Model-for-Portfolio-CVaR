"""Benchmarks for portfolio VaR and CVaR (proposal section 7).

B1 historical simulation, B2 copula on empirical marginals and B3 GARCH-copula.
All return cvar.models.copula.RiskForecasts on the same dates, window and portfolio.
"""

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from cvar import config
from cvar.models.copula import (Forecasts, RiskForecasts, level_tag, portfolio_loss,
                                rolling_risk)
from cvar.models.garch import garch_monthly
from cvar.risk import var_es


def historical_simulation(returns: pd.DataFrame, dates: pd.DatetimeIndex,
                          window: int = config.COPULA_WINDOW,
                          levels: tuple[float, ...] = config.VAR_LEVELS,
                          keep_draws: bool = False) -> RiskForecasts:
    """B1: VaR and CVaR of the portfolio's own losses over the previous `window` days.

    The scenario set for day t is the equal-weight portfolio loss of each of the
    `window` days before t, so no model and no simulation is involved.
    """
    pos = returns.index.get_indexer(dates)
    if (pos < 0).any():
        raise ValueError("every date must be in the returns index")
    if pos.min() < window:
        raise ValueError(f"need {window} days of returns before {dates[0].date()}")
    loss = portfolio_loss(returns.to_numpy(float))
    scenarios = sliding_window_view(loss, window)[pos - window]    # days before each date
    table = {"loss": loss[pos]}
    for level in levels:
        var, es = var_es(scenarios, level)
        table[f"var{level_tag(level)}"], table[f"es{level_tag(level)}"] = var, es
    return RiskForecasts(pd.DataFrame(table, index=dates), scenarios.copy() if keep_draws else None)


def copula_empirical(returns: pd.DataFrame, dates: pd.DatetimeIndex, family: str,
                     **kwargs) -> RiskForecasts:
    """B2: a Gaussian or t copula on rolling empirical marginals (no forecast model)."""
    return rolling_risk(returns, dates, family, forecasts=None, **kwargs)


def garch_copula(tables: dict[str, pd.DataFrame], dates: pd.DatetimeIndex, family: str,
                 window: int = config.COPULA_WINDOW, **kwargs) -> RiskForecasts:
    """B3: GARCH(1,1)-skewed-t marginals, refit monthly, joined by a Gaussian or t copula.

    GARCH forecasts are made for the `window` days before dates[0] as well, so the
    copula has PITs to fit on; each uses only data from before its own month.
    """
    returns = pd.concat({t: tab["ret"] for t, tab in tables.items()}, axis=1).dropna()
    pos = returns.index.get_indexer(dates)
    if (pos < 0).any() or pos.min() < window:
        raise ValueError(f"need {window} days of returns before {dates[0].date()}")
    span = returns.index[pos.min() - window:pos.max() + 1]
    forecasts = Forecasts.from_assets({t: garch_monthly(tab, span) for t, tab in tables.items()})
    return rolling_risk(returns, dates, family, forecasts=forecasts, window=window, **kwargs)
