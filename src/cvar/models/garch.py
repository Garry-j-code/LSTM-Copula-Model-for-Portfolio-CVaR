"""GARCH(1,1) with skewed-t errors, the per-asset benchmark."""

import numpy as np
import pandas as pd
from arch import arch_model

from cvar.models.copula import forecast_frame


def garch_forecasts(table: pd.DataFrame, dates: pd.DatetimeIndex) -> dict:
    """Fit on all returns before dates[0], then forecast one day ahead over `dates`.

    Parameters stay fixed over `dates`; sigma is filtered with each day's
    previous return, so every forecast uses only past data.
    """
    r = table["ret"].loc[:dates[-1]].dropna()
    am = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="skewt")
    params = am.fit(last_obs=dates[0], disp="off").params
    sigma = am.fix(params).conditional_volatility.reindex(dates).to_numpy()
    return {"mu": np.full(len(dates), params["mu"]), "sigma": sigma,
            "nu": float(params["eta"]), "lam": float(params["lambda"])}


def garch_monthly(table: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """GARCH forecast frame (mu, sigma, nu, lam) over `dates`, refit every month.

    Each month's parameters are fit on all returns before that month's first date
    in `dates` and held fixed for the month, as in the proposal's monthly refit.
    """
    frames = []
    for _, month in pd.Series(dates, index=dates).groupby(dates.to_period("M")):
        month = pd.DatetimeIndex(month.index)
        frames.append(forecast_frame(month, garch_forecasts(table, month)))
    return pd.concat(frames)
