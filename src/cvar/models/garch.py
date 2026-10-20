"""GARCH(1,1) with skewed-t errors, the per-asset benchmark."""

import numpy as np
import pandas as pd
from arch import arch_model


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
