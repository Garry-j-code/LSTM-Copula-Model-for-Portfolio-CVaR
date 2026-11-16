"""The reference paper's setup: one 80/20 split of 2013-2023, models fit once, copula fit once.

This is a sanity check, not part of the main study: no walk-forward refits and no
rolling copula. The LSTM trains on the first part of the training sample and
early-stops on the rest of it; both marginals' in-sample forecasts then give the PITs
the copula is fit on, as in the paper.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from arch import arch_model

from cvar import config
from cvar.data.dataset import load_splits
from cvar.evaluation.metrics import average_forecast
from cvar.models.copula import forecast_frame
from cvar.models.train import TrainConfig, predict, train


@dataclass(frozen=True)
class PaperSplit:
    train_end: pd.Timestamp     # last LSTM training day
    stop_end: pd.Timestamp      # last early-stopping day (end of the 80%)
    test_start: pd.Timestamp


def paper_split(index: pd.DatetimeIndex) -> PaperSplit:
    """Chronological split of the trading days from PAPER_START to PAPER_END."""
    days = index[(index >= config.PAPER_START) & (index <= config.PAPER_END)]
    n_train = int(config.PAPER_TRAIN_FRACTION * len(days))
    n_fit = int((1 - config.PAPER_STOP_FRACTION) * n_train)
    return PaperSplit(days[n_fit - 1], days[n_train - 1], days[n_train])


def lstm_paper_forecasts(table: pd.DataFrame, split: PaperSplit,
                         cfg: TrainConfig = TrainConfig()) -> pd.DataFrame:
    """Seed-averaged F0 LSTM forecasts for every day with a full window: in-sample, then test.

    One fit; the scaler sees the LSTM's training rows only.
    """
    table = table.loc[config.PAPER_START:config.PAPER_END]
    splits, _ = load_splits(table, config.FEATURE_SETS["F0"], train_end=str(split.train_end.date()),
                            val_end=str(split.stop_end.date()), end=config.PAPER_END)
    models, _ = train(splits["train"], splits["val"], cfg)
    frames = []
    for part in ("train", "val", "test"):
        f = average_forecast([predict(m, splits[part]) for m in models])
        frames.append(forecast_frame(splits[part].dates, f))
    return pd.concat(frames)


def garch_paper_forecasts(table: pd.DataFrame, split: PaperSplit, dates: pd.DatetimeIndex
                          ) -> pd.DataFrame:
    """GARCH(1,1)-skewed-t fit once on returns up to the end of the 80%, filtered over `dates`.

    In-sample days use sigma filtered with fitted parameters; test days only past returns.
    """
    r = table["ret"].loc[config.PAPER_START:config.PAPER_END].dropna()
    am = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="skewt")
    params = am.fit(last_obs=split.test_start, disp="off").params
    sigma = am.fix(params).conditional_volatility.reindex(dates)
    return pd.DataFrame({"mu": params["mu"], "sigma": sigma, "nu": float(params["eta"]),
                         "lam": float(params["lambda"])}, index=dates)
