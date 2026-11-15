"""Out-of-sample forecasts and portfolio risk runs, cached under data/cache/.

Forecasts come from walk-forward folds (cvar.evaluation.walkforward): for scored
year Y the LSTM trains up to Y-2 and early-stops on Y-1, and GARCH is refit
monthly. The "selection" period (2013-2018) is where the configuration is chosen.
The "test" period (2019 on) is run once, after the configuration is frozen, and
its copula windows start from the selection-period forecasts.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from cvar import config
from cvar.data.features import resolve
from cvar.evaluation.metrics import average_forecast
from cvar.evaluation.walkforward import Fold, fold_splits, make_folds
from cvar.models.copula import FAMILIES, Forecasts, RiskForecasts, forecast_frame, rolling_risk
from cvar.models.benchmarks import historical_simulation
from cvar.models.garch import garch_monthly
from cvar.models.train import TrainConfig, predict, train

PERIODS = ("selection", "test")
FEATURE_SETS = tuple(config.FEATURE_SETS)          # F0 ... F3
FORECAST_MODELS = FEATURE_SETS + ("GARCH",)


def period_folds(period: str) -> list[Fold]:
    last_selection = int(config.VAL_END[:4])
    if period == "selection":
        return make_folds(config.WALKFORWARD_FIRST_YEAR, last_selection)
    if period == "test":
        return make_folds(last_selection + 1, int(config.END[:4]))
    raise ValueError(f"period must be one of {PERIODS}")


def scored_dates(table: pd.DataFrame, folds: list[Fold]) -> pd.DatetimeIndex:
    """Every day the folds forecast, for one asset (the same for every feature set)."""
    parts = [fold_splits(table, config.FEATURE_SETS["F0"], f)["score"].dates for f in folds]
    return parts[0].append(parts[1:]) if len(parts) > 1 else parts[0]


def lstm_forecasts(table: pd.DataFrame, spec: str | list[str], folds: list[Fold],
                   cfg: TrainConfig = TrainConfig()) -> pd.DataFrame:
    """Seed-averaged LSTM forecasts (mu, sigma, nu, lam) for every day the folds score.

    Each fold trains on its own earlier years and never sees the year it scores.
    Also records the fold's year and chosen epoch.
    """
    spec, frames = resolve(spec), []
    for fold in folds:
        splits = fold_splits(table, spec, fold)
        models, history = train(splits["train"], splits["stop"], cfg)
        score = splits["score"]
        frame = forecast_frame(score.dates, average_forecast([predict(m, score) for m in models]))
        frames.append(frame.assign(fold=fold.score_year, best_epoch=history.best_epoch))
    return pd.concat(frames)


def forecast_path(period: str, model: str, ticker: str) -> Path:
    return config.CACHE_DIR / "forecasts" / period / model / f"{ticker}.parquet"


def make_forecasts(period: str, model: str, ticker: str, cfg: TrainConfig = TrainConfig(),
                   refresh: bool = False) -> Path:
    """Compute and cache one model's out-of-sample forecasts for one asset and period."""
    path = forecast_path(period, model, ticker)
    if path.exists() and not refresh:
        return path
    table = pd.read_parquet(config.PROCESSED_DIR / f"{ticker}.parquet")
    folds = period_folds(period)
    if model == "GARCH":
        frame = garch_monthly(table, scored_dates(table, folds))
    else:
        frame = lstm_forecasts(table, model, folds, cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path)
    return path


def load_forecasts(model: str, tickers: list[str], periods: list[str]) -> Forecasts:
    """Cached forecasts of one model for `tickers`, with the periods' days stacked in time."""
    frames = {t: pd.concat([pd.read_parquet(forecast_path(p, model, t)) for p in periods])
              for t in tickers}
    return Forecasts.from_assets(frames)


def load_returns(tickers: list[str]) -> pd.DataFrame:
    """Daily log returns in percent, one column per ticker, on days all assets have one."""
    return pd.concat({t: pd.read_parquet(config.PROCESSED_DIR / f"{t}.parquet")["ret"]
                      for t in tickers}, axis=1).dropna()


MODELS = (["B1"] + [f"B2-{f}" for f in FAMILIES] + [f"B3-{f}" for f in FAMILIES]
          + [f"{fs}-{f}" for fs in FEATURE_SETS for f in FAMILIES])


def run_model(name: str, returns: pd.DataFrame, dates: pd.DatetimeIndex,
              forecasts: dict[str, Forecasts], **kwargs) -> RiskForecasts:
    """One portfolio risk model by name: B1, B2-<copula>, B3-<copula> or F<k>-<copula>.

    forecasts maps "GARCH" and the feature sets to their stacked forecasts.
    """
    if name == "B1":
        return historical_simulation(returns, dates, keep_draws=True,
                                     **{k: v for k, v in kwargs.items() if k in ("window", "levels")})
    prefix, family = name.rsplit("-", 1)
    if prefix == "B2":
        return rolling_risk(returns, dates, family, None, keep_draws=True, **kwargs)
    source = "GARCH" if prefix == "B3" else prefix
    return rolling_risk(returns, dates, family, forecasts[source], keep_draws=True, **kwargs)


def risk_path(period: str, portfolio: str, model: str) -> Path:
    return config.CACHE_DIR / "risk" / period / portfolio / model


def save_risk(path: Path, risk: RiskForecasts) -> None:
    path.mkdir(parents=True, exist_ok=True)
    risk.table.to_parquet(path / "table.parquet")
    np.save(path / "draws.npy", risk.draws)


def load_risk(path: Path) -> RiskForecasts:
    return RiskForecasts(pd.read_parquet(path / "table.parquet"), np.load(path / "draws.npy"))


def risk_dates(period: str, forecasts: Forecasts, window: int = config.COPULA_WINDOW
               ) -> pd.DatetimeIndex:
    """Days the portfolio models are scored on.

    Selection: the forecast days with a full copula window of earlier forecasts
    (so about 2015 on). Test: the test period's days, whose windows reach back
    into the selection-period forecasts.
    """
    index = forecasts.sigma.index
    if period == "selection":
        return index[window:]
    return index[index >= f"{config.TEST_FIRST_YEAR}-01-01"]
