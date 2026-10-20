"""Turn a feature table into scaled 60-day windows split into train/val/test."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from cvar import config
from cvar.data.features import build_features


@dataclass
class Split:
    X: np.ndarray            # (n, lookback, n_features), scaled
    y: np.ndarray            # (n,), raw return in percent
    dates: pd.DatetimeIndex  # forecast date of each sample


class Scaler:
    """Per-feature standardization fit on training rows only."""

    def fit(self, df: pd.DataFrame, train_end: str) -> "Scaler":
        train = df.loc[:train_end]
        self.mean = train.mean()
        self.std = train.std()
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return (df - self.mean) / self.std


def make_windows(features: pd.DataFrame, target: pd.Series,
                 lookback: int) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Sample i forecasts target on dates[i] from feature rows dates[i]-lookback .. dates[i]-1.

    Samples with any missing input or a missing target are dropped.
    """
    values = features.to_numpy(np.float32)
    # windows[j] covers rows j .. j+lookback-1 and forecasts row j+lookback.
    windows = sliding_window_view(values, lookback, axis=0).transpose(0, 2, 1)
    X = windows[:-1]
    y = target.to_numpy(np.float32)[lookback:]
    dates = features.index[lookback:]

    valid = ~np.isnan(X).any(axis=(1, 2)) & ~np.isnan(y)
    return np.ascontiguousarray(X[valid]), y[valid], dates[valid]


def load_splits(table: pd.DataFrame, spec: str | list[str],
                train_end: str = config.TRAIN_END, val_end: str = config.VAL_END,
                end: str | None = None,
                lookback: int = config.LOOKBACK) -> tuple[dict[str, Split], Scaler]:
    """Scaled train/val/test windows for one asset, split by forecast date.

    train: up to train_end; val: after train_end up to val_end; test: after
    val_end up to end (or the last date). The scaler sees rows up to train_end only.
    `spec` is a feature spec as in features.resolve, e.g. "F1" or ["F1", "iv"].
    """
    features = build_features(table, spec)
    scaler = Scaler().fit(features, train_end)
    X, y, dates = make_windows(scaler.transform(features), table["ret"], lookback)

    train = dates <= train_end
    val = (dates > train_end) & (dates <= val_end)
    test = (dates > val_end) & (dates <= (end or dates[-1]))
    splits = {name: Split(X[mask], y[mask], dates[mask])
              for name, mask in (("train", train), ("val", val), ("test", test))}
    return splits, scaler
