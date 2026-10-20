"""Named features, built on demand from a cleaned asset table.

The table (from scripts/run_pipeline.py) has columns open, high, low, close,
volume, ret, iv, slope and credit on the NYSE calendar. A feature spec is a
list mixing preset names from config.FEATURE_SETS (e.g. "F1") and feature
names (e.g. "iv", "rv10"); see resolve().

The value in row d of every feature uses only data up to the close of day d.
The one-day lag in the proposal comes from the windowing in dataset.py: the
forecast for day t reads rows t-60 to t-1.
"""

import re
from collections.abc import Callable

import numpy as np
import pandas as pd

from cvar import config

FEATURES: dict[str, Callable[[pd.DataFrame], pd.Series]] = {}


def feature(name: str):
    """Register a function of the asset table as a named feature."""
    def register(fn):
        FEATURES[name] = fn
        return fn
    return register


def realized_vol(ret: pd.Series, window: int) -> pd.Series:
    """Root mean square of daily returns over a trailing window (zero-mean)."""
    return np.sqrt((ret ** 2).rolling(window, min_periods=window).mean())


@feature("ret")
def _ret(t):
    return t["ret"]


@feature("abs_ret")
def _abs_ret(t):
    return t["ret"].abs()


@feature("park")
def _park(t):
    # Parkinson (1980) one-day range volatility, in percent.
    return 100 * np.log(t["high"] / t["low"]) / np.sqrt(4 * np.log(2))


@feature("iv")
def _iv(t):
    return t["iv"]


@feature("iv_chg")
def _iv_chg(t):
    return t["iv"].diff()


@feature("slope_chg")
def _slope_chg(t):
    return t["slope"].diff()


@feature("credit_chg")
def _credit_chg(t):
    return t["credit"].diff()


# Realized volatility over any window: rv5, rv21, rv63, rv10, ...
_RV = re.compile(r"rv(\d+)$")


def compute(name: str, table: pd.DataFrame) -> pd.Series:
    if name in FEATURES:
        return FEATURES[name](table)
    if m := _RV.match(name):
        return realized_vol(table["ret"], int(m.group(1)))
    raise KeyError(f"unknown feature {name!r}; known: {sorted(FEATURES)} and rv<N>")


def resolve(spec: str | list[str]) -> list[str]:
    """Expand preset names into feature names, dropping duplicates and keeping order."""
    names = [spec] if isinstance(spec, str) else spec
    out = []
    for name in names:
        for f in config.FEATURE_SETS.get(name, [name]):
            if f not in out:
                out.append(f)
    return out


def build_features(table: pd.DataFrame, spec: str | list[str]) -> pd.DataFrame:
    """The features named by `spec`, one column each, on the table's index."""
    return pd.DataFrame({name: compute(name, table) for name in resolve(spec)},
                        index=table.index)
