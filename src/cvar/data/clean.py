"""Align raw data to the NYSE calendar, compute returns and flag data problems.

Nothing here removes or alters observations: problems are reported, not fixed,
because the extreme days are what the models are meant to forecast.
"""

import numpy as np
import pandas as pd


def clean_prices(df: pd.DataFrame, sessions: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict]:
    """Put prices on the NYSE calendar and add log returns in percent."""
    report = {}

    dupes = df.index.duplicated(keep="first")
    report["duplicate_dates"] = list(df.index[dupes].date)
    df = df[~dupes]

    report["non_session_dates"] = list(df.index.difference(sessions).date)
    report["missing_sessions"] = list(sessions.difference(df.index).date)
    df = df.reindex(sessions)

    prices = df[["open", "high", "low", "close"]]
    report["non_positive_prices"] = list(df.index[(prices <= 0).any(axis=1)].date)
    report["high_below_low"] = list(df.index[df["high"] < df["low"]].date)
    tol = 1e-6 * df["close"]
    outside = (df["close"] > df["high"] + tol) | (df["close"] < df["low"] - tol)
    report["close_outside_range"] = list(df.index[outside].date)
    report["zero_volume"] = list(df.index[df["volume"] == 0].date)

    df = df.copy()
    df["ret"] = 100 * np.log(df["close"]).diff()

    largest = df["ret"].abs().nlargest(5).index
    report["largest_moves"] = {str(d.date()): round(float(df.at[d, "ret"]), 2) for d in largest}
    return df, report


def align_fred(s: pd.Series, sessions: pd.DatetimeIndex, limit: int) -> tuple[pd.Series, dict]:
    """Put a FRED series on the NYSE calendar.

    A session with no FRED value (e.g. a bond-market holiday when the NYSE is
    open) takes the most recent earlier value, at most `limit` days back.
    """
    obs = s.dropna()
    on_sessions = obs.reindex(sessions)
    aligned = obs.reindex(obs.index.union(sessions)).ffill(limit=limit).reindex(sessions)

    after_start = sessions >= obs.index.min()
    report = {
        "first_obs": obs.index.min().date(),
        "missing_sessions": int(on_sessions[after_start].isna().sum()),
        "filled": int((on_sessions.isna() & aligned.notna()).sum()),
        "still_missing": list(aligned.index[after_start & aligned.isna()].date),
    }
    return aligned.rename(s.name), report
