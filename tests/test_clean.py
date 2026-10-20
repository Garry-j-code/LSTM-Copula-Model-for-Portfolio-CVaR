import numpy as np
import pandas as pd

from cvar.data.clean import align_fred, clean_prices

SESSIONS = pd.bdate_range("2020-01-01", "2020-01-31", name="date")


def test_align_fred_fills_forward_only_within_limit():
    s = pd.Series(np.arange(len(SESSIONS), dtype=float), index=SESSIONS, name="X")
    s.iloc[5] = np.nan          # one-day gap: filled
    s.iloc[10:14] = np.nan      # four-day gap with limit 2: last two stay missing
    aligned, report = align_fred(s, SESSIONS, limit=2)

    assert aligned.iloc[5] == s.iloc[4]
    assert aligned.iloc[10] == aligned.iloc[11] == s.iloc[9]
    assert aligned.iloc[12:14].isna().all()
    assert report["filled"] == 3
    assert len(report["still_missing"]) == 2


def test_align_fred_never_fills_backward():
    s = pd.Series(1.0, index=SESSIONS[5:], name="X")
    aligned, report = align_fred(s, SESSIONS, limit=5)
    assert aligned.iloc[:5].isna().all()
    assert report["still_missing"] == []  # days before the first observation don't count


def test_clean_prices_flags_problems_without_changing_data():
    close = pd.Series(100.0, index=SESSIONS)
    df = pd.DataFrame({"open": close, "high": close + 1, "low": close - 1,
                       "close": close, "volume": 1000})
    df.iloc[3, df.columns.get_loc("high")] = 98   # high below low
    df.iloc[4, df.columns.get_loc("volume")] = 0
    df = df.drop(SESSIONS[7])                      # missing session

    out, report = clean_prices(df, SESSIONS)

    assert report["high_below_low"] == [SESSIONS[3].date()]
    assert report["zero_volume"] == [SESSIONS[4].date()]
    assert report["missing_sessions"] == [SESSIONS[7].date()]
    assert out.index.equals(SESSIONS)
    assert out.iloc[3]["high"] == 98
    assert np.isnan(out.iloc[7]["ret"]) and np.isnan(out.iloc[8]["ret"])
