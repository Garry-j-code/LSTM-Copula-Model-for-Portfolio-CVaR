"""NYSE trading calendar."""

import pandas as pd
import pandas_market_calendars as mcal


def nyse_sessions(start: str, end: str) -> pd.DatetimeIndex:
    """NYSE trading days from start to end, inclusive, as tz-naive dates."""
    days = mcal.get_calendar("NYSE").valid_days(start_date=start, end_date=end)
    return pd.DatetimeIndex(days).tz_localize(None).normalize().rename("date")
