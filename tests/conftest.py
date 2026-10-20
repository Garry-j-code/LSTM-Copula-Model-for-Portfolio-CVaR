import numpy as np
import pandas as pd
import pytest


def make_table(seed: int = 0) -> pd.DataFrame:
    """Synthetic cleaned asset table, shaped like data/processed/<TICKER>.parquet.

    It spans config.TRAIN_END and config.VAL_END so every split is non-empty.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", "2019-06-30", name="date")
    n = len(dates)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    spread = np.abs(rng.normal(0, 0.005, n))
    table = pd.DataFrame({
        "open": close,
        "high": close * (1 + spread),
        "low": close * (1 - spread),
        "close": close,
        "volume": rng.integers(1_000, 10_000, n),
        "iv": 15 + rng.normal(0, 1, n).cumsum() * 0.1,
        "slope": 1 + rng.normal(0, 0.02, n).cumsum(),
        "credit": 2 + rng.normal(0, 0.02, n).cumsum(),
    }, index=dates)
    table["ret"] = 100 * np.log(table["close"]).diff()
    return table


@pytest.fixture
def table() -> pd.DataFrame:
    return make_table()
