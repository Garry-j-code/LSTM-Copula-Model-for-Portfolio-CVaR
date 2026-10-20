import numpy as np
import pandas as pd

from cvar import config
from cvar.data.dataset import Scaler, load_splits, make_windows
from cvar.data.features import build_features

LOOKBACK = 60
SPEC = ["F2", "F3"]  # every feature


def windows(table):
    return make_windows(build_features(table, SPEC), table["ret"], LOOKBACK)


def test_window_ends_the_day_before_the_forecast(table):
    X, y, dates = windows(table)
    features = build_features(table, SPEC)
    for i in (0, len(dates) // 2, len(dates) - 1):
        t = features.index.get_loc(dates[i])
        np.testing.assert_allclose(X[i], features.iloc[t - LOOKBACK:t].to_numpy(), rtol=1e-6)
        assert y[i] == np.float32(table["ret"].iloc[t])


def test_no_look_ahead(table):
    """Changing the data on day t must not change any input used to forecast day t."""
    X, y, dates = windows(table)
    k = 400
    day = table.index[k]

    shocked = table.copy()
    for col in ("open", "high", "low", "close"):
        shocked.loc[day:, col] *= 1.5
    for col in ("iv", "slope", "credit"):
        shocked.loc[day, col] += 10
    shocked["ret"] = 100 * np.log(shocked["close"]).diff()
    X2, y2, dates2 = windows(shocked)

    assert dates.equals(dates2)
    upto = dates <= day
    np.testing.assert_array_equal(X[upto], X2[upto])
    # Sanity check that the shock did reach the data: the target on day t
    # and the inputs for day t+1 both change.
    assert not np.array_equal(y, y2)
    assert not np.array_equal(X[~upto][0], X2[~upto][0])


def test_samples_with_missing_inputs_are_dropped(table):
    table = table.copy()
    table.iloc[300, table.columns.get_loc("iv")] = np.nan
    X, y, dates = windows(table)
    assert not np.isnan(X).any()
    # rows 300 (iv) and 301 (iv_chg) are missing, so forecasts for rows 301..361 have no sample.
    gap = table.index[301:362]
    assert not dates.isin(gap).any()


def test_scaler_uses_training_rows_only(table):
    features = build_features(table, SPEC)
    scaler = Scaler().fit(features, config.TRAIN_END)

    changed = features.copy()
    changed.loc[changed.index > config.TRAIN_END] *= 100
    scaler2 = Scaler().fit(changed, config.TRAIN_END)

    pd.testing.assert_series_equal(scaler.mean, scaler2.mean)
    pd.testing.assert_series_equal(scaler.std, scaler2.std)


def test_splits_are_ordered_and_within_bounds(table):
    splits, _ = load_splits(table, "F1")
    train, val, test = splits["train"], splits["val"], splits["test"]
    assert len(train.y) and len(val.y) and len(test.y)
    assert train.dates.max() <= pd.Timestamp(config.TRAIN_END) < val.dates.min()
    assert val.dates.max() <= pd.Timestamp(config.VAL_END) < test.dates.min()
    assert train.X.shape[1:] == (config.LOOKBACK, len(config.F1))


def test_targets_are_unscaled_returns(table):
    splits, _ = load_splits(table, "F0")
    val = splits["val"]
    expected = table["ret"].reindex(val.dates).to_numpy(np.float32)
    np.testing.assert_array_equal(val.y, expected)
