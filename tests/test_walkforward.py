import numpy as np
import pandas as pd

from cvar.data.dataset import load_splits
from cvar.evaluation.walkforward import Fold, fold_splits, make_folds


def test_make_folds():
    folds = make_folds(2013, 2018)
    assert [f.score_year for f in folds] == list(range(2013, 2019))
    assert (folds[0].train_end, folds[0].stop_end, folds[0].score_end) == \
        ("2011-12-31", "2012-12-31", "2013-12-31")


def test_fold_windows_are_ordered_and_disjoint(table):
    # The synthetic table runs 2015 to mid-2019.
    splits = fold_splits(table, "F1", Fold(2018))
    train, stop, score = splits["train"], splits["stop"], splits["score"]

    assert train.dates.max() <= pd.Timestamp("2016-12-31") < stop.dates.min()
    assert stop.dates.max() <= pd.Timestamp("2017-12-31") < score.dates.min()
    assert score.dates.max() <= pd.Timestamp("2018-12-31")
    assert score.dates.min().year == score.dates.max().year == 2018


def test_fold_scaler_ignores_later_years(table):
    later = table.copy()
    later.loc["2017-01-01":, ["open", "high", "low", "close"]] *= 3
    later["ret"] = 100 * np.log(later["close"]).diff()

    a = fold_splits(table, "F1", Fold(2018))["train"]
    b = fold_splits(later, "F1", Fold(2018))["train"]
    np.testing.assert_array_equal(a.X, b.X)


def test_load_splits_end_bounds_test(table):
    splits, _ = load_splits(table, "F0", end="2019-03-31")
    assert splits["test"].dates.max() <= pd.Timestamp("2019-03-31")
    full, _ = load_splits(table, "F0")
    assert full["test"].dates.max() == table.index[-1]
