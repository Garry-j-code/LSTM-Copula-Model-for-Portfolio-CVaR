import numpy as np
import pandas as pd
import pytest

from cvar import config
from cvar.evaluation import runs
from cvar.evaluation.walkforward import Fold
from cvar.models.copula import Forecasts
from cvar.models.train import TrainConfig

TINY = TrainConfig(hidden=4, max_epochs=2, patience=1, seeds=(0, 1))


def test_period_folds_split_selection_and_test_without_overlap():
    selection = [f.score_year for f in runs.period_folds("selection")]
    test = [f.score_year for f in runs.period_folds("test")]
    assert selection == [2013, 2014, 2015, 2016, 2017, 2018]
    assert test[0] == 2019 and test[-1] == 2026
    assert not set(selection) & set(test)
    with pytest.raises(ValueError):
        runs.period_folds("both")


def test_lstm_forecasts_score_only_the_fold_year_and_are_finite(table):
    out = runs.lstm_forecasts(table, "F0", [Fold(2018)], TINY)
    assert out.index.year.unique().tolist() == [2018]
    assert np.isfinite(out[["mu", "sigma", "nu", "lam"]].to_numpy()).all()
    assert (out["sigma"] > 0).all() and (out["nu"] > 2).all()
    assert out["fold"].unique().tolist() == [2018]


def test_lstm_forecasts_do_not_depend_on_data_after_the_day_forecast():
    from conftest import make_table
    table = make_table()
    base = runs.lstm_forecasts(table, "F1", [Fold(2018)], TINY)

    # Change everything from July 2018: earlier 2018 forecasts only use data before
    # that, the scaler sees up to 2016 and early stopping up to 2017.
    shocked = table.copy()
    later = shocked.index >= "2018-07-01"
    shocked.loc[later, ["open", "high", "low", "close"]] *= 1.5
    shocked.loc[later, "ret"] = shocked.loc[later, "ret"] * 4
    after = runs.lstm_forecasts(shocked, "F1", [Fold(2018)], TINY)

    early = base.index < "2018-07-01"
    np.testing.assert_allclose(after.loc[early, ["mu", "sigma"]].to_numpy(),
                               base.loc[early, ["mu", "sigma"]].to_numpy(), rtol=1e-5)
    assert not np.allclose(after.loc[~early, "sigma"], base.loc[~early, "sigma"])


def test_scored_dates_match_the_folds(table):
    dates = runs.scored_dates(table, [Fold(2017), Fold(2018)])
    assert dates.min() >= pd.Timestamp("2017-01-01") and dates.max() <= pd.Timestamp("2018-12-31")
    assert dates.is_monotonic_increasing and dates.is_unique


def test_forecast_cache_round_trip(table, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    table.to_parquet(tmp_path / "AAA.parquet")
    monkeypatch.setattr(runs, "period_folds", lambda period: [Fold(2018)])
    path = runs.make_forecasts("selection", "F0", "AAA", TINY)
    assert path.exists()
    mtime = path.stat().st_mtime_ns
    assert runs.make_forecasts("selection", "F0", "AAA", TINY) == path
    assert path.stat().st_mtime_ns == mtime                      # cached, not recomputed
    fc = runs.load_forecasts("F0", ["AAA"], ["selection"])
    assert isinstance(fc, Forecasts) and list(fc.sigma.columns) == ["AAA"]


def test_model_list_is_the_proposals_grid():
    assert len(runs.MODELS) == 13        # B1, B2 x2, B3 x2, F0-F3 x 2 copulas
    assert runs.MODELS[0] == "B1" and "F3-t" in runs.MODELS and "B3-gaussian" in runs.MODELS


def test_risk_dates_start_after_a_full_window(table):
    idx = pd.bdate_range("2013-01-02", "2020-06-30")
    frame = pd.DataFrame({p: 1.0 for p in ("mu", "sigma", "nu", "lam")}, index=idx)
    fc = Forecasts.from_assets({"A": frame})
    sel = runs.risk_dates("selection", fc, window=500)
    assert sel[0] == idx[500]
    test = runs.risk_dates("test", fc)
    assert test[0] >= pd.Timestamp("2019-01-01") and test[-1] == idx[-1]
