import numpy as np
import pandas as pd
import pytest

from cvar import config
from cvar.evaluation import paper_setup
from cvar.models.train import TrainConfig

TINY = TrainConfig(hidden=4, max_epochs=2, patience=1, seeds=(0,))


def test_paper_split_is_80_20_and_ordered():
    index = pd.bdate_range("2012-06-01", "2024-06-28")
    s = paper_setup.paper_split(index)
    days = index[(index >= "2013-01-01") & (index <= "2023-12-31")]
    assert s.test_start == days[int(0.8 * len(days))]
    assert s.train_end < s.stop_end < s.test_start
    assert (s.stop_end - days[0]).days > 0
    n_train = int((days <= s.train_end).sum())
    n_stop = int(((days > s.train_end) & (days <= s.stop_end)).sum())
    assert n_stop / (n_train + n_stop) == pytest.approx(0.1, abs=0.01)


def test_garch_paper_forecasts_use_only_data_before_the_test_for_the_fit(monkeypatch):
    rng = np.random.default_rng(0)
    index = pd.bdate_range("2013-01-01", "2023-12-29")
    r, var = np.zeros(len(index)), np.ones(len(index))
    for t in range(1, len(index)):
        var[t] = 0.1 + 0.2 * r[t - 1] ** 2 + 0.7 * var[t - 1]
        r[t] = np.sqrt(var[t]) * rng.standard_normal()
    table = pd.DataFrame({"ret": r}, index=index)
    split = paper_setup.paper_split(index)
    dates = index[index > index[100]]

    base = paper_setup.garch_paper_forecasts(table, split, dates)
    k = int(np.searchsorted(dates, split.test_start)) + 50
    shocked = table.copy()
    shocked.loc[dates[k]:, "ret"] *= 3
    after = paper_setup.garch_paper_forecasts(shocked, split, dates)

    # Same fitted parameters; sigma identical up to the day before the shock.
    assert after["nu"].iloc[0] == base["nu"].iloc[0] and after["lam"].iloc[0] == base["lam"].iloc[0]
    np.testing.assert_allclose(after["sigma"].iloc[:k + 1], base["sigma"].iloc[:k + 1], rtol=1e-8)
    assert not np.allclose(after["sigma"].iloc[k + 1:k + 10], base["sigma"].iloc[k + 1:k + 10],
                           rtol=1e-3)


def test_lstm_paper_forecasts_cover_in_sample_then_test_and_ignore_the_future():
    rng = np.random.default_rng(1)
    index = pd.bdate_range("2012-06-01", "2024-03-29")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(index))))
    spread = np.abs(rng.normal(0, 0.005, len(index)))
    table = pd.DataFrame({"open": close, "high": close * (1 + spread), "low": close * (1 - spread),
                          "close": close, "volume": 1000}, index=index)
    table["ret"] = 100 * np.log(table["close"]).diff()
    split = paper_setup.paper_split(index)

    out = paper_setup.lstm_paper_forecasts(table, split, TINY)
    assert out.index.min() > pd.Timestamp(config.PAPER_START)
    assert out.index.max() <= pd.Timestamp(config.PAPER_END)
    assert (out.index[out.index <= split.stop_end]).size > 0 and (out.index >= split.test_start).any()
    assert np.isfinite(out[["mu", "sigma", "nu", "lam"]].to_numpy()).all()

    # Changing data from the middle of the test sample leaves earlier forecasts unchanged.
    cut = out.index[out.index >= split.test_start][100]
    shocked = table.copy()
    later = shocked.index >= cut
    shocked.loc[later, ["open", "high", "low", "close"]] *= 1.3
    shocked.loc[later, "ret"] *= 4
    after = paper_setup.lstm_paper_forecasts(shocked, split, TINY)
    early = out.index <= cut
    np.testing.assert_allclose(after.loc[early, "sigma"].to_numpy(), out.loc[early, "sigma"].to_numpy(),
                               rtol=1e-5)
    assert not np.allclose(after.loc[~early, "sigma"], out.loc[~early, "sigma"])
