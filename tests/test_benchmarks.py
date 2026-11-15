import numpy as np
import pandas as pd
import pytest

from cvar.models.benchmarks import copula_empirical, garch_copula, historical_simulation
from cvar.models.copula import portfolio_loss, rolling_risk
from cvar.models.garch import garch_monthly

WINDOW = 60


def make_returns(days=200, seed=0, cols=("A", "B")):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2016-01-04", periods=days)
    return pd.DataFrame(rng.standard_t(5, (days, len(cols))), index=index, columns=list(cols))


def test_historical_simulation_matches_a_direct_loop():
    returns = make_returns()
    dates = returns.index[WINDOW:]
    risk = historical_simulation(returns, dates, window=WINDOW)
    loss = portfolio_loss(returns.to_numpy())
    for k in (0, 7, len(dates) - 1):
        p = WINDOW + k
        past = loss[p - WINDOW:p]
        var = np.quantile(past, 0.99)
        assert risk.table["var99"].iloc[k] == pytest.approx(var)
        assert risk.table["es99"].iloc[k] == pytest.approx(past[past >= var].mean())
        assert risk.table["loss"].iloc[k] == pytest.approx(loss[p])
    assert list(risk.table.columns) == ["loss", "var95", "es95", "var99", "es99"]


def test_historical_simulation_uses_only_earlier_days():
    returns = make_returns()
    dates = returns.index[WINDOW:]
    base = historical_simulation(returns, dates, window=WINDOW).table
    t0 = 30
    shocked = returns.copy()
    shocked.iloc[WINDOW + t0:] *= 5
    after = historical_simulation(shocked, dates, window=WINDOW).table
    cols = ["var95", "es95", "var99", "es99"]
    pd.testing.assert_frame_equal(after.iloc[:t0 + 1][cols], base.iloc[:t0 + 1][cols])
    assert not np.allclose(after.iloc[t0 + 1:]["var95"], base.iloc[t0 + 1:]["var95"])


def test_historical_simulation_keeps_the_scenarios():
    returns = make_returns()
    dates = returns.index[WINDOW:WINDOW + 3]
    risk = historical_simulation(returns, dates, window=WINDOW, keep_draws=True)
    assert risk.draws.shape == (3, WINDOW)
    with pytest.raises(ValueError):
        historical_simulation(returns, returns.index[:5], window=WINDOW)


def test_copula_empirical_is_the_rolling_copula_without_forecasts():
    returns = make_returns()
    dates = returns.index[WINDOW:WINDOW + 5]
    kw = dict(window=WINDOW, n_sim=500)
    pd.testing.assert_frame_equal(copula_empirical(returns, dates, "gaussian", **kw).table,
                                  rolling_risk(returns, dates, "gaussian", None, **kw).table)


def clustered_table(days=450, seed=0):
    """A table with volatility clustering, so GARCH's sigma responds to returns."""
    rng = np.random.default_rng(seed)
    r, var = np.zeros(days), np.ones(days)
    for t in range(1, days):
        var[t] = 0.1 + 0.25 * r[t - 1] ** 2 + 0.65 * var[t - 1]
        r[t] = np.sqrt(var[t]) * rng.standard_normal()
    index = pd.bdate_range("2016-01-04", periods=days)
    return pd.DataFrame({"ret": r}, index=index)


def test_garch_monthly_refits_each_month_on_earlier_data_only():
    table = clustered_table()
    dates = table.index[300:]
    base = garch_monthly(table, dates)
    months = dates.to_period("M")
    first = next(i for i in range(1, len(dates)) if months[i] != months[i - 1])
    t0 = first + 5                                    # mid-month, after the month's refit
    shocked = table.copy()
    shocked.loc[dates[t0]:, "ret"] *= 3
    after = garch_monthly(shocked, dates)

    # Up to day t0 nothing changes: forecasts and that month's parameters only saw earlier data.
    pd.testing.assert_frame_equal(after.iloc[:t0 + 1], base.iloc[:t0 + 1], rtol=1e-8, atol=1e-8)
    # The shock does move later forecasts (so the check above is not vacuous).
    assert not np.allclose(after["sigma"].iloc[t0 + 1:t0 + 5], base["sigma"].iloc[t0 + 1:t0 + 5],
                           rtol=1e-3)
    # The next month's refit sees the shocked data, so its shape parameters move.
    nxt = next(i for i in range(t0, len(dates)) if months[i] != months[t0])
    assert after["nu"].iloc[nxt] != base["nu"].iloc[nxt]
    # Within a month the shape parameters are constant.
    assert base["nu"].iloc[:first].nunique() == 1


def test_garch_copula_runs_and_uses_only_earlier_days():
    tables = {"A": clustered_table(seed=1), "B": clustered_table(seed=2)}
    dates = tables["A"].index[380:392]
    kw = dict(window=WINDOW, n_sim=300)
    base = garch_copula(tables, dates, "gaussian", **kw).table
    assert np.isfinite(base.to_numpy()).all()
    assert (base["es99"] >= base["var99"]).all()

    t0 = 6
    shocked = {k: v.copy() for k, v in tables.items()}
    for v in shocked.values():
        v.loc[dates[t0]:, "ret"] *= 4
    after = garch_copula(shocked, dates, "gaussian", **kw).table
    cols = ["var95", "es95", "var99", "es99"]
    pd.testing.assert_frame_equal(after.iloc[:t0 + 1][cols], base.iloc[:t0 + 1][cols])
    assert not np.allclose(after.iloc[t0 + 1:]["var95"], base.iloc[t0 + 1:]["var95"])
