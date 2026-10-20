import numpy as np

from cvar.models.garch import garch_forecasts


def test_garch_forecasts_use_only_past_data(table):
    # Returns with volatility clustering, so GARCH's sigma actually responds.
    rng = np.random.default_rng(0)
    r, var = np.zeros(len(table)), np.ones(len(table))
    for t in range(1, len(table)):
        var[t] = 0.05 + 0.1 * r[t - 1] ** 2 + 0.85 * var[t - 1]
        r[t] = np.sqrt(var[t]) * rng.standard_normal()
    table = table.assign(ret=r)
    dates = table.loc["2018-01-01":"2018-12-31"].index
    base = garch_forecasts(table, dates)

    # Shock returns from mid-2018 on: earlier forecasts and the fitted parameters,
    # which only use data before 2018, must not change.
    k = 120
    shocked = table.copy()
    shocked.loc[dates[k]:, "ret"] *= 3
    after = garch_forecasts(shocked, dates)

    np.testing.assert_allclose(after["sigma"][:k + 1], base["sigma"][:k + 1])
    assert (after["nu"], after["lam"]) == (base["nu"], base["lam"])
    assert not np.allclose(after["sigma"][k + 1:], base["sigma"][k + 1:])
