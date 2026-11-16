import numpy as np
import pandas as pd
import pytest
from scipy import stats

from cvar.evaluation.backtests import hits, kupiec_pof
from cvar.models.copula import (Forecasts, empirical_ppf, fit_copula, forecast_frame, pits,
                                portfolio_loss, pseudo_observations, rolling_risk)
from cvar.models.skewt import skewt_cdf, skewt_ppf

RHO = np.array([[1.0, 0.5, 0.2], [0.5, 1.0, 0.3], [0.2, 0.3, 1.0]])


def gaussian_copula_sample(n, rng, rho=RHO):
    return stats.norm.cdf(rng.multivariate_normal(np.zeros(len(rho)), rho, n))


def test_gaussian_fit_recovers_the_correlation():
    u = gaussian_copula_sample(3000, np.random.default_rng(0))
    sigma = np.asarray(fit_copula(u, "gaussian").sigma)
    np.testing.assert_allclose(sigma, RHO, atol=0.05)


def test_t_fit_recovers_correlation_and_degrees_of_freedom():
    z = stats.multivariate_t(shape=RHO, df=4).rvs(4000, random_state=1)
    copula = fit_copula(stats.t.cdf(z, 4), "t")
    np.testing.assert_allclose(np.asarray(copula.sigma), RHO, atol=0.05)
    assert copula.params.df == pytest.approx(4, abs=1.0)


def test_fit_uses_the_pits_as_given_not_their_ranks():
    # Squaring the PITs keeps every rank but changes the values, so the fit differs only
    # if the values are used as they are.
    u = gaussian_copula_sample(1000, np.random.default_rng(2))
    a = np.asarray(fit_copula(u, "gaussian").sigma)
    b = np.asarray(fit_copula(u ** 2, "gaussian").sigma)
    assert not np.allclose(a, b, atol=1e-3)


def test_simulated_draws_have_uniform_margins_and_the_fitted_dependence():
    u = gaussian_copula_sample(3000, np.random.default_rng(3))
    draws = fit_copula(u, "gaussian").random(20_000, seed=0)
    assert draws.shape == (20_000, 3)
    for j in range(3):
        assert stats.kstest(draws[:, j], "uniform").pvalue > 0.001
    tau = stats.kendalltau(draws[:, 0], draws[:, 1])[0]
    assert tau == pytest.approx(2 / np.pi * np.arcsin(0.5), abs=0.02)


def test_unknown_family_is_rejected():
    with pytest.raises(ValueError):
        fit_copula(np.full((10, 2), 0.5), "clayton")


def test_pseudo_observations_are_scaled_ranks():
    np.testing.assert_allclose(pseudo_observations(np.array([[3.0], [1.0], [2.0]])),
                               [[0.75], [0.25], [0.5]])


def test_empirical_ppf_interpolates_and_caps_at_the_extremes():
    window = np.array([[10.0], [30.0], [20.0], [40.0]])    # plotting positions 0.2 .. 0.8
    got = empirical_ppf(np.array([[0.2], [0.5], [0.6], [0.01], [0.99]]), window)[:, 0]
    np.testing.assert_allclose(got, [10, 25, 30, 10, 40])


def test_portfolio_loss_averages_simple_returns():
    # +10% and -10% log returns are +10.517% and -9.516% simple, so the average gain is 0.5005%.
    expected = -100 * (np.exp(0.1) - 1 + np.exp(-0.1) - 1) / 2
    assert portfolio_loss(np.array([[10.0, -10.0]]))[0] == pytest.approx(expected)
    assert portfolio_loss(np.array([[10.0, -10.0]]))[0] == pytest.approx(-0.5005, abs=1e-4)
    assert portfolio_loss(np.zeros((2, 4))).tolist() == [0.0, 0.0]


def test_pits_invert_the_forecast_quantile_function():
    f = {"mu": np.array([0.1, -0.2]), "sigma": np.array([1.5, 0.7]),
         "nu": np.array([6.0, 5.0]), "lam": np.array([-0.2, -0.1])}
    u = np.array([0.03, 0.8])
    r = f["mu"] + f["sigma"] * skewt_ppf(u, f["nu"], f["lam"])
    np.testing.assert_allclose(pits(r, f), u)


def test_forecasts_keep_common_dates_and_asset_order():
    dates = pd.bdate_range("2020-01-01", periods=5)
    a = forecast_frame(dates, {"mu": 0.0, "sigma": 1.0, "nu": 6.0, "lam": -0.1})
    b = forecast_frame(dates[1:], {"mu": 0.5, "sigma": 2.0, "nu": 5.0, "lam": 0.0})
    fc = Forecasts.from_assets({"B": b, "A": a})
    assert list(fc.sigma.columns) == ["B", "A"]
    assert fc.sigma.index.equals(dates[1:])
    assert fc.sigma.iloc[0].tolist() == [2.0, 1.0]


# --- rolling risk -----------------------------------------------------------

NU, LAM, WINDOW = 6.0, -0.2, 250


def synthetic(days=620, seed=0, sigma=1.0):
    """Assets with skewed-t shocks, a Gaussian copula and the true forecasts."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2016-01-04", periods=days)
    cols = ["A", "B", "C"]
    z = skewt_ppf(gaussian_copula_sample(days, rng), NU, LAM)
    returns = pd.DataFrame(sigma * z, index=index, columns=cols)
    frame = pd.DataFrame({"mu": 0.0, "sigma": sigma, "nu": NU, "lam": LAM}, index=index)
    return returns, Forecasts.from_assets({c: frame for c in cols})


@pytest.mark.parametrize("family", ["gaussian", "t"])
@pytest.mark.parametrize("marginals", ["forecast", "empirical"])
def test_rolling_risk_is_calibrated_when_the_model_is_right(family, marginals):
    returns, forecasts = synthetic()
    dates = returns.index[WINDOW:]
    risk = rolling_risk(returns, dates, family, forecasts if marginals == "forecast" else None,
                        window=WINDOW, n_sim=2000)
    table = risk.table
    assert list(table.columns) == ["loss", "var95", "es95", "var99", "es99"]
    assert (table["es95"] > table["var95"]).all() and (table["var99"] > table["var95"]).all()
    # Breach counts over about 370 days: the 95% rate must be plausible (p > 0.001).
    assert kupiec_pof(hits(table["loss"], table["var95"]), 0.95).pvalue > 0.001


def test_rolling_risk_scales_with_volatility():
    returns, forecasts = synthetic()
    wide, wide_fc = synthetic(sigma=3.0)
    dates = returns.index[WINDOW:WINDOW + 40]
    a = rolling_risk(returns, dates, "gaussian", forecasts, window=WINDOW, n_sim=2000).table
    b = rolling_risk(wide, dates, "gaussian", wide_fc, window=WINDOW, n_sim=2000).table
    assert (b["var95"].mean() / a["var95"].mean()) == pytest.approx(3.0, rel=0.1)


def test_rolling_risk_keeps_draws_that_match_the_table():
    returns, forecasts = synthetic()
    dates = returns.index[WINDOW:WINDOW + 5]
    risk = rolling_risk(returns, dates, "gaussian", forecasts, window=WINDOW, n_sim=1000,
                        keep_draws=True)
    assert risk.draws.shape == (5, 1000)
    np.testing.assert_allclose(np.quantile(risk.draws, 0.99, axis=1), risk.table["var99"],
                               rtol=1e-4)


def test_rolling_risk_is_reproducible():
    returns, forecasts = synthetic()
    dates = returns.index[WINDOW:WINDOW + 5]
    kw = dict(window=WINDOW, n_sim=500)
    pd.testing.assert_frame_equal(rolling_risk(returns, dates, "t", forecasts, **kw).table,
                                  rolling_risk(returns, dates, "t", forecasts, **kw).table)


def test_rolling_risk_needs_enough_history_and_forecasts():
    returns, forecasts = synthetic()
    with pytest.raises(ValueError, match="days of returns"):
        rolling_risk(returns, returns.index[10:12], "gaussian", forecasts, window=WINDOW)
    missing = Forecasts(*(getattr(forecasts, p).iloc[100:] for p in ("mu", "sigma", "nu", "lam")))
    with pytest.raises(ValueError, match="missing forecasts"):
        rolling_risk(returns, returns.index[WINDOW:WINDOW + 2], "gaussian", missing,
                     window=WINDOW)


@pytest.mark.parametrize("marginals", ["forecast", "empirical"])
@pytest.mark.parametrize("where", ["month start", "mid month"])
def test_no_look_ahead(marginals, where):
    """Changing data from day t0 on must not change the risk forecasts for days up to t0."""
    returns, forecasts = synthetic(days=420)
    dates = returns.index[WINDOW:]
    months = dates.to_period("M")
    first = [i for i in range(1, len(dates)) if months[i] != months[i - 1]][1]
    t0 = first if where == "month start" else first + 8
    use = forecasts if marginals == "forecast" else None
    kw = dict(window=WINDOW, n_sim=500)
    base = rolling_risk(returns, dates, "gaussian", use, **kw).table

    shocked = returns.copy()
    shocked.iloc[WINDOW + t0:] *= 5
    sf = Forecasts(*(getattr(forecasts, p).copy() for p in ("mu", "sigma", "nu", "lam")))
    sf.sigma.iloc[WINDOW + t0 + 1:] *= 5
    after = rolling_risk(shocked, dates, "gaussian", sf if use else None, **kw).table

    cols = ["var95", "es95", "var99", "es99"]
    pd.testing.assert_frame_equal(after.iloc[:t0 + 1][cols], base.iloc[:t0 + 1][cols])
    assert (after.iloc[:t0]["loss"] == base.iloc[:t0]["loss"]).all()
    # The shock does reach later days (so the check above is not vacuous).
    assert not np.allclose(after.iloc[t0 + 1:t0 + 25]["var95"], base.iloc[t0 + 1:t0 + 25]["var95"])


# --- static copula (the reference paper's setup) ----------------------------

def test_static_risk_is_calibrated_and_uses_one_copula_fit_on_earlier_days():
    from cvar.models.copula import static_risk
    returns, forecasts = synthetic()
    fit_dates, dates = returns.index[:300], returns.index[300:]
    risk = static_risk(returns, dates, "t", forecasts, fit_dates, n_sim=2000)
    assert list(risk.table.columns) == ["loss", "var95", "es95", "var99", "es99"]
    assert kupiec_pof(hits(risk.table["loss"], risk.table["var95"]), 0.95).pvalue > 0.001

    # Shocking returns from the middle of the test sample changes nothing before it.
    t0 = 100
    shocked = returns.copy()
    shocked.iloc[300 + t0:] *= 5
    after = static_risk(shocked, dates, "t", forecasts, fit_dates, n_sim=2000)
    cols = ["var95", "es95", "var99", "es99"]
    pd.testing.assert_frame_equal(after.table.iloc[:t0 + 1][cols], risk.table.iloc[:t0 + 1][cols])
    assert (after.table["loss"].iloc[:t0] == risk.table["loss"].iloc[:t0]).all()


def test_static_risk_rejects_overlapping_fit_dates():
    from cvar.models.copula import static_risk
    returns, forecasts = synthetic(days=400)
    with pytest.raises(ValueError, match="before"):
        static_risk(returns, returns.index[200:], "gaussian", forecasts, returns.index[:250])
