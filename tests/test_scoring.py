import numpy as np
import pandas as pd
import pytest
from scipy import stats

from cvar.evaluation import scoring
from cvar.models.copula import Forecasts, RiskForecasts
from cvar.models.skewt import skewt_ppf

NU, LAM = 6.0, -0.2


def make_forecasts(index, cols, sigma=1.0):
    frame = pd.DataFrame({"mu": 0.0, "sigma": sigma, "nu": NU, "lam": LAM}, index=index)
    return Forecasts.from_assets({c: frame for c in cols})


def test_marginal_nll_is_lower_for_the_true_volatility_and_diagnostics_are_fine():
    rng = np.random.default_rng(0)
    index = pd.bdate_range("2016-01-04", periods=1500)
    returns = pd.DataFrame(skewt_ppf(rng.random((1500, 2)), NU, LAM), index=index, columns=["A", "B"])
    daily = {"F0": scoring.marginal_daily(returns, make_forecasts(index, ["A", "B"]), index),
             "GARCH": scoring.marginal_daily(returns, make_forecasts(index, ["A", "B"], 2.0), index)}
    out = scoring.marginal_tables(daily)
    assert (out["nll"]["F0"] < out["nll"]["GARCH"]).all()
    assert list(out["nll"].index) == ["A", "B", "all assets"]
    diff = out["dm"].loc[("F0 - GARCH", "all assets")]
    assert diff["NLL diff"] < 0 and diff["DM t-stat"] < -5
    # With the true model, PITs are uniform and nothing is left in the residuals.
    assert (out["diagnostics"].loc["F0"]["PIT KS p"] > 0.001).all()
    assert list(out["diagnostics"].columns)[0].startswith("LB(")


def make_risk(rng, scale=1.0, days=400, n=1000):
    """Portfolio losses N(0,1) and forecasts from N(0, scale^2) draws."""
    index = pd.bdate_range("2017-01-02", periods=days)
    draws = scale * rng.standard_normal((days, n))
    from cvar.risk import var_es
    table = pd.DataFrame({"loss": rng.standard_normal(days)}, index=index)
    for level, tag in ((0.95, "95"), (0.99, "99")):
        var, es = var_es(draws, level)
        table[f"var{tag}"], table[f"es{tag}"] = var, es
    return RiskForecasts(table, draws.astype(np.float32))


def test_backtest_table_accepts_right_forecasts_and_rejects_understated_risk():
    rng = np.random.default_rng(1)
    risks = {"right": make_risk(rng), "narrow": make_risk(rng, scale=0.5)}
    out = scoring.backtest_table(risks, n_sim=500)
    assert list(out.columns) == ["days", "breaches", "expected", "Kupiec p",
                                 "Christoffersen ind p", "Christoffersen cc p", "Z2", "Z2 p", "FZ0"]
    assert out.loc[("right", "95%"), "Kupiec p"] > 0.001
    assert out.loc[("narrow", "95%"), "Kupiec p"] < 1e-6
    assert out.loc[("narrow", "99%"), "Z2"] > 0 and out.loc[("narrow", "99%"), "Z2 p"] < 0.01
    assert out.loc[("right", "99%"), "FZ0"] < out.loc[("narrow", "99%"), "FZ0"]
    assert out.loc[("right", "95%"), "days"] == 400


def test_backtest_table_window_restricts_days():
    risks = {"m": make_risk(np.random.default_rng(2))}
    out = scoring.backtest_table(risks, window=("2017-03-01", "2017-04-28"), n_sim=200)
    assert out.loc[("m", "95%"), "days"] == 43


def test_fz0_comparison_ranks_the_better_model_first():
    rng = np.random.default_rng(3)
    good, bad = make_risk(rng), make_risk(rng, scale=0.5)
    bad.table["loss"] = good.table["loss"]
    out = scoring.fz0_comparisons({"F1-t": good, "F0-t": bad}, [("F1-t", "F0-t"), ("F9-t", "F0-t")])
    row = out.loc[("F1-t - F0-t", "99%")]
    assert row["FZ0 diff"] < 0 and row["DM t-stat"] < -2 and row["p"] < 0.05
    assert len(out) == 2                      # the pair with a missing model is skipped


def test_model_pairs_cover_the_proposals_comparisons():
    pairs = scoring.model_pairs()
    for expected in (("F0-t", "B3-t"), ("F1-gaussian", "F0-gaussian"), ("F3-t", "F1-t"),
                     ("B3-t", "B2-t"), ("F2-t", "F2-gaussian")):
        assert expected in pairs
