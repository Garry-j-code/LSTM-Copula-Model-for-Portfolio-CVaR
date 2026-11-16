import numpy as np
import pandas as pd
import pytest

from cvar.evaluation import tails
from cvar.models.skewt import skewt_ppf

NU, LAM = 6.0, -0.2


def sample(n, nu, lam, seed, scale=1.0):
    return scale * skewt_ppf(np.random.default_rng(seed).random(n), nu, lam)


def test_shape_by_year_averages_within_calendar_years():
    index = pd.bdate_range("2018-01-01", "2019-12-31")
    frame = pd.DataFrame({"nu": np.where(index.year == 2018, 5.0, 7.0), "lam": -0.1}, index=index)
    out = tails.shape_by_year(frame)
    assert out["nu"].to_dict() == {2018: 5.0, 2019: 7.0}
    assert out["lam"].to_dict() == {2018: -0.1, 2019: -0.1}


def test_lr_test_keeps_its_size_when_the_shape_is_right():
    p = [tails.shape_lr_test(sample(250, NU, LAM, s), NU, LAM)[1] for s in range(150)]
    assert np.mean(np.array(p) < 0.05) < 0.12          # about 5%, with room for noise


def test_lr_test_ignores_a_wrong_volatility_level():
    # The scale is freed, so a residual series with the wrong variance is not a shape change.
    p = [tails.shape_lr_test(sample(250, NU, LAM, s, scale=1.8), NU, LAM)[1] for s in range(150)]
    assert np.mean(np.array(p) < 0.05) < 0.12


def test_lr_test_detects_much_heavier_tails():
    z = sample(1500, 3.0, LAM, seed=1)                  # nu 3 against an assumed nu of 12
    stat, p = tails.shape_lr_test(z, 12.0, LAM)
    assert p < 0.001 and stat > 10


def test_lr_test_detects_a_changed_skew():
    z = sample(3000, NU, 0.6, seed=2)                   # right-skewed against an assumed left skew
    assert tails.shape_lr_test(z, NU, LAM)[1] < 0.001


def test_tail_rates_on_a_known_sample():
    u = np.array([0.005, 0.02, 0.5, 0.97, 0.995])
    got = tails.tail_rates(u)
    assert got == {"lower 1%": 0.2, "lower 5%": 0.4, "upper 1%": 0.2, "upper 5%": 0.4}


def test_tail_rates_of_calibrated_pits_are_nominal_and_the_binomial_test_agrees():
    u = np.random.default_rng(3).random(200_000)
    rates = tails.tail_rates(u)
    assert rates["lower 5%"] == pytest.approx(0.05, abs=0.002)
    assert rates["upper 1%"] == pytest.approx(0.01, abs=0.001)
    assert tails.tail_rate_pvalue(u, 0.05, "lower") > 0.01
    # A PIT series that lands in the lower tail twice as often is rejected.
    assert tails.tail_rate_pvalue(np.random.default_rng(4).random(5000) ** 1.3, 0.05, "lower") < 1e-6
