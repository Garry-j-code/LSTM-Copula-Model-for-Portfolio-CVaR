import numpy as np
import pytest
from scipy import stats

from cvar.evaluation.backtests import (acerbi_szekely_z2, christoffersen_conditional_coverage,
                                       christoffersen_independence, fz0_loss, hits, kupiec_pof,
                                       transition_counts, z2_test)
from cvar.evaluation.metrics import dm_test
from cvar.risk import var_es


def _hits(n: int, positions: list[int]) -> np.ndarray:
    h = np.zeros(n, dtype=bool)
    h[positions] = True
    return h


def test_hits_are_strict_exceedances():
    np.testing.assert_array_equal(hits([1.0, 2.0, 3.0], [2.0, 2.0, 2.0]), [False, False, True])


# --- var_es ---------------------------------------------------------------

def test_var_es_on_a_known_sample():
    draws = np.arange(1, 101, dtype=float)[None, :]   # 1..100
    var, es = var_es(draws, 0.95)
    assert var[0] == pytest.approx(95.05)
    assert es[0] == pytest.approx(np.mean([96, 97, 98, 99, 100]))


def test_var_es_matches_normal_formula():
    draws = np.random.default_rng(0).standard_normal((1, 2_000_000))
    var, es = var_es(draws, 0.99)
    assert var[0] == pytest.approx(stats.norm.ppf(0.99), abs=0.01)
    assert es[0] == pytest.approx(stats.norm.pdf(stats.norm.ppf(0.99)) / 0.01, abs=0.02)


# --- Kupiec ---------------------------------------------------------------

def test_kupiec_is_zero_when_breach_rate_is_exact():
    result = kupiec_pof(_hits(200, list(range(0, 200, 20))), 0.95)   # 10 of 200 = 5%
    assert result.stat == pytest.approx(0, abs=1e-12)
    assert result.pvalue == pytest.approx(1)


def test_kupiec_hand_value():
    # 5 breaches in 250 days at the 99% level: 2*(ll(5/250) - ll(0.01)) = 1.9568.
    result = kupiec_pof(_hits(250, [10, 60, 110, 160, 210]), 0.99)
    assert result.stat == pytest.approx(1.9568098, abs=1e-6)
    assert result.pvalue == pytest.approx(0.1618549, abs=1e-6)


def test_kupiec_handles_no_breaches():
    result = kupiec_pof(np.zeros(250, dtype=bool), 0.99)
    assert result.stat == pytest.approx(-2 * 250 * np.log(0.99))


def test_kupiec_rejects_a_wrong_rate_and_keeps_its_size():
    rng = np.random.default_rng(1)
    assert kupiec_pof(rng.random(2000) < 0.05, 0.99).pvalue < 1e-6
    reject = [kupiec_pof(rng.random(1000) < 0.05, 0.95).pvalue < 0.05 for _ in range(2000)]
    assert 0.03 < np.mean(reject) < 0.07


# --- Christoffersen -------------------------------------------------------

def test_transition_counts():
    # 0 0 1 1 0 1  ->  00, 01, 11, 10, 01
    assert transition_counts(np.array([0, 0, 1, 1, 0, 1], dtype=bool)) == (1, 2, 1, 1)


def test_independence_hand_value():
    # Transitions n00=90, n01=5, n10=4, n11=1 give LR_ind = 1.21299.
    # 0 x91 makes 90 x 00; then 1 0 | 1 1 0 | 1 0 | 1 0 | 1 adds 5 x 01, 4 x 10 and 1 x 11.
    hit = np.array([0] * 91 + [1, 0] + [1, 1, 0] + [1, 0] + [1, 0] + [1], dtype=bool)
    assert transition_counts(hit) == (90, 5, 4, 1)
    result = christoffersen_independence(hit)
    assert result.stat == pytest.approx(1.2129906, abs=1e-6)
    assert result.pvalue == pytest.approx(0.2707406, abs=1e-6)


def test_independence_is_zero_when_yesterday_does_not_matter():
    # P(breach | breach yesterday) = P(breach | no breach yesterday) = 0.2.
    hit = np.array([1] + [0] * 4 + [1, 0] + [0] * 3 + [1, 1, 0] + [0] * 3 + [1, 0] + [0] * 3,
                   dtype=bool)
    assert transition_counts(hit) == (12, 3, 4, 1)
    assert christoffersen_independence(hit).stat == pytest.approx(0, abs=1e-12)


def test_independence_detects_clustering_that_kupiec_misses():
    # Ten breaches in 1000 days is exactly the 99% rate, but they are all in a row.
    hit = _hits(1000, list(range(500, 510)))
    assert kupiec_pof(hit, 0.99).pvalue == pytest.approx(1)
    assert christoffersen_independence(hit).pvalue < 1e-6
    assert christoffersen_conditional_coverage(hit, 0.99).pvalue < 1e-6


def test_independence_is_zero_without_breaches():
    result = christoffersen_independence(np.zeros(100, dtype=bool))
    assert result.stat == 0 and result.pvalue == 1


def test_conditional_coverage_is_the_sum_with_two_degrees_of_freedom():
    hit = _hits(500, [10, 11, 12, 200, 350])
    cc = christoffersen_conditional_coverage(hit, 0.99)
    assert cc.stat == pytest.approx(kupiec_pof(hit, 0.99).stat
                                    + christoffersen_independence(hit).stat)
    assert cc.pvalue == pytest.approx(stats.chi2.sf(cc.stat, 2))


def test_independence_keeps_its_size_on_independent_breaches():
    # Breaches are frequent here so every transition count is large. With rare breaches
    # (5% of 1000 days: 8% rejection; 1% of 1900 days: 1.4%) the chi-squared
    # approximation is poor, and the test is unreliable at the 99% level.
    rng = np.random.default_rng(2)
    reject = [christoffersen_independence(rng.random(1000) < 0.2).pvalue < 0.05
              for _ in range(2000)]
    assert 0.03 < np.mean(reject) < 0.07


# --- Acerbi-Szekely Z2 ----------------------------------------------------

def test_z2_hand_value():
    # Breach on day 1 only: (3 / (0.05 * 2.5) + 0) / 2 - 1 = 11.
    z2 = acerbi_szekely_z2([3.0, 1.0], [2.0, 2.0], [2.5, 2.5], 0.95)
    assert z2 == pytest.approx(11.0)


def test_z2_is_zero_for_correct_forecasts_and_positive_when_cvar_is_too_small():
    losses = np.random.default_rng(3).standard_normal(1_000_000)
    var, es = stats.norm.ppf(0.95), stats.norm.pdf(stats.norm.ppf(0.95)) / 0.05
    ones = np.ones_like(losses)
    assert acerbi_szekely_z2(losses, var * ones, es * ones, 0.95) == pytest.approx(0, abs=0.02)
    # CVaR understated by 20%: breach-day losses are 1 / 0.8 = 1.25 times the forecast.
    assert acerbi_szekely_z2(losses, var * ones, 0.8 * es * ones, 0.95) == \
        pytest.approx(0.25, abs=0.03)


def test_z2_test_pvalue_is_roughly_uniform_when_forecasts_are_right():
    pvalues = []
    for seed in range(20):
        rng = np.random.default_rng(100 + seed)
        draws = rng.standard_normal((250, 500))
        pvalues.append(z2_test(rng.standard_normal(250), draws, 0.95, n_sim=400).pvalue)
    assert 0.3 < np.mean(pvalues) < 0.7


def test_z2_test_rejects_understated_risk():
    rng = np.random.default_rng(4)
    draws = rng.standard_normal((250, 500))
    result = z2_test(1.6 * rng.standard_normal(250), draws, 0.95, n_sim=400)
    assert result.stat > 0 and result.pvalue < 0.01


# --- FZ0 ------------------------------------------------------------------

def test_fz0_hand_values():
    # Breach: (3 - 2) / (0.05 * 2.5) + 2 / 2.5 + ln 2.5 - 1; no breach drops the first term.
    got = fz0_loss([3.0, 1.0], [2.0, 2.0], [2.5, 2.5], 0.95)
    np.testing.assert_allclose(got, [8.7162907, 0.7162907], atol=1e-6)


def test_fz0_is_minimized_by_the_true_var_and_cvar():
    losses = np.random.default_rng(5).standard_normal(400_000)
    var = stats.norm.ppf(0.95)
    es = stats.norm.pdf(var) / 0.05
    score = lambda v, e: fz0_loss(losses, np.full_like(losses, v),    # noqa: E731
                                  np.full_like(losses, e), 0.95).mean()
    best = score(var, es)
    for v, e in ((1.1 * var, es), (0.9 * var, es), (var, 1.1 * es), (var, 0.9 * es)):
        assert score(v, e) > best


def test_fz0_rejects_non_positive_cvar():
    with pytest.raises(ValueError):
        fz0_loss([1.0], [1.0], [0.0], 0.95)


def test_fz0_differences_feed_the_existing_dm_test():
    rng = np.random.default_rng(6)
    losses = rng.standard_normal(3000)
    var, es = stats.norm.ppf(0.95), stats.norm.pdf(stats.norm.ppf(0.95)) / 0.05
    ones = np.ones_like(losses)
    good = fz0_loss(losses, var * ones, es * ones, 0.95)
    bad = fz0_loss(losses, 0.7 * var * ones, 0.7 * es * ones, 0.95)
    mean_diff, tstat = dm_test(good, bad)
    assert mean_diff < 0 and tstat < -2
