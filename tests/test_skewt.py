import numpy as np
import pytest
import torch
from arch.univariate import SkewStudent
from scipy import integrate

from cvar.models.skewt import skewt_logpdf, skewt_nll


@pytest.mark.parametrize("nu, lam", [(5.0, -0.3), (6.1, -0.1), (30.0, 0.0), (2.5, 0.6)])
def test_logpdf_matches_arch(nu, lam):
    z = np.linspace(-8, 8, 201)
    expected = SkewStudent().loglikelihood([nu, lam], z, np.ones_like(z), individual=True)
    got = skewt_logpdf(torch.tensor(z, dtype=torch.float64),
                       torch.tensor(nu, dtype=torch.float64),
                       torch.tensor(lam, dtype=torch.float64))
    np.testing.assert_allclose(got.numpy(), expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("nu, lam", [(5.0, -0.3), (8.0, 0.4)])
def test_standardized_moments(nu, lam):
    z = torch.linspace(-300, 300, 1_200_001, dtype=torch.float64)
    pdf = torch.exp(skewt_logpdf(z, torch.tensor(nu, dtype=torch.float64),
                                 torch.tensor(lam, dtype=torch.float64))).numpy()
    z = z.numpy()
    assert integrate.trapezoid(pdf, z) == pytest.approx(1, abs=1e-6)
    assert integrate.trapezoid(z * pdf, z) == pytest.approx(0, abs=1e-5)
    assert integrate.trapezoid(z ** 2 * pdf, z) == pytest.approx(1, abs=1e-3)


def test_nll_is_scaled_density():
    r, mu, sigma = torch.tensor(1.3), torch.tensor(0.1), torch.tensor(2.0)
    nu, lam = torch.tensor(6.0), torch.tensor(-0.1)
    expected = -(skewt_logpdf((r - mu) / sigma, nu, lam) - torch.log(sigma))
    assert skewt_nll(r, mu, sigma, nu, lam) == pytest.approx(float(expected))


def test_logpdf_has_gradients():
    nu = torch.tensor(6.0, requires_grad=True)
    lam = torch.tensor(-0.1, requires_grad=True)
    skewt_logpdf(torch.linspace(-4, 4, 50), nu, lam).sum().backward()
    assert torch.isfinite(nu.grad) and torch.isfinite(lam.grad)


from cvar.models.skewt import skewt_cdf, skewt_ppf  # noqa: E402

SHAPES = [(5.0, -0.3), (6.1, -0.1), (30.0, 0.0), (2.5, 0.6), (4.0, 0.9)]


@pytest.mark.parametrize("nu, lam", SHAPES)
def test_cdf_and_ppf_match_arch(nu, lam):
    z = np.linspace(-10, 10, 401)
    np.testing.assert_allclose(skewt_cdf(z, nu, lam), SkewStudent().cdf(z, [nu, lam]),
                               rtol=1e-10, atol=1e-12)
    u = np.linspace(0.001, 0.999, 199)
    np.testing.assert_allclose(skewt_ppf(u, nu, lam), SkewStudent().ppf(u, [nu, lam]),
                               rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("nu, lam", SHAPES)
def test_ppf_inverts_cdf(nu, lam):
    u = np.concatenate([[1e-9, 1e-6], np.linspace(0.001, 0.999, 999), [1 - 1e-6, 1 - 1e-9]])
    np.testing.assert_allclose(skewt_cdf(skewt_ppf(u, nu, lam), nu, lam), u, rtol=1e-8, atol=1e-12)
    # Beyond about +-6 the CDF of a light-tailed shape rounds to exactly 1 in float64.
    z = np.linspace(-6, 6, 241)
    np.testing.assert_allclose(skewt_ppf(skewt_cdf(z, nu, lam), nu, lam), z, atol=1e-6)


def test_ppf_is_increasing_and_continuous_at_the_mode_split():
    u = np.linspace(1e-4, 1 - 1e-4, 5001)
    z = skewt_ppf(u, 5.0, -0.4)
    assert np.all(np.diff(z) > 0)
    assert np.max(np.diff(z)[2000:3000]) < 0.01     # no jump where the two branches meet


def test_ppf_without_skew_is_the_standardized_t():
    from scipy import stats
    u = np.array([0.01, 0.3, 0.5, 0.9])
    np.testing.assert_allclose(skewt_ppf(u, 6.0, 0.0),
                               stats.t.ppf(u, 6.0) * np.sqrt(4.0 / 6.0))


def test_ppf_gives_zero_mean_unit_variance_shocks():
    u = np.random.default_rng(0).random(2_000_000)
    z = skewt_ppf(u, 7.0, -0.3)
    assert z.mean() == pytest.approx(0, abs=0.01)
    assert z.var() == pytest.approx(1, abs=0.02)


def test_ppf_broadcasts_a_shape_per_column():
    u = np.full((3, 2), 0.05)
    nu, lam = np.array([5.0, 30.0]), np.array([-0.3, 0.0])
    got = skewt_ppf(u, nu, lam)
    assert got.shape == (3, 2)
    for j in range(2):
        assert got[0, j] == pytest.approx(float(skewt_ppf(0.05, nu[j], lam[j])))
