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
