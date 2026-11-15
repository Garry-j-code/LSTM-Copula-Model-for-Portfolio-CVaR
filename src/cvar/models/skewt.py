"""Hansen (1994) skewed Student-t, standardized to mean 0 and variance 1."""

import math

import numpy as np
import torch
from scipy import stats
from scipy.special import gammaln


def skewt_logpdf(z: torch.Tensor, nu: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    """Log density of the standardized skewed-t at z.

    nu > 2 is the degrees of freedom and -1 < lam < 1 the skew; lam = 0 gives a
    standardized Student-t. Matches arch.univariate.SkewStudent.
    """
    c = (torch.lgamma((nu + 1) / 2) - torch.lgamma(nu / 2)
         - 0.5 * torch.log(math.pi * (nu - 2)))
    a = 4 * lam * torch.exp(c) * (nu - 2) / (nu - 1)
    b = torch.sqrt(1 + 3 * lam ** 2 - a ** 2)
    side = torch.where(z < -a / b, 1 - lam, 1 + lam)
    q = ((b * z + a) / side) ** 2 / (nu - 2)
    return torch.log(b) + c - (nu + 1) / 2 * torch.log1p(q)


def skewt_nll(r: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor,
              nu: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    """Per-day negative log-likelihood of returns r under mu + sigma * z.

    This is the loss in proposal section 5.2: log sigma - log f_z((r - mu) / sigma).
    """
    return torch.log(sigma) - skewt_logpdf((r - mu) / sigma, nu, lam)


def _abc(nu, lam):
    """Hansen's constants a, b (c is the Student-t normalizer), as numpy arrays."""
    nu, lam = np.asarray(nu, dtype=float), np.asarray(lam, dtype=float)
    c = np.exp(gammaln((nu + 1) / 2) - gammaln(nu / 2)) / np.sqrt(np.pi * (nu - 2))
    a = 4 * lam * c * (nu - 2) / (nu - 1)
    return a, np.sqrt(1 + 3 * lam ** 2 - a ** 2)


def skewt_cdf(z, nu, lam) -> np.ndarray:
    """CDF of the standardized skewed-t. nu and lam broadcast against z."""
    z, nu, lam = np.broadcast_arrays(np.asarray(z, dtype=float), nu, lam)
    a, b = _abc(nu, lam)
    left = z < -a / b
    side = np.where(left, 1 - lam, 1 + lam)
    t = stats.t.cdf((b * z + a) / side * np.sqrt(nu / (nu - 2)), nu)
    return np.where(left, (1 - lam) * t, (1 - lam) / 2 + (1 + lam) * (t - 0.5))


def skewt_ppf(u, nu, lam) -> np.ndarray:
    """Inverse CDF (quantile function) of the standardized skewed-t.

    Used to turn a copula's uniform draws back into standardized shocks. nu and
    lam broadcast against u, so each column can have its own shape.
    """
    u, nu, lam = np.broadcast_arrays(np.asarray(u, dtype=float), nu, lam)
    a, b = _abc(nu, lam)
    left = u < (1 - lam) / 2
    side = np.where(left, 1 - lam, 1 + lam)
    q = np.where(left, u / (1 - lam), (u - (1 - lam) / 2) / (1 + lam) + 0.5)
    return (side * stats.t.ppf(q, nu) * np.sqrt((nu - 2) / nu) - a) / b
