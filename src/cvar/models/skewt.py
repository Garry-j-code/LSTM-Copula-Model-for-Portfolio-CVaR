"""Hansen (1994) skewed Student-t, standardized to mean 0 and variance 1."""

import math

import torch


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
