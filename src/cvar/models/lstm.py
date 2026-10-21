"""LSTM that forecasts tomorrow's skewed-t return distribution (proposal 5.2)."""

import math

import torch
from torch import nn
from torch.nn.functional import softplus


def inverse_softplus(y: float) -> float:
    return math.log(math.expm1(y))


class SkewTLSTM(nn.Module):
    """Maps a window of features to (mu, sigma, nu, lam) for the next day.

    mu and sigma come from the LSTM's last hidden state. nu and lam are single
    learned constants per asset, as in section 5.2, step 4.
    """

    def __init__(self, n_features: int, hidden: int = 32, layers: int = 1,
                 init_sigma: float = 1.0, init_nu: float = 6.0):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, layers, batch_first=True)
        self.head = nn.Linear(hidden, 2)
        # Start sigma near the training volatility so early epochs are stable.
        with torch.no_grad():
            self.head.bias.copy_(torch.tensor([0.0, inverse_softplus(init_sigma)]))
        self.raw_nu = nn.Parameter(torch.tensor(inverse_softplus(init_nu - 2)))
        self.raw_lam = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor):
        """x: (batch, lookback, n_features). Returns mu, sigma (batch,) and nu, lam (scalars)."""
        out, _ = self.lstm(x)
        mu, raw_sigma = self.head(out[:, -1]).unbind(-1)
        sigma = softplus(raw_sigma)
        nu = 2 + softplus(self.raw_nu)
        lam = torch.tanh(self.raw_lam)
        return mu, sigma, nu, lam
