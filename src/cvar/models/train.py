"""Fit SkewTLSTM by maximum likelihood, several seeds at once, with early stopping."""

import copy
from dataclasses import dataclass

import numpy as np
import torch

from cvar.data.dataset import Split
from cvar.models.lstm import SkewTLSTM
from cvar.models.skewt import skewt_nll


@dataclass
class TrainConfig:
    hidden: int = 32
    layers: int = 1
    lr: float = 1e-3
    batch_size: int = 64
    max_epochs: int = 200
    patience: int = 20      # epochs without validation improvement before stopping
    clip: float = 1.0       # gradient-norm clipping
    seeds: tuple[int, ...] = (0, 1, 2)


@dataclass
class History:
    train_nll: np.ndarray   # (epochs, seeds)
    val_nll: np.ndarray     # (epochs, seeds)
    best_epoch: int         # chosen on the seed-averaged validation loss


def mean_nll(model: SkewTLSTM, split: Split) -> float:
    model.eval()
    with torch.no_grad():
        mu, sigma, nu, lam = model(torch.from_numpy(split.X))
        return float(skewt_nll(torch.from_numpy(split.y), mu, sigma, nu, lam).mean())


def train_epoch(model: SkewTLSTM, optimizer, rng: np.random.Generator,
                X: torch.Tensor, y: torch.Tensor, cfg: TrainConfig) -> None:
    model.train()
    for batch in np.array_split(rng.permutation(len(y)), max(1, len(y) // cfg.batch_size)):
        loss = skewt_nll(y[batch], *model(X[batch])).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
        optimizer.step()


def train(train_split: Split, val_split: Split,
          cfg: TrainConfig = TrainConfig()) -> tuple[list[SkewTLSTM], History]:
    """Train one model per seed in lockstep and stop on the seed-averaged validation loss.

    All models are returned at the same epoch: the one where validation loss
    averaged across seeds is lowest. The average is much less noisy than any
    single seed's curve, so the stopping point depends less on luck.
    """
    models, optimizers, rngs = [], [], []
    for seed in cfg.seeds:
        torch.manual_seed(seed)
        model = SkewTLSTM(train_split.X.shape[2], cfg.hidden, cfg.layers,
                          init_sigma=float(train_split.y.std()))
        models.append(model)
        optimizers.append(torch.optim.Adam(model.parameters(), lr=cfg.lr))
        rngs.append(np.random.default_rng(seed))
    X, y = torch.from_numpy(train_split.X), torch.from_numpy(train_split.y)

    train_nll, val_nll = [], []
    best_val, best_epoch, best_states = np.inf, 0, None
    for epoch in range(cfg.max_epochs):
        for model, optimizer, rng in zip(models, optimizers, rngs):
            train_epoch(model, optimizer, rng, X, y, cfg)
        train_nll.append([mean_nll(m, train_split) for m in models])
        val_nll.append([mean_nll(m, val_split) for m in models])

        if np.mean(val_nll[-1]) < best_val:
            best_val, best_epoch = np.mean(val_nll[-1]), epoch
            best_states = [copy.deepcopy(m.state_dict()) for m in models]
        elif epoch - best_epoch >= cfg.patience:
            break

    for model, state in zip(models, best_states):
        model.load_state_dict(state)
    return models, History(np.array(train_nll), np.array(val_nll), best_epoch)


def predict(model: SkewTLSTM, split: Split) -> dict[str, np.ndarray]:
    """Forecast parameters for every sample in split; nu and lam are scalars."""
    model.eval()
    with torch.no_grad():
        mu, sigma, nu, lam = model(torch.from_numpy(split.X))
    return {"mu": mu.numpy(), "sigma": sigma.numpy(), "nu": float(nu), "lam": float(lam)}
