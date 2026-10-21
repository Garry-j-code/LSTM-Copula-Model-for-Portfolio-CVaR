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
    # nu and lambda are single scalars with weak gradients, so they get a larger
    # step than the network weights; otherwise they barely move from their start.
    shape_lr: float = 1e-2
    # Halve both learning rates after this many epochs without validation improvement.
    lr_patience: int = 5
    lr_factor: float = 0.5
    batch_size: int = 64
    max_epochs: int = 200
    patience: int = 20      # epochs without validation improvement before stopping
    clip: float = 1.0       # gradient-norm clipping
    seeds: tuple[int, ...] = (0, 1, 2)


@dataclass
class History:
    train_nll: np.ndarray   # (epochs, seeds)
    val_nll: np.ndarray     # (epochs, seeds)
    lr: np.ndarray          # (epochs,) network learning rate used in each epoch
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


def make_optimizer(model: SkewTLSTM, cfg: TrainConfig) -> torch.optim.Adam:
    shape = [model.raw_nu, model.raw_lam]
    network = [p for p in model.parameters() if all(p is not s for s in shape)]
    return torch.optim.Adam([{"params": network, "lr": cfg.lr},
                             {"params": shape, "lr": cfg.shape_lr}])


def train(train_split: Split, val_split: Split,
          cfg: TrainConfig = TrainConfig()) -> tuple[list[SkewTLSTM], History]:
    """Train one model per seed in lockstep and stop on the seed-averaged validation loss.

    All models are returned at the same epoch: the one where validation loss
    averaged across seeds is lowest. The average is much less noisy than any
    single seed's curve, so the stopping point depends less on luck. When the
    average stalls for cfg.lr_patience epochs, all learning rates are reduced.
    """
    models, optimizers, rngs = [], [], []
    for seed in cfg.seeds:
        torch.manual_seed(seed)
        model = SkewTLSTM(train_split.X.shape[2], cfg.hidden, cfg.layers,
                          init_sigma=float(train_split.y.std()))
        models.append(model)
        optimizers.append(make_optimizer(model, cfg))
        rngs.append(np.random.default_rng(seed))
    X, y = torch.from_numpy(train_split.X), torch.from_numpy(train_split.y)

    train_nll, val_nll, lrs = [], [], []
    best_val, best_epoch, best_states = np.inf, 0, None
    last_improvement = 0
    for epoch in range(cfg.max_epochs):
        lrs.append(optimizers[0].param_groups[0]["lr"])
        for model, optimizer, rng in zip(models, optimizers, rngs):
            train_epoch(model, optimizer, rng, X, y, cfg)
        train_nll.append([mean_nll(m, train_split) for m in models])
        val_nll.append([mean_nll(m, val_split) for m in models])

        if np.mean(val_nll[-1]) < best_val:
            best_val, best_epoch = np.mean(val_nll[-1]), epoch
            best_states = [copy.deepcopy(m.state_dict()) for m in models]
            last_improvement = epoch
        elif epoch - best_epoch >= cfg.patience:
            break
        elif epoch - last_improvement >= cfg.lr_patience:
            for optimizer in optimizers:
                for group in optimizer.param_groups:
                    group["lr"] *= cfg.lr_factor
            last_improvement = epoch

    for model, state in zip(models, best_states):
        model.load_state_dict(state)
    return models, History(np.array(train_nll), np.array(val_nll), np.array(lrs), best_epoch)


def predict(model: SkewTLSTM, split: Split) -> dict[str, np.ndarray]:
    """Forecast parameters for every sample in split; nu and lam are scalars."""
    model.eval()
    with torch.no_grad():
        mu, sigma, nu, lam = model(torch.from_numpy(split.X))
    return {"mu": mu.numpy(), "sigma": sigma.numpy(), "nu": float(nu), "lam": float(lam)}
