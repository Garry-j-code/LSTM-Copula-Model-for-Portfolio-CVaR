import numpy as np
import pandas as pd
import torch

from cvar.data.dataset import Split
from cvar.models.lstm import SkewTLSTM
from cvar.models.train import TrainConfig, mean_nll, predict, train


def garch_like_split(n: int, seed: int) -> Split:
    """Returns with volatility clustering; the input is the past 20 returns."""
    rng = np.random.default_rng(seed)
    r, var = np.zeros(n + 20), np.ones(n + 20)
    for t in range(1, n + 20):
        var[t] = 0.05 + 0.15 * r[t - 1] ** 2 + 0.8 * var[t - 1]
        r[t] = np.sqrt(var[t]) * rng.standard_t(6) / np.sqrt(1.5)
    X = np.stack([r[i:i + 20] for i in range(n)])[:, :, None].astype(np.float32)
    y = r[20:].astype(np.float32)
    return Split(X, y, pd.RangeIndex(n))


def test_outputs_are_valid_parameters():
    model = SkewTLSTM(n_features=3)
    mu, sigma, nu, lam = model(torch.randn(16, 60, 3) * 10)
    assert mu.shape == sigma.shape == (16,)
    assert (sigma > 0).all() and nu > 2 and -1 < lam < 1


def test_training_learns_volatility():
    train_split, val_split = garch_like_split(1500, 0), garch_like_split(500, 1)
    cfg = TrainConfig(hidden=8, max_epochs=15, patience=15, seeds=(0,))
    (model,), history = train(train_split, val_split, cfg)

    # Validation loss beats the untrained model's.
    torch.manual_seed(0)
    untrained = SkewTLSTM(1, cfg.hidden, init_sigma=float(train_split.y.std()))
    assert history.val_nll.min() < mean_nll(untrained, val_split)

    # Forecast volatility tracks the size of recent moves.
    sigma = predict(model, val_split)["sigma"]
    recent = np.abs(val_split.X[:, -5:, 0]).mean(axis=1)
    assert np.corrcoef(sigma, recent)[0, 1] > 0.5


def test_seeds_stop_together_on_averaged_validation_loss():
    train_split, val_split = garch_like_split(300, 0), garch_like_split(100, 1)
    cfg = TrainConfig(hidden=4, max_epochs=6, patience=6, seeds=(0, 1, 2))
    models, history = train(train_split, val_split, cfg)

    assert len(models) == 3
    assert history.val_nll.shape == (6, 3)
    best = history.best_epoch
    assert best == history.val_nll.mean(axis=1).argmin()
    # Every returned model is the one from the chosen epoch.
    for model, val in zip(models, history.val_nll[best]):
        assert mean_nll(model, val_split) == val


def test_tail_shape_is_learned():
    """nu should move well away from its starting value of 6 toward the true 4."""
    rng = np.random.default_rng(0)
    r = rng.standard_t(4, 2500) / np.sqrt(2)  # unit variance, nu = 4
    X = np.zeros((2500, 5, 1), dtype=np.float32)
    split = Split(X[:2000], r[:2000].astype(np.float32), pd.RangeIndex(2000))
    val = Split(X[2000:], r[2000:].astype(np.float32), pd.RangeIndex(500))
    (model,), _ = train(split, val, TrainConfig(hidden=4, max_epochs=20, patience=20,
                                                 seeds=(0,)))
    assert predict(model, val)["nu"] < 5


def test_learning_rate_drops_when_validation_stalls():
    train_split, val_split = garch_like_split(300, 0), garch_like_split(100, 1)
    cfg = TrainConfig(hidden=4, max_epochs=40, patience=40, lr_patience=3, seeds=(0,))
    _, history = train(train_split, val_split, cfg)
    assert history.lr[0] == cfg.lr
    assert history.lr.min() < cfg.lr
    assert np.all(np.diff(history.lr) <= 0)


def test_training_is_reproducible():
    train_split, val_split = garch_like_split(300, 0), garch_like_split(100, 1)
    cfg = TrainConfig(hidden=4, max_epochs=3, seeds=(0, 1))
    a = [predict(m, val_split)["sigma"] for m in train(train_split, val_split, cfg)[0]]
    b = [predict(m, val_split)["sigma"] for m in train(train_split, val_split, cfg)[0]]
    np.testing.assert_array_equal(a, b)
    # Different seeds give different models.
    assert not np.array_equal(a[0], a[1])
