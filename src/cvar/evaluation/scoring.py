"""Score marginal forecasts and portfolio risk forecasts (proposal section 8).

Marginals: out-of-sample NLL, Diebold-Mariano comparisons and filter diagnostics.
Portfolio: Kupiec, Christoffersen, Acerbi-Szekely Z2 and FZ0, each at 95% and 99%.
"""

import numpy as np
import pandas as pd
from scipy import stats

from cvar import config
from cvar.evaluation.backtests import (acerbi_szekely_z2, christoffersen_conditional_coverage,
                                       christoffersen_independence, fz0_loss, hits, kupiec_pof,
                                       z2_test)
from cvar.evaluation.metrics import daily_nll, dm_test, residual_diagnostics
from cvar.models.copula import FAMILIES, Forecasts, RiskForecasts, level_tag, pits
from cvar.risk import var_es

# Marginal comparisons a - b (a lower NLL is better): the proposal's F1 vs F0, F2 and
# F3 vs F1, and every feature set against the GARCH benchmark.
MARGINAL_PAIRS = [("F1", "F0"), ("F2", "F1"), ("F3", "F1"),
                  ("F0", "GARCH"), ("F1", "GARCH"), ("F2", "GARCH"), ("F3", "GARCH")]


def marginal_daily(returns: pd.DataFrame, fc: Forecasts,
                   dates: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """Daily NLL, standardized residual z and PIT u of each asset under one model's forecasts."""
    y = returns.reindex(dates)
    f = {p: getattr(fc, p).reindex(index=dates, columns=y.columns).to_numpy(float)
         for p in ("mu", "sigma", "nu", "lam")}
    wrap = lambda a: pd.DataFrame(a, index=dates, columns=y.columns)  # noqa: E731
    return {"nll": wrap(daily_nll(y.to_numpy(float), f)),
            "z": wrap((y.to_numpy(float) - f["mu"]) / f["sigma"]),
            "u": wrap(pits(y.to_numpy(float), f))}


def marginal_tables(daily: dict[str, dict[str, pd.DataFrame]]) -> dict[str, pd.DataFrame]:
    """NLL, pairwise DM tests and filter diagnostics from marginal_daily outputs by model.

    The "all assets" row of each table uses the cross-asset mean of daily NLL.
    """
    models = list(daily)
    assets = list(daily[models[0]]["nll"].columns)
    nll = pd.DataFrame({m: daily[m]["nll"].mean() for m in models})
    nll.loc["all assets"] = pd.Series({m: daily[m]["nll"].mean(axis=1).mean() for m in models})
    nll.index.name = "asset"

    rows = []
    for a, b in MARGINAL_PAIRS:
        if a not in daily or b not in daily:
            continue
        for asset in assets + ["all assets"]:
            pick = (lambda m: daily[m]["nll"].mean(axis=1)) if asset == "all assets" else \
                   (lambda m: daily[m]["nll"][asset])
            diff, t = dm_test(pick(a).to_numpy(), pick(b).to_numpy())
            rows.append({"comparison": f"{a} - {b}", "asset": asset, "NLL diff": diff,
                         "DM t-stat": t})
    dm = pd.DataFrame(rows).set_index(["comparison", "asset"])

    diag = pd.DataFrame({(m, a): residual_diagnostics(daily[m]["z"][a].to_numpy(),
                                                      daily[m]["u"][a].to_numpy())
                         for m in models for a in assets}).T
    diag.index.set_names(["model", "asset"], inplace=True)
    return {"nll": nll, "dm": dm, "diagnostics": diag}


def window_mask(index: pd.DatetimeIndex, window: tuple[str, str] | None) -> np.ndarray:
    if window is None:
        return np.ones(len(index), dtype=bool)
    return (index >= window[0]) & (index <= window[1])


def backtest_table(risks: dict[str, RiskForecasts], levels: tuple[float, ...] = config.VAR_LEVELS,
                   window: tuple[str, str] | None = None,
                   n_sim: int = config.Z2_MC_REPS) -> pd.DataFrame:
    """Kupiec, Christoffersen, Z2 and mean FZ0 for each model and level, optionally on a date window.

    Breach tests answer "right number of breaches, not clustered"; Z2 "right-sized
    CVaR on breach days" (a small p-value means understated); FZ0 ranks models
    (lower is better).
    """
    rows = {}
    for name, risk in risks.items():
        mask = window_mask(risk.table.index, window)
        t = risk.table[mask]
        for level in levels:
            tag = level_tag(level)
            h = hits(t["loss"], t[f"var{tag}"])
            z2 = z2_test(t["loss"].to_numpy(), risk.draws[mask], level, n_sim=n_sim)
            rows[(name, f"{tag}%")] = {
                "days": len(t), "breaches": int(h.sum()),
                "expected": (1 - level) * len(t), "Kupiec p": kupiec_pof(h, level).pvalue,
                "Christoffersen ind p": christoffersen_independence(h).pvalue,
                "Christoffersen cc p": christoffersen_conditional_coverage(h, level).pvalue,
                "Z2": z2.stat, "Z2 p": z2.pvalue,
                "FZ0": fz0_loss(t["loss"], t[f"var{tag}"], t[f"es{tag}"], level).mean(),
            }
    return pd.DataFrame(rows).T.rename_axis(["model", "level"])


def model_pairs() -> list[tuple[str, str]]:
    """Model pairs (a, b) compared by Diebold-Mariano on FZ0; a - b < 0 means a is better."""
    pairs = []
    for f in FAMILIES:
        pairs += [(f"F{k}-{f}", f"B3-{f}") for k in range(4)]       # vs the model to beat
        pairs += [("F1-" + f, "F0-" + f), ("F2-" + f, "F1-" + f), ("F3-" + f, "F1-" + f),
                  (f"B3-{f}", f"B2-{f}")]
    pairs += [(f"{m}-t", f"{m}-gaussian") for m in ("B2", "B3", "F0", "F1", "F2", "F3")]
    return pairs


def fz0_comparisons(risks: dict[str, RiskForecasts], pairs: list[tuple[str, str]],
                    levels: tuple[float, ...] = config.VAR_LEVELS,
                    window: tuple[str, str] | None = None) -> pd.DataFrame:
    """Mean FZ0 difference a - b and its Diebold-Mariano t-statistic (Newey-West) per pair and level."""
    rows = {}
    for a, b in pairs:
        if a not in risks or b not in risks:
            continue
        mask = window_mask(risks[a].table.index, window)
        for level in levels:
            tag = level_tag(level)
            score = lambda m: fz0_loss(risks[m].table["loss"][mask],               # noqa: E731
                                       risks[m].table[f"var{tag}"][mask],
                                       risks[m].table[f"es{tag}"][mask], level)
            diff, t = dm_test(score(a), score(b))
            rows[(f"{a} - {b}", f"{tag}%")] = {"FZ0 diff": diff, "DM t-stat": t,
                                                "p": float(2 * stats.norm.sf(abs(t)))}
    return pd.DataFrame(rows).T.rename_axis(["comparison", "level"])
