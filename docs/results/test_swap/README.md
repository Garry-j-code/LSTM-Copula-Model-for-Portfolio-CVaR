# Portfolio CVaR: test period (DBC replaces USO)

Generated 2026-11-15 by `python scripts/evaluate.py` at commit `6928688`.

LSTM feature sets F0-F3 (3 seeds, parameters averaged across seeds) and benchmarks B1
(historical simulation), B2 (copula on empirical marginals) and B3 (GARCH-copula), each with
a Gaussian and a Student-t copula where a copula is used. Every forecast for day t uses only
data up to the close of t-1. Marginal forecasts come from walk-forward folds: each scored
year's LSTM trains up to two years earlier and early-stops on the year before it, and GARCH is
refit monthly. Portfolio returns average simple returns (log returns converted first).

## Settings

| setting | value |
|---|---|
| portfolio | SPY, QQQ, IWM, EFA, EEM, TLT, LQD, HYG, GLD, DBC (equal weight, rebalanced daily) |
| scored days | 1883 (2019-01-02 to 2026-06-30) |
| copula window | 500 days, refit monthly |
| joint draws per day | 10000 |
| levels | 95%, 99% |
| Z2 Monte Carlo replications | 10000 |

## Marginal forecasts

Mean negative log-likelihood per day (lower is better).

| asset | F0 | F1 | F2 | F3 | GARCH |
|---|---|---|---|---|---|
| SPY | 1.318 | 1.324 | 1.310 | 1.319 | 1.353 |
| QQQ | 1.652 | 1.630 | 1.622 | 1.629 | 1.652 |
| IWM | 1.737 | 1.739 | 1.729 | 1.734 | 1.745 |
| EFA | 1.354 | 1.353 | 1.356 | 1.346 | 1.372 |
| EEM | 1.567 | 1.557 | 1.562 | 1.557 | 1.568 |
| TLT | 1.357 | 1.331 | 1.333 | 1.335 | 1.336 |
| LQD | 0.683 | 0.657 | 0.669 | 0.669 | 0.660 |
| HYG | 0.405 | 0.382 | 0.382 | 0.381 | 0.406 |
| GLD | 1.388 | 1.391 | 1.385 | 1.394 | 1.394 |
| DBC | 1.504 | 1.491 | 1.489 | 1.489 | 1.497 |
| all assets | 1.297 | 1.285 | 1.284 | 1.285 | 1.298 |

Pairwise comparisons, `NLL diff (DM t-stat)`, a - b < 0 means a is better:

| asset | F1 - F0 | F2 - F1 | F3 - F1 | F0 - GARCH | F1 - GARCH | F2 - GARCH | F3 - GARCH |
|---|---|---|---|---|---|---|---|
| SPY | +0.005 (+0.7) | -0.013 (-2.3) | -0.005 (-1.0) | -0.034 (-4.5) | -0.029 (-2.9) | -0.042 (-4.3) | -0.034 (-3.2) |
| QQQ | -0.022 (-3.1) | -0.008 (-1.7) | -0.001 (-0.4) | -0.000 (-0.0) | -0.022 (-2.9) | -0.030 (-4.1) | -0.023 (-2.9) |
| IWM | +0.002 (+0.2) | -0.010 (-2.1) | -0.005 (-1.0) | -0.008 (-1.1) | -0.006 (-0.6) | -0.016 (-1.9) | -0.011 (-1.3) |
| EFA | -0.001 (-0.2) | +0.003 (+0.8) | -0.007 (-2.6) | -0.018 (-3.9) | -0.019 (-3.1) | -0.015 (-2.5) | -0.026 (-4.4) |
| EEM | -0.010 (-2.1) | +0.005 (+1.2) | -0.000 (-0.1) | -0.001 (-0.3) | -0.011 (-1.8) | -0.006 (-1.0) | -0.012 (-1.9) |
| TLT | -0.026 (-4.8) | +0.002 (+0.5) | +0.004 (+2.1) | +0.021 (+3.1) | -0.006 (-1.0) | -0.004 (-0.7) | -0.002 (-0.3) |
| LQD | -0.026 (-3.6) | +0.011 (+1.6) | +0.011 (+1.9) | +0.023 (+2.9) | -0.003 (-0.5) | +0.008 (+1.0) | +0.008 (+1.1) |
| HYG | -0.024 (-4.8) | +0.001 (+0.2) | -0.001 (-0.5) | -0.001 (-0.1) | -0.025 (-4.8) | -0.024 (-3.9) | -0.026 (-4.8) |
| GLD | +0.002 (+0.6) | -0.005 (-1.3) | +0.003 (+1.9) | -0.006 (-1.3) | -0.003 (-1.3) | -0.009 (-1.8) | -0.000 (-0.1) |
| DBC | -0.013 (-2.2) | -0.002 (-0.5) | -0.002 (-0.5) | +0.006 (+1.3) | -0.006 (-1.5) | -0.008 (-1.3) | -0.008 (-2.1) |
| all assets | -0.011 (-4.7) | -0.002 (-0.8) | -0.000 (-0.2) | -0.002 (-0.6) | -0.013 (-4.5) | -0.015 (-4.0) | -0.013 (-4.1) |

### Filter diagnostics

Number of the 10 assets whose test rejects at 5% (Ljung-Box on z and z^2,
ARCH-LM, and PIT uniformity), per model. Fewer is better.

| model | LB(10) z p | LB(10) z^2 p | ARCH-LM(10) p | PIT KS p |
|---|---|---|---|---|
| F0 | 1 | 7 | 7 | 7 |
| F1 | 0 | 8 | 8 | 5 |
| F2 | 2 | 8 | 8 | 6 |
| F3 | 0 | 7 | 7 | 5 |
| GARCH | 0 | 4 | 4 | 4 |

The p-values for every asset and model are in [marginal_diagnostics.csv](marginal_diagnostics.csv).

![PIT histograms per asset and model](pit_histograms.png)

## Primary comparison, full period

The headline test, fixed before the test period: F2-t against B3-t on FZ0 (negative = F2-t is better).

| comparison level | FZ0 diff | DM t-stat | p |
|---|---|---|---|
| F2-t - B3-t, 95% | -0.02585 | -0.9131 | 0.3612 |
| F2-t - B3-t, 99% | -0.01325 | -0.1763 | 0.8601 |

## Portfolio backtests, full period

| model level | days | breaches | expected | Kupiec p | Christoffersen ind p | Christoffersen cc p | Z2 | Z2 p | FZ0 |
|---|---|---|---|---|---|---|---|---|---|
| B1, 95% | 1883 | 96 | 94.15 | 0.8454 | 0.07667 | 0.2047 | 0.1263 | 0.121 | 0.6617 |
| B1, 99% | 1883 | 25 | 18.83 | 0.1736 | 0.0002111 | 0.0004135 | 0.6009 | 0.007599 | 1.403 |
| B2-gaussian, 95% | 1883 | 94 | 94.15 | 0.9873 | 0.06006 | 0.1707 | 0.1554 | 0.07429 | 0.6593 |
| B2-gaussian, 99% | 1883 | 25 | 18.83 | 0.1736 | 0.0002111 | 0.0004135 | 0.7364 | 0.002 | 1.386 |
| B2-t, 95% | 1883 | 99 | 94.15 | 0.6109 | 0.1081 | 0.2416 | 0.1625 | 0.06189 | 0.6556 |
| B2-t, 99% | 1883 | 23 | 18.83 | 0.3506 | 0.00211 | 0.005735 | 0.559 | 0.0123 | 1.363 |
| B3-gaussian, 95% | 1883 | 103 | 94.15 | 0.3563 | 0.8727 | 0.6452 | 0.1758 | 0.0479 | 0.4491 |
| B3-gaussian, 99% | 1883 | 27 | 18.83 | 0.07562 | 0.4027 | 0.1454 | 0.5685 | 0.0133 | 0.9145 |
| B3-t, 95% | 1883 | 105 | 94.15 | 0.2596 | 0.7009 | 0.492 | 0.1693 | 0.05479 | 0.447 |
| B3-t, 99% | 1883 | 27 | 18.83 | 0.07562 | 0.4027 | 0.1454 | 0.5018 | 0.0229 | 0.896 |
| F0-gaussian, 95% | 1883 | 92 | 94.15 | 0.8195 | 0.4319 | 0.7154 | 0.0508 | 0.308 | 0.4358 |
| F0-gaussian, 99% | 1883 | 28 | 18.83 | 0.04762 | 0.435 | 0.1037 | 0.545 | 0.0157 | 0.8958 |
| F0-t, 95% | 1883 | 93 | 94.15 | 0.903 | 0.4058 | 0.7026 | 0.04103 | 0.3435 | 0.436 |
| F0-t, 99% | 1883 | 26 | 18.83 | 0.1164 | 0.3715 | 0.1956 | 0.4116 | 0.0467 | 0.8879 |
| F1-gaussian, 95% | 1883 | 101 | 94.15 | 0.4739 | 0.8469 | 0.7595 | 0.1598 | 0.06689 | 0.4206 |
| F1-gaussian, 99% | 1883 | 27 | 18.83 | 0.07562 | 0.05984 | 0.03511 | 0.5901 | 0.009099 | 0.9056 |
| F1-t, 95% | 1883 | 100 | 94.15 | 0.5401 | 0.8848 | 0.8202 | 0.132 | 0.1049 | 0.4186 |
| F1-t, 99% | 1883 | 26 | 18.83 | 0.1164 | 0.05117 | 0.04355 | 0.4901 | 0.0234 | 0.899 |
| F2-gaussian, 95% | 1883 | 97 | 94.15 | 0.7642 | 0.6464 | 0.8605 | 0.1011 | 0.1681 | 0.422 |
| F2-gaussian, 99% | 1883 | 26 | 18.83 | 0.1164 | 0.05117 | 0.04355 | 0.4885 | 0.0253 | 0.889 |
| F2-t, 95% | 1883 | 96 | 94.15 | 0.8454 | 0.6107 | 0.8619 | 0.07871 | 0.2196 | 0.4212 |
| F2-t, 99% | 1883 | 24 | 18.83 | 0.2507 | 0.03657 | 0.05814 | 0.3708 | 0.06219 | 0.8828 |
| F3-gaussian, 95% | 1883 | 103 | 94.15 | 0.3563 | 0.7727 | 0.6268 | 0.1675 | 0.05659 | 0.4247 |
| F3-gaussian, 99% | 1883 | 27 | 18.83 | 0.07562 | 0.05984 | 0.03511 | 0.581 | 0.0104 | 0.9108 |
| F3-t, 95% | 1883 | 104 | 94.15 | 0.3054 | 0.7364 | 0.5588 | 0.1554 | 0.07089 | 0.4242 |
| F3-t, 99% | 1883 | 27 | 18.83 | 0.07562 | 0.05984 | 0.03511 | 0.5188 | 0.0197 | 0.8997 |

Kupiec and Christoffersen p-values are for the right number of breaches and for breaches not clustering; a small p-value rejects the model. Z2 > 0 means CVaR is too small on breach days (small Z2 p rejects). FZ0 is the joint VaR-CVaR score, lower is better.

### FZ0 comparisons, full period

| comparison level | FZ0 diff | DM t-stat | p |
|---|---|---|---|
| F0-gaussian - B3-gaussian, 95% | -0.01339 | -0.8002 | 0.4236 |
| F0-gaussian - B3-gaussian, 99% | -0.01867 | -0.4094 | 0.6822 |
| F1-gaussian - B3-gaussian, 95% | -0.02854 | -1.364 | 0.1727 |
| F1-gaussian - B3-gaussian, 99% | -0.008904 | -0.1622 | 0.8712 |
| F2-gaussian - B3-gaussian, 95% | -0.02717 | -0.9625 | 0.3358 |
| F2-gaussian - B3-gaussian, 99% | -0.02555 | -0.3327 | 0.7393 |
| F3-gaussian - B3-gaussian, 95% | -0.0244 | -1.077 | 0.2816 |
| F3-gaussian - B3-gaussian, 99% | -0.003748 | -0.06103 | 0.9513 |
| F1-gaussian - F0-gaussian, 95% | -0.01515 | -0.9139 | 0.3608 |
| F1-gaussian - F0-gaussian, 99% | 0.009769 | 0.1899 | 0.8494 |
| F2-gaussian - F1-gaussian, 95% | 0.001372 | 0.1267 | 0.8992 |
| F2-gaussian - F1-gaussian, 99% | -0.01665 | -0.5083 | 0.6112 |
| F3-gaussian - F1-gaussian, 95% | 0.004143 | 0.6334 | 0.5265 |
| F3-gaussian - F1-gaussian, 99% | 0.005156 | 0.2752 | 0.7831 |
| B3-gaussian - B2-gaussian, 95% | -0.2101 | -2.241 | 0.02503 |
| B3-gaussian - B2-gaussian, 99% | -0.4713 | -1.87 | 0.06146 |
| F0-t - B3-t, 95% | -0.01105 | -0.6629 | 0.5074 |
| F0-t - B3-t, 99% | -0.008161 | -0.1905 | 0.8489 |
| F1-t - B3-t, 95% | -0.0284 | -1.355 | 0.1753 |
| F1-t - B3-t, 99% | 0.003005 | 0.05825 | 0.9535 |
| F2-t - B3-t, 95% | -0.02585 | -0.9131 | 0.3612 |
| F2-t - B3-t, 99% | -0.01325 | -0.1763 | 0.8601 |
| F3-t - B3-t, 95% | -0.02279 | -1.008 | 0.3133 |
| F3-t - B3-t, 99% | 0.003709 | 0.06262 | 0.9501 |
| F1-t - F0-t, 95% | -0.01735 | -1.068 | 0.2857 |
| F1-t - F0-t, 99% | 0.01117 | 0.2275 | 0.8201 |
| F2-t - F1-t, 95% | 0.002549 | 0.2339 | 0.815 |
| F2-t - F1-t, 99% | -0.01625 | -0.4951 | 0.6205 |
| F3-t - F1-t, 95% | 0.005613 | 0.8166 | 0.4142 |
| F3-t - F1-t, 99% | 0.0007036 | 0.03457 | 0.9724 |
| B3-t - B2-t, 95% | -0.2086 | -2.237 | 0.0253 |
| B3-t - B2-t, 99% | -0.4669 | -1.942 | 0.05211 |
| B2-t - B2-gaussian, 95% | -0.00365 | -1.341 | 0.18 |
| B2-t - B2-gaussian, 99% | -0.02283 | -1.195 | 0.232 |
| B3-t - B3-gaussian, 95% | -0.002115 | -1.132 | 0.2578 |
| B3-t - B3-gaussian, 99% | -0.01847 | -1.69 | 0.09106 |
| F0-t - F0-gaussian, 95% | 0.0002286 | 0.1533 | 0.8781 |
| F0-t - F0-gaussian, 99% | -0.007958 | -0.9756 | 0.3293 |
| F1-t - F1-gaussian, 95% | -0.001974 | -1.274 | 0.2028 |
| F1-t - F1-gaussian, 99% | -0.00656 | -0.7149 | 0.4747 |
| F2-t - F2-gaussian, 95% | -0.0007966 | -0.561 | 0.5748 |
| F2-t - F2-gaussian, 99% | -0.00616 | -0.8409 | 0.4004 |
| F3-t - F3-gaussian, 95% | -0.0005037 | -0.2952 | 0.7678 |
| F3-t - F3-gaussian, 99% | -0.01101 | -1.038 | 0.2991 |

`a - b` < 0 means a has the lower FZ0 (is better). The t-statistic is Diebold-Mariano with Newey-West errors.
## Primary comparison, Feb-Apr 2020 stress window

The headline test, fixed before the test period: F2-t against B3-t on FZ0 (negative = F2-t is better).

| comparison level | FZ0 diff | DM t-stat | p |
|---|---|---|---|
| F2-t - B3-t, 95% | 0.5447 | 0.7968 | 0.4256 |
| F2-t - B3-t, 99% | 1.804 | 0.9734 | 0.3304 |

## Portfolio backtests, Feb-Apr 2020 stress window

| model level | days | breaches | expected | Kupiec p | Christoffersen ind p | Christoffersen cc p | Z2 | Z2 p | FZ0 |
|---|---|---|---|---|---|---|---|---|---|
| B1, 95% | 62 | 13 | 3.1 | 1.154e-05 | 0.5449 | 5.532e-05 | 7.37 | 9.999e-05 | 5.978 |
| B1, 99% | 62 | 9 | 0.62 | 1.135e-08 | 0.5142 | 6.757e-08 | 20.26 | 9.999e-05 | 12.66 |
| B2-gaussian, 95% | 62 | 13 | 3.1 | 1.154e-05 | 0.5449 | 5.532e-05 | 7.413 | 9.999e-05 | 5.879 |
| B2-gaussian, 99% | 62 | 9 | 0.62 | 1.135e-08 | 0.5142 | 6.757e-08 | 22.4 | 9.999e-05 | 12.79 |
| B2-t, 95% | 62 | 13 | 3.1 | 1.154e-05 | 0.5449 | 5.532e-05 | 7.321 | 9.999e-05 | 5.864 |
| B2-t, 99% | 62 | 9 | 0.62 | 1.135e-08 | 0.5142 | 6.757e-08 | 21.28 | 9.999e-05 | 12.18 |
| B3-gaussian, 95% | 62 | 7 | 3.1 | 0.04924 | 0.1821 | 0.05938 | 2.01 | 0.0025 | 2.184 |
| B3-gaussian, 99% | 62 | 3 | 0.62 | 0.02857 | 0.5774 | 0.07793 | 4.851 | 0.0045 | 3.239 |
| B3-t, 95% | 62 | 7 | 3.1 | 0.04924 | 0.1821 | 0.05938 | 1.974 | 0.003 | 2.162 |
| B3-t, 99% | 62 | 4 | 0.62 | 0.003869 | 0.4535 | 0.01164 | 5.95 | 0.0017 | 3.095 |
| F0-gaussian, 95% | 62 | 8 | 3.1 | 0.01614 | 0.3244 | 0.03406 | 2.361 | 0.0009999 | 2.213 |
| F0-gaussian, 99% | 62 | 4 | 0.62 | 0.003869 | 0.4535 | 0.01164 | 6.171 | 0.0013 | 3.21 |
| F0-t, 95% | 62 | 8 | 3.1 | 0.01614 | 0.3244 | 0.03406 | 2.344 | 0.0007999 | 2.22 |
| F0-t, 99% | 62 | 4 | 0.62 | 0.003869 | 0.4535 | 0.01164 | 6.014 | 0.0012 | 3.09 |
| F1-gaussian, 95% | 62 | 8 | 3.1 | 0.01614 | 0.3244 | 0.03406 | 2.887 | 9.999e-05 | 2.583 |
| F1-gaussian, 99% | 62 | 6 | 0.62 | 3.811e-05 | 0.5825 | 0.0001782 | 10.48 | 9.999e-05 | 4.608 |
| F1-t, 95% | 62 | 8 | 3.1 | 0.01614 | 0.3244 | 0.03406 | 2.859 | 0.0003 | 2.567 |
| F1-t, 99% | 62 | 6 | 0.62 | 3.811e-05 | 0.5825 | 0.0001782 | 10.21 | 9.999e-05 | 4.428 |
| F2-gaussian, 95% | 62 | 9 | 3.1 | 0.004687 | 0.5142 | 0.01483 | 3.25 | 9.999e-05 | 2.715 |
| F2-gaussian, 99% | 62 | 6 | 0.62 | 3.811e-05 | 0.5825 | 0.0001782 | 10.87 | 9.999e-05 | 5.041 |
| F2-t, 95% | 62 | 9 | 3.1 | 0.004687 | 0.5142 | 0.01483 | 3.232 | 9.999e-05 | 2.707 |
| F2-t, 99% | 62 | 6 | 0.62 | 3.811e-05 | 0.5825 | 0.0001782 | 10.73 | 9.999e-05 | 4.9 |
| F3-gaussian, 95% | 62 | 9 | 3.1 | 0.004687 | 0.5142 | 0.01483 | 3.127 | 9.999e-05 | 2.57 |
| F3-gaussian, 99% | 62 | 6 | 0.62 | 3.811e-05 | 0.5825 | 0.0001782 | 10.54 | 9.999e-05 | 4.652 |
| F3-t, 95% | 62 | 9 | 3.1 | 0.004687 | 0.5142 | 0.01483 | 3.091 | 9.999e-05 | 2.562 |
| F3-t, 99% | 62 | 6 | 0.62 | 3.811e-05 | 0.5825 | 0.0001782 | 10.29 | 9.999e-05 | 4.483 |

Kupiec and Christoffersen p-values are for the right number of breaches and for breaches not clustering; a small p-value rejects the model. Z2 > 0 means CVaR is too small on breach days (small Z2 p rejects). FZ0 is the joint VaR-CVaR score, lower is better.

### FZ0 comparisons, Feb-Apr 2020 stress window

| comparison level | FZ0 diff | DM t-stat | p |
|---|---|---|---|
| F0-gaussian - B3-gaussian, 95% | 0.02946 | 0.1192 | 0.9051 |
| F0-gaussian - B3-gaussian, 99% | -0.0288 | -0.06395 | 0.949 |
| F1-gaussian - B3-gaussian, 95% | 0.3991 | 0.8154 | 0.4149 |
| F1-gaussian - B3-gaussian, 99% | 1.369 | 1.042 | 0.2974 |
| F2-gaussian - B3-gaussian, 95% | 0.5309 | 0.7898 | 0.4297 |
| F2-gaussian - B3-gaussian, 99% | 1.802 | 0.9686 | 0.3327 |
| F3-gaussian - B3-gaussian, 95% | 0.3859 | 0.7383 | 0.4603 |
| F3-gaussian - B3-gaussian, 99% | 1.413 | 1.011 | 0.3118 |
| F1-gaussian - F0-gaussian, 95% | 0.3696 | 1.266 | 0.2056 |
| F1-gaussian - F0-gaussian, 99% | 1.398 | 1.35 | 0.177 |
| F2-gaussian - F1-gaussian, 95% | 0.1318 | 0.649 | 0.5163 |
| F2-gaussian - F1-gaussian, 99% | 0.4328 | 0.6995 | 0.4842 |
| F3-gaussian - F1-gaussian, 95% | -0.01316 | -0.1802 | 0.857 |
| F3-gaussian - F1-gaussian, 99% | 0.04404 | 0.21 | 0.8337 |
| B3-gaussian - B2-gaussian, 95% | -3.695 | -1.561 | 0.1184 |
| B3-gaussian - B2-gaussian, 99% | -9.554 | -1.446 | 0.1481 |
| F0-t - B3-t, 95% | 0.05775 | 0.2245 | 0.8224 |
| F0-t - B3-t, 99% | -0.005627 | -0.0142 | 0.9887 |
| F1-t - B3-t, 95% | 0.4048 | 0.8216 | 0.4113 |
| F1-t - B3-t, 99% | 1.333 | 1.072 | 0.2838 |
| F2-t - B3-t, 95% | 0.5447 | 0.7968 | 0.4256 |
| F2-t - B3-t, 99% | 1.804 | 0.9734 | 0.3304 |
| F3-t - B3-t, 95% | 0.3996 | 0.7587 | 0.4481 |
| F3-t - B3-t, 99% | 1.387 | 1.033 | 0.3014 |
| F1-t - F0-t, 95% | 0.347 | 1.254 | 0.2098 |
| F1-t - F0-t, 99% | 1.338 | 1.369 | 0.171 |
| F2-t - F1-t, 95% | 0.1399 | 0.6693 | 0.5033 |
| F2-t - F1-t, 99% | 0.4715 | 0.7016 | 0.4829 |
| F3-t - F1-t, 95% | -0.005239 | -0.07436 | 0.9407 |
| F3-t - F1-t, 99% | 0.05437 | 0.256 | 0.7979 |
| B3-t - B2-t, 95% | -3.702 | -1.567 | 0.117 |
| B3-t - B2-t, 99% | -9.085 | -1.435 | 0.1513 |
| B2-t - B2-gaussian, 95% | -0.01501 | -0.3516 | 0.7252 |
| B2-t - B2-gaussian, 99% | -0.612 | -1.614 | 0.1065 |
| B3-t - B3-gaussian, 95% | -0.02179 | -1.606 | 0.1082 |
| B3-t - B3-gaussian, 99% | -0.1435 | -1.463 | 0.1435 |
| F0-t - F0-gaussian, 95% | 0.006503 | 0.5397 | 0.5894 |
| F0-t - F0-gaussian, 99% | -0.1204 | -1.552 | 0.1205 |
| F1-t - F1-gaussian, 95% | -0.01608 | -1.466 | 0.1426 |
| F1-t - F1-gaussian, 99% | -0.18 | -1.398 | 0.162 |
| F2-t - F2-gaussian, 95% | -0.007972 | -0.9021 | 0.367 |
| F2-t - F2-gaussian, 99% | -0.1413 | -1.69 | 0.0911 |
| F3-t - F3-gaussian, 95% | -0.008157 | -1.096 | 0.2729 |
| F3-t - F3-gaussian, 99% | -0.1697 | -1.451 | 0.1468 |

`a - b` < 0 means a has the lower FZ0 (is better). The t-statistic is Diebold-Mariano with Newey-West errors.

## Figures

![Portfolio losses and VaR/CVaR at 99%](losses.png)

![Cumulative FZ0 relative to B3-t](fz0_cumulative.png)

## Findings

**Sensitivity run: DBC replaces USO (USO had a roll-methodology change and a reverse split in 2020). Same frozen configuration and test period as [the main test](../test/README.md); not a separate test.**

- **The conclusions do not change.** Primary comparison F2-t vs B3-t on FZ0: -0.026 (t = -0.91) at 95% and -0.013 (t = -0.18) at 99%, against -0.018 and +0.013 with USO. Marginals show the same pattern across assets: F1 beats F0 by 0.011 (t = -4.7), F2 and F3 add little, and F1-F3 beat GARCH by 0.013-0.015 (t about -4).
- **DBC is easier for the LSTM than USO.** F0 versus GARCH on DBC is +0.006 (t = +1.3) against +0.036 (t = +3.2) on USO. The F2 gain over GARCH is -0.008 (t = -1.3) for DBC. DBC's own implied-volatility proxy is OVX, the crude-oil index, so it is a looser match than for USO.
- **The stress window looks the same.** At 99% B3-t and F0-t record 4 breaches and F1-F3 record 6, against 0.6 expected, and every model rejects coverage. Z2 is 6.0 for B3-t and 10.2-10.7 for F1-F3, so CVaR is understated several-fold. F2-t is worse than B3-t by +0.54 and +1.8 (t = 0.8 and 1.0), not significant.
- **Filter diagnostics are unchanged:** the LSTMs reject for 7-8 of 10 assets on squared-residual clustering, GARCH for 4.
- **Conclusion:** the USO quirks do not drive the main result.
