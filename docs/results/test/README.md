# Portfolio CVaR: test period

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
| portfolio | SPY, QQQ, IWM, EFA, EEM, TLT, LQD, HYG, GLD, USO (equal weight, rebalanced daily) |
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
| USO | 2.219 | 2.188 | 2.168 | 2.182 | 2.183 |
| all assets | 1.368 | 1.355 | 1.352 | 1.354 | 1.367 |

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
| USO | -0.031 (-3.3) | -0.020 (-3.4) | -0.006 (-1.7) | +0.036 (+3.2) | +0.006 (+0.6) | -0.015 (-1.7) | -0.000 (-0.1) |
| all assets | -0.013 (-5.1) | -0.003 (-1.7) | -0.001 (-0.5) | +0.001 (+0.4) | -0.012 (-4.0) | -0.015 (-4.1) | -0.013 (-3.6) |

### Filter diagnostics

Number of the 10 assets whose test rejects at 5% (Ljung-Box on z and z^2,
ARCH-LM, and PIT uniformity), per model. Fewer is better.

| model | LB(10) z p | LB(10) z^2 p | ARCH-LM(10) p | PIT KS p |
|---|---|---|---|---|
| F0 | 1 | 7 | 7 | 7 |
| F1 | 0 | 8 | 8 | 5 |
| F2 | 2 | 8 | 8 | 6 |
| F3 | 0 | 7 | 7 | 5 |
| GARCH | 0 | 4 | 4 | 3 |

The p-values for every asset and model are in [marginal_diagnostics.csv](marginal_diagnostics.csv).

![PIT histograms per asset and model](pit_histograms.png)

## Primary comparison, full period

The headline test, fixed before the test period: F2-t against B3-t on FZ0 (negative = F2-t is better).

| comparison level | FZ0 diff | DM t-stat | p |
|---|---|---|---|
| F2-t - B3-t, 95% | -0.01838 | -0.6413 | 0.5213 |
| F2-t - B3-t, 99% | 0.01343 | 0.1666 | 0.8677 |

## Portfolio backtests, full period

| model level | days | breaches | expected | Kupiec p | Christoffersen ind p | Christoffersen cc p | Z2 | Z2 p | FZ0 |
|---|---|---|---|---|---|---|---|---|---|
| B1, 95% | 1883 | 95 | 94.15 | 0.9285 | 0.009362 | 0.03404 | 0.1257 | 0.1228 | 0.72 |
| B1, 99% | 1883 | 23 | 18.83 | 0.3506 | 0.0001018 | 0.0003398 | 0.5275 | 0.015 | 1.499 |
| B2-gaussian, 95% | 1883 | 90 | 94.15 | 0.6585 | 0.003851 | 0.01392 | 0.1341 | 0.09799 | 0.7251 |
| B2-gaussian, 99% | 1883 | 23 | 18.83 | 0.3506 | 0.0001018 | 0.0003398 | 0.6923 | 0.0023 | 1.482 |
| B2-t, 95% | 1883 | 94 | 94.15 | 0.9873 | 0.0079 | 0.02936 | 0.1271 | 0.1124 | 0.7131 |
| B2-t, 99% | 1883 | 21 | 18.83 | 0.6217 | 4.538e-05 | 0.0002166 | 0.4952 | 0.0231 | 1.45 |
| B3-gaussian, 95% | 1883 | 100 | 94.15 | 0.5401 | 0.8848 | 0.8202 | 0.1451 | 0.08129 | 0.4967 |
| B3-gaussian, 99% | 1883 | 26 | 18.83 | 0.1164 | 0.3715 | 0.1956 | 0.5299 | 0.0166 | 0.963 |
| B3-t, 95% | 1883 | 101 | 94.15 | 0.4739 | 0.8469 | 0.7595 | 0.1335 | 0.1024 | 0.496 |
| B3-t, 99% | 1883 | 25 | 18.83 | 0.1736 | 0.3413 | 0.2519 | 0.4356 | 0.038 | 0.9517 |
| F0-gaussian, 95% | 1883 | 90 | 94.15 | 0.6585 | 0.4871 | 0.7124 | 0.04844 | 0.3066 | 0.49 |
| F0-gaussian, 99% | 1883 | 25 | 18.83 | 0.1736 | 0.3413 | 0.2519 | 0.4566 | 0.0316 | 0.9692 |
| F0-t, 95% | 1883 | 91 | 94.15 | 0.7377 | 0.459 | 0.7188 | 0.03969 | 0.3465 | 0.4891 |
| F0-t, 99% | 1883 | 23 | 18.83 | 0.3506 | 0.2843 | 0.3646 | 0.3313 | 0.08369 | 0.9662 |
| F1-gaussian, 95% | 1883 | 103 | 94.15 | 0.3563 | 0.7727 | 0.6268 | 0.1794 | 0.0434 | 0.4779 |
| F1-gaussian, 99% | 1883 | 28 | 18.83 | 0.04762 | 0.06948 | 0.02707 | 0.6779 | 0.005699 | 0.9971 |
| F1-t, 95% | 1883 | 102 | 94.15 | 0.4125 | 0.8095 | 0.6943 | 0.1518 | 0.07519 | 0.4746 |
| F1-t, 99% | 1883 | 25 | 18.83 | 0.1736 | 0.04343 | 0.05156 | 0.4914 | 0.025 | 0.9863 |
| F2-gaussian, 95% | 1883 | 93 | 94.15 | 0.903 | 0.5085 | 0.7977 | 0.06337 | 0.2693 | 0.4785 |
| F2-gaussian, 99% | 1883 | 27 | 18.83 | 0.07562 | 0.05984 | 0.03511 | 0.5694 | 0.013 | 0.9751 |
| F2-t, 95% | 1883 | 92 | 94.15 | 0.8195 | 0.4764 | 0.7561 | 0.04106 | 0.3374 | 0.4776 |
| F2-t, 99% | 1883 | 25 | 18.83 | 0.1736 | 0.04343 | 0.05156 | 0.4352 | 0.0374 | 0.9651 |
| F3-gaussian, 95% | 1883 | 94 | 94.15 | 0.9873 | 0.7296 | 0.9419 | 0.09796 | 0.1726 | 0.4831 |
| F3-gaussian, 99% | 1883 | 26 | 18.83 | 0.1164 | 0.05117 | 0.04355 | 0.5806 | 0.0106 | 1.002 |
| F3-t, 95% | 1883 | 93 | 94.15 | 0.903 | 0.8447 | 0.9737 | 0.07192 | 0.2436 | 0.4816 |
| F3-t, 99% | 1883 | 25 | 18.83 | 0.1736 | 0.04343 | 0.05156 | 0.4818 | 0.0285 | 0.9942 |

Kupiec and Christoffersen p-values are for the right number of breaches and for breaches not clustering; a small p-value rejects the model. Z2 > 0 means CVaR is too small on breach days (small Z2 p rejects). FZ0 is the joint VaR-CVaR score, lower is better.

### FZ0 comparisons, full period

| comparison level | FZ0 diff | DM t-stat | p |
|---|---|---|---|
| F0-gaussian - B3-gaussian, 95% | -0.006676 | -0.351 | 0.7256 |
| F0-gaussian - B3-gaussian, 99% | 0.006247 | 0.1133 | 0.9098 |
| F1-gaussian - B3-gaussian, 95% | -0.01887 | -0.831 | 0.406 |
| F1-gaussian - B3-gaussian, 99% | 0.03412 | 0.5436 | 0.5867 |
| F2-gaussian - B3-gaussian, 95% | -0.01818 | -0.6272 | 0.5305 |
| F2-gaussian - B3-gaussian, 99% | 0.01216 | 0.1464 | 0.8836 |
| F3-gaussian - B3-gaussian, 95% | -0.01362 | -0.5376 | 0.5908 |
| F3-gaussian - B3-gaussian, 99% | 0.03949 | 0.5382 | 0.5905 |
| F1-gaussian - F0-gaussian, 95% | -0.01219 | -0.7329 | 0.4636 |
| F1-gaussian - F0-gaussian, 99% | 0.02787 | 0.5349 | 0.5927 |
| F2-gaussian - F1-gaussian, 95% | 0.0006879 | 0.06564 | 0.9477 |
| F2-gaussian - F1-gaussian, 99% | -0.02196 | -0.7037 | 0.4816 |
| F3-gaussian - F1-gaussian, 95% | 0.005248 | 0.745 | 0.4563 |
| F3-gaussian - F1-gaussian, 99% | 0.00537 | 0.2435 | 0.8076 |
| B3-gaussian - B2-gaussian, 95% | -0.2284 | -2.329 | 0.01986 |
| B3-gaussian - B2-gaussian, 99% | -0.5193 | -1.979 | 0.04779 |
| F0-t - B3-t, 95% | -0.006898 | -0.3624 | 0.7171 |
| F0-t - B3-t, 99% | 0.01453 | 0.2745 | 0.7837 |
| F1-t - B3-t, 95% | -0.02139 | -0.9583 | 0.3379 |
| F1-t - B3-t, 99% | 0.03462 | 0.5705 | 0.5683 |
| F2-t - B3-t, 95% | -0.01838 | -0.6413 | 0.5213 |
| F2-t - B3-t, 99% | 0.01343 | 0.1666 | 0.8677 |
| F3-t - B3-t, 95% | -0.01437 | -0.5785 | 0.563 |
| F3-t - B3-t, 99% | 0.04253 | 0.6027 | 0.5467 |
| F1-t - F0-t, 95% | -0.01449 | -0.8692 | 0.3847 |
| F1-t - F0-t, 99% | 0.02009 | 0.3854 | 0.6999 |
| F2-t - F1-t, 95% | 0.003004 | 0.2908 | 0.7712 |
| F2-t - F1-t, 99% | -0.02119 | -0.6914 | 0.4893 |
| F3-t - F1-t, 95% | 0.007022 | 0.9768 | 0.3287 |
| F3-t - F1-t, 99% | 0.007905 | 0.3308 | 0.7408 |
| B3-t - B2-t, 95% | -0.2171 | -2.275 | 0.0229 |
| B3-t - B2-t, 99% | -0.4982 | -2.091 | 0.03655 |
| B2-t - B2-gaussian, 95% | -0.01205 | -3.364 | 0.0007688 |
| B2-t - B2-gaussian, 99% | -0.03241 | -1.147 | 0.2512 |
| B3-t - B3-gaussian, 95% | -0.0007357 | -0.4458 | 0.6557 |
| B3-t - B3-gaussian, 99% | -0.01125 | -1.13 | 0.2584 |
| F0-t - F0-gaussian, 95% | -0.0009579 | -0.5335 | 0.5937 |
| F0-t - F0-gaussian, 99% | -0.002965 | -0.3264 | 0.7441 |
| F1-t - F1-gaussian, 95% | -0.003258 | -2.04 | 0.04138 |
| F1-t - F1-gaussian, 99% | -0.01075 | -1.178 | 0.2389 |
| F2-t - F2-gaussian, 95% | -0.000942 | -0.6452 | 0.5188 |
| F2-t - F2-gaussian, 99% | -0.009976 | -1.254 | 0.2098 |
| F3-t - F3-gaussian, 95% | -0.001485 | -0.9414 | 0.3465 |
| F3-t - F3-gaussian, 99% | -0.008215 | -0.8039 | 0.4214 |

`a - b` < 0 means a has the lower FZ0 (is better). The t-statistic is Diebold-Mariano with Newey-West errors.
## Primary comparison, Feb-Apr 2020 stress window

The headline test, fixed before the test period: F2-t against B3-t on FZ0 (negative = F2-t is better).

| comparison level | FZ0 diff | DM t-stat | p |
|---|---|---|---|
| F2-t - B3-t, 95% | 0.6656 | 0.9656 | 0.3342 |
| F2-t - B3-t, 99% | 2.179 | 1.089 | 0.2761 |

## Portfolio backtests, Feb-Apr 2020 stress window

| model level | days | breaches | expected | Kupiec p | Christoffersen ind p | Christoffersen cc p | Z2 | Z2 p | FZ0 |
|---|---|---|---|---|---|---|---|---|---|
| B1, 95% | 62 | 15 | 3.1 | 3.268e-07 | 0.3757 | 1.464e-06 | 8.274 | 9.999e-05 | 6.522 |
| B1, 99% | 62 | 10 | 0.62 | 5.867e-10 | 0.7416 | 4.421e-09 | 21.88 | 9.999e-05 | 13.9 |
| B2-gaussian, 95% | 62 | 15 | 3.1 | 3.268e-07 | 0.3757 | 1.464e-06 | 8.504 | 9.999e-05 | 6.645 |
| B2-gaussian, 99% | 62 | 9 | 0.62 | 1.135e-08 | 0.5142 | 6.757e-08 | 23.88 | 9.999e-05 | 14.39 |
| B2-t, 95% | 62 | 15 | 3.1 | 3.268e-07 | 0.3757 | 1.464e-06 | 8.288 | 9.999e-05 | 6.532 |
| B2-t, 99% | 62 | 9 | 0.62 | 1.135e-08 | 0.5142 | 6.757e-08 | 21.98 | 9.999e-05 | 13.15 |
| B3-gaussian, 95% | 62 | 9 | 3.1 | 0.004687 | 0.5142 | 0.01483 | 2.775 | 0.0005 | 2.57 |
| B3-gaussian, 99% | 62 | 4 | 0.62 | 0.003869 | 0.4535 | 0.01164 | 6.832 | 0.0006999 | 3.893 |
| B3-t, 95% | 62 | 9 | 3.1 | 0.004687 | 0.5142 | 0.01483 | 2.734 | 0.0003 | 2.554 |
| B3-t, 99% | 62 | 4 | 0.62 | 0.003869 | 0.4535 | 0.01164 | 6.71 | 0.0002 | 3.835 |
| F0-gaussian, 95% | 62 | 9 | 3.1 | 0.004687 | 0.5142 | 0.01483 | 3.061 | 9.999e-05 | 2.723 |
| F0-gaussian, 99% | 62 | 5 | 0.62 | 0.0004214 | 0.3444 | 0.001275 | 8.401 | 0.0002 | 4.165 |
| F0-t, 95% | 62 | 9 | 3.1 | 0.004687 | 0.5142 | 0.01483 | 3.033 | 0.0003 | 2.712 |
| F0-t, 99% | 62 | 5 | 0.62 | 0.0004214 | 0.3444 | 0.001275 | 8.176 | 0.0002 | 4.053 |
| F1-gaussian, 95% | 62 | 9 | 3.1 | 0.004687 | 0.5142 | 0.01483 | 3.622 | 9.999e-05 | 3.165 |
| F1-gaussian, 99% | 62 | 7 | 0.62 | 2.929e-06 | 0.8095 | 1.738e-05 | 13.11 | 9.999e-05 | 5.856 |
| F1-t, 95% | 62 | 9 | 3.1 | 0.004687 | 0.5142 | 0.01483 | 3.573 | 9.999e-05 | 3.135 |
| F1-t, 99% | 62 | 7 | 0.62 | 2.929e-06 | 0.8095 | 1.738e-05 | 12.61 | 9.999e-05 | 5.643 |
| F2-gaussian, 95% | 62 | 9 | 3.1 | 0.004687 | 0.5142 | 0.01483 | 3.684 | 9.999e-05 | 3.243 |
| F2-gaussian, 99% | 62 | 7 | 0.62 | 2.929e-06 | 0.8095 | 1.738e-05 | 13.37 | 9.999e-05 | 6.187 |
| F2-t, 95% | 62 | 9 | 3.1 | 0.004687 | 0.5142 | 0.01483 | 3.65 | 9.999e-05 | 3.22 |
| F2-t, 99% | 62 | 7 | 0.62 | 2.929e-06 | 0.8095 | 1.738e-05 | 13.1 | 9.999e-05 | 6.013 |
| F3-gaussian, 95% | 62 | 9 | 3.1 | 0.004687 | 0.5142 | 0.01483 | 3.684 | 9.999e-05 | 3.204 |
| F3-gaussian, 99% | 62 | 7 | 0.62 | 2.929e-06 | 0.8095 | 1.738e-05 | 13.44 | 9.999e-05 | 6.201 |
| F3-t, 95% | 62 | 9 | 3.1 | 0.004687 | 0.5142 | 0.01483 | 3.642 | 9.999e-05 | 3.169 |
| F3-t, 99% | 62 | 7 | 0.62 | 2.929e-06 | 0.8095 | 1.738e-05 | 13.03 | 9.999e-05 | 6.019 |

Kupiec and Christoffersen p-values are for the right number of breaches and for breaches not clustering; a small p-value rejects the model. Z2 > 0 means CVaR is too small on breach days (small Z2 p rejects). FZ0 is the joint VaR-CVaR score, lower is better.

### FZ0 comparisons, Feb-Apr 2020 stress window

| comparison level | FZ0 diff | DM t-stat | p |
|---|---|---|---|
| F0-gaussian - B3-gaussian, 95% | 0.1538 | 0.444 | 0.6571 |
| F0-gaussian - B3-gaussian, 99% | 0.2717 | 0.3076 | 0.7584 |
| F1-gaussian - B3-gaussian, 95% | 0.5954 | 1.058 | 0.29 |
| F1-gaussian - B3-gaussian, 99% | 1.963 | 1.222 | 0.2219 |
| F2-gaussian - B3-gaussian, 95% | 0.6734 | 0.9676 | 0.3333 |
| F2-gaussian - B3-gaussian, 99% | 2.294 | 1.115 | 0.2647 |
| F3-gaussian - B3-gaussian, 95% | 0.6349 | 1 | 0.3173 |
| F3-gaussian - B3-gaussian, 99% | 2.308 | 1.247 | 0.2124 |
| F1-gaussian - F0-gaussian, 95% | 0.4416 | 1.71 | 0.08732 |
| F1-gaussian - F0-gaussian, 99% | 1.692 | 1.79 | 0.07347 |
| F2-gaussian - F1-gaussian, 95% | 0.07802 | 0.4878 | 0.6257 |
| F2-gaussian - F1-gaussian, 99% | 0.3301 | 0.623 | 0.5333 |
| F3-gaussian - F1-gaussian, 95% | 0.03948 | 0.4217 | 0.6732 |
| F3-gaussian - F1-gaussian, 99% | 0.3447 | 1.103 | 0.2702 |
| B3-gaussian - B2-gaussian, 95% | -4.076 | -1.669 | 0.09505 |
| B3-gaussian - B2-gaussian, 99% | -10.5 | -1.552 | 0.1206 |
| F0-t - B3-t, 95% | 0.1577 | 0.4586 | 0.6465 |
| F0-t - B3-t, 99% | 0.2188 | 0.2589 | 0.7957 |
| F1-t - B3-t, 95% | 0.5805 | 1.05 | 0.2936 |
| F1-t - B3-t, 99% | 1.809 | 1.149 | 0.2507 |
| F2-t - B3-t, 95% | 0.6656 | 0.9656 | 0.3342 |
| F2-t - B3-t, 99% | 2.179 | 1.089 | 0.2761 |
| F3-t - B3-t, 95% | 0.6145 | 0.9902 | 0.3221 |
| F3-t - B3-t, 99% | 2.184 | 1.246 | 0.2129 |
| F1-t - F0-t, 95% | 0.4228 | 1.664 | 0.09607 |
| F1-t - F0-t, 99% | 1.59 | 1.687 | 0.09166 |
| F2-t - F1-t, 95% | 0.08511 | 0.5246 | 0.5999 |
| F2-t - F1-t, 99% | 0.3702 | 0.734 | 0.4629 |
| F3-t - F1-t, 95% | 0.034 | 0.3878 | 0.6982 |
| F3-t - F1-t, 99% | 0.3755 | 1.52 | 0.1285 |
| B3-t - B2-t, 95% | -3.978 | -1.674 | 0.09407 |
| B3-t - B2-t, 99% | -9.314 | -1.512 | 0.1306 |
| B2-t - B2-gaussian, 95% | -0.1133 | -1.545 | 0.1223 |
| B2-t - B2-gaussian, 99% | -1.242 | -1.895 | 0.05814 |
| B3-t - B3-gaussian, 95% | -0.01527 | -0.9091 | 0.3633 |
| B3-t - B3-gaussian, 99% | -0.05828 | -1.327 | 0.1846 |
| F0-t - F0-gaussian, 95% | -0.01143 | -0.7544 | 0.4506 |
| F0-t - F0-gaussian, 99% | -0.1112 | -1.61 | 0.1075 |
| F1-t - F1-gaussian, 95% | -0.0302 | -1.739 | 0.08202 |
| F1-t - F1-gaussian, 99% | -0.2132 | -2.06 | 0.03944 |
| F2-t - F2-gaussian, 95% | -0.02311 | -1.416 | 0.1568 |
| F2-t - F2-gaussian, 99% | -0.1731 | -1.538 | 0.124 |
| F3-t - F3-gaussian, 95% | -0.03568 | -2.2 | 0.02781 |
| F3-t - F3-gaussian, 99% | -0.1824 | -1.28 | 0.2006 |

`a - b` < 0 means a has the lower FZ0 (is better). The t-statistic is Diebold-Mariano with Newey-West errors.

## Figures

![Portfolio losses and VaR/CVaR at 99%](losses.png)

![Cumulative FZ0 relative to B3-t](fz0_cumulative.png)

## Findings

**Test period, run once on the configuration frozen in commit `9700718` (1,883 days, 2019-01-02 to 2026-06-30). Nothing was changed after seeing these results.**

**Headline: the pre-registered comparison shows no difference.** F2-t against B3-t (GARCH-copula) on FZ0 is -0.018 (DM t = -0.64) at 95% and +0.013 (t = +0.17) at 99%. Better marginal forecasts did not turn into a measurably better portfolio CVaR than GARCH-copula. This is a negative result with a clear test behind it, not an inconclusive one in the sense of too little data at 95%; at 99% the test has little power.

Marginal forecasts (research question 1)

- **Volatility features help.** Across assets, F1 beats F0 by 0.013 NLL per day (t = -5.1). It is significant for QQQ, EEM, TLT, LQD, HYG and USO, and not for SPY, IWM, EFA or GLD.
- **Implied volatility adds a small, uneven gain.** F2 beats F1 by 0.003 across assets (t = -1.7). It is significant for SPY (t = -2.3), IWM (-2.1) and USO (-3.4, using the oil index OVX).
- **Macro features add nothing overall.** F3 vs F1 is -0.001 (t = -0.5). It helps EFA (t = -2.6) and hurts TLT (t = +2.1).
- **F0 ties GARCH; F1 to F3 beat it.** F0 vs GARCH is +0.001 (t = 0.4): better for SPY and EFA, worse for TLT, LQD and USO (t about 3). F1, F2 and F3 beat GARCH across assets by 0.012-0.015 (t = -4.0, -4.1, -3.6). F0 versus GARCH isolates the functional form and F1-F3 versus F0 the extra information, so the gain comes from the volatility features, not from the LSTM's form. Unlike in 2013-2018, GLD is no longer worse than GARCH.
- **The LSTMs are worse filters than GARCH.** Squared standardized residuals still show clustering for 7-8 of 10 assets for the LSTMs (Ljung-Box and ARCH-LM) against 4 for GARCH, and PIT uniformity is rejected for 5-7 against 3. A possible reason is that the LSTM is refit once a year and GARCH every month, so GARCH adapts faster. That was not tested.

Portfolio VaR and CVaR (research question 2)

- **GARCH marginals clearly beat empirical marginals.** B3 beats B2 on FZ0 (t copula: -0.22, t = -2.3 at 95%; -0.50, t = -2.1 at 99%). B1 and B2 also breach in clusters (Christoffersen independence p of 0.004-0.009 at 95% and about 1e-4 at 99%); B3 and the LSTM models do not at 95%.
- **At 95% every model has about the right number of breaches** (90-103 against 94; Kupiec p of 0.35 or more) and no model understates CVaR significantly except F1-Gaussian (Z2 p = 0.043).
- **At 99% every model breaches too often** (21-28 against 18.8). The Kupiec test rejects only F1-Gaussian (p = 0.048). CVaR on breach days is too small for nearly every model (Z2 is positive for all, 0.33-0.69; p < 0.05 for all but F0-t, p = 0.084). At 99% the Christoffersen independence test is borderline for F1-F3 (p = 0.04-0.07) but not for B3 (0.34-0.37), though it is unreliable with this few breaches.
- **The LSTM does not beat GARCH-copula at either level.** F1-F3 against B3 have FZ0 differences of -0.014 to -0.021 at 95% and +0.012 to +0.043 at 99%, none with |t| above 1. The proposal expected the gain over GARCH-copula to be smaller than over the copula-only benchmark; here it is not detectable.
- **The t copula helps a little.** It lowers FZ0 slightly against the Gaussian for B2 (-0.012, t = -3.4 at 95%) and F1 (-0.003, t = -2.0). Everything else is within noise.

Stress window, February to April 2020 (62 days)

- **Every model fails.** Coverage is rejected at both levels for all models (Kupiec p of 0.005 or less). At 99% the expected breaches are 0.6 and the models record B1 10, B2 9, B3 4, F0 5 and F1-F3 7. CVaR at 99% is understated several-fold (Z2 of 6.7 for B3, 8.2 for F0, 12.6-13.4 for F1-F3, 22-24 for B1 and B2).
- **B3 and F0 are the least bad.** F1-F3 are worse than F0 (FZ0 difference +0.42 at 95%, +1.6 at 99%, t of about 1.7, p about 0.09), and the F2-t gap to B3-t is +0.67 and +2.2 (t = 1.0 and 1.1). None of this is significant on 62 days. The realized-volatility features may react slowly to a sudden jump because they are trailing averages. That was not tested.
- **The cumulative FZ0 plot shows the same.** The LSTM models lose to B3-t in March 2020, regain some of it at 95% over 2021-2026, and stay above it at 99%. B1 and B2 jump in March 2020 and never recover.

Limits

- **Many comparisons and no correction.** Only the F2-t vs B3-t comparison was fixed in advance; all others are secondary.
- **99% is low-powered.** About 19 breaches are expected over 1,883 days and only 0.6 in the stress window.
- **The LSTM forecast is a three-seed average and is refit yearly; GARCH is refit monthly.** The first favours the LSTM, the second GARCH.
- **One portfolio, one period.** Equal-weight ten ETFs, 2019 to June 2026.

**PIT histograms and tail shares (added later, see [tail_drift](../tail_drift/README.md)).** Over 2019-2026 the histograms are close to flat with slightly raised outer bins, the opposite of the selection period: realized returns land in the extreme tails a little more often than forecast, so the forecasts are slightly too narrow. Pooled over assets the share below the 5% mark is 5.3% (F0), 5.4% (F1), 5.0% (F2), 5.3% (F3) and 5.4% (GARCH); above the 95% mark it is 5.6%, 5.7%, 5.2%, 5.7% and 5.1%. At the 1% marks they are 0.95-1.18%, close to nominal. F2 is the best calibrated of the LSTM models. The tail frequencies swing with the volatility regime (F0's lower-5% share runs from 3.5% to 7.9% across years), and the tail-drift page finds that this is mostly a volatility-level effect, not a change of tail shape.
