# Sanity check: the reference paper's setup

Generated 2026-11-15 by `python scripts/paper_setup.py` at commit `a7e2808`.

The reference paper uses 2013-2023 with one chronological 80/20 split, an LSTM per asset
and a t copula fit once. This reruns that design with our F0 LSTM, on the same ten-ETF
equal-weight portfolio and the same backtests. It is **supplementary**: it was run after the
main test period and nothing in the main study depends on it. Unlike the main study there are
no yearly refits and no rolling copula.

Choices the paper does not specify, and ours: the LSTM trains on the first 90% of the
training sample and early-stops on the last 10%; the copula is fit on the in-sample PITs of
both marginals' fits; portfolio returns average simple returns.

## Settings

| setting | value |
|---|---|
| sample | 2013-01-01 to 2023-12-31, 80/20 chronological |
| LSTM trained to | 2020-11-27 |
| LSTM early-stopped on to | 2021-10-15 |
| test sample | 2021-10-18 to 2023-12-29 (554 days) |
| copula | t, fit once on in-sample PITs |
| joint draws per day | 10000 |

## Marginal forecasts on the test sample

Mean negative log-likelihood per day (lower is better). All-assets DM t-statistic for
LSTM - GARCH: +4.86.

| asset | LSTM | GARCH | LSTM - GARCH |
|---|---|---|---|
| SPY | 1.518 | 1.543 | -0.025 |
| QQQ | 1.865 | 1.862 | 0.003 |
| IWM | 1.923 | 1.846 | 0.077 |
| EFA | 1.476 | 1.505 | -0.030 |
| EEM | 1.588 | 1.600 | -0.012 |
| TLT | 1.798 | 1.640 | 0.158 |
| LQD | 1.117 | 1.076 | 0.040 |
| HYG | 0.881 | 0.880 | 0.001 |
| GLD | 1.283 | 1.281 | 0.002 |
| USO | 2.273 | 2.223 | 0.050 |
| all assets | 1.572 | 1.546 | 0.026 |

## Portfolio backtests

| model level | days | breaches | expected | Kupiec p | Christoffersen ind p | Christoffersen cc p | Z2 | Z2 p | FZ0 |
|---|---|---|---|---|---|---|---|---|---|
| B1, 95% | 554 | 29 | 27.7 | 0.8014 | 0.2571 | 0.5097 | -0.00579 | 0.4999 | 0.6319 |
| B1, 99% | 554 | 4 | 5.54 | 0.489 | 0.8092 | 0.7645 | -0.2303 | 0.6807 | 1.066 |
| F0 LSTM + static t copula (paper), 95% | 554 | 38 | 27.7 | 0.05673 | 0.8001 | 0.1577 | 0.3159 | 0.05939 | 0.5026 |
| F0 LSTM + static t copula (paper), 99% | 554 | 7 | 5.54 | 0.5492 | 0.6718 | 0.7641 | 0.1382 | 0.3474 | 0.8012 |
| GARCH + static t copula, 95% | 554 | 43 | 27.7 | 0.005617 | 0.149 | 0.007627 | 0.4971 | 0.008799 | 0.547 |
| GARCH + static t copula, 99% | 554 | 6 | 5.54 | 0.8463 | 0.7167 | 0.9189 | 0.07115 | 0.4029 | 0.8467 |

### FZ0 comparisons

| comparison level | FZ0 diff | DM t-stat | p |
|---|---|---|---|
| F0 LSTM + static t copula (paper) - GARCH + static t copula, 95% | -0.04447 | -1.418 | 0.1562 |
| F0 LSTM + static t copula (paper) - GARCH + static t copula, 99% | -0.04551 | -0.6626 | 0.5076 |
| F0 LSTM + static t copula (paper) - B1, 95% | -0.1293 | -2.212 | 0.02694 |
| F0 LSTM + static t copula (paper) - B1, 99% | -0.2649 | -2.144 | 0.03202 |
| GARCH + static t copula - B1, 95% | -0.08483 | -1.316 | 0.188 |
| GARCH + static t copula - B1, 99% | -0.2194 | -1.389 | 0.1648 |

`a - b` < 0 means a has the lower FZ0 (is better).

## Findings

**A supplementary rerun of the paper's design on our data, 554 test days (2021-10-18 to 2023-12-29), run after the main test period. It is not a replication of the paper's numbers: the paper's accuracy metric is undefined and we do not compare against it.**

- **With one fit and no refits, the LSTM is the worse marginal forecaster on average.** Across assets its NLL is 0.026 per day above GARCH's (DM t = +4.86). It is better for SPY, EFA and EEM, and clearly worse for TLT (+0.158), IWM (+0.077), USO (+0.050) and LQD (+0.040). The test sample contains the 2022 rate shock, which neither model's training period (to November 2020) covered. GARCH, which carries its volatility forward day by day, may adapt to such a shift better than a network that is never refit. That was not tested. The main study refits the LSTM every year, and in the main test its F0 version ties GARCH.
- **At the portfolio level the LSTM is not worse.** F0 with a static t copula has a lower FZ0 than GARCH with the same copula, by 0.044 at 95% (t = -1.4) and 0.046 at 99% (t = -0.7); neither is significant. A worse average marginal NLL does not imply worse portfolio risk, because the portfolio score depends on the aggregate and on the dependence.
- **Calibration.** At 99% both are fine (7 and 6 breaches against 5.5 expected). At 95% both breach too often: 38 for the LSTM (Kupiec p = 0.057) and 43 for GARCH (p = 0.006, Z2 p = 0.009).
- **The LSTM version beats plain historical simulation; the GARCH version does so only insignificantly.** F0 with a static t copula is better than B1 by 0.13 at 95% (t = -2.2) and 0.26 at 99% (t = -2.1). GARCH with the static copula is also lower, but not significantly (t = -1.3 and -1.4). B1 itself is well calibrated on this sample (29 and 4 breaches against 27.7 and 5.5).
- **Limits.** One split, 554 days (5.5 expected breaches at 99%). The choices the paper does not specify (a 90/10 split of the training sample for early stopping, copula fit on in-sample PITs) are ours, and different choices could change the picture.
