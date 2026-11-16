# Portfolio CVaR: selection period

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
| scored days | 1010 (2014-12-26 to 2018-12-31) |
| copula window | 500 days, refit monthly |
| joint draws per day | 10000 |
| levels | 95%, 99% |
| Z2 Monte Carlo replications | 10000 |

## Marginal forecasts

Mean negative log-likelihood per day (lower is better).

| asset | F0 | F1 | F2 | F3 | GARCH |
|---|---|---|---|---|---|
| SPY | 1.042 | 1.027 | 1.025 | 1.031 | 1.064 |
| QQQ | 1.309 | 1.303 | 1.297 | 1.297 | 1.337 |
| IWM | 1.371 | 1.356 | 1.358 | 1.355 | 1.377 |
| EFA | 1.220 | 1.200 | 1.198 | 1.205 | 1.206 |
| EEM | 1.573 | 1.578 | 1.564 | 1.575 | 1.570 |
| TLT | 1.115 | 1.117 | 1.113 | 1.118 | 1.112 |
| LQD | 0.219 | 0.211 | 0.200 | 0.207 | 0.213 |
| HYG | 0.311 | 0.269 | 0.268 | 0.276 | 0.295 |
| GLD | 1.165 | 1.161 | 1.165 | 1.168 | 1.150 |
| USO | 2.151 | 2.150 | 2.144 | 2.151 | 2.149 |
| all assets | 1.148 | 1.137 | 1.133 | 1.138 | 1.147 |

Pairwise comparisons, `NLL diff (DM t-stat)`, a - b < 0 means a is better:

| asset | F1 - F0 | F2 - F1 | F3 - F1 | F0 - GARCH | F1 - GARCH | F2 - GARCH | F3 - GARCH |
|---|---|---|---|---|---|---|---|
| SPY | -0.015 (-1.9) | -0.002 (-0.3) | +0.004 (+1.2) | -0.022 (-2.3) | -0.037 (-3.4) | -0.039 (-3.3) | -0.033 (-2.7) |
| QQQ | -0.006 (-0.8) | -0.006 (-1.3) | -0.006 (-1.4) | -0.028 (-3.2) | -0.035 (-3.4) | -0.040 (-3.9) | -0.040 (-3.8) |
| IWM | -0.015 (-2.8) | +0.002 (+0.4) | -0.001 (-0.4) | -0.006 (-0.7) | -0.021 (-2.2) | -0.019 (-1.5) | -0.022 (-2.3) |
| EFA | -0.020 (-2.1) | -0.002 (-0.4) | +0.005 (+1.1) | +0.014 (+1.6) | -0.006 (-0.5) | -0.008 (-0.7) | -0.001 (-0.1) |
| EEM | +0.004 (+0.9) | -0.013 (-2.7) | -0.003 (-0.9) | +0.003 (+0.6) | +0.007 (+1.1) | -0.006 (-0.8) | +0.005 (+0.6) |
| TLT | +0.002 (+0.5) | -0.004 (-1.7) | +0.001 (+0.5) | +0.003 (+0.7) | +0.005 (+0.9) | +0.001 (+0.1) | +0.006 (+1.1) |
| LQD | -0.008 (-2.7) | -0.011 (-2.9) | -0.004 (-1.4) | +0.006 (+1.5) | -0.002 (-0.8) | -0.013 (-2.7) | -0.006 (-1.6) |
| HYG | -0.042 (-6.2) | -0.001 (-0.1) | +0.006 (+2.4) | +0.016 (+1.4) | -0.026 (-3.2) | -0.027 (-2.8) | -0.020 (-2.4) |
| GLD | -0.003 (-0.9) | +0.003 (+0.7) | +0.007 (+1.7) | +0.015 (+3.6) | +0.012 (+2.4) | +0.015 (+2.1) | +0.019 (+2.9) |
| USO | -0.001 (-0.2) | -0.006 (-1.9) | +0.002 (+0.6) | +0.002 (+0.3) | +0.001 (+0.3) | -0.005 (-0.8) | +0.003 (+0.5) |
| all assets | -0.010 (-3.6) | -0.004 (-1.9) | +0.001 (+1.0) | +0.000 (+0.1) | -0.010 (-2.5) | -0.014 (-3.3) | -0.009 (-2.1) |

### Filter diagnostics

Number of the 10 assets whose test rejects at 5% (Ljung-Box on z and z^2,
ARCH-LM, and PIT uniformity), per model. Fewer is better.

| model | LB(10) z p | LB(10) z^2 p | ARCH-LM(10) p | PIT KS p |
|---|---|---|---|---|
| F0 | 0 | 3 | 3 | 5 |
| F1 | 0 | 3 | 3 | 0 |
| F2 | 1 | 3 | 3 | 1 |
| F3 | 0 | 4 | 3 | 1 |
| GARCH | 0 | 2 | 1 | 4 |

The p-values for every asset and model are in [marginal_diagnostics.csv](marginal_diagnostics.csv).

![PIT histograms per asset and model](pit_histograms.png)

## Primary comparison, full period

The headline test, fixed before the test period: F2-t against B3-t on FZ0 (negative = F2-t is better).

| comparison level | FZ0 diff | DM t-stat | p |
|---|---|---|---|
| F2-t - B3-t, 95% | -0.03535 | -1.532 | 0.1256 |
| F2-t - B3-t, 99% | -0.0725 | -1.352 | 0.1765 |

## Portfolio backtests, full period

| model level | days | breaches | expected | Kupiec p | Christoffersen ind p | Christoffersen cc p | Z2 | Z2 p | FZ0 |
|---|---|---|---|---|---|---|---|---|---|
| B1, 95% | 1010 | 70 | 50.5 | 0.007657 | 0.008427 | 0.0008883 | 0.4119 | 0.0031 | 0.4424 |
| B1, 99% | 1010 | 15 | 10.1 | 0.1483 | 0.01726 | 0.02066 | 0.5649 | 0.0411 | 0.8663 |
| B2-gaussian, 95% | 1010 | 66 | 50.5 | 0.03224 | 0.03175 | 0.01006 | 0.4105 | 0.0036 | 0.4371 |
| B2-gaussian, 99% | 1010 | 17 | 10.1 | 0.04685 | 0.02992 | 0.01314 | 0.8355 | 0.008899 | 0.8915 |
| B2-t, 95% | 1010 | 68 | 50.5 | 0.01616 | 0.04641 | 0.007626 | 0.408 | 0.0043 | 0.4335 |
| B2-t, 99% | 1010 | 15 | 10.1 | 0.1483 | 0.01726 | 0.02066 | 0.5763 | 0.0444 | 0.8635 |
| B3-gaussian, 95% | 1010 | 50 | 50.5 | 0.9424 | 0.346 | 0.6397 | 0.05739 | 0.3348 | 0.2656 |
| B3-gaussian, 99% | 1010 | 11 | 10.1 | 0.779 | 0.1049 | 0.2583 | 0.2208 | 0.2333 | 0.6905 |
| B3-t, 95% | 1010 | 54 | 50.5 | 0.6171 | 0.5119 | 0.7117 | 0.1041 | 0.2266 | 0.2638 |
| B3-t, 99% | 1010 | 12 | 10.1 | 0.5595 | 0.1288 | 0.2661 | 0.256 | 0.2076 | 0.678 |
| F0-gaussian, 95% | 1010 | 39 | 50.5 | 0.08424 | 0.2603 | 0.1195 | -0.2164 | 0.9395 | 0.2764 |
| F0-gaussian, 99% | 1010 | 6 | 10.1 | 0.1607 | 0.02436 | 0.02965 | -0.3264 | 0.8431 | 0.6921 |
| F0-t, 95% | 1010 | 39 | 50.5 | 0.08424 | 0.2603 | 0.1195 | -0.2181 | 0.9379 | 0.2768 |
| F0-t, 99% | 1010 | 6 | 10.1 | 0.1607 | 0.02436 | 0.02965 | -0.3445 | 0.8534 | 0.6999 |
| F1-gaussian, 95% | 1010 | 51 | 50.5 | 0.9425 | 0.7867 | 0.9615 | 0.01689 | 0.4414 | 0.2392 |
| F1-gaussian, 99% | 1010 | 10 | 10.1 | 0.9747 | 0.08371 | 0.224 | 0.04495 | 0.4162 | 0.6315 |
| F1-t, 95% | 1010 | 52 | 50.5 | 0.8293 | 0.8394 | 0.9572 | 0.01866 | 0.4337 | 0.24 |
| F1-t, 99% | 1010 | 9 | 10.1 | 0.723 | 0.0651 | 0.1713 | -0.06056 | 0.5504 | 0.6471 |
| F2-gaussian, 95% | 1010 | 54 | 50.5 | 0.6171 | 0.5119 | 0.7117 | 0.07715 | 0.282 | 0.2291 |
| F2-gaussian, 99% | 1010 | 10 | 10.1 | 0.9747 | 0.08371 | 0.224 | 0.03642 | 0.4245 | 0.5968 |
| F2-t, 95% | 1010 | 55 | 50.5 | 0.5216 | 0.5582 | 0.6861 | 0.07893 | 0.2796 | 0.2284 |
| F2-t, 99% | 1010 | 9 | 10.1 | 0.723 | 0.0651 | 0.1713 | -0.06745 | 0.5641 | 0.6055 |
| F3-gaussian, 95% | 1010 | 50 | 50.5 | 0.9424 | 0.346 | 0.6397 | 0.005586 | 0.4732 | 0.2465 |
| F3-gaussian, 99% | 1010 | 10 | 10.1 | 0.9747 | 0.08371 | 0.224 | 0.06433 | 0.3878 | 0.6562 |
| F3-t, 95% | 1010 | 50 | 50.5 | 0.9424 | 0.346 | 0.6397 | -0.004213 | 0.4922 | 0.2467 |
| F3-t, 99% | 1010 | 10 | 10.1 | 0.9747 | 0.08371 | 0.224 | 0.04123 | 0.4206 | 0.6676 |

Kupiec and Christoffersen p-values are for the right number of breaches and for breaches not clustering; a small p-value rejects the model. Z2 > 0 means CVaR is too small on breach days (small Z2 p rejects). FZ0 is the joint VaR-CVaR score, lower is better.

### FZ0 comparisons, full period

| comparison level | FZ0 diff | DM t-stat | p |
|---|---|---|---|
| F0-gaussian - B3-gaussian, 95% | 0.01081 | 0.403 | 0.687 |
| F0-gaussian - B3-gaussian, 99% | 0.00158 | 0.02351 | 0.9812 |
| F1-gaussian - B3-gaussian, 95% | -0.02639 | -1.117 | 0.2639 |
| F1-gaussian - B3-gaussian, 99% | -0.05899 | -0.9247 | 0.3551 |
| F2-gaussian - B3-gaussian, 95% | -0.03651 | -1.568 | 0.1168 |
| F2-gaussian - B3-gaussian, 99% | -0.09374 | -1.597 | 0.1103 |
| F3-gaussian - B3-gaussian, 95% | -0.01909 | -0.7735 | 0.4393 |
| F3-gaussian - B3-gaussian, 99% | -0.03434 | -0.533 | 0.594 |
| F1-gaussian - F0-gaussian, 95% | -0.0372 | -2.604 | 0.009208 |
| F1-gaussian - F0-gaussian, 99% | -0.06057 | -2.179 | 0.02935 |
| F2-gaussian - F1-gaussian, 95% | -0.01012 | -1.161 | 0.2456 |
| F2-gaussian - F1-gaussian, 99% | -0.03475 | -1.366 | 0.172 |
| F3-gaussian - F1-gaussian, 95% | 0.007304 | 1.014 | 0.3104 |
| F3-gaussian - F1-gaussian, 99% | 0.02466 | 1.378 | 0.1683 |
| B3-gaussian - B2-gaussian, 95% | -0.1715 | -3.693 | 0.0002213 |
| B3-gaussian - B2-gaussian, 99% | -0.201 | -1.85 | 0.06425 |
| F0-t - B3-t, 95% | 0.013 | 0.5086 | 0.611 |
| F0-t - B3-t, 99% | 0.02188 | 0.3996 | 0.6895 |
| F1-t - B3-t, 95% | -0.02382 | -1.026 | 0.3048 |
| F1-t - B3-t, 99% | -0.03095 | -0.5442 | 0.5863 |
| F2-t - B3-t, 95% | -0.03535 | -1.532 | 0.1256 |
| F2-t - B3-t, 99% | -0.0725 | -1.352 | 0.1765 |
| F3-t - B3-t, 95% | -0.01714 | -0.7089 | 0.4784 |
| F3-t - B3-t, 99% | -0.01043 | -0.1744 | 0.8616 |
| F1-t - F0-t, 95% | -0.03682 | -2.613 | 0.008968 |
| F1-t - F0-t, 99% | -0.05283 | -1.725 | 0.08461 |
| F2-t - F1-t, 95% | -0.01153 | -1.328 | 0.184 |
| F2-t - F1-t, 99% | -0.04155 | -1.778 | 0.07544 |
| F3-t - F1-t, 95% | 0.006687 | 0.9932 | 0.3206 |
| F3-t - F1-t, 99% | 0.02051 | 1.428 | 0.1533 |
| B3-t - B2-t, 95% | -0.1697 | -3.773 | 0.000161 |
| B3-t - B2-t, 99% | -0.1854 | -1.87 | 0.06144 |
| B2-t - B2-gaussian, 95% | -0.003568 | -1.232 | 0.2178 |
| B2-t - B2-gaussian, 99% | -0.02804 | -1.49 | 0.1361 |
| B3-t - B3-gaussian, 95% | -0.001817 | -0.697 | 0.4858 |
| B3-t - B3-gaussian, 99% | -0.01246 | -0.7927 | 0.4279 |
| F0-t - F0-gaussian, 95% | 0.0003707 | 0.1205 | 0.9041 |
| F0-t - F0-gaussian, 99% | 0.007842 | 0.524 | 0.6003 |
| F1-t - F1-gaussian, 95% | 0.0007506 | 0.3116 | 0.7553 |
| F1-t - F1-gaussian, 99% | 0.01559 | 1.286 | 0.1983 |
| F2-t - F2-gaussian, 95% | -0.0006555 | -0.3562 | 0.7217 |
| F2-t - F2-gaussian, 99% | 0.008783 | 0.81 | 0.418 |
| F3-t - F3-gaussian, 95% | 0.0001342 | 0.06163 | 0.9509 |
| F3-t - F3-gaussian, 99% | 0.01145 | 1.064 | 0.2872 |

`a - b` < 0 means a has the lower FZ0 (is better). The t-statistic is Diebold-Mariano with Newey-West errors.

## Figures

![Portfolio losses and VaR/CVaR at 99%](losses.png)

![Cumulative FZ0 relative to B3-t](fz0_cumulative.png)

## Findings

**Selection period only: 1,010 scored days (late December 2014 to 2018), 3 seeds. Nothing from 2019 on was used. This is the evidence for freezing the configuration, not a final result.**

Marginal forecasts

- **Volatility features help; F1 is the clear step.** Across assets, F1 beats F0 by 0.010 NLL per day (DM t = -3.6). The gain is largest and most reliable for HYG (-0.042, t = -6.2), and also significant for IWM, EFA and LQD.
- **Implied volatility adds a little on top.** F2 beats F1 by 0.004 (t = -1.9), borderline across assets, and it is significant only for EEM and LQD. F2 has the lowest pooled NLL (1.133).
- **Macro features do nothing here.** F3 vs F1 is +0.001 (t = +1.0); it is worse for HYG (t = +2.4) and no better anywhere else.
- **F0 only ties GARCH; F1-F3 beat it.** F0 vs GARCH is 0.000 (t = 0.1) across assets: better on SPY and QQQ, worse on GLD. F1, F2 and F3 beat GARCH across assets (t = -2.5, -3.3 and -2.1).
- **GLD is the exception, again.** Every LSTM is worse than GARCH on GLD (+0.012 to +0.019, t between 2.1 and 3.6), as in the earlier F0 walk-forward. Gold's own implied volatility index (F2) does not fix it.
- **The LSTMs leave slightly more volatility clustering than GARCH.** The Ljung-Box test on squared residuals rejects at 5% for EFA, EEM and HYG for F0-F2, against EFA and HYG for GARCH. ARCH-LM rejects for the same three assets, against EFA only for GARCH. F1 is the best calibrated by the PIT test (0 of 10 assets rejected, against 5 for F0 and 4 for GARCH). The differences are small and rest on single p-values.

Portfolio VaR and CVaR

- **The copula-only benchmarks fail.** B1 and B2 breach too often at 95% (70 and 66-68 breaches against 50.5 expected; Kupiec p between 0.008 and 0.03) and understate CVaR at both levels (Z2 p below 0.05). B1's VaR is flat for months and is breached in clusters, in August 2015 and February 2018.
- **GARCH marginals fix most of that.** B3 passes every test at both levels (all Kupiec and Z2 p-values above 0.2). Its FZ0 is far lower than B2's (-0.17, t = -3.7 at 95%; -0.19 to -0.20, t = -1.9 at 99%).
- **F0 is too cautious.** It breaches 39 times at 95% and 6 times at 99% (expected 50.5 and 10.1), with Z2 below zero: CVaR is oversized. Its VaR sits well above B3's in calm stretches, mainly 2017. Kupiec does not reject (p = 0.08 and 0.16), but Christoffersen independence does at 99% (p = 0.024) on only 6 breaches. Its FZ0 is slightly worse than B3's (+0.011 Gaussian and +0.013 t at 95%; +0.002 and +0.022 at 99%), not significantly.
- **F1 to F3 are calibrated.** Breaches are close to nominal (50-55 at 95%, 9-10 at 99%) and Z2 is near zero. F1 beats F0 on FZ0 (-0.037, t = -2.6 at 95%; -0.053 to -0.061, t = -1.7 to -2.2 at 99%).
- **Against GARCH-copula, the LSTMs' point estimates are better but not significant.** F1, F2 and F3 all have lower FZ0 than B3 at both levels, and F2 has the largest gap (t copula: -0.035 at 95% and -0.073 at 99%, t = -1.5 and -1.4; Gaussian: -0.037 and -0.094, t = -1.6). No difference reaches |t| = 1.96. The gain over GARCH-copula is smaller than over the copula-only benchmark, in the direction the proposal expected.
- **Gaussian and t copulas are indistinguishable here.** FZ0 differences are within about 0.03 and none is significant. The t copula is slightly better for B2 and B3 and slightly worse for the LSTM models at 99%. Its extra tail dependence has little to show in 2015-2018, which had no crash on the scale of 2008 or 2020.

Limits

- **Low power at 99%.** About 10 breaches are expected. The Christoffersen independence test is unreliable with so few (its chi-squared approximation is poor), and Kupiec cannot separate 6 from 10 breaches.
- **A calm sample.** 2017 was unusually quiet, which is when F0's VaR looks too high. The 2020 stress is not in this period.
- **Many comparisons, no correction.** These p-values are for choosing a configuration, not for headline claims.
- **The model used for the portfolio is a three-seed average of forecast parameters.** It carries an ensemble advantage that GARCH, with a single fit, does not have.

What this means for freezing

The LSTM settings (1 layer, 32 hidden units, 60-day window, learning rates, patience) were fixed before any feature-set comparison and were not changed after seeing these results. Nothing here argues for changing the architecture or the copula settings. The test period will run all four feature sets and both copulas, as in the proposal.

**PIT histograms and tail shares (added later, see [tail_drift](../tail_drift/README.md)).** Over 2013-2018 the F0 and GARCH histograms are humped: the middle bins sit above the uniform line and the outer bins below, which means the forecasts were too wide. Pooled over assets, F0 puts 3.8% of PIT values below the 5% mark and 3.3% above the 95% mark (0.48% and 0.42% at the 1% marks); GARCH is closer at the lower end (4.8%, 0.94%) and similar to F0 at the upper end (3.7%, 0.52%). F1-F3 are flatter (lower 5%: 4.5%, 4.7%, 4.3%). This matches F0's too-cautious backtest (39 breaches against 50 expected at 95%). Individual assets are noisy: each bin holds about 50 observations.
