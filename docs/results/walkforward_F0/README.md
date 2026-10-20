# Walk-forward validation: LSTM (F0) vs GARCH-skewed-t

Generated 2026-10-20 by `python scripts/walk_forward.py` at commit `c78a4a8`.

Each year from 2013 to 2018 is scored out of sample. For scored
year Y, the LSTM (3 seeds) trains on data up to the end of Y-2 and early-stops on
year Y-1, using the validation loss averaged across seeds. GARCH(1,1) with skewed-t errors fits
on all data up to the end of Y-1. Both then forecast every day of Y one day ahead with fixed
parameters. The scaler is refit in each fold on that fold's training rows. The test period
(after 2018-12-31) is never used.

This replaces the proposal's single 2017-2018 validation split: scoring several years, none
of which is used to choose its own stopping epoch, gives a less noisy and less biased
comparison.

## Settings

| setting | value |
|---|---|
| features | ret |
| lookback | 60 |
| scored years | 2013-2018 |
| hidden | 32 |
| layers | 1 |
| lr | 0.001 |
| shape_lr | 0.010 |
| lr_patience | 5 |
| lr_factor | 0.500 |
| batch_size | 64 |
| max_epochs | 200 |
| patience | 20 |
| clip | 1.000 |
| seeds | (0, 1, 2) |

## Pooled over all scored years

| asset | years | n days | NLL LSTM | NLL GARCH | LSTM - GARCH | DM t-stat | years LSTM better |
|---|---|---|---|---|---|---|---|
| SPY | 2013-2018 | 1510 | 1.023 | 1.052 | -0.028 | -4.181 | 5 of 6 |
| GLD | 2013-2018 | 1510 | 1.266 | 1.249 | 0.017 | 5.027 | 1 of 6 |

NLL is the mean negative log-likelihood per day (lower is better); the LSTM's is averaged
across seeds. "LSTM - GARCH" < 0 means the LSTM forecasts better. The DM t-statistic is a
Diebold-Mariano test with Newey-West standard errors on the pooled daily differences
(|t| > 1.96 is significant at 5%).

## Per scored year

| asset, scored year | train from | n train | best epoch | NLL LSTM | NLL GARCH | LSTM - GARCH | DM t-stat | nu LSTM | lam LSTM | nu GARCH | lam GARCH |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SPY 2013 | 2008-04-01 | 948 | 26 | 1.001 | 1.041 | -0.040 | -3.455 | 5.785 | -0.195 | 6.272 | -0.087 |
| SPY 2014 | 2008-04-01 | 1198 | 41 | 0.965 | 1.001 | -0.036 | -2.321 | 5.883 | -0.172 | 6.163 | -0.097 |
| SPY 2015 | 2008-04-01 | 1450 | 23 | 1.256 | 1.316 | -0.060 | -4.898 | 5.782 | -0.190 | 6.004 | -0.119 |
| SPY 2016 | 2008-04-01 | 1702 | 36 | 1.054 | 1.088 | -0.034 | -1.621 | 6.017 | -0.201 | 6.580 | -0.116 |
| SPY 2017 | 2008-04-01 | 1954 | 17 | 0.597 | 0.577 | 0.020 | 1.320 | 5.899 | -0.201 | 6.061 | -0.110 |
| SPY 2018 | 2008-04-01 | 2206 | 16 | 1.264 | 1.285 | -0.021 | -1.044 | 5.843 | -0.195 | 5.434 | -0.091 |
| GLD 2013 | 2008-04-01 | 948 | 19 | 1.626 | 1.608 | 0.018 | 1.702 | 5.495 | -0.090 | 5.483 | -0.072 |
| GLD 2014 | 2008-04-01 | 1198 | 12 | 1.319 | 1.296 | 0.023 | 2.597 | 5.230 | -0.073 | 5.009 | -0.091 |
| GLD 2015 | 2008-04-01 | 1450 | 95 | 1.324 | 1.307 | 0.017 | 2.467 | 4.927 | -0.090 | 4.786 | -0.080 |
| GLD 2016 | 2008-04-01 | 1702 | 14 | 1.385 | 1.388 | -0.003 | -0.898 | 4.960 | -0.063 | 5.022 | -0.063 |
| GLD 2017 | 2008-04-01 | 1954 | 15 | 0.989 | 0.968 | 0.020 | 3.202 | 5.077 | -0.054 | 4.935 | -0.057 |
| GLD 2018 | 2008-04-01 | 2206 | 26 | 0.952 | 0.923 | 0.030 | 2.661 | 4.982 | -0.039 | 5.176 | -0.063 |

## Residual diagnostics, all scored years

| model | LB(10) z p | LB(10) z^2 p | ARCH-LM(10) p | PIT KS p |
|---|---|---|---|---|
| SPY LSTM | 0.339 | 0.038 | 0.039 | 0.006 |
| SPY GARCH | 0.538 | 0.030 | 0.031 | 0.002 |
| GLD LSTM | 0.033 | 0.000 | 0.000 | 0.000 |
| GLD GARCH | 0.097 | 0.007 | 0.006 | 0.004 |

Large p-values are good: no autocorrelation left (Ljung-Box on z), no volatility clustering
left (Ljung-Box on z^2, ARCH-LM), and probability transforms consistent with uniform (KS).
The LSTM rows use the seed-averaged forecast (mean of mu, sigma, nu and lambda across seeds).

## Figures

### SPY

![SPY](SPY.png)

![SPY training curves](SPY_curves.png)

### GLD

![GLD](GLD.png)

![GLD training curves](GLD_curves.png)

## Findings

**With the same information as GARCH (past returns only), the LSTM is clearly better for SPY and clearly worse for GLD.**

- **SPY: the LSTM wins.** It beats GARCH in 5 of 6 years, mostly 2013–2016 (pooled −0.028 per day, DM t = −4.18). Its σ reacts more sharply to selloffs (August 2015, early 2016, February 2018) and drops lower in calm stretches.
  - A likely reason is the leverage effect: equity volatility rises more after drops than after rallies. GARCH(1,1) is symmetric and cannot capture that. **This is untested.** An asymmetric GARCH (GJR) benchmark would show how much of the gain is just asymmetry.
- **GLD: the LSTM loses.** It is worse in 5 of 6 years (pooled +0.017, t = 5.03).
  - **Poor filtering.** Its residuals keep strong volatility clustering (Ljung-Box on z², p ≈ 10⁻¹¹; GARCH's p is 0.007).
  - **Volatility stays too high in calm periods.** In 2017–2018 its σ stays near 0.85% while GARCH tracks the calm down to about 0.65%. With only 60 days of returns as input, the LSTM does not follow slow changes in gold's volatility level.
  - **Next test.** F1's 5/21/63-day realized volatility features are the obvious thing to try.
- **Tails are now learned.** With a separate learning rate for ν and λ, the LSTM's ν matches GARCH's year by year for GLD (about 4.9–5.5) and is close for SPY (about 5.8–6.0). λ settles around −0.2 for SPY and −0.05 to −0.09 for GLD. Before this fix, ν stayed at its starting value of 6. That cost GLD likelihood: the pooled gap was +0.024 before the fix.
- **Training is stable enough.** After the learning rate drops, the early-stopping year's loss goes flat, so the chosen epoch on a plateau (e.g. 95 for GLD 2015) makes little difference. One exception: the GLD 2014 fold overfits, with training loss falling while the stopping year's loss rises after epoch 12.
- **Calibration is imperfect for both models.** The pooled PIT KS tests reject for both models on both assets. GARCH is worse on SPY (p = 0.002 vs 0.006) and better on GLD (0.004 vs 0.0001).
- **The single 2017–2018 split was unrepresentative.** Those were SPY's two weakest LSTM years, so the earlier single-split "tie" understated the LSTM on SPY.
