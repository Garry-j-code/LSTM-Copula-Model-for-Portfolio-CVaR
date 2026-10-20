# Distribution checks (proposal section 5.3)

Generated 2026-10-20 by `python scripts/distribution_checks.py` at commit `f5cfe4d`.

Training sample only (up to 2016-12-31), daily log returns in percent.

## 1. Raw returns

| asset | n | start | mean | std | skew | excess_kurt | jarque_bera_p | LB(10) r^2 p |
|---|---|---|---|---|---|---|---|---|
| SPY | 2266 | 2008-01-03 | 0.027 | 1.342 | -0.080 | 13.007 | 0.000 | 0.000 |
| GLD | 2266 | 2008-01-03 | 0.011 | 1.256 | -0.191 | 6.263 | 0.000 | 0.000 |

Jarque-Bera tests normality; LB(10) r^2 is a Ljung-Box test on squared
returns (small p = volatility clustering).

## 2. GARCH(1,1) with normal errors

| asset | mu | omega | alpha | beta | alpha+beta | z mean | z std | LB(10) z^2 p |
|---|---|---|---|---|---|---|---|---|
| SPY | 0.0698 | 0.0302 | 0.1359 | 0.8431 | 0.9790 | -0.0466 | 0.9992 | 0.1995 |
| GLD | 0.0077 | 0.0239 | 0.0551 | 0.9291 | 0.9842 | 0.0015 | 1.0002 | 0.4951 |

z are the standardized residuals. LB(10) z^2 checks that GARCH removed
the volatility clustering (large p = none left).

## 3. Shock distribution fitted to z

| asset | normal_ll | t_nu | t_ll | skewt_nu | skewt_lambda | skewt_ll | lr_stat | lr_pvalue |
|---|---|---|---|---|---|---|---|---|
| SPY | -3216.059 | 5.915 | -3168.038 | 6.137 | -0.107 | -3159.419 | 17.237 | 0.000 |
| GLD | -3215.770 | 5.014 | -3123.841 | 5.045 | -0.053 | -3121.670 | 4.341 | 0.037 |

Log-likelihoods of the normal, Student-t and Hansen skewed-t fitted to z. The
likelihood-ratio test compares skewed-t with Student-t (H0: lambda = 0),
chi-squared with 1 degree of freedom.

## Figures

### SPY

![SPY](SPY.png)

### GLD

![GLD](GLD.png)

## Findings

**The skewed Student-t fits well and is the right choice for both assets.**

- **Fat tails.** The raw returns are far from normal: excess kurtosis is 13.0 for SPY and 6.3 for GLD. Moving from a normal to a Student-t improves the log-likelihood by about 48 (SPY) and 92 (GLD).
- **Skew is needed.** The likelihood-ratio test rejects λ = 0 for SPY (p < 0.001) and for GLD at the 5% level (p = 0.037).
- **The loss side is heavier.** λ is negative for both assets (−0.11 for SPY, −0.05 for GLD), so the left tail is heavier. That is the tail CVaR depends on.
- **Tail heaviness.** ν is about 6 for SPY and 5 for GLD: heavy tails, but with finite variance.
- **GLD fits almost exactly.** The residual QQ plot lies on the line out to ±6.
- **SPY has one misfit: its right tail is lighter than the model predicts.** The largest positive residual is about +3.4, where the fit expects about +5. The middle of the distribution and the left tail, including the 95% and 99% loss quantiles, fit well. A single ν cannot give the two tails different heaviness. This matters little for CVaR, which depends on losses. If needed, the semi-parametric extension in section 5.3 (a generalized Pareto distribution fitted to each tail) addresses it.
- **GARCH works as a filter.** Squared returns are strongly autocorrelated (p ≈ 0). The squared residuals show no clustering left (p = 0.20 for SPY, 0.50 for GLD). Persistence α + β ≈ 0.98 for both.

**Caveat:** these are GARCH residuals. The LSTM's residuals need the same check once it is trained (the probability-transform histograms in section 8).
