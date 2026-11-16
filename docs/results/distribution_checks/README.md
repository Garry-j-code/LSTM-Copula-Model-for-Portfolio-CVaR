# Distribution checks (proposal section 5.3)

Generated 2026-11-15 by `python scripts/distribution_checks.py` at commit `0b4581e`.

Training sample only (up to 2016-12-31), daily log returns in percent.

## 1. Raw returns

| asset | n | start | mean | std | skew | excess_kurt | jarque_bera_p | LB(10) r^2 p |
|---|---|---|---|---|---|---|---|---|
| SPY | 2266 | 2008-01-03 | 0.027 | 1.342 | -0.080 | 13.007 | 0.000 | 0.000 |
| QQQ | 2266 | 2008-01-03 | 0.042 | 1.384 | -0.100 | 7.319 | 0.000 | 0.000 |
| IWM | 2266 | 2008-01-03 | 0.032 | 1.665 | -0.380 | 5.354 | 0.000 | 0.000 |
| EFA | 2266 | 2008-01-03 | -0.001 | 1.626 | -0.106 | 10.409 | 0.000 | 0.000 |
| EEM | 2266 | 2008-01-03 | -0.007 | 2.105 | 0.302 | 14.957 | 0.000 | 0.000 |
| TLT | 2266 | 2008-01-03 | 0.023 | 0.986 | -0.033 | 1.325 | 0.000 | 0.000 |
| LQD | 2266 | 2008-01-03 | 0.021 | 0.569 | -1.190 | 84.554 | 0.000 | 0.000 |
| HYG | 2266 | 2008-01-03 | 0.022 | 0.828 | 0.420 | 34.201 | 0.000 | 0.000 |
| GLD | 2266 | 2008-01-03 | 0.011 | 1.256 | -0.191 | 6.263 | 0.000 | 0.000 |
| USO | 2266 | 2008-01-03 | -0.084 | 2.291 | -0.124 | 2.199 | 0.000 | 0.000 |

Jarque-Bera tests normality; LB(10) r^2 is a Ljung-Box test on squared
returns (small p = volatility clustering).

## 2. GARCH(1,1) with normal errors

| asset | mu | omega | alpha | beta | alpha+beta | z mean | z std | LB(10) z^2 p |
|---|---|---|---|---|---|---|---|---|
| SPY | 0.0698 | 0.0302 | 0.1359 | 0.8431 | 0.9790 | -0.0466 | 0.9992 | 0.1995 |
| QQQ | 0.0920 | 0.0373 | 0.1145 | 0.8630 | 0.9775 | -0.0473 | 0.9996 | 0.9790 |
| IWM | 0.0696 | 0.0441 | 0.1050 | 0.8739 | 0.9789 | -0.0327 | 0.9998 | 0.0377 |
| EFA | 0.0224 | 0.0261 | 0.1213 | 0.8720 | 0.9933 | -0.0249 | 0.9999 | 0.0255 |
| EEM | 0.0149 | 0.0360 | 0.0970 | 0.8926 | 0.9896 | -0.0213 | 1.0000 | 0.0162 |
| TLT | 0.0158 | 0.0202 | 0.0560 | 0.9224 | 0.9784 | 0.0064 | 0.9999 | 0.6853 |
| LQD | 0.0350 | 0.0082 | 0.1601 | 0.8127 | 0.9729 | -0.0354 | 0.9994 | 0.0003 |
| HYG | 0.0347 | 0.0057 | 0.1574 | 0.8426 | 1.0000 | -0.0490 | 1.0023 | 0.0005 |
| GLD | 0.0077 | 0.0239 | 0.0551 | 0.9291 | 0.9842 | 0.0015 | 1.0002 | 0.4951 |
| USO | -0.0184 | 0.0199 | 0.0650 | 0.9333 | 0.9983 | -0.0305 | 0.9994 | 0.2217 |

z are the standardized residuals. LB(10) z^2 checks that GARCH removed
the volatility clustering (large p = none left).

## 3. Shock distribution fitted to z

| asset | normal_ll | t_nu | t_ll | skewt_nu | skewt_lambda | skewt_ll | lr_stat | lr_pvalue |
|---|---|---|---|---|---|---|---|---|
| SPY | -3216.059 | 5.915 | -3168.037 | 6.137 | -0.107 | -3159.418 | 17.237 | 0.000 |
| QQQ | -3217.033 | 6.113 | -3175.658 | 6.372 | -0.102 | -3167.773 | 15.770 | 0.000 |
| IWM | -3216.111 | 12.641 | -3205.437 | 14.081 | -0.138 | -3193.941 | 22.993 | 0.000 |
| EFA | -3215.689 | 6.747 | -3171.865 | 6.937 | -0.142 | -3158.479 | 26.773 | 0.000 |
| EEM | -3215.869 | 9.245 | -3193.776 | 9.433 | -0.116 | -3185.840 | 15.872 | 0.000 |
| TLT | -3215.035 | 17.113 | -3205.436 | 17.113 | -0.099 | -3200.314 | 10.244 | 0.001 |
| LQD | -3215.384 | 5.833 | -3108.678 | 5.942 | -0.119 | -3099.530 | 18.297 | 0.000 |
| HYG | -3223.153 | 4.427 | -3075.602 | 4.480 | -0.098 | -3068.508 | 14.190 | 0.000 |
| GLD | -3215.770 | 5.014 | -3123.841 | 5.045 | -0.053 | -3121.670 | 4.341 | 0.037 |
| USO | -3215.108 | 10.966 | -3192.972 | 11.348 | -0.079 | -3189.621 | 6.701 | 0.010 |

Log-likelihoods of the normal, Student-t and Hansen skewed-t fitted to z. The
likelihood-ratio test compares skewed-t with Student-t (H0: lambda = 0),
chi-squared with 1 degree of freedom.

## Figures

### SPY

![SPY](SPY.png)

### QQQ

![QQQ](QQQ.png)

### IWM

![IWM](IWM.png)

### EFA

![EFA](EFA.png)

### EEM

![EEM](EEM.png)

### TLT

![TLT](TLT.png)

### LQD

![LQD](LQD.png)

### HYG

![HYG](HYG.png)

### GLD

![GLD](GLD.png)

### USO

![USO](USO.png)

## Findings

**The skewed Student-t is justified for all ten ETFs. Each asset's skew is significant and no asset needs a different family. The weak spots are a gain tail lighter than the model for most assets, and one extreme Lehman-week day each for LQD and HYG.**

- **Fat tails everywhere, to very different degrees.** Raw excess kurtosis runs from 1.3 (TLT) and 2.2 (USO) up to 13-15 (SPY, EEM), 34 (HYG) and 85 (LQD). Moving from a normal to a skewed-t raises the log-likelihood by 15 (TLT) to 155 (HYG), and by more than 90 for GLD, LQD and HYG.
- **Skew is needed for every asset.** The likelihood-ratio test of λ = 0 rejects at 5% for all ten, and below 0.002 for eight of them. GLD (p = 0.037) and USO (p = 0.010) are the weakest cases.
- **The loss side is heavier for every asset.** λ is negative for all ten, from -0.05 (GLD) to -0.14 (IWM, EFA). That is the tail CVaR depends on.
- **Tail heaviness varies a lot.** ν is lowest for HYG (4.5), GLD (5.0) and LQD (5.9), about 6-7 for SPY, QQQ and EFA, and above 9 for EEM (9.4), USO (11.3), IWM (14.1) and TLT (17.1), which are close to normal after GARCH filtering. A single ν per asset, as in the proposal, is a reasonable simplification for the near-normal assets and the tightest fit for the heavy-tailed ones.
- **The loss tail fits well; the gain tail is lighter than the model for most assets.** On the loss side the residual QQ plots follow the fitted skewed-t out to about -4 to -6 for every asset, apart from the two days below. On the gain side SPY, QQQ, IWM, EFA, EEM, LQD and HYG fall below the line at the top: their largest positive residuals are about 2.6-3.6 where the fit expects 3.8-5. One ν per asset cannot give the two tails different heaviness. This matters little for CVaR, which depends on losses, but it may show in the upper end of the PIT histograms and in the joint upside in the copula. TLT's right tail is slightly heavier than the fit; GLD and USO sit almost on the line.
- **Two extreme days sit far outside the fitted tail.** They are LQD on 2008-09-16 (return -6.6%, standardized residual -11.7) and HYG on 2008-09-15 (-3.7%, residual -11.0). Both come in Lehman week, after a very calm period, so GARCH's volatility estimate was tiny. These are real market days from Yahoo's data and are kept, as the proposal requires; we did not check them against a second source, and an ETF price dislocation from its net asset value is possible. No fitted skewed-t gives such a day any real probability. They matter for the 2008 training sample but not for the 2013 onward forecasts.
- **GARCH leaves volatility clustering for five assets.** The Ljung-Box test on squared residuals rejects at 5% for LQD (p = 0.0003), HYG (0.0005), EEM (0.016), EFA (0.025) and IWM (0.038); it is clean for SPY, QQQ, TLT, GLD and USO. Without the 2008 residuals, LQD no longer rejects (p = 0.051, a diagnostic only) and HYG still does (p = 0.017). The LSTM diagnostics on the 2013-2018 selection period flagged EFA, EEM and HYG too, so this looks like a property of those series and not only of the LSTM.
- **HYG's GARCH sits on the stationarity boundary.** Its persistence α + β is 1.0000, and USO's is 0.998. The proposal's condition α + β < 1 is met only to rounding for HYG, so its GARCH variance has no finite long-run level. This is relevant to the B3 benchmark for HYG.
- **USO behaves differently.** Its squared returns stay autocorrelated at about 0.2 across 40 lags, a long-memory pattern GARCH(1,1) captures only through near-unit persistence, though its residuals are close to normal after filtering.
- **What this means for the semi-parametric extension.** These checks do not make a case for replacing the skewed-t tails with a generalized Pareto fit: the loss tails fit except for two single days, and the lighter gain tail matters little for CVaR. The probability-transform histograms of the LSTM forecasts are the real test, and they are in the selection and test results pages.

**Caveats:** these are GARCH residuals with normal quasi-maximum-likelihood errors on 2008-2016 (2,266 days). The LSTM's residuals are checked in the PIT histograms of the portfolio results pages.
