# Is the tail shape drifting? (proposal section 5.2)

Generated 2026-11-15 by `python scripts/tail_drift.py` at commit `fb16a21`.

The proposal keeps nu and lambda as single constants per asset and lets them vary over time
only if the diagnostics show the tail shape drifting. This page checks that on the out-of-sample
forecasts of both periods (selection 2013-2018, test 2019 to June 2026). It only reads cached
forecasts: nothing is refit, and **nothing here changes the frozen configuration**. If it points
to drift, that would be a follow-up, labelled as exploratory.

In use: the LSTM learns one nu and lambda per asset at each yearly fold; GARCH refits monthly,
so its yearly value here is the mean over the year.

## 1. The shape in use, year by year

Each cell is the value in use in that calendar year (a different fit each year, not the same
model re-estimated on that year's data).

**F0, nu**

| asset | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SPY | 5.78 | 5.88 | 5.78 | 6.02 | 5.90 | 5.84 | 5.74 | 6.10 | 6.44 | 5.67 | 5.28 | 5.34 | 6.64 | 5.59 |
| QQQ | 6.48 | 6.15 | 6.34 | 5.56 | 6.00 | 6.30 | 5.48 | 5.54 | 6.01 | 5.66 | 5.95 | 5.57 | 5.81 | 5.80 |
| IWM | 6.65 | 6.75 | 6.49 | 6.66 | 6.22 | 7.73 | 7.63 | 6.49 | 8.06 | 7.67 | 5.54 | 5.59 | 5.56 | 5.56 |
| EFA | 5.91 | 5.96 | 5.79 | 5.69 | 5.48 | 6.60 | 5.48 | 6.18 | 5.98 | 5.98 | 5.28 | 5.44 | 5.62 | 5.55 |
| EEM | 5.54 | 5.52 | 5.77 | 6.28 | 5.52 | 6.85 | 6.18 | 5.87 | 8.16 | 7.52 | 5.37 | 6.48 | 6.98 | 7.99 |
| TLT | 6.07 | 8.08 | 8.03 | 8.71 | 7.42 | 8.79 | 8.03 | 9.75 | 8.95 | 5.95 | 9.81 | 9.75 | 6.21 | 10.02 |
| LQD | 5.37 | 5.47 | 5.33 | 5.39 | 5.31 | 5.24 | 5.87 | 6.05 | 6.96 | 5.18 | 6.14 | 6.80 | 5.55 | 7.45 |
| HYG | 4.02 | 4.55 | 4.75 | 4.45 | 4.91 | 4.95 | 4.88 | 4.92 | 4.89 | 5.07 | 4.99 | 5.49 | 5.07 | 5.88 |
| GLD | 5.49 | 5.23 | 4.93 | 4.96 | 5.08 | 4.98 | 4.99 | 4.89 | 4.92 | 5.08 | 5.66 | 5.00 | 5.10 | 5.17 |
| USO | 7.07 | 8.10 | 7.59 | 5.96 | 8.30 | 6.65 | 5.88 | 5.97 | 7.16 | 5.51 | 7.00 | 6.63 | 7.78 | 5.58 |

**F0, lambda**

| asset | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SPY | -0.20 | -0.17 | -0.19 | -0.20 | -0.20 | -0.19 | -0.17 | -0.18 | -0.20 | -0.20 | -0.15 | -0.10 | -0.20 | -0.19 |
| QQQ | -0.18 | -0.14 | -0.15 | -0.15 | -0.17 | -0.17 | -0.15 | -0.18 | -0.18 | -0.20 | -0.18 | -0.09 | -0.16 | -0.18 |
| IWM | -0.16 | -0.14 | -0.17 | -0.18 | -0.17 | -0.19 | -0.17 | -0.18 | -0.20 | -0.19 | -0.14 | -0.08 | -0.09 | -0.09 |
| EFA | -0.17 | -0.17 | -0.18 | -0.17 | -0.16 | -0.19 | -0.14 | -0.17 | -0.18 | -0.19 | -0.15 | -0.17 | -0.17 | -0.16 |
| EEM | -0.13 | -0.11 | -0.13 | -0.14 | -0.11 | -0.13 | -0.13 | -0.14 | -0.16 | -0.16 | -0.08 | -0.12 | -0.13 | -0.13 |
| TLT | 0.01 | -0.07 | -0.09 | -0.09 | -0.10 | -0.10 | -0.11 | -0.10 | -0.07 | -0.06 | -0.07 | -0.07 | -0.05 | -0.08 |
| LQD | -0.16 | -0.16 | -0.13 | -0.09 | -0.13 | -0.12 | -0.13 | -0.14 | -0.13 | -0.09 | -0.12 | -0.13 | -0.09 | -0.12 |
| HYG | -0.15 | -0.12 | -0.12 | -0.13 | -0.12 | -0.11 | -0.12 | -0.13 | -0.11 | -0.13 | -0.12 | -0.02 | -0.11 | -0.12 |
| GLD | -0.09 | -0.07 | -0.09 | -0.06 | -0.05 | -0.04 | -0.05 | -0.06 | -0.06 | -0.05 | -0.04 | -0.07 | -0.06 | -0.07 |
| USO | -0.07 | -0.09 | -0.12 | -0.08 | -0.10 | -0.08 | -0.06 | -0.08 | -0.10 | -0.08 | -0.13 | -0.14 | -0.15 | -0.10 |

**GARCH, nu**

| asset | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SPY | 6.14 | 6.11 | 6.29 | 6.60 | 5.78 | 5.47 | 5.41 | 5.49 | 5.59 | 5.88 | 6.14 | 6.37 | 6.15 | 6.04 |
| QQQ | 6.84 | 6.64 | 6.71 | 6.56 | 5.80 | 5.39 | 5.35 | 5.50 | 5.53 | 6.00 | 6.26 | 6.46 | 6.31 | 6.26 |
| IWM | 20.05 | 16.59 | 16.13 | 16.19 | 13.40 | 11.48 | 10.70 | 10.01 | 10.33 | 11.21 | 11.74 | 11.42 | 10.04 | 9.89 |
| EFA | 7.08 | 6.89 | 7.17 | 7.27 | 6.79 | 6.60 | 6.53 | 6.25 | 6.29 | 6.60 | 6.72 | 6.95 | 6.80 | 6.79 |
| EEM | 7.77 | 8.11 | 9.10 | 10.07 | 9.48 | 9.88 | 10.33 | 9.80 | 9.86 | 9.67 | 9.88 | 9.97 | 9.29 | 8.84 |
| TLT | 21.97 | 18.27 | 23.68 | 21.32 | 15.82 | 15.29 | 14.90 | 14.71 | 14.39 | 15.34 | 15.86 | 16.46 | 16.14 | 15.98 |
| LQD | 6.29 | 6.43 | 6.67 | 6.73 | 6.91 | 7.31 | 7.69 | 7.24 | 7.12 | 7.45 | 7.58 | 7.89 | 7.91 | 8.05 |
| HYG | 3.94 | 4.25 | 4.42 | 4.69 | 4.73 | 4.84 | 4.93 | 4.90 | 4.92 | 5.11 | 5.37 | 5.43 | 5.41 | 5.42 |
| GLD | 5.15 | 4.98 | 4.86 | 5.06 | 5.02 | 5.16 | 5.13 | 5.08 | 4.93 | 4.97 | 5.06 | 5.14 | 5.31 | 5.21 |
| USO | 11.74 | 11.27 | 10.98 | 11.40 | 10.85 | 10.58 | 9.74 | 8.26 | 7.84 | 7.52 | 7.88 | 8.15 | 8.15 | 8.03 |

**GARCH, lambda**

| asset | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SPY | -0.10 | -0.11 | -0.12 | -0.12 | -0.10 | -0.10 | -0.10 | -0.11 | -0.12 | -0.13 | -0.12 | -0.12 | -0.12 | -0.13 |
| QQQ | -0.08 | -0.10 | -0.11 | -0.11 | -0.11 | -0.10 | -0.11 | -0.12 | -0.13 | -0.14 | -0.13 | -0.13 | -0.13 | -0.14 |
| IWM | -0.11 | -0.13 | -0.14 | -0.14 | -0.14 | -0.14 | -0.14 | -0.15 | -0.14 | -0.14 | -0.14 | -0.13 | -0.12 | -0.11 |
| EFA | -0.13 | -0.14 | -0.15 | -0.14 | -0.13 | -0.13 | -0.14 | -0.15 | -0.16 | -0.16 | -0.15 | -0.15 | -0.14 | -0.15 |
| EEM | -0.11 | -0.12 | -0.11 | -0.11 | -0.12 | -0.12 | -0.13 | -0.14 | -0.15 | -0.14 | -0.13 | -0.12 | -0.12 | -0.12 |
| TLT | -0.06 | -0.08 | -0.08 | -0.09 | -0.09 | -0.09 | -0.09 | -0.08 | -0.08 | -0.07 | -0.06 | -0.07 | -0.07 | -0.07 |
| LQD | -0.14 | -0.13 | -0.14 | -0.14 | -0.14 | -0.14 | -0.14 | -0.13 | -0.12 | -0.13 | -0.13 | -0.13 | -0.12 | -0.12 |
| HYG | -0.11 | -0.11 | -0.12 | -0.11 | -0.11 | -0.11 | -0.10 | -0.11 | -0.11 | -0.11 | -0.10 | -0.09 | -0.10 | -0.09 |
| GLD | -0.09 | -0.09 | -0.07 | -0.05 | -0.06 | -0.06 | -0.06 | -0.06 | -0.07 | -0.07 | -0.07 | -0.06 | -0.06 | -0.06 |
| USO | -0.10 | -0.10 | -0.10 | -0.09 | -0.09 | -0.10 | -0.11 | -0.11 | -0.11 | -0.12 | -0.13 | -0.13 | -0.13 | -0.12 |

![nu by year](nu_by_year.png)

## 2. Do the residuals still follow the shape in use?

For each asset and calendar year, a likelihood-ratio test of the standardized residuals
against the skewed-t shape in use, with the scale freed so that a volatility error is not read
as a tail-shape error (chi-squared, 2 degrees of freedom). If the shape were right in every
year, about 5% of asset-years would reject.

| model, period | asset-years | rejected at 5% | expected if no drift | share | binomial p | rejections with heavier tails | median nu_hat / nu in use |
|---|---|---|---|---|---|---|---|
| F0, selection | 60 | 13 | 3 | 0.217 | 6.85e-06 | 1 | 1.36 |
| F0, test | 80 | 23 | 4 | 0.287 | 5e-12 | 5 | 1.58 |
| F1, selection | 60 | 20 | 3 | 0.333 | 5.71e-12 | 4 | 1.21 |
| F1, test | 80 | 23 | 4 | 0.287 | 5e-12 | 8 | 1.62 |
| F2, selection | 60 | 16 | 3 | 0.267 | 2.76e-08 | 2 | 1.25 |
| F2, test | 80 | 27 | 4 | 0.338 | 8.39e-16 | 7 | 1.69 |
| F3, selection | 60 | 16 | 3 | 0.267 | 2.76e-08 | 3 | 1.29 |
| F3, test | 80 | 22 | 4 | 0.275 | 3.8e-11 | 6 | 1.62 |
| GARCH, selection | 60 | 7 | 3 | 0.117 | 0.0297 | 3 | 1.03 |
| GARCH, test | 80 | 17 | 4 | 0.212 | 3.74e-07 | 8 | 1.09 |

"Heavier tails" counts the rejections where the year's own fit has a smaller nu than the one in use.
**A rejection does not by itself mean the tail shape drifted.** Residuals whose volatility is
mistimed within a year (clustering the model left behind) look heavier-tailed than the shape in
use even if the true shape never changes, and the filter diagnostics show the LSTMs leave more of
that than GARCH. The test also has modest power against small shifts, with about 250 days per
asset-year (124 for 2026). Per asset, the number of years rejected (selection and test together):

| asset | F0 rejections of 14 years | GARCH rejections of 14 years |
|---|---|---|
| SPY | 3 | 4 |
| QQQ | 3 | 4 |
| IWM | 3 | 2 |
| EFA | 3 | 1 |
| EEM | 5 | 3 |
| TLT | 3 | 0 |
| LQD | 5 | 2 |
| HYG | 5 | 3 |
| GLD | 2 | 2 |
| USO | 4 | 3 |

Every test is in [lr_tests.csv](lr_tests.csv).

## 3. How often the PIT lands in each tail

Share of PIT values (all assets pooled) below 1% or 5% or above 95% or 99%. A calibrated forecast
gives exactly the nominal 1% and 5%.

| model, period | lower 1% | lower 5% | upper 5% | upper 1% |
|---|---|---|---|---|
| F0, selection | 0.0048 | 0.0377 | 0.0326 | 0.0042 |
| F0, test | 0.0105 | 0.0525 | 0.0563 | 0.0105 |
| F1, selection | 0.0070 | 0.0448 | 0.0406 | 0.0062 |
| F1, test | 0.0110 | 0.0543 | 0.0573 | 0.0118 |
| F2, selection | 0.0075 | 0.0466 | 0.0498 | 0.0074 |
| F2, test | 0.0098 | 0.0503 | 0.0524 | 0.0099 |
| F3, selection | 0.0066 | 0.0433 | 0.0398 | 0.0064 |
| F3, test | 0.0109 | 0.0528 | 0.0568 | 0.0113 |
| GARCH, selection | 0.0094 | 0.0481 | 0.0371 | 0.0052 |
| GARCH, test | 0.0116 | 0.0542 | 0.0512 | 0.0095 |

Pooled over ten correlated assets, so a deviation counts for less than the sample size suggests.
By year, F0 and GARCH:

**F0**

| year | lower 1% | lower 5% | upper 5% | upper 1% |
|---|---|---|---|---|
| 2013 | 0.0048 | 0.0302 | 0.0198 | 0.0056 |
| 2014 | 0.0012 | 0.0373 | 0.0214 | 0.0016 |
| 2015 | 0.0048 | 0.0520 | 0.0417 | 0.0048 |
| 2016 | 0.0071 | 0.0401 | 0.0464 | 0.0079 |
| 2017 | 0.0024 | 0.0179 | 0.0255 | 0.0028 |
| 2018 | 0.0088 | 0.0486 | 0.0406 | 0.0028 |
| 2019 | 0.0056 | 0.0393 | 0.0429 | 0.0048 |
| 2020 | 0.0229 | 0.0704 | 0.0791 | 0.0158 |
| 2021 | 0.0099 | 0.0540 | 0.0536 | 0.0075 |
| 2022 | 0.0143 | 0.0785 | 0.0665 | 0.0163 |
| 2023 | 0.0028 | 0.0380 | 0.0536 | 0.0100 |
| 2024 | 0.0052 | 0.0440 | 0.0377 | 0.0056 |
| 2025 | 0.0092 | 0.0352 | 0.0424 | 0.0088 |
| 2026 | 0.0171 | 0.0683 | 0.0943 | 0.0203 |

**GARCH**

| year | lower 1% | lower 5% | upper 5% | upper 1% |
|---|---|---|---|---|
| 2013 | 0.0079 | 0.0456 | 0.0290 | 0.0056 |
| 2014 | 0.0111 | 0.0552 | 0.0337 | 0.0036 |
| 2015 | 0.0103 | 0.0583 | 0.0421 | 0.0040 |
| 2016 | 0.0083 | 0.0425 | 0.0429 | 0.0071 |
| 2017 | 0.0068 | 0.0303 | 0.0382 | 0.0052 |
| 2018 | 0.0120 | 0.0566 | 0.0367 | 0.0056 |
| 2019 | 0.0103 | 0.0452 | 0.0448 | 0.0075 |
| 2020 | 0.0233 | 0.0617 | 0.0506 | 0.0103 |
| 2021 | 0.0123 | 0.0552 | 0.0460 | 0.0052 |
| 2022 | 0.0112 | 0.0693 | 0.0598 | 0.0135 |
| 2023 | 0.0036 | 0.0480 | 0.0576 | 0.0092 |
| 2024 | 0.0107 | 0.0524 | 0.0448 | 0.0079 |
| 2025 | 0.0096 | 0.0440 | 0.0492 | 0.0116 |
| 2026 | 0.0122 | 0.0618 | 0.0634 | 0.0114 |

![Tail shares by year](tail_rates_by_year.png)

## Findings

**No evidence of persistent tail-shape drift. The constant nu and lambda stay as they are. What does move with the market is the volatility level, and the forecasts adapt to it too slowly, mainly for the LSTM.** Nothing here changes the frozen configuration.

- **The shape in use changes only modestly.** The LSTM's nu is a constant learned at each yearly fold and stays in a band for each asset: SPY 5.3-6.6, QQQ 5.3-6.5, GLD 4.9-5.7, but TLT 6-10, EEM 5.4-8.2 and USO 5.5-8.3, and HYG rises from 4.0 to 5.9. GARCH's nu, re-estimated each month on a growing sample, drifts slowly with the sample: it falls for IWM (about 20 to 10), TLT (22 to 15) and USO (12 to 8) as more of the 2008-2009 crisis weighs in, and rises for HYG (3.9 to 5.4) and LQD (6.3 to 8.0).
- **Each year's residuals often do not match the shape in use, but mostly because the tails are lighter, not heavier.** The year-by-year likelihood-ratio test rejects for 36 of 140 asset-years for F0 (26%), 43 for F1 and F2, 38 for F3 (27-31%) and 24 for GARCH (17%), against about 7 expected. For F0, 30 of the 36 rejections have the year's own fit showing lighter tails than the nu in use, and across all F0 asset-years nu-hat exceeds the nu in use 75% of the time (median ratio 1.4 in the selection period and 1.6 in the test period). That is the opposite of what leftover volatility clustering alone would produce. A constant nu learned over a training sample that includes the 2008-2009 crisis is heavier than a typical later year needs.
- **The exceptions are the stress years.** In 2020 F0's year-specific nu-hat is 4.9 against 6.0 in use (GARCH 4.3 against 6.8): the crash year had heavier tails than assumed. 2025 is slightly heavier too (5.3 against 5.7). In every other year the median asset's year-specific nu-hat is above the one in use.
- **The year-specific estimates are noisy and do not persist.** They range from 4.9 (2020) to 23.0 (2023) across the median asset, and the correlation of an asset's log nu-hat with the next year's is 0.09. A slow drift in tail shape would show up as persistence; this looks like estimation noise (about 250 days per asset-year) plus regime events. Rejections are concentrated in 2015, 2021-2023 (40-70% of assets) and absent in 2013, 2025 and 2026.
- **Tail frequencies swing with the volatility regime, which is a scale effect.** F0's pooled lower-5% share runs from 1.8% in calm 2017 to 7.9% in 2022, and its upper-5% share from 2.0% in 2013 to 9.4% in 2026 (124 days). GARCH moves less (lower 5%: 3.0% to 6.9%), which fits its monthly refit against the LSTM's yearly one. In 2013-2018 the forecasts were too wide (F0: 3.8% below the 5% mark, 0.48% below the 1% mark); in 2019-2026 they are about right at 1% (F0 1.05%, GARCH 1.16%) and slightly narrow at 5% (5.3% and 5.4%). The likelihood-ratio test frees the scale, so these swings are not what it detects.
- **What this means for the proposal's rule.** The proposal lets nu and lambda vary over time only if the diagnostics show the tail shape drifting. They do not. The dominant miscalibration is the volatility level over time, which points to the sigma forecast (for example refit frequency, which was not tested), not to the shape. A regime-dependent nu, heavier in crashes, is a possible exploratory follow-up, labelled as such.
- **Per asset:** F0 rejects in 5 of 14 years for EEM, LQD and HYG and 2-4 for the others; GARCH is 0-4. TLT rejects in 3 years for F0 and none for GARCH.

**Limits:** about 250 days per asset-year, so modest power against small shifts and noisy nu-hat. The pooled tail shares combine ten correlated assets. GARCH's yearly shape is the average of twelve monthly values. The 2026 sample is half a year.
