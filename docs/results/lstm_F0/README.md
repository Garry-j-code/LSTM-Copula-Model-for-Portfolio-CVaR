# LSTM (F0) vs GARCH-skewed-t

Generated 2026-10-20 by `python scripts/train_lstm.py` at commit `88c0331`.

Each asset's LSTM is trained on 2008-2016 with
3 random seeds. The seeds train side by side and stop together at the epoch
with the lowest validation loss (2017-2018) averaged across
seeds. GARCH(1,1) with skewed-t errors is fit on the same training data. Both are scored one
day ahead on the validation sample; the test period is not used.

## Settings

| setting | value |
|---|---|
| features | ret |
| lookback | 60 |
| hidden | 32 |
| layers | 1 |
| lr | 0.001 |
| batch_size | 64 |
| max_epochs | 200 |
| patience | 20 |
| clip | 1.000 |
| seeds | (0, 1, 2) |

## Validation log-likelihood

| asset | train start | n train | n val | best epoch | train NLL | val NLL LSTM | seed sd | val NLL GARCH | LSTM - GARCH | DM t-stat | nu LSTM | lam LSTM | nu GARCH | lam GARCH |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SPY | 2008-04-01 | 2206 | 502 | 16 | 1.341 | 0.919 | 0.011 | 0.930 | -0.011 | -0.915 | 5.951 | -0.172 | 6.061 | -0.110 |
| GLD | 2008-04-01 | 2206 | 502 | 48 | 1.493 | 0.962 | 0.026 | 0.948 | 0.014 | 3.381 | 5.647 | -0.046 | 4.935 | -0.057 |

NLL is the mean negative log-likelihood per day (lower is better). The LSTM's NLL is
averaged across seeds; "seed sd" is the standard deviation of the per-seed means. "LSTM -
GARCH" < 0 means the LSTM forecasts better; the DM t-statistic uses Newey-West standard errors (|t| > 1.96 is
significant at 5%). Training starts later than 2008 because rolling features
and the 60-day window need history.

## Residual diagnostics (validation)

| model | LB(10) z p | LB(10) z^2 p | ARCH-LM(10) p | PIT KS p |
|---|---|---|---|---|
| SPY LSTM | 0.179 | 0.086 | 0.129 | 0.005 |
| SPY GARCH | 0.598 | 0.252 | 0.262 | 0.003 |
| GLD LSTM | 0.286 | 0.435 | 0.524 | 0.034 |
| GLD GARCH | 0.377 | 0.358 | 0.396 | 0.156 |

Large p-values are good: no autocorrelation left (Ljung-Box on z), no volatility clustering
left (Ljung-Box on z^2, ARCH-LM), and probability transforms consistent with uniform (KS).
The LSTM diagnostics and figures use the seed-averaged forecast (mean of mu, sigma, nu and
lambda across seeds).

## Figures

### SPY

![SPY](SPY.png)

### GLD

![GLD](GLD.png)

## Findings

**Validation only, 3 seeds.** With past returns only, the LSTM does not beat GARCH: it ties on SPY and is slightly worse on GLD.

- **SPY: a tie.** The LSTM's mean NLL is 0.011 lower per day, but the difference is not significant (DM t = −0.91). A single-seed run had shown a significant LSTM win (−0.030, t = −2.19). That run's early stopping had picked a lucky epoch on a noisy single-seed validation curve. Averaging seeds removed most of that luck, and the advantage went with it. The two models' σ forecasts are very close. Both catch the February 2018 spike and the late-2018 selloff; the LSTM reacts a little more sharply.
- **GLD: the LSTM is worse.** Its mean NLL is 0.014 higher per day (DM t = 3.38, significant). Its σ hovers around 0.8% and moves less than GARCH's. Gold was calm and stable in 2017–2018, so there was little to forecast, and the LSTM learned little beyond the average level.
- **Seeds disagree more than the gaps.** The standard deviation of the per-seed NLL is 0.011 for SPY and 0.026 for GLD, about the same size as the LSTM–GARCH differences. Single-seed results are not reliable here.
- **The averaged validation curve still wiggles**, by about ±0.02 between epochs. The band shows the seeds mostly moving up and down together, so this noise comes from the validation data and the training dynamics, not from the seeds. More seeds would not remove it. A smaller or decaying learning rate would.
- **Both work as filters, though the LSTM is borderline on SPY.** No residual autocorrelation is left (all Ljung-Box p > 0.17). The SPY LSTM leaves slight volatility clustering (Ljung-Box on z², p = 0.09; ARCH-LM, p = 0.13). That is not significant at 5%, but it is weaker than GARCH (0.25 and 0.26).
- **Calibration is imperfect for both, in the same way.** The PIT histograms are humped in the middle, so the forecasts were too wide for the unusually calm 2017. The KS test rejects uniformity at 5% for the LSTM on both assets and for GARCH on SPY. This comes from the period, not specifically from the LSTM.
- **ν is barely learned.** The LSTM's ν stays near its starting value of 6 (5.95 for SPY, 5.65 for GLD), while GARCH estimates 4.9 for GLD. λ does move (−0.17 for SPY). With one learning rate for all weights, the scalar ν gets too little update before early stopping. Possible fixes: a higher learning rate for ν and λ, or starting them from the training-sample skewed-t fit.
- **The LSTM still has a small advantage that GARCH lacks:** it picks its stopping epoch on validation data. The fair comparison is on the test period.
