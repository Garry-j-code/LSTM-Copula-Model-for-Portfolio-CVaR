# Feature-Enriched LSTM-Copula Models for Portfolio CVaR

This project forecasts one-day Conditional Value-at-Risk (CVaR) for a multi-asset ETF portfolio in two stages:

1. **Per-asset forecast.** For each asset, an LSTM forecasts tomorrow's return distribution, a skewed Student-t.
2. **Joint model.** A copula captures how the assets move together.

It builds on Xu et al. (2025) and tests whether adding volatility and macro features to the LSTM improves the risk forecasts. The comparison models are historical simulation, a copula on empirical marginals, and GARCH-copula.

## Status and main results

The study is complete: the ten-ETF portfolio, F0-F3, the benchmarks, the backtests and the single run of the test period are all done. The configuration was frozen before any 2019+ forecast was produced, and the headline comparison was fixed at the same time: **F2-t** (LSTM with implied-volatility features, t copula) against **B3-t** (GARCH-copula) on FZ0.

- **Headline: no difference.** F2-t minus B3-t is -0.018 (Diebold-Mariano t = -0.64) at 95% and +0.013 (t = +0.17) at 99%. Better per-asset forecasts did not give a measurably better portfolio CVaR than GARCH-copula.
- **Per-asset forecasts improve with volatility features.** Across assets F1 beats F0 by 0.013 NLL per day (t = -5.1) and F1-F3 beat GARCH (t = -3.6 to -4.1). F0 alone only ties GARCH, so the gain comes from the features, not from the LSTM's form. Macro features add nothing.
- **GARCH marginals beat empirical marginals.** B3 beats B2 on FZ0 (t = -2.0 to -2.3). Gaussian and t copulas are nearly indistinguishable.
- **February-April 2020:** every model fails coverage; GARCH-copula and F0 are the least bad.
- **At 99%** every model breaches too often and understates CVaR on breach days. The test has little power there.
- **Tail shape:** no persistent drift, so nu and lambda stay constant. The volatility level is what moves with the market.
- **Sensitivity checks:** replacing USO with DBC changes nothing; the reference paper's single-split design gives worse per-asset forecasts for a model that is never refit.

Read the Findings on each results page below for the detail and the limits. These are the pages to cite.

## Departures from the proposal

Each is documented in the code and on the results pages:

1. **Walk-forward validation** over 2013-2018 instead of a single 2017-2018 split.
2. **Portfolio return** averages simple returns (log returns are converted first) instead of the proposal's w'r on log returns. This is exact for an equal-weight portfolio rebalanced daily.
3. **Seed-averaged marginal.** The LSTM forecast used downstream is the mean of the three seeds' forecast parameters (the proposal says to run three seeds and report the mean).
4. **The copula is fit on the PITs as given**, not re-ranked into pseudo-observations.
5. **GARCH refits monthly**, as in the proposal. The earlier F0 walk-forward page used annual refits, so it is not exactly comparable to the later pages.
6. **Selection period.** A 500-day copula window cannot start before about January 2015 because the first out-of-sample forecasts are in January 2013, so the configuration was chosen on 2015-2018 and the 99% tests there have low power.

Choices the proposal leaves open: each asset's implied-volatility index follows the earlier version of the proposal (EFA, EEM and HYG use VIX), and the reference-paper rerun splits its training sample 90/10 for early stopping and fits its copula on in-sample PITs.

## Documentation index

| Document | What it is |
|---|---|
| [docs/results/distribution_checks/README.md](docs/results/distribution_checks/README.md) | Section 5.3 checks on the 2008–2016 training data for all ten ETFs: raw-return moments, GARCH(1,1) fit, normal vs Student-t vs skewed-t fits to the residuals, and the test of whether skew is needed. Concludes that the skewed-t is the right distribution for every asset; the weak spots are a gain tail lighter than the model for most assets and one extreme Lehman-week day each for LQD and HYG. |
| [docs/results/lstm_F0/README.md](docs/results/lstm_F0/README.md) | First LSTM run with feature set F0 (past returns only) for SPY and GLD, compared with GARCH(1,1)-skewed-t on the 2017–2018 validation data: log-likelihood, Diebold-Mariano test, residual diagnostics and PIT histograms. |
| [docs/results/walkforward_F0/README.md](docs/results/walkforward_F0/README.md) | Walk-forward validation of the F0 LSTM against GARCH(1,1)-skewed-t, scoring each year 2013–2018 out of sample. The LSTM is clearly better for SPY and clearly worse for GLD. |
| [docs/results/selection/README.md](docs/results/selection/README.md) | Selection period (2015-2018): LSTM feature sets F0-F3 and benchmarks B1-B3 with Gaussian and t copulas on the ten-ETF equal-weight portfolio. Marginal NLL and filter diagnostics, then Kupiec, Christoffersen, Acerbi-Szekely Z2 and FZ0 backtests at 95% and 99%. Evidence for freezing the configuration; the test period is untouched. |
| [docs/results/test/README.md](docs/results/test/README.md) | Test period (2019 to June 2026), run once on the frozen configuration: marginal forecasts, filter diagnostics, and the 13 portfolio models backtested at 95% and 99%, with the Feb-Apr 2020 stress window reported separately. Includes the pre-registered primary comparison, F2-t against GARCH-copula. |
| [docs/results/test_swap/README.md](docs/results/test_swap/README.md) | Same test period with DBC replacing USO (sensitivity run for USO's 2020 roll-methodology change and reverse split). |
| [docs/results/paper_setup/README.md](docs/results/paper_setup/README.md) | Supplementary rerun of the reference paper's design: 2013-2023, one 80/20 split, models fit once, one static t copula. |
| [docs/results/tail_drift/README.md](docs/results/tail_drift/README.md) | Is the tail shape drifting? The shape in use each year, a year-by-year likelihood-ratio test of the residuals against it, and PIT tail shares, for F0-F3 and GARCH over 2013-2026. Finds no persistent drift; the volatility level moves with the market, not the shape. |

## Requirements

- Python 3.11
- A free FRED API key ([get one here](https://fred.stlouisfed.org/docs/api/api_key.html))

## Setup

**1. Clone the repository**

```
git clone https://github.com/Garry-j-code/LSTM-Copula-Model-for-Portfolio-CVaR.git
cd LSTM-Copula-Model-for-Portfolio-CVaR
```

**2. Install the dependencies**

Run this from the repository root:

```
pip install -r requirements.txt
```

This installs all the libraries, plus this project's own code (`src/cvar`) in editable mode, so the scripts can import it and your edits take effect without reinstalling.

**3. Add your FRED API key**

Copy the example environment file:

```
cp .env.example .env
```

Then open `.env` and replace the placeholder with your key:

```
FRED_API_KEY=your-fred-api-key
```

`.env` is ignored by git, so your key is never committed.

## Running the data pipeline

```
python scripts/run_pipeline.py
```

This does the following for each asset in `config.TICKERS`, plus the sensitivity swaps in `config.SWAPS` (DBC for USO):

1. **Fetch.** It downloads daily adjusted prices from Yahoo Finance, the implied-volatility indices from FRED (MOVE from Yahoo, where it is `^MOVE`) and the macro series from FRED, then caches them in `data/raw/`.
2. **Align.** It puts everything on the NYSE trading calendar. A FRED series with no value on a trading day (e.g. a bond-market holiday) takes the previous value, at most 5 days back.
3. **Compute returns.** It computes log returns in percent from adjusted close prices. No outliers are removed.
4. **Report problems.** It prints a data-quality report: missing or duplicate dates, invalid prices, and the largest moves, plus any known issue for the ticker (USO: its 2020 roll-methodology change and 1-for-8 reverse split).
5. **Save.** It writes one cleaned table per asset to `data/processed/<TICKER>.parquet`.

Later runs use the cached raw data. To download everything again:

```
python scripts/run_pipeline.py --refresh
```

To process only some tickers:

```
python scripts/run_pipeline.py SPY
```

`data/` is not committed; anyone can recreate it by running the pipeline.

## Data

| Source | Series | Used for |
|---|---|---|
| Yahoo Finance | Adjusted OHLCV for SPY, QQQ, IWM, EFA, EEM, TLT, LQD, HYG, GLD, USO (and DBC for the USO sensitivity run) | Returns, realized and range volatility |
| FRED | `VIXCLS` (SPY, EFA, EEM, HYG), `VXNCLS` (QQQ), `RVXCLS` (IWM), `GVZCLS` (GLD), `OVXCLS` (USO, DBC) | Implied volatility |
| Yahoo Finance | `^MOVE` (TLT, LQD) | Implied volatility (not on FRED) |
| FRED | `T10Y2Y`, `BAA10Y` | Yield-curve slope, credit spread |

The sample runs from January 2008 to June 2026 and is split by forecast date:

| Split | Period |
|---|---|
| Train | 2008 – 2016 |
| Validation | 2017 – 2018 |
| Test | 2019 – June 2026 |

Model settings are chosen by **walk-forward validation** over 2013–2018, not on the 2017–2018 split alone. This departs from the proposal: a single two-year validation set turned out too noisy to compare models reliably.

For each scored year Y:
- the LSTM trains on data up to Y−2,
- it early-stops on Y−1,
- it then forecasts Y.

No year is used to pick its own stopping epoch. The same recipe is used for each test year. The test period (2019 to June 2026) was run **once**, after the configuration was frozen in commit `9700718`; any further change to the models would be exploratory and must be labelled as such.

The dates, tickers and FRED series are set in `src/cvar/config.py`.

## Features

Features are computed on demand from the cleaned tables, so adding or changing a feature set does not require re-running the pipeline.

| Name | Description |
|---|---|
| `ret` | Daily log return, in percent |
| `abs_ret` | Absolute return |
| `rv<N>` | Realized volatility over the last N days, for any N (e.g. `rv5`, `rv21`, `rv63`) |
| `park` | Parkinson one-day high-low range volatility |
| `iv`, `iv_chg` | Implied-volatility index level and its daily change |
| `slope_chg` | Daily change in the 10Y–2Y Treasury slope |
| `credit_chg` | Daily change in the Baa–Treasury credit spread |

The proposal's feature sets are defined as presets:

| Preset | Features |
|---|---|
| `F0` | `ret` |
| `F1` | F0 + `abs_ret`, `rv5`, `rv21`, `rv63`, `park` |
| `F2` | F1 + `iv`, `iv_chg` |
| `F3` | F1 + `slope_chg`, `credit_chg` |

A feature spec is a list that can mix presets and feature names; duplicates are dropped:

```python
import pandas as pd
from cvar.data.dataset import load_splits

table = pd.read_parquet("data/processed/SPY.parquet")
splits, scaler = load_splits(table, ["F1", "iv", "rv10"])

splits["train"].X  # (samples, 60, features), scaled on training data only
splits["train"].y  # next-day return, in percent
```

Each sample forecasts day t from the 60 feature rows t−60 to t−1, so a forecast only uses information available at the previous close. To add a new feature, register a function with the `@feature("name")` decorator in `src/cvar/data/features.py`.

## Results

Each analysis script writes its results to its own folder in `docs/results/`. The folder holds a `README.md` with tables and figures, plus the command and commit that produced them. Each page ends with a hand-written **Findings** section that is kept when the script is re-run.

| Analysis | Command | Results |
|---|---|---|
| Distribution checks (section 5.3) | `python scripts/distribution_checks.py` | [docs/results/distribution_checks](docs/results/distribution_checks/README.md) |
| LSTM vs GARCH on validation, F0 | `python scripts/train_lstm.py --features F0` | [docs/results/lstm_F0](docs/results/lstm_F0/README.md) |
| Walk-forward LSTM vs GARCH, F0 | `python scripts/walk_forward.py --features F0` | [docs/results/walkforward_F0](docs/results/walkforward_F0/README.md) |
| Portfolio CVaR, selection period | `python scripts/evaluate.py --period selection` | [docs/results/selection](docs/results/selection/README.md) |
| Portfolio CVaR, test period | `python scripts/evaluate.py --period test` (after `oos_forecasts.py` and `portfolio_risk.py` with `--frozen`) | [docs/results/test](docs/results/test/README.md) |
| Test period, DBC for USO | `python scripts/evaluate.py --period test --portfolio swap` | [docs/results/test_swap](docs/results/test_swap/README.md) |
| Reference paper's setup | `python scripts/paper_setup.py` | [docs/results/paper_setup](docs/results/paper_setup/README.md) |
| Tail-shape drift | `python scripts/tail_drift.py` | [docs/results/tail_drift](docs/results/tail_drift/README.md) |

## Running the portfolio study

Three steps, each caching to `data/cache/` (not committed). Each can be re-run; finished work is skipped.

```
python scripts/oos_forecasts.py --period selection    # LSTM F0-F3 and GARCH forecasts, per asset
python scripts/portfolio_risk.py --period selection   # the 13 portfolio models
python scripts/evaluate.py --period selection         # backtests and results page
```

`selection` is the walk-forward period 2013-2018, where the configuration is chosen. The `test` period (2019 to June 2026) is run **once**, after the configuration is frozen, and each script then needs `--frozen`. Its copula windows start from the selection-period forecasts, so the first test days use out-of-sample forecasts. Add `--portfolio swap` to `portfolio_risk.py` and `evaluate.py` for the sensitivity run with DBC in place of USO (the forecast script already covers DBC).

The 13 models are B1 historical simulation, B2 (copula on empirical marginals) and B3 (GARCH-copula) with a Gaussian and a t copula each, and LSTM feature sets F0-F3 with both copulas. The portfolio is equal-weight and rebalanced daily, so its return averages simple returns (log returns are converted first); the proposal writes this as w'r on returns. The LSTM marginal is the mean of the three seeds' forecast parameters.

## Testing

```
pytest
```

The tests use synthetic data, so they need no network access or API key. They check:

- **No look-ahead:** changing the data on day t never changes an input used to forecast day t.
- **Window alignment:** each sample's window ends the day before its forecast date.
- **Train-only scaling:** the scaler ignores data after the training period.
- **Features:** formulas, and how presets and feature names combine.
- **Cleaning:** forward-fill limits, and problems are reported without changing the data.
- **Forecast runs:** the walk-forward LSTM forecasts do not depend on data after the day forecast (checked to fail on a scaler fit on all rows), forecast caching, and the model grid.
- **Scoring:** NLL and diagnostics on a known model, and backtests that accept right forecasts and reject understated risk.
- **Tail drift:** the likelihood-ratio test keeps its size, ignores a wrong volatility level and detects heavier tails and a changed skew; tail shares against known samples.
- **Paper setup:** the 80/20 split, and no-look-ahead for the single-fit LSTM and GARCH forecasts and the static copula.
- **Config:** the ten ETFs, each one's implied-volatility series, and routing of `^` symbols to Yahoo.
- **Skewed-t:** the CDF and inverse CDF match `arch` and invert each other.
- **Copula:** parameter recovery, calibrated VaR on synthetic data with known marginals, and a no-look-ahead test on the rolling window (checked to fail on a leaky version).
- **Benchmarks:** historical simulation against a direct loop, and no-look-ahead for B1 and B3 (the monthly GARCH refit included).
- **Backtests:** Kupiec, Christoffersen, Acerbi-Szekely Z2 and FZ0 against hand-computed values and synthetic data with a known answer.

## Project layout

```
src/cvar/
  config.py         Tickers, dates, splits, feature presets
  data/
    fetch.py        Yahoo Finance and FRED downloads, cached in data/raw/
    calendar.py     NYSE trading calendar
    clean.py        Calendar alignment, returns, data-quality report
    features.py     Named features and feature-spec resolution
    dataset.py      60-day windows, train-only scaling, train/val/test split
  models/
    skewt.py        Hansen skewed-t log-density and loss (PyTorch); CDF and inverse CDF (numpy)
    lstm.py         LSTM forecasting mu and sigma; nu and lambda learned constants
    train.py        Likelihood training of several seeds, early stopping on their mean loss
    garch.py        GARCH(1,1)-skewed-t forecasts, fit once or refit monthly
    copula.py       Gaussian and Student-t copulas on PITs; rolling Monte Carlo portfolio VaR and CVaR
    benchmarks.py   B1 historical simulation, B2 copula on empirical marginals, B3 GARCH-copula
  evaluation/
    metrics.py      NLL, Diebold-Mariano test, PIT and residual diagnostics
    backtests.py    Portfolio VaR/CVaR backtests: Kupiec, Christoffersen, Acerbi-Szekely Z2, FZ0
    walkforward.py  Walk-forward folds: train, early-stop year, scored year
    runs.py         Out-of-sample forecasts and portfolio risk runs, cached; the 13-model grid
    scoring.py      Marginal and portfolio scoring tables (NLL, DM, Kupiec, Christoffersen, Z2, FZ0)
    paper_setup.py  The reference paper's 2013-2023 80/20 design: one LSTM and GARCH fit per asset
    tails.py        Tail-shape drift diagnostics: likelihood-ratio test of the shape in use, tail shares
  risk.py           VaR and CVaR of simulated loss draws
  report.py         Writes results pages to docs/results/
scripts/
  run_pipeline.py          Fetch, clean and save the asset tables
  distribution_checks.py   Section 5.3: GARCH residuals and skewed-t fit
  train_lstm.py            Quick check: one fit on 2008-2016, compared with GARCH on 2017-2018
  walk_forward.py          Walk-forward validation of the LSTM against GARCH, 2013-2018
  oos_forecasts.py         Cache LSTM F0-F3 and monthly GARCH out-of-sample forecasts
  portfolio_risk.py        Run the 13 portfolio VaR/CVaR models
  evaluate.py              Backtests and results page for a period
  paper_setup.py           Sanity check: the reference paper's single-split design
  tail_drift.py            Is the tail shape drifting? Reads the cached forecasts
tests/              pytest suite (synthetic data)
docs/results/       Results of each analysis (tables, figures, findings)
```

## Reference

Xu et al. (2025). LSTM-Copula hybrid approach for forecasting risk in multi-asset portfolios. *Preprints.org*. doi: [10.20944/preprints202505.0610.v1](https://doi.org/10.20944/preprints202505.0610.v1)
