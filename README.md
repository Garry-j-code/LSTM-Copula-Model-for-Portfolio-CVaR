# Feature-Enriched LSTM-Copula Models for Portfolio CVaR

Forecasting one-day **Conditional Value-at-Risk (CVaR)** for a ten-ETF portfolio, and testing whether adding volatility and macro features to an LSTM makes the forecasts better.

It builds on Xu et al. (2025) and works in two stages:

1. **Per-asset forecast.** For each ETF, an LSTM forecasts tomorrow's return distribution (a skewed Student-t).
2. **Joint model.** A copula captures how the ETFs move together, and simulation turns that into portfolio VaR and CVaR.

We compare it with three benchmarks: historical simulation, a copula on empirical marginals, and a GARCH-copula.

> **You don't need to run anything to see the results.** Every analysis has a page with tables, figures and written findings. Start with the [test-period results](docs/results/test/README.md), or read the full write-up in the [project report (PDF)](report/CVaR_Project_Report.pdf). Its LaTeX source is in [`report/`](report/README.md).

## Main results

The study is complete. The configuration was frozen before any 2019+ forecast was made, and the headline comparison was fixed at the same time: **F2-t** (LSTM with implied-volatility features, t copula) against **B3-t** (GARCH-copula), scored with FZ0.

| Question | Answer |
|---|---|
| Does the LSTM give better portfolio CVaR than GARCH-copula? | **No measurable difference.** F2-t minus B3-t on FZ0 is -0.018 (Diebold-Mariano t = -0.64) at 95% and +0.013 (t = +0.17) at 99%. |
| Do the features improve the per-asset forecasts? | **Yes, volatility features do.** F1 beats F0 by 0.013 NLL per day (t = -5.1), and F1-F3 beat GARCH (t = -3.6 to -4.1). F0 alone only ties GARCH, so the gain comes from the features, not from the LSTM itself. Macro features add nothing. |
| Do GARCH marginals beat empirical ones? | **Yes.** B3 beats B2 on FZ0 (t = -2.0 to -2.3). Gaussian and t copulas are nearly indistinguishable. |
| What happened in Feb-Apr 2020? | Every model fails coverage. GARCH-copula and F0 are the least bad. |
| What about 99%? | Every model breaches more often than expected (21-28 against 18.8) and understates CVaR on breach days. The test has little power at this level. |
| Is the tail shape drifting? | No persistent drift, so nu and lambda stay constant. The volatility level is what moves with the market. |
| Are the results robust? | Swapping USO for DBC changes nothing. The reference paper's single-split design gives worse per-asset forecasts for a model that is never refit. |

The detail and the limits are in the **Findings** section of each results page. Those are the pages to cite.

## Results pages

| Page | What it covers |
|---|---|
| [Test period](docs/results/test/README.md) | **Start here.** 2019 to June 2026, run once on the frozen configuration. 13 portfolio models backtested at 95% and 99%, with the Feb-Apr 2020 stress window reported separately and the pre-registered F2-t vs B3-t comparison. |
| [Test period, DBC for USO](docs/results/test_swap/README.md) | Same test with DBC replacing USO (sensitivity run for USO's 2020 roll-methodology change and reverse split). |
| [Selection period](docs/results/selection/README.md) | 2015-2018. LSTM feature sets F0-F3 and benchmarks B1-B3 with Gaussian and t copulas. Evidence for freezing the configuration; the test period is untouched. |
| [Tail-shape drift](docs/results/tail_drift/README.md) | Is the tail shape drifting? Year-by-year likelihood-ratio tests and PIT tail shares for F0-F3 and GARCH, 2013-2026. |
| [Reference paper's setup](docs/results/paper_setup/README.md) | Supplementary rerun of the paper's design: 2013-2023, one 80/20 split, models fit once, one static t copula. |
| [Distribution checks](docs/results/distribution_checks/README.md) | Section 5.3 checks on the 2008-2016 training data for all ten ETFs. Concludes that the skewed-t is the right distribution for every asset. Weak spots: a gain tail lighter than the model for most assets, and one extreme Lehman-week day each for LQD and HYG. |
| [Walk-forward, F0](docs/results/walkforward_F0/README.md) | F0 LSTM against GARCH(1,1)-skewed-t, scored year by year over 2013-2018. Clearly better for SPY, clearly worse for GLD. |
| [First LSTM run, F0](docs/results/lstm_F0/README.md) | SPY and GLD on the 2017-2018 validation data: log-likelihood, Diebold-Mariano test, residual diagnostics and PIT histograms. |

Each page starts with the command and commit that produced it and ends with a hand-written **Findings** section, which is kept when the script is re-run.

## How the study was run

**Split.** The sample runs from January 2008 to June 2026, split by forecast date:

| Split | Period | Used for |
|---|---|---|
| Train | 2008-2016 | Fitting |
| Validation | 2017-2018 | Choosing settings |
| Test | 2019 - June 2026 | One final run |

**Walk-forward validation.** Settings are chosen by walk-forward validation over 2013-2018, not on 2017-2018 alone. For each scored year Y, the LSTM trains on data up to Y-2, early-stops on Y-1, then forecasts Y. No year picks its own stopping epoch. Test years use the same recipe.

**One shot at the test period.** The configuration was frozen in commit `9700718`, and the test period was run once afterwards. Any further change to the models would be exploratory and must be labelled as such.

**The 13 portfolio models.** B1 historical simulation, B2 (copula on empirical marginals) and B3 (GARCH-copula) with a Gaussian and a t copula each, plus LSTM feature sets F0-F3 with both copulas. The portfolio is equal-weight and rebalanced daily.

**Backtests.** Kupiec, Christoffersen, Acerbi-Szekely Z2 and FZ0, at 95% and 99%.

### Departures from the proposal

Each is documented in the code and on the results pages.

1. **Walk-forward validation** over 2013-2018 instead of a single 2017-2018 split. A two-year validation set turned out too noisy to compare models reliably.
2. **Portfolio return** averages simple returns (log returns are converted first) instead of the proposal's w'r on log returns. This is exact for an equal-weight portfolio rebalanced daily.
3. **Seed-averaged marginal.** The LSTM forecast used downstream is the mean of the three seeds' forecast parameters.
4. **The copula is fit on the PITs as given**, not re-ranked into pseudo-observations.
5. **GARCH refits monthly**, as in the proposal. The earlier F0 walk-forward page used annual refits, so it is not exactly comparable to the later pages.
6. **Selection period.** A 500-day copula window cannot start before about January 2015, because the first out-of-sample forecasts are in January 2013. The configuration was therefore chosen on 2015-2018, and the 99% tests there have low power.

Choices the proposal leaves open: each asset's implied-volatility index follows the earlier version of the proposal (EFA, EEM and HYG use VIX). The reference-paper rerun splits its training sample 90/10 for early stopping and fits its copula on in-sample PITs.

## Getting started

You need **Python 3.11** and a free [FRED API key](https://fred.stlouisfed.org/docs/api/api_key.html).

**1. Clone and create an environment**

```
git clone https://github.com/Garry-j-code/LSTM-Copula-Model-for-Portfolio-CVaR.git
cd LSTM-Copula-Model-for-Portfolio-CVaR
python -m venv .venv
```

Activate it with `source .venv/bin/activate` (macOS/Linux) or `.venv\Scripts\Activate.ps1` (Windows PowerShell).

**2. Install the dependencies** (from the repository root)

```
pip install -r requirements.txt
```

This installs the libraries plus this project's own code (`src/cvar`) in editable mode, so the scripts can import it and your edits take effect without reinstalling.

**3. Add your FRED API key**

```
cp .env.example .env
```

Open `.env` and replace the placeholder:

```
FRED_API_KEY=your-fred-api-key
```

`.env` is ignored by git, so your key is never committed.

**4. Download and clean the data**

```
python scripts/run_pipeline.py
```

`data/` is not committed. This step recreates it.

## Running the analyses

Each analysis script writes its page to `docs/results/<name>/`.

| Analysis | Command |
|---|---|
| Distribution checks (section 5.3) | `python scripts/distribution_checks.py` |
| LSTM vs GARCH on validation, F0 | `python scripts/train_lstm.py --features F0` |
| Walk-forward LSTM vs GARCH, F0 | `python scripts/walk_forward.py --features F0` |
| Portfolio CVaR, selection period | `python scripts/evaluate.py --period selection` |
| Portfolio CVaR, test period | `python scripts/evaluate.py --period test` |
| Test period, DBC for USO | `python scripts/evaluate.py --period test --portfolio swap` |
| Reference paper's setup | `python scripts/paper_setup.py` |
| Tail-shape drift | `python scripts/tail_drift.py` |

### The portfolio study, step by step

The portfolio results come from three steps. Each caches its output in `data/cache/` (not committed), and a re-run skips finished work.

```
python scripts/oos_forecasts.py --period selection    # LSTM F0-F3 and GARCH forecasts, per asset
python scripts/portfolio_risk.py --period selection   # the 13 portfolio models
python scripts/evaluate.py --period selection         # backtests and results page
```

For the **test** period, run the same three steps with `--period test`. The first two also need `--frozen`, which confirms the configuration is frozen (`evaluate.py` takes no such flag). The copula windows start from the selection-period forecasts, so the first test days already use out-of-sample forecasts.

For the DBC sensitivity run, add `--portfolio swap` to `portfolio_risk.py` and `evaluate.py`. The forecast script already covers DBC.

### Data pipeline options

```
python scripts/run_pipeline.py --refresh   # download everything again
python scripts/run_pipeline.py SPY         # process only some tickers
```

Later runs use the cached raw data. For each asset in `config.TICKERS`, plus the swaps in `config.SWAPS` (DBC for USO), the pipeline:

1. **Fetches** daily adjusted prices from Yahoo Finance and the implied-volatility and macro series from FRED (MOVE comes from Yahoo as `^MOVE`), cached in `data/raw/`.
2. **Aligns** everything to the NYSE trading calendar. A FRED series with no value on a trading day (for example a bond-market holiday) takes the previous value, at most 5 days back.
3. **Computes** daily log returns in percent from adjusted close prices. No outliers are removed.
4. **Reports problems:** missing or duplicate dates, invalid prices, the largest moves, and known issues per ticker (USO: its 2020 roll-methodology change and 1-for-8 reverse split).
5. **Saves** one table per asset to `data/processed/<TICKER>.parquet`.

## Data

| Source | Series | Used for |
|---|---|---|
| Yahoo Finance | Adjusted OHLCV for SPY, QQQ, IWM, EFA, EEM, TLT, LQD, HYG, GLD, USO (and DBC for the USO sensitivity run) | Returns, realized and range volatility |
| FRED | `VIXCLS` (SPY, EFA, EEM, HYG), `VXNCLS` (QQQ), `RVXCLS` (IWM), `GVZCLS` (GLD), `OVXCLS` (USO, DBC) | Implied volatility |
| Yahoo Finance | `^MOVE` (TLT, LQD) | Implied volatility (not on FRED) |
| FRED | `T10Y2Y`, `BAA10Y` | Yield-curve slope, credit spread |

Dates, tickers and FRED series are set in `src/cvar/config.py`.

## Features

Features are computed on demand from the cleaned tables, so adding or changing one does not require re-running the pipeline.

| Name | Description |
|---|---|
| `ret` | Daily log return, in percent |
| `abs_ret` | Absolute return |
| `rv<N>` | Realized volatility over the last N days, for any N (`rv5`, `rv21`, `rv63`, ...) |
| `park` | Parkinson one-day high-low range volatility |
| `iv`, `iv_chg` | Implied-volatility index level and its daily change |
| `slope_chg` | Daily change in the 10Y-2Y Treasury slope |
| `credit_chg` | Daily change in the Baa-Treasury credit spread |

The proposal's feature sets are presets:

| Preset | Features |
|---|---|
| `F0` | `ret` |
| `F1` | F0 + `abs_ret`, `rv5`, `rv21`, `rv63`, `park` |
| `F2` | F1 + `iv`, `iv_chg` |
| `F3` | F1 + `slope_chg`, `credit_chg` |

A feature spec is a list that can mix presets and feature names. Duplicates are dropped:

```python
import pandas as pd
from cvar.data.dataset import load_splits

table = pd.read_parquet("data/processed/SPY.parquet")
splits, scaler = load_splits(table, ["F1", "iv", "rv10"])

splits["train"].X  # (samples, 60, features), scaled on training data only
splits["train"].y  # next-day return, in percent
```

Each sample forecasts day t from the 60 feature rows t-60 to t-1, so a forecast only uses information available at the previous close. To add a feature, register a function with the `@feature("name")` decorator in `src/cvar/data/features.py`.

## Testing

```
pytest
```

The tests use synthetic data, so they need no network access or API key.

<details>
<summary>What the tests check</summary>

- **No look-ahead:** changing the data on day t never changes an input used to forecast day t.
- **Window alignment:** each sample's window ends the day before its forecast date.
- **Train-only scaling:** the scaler ignores data after the training period.
- **Features:** formulas, and how presets and feature names combine.
- **Cleaning:** forward-fill limits, and problems are reported without changing the data.
- **Forecast runs:** walk-forward LSTM forecasts do not depend on data after the day forecast (checked to fail on a scaler fit on all rows), forecast caching, and the model grid.
- **Scoring:** NLL and diagnostics on a known model, and backtests that accept right forecasts and reject understated risk.
- **Tail drift:** the likelihood-ratio test keeps its size, ignores a wrong volatility level and detects heavier tails and a changed skew; tail shares against known samples.
- **Paper setup:** the 80/20 split, and no look-ahead for the single-fit LSTM and GARCH forecasts and the static copula.
- **Config:** the ten ETFs, each one's implied-volatility series, and routing of `^` symbols to Yahoo.
- **Skewed-t:** the CDF and inverse CDF match `arch` and invert each other.
- **Copula:** parameter recovery, calibrated VaR on synthetic data with known marginals, and a no-look-ahead test on the rolling window (checked to fail on a leaky version).
- **Benchmarks:** historical simulation against a direct loop, and no look-ahead for B1 and B3 (the monthly GARCH refit included).
- **Backtests:** Kupiec, Christoffersen, Acerbi-Szekely Z2 and FZ0 against hand-computed values and synthetic data with a known answer.

</details>

## Project layout

<details>
<summary>Show the file tree</summary>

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

</details>

## Reference

Xu et al. (2025). LSTM-Copula hybrid approach for forecasting risk in multi-asset portfolios. *Preprints.org*. doi: [10.20944/preprints202505.0610.v1](https://doi.org/10.20944/preprints202505.0610.v1)

## License

[MIT](LICENSE)
