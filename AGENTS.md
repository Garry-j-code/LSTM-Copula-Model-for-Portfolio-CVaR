# AGENTS.md

Guidance for AI coding agents working in this repository. See [README.md](README.md) for what the project does and how to run it.

## Setup

- Python 3.11. Install everything, including this package in editable mode, from the repo root:
  ```
  pip install -r requirements.txt
  ```
- The FRED API key lives in `.env` (template: `.env.example`). Never print, log, copy or commit `.env` or the key.
- Run the pipeline before anything that needs data: `python scripts/run_pipeline.py`. It writes `data/processed/<TICKER>.parquet`.

## The spec

The research proposal (`lstm_copula_cvar_proposal.pdf`, kept locally and ignored by git) is the specification. Follow its choices: assets, sample split, 60-day lookback, Hansen skewed-t, feature sets F0–F3, benchmarks and backtests. Do not change a modelling choice without saying so explicitly. If something is underspecified, ask rather than invent.

## Rules that protect the results

These are what make the results valid. Breaking any of them silently invalidates the research.

- **No look-ahead.** A forecast for day t may only use information available at the close of day t−1.
  - Feature row d may use data up to and including day d.
  - Windows for forecasting t cover rows t−60 to t−1 (`make_windows`).
  - FRED gaps are filled forward only, never backward and never interpolated.
- **Fit on training data only.** Fit scalers and any other data-dependent transforms on dates up to `config.TRAIN_END`.
- **Don't touch the test period** (2019 onwards) for tuning, model selection or early stopping. Use validation (2017–2018) for that.
- **No outlier removal or winsorizing.** The extreme days are what we forecast. Report data problems; don't fix them.
- **Units.** Returns are daily log returns in percent (`ret`). Model targets are unscaled `ret`.

## Code conventions

- **Layout.** Library code goes in `src/cvar/`. Runnable entry points go in `scripts/`. Tests go in `tests/`.
- **Settings.** Tickers, dates, splits, FRED series and feature presets live in `src/cvar/config.py`. Don't hard-code them elsewhere.
- **Features.**
  - Features are computed on demand from the cleaned table. Add one by registering a function with `@feature("name")` in `src/cvar/data/features.py`.
  - Don't add precomputed feature columns to the pipeline output.
  - Feature specs are lists mixing presets and names, e.g. `["F1", "iv"]`.
- **Style.** Match the existing code: type hints, short docstrings that say what and why, few comments, small functions.
- **Dependencies.** Pin new dependencies to exact versions in `requirements.txt`, in the matching section.

## Tests

- Run `pytest` before every commit. All tests must pass.
- Tests use synthetic data (`tests/conftest.py`). They must not need network access or the API key.
- Any new feature, transform or windowing logic needs a test. Anything touching data alignment must keep `test_no_look_ahead` meaningful. When adding a leakage test, check that it actually fails on a deliberately leaky version.

## Results and docs

- **Where results go.**
  - Each analysis script writes to `docs/results/<analysis>/` using `cvar.report`.
  - Use `results_dir()` for the folder and `write_page()` for the page, which preserves the hand-written `## Findings` section.
  - Start the page with `provenance()`.
- **Commit code before generating results.** That way the page records a clean commit hash. Then commit the results in a separate commit.
- **Findings** are interpretation written after looking at the numbers and plots. Look at the figures before writing them, and don't overstate what a test shows.
- **README updates.** When adding a results page, add it to both the **Documentation index** and the **Results** table in `README.md`.

## Git

- **All new code goes through a pull request.** Never commit or push directly to `main`.
  - Create a branch from an up-to-date `main` with a short descriptive name, e.g. `feature/lstm-model` or `fix/fred-alignment`.
  - Push the branch and open a PR into `main` (e.g. with `gh pr create`).
  - The PR description says what changed and why, how it was tested, and links any new results pages. No AI attribution lines.
  - `pytest` must pass before the PR is opened.
  - One logical change per PR. Results generated from new code go in the same PR, as a separate commit after the code.
- **Never commit:** `.env`, `data/`, `.venv/`, or the proposal PDF. `.gitignore` covers them, so don't force-add them.
- **Commit messages:** an imperative summary line, plus a short bullet body for larger changes. No AI or co-author attribution lines.
- **Commit, push and open PRs only when asked.** Keep unrelated changes in separate commits.

## Environment

The team develops on Windows. Commands in docs should work in PowerShell, and scripts should use `pathlib` rather than hard-coded path separators.
