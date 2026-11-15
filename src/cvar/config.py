"""Project-wide settings: assets, data sources, sample split and feature sets."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

START = "2008-01-01"
END = "2026-06-30"

TICKERS = ["SPY", "GLD"]

# FRED implied-volatility index for each asset (F2).
IMPLIED_VOL = {"SPY": "VIXCLS", "GLD": "GVZCLS"}

# FRED macro series (F3).
MACRO = {"slope": "T10Y2Y", "credit": "BAA10Y"}

# Split by forecast date. The test period runs from 2019 to END.
TRAIN_END = "2016-12-31"
VAL_END = "2018-12-31"

# Walk-forward validation scores each year from this one up to the end of
# validation, with models trained on earlier years (cvar.evaluation.walkforward).
WALKFORWARD_FIRST_YEAR = 2013

LOOKBACK = 60

# Days a FRED value may be carried forward over a missing observation.
FRED_FFILL_LIMIT = 5

# Preset feature sets from the proposal (section 6). A feature spec can mix
# these with any feature name from cvar.data.features, e.g. ["F1", "rv10"].
F0 = ["ret"]
F1 = F0 + ["abs_ret", "rv5", "rv21", "rv63", "park"]
F2 = F1 + ["iv", "iv_chg"]
F3 = F1 + ["slope_chg", "credit_chg"]
FEATURE_SETS = {"F0": F0, "F1": F1, "F2": F2, "F3": F3}

# Portfolio risk measure: 1-day VaR and CVaR at these confidence levels.
VAR_LEVELS = (0.95, 0.99)

# Monte Carlo replications for the Acerbi-Szekely Z2 p-value.
Z2_MC_REPS = 10_000

# Copula stage: rolling window of PITs (days), joint draws per day, and the
# seed for those draws. Copula parameters are refit at the start of each month.
COPULA_WINDOW = 500
N_SIM = 10_000
SIM_SEED = 0
