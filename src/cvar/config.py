"""Project-wide settings: assets, data sources, sample split and feature sets."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

START = "2008-01-01"
END = "2026-06-30"

# The proposal's ten ETFs: US large-cap, tech and small-cap equity, developed and
# emerging equity, long Treasuries, investment-grade and high-yield credit, gold, crude oil.
TICKERS = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "LQD", "HYG", "GLD", "USO"]

# Sensitivity run: swap one asset for another (proposal section 4). USO changed its
# futures-roll methodology and had a reverse split in 2020, so DBC replaces it.
SWAPS = {"USO": "DBC"}

# Implied-volatility index for each asset (F2): a FRED series ID, or a Yahoo
# Finance symbol starting with "^" (MOVE is not on FRED). DBC, a broad commodity
# fund led by energy, uses the crude-oil index.
IMPLIED_VOL = {
    "SPY": "VIXCLS", "QQQ": "VXNCLS", "IWM": "RVXCLS", "EFA": "VIXCLS", "EEM": "VIXCLS",
    "TLT": "^MOVE", "LQD": "^MOVE", "HYG": "VIXCLS", "GLD": "GVZCLS", "USO": "OVXCLS",
    "DBC": "OVXCLS",
}

# Data problems we know about but do not fix (no outlier removal). They are
# printed in the data-quality report next to the ticker.
KNOWN_ISSUES = {
    "USO": ("Changed its futures-roll methodology in 2020 and had a 1-for-8 reverse split "
            "on 2020-04-29 (Yahoo adjusts prices for it). Returns around April 2020, "
            "when front-month crude futures traded below zero, are not comparable with "
            "other years. Sensitivity run: swap in DBC (config.SWAPS)."),
}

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

# Two analysis periods. "selection" is walk-forward over 2013-2018 and is where the
# configuration is chosen; "test" (2019 to END) is run once, after it is frozen.
TEST_FIRST_YEAR = 2019

# Stress window reported separately (proposal section 8).
STRESS_WINDOW = ("2020-02-01", "2020-04-30")

# Cached forecasts and risk results (data/cache is git-ignored).
CACHE_DIR = ROOT / "data" / "cache"

# Frozen on 2026-11-15 from the selection-period results (docs/results/selection),
# before any 2019+ forecast was produced. The headline comparison of the study is
# PRIMARY_MODEL against PRIMARY_REFERENCE on FZ0, at both levels. Every other
# comparison on the test period is secondary.
PRIMARY_MODEL = "F2-t"
PRIMARY_REFERENCE = "B3-t"

# The reference paper's setup, rerun as a sanity check (proposal section 4): 2013 to
# 2023, split 80/20 chronologically. The first 90% of the 80% trains the LSTM and the
# rest of it early-stops. The paper does not say how it validated; this is our choice.
PAPER_START = "2013-01-01"
PAPER_END = "2023-12-31"
PAPER_TRAIN_FRACTION = 0.8
PAPER_STOP_FRACTION = 0.1
