import numpy as np
import pytest

from cvar import config
from cvar.data.features import build_features, resolve


def test_resolve_expands_presets():
    assert resolve("F0") == ["ret"]
    assert resolve("F2") == config.F2


def test_resolve_mixes_presets_and_names_without_duplicates():
    assert resolve(["F0", "rv10", "ret", "iv"]) == ["ret", "rv10", "iv"]
    assert resolve(["F2", "F3"]) == config.F2 + ["slope_chg", "credit_chg"]


def test_unknown_feature_raises(table):
    with pytest.raises(KeyError, match="unknown feature"):
        build_features(table, ["ret", "not_a_feature"])


def test_build_features_columns_follow_spec(table):
    out = build_features(table, ["F1", "iv"])
    assert list(out.columns) == config.F1 + ["iv"]
    assert out.index.equals(table.index)


def test_realized_vol_any_window(table):
    out = build_features(table, ["rv10"])
    expected = np.sqrt((table["ret"].iloc[11:21] ** 2).mean())
    assert out["rv10"].iloc[20] == pytest.approx(expected)
    # Not defined until a full window of returns exists.
    assert out["rv10"].iloc[:10].isna().all()


def test_parkinson_formula(table):
    out = build_features(table, ["park"])
    row = table.iloc[5]
    expected = 100 * np.log(row["high"] / row["low"]) / np.sqrt(4 * np.log(2))
    assert out["park"].iloc[5] == pytest.approx(expected)
