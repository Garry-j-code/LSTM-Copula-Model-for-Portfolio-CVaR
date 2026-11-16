import pandas as pd

from cvar import config
from cvar.data import fetch

PROPOSAL_TICKERS = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "LQD", "HYG", "GLD", "USO"]


def test_universe_is_the_proposals_ten_etfs():
    assert config.TICKERS == PROPOSAL_TICKERS
    assert len(set(config.TICKERS)) == 10


def test_every_asset_and_swap_has_an_implied_vol_series():
    for ticker in config.TICKERS + list(config.SWAPS.values()):
        assert ticker in config.IMPLIED_VOL
    assert config.SWAPS == {"USO": "DBC"}
    assert set(config.IMPLIED_VOL.values()) <= {"VIXCLS", "VXNCLS", "RVXCLS", "GVZCLS",
                                                "OVXCLS", "^MOVE"}


def test_known_issues_name_assets_in_the_universe():
    assert set(config.KNOWN_ISSUES) <= set(config.TICKERS)
    assert "USO" in config.KNOWN_ISSUES


def test_series_come_from_yahoo_for_carets_and_fred_otherwise(monkeypatch):
    calls = []
    monkeypatch.setattr(fetch, "fetch_yahoo_index", lambda s, r: calls.append(("yahoo", s)) or pd.Series())
    monkeypatch.setattr(fetch, "fetch_fred", lambda s, r: calls.append(("fred", s)) or pd.Series())
    fetch.fetch_series("^MOVE")
    fetch.fetch_series("VIXCLS")
    assert calls == [("yahoo", "^MOVE"), ("fred", "VIXCLS")]
