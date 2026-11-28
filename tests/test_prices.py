"""Tests for src/prices.py. A fake downloader stands in for yfinance, so no internet is needed."""
import numpy as np
import pandas as pd
import pytest

from src.calibration import calibrate_scenario
from src.data_loader import Holdings
from src.prices import (backfill_history, download_prices, get_holding_prices, load_proxy_map,
                        prices_for_holdings, resolve_price_tickers, write_proxy_template)


def holdings(tickers, sectors=None):
    sectors = sectors or [""] * len(tickers)
    return Holdings(list(tickers), list(tickers), list(sectors), np.full(len(tickers), 0.05))


class FakeDownloader:
    """Returns random-walk prices for any ticker and remembers what was asked for."""
    def __init__(self, missing=()):
        self.calls, self.missing = [], set(missing)

    def __call__(self, tickers, start, end):
        self.calls.append(list(tickers))
        idx = pd.bdate_range("2020-01-01", periods=800)
        rng = np.random.default_rng(len(self.calls))
        data = {t: 100 * np.exp(np.cumsum(0.01 * rng.standard_normal(len(idx)))) for t in tickers}
        for t in self.missing & set(tickers):
            data[t] = np.nan
        return pd.DataFrame(data, index=idx)


def test_futures_fx_and_stocks_map_automatically():
    h = holdings(["GCZ6", "CLF7", "GBP/CAD", "MU", "SU.PA", "CAT"])
    assert resolve_price_tickers(h) == {"GCZ6": "GC=F", "CLF7": "CL=F", "GBP/CAD": "GBPCAD=X",
                                        "MU": "MU", "SU.PA": "SU.PA", "CAT": "CAT"}


def test_bonds_without_a_proxy_raise_and_name_them():
    h = holdings(["MU", "SNOW 0 10/15/31", "T 4.75 09/30/28"], ["", "Credit", "Govt Bond"])
    with pytest.raises(ValueError, match="SNOW 0 10/15/31"):
        resolve_price_tickers(h)


def test_proxy_map_fills_bonds_and_overrides_rules(tmp_path):
    p = tmp_path / "proxy_map.csv"
    p.write_text("holding,price_ticker,note\nsnow 0 10/15/31,CWB,convertible\nKSPI,EEM,test override\n")
    h = holdings(["SNOW 0 10/15/31", "KSPI"], ["Credit", ""])
    assert resolve_price_tickers(h, load_proxy_map(p)) == {"SNOW 0 10/15/31": "CWB", "KSPI": "EEM"}


def test_template_marks_missing_and_keeps_existing_rows(tmp_path):
    p = tmp_path / "proxy_map.csv"
    p.write_text("holding,price_ticker,note\nPCG 4.25 12/01/27,LQD,ig credit\nOLD BOND,HYG,from before\n")
    h = holdings(["PCG 4.25 12/01/27", "ORCL 6.9 11/09/52", "MU"], ["Credit", "Credit", ""])
    assert write_proxy_template(h, p) == 1
    df = pd.read_csv(p, dtype=str).fillna("").set_index("holding")
    assert df.loc["PCG 4.25 12/01/27", "price_ticker"] == "LQD"
    assert df.loc["ORCL 6.9 11/09/52", "price_ticker"] == "" and "NEEDS" in df.loc["ORCL 6.9 11/09/52", "note"]
    assert df.loc["MU", "price_ticker"] == "MU" and "OLD BOND" in df.index


def test_cache_is_reused_and_only_missing_tickers_download(tmp_path):
    cache, fake = tmp_path / "prices.csv", FakeDownloader()
    download_prices(["MU", "CAT"], cache=cache, downloader=fake)
    prices = download_prices(["MU", "CAT", "KO"], cache=cache, downloader=fake)
    assert fake.calls == [["MU", "CAT"], ["KO"]]
    assert list(prices.columns) == ["MU", "CAT", "KO"] and prices.notna().all().all()


def test_ticker_with_no_data_raises():
    with pytest.raises(ValueError, match="BADTICKER"):
        download_prices(["MU", "BADTICKER"], downloader=FakeDownloader(missing={"BADTICKER"}))


def test_shared_proxy_copies_the_series_and_warns():
    prices = FakeDownloader()(["CWB"], None, None)
    h = holdings(["SNOW 0 10/15/31", "ATRO 0 01/15/31"], ["Credit", "Credit"])
    mapping = {"SNOW 0 10/15/31": "CWB", "ATRO 0 01/15/31": "CWB"}
    with pytest.warns(UserWarning, match="same price ticker"):
        out = prices_for_holdings(h, prices, mapping)
    assert list(out.columns) == h.tickers and (out.iloc[:, 0] == out.iloc[:, 1]).all()


def test_end_to_end_holdings_to_calibration(tmp_path):
    p = tmp_path / "proxy_map.csv"
    p.write_text("holding,price_ticker,note\nSNOW 0 10/15/31,CWB,convertible\n")
    h = holdings(["MU", "GCZ6", "SNOW 0 10/15/31"], ["", "Commodities", "Credit"])
    prices, mapping = get_holding_prices(h, proxy_map_path=p, cache=tmp_path / "prices.csv",
                                         downloader=FakeDownloader())
    assert mapping["GCZ6"] == "GC=F"
    cal = calibrate_scenario(prices, "normal")
    assert cal.tickers == h.tickers and cal.corr.shape == (3, 3)

def test_failed_download_is_not_saved_and_is_retried_next_time(tmp_path):
    cache = tmp_path / "prices.csv"
    with pytest.raises(ValueError, match="WMT"):
        download_prices(["MU", "WMT"], cache=cache, downloader=FakeDownloader(missing={"WMT"}))
    assert "WMT" not in pd.read_csv(cache, index_col=0).columns       # the empty column was not saved
    fake = FakeDownloader()
    prices = download_prices(["MU", "WMT"], cache=cache, downloader=fake)
    assert fake.calls == [["WMT"]] and prices["WMT"].notna().all()  # only WMT was downloaded again