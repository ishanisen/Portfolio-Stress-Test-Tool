"""Tests for the dashboard: the helpers in src/dashboard.py, and app.py run headless with
Streamlit's AppTest on a small trade log and fake prices (no internet needed)."""
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import plotly.graph_objects as go
import pytest

from src import dashboard as dash
from src import prices as px
from src.data_loader import Holdings
from src.runner import run_stress_test

APP = str(Path(__file__).resolve().parents[1] / "app.py")
HEADER = ["Trade ID(s)", "Status", "Leg", "Ticker", "Company Name",
          "Net Entry Price", "Shares / Units", "Notional Size ($)", "% of NAV"]


def fake_prices(tickers, start, end):
    idx = pd.bdate_range("1999-01-04", "2026-11-27")
    rng = np.random.default_rng(7)
    return pd.DataFrame({t: 100 * np.exp(np.cumsum(0.015 * rng.standard_normal(len(idx))))
                         for t in tickers}, index=idx)


def write_log(path, rows):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Trade Log"
    ws.append(["LONG/SHORT EQUITY FUND — TRADE LOG"])
    ws.append(HEADER)
    for r in rows:
        ws.append(r)
    wb.create_sheet("Fund Parameters").append(["Fund NAV ($)", 60_000_000])
    wb.save(path)
    return path


@pytest.fixture
def setup(tmp_path):
    logs = tmp_path / "trade_logs"
    logs.mkdir()
    log = write_log(logs / "Long Short Trade Log.xlsx", [
        ["LS-1", "Open", "Long", "MU", "Micron", None, None, None, 0.08],
        ["LS-2", "Open", "Long", "CAT", "Caterpillar", None, None, None, 0.05],
        ["LS-3", "Open", "Short", "PEP", "PepsiCo", None, None, None, 0.03],
        ["LS-4", "Open", "Long", "MRNA", "Moderna call", None, None, None, 0.01],   # option: skipped
    ])
    kw = dict(proxy_map=tmp_path / "proxy_map.csv", price_cache=tmp_path / "prices.csv",
              downloader=fake_prices, n_sims=2_000)
    return log, kw, tmp_path


@pytest.fixture
def results(setup):
    log, kw, _ = setup
    return run_stress_test(log, scenario="gfc", **kw)


# --- inputs -----------------------------------------------------------------
def test_available_portfolios_finds_logs_and_explains_missing_ones(setup):
    _, _, tmp = setup
    found, missing = dash.available_portfolios(tmp / "trade_logs")
    assert list(found) == ["long_short"]
    assert set(missing) == {"commodities", "global_macro"}


def test_fx_rates_come_from_the_downloader_and_fall_back_on_failure():
    def fake(tickers, start, end):
        return pd.DataFrame({t: [1.0, 1.5 + i] for i, t in enumerate(tickers)},
                            index=pd.to_datetime(["2026-11-26", "2026-11-27"]))
    rates, date = dash.fetch_fx_rates(fake)
    assert rates == {"USD": 1.5, "EUR": 2.5, "GBP": 3.5, "CHF": 4.5} and date == "2026-11-27"

    def broken(*a):
        raise ConnectionError("offline")
    rates, why = dash.fetch_fx_rates(broken)
    assert rates is None and "offline" in why


def test_holdings_csv_is_told_apart_from_a_trade_log(setup, tmp_path):
    log, _, _ = setup
    csv = tmp_path / "holdings.csv"
    csv.write_text("ticker,weight_pct_nav\nMU,8\nPEP,-3\n", encoding="utf-8")
    assert dash.is_holdings_csv(csv) and not dash.is_holdings_csv(log)
    holdings, report, _ = dash.load_portfolio(csv)
    assert report is None and holdings.tickers == ["MU", "PEP"]
    holdings, report, _ = dash.load_portfolio(log, exclude_ids={"LS-2"})
    assert holdings.tickers == ["MU", "PEP"] and len(report.skipped) == 2      # option + excluded


# --- proxy map editor --------------------------------------------------------
def bonds():
    return Holdings(["T 4.75 09/30/28", "MU", "GCZ6"], ["", "", ""], ["Govt Bond", "", "Commodities"],
                    np.array([0.1, 0.05, 0.02]))


def test_proxy_editor_flags_holdings_with_no_price(tmp_path):
    frame = dash.proxy_editor_frame(bonds(), tmp_path / "proxy_map.csv")
    assert list(frame["price_ticker"]) == ["", "MU", "GC=F"]
    assert frame.loc[0, "source"].startswith("NEEDS A PROXY")


def test_saving_proxy_edits_keeps_only_rows_that_add_something(tmp_path):
    path = tmp_path / "proxy_map.csv"
    path.write_text("holding,price_ticker,history_proxy,note\nOTHER,SPY,,another fund\n", encoding="utf-8")
    frame = dash.proxy_editor_frame(bonds(), path)
    frame.loc[0, ["price_ticker", "history_proxy", "note"]] = ["SHY", "VFISX", "short Treasury"]
    kept = dash.save_proxy_edits(frame, path)
    assert [r["holding"] for r in kept] == ["T 4.75 09/30/28"]                  # MU and GCZ6 are automatic
    assert px.load_proxy_map(path) == {"OTHER": "SPY", "T 4.75 09/30/28": "SHY"}
    assert px.load_history_proxies(path) == {"T 4.75 09/30/28": "VFISX"}


# --- results ------------------------------------------------------------------
def test_limit_checks_flag_only_metrics_above_the_limit(results):
    m = results["metrics"]
    checks = dash.limit_checks(results, (m["var_95"] + m["es_95"]) / 2)
    assert [c["breached"] for c in checks] == [False, True, True, True]


def test_tables_have_one_row_per_thing(results):
    assert len(dash.holdings_frame(results)) == 3
    assert dash.holdings_frame(results)["side"].tolist().count("Short") == 1
    assert len(dash.bands_frame(results)) == results["horizon_days"] + 1
    assert dash.histogram_frame(results)["simulations"].sum() == 2_000
    assert dash.correlation_frame(results).shape == (3, 3)
    cmp = dash.comparison_frame({"gfc": results, "covid": {"error": "no data"}})
    assert cmp["scenario"].tolist() == ["2008 financial crisis"]


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_every_chart_builds_in_both_themes(results, theme):
    cmp = dash.comparison_frame({"gfc": results})
    figs = [dash.fan_chart(results, theme), dash.loss_histogram(results, theme, 0.05),
            dash.risk_contribution_chart(results, theme), dash.correlation_heatmap(results, theme),
            dash.scenario_comparison_chart(cmp, theme, 0.05)]
    assert all(isinstance(f, go.Figure) and f.data for f in figs)


# --- the app itself -------------------------------------------------------------
@pytest.fixture
def app(setup, monkeypatch):
    """app.py pointed at the temporary folder, with fake prices and fixed FX rates."""
    from streamlit.testing.v1 import AppTest
    _, kw, tmp = setup
    monkeypatch.setattr(dash, "TRADE_LOG_DIR", str(tmp / "trade_logs"))
    monkeypatch.setattr(dash, "PROXY_MAP", str(kw["proxy_map"]))
    monkeypatch.setattr(dash, "PRICE_CACHE", str(kw["price_cache"]))
    monkeypatch.setattr(dash, "RESULTS_DIR", str(tmp / "results"))
    monkeypatch.setattr(px, "_yfinance_download", fake_prices)
    monkeypatch.setattr(dash, "fetch_fx_rates", lambda downloader=None: (dict(dash.FALLBACK_FX), "2026-11-27"))
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    yield at
    import streamlit as st
    st.cache_data.clear()                    # results from fake prices must not leak into other tests


def test_app_shows_the_stress_test_for_the_saved_fund(app):
    assert not app.exception
    assert app.title[0].value == "Long/Short Equity stress test"
    assert [m.label for m in app.metric][:2] == ["VaR 95%", "ES 95%"]
    assert len(app.tabs) == 6 and app.tabs[-1].label.startswith("Data checks (1 skipped")


def test_app_reacts_to_scenario_and_limit(app):
    app.sidebar.selectbox[1].set_value("covid").run()
    assert not app.exception and "COVID crash" in app.markdown[0].value
    app.sidebar.number_input(key="loss_limit").set_value(100.0).run()                        # a limit nothing breaches
    assert not app.error and "Within the 100.0% loss limit" in app.success[0].value
