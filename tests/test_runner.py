"""End-to-end tests for src/runner.py: a small trade log and fake prices, no internet needed."""
import json

import numpy as np
import openpyxl
import pandas as pd
import pytest

from src.runner import find_trade_log, main, run_stress_test, save_results

HEADER = ["Trade ID(s)", "Status", "Leg", "Ticker", "Company Name",
          "Net Entry Price", "Shares / Units", "Notional Size ($)", "% of NAV"]


@pytest.fixture
def setup(tmp_path):
    """A 3-position long/short log, an empty proxy map and a fake price downloader."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Trade Log"
    ws.append(["LONG/SHORT EQUITY FUND — TRADE LOG"])
    ws.append(HEADER)
    ws.append(["LS-1", "Open", "Long", "MU", "Micron", None, None, None, 0.08])
    ws.append(["LS-2", "Open", "Long", "CAT", "Caterpillar", None, None, None, 0.05])
    ws.append(["LS-3", "Open", "Short", "PEP", "PepsiCo", None, None, None, 0.03])
    ws.append(["LS-4", "Closed", "Short", "PTON", "Peloton", None, None, None, 0.01])
    wb.create_sheet("Fund Parameters").append(["Fund NAV ($)", 60_000_000])
    log = tmp_path / "long_short.xlsx"
    wb.save(log)

    def downloader(tickers, start, end):
        idx = pd.bdate_range("1999-01-04", "2026-11-27")
        rng = np.random.default_rng(7)
        return pd.DataFrame({t: 100 * np.exp(np.cumsum(0.015 * rng.standard_normal(len(idx))))
                             for t in tickers}, index=idx)

    kwargs = dict(proxy_map=tmp_path / "proxy_map.csv", price_cache=tmp_path / "prices.csv",
                  downloader=downloader, n_sims=2_000)
    return log, kwargs, tmp_path


def test_results_have_everything_the_dashboard_needs(setup):
    log, kw, _ = setup
    r = run_stress_test(log, scenario="gfc", **kw)
    assert r["portfolio"] == "long_short" and r["horizon_days"] == 21          # crisis default: 1 month
    assert [h["ticker"] for h in r["holdings"]] == ["MU", "CAT", "PEP"]
    assert np.array(r["bands"]["values"]).shape == (5, 22)                    # 5 percentiles x (21 days + day 0)
    assert sum(h["risk_contribution"] for h in r["holdings"]) == pytest.approx(1, abs=1e-4)
    assert np.array(r["correlation"]["matrix"]).shape == (3, 3)
    assert sum(r["final_pnl_histogram"]["counts"]) == 2_000
    assert r["metrics"]["es_95"] >= r["metrics"]["var_95"] > 0
    assert f"{r['metrics']['var_95']:.1%}" in r["headline"]
    assert r["exposure"]["gross"] == pytest.approx(0.16)


def test_every_scenario_defaults_to_one_month_and_zero_drift(setup):
    log, kw, _ = setup
    r = run_stress_test(log, scenario="normal", **kw)
    assert r["horizon_days"] == 21 and r["drift"] == "zero"


def test_zero_drift_ignores_a_recent_boom(setup):
    """A stock that rose 10x in the window must not be projected to keep doing so."""
    log, kw, tmp = setup

    def boom(tickers, start, end):
        idx = pd.bdate_range("1999-01-04", "2026-11-27")
        rng = np.random.default_rng(3)
        df = pd.DataFrame({t: 100 * np.exp(np.cumsum(0.015 * rng.standard_normal(len(idx))))
                           for t in tickers}, index=idx)
        df["MU"] *= np.exp(np.clip(np.arange(len(idx)) - (len(idx) - 500), 0, None) * np.log(10) / 500)
        return df

    kw = {**kw, "downloader": boom, "price_cache": tmp / "boom.csv"}
    zero = run_stress_test(log, scenario="normal", horizon_days=252, **kw)
    window = run_stress_test(log, scenario="normal", horizon_days=252, drift="window", **kw)
    assert window["metrics"]["median_pnl"] > zero["metrics"]["median_pnl"] + 0.05
    assert abs(zero["metrics"]["median_pnl"]) < 0.05


def test_same_seed_same_answer_and_horizon_override(setup):
    log, kw, _ = setup
    a = run_stress_test(log, scenario="covid", horizon_days=10, **kw)
    b = run_stress_test(log, scenario="covid", horizon_days=10, **kw)
    assert a["metrics"] == b["metrics"] and a["horizon_days"] == 10


def test_results_save_as_json_and_load_back(setup):
    log, kw, tmp = setup
    r = run_stress_test(log, scenario="dotcom", **kw)
    path = save_results(r, tmp / "results")
    assert path.name == "long_short_dotcom.json"
    assert json.loads(path.read_text(encoding="utf-8")) == r


def test_unknown_scenario_raises(setup):
    log, kw, _ = setup
    with pytest.raises(ValueError, match="unknown scenario"):
        run_stress_test(log, scenario="1987", **kw)


def test_command_line_runs_all_scenarios(setup, capsys):
    log, kw, tmp = setup
    main([str(log), "--scenario", "all", "--sims", "500", "--out", str(tmp / "results"),
          "--proxy-map", str(kw["proxy_map"]), "--price-cache", str(kw["price_cache"])],
         downloader=kw["downloader"])
    assert sorted(p.name for p in (tmp / "results").iterdir()) == [
        "long_short_covid.json", "long_short_dotcom.json", "long_short_gfc.json", "long_short_normal.json"]
    assert "VaR 95" in capsys.readouterr().out


def test_finds_a_log_by_portfolio_name_whatever_the_file_is_called(tmp_path):
    folder = tmp_path / "trade_logs"
    folder.mkdir()
    for name in ["Long Short Equities Trade Log (1).xlsx", "Commodities Trade Log.xlsx",
                 "Global_Macro_Trade_Log.xlsx", "~$Commodities Trade Log.xlsx", "notes.txt"]:
        (folder / name).write_bytes(b"")
    assert find_trade_log("long_short", folder).name == "Long Short Equities Trade Log (1).xlsx"
    assert find_trade_log("commodities", folder).name == "Commodities Trade Log.xlsx"   # lock file ignored
    assert find_trade_log("global_macro", folder).name == "Global_Macro_Trade_Log.xlsx"
    assert find_trade_log(folder / "notes.txt") == folder / "notes.txt"                  # a real path is kept


def test_missing_or_duplicate_logs_give_clear_errors(tmp_path):
    with pytest.raises(ValueError, match="No long_short trade log"):
        find_trade_log("long_short", tmp_path)
    (tmp_path / "Long Short v1.xlsx").write_bytes(b"")
    (tmp_path / "Long Short v2.xlsx").write_bytes(b"")
    with pytest.raises(ValueError, match="More than one"):
        find_trade_log("long_short", tmp_path)
    with pytest.raises(ValueError, match="not a portfolio name"):
        find_trade_log("equities", tmp_path)