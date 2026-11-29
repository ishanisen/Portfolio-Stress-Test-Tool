"""Portfolio stress test dashboard.

Run from the project root:
    streamlit run app.py

Pick a fund (its trade log in data/trade_logs) or upload a trade log / holdings CSV, choose a
crisis scenario and settings, and read the simulated losses. The maths lives in src/; this file
only lays out the page. Helpers and charts are in src/dashboard.py.
"""
import hashlib
import json
import tempfile
from pathlib import Path

import streamlit as st

from src import dashboard as dash
from src.data_loader import load_holdings
from src.runner import run_holdings, run_stress_test, save_results

st.set_page_config(page_title="Portfolio Stress Test", page_icon="📉", layout="wide")

PCT = st.column_config.NumberColumn(format="%.2f%%")


def pct(df, cols):
    """Copy of df with fraction-of-NAV columns as percent numbers, for the PCT column format."""
    df = df.copy()
    df[cols] = df[cols] * 100
    return df
UPLOAD_DIR = Path(tempfile.gettempdir()) / "portfolio-stress-test-uploads"
HOLDINGS_TEMPLATE = ("ticker,weight_pct_nav,name,sector\n"
                     "MU,8.3,Micron Technology,Technology\n"
                     "PEP,-1.2,PepsiCo,Consumer Staples\n")


def _theme():
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:                                  # older Streamlit or no browser context
        return "light"


def _mtime(path):
    p = Path(path)
    return p.stat().st_mtime if p.exists() else 0.0


# ---------------------------------------------------------------------------
# Cached work. Keys include file modification times, so editing a trade log or the proxy
# map gives fresh results without restarting the app.
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def cached_fx():
    return dash.fetch_fx_rates()


@st.cache_data(show_spinner=False, max_entries=32)
def cached_load(path, mtime_key, fx_items, exclude_ids):
    try:
        holdings, report, msgs = dash.load_portfolio(path, dict(fx_items) or None, exclude_ids)
        return {"holdings": holdings, "report": report, "warnings": msgs}
    except (ValueError, FileNotFoundError) as e:
        return {"error": str(e)}


@st.cache_data(show_spinner=False, max_entries=128)
def cached_run(path, mtime_key, scenario, horizon, n_sims, seed, drift, fx_items, exclude_ids):
    kwargs = dict(scenario=scenario, horizon_days=horizon, n_sims=n_sims, seed=seed, drift=drift,
                  proxy_map=dash.PROXY_MAP, price_cache=dash.PRICE_CACHE)
    try:
        if dash.is_holdings_csv(path):
            return run_holdings(load_holdings(path), portfolio="uploaded",
                                portfolio_label="Uploaded holdings", **kwargs)
        return run_stress_test(path, fx_to_cad=dict(fx_items) or None, exclude_ids=exclude_ids, **kwargs)
    except (ValueError, FileNotFoundError) as e:     # cached too, so a bad input is not retried every click
        return {"error": str(e)}


def _save_upload(upload):
    data = upload.getvalue()
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = UPLOAD_DIR / f"{hashlib.sha1(data).hexdigest()[:12]}_{Path(upload.name).name}"
    if not path.exists():
        path.write_bytes(data)
    return path


# ---------------------------------------------------------------------------
# Sidebar: every setting in one place
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Portfolio")
    found, missing = dash.available_portfolios(dash.TRADE_LOG_DIR)
    source = st.radio("Trade log", ["Saved fund", "Upload a file"], horizontal=True,
                      label_visibility="collapsed")
    log_path = None
    if source == "Saved fund":
        if found:
            fund = st.selectbox("Fund", list(found), format_func=dash.portfolio_label)
            log_path = found[fund]
            st.caption(f"`{Path(log_path).name}`")
        else:
            st.warning(f"No trade logs found in `{dash.TRADE_LOG_DIR}`. Put the funds' .xlsx logs "
                       "there, or upload one.")
        for name, why in missing.items():
            if found:
                st.caption(f"{dash.portfolio_label(name)}: no log in `{dash.TRADE_LOG_DIR}`.")
    else:
        upload = st.file_uploader("Trade log (.xlsx) or holdings CSV", type=["xlsx", "xlsm", "csv"],
                                  help="A fund's trade log workbook, a CSV export of its Trade Log "
                                       "sheet, or a holdings CSV with columns ticker and "
                                       "weight_pct_nav (signed % of NAV, shorts negative).")
        st.download_button("Holdings CSV template", HOLDINGS_TEMPLATE, "holdings_template.csv",
                           "text/csv", type="tertiary", icon=":material/download:")
        if upload:
            log_path = str(_save_upload(upload))

    st.header("Scenario")
    scenario = st.selectbox("Market conditions", dash.SCENARIOS, index=dash.SCENARIOS.index("gfc"),
                            format_func=dash.scenario_caption,
                            help="Crisis scenarios take each holding's volatility and the "
                                 "correlations between holdings from that crisis.")
    horizon = st.select_slider("Horizon", options=list(dash.HORIZONS), value=21,
                               format_func=lambda d: dash.HORIZONS[d])
    n_sims = st.select_slider("Simulations", options=[1_000, 5_000, 10_000, 25_000, 50_000],
                              value=10_000, format_func=lambda n: f"{n:,}")
    with st.expander("Model settings"):
        drift = st.radio("Expected return", ["zero", "window"], horizontal=True,
                         format_func={"zero": "Zero (standard)", "window": "From the window"}.get,
                         help="Zero shows what volatility and correlation alone can do, the "
                              "usual choice for VaR. 'From the window' projects the window's "
                              "average return forward, which can give extreme results.")
        seed = st.number_input("Random seed", value=42, step=1,
                               help="Same seed and settings give exactly the same answer.")

    st.header("Risk limit")
    loss_limit = st.number_input("Loss limit, % of NAV", min_value=0.1, max_value=100.0, value=5.0,
                                 step=0.5, format="%.1f", key="loss_limit",
                                 help="The largest loss over the horizon the fund is willing to "
                                      "accept. Set it to your mandate. Value at Risk and Expected "
                                      "Shortfall are checked against it.") / 100

    st.header("FX to CAD")
    rates, fx_info = cached_fx()
    if rates:
        st.caption(f"Yahoo Finance closes, {fx_info}. Sizes the logs keep in other currencies "
                   "are converted with these.")
    else:
        rates = dash.FALLBACK_FX
        st.warning("Could not fetch live FX rates, so these are the 27 Nov 2026 closes. Update them "
                   "if they are out of date.")
    fx = {}
    cols = st.columns(2)
    for i, (ccy, rate) in enumerate(rates.items()):
        fx[ccy] = cols[i % 2].number_input(f"{ccy}/CAD", value=float(rate), min_value=0.0001,
                                           step=0.01, format="%.4f", key=f"fx_{ccy}")
    fx_items = tuple(sorted(fx.items()))

# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------
if not log_path:
    st.title("Portfolio stress test")
    st.write("Choose a fund or upload a trade log in the sidebar to start.")
    st.stop()

mtime_key = (_mtime(log_path), _mtime(dash.PROXY_MAP))

# Load once without exclusions, so the exclusion list keeps every trade ID as an option
base = cached_load(str(log_path), mtime_key[:1], fx_items, ())
if "error" in base:
    st.title("Portfolio stress test")
    st.error(f"Could not read this file.\n\n{base['error']}", icon=":material/error:")
    st.stop()

report = base["report"]
trade_ids = sorted({tid for row in (report.included if report else []) for tid in row["trade_ids"]})
with st.sidebar:
    if trade_ids:
        exclude = tuple(st.multiselect("Leave out trades", trade_ids,
                                       help="Run the test without these open trades, e.g. to see "
                                            "how much risk one idea adds."))
    else:
        exclude = ()

loaded = cached_load(str(log_path), mtime_key[:1], fx_items, exclude) if exclude else base
if "error" in loaded:
    st.error(loaded["error"], icon=":material/error:")
    st.stop()
holdings = loaded["holdings"]

with st.spinner("Running the simulation. The first run downloads price history, which can take "
                "a minute."):
    results = cached_run(str(log_path), mtime_key, scenario, horizon, n_sims, int(seed), drift,
                         fx_items, exclude)

theme = _theme()
label = dash.portfolio_label(report.fund) if report else "Uploaded holdings"


def render_proxy_editor():
    """Edit how each holding gets a price history (data/proxy_map.csv)."""
    st.subheader("Price proxies")
    st.write("Each holding needs a price history from Yahoo Finance. Stocks use their own ticker, "
             "futures use the front month and FX pairs the spot rate. Bonds and anything else "
             "need a **price ticker** that behaves like them (a bond ETF, for example). A **history "
             "proxy** fills in the years before a holding started trading, so crisis windows can "
             "use it.")
    frame = dash.proxy_editor_frame(holdings, dash.PROXY_MAP)
    need = frame.loc[frame["price_ticker"] == "", "holding"].tolist()
    if need:
        st.warning(f"{len(need)} holding(s) have no price ticker yet: {', '.join(need)}",
                   icon=":material/warning:")
    edited = st.data_editor(
        frame, hide_index=True, width="stretch", disabled=["holding", "sector", "source"],
        key=f"proxy_editor_{label}",
        column_config={"price_ticker": st.column_config.TextColumn("price ticker"),
                       "history_proxy": st.column_config.TextColumn("history proxy"),
                       "source": st.column_config.TextColumn("chosen by", help="How the price ticker was chosen")})
    if st.button("Save proxies", type="primary", icon=":material/save:"):
        rows = dash.save_proxy_edits(edited, dash.PROXY_MAP)
        st.toast(f"Saved {len(rows)} row(s) to {dash.PROXY_MAP}")
        st.rerun()


def render_load_report(warnings_list, skipped):
    if skipped:
        st.subheader(f"Rows left out of the simulation ({len(skipped)})")
        st.dataframe(skipped, hide_index=True, width="stretch",
                     column_config={"trade_id": "trade ID", "ticker": st.column_config.TextColumn("ticker", width="medium"),
                                    "line": st.column_config.NumberColumn("line", format="plain", width="small"),
                                    "reason": st.column_config.TextColumn("reason", width="large")})
    if warnings_list:
        st.subheader(f"Warnings ({len(warnings_list)})")
        for w in warnings_list:
            st.markdown(f"- {w}")
    if not skipped and not warnings_list:
        st.success("Every open trade was loaded with no warnings.", icon=":material/check_circle:")


# A run that failed (most often: a bond with no price proxy). Show why, and the tools to fix it.
if "error" in results:
    st.title(f"{label} stress test")
    st.error(f"The stress test could not run.\n\n{results['error']}", icon=":material/error:")
    render_proxy_editor()
    render_load_report(loaded["warnings"], report.skipped if report else [])
    st.stop()

m = results["metrics"]
cal = results["calibration"]
st.title(f"{results['portfolio_label']} stress test")
st.caption(f"Positions as of {results['as_of']} · {dash.scenario_caption(scenario)} · "
           f"{dash.HORIZONS.get(horizon, f'{horizon} days')} horizon · {n_sims:,} simulations · "
           f"calibrated on {cal['n_obs']} trading days ({cal['start']} to {cal['end']})")
st.markdown(f"#### {results['headline']}")

# Risk limit: status colour always comes with an icon and words
checks = dash.limit_checks(results, loss_limit)
breached = [c for c in checks if c["breached"]]
if breached:
    names = ", ".join(f"{c['metric']} ({c['loss']:.1%})" for c in breached)
    st.error(f"**Above the {loss_limit:.1%} loss limit:** {names}.", icon=":material/error:")
else:
    st.success(f"**Within the {loss_limit:.1%} loss limit:** even the 99% Expected Shortfall "
               f"({m['es_99']:.1%}) is below it.", icon=":material/check_circle:")

k = st.columns(6)
k[0].metric("VaR 95%", f"{m['var_95']:.2%}", help="1 in 20 simulated periods lose more than this.",
            border=True)
k[1].metric("ES 95%", f"{m['es_95']:.2%}", border=True,
            help="Expected shortfall: the average loss in the worst 5% of simulated periods.")
k[2].metric("VaR 99%", f"{m['var_99']:.2%}", border=True, help="1 in 100 simulated periods lose more than this.")
k[3].metric("ES 99%", f"{m['es_99']:.2%}", border=True,
            help="Expected shortfall: the average loss in the worst 1% of simulated periods.")
k[4].metric("Chance of a loss", f"{m['prob_loss']:.0%}", border=True,
            help="Share of simulated periods that end below where they started.")
k[5].metric("Worst drawdown", f"{m['worst_max_drawdown']:.2%}", border=True,
            help=f"Largest peak-to-trough fall in any simulation. 95th percentile: "
                 f"{m['p95_max_drawdown']:.2%}; median: {m['median_max_drawdown']:.2%}.")

e = results["exposure"]
st.caption(f"**{e['positions']}** positions · gross exposure **{e['gross']:.1%}** · net "
           f"**{e['net']:+.1%}** · cash **{e['cash']:.1%}** of NAV · worst single simulation "
           f"**{-m['worst_loss']:+.2%}** · median outcome **{m['median_pnl']:+.2%}**")

n_skipped, n_warn = len(results["skipped_rows"]), len(results["warnings"])
tabs = st.tabs(["Simulated paths", "Loss distribution", "Risk by holding", "Correlation",
                "Compare scenarios", f"Data checks ({n_skipped} skipped · {n_warn} warnings)"])

with tabs[0]:
    st.markdown("How portfolio profit or loss could unfold day by day. The dark band holds the "
                "middle half of simulations, the light band 90% of them.")
    st.plotly_chart(dash.fan_chart(results, theme), theme=None)
    with st.expander("Show data"):
        st.dataframe(pct(dash.bands_frame(results), ["p5", "p25", "p50", "p75", "p95"]), hide_index=True,
                     column_config={c: PCT for c in ["p5", "p25", "p50", "p75", "p95"]})

with tabs[1]:
    st.markdown(f"Where the {n_sims:,} simulations end after {horizon} trading days. The darker "
                "bars are the worst 5%, the tail that Value at Risk and Expected Shortfall measure.")
    st.plotly_chart(dash.loss_histogram(results, theme, loss_limit), theme=None)
    with st.expander("Show data"):
        st.dataframe(pct(dash.histogram_frame(results), ["P&L from", "P&L to"]), hide_index=True,
                     column_config={"P&L from": PCT, "P&L to": PCT})

with tabs[2]:
    hf = dash.holdings_frame(results)
    st.markdown("Which positions drive the risk. Each bar is a position's share of portfolio "
                "variance; together they add to 100%. A position that offsets the rest of the book "
                "has a negative share.")
    left, right = st.columns([2, 3])
    with left:
        st.plotly_chart(dash.risk_contribution_chart(results, theme), theme=None)
        if len(hf) > 15:
            st.caption(f"Largest 15 of {len(hf)} positions. All are in the table.")
    with right:
        st.dataframe(pct(hf, ["weight", "volatility", "risk_contribution"]), hide_index=True, width="stretch", height=min(36 * len(hf) + 40, 640),
                     column_config={"weight": st.column_config.NumberColumn("weight (% NAV)", format="%.2f%%"),
                                    "volatility": st.column_config.NumberColumn("volatility (yearly)", format="%.1f%%"),
                                    "risk_contribution": st.column_config.NumberColumn("risk share", format="%.1f%%"),
                                    "price_ticker": "priced with"})

with tabs[3]:
    st.markdown(f"How the holdings moved together in the calibration window ({cal['start']} to "
                f"{cal['end']}). Red means they rise and fall together, blue that they move "
                "opposite ways. Holdings priced with the same proxy show 1.00.")
    if len(results["correlation"]["labels"]) < 2:
        st.info("This portfolio has one position, so there are no correlations to show.")
    else:
        st.plotly_chart(dash.correlation_heatmap(results, theme), theme=None)
        with st.expander("Show data"):
            st.dataframe(dash.correlation_frame(results).style.format("{:.2f}"))

with tabs[4]:
    st.markdown("The same portfolio and settings in every scenario.")
    by_scenario = {s: results if s == scenario else
                   cached_run(str(log_path), mtime_key, s, horizon, n_sims, int(seed), drift, fx_items, exclude)
                   for s in dash.SCENARIOS}
    cmp = dash.comparison_frame(by_scenario)
    if len(cmp):
        st.plotly_chart(dash.scenario_comparison_chart(cmp, theme, loss_limit), theme=None)
        st.dataframe(pct(cmp, ["VaR 95", "ES 95", "VaR 99", "ES 99", "P(loss)", "worst drawdown"]), hide_index=True, width="stretch",
                     column_config={c: PCT for c in ["VaR 95", "ES 95", "VaR 99", "ES 99", "P(loss)",
                                                     "worst drawdown"]})
    for s, r in by_scenario.items():
        if "error" in r:
            st.warning(f"{dash.scenario_caption(s)} could not run: {r['error']}", icon=":material/warning:")
    st.caption("Short crisis windows have few days of data (COVID: about 23), so their estimates are "
               "less precise. Geometric Brownian motion assumes calm, normally distributed returns "
               "and tends to understate crash losses, which is why the crisis scenarios swap in "
               "crisis volatility and correlation.")

with tabs[5]:
    render_load_report(results["warnings"], results["skipped_rows"])
    render_proxy_editor()

st.divider()
c1, c2, _ = st.columns([1, 1, 3])
c1.download_button("Download results (JSON)", json.dumps(results, indent=2),
                   f"{results['portfolio']}_{scenario}.json", "application/json",
                   icon=":material/download:")
if c2.button(f"Save to {dash.RESULTS_DIR}/", icon=":material/save:"):
    st.toast(f"Saved to {save_results(results, dash.RESULTS_DIR)}")
