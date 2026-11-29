"""Everything the dashboard needs that is not Streamlit itself: finding portfolios, FX rates,
the proxy map editor, risk-limit checks, scenario comparison and the charts.

app.py only lays these out on the page, so this module can be tested without a browser.
All P&L numbers are fractions of NAV, and losses are positive, as in src/metrics.py.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src import prices as px
from src.calibration import SCENARIOS as SCENARIO_WINDOWS
from src.data_loader import load_holdings, load_trade_log
from src.runner import (PORTFOLIO_KEYWORDS, PORTFOLIO_LABELS, SCENARIO_LABELS, SCENARIOS,
                        TRADE_LOG_DIR, _messages, find_trade_log)

PROXY_MAP = "data/proxy_map.csv"
PRICE_CACHE = "data/prices/prices.csv"
RESULTS_DIR = "results"

# Yahoo Finance tickers for "CAD per 1 unit of currency". CAD=X is USD/CAD.
FX_TICKERS = {"USD": "CAD=X", "EUR": "EURCAD=X", "GBP": "GBPCAD=X", "CHF": "CHFCAD=X"}
# Used only when Yahoo cannot be reached (closes of 27 Nov 2026). The sidebar says so.
FALLBACK_FX = {"USD": 1.4245, "EUR": 1.5579, "GBP": 1.8655, "CHF": 1.7031}

HORIZONS = {5: "1 week", 10: "2 weeks", 21: "1 month", 63: "3 months", 126: "6 months", 252: "1 year"}


def scenario_caption(scenario):
    """'2008 financial crisis (2007-10-09 to 2009-03-09)' style label for the dropdown."""
    label = SCENARIO_LABELS[scenario]
    if scenario in SCENARIO_WINDOWS:
        start, end = SCENARIO_WINDOWS[scenario]
        return f"{label[0].upper()}{label[1:]} ({start} to {end})"
    return "Normal market (last 2 years)"


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def available_portfolios(folder=TRADE_LOG_DIR):
    """({portfolio: path} for logs found in the folder, {portfolio: why not} for the rest)."""
    found, problems = {}, {}
    for name in PORTFOLIO_KEYWORDS:
        try:
            found[name] = find_trade_log(name, folder)
        except ValueError as e:
            problems[name] = str(e)
    return found, problems


def fetch_fx_rates(downloader=None):
    """Latest CAD rates from Yahoo Finance: ({ccy: rate}, date string), or (None, error text)."""
    downloader = downloader or px._yfinance_download
    start = (pd.Timestamp.today() - pd.Timedelta(days=14)).strftime("%Y-%m-%d")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            data = downloader(list(FX_TICKERS.values()), start, None).ffill()
        last = data.iloc[-1]
        rates = {ccy: round(float(last[t]), 4) for ccy, t in FX_TICKERS.items()}
        if any(not np.isfinite(v) or v <= 0 for v in rates.values()):
            raise ValueError("a rate came back empty")
        return rates, str(data.index[-1].date())
    except Exception as e:                           # no network, Yahoo down, ...: fall back
        return None, f"{type(e).__name__}: {e}"


def is_holdings_csv(path):
    """True for the simple holdings format (ticker, weight_pct_nav columns), not a trade log."""
    if Path(path).suffix.lower() != ".csv":
        return False
    try:
        header = pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns
    except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return False
    cols = {str(c).strip().lower() for c in header}
    return {"ticker", "weight_pct_nav"} <= cols


def load_portfolio(path, fx_to_cad=None, exclude_ids=(), as_of=None):
    """(Holdings, LoadReport or None, warnings) for a trade log or a holdings CSV."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if is_holdings_csv(path):
            holdings, report = load_holdings(path), None
        else:
            holdings, report = load_trade_log(path, fx_to_cad=fx_to_cad,
                                              exclude_ids=set(exclude_ids), as_of=as_of)
    msgs = (report.warnings if report else []) + _messages(caught)
    return holdings, report, msgs


def portfolio_label(name):
    return PORTFOLIO_LABELS.get(name, name)


# ---------------------------------------------------------------------------
# Proxy map
# ---------------------------------------------------------------------------
def proxy_editor_frame(holdings, proxy_map_path=PROXY_MAP):
    """The table shown in the proxy map editor: one row per holding."""
    rows = px.proxy_rows(holdings, proxy_map_path)
    notes = {}
    if Path(proxy_map_path).exists():
        old = pd.read_csv(proxy_map_path, dtype=str).fillna("")
        old.columns = [c.strip().lower() for c in old.columns]
        if "note" in old.columns:
            notes = {h.strip().upper(): n for h, n in zip(old["holding"], old["note"])}
    out = pd.DataFrame(rows)
    out.insert(1, "sector", holdings.sectors)
    out["source"] = out.pop("note")                  # how the price ticker was chosen
    out["note"] = [notes.get(h, "") for h in out["holding"]]
    return out[["holding", "sector", "price_ticker", "history_proxy", "note", "source"]]


def save_proxy_edits(edited, proxy_map_path=PROXY_MAP):
    """Write the editor's rows into the proxy map file and return the rows written.

    A row is kept only when it says something the built-in rules would not: a different
    price ticker, a history proxy, or a note. Rows for holdings in other portfolios are kept.
    """
    path = Path(proxy_map_path)
    edited = edited.fillna("").astype(str)
    keep = []
    for r in edited.to_dict("records"):
        holding = r["holding"].strip().upper()
        price = r["price_ticker"].strip()
        history = r["history_proxy"].strip()
        note = r["note"].strip()
        if price and price == px.auto_price_ticker(holding, r.get("sector", "")) and not history and not note:
            continue                                  # the rules already give this, no row needed
        if price or history or note:
            keep.append({"holding": holding, "price_ticker": price, "history_proxy": history, "note": note})
    mine = {r["holding"].strip().upper() for r in edited.to_dict("records")}
    others = []
    if path.exists():
        old = pd.read_csv(path, dtype=str).fillna("")
        old.columns = [c.strip().lower() for c in old.columns]
        for c in ("history_proxy", "note"):
            if c not in old.columns:
                old[c] = ""
        others = [r for r in old[["holding", "price_ticker", "history_proxy", "note"]].to_dict("records")
                  if r["holding"].strip().upper() not in mine]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(others + keep, columns=["holding", "price_ticker", "history_proxy", "note"]) \
        .to_csv(path, index=False, encoding="utf-8")
    return keep


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
def limit_checks(results, loss_limit):
    """Each tail-loss metric against the loss limit (fraction of NAV)."""
    m = results["metrics"]
    rows = [("95% Value at Risk", m["var_95"]), ("95% Expected Shortfall", m["es_95"]),
            ("99% Value at Risk", m["var_99"]), ("99% Expected Shortfall", m["es_99"])]
    return [{"metric": name, "loss": v, "limit": loss_limit, "breached": v > loss_limit}
            for name, v in rows]


def holdings_frame(results):
    """Holdings table: one row per position, biggest risk first."""
    df = pd.DataFrame(results["holdings"])
    df["side"] = np.where(df["weight"] >= 0, "Long", "Short")
    df = df.sort_values("risk_contribution", ascending=False, key=abs)
    return df[["ticker", "name", "sector", "side", "weight", "volatility", "risk_contribution",
               "price_ticker"]].reset_index(drop=True)


def bands_frame(results):
    """Fan chart data as a table: one row per trading day, one column per percentile."""
    vals = np.array(results["bands"]["values"])
    return pd.DataFrame(vals.T, columns=[f"p{p}" for p in results["bands"]["percentiles"]]) \
        .rename_axis("trading day").reset_index()


def histogram_frame(results):
    edges = np.array(results["final_pnl_histogram"]["edges"])
    return pd.DataFrame({"P&L from": edges[:-1], "P&L to": edges[1:],
                         "simulations": results["final_pnl_histogram"]["counts"]})


def correlation_frame(results):
    labels = results["correlation"]["labels"]
    return pd.DataFrame(results["correlation"]["matrix"], index=labels, columns=labels)


def comparison_frame(by_scenario):
    """One row per scenario that ran: the headline metrics side by side."""
    rows = []
    for s, r in by_scenario.items():
        if "metrics" in r:                           # scenarios that failed carry {"error": ...}
            m = r["metrics"]
            rows.append({"scenario": SCENARIO_LABELS[s], "window": f"{r['calibration']['start']} to "
                         f"{r['calibration']['end']}", "days of data": r["calibration"]["n_obs"],
                         "VaR 95": m["var_95"], "ES 95": m["es_95"], "VaR 99": m["var_99"],
                         "ES 99": m["es_99"], "P(loss)": m["prob_loss"],
                         "worst drawdown": m["worst_max_drawdown"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
# Colours follow one palette in both themes (dark steps chosen for the dark surface).
# Blue is the single series hue; orange is the second series; red is reserved for the limit.
THEMES = {
    "light": {"ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2",
              "band_outer": "#cce3fd", "band_inner": "#84b9f3", "median": "#1757ac",
              "series1": "#257de0", "series2": "#f47230", "body": "#9dc8f7", "tail": "#1b64be",
              "critical": "#dc3c3d", "mid": "#efefef",
              "div": ["#0f4a96", "#519ced", "#efefef", "#f08a8b", "#b3282a"]},
    "dark": {"ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030", "axis": "#474747",
             "band_outer": "#0e3d7e", "band_inner": "#1b64be", "median": "#9dc8f7",
             "series1": "#338ced", "series2": "#e76624", "body": "#1757ac", "tail": "#6aabf1",
             "critical": "#dc3c3d", "mid": "#383838",
             "div": ["#6aabf1", "#1b64be", "#383838", "#b63a3b", "#eb6263"]},
}
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"


def _layout(fig, t, height=420, **kw):
    fig.update_layout(height=height, margin=dict(l=16, r=16, t=40, b=16), font=dict(family=FONT, color=t["ink"]),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      hoverlabel=dict(font=dict(family=FONT)), **kw)
    axis = dict(gridcolor=t["grid"], linecolor=t["axis"], zeroline=False, automargin=True,
                tickfont=dict(color=t["ink2"]), title=dict(font=dict(color=t["ink2"]), standoff=12))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def fan_chart(results, theme="light"):
    """Percentile bands of portfolio P&L for each simulated trading day."""
    t = THEMES[theme]
    pct = results["bands"]["percentiles"]
    v = {p: np.array(row) * 100 for p, row in zip(pct, results["bands"]["values"])}
    days = np.arange(len(v[50]))
    fig = go.Figure()
    hover = "Day %{x}: %{y:.2f}% of NAV<extra>%{fullData.name}</extra>"
    fig.add_scatter(x=days, y=v[95], name="95th percentile", line=dict(width=0, color=t["band_outer"]),
                    hovertemplate=hover, showlegend=False)
    fig.add_scatter(x=days, y=v[5], name="5th percentile", fill="tonexty", fillcolor=t["band_outer"],
                    line=dict(width=0, color=t["band_outer"]), hovertemplate=hover, showlegend=False)
    fig.add_scatter(x=days, y=v[75], name="75th percentile", line=dict(width=0, color=t["band_inner"]),
                    hovertemplate=hover, showlegend=False)
    fig.add_scatter(x=days, y=v[25], name="25th percentile", fill="tonexty", fillcolor=t["band_inner"],
                    line=dict(width=0, color=t["band_inner"]), hovertemplate=hover, showlegend=False)
    fig.add_scatter(x=days, y=v[50], name="Median", line=dict(width=2, color=t["median"]),
                    hovertemplate=hover, showlegend=False)
    fig.add_hline(y=0, line=dict(color=t["axis"], width=1))
    # Direct labels at the right-hand end instead of a legend
    for p, text in [(95, "95th"), (75, "75th"), (50, "Median"), (25, "25th"), (5, "5th")]:
        fig.add_annotation(x=days[-1], y=v[p][-1], text=f"{text} {v[p][-1]:+.1f}%", xanchor="left",
                           showarrow=False, xshift=6, font=dict(size=12, color=t["ink2"]))
    fig.update_xaxes(title="Trading days from today", range=[0, days[-1] * 1.16 + 1])
    fig.update_yaxes(title="Profit or loss, % of NAV", ticksuffix="%")
    return _layout(fig, t, hovermode="x unified")


def loss_histogram(results, theme="light", loss_limit=None):
    """Distribution of P&L at the horizon, with the 5% tail and the VaR / ES lines marked."""
    t = THEMES[theme]
    edges = np.array(results["final_pnl_histogram"]["edges"]) * 100
    counts = np.array(results["final_pnl_histogram"]["counts"])
    centers = (edges[:-1] + edges[1:]) / 2
    m = results["metrics"]
    var95, es95 = m["var_95"] * 100, m["es_95"] * 100
    tail = centers <= -var95
    share = counts / counts.sum() * 100
    fig = go.Figure(go.Bar(
        x=centers, y=counts, width=(edges[1] - edges[0]) * 0.85,
        marker=dict(color=np.where(tail, t["tail"], t["body"]), cornerradius=2),
        customdata=np.stack([edges[:-1], edges[1:], share], axis=1),
        hovertemplate="%{customdata[0]:.2f}% to %{customdata[1]:.2f}%<br>%{y} simulations "
                      "(%{customdata[2]:.1f}%)<extra></extra>"))
    # Reference lines, labelled in a band above the plot so the labels never sit on the bars
    lines = [(-var95, f"VaR 95% −{var95:.1f}%", t["ink"]), (-es95, f"ES 95% −{es95:.1f}%", t["ink2"])]
    if loss_limit:
        lines.append((-loss_limit * 100, f"Limit −{loss_limit * 100:.1f}%", t["critical"]))
    for i, (x, text, color) in enumerate(sorted(lines, key=lambda l: l[0])):
        fig.add_vline(x=x, line=dict(color=color, width=1.5))
        fig.add_annotation(x=x, y=1.0 + 0.075 * (len(lines) - i), yref="paper", text=text, showarrow=False,
                           xanchor="center", yanchor="bottom", font=dict(size=12, color=color))
    fig.update_xaxes(title=f"Profit or loss after {results['horizon_days']} trading days, % of NAV",
                     ticksuffix="%")
    fig.update_yaxes(title="Simulations")
    _layout(fig, t, height=460, showlegend=False, bargap=0)
    fig.update_layout(margin=dict(t=40 + 26 * len(lines)))
    return fig


def risk_contribution_chart(results, theme="light", top=15):
    """Share of portfolio variance from each position, largest first."""
    t = THEMES[theme]
    df = holdings_frame(results).head(top).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=df["risk_contribution"] * 100, y=df["ticker"], orientation="h",
        marker=dict(color=t["series1"], cornerradius=3),
        customdata=np.stack([df["name"], df["weight"] * 100, df["volatility"] * 100], axis=1),
        hovertemplate="<b>%{y}</b> %{customdata[0]}<br>Risk share %{x:.1f}%<br>Weight "
                      "%{customdata[1]:+.2f}% of NAV<br>Volatility %{customdata[2]:.0f}% a year<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=t["axis"], width=1))
    fig.update_xaxes(title="Share of portfolio risk (negative = hedges the rest of the book)", ticksuffix="%")
    return _layout(fig, t, height=max(260, 28 * len(df) + 90), showlegend=False, bargap=0.25)


def correlation_heatmap(results, theme="light"):
    t = THEMES[theme]
    corr = correlation_frame(results)
    n = len(corr)
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1,
        colorscale=[[i / 4, c] for i, c in enumerate(t["div"])], xgap=1, ygap=1,
        colorbar=dict(title="Correlation", tickvals=[-1, -0.5, 0, 0.5, 1], thickness=12),
        hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, tickangle=-45)
    size = min(820, max(320, 34 * n + 160))
    return _layout(fig, t, height=size)


def scenario_comparison_chart(frame, theme="light", loss_limit=None):
    """95% VaR and ES for each scenario, side by side."""
    t = THEMES[theme]
    fig = go.Figure()
    for col, color in [("VaR 95", t["series1"]), ("ES 95", t["series2"])]:
        fig.add_bar(x=frame["scenario"], y=frame[col] * 100, name=f"{col[:-3]} 95%", marker=dict(
            color=color, cornerradius=3), hovertemplate="%{x}: %{y:.2f}% of NAV<extra>%{fullData.name}</extra>")
    if loss_limit:
        # A third legend entry, so the limit line is named without a label sitting on the bars
        fig.add_hline(y=loss_limit * 100, line=dict(color=t["critical"], width=1.5))
        fig.add_scatter(x=[None], y=[None], mode="lines", name=f"Loss limit {loss_limit * 100:.1f}%",
                        line=dict(color=t["critical"], width=1.5), hoverinfo="skip")
    fig.update_yaxes(title="Loss, % of NAV", ticksuffix="%", rangemode="tozero")
    return _layout(fig, t, barmode="group", bargap=0.35, bargroupgap=0.08,
                   legend=dict(orientation="h", y=1.08, x=0, font=dict(color=t["ink2"])))
