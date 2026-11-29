"""Run the whole stress test for one portfolio and one scenario, and save the results.

    trade log -> loader -> prices -> calibration -> simulation -> metrics -> results file

From the terminal (run from the project root):
    python -m src.runner long_short --scenario gfc
    python -m src.runner long_short --scenario all --fx USD=1.409 EUR=1.588

The first argument is a portfolio name (long_short, commodities or global_macro), and the
runner finds that fund's log in data/trade_logs whatever the file is called. A full path
to a log file works too.

From Python (this is what the dashboard calls):
    from src.runner import run_stress_test
    results = run_stress_test("long_short", scenario="gfc")

The results are a plain dictionary of numbers, lists and text, saved as JSON in results/.
The dashboard only draws what is in it; it never needs to know any of the maths.
"""
import argparse
import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

from src.calibration import calibrate_scenario
from src.data_loader import load_trade_log
from src.metrics import percentile_bands, risk_contribution, risk_metrics
from src.prices import get_holding_prices
from src.simulation import simulate

SCENARIOS = ["normal", "dotcom", "gfc", "covid"]
SCENARIO_LABELS = {"normal": "normal-market", "dotcom": "dot-com crash",
                   "gfc": "2008 financial crisis", "covid": "COVID crash"}
PORTFOLIO_LABELS = {"long_short": "Long/Short Equity", "commodities": "Commodities",
                    "global_macro": "Global Macro"}

# Every scenario uses the same horizon by default, so the results can be compared side by
# side. One month also keeps crisis volatility realistic: no crisis lasts a full year at its peak.
DEFAULT_HORIZON_DAYS = {"normal": 21, "dotcom": 21, "gfc": 21, "covid": 21}


TRADE_LOG_DIR = "data/trade_logs"
# Words to look for in a log's file name, for each portfolio
PORTFOLIO_KEYWORDS = {"long_short": ["long", "short"], "commodities": ["commodit"],
                      "global_macro": ["macro"]}


def find_trade_log(portfolio_or_path, folder=TRADE_LOG_DIR):
    """Path to a trade log, from a portfolio name or a path.

    "long_short" finds a file in the folder whose name contains "long" and "short", such as
    "Long Short Equities Trade Log (1).xlsx". A path to an existing file is returned as is.
    """
    path = Path(portfolio_or_path)
    if path.is_file():
        return path
    key = str(portfolio_or_path).strip().lower().replace("-", "_").replace(" ", "_")
    if key not in PORTFOLIO_KEYWORDS:
        raise ValueError(f"No file at {portfolio_or_path!r}, and it is not a portfolio name. "
                         f"Use one of {list(PORTFOLIO_KEYWORDS)} or a path to a trade log.")
    files = [f for f in Path(folder).glob("*") if f.suffix.lower() in (".xlsx", ".xlsm", ".csv")
             and not f.name.startswith("~$")]        # ~$ files are Excel's lock files
    matches = [f for f in files if all(w in f.name.lower() for w in PORTFOLIO_KEYWORDS[key])]
    if not matches:
        raise ValueError(f"No {key} trade log found in {folder}. Files there: "
                         f"{[f.name for f in files] or 'none'}.")
    if len(matches) > 1:
        raise ValueError(f"More than one {key} trade log in {folder}: {[f.name for f in matches]}. "
                         "Keep one, or pass the full path.")
    return matches[0]


def _period_name(days):
    return {21: "1-month", 63: "3-month", 126: "6-month", 252: "1-year"}.get(days, f"{days}-day")


def _clean_numbers(x, digits=6):
    """numpy values -> plain Python floats and lists, rounded, so the result saves as JSON."""
    if isinstance(x, dict):
        return {k: _clean_numbers(v, digits) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean_numbers(v, digits) for v in x]
    if isinstance(x, np.ndarray):
        return _clean_numbers(x.tolist(), digits)
    if isinstance(x, (float, np.floating)):
        return round(float(x), digits)
    if isinstance(x, np.integer):
        return int(x)
    return x


def headline(scenario, horizon_days, metrics):
    """One plain sentence for the top of the dashboard."""
    return (f"In the {SCENARIO_LABELS.get(scenario, scenario)} scenario, 1 in 20 simulated "
            f"{_period_name(horizon_days)} periods lose more than {metrics['var_95']:.1%} of NAV, "
            f"and the worst 5% lose {metrics['es_95']:.1%} on average.")


def run_stress_test(trade_log, scenario="normal", horizon_days=None, n_sims=10_000, seed=42,
                    fx_to_cad=None, exclude_ids=(), proxy_map="data/proxy_map.csv",
                    price_cache="data/prices/prices.csv", as_of=None, downloader=None,
                    histogram_bins=50, drift="zero"):
    """Run one portfolio through one scenario and return the results as a dictionary.

    trade_log    : portfolio name ("long_short", "commodities", "global_macro") or a path to a log
    scenario     : "normal", "dotcom", "gfc" or "covid"
    horizon_days : trading days to simulate. Defaults to 21 (1 month) for every scenario.
    drift        : "zero" (default) assumes no expected return, the usual choice for VaR: the
                   result shows what volatility and correlation alone can do. "window" uses
                   the calibration window's average return, which projects a recent boom or
                   crash forward and can give extreme results for a stock that has run hard.
    n_sims, seed : number of simulated futures, and the random seed (same seed = same answer)
    fx_to_cad, exclude_ids, as_of : passed to load_trade_log
    proxy_map, price_cache, downloader : passed to get_holding_prices
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choose from {SCENARIOS}")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        holdings, report = load_trade_log(find_trade_log(trade_log), fx_to_cad=fx_to_cad,
                                          exclude_ids=set(exclude_ids), as_of=as_of)
    return run_holdings(holdings, scenario, portfolio=report.fund, as_of=report.as_of,
                        skipped_rows=report.skipped,
                        load_warnings=report.warnings + _messages(caught),
                        horizon_days=horizon_days, n_sims=n_sims, seed=seed, proxy_map=proxy_map,
                        price_cache=price_cache, downloader=downloader,
                        histogram_bins=histogram_bins, drift=drift)


def _messages(caught):
    """Warning texts worth showing. openpyxl's notes about Excel features it cannot read
    (conditional formatting, data validation) say nothing about the portfolio, so drop them."""
    return [str(w.message) for w in caught if "extension is not supported" not in str(w.message)]


def run_holdings(holdings, scenario="normal", portfolio="custom", portfolio_label=None, as_of=None,
                 skipped_rows=(), load_warnings=(), horizon_days=None, n_sims=10_000, seed=42,
                 proxy_map="data/proxy_map.csv", price_cache="data/prices/prices.csv",
                 downloader=None, histogram_bins=50, drift="zero"):
    """Run an already-loaded Holdings object through one scenario (see run_stress_test).

    This is how a holdings CSV (load_holdings) is stress tested: it has no trade log, so
    portfolio and portfolio_label name it, and as_of defaults to today.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choose from {SCENARIOS}")
    horizon = int(horizon_days or DEFAULT_HORIZON_DAYS[scenario])

    with warnings.catch_warnings(record=True) as caught:     # keep warnings for the dashboard
        warnings.simplefilter("always")
        prices, mapping = get_holding_prices(holdings, proxy_map_path=proxy_map,
                                             cache=price_cache, downloader=downloader)
        cal = calibrate_scenario(prices, scenario, drift=drift)
    run_warnings = list(load_warnings) + _messages(caught)

    paths = simulate(holdings.weights, cal.mu, cal.sigma, cal.corr,
                     days=horizon, n_sims=n_sims, seed=seed)
    metrics = risk_metrics(paths)
    bands = percentile_bands(paths)
    rc = risk_contribution(holdings.weights, cal.sigma, cal.corr)
    counts, edges = np.histogram(paths[:, -1], bins=histogram_bins)

    results = {
        "portfolio": portfolio,
        "portfolio_label": portfolio_label or PORTFOLIO_LABELS.get(portfolio, portfolio),
        "scenario": scenario,
        "scenario_label": SCENARIO_LABELS[scenario],
        "horizon_days": horizon,
        "drift": drift,
        "n_sims": n_sims,
        "seed": seed,
        "as_of": str(as_of or datetime.now().date()),
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "headline": headline(scenario, horizon, metrics),
        "calibration": {"start": cal.start, "end": cal.end, "n_obs": cal.n_obs},
        "exposure": {"positions": len(holdings.tickers), "gross": holdings.gross,
                     "net": holdings.net, "cash": holdings.cash},
        "metrics": metrics,
        "holdings": [
            {"ticker": t, "name": n, "sector": s, "weight": w, "price_ticker": mapping[t],
             "volatility": v, "risk_contribution": r}
            for t, n, s, w, v, r in zip(holdings.tickers, holdings.names, holdings.sectors,
                                        holdings.weights, cal.sigma, rc)
        ],
        "bands": {"percentiles": [5, 25, 50, 75, 95], "values": bands},
        "final_pnl_histogram": {"edges": edges, "counts": counts},
        "correlation": {"labels": holdings.tickers, "matrix": cal.corr},
        "skipped_rows": list(skipped_rows),
        "warnings": run_warnings,
    }
    return _clean_numbers(results)


def save_results(results, out_dir="results"):
    """Save to results/<portfolio>_<scenario>.json and return the path."""
    path = Path(out_dir) / f"{results['portfolio']}_{results['scenario']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return path


def _parse_fx(pairs):
    """["USD=1.409", "EUR=1.588"] -> {"USD": 1.409, "EUR": 1.588}"""
    out = {}
    for p in pairs or []:
        ccy, _, rate = p.partition("=")
        out[ccy.strip().upper()] = float(rate)
    return out or None


def main(argv=None, downloader=None):
    parser = argparse.ArgumentParser(description="Run a portfolio stress test and save the results.")
    parser.add_argument("trade_log", help="long_short, commodities, global_macro, or a path to a trade log")
    parser.add_argument("--scenario", default="normal", choices=SCENARIOS + ["all"])
    parser.add_argument("--horizon", type=int, help="trading days to simulate (default 21)")
    parser.add_argument("--drift", default="zero", choices=["zero", "window"],
                        help="zero (default): no expected return; window: use the window's average return")
    parser.add_argument("--sims", type=int, default=10_000, help="number of simulations (default 10000)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fx", nargs="*", metavar="CCY=RATE", help="CAD per unit, e.g. USD=1.409 EUR=1.588")
    parser.add_argument("--exclude", nargs="*", default=[], metavar="TRADE_ID", help="trade IDs to leave out")
    parser.add_argument("--proxy-map", default="data/proxy_map.csv")
    parser.add_argument("--price-cache", default="data/prices/prices.csv")
    parser.add_argument("--out", default="results", help="folder for the results files")
    args = parser.parse_args(argv)

    scenarios = SCENARIOS if args.scenario == "all" else [args.scenario]
    for s in scenarios:
        try:
            r = run_stress_test(args.trade_log, scenario=s, horizon_days=args.horizon, n_sims=args.sims,
                                seed=args.seed, fx_to_cad=_parse_fx(args.fx), exclude_ids=args.exclude,
                                drift=args.drift,
                                proxy_map=args.proxy_map, price_cache=args.price_cache,
                                downloader=downloader)
        except (ValueError, FileNotFoundError) as e:
            print(f"{s}: FAILED -> {e}\n")
            continue
        path = save_results(r, args.out)
        m = r["metrics"]
        print(f"{r['portfolio_label']} | {s} | {r['horizon_days']} days | "
              f"calibrated on {r['calibration']['n_obs']} days ({r['calibration']['start']} to {r['calibration']['end']})")
        print(f"  {r['headline']}")
        print(f"  VaR 95 {m['var_95']:.2%} | ES 95 {m['es_95']:.2%} | VaR 99 {m['var_99']:.2%} | "
              f"ES 99 {m['es_99']:.2%} | P(loss) {m['prob_loss']:.0%} | worst drawdown {m['worst_max_drawdown']:.2%}")
        top = sorted(r["holdings"], key=lambda h: -h["risk_contribution"])[:3]
        print("  Biggest risk:", ", ".join(f"{h['ticker']} {h['risk_contribution']:.0%}" for h in top))
        print(f"  Saved to {path} ({len(r['warnings'])} warnings, {len(r['skipped_rows'])} rows skipped)\n")


if __name__ == "__main__":
    main()