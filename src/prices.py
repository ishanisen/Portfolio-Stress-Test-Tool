"""Get price history for a portfolio's holdings, ready for calibration.

The trade logs hold things yfinance cannot price under their own names: futures contracts
(GCZ6), FX pairs (GBP/CAD) and bonds (SNOW 0 10/15/31). This module decides which yfinance
ticker stands in for each holding, downloads prices once and saves them, and returns a
price table with one column per holding.

How each holding gets its price ticker, first match wins:
    1. a row in the proxy map file (data/proxy_map.csv: holding, price_ticker, note)
    2. a futures contract code such as GCZ6 -> the continuous front month, GC=F
    3. an FX pair such as GBP/CAD -> GBPCAD=X
    4. a bond (sector Credit, Govt Bond, Rates, ...) -> no guess: it needs a proxy map row
    5. anything else is a stock, and its own ticker is used

History proxies: a holding that was not trading during a crisis window (Moderna in 2008) can
borrow the daily moves of something similar that was (a health care ETF) for the dates before
its own history starts. Put the stand-in in the proxy map's optional history_proxy column.
The holding's own prices are always used for every day it actually traded.
"""
import re
import warnings
from pathlib import Path

import pandas as pd

FUTURES_ROOTS = {
    "GC": "GC=F", "SI": "SI=F", "HG": "HG=F", "PL": "PL=F", "PA": "PA=F",      # metals
    "CL": "CL=F", "BZ": "BZ=F", "NG": "NG=F", "HO": "HO=F", "RB": "RB=F",      # energy
    "ZC": "ZC=F", "ZS": "ZS=F", "ZW": "ZW=F",                                  # grains
    "KC": "KC=F", "SB": "SB=F", "CC": "CC=F", "CT": "CT=F",                    # softs
    "LE": "LE=F", "HE": "HE=F",                                                # livestock
}
BOND_SECTORS = {"credit", "govt bond", "government bond", "rates", "corporate loans", "fixed income"}

_FUTURES = re.compile(r"^([A-Z]{1,3}?)[FGHJKMNQUVXZ]\d{1,2}$")       # root + month letter + year
_FX = re.compile(r"^([A-Z]{3})/([A-Z]{3})$")


def load_proxy_map(path):
    """{holding: price_ticker} from the proxy map CSV. Missing file or blank rows -> ignored."""
    path = Path(path)
    if not path.exists():
        return {}
    df = pd.read_csv(path, dtype=str).fillna("")
    df.columns = [c.strip().lower() for c in df.columns]
    return {h.strip().upper(): p.strip() for h, p in zip(df["holding"], df["price_ticker"]) if h.strip() and p.strip()}


def load_history_proxies(path):
    """{holding: history_proxy} from the proxy map's optional history_proxy column."""
    path = Path(path)
    if not path.exists():
        return {}
    df = pd.read_csv(path, dtype=str).fillna("")
    df.columns = [c.strip().lower() for c in df.columns]
    if "history_proxy" not in df.columns:
        return {}
    return {h.strip().upper(): p.strip() for h, p in zip(df["holding"], df["history_proxy"])
            if h.strip() and p.strip()}


def backfill_history(series, proxy):
    """Extend a price series back in time using the proxy's daily moves.

    Before the series' first price, each day's value is the first real price scaled by how
    far the proxy moved: real_first * proxy[day] / proxy[first day]. Real prices are untouched.
    """
    first = series.first_valid_index()
    if first is None:
        return series
    ref = proxy.loc[:first].dropna()
    if ref.empty:
        return series
    out = series.copy()
    before = (out.index < first) & proxy.notna().to_numpy()
    out[before] = series[first] * proxy[before] / ref.iloc[-1]
    return out


def _rule(ticker, sector, proxy_map):
    """(price_ticker or None, how it was chosen)."""
    if ticker in proxy_map:
        return proxy_map[ticker], "proxy map"
    m = _FUTURES.match(ticker)
    if m and m.group(1) in FUTURES_ROOTS:
        return FUTURES_ROOTS[m.group(1)], "futures front month"
    m = _FX.match(ticker)
    if m:
        return f"{m.group(1)}{m.group(2)}=X", "FX pair"
    if str(sector).strip().lower() in BOND_SECTORS:
        return None, "NEEDS A PROXY (bond: no yfinance price)"
    return ticker, "stock"


def resolve_price_tickers(holdings, proxy_map=None):
    """{holding ticker: yfinance ticker} for every holding. Raises, naming any that have none."""
    proxy_map = proxy_map or {}
    out, missing = {}, []
    for t, s in zip(holdings.tickers, holdings.sectors):
        price_ticker, _ = _rule(t, s, proxy_map)
        if price_ticker is None:
            missing.append(t)
        else:
            out[t] = price_ticker
    if missing:
        raise ValueError(f"No price ticker for {len(missing)} holding(s): {missing}. Add them to the "
                         "proxy map (write_proxy_template creates the file with these rows ready to fill in).")
    return out


def proxy_rows(holdings, proxy_map_path, proxy_map=None):
    """One row per holding: holding, price_ticker, history_proxy and note (how the price
    ticker was chosen, or "NEEDS A PROXY ..."). Reads the proxy map but never writes it."""
    existing = load_proxy_map(proxy_map_path) if proxy_map is None else proxy_map
    history = load_history_proxies(proxy_map_path)
    rows = []
    for t, s in zip(holdings.tickers, holdings.sectors):
        price_ticker, how = _rule(t, s, existing)
        rows.append({"holding": t, "price_ticker": price_ticker or "",
                     "history_proxy": history.get(t, ""), "note": how})
    return rows


def auto_price_ticker(ticker, sector):
    """The price ticker the built-in rules give a holding, ignoring the proxy map (or None)."""
    return _rule(ticker, sector, {})[0]


def write_proxy_template(holdings, path, proxy_map=None):
    """Write the proxy map CSV listing every holding and how its price ticker is chosen.

    Rows already in the file keep their price_ticker. Holdings that still need one get a blank
    price_ticker and the note "NEEDS A PROXY". Returns how many still need filling in.
    """
    path = Path(path)
    rows = proxy_rows(holdings, path, proxy_map)
    if path.exists():                                # keep rows for holdings not in this portfolio
        old = pd.read_csv(path, dtype=str).fillna("")
        old.columns = [c.strip().lower() for c in old.columns]
        rows += [r for r in old.to_dict("records") if r["holding"].upper() not in set(holdings.tickers)]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["holding", "price_ticker", "history_proxy", "note"]).to_csv(path, index=False)
    return sum(r["price_ticker"] == "" for r in rows)


def _yfinance_download(tickers, start, end):
    import tempfile
    import yfinance as yf                            # imported here so tests never need the network
    # yfinance keeps a small cache database. Inside a OneDrive folder, and with several downloads
    # at once, Windows can lock it ("database is locked"), so keep it in the temp folder and
    # download one ticker at a time.
    yf.set_tz_cache_location(str(Path(tempfile.gettempdir()) / "yfinance-cache"))
    data = yf.download(list(tickers), start=start, end=end, auto_adjust=True, progress=False,
                       threads=False)["Close"]
    if isinstance(data, pd.Series):
        data = data.to_frame(tickers[0])
    return data


def download_prices(tickers, start="1999-01-01", end=None, cache=None, downloader=None):
    """Adjusted daily closes, one column per ticker.

    cache      : a CSV path. Prices already saved there are reused, only missing tickers are
                 downloaded, and the file is updated. Delete it to force a fresh download.
    downloader : function(tickers, start, end) -> DataFrame. Defaults to yfinance; tests pass a fake.
    """
    tickers = list(dict.fromkeys(tickers))
    downloader = downloader or _yfinance_download
    saved = pd.DataFrame()
    if cache and Path(cache).exists():
        saved = pd.read_csv(cache, index_col=0, parse_dates=True)
    # a ticker saved with no prices (a failed download) counts as missing, so it is tried again
    need = [t for t in tickers if t not in saved.columns or saved[t].count() == 0]
    if need:
        new = downloader(need, start, end).dropna(axis=1, how="all")   # never save an empty column
        saved = saved.drop(columns=[t for t in need if t in saved.columns])
        saved = new if saved.empty else saved.join(new, how="outer")
        if cache:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            saved.sort_index().to_csv(cache)
    prices = saved.reindex(columns=tickers).sort_index()
    empty = [t for t in tickers if prices[t].count() == 0]
    if empty:
        raise ValueError(f"No prices came back for: {empty}. Check the ticker on finance.yahoo.com, "
                         "or map the holding to a different proxy.")
    return prices


def prices_for_holdings(holdings, prices, mapping):
    """Price table with one column per holding (named by holding), in the holdings' order.

    Holdings that share a proxy get identical columns, so calibration sees them as perfectly
    correlated. That is fine with shrink=True (the default), which keeps the matrix valid.
    """
    shared = pd.Series(mapping).value_counts()
    for proxy, n in shared[shared > 1].items():
        users = [h for h, p in mapping.items() if p == proxy]
        warnings.warn(f"{n} holdings use the same price ticker {proxy}: {users}. They will move "
                      "together exactly in the simulation.")
    out = pd.DataFrame({h: prices[mapping[h]] for h in holdings.tickers}, index=prices.index)
    return out


def get_holding_prices(holdings, proxy_map_path="data/proxy_map.csv",
                       cache="data/prices/prices.csv", start="1999-01-01", downloader=None):
    """Everything in one call: resolve tickers, download (or reuse) prices, one column per holding.

    Holdings with a history_proxy in the proxy map are extended back in time with it, and a
    warning says which ones, from what date, so the methodology stays visible.
    """
    mapping = resolve_price_tickers(holdings, load_proxy_map(proxy_map_path))
    history = {h: p for h, p in load_history_proxies(proxy_map_path).items() if h in mapping}
    tickers = sorted(set(mapping.values()) | set(history.values()))
    prices = download_prices(tickers, start=start, cache=cache, downloader=downloader)
    out = prices_for_holdings(holdings, prices, mapping)
    for h, proxy in history.items():
        first = out[h].first_valid_index()
        out[h] = backfill_history(out[h], prices[proxy])
        if first is not None and out[h].first_valid_index() < first:
            warnings.warn(f"{h}: before {first.date()} its prices follow {proxy} (history proxy).")
    return out, mapping