"""Read and check a portfolio holdings file.

Holdings CSV columns:
    ticker          required, e.g. MU or SU.PA
    weight_pct_nav  required, signed % of the portfolio's NAV (shorts negative), e.g. 8.31 or -3.4
    name, sector    optional, used for labels and charts

Weights are in percent in the file and returned as fractions of NAV (8.31 -> 0.0831).
Whatever is not invested is cash, so weights do not need to add up to 100.
"""
import csv
import re
from dataclasses import field
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = ["ticker", "weight_pct_nav"]


@dataclass
class Holdings:
    tickers: list
    names: list
    sectors: list
    weights: np.ndarray        # signed fractions of NAV, in the same order as tickers

    @property
    def gross(self):           # longs + shorts, as a fraction of NAV
        return float(np.abs(self.weights).sum())

    @property
    def net(self):             # longs - shorts
        return float(self.weights.sum())

    @property
    def cash(self):            # the part of NAV not invested
        return 1.0 - self.net


def holdings_path(data_dir, portfolio, snapshot):
    """Where a snapshot lives: <data_dir>/holdings/<portfolio>_<snapshot>.csv (e.g. long_short_2026-10.csv)."""
    return Path(data_dir) / "holdings" / f"{portfolio}_{snapshot}.csv"


def _read_csv(path):
    """Read every cell as text, keeping blank lines so row numbers match the file.

    Tries UTF-8 first (also handles Excel's "CSV UTF-8", which starts with a BOM), then
    falls back to cp1252, which is what Excel on Windows uses for plain "CSV (Comma delimited)".
    """
    kwargs = dict(dtype=str, skipinitialspace=True, skip_blank_lines=False)
    try:
        return pd.read_csv(path, encoding="utf-8", **kwargs)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp1252", **kwargs)


def load_holdings(path, max_gross_pct=None):
    """Load a holdings CSV, check it, and return a Holdings object.

    Raises ValueError with a plain-language message for problems that would give wrong
    results (missing columns, blank or duplicate tickers, missing or non-numeric weights).
    max_gross_pct : if given, raise when total long + short exposure exceeds it (e.g. 150).
    """
    df = _read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    missing_cols = [c for c in REQUIRED if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required column(s): {missing_cols}. Found: {list(df.columns)}")

    # Drop rows with nothing in them: blank lines, and the ",,," rows Excel leaves at the end.
    # The index is not reset, so it still points at the original line in the file.
    blank = df.apply(lambda c: c.fillna("").str.strip()).eq("").all(axis=1)
    df = df[~blank]
    if df.empty:
        raise ValueError("The holdings file has no rows")

    row = df.index + 2                                   # +2: header is line 1, first data row is line 2
    df["ticker"] = df["ticker"].fillna("").str.strip().str.upper()
    for col in ("name", "sector"):
        df[col] = df[col].fillna("").str.strip() if col in df.columns else ""

    if (df["ticker"] == "").any():
        raise ValueError(f"Blank ticker on line(s): {list(row[df['ticker'] == ''])}")
    dups = sorted(df.loc[df["ticker"].duplicated(keep=False), "ticker"].unique())
    if dups:
        raise ValueError(f"Duplicate ticker(s): {dups}. Combine them into one row.")

    w = pd.to_numeric(df["weight_pct_nav"].str.replace("%", "", regex=False), errors="coerce")
    bad = w.isna() | ~np.isfinite(w)
    if bad.any():
        lines = [f"{t} (line {r})" for t, r in zip(df.loc[bad, "ticker"], row[bad])]
        raise ValueError(f"Missing or non-numeric weight for: {lines}")
    if (w.abs() > 100).any():
        big = df.loc[w.abs() > 100, "ticker"].tolist()
        raise ValueError(f"Position(s) larger than 100% of NAV: {big}. Check the units (percent, not basis points).")

    keep = w != 0                                        # a zero weight carries no risk, so drop it
    df, w = df[keep], w[keep]
    if df.empty:
        raise ValueError("All weights are zero")

    gross = w.abs().sum()
    if gross < 5:
        warnings.warn(f"Total exposure is only {gross:.2f}% of NAV. Are weights fractions (0.083) "
                      "instead of percent (8.3)?")
    if max_gross_pct is not None and gross > max_gross_pct:
        raise ValueError(f"Gross exposure is {gross:.1f}% of NAV, above the limit of {max_gross_pct}%.")

    return Holdings(df["ticker"].tolist(), df["name"].tolist(), df["sector"].tolist(),
                    (w / 100).to_numpy(dtype=float))


def check_prices_cover(holdings, prices):
    """Raise if any holding has no price column (it needs a proxy or a data fix)."""
    absent = [t for t in holdings.tickers if t not in prices.columns]
    if absent:
        raise ValueError(f"No price history for: {absent}. Download them or map them to a proxy.")
    
# ---------------------------------------------------------------------------
# Trade logs
# ---------------------------------------------------------------------------
# Each fund's log has its own column names. "marker" is a column only that fund's log has,
# which is how the format is detected. "currency" says what the notional / % of NAV is in:
#   "local" = the stock's own currency (worked out from the ticker suffix)
#   "USD"   = everything in US dollars (exchange-traded futures)
#   "CAD"   = already converted to CAD in the log
TRADE_LOG_FORMATS = {
    "long_short": {
        "label": "Long/short equity",
        "marker": "Leg",
        "id": "Trade ID(s)", "direction": "Leg", "ticker": "Ticker", "name": "Company Name",
        "pct": "% of NAV", "notional": "Notional Size ($)",
        "price": "Net Entry Price", "qty": ["Shares / Units"],
        "sector_default": "", "currency": "local",
    },
    "commodities": {
        "label": "Commodities",
        "marker": "Contract / Ticker",
        "id": "Trade ID", "direction": "Direction", "ticker": "Contract / Ticker", "name": "Commodity",
        "pct": "Notional (% of NAV)", "notional": "Notional Size ($)",
        "price": "Entry Price", "qty": ["Contract Size (units)", "Contracts"],
        "structure": "Structure", "expiry": "Roll / Expiry Date",
        "sector_default": "Commodities", "currency": "USD",
    },
    "global_macro": {
        "label": "Global macro",
        "marker": "Instrument / Ticker",
        "id": "Trade ID", "direction": "Direction", "ticker": "Instrument / Ticker",
        "name": "Instrument / Ticker", "sector": "Asset Class",
        "pct": "% of NAV", "notional": "Notional Size ($)",
        "structure": "Structure",
        "sector_default": "", "currency": "CAD",
    },
}

# Ticker suffix -> currency, for long/short names that do not trade in USD
SUFFIX_CURRENCY = {".TO": "CAD", ".V": "CAD", ".NE": "CAD", ".PA": "EUR", ".DE": "EUR",
                   ".AS": "EUR", ".MI": "EUR", ".MC": "EUR", ".L": "GBP", ".SW": "CHF"}

_FRACTIONS = {"½": ".5", "¼": ".25", "¾": ".75", "⅛": ".125", "⅜": ".375", "⅝": ".625", "⅞": ".875"}
_OPTION = re.compile(r"\b(call|put|option)s?\b", re.IGNORECASE)
_SPREAD = re.compile(r"spread|pair", re.IGNORECASE)


@dataclass
class LoadReport:
    """What happened to each row of a trade log. Show this to the analysts."""
    fund: str
    as_of: str
    nav: float = None
    status_counts: dict = field(default_factory=dict)
    included: list = field(default_factory=list)     # {"ticker", "trade_ids", "weight_pct"}
    skipped: list = field(default_factory=list)      # {"trade_id", "ticker", "line", "reason"}
    warnings: list = field(default_factory=list)

    def summary(self):
        label = TRADE_LOG_FORMATS[self.fund]["label"]
        counts = ", ".join(f"{n} {s.lower()}" for s, n in self.status_counts.items()) or "none"
        lines = [f"{label} trade log, as of {self.as_of}",
                 f"Trades logged: {counts}",
                 f"Positions loaded: {len(self.included)}"]
        if self.skipped:
            lines.append(f"Rows skipped: {len(self.skipped)}")
            for s in self.skipped:
                who = " ".join(str(x) for x in (s["trade_id"], s["ticker"]) if x) or "(unnamed row)"
                lines.append(f"  line {s['line']}: {who}: {s['reason']}")
        if self.warnings:
            lines.append("Warnings:")
            lines += [f"  {w}" for w in self.warnings]
        return "\n".join(lines)


def _clean(v):
    """Turn blank-looking cells (None, NaN, spaces, non-breaking spaces) into None."""
    if v is None:
        return None
    try:
        if pd.isna(v):                               # NaN, NaT, pd.NA
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(v, str):
        s = " ".join(v.replace("\xa0", " ").split())
        return s or None
    return v


def _num(v):
    """A cell as a float, or None. Accepts '8.3%', '$1,200' and similar."""
    v = _clean(v)
    if v is None or isinstance(v, (pd.Timestamp,)):
        return None
    if isinstance(v, str):
        v = v.replace(",", "").replace("$", "").replace("%", "").strip()
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def _normalize_ticker(t):
    """Upper-case, single spaces, and bond coupons like '6 ½' written as '6.5'."""
    t = str(t)
    for sym, dec in _FRACTIONS.items():
        t = re.sub(rf"(\d+)\s*{sym}", lambda m: m.group(1) + dec, t)
        t = t.replace(sym, "0" + dec)
    return " ".join(t.split()).upper()


def _is_excel(path):
    return Path(path).suffix.lower() in (".xlsx", ".xlsm", ".xls")


def _read_sheet(path, sheet):
    if _is_excel(path):
        return pd.read_excel(path, sheet_name=sheet, header=None, dtype=object)
    # csv module, because an export has a one-cell title line above the header
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        rows = list(csv.reader(f))
    width = max((len(r) for r in rows), default=0)
    return pd.DataFrame([r + [None] * (width - len(r)) for r in rows], dtype=object)


def _find_header(raw):
    """Index of the header row: the first row with 'Status' and one fund's marker column."""
    markers = {f["marker"] for f in TRADE_LOG_FORMATS.values()}
    for i in range(min(len(raw), 30)):
        vals = {_clean(v) for v in raw.iloc[i]}
        if "Status" in vals and vals & markers:
            return i
    raise ValueError("Could not find the header row. Expected a row with 'Status' and "
                     "'Leg', 'Contract / Ticker' or 'Instrument / Ticker'.")


def _detect_fund(columns):
    for name, fmt in TRADE_LOG_FORMATS.items():
        if fmt["marker"] in columns:
            return name
    raise ValueError(f"Not a recognised trade log. Columns found: {columns}")


def read_fund_parameters(path):
    """The 'Fund Parameters' sheet as {label: value}. Empty for CSV files."""
    if not _is_excel(path):
        return {}
    with pd.ExcelFile(path) as book:                 # closed afterwards, so Excel can save the file
        if "Fund Parameters" not in book.sheet_names:
            return {}
        raw = pd.read_excel(book, sheet_name="Fund Parameters", header=None, dtype=object)
    out = {}
    for _, r in raw.iterrows():
        if len(r) >= 2 and isinstance(_clean(r.iloc[0]), str) and _clean(r.iloc[1]) is not None:
            out[_clean(r.iloc[0])] = _clean(r.iloc[1])
    return out


def _param(params, starts_with):
    for k, v in params.items():
        if k.lower().startswith(starts_with.lower()):
            return _num(v)
    return None


def _currency(ticker, fmt):
    if fmt["currency"] != "local":
        return fmt["currency"]
    for suffix, ccy in SUFFIX_CURRENCY.items():
        if ticker.endswith(suffix):
            return ccy
    return "USD"


def _size(row, fmt, nav):
    """Unsigned size as a fraction of NAV, and how it was found."""
    pct = _num(row.get(fmt["pct"]))
    if pct:
        return abs(pct), "pct"
    notional = _num(row.get(fmt["notional"]))
    if notional and nav:
        return abs(notional) / nav, "notional ÷ NAV"
    parts = [_num(row.get(c)) for c in [fmt.get("price")] + fmt.get("qty", []) if c]
    if fmt.get("price") and parts and all(parts) and nav:
        return abs(float(np.prod(parts))) / nav, "price × quantity ÷ NAV"
    return None, None


def load_trade_log(path, fund=None, nav=None, as_of=None, fx_to_cad=None, exclude_ids=(),
                   max_single_pct=50):
    """Read a trade log and return (Holdings, LoadReport) for the open positions.

    path        : the fund's .xlsx trade log, or a CSV export of its "Trade Log" sheet
    fund        : "long_short", "commodities" or "global_macro". Detected from the columns if omitted.
    nav         : fund NAV in CAD. Read from the "Fund Parameters" sheet if omitted (needed for CSVs
                  only when a row has no % of NAV and its size has to be worked out).
    as_of       : snapshot date, used to flag futures past their roll date. Defaults to today.
    fx_to_cad   : e.g. {"USD": 1.409, "EUR": 1.588}. Converts sizes the log keeps in a foreign
                  currency, so every weight is a fraction of the CAD NAV.
    exclude_ids : trade IDs to leave out (for example template example rows).
    max_single_pct : a single trade bigger than this % of NAV is skipped as a likely units
                  mistake. Every fund's own limit is far below 50%, so this only catches errors.

    Only rows with Status "Open" are used. Open rows the engine cannot use are skipped and
    listed in the report with a reason, so one bad row never stops the whole portfolio:
    options, spread / pairs trades, rows with no Trade ID, ticker, direction or size, and
    single trades over max_single_pct of NAV (almost always a units mistake). Open trades in the
    same ticker are added together into one position.
    """
    raw = _read_sheet(path, "Trade Log")
    hdr = _find_header(raw)
    columns = [_clean(c) for c in raw.iloc[hdr]]
    fund = fund or _detect_fund(columns)
    if fund not in TRADE_LOG_FORMATS:
        raise ValueError(f"fund must be one of {list(TRADE_LOG_FORMATS)}")
    fmt = TRADE_LOG_FORMATS[fund]

    needed = ["Status", fmt["id"], fmt["direction"], fmt["ticker"]]
    missing = [c for c in needed if c not in columns]
    if missing:
        raise ValueError(f"The {fmt['label']} log is missing column(s): {missing}")

    df = raw.iloc[hdr + 1:].copy()
    df.columns = [c if c else f"_blank{i}" for i, c in enumerate(columns)]
    df = df.loc[:, ~df.columns.duplicated()]

    params = read_fund_parameters(path)
    nav = nav or _param(params, "Fund NAV")
    max_pos = _param(params, "Max position")
    as_of = pd.Timestamp(as_of or pd.Timestamp.today()).normalize()
    rep = LoadReport(fund=fund, as_of=str(as_of.date()), nav=nav)
    unconverted = set()
    positions = {}                                   # ticker -> dict

    size_cols = [fmt["pct"], fmt["notional"]]
    for i, series in df.iterrows():
        line = i + 1                                 # spreadsheet line number
        r = {k: _clean(v) for k, v in series.items()}
        tid, status = r.get(fmt["id"]), r.get("Status")
        ticker, direction = r.get(fmt["ticker"]), r.get(fmt["direction"])
        if all(r.get(c) is None for c in ["Status", fmt["ticker"], fmt["direction"], *size_cols]):
            continue                                 # empty or notes-only row

        def skip(reason):
            rep.skipped.append({"trade_id": tid, "ticker": ticker, "line": line, "reason": reason})

        if status is None:
            skip("no Status, so it is not clear whether this trade is on")
            continue
        status = str(status).title()
        rep.status_counts[status] = rep.status_counts.get(status, 0) + 1
        if status != "Open":
            continue
        if tid is None:
            skip("no Trade ID")
            continue
        if tid in exclude_ids:
            skip("excluded on request")
            continue
        if ticker is None:
            skip("no ticker or instrument")
            continue
        direction = str(direction or "").title()
        if direction not in ("Long", "Short"):
            skip(f"direction is {r.get(fmt['direction'])!r}, expected Long or Short")
            continue
        text = " ".join(str(r.get(c) or "") for c in (fmt["ticker"], fmt["name"], fmt.get("structure")) if c)
        if _OPTION.search(text):
            skip("option: the engine simulates the underlying, so an option needs a "
                 "delta-adjusted size before it can be included")
            continue
        if fmt.get("structure") and _SPREAD.search(str(r.get(fmt["structure"]) or "")):
            skip("spread / pairs trade: log each leg on its own row (with its own size) to include it")
            continue

        size, how = _size(r, fmt, nav)
        if size is None:
            skip("no size: % of NAV and notional are blank")
            continue
        if how != "pct":
            rep.warnings.append(f"{tid} {ticker}: % of NAV was blank, so it was worked out from {how}.")
        if size > max_single_pct / 100:
            skip(f"{size * 100:.0f}% of NAV in a single position, which is almost always a units "
                 "mistake (check quantity and face value)")
            continue

        ticker = _normalize_ticker(ticker)
        ccy = _currency(ticker, fmt)
        if ccy != "CAD":
            if fx_to_cad and ccy in fx_to_cad:
                size *= float(fx_to_cad[ccy])
            else:
                unconverted.add(ccy)

        expiry_col = fmt.get("expiry")
        if expiry_col and r.get(expiry_col) is not None:
            expiry = pd.to_datetime(r.get(expiry_col), errors="coerce")
            if pd.notna(expiry) and expiry < as_of:
                rep.warnings.append(f"{tid} {ticker}: roll / expiry date {expiry.date()} has passed. "
                                    "Roll it or close it in the log.")

        weight = size if direction == "Long" else -size
        p = positions.setdefault(ticker, {
            "name": str(r.get(fmt["name"]) or ""),
            "sector": str(r.get(fmt.get("sector")) or fmt["sector_default"]) if fmt.get("sector")
                      else fmt["sector_default"],
            "weight": 0.0, "trade_ids": []})
        p["weight"] += weight
        p["trade_ids"].append(str(tid))

    if unconverted:
        rep.warnings.append(f"Sizes in {sorted(unconverted)} were divided by a CAD NAV without "
                            "conversion. Pass fx_to_cad={...} to convert them.")

    tickers, names, sectors, weights = [], [], [], []
    for t, p in positions.items():
        if len(p["trade_ids"]) > 1:
            rep.warnings.append(f"{t} is in {len(p['trade_ids'])} open trades "
                                f"({', '.join(p['trade_ids'])}); their sizes were added together.")
        if abs(p["weight"]) < 1e-12:
            rep.warnings.append(f"{t}: the open trades net to zero, so it was left out.")
            continue
        if max_pos and abs(p["weight"]) > max_pos:
            rep.warnings.append(f"{t} is {abs(p['weight']) * 100:.1f}% of NAV, above the fund's "
                                f"max position size of {max_pos * 100:.0f}%.")
        tickers.append(t)
        names.append(p["name"])
        sectors.append(p["sector"])
        weights.append(p["weight"])
        rep.included.append({"ticker": t, "trade_ids": p["trade_ids"],
                             "weight_pct": round(p["weight"] * 100, 4)})

    if not tickers:
        raise ValueError("No usable open positions in the trade log.\n" + rep.summary())
    return Holdings(tickers, names, sectors, np.array(weights, dtype=float)), rep