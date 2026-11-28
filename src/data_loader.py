"""Read and check a portfolio holdings file.

Holdings CSV columns:
    ticker          required, e.g. MU or SU.PA
    weight_pct_nav  required, signed % of the portfolio's NAV (shorts negative), e.g. 8.31 or -3.4
    name, sector    optional, used for labels and charts

Weights are in percent in the file and returned as fractions of NAV (8.31 -> 0.0831).
Whatever is not invested is cash, so weights do not need to add up to 100.
"""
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