"""Turn historical prices into the inputs the simulation needs: mu, sigma and corr.

Prices are a DataFrame with dates as the index and one column per ticker
(adjusted closing prices). Each scenario is just a different window of dates,
so a crisis scenario uses the volatility and correlations seen in that crisis.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

import warnings
from dataclasses import dataclass

TRADING_DAYS = 252

# Crisis windows (peak to trough of the S&P 500). "normal" uses the most recent years of data.
SCENARIOS = {
    "dotcom": ("2000-03-10", "2002-10-09"),
    "gfc": ("2007-10-09", "2009-03-09"),
    "covid": ("2020-02-19", "2020-03-23"),
}


@dataclass
class Calibration:
    tickers: list
    mu: np.ndarray       # annualized drift (the "mu" used by simulate)
    sigma: np.ndarray    # annualized volatility
    corr: np.ndarray     # correlation matrix (shrunk, positive definite)
    n_obs: int           # number of daily returns used
    start: str
    end: str


def load_prices(path):
    """Read a price CSV (first column = dates) into a DataFrame sorted by date."""
    return pd.read_csv(path, index_col=0, parse_dates=True).sort_index()


def daily_log_returns(prices):
    """Daily log returns: ln(today's price / yesterday's price)."""
    return np.log(prices / prices.shift(1)).iloc[1:]


def _to_corr(cov):
    d = np.sqrt(np.diag(cov))
    corr = cov / np.outer(d, d)
    np.fill_diagonal(corr, 1.0)
    return (corr + corr.T) / 2


def calibrate(prices, start=None, end=None, drift="zero", shrink=True, min_obs=20):
    """Estimate mu, sigma and corr from prices inside [start, end].

    drift  : "zero" sets mu = 0. Annualizing a few weeks of crisis returns gives absurd
             drifts (a 34% fall in a month is not a -400% yearly drift), so stress scenarios
             take volatility and correlation from the window but no drift.
             "window" uses the window's own average return instead.
    shrink : Ledoit-Wolf shrinkage on the covariance. It keeps the correlation matrix valid
             when the window is short compared with the number of holdings.
    min_obs: minimum number of daily returns required.
    """
    window = prices.loc[start:end]
    missing = [t for t in window.columns if window[t].count() < min_obs + 1]
    if missing:
        raise ValueError(
            f"Not enough price history in this window for: {missing}. "
            "Map them to a proxy (an index or comparable ETF) before calibrating."
        )
        # Only days on which every holding has a price are used, so one holding that starts trading
    # part-way through the window shortens it for everyone. Say so, naming the holding.
    starts = window.apply(lambda col: col.first_valid_index())
    late = starts[starts > window.index[0] + pd.Timedelta(days=30)]
    if len(late):
        names = ", ".join(f"{t} (from {d.date()})" for t, d in late.items())
        warnings.warn(f"Window {window.index[0].date()} to {window.index[-1].date()} is shortened because "
                      f"these holdings start trading later: {names}. Give them a history proxy to use "
                      "the full window.")
    rets = daily_log_returns(window).dropna(how="any")
    if len(rets) < min_obs:
        raise ValueError(f"Only {len(rets)} overlapping daily returns in this window (need {min_obs}).")

    sigma_daily = rets.std(ddof=1).to_numpy()
    sigma = sigma_daily * np.sqrt(TRADING_DAYS)
    if shrink:
        corr = _to_corr(LedoitWolf().fit(rets.to_numpy()).covariance_)
    else:
        corr = rets.corr().to_numpy()
    if drift == "zero":
        mu = np.zeros(len(sigma))
    elif drift == "window":
        # simulate() uses (mu - 0.5 sigma^2) as the log drift, so add the 0.5 sigma^2 back
        mu = rets.mean().to_numpy() * TRADING_DAYS + 0.5 * sigma**2
    else:
        raise ValueError('drift must be "zero" or "window"')

    return Calibration(list(rets.columns), mu, sigma, corr, len(rets),
                       str(rets.index[0].date()), str(rets.index[-1].date()))


def calibrate_scenario(prices, scenario, normal_years=2, **kwargs):
    """Calibrate for a named scenario: "normal", "dotcom", "gfc" or "covid"."""
    if scenario == "normal":
        end = prices.index.max()
        start = end - pd.DateOffset(years=normal_years)
        return calibrate(prices, start, end, drift=kwargs.pop("drift", "window"), **kwargs)
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choose from normal, {', '.join(SCENARIOS)}")
    start, end = SCENARIOS[scenario]
    return calibrate(prices, start, end, **kwargs)