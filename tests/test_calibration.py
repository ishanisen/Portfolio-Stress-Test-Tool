import numpy as np
import pandas as pd
import pytest

from src.calibration import calibrate, calibrate_scenario
from src.simulation import simulate


def make_prices(n_days=5000, sigma=(0.20, 0.30), rho=0.6, seed=0, start="2000-01-03"):
    """Synthetic daily prices with known volatility and correlation."""
    rng = np.random.default_rng(seed)
    corr = np.array([[1, rho], [rho, 1]])
    z = rng.standard_normal((n_days, 2)) @ np.linalg.cholesky(corr).T
    rets = np.array(sigma) * np.sqrt(1 / 252) * z
    idx = pd.bdate_range(start, periods=n_days)
    return pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)), index=idx, columns=["AAA", "BBB"])


def test_recovers_volatility_and_correlation():
    cal = calibrate(make_prices(), shrink=False)
    assert np.allclose(cal.sigma, [0.20, 0.30], atol=0.01)
    assert abs(cal.corr[0, 1] - 0.6) < 0.03


def test_zero_drift_option():
    assert (calibrate(make_prices()).mu == 0).all()


def test_window_drift_with_known_growth():
    idx = pd.bdate_range("2020-01-01", periods=300)
    prices = pd.DataFrame({"AAA": 100 * np.exp(0.10 * np.arange(300) / 252)}, index=idx)
    prices["BBB"] = prices["AAA"]
    cal = calibrate(prices, drift="window", shrink=False)
    assert np.allclose(cal.mu, 0.10, atol=1e-6) and np.allclose(cal.sigma, 0, atol=1e-9)


def test_date_window_is_respected():
    calm = make_prices(n_days=500)
    rng = np.random.default_rng(5)
    wild_rets = 0.80 * np.sqrt(1 / 252) * rng.standard_normal((500, 2))
    wild_idx = pd.bdate_range(calm.index[-1] + pd.offsets.BDay(1), periods=500)
    wild = pd.DataFrame(calm.iloc[-1].to_numpy() * np.exp(np.cumsum(wild_rets, axis=0)),
                        index=wild_idx, columns=calm.columns)
    both = pd.concat([calm, wild])
    cal = calibrate(both, start=wild.index[0], end=wild.index[-1], shrink=False)
    assert (cal.sigma > 0.6).all()


def test_missing_history_raises_and_names_the_ticker():
    prices = make_prices(n_days=300)
    prices.loc[prices.index[:290], "BBB"] = np.nan        # BBB only has 10 days of data
    with pytest.raises(ValueError, match="BBB"):
        calibrate(prices)


def test_short_window_many_assets_still_gives_valid_matrix():
    rng = np.random.default_rng(2)
    idx = pd.bdate_range("2020-02-19", periods=25)
    prices = pd.DataFrame(100 * np.exp(np.cumsum(0.02 * rng.standard_normal((25, 15)), axis=0)),
                          index=idx, columns=[f"T{i}" for i in range(15)])
    cal = calibrate(prices, min_obs=20)                    # 24 returns, 15 assets
    np.linalg.cholesky(cal.corr)                           # must not raise
    assert np.allclose(cal.corr, cal.corr.T) and np.allclose(np.diag(cal.corr), 1)


def test_unknown_scenario_raises():
    with pytest.raises(ValueError):
        calibrate_scenario(make_prices(), "nonsense")


def test_normal_scenario_uses_recent_years_and_feeds_simulate():
    prices = make_prices(n_days=2000)
    cal = calibrate_scenario(prices, "normal")
    assert cal.n_obs <= 2 * 262
    paths = simulate([0.5, -0.2], cal.mu, cal.sigma, cal.corr, days=20, n_sims=50)
    assert paths.shape == (50, 21)

def test_warns_when_a_late_starting_holding_shortens_the_window():
    prices = make_prices(n_days=600)
    prices.loc[prices.index[:500], "BBB"] = np.nan          # BBB starts trading 500 days in
    with pytest.warns(UserWarning, match="BBB"):
        cal = calibrate(prices)
    assert cal.n_obs < 100