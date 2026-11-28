import numpy as np
import pytest

from src.simulation import simulate

CORR2 = np.array([[1.0, 0.5], [0.5, 1.0]])


def test_zero_vol_equals_pure_drift():
    w, mu = np.array([0.6, 0.4]), np.array([0.10, 0.05])
    paths = simulate(w, mu, np.zeros(2), CORR2, days=252, n_sims=5)
    expected = (w * (np.exp(mu) - 1)).sum()
    assert np.allclose(paths[:, -1], expected)


def test_short_position_gains_when_asset_falls():
    paths = simulate([-0.1], [-0.30], [0.0], [[1.0]], days=252, n_sims=3)
    assert (paths[:, -1] > 0).all()


def test_zero_weights_give_zero_pnl():
    paths = simulate([0.0, 0.0], [0.1, 0.1], [0.2, 0.2], CORR2, days=50, n_sims=100)
    assert np.allclose(paths, 0)


def test_same_seed_same_result():
    a = simulate([0.5, -0.2], [0.05, 0.05], [0.2, 0.3], CORR2, n_sims=200, seed=1)
    b = simulate([0.5, -0.2], [0.05, 0.05], [0.2, 0.3], CORR2, n_sims=200, seed=1)
    assert np.array_equal(a, b)


def test_batch_size_does_not_change_results():
    args = ([0.5, -0.2], [0.05, 0.05], [0.2, 0.3], CORR2)
    a = simulate(*args, days=30, n_sims=500, seed=3, batch_size=500)
    b = simulate(*args, days=30, n_sims=500, seed=3, batch_size=70)
    assert np.allclose(a, b)


def test_paths_start_at_zero_and_shape():
    paths = simulate([0.5, 0.5], [0.0, 0.0], [0.2, 0.2], CORR2, days=10, n_sims=7)
    assert paths.shape == (7, 11) and (paths[:, 0] == 0).all()


def test_simulated_volatility_matches_input():
    # one asset, weight 1, no drift: the std of the 1-year log return should be sigma
    paths = simulate([1.0], [0.0], [0.20], [[1.0]], days=252, n_sims=20_000)
    log_final = np.log(1 + paths[:, -1])
    assert abs(log_final.std() - 0.20) < 0.01


def test_simulated_correlation_matches_input():
    # two unit-weight assets: compare each asset's simulated 1-year log return
    n = 20_000
    p1 = simulate([1.0, 0.0], [0.0, 0.0], [0.2, 0.2], CORR2, days=252, n_sims=n, seed=5)[:, -1]
    p2 = simulate([0.0, 1.0], [0.0, 0.0], [0.2, 0.2], CORR2, days=252, n_sims=n, seed=5)[:, -1]
    assert abs(np.corrcoef(np.log(1 + p1), np.log(1 + p2))[0, 1] - 0.5) < 0.03


def test_bad_inputs_raise_clear_errors():
    with pytest.raises(ValueError):
        simulate([0.5, 0.5], [0.1], [0.2, 0.2], CORR2)                      # wrong length
    with pytest.raises(ValueError):
        simulate([0.5, 0.5], [0.1, 0.1], [0.2, -0.2], CORR2)                # negative vol
    with pytest.raises(ValueError):
        simulate([0.5, 0.5], [0.1, 0.1], [0.2, 0.2], [[1, 2], [2, 1]])      # not positive definite