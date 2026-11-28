from src.simulation import simulate

paths = simulate(
    weights=[0.10, -0.05],
    mu=[0.08, 0.08],
    sigma=[0.20, 0.30],
    corr=[[1.0, 0.5], [0.5, 1.0]],
    days=252, n_sims=10_000,
)
print(paths.shape)         # (10000, 253)
print(paths[:, -1].min())  # worst final P&L, as a fraction of NAV