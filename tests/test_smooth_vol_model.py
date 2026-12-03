import numpy as np

from src import smooth_vol_model as svm


def test_ou_grid_sigma_positive_and_finite():
    rng = np.random.default_rng(1)
    grid = svm.simulate_ou_grid(20, 0.0, 1.0, 500, kappa=5.0, nu=0.3, sigma0=0.2, rng=rng)
    assert np.all(grid["sigma"] > 0.0)
    assert np.all(np.isfinite(grid["S"]))
    assert grid["S"].shape == (20, 501)


def test_ou_grid_mean_reverts_to_zero_log_vol_factor():
    rng = np.random.default_rng(2)
    grid = svm.simulate_ou_grid(2000, 0.0, 5.0, 2000, kappa=10.0, nu=0.1, sigma0=0.2, rng=rng, X_start=1.0)
    # With strong mean reversion (kappa=10) over a long horizon, X should
    # relax toward its stationary mean of 0 (dX = -kappa X dt + nu dB).
    assert abs(grid["X"][:, -1].mean()) < 0.1


def test_ou_grid_continuation_matches_state():
    rng = np.random.default_rng(3)
    outer = svm.simulate_ou_grid(10, 0.0, 1.0, 1000, kappa=5.0, nu=0.3, sigma0=0.2, rng=rng)
    idx = 400
    cont = svm.simulate_ou_grid(
        10, outer["t"][idx], 1.0, 10, kappa=5.0, nu=0.3, sigma0=0.2, rng=np.random.default_rng(9),
        X_start=outer["X"][:, idx], S_start=outer["S"][:, idx],
    )
    assert np.allclose(cont["X"][:, 0], outer["X"][:, idx])
    assert np.allclose(cont["S"][:, 0], outer["S"][:, idx])


def test_deterministic_vol_grid_is_shared_across_paths():
    rng = np.random.default_rng(4)
    grid = svm.simulate_deterministic_vol_grid(5, 0.0, 1.0, 300, sigma0=0.2, amplitude=0.2, period=1.0, rng=rng)
    # V is deterministic: identical across all simulated paths (Section 2.2
    # construction used to instantiate a deterministically bounded G).
    for i in range(1, 5):
        assert np.allclose(grid["V"][i], grid["V"][0])
    assert np.all(grid["V"] > 0.0)


def test_deterministic_vol_grid_bounded_amplitude():
    rng = np.random.default_rng(5)
    sigma0, amplitude = 0.2, 0.3
    grid = svm.simulate_deterministic_vol_grid(3, 0.0, 1.0, 400, sigma0=sigma0, amplitude=amplitude, period=1.0, rng=rng)
    sigma_t = grid["sigma_t_deterministic"]
    assert np.all(sigma_t >= sigma0 * (1.0 - amplitude) - 1e-10)
    assert np.all(sigma_t <= sigma0 * (1.0 + amplitude) + 1e-10)
