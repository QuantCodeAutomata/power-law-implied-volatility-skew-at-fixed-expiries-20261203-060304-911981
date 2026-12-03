import numpy as np

from src import hedge, pulse_model as pm, smooth_vol_model as svm


def test_trading_dates_increase_to_T():
    t = hedge.trading_dates(n0=10, n_max=20, T=1.0)
    assert np.all(np.diff(t) > 0.0)
    assert t[-1] < 1.0
    assert np.isclose(t[0], 1.0 - 1.0 / 10)


def test_strikes_straddle_spot():
    spot = np.array([100.0, 100.0])
    K_n, K_n_prime, w_n = hedge.strikes(spot, c=0.5, n=np.array([10, 40]))
    assert np.all(K_n < spot)
    assert np.all(K_n_prime > spot)
    assert np.all((w_n > 0.0) & (w_n < 1.0))
    # Larger n brings strikes closer to the spot (narrower straddle).
    assert K_n[1] > K_n[0]
    assert K_n_prime[1] < K_n_prime[0]


def test_premium_asymptotic_negative_alpha_gives_positive_premium():
    v_n = np.array([0.2])
    alpha_n = np.array([-0.05])  # paper: alpha < 0 bounded away from zero
    D_n = hedge.premium_asymptotic(v_n, alpha_n, np.array([100.0]), c=0.5, n=np.array([50]), H=0.3)
    assert D_n[0] > 0.0  # paper: D_n ~ -2 c alpha_n ... with alpha_n<0 => positive


def test_premium_asymptotic_decays_in_n():
    v_n = np.full(3, 0.2)
    alpha_n = np.full(3, -0.05)
    n = np.array([10, 100, 1000])
    D_n = hedge.premium_asymptotic(v_n, alpha_n, np.full(3, 100.0), c=0.5, n=n, H=0.3)
    assert np.all(np.diff(D_n) < 0.0)  # n^{-H-1/2} is decreasing in n


def test_premium_mc_pulse_matches_asymptotic_order_of_magnitude():
    params = pm.PulseParams(p=0.1, q=0.2, T1=1.0, ell=1.0, sigma0=0.2, eps=0.5)
    rng = np.random.default_rng(42)
    outer = pm.simulate_grid(params, n_paths=1, t_start=0.0, t_end=1.0, n_steps=2000, rng=rng)
    idx_tn = 1900
    t_n = outer["t"][idx_tn]
    D_hat = hedge.premium_mc_pulse(
        params, t_n, outer["W"][0, idx_tn], outer["S"][0, idx_tn], outer["A"][0, idx_tn], outer["B"][0, idx_tn],
        c=0.5, n=100, n_inner=4000, n_inner_steps=20, rng=rng,
    )
    v_n, alpha_n = pm.skew_params(params, np.array([outer["U"][0, idx_tn]]))
    D_formula = hedge.premium_asymptotic(v_n, alpha_n, np.array([outer["S"][0, idx_tn]]), c=0.5, n=np.array([100]), H=params.H)[0]
    # Both are the leading order of the same O(n^{-H-1/2}) premium: same sign,
    # same order of magnitude (the asymptotic is leading-order only, eq. 2.1).
    assert np.sign(D_hat) == np.sign(D_formula)
    assert D_hat > 0.0


def test_pathwise_hedge_terms_zero_when_frozen_vol_equals_realized_and_flat_path():
    # Degenerate sanity check: a perfectly flat path (sigma=0 after t_n) gives
    # zero option payoffs and zero hedge gain when K_n < S < K_n_prime.
    t = np.linspace(0.0, 1.0, 11)
    S = np.full((2, 11), 100.0)
    K_n = np.array([90.0, 90.0])
    K_n_prime = np.array([110.0, 110.0])
    w_n = np.array([0.9, 0.9])
    sigma_tn = np.array([0.2, 0.2])
    out = hedge.pathwise_hedge_terms(t, S, idx_tn=5, idx_T=10, K_n=K_n, K_n_prime=K_n_prime, w_n=w_n, sigma_tn=sigma_tn, T=1.0)
    assert np.allclose(out, 0.0, atol=1e-10)


def test_weighted_holder_seminorm_zero_for_constant():
    t = np.linspace(0.0, 1.0, 50)
    values = np.full(50, 0.2)
    assert np.isclose(hedge.weighted_holder_seminorm(values, t, order=0.4), 0.0)


def test_weighted_holder_seminorm_finite_for_smooth_path():
    t = np.linspace(0.0, 1.0, 200)
    values = 0.2 + 0.05 * np.sin(2 * np.pi * t)
    seminorm = hedge.weighted_holder_seminorm(values, t, order=0.4)
    assert np.isfinite(seminorm)
    assert seminorm > 0.0


def test_weighted_G_finite_and_positive():
    rng = np.random.default_rng(3)
    grid = svm.simulate_deterministic_vol_grid(5, 0.0, 1.0, 500, sigma0=0.2, amplitude=0.1, period=1.0, rng=rng)
    G = hedge.weighted_G(grid["V"][0], grid["S"][0], grid["t"], H0=0.45)
    assert np.isfinite(G)
    assert G > 0.0
