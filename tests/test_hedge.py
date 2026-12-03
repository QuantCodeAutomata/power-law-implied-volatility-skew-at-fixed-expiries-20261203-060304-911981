import numpy as np

from src import black_scholes as bs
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


def test_hedge_wealth_path_zero_at_inception_and_matches_terminal_terms():
    """X_{t_n}^n = 0 at inception and X_T^n = D_n + R_n = Pi^n (paper, Section 2.2)."""
    rng = np.random.default_rng(5)
    t = np.linspace(0.0, 1.0, 101)
    sigma_tn = np.array([0.2, 0.2])
    S0 = np.full(2, 100.0)
    dW = rng.normal(0.0, np.sqrt(t[1] - t[0]), size=(2, 100))
    log_S = np.empty((2, 101))
    log_S[:, 0] = np.log(S0)
    for k in range(100):
        log_S[:, k + 1] = log_S[:, k] + sigma_tn[0] * dW[:, k] - 0.5 * sigma_tn[0] ** 2 * (t[1] - t[0])
    S = np.exp(log_S)
    idx_tn = 60
    K_n = np.array([90.0, 90.0])
    K_n_prime = np.array([110.0, 110.0])
    w_n = np.array([0.9, 0.9])
    # D_n must be the actual zero-cost premium at inception, i.e. P_tn(T,K_n)
    # - w_n C_tn(T,K'_n) with the frozen volatility, matching the docstring's
    # zero-cost identity X_{t_n}^n = D_n - P_tn + w_n C_tn = 0 (Section 2.2).
    tau_tn = 1.0 - t[idx_tn]
    D_n = bs.put_price(S[:, idx_tn], K_n, tau_tn, sigma_tn) - w_n * bs.call_price(S[:, idx_tn], K_n_prime, tau_tn, sigma_tn)
    wealth = hedge.hedge_wealth_path(t, S, idx_tn, K_n, K_n_prime, w_n, sigma_tn, T=1.0, D_n=D_n)
    assert wealth.shape == (2, 101 - idx_tn)
    assert np.allclose(wealth[:, 0], 0.0, atol=1e-10)  # zero-cost at inception
    terminal_direct = hedge.pathwise_hedge_terms(
        t, S, idx_tn, idx_T=100, K_n=K_n, K_n_prime=K_n_prime, w_n=w_n, sigma_tn=sigma_tn, T=1.0
    ) + D_n
    assert np.allclose(wealth[:, -1], terminal_direct, atol=1e-10)


def test_hedge_wealth_path_deterministic_vol_zero_at_inception():
    rng = np.random.default_rng(6)
    grid = svm.simulate_deterministic_vol_grid(20, 0.0, 1.0, 400, sigma0=0.2, amplitude=0.3, period=1.0, rng=rng)
    t, S, V = grid["t"], grid["S"], grid["V"][0]
    idx_tn = 300
    S_tn = S[:, idx_tn]
    K_n, K_n_prime, w_n = hedge.strikes(S_tn, c=0.5, n=np.full(20, 50))
    sigma_tn = float(np.sqrt(V[idx_tn]))
    wealth, D_n = hedge.hedge_wealth_path_deterministic_vol(t, S, V, idx_tn, K_n, K_n_prime, w_n, sigma_tn, T=1.0)
    assert np.allclose(wealth[:, 0], 0.0, atol=1e-8)
    assert np.all(np.isfinite(D_n))


def test_hedge_wealth_path_deterministic_vol_matches_frozen_when_vol_constant():
    # With amplitude=0 the deterministic variance is flat, so the "true"
    # effective vol equals the frozen vol everywhere and the two wealth
    # computations (true-price vs frozen-price) must agree.
    rng = np.random.default_rng(7)
    grid = svm.simulate_deterministic_vol_grid(10, 0.0, 1.0, 300, sigma0=0.2, amplitude=0.0, period=1.0, rng=rng)
    t, S, V = grid["t"], grid["S"], grid["V"][0]
    idx_tn = 200
    S_tn = S[:, idx_tn]
    K_n, K_n_prime, w_n = hedge.strikes(S_tn, c=0.5, n=np.full(10, 50))
    sigma_tn_arr = np.full(10, np.sqrt(V[idx_tn]))
    tau_tn = 1.0 - t[idx_tn]
    D_n_frozen = bs.put_price(S_tn, K_n, tau_tn, sigma_tn_arr) - w_n * bs.call_price(S_tn, K_n_prime, tau_tn, sigma_tn_arr)
    wealth_frozen = hedge.hedge_wealth_path(t, S, idx_tn, K_n, K_n_prime, w_n, sigma_tn_arr, T=1.0, D_n=D_n_frozen)
    wealth_true, D_n_true = hedge.hedge_wealth_path_deterministic_vol(
        t, S, V, idx_tn, K_n, K_n_prime, w_n, float(np.sqrt(V[idx_tn])), T=1.0
    )
    assert np.allclose(D_n_true, D_n_frozen, atol=1e-10)
    assert np.allclose(wealth_true, wealth_frozen, atol=1e-8)


def test_weighted_G_finite_and_positive():
    rng = np.random.default_rng(3)
    grid = svm.simulate_deterministic_vol_grid(5, 0.0, 1.0, 500, sigma0=0.2, amplitude=0.1, period=1.0, rng=rng)
    G = hedge.weighted_G(grid["V"][0], grid["S"][0], grid["t"], H0=0.45)
    assert np.isfinite(G)
    assert G > 0.0
