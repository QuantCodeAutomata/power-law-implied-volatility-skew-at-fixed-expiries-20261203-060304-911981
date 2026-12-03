import numpy as np

from src import pulse_model as pm


def test_H_is_p_plus_q():
    params = pm.PulseParams(p=0.1, q=0.2, T1=1.0, ell=1.0, sigma0=0.2, eps=0.5)
    assert np.isclose(params.H, 0.3)
    assert params.H < 0.5  # paper, Section 4: H = p+q < 1/2 required


def test_C_f_and_c_Hf_for_triangular_f():
    params = pm.PulseParams(p=0.1, q=0.2, T1=1.0, ell=1.0, sigma0=0.2, eps=0.5)
    assert np.isclose(params.C_f, 1.0 / 6.0)
    assert np.isclose(params.c_Hf, (1.0 / 6.0) / (params.H + 1.5))


def test_alpha_star_negative_and_scales_with_eps():
    p_small_eps = pm.PulseParams(p=0.1, q=0.2, T1=1.0, ell=1.0, sigma0=0.2, eps=0.2)
    p_large_eps = pm.PulseParams(p=0.1, q=0.2, T1=1.0, ell=1.0, sigma0=0.2, eps=0.8)
    assert p_small_eps.alpha_star < 0.0
    assert p_large_eps.alpha_star < 0.0
    assert abs(p_large_eps.alpha_star) > abs(p_small_eps.alpha_star)


def test_expected_pulse_count_formula():
    assert np.isclose(pm.expected_pulse_count(ell=2.0, T1=1.5, p=0.4), 2.0 * 1.5 ** 0.4 / 0.4)


def test_response_a_bounds_and_monotone_decreasing():
    u = np.linspace(-5.0, 5.0, 101)
    a = pm.response_a(u, sigma0=0.2, eps=0.5)
    assert np.all(a > 0.0)  # positivity of volatility response (paper, eq. 4.13)
    assert np.all(np.diff(a) <= 1e-12)  # a is decreasing since tanh is increasing


def test_skew_params_sign_matches_alpha_star_at_u_zero():
    params = pm.PulseParams(p=0.1, q=0.2, T1=1.0, ell=1.0, sigma0=0.2, eps=0.5)
    level, slope = pm.skew_params(params, np.array([0.0]))
    assert np.isclose(level[0], params.sigma_star)
    assert np.isclose(slope[0], params.alpha_star)
    assert slope[0] < 0.0


def test_pulse_error_constant_positive():
    assert pm.pulse_error_constant(0.45) > 0.0


def test_simulate_grid_no_lookahead():
    """A pulse born at tau only contributes to A_t, B_t for t >= tau (no look-ahead).

    Each pulse's positive weight ``c_k = (T1-tau_k)**(q-3/2) > 0`` (eq. 4.5-4.6)
    is added to ``A_path[:, idx_birth:]`` only, i.e. from its birth index
    onward and never earlier; hence ``A_t`` (the running count-weighted sum
    of realised pulses) must be pathwise non-decreasing in time.
    """
    params = pm.PulseParams(p=0.1, q=0.2, T1=1.0, ell=5.0, sigma0=0.2, eps=0.5)
    grid = pm.simulate_grid(params, n_paths=25, t_start=0.0, t_end=1.0, n_steps=2000, rng=np.random.default_rng(7))
    assert np.all(grid["n_pulses"] > 0)  # ell=5 over T1=1 gives several births per path
    diffs = np.diff(grid["A"], axis=1)
    assert np.all(diffs >= -1e-12)


def test_simulate_grid_sigma_stays_positive(rng):
    params = pm.PulseParams(p=0.1, q=0.2, T1=1.0, ell=1.0, sigma0=0.2, eps=0.5)
    grid = pm.simulate_grid(params, n_paths=30, t_start=0.0, t_end=1.0, n_steps=500, rng=rng)
    assert np.all(grid["sigma"] > 0.0)
    assert np.all(np.isfinite(grid["S"]))


def test_simulate_grid_continuation_matches_state():
    params = pm.PulseParams(p=0.1, q=0.2, T1=1.0, ell=1.0, sigma0=0.2, eps=0.5)
    outer = pm.simulate_grid(params, n_paths=10, t_start=0.0, t_end=1.0, n_steps=1000, rng=np.random.default_rng(3))
    idx = 400
    t_n = outer["t"][idx]
    continuation = pm.simulate_grid(
        params, n_paths=10, t_start=t_n, t_end=1.0, n_steps=10, rng=np.random.default_rng(5),
        W_start=outer["W"][:, idx], S_start=outer["S"][:, idx], A0=outer["A"][:, idx], B0=outer["B"][:, idx],
    )
    assert np.allclose(continuation["W"][:, 0], outer["W"][:, idx])
    assert np.allclose(continuation["S"][:, 0], outer["S"][:, idx])
