"""Tests for src.nested_pricing: the shared nested Monte Carlo pricer."""

import numpy as np

from src import black_scholes as bs
from src.nested_pricing import nested_call_put_prices, nested_implied_vols


def _gbm_sim_terminal(sigma: float, S0: float):
    """A GBM continuation simulator with constant volatility (closed form known)."""

    def sim_terminal(n_paths, t_start, t_end, n_steps, rng):
        dt = (t_end - t_start) / n_steps
        dW = rng.normal(0.0, np.sqrt(dt), size=(n_paths, n_steps))
        log_S = np.log(S0) + sigma * np.sum(dW, axis=1) - 0.5 * sigma ** 2 * (t_end - t_start)
        return np.exp(log_S)

    return sim_terminal


def test_nested_call_put_prices_match_closed_form_gbm():
    """Under constant-vol GBM, the nested-MC price must converge to Black-Scholes."""
    rng = np.random.default_rng(7)
    sigma, S0, t_obs, T = 0.2, 100.0, 0.5, 1.0
    sim_terminal = _gbm_sim_terminal(sigma, S0)
    strikes = np.array([90.0, 100.0, 110.0])
    call_mc, put_mc = nested_call_put_prices(sim_terminal, 200_000, t_obs, T, 1, rng, strikes)
    tau = np.full_like(strikes, T - t_obs)
    call_bs = bs.call_price(S0, strikes, tau, sigma)
    put_bs = bs.put_price(S0, strikes, tau, sigma)
    assert np.allclose(call_mc, call_bs, atol=0.15)
    assert np.allclose(put_mc, put_bs, atol=0.15)


def test_nested_call_put_prices_rejects_non_positive_horizon():
    rng = np.random.default_rng(1)
    sim_terminal = _gbm_sim_terminal(0.2, 100.0)
    try:
        nested_call_put_prices(sim_terminal, 10, 1.0, 1.0, 1, rng, np.array([100.0]))
        raised = False
    except ValueError:
        raised = True
    assert raised, "T <= t_obs must raise"


def test_nested_implied_vols_recovers_flat_vol_under_constant_sigma():
    """Flat Black-Scholes implied vol: inverting GBM prices must recover sigma."""
    rng = np.random.default_rng(3)
    sigma, S0, t_obs, T = 0.25, 100.0, 0.9, 1.0
    sim_terminal = _gbm_sim_terminal(sigma, S0)
    z_values = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    ivs = nested_implied_vols(sim_terminal, 200_000, t_obs, T, 1, rng, S0, z_values)
    assert np.all(np.isfinite(ivs))
    assert np.allclose(ivs, sigma, atol=0.03)
