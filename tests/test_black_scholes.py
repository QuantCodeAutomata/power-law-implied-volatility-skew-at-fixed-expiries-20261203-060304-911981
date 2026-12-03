import numpy as np
import pytest

from src import black_scholes as bs


def test_put_call_parity_zero_rate():
    spot, strike, tau, vol = 100.0, 95.0, 0.5, 0.25
    c = bs.call_price(np.array([spot]), np.array([strike]), np.array([tau]), np.array([vol]))
    p = bs.put_price(np.array([spot]), np.array([strike]), np.array([tau]), np.array([vol]))
    # Zero-rate put-call parity: C - P = S - K.
    assert np.allclose(c - p, spot - strike, atol=1e-8)


def test_prices_nonnegative_and_above_intrinsic():
    spot = np.full(5, 100.0)
    strike = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    tau = np.full(5, 0.3)
    vol = np.full(5, 0.3)
    c = bs.call_price(spot, strike, tau, vol)
    p = bs.put_price(spot, strike, tau, vol)
    assert np.all(c >= np.maximum(spot - strike, 0.0) - 1e-10)
    assert np.all(p >= np.maximum(strike - spot, 0.0) - 1e-10)


def test_zero_tau_is_intrinsic_value():
    spot = np.array([100.0])
    strike = np.array([90.0])
    tau = np.array([0.0])
    vol = np.array([0.2])
    assert np.isclose(bs.call_price(spot, strike, tau, vol)[0], 10.0)
    assert np.isclose(bs.put_price(spot, strike, tau, vol)[0], 0.0)


def test_put_delta_is_call_delta_minus_one():
    spot = np.array([100.0, 100.0])
    strike = np.array([90.0, 110.0])
    tau = np.array([0.4, 0.4])
    vol = np.array([0.2, 0.2])
    delta_call = bs.call_delta(spot, strike, tau, vol)
    delta_put = bs.put_delta(spot, strike, tau, vol)
    assert np.allclose(delta_put, delta_call - 1.0)


def test_call_delta_in_unit_interval_and_increasing_in_moneyness():
    spot = np.full(4, 100.0)
    strike = np.array([70.0, 90.0, 110.0, 130.0])
    tau = np.full(4, 0.5)
    vol = np.full(4, 0.2)
    delta = bs.call_delta(spot, strike, tau, vol)
    assert np.all((delta >= 0.0) & (delta <= 1.0))
    assert np.all(np.diff(delta) <= 0.0)  # delta decreases as strike increases


def test_gamma_and_vega_are_nonnegative():
    spot = np.array([100.0])
    strike = np.array([100.0])
    tau = np.array([0.5])
    vol = np.array([0.2])
    assert bs.gamma(spot, strike, tau, vol)[0] > 0.0
    assert bs.vega(spot, strike, tau, vol)[0] > 0.0


def test_implied_vol_round_trip():
    spot = np.array([100.0, 100.0, 100.0])
    strike = np.array([90.0, 100.0, 110.0])
    tau = np.array([0.25, 0.25, 0.25])
    true_vol = np.array([0.18, 0.22, 0.30])
    price = bs.call_price(spot, strike, tau, true_vol)
    iv = bs.implied_vol(price, spot, strike, tau, is_call=True)
    assert np.allclose(iv, true_vol, atol=1e-4)


def test_effective_vol_constant_variance_recovers_the_constant():
    t = np.linspace(0.0, 1.0, 101)
    V = np.full_like(t, 0.04)  # constant variance 0.2**2
    v_eff = bs.effective_vol(t, V, 0, 100)
    assert np.isclose(v_eff, 0.2, atol=1e-10)


def test_effective_vol_is_order_invariant_rms_average():
    """The RMS identity does not depend on the shape of V inside the window,
    only on its time integral (Gaussian log-return identity, Hull)."""
    t = np.linspace(0.0, 1.0, 101)
    V_a = 0.01 + 0.03 * (t < 0.5)  # low-then-high variance
    V_b = 0.01 + 0.03 * (t >= 0.5)  # high-then-low variance, same integral
    v_a = bs.effective_vol(t, V_a, 0, 100)
    v_b = bs.effective_vol(t, V_b, 0, 100)
    # atol reflects the trapezoidal-rule discretisation error at the jump
    # discontinuity of V (O(dt) with dt = 0.01 here), not a modelling error.
    assert np.isclose(v_a, v_b, atol=2e-3)


def test_effective_vol_rejects_empty_window():
    t = np.array([0.0, 1.0])
    V = np.array([0.04, 0.04])
    try:
        bs.effective_vol(t, V, 0, 0)
        raised = False
    except AssertionError:
        raised = True
    assert raised


def test_mc_call_put_price_matches_closed_form_under_gbm(rng):
    spot0, vol, T = 100.0, 0.2, 0.5
    n_paths = 200_000
    Z = rng.standard_normal(n_paths)
    S_T = spot0 * np.exp(-0.5 * vol ** 2 * T + vol * np.sqrt(T) * Z)
    strikes = np.array([90.0, 100.0, 110.0])
    call_mc, put_mc = bs.mc_call_put_price(S_T, strikes)
    call_bs = bs.call_price(np.full(3, spot0), strikes, np.full(3, T), np.full(3, vol))
    put_bs = bs.put_price(np.full(3, spot0), strikes, np.full(3, T), np.full(3, vol))
    assert np.allclose(call_mc, call_bs, atol=0.3)
    assert np.allclose(put_mc, put_bs, atol=0.3)
