"""Black-Scholes closed-form prices and Greeks (zero interest rate).

Standard textbook formulas (e.g. Hull, Options, Futures and Other
Derivatives); implemented directly with ``scipy.stats.norm`` since no listed
quantitative library exposes the exact zero-rate put/call price, delta,
gamma and vega used throughout Section 2.1 of the paper. All functions are
vectorised over numpy arrays so that one call prices an entire Monte Carlo
batch (and, for ``gamma``, an entire realised path for the pathwise hedging
error integral of Section 2.2).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _d1d2(spot: np.ndarray, strike: np.ndarray, tau: np.ndarray, vol: np.ndarray):
    """Black-Scholes d1, d2 with zero interest rate.

    ``tau`` (time to expiry) and ``vol`` must be strictly positive; the
    caller is responsible for routing ``tau <= 0`` to the intrinsic value.
    """
    total_std = vol * np.sqrt(tau)
    d1 = (np.log(spot / strike) + 0.5 * vol ** 2 * tau) / total_std
    d2 = d1 - total_std
    return d1, d2


def call_price(spot: np.ndarray, strike: np.ndarray, tau: np.ndarray, vol: np.ndarray) -> np.ndarray:
    """European call price, zero rate: C = S N(d1) - K N(d2)."""
    spot, strike, tau, vol = np.broadcast_arrays(spot, strike, tau, vol)
    out = np.maximum(spot - strike, 0.0).astype(float)
    live = tau > 0
    if np.any(live):
        d1, d2 = _d1d2(spot[live], strike[live], tau[live], vol[live])
        out[live] = spot[live] * norm.cdf(d1) - strike[live] * norm.cdf(d2)
    return out


def put_price(spot: np.ndarray, strike: np.ndarray, tau: np.ndarray, vol: np.ndarray) -> np.ndarray:
    """European put price, zero rate: P = K N(-d2) - S N(-d1)."""
    spot, strike, tau, vol = np.broadcast_arrays(spot, strike, tau, vol)
    out = np.maximum(strike - spot, 0.0).astype(float)
    live = tau > 0
    if np.any(live):
        d1, d2 = _d1d2(spot[live], strike[live], tau[live], vol[live])
        out[live] = strike[live] * norm.cdf(-d2) - spot[live] * norm.cdf(-d1)
    return out


def call_delta(spot: np.ndarray, strike: np.ndarray, tau: np.ndarray, vol: np.ndarray) -> np.ndarray:
    """Call delta Delta_call = N(d1)."""
    spot, strike, tau, vol = np.broadcast_arrays(spot, strike, tau, vol)
    out = (spot > strike).astype(float)
    live = tau > 0
    if np.any(live):
        d1, _ = _d1d2(spot[live], strike[live], tau[live], vol[live])
        out[live] = norm.cdf(d1)
    return out


def put_delta(spot: np.ndarray, strike: np.ndarray, tau: np.ndarray, vol: np.ndarray) -> np.ndarray:
    """Put delta Delta_put = Delta_call - 1 (paper, Section 2.1, implementation note)."""
    return call_delta(spot, strike, tau, vol) - 1.0


def gamma(spot: np.ndarray, strike: np.ndarray, tau: np.ndarray, vol: np.ndarray) -> np.ndarray:
    """Black-Scholes gamma, same for put and call: Gamma = phi(d1) / (S v sqrt(tau))."""
    spot, strike, tau, vol = np.broadcast_arrays(spot, strike, tau, vol)
    out = np.zeros_like(spot, dtype=float)
    live = tau > 0
    if np.any(live):
        d1, _ = _d1d2(spot[live], strike[live], tau[live], vol[live])
        out[live] = norm.pdf(d1) / (spot[live] * vol[live] * np.sqrt(tau[live]))
    return out


def vega(spot: np.ndarray, strike: np.ndarray, tau: np.ndarray, vol: np.ndarray) -> np.ndarray:
    """Black-Scholes vega: dPrice/dvol = S phi(d1) sqrt(tau)."""
    spot, strike, tau, vol = np.broadcast_arrays(spot, strike, tau, vol)
    out = np.zeros_like(spot, dtype=float)
    live = tau > 0
    if np.any(live):
        d1, _ = _d1d2(spot[live], strike[live], tau[live], vol[live])
        out[live] = spot[live] * norm.pdf(d1) * np.sqrt(tau[live])
    return out


def mc_call_put_price(S_T: np.ndarray, strikes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Conditional Monte Carlo call/put prices E[(S_T-K)^+], E[(K-S_T)^+] (paper, eq. 3.2).

    ``S_T`` is the terminal spot of inner paths simulated from a given state
    at the observation time; the sample mean of the discounted (zero-rate)
    payoff is the model price used throughout Sections 3 and 4 wherever a
    closed form is unavailable (nested Monte Carlo pricing).
    """
    S_T = np.asarray(S_T, dtype=float)
    strikes = np.asarray(strikes, dtype=float)
    call = np.mean(np.maximum(S_T[:, None] - strikes[None, :], 0.0), axis=0)
    put = np.mean(np.maximum(strikes[None, :] - S_T[:, None], 0.0), axis=0)
    return call, put


def implied_vol(
    price: np.ndarray,
    spot: np.ndarray,
    strike: np.ndarray,
    tau: np.ndarray,
    is_call: bool,
    lo: float = 1e-4,
    hi: float = 5.0,
) -> np.ndarray:
    """Invert the Black-Scholes formula for implied volatility via bisection.

    Vectorised bisection (not ``scipy.optimize.brentq``, which is scalar-only)
    so that a whole grid of strikes/maturities can be inverted in one call.
    """
    price, spot, strike, tau = np.broadcast_arrays(price, spot, strike, tau)
    price = price.astype(float)
    lo_arr = np.full(price.shape, lo, dtype=float)
    hi_arr = np.full(price.shape, hi, dtype=float)
    pricer = call_price if is_call else put_price
    for _ in range(100):
        mid = 0.5 * (lo_arr + hi_arr)
        model_price = pricer(spot, strike, tau, mid)
        too_high = model_price > price
        hi_arr = np.where(too_high, mid, hi_arr)
        lo_arr = np.where(too_high, lo_arr, mid)
    return 0.5 * (lo_arr + hi_arr)
