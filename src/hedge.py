"""The fixed-expiry delta-hedged strategy of Section 2.1 and its diagnostics.

Custom implementation of the paper's eqs. (2.1)-(2.3) and the admissibility
quantities of Section 2.2; no listed library implements this bespoke
zero-cost hedge construction, so it is coded directly against the paper's
formulas. Black-Scholes pricing and Greeks come from ``src.black_scholes``.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from src import black_scholes as bs


def trading_dates(n0: int, n_max: int, T: float) -> np.ndarray:
    """Trading dates t_n = T - 1/n for n = n0, ..., n_max (paper, Section 2.1)."""
    n = np.arange(n0, n_max + 1)
    return T - 1.0 / n


def strikes(spot_tn: np.ndarray, c: float, n: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """K_n = S_tn e^{-c/sqrt(n)}, K'_n = S_tn e^{c/sqrt(n)}, w_n = K_n / S_tn (paper, Section 2.1)."""
    w_n = np.exp(-c / np.sqrt(n))
    K_n = spot_tn * w_n
    K_n_prime = spot_tn / w_n
    return K_n, K_n_prime, w_n


def premium_asymptotic(
    v_n: np.ndarray, alpha_n: np.ndarray, spot_tn: np.ndarray, c: float, n: np.ndarray, H: float
) -> np.ndarray:
    """D_n ~ -2 c alpha_n S_tn phi(c / v_n) n^{-H-1/2} (paper, Section 2.1, display after eq. 2.1)."""
    return -2.0 * c * alpha_n * spot_tn * norm.pdf(c / v_n) * np.power(n, -H - 0.5)


def premium_mc_pulse(
    pulse_params,
    t_n: float,
    W_tn: float,
    S_tn: float,
    A_tn: float,
    B_tn: float,
    c: float,
    n: int,
    n_inner: int,
    n_inner_steps: int,
    rng: np.random.Generator,
) -> float:
    """Nested Monte Carlo estimate of D_n in the Section 4 pulse model.

    Continues the pulse construction (``src.pulse_model.simulate_grid``) from
    the known state at ``t_n`` (``W_tn, S_tn`` and the realised pulse sums
    ``A_tn, B_tn``) out to the deadline ``T1``, and averages the terminal net
    payoff ``(K_n - S_T)^+ - w_n (S_T - K'_n)^+`` across inner paths, which is
    exactly ``D_n = P_tn(T,K_n) - w_n C_tn(T,K'_n)`` by (3.2).
    """
    from src import pulse_model  # local import: avoids a module-level cycle

    K_n, K_n_prime, w_n = strikes(np.array([S_tn]), c, np.array([n]))
    inner = pulse_model.simulate_grid(
        pulse_params, n_inner, t_n, pulse_params.T1, n_inner_steps, rng,
        W_start=W_tn, S_start=S_tn, A0=A_tn, B0=B_tn,
    )
    S_T = inner["S"][:, -1]
    payoff = np.maximum(K_n[0] - S_T, 0.0) - w_n[0] * np.maximum(S_T - K_n_prime[0], 0.0)
    return float(np.mean(payoff))


def pathwise_hedge_terms(
    t: np.ndarray,
    S: np.ndarray,
    idx_tn: int,
    idx_T: int,
    K_n: np.ndarray,
    K_n_prime: np.ndarray,
    w_n: np.ndarray,
    sigma_tn: np.ndarray,
    T: float,
) -> np.ndarray:
    """R_n = -(K_n - S_T)^+ + w_n (S_T - K'_n)^+ + int_{t_n}^T (Delta_put - w_n Delta_call) dS_u.

    This is exactly Pi^n - D_n from the paper's eq. (2.2): the terminal
    option payoffs are subtracted and the realised Black-Scholes delta-hedge
    gain (frozen volatility sigma_tn, paper Section 2.1) is added, pathwise,
    for every simulated path (shape (n_paths,) for K_n etc., S shape
    (n_paths, n_grid)).
    """
    S_T = S[:, idx_T]
    terms = -np.maximum(K_n - S_T, 0.0) + w_n * np.maximum(S_T - K_n_prime, 0.0)
    hedge_gain = np.zeros(S.shape[0])
    for k in range(idx_tn, idx_T):
        tau = T - t[k]
        delta_put = bs.put_delta(S[:, k], K_n, tau, sigma_tn)
        delta_call = bs.call_delta(S[:, k], K_n_prime, tau, sigma_tn)
        dS = S[:, k + 1] - S[:, k]
        hedge_gain += (delta_put - w_n * delta_call) * dS
    return terms + hedge_gain


def hedge_wealth_path(
    t: np.ndarray,
    S: np.ndarray,
    idx_tn: int,
    K_n: np.ndarray,
    K_n_prime: np.ndarray,
    w_n: np.ndarray,
    sigma_tn: np.ndarray,
    T: float,
    D_n: np.ndarray,
) -> np.ndarray:
    """Mark-to-market wealth X_u^n of the n-th zero-cost hedge for u in [t_n, T].

    X_u^n = D_n - P_u(T,K_n) + w_n C_u(T,K'_n) + int_{t_n}^u (Delta_put - w_n
    Delta_call) dS_s (paper, Section 2.2: "the market value of the n-th
    hedge"), using the frozen volatility ``sigma_tn`` both to mark the option
    book to market and to compute the Black-Scholes delta, consistently with
    the frozen-volatility hedge of Section 2.1. By construction X_{t_n}^n = 0
    (zero-cost at inception, since D_n - P_tn + w_n C_tn = 0) and X_T^n =
    D_n + R_n = Pi^n, matching ``pathwise_hedge_terms`` at the terminal date.
    Returns an array of shape (n_paths, idx_T - idx_tn + 1).
    """
    idx_T = len(t) - 1
    n_paths = S.shape[0]
    wealth = np.zeros((n_paths, idx_T - idx_tn + 1))
    hedge_gain = np.zeros(n_paths)
    for j, k in enumerate(range(idx_tn, idx_T + 1)):
        tau = T - t[k]
        P_u = bs.put_price(S[:, k], K_n, tau, sigma_tn)
        C_u = bs.call_price(S[:, k], K_n_prime, tau, sigma_tn)
        wealth[:, j] = D_n - P_u + w_n * C_u + hedge_gain
        if k < idx_T:
            delta_put = bs.put_delta(S[:, k], K_n, tau, sigma_tn)
            delta_call = bs.call_delta(S[:, k], K_n_prime, tau, sigma_tn)
            dS = S[:, k + 1] - S[:, k]
            hedge_gain = hedge_gain + (delta_put - w_n * delta_call) * dS
    return wealth


def hedge_wealth_path_deterministic_vol(
    t: np.ndarray,
    S: np.ndarray,
    V_det: np.ndarray,
    idx_tn: int,
    K_n: np.ndarray,
    K_n_prime: np.ndarray,
    w_n: np.ndarray,
    sigma_tn: float,
    T: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Mark-to-market wealth of the n-th hedge under a time-deterministic true variance.

    Used for the deterministically-bounded Setup A of Experiment 4 (paper,
    Section 2.2, Theorem 2.1(ii)). Unlike ``hedge_wealth_path`` (which prices
    and hedges with the same frozen volatility, exact when the realised
    model's own frozen-vol approximation defines the true price, e.g. the
    pulse model's asymptotic premium), here the market value at each later
    date ``u`` is the TRUE conditional Black-Scholes price obtained by
    integrating the deterministic variance from ``u`` to ``T``
    (``bs.effective_vol``, exact under a purely time-deterministic variance),
    while the hedge instrument itself still uses the frozen volatility
    ``sigma_tn = sqrt(V_det[idx_tn])`` fixed at inception (paper, Section
    2.1: "delta-hedging with frozen volatility sigma_{t_n}"). The mismatch
    between the frozen hedging vol and the true, time-varying effective vol
    is exactly the source of the (here bounded) hedging error R_n. D_n is
    computed internally from the true price at t_n, so wealth is zero-cost
    at inception by construction, as in ``hedge_wealth_path``.

    ``V_det`` is 1-D (shared deterministic variance path, ``smooth_vol_model
    .simulate_deterministic_vol_grid``); ``S`` is ``(n_paths, len(t))``.
    """
    idx_T = len(t) - 1
    n_paths = S.shape[0]
    # Cumulative integral of V, precomputed once: effective_vol(t,V,k,idx_T)
    # = sqrt((cum_V[idx_T]-cum_V[k])/(t[idx_T]-t[k])). Computing this in O(1)
    # per step (rather than re-integrating V from scratch at every k, as a
    # naive per-step call to ``bs.effective_vol`` would) keeps the whole
    # function O(idx_T - idx_tn) instead of O((idx_T - idx_tn)^2), needed
    # since Experiment 4 calls this once per trading date n up to n_max.
    cum_V = np.concatenate(([0.0], np.cumsum(0.5 * (V_det[1:] + V_det[:-1]) * np.diff(t))))

    def _eff_vol(k: int) -> float:
        duration = t[idx_T] - t[k]
        return float(np.sqrt((cum_V[idx_T] - cum_V[k]) / duration))

    tau_tn = T - t[idx_tn]
    vol_tn_true = _eff_vol(idx_tn)
    D_n = (bs.put_price(S[:, idx_tn], K_n, tau_tn, vol_tn_true)
           - w_n * bs.call_price(S[:, idx_tn], K_n_prime, tau_tn, vol_tn_true))

    wealth = np.zeros((n_paths, idx_T - idx_tn + 1))
    hedge_gain = np.zeros(n_paths)
    for j, k in enumerate(range(idx_tn, idx_T + 1)):
        tau = T - t[k]
        if tau > 1e-12 and k < idx_T:
            vol_true = _eff_vol(k)
            P_u = bs.put_price(S[:, k], K_n, tau, vol_true)
            C_u = bs.call_price(S[:, k], K_n_prime, tau, vol_true)
        else:
            P_u = np.maximum(K_n - S[:, k], 0.0)
            C_u = np.maximum(S[:, k] - K_n_prime, 0.0)
        wealth[:, j] = D_n - P_u + w_n * C_u + hedge_gain
        if k < idx_T:
            delta_put = bs.put_delta(S[:, k], K_n, tau, sigma_tn)
            delta_call = bs.call_delta(S[:, k], K_n_prime, tau, sigma_tn)
            dS = S[:, k + 1] - S[:, k]
            hedge_gain = hedge_gain + (delta_put - w_n * delta_call) * dS
    return wealth, D_n


def weighted_holder_seminorm(values: np.ndarray, t: np.ndarray, order: float, subsample: int = 300) -> float:
    """[values]_{order;[t0,t1]} = sup_{u<v} |values_v - values_u| / |v-u|^order.

    Estimated on a subsample of the grid (every path's full pairwise sup is
    O(n_grid^2) and the paper does not specify a numerical resolution for
    this seminorm either), which is sufficient for the qualitative
    finiteness/divergence checks run here.
    """
    if len(t) > subsample:
        idx = np.linspace(0, len(t) - 1, subsample).astype(int)
    else:
        idx = np.arange(len(t))
    sub_t = t[idx]
    sub_v = values[idx]
    dt = np.abs(sub_t[:, None] - sub_t[None, :])
    dv = np.abs(sub_v[:, None] - sub_v[None, :])
    np.fill_diagonal(dt, np.inf)
    ratio = dv / np.power(dt, order)
    return float(np.max(ratio))


def weighted_G(V: np.ndarray, S: np.ndarray, t: np.ndarray, H0: float, subsample: int = 300) -> float:
    """G = [V]_{H0;[0,T]} * sup S_u / sqrt(inf V_u) (paper, Theorem 2.1 and Section 2.2)."""
    seminorm = weighted_holder_seminorm(V, t, H0, subsample=subsample)
    return seminorm * float(np.max(S)) / np.sqrt(float(np.min(V)))
