"""Generic nested Monte Carlo pricing against an arbitrary continuation model.

Sections 3 and 4 both need conditional-expectation option prices and implied
volatilities at an observation time under a model that has no closed form
(paper, eq. 3.2: ``P_t(T,K) = E[(K-S_T)^+ | F_t]``). This module factors the
nested-MC step out of the pulse model and the smooth-volatility models so
every experiment reuses one implementation: given a callable that continues
a model's true dynamics from a known state to the terminal time, average the
terminal (zero-rate) payoff and invert Black-Scholes. Custom implementation
(no listed library prices options under a user-supplied bespoke diffusion
continuation), using ``src.black_scholes`` for the payoff averaging and the
implied-volatility inversion.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from src import black_scholes as bs

# A continuation simulator: (n_paths, t_start, t_end, n_steps, rng) -> S_T,
# the terminal spot at t_end of n_paths independent continuations of one
# fixed outer-path state already captured in the closure.
SimTerminal = Callable[[int, float, float, int, np.random.Generator], np.ndarray]


def nested_call_put_prices(
    sim_terminal: SimTerminal,
    n_inner: int,
    t_obs: float,
    T: float,
    n_inner_steps: int,
    rng: np.random.Generator,
    strikes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Conditional call/put prices at ``t_obs`` for maturity ``T`` (paper, eq. 3.2)."""
    if T <= t_obs:
        raise ValueError("T must be strictly after the observation time t_obs")
    S_T = sim_terminal(n_inner, t_obs, T, n_inner_steps, rng)
    return bs.mc_call_put_price(S_T, np.asarray(strikes, dtype=float))


def nested_implied_vols(
    sim_terminal: SimTerminal,
    n_inner: int,
    t_obs: float,
    T: float,
    n_inner_steps: int,
    rng: np.random.Generator,
    spot_obs: float,
    z_values: np.ndarray,
) -> np.ndarray:
    """Implied vols I(t_obs, T, z sqrt(theta)) for theta = T - t_obs (paper, eq. 2.1/3.1).

    Out-of-the-money options are used for a numerically stable inversion:
    calls for ``z >= 0`` (``K >= S``), puts for ``z < 0`` (``K < S``).
    """
    theta = T - t_obs
    assert theta > 0, "theta = T - t_obs must be positive"
    z_values = np.asarray(z_values, dtype=float)
    strikes = spot_obs * np.exp(z_values * np.sqrt(theta))
    call_p, put_p = nested_call_put_prices(sim_terminal, n_inner, t_obs, T, n_inner_steps, rng, strikes)
    tau = np.full_like(strikes, theta)
    iv_call = bs.implied_vol(call_p, spot_obs, strikes, tau, is_call=True)
    iv_put = bs.implied_vol(put_p, spot_obs, strikes, tau, is_call=False)
    return np.where(z_values >= 0.0, iv_call, iv_put)
