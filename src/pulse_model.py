"""The Section 4 volatility-pulse model with a single prescribed deadline T_1.

Spot volatility responds to return shocks during random intervals ending at a
prescribed option deadline (paper, Section 4, eqs. (4.1)-(4.6) and the
concrete single-deadline example of eq. (4.13)). The construction:

* An inhomogeneous Poisson process N with intensity
  ``lambda(s) = ell * (T1 - s)**(p - 1)`` for ``s < T1`` triggers pulse
  births (eq. 4.4).
* Each pulse born at ``s`` contributes
  ``xi_t = (T1 - s)**(q - 1/2) * f((t - s) / (T1 - s)) * (W_t - W_s)``
  for ``t in [s, T1]`` (eq. 4.2), with ``f(u) = 1 - u`` on ``[0, 1]``.
* ``U_t = sum`` of active pulse contributions, ``sigma_t = a(U_t)`` with the
  concrete bounded response ``a(u) = sigma0 * (1 - eps * tanh(u))`` (eq. 4.13).
* The stock follows ``dS/S = sigma dW`` under the pricing measure.

For ``f(u) = 1 - u``, the pulse simplifies to a closed form convenient for
simulation (substituting ``u = (t-s)/(T1-s)``):

``xi_t = (T1 - t) * (T1 - s)**(q - 3/2) * (W_t - W_s)``,

so with ``A_t = sum_k c_k``, ``B_t = sum_k c_k * W_{tau_k}`` over realised
births ``tau_k <= t`` and ``c_k = (T1 - tau_k)**(q - 3/2)``,

``U_t = (T1 - t) * (A_t * W_t - B_t)``,

matching the ``U = A W - B`` semimartingale decomposition used in the paper's
Appendix B.1. No external stochastic-process library implements this
deadline-triggered pulse construction, so it is implemented directly
(custom implementation, paper eqs. (4.2), (4.4)-(4.6), (4.13)).

Simulation is on a uniform time grid; pulse birth times are snapped to the
nearest grid point (the paper does not specify a grid resolution for
numerical work, Section 4 uncertainties).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import beta as beta_fn


@dataclass
class PulseParams:
    """Parameters of the single-deadline pulse model (paper, Section 4.13)."""

    p: float
    q: float
    T1: float
    ell: float
    sigma0: float
    eps: float

    @property
    def H(self) -> float:
        """Skew exponent H = p + q (paper, eq. 4.1)."""
        return self.p + self.q

    @property
    def C_f(self) -> float:
        """C_f = int_0^1 u f(u) du = 1/6 for f(u) = 1 - u (paper, eq. 4.8)."""
        return 1.0 / 6.0

    @property
    def c_Hf(self) -> float:
        """c_{H,f} = C_f / (H + 3/2) (paper, eq. 4.8)."""
        return self.C_f / (self.H + 1.5)

    @property
    def alpha_star(self) -> float:
        """Limiting skew slope alpha_* = -eps * ell * c_{H,f} < 0 (paper, Section 4, eq. 4.13)."""
        return -self.eps * self.ell * self.C_f / (self.H + 1.5)

    @property
    def sigma_star(self) -> float:
        """Limiting at-the-money level sigma_* = a(0) = sigma0 (paper, Section 4)."""
        return self.sigma0


def response_a(u: np.ndarray, sigma0: float, eps: float) -> np.ndarray:
    """a(u) = sigma0 (1 - eps tanh u) (paper, eq. 4.13)."""
    return sigma0 * (1.0 - eps * np.tanh(u))


def response_a_prime(u: np.ndarray, sigma0: float, eps: float) -> np.ndarray:
    """a'(u) = -sigma0 eps sech^2(u) = -sigma0 eps (1 - tanh^2 u)."""
    t = np.tanh(u)
    return -sigma0 * eps * (1.0 - t ** 2)


def expected_pulse_count(ell: float, T1: float, p: float) -> float:
    """E[N_{T1}] = ell * T1**p / p (paper, eq. 4.7, single deadline)."""
    return ell * T1 ** p / p


def skew_params(params: PulseParams, U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """At-the-money level v_t(T) = a(U_t) and skew slope alpha_t(T) (paper, eq. 4.9).

    ``alpha_t(T) = c_{H,f} * ell(T) * a'(U_t) / a(U_t)``, specialised here to
    the single deadline ``T = T1`` with weight ``ell(T1) = ell``.
    """
    level = response_a(U, params.sigma0, params.eps)
    slope = params.c_Hf * params.ell * response_a_prime(U, params.sigma0, params.eps) / level
    return level, slope


def pulse_error_constant(H0: float) -> float:
    """C = (2 sqrt(2 pi))^{-1} int_0^1 x^{H0} (1-x)^{-1/2} dx (paper, Section 2.2).

    The integral is the Beta function B(H0 + 1, 1/2); evaluated exactly via
    ``scipy.special.beta`` rather than numerical quadrature (the paper's
    uncertainties flag this constant as "must be computed numerically").
    """
    integral = beta_fn(H0 + 1.0, 0.5)
    return integral / (2.0 * np.sqrt(2.0 * np.pi))


def _simulate_pulse_arrivals(
    n_paths: int,
    t_start: float,
    t_end: float,
    T1: float,
    ell: float,
    p: float,
    rng: np.random.Generator,
    lambda_t_start: float,
    max_iter: int = 400,
) -> list[list[float]]:
    """Birth times of new pulses in ``(t_start, t_end]`` by time-change thinning.

    The cumulative intensity is ``Lambda(s) = ell/p * (T1**p - (T1-s)**p)``.
    Given the epochs of a unit-rate Poisson process (iid Exp(1) increments on
    the Lambda scale, started at ``Lambda(t_start)``, by the independent-
    increments property of an inhomogeneous Poisson process), birth times
    solve ``Lambda(s_k) = Lambda(t_start) + E_k``.
    """
    arrivals: list[list[float]] = [[] for _ in range(n_paths)]
    cum_target = np.full(n_paths, lambda_t_start, dtype=float)
    active = np.ones(n_paths, dtype=bool)
    for _ in range(max_iter):
        if not active.any():
            break
        e = rng.exponential(1.0, size=n_paths)
        cum_target = cum_target + np.where(active, e, 0.0)
        rhs = T1 ** p - (p / ell) * cum_target
        valid = rhs > 0.0
        s_k = np.where(valid, T1 - np.power(np.clip(rhs, 0.0, None), 1.0 / p), np.inf)
        within = active & valid & (s_k <= t_end)
        for i in np.nonzero(within)[0]:
            arrivals[i].append(float(s_k[i]))
        active = active & valid & (s_k <= t_end)
    return arrivals


def simulate_on_times(
    params: PulseParams,
    n_paths: int,
    t_grid: np.ndarray,
    rng: np.random.Generator,
    W_start: np.ndarray | float = 0.0,
    S_start: np.ndarray | float = 1.0,
    A0: np.ndarray | float = 0.0,
    B0: np.ndarray | float = 0.0,
) -> dict:
    """Simulate the pulse model exactly at the (possibly non-uniform) times in
    ``t_grid`` over ``[t_grid[0], t_grid[-1]]``.

    This is the shared core used both by the uniform-grid wrapper
    ``simulate_grid`` and directly by experiments that need the path sampled
    precisely at the trading dates ``t_n = T - 1/n`` (eq. 2.1): these dates
    crowd towards the expiry quadratically (gaps ``~ 1/n**2``), so a uniform
    grid fine enough to resolve them near expiry would be wastefully fine
    away from it. Sampling ``W`` by independent Gaussian increments with
    variance equal to the (non-uniform) step size reproduces the exact law of
    Brownian motion at the given times.

    Continuation from a known state at ``t_grid[0]`` (``W_start``,
    ``S_start``, and the pulse sums ``A0, B0`` already realised by then) lets
    the same routine serve both the full-horizon ("outer") path and a
    conditional ("inner") continuation used for nested Monte Carlo pricing.
    Returns a dict of arrays shaped ``(n_paths, len(t_grid))``.
    """
    t = np.asarray(t_grid, dtype=float)
    n_steps = len(t) - 1
    dt = np.diff(t)
    assert np.all(dt > 0.0), "t_grid must be strictly increasing"
    t_start, t_end = t[0], t[-1]

    dW = rng.normal(0.0, np.sqrt(dt)[None, :], size=(n_paths, n_steps))
    W = np.empty((n_paths, n_steps + 1))
    W[:, 0] = W_start
    W[:, 1:] = W[:, :1] + np.cumsum(dW, axis=1)

    A = np.broadcast_to(np.asarray(A0, dtype=float), (n_paths,)).copy()
    B = np.broadcast_to(np.asarray(B0, dtype=float), (n_paths,)).copy()
    A_path = np.tile(A.reshape(-1, 1), (1, n_steps + 1))
    B_path = np.tile(B.reshape(-1, 1), (1, n_steps + 1))

    lambda_t_start = params.ell / params.p * (params.T1 ** params.p - (params.T1 - t_start) ** params.p)
    arrivals = _simulate_pulse_arrivals(
        n_paths, t_start, t_end, params.T1, params.ell, params.p, rng, lambda_t_start
    )
    n_pulses = np.zeros(n_paths, dtype=int)
    eps_floor = 1e-10 * max(params.T1, 1.0)
    for i, taus in enumerate(arrivals):
        n_pulses[i] = len(taus)
        for tau in taus:
            residual = params.T1 - tau
            if residual <= eps_floor:
                # A pulse born numerically at the deadline has a vanishing
                # life span; eq. (4.2) sets f(1) = 0, so it never
                # contributes and is skipped to avoid a 0**(negative) blow-up.
                continue
            # Snap the birth time to the nearest grid point on (possibly
            # non-uniform) t_grid, not a fixed-dt round, since steps vary.
            idx = int(np.searchsorted(t, tau))
            idx = min(max(idx, 0), n_steps)
            c_k = residual ** (params.q - 1.5)
            w_tau = W[i, idx]
            A_path[i, idx:] += c_k
            B_path[i, idx:] += c_k * w_tau

    U = (params.T1 - t)[None, :] * (A_path * W - B_path)
    sigma = response_a(U, params.sigma0, params.eps)
    V = sigma ** 2

    log_S = np.empty((n_paths, n_steps + 1))
    log_S[:, 0] = np.log(np.broadcast_to(np.asarray(S_start, dtype=float), (n_paths,)))
    for k in range(n_steps):
        log_S[:, k + 1] = log_S[:, k] + sigma[:, k] * dW[:, k] - 0.5 * V[:, k] * dt[k]
    S = np.exp(log_S)

    return {
        "t": t,
        "W": W,
        "U": U,
        "sigma": sigma,
        "V": V,
        "S": S,
        "A": A_path,
        "B": B_path,
        "n_pulses": n_pulses,
        "dt": dt,
    }


def simulate_grid(
    params: PulseParams,
    n_paths: int,
    t_start: float,
    t_end: float,
    n_steps: int,
    rng: np.random.Generator,
    W_start: np.ndarray | float = 0.0,
    S_start: np.ndarray | float = 1.0,
    A0: np.ndarray | float = 0.0,
    B0: np.ndarray | float = 0.0,
) -> dict:
    """Simulate the pulse model on a uniform grid over ``[t_start, t_end]``.

    Thin wrapper around ``simulate_on_times`` for the common uniform-grid
    case (used for nested inner-path pricing where the horizon is short and
    a uniform grid is adequate).
    """
    t_grid = np.linspace(t_start, t_end, n_steps + 1)
    return simulate_on_times(params, n_paths, t_grid, rng, W_start, S_start, A0, B0)
