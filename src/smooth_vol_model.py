"""Smooth stochastic/deterministic volatility models used for Sections 3 and 2.2.

Two constructions, both custom (paper Sections 2.2 and 3 do not prescribe a
concrete model; this is recorded as an assumption):

* ``simulate_ou_grid``: an Ornstein-Uhlenbeck log-volatility factor,
  ``sigma_t = sigma0 * exp(X_t)``, with ``dX_t = -kappa X_t dt + nu dB_t``.
  Since ``exp`` is locally Lipschitz and ``X`` is almost surely bounded on a
  compact interval, ``sigma`` inherits the Brownian-motion-type almost-sure
  Hoelder regularity of every order ``gamma < 1/2`` from ``X`` -- the
  hypothesis "sigma adapted, continuous, strictly positive and almost
  surely gamma-Hoelder on [0, L] for some deterministic gamma > H" of
  Theorem 3.1. No listed library provides this exact bespoke construction
  with an exponential link, so it is implemented directly with ``numpy``.
* ``simulate_deterministic_vol_grid``: a purely time-deterministic smooth
  volatility ``sigma(t) = sigma0 (1 + b sin(2 pi t / L))``, whose spot
  variance is a fixed, Lipschitz (hence Hoelder of every order, including
  any ``H0 < 1/2``) function with a deterministic Hoelder seminorm, used to
  instantiate the deterministic weighted-seminorm bound ``G <= g`` of
  Theorem 2.1(ii) (Section 2.2), which the paper leaves without a concrete
  example.
"""

from __future__ import annotations

import numpy as np


def simulate_ou_grid(
    n_paths: int,
    t_start: float,
    t_end: float,
    n_steps: int,
    kappa: float,
    nu: float,
    sigma0: float,
    rng: np.random.Generator,
    X_start: np.ndarray | float = 0.0,
    S_start: np.ndarray | float = 1.0,
) -> dict:
    """Simulate sigma_t = sigma0 * exp(X_t), X an OU process, and S via dS/S = sigma dW.

    The same Brownian motion driving the log-vol factor ``X`` also drives
    the stock (single-factor model); this keeps the construction simple
    while preserving the Hoelder-regularity property that Theorem 3.1
    requires of ``sigma`` alone.
    """
    dt = (t_end - t_start) / n_steps
    t = t_start + dt * np.arange(n_steps + 1)
    dB = rng.normal(0.0, np.sqrt(dt), size=(n_paths, n_steps))

    X = np.empty((n_paths, n_steps + 1))
    X[:, 0] = X_start
    for k in range(n_steps):
        X[:, k + 1] = X[:, k] - kappa * X[:, k] * dt + nu * dB[:, k]

    sigma = sigma0 * np.exp(X)
    V = sigma ** 2

    log_S = np.empty((n_paths, n_steps + 1))
    log_S[:, 0] = np.log(np.broadcast_to(np.asarray(S_start, dtype=float), (n_paths,)))
    for k in range(n_steps):
        log_S[:, k + 1] = log_S[:, k] + sigma[:, k] * dB[:, k] - 0.5 * V[:, k] * dt
    S = np.exp(log_S)

    return {"t": t, "X": X, "sigma": sigma, "V": V, "S": S, "dt": dt, "dW": dB}


def simulate_deterministic_vol_grid(
    n_paths: int,
    t_start: float,
    t_end: float,
    n_steps: int,
    sigma0: float,
    amplitude: float,
    period: float,
    rng: np.random.Generator,
    S_start: np.ndarray | float = 1.0,
) -> dict:
    """GBM-type paths under a fixed deterministic volatility schedule sigma(t).

    ``sigma(t) = sigma0 * (1 + amplitude * sin(2 pi t / period))`` is the
    same function on every path, so ``V_t = sigma(t)**2`` and its Hoelder
    seminorm are deterministic (Section 2.2 construction described above).
    """
    dt = (t_end - t_start) / n_steps
    t = t_start + dt * np.arange(n_steps + 1)
    sigma_t = sigma0 * (1.0 + amplitude * np.sin(2.0 * np.pi * t / period))
    V_t = sigma_t ** 2
    dW = rng.normal(0.0, np.sqrt(dt), size=(n_paths, n_steps))

    log_S = np.empty((n_paths, n_steps + 1))
    log_S[:, 0] = np.log(np.broadcast_to(np.asarray(S_start, dtype=float), (n_paths,)))
    for k in range(n_steps):
        log_S[:, k + 1] = log_S[:, k] + sigma_t[k] * dW[:, k] - 0.5 * V_t[k] * dt
    S = np.exp(log_S)

    sigma_path = np.broadcast_to(sigma_t, (n_paths, n_steps + 1))
    V_path = np.broadcast_to(V_t, (n_paths, n_steps + 1))
    return {"t": t, "sigma": sigma_path, "V": V_path, "S": S, "dt": dt, "dW": dW,
            "sigma_t_deterministic": sigma_t, "V_t_deterministic": V_t}
