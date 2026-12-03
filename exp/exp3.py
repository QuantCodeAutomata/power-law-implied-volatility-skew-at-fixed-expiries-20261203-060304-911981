"""Experiment 3: almost-every-maturity restriction on the power-law skew.

Replicates Fukasawa (2021, Theorem 3.1 / Corollary 3.2): under a martingale
pricing model with spot volatility ``sigma`` that is (deterministically)
``gamma``-Hoelder continuous for some ``gamma > H``, the ``H``-power-law
implied-volatility skew (2.1) can hold almost surely only on a Lebesgue-null
set of deterministic expiries. For almost every expiry ``T``,

    sup_{|z|<=M} |I(T-theta, T, z sqrt(theta)) - sigma_{T-theta}| = o_omega(theta^H)

as ``theta -> 0``, i.e. the implied volatility converges to spot volatility
strictly faster than the ``H``-power law.

Concrete model: the OU-driven log-volatility construction of
``src.smooth_vol_model.simulate_ou_on_times`` (``sigma_t = sigma0 exp(X_t)``,
``X`` an Ornstein-Uhlenbeck process), which is almost surely Hoelder
continuous of every order ``gamma < 1/2`` -- in particular of the tested
order ``gamma = EXP3_GAMMA > H``, instantiating the hypothesis "sigma
adapted, continuous, strictly positive and almost surely gamma-Hoelder" of
Theorem 3.1 (the paper does not prescribe a concrete model for this
theorem; the OU-driven construction above is used instead).

For a dense sample of expiries ``T_k``, a grid of decreasing ``theta`` and
several log-moneyness ``z``, the implied volatility at
``(T_k - theta, T_k, z sqrt(theta))`` is computed by nested Monte Carlo
(``src.nested_pricing``) and inverted against Black-Scholes. A log-log
regression of ``sup_z |I - sigma_{T_k-theta}|`` on ``theta`` estimates the
decay exponent ``beta(T_k)``; the paper's restriction predicts
``beta(T_k) > H`` for Lebesgue-almost every ``T_k``.

Run: ``python -m exp.exp3`` (reduced configuration) or
``python -m exp.exp3 --full`` (paper-scale configuration).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import config as cfg
from src import nested_pricing as npx
from src import smooth_vol_model as svm

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def _select(full: bool, paper_val, run_val):
    return paper_val if full else run_val


def run(full: bool = False) -> dict:
    H = cfg.EXP3_H
    gamma = cfg.EXP3_GAMMA
    assert gamma > H, "model Hoelder order must exceed the tested exponent H (paper, Theorem 3.1)"
    L = cfg.EXP3_L
    kappa, nu, sigma0 = cfg.EXP3_KAPPA, cfg.EXP3_NU, cfg.EXP3_SIGMA0
    M = cfg.EXP3_M_VALUE
    n_paths = _select(full, cfg.EXP3_N_PATHS_PAPER, cfg.EXP3_N_PATHS_RUN)
    n_expiries = _select(full, cfg.EXP3_N_EXPIRIES_PAPER, cfg.EXP3_N_EXPIRIES_RUN)
    theta_grid = np.array(sorted(cfg.EXP3_THETA_GRID, reverse=True), dtype=float)
    n_inner = cfg.EXP3_N_INNER_PATHS
    n_inner_steps = cfg.EXP3_N_INNER_STEPS
    n_z = cfg.EXP3_N_Z
    n_outer_steps = cfg.EXP3_N_OUTER_STEPS

    theta_max = float(theta_grid[0])
    assert theta_max < L, "theta_max must leave room for expiries within (0, L]"

    rng = np.random.default_rng(cfg.RANDOM_SEED + 300)

    # Dense sample of expiries in (theta_max, L] (paper data_requirements:
    # "100-1000 equally spaced points"); the lower end leaves room for the
    # largest theta so every T_k - theta observation time stays positive.
    T_values = np.linspace(theta_max * 1.05, L, n_expiries)

    # One shared, non-uniform grid over [0, L]: a dense auxiliary mesh (for
    # path/Hoelder resolution away from the observation times) union the
    # exact observation times T_k - theta for every expiry and theta, as in
    # exp1/exp2 (trading/observation times otherwise fall off-grid).
    obs_times = (T_values[:, None] - theta_grid[None, :]).ravel()
    assert np.all(obs_times > 0.0), "every observation time T_k - theta must be positive"
    aux_grid = np.linspace(0.0, L, n_outer_steps + 1)
    t = np.union1d(aux_grid, np.union1d(obs_times, np.array([0.0, L])))
    idx_obs = np.searchsorted(t, obs_times).reshape(n_expiries, len(theta_grid))
    assert np.allclose(t[idx_obs], obs_times.reshape(n_expiries, len(theta_grid)))

    outer = svm.simulate_ou_on_times(n_paths, t, kappa, nu, sigma0, rng)
    S, X, sigma = outer["S"], outer["X"], outer["sigma"]

    z_values = np.linspace(-M, M, n_z)
    deltaI = np.full((n_paths, n_expiries, len(theta_grid)), np.nan)

    for p in range(n_paths):
        for k in range(n_expiries):
            T_k = float(T_values[k])
            for j, theta in enumerate(theta_grid):
                idx = int(idx_obs[k, j])
                t_obs = float(t[idx])
                S_obs = float(S[p, idx])
                X_obs = float(X[p, idx])
                sigma_obs = float(sigma[p, idx])

                def sim_terminal(n_inner_paths, t_start, t_end, n_steps, rr, _X=X_obs, _S=S_obs):
                    inner = svm.simulate_ou_on_times(
                        n_inner_paths, np.linspace(t_start, t_end, n_steps + 1),
                        kappa, nu, sigma0, rr, X_start=_X, S_start=_S,
                    )
                    return inner["S"][:, -1]

                ivs = npx.nested_implied_vols(
                    sim_terminal, n_inner, t_obs, T_k, n_inner_steps, rng, S_obs, z_values,
                )
                deltaI[p, k, j] = float(np.max(np.abs(ivs - sigma_obs)))

    # Decay exponent beta(T_k) per (path, expiry): slope of log(deltaI) on log(theta).
    log_theta = np.log(theta_grid)
    beta = np.full((n_paths, n_expiries), np.nan)
    for p in range(n_paths):
        for k in range(n_expiries):
            y = deltaI[p, k, :]
            valid = np.isfinite(y) & (y > 0.0)
            if valid.sum() >= 2:
                slope, _ = np.polyfit(log_theta[valid], np.log(y[valid]), 1)
                beta[p, k] = slope

    beta_flat = beta.ravel()
    valid_beta = beta_flat[np.isfinite(beta_flat)]
    # The power law (2.1) "holds" at T_k when the measured decay is no faster
    # than theta^H, i.e. beta(T_k) <= H; Corollary 3.2 predicts this only for
    # a Lebesgue-null (here: negligible-fraction) set of expiries.
    frac_power_law_holds = float(np.mean(valid_beta <= H + 1e-6))
    frac_faster_than_H = float(np.mean(valid_beta > H))
    mean_beta = float(np.mean(valid_beta))
    median_beta = float(np.median(valid_beta))

    summary = {
        "experiment": "exp3",
        "full_config": full,
        "H": H, "gamma": gamma,
        "n_paths": n_paths, "n_expiries": n_expiries,
        "theta_grid": theta_grid.tolist(),
        "mean_beta": mean_beta,
        "median_beta": median_beta,
        "frac_beta_greater_than_H": frac_faster_than_H,
        "frac_power_law_holds_beta_leq_H": frac_power_law_holds,
        "n_valid_beta_estimates": int(valid_beta.size),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "exp3_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.hist(valid_beta, bins=20, color="steelblue", edgecolor="black")
    ax.axvline(H, color="red", linestyle="--", linewidth=2.0, label=f"H = {H}")
    ax.set_xlabel(r"estimated decay exponent $\beta(T_k)$")
    ax.set_ylabel("count (over paths x expiries)")
    ax.set_title("IV-to-spot-vol convergence rate across expiries (Theorem 3.1)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp3_beta_distribution.png", dpi=150)
    plt.close(fig)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="run the paper-scale configuration")
    args = parser.parse_args()
    summary = run(full=args.full)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
