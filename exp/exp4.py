"""Experiment 4: admissibility of the summed hedge (paper, Section 2.2, Theorem 2.1).

Two setups, both reusing the shared ``src`` hedge/model pipeline:

Setup A (admissible, Theorem 2.1(ii)): a deterministic, time-varying
volatility schedule (``src.smooth_vol_model.simulate_deterministic_vol_on_times``)
makes ``V`` deterministic, so the weighted Hoelder seminorm ``[V]_{H0}`` and
``inf V`` are deterministic; capping the stock at a high deterministic level
``S_cap`` gives a deterministic bound ``g`` on ``G``. Theorem 2.1(ii)'s proof
gives the explicit bound

    X_u^{(N)} >= -4 C g * sum_{n=n0}^infty n^{-1-(H0-H)} =: -b,

with ``C = (2 sqrt(2 pi))^{-1} int_0^1 x^{H0} (1-x)^{-1/2} dx`` (paper,
Theorem 2.1 proof, display after eq. 2.5). This experiment verifies the
simulated wealth never breaches ``-b``.

Setup B (inadmissible, Section 4): the Section 4 single-deadline pulse
model (reusing ``src.pulse_model``, as in Experiment 2) has ``G`` finite
almost surely but ``E[G] = infinity`` (Theorem 2.1(i) applied to the
power-law skew of Theorem 4.1(iii)); the wealth ``X_{t_N}`` diverges to
``+infinity`` almost surely while ``E[X_{t_N}] = 0`` for every ``N``
(eq. 4.14), and ``E[X_{t_N}^-] -> infinity``, which is inconsistent with
any deterministic lower bound.

Run: ``python -m exp.exp4`` (reduced configuration) or
``python -m exp.exp4 --full`` (paper-scale configuration).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import zeta

from src import config as cfg
from src import hedge
from src import pulse_model as pm
from src import smooth_vol_model as svm

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def _select(full: bool, paper_val, run_val):
    return paper_val if full else run_val


def run_setup_a(full: bool = False) -> tuple[dict, np.ndarray, float]:
    """Setup A: deterministic, bounded G -- verifies the common lower bound (2.4)."""
    sigma0, amplitude, period, T = cfg.EXP4A_SIGMA0, cfg.EXP4A_AMPLITUDE, cfg.EXP4A_PERIOD, cfg.EXP4A_T
    H, H0, c = cfg.EXP4A_H, cfg.EXP4A_H0, cfg.EXP4A_C
    n0 = cfg.EXP4A_N0
    n_max = _select(full, cfg.EXP4A_NMAX_PAPER, cfg.EXP4A_NMAX_RUN)
    n_paths = _select(full, cfg.EXP4A_N_PATHS_PAPER, cfg.EXP4A_N_PATHS_RUN)
    n_steps = cfg.EXP4A_N_STEPS
    k_cap = cfg.EXP4A_S_CAP_SIGMAS
    assert 0.0 < H < H0 < 0.5

    rng = np.random.default_rng(cfg.RANDOM_SEED + 400)

    n_values = np.arange(n0, n_max + 1)
    t_n_values = hedge.trading_dates(n0, n_max, T)
    aux_grid = np.linspace(0.0, T, n_steps + 1)
    t = np.union1d(aux_grid, np.union1d(t_n_values, np.array([0.0, T])))
    idx_tn_values = np.searchsorted(t, t_n_values)
    assert np.all(t[idx_tn_values] == t_n_values)
    idx_T = len(t) - 1

    outer = svm.simulate_deterministic_vol_on_times(n_paths, t, sigma0, amplitude, period, rng)
    S, V_det = outer["S"], outer["V_t_deterministic"]

    # Deterministic bound g on G = [V]_{H0} * sup S / sqrt(inf V) (paper,
    # Section 2.2): V is a fixed function of time here, so its Hoelder
    # seminorm and infimum are deterministic; S is capped at a high
    # deterministic level S_cap (k_cap standard deviations of log S_T) to
    # obtain a deterministic bound on sup S (not specified by the paper,
    # which gives no concrete model for Setup A).
    holder_V = hedge.weighted_holder_seminorm(V_det, t, H0, subsample=min(len(t), 1000))
    inf_V = float(np.min(V_det))
    S_cap = float(np.exp(k_cap * sigma0 * np.sqrt(T)))  # S_0 = 1
    g = holder_V * S_cap / np.sqrt(inf_V)
    C_const = pm.pulse_error_constant(H0)  # C = (2 sqrt(2pi))^{-1} B(H0+1, 1/2), paper Thm 2.1 proof
    tail_sum = float(zeta(1.0 + (H0 - H), n0))  # sum_{n=n0}^infty n^{-1-(H0-H)} (Hurwitz zeta)
    b_bound = 4.0 * C_const * g * tail_sum

    weights = np.power(n_values.astype(float), H - 0.5)
    cumulative_wealth = np.zeros((n_paths, len(t)))
    running_min = np.full(n_paths, np.inf)
    for j, (n, idx_tn) in enumerate(zip(n_values, idx_tn_values)):
        S_tn = S[:, idx_tn]
        K_n, K_n_prime, w_n = hedge.strikes(S_tn, c, np.full(n_paths, n))
        sigma_tn = float(np.sqrt(V_det[idx_tn]))
        wealth_n, _D_n = hedge.hedge_wealth_path_deterministic_vol(
            t, S, V_det, int(idx_tn), K_n, K_n_prime, w_n, sigma_tn, T,
        )
        cumulative_wealth[:, idx_tn:idx_T + 1] += weights[j] * wealth_n
        running_min = np.minimum(running_min, cumulative_wealth.min(axis=1))

    X_terminal = cumulative_wealth[:, idx_T]  # X_T^{(n_max)}, converging to lim Y_N (Thm 2.1(ii))
    frac_S_within_cap = float(np.mean(np.max(S, axis=1) <= S_cap))
    bound_violation_fraction = float(np.mean(running_min < -b_bound - 1e-8))

    summary = {
        "H": H, "H0": H0, "n0": n0, "n_max": n_max, "n_paths": n_paths,
        "deterministic_bound_g": g,
        "deterministic_bound_b": b_bound,
        "frac_paths_S_within_cap": frac_S_within_cap,
        "running_min_X_mean": float(np.mean(running_min)),
        "running_min_X_worst": float(np.min(running_min)),
        "bound_violation_fraction": bound_violation_fraction,
        "X_terminal_mean": float(np.mean(X_terminal)),
        "X_terminal_all_finite": bool(np.all(np.isfinite(X_terminal))),
    }
    return summary, running_min, b_bound


def run_setup_b(full: bool = False) -> tuple[dict, np.ndarray, np.ndarray]:
    """Setup B: the Section 4 pulse model -- G finite a.s. but E[G] = infinity, inadmissible."""
    n0 = cfg.EXP4B_N0
    n_max = _select(full, cfg.EXP4B_NMAX_PAPER, cfg.EXP4B_NMAX_RUN)
    n_paths = _select(full, cfg.EXP4B_N_PATHS_PAPER, cfg.EXP4B_N_PATHS_RUN)
    n_outer_steps = cfg.EXP4B_N_OUTER_STEPS
    c, T1, H0 = cfg.EXP4B_C, cfg.EXP4B_T1, cfg.EXP4B_H0

    params = pm.PulseParams(
        p=cfg.EXP4B_P, q=cfg.EXP4B_Q, T1=T1, ell=cfg.EXP4B_ELL,
        sigma0=cfg.EXP4B_SIGMA0, eps=cfg.EXP4B_EPS,
    )
    H = params.H
    assert 0.0 < H < H0 < 0.5

    rng = np.random.default_rng(cfg.RANDOM_SEED + 401)
    n_values = np.arange(n0, n_max + 1)
    t_n_values = hedge.trading_dates(n0, n_max, T1)
    aux_grid = np.linspace(0.0, T1, n_outer_steps + 1)
    t = np.union1d(aux_grid, np.union1d(t_n_values, np.array([0.0, T1])))
    idx_tn_values = np.searchsorted(t, t_n_values)
    assert np.all(t[idx_tn_values] == t_n_values)

    outer = pm.simulate_on_times(params, n_paths, t, rng)
    S, U, V = outer["S"], outer["U"], outer["V"]
    sigma_all = np.sqrt(np.maximum(V, 1e-12))

    X_tN = np.zeros((len(n_values), n_paths))
    weights = np.power(n_values.astype(float), H - 0.5)
    for j, (n, idx_tn) in enumerate(zip(n_values, idx_tn_values)):
        S_tn = S[:, idx_tn]
        U_tn = U[:, idx_tn]
        v_n, alpha_n = pm.skew_params(params, U_tn)
        K_n, K_n_prime, w_n = hedge.strikes(S_tn, c, np.full(n_paths, n))
        D_n = hedge.premium_asymptotic(v_n, alpha_n, S_tn, c, np.full(n_paths, n), H)
        sigma_tn = sigma_all[:, idx_tn]
        wealth_path_n = hedge.hedge_wealth_path(t, S, idx_tn, K_n, K_n_prime, w_n, sigma_tn, T1, D_n)
        for jN in range(j, len(n_values)):
            idx_tN = idx_tn_values[jN]
            col = idx_tN - idx_tn
            X_tN[jN] += weights[j] * wealth_path_n[:, col]

    X_tN_mean = np.mean(X_tN, axis=1)
    X_tN_neg_mean = np.mean(np.maximum(-X_tN, 0.0), axis=1)

    G_per_path = np.array([hedge.weighted_G(V[i], S[i], t, H0, subsample=300) for i in range(n_paths)])
    sample_sizes = [m for m in cfg.EXP4B_G_SAMPLE_SIZES if m <= n_paths] or [n_paths]
    running_mean_G = [float(np.mean(G_per_path[:m])) for m in sample_sizes]

    summary = {
        "H": H, "H0": H0, "n0": n0, "n_max": n_max, "n_paths": n_paths,
        "X_tN_mean_max_abs": float(np.max(np.abs(X_tN_mean))),
        "X_tN_neg_part_mean_first": float(X_tN_neg_mean[0]),
        "X_tN_neg_part_mean_last": float(X_tN_neg_mean[-1]),
        "X_tN_neg_part_increasing": bool(X_tN_neg_mean[-1] > X_tN_neg_mean[0]),
        "G_all_finite": bool(np.all(np.isfinite(G_per_path))),
        "G_sample_sizes": sample_sizes,
        "G_running_mean": running_mean_G,
        "G_running_mean_increasing": bool(running_mean_G[-1] > running_mean_G[0]),
    }
    return summary, X_tN, X_tN_neg_mean


def run(full: bool = False) -> dict:
    summary_a, running_min_a, b_bound = run_setup_a(full)
    summary_b, X_tN_b, X_tN_neg_mean_b = run_setup_b(full)

    summary = {"experiment": "exp4", "full_config": full, "setup_A": summary_a, "setup_B": summary_b}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "exp4_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    sample_a = min(100, running_min_a.size)
    axes[0].hist(running_min_a[:sample_a], bins=20, color="seagreen", edgecolor="black")
    axes[0].axvline(-b_bound, color="red", linestyle="--", linewidth=2.0, label=f"-b = {-b_bound:.3g}")
    axes[0].set_xlabel(r"$\inf_N \inf_u X_u^{(N)}$ per path")
    axes[0].set_ylabel("count")
    axes[0].set_title("Setup A: common lower bound (admissible)")
    axes[0].legend()

    n_values_b = np.arange(summary_b["n0"], summary_b["n_max"] + 1)
    axes[1].plot(n_values_b, X_tN_neg_mean_b, label=r"$E[X_{t_N}^-]$")
    axes[1].set_xlabel("N")
    axes[1].set_ylabel(r"mean negative part")
    axes[1].set_title("Setup B: unbounded negative part (inadmissible)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp4_admissibility.png", dpi=150)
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
