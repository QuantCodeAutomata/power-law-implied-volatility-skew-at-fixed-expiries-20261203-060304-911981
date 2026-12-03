"""Experiment 2: volatility-pulse model with a prescribed deadline expiry.

Replicates Fukasawa (2021, Section 4): a single-deadline pulse model
``U_t = sum`` of active pulses, ``sigma_t = a(U_t)`` with the concrete
response ``a(u) = sigma0 (1 - eps tanh u)`` (eq. 4.13). Verifies:

(i)   ``U``, ``sigma``, ``V`` are empirically Hoelder continuous of every
      order ``gamma < 1/2`` (Theorem 4.1(i));
(ii)  the implied-volatility skew at the prescribed deadline follows the
      ``H``-power law with coefficient ``alpha_* = -eps ell c_{H,f}`` (eq. 4.9,
      4.13);
(iii) the hedge wealth at trading dates ``X_{t_N}`` diverges to ``+infinity``
      almost surely while ``E[X_{t_N}] = 0`` for every ``N`` (Section 4,
      Theorem 2.1(ii) applied to the pulse model);
(iv)  the expected number of pulse activations ``E[N_{T_1}] = ell T_1^p / p``
      is finite (eq. 4.7).

Run: ``python -m exp.exp2`` (reduced configuration) or
``python -m exp.exp2 --full`` (paper-scale configuration).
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
from src import hedge
from src import nested_pricing as npx
from src import pulse_model as pm

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def _select(full: bool, paper_val, run_val):
    return paper_val if full else run_val


def _holder_seminorm_scan(values: np.ndarray, t: np.ndarray, orders, subsample: int = 300) -> dict:
    """[values]_{gamma} for each gamma in ``orders``, averaged over a few paths."""
    out = {}
    for gamma in orders:
        seminorms = [hedge.weighted_holder_seminorm(values[i], t, gamma, subsample=subsample)
                     for i in range(values.shape[0])]
        out[gamma] = {"mean": float(np.mean(seminorms)), "max": float(np.max(seminorms)),
                      "all_finite": bool(np.all(np.isfinite(seminorms)))}
    return out


def run(full: bool = False) -> dict:
    n_outer_paths = _select(full, cfg.EXP2_N_OUTER_PATHS_PAPER, cfg.EXP2_N_OUTER_PATHS_RUN)
    n_outer_steps = cfg.EXP2_N_OUTER_STEPS
    n0 = cfg.EXP2_N0
    n_max = _select(full, cfg.EXP2_NMAX_PAPER, cfg.EXP2_NMAX_RUN)
    n_inner = cfg.EXP2_N_INNER_PATHS_RUN
    n_inner_steps = cfg.EXP2_N_INNER_STEPS
    c = cfg.EXP2_C
    T1 = cfg.EXP2_T1

    params = pm.PulseParams(
        p=cfg.EXP2_P, q=cfg.EXP2_Q, T1=T1, ell=cfg.EXP2_ELL,
        sigma0=cfg.EXP2_SIGMA0, eps=cfg.EXP2_EPS,
    )
    H = params.H
    assert 0.0 < H < 0.5, "H = p + q must lie in (0, 1/2) (paper, eq. 4.1 and Section 4)"

    rng = np.random.default_rng(cfg.RANDOM_SEED + 100)

    # (i) Hoelder regularity: simulate on a uniform grid over the full horizon [0, L=T1].
    outer = pm.simulate_grid(params, n_outer_paths, 0.0, T1, n_outer_steps, rng)
    t_full, U, sigma, V, S = outer["t"], outer["U"], outer["sigma"], outer["V"], outer["S"]
    holder_U = _holder_seminorm_scan(U, t_full, cfg.EXP2_HOLDER_ORDERS)
    holder_sigma = _holder_seminorm_scan(sigma, t_full, cfg.EXP2_HOLDER_ORDERS)
    holder_V = _holder_seminorm_scan(V, t_full, cfg.EXP2_HOLDER_ORDERS)

    # (iv) expected pulse count, from the realised arrival counts.
    n_pulses_per_path = outer["n_pulses"]
    mean_n_pulses = float(np.mean(n_pulses_per_path))
    expected_n_pulses = pm.expected_pulse_count(params.ell, T1, params.p)

    # (ii) implied-volatility skew at the prescribed deadline T1: sample a
    # handful of paths, observe shortly before T1 (theta -> 0), invert BS at
    # several log-moneyness z and fit I ~= sigma_* + alpha_* z theta^H.
    n_skew_paths = min(cfg.EXP2_N_SKEW_VALIDATION_PATHS, n_outer_paths)
    theta = cfg.EXP2_SKEW_THETA
    z_values = np.linspace(-cfg.EXP2_SKEW_M, cfg.EXP2_SKEW_M, cfg.EXP2_SKEW_N_Z)
    skew_rng = np.random.default_rng(cfg.RANDOM_SEED + 101)
    alpha_hats, sigma_star_hats = [], []
    for i in range(n_skew_paths):
        t_obs = T1 - theta
        idx_obs = int(np.searchsorted(t_full, t_obs))
        S_obs, W_obs = float(S[i, idx_obs]), float(outer["W"][i, idx_obs])
        A_obs, B_obs = float(outer["A"][i, idx_obs]), float(outer["B"][i, idx_obs])

        def sim_terminal(n_paths, t_start, t_end, n_steps, rr, _A=A_obs, _B=B_obs, _W=W_obs, _S=S_obs):
            inner = pm.simulate_grid(params, n_paths, t_start, t_end, n_steps, rr,
                                      W_start=_W, S_start=_S, A0=_A, B0=_B)
            return inner["S"][:, -1]

        ivs = npx.nested_implied_vols(sim_terminal, n_inner, t_obs, T1, n_inner_steps, skew_rng, S_obs, z_values)
        slope, intercept = np.polyfit(z_values, ivs, 1)
        alpha_hats.append(slope / theta ** H)
        sigma_star_hats.append(intercept)
    alpha_hat_mean = float(np.mean(alpha_hats))
    sigma_star_hat_mean = float(np.mean(sigma_star_hats))
    alpha_star_theory = params.alpha_star

    # (iii) hedge wealth at trading dates X_{t_N} = sum_{n=n0}^N n^{H-1/2} X_{t_N}^n.
    # Sampled exactly at t_n = T1 - 1/n (crowding towards T1), as in exp1.
    n_values = np.arange(n0, n_max + 1)
    t_n_values = hedge.trading_dates(n0, n_max, T1)
    aux_grid = np.linspace(0.0, T1, n_outer_steps + 1)
    t_wealth = np.union1d(aux_grid, np.union1d(t_n_values, np.array([0.0, T1])))
    idx_tn_values = np.searchsorted(t_wealth, t_n_values)
    assert np.all(t_wealth[idx_tn_values] == t_n_values)

    wealth_outer = pm.simulate_on_times(params, n_outer_paths, t_wealth, rng)
    Sw, Uw, Vw = wealth_outer["S"], wealth_outer["U"], wealth_outer["V"]
    sigma_tn_all = np.sqrt(np.maximum(Vw, 1e-12))

    # X_{t_N} tallies, for every N in n_values, the market value at t_N of
    # every hedge n <= N: for n < N the hedge has matured past inception
    # (idx_tn <= idx_tN) and its value is read off hedge_wealth_path; for
    # n = N the hedge has just been opened and contributes exactly 0.
    X_tN = np.zeros((len(n_values), n_outer_paths))
    weights = np.power(n_values.astype(float), H - 0.5)
    for j, (n, idx_tn) in enumerate(zip(n_values, idx_tn_values)):
        S_tn = Sw[:, idx_tn]
        U_tn = Uw[:, idx_tn]
        v_n, alpha_n = pm.skew_params(params, U_tn)
        K_n, K_n_prime, w_n = hedge.strikes(S_tn, c, np.full(n_outer_paths, n))
        D_n = hedge.premium_asymptotic(v_n, alpha_n, S_tn, c, np.full(n_outer_paths, n), H)
        sigma_tn = sigma_tn_all[:, idx_tn]
        wealth_path_n = hedge.hedge_wealth_path(t_wealth, Sw, idx_tn, K_n, K_n_prime, w_n, sigma_tn, T1, D_n)
        # Accumulate weight_n * X_u^n at every later trading date t_N (N >= n).
        for jN in range(j, len(n_values)):
            idx_tN = idx_tn_values[jN]
            col = idx_tN - idx_tn
            X_tN[jN] += weights[j] * wealth_path_n[:, col]

    X_tN_mean = np.mean(X_tN, axis=1)
    X_tN_neg_part_mean = np.mean(np.maximum(-X_tN, 0.0), axis=1)
    X_terminal = X_tN[-1]
    frac_positive_terminal = float(np.mean(X_terminal > 0.0))
    frac_increasing_tail = float(np.mean(X_tN[-1] > X_tN[len(n_values) // 2]))

    summary = {
        "experiment": "exp2",
        "full_config": full,
        "H": H, "p": params.p, "q": params.q, "T1": T1,
        "n_outer_paths": n_outer_paths, "n0": n0, "n_max": n_max,
        "holder_seminorm_U": holder_U,
        "holder_seminorm_sigma": holder_sigma,
        "holder_seminorm_V": holder_V,
        "expected_n_pulses_theory": expected_n_pulses,
        "mean_n_pulses_empirical": mean_n_pulses,
        "skew_alpha_hat_mean": alpha_hat_mean,
        "skew_alpha_star_theory": alpha_star_theory,
        "skew_alpha_sign_matches": bool(np.sign(alpha_hat_mean) == np.sign(alpha_star_theory)),
        "skew_sigma_star_hat_mean": sigma_star_hat_mean,
        "skew_sigma_star_theory": params.sigma_star,
        "X_tN_mean_at_Nmax": float(X_tN_mean[-1]),
        "X_tN_mean_max_abs_over_N": float(np.max(np.abs(X_tN_mean))),
        "X_tN_neg_part_mean_first": float(X_tN_neg_part_mean[0]),
        "X_tN_neg_part_mean_last": float(X_tN_neg_part_mean[-1]),
        "X_tN_terminal_frac_positive": frac_positive_terminal,
        "X_tN_frac_increasing_second_half": frac_increasing_tail,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "exp2_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    sample = min(30, n_outer_paths)
    for i in range(sample):
        axes[0].plot(n_values, X_tN[:, i], alpha=0.4, linewidth=0.8)
    axes[0].plot(n_values, np.mean(X_tN, axis=1), color="black", linewidth=2.0, label="mean over paths")
    axes[0].set_xlabel("N"); axes[0].set_ylabel(r"$X_{t_N}$")
    axes[0].set_title("Pulse-model hedge wealth at trading dates")
    axes[0].legend()

    axes[1].plot(n_values, X_tN_neg_part_mean, label=r"$E[X_{t_N}^-]$")
    axes[1].set_xlabel("N"); axes[1].set_ylabel(r"mean negative part")
    axes[1].set_title("Expected negative part of wealth (inadmissibility)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp2_pulse_model.png", dpi=150)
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
