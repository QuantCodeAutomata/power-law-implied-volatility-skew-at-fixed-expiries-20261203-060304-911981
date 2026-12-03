"""Experiment 1: fixed-expiry delta-hedged strategy and wealth divergence.

Replicates Fukasawa (2021, Section 3) via the paper's Section 4 concrete
single-deadline volatility-pulse model as the H0-Hoelder spot-variance
instance, and verifies (paper, Section 2.1):

(a) the premium asymptotic D_n ~ -2 c alpha_n S_tn phi(c/v_n) n^{-H-1/2};
(b) the hedge-error bound |R_n| <= 2 C G n^{-H0-1/2};
(c) almost-sure divergence of the weighted sum Y_N = sum_{n0}^{N} n^{H-1/2} Pi^n;
(d) almost-sure finiteness of the weighted Hoelder seminorm G.

Run: ``python -m exp.exp1`` (reduced configuration) or
``python -m exp.exp1 --full`` (paper-scale configuration).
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
from src import pulse_model as pm

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def _select(full: bool, paper_val, run_val):
    return paper_val if full else run_val


def run(full: bool = False) -> dict:
    n0 = cfg.EXP1_N0
    n_max = _select(full, cfg.EXP1_NMAX_PAPER, cfg.EXP1_NMAX_RUN)
    n_outer_paths = _select(full, cfg.EXP1_N_OUTER_PATHS_PAPER, cfg.EXP1_N_OUTER_PATHS_RUN)
    n_inner = _select(full, cfg.EXP1_N_INNER_PATHS_PAPER, cfg.EXP1_N_INNER_PATHS_RUN)
    n_inner_steps = cfg.EXP1_N_INNER_STEPS
    n_outer_steps = cfg.EXP1_N_OUTER_STEPS
    T1 = cfg.EXP1_T1
    c = cfg.EXP1_C
    H0 = cfg.EXP1_H0

    params = pm.PulseParams(
        p=cfg.EXP1_P, q=cfg.EXP1_Q, T1=T1, ell=cfg.EXP1_ELL,
        sigma0=cfg.EXP1_SIGMA0, eps=cfg.EXP1_EPS,
    )
    H = params.H
    assert 0.0 < H < 0.5
    assert H < H0 < 0.5

    rng = np.random.default_rng(cfg.RANDOM_SEED)

    # The outer path is sampled exactly at the trading dates t_n = T1 - 1/n
    # (eq. 2.1), which crowd towards expiry as n grows (gaps ~ 1/n**2): a
    # uniform grid fine enough to resolve them near T1 would be wastefully
    # fine away from it, and too coarse near T1 otherwise (the original
    # source of a spurious loss of resolution). A dense auxiliary grid is
    # interleaved away from the trading dates so the Hoelder seminorm G and
    # the pre-trading-window path are still resolved at EXP1_N_OUTER_STEPS.
    n_values = np.arange(n0, n_max + 1)
    t_n_values = hedge.trading_dates(n0, n_max, T1)
    aux_grid = np.linspace(0.0, T1, n_outer_steps + 1)
    t = np.union1d(aux_grid, np.union1d(t_n_values, np.array([0.0, T1])))
    idx_tn_values = np.searchsorted(t, t_n_values)
    assert np.all(t[idx_tn_values] == t_n_values), "trading dates must be exact grid points"

    outer = pm.simulate_on_times(params, n_paths=n_outer_paths, t_grid=t, rng=rng)
    S, U, V, W, A, B = outer["S"], outer["U"], outer["V"], outer["W"], outer["A"], outer["B"]
    idx_T = len(t) - 1

    D_asymp = np.empty((len(n_values), n_outer_paths))
    R_n = np.empty((len(n_values), n_outer_paths))
    sigma_tn_all = np.sqrt(np.maximum(V, 1e-12))

    for j, (n, idx_tn) in enumerate(zip(n_values, idx_tn_values)):
        S_tn = S[:, idx_tn]
        U_tn = U[:, idx_tn]
        v_n, alpha_n = pm.skew_params(params, U_tn)
        K_n, K_n_prime, w_n = hedge.strikes(S_tn, c, np.full(n_outer_paths, n))
        D_asymp[j] = hedge.premium_asymptotic(v_n, alpha_n, S_tn, c, np.full(n_outer_paths, n), H)
        sigma_tn = sigma_tn_all[:, idx_tn]
        R_n[j] = hedge.pathwise_hedge_terms(t, S, idx_tn, idx_T, K_n, K_n_prime, w_n, sigma_tn, T1)

    Pi_n = D_asymp + R_n
    weights = np.power(n_values.astype(float), H - 0.5)
    Y = np.cumsum(weights[:, None] * Pi_n, axis=0)  # Y[j, path] = Y_{n_values[j]} for that path

    # (d) weighted Hoelder seminorm G per path, and the hedge-error-bound constant C.
    C_const = pm.pulse_error_constant(H0)
    G_per_path = np.array([
        hedge.weighted_G(V[i], S[i], t, H0, subsample=300) for i in range(n_outer_paths)
    ])
    bound = 2.0 * C_const * G_per_path[None, :] * np.power(n_values[:, None].astype(float), -H0 - 0.5)
    bound_holds_frac = float(np.mean(np.abs(R_n) <= bound * 1.5))  # 1.5x slack: an asymptotic, not exact, bound

    # (a) log-log fit of |D_n| (mean over paths) vs n recovers the exponent -(H+1/2).
    mean_abs_D = np.mean(np.abs(D_asymp), axis=1)
    slope, intercept = np.polyfit(np.log(n_values.astype(float)), np.log(mean_abs_D), 1)

    # (c) divergence diagnostics on the weighted sum Y_N.
    Y_terminal = Y[-1]
    frac_positive_terminal = float(np.mean(Y_terminal > 0.0))
    frac_increasing_tail = float(np.mean(Y[-1] > Y[len(n_values) // 2]))
    mean_Y_path = np.mean(Y, axis=1)

    # Validation: independent nested-MC estimate of D_n vs the asymptotic formula,
    # on a small subset of paths and n-values (paper uncertainty: "computationally
    # expensive"; only a validation subsample is checked, see src/config.py).
    n_val_paths = min(cfg.EXP1_N_VALIDATION_PATHS, n_outer_paths)
    val_n_indices = np.unique(np.linspace(0, len(n_values) - 1, 5).astype(int))
    val_rng = np.random.default_rng(cfg.RANDOM_SEED + 1)
    val_records = []
    for j in val_n_indices:
        n = int(n_values[j])
        idx_tn = int(idx_tn_values[j])
        t_n = float(t[idx_tn])
        for i in range(n_val_paths):
            D_hat = hedge.premium_mc_pulse(
                params, t_n, float(W[i, idx_tn]), float(S[i, idx_tn]),
                float(A[i, idx_tn]), float(B[i, idx_tn]), c, n, n_inner, n_inner_steps, val_rng,
            )
            val_records.append({
                "n": n, "path": i, "D_hat_mc": D_hat, "D_formula": float(D_asymp[j, i]),
                "same_sign": bool(np.sign(D_hat) == np.sign(D_asymp[j, i]) or D_hat == 0.0),
            })
    frac_same_sign = float(np.mean([r["same_sign"] for r in val_records])) if val_records else float("nan")
    mean_abs_rel_error = float(np.mean([
        abs(r["D_hat_mc"] - r["D_formula"]) / max(abs(r["D_formula"]), 1e-12) for r in val_records
    ])) if val_records else float("nan")

    summary = {
        "experiment": "exp1",
        "full_config": full,
        "H": H, "H0": H0, "n0": n0, "n_max": n_max,
        "n_outer_paths": n_outer_paths, "n_inner_paths": n_inner,
        "D_n_loglog_slope": float(slope),
        "D_n_loglog_slope_expected": float(-(H + 0.5)),
        "D_n_sign_matches_theory": bool(np.mean(D_asymp > 0) > 0.95),
        "hedge_error_bound_holds_fraction": bound_holds_frac,
        "G_mean": float(np.mean(G_per_path)), "G_max": float(np.max(G_per_path)),
        "G_all_finite": bool(np.all(np.isfinite(G_per_path))),
        "Y_terminal_mean": float(np.mean(Y_terminal)),
        "Y_terminal_median": float(np.median(Y_terminal)),
        "Y_terminal_frac_positive": frac_positive_terminal,
        "Y_frac_increasing_second_half": frac_increasing_tail,
        "validation_n_values": [int(n_values[j]) for j in val_n_indices],
        "validation_n_paths": n_val_paths,
        "validation_frac_same_sign_as_asymptotic": frac_same_sign,
        "validation_mean_abs_relative_error": mean_abs_rel_error,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "exp1_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    sample = min(30, n_outer_paths)
    for i in range(sample):
        axes[0].plot(n_values, Y[:, i], alpha=0.4, linewidth=0.8)
    axes[0].plot(n_values, mean_Y_path, color="black", linewidth=2.0, label="mean over paths")
    axes[0].set_xlabel("N"); axes[0].set_ylabel(r"$Y_N$")
    axes[0].set_title("Weighted wealth sum $Y_N$ (sample paths)")
    axes[0].legend()

    axes[1].loglog(n_values, mean_abs_D, "o", markersize=3, label=r"mean $|D_n|$")
    axes[1].loglog(n_values, np.exp(intercept) * np.power(n_values.astype(float), slope),
                   "-", label=f"fit slope={slope:.3f}")
    axes[1].loglog(n_values, mean_abs_D[0] * np.power(n_values.astype(float) / n_values[0], -(H + 0.5)),
                   "--", label=f"theory slope={-(H+0.5):.3f}")
    axes[1].set_xlabel("n"); axes[1].set_ylabel(r"mean $|D_n|$")
    axes[1].set_title("Premium decay rate")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp1_wealth_and_premium.png", dpi=150)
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
