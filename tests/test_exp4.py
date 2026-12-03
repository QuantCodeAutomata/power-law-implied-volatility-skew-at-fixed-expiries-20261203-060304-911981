"""Tests for Experiment 4 (admissibility of the summed hedge, Theorem 2.1)."""

import numpy as np

from exp import exp4
from src import config as cfg


def _tiny_config(monkeypatch):
    monkeypatch.setattr(cfg, "EXP4A_NMAX_RUN", 25)
    monkeypatch.setattr(cfg, "EXP4A_N_PATHS_RUN", 40)
    monkeypatch.setattr(cfg, "EXP4A_N_STEPS", 150)
    monkeypatch.setattr(cfg, "EXP4B_NMAX_RUN", 25)
    monkeypatch.setattr(cfg, "EXP4B_N_PATHS_RUN", 40)
    monkeypatch.setattr(cfg, "EXP4B_N_OUTER_STEPS", 150)
    monkeypatch.setattr(cfg, "EXP4B_G_SAMPLE_SIZES", (10, 20, 40))


def test_exp4_setup_a_running_min_respects_deterministic_bound(monkeypatch):
    _tiny_config(monkeypatch)
    summary, running_min, b_bound = exp4.run_setup_a(full=False)
    # Theorem 2.1(ii): inf_N inf_u X_u^{(N)} >= -b almost surely (eq. 2.4).
    assert np.all(running_min >= -b_bound - 1e-6)
    assert summary["bound_violation_fraction"] == 0.0
    assert summary["X_terminal_all_finite"]


def test_exp4_setup_a_bound_is_positive_and_finite(monkeypatch):
    _tiny_config(monkeypatch)
    summary, _running_min, b_bound = exp4.run_setup_a(full=False)
    assert np.isfinite(b_bound)
    assert b_bound > 0.0
    assert summary["deterministic_bound_g"] > 0.0


def test_exp4_setup_b_zero_cost_martingale_mean_near_zero(monkeypatch):
    _tiny_config(monkeypatch)
    summary, X_tN, _neg_mean = exp4.run_setup_b(full=False)
    # E[X_{t_N}] = 0 for every N (paper, eq. 4.14 and the surrounding
    # martingale argument); with a small Monte Carlo sample we only check the
    # mean stays small relative to the spread of X_tN, not exactly zero.
    std_last = np.std(X_tN[-1])
    tolerance = 10.0 * max(std_last, 1e-8) / np.sqrt(X_tN.shape[1])
    assert abs(summary["X_tN_mean_max_abs"]) < max(tolerance, 1e-3)


def test_exp4_setup_b_negative_part_is_nonnegative_and_finite(monkeypatch):
    _tiny_config(monkeypatch)
    summary, _X_tN, neg_mean = exp4.run_setup_b(full=False)
    assert np.all(neg_mean >= 0.0)
    assert np.all(np.isfinite(neg_mean))
    assert summary["G_all_finite"]


def test_exp4_full_run_writes_summary(monkeypatch, tmp_path):
    _tiny_config(monkeypatch)
    monkeypatch.setattr(exp4, "RESULTS_DIR", tmp_path)
    summary = exp4.run(full=False)
    assert (tmp_path / "exp4_summary.json").exists()
    assert (tmp_path / "exp4_admissibility.png").exists()
    assert "setup_A" in summary and "setup_B" in summary
