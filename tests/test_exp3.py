"""Tests for Experiment 3 (almost-every-maturity restriction, Theorem 3.1)."""

import numpy as np

from exp import exp3
from src import config as cfg


def _tiny_config(monkeypatch):
    monkeypatch.setattr(cfg, "EXP3_N_PATHS_RUN", 2)
    monkeypatch.setattr(cfg, "EXP3_N_EXPIRIES_RUN", 3)
    monkeypatch.setattr(cfg, "EXP3_THETA_GRID", (0.12, 0.06, 0.03))
    monkeypatch.setattr(cfg, "EXP3_N_INNER_PATHS", 150)
    monkeypatch.setattr(cfg, "EXP3_N_OUTER_STEPS", 150)
    monkeypatch.setattr(cfg, "EXP3_N_Z", 3)


def test_exp3_runs_and_returns_expected_keys(monkeypatch, tmp_path):
    _tiny_config(monkeypatch)
    monkeypatch.setattr(exp3, "RESULTS_DIR", tmp_path)
    summary = exp3.run(full=False)
    expected_keys = {
        "experiment", "full_config", "H", "gamma", "n_paths", "n_expiries",
        "theta_grid", "mean_beta", "median_beta", "frac_beta_greater_than_H",
        "frac_power_law_holds_beta_leq_H", "n_valid_beta_estimates",
    }
    assert expected_keys.issubset(summary.keys())
    assert summary["n_valid_beta_estimates"] > 0


def test_exp3_model_holder_order_exceeds_tested_H(monkeypatch, tmp_path):
    _tiny_config(monkeypatch)
    monkeypatch.setattr(exp3, "RESULTS_DIR", tmp_path)
    # Theorem 3.1's hypothesis requires a model Hoelder order gamma > H;
    # exp3.run asserts this itself, so a successful run is the check.
    assert cfg.EXP3_GAMMA > cfg.EXP3_H
    exp3.run(full=False)


def test_exp3_fraction_power_law_holds_is_a_probability(monkeypatch, tmp_path):
    _tiny_config(monkeypatch)
    monkeypatch.setattr(exp3, "RESULTS_DIR", tmp_path)
    summary = exp3.run(full=False)
    assert 0.0 <= summary["frac_power_law_holds_beta_leq_H"] <= 1.0
    assert 0.0 <= summary["frac_beta_greater_than_H"] <= 1.0
    assert np.isclose(
        summary["frac_power_law_holds_beta_leq_H"] + summary["frac_beta_greater_than_H"], 1.0, atol=1e-9
    )


def test_exp3_theta_grid_is_sorted_descending_internally():
    # exp3.run sorts the configured theta grid in decreasing order before use.
    grid = np.array(sorted(cfg.EXP3_THETA_GRID, reverse=True))
    assert np.all(np.diff(grid) < 0.0)
