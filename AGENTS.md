# Repository guide for coding agents

This repository reproduces the simulation-based verifications in Masaaki
Fukasawa, "Power-law implied volatility skew at fixed expiries"
(arXiv:2002.09215v2 [q-fin.MF]): the fixed-expiry delta-hedged strategy and
its weighted wealth divergence (Sections 2.1-2.2), the Section 4
volatility-pulse model with prescribed deadlines, the almost-every-maturity
restriction on the power-law skew (Theorem 3.1 / Corollary 3.2), and the
admissibility analysis of the summed hedge (Theorem 2.1). All four
experiments are closed Monte Carlo simulations of martingale pricing models
defined in the paper; no market data is used anywhere in this repository.

## Layout

- `src/` - flat library modules: `black_scholes.py` (pricing, deltas, BS
  implied-volatility inversion), `pulse_model.py` (Section 4 volatility-pulse
  construction and its inhomogeneous Poisson pulse arrivals),
  `smooth_vol_model.py` (deterministic and OU-driven Hölder-continuous
  volatility models used in Experiments 1, 3 and 4 Setup A),
  `nested_pricing.py` (conditional Monte Carlo option pricing and implied-vol
  skew fitting), `hedge.py` (the fixed-expiry delta-hedge construction,
  wealth paths, and the weighted Hölder seminorm `G`), and `config.py`
  (every experiment parameter as a module-level constant, each documented
  with its meaning, unit, and source — a paper section/equation or "not
  specified in the paper").
- `exp/` - one script per experiment (`exp1.py`..`exp4.py`), calling only the
  `src/` API; each supports a `--full` flag selecting the paper-scale
  configuration instead of the reduced one.
- `tests/` - pytest unit tests of the `src/` components on synthetic inputs,
  plus one test module per experiment script.
- `results/` - `RESULTS.md` (findings, paper comparison, deviations) plus the
  aggregate `.json` summaries and static `.png` figures saved by the
  experiment scripts. Rerunning an experiment overwrites its output files;
  the numbers and verdicts in `RESULTS.md` must then be checked against the
  new files and updated by hand.
- `data/` - empty package (only `__init__.py`); no experiment uses an
  external data source, so there is no loader or generator to place here.

## Commands

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m pytest                 # full suite
python -m pytest -m "not market_data"  # not needed here: no test is marked market_data

python -m exp.exp1                # reduced configuration
python -m exp.exp1 --full         # paper-scale configuration (see results/RESULTS.md for timing)
python -m exp.exp2 [--full]
python -m exp.exp3 [--full]
python -m exp.exp4 [--full]

./reproduce.sh                    # tests + all four reduced-configuration experiments
```

## Conventions

- All experiment parameters live in `src/config.py` as module-level
  `UPPER_CASE` constants, grouped by experiment, each with a one-line source
  comment. A reduced, time-budget-fitting value and the paper-scale value
  are kept side by side (`*_RUN` vs `*_PAPER`); the method-defining
  parameters (`H`, `H0`, `p`, `q`, pulse shape, response function, window
  definitions) are identical between the two.
- No market data is used; `data/` contains only an empty `__init__.py`.
- Tests run on synthetic/simulated inputs generated in-process; none depends
  on network access or an API key.
- Deviations from the paper (reduced Monte Carlo scale, numerical choices
  left open by the paper, any gap to the paper's reported qualitative
  claims) are recorded only in `results/RESULTS.md`, not in code comments or
  commit messages.
