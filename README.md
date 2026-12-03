# Power-law implied volatility skew at fixed expiries

Replication of: Masaaki Fukasawa, "Power-law implied volatility skew at fixed
expiries", arXiv:2002.09215v2 [q-fin.MF].

This repository reproduces the paper's simulation-based verifications: the
fixed-expiry delta-hedged strategy and the divergence of its weighted wealth
sum (Section 2.1-2.2), the Section 4 volatility-pulse model with prescribed
deadlines, the almost-every-maturity restriction on the power-law skew
(Theorem 3.1 / Corollary 3.2), and the admissibility analysis of the summed
hedge (Theorem 2.1). All experiments are pure Monte Carlo simulations of
martingale pricing models defined in the paper; no market data is used.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Tests

```bash
python -m pytest
```

## Experiments

```bash
python -m exp.exp1          # reduced configuration (fits the replication's time budget)
python -m exp.exp1 --full   # paper-scale configuration
python -m exp.exp2
python -m exp.exp2 --full
python -m exp.exp3
python -m exp.exp3 --full
python -m exp.exp4
python -m exp.exp4 --full
```

Each run overwrites its output files directly under `results/`; see
`results/RESULTS.md` for the findings, deviations and comparison with the
paper's reported outcomes.

## Layout

- `src/` - Black-Scholes pricing/Greeks, the Section 4 volatility-pulse
  model, smooth-volatility models for Sections 2.2/3, the fixed-expiry
  hedge construction, and `config.py` with every experiment parameter.
- `exp/` - one script per experiment, calling only the `src/` API.
- `tests/` - unit tests of `src/` components on synthetic inputs.
- `results/` - aggregate metrics (`.json`) and static figures (`.png`)
  produced by the experiment scripts, plus `RESULTS.md`.
- `data/` - empty package; the experiments use no external data source.
