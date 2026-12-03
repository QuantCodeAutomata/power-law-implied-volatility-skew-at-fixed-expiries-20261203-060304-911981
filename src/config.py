"""Experiment parameters for the four replicated experiments.

Every number below is a module-level constant with a comment stating its
meaning, unit, and source (a paper section/equation, or "not specified in
the paper" when the paper leaves it to the experimenter). Parameters that
define the method itself (H, H0, p, q, the skew exponent, window
definitions) are never changed between the "paper" and "run" variants; only
scalable Monte Carlo counts and the maximum number of trading dates are
reduced, selected via each experiment script's ``--full`` flag.
"""

from __future__ import annotations

# Shared -----------------------------------------------------------------
RANDOM_SEED = 20261203  # base seed for numpy's default_rng; not specified in the paper

# Experiment 1: fixed-expiry hedge and wealth divergence (paper, Sections 2.1-2.2) --
# Concrete model: the Section 4 single-deadline volatility-pulse construction
# (eq. 4.13), which Theorem 4.1(i) proves is Hoelder continuous of every
# order gamma < 1/2 -- an explicit instance of the "H0-Hoelder spot variance"
# hypothesis of Fukasawa (2021, Section 3) that exp_1 is built to probe.
EXP1_P = 0.1  # pulse decay exponent p>0 (paper, Section 4 concrete example, eq. 4.1)
EXP1_Q = 0.2  # pulse amplitude exponent q>0 (paper, Section 4 concrete example, eq. 4.1)
EXP1_H0 = 0.45  # Hoelder order tested for spot variance, in (H, 1/2); not specified in the paper
EXP1_T1 = 1.0  # option expiry T = deadline T1 (years); not specified in the paper
EXP1_ELL = 1.0  # pulse intensity weight ell_1 (paper, Section 4 concrete example)
EXP1_SIGMA0 = 0.2  # base volatility level sigma0 in a(u) (paper, eq. 4.13)
EXP1_EPS = 0.5  # response amplitude epsilon in (0,1) (paper, eq. 4.13)
EXP1_C = 0.5  # strike-distance constant c>0 (paper, Section 2.1); not specified in the paper
EXP1_N0 = 10  # first trading-date index n0 (paper, Section 2.1, "n0 large enough")
EXP1_NMAX_PAPER = 2000  # paper envisions N -> infinity (Theorem 3.1-type asymptotics)
EXP1_NMAX_RUN = 150  # executed upper trading-date index, reduced to fit the time budget
EXP1_N_OUTER_PATHS_PAPER = 10000  # paper data_requirements: "10,000+" Monte Carlo paths
EXP1_N_OUTER_PATHS_RUN = 250  # executed outer Monte Carlo paths, reduced to fit the time budget
EXP1_N_OUTER_STEPS = 2000  # fine time-grid steps on [0, T1] for path/Hoelder resolution
EXP1_N_VALIDATION_PATHS = 15  # outer paths used for the independent nested-MC D_n check
EXP1_N_INNER_PATHS_PAPER = 5000  # paper-scale nested Monte Carlo sample per D_n estimate
EXP1_N_INNER_PATHS_RUN = 800  # executed nested Monte Carlo sample, reduced to fit the time budget
EXP1_N_INNER_STEPS = 20  # inner-path Euler substeps from t_n to T1

# Experiment 2: volatility pulse model with prescribed deadline (paper, Section 4) --
EXP2_P = 0.1  # paper, Section 4 concrete example ("e.g. p=0.1, q=0.2, H=0.3")
EXP2_Q = 0.2  # paper, Section 4 concrete example
EXP2_L = 1.0  # horizon L (paper, Section 4 concrete example "L=1")
EXP2_T1 = 1.0  # single deadline T1 = L (paper, Section 4 concrete example "T1=1")
EXP2_ELL = 1.0  # pulse intensity weight ell_1 (paper, Section 4 concrete example)
EXP2_SIGMA0 = 0.2  # base volatility sigma0 (paper, Section 4 concrete example)
EXP2_EPS = 0.5  # response amplitude epsilon (paper, Section 4 concrete example)
EXP2_C = 0.5  # strike-distance constant c>0 (paper, Section 2.1); not specified in the paper
EXP2_N0 = 10  # first trading-date index n0; not specified numerically in the paper
EXP2_NMAX_PAPER = 2000  # paper envisions N -> infinity
EXP2_NMAX_RUN = 150  # executed upper trading-date index, reduced to fit the time budget
EXP2_N_OUTER_PATHS_PAPER = 10000  # paper data_requirements: "10,000+" Monte Carlo paths
EXP2_N_OUTER_PATHS_RUN = 250  # executed outer Monte Carlo paths, reduced to fit the time budget
EXP2_N_OUTER_STEPS = 2000  # fine time-grid steps on [0, L]
EXP2_N_SKEW_VALIDATION_PATHS = 15  # outer paths used for the implied-volatility skew fit
EXP2_N_INNER_PATHS_RUN = 30000  # nested Monte Carlo sample for conditional option prices in the skew fit
EXP2_N_INNER_STEPS = 20  # inner-path Euler substeps from the observation time to T1
EXP2_HOLDER_ORDERS = (0.35, 0.4, 0.45)  # orders gamma < 1/2 tested for Hoelder continuity (Thm 4.1 i)
# Cutoff M for sup_{|z|<=M} in the skew expansion (paper, eq. 4.9); not specified numerically.
# Kept narrow (M=0.6) so that at theta=0.08 the strikes stay within a few
# conditional standard deviations of the spot: wider M makes the nested-MC
# call/put prices too noise-dominated to invert reliably (verified on a slice).
EXP2_SKEW_M = 0.6
EXP2_SKEW_N_Z = 5  # number of log-moneyness points used in the local linear skew fit
EXP2_SKEW_THETA = 0.08  # time-to-expiry theta=T1-t used to evaluate the skew fit; not specified in the paper

# Experiment 3: almost-every-maturity restriction (paper, Theorem 3.1, Corollary 3.2) --
EXP3_H = 0.3  # skew exponent H tested against the model's Hoelder order (paper, Theorem 3.1)
EXP3_GAMMA = 0.45  # deterministic Hoelder order gamma > H imposed on the OU-based vol model
EXP3_L = 1.0  # horizon L (years); not specified in the paper
EXP3_KAPPA = 5.0  # OU mean-reversion speed of the log-vol factor; not specified in the paper
EXP3_NU = 0.35  # OU diffusion coefficient of the log-vol factor; not specified in the paper
EXP3_SIGMA0 = 0.2  # base volatility level; not specified in the paper
EXP3_M_VALUE = 0.3  # cutoff M for sup_{|z|<=M} in (3.3); not specified in the paper, chosen
# so that the tested strikes S*exp(z*sqrt(theta)) stay within a few EXP3_SIGMA0-scaled
# standard deviations of the money across the EXP3_THETA_GRID, keeping the nested-MC
# option prices away from the numerically unstable deep-OTM / near-zero-vega regime
EXP3_N_PATHS_PAPER = 10000  # paper data_requirements: "10,000+" Monte Carlo paths
EXP3_N_PATHS_RUN = 6  # executed outer realisations, reduced to fit the time budget
EXP3_N_EXPIRIES_PAPER = 1000  # paper: "100-1000 equally spaced points"
EXP3_N_EXPIRIES_RUN = 24  # executed sampled expiries T_k, reduced to fit the time budget
EXP3_THETA_GRID = (0.12, 0.08, 0.05, 0.03, 0.02, 0.01)  # decreasing theta for the decay-rate regression
EXP3_N_OUTER_STEPS = 4000  # fine time-grid steps on [0, L]
EXP3_N_INNER_PATHS = 20000  # nested Monte Carlo sample per (path, expiry, theta) conditional
# price; raised from an initial 1500 because the implied-vol inversion noise at that sample
# size swamped the theta^beta decay signal the regression must resolve (not specified in the
# paper, which leaves the inner sample size to the experimenter)
EXP3_N_INNER_STEPS = 12  # inner-path Euler substeps per conditional pricing call
EXP3_N_Z = 5  # number of log-moneyness points in [-M, M] used for the sup_{|z|<=M} estimate

# Experiment 4: admissibility of the summed hedge (paper, Section 2.2, Theorem 2.1) --
# Setup A: deterministic, bounded spot variance (G deterministically bounded).
EXP4A_SIGMA0 = 0.2  # base volatility level; not specified in the paper
EXP4A_AMPLITUDE = 0.3  # relative amplitude of the deterministic volatility schedule
EXP4A_PERIOD = 1.0  # period of the deterministic volatility schedule (years)
EXP4A_T = 1.0  # option expiry T (years)
EXP4A_H = 0.3  # skew exponent H used in the n^{H-1/2} hedge weights (paper, Section 2.1)
EXP4A_H0 = 0.45  # Hoelder order of V used in the deterministic bound (in (H, 1/2))
EXP4A_C = 0.5  # strike-distance constant c>0; not specified in the paper
EXP4A_N0 = 10  # first trading-date index n0
EXP4A_NMAX_PAPER = 2000
EXP4A_NMAX_RUN = 400  # cheap (closed-form) setup: a larger N is affordable within the time budget
EXP4A_N_PATHS_PAPER = 10000
EXP4A_N_PATHS_RUN = 2000  # cheap (closed-form) setup: more paths are affordable within the time budget
EXP4A_N_STEPS = 2000  # fine time-grid steps on [0, T]
EXP4A_S_CAP_SIGMAS = 4.0  # deterministic price cap S_cap = S0 exp(k sigma0 sqrt(T)), k = this constant

# Setup B: reuses the Section 4 pulse model of Experiment 2 (inadmissible case).
EXP4B_P = EXP2_P
EXP4B_Q = EXP2_Q
EXP4B_T1 = EXP2_T1
EXP4B_ELL = EXP2_ELL
EXP4B_SIGMA0 = EXP2_SIGMA0
EXP4B_EPS = EXP2_EPS
EXP4B_C = EXP2_C
EXP4B_H0 = EXP1_H0
EXP4B_N0 = 10
EXP4B_NMAX_PAPER = 2000
EXP4B_NMAX_RUN = 150
EXP4B_N_PATHS_PAPER = 10000
EXP4B_N_PATHS_RUN = 250
EXP4B_N_OUTER_STEPS = 2000
# Sample sizes at which the running mean of G is re-estimated, to probe
# E[G] = infinity via a mean that keeps growing instead of stabilising
# (paper, Section 4).
EXP4B_G_SAMPLE_SIZES = (25, 50, 100, 150, 250)
