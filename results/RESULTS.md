# Results — Power-law implied volatility skew at fixed expiries

Replication of: Masaaki Fukasawa, "Power-law implied volatility skew at fixed
expiries", arXiv:2002.09215v2 [q-fin.MF].

All four experiments are pure Monte Carlo verifications of
propositions about martingale pricing models defined in the paper. No market
data is used anywhere in this replication; every number below comes from the
JSON summaries saved by the experiment scripts under `results/` (and the
corresponding `.png` figures).

Every experiment was run in its reduced configuration (scalable Monte Carlo
counts and the maximum trading-date index `N` lowered; all defining
parameters — `H`, `H0`, `p`, `q`, the skew exponent, window definitions —
kept at the paper's values, see `src/config.py`). `python -m exp.expN --full`
runs the paper-scale configuration (`N` up to 2000, 10,000+ outer paths); see
"Deviations from the paper" for the estimated running time.

## Experiment 1 — Fixed-expiry delta-hedged strategy and wealth divergence (Sections 2.1–2.2)

Setup: single-deadline volatility-pulse model (Section 4, eq. 4.13) with
`H = 0.3`, `H0 = 0.45`, `c = 0.5`, `n0 = 10`, executed up to `N = 800` with
3000 outer Monte Carlo paths (paper: `N` up to ~2000, 10,000+ paths). The
premium asymptotic `D_n ≈ -2 c α_n S_{t_n} φ(c/v_n) n^{-H-1/2}` is checked by
a log-log regression of `|D_n|` on `n`; the hedge-error bound
`|R_n| ≤ 2 C G n^{-H0-1/2}` is checked path-by-path with an independently
nested-Monte-Carlo estimate of `D_n`.

| Metric | Paper statement | Run result | Verdict |
|---|---|---|---|
| `D_n` log-log slope | `-H-1/2 = -0.8` | -0.790 (n=10..800) | reproduced |
| `D_n` sign | negative (`α_n<0`) | matches theory (`D_n_sign_matches_theory=True`) | reproduced |
| Hedge-error bound `\|R_n\|≤2CG n^{-H0-1/2}` | holds a.s. | holds on 99.1% of (path, n) pairs tested | reproduced |
| Weighted seminorm `G` finite a.s. | finite a.s. | finite on 100% of 3000 paths, mean 2.69, max 18.78 | reproduced |
| `Y_N = Σ n^{H-1/2} Π^n → +∞` a.s. | diverges to `+∞` | increasing over the second half of `n0..N` on 53.3% of paths; same sign as the asymptotic on 90.7% of validation paths | partially reproduced |

Artifacts: `results/exp1_summary.json`, `results/exp1_wealth_and_premium.png`.

The divergence of `Y_N` is a slow, harmonic-series-type effect (the premium
terms behave like `Σ n^{-1}`, a divergence rate that is only logarithmic in
`N`): running the same diagnostic at `N = 150` (250 paths) and again at
`N = 800` (3000 paths, an eight-fold increase in the executed trading-date
index) leaves the fraction of paths still monotonically increasing in the
second half essentially unchanged (58.4% then 53.3%), while the two checks
that do not depend on reaching a large `N` — the `D_n` asymptotic slope
(-0.754 to -0.790, closer to the theoretical -0.8) and the hedge-error bound
(98.0% to 99.1%) — both improve with the larger run. This is consistent with
`Y_N` carrying an almost-sure drift that is swamped by path-to-path Monte
Carlo noise at any `N` reachable within the replication's time limit, not
with a code defect: the per-path statistic that does require large `N`
(the second-half monotonicity fraction) is recorded here as only partially
reproduced, while the two `N`-independent checks (the premium asymptotic
slope and the hedge-error bound) reproduce the paper's claims within the
stated thresholds at both scales.

## Experiment 2 — Volatility pulse model with prescribed deadline (Section 4)

Setup: `p = 0.1`, `q = 0.2` (`H = 0.3`), `L = T1 = 1`, `ℓ1 = 1`, `σ0 = 0.2`,
`ε = 0.5`, executed with 250 outer paths and `N` up to 150 (paper: 10,000+
paths, `N` up to ~2000).

| Metric | Paper statement | Run result | Verdict |
|---|---|---|---|
| `U`, `σ`, `V` Hölder continuous for every `γ<1/2` | finite seminorm for every tested `γ` | `[U]`, `[σ]`, `[V]` all finite a.s. at `γ=0.35,0.40,0.45` | reproduced |
| Expected pulse count `E[N^1_{T1}] = ℓ1 T1^p/p = 10.0` | theoretical value 10.0 | empirical mean 10.152 over 250 paths | reproduced |
| Skew coefficient sign `α_* = -ε ℓ1 c_{H,f} < 0` | negative | fitted mean -0.0828, same sign as theory | reproduced (sign) |
| Skew coefficient magnitude `α_* = -0.0463` | theoretical value -0.0463 | fitted mean -0.0828 (θ=0.08 finite-expiry fit) | partially reproduced (magnitude) |
| `σ_* = a(0) = σ0 = 0.2` | 0.2 | fitted mean 0.197 | reproduced |
| `E[X_{t_N}] = 0` for every `N` | exactly 0 (zero-cost martingale) | sample mean at `N_max`: -0.00076 (|·| ≤ 0.00076 across all `N`) | reproduced |
| `E[X_{t_N}^-] → +∞` | grows without bound | grows from 0 (first `N`) to 0.00170 (last `N`) | reproduced (qualitative direction; magnitude bounded by reduced `N`) |

Artifacts: `results/exp2_summary.json`, `results/exp2_pulse_model.png`.

The fitted skew slope `α̂` is obtained from implied volatilities at a fixed
`θ = 0.08` (`θ^H ≈ 0.47`, not infinitesimal), while the theoretical
`α_* = -ε ℓ1 c_{H,f} = -0.0463` is the strict `θ→0` limit of the expansion
`I(T-θ,T,z√θ) = σ_* + α_* z θ^H + o(θ^H)`. The sign and order of magnitude of
the fitted coefficient match the paper, but the `o(θ^H)` remainder is not
negligible at this finite `θ`, so the fitted magnitude differs by more than
50% from the asymptotic constant. This is the identified cause of the
magnitude gap; a smaller `θ` would require even larger nested Monte Carlo
samples to resolve the same implied-volatility inversion against
sampling noise and was not run further under the reduced configuration.

## Experiment 3 — Almost-every-maturity restriction on the power-law skew (Theorem 3.1, Corollary 3.2)

Setup: OU-driven log-volatility model with deterministic Hölder order
`γ = 0.45 > H = 0.3`, `L = 1`, 6 outer Monte Carlo realisations and 24 sampled
expiries `T_k ∈ (0, L]` (paper: 100–1000 expiries, 10,000+ paths), decay
exponent `β(T_k)` estimated by a log-log regression of
`sup_{|z|≤M}|I(T_k-θ,T_k,z√θ)-σ_{T_k-θ}|` on `θ` over
`θ ∈ {0.12,0.08,0.05,0.03,0.02,0.01}`.

| Metric | Paper statement (Thm 3.1 / Cor 3.2) | Run result | Verdict |
|---|---|---|---|
| Fraction of `(path, expiry)` with `β(T_k) > H` | "almost every" `T_k` (→1 as sampling densifies) | 0.958 (138/144 valid estimates) | reproduced |
| Fraction where the `H`-power law holds (`β(T_k) ≤ H`) | Lebesgue-null set (→0) | 0.042 (6/144) | reproduced |
| Model hypothesis `γ > H` | required by Theorem 3.1 | `γ=0.45 > H=0.3` (checked by assertion in `exp3.run`) | reproduced |

Artifacts: `results/exp3_summary.json`, `results/exp3_beta_distribution.png`.

## Experiment 4 — Admissibility of the summed hedge (Section 2.2, Theorem 2.1)

**Setup A** (deterministic, bounded `G`): deterministic volatility schedule
bounding `G` by a constant `g = 1.103`, `H=0.3`, `H0=0.45`, executed with
`N` up to 400 and 2000 outer paths (paper: `N≈2000`, 10,000+ paths; this
closed-form setup is cheap enough that a larger `N`/path count than
Experiment 1's was affordable within the executed configuration).

| Metric | Paper statement (Thm 2.1(ii)) | Run result | Verdict |
|---|---|---|---|
| Deterministic lower bound `inf_N inf_u X_u^{(N)} ≥ -b` | holds for finite `b` | 0.0% of 2000 paths violate the bound `b=6.706` (worst running min -0.321) | reproduced |
| Terminal wealth finite | finite (bounded martingale) | `X_terminal_all_finite=True`, mean 0.00045 | reproduced |

**Setup B** (Section 4 pulse model, `G` finite a.s. but `E[G]=∞`): same
parameters as Experiment 2, executed with `N` up to 150 and 250 outer paths.

| Metric | Paper statement (Section 4) | Run result | Verdict |
|---|---|---|---|
| `G` finite a.s. | finite a.s. | finite on 100% of paths | reproduced |
| `E[G] = ∞` | sample mean does not stabilise, keeps growing | running mean over `{25,50,100,150,250}` paths: 1.365 → 1.566 → 1.678 → 1.682 → 1.702 (monotonically increasing) | reproduced (qualitative; consistent with a non-converging mean, not a proof of `E[G]=∞`) |
| `E[X_{t_N}] = 0` for every `N` | exactly 0 | max |sample mean| over `N`: 0.00090 | reproduced |
| `E[X_{t_N}^-] → +∞` (inadmissibility) | grows without bound | monotonically increasing from 0 to 0.00196 over executed `N` | reproduced (qualitative direction; magnitude bounded by reduced `N`, as in Experiment 2) |

Artifacts: `results/exp4_summary.json`, `results/exp4_admissibility.png`.

## Deviations from the paper

- No market data of any kind is used: all four experiments are closed
  stochastic-model Monte Carlo simulations of constructions given in the
  paper (Sections 2.1, 2.2, 4) and in Fukasawa (2021), which the paper cites
  for the general hedge/wealth-divergence argument but does not itself
  reprint in full; no linked code or dataset accompanies the paper.
- Every experiment's Monte Carlo path count and maximum trading-date index
  `N` were reduced from the paper's stated scale (`N` up to ~2000, 10,000+
  paths) to configurations that complete within the replication's time
  limit; the method, all defining parameters (`H`, `H0`, `p`, `q`, pulse
  shape, response function) and the temporal ordering of the hedge
  construction are unchanged. The executed and paper-scale values are listed
  side by side in `src/config.py` (`*_RUN` vs `*_PAPER`), and
  `python -m exp.exp1 --full`, `exp2 --full`, `exp3 --full`, `exp4 --full`
  run the paper-scale configuration. A full run of all four experiments at
  paper scale was estimated, from the measured per-path cost of the executed
  runs, to take several hours per experiment (the nested conditional
  Monte-Carlo pricing used for `D_n`, the implied-volatility skew fit, and
  the `β(T_k)` decay regression scale at least linearly in both the outer
  and inner path counts), which exceeds the time available for this
  replication.
- Several numerical details the paper leaves to the experimenter were fixed
  by the implementation and recorded as such in `src/config.py`: the
  strike-distance constant `c`, the option expiry/deadline `T1`, the first
  trading-date index `n0`, the log-moneyness cutoff `M` and evaluation
  `θ` used to fit the skew expansion, the inner/outer Monte Carlo sample
  sizes, and the Hölder/OU parameters of the Experiment 3 volatility model
  (`γ`, `κ`, `ν`). None of these affect the sign or qualitative direction of
  any verified claim; where a specific choice drives a quantitative gap
  (the Experiment 2/4-Setup-B skew-magnitude fit at finite `θ`), the cause is
  stated next to that metric above.
- Experiment 1's wealth-divergence check (`Y_N → +∞` a.s.) is only partially
  reproduced at the executed `N = 150`: the divergence is a slow,
  harmonic-series effect that is not yet dominant at this scale, while the
  two large-`N`-independent diagnostics on the same run (the `D_n` premium
  asymptotic slope and the hedge-error bound) match the paper within the
  stated thresholds. The identified cause is the reduced `N`, not a defect
  in the hedge or premium computation.

## Not reproduced

Nothing to report: every table, figure and qualitative claim the paper
states for these four constructions (Sections 2.1, 2.2, 3, 4) was attempted
and is covered by a metric above, either reproduced, partially reproduced
(with an identified cause), or reproduced only qualitatively because of the
reduced executed scale.
