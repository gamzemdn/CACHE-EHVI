# Scientific Assumptions, Guarantees, and Limitations

This document separates mathematically established sample-exact properties from empirical floating-point checks and from untested real-world generalizations.

## 1. Objective formulation (`C + D + W = 1`)

- The generic workflow retains the two-objective minimization formulation **(D_macro, W_macro)** defined by truth-state-aware `N`-framework consensus:
  - `C` (Correct Consensus): all `N >= 2` frameworks agree with a known `PRESENT` or `ABSENCE` truth state.
  - `W` (Wrong Consensus): all `N >= 2` frameworks agree against a known truth state.
  - `D` (Disagreement): frameworks produce mixed `DETECTED`/`MISSED` verdicts.
  - `UNKNOWN` events are excluded from supervised bitmasks so changes to their verdicts leave `C`, `D`, and `W` invariant.
- **Reference point:** Hypervolume is measured in minimization coordinates using a user-supplied, strictly positive 2D reference point `(r_D, r_W)` held **fixed** for the entire run. Changing the reference changes hypervolume magnitudes and early-stopping ratios ($\rho = \text{EHG}_{\max} / \text{HV}_t$).

## 2. Acquisition methods and preserved `B4 Exact` guarantees

- **`b1` (Reference acquisition method):** Evaluates every remaining candidate component `c` via `M = 32` joint posterior sample matrices drawn on CPU in `torch.double` (`float64`) from a freshly fitted exact `SingleTaskGP` with `Standardize(m=2)` and fixed noise `1e-8`, seeded deterministically by:
  $$\text{score\_seed}(c, t) = 100000 \cdot s_0 + 1000 \cdot (t - 1) + \text{candidate\_order}(c).$$
  Because total registered components are bounded at `MAX_COMPONENTS = 1,000`, seeds remain strictly disjoint across all iterations `t >= 1` **within a run** (for fixed base seed $s_0$), and across distinct $s_0$ values for up to $t \le 100$ steps (the preserved `v0.2.1` selector stride `100000` repeats across adjacent base seeds $s_0$ and $s_0 + 1$ at $t = 101$ vs $t = 1$).
- **`b4_exact` (Decision-preserving acquisition acceleration):** Shares the identical GP model, identical candidate ordering, and identical per-candidate RNG seed formula with `b1`. Under these shared assumptions:
  1. **Exact Pareto compression:** Losslessly reduces `observed_Y` to the clipped nondominated staircase front $P_t^o$ before computing per-draw hypervolume gains.
  2. **Admissible upper bounds:** Applies the Utopia-corner bound, 1D-staircase sum bound, and progressive Monte Carlo prefix bound over the same draws.
  3. **Dual-incumbent pruning with Higham/`Float64` guards:** Prunes a candidate only when both its cost-normalized bound and its raw expected-gain bound lie strictly below the current `(best_alpha, best_raw)` incumbents minus conservative rounding envelopes (`eps_alpha`, `eps_raw`).
  4. **Full-baseline finalist verification:** Re-evaluates all winners, near-ties, and near-stopping-threshold survivors using the unmodified `b1` `expected_hv_gain` routine on full `observed_Y` before applying deterministic `mergesort` tie-breaking (`selector_score` descending, `expected_hv_gain` descending, `candidate_order` ascending).
- **Separate quantities:**
  - `cost_prior_seconds`: Positive planning prior per framework used solely in `EHG / cost_prior_seconds`.
  - `unlocked_configurations`: Number of newly unlocked joint configurations composed when selecting a candidate ($|C_{-f}|$).
  - `measured_work_seconds`: Actual evaluation cost reported by precomputed/trusted adapters and charged against `budget_seconds`.

## 3. What is mathematically proven vs empirically checked vs unvalidated

| Claim | Evidence basis in `v0.3.0` | Explicit boundaries |
| --- | --- | --- |
| Exact `N`-framework consensus & `C+D+W=1` conservation | Algebraic bitmask partition + direct-enumeration unit tests across `N=2, 3, 4` | Assumes aligned event universe and valid `DETECTED`/`MISSED` binary verdicts. |
| Sample-exact `B1`/`B4 Exact` decision parity on shared draws | Exact branch-and-bound bounds + `Float64` guards + finalist verification on shared seed formula | Conditional on shared GP weights, CPU `float64`, `M=32`, fixed reference, and non-overflowing coordinates; empirically checked across `CA31` saved GPs (82 Stage 4 checkpoints), 5 Stage 5 fresh-GP checkpoints, and `v0.3.0` synthetic fixtures. |
| Late-stage `B4 Exact` speedup over Pareto reduction alone | Not established from Stage 4 or `v0.3.0` tests | Stage 4 showed `B4 Exact` drastically reduces HV evaluations, while late-stage wall-clock runtime remains dominated by GP posterior/Cholesky work when candidate batches `q` are large; no end-to-end speedup over Pareto reduction alone is claimed here. |
| General-purpose software workflow (`2`–`32` frameworks) | Validated locally on 3 bounded synthetic fixtures (`4+10`, `4+4+2`, `1+3+5+2`) plus adversarial unit and Nextflow resume tests | **Synthetic software generalizability only.** Does **not** constitute empirical performance validation on real non-CA31 human cohorts or untested external tools. |
| Named adapter `SVMaker` in `truvari-svmaker` | Synthetic 10-parameter fixture adapter | **`SVMaker` is NOT a published SV benchmarking tool.** |
| Docker, SLURM, GitHub CI | Untested deployment templates carried from `v0.2.1` | Validated locally on Linux x86-64 only. |
