# CACHE-EHVI v0.3.0 General-Purpose User Guide

CACHE-EHVI `v0.3.0` extends the published `v0.2.1` workflow into a configuration-driven, general-purpose optimization engine for structural variant (SV) benchmarking studies with two or more evaluation frameworks (`N >= 2`).

It preserves two acquisition strategies:

- **`b1` (Reference acquisition method):** Evaluates every remaining framework component over all newly unlocked joint configurations using fixed-seed joint Monte Carlo expected hypervolume gain (EHG) per cost-prior second.
- **`b4_exact` (Decision-preserving acquisition acceleration):** Computes the exact same decision (`selected`, `raw_max`, and stopping gate) on identical posterior sample draws using exact 2D Pareto reduction, certified upper bounds, `Float64` safety guards, and full-baseline finalist verification.

No exploratory strategy (`B2`, `B3`, or `B4 Stop-Only`) is exposed in the generic workflow.

## End-to-end architecture

1. **Configuration contract ([`schemas/generic-config.schema.json`](../../schemas/generic-config.schema.json)):** Declares the aligned truth events file, output checkpoint directory, `N >= 2` frameworks, parameter grids, positive cost priors, initial evaluated component sets, sample/coverage/class weights, and acquisition/stopping parameters.
2. **Framework adapters (`lib/cache_ehvi_generic/adapters.py`):** Decouple parameter execution from optimization. Each framework uses either `precomputed` standardized `DETECTED`/`MISSED` verdict tables and measured work tables, or an explicitly trusted, SHA-256-pinned `executable` adapter (`--trust-executables`).
3. **Cache-aware exact composition (`lib/cache_ehvi_generic/objectives.py`):** Evaluates only the newly unlocked configurations formed by adding one selected component `(c, f)` to the active caches of all other frameworks (`C_{-f}`), never materializing the full global Cartesian product. Computes `N`-framework Correct Consensus (`C`), Disagreement (`D`), and Wrong Consensus (`W`) with `C + D + W = 1`.
4. **Dynamic surrogate & acquisition (`lib/cache_ehvi_generic/acquisition.py`):** Dynamically encodes mixed `integer`, `numeric`, and one-hot `categorical` parameters, fits a fresh CPU `float64` `SingleTaskGP` (`Standardize(m=2)`) on observed `(D_macro, W_macro)` pairs, and runs `B1` or `B4 Exact`.
5. **Atomic chained checkpoints (`lib/cache_ehvi_generic/checkpoint.py`, `run.py`):** Writes immutable step directories (`checkpoint-0000`, `checkpoint-0001`, ...) with SHA-256 parent chaining (`receipt.json`) and a chain-tip pointer (`latest.json`).

## Supported input domain and hard resource limits

Enforced pre-execution by [`lib/cache_ehvi_generic/config.py`](../../lib/cache_ehvi_generic/config.py), [`objectives.py`](../../lib/cache_ehvi_generic/objectives.py), and [`adapters.py`](../../lib/cache_ehvi_generic/adapters.py):

| Resource | Hard limit | Reason and practical guidance |
| --- | --- | --- |
| Frameworks `N` | `2` to `32` | Minimum two frameworks required to define disagreement `D`. |
| Total registered components | Up to `1,000` across all frameworks | Preserves the deterministic seed stride `seed * 100000 + (iteration - 1) * 1000 + candidate_order` in `B1` / `B4 Exact`. |
| Encoded feature dimension | `1` to `256` features total | Numeric/integer parameters occupy 1 column each; categorical parameters occupy `K <= 256` one-hot columns. |
| Supervised `(sample, coverage, truth)` cells | Up to `256` non-empty groups | Covers supervised `PRESENT` and `ABSENCE` cells (`UNKNOWN` rows do not form supervised cells). |
| Truth events | Up to `1,000,000` | Stored as packed arbitrary-precision Python bitmasks per evaluated component. |
| Precomputed verdict cells per framework | Up to `50,000,000` (`|C_f| * |E|`) | Keeps in-memory TSV parsing bounded. |
| Initial & cumulative observations | `2` to `50,000` | Exact `SingleTaskGP` matrix factorization scales as $O(N_{\text{obs}}^3)$ and $O(N_{\text{obs}}^2)$ memory. Fits above ~5,000 rows need large RAM and time. |
| Single-step unlocked batch size | Up to `4,096` per candidate | Joint posterior `rsample` forms a `q x q` covariance Cholesky factor ($O(q^3)$ per candidate). Practical fast interactive batches are `< 500`. |
| Total candidate feature rows per scan | Up to `2,000,000` | Bounds peak posterior sweep memory across remaining candidates. |
| Stopping / horizon limits | `max_steps` in `[1, 1000]`, `low_gain_patience` in `[1, 1000]` | Prevents unbounded loops when `budget_seconds` is large. |

## Quickstart

Activate the hash-locked CPython 3.11.16 environment (see [installation instructions](../INSTALL.md)), then validate and run the two-framework example:

```bash
python -B bin/run_generic.py --config examples/generic/truvari-svmaker/config.json --validate-only
nextflow run main.nf -entry GENERIC --python "$(command -v python)" --generic_config examples/generic/truvari-svmaker/config.json --generic_step_limit 1
nextflow run main.nf -entry GENERIC --python "$(command -v python)" --generic_config examples/generic/truvari-svmaker/config.json -resume
```

> **Note:** `SVMaker` in `examples/generic/truvari-svmaker/` is a **synthetic framework adapter** demonstrating the 10-parameter interface; it is not an actual published SV benchmarking tool.

## Next reading

- [Configuration Schema Reference](CONFIGURATION_SCHEMA.md)
- [Input and Verdict Formats](INPUT_AND_VERDICT_FORMATS.md)
- [Framework Adapter Development Guide](ADAPTER_DEVELOPMENT_GUIDE.md)
- [Legacy CA31 Compatibility](LEGACY_COMPATIBILITY.md)
- [Scientific Assumptions and Limitations](SCIENTIFIC_ASSUMPTIONS_AND_LIMITATIONS.md)
- [Validation and Reproducibility Evidence](VALIDATION_AND_REPRODUCIBILITY.md)
