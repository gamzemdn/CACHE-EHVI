# CACHE-EHVI release notes

## v0.3.0

- **General-purpose multi-framework optimization (`lib/cache_ehvi_generic/`, `generic.nf`, `main.nf -entry GENERIC`, `bin/run_generic.py`):** Support `2`–`32` benchmarking frameworks, arbitrary positive cost priors, heterogeneous `integer`/`numeric`/`categorical` parameter grids, explicit valid component subsets or automatic Cartesian expansion (`<= 1,000` components total), custom `initial_components`, and explicit sample/coverage/class weights preserving `C + D + W = 1` with `UNKNOWN` exclusion.
- **Configuration & framework adapter architecture (`schemas/generic-config.schema.json`, `lib/cache_ehvi_generic/adapters.py`):** Validate strict JSON configurations pre-execution and separate acquisition from framework evaluation via `precomputed` TSV tables or SHA-256-pinned, opt-in (`--trust-executables`) `executable` adapters emitting standardized `DETECTED`/`MISSED` verdicts and measured exact evaluation work (`measured_work_seconds`), kept strictly separate from cost priors and unlocked configuration counts.
- **Dynamic GP & preserved `B1` / `B4 Exact` guarantees:** Dynamically build `Float64` feature encodings (`1`–`256` dimensions), fit fresh CPU `float64` `SingleTaskGP` models (`Standardize(m=2)`), reject incompatible historical GP state reuse, and delegate without weakening mathematical bounds, `Float64` guards, finalist verification, or deterministic tie-breaking to `B1ReferenceSelector` (`b1`, Reference acquisition method) and `B4PrunedSelector` (`b4_exact`, Decision-preserving acquisition acceleration).
- **Atomic chained checkpoints & Nextflow `-resume`:** Commit immutable `checkpoint-0000..NNNN/{record,receipt}.json` chains and `latest.json` bound cryptographically to config, schema, registry, adapters, scientific settings, source digests, runtime versions, and strategy.
- **Bounded validation & documentation (`examples/generic/`, `tests/generic/`, `docs/generic/`):** Add three bounded synthetic fixtures (`4+10` Truvari + synthetic `SVMaker`, `4+4+2`, and `1+3+5+2`) plus adversarial schema, tie, bound, adapter, checkpoint-corruption, and Nextflow resume tests alongside full user, schema, adapter, compatibility, and limitation guides. Clearly identify `SVMaker` as a synthetic 10-parameter demonstration adapter, not a published benchmarking tool.
- **Preserved `v0.2.1` legacy reproduction:** Keep the `v0.2.1` `CA31` reproduction entry points (`ACQUIRE_ONE`, `SMOKE`, `bin/run_cache_ehvi_pipeline.py`), `lib/cache_ehvi/`, `experimental/cache_ehvi_exp/`, canonical `W` notation, and `Q_*` input aliases byte-identical to `v0.2.1`.

## v0.2.1

- Use W for Wrong Consensus in exact tables, fixtures, and documentation. The [column mapping](docs/INPUTS.md#wrong-consensus-columns) documents the four historical input aliases.
- Read authorized historical observations and trusted composer metrics in their original format. Check for duplicate headers, conflicting aliases and missing required fields.
- Keep acquisition, recomposition and stopping calculations unchanged. Checkpoint and Nextflow cache reuse still require the original release and matching input bytes.

## v0.2.0

Source repository [gamzemdn/CACHE-EHVI](https://github.com/gamzemdn/CACHE-EHVI). The original project software and accompanying documentation use the [MIT license](LICENSE).

- Package the local research workflow with B1 as the default Nextflow acquisition strategy and B4 Exact as an optional strategy. B2, B3, and B4 Stop-only remain experimental.
- Preserve canonical B1 scoring and the accepted B4 Exact implementation. Pruned candidates report upper bounds separately from exact score fields. Checkpoint records bind the strategy and require the corresponding request and original session for direct resume.
- Include synthetic fixtures, a hash-locked CPU dependency environment, installation and resume instructions, and input contracts.
- Record validation on isolated Linux for both synthetic strategies, checkpoint resume, and one authorized CA31 historical checkpoint using a previously fitted GP and matched draws.
- Require authorized CA31-compatible inputs for production. General-purpose datasets and arbitrary VCF inputs are outside the supported scope. Docker, SLURM, and GitHub-hosted CI are unvalidated.
