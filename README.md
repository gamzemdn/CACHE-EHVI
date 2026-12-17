# CACHE-EHVI v0.3.0

CACHE-EHVI selects the next framework component using expected hypervolume gain (EHG) per cost-prior second in a two-objective search over macro disagreement (`D_macro`) and macro Wrong Consensus (`W_macro`), preserving `C + D + W = 1`.

**Supported Nextflow acquisition strategies:**

- **`b1` (Reference acquisition method):** Evaluates every remaining framework component using fixed-seed Monte Carlo EHG over newly unlocked joint configurations.
- **`b4_exact` (Decision-preserving acquisition acceleration):** Computes the identical selection, raw maximum, and stopping decision on matched posterior draws using exact Pareto reduction, certified upper bounds, `Float64` safety guards, and finalist verification.

Exploratory strategies (`B2`, `B3`, and `B4 Stop-Only`) remain internal research implementations and are not exposed as supported `v0.3.0` Nextflow options.

Source repository [gamzemdn/CACHE-EHVI](https://github.com/gamzemdn/CACHE-EHVI). Original project software and accompanying documentation are licensed under the [MIT license](LICENSE). External dependencies retain their own terms ([third-party notices](THIRD_PARTY_NOTICES.md), [redistribution inventory](docs/REDISTRIBUTION.md)).

## Two supported workflows in v0.3.0

1. **General-purpose configurable workflow (`main.nf -entry GENERIC`, `generic.nf`, `bin/run_generic.py`):** Supports `2`–`32` benchmarking frameworks, heterogeneous parameter grids (`integer`, `numeric`, `categorical`), custom `samples`/`coverage`/`classes` weights, `precomputed` TSV tables or explicitly trusted (`--trust-executables`), SHA-256-pinned executable adapters, dynamic CPU `Float64` GP fitting, and atomic SHA-256-chained checkpoints with same-version `-resume`.
2. **Legacy `CA31` reproduction workflow (`main.nf -entry ACQUIRE_ONE` and `SMOKE`, `bin/run_cache_ehvi_pipeline.py`):** Preserved identically from `v0.2.1` for reproducing historical `CA31` 3-framework (`4+4+2`) experiments, reading `Q_*` aliases alongside canonical `W_*` columns, and validating authorized `CA31` bundles.

## Validation, scope, and limitations

- **Synthetic generalizability vs real genomic validation:** The `v0.3.0` generic engine is validated locally on Linux x86-64 across three bounded synthetic fixtures ([`examples/generic/`](examples/generic/README.md)): **A** (`Truvari` + synthetic `SVMaker`, `4+10` parameters), **B** (`4+4+2`), and **C** (`1+3+5+2`). Passing synthetic fixtures validates software generalizability and `B1`/`B4 Exact` sample-exact parity under shared GP draws; it does **not** constitute empirical validation on real non-CA31 genomic cohorts or external bioinformatics executables.
- **Synthetic `SVMaker` notice:** `SVMaker` in [`examples/generic/truvari-svmaker/`](examples/generic/truvari-svmaker/config.json) is a **synthetic framework adapter** created solely to demonstrate a 10-parameter interface. It is not an actual published SV benchmarking tool.
- **Historical CA31 evidence:** Legacy `CA31` production still requires authorized CA31 inputs outside this repository. Neither legacy Stage 4/5 findings nor `v0.3.0` generic checks establish an independent end-to-end wall-clock speedup of `B4 Exact` over Pareto reduction alone on large late-stage batches.
- **Deployment templates:** Docker, SLURM, and GitHub-hosted CI templates remain unvalidated locally unless explicitly tested in your target environment.

## Local quickstart on Linux x86-64

Install CPython 3.11.16, an OpenJDK 17 runtime, Bash 4+, `curl`, and coreutils from this directory:

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install --require-hashes -r envs/linux-x86_64-py311.lock
python -m pip check
bash bin/install_nextflow.sh "$PWD/.local-bin/nextflow"
export PATH="$PWD/.local-bin:$PATH"
python -B bin/public_manifest.py --verify
```

### Run the general-purpose workflow (`GENERIC`)

```bash
python -B bin/run_generic.py --config examples/generic/truvari-svmaker/config.json --validate-only
nextflow run main.nf -entry GENERIC --python "$(command -v python)" \
  --generic_config examples/generic/truvari-svmaker/config.json --generic_step_limit 1
nextflow run main.nf -entry GENERIC --python "$(command -v python)" \
  --generic_config examples/generic/truvari-svmaker/config.json -resume
```

Outputs are written atomically to the configured output directory (`checkpoint-0000/`, `checkpoint-0001/`, ..., `latest.json`). See the [Generic User Guide](docs/generic/USER_GUIDE.md), [Configuration Schema](docs/generic/CONFIGURATION_SCHEMA.md), and [Adapter Development Guide](docs/generic/ADAPTER_DEVELOPMENT_GUIDE.md) for custom frameworks.

### Run the preserved legacy smoke workflow (`SMOKE` / `ACQUIRE_ONE`)

```bash
python bin/make_smoke_inputs.py --outdir runs/fixture-b1 --acquisition-strategy b1
python bin/make_smoke_inputs.py --outdir runs/fixture-b4 --acquisition-strategy b4_exact
nextflow run main.nf -entry SMOKE -profile smoke -params-file examples/smoke-b1.json --python "$(command -v python)"
nextflow run main.nf -entry SMOKE -profile smoke -params-file examples/smoke-b4.json --python "$(command -v python)"
```

Run the full local regression suite (`v0.2.1` legacy tests, `v0.3.0` generic unit/adversarial tests, and both Nextflow integration suites):

```bash
python -B -m unittest discover -s tests -v
python -B tests/integration_smoke.py
python -B tests/generic/integration_nextflow.py --nextflow "$(command -v nextflow)" --scratch /tmp/cache-ehvi-generic-nf
```

See [Artifact Inventory](PUBLIC_RELEASE_FILE_INVENTORY.md), [Legacy Compatibility](docs/generic/LEGACY_COMPATIBILITY.md), [Scientific Assumptions and Limitations](docs/generic/SCIENTIFIC_ASSUMPTIONS_AND_LIMITATIONS.md), and [Release Notes](CHANGELOG.md).
