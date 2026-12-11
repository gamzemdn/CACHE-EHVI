# CACHE-EHVI v0.2.1

CACHE-EHVI selects the next framework component using expected hypervolume gain (EHG) per predicted exact evaluation second. Hypervolume measures the area covered by the current solutions in a two-objective search. Nextflow runs the proposal, exact recomposition and checkpoint commit as three dependent tasks.

B1 is the default Nextflow acquisition strategy (`--acquisition_strategy b1`). B4 Exact (`--acquisition_strategy b4_exact`) is optional. B2, B3, and B4 Stop-only are experimental Python implementations.

Source repository [gamzemdn/CACHE-EHVI](https://github.com/gamzemdn/CACHE-EHVI). Original project software and accompanying documentation are available under the [MIT license](LICENSE). External dependencies retain their own terms. [Third-party notices](THIRD_PARTY_NOTICES.md)

The ordered objectives are macro disagreement (`D_macro`) and macro Wrong Consensus (`W_macro`). New exact tables use the W names. The [input contract](docs/INPUTS.md#wrong-consensus-columns) lists aliases for reading archived inputs, and the [checkpoint notes](docs/CHECKPOINTS.md) describe version-specific resume.

## Validation and scope

The Linux synthetic smoke covers both acquisition strategies, exact recomposition, checkpoint commits, and resume. The v0.2.0 production canary used one authorized CA31 historical checkpoint with a previously fitted GP and matched Monte Carlo draws. B1 and B4 Exact agreed on the selected component, the formal raw maximum, and the stopping decision at that checkpoint. v0.2.1 updates the notation and retains the acquisition and recomposition calculations.

The pruning argument assumes admissible bounds for the same fixed samples and a shared scoring and tie-breaking contract. Float64 agreement was checked empirically. A pruned row reports an upper bound with an empty exact-score field. Fewer hypervolume evaluations measure reduced work. This release validation does not establish a measured acquisition speedup.

Production requires authorized CA31-compatible inputs. General-purpose datasets and arbitrary VCF inputs are outside the supported scope. Docker and SLURM are unvalidated. This version has local Linux test coverage.

## Local quickstart on Linux x86-64

Install CPython 3.11.16, an OpenJDK 17 runtime, Bash and curl. Start from this directory.

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install --require-hashes -r envs/linux-x86_64-py311.lock
python -m pip check
bash bin/install_nextflow.sh "$PWD/.local-bin/nextflow"
export PATH="$PWD/.local-bin:$PATH"
nextflow -version
```

Use two separate run directories. The generated fixture has eight fictional training rows and six candidates. The package also includes the fixture table examples under `tests/fixtures/`.

```bash
python bin/make_smoke_inputs.py --outdir runs/fixture-b1 --acquisition-strategy b1
python bin/make_smoke_inputs.py --outdir runs/fixture-b4 --acquisition-strategy b4_exact
nextflow run main.nf -entry SMOKE -profile smoke -params-file examples/smoke-b1.json --python "$(command -v python)"
nextflow run main.nf -entry SMOKE -profile smoke -params-file examples/smoke-b4.json --python "$(command -v python)"
```

The profile runs one task at a time and uses one CPU thread for acquisition. Read the proposal at `runs/smoke-b4/proposal/proposal/proposal.json` and the verified step receipt under `runs/smoke-b4/commit/iteration_commit/`. Keep the run metadata and work directory to use Nextflow's `-resume ORIGINAL_SESSION_UUID` option with the same command. The included fixture checks the integration. Historical data and outputs are outside this package. See [portability and dataset limits](docs/PORTABILITY.md) for the boundary of supported inputs.

## Using your authorized research inputs

Use [installation and execution](docs/INSTALL.md) and [the input contract](docs/INPUTS.md) to prepare an authorized compatible CA31 bundle. Use [checkpoint and resume guidance](docs/CHECKPOINTS.md) before resuming a run or moving outputs. The repository includes unvalidated Docker and SLURM templates.

Run the included verification with `python -B -m unittest discover -s tests -v` and `python -B tests/integration_smoke.py`. The latter runs disposable tiny Nextflow jobs. See the [artifact inventory](PUBLIC_RELEASE_FILE_INVENTORY.md), [dependency rights inventory](docs/REDISTRIBUTION.md), and [release notes](CHANGELOG.md).
