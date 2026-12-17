# Install and run CACHE-EHVI v0.3.0

Use a local copy of the release tree. After the tag is published, select `v0.3.0` in the [source repository](https://github.com/gamzemdn/CACHE-EHVI).

The local package targets Linux x86-64 with glibc at least 2.28, CPython 3.11.16, Java 17, Bash 4 or later, curl and coreutils. The smoke validation used Ubuntu 22.04.5, OpenJDK 17.0.21.1 and Nextflow 25.10.9. The installer checks the SHA-256 of the official standalone Nextflow release, and the lock pins all 28 Python wheel versions and their SHA-256 values. Setup requires network access to public dependency sources unless the verified installer artifact and exact wheels are provided offline. The smoke generates fixture files locally and runs offline.

Activate the interpreter before installing the lock. Set `JAVA_HOME` to a Java 17 installation if an earlier Java takes precedence on your PATH. Set `NXF_HOME` to a writable external cache directory if needed. Nextflow `-w /absolute/path/to/work` selects a writable task workspace. Run from the readable package directory or pass `/path/to/package/main.nf`. Relative parameter paths resolve against the Nextflow launch directory.

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install --require-hashes -r envs/linux-x86_64-py311.lock
python -m pip check
bash bin/install_nextflow.sh "$PWD/.local-bin/nextflow"
export PATH="$PWD/.local-bin:$PATH"
python -B bin/public_manifest.py --verify
```

For an offline install, prefetch exactly the lock's wheels with `python -m pip download --require-hashes -r envs/linux-x86_64-py311.lock -d /path/to/wheels` on a compatible connected machine. Install them using `python -m pip install --no-index --find-links=/path/to/wheels --require-hashes -r envs/linux-x86_64-py311.lock`. The locked binary wheels target CPython 3.11 and Linux x86-64. Dependency refreshes and installation on another architecture require separate validation.

## Run and resume

### General-purpose workflow (`GENERIC` entry and `bin/run_generic.py`)

Use `-entry GENERIC` (or `generic.nf`) with a validated schema v1 JSON configuration (`schemas/generic-config.schema.json`). See [the Generic User Guide](generic/USER_GUIDE.md) and [Configuration Schema](generic/CONFIGURATION_SCHEMA.md) for custom datasets.

```bash
python -B bin/run_generic.py --config examples/generic/truvari-svmaker/config.json --validate-only
nextflow run main.nf -entry GENERIC --python "$(command -v python)" \
  --generic_config examples/generic/truvari-svmaker/config.json --generic_step_limit 1
nextflow run main.nf -entry GENERIC --python "$(command -v python)" \
  --generic_config examples/generic/truvari-svmaker/config.json -resume
```

Pass `--generic_trust_executables true` (`--trust-executables` on CLI) only when all declared executable adapters and inputs have verified SHA-256 checksums. Resume checks bind the configuration, schema, registry, adapters, scientific settings, source files, runtime versions, and acquisition strategy via `checkpoint-XXXX/{record,receipt}.json` and `latest.json`.

### Legacy `CA31` and synthetic `SMOKE` workflows

The [README](../README.md) covers the two synthetic strategies through the legacy Nextflow workflow modules. For a sequence and validated state restoration, use the launcher and keep the run directory on the same filesystem. This example advances a fresh synthetic B4 run one step and then resumes to at most two committed steps.

```bash
python bin/make_smoke_inputs.py --outdir runs/fixture-sequence --acquisition-strategy b4_exact
python bin/run_cache_ehvi_pipeline.py --run-dir runs/b4-sequence --fixture-dir runs/fixture-sequence \
  --profile smoke --acquisition-strategy b4_exact --target-iteration 1
python bin/run_cache_ehvi_pipeline.py --run-dir runs/b4-sequence --fixture-dir runs/fixture-sequence \
  --profile smoke --acquisition-strategy b4_exact --target-iteration 2
```

For authorized CA31 acquisition, replace the absolute placeholders and the trusted manifest digest before running. Use a new `--run-dir` for B4. For B1, omit the strategy argument or use `--acquisition-strategy b1`.

```bash
python bin/run_cache_ehvi_pipeline.py \
  --run-dir runs/production-b4 \
  --initial-exact /path/to/authorized/initial.tsv.gz \
  --component-bundle /path/to/authorized/bundle \
  --bundle-manifest-sha256 TRUSTED_SHA256 \
  --registry /path/to/authorized/registry.tsv \
  --x2601 /path/to/authorized/X2601.npy \
  --mapping /path/to/authorized/mapping.tsv.gz \
  --feature-table /path/to/authorized/feature_table.tsv.gz \
  --profile local --acquisition-strategy b4_exact --target-iteration 1
```

Run the same arguments with a higher target to advance further. The launcher forwards the selected strategy and uses its active Python for all processes. It locates Nextflow on PATH or via `--nextflow`. Use the single-step `ACQUIRE_ONE` entry and [authorized parameter template](../examples/acquire-authorized.json) when state and the current exact rows already exist. Pass `--python "$(command -v python)"` to Nextflow so each task uses the locked interpreter. The production `local` profile requests eight CPUs and 12 GB for scoring. Historical dense fits can exceed these requests. Set resources for your authorized input sizes with a reviewed Nextflow configuration.

## Optional deployment templates

Docker and SLURM are unvalidated. The Dockerfile template expects a pinned CPython base image and installs the same lock. The Docker profile requires a digest-pinned image containing that environment and a Python executable inside it. Keep `--python python3` with that profile. No image or binary is bundled. A deployment must test permissions, staged inputs and digest stability. The SLURM template expects a user-provided queue and the same Java and Python environments available on the submitted nodes. Neither template expands the validated scope. Release validation used Linux x86-64 (`smoke` and `GENERIC` local executors). GitHub-hosted CI is a separate check.

The sequential launcher supplies no measured exact component work for B4. The direct `ACQUIRE_ONE` parameter `component_work_json` accepts independently supplied measurements for either method. Use that route when the measured-work budget determines stopping. Trusted B1 archive replay retains the historical score import and ranking behavior. It is not a new score comparison or archive certification.
