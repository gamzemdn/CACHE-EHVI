# Generic Workflow Validation and Reproducibility Evidence

All `v0.3.0` validations run locally on Linux x86-64 inside isolated disposable directories using the hash-locked Python 3.11.16 dependency environment ([`envs/linux-x86_64-py311.lock`](../../envs/linux-x86_64-py311.lock)) and Nextflow `25.10.9` with Java 17 and `NXF_OFFLINE=true`.

No historical 82-checkpoint `CA31` runs, Stage 5 fresh-GP runs, or real genomic VCF pipelines were rerun during `v0.3.0` development.

## Bounded synthetic test fixtures

| Fixture | Frameworks | Structure (`width`) | Initial rows | Steps tested | Capabilities verified |
| --- | --- | --- | --- | --- | --- |
| A: [`truvari-svmaker`](../../examples/generic/truvari-svmaker/config.json) | `Truvari` + synthetic `SVMaker` | `4 + 10` (`20`) | `2` | `2` | Heterogeneous numeric/integer/categorical GP, split `selected != raw_max`, Utopia pruning |
| B: [`three-frameworks`](../../examples/generic/three-frameworks/config.json) | `Truvari` + synthetic benchmark/matcher | `4 + 4 + 2` (`14`) | `2` | `2` | 3-framework consensus parity, all pruning stages (`utopia`, `sum_bound`, `mc_prefix`) |
| C: [`four-frameworks`](../../examples/generic/four-frameworks/config.json) | `SyntheticA`–`SyntheticD` | `1 + 3 + 5 + 2` (`19`) | `2` | `2` | 4-framework automatic Cartesian expansion + explicit subsets, constant-column `W_macro` initial fit |

## Reproducible local verification commands

Run all commands from the release root directory after activating `.venv` and putting `nextflow` on `PATH`:

```bash
# 1. Verify release file integrity
python -B bin/public_manifest.py --verify

# 2. Run all v0.2.1 legacy unit tests + all v0.3.0 generic unit, parity, tie, and adversarial tests
python -B -m unittest discover -s tests -v

# 3. Run legacy v0.2.1 Nextflow SMOKE + checkpoint recovery integration suite
python -B tests/integration_smoke.py

# 4. Run v0.3.0 Nextflow GENERIC integration + resume + parity + rejection suite in a scratch directory
python -B tests/generic/integration_nextflow.py --nextflow "$(command -v nextflow)" --scratch /tmp/cache-ehvi-generic-nf
```

Expected behavior:
- `public_manifest.py --verify` checks exact byte size and SHA-256 of every declared file (exits `0`).
- `unittest discover -s tests -v` runs both legacy `v0.2.1` tests (`test_optimizer_and_checkpoint.py`, `test_release.py`) and `tests/generic/test_generic.py`, verifying `B1` (`b1`) vs `B4 Exact` (`b4_exact`) exact posterior draw SHA-256 parity, bound admissibility within Higham/`Float64` guards, objective parity against direct enumeration, `CA31` aggregation weight equivalence, deterministic tie/threshold boundaries, trusted executable adapter pinning, CLI error exit codes, and checkpoint corruption rejection.
- `tests/generic/integration_nextflow.py` validates `--generic_validate_only true`, runs Step 1 (`--generic_step_limit 1`), resumes Step 2 (`-resume`), asserts `B1`/`B4 Exact` decision/gate parity on all 3 fixtures, and asserts invalid configurations and tampered checkpoints fail cleanly without altering committed files.
