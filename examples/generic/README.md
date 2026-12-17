# CACHE-EHVI v0.3.0 Generic Synthetic Examples

These three small fixtures test heterogeneous parameter counts, dynamic Gaussian process fitting, and exact `N`-framework consensus composition (`C + D + W = 1`). All event labels, verdicts, and measured-work tables here are **synthetic validation data**, not real human genomic cohorts or real tool runs.

> **Important disclosure:** `SVMaker`, `SyntheticBenchmark`, `SyntheticMatcher`, and `SyntheticA`–`SyntheticD` are synthetic framework adapters built only to validate configuration schemas and workflow generality. None of them is an actual published structural variant benchmarking tool, and passing these fixtures does not establish compatibility with real external binaries.

## Fixture summary

| Fixture | Frameworks | Parameter structure | Encoded GP feature width | Key capability exercised |
| --- | --- | --- | --- | --- |
| [`truvari-svmaker`](truvari-svmaker/config.json) | `Truvari`, `SVMaker` (synthetic) | `4 + 10` | `20` | Two-framework heterogeneous optimization (`integer`, `numeric`, `categorical` one-hot) |
| [`three-frameworks`](three-frameworks/config.json) | `Truvari`, `SyntheticBenchmark`, `SyntheticMatcher` | `4 + 4 + 2` | `14` | Three-framework consensus matching the original `4+4+2` parameter count structure |
| [`four-frameworks`](four-frameworks/config.json) | `SyntheticA`, `SyntheticB`, `SyntheticC`, `SyntheticD` | `1 + 3 + 5 + 2` | `19` | Four-framework optimization mixing automatic Cartesian expansion (`SyntheticA`) and explicit component subsets |

## Validate or run locally

Run schema/input preflight only (writes no output files):

```bash
python -B bin/run_generic.py --config examples/generic/truvari-svmaker/config.json --validate-only
```

Run end-to-end Nextflow execution using the `-entry GENERIC` workflow in `main.nf` (use a writable copy if you do not want outputs written under `runs/`):

```bash
nextflow run main.nf -entry GENERIC --python "$(command -v python)" --generic_config examples/generic/truvari-svmaker/config.json
```

See [the generic user guide](../../docs/generic/USER_GUIDE.md) and [validation guide](../../docs/generic/VALIDATION_AND_REPRODUCIBILITY.md) for resume and testing instructions.
