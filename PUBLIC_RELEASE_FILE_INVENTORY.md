# CACHE-EHVI v0.3.0 public artifact inventory

The [artifact manifest](PUBLIC_ARTIFACT_MANIFEST.json) lists every release payload file by relative path, byte size, and SHA-256. It excludes `.git/` and its own entry. The inventory covers both the preserved `v0.2.1` `CA31` reproduction release and the new `v0.3.0` general-purpose workflow.

| Paths | Contents |
| --- | --- |
| `lib/cache_ehvi/`, `experimental/cache_ehvi_exp/` | Preserved `v0.2.1` scoring, recomposition, and checkpoint code. `b1` (Reference acquisition method) is default and `b4_exact` (Decision-preserving acquisition acceleration) is optional. Exploratory `b2`, `b3`, and `B4 Stop-only` remain internal research modules outside Nextflow user workflows. |
| `lib/cache_ehvi_generic/`, `generic.nf`, `bin/run_generic.py` | General-purpose `v0.3.0` workflow engine supporting `2`–`32` frameworks, heterogeneous parameter grids, `precomputed` and SHA-256-pinned `executable` adapters, dynamic GP encoding/fitting, exact `C+D+W=1` bitmask composition, and chained atomic checkpoints. |
| `main.nf`, `nextflow.config`, `modules/`, `subworkflows/`, `conf/`, `bin/` | Nextflow entry points (`GENERIC`, `ACQUIRE_ONE`, `SMOKE`) and local installers/verifiers. Runtime installers fetch public distributions and verify SHA-256 digests. |
| `schemas/` | JSON schemas for `CA31` checkpoints, Nextflow parameters (`params.schema.json`), and generic configurations (`generic-config.schema.json`). |
| `examples/` (`examples/*.json`, `examples/generic/`) | Legacy parameter templates plus three bounded synthetic generic fixtures (`truvari-svmaker` [4+10, where `SVMaker` is synthetic], `three-frameworks` [4+4+2], and `four-frameworks` [1+3+5+2]). |
| `tests/` (`tests/*.py`, `tests/fixtures/`, `tests/generic/`) | Preserved `v0.2.1` unit and Nextflow `SMOKE` tests plus expanded `v0.3.0` unit, parity, tie, bound, adapter, checkpoint, and Nextflow `GENERIC` integration/resume tests. |
| `docs/` (`docs/*.md`, `docs/generic/*.md`) | Installation, portability, input/checkpoint contracts, redistribution inventory, and complete `v0.3.0` generic user/schema/adapter/scientific guides. |
| `envs/`, `containers/`, `.github/workflows/` | Hash-locked Linux x86-64 CPython 3.11 dependency file and unvalidated Docker/SLURM/CI templates. |
| `README.md`, `CHANGELOG.md`, `CITATION.cff`, `THIRD_PARTY_NOTICES.md`, `LICENSE`, `.gitignore` | Release overview, changelog, citation metadata, third-party notices, MIT license, and ignore rules. |

The public distribution excludes historical biological inputs and GP model states, the `CA31` production bundle, third-party framework matchers and modified `EvalSVcallers` adapters, private review evidence, and agent governance ledgers. [Project license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Dependency inventory](docs/REDISTRIBUTION.md)
