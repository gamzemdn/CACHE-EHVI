# CACHE-EHVI v0.2.1 public artifact inventory

The [artifact manifest](PUBLIC_ARTIFACT_MANIFEST.json) lists the payload files by relative path, byte size, and SHA-256. It excludes its own entry. The inventory covers the research implementation release.

| Paths | Contents |
| --- | --- |
| `lib/cache_ehvi/`, `experimental/cache_ehvi_exp/` | Project scoring, recomposition, and checkpoint code. B1 is the default acquisition strategy and B4 Exact is optional. B2, B3, and B4 Stop-only are experimental. |
| `main.nf`, `nextflow.config`, `modules/`, `subworkflows/`, `conf/`, `bin/` | Nextflow workflow and local tools. Runtime installers use public distributions and verify their hashes. |
| `tests/`, `examples/`, `schemas/` | Self-contained synthetic tests and inputs, and schemas for local execution with authorized data. |
| `envs/`, `containers/`, `.github/workflows/` | Dependency lock and execution templates. Docker, SLURM, and GitHub-hosted CI are unvalidated. |
| `README.md`, `docs/`, `CHANGELOG.md`, `CITATION.cff`, `THIRD_PARTY_NOTICES.md`, `LICENSE`, `.gitignore` | Usage, scope, release notes, citation, third-party notices, project license, and local exclusions. |

The public distribution excludes historical inputs and model states, the production bundle, third-party framework matchers and modified EvalSVcallers adapters, private canary evidence, and agent records. [Project license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Dependency inventory](docs/REDISTRIBUTION.md)
