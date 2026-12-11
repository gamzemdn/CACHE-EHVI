# CACHE-EHVI release notes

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
