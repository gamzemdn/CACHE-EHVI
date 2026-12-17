# Framework Adapter Development Guide

CACHE-EHVI `v0.3.0` cleanly separates **surrogate acquisition and exact composition** (`lib/cache_ehvi_generic/`) from **framework execution and biological SV matching**. Integrating a new caller, genotyper, or SV benchmarking matcher never requires modifying `acquisition.py`, `objectives.py`, or the frozen `b1_reference.py` / `b4_pruning.py` selectors.

> **Scope boundary:** Optimization operates strictly on standardized `DETECTED` / `MISSED` verdicts aligned to declared truth event IDs (`truth.tsv`). Passing synthetic precomputed or executable adapter tests validates software interface compliance, not biological accuracy or compatibility with unintegrated third-party callers.

## Option 1 — Precomputed adapter (`"kind": "precomputed"`)

Use `precomputed` when all candidate components in a framework grid have already been evaluated offline and exported as TSV tables:

```json
"adapter": {
  "kind": "precomputed",
  "verdicts": "Truvari.verdicts.tsv",
  "work": "Truvari.work.tsv"
}
```

At preflight and execution, `Precomputed` (`lib/cache_ehvi_generic/adapters.py`) checks:
- Exact TSV headers, no blank cells, no duplicate `(component_id, event_id)` rows.
- Every declared `component_id` has verdicts (`DETECTED` or `MISSED`) for **all** `event_id` rows in `truth.tsv`, and every `component_id` has one finite nonnegative `measured_work_seconds` entry in `*.work.tsv`.

## Option 2 — Trusted executable adapter (`"kind": "executable"`)

Use `executable` to evaluate components dynamically on demand (both initial cached components at step 0 and the single winning component selected at each iteration):

```json
"adapter": {
  "kind": "executable",
  "executable": "adapters/run_tool.py",
  "sha256": "<64-hex-sha256-of-executable>",
  "inputs": {
    "vcf_manifest": "inputs/vcfs.tsv"
  },
  "timeout_seconds": 60
}
```

### Security & integrity guarantees
1. **Explicit opt-in:** Executable adapters are **rejected** unless `--trust-executables` (CLI) or `--generic_trust_executables true` (Nextflow) is explicitly passed.
2. **SHA-256 pinning & tamper detection:** Both the executable file (which must be an executable regular file) and all declared `inputs` + `truth.tsv` are SHA-256-hashed before startup and re-verified before and after **every** subprocess invocation. Any mid-run edit aborts execution before checkpoint commit.
3. **Isolated subprocess environment:** Invoked with `[executable]` inside an empty scratch directory with a hard timeout (`1`–`3600` seconds) and a `16 MB` stdout response cap. Errors, timeouts, and stderr failures raise structured errors without mutating committed checkpoints.

### Request JSON sent on `stdin`

```json
{
  "schema_version": 1,
  "framework": "SVMaker",
  "component_id": "SVMaker.c02",
  "parameters": {
    "parameter_01": 10,
    "parameter_02": "relaxed"
  },
  "truth_tsv": "/abs/path/to/truth.tsv",
  "inputs": {
    "vcf_manifest": "/abs/path/to/vcfs.tsv"
  },
  "evaluation_sha256": "<canonical-request-sha256>"
}
```

### Required response JSON on `stdout`

Your adapter executable must run the target framework/component, measure exact evaluation wall-clock or compute seconds accurately (separately from acquisition runtime and cost priors), map each `event_id` in `truth.tsv` to `"DETECTED"` or `"MISSED"`, and print **one** finite JSON object to `stdout`:

```json
{
  "schema_version": 1,
  "component_id": "SVMaker.c02",
  "verdicts": {
    "e001": "DETECTED",
    "e002": "MISSED"
  },
  "measured_work_seconds": 14.32,
  "provenance": {
    "tool_version": "example-1.0",
    "exit_code": 0
  }
}
```

### Adapter contract requirements & error handling
- `schema_version` must be integer `1`.
- `component_id` must match the requested `component_id`.
- `verdicts` keys must **exactly equal** the complete set of `event_id`s in `truth.tsv`, with values `"DETECTED"` or `"MISSED"`.
- `measured_work_seconds` must be finite and in `[0, 1e12]`. Keep computational cost priors (`cost_prior_seconds`) separate from actual measured evaluation work!
- `provenance` must be a non-empty JSON object recording tool version, parameters applied, or environment audit info (stored immutably in `checkpoint-XXXX/record.json`).
- Any diagnostic messages should go to log files or stderr/provenance; `stdout` must contain **only** the JSON response object.

## Validating a custom adapter before publication

Before claiming support for a real SV tool:
1. Compute `sha256sum your_adapter` and pin it in `config.json`.
2. Verify determinism/alignment on a small labeled truth set against independent VCF matching scripts.
3. Run `python -B bin/run_generic.py --config config.json --trust-executables --validate-only`.
4. Clearly separate tool-specific matching assumptions (breakpoint tolerance, size similarity, genotype congruence) from CACHE-EHVI's generic multi-objective composition.
