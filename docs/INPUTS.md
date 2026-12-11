# Input and output contracts

Use `SMOKE` with a generated fixture or `ACQUIRE_ONE` with the authorized historical input contract. The [parameter schema](../schemas/params.schema.json) and [state schema](../schemas/checkpoint.schema.json) document the expected JSON. Nextflow checks required files, strategy, bundle provenance and prior observation identity. The Python stages enforce the numerical and checkpoint-specific contracts.

| Input | Required content |
| --- | --- |
| `state_file` | JSON with running status, last committed iteration, next iteration, exact row count, per-framework cache counts, cumulative exact work and stopping history. A versioned strategy binds resumed runs. |
| `observed_exact` | TSV or gzipped TSV. Unique `triplet`, framework component IDs `truvari`, `svbenchmark`, `evalsvcallers`, matching component indices and parameters, and the 13 metrics from `lib/cache_ehvi/composition.py`. The surrogate uses ordered `D_macro`, `W_macro` values. Keep the historical feature-aligned row order. |
| `acq_registry` | Framework component table with unique IDs and parameters. The production loader requires 625 TV, 625 SVB and 25 EV rows. |
| `acq_x2601`, `acq_mapping`, `acq_feature_table` | The original 2,601×10 Float64 feature matrix with its frozen array digest, the ordered 2,601-row mapping to canonical components, and expanded feature vectors with 4 TV, 4 SVB and 2 EV features. The strict production loader is unchanged. |
| `component_bundle`, `bundle_manifest_sha256` | Trusted directory containing `manifest.json`, `compose_metrics.py` and `component_cache.zip`. Obtain the digest independently from a trusted source. The manifest gives exact file hashes and the function AST digest. The ZIP includes class-, sample- and condition-keyed masks and their digests. Exact recomposition executes the bundled function. Only use authenticated code. A manifest supplied with an untrusted bundle gives no assurance about its author. |
| `present_sparse`, `absence_sparse` | Optional paired exact detections for the selected component when missing from the trusted bundle. Each TSV names `sample`, `condition` and the truth ID fields. Install both or neither. A missing selected component or failed exact regression aborts composition. |
| `component_work_json` | Optional measured `present_work_seconds` and `absence_work_seconds`. Values must be finite and nonnegative. With no supplied work the existing accounting defaults to zero. Supply real measurements for budget interpretation. This is separate from EHG cost priors and acquisition time. |
| `frozen_gp_dir`, `frozen_gp_state_sha256`, `frozen_gp_metadata_sha256` | Optional single-step archived-state acquisition through `ACQUIRE_ONE`. The directory contains `gp_state.pt` and `gp_state.meta.json`. Supply both trusted digests independently. The frozen loader requires the canonical `model_key` envelope and verifies training X and Y array digests, row and feature counts, objective count 2, noise, CPU, Float64 and reference. An old sidecar without that envelope requires a verified conversion. Use only a trusted serialized state. These flags cannot be combined with score replay. |
| `reuse_scores` | Trusted legacy full-score table for production B1 replay only. It follows the frozen B1 import contract. Keep its source and step binding under external provenance control. B4 Exact and SMOKE reject score reuse. |

The synthetic bundle has fictional masks and a simple arithmetic composer. Its registry and observations are available in `tests/fixtures/` and are regenerated with the built-in command. The numerical fields and historical-style IDs serve the existing interfaces. They are fictional observations with no human sample records. `SMOKE` pins the synthetic bundle manifest digest in this source package.

The workflow emits a proposal, evidence from the scan, exact recomposition outputs and an iteration receipt. The price-normalized selection uses EHG divided by the frozen framework cost prior. The raw maximum is ranked by EHG and can refer to a different component. Production B4 calls the frozen CPU Float64 B4 Exact implementation with the B1 candidate order and candidate-seed formula. Candidate order stays fixed while B4 may visit candidates in a different order. This release does not generalize the historical contract to arbitrary cohorts or registries.

Failure exits nonzero for incompatible state, missing paths, untrusted input digests, wrong feature dimensions, failed composition or gaps in a published commit. Neither a partial proposal nor an unverified Nextflow directory is a completed checkpoint.

## Wrong Consensus columns

`W_macro` is the class-balanced macro rate of wrong unanimous consensus. `PRESENT_W_macro` covers unanimous misses on PRESENT truth and `ABSENCE_W_macro` covers unanimous detections on ABSENCE truth. `weighted_W_total` is the existing weighted count. The class definitions, weights, and ordered Float64 objectives are unchanged.

| Canonical field | Historical input alias |
| --- | --- |
| `W_macro` | `Q_macro` |
| `PRESENT_W_macro` | `PRESENT_Q_macro` |
| `ABSENCE_W_macro` | `ABSENCE_Q_macro` |
| `weighted_W_total` | `weighted_Q_total` |

The reader accepts either name for each field. When both are present their finite Float64 values must have identical bits. Conflicting aliases, duplicate headers, missing required columns or values, and nonfinite metrics fail validation. The workflow hashes original input files and normalizes their field names in memory. Keep archived observations, trusted bundles, and saved GP files in their original form.

New `new_exact_triplets.tsv` and `exact_observed_objective_set_*.tsv.gz` files use only the canonical field names. Update any downstream code that reads these columns by name. Candidate EHG and bound fields retain their existing names. See [checkpoint compatibility](CHECKPOINTS.md#resume-rules) before changing release versions.
