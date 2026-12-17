# Generic Configuration Schema (`schema_version: 1`)

Every generic run reads a strict UTF-8 JSON configuration validated against [`schemas/generic-config.schema.json`](../../schemas/generic-config.schema.json) and `lib/cache_ehvi_generic/config.py`. Unknown fields, duplicate JSON keys, `NaN`/`Infinity` literals, and invalid paths are rejected before any computation starts.

YAML 1.2 parsers that emit standard JSON are compatible; the core validator parses strict JSON natively with zero external YAML dependencies.

## Top-level structure

| Field | Required | Type / Domain | Description |
| --- | --- | --- | --- |
| `schema_version` | Yes | Constant `1` | Schema contract version. |
| `description` | No | Printable string (1–512 chars) | Human-readable dataset or experiment note. |
| `events` | Yes | Relative path | Aligned truth table TSV (`truth.tsv`). Resolved relative to the config file directory. |
| `output` | Yes | Relative path | Checkpoint output directory. Must not be a symlink, an existing file, or an ancestor of any input file. |
| `aggregation` | Yes | Object | Explicit sample, coverage, and class weights (`PRESENT`, `ABSENCE`). |
| `acquisition` | Yes | Object | Strategy (`b1` or `b4_exact`), 2D reference point, seed, work budget, and stopping rules. |
| `frameworks` | Yes | Array (`2`–`32` items) | Framework parameter spaces, initial component IDs, cost priors, and adapters. |

Identifiers (`framework.name`, parameter names, component IDs, event IDs, sample/coverage names, adapter input keys) must match `[A-Za-z0-9][A-Za-z0-9_.-]{0,79}`.

## `aggregation` block

```json
"aggregation": {
  "samples": { "SampleA": 0.72, "SampleB": 0.28 },
  "coverage": { "20x": 0.35, "45x": 0.65 },
  "classes": { "PRESENT": 0.6, "ABSENCE": 0.4 }
}
```

- Each weight must lie in `[1e-12, 1.0]`.
- Weights within `samples`, within `coverage`, and within `classes` (`PRESENT` + `ABSENCE`) must each sum to `1.0` within `1e-12`.
- `classes` must contain exact keys `"PRESENT"` and `"ABSENCE"`.

## `acquisition` block

| Field | Type / Domain | Meaning |
| --- | --- | --- |
| `strategy` | `"b1"` or `"b4_exact"` | `b1` = Reference acquisition method; `b4_exact` = Decision-preserving acquisition acceleration. |
| `reference` | Array `[r_D, r_W]`, each in `[1e-9, 2.0]` | Fixed 2D minimization hypervolume reference point for `(D_macro, W_macro)`. Held constant across the run. |
| `seed` | Integer in `[0, 1,000,000]` | Base acquisition RNG seed. Candidate seed is `seed * 100000 + (iteration - 1) * 1000 + candidate_order`. |
| `budget_seconds` | Number in `[1e-12, 1e15]` | Budget on cumulative `measured_work_seconds` (separate from acquisition compute time and `cost_prior_seconds`). |
| `low_gain_threshold` | Number in `[0, 1]` | Relative EHG threshold ($\rho < \text{threshold}$ counts as a low-gain step, e.g. `0.01` = 1%). |
| `low_gain_patience` | Integer in `[1, 1000]` | Consecutive low-gain steps before `LOW_EXPECTED_GAIN_PATIENCE_REACHED`. |
| `max_steps` | Integer in `[1, 1000]` | Maximum optimization steps before `MAX_STEPS_REACHED`. |

## `frameworks[]` and parameter encoding

Each framework entry specifies:

- `name`: Globally unique framework identifier.
- `description` *(optional)*: Printable note (1–512 chars).
- `synthetic_demonstration` *(optional boolean, default `false`)*: Marks synthetic demonstration adapters explicitly in metadata and checkpoints.
- `parameters`: Non-empty array of parameter objects (`name`, `type`, `values`):
  - `"integer"` or `"numeric"`: `values` is a non-empty array of unique finite values (`lo == hi -> 0.0`, else linearly normalized to `(v - lo) / (hi - lo)` in `[0, 1]`). Any IEEE-754 `Float64` encoding collision after normalization is rejected.
  - `"categorical"`: `values` is a non-empty array of unique printable strings (`len <= 128`, `K <= 256`), encoded as a `K`-dimensional one-hot vector preserving declared order.
- `components` *(optional)*: Explicit list of valid `{ "id": "...", "parameters": { ... } }` objects. If omitted, CACHE-EHVI automatically enumerates the full Cartesian product of declared parameter grids as `<framework.name>.0001`, `<framework.name>.0002`, etc. Total components across all frameworks cannot exceed `1,000`, component IDs must be globally unique, and all parameter combinations and feature vectors within a framework must be unique.
- `initial_components`: Non-empty subset of component IDs already evaluated at step 0. The initial Cartesian product across all frameworks must contain `2` to `50,000` configurations.
- `cost_prior_seconds`: Positive finite planning cost prior (`[1e-12, 1e12]`) used only as the denominator in EHG-per-second ranking (`alpha = EHG / cost_prior_seconds`). Never confused with `measured_work_seconds` or `unlocked_configurations`.
- `adapter`: Either `precomputed` (`kind`, `verdicts`, `work`) or `executable` (`kind`, `executable`, `sha256`, optional `inputs`, optional `timeout_seconds` in `[1, 3600]`).

## Complete example: Truvari (4 parameters) + synthetic SVMaker (10 parameters)

See [`examples/generic/truvari-svmaker/config.json`](../../examples/generic/truvari-svmaker/config.json) for the complete validated file.

- **`Truvari` (4 parameters, `synthetic_demonstration: false`):** Uses integer `refdist` and numeric `pctsize`, `pctseq`, `pctovl` (encoded width `4`), `cost_prior_seconds: 1.5`, initial cache `["Truvari.c01", "Truvari.c02"]`.
- **`SVMaker` (10 parameters, `synthetic_demonstration: true`):** Uses 4 integers (`parameter_01`, `04`, `07`, `10`), 3 categoricals (`parameter_02`, `05`, `08` × 3 categories = 9 one-hot features), and 3 numerics (`parameter_03`, `06`, `09`) -> encoded width `16` (total joint GP width `4 + 16 = 20`), `cost_prior_seconds: 3.5`, initial cache `["SVMaker.c01"]`.

> **Synthetic adapter disclosure:** `SVMaker` in this example is a synthetic framework adapter created solely to demonstrate mixed 10-parameter schema definition and encoding. It is not an actual published SV benchmarking tool.
