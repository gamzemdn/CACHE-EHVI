# Legacy CA31 and v0.2.1 Compatibility

CACHE-EHVI `v0.3.0` preserves the complete `v0.2.1` `CA31` reproduction interface, frozen scientific math, and checkpoint verification rules unchanged alongside the new `-entry GENERIC` workflow.

## Side-by-side workflow comparison

| Aspect | Legacy `v0.2.1` entries (`ACQUIRE_ONE` / `SMOKE`) | Generic `v0.3.0` entry (`GENERIC` / `generic.nf`) |
| --- | --- | --- |
| Entry command | `nextflow run main.nf -entry ACQUIRE_ONE` (or `SMOKE`) or `bin/run_cache_ehvi_pipeline.py` | `nextflow run main.nf -entry GENERIC --generic_config ...` or `bin/run_generic.py` |
| Framework & parameter structure | Fixed 3 frameworks (`TV`, `SVB`, `EV`), 10 parameters (`4+4+2`), `625/625/25` registry, `2,601`-row initial archive (`17/17/9`) | Configurable `2`–`32` frameworks, heterogeneous parameter types (`integer`, `numeric`, `categorical`), `<= 1,000` components total |
| Composition & weights | Trusted ZIP `component_bundle` with `compose_metrics.py` AST pin and `CA31` sample/coverage weights (`391,816` weighted total) | `N`-framework bitmask composition on `truth.tsv` with explicit `samples`, `coverage`, and `classes` weights (`C + D + W = 1`) |
| GP model | Supports authorized frozen `CA31` GP states (`gp_state.pt` + two SHA-256 digests) or fresh `CA31` fit (`X2601` prefix) | Always fits a fresh CPU `float64` `SingleTaskGP` (`Standardize(m=2)`) with dynamic width (`1`–`256`); incompatible GP state reuse is rejected |
| Acquisition engine | `B1ReferenceSelector` (`b1`) and `B4PrunedSelector` (`b4_exact`) | Calls the exact same unmodified `B1ReferenceSelector` (`b1`) and `B4PrunedSelector` (`b4_exact`) implementations |
| Wrong Consensus (`W`) notation | Outputs canonical `W_*` columns; accepts historical `Q_*` input aliases when bitwise equal | Uses canonical `D_macro` and `W_macro` throughout (`W_*` per-class metrics) |
| Checkpoints & resume | `state.json`, `COMMIT.json`, `scientific_frozen/SHA256.tsv`, `acquisition-request.json` | Chained `checkpoint-0000..NNNN/{record,receipt}.json` + `latest.json` bound to `run_sha256` |

## Reproducing legacy CA31 aggregation weights in the generic engine

The legacy `CA31` cohort weights (`4` equal-weight samples and `6` coverage conditions `20xA/B=0.125`, `25xA/B=0.125`, `40x=0.25`, `50x=0.25`, `PRESENT/ABSENCE=0.5`) can be expressed directly in a generic configuration:

```json
"aggregation": {
  "samples": { "HG002": 0.25, "HG00514": 0.25, "NA12878": 0.25, "NA19240": 0.25 },
  "coverage": { "20xA": 0.125, "20xB": 0.125, "25xA": 0.125, "25xB": 0.125, "40x": 0.25, "50x": 0.25 },
  "classes": { "PRESENT": 0.5, "ABSENCE": 0.5 }
}
```

Unit test `test_legacy_ca31_aggregation_equivalence` in [`tests/generic/test_generic.py`](../../tests/generic/test_generic.py) verifies that generic `Truth.compose` matches the legacy `CA31` class-aware macro aggregation formula within `1e-15`.

## Version isolation and GP non-transferability

- **Checkpoints cannot migrate across workflow versions or strategies:** Both the legacy `ACQUIRE_ONE` launcher and the generic chained checkpoint engine embed SHA-256 hashes of source files, inputs, parameters, registry, and strategy. Resume an existing `v0.2.1` run with `v0.2.1` or use `main.nf -entry ACQUIRE_ONE` with matching inputs and workflow revision.
- **No cross-schema GP reuse:** Historical `CA31` GP states (`10` features, fixed `X2601` standardization) cannot be loaded into a generic run (`read_contract` rejects unknown configuration fields and `fit_or_load_gp` rejects mismatched `model_key` metadata). Every generic run fits a fresh surrogate from its declared feature space.
