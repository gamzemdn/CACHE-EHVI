"""Run the accepted B4 Exact scanner and adapt its results to the B1 proposal."""

import numpy as np

from experimental.cache_ehvi_exp.b4_pruning import B4PrunedSelector, PruningTier

from .checkpoint import atomic_json, atomic_tsv
from .optimizer import (
    ACQUISITION_SEED,
    FRAMEWORK_COST,
    FW_PARAM_FIELDS,
    MC_SAMPLES,
    component_param_maps,
    fit_or_load_gp,
    rank_acquisition_scores,
)
from .release_contract import B4_AUDIT


def adapt_scores(scores, decision, remaining, unlock, iteration):
    if not scores["component_id"].is_unique or not remaining["component_id"].is_unique:
        raise ValueError("B4_DUPLICATE_CANDIDATE")
    expected = remaining.set_index("component_id")
    data = scores.set_index("component_id")
    if set(data.index) != set(expected.index) or data.empty:
        raise ValueError("B4_CANDIDATE_UNIVERSE_MISMATCH")
    expected = expected.reindex(data.index)
    if not np.array_equal(data[["framework", "candidate_order"]], expected[["framework", "candidate_order"]]):
        raise ValueError("B4_CANDIDATE_IDENTITY_MISMATCH")
    if not np.array_equal(data["unlocked_triplet_n"], expected["framework"].map(unlock)):
        raise ValueError("B4_UNLOCK_COUNT_MISMATCH")
    if not np.array_equal(data["predicted_component_cost_seconds"], expected["framework"].map(FRAMEWORK_COST)):
        raise ValueError("B4_COST_MISMATCH")

    pruned = data["pruned"]
    if not pruned.isin([True, False]).all():
        raise ValueError("B4_INVALID_PRUNE_FLAG")
    bounded, exact = data[pruned], data[~pruned]
    ehg = ["expected_hv_gain", "selector_score_ehg_per_second"]
    bounds = ["upper_bound_ehg", "upper_bound_score_per_second"]
    if (
        not bounded[ehg].isna().all().all()
        or not bounded["row_status"].eq("bounded").all()
        or not np.isfinite(bounded[bounds]).all().all()
        or (bounded[bounds] < 0).any().any()
        or exact.empty
        or not np.isfinite(exact[ehg]).all().all()
        or (exact[ehg] < 0).any().any()
        or not exact["row_status"].isin(["exact_front", "exact_b1_verified"]).all()
        or not np.array_equal(
            exact["selector_score_ehg_per_second"],
            exact["expected_hv_gain"] / exact["predicted_component_cost_seconds"],
        )
    ):
        raise ValueError("B4_SCORE_AND_BOUND_CONTRACT")
    raw, selected = rank_acquisition_scores(exact.reset_index())
    ids = [raw["component_id"], selected["component_id"]]
    if (
        decision.selected_components != (ids[1],)
        or decision.selected_frameworks != (selected["framework"],)
        or decision.raw_max_component_id != ids[0]
        or decision.raw_max_ehg != raw["expected_hv_gain"]
        or decision.expected_hv_gain != selected["expected_hv_gain"]
        or not set(ids) <= set(decision.diagnostics["verified_finalist_ids"])
        or not exact.loc[ids, "row_status"].eq("exact_b1_verified").all()
    ):
        raise ValueError("B4_FINALIST_CONTRACT_MISMATCH")
    for name in FW_PARAM_FIELDS[selected["framework"]]:
        selected[name] = expected.loc[ids[1], name]

    audit = data.copy()
    audit.loc[~pruned, bounds] = np.nan
    audit["score_seed"] = ACQUISITION_SEED * 100000 + 1000 * (iteration - 1) + data["candidate_order"]
    audit["mc_samples"] = MC_SAMPLES
    return audit.reset_index().sort_values("candidate_order"), raw, selected


def score_b4_exact(observed, remaining, encoder, iteration, acq_dir, threads,
                   frozen_state_path=None, frozen_meta_path=None):
    x = encoder.build_training_X(observed)
    y = observed[["D_macro", "Q_macro"]].to_numpy(dtype=np.float64)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("TRAINING_NONFINITE")
    if len(np.unique(x, axis=0)) != len(x):
        raise ValueError("TRAINING_FEATURE_COLLISION")
    cached = component_param_maps(observed)
    unlock = {
        fw: int(np.prod([len(values) for other, values in cached.items() if other != fw]))
        for fw in FW_PARAM_FIELDS
    }
    _, vectors = encoder.canonical_component_cache(observed)

    def candidate_x(component_id, framework):
        features = encoder.candidate_X(component_id, framework, cached_vecs=vectors)
        if features.shape != (unlock[framework], 10):
            raise ValueError(f"CANDIDATE_UNLOCK_SHAPE_FAIL: {component_id}")
        return features

    # An interrupted scan is restarted. B4 does not consume a serialized B1 or B4
    # model/scores checkpoint, including one left by a previous task attempt.
    model, fit_seconds, xsha, ysha = fit_or_load_gp(
        x, y, num_threads=threads, frozen_state_path=frozen_state_path, frozen_meta_path=frozen_meta_path,
    )
    selector = B4PrunedSelector(tier=PruningTier.CERTIFIED_SAMPLE_EXACT, stop_threshold_only=False)
    decision, scores = selector.select(model, y, remaining, candidate_x, unlock, iteration)
    audit, raw, selected = adapt_scores(scores, decision, remaining, unlock, iteration)
    atomic_tsv(audit, acq_dir / B4_AUDIT, float_format="%.17g")
    meta = {
        "iteration": iteration,
        "training_X_sha256": xsha,
        "training_Y_sha256": ysha,
        "training_rows": len(observed),
        "model_fit_seconds": fit_seconds,
        "frozen_replay": frozen_state_path is not None,
        "acquisition_seconds": decision.acquisition_seconds,
        "candidate_n": len(audit),
        "raw_max_component_id": decision.raw_max_component_id,
        "raw_max_ehg": decision.raw_max_ehg,
        "selected_component_id": decision.selected_components[0],
        "selected_ehg": decision.expected_hv_gain,
        "selected_cost": decision.predicted_cost_seconds,
        "selected_score": decision.selector_score_ehg_per_second,
        "hv_evaluations": decision.hv_evaluations,
        "cholesky_calls": decision.cholesky_calls,
        "diagnostics": decision.diagnostics,
    }
    atomic_json(meta, acq_dir / "acquisition_scan.json")
    return audit, raw, selected, meta
