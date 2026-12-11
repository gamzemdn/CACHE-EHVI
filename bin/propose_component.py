#!/usr/bin/env python3
"""Propose the next single framework component (or terminal stop) for one CACHE-EHVI iteration."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
from pathlib import Path
from importlib.metadata import version
from typing import Any

SCRIPT_DIR = Path(__file__).absolute().parent
ROOT = SCRIPT_DIR if (SCRIPT_DIR / "lib/cache_ehvi").is_dir() else Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.cache_ehvi.checkpoint import atomic_json, read_tsv_auto, reconcile_uncommitted_scan_state, sha256_file
from lib.cache_ehvi.composition import FIXED_REF, hypervolume_2d_min
from lib.cache_ehvi.release_contract import ACQUISITION_META, STRATEGIES, VERSION, json_digest, validate_scoring_state
from lib.cache_ehvi.optimizer import (
    EXACT_WORK_BUDGET_SECONDS,
    FW_PARAM_FIELDS,
    LOW_GAIN_PATIENCE,
    LOW_GAIN_THRESHOLD,
    OBS_COMPONENT_COL,
    FeatureEncoder,
    evaluate_stopping_rules,
    load_registry,
    rank_acquisition_scores,
    remaining_registry,
    score_all_candidates,
)


def propose(
    state: dict[str, Any],
    observed_path: Path,
    registry_path: Path,
    x2601_path: Path,
    mapping_path: Path,
    feature_table_path: Path,
    outdir: Path,
    threads: int = 8,
    reuse_scores_tsv: Path | None = None,
    budget_seconds: float = EXACT_WORK_BUDGET_SECONDS,
    acquisition_strategy: str = "b1",
    synthetic: bool = False,
    bundle_manifest_sha256: str | None = None,
    frozen_gp_dir: Path | None = None,
    frozen_gp_digests: tuple[str, str] | None = None,
) -> dict[str, Any]:
    if acquisition_strategy == "b4_exact" and reuse_scores_tsv is not None:
        raise ValueError("B4_DISALLOWS_B1_SCORE_REUSE")
    frozen = {}
    if frozen_gp_dir is not None or frozen_gp_digests is not None:
        if frozen_gp_dir is None or frozen_gp_digests is None or reuse_scores_tsv or synthetic:
            raise ValueError("FROZEN_GP_REQUIRES_PRODUCTION_INPUTS_AND_TWO_TRUSTED_DIGESTS")
        frozen = dict(
            frozen_state_path=frozen_gp_dir / "gp_state.pt",
            frozen_meta_path=frozen_gp_dir / "gp_state.meta.json",
        )
        if tuple(sha256_file(file) for file in frozen.values()) != frozen_gp_digests:
            raise ValueError("UNTRUSTED_FROZEN_GP_DIGEST")
    source = {name: sha256_file(ROOT / "lib/cache_ehvi" / f"{name}.py")
              for name in ("optimizer", "composition", "checkpoint", "release_contract")}
    source["propose_component"] = sha256_file(Path(__file__))
    if synthetic:
        source["synthetic"] = sha256_file(ROOT / "lib/cache_ehvi/synthetic.py")
    if acquisition_strategy == "b4_exact":
        source["adapter"] = sha256_file(ROOT / "lib/cache_ehvi/b4_adapter.py")
        source.update({
            name: sha256_file(ROOT / "experimental/cache_ehvi_exp" / f"{name}.py")
            for name in ("b4_pruning", "b1_reference", "b2_pairwise")
        })
    contract = {
        "mode": "synthetic" if synthetic else "ca31",
        "registry_sha256": sha256_file(registry_path),
        "x2601_sha256": None if synthetic else sha256_file(x2601_path),
        "mapping_sha256": None if synthetic else sha256_file(mapping_path),
        "feature_table_sha256": None if synthetic else sha256_file(feature_table_path),
        "bundle_manifest_sha256": bundle_manifest_sha256,
        "budget_seconds": budget_seconds,
        "threads": threads,
        "source_sha256": source,
        "runtime": {
            name: version(name) for name in ("numpy", "pandas", "scipy", "torch", "botorch", "gpytorch")
        },
    }
    observed_digest = validate_scoring_state(state, observed_path, acquisition_strategy, contract, budget_seconds)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    acq_dir = outdir / "acquisition"
    acq_dir.mkdir(parents=True, exist_ok=True)

    iteration = int(state["next_iteration"])
    observed = read_tsv_auto(observed_path, float_precision="round_trip")
    if len(observed) != int(state["exact_rows"]):
        raise RuntimeError(f"STATE_EXACT_ROW_COUNT_MISMATCH: {len(observed)} != {state['exact_rows']}")
    if not np.isfinite(observed[["D_macro", "Q_macro"]].to_numpy(dtype=float)).all():
        raise ValueError("OBSERVED_NONFINITE")
    if observed["triplet"].isna().any() or observed["triplet"].duplicated().any():
        raise RuntimeError("STATE_EXACT_DUPLICATE_TRIPLET")

    observed_cache = {
        fw: int(observed[OBS_COMPONENT_COL[fw]].astype(str).nunique())
        for fw in ("TV", "SVB", "EV")
    }
    state_cache = {fw: int(state["cache_breakdown"][fw]) for fw in ("TV", "SVB", "EV")}
    if observed_cache != state_cache:
        raise RuntimeError(f"STATE_CACHE_BREAKDOWN_MISMATCH {observed_cache} != {state_cache}")

    if synthetic:
        from lib.cache_ehvi.synthetic import SyntheticFeatureEncoder, load_synthetic_registry
        registry = load_synthetic_registry(registry_path)
    else:
        registry = load_registry(registry_path)
    remaining = remaining_registry(registry, observed)
    cum_work = float(state["cumulative_exact_work_seconds"])
    prior_streak = int(state.get("low_gain_streak", 0))
    current_hv = hypervolume_2d_min(observed[["D_macro", "Q_macro"]].to_numpy(float), ref=FIXED_REF)

    atomic_json({
        "schema_version": VERSION,
        "strategy": acquisition_strategy,
        "input_contract": contract,
        "observed_sha256": observed_digest,
        "prior_state_sha256": json_digest(state),
        "iteration": iteration,
        "legacy_score_reuse": reuse_scores_tsv is not None,
        "frozen_gp_digests": list(frozen_gp_digests) if frozen_gp_digests is not None else None,
    }, acq_dir / ACQUISITION_META)

    # Pre-fit terminal checks (candidate exhaustion or work budget already reached)
    if len(remaining) == 0 or cum_work >= float(budget_seconds):
        reason = "CANDIDATE_EXHAUSTION" if len(remaining) == 0 else "EXACT_WORK_BUDGET_REACHED"
        proposal = {
            "status": "STOP",
            "terminal": True,
            "stop_reason": reason,
            "iteration": iteration,
            "current_exact_rows": int(len(observed)),
            "current_hv": float(current_hv),
            "prior_low_gain_streak": prior_streak,
            "low_gain_streak_after_scan": prior_streak,
            "cumulative_exact_work_seconds_before": cum_work,
            "selected_component_id": None,
            "selected_framework": None,
            "params": {},
        }
        atomic_json(proposal, outdir / "proposal.json")
        return proposal

    if reuse_scores_tsv is not None:
        score_df = read_tsv_auto(reuse_scores_tsv, float_precision="round_trip")
        if len(score_df) != len(remaining):
            raise RuntimeError(f"REUSE_SCORES_LEN_MISMATCH: {len(score_df)} != {len(remaining)}")
        raw_max, selected = rank_acquisition_scores(score_df)
        score_df.to_csv(acq_dir / "all_candidate_scores.tsv.gz", sep="\t", index=False, compression="gzip")
        acq_meta = {
            "iteration": iteration,
            "current_hv": float(current_hv),
            "reused_scores_file": str(reuse_scores_tsv),
            "raw_max_component_id": str(raw_max["component_id"]),
            "raw_max_ehg": float(raw_max["expected_hv_gain"]),
            "selected_component_id": str(selected["component_id"]),
            "selected_framework": str(selected["framework"]),
            "selected_ehg": float(selected["expected_hv_gain"]),
            "selected_score": float(selected["selector_score_ehg_per_second"]),
            "selected_cost": float(selected["predicted_component_cost_seconds"]),
        }
        atomic_json(acq_meta, acq_dir / "acquisition_scan.json")
    else:
        encoder = SyntheticFeatureEncoder(registry) if synthetic else FeatureEncoder(
            x2601_path=x2601_path,
            mapping_path=mapping_path,
            feature_table_path=feature_table_path,
            registry=registry,
        )
        if acquisition_strategy == "b4_exact":
            from lib.cache_ehvi.b4_adapter import score_b4_exact
            score_df, raw_max, selected, _ = score_b4_exact(
                observed, remaining, encoder, iteration, acq_dir, threads, **frozen
            )
        else:
            score_df, raw_max, selected, acq_meta = score_all_candidates(
                observed=observed,
                registry=registry,
                feature_encoder=encoder,
                iteration=iteration,
                acq_dir=acq_dir,
                partial_checkpoint_every=50,
                num_threads=threads,
                **frozen,
            )

    raw_ehg = float(raw_max["expected_hv_gain"])
    stop_eval = evaluate_stopping_rules(
        raw_max_ehg=raw_ehg,
        current_hv=current_hv,
        prior_low_gain_streak=prior_streak,
        cumulative_exact_work_seconds=cum_work,
        remaining_candidates_n=len(remaining),
        low_gain_threshold=LOW_GAIN_THRESHOLD,
        low_gain_patience=LOW_GAIN_PATIENCE,
        budget_seconds=budget_seconds,
    )

    scan = {
        "iteration": iteration,
        "current_exact_rows": int(len(observed)),
        "current_hv": float(current_hv),
        "raw_max_component_id": str(raw_max["component_id"]),
        "raw_max_framework": str(raw_max["framework"]),
        "raw_max_ehg": raw_ehg,
        "relative_max_ehg": float(stop_eval["relative_max_ehg"]),
        "relative_max_ehg_pct": 100.0 * float(stop_eval["relative_max_ehg"]),
        "below_1pct": bool(stop_eval["below_threshold"]),
        "prior_low_gain_streak": prior_streak,
        "low_gain_streak_after_scan": int(stop_eval["new_streak"]),
        "selected_component_id": str(selected["component_id"]),
        "selected_framework": str(selected["framework"]),
        "selected_ehg": float(selected["expected_hv_gain"]),
        "selected_cost_seconds": float(selected["predicted_component_cost_seconds"]),
        "selected_score": float(selected["selector_score_ehg_per_second"]),
        "selected_unlock_n": int(selected["unlocked_triplet_n"]),
        "cumulative_exact_work_seconds_before": cum_work,
        "candidate_n": int(len(score_df)),
    }
    atomic_json(scan, acq_dir / "proposal_and_stopping_scan.json")

    fw = str(selected["framework"])
    params = {f: float(selected[f]) for f in FW_PARAM_FIELDS[fw]}
    proposal = {
        "status": "STOP" if stop_eval["should_stop"] else "PROPOSE",
        "terminal": bool(stop_eval["should_stop"]),
        "stop_reason": stop_eval["reason"],
        "iteration": iteration,
        "current_exact_rows": int(len(observed)),
        "current_hv": float(current_hv),
        "prior_low_gain_streak": prior_streak,
        "low_gain_streak_after_scan": int(stop_eval["new_streak"]),
        "cumulative_exact_work_seconds_before": cum_work,
        "selected_component_id": None if stop_eval["should_stop"] else str(selected["component_id"]),
        "selected_framework": None if stop_eval["should_stop"] else fw,
        "params": {} if stop_eval["should_stop"] else params,
        "selected_unlock_n": 0 if stop_eval["should_stop"] else int(selected["unlocked_triplet_n"]),
        "raw_max_component_id": str(raw_max["component_id"]),
        "raw_max_ehg": raw_ehg,
        "selected_ehg": float(selected["expected_hv_gain"]),
        "selected_cost_seconds": float(selected["predicted_component_cost_seconds"]),
    }
    atomic_json(proposal, outdir / "proposal.json")
    return proposal


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--observed", type=Path, required=True)
    ap.add_argument("--registry", type=Path, required=True)
    ap.add_argument("--x2601", type=Path)
    ap.add_argument("--mapping", type=Path)
    ap.add_argument("--feature-table", type=Path)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--reuse-scores", type=Path, default=None)
    ap.add_argument("--budget-seconds", type=float, default=EXACT_WORK_BUDGET_SECONDS)
    ap.add_argument("--acquisition-strategy", choices=STRATEGIES, default="b1")
    ap.add_argument("--synthetic-smoke", action="store_true")
    ap.add_argument("--bundle-manifest-sha256")
    ap.add_argument("--frozen-gp-dir", type=Path)
    ap.add_argument("--frozen-gp-state-sha256")
    ap.add_argument("--frozen-gp-metadata-sha256")
    args = ap.parse_args()

    state = json.loads(args.state.read_text())
    if args.acquisition_strategy == "b1":
        state = reconcile_uncommitted_scan_state(state, args.outdir.parent)
    prop = propose(
        state=state,
        observed_path=args.observed,
        registry_path=args.registry,
        x2601_path=args.x2601,
        mapping_path=args.mapping,
        feature_table_path=args.feature_table,
        outdir=args.outdir,
        threads=args.threads,
        reuse_scores_tsv=args.reuse_scores,
        budget_seconds=args.budget_seconds,
        acquisition_strategy=args.acquisition_strategy,
        synthetic=args.synthetic_smoke,
        bundle_manifest_sha256=args.bundle_manifest_sha256,
        frozen_gp_dir=args.frozen_gp_dir,
        frozen_gp_digests=(args.frozen_gp_state_sha256, args.frozen_gp_metadata_sha256)
        if (args.frozen_gp_state_sha256 is not None or args.frozen_gp_metadata_sha256 is not None) else None,
    )
    print(json.dumps(prop, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
