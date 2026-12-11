#!/usr/bin/env python3
"""Freeze method-specific outputs and atomically commit the iteration."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).absolute().parent
ROOT = SCRIPT_DIR if (SCRIPT_DIR / "lib/cache_ehvi").is_dir() else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib.cache_ehvi.checkpoint import atomic_json, freeze_iteration, sha256_file, two_phase_commit_iteration
from lib.cache_ehvi.composition import FIXED_REF
from lib.cache_ehvi.optimizer import EXACT_WORK_BUDGET_SECONDS
from lib.cache_ehvi.release_contract import (
    ACQUISITION_META, B4_AUDIT, STRATEGIES, VERSION, checkpoint_record,
    checkpoint_strategy, digest_manifest, json_digest,
)


def commit_iteration(args):
    state = json.loads(args.state.read_text())
    proposal = json.loads(args.proposal.read_text())
    summary_path = args.composition_dir / "iteration_summary.json"
    summary = json.loads(summary_path.read_text())
    meta_path = args.acquisition_dir / ACQUISITION_META
    meta = json.loads(meta_path.read_text())
    strategy = args.acquisition_strategy
    checkpoint_strategy(state, strategy)
    iteration = int(state["next_iteration"])
    if (
        meta["strategy"] != strategy
        or meta["schema_version"] != VERSION
        or meta["iteration"] != iteration
        or proposal["iteration"] != iteration
        or summary["iteration"] != iteration
        or meta["prior_state_sha256"] != json_digest(state)
        or meta["input_contract"]["budget_seconds"] != args.budget_seconds
        or proposal["terminal"] != summary["terminal"]
    ):
        raise ValueError("INCOMPATIBLE_ITERATION_ARTIFACTS")

    terminal = proposal["terminal"]
    files = [args.proposal, meta_path, summary_path, args.composition_dir / "full_objective_regression.json"]
    if "raw_max_ehg" in proposal:
        files.extend(args.acquisition_dir / name for name in (
            "acquisition_scan.json", "proposal_and_stopping_scan.json",
            "all_candidate_scores.tsv.gz" if strategy == "b1" else B4_AUDIT,
        ))
    state_after = dict(state)
    state_after["low_gain_streak"] = int(proposal["low_gain_streak_after_scan"])
    component = None
    framework = None
    freeze_root = args.iteration_dir / "scientific_frozen"

    if terminal:
        state_after["status"] = "STOPPED"
        state_after["stop_reason"] = proposal["stop_reason"]
        observed_digest = meta["observed_sha256"]
    else:
        component = str(summary["selected_component"])
        framework = str(summary["selected_framework"])
        if (component, framework) != (proposal["selected_component_id"], proposal["selected_framework"]):
            raise ValueError("COMPOSITION_SELECTION_MISMATCH")
        if summary["new_exact_rows"] != proposal["selected_unlock_n"]:
            raise ValueError("COMPOSITION_UNLOCK_MISMATCH")
        exact_name = summary["exact_after_filename"]
        if Path(exact_name).name != exact_name:
            raise ValueError("INVALID_EXACT_ARTIFACT_NAME")
        exact_after = args.composition_dir / exact_name
        present_name = "PRESENT_any5_detected.FROZEN_INPUT.tsv.gz"
        absence_name = "ABSENCE_any5_detected.FROZEN_INPUT.tsv.gz"
        files.extend(args.composition_dir / name for name in (
            "new_exact_triplets.tsv", exact_name, present_name, absence_name,
        ))
        observed_digest = sha256_file(exact_after)
        cache = dict(state["cache_breakdown"])
        cache[framework] += 1
        actual = float(summary["selected_component_exact_work_seconds"])
        if not math.isfinite(actual) or actual < 0:
            raise ValueError("INVALID_COMPONENT_WORK")
        cumulative = float(state["cumulative_exact_work_seconds"]) + actual
        components = dict(state.get("expanded_component_artifacts", {}))
        components[component] = {
            "framework": framework,
            "present": str((freeze_root / present_name).resolve()),
            "absence": str((freeze_root / absence_name).resolve()),
            "present_sha256": sha256_file(args.composition_dir / present_name),
            "absence_sha256": sha256_file(args.composition_dir / absence_name),
        }
        state_after.update(
            status="STOPPED" if cumulative >= args.budget_seconds else "RUNNING",
            last_committed_iteration=iteration,
            next_iteration=iteration + 1,
            exact_file=str((freeze_root / exact_name).resolve()),
            exact_rows=summary["exact_rows_after"],
            cache_breakdown=cache,
            cached_components_total=sum(cache.values()),
            cumulative_exact_work_seconds=cumulative,
            expanded_component_artifacts=components,
        )
        if state_after["status"] == "STOPPED":
            state_after["stop_reason"] = "EXACT_WORK_BUDGET_REACHED_AFTER_COMMIT"

    state_after["acquisition_checkpoint"] = checkpoint_record(strategy, observed_digest, meta["input_contract"])
    if not all(p.is_file() for p in files):
        raise ValueError("MISSING_ARTIFACT_FOR_ITERATION_COMMIT")
    args.iteration_dir.mkdir(parents=True, exist_ok=True)
    state_file = args.iteration_dir / "state_after.json"
    existing_path = args.iteration_dir / "COMMIT.json"
    if existing_path.is_file():
        existing = json.loads(existing_path.read_text())
        if existing["prior_state_sha256"] != meta["prior_state_sha256"] or existing["state_after_commit"] != state_after:
            raise ValueError("CHECKPOINT_COMMIT_MISMATCH")
        previous = digest_manifest(freeze_root, existing["freeze_manifest_sha256"])
        if previous != {p.name: sha256_file(p) for p in files}:
            raise ValueError("CHECKPOINT_COMMIT_ARTIFACT_MISMATCH")
        freeze = freeze_root
    else:
        freeze = freeze_iteration(args.iteration_dir, files)

    receipt = dict(
        status="STOPPED" if terminal else "COMMITTED",
        iteration=iteration,
        component=component,
        framework=framework,
        freeze=str(freeze.resolve()),
        freeze_manifest_sha256=sha256_file(freeze / "SHA256.tsv"),
        prior_state_sha256=meta["prior_state_sha256"],
        state_after_commit=state_after,
    )
    if terminal:
        atomic_json({
            "status": "STOPPED", "reason": state_after["stop_reason"],
            "last_committed_iteration": state_after["last_committed_iteration"],
            "exact_rows": state_after["exact_rows"], "cache_breakdown": state_after["cache_breakdown"],
            "cumulative_exact_work_seconds": state_after["cumulative_exact_work_seconds"],
            "fixed_reference": FIXED_REF.tolist(),
        }, args.iteration_dir / "FINAL_STOP_SUMMARY.json")
    return two_phase_commit_iteration(args.iteration_dir, state_file, receipt, state_after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("state", "proposal", "acquisition-dir", "composition-dir", "iteration-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--budget-seconds", type=float, default=EXACT_WORK_BUDGET_SECONDS)
    parser.add_argument("--acquisition-strategy", choices=STRATEGIES, default="b1")
    print(json.dumps(commit_iteration(parser.parse_args()), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
