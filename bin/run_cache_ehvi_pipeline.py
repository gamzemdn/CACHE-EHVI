#!/usr/bin/env python3
"""Run sequential local Nextflow iterations, restoring only verified commits."""

from __future__ import annotations

import argparse
import fcntl
from importlib.metadata import version
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib.cache_ehvi.checkpoint import atomic_json, sha256_file
from lib.cache_ehvi.composition import FIXED_REF
from lib.cache_ehvi.optimizer import EXACT_WORK_BUDGET_SECONDS
from lib.cache_ehvi.release_contract import (
    STRATEGIES, checkpoint_record, checkpoint_strategy, json_digest, verified_commit,
)


def published_state(commit_dir, strategy):
    """Verify receipt and outputs, then bind state paths to the published copy."""
    state, receipt, files = verified_commit(commit_dir, strategy)
    if receipt is None or receipt["status"] == "STOPPED":
        return state, receipt
    freeze = commit_dir / "scientific_frozen"
    names = {
        "exact": Path(state["exact_file"]).name,
        "present": "PRESENT_any5_detected.FROZEN_INPUT.tsv.gz",
        "absence": "ABSENCE_any5_detected.FROZEN_INPUT.tsv.gz",
    }
    if not set(names.values()) <= files.keys():
        raise ValueError("INCOMPLETE_FROZEN_ITERATION")
    record = state.get("acquisition_checkpoint")
    if record is not None and record["observed_sha256"] != files[names["exact"]]:
        raise ValueError("COMMITTED_OBSERVED_DIGEST_MISMATCH")
    state["exact_file"] = str((freeze / names["exact"]).resolve())
    component = state["expanded_component_artifacts"][receipt["component"]]
    for key in ("present", "absence"):
        if record is not None and component.get(f"{key}_sha256") != files[names[key]]:
            raise ValueError("COMMITTED_COMPONENT_DIGEST_MISMATCH")
        component[key] = str((freeze / names[key]).resolve())
    return state, receipt


def output_commit(run_dir, iteration):
    return run_dir / f"iter_{iteration:03d}/commit/iteration_commit"


def validate_master(state, args):
    if "acquisition_checkpoint" not in state:
        return  # Legacy B1 state and absolute paths from the existing launcher.
    last = state["last_committed_iteration"]
    choices = [state["next_iteration"], last] if state["status"] == "STOPPED" else [last]
    if last == 0 and state["status"] == "RUNNING":
        return
    for step in choices:
        directory = output_commit(args.run_dir, step)
        if directory.is_dir():
            reconstructed, _ = published_state(directory, args.acquisition_strategy)
            if state == reconstructed:
                return
    raise ValueError("MASTER_STATE_DOES_NOT_MATCH_A_VERIFIED_COMMIT")


def init_state(args, state_path):
    if state_path.is_file():
        state = json.loads(state_path.read_text())
        checkpoint_strategy(state, args.acquisition_strategy)
        validate_master(state, args)
        return state
    if args.fixture_dir:
        state = json.loads((args.fixture_dir / "state.json").read_text())
        checkpoint_strategy(state, args.acquisition_strategy)
    else:
        observed = args.run_dir / "initial_exact.tsv.gz"
        shutil.copy2(args.initial_exact, observed)
        state = dict(
            status="RUNNING", last_committed_iteration=0, next_iteration=1,
            exact_file=str(observed), exact_rows=2601, cache_breakdown={"TV": 17, "SVB": 17, "EV": 9},
            cached_components_total=43, low_gain_streak=0, cumulative_exact_work_seconds=0.0,
            expanded_component_artifacts={}, frozen_reference=FIXED_REF.tolist(),
            initial_exact_sha256=sha256_file(observed),
        )
        if args.acquisition_strategy == "b4_exact":
            state["acquisition_checkpoint"] = checkpoint_record(args.acquisition_strategy, sha256_file(observed))
    atomic_json(state, state_path)
    return state


def bind_request(path, requested, already_published=False):
    if path.is_file():
        if json.loads(path.read_text()) != requested:
            raise ValueError("LAUNCHER_ACQUISITION_REQUEST_MISMATCH")
    elif already_published:
        raise ValueError("MISSING_LAUNCHER_ACQUISITION_REQUEST")
    else:
        atomic_json(requested, path)


def launcher_request(args):
    if args.fixture_dir:
        paths = [args.fixture_dir / name for name in (
            "registry.tsv", "observed.tsv", "state.json", "bundle/manifest.json",
        )]
    else:
        paths = [args.initial_exact, args.registry, args.x2601, args.mapping, args.feature_table,
                 args.component_bundle / "manifest.json"]
    configs = [ROOT / "nextflow.config", *sorted((ROOT / "conf").glob("*.config"))]
    sources = [ROOT / "main.nf", *sorted((ROOT / "bin").glob("*.py")),
               *sorted((ROOT / "modules/local").glob("*.nf")),
               *sorted((ROOT / "subworkflows/local").glob("*.nf")),
               *sorted((ROOT / "lib/cache_ehvi").glob("*.py")),
               *sorted((ROOT / "experimental/cache_ehvi_exp").glob("*.py")),
               ROOT / "envs/linux-x86_64-py311.lock", *configs]
    return {
        "strategy": args.acquisition_strategy,
        "mode": "synthetic" if args.fixture_dir else "ca31",
        "profile": args.profile,
        "budget_seconds": args.budget_seconds,
        "history_dir": str(args.history_dir) if args.history_dir else None,
        "nextflow_sha256": sha256_file(Path(args.nextflow)),
        "python": sys.executable,
        "runtime": {name: version(name) for name in ("numpy", "pandas", "scipy", "botorch", "gpytorch", "torch")},
        "inputs": {str(path): sha256_file(path) for path in paths},
        "sources": {str(path.relative_to(ROOT)): sha256_file(path) for path in sources},
    }


def add_history(cmd, args, step):
    if not args.history_dir:
        return
    historical = args.history_dir / f"iteration_{step:03d}"
    scores = historical / "all_candidate_scores.tsv.gz"
    summary = historical / "iteration_summary.json"
    if scores.is_file():
        cmd.extend(["--reuse_scores", str(scores)])
    if summary.is_file():
        payload = json.loads(summary.read_text())
        work = args.run_dir / f"iter_{step:03d}_work.json"
        rec = {key: float(payload[f"{key.split('_')[0]}_exact_work_seconds"])
               for key in ("present_work_seconds", "absence_work_seconds")}
        if work.is_file() and json.loads(work.read_text()) != rec:
            raise ValueError("HISTORICAL_WORK_INPUT_MISMATCH")
        if not work.is_file():
            atomic_json(rec, work)
        cmd.extend(["--component_work_json", str(work)])


def run_iteration(args, state_path, state, session_root):
    step = state["next_iteration"]
    iteration_out = args.run_dir / f"iter_{step:03d}"
    commit_dir = output_commit(args.run_dir, step)
    published = (commit_dir / "state_after.json").is_file()
    history = args.history_dir / f"iteration_{step:03d}" if args.history_dir else None
    archives = [history / n for n in ("all_candidate_scores.tsv.gz", "iteration_summary.json")] if history else []
    step_request = {
        "prior_state_sha256": json_digest(state),
        "budget_seconds": args.budget_seconds,
        "strategy": args.acquisition_strategy,
        "history_artifacts": {path.name: sha256_file(path) for path in archives if path.is_file()},
    }
    bind_request(args.run_dir / f"iter_{step:03d}_request.json", step_request, already_published=published)
    if not published:
        name = f"cache_ehvi_{args.acquisition_strategy}_{step:06d}"
        entry = "SMOKE" if args.fixture_dir else "ACQUIRE_ONE"
        cmd = [
            args.nextflow, "-log", str(args.run_dir / f"iter_{step:03d}.nextflow.log"), "run", str(ROOT / "main.nf"),
            "-entry", entry, "-profile", args.profile, "-w", str(session_root / "work"),
            "--state_file", str(state_path), "--observed_exact", str(Path(state["exact_file"]).resolve()),
            "--budget_seconds", str(args.budget_seconds), "--outdir", str(iteration_out),
            "--acquisition_strategy", args.acquisition_strategy, "--python", sys.executable,
        ]
        if args.fixture_dir:
            cmd.extend(["--fixture_dir", str(args.fixture_dir)])
        else:
            values = {
                "component_bundle": args.component_bundle,
                "bundle_manifest_sha256": args.bundle_manifest_sha256,
                "acq_registry": args.registry,
                "acq_x2601": args.x2601,
                "acq_mapping": args.mapping,
                "acq_feature_table": args.feature_table,
            }
            for flag, value in values.items():
                cmd.extend([f"--{flag}", str(value)])
            add_history(cmd, args, step)
        previous_session = None
        history = session_root / ".nextflow/history"
        if history.is_file():
            for line in reversed(history.read_text().splitlines()):
                fields = line.split("\t")
                if len(fields) >= 6 and fields[2] == name:
                    previous_session = fields[5]
                    break
        cmd.extend(["-resume", previous_session] if previous_session else ["-name", name])
        subprocess.run(cmd, cwd=session_root, check=True)
    # A killed launcher can leave a complete Nextflow publication before master
    # state advances. Recover the same verified step without running it again.
    updated, receipt = published_state(commit_dir, args.acquisition_strategy)
    if receipt is None or receipt["iteration"] != step or receipt.get("prior_state_sha256") != json_digest(state):
        raise ValueError("ITERATION_COMMIT_DOES_NOT_MATCH_MASTER_STATE")
    contract = updated["acquisition_checkpoint"]["input_contract"]
    if contract["budget_seconds"] != args.budget_seconds:
        raise ValueError("ITERATION_COMMIT_BUDGET_MISMATCH")
    atomic_json(updated, state_path)
    return updated


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    for name in ("initial-exact", "component-bundle", "registry", "x2601", "mapping", "feature-table", "fixture-dir", "history-dir"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve())
    parser.add_argument("--bundle-manifest-sha256")
    parser.add_argument("--acquisition-strategy", choices=STRATEGIES, default="b1")
    parser.add_argument("--nextflow", default="nextflow", help="Executable or name on PATH")
    parser.add_argument("--profile", default="local")
    parser.add_argument("--budget-seconds", type=float, default=EXACT_WORK_BUDGET_SECONDS)
    parser.add_argument("--max-iterations", type=int, default=2)
    parser.add_argument("--target-iteration", type=int)
    args = parser.parse_args()
    if not math.isfinite(args.budget_seconds) or args.budget_seconds <= 0:
        parser.error("budget must be finite and positive")
    if args.max_iterations < 1 or (args.target_iteration is not None and args.target_iteration < 1):
        parser.error("iteration bounds must be positive")
    if args.history_dir and (args.fixture_dir or args.acquisition_strategy != "b1"):
        parser.error("archived score reuse is available for production B1 only")
    if args.fixture_dir:
        for file in (args.fixture_dir / "state.json", args.fixture_dir / "observed.tsv"):
            if not file.is_file():
                parser.error(f"missing fixture file {file}")
    else:
        if not args.component_bundle or not args.bundle_manifest_sha256:
            parser.error("production requires a trusted component bundle and its manifest SHA-256")
        if sha256_file(args.component_bundle / "manifest.json") != args.bundle_manifest_sha256:
            parser.error("trusted bundle manifest digest mismatch")
        for name in ("initial_exact", "registry", "x2601", "mapping", "feature_table"):
            value = getattr(args, name)
            if value is None or not value.is_file():
                parser.error(f"missing production file {name}")
    executable = shutil.which(args.nextflow)
    if executable is None:
        parser.error("Nextflow executable not found")
    args.nextflow = str(Path(executable).resolve())
    args.run_dir = args.run_dir.resolve()
    return args


def main():
    args = arguments()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = args.run_dir / "master_state.json"
        state = init_state(args, state_path)
        bind_request(args.run_dir / "launcher-request.json", launcher_request(args),
                     already_published=any(args.run_dir.glob("iter_*/acquisition-request.json")))
        session_root = args.run_dir / "nextflow-session"
        session_root.mkdir(exist_ok=True)
        stop_at = args.target_iteration or (state["last_committed_iteration"] + args.max_iterations)
        while state["status"] == "RUNNING" and state["last_committed_iteration"] < stop_at:
            state = run_iteration(args, state_path, state, session_root)
        print(json.dumps({
            "pipeline_status": state["status"],
            "acquisition_strategy": args.acquisition_strategy,
            "last_committed_iteration": state["last_committed_iteration"],
            "exact_rows": state["exact_rows"],
        }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
