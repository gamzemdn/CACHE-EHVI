"""Release-only checkpoint identity and published artifact validation."""

import hashlib
import json
import math
import re
from pathlib import Path

from .checkpoint import sha256_file

STRATEGIES = ("b1", "b4_exact")
VERSION = 1
B4_AUDIT = "b4_candidate_audit.tsv.gz"
ACQUISITION_META = "acquisition_strategy.json"
FROZEN_MANIFEST = "SHA256.tsv"


def json_digest(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, allow_nan=False).encode()).hexdigest()


def checkpoint_strategy(state, requested):
    if requested not in STRATEGIES:
        raise ValueError("UNKNOWN_ACQUISITION_STRATEGY")
    record = state.get("acquisition_checkpoint")
    if "acquisition_checkpoint" not in state:
        actual = "b1"
    else:
        if not isinstance(record, dict) or record.get("schema_version") != VERSION:
            raise ValueError("UNSUPPORTED_ACQUISITION_CHECKPOINT")
        actual = record.get("strategy")
    if actual != requested:
        raise ValueError(f"ACQUISITION_STRATEGY_MISMATCH: checkpoint={actual}, requested={requested}")
    return record


def validate_scoring_state(state, observed, requested, contract, budget):
    record = checkpoint_strategy(state, requested)
    if state.get("status") != "RUNNING":
        raise ValueError("CHECKPOINT_IS_NOT_RUNNING")
    step = state["next_iteration"]
    last = state.get("last_committed_iteration", step - 1)
    work = float(state["cumulative_exact_work_seconds"])
    if type(step) is not int or step < 1 or last != step - 1:
        raise ValueError("INVALID_CHECKPOINT_ITERATION")
    if not math.isfinite(work) or work < 0 or not math.isfinite(budget) or budget <= 0:
        raise ValueError("INVALID_WORK_BUDGET")
    if type(state.get("low_gain_streak", 0)) is not int or state.get("low_gain_streak", 0) < 0:
        raise ValueError("INVALID_LOW_GAIN_STREAK")
    digest = sha256_file(observed)
    if record is not None:
        if record.get("input_contract") is None and step != 1:
            raise ValueError("MISSING_CHECKPOINT_INPUT_CONTRACT")
        if record.get("observed_sha256") != digest:
            raise ValueError("CHECKPOINT_OBSERVED_DIGEST_MISMATCH")
        previous = record.get("input_contract")
        if previous is not None and previous != contract:
            raise ValueError("CHECKPOINT_INPUT_CONTRACT_MISMATCH")
    elif step == 1 and state.get("initial_exact_sha256", digest) != digest:
        raise ValueError("INITIAL_OBSERVED_DIGEST_MISMATCH")
    return digest


def checkpoint_record(strategy, observed_digest, input_contract=None):
    return {
        "schema_version": VERSION,
        "strategy": strategy,
        "observed_sha256": observed_digest,
        "input_contract": input_contract,
    }


def digest_manifest(freeze, expected_manifest=None):
    """Verify all declared files, reject omissions, duplicates and path escapes."""
    if freeze.is_symlink() or not freeze.is_dir():
        raise ValueError("INVALID_FROZEN_ARTIFACT_DIRECTORY")
    path = freeze / FROZEN_MANIFEST
    if not path.is_file() or path.is_symlink():
        raise ValueError("MISSING_FROZEN_MANIFEST")
    if expected_manifest is not None and sha256_file(path) != expected_manifest:
        raise ValueError("FROZEN_MANIFEST_DIGEST_MISMATCH")
    rows = path.read_text().splitlines()
    if not rows or rows[0] != "file\tsha256":
        raise ValueError("INVALID_FROZEN_MANIFEST_HEADER")
    files = {}
    for row in rows[1:]:
        name, digest = row.split("\t")
        if name in files or name in ("", ".", "..", FROZEN_MANIFEST) or Path(name).name != name:
            raise ValueError("INVALID_FROZEN_ARTIFACT_NAME")
        p = freeze / name
        if p.is_symlink() or not p.is_file() or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"INVALID_FROZEN_ARTIFACT: {name}")
        if sha256_file(p) != digest:
            raise ValueError(f"COMMITTED_FREEZE_CHECKSUM_MISMATCH: {name}")
        files[name] = digest
    if set(files) != {p.name for p in freeze.iterdir()} - {FROZEN_MANIFEST} or not files:
        raise ValueError("FROZEN_MANIFEST_INVENTORY_MISMATCH")
    return files


def verified_commit(directory, expected_strategy):
    state = json.loads((directory / "state_after.json").read_text())
    checkpoint_strategy(state, expected_strategy)
    commit_path = directory / "COMMIT.json"
    if not commit_path.is_file():
        # Old B1 pre-score/post-score stops did not use the two-phase receipt.
        if expected_strategy == "b1" and "acquisition_checkpoint" not in state and state.get("status") == "STOPPED":
            return state, None, {}
        raise ValueError("MISSING_ITERATION_COMMIT")
    commit = json.loads(commit_path.read_text())
    checkpoint_strategy(commit["state_after_commit"], expected_strategy)
    if commit["status"] not in ("COMMITTED", "STOPPED"):
        raise ValueError("INVALID_COMMIT_STATUS")
    if commit["state_after_commit"] != state:
        raise ValueError("COMMIT_STATE_MISMATCH")
    receipt_digest = commit.get("freeze_manifest_sha256")
    if state.get("acquisition_checkpoint") is not None and not isinstance(receipt_digest, str):
        raise ValueError("MISSING_FROZEN_MANIFEST_DIGEST")
    files = digest_manifest(directory / "scientific_frozen", receipt_digest)
    return state, commit, files
