"""Atomic checkpointing, two-phase iteration commit, and partial-score recovery.

Preserves the recovery semantics of the authoritative v3 driver without relying
on global paths.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def now_stamp() -> str:
    """Return a compact local timestamp string suitable for archive suffixes."""
    return time.strftime("%Y%m%d_%H%M%S")


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in 1 MiB chunks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def is_gzip_file(path: Path) -> bool:
    """Detect gzip compression by magic header bytes regardless of filename suffix."""
    with Path(path).open("rb") as fh:
        return fh.read(2) == b"\x1f\x8b"


def read_tsv_auto(path: Path, **kwargs: Any) -> pd.DataFrame:
    """Read a TSV file detecting gzip compression from magic bytes."""
    p = Path(path)
    comp = "gzip" if is_gzip_file(p) else None
    return pd.read_csv(p, sep="\t", compression=comp, **kwargs)


def _fsync_dir(directory: Path) -> None:
    """Best-effort fsync on directory metadata after atomic rename."""
    try:
        fd = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def atomic_text(text: str, path: Path) -> None:
    """Atomically write text to `path` via a fsynced PID/timestamped sibling."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def atomic_json(obj: Any, path: Path) -> None:
    """Atomically serialize JSON with deterministic key ordering."""
    atomic_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", path)


def atomic_tsv(df: pd.DataFrame, path: Path, **to_csv_kwargs: Any) -> None:
    """Atomically write a DataFrame as a tab-separated file (auto-gzipping `.gz` paths)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = dict(to_csv_kwargs)
    if "compression" not in kwargs and path.name.endswith(".gz"):
        kwargs["compression"] = "gzip"
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    try:
        df.to_csv(tmp, sep="\t", index=False, **kwargs)
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def reconcile_uncommitted_scan_state(
    state: dict[str, Any],
    iteration_dir: Path,
    state_file: Path | None = None,
) -> dict[str, Any]:
    """Restore pre-scan `low_gain_streak` if an uncommitted scan previously mutated state."""
    iteration_dir = Path(iteration_dir)
    if (iteration_dir / "COMMIT.json").is_file():
        return state
    scan_file = iteration_dir / "acquisition" / "proposal_and_stopping_scan.json"
    if not scan_file.is_file():
        return state
    try:
        scan = json.loads(scan_file.read_text())
        prior = int(scan["prior_low_gain_streak"])
        after = int(scan["low_gain_streak_after_scan"])
    except Exception:
        return state
    current = int(state.get("low_gain_streak", 0))
    if current == after and after != prior:
        repaired = dict(state)
        repaired["low_gain_streak"] = prior
        if state_file is not None:
            atomic_json(repaired, state_file)
        return repaired
    return state


def freeze_iteration(iteration_dir: Path, files: list[Path]) -> Path:
    """Copy immutable iteration artifacts into `scientific_frozen/` with `SHA256.tsv`.

    Committed iterations (`COMMIT.json` present) are never overwritten. An
    uncommitted `scientific_frozen/` left by an interrupted prior attempt is
    moved aside before freezing the new attempt.
    """
    iteration_dir = Path(iteration_dir)
    freeze = iteration_dir / "scientific_frozen"
    commit_file = iteration_dir / "COMMIT.json"
    if freeze.exists():
        if commit_file.is_file():
            raise RuntimeError(
                f"ITERATION_FREEZE_EXISTS_WITH_COMMIT={freeze}; committed iterations are immutable"
            )
        stamp = now_stamp()
        orphan = iteration_dir / f"scientific_frozen.uncommitted.{stamp}"
        idx = 1
        while orphan.exists():
            orphan = iteration_dir / f"scientific_frozen.uncommitted.{stamp}.{idx}"
            idx += 1
        freeze.rename(orphan)

    freeze.mkdir(parents=True)
    rows: list[tuple[str, str]] = []
    for src in files:
        src_path = Path(src)
        dst_path = freeze / src_path.name
        shutil.copy2(src_path, dst_path)
        rows.append((dst_path.name, sha256_file(dst_path)))

    tsv_lines = ["file\tsha256\n"] + [f"{name}\t{digest}\n" for name, digest in rows]
    atomic_text("".join(tsv_lines), freeze / "SHA256.tsv")
    return freeze


def two_phase_commit_iteration(
    iteration_dir: Path,
    state_file: Path,
    commit_payload: dict[str, Any],
    state_after: dict[str, Any],
) -> dict[str, Any]:
    """Atomically write `COMMIT.json` before advancing `master_state.json`."""
    iteration_dir = Path(iteration_dir)
    commit_file = iteration_dir / "COMMIT.json"
    if commit_file.is_file():
        existing = json.loads(commit_file.read_text())
        atomic_json(existing["state_after_commit"], state_file)
        return existing["state_after_commit"]
    atomic_json(commit_payload, commit_file)
    atomic_json(state_after, state_file)
    return state_after


def recover_partial_scores(
    partial_file: Path,
    partial_meta: Path,
    state_sig: dict[str, Any],
    remaining: pd.DataFrame,
    unlock_expected: dict[str, int],
    score_seed_step: int,
    framework_cost: dict[str, float],
    acquisition_seed: int = 0,
    mc_samples: int = 32,
) -> tuple[list[dict[str, Any]], set[str], dict[str, Any]]:
    """Validate and recover valid rows from a partial acquisition score cache.

    Handles truncated trailing rows (`ParserError` / `NaN` numeric fields) and
    archives stale caches when `state_sig` mismatches.
    """
    partial_file = Path(partial_file)
    partial_meta = Path(partial_meta)
    diagnostics: dict[str, Any] = {
        "reused": 0,
        "dropped_incomplete": 0,
        "dropped_contract": 0,
        "parser_recovered": False,
        "stale_archived": False,
    }
    if not (partial_file.is_file() and partial_meta.is_file()):
        return [], set(), diagnostics

    meta = json.loads(partial_meta.read_text())
    if meta != state_sig:
        stamp = now_stamp()
        stale_tsv = partial_file.with_name(f"{partial_file.name}.stale.{stamp}")
        stale_meta = partial_meta.with_name(f"{partial_meta.name}.stale.{stamp}")
        partial_file.rename(stale_tsv)
        partial_meta.rename(stale_meta)
        diagnostics["stale_archived"] = True
        return [], set(), diagnostics

    if partial_file.stat().st_size == 0:
        return [], set(), diagnostics

    try:
        p = pd.read_csv(partial_file, sep="\t")
    except pd.errors.EmptyDataError:
        return [], set(), diagnostics
    except pd.errors.ParserError:
        p = pd.read_csv(partial_file, sep="\t", engine="python", on_bad_lines="skip")
        diagnostics["parser_recovered"] = True

    if p.empty:
        return [], set(), diagnostics

    required_cols = {
        "component_id",
        "framework",
        "candidate_order",
        "unlocked_triplet_n",
        "score_seed",
        "mc_samples",
        "expected_hv_gain",
        "predicted_component_cost_seconds",
        "selector_score_ehg_per_second",
    }
    missing_cols = sorted(required_cols - set(p.columns))
    if missing_cols:
        raise RuntimeError(f"PARTIAL_SCORE_CACHE_SCHEMA_FAIL missing={missing_cols}")

    numeric_cols = [
        "candidate_order",
        "unlocked_triplet_n",
        "score_seed",
        "mc_samples",
        "expected_hv_gain",
        "predicted_component_cost_seconds",
        "selector_score_ehg_per_second",
    ]
    for col in numeric_cols:
        p[col] = pd.to_numeric(p[col], errors="coerce")

    before_n = len(p)
    p = p.dropna(subset=["component_id", "framework"] + numeric_cols).copy()
    diagnostics["dropped_incomplete"] = int(before_n - len(p))
    p["component_id"] = p["component_id"].astype(str)
    p["framework"] = p["framework"].astype(str)

    if p["component_id"].duplicated().any():
        raise RuntimeError("PARTIAL_SCORE_CACHE_DUPLICATE_COMPONENT")

    ref_by_id = {str(r["component_id"]): r for r in remaining.to_dict("records")}
    valid_records: list[dict[str, Any]] = []
    invalid_contract = 0
    for rec in p.to_dict("records"):
        cid = str(rec["component_id"])
        rr = ref_by_id.get(cid)
        if rr is None:
            invalid_contract += 1
            continue
        fw = str(rr["framework"])
        exp_seed = acquisition_seed * 100000 + score_seed_step * 1000 + int(rr["candidate_order"])
        exp_cost = float(framework_cost[fw])
        ehg = float(rec["expected_hv_gain"])
        score = float(rec["selector_score_ehg_per_second"])
        ok = (
            str(rec["framework"]) == fw
            and int(rec["candidate_order"]) == int(rr["candidate_order"])
            and int(rec["unlocked_triplet_n"]) == int(unlock_expected[fw])
            and int(rec["score_seed"]) == int(exp_seed)
            and int(rec["mc_samples"]) == int(mc_samples)
            and np.isfinite(ehg)
            and ehg >= 0.0
            and np.isfinite(float(rec["predicted_component_cost_seconds"]))
            and np.isclose(
                float(rec["predicted_component_cost_seconds"]),
                exp_cost,
                rtol=0.0,
                atol=1e-12,
            )
            and np.isfinite(score)
            and np.isclose(score, ehg / exp_cost, rtol=1e-10, atol=1e-18)
        )
        if ok:
            valid_records.append(rec)
        else:
            invalid_contract += 1

    diagnostics["dropped_contract"] = int(invalid_contract)
    diagnostics["reused"] = int(len(valid_records))
    if diagnostics["parser_recovered"] or diagnostics["dropped_incomplete"] or invalid_contract:
        if valid_records:
            atomic_tsv(pd.DataFrame(valid_records).sort_values("candidate_order"), partial_file)
        else:
            try:
                partial_file.unlink()
            except FileNotFoundError:
                pass

    done_ids = {str(r["component_id"]) for r in valid_records}
    return valid_records, done_ids, diagnostics
