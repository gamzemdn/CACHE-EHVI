"""Import-safe exact composition, Pareto frontier, hypervolume, and operating-point selection.

Preserves the exact CA14/CA31O/CA31AG byte-spaced bitmask semantics, coverage
weighting, any-of-five union masks, 2D strict Pareto front, exact 2D
hypervolume, and W-Protected / Macro-Safe-D operating-point rules without any
top-level filesystem side effects.
"""

from __future__ import annotations

import ast
import csv
import gzip
import hashlib
import json
import math
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .checkpoint import is_gzip_file, read_tsv_auto

SAMPLES: tuple[str, ...] = ("HG002", "HG00514", "NA12878", "NA19240")
CONDITIONS: tuple[str, ...] = ("20xA", "20xB", "25xA", "25xB", "40x", "50x")
CONDITION_WEIGHT: dict[str, float] = {
    "20xA": 0.125,
    "20xB": 0.125,
    "25xA": 0.125,
    "25xB": 0.125,
    "40x": 0.25,
    "50x": 0.25,
}
FRAMEWORK_LONG: dict[str, str] = {
    "TV": "Truvari",
    "SVB": "SVbenchmark",
    "EV": "EvalSVcallers",
}
LONG_TO_FW: dict[str, str] = {v: k for k, v in FRAMEWORK_LONG.items()}

FIXED_REF: np.ndarray = np.asarray(
    [0.024667150486999998, 0.4091394780853],
    dtype=np.float64,
)

METRIC_COLS: tuple[str, ...] = (
    "C_macro",
    "D_macro",
    "W_macro",
    "PRESENT_C_macro",
    "PRESENT_D_macro",
    "PRESENT_W_macro",
    "ABSENCE_C_macro",
    "ABSENCE_D_macro",
    "ABSENCE_W_macro",
    "weighted_C_total",
    "weighted_D_total",
    "weighted_W_total",
    "weighted_total",
)

WRONG_CONSENSUS_ALIASES = {
    "Q_macro": "W_macro",
    "PRESENT_Q_macro": "PRESENT_W_macro",
    "ABSENCE_Q_macro": "ABSENCE_W_macro",
    "weighted_Q_total": "weighted_W_total",
}

BASELINE_TRIPLET = "TV00_BASELINE|SVB00_BASELINE|EV00_BASELINE"


def _require_columns(fields: Iterable[str], required: Iterable[str]) -> None:
    missing = sorted(set(required) - set(fields))
    if missing:
        raise ValueError(f"MISSING_OBJECTIVE_FIELDS: {', '.join(missing)}")


def _check_alias_agreement(values, legacy: str, canonical: str) -> None:
    old = np.asarray(values[legacy], dtype=np.float64)
    new = np.asarray(values[canonical], dtype=np.float64)
    if not np.isfinite(old).all() or not np.array_equal(old.view(np.uint64), new.view(np.uint64)):
        raise ValueError(f"CONFLICTING_OBJECTIVE_ALIASES: {legacy}, {canonical}")


def _normalize_objective_columns(frame: pd.DataFrame) -> pd.DataFrame:
    rename = {}
    drop = []
    for legacy, canonical in WRONG_CONSENSUS_ALIASES.items():
        if legacy in frame.columns:
            if canonical in frame.columns:
                _check_alias_agreement(frame, legacy, canonical)
                drop.append(legacy)
            else:
                rename[legacy] = canonical
    return frame.drop(columns=drop).rename(columns=rename) if drop or rename else frame


def _validate_observed_values(frame: pd.DataFrame, required: tuple[str, ...], metrics: tuple[str, ...]) -> None:
    _require_columns(frame.columns, required)
    absent = frame[list(required)].isna().any()
    if absent.any():
        raise ValueError(f"MISSING_OBSERVED_VALUES: {', '.join(absent.index[absent])}")
    if not np.isfinite(frame[list(metrics)].to_numpy(dtype=np.float64)).all():
        raise ValueError("OBSERVED_NONFINITE")


def read_observed_tsv(path: Path, required_columns: Iterable[str]) -> pd.DataFrame:
    """Read exact observations in their original row order with canonical metric names."""
    opener = gzip.open if is_gzip_file(path) else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        header = next((row for row in csv.reader(stream, delimiter="\t") if row), [])
    if len(header) != len(set(header)):
        raise ValueError("DUPLICATE_OBSERVED_HEADER")
    if not header or any(not name for name in header):
        raise ValueError("INVALID_OBSERVED_HEADER")
    frame = read_tsv_auto(path, float_precision="round_trip")
    if list(frame.columns) != header:
        raise ValueError("INVALID_OBSERVED_HEADER")
    frame = _normalize_objective_columns(frame)
    _validate_observed_values(frame, (*required_columns, *METRIC_COLS), METRIC_COLS)
    return frame


def pareto_mask_2d(points: np.ndarray) -> np.ndarray:
    """Return strict 2D minimization Pareto mask in O(n log n).

    Numerically identical (D, W) pairs remain both nondominated, matching the
    authoritative CA31 operating-point and v3 trajectory audits.
    """
    v = np.asarray(points, dtype=np.float64)
    n = len(v)
    if v.ndim != 2 or v.shape[1] != 2 or not np.isfinite(v).all():
        raise ValueError("pareto_mask_2d expects a finite Nx2 float array")
    if n == 0:
        return np.zeros(0, dtype=bool)
    perm = np.lexsort((v[:, 1], v[:, 0]))
    s = v[perm]
    out_sorted = np.zeros(n, dtype=bool)
    smallest_w = np.inf
    i = 0
    while i < n:
        j = i + 1
        while j < n and s[j, 0] == s[i, 0] and s[j, 1] == s[i, 1]:
            j += 1
        if s[i, 1] < smallest_w:
            out_sorted[i:j] = True
        smallest_w = min(smallest_w, s[i, 1])
        i = j
    mask = np.zeros(n, dtype=bool)
    mask[perm] = out_sorted
    return mask


def pareto_front_2d(points: np.ndarray, ref: np.ndarray | None = None) -> np.ndarray:
    """Return unique nondominated points sorted by ascending D and descending W."""
    v = np.asarray(points, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 2:
        raise ValueError("pareto_front_2d expects an Nx2 array")
    if ref is not None:
        r = np.asarray(ref, dtype=np.float64)
        v = v[(v[:, 0] < r[0]) & (v[:, 1] < r[1])]
    if len(v) == 0:
        return np.empty((0, 2), dtype=np.float64)
    v = np.unique(v, axis=0)
    order = np.lexsort((v[:, 1], v[:, 0]))
    v = v[order]
    out: list[tuple[float, float]] = []
    best_w = np.inf
    for d, w in v:
        if w < best_w:
            out.append((float(d), float(w)))
            best_w = float(w)
    return np.asarray(out, dtype=np.float64)


def hypervolume_2d_min(points: np.ndarray, ref: np.ndarray = FIXED_REF) -> float:
    """Compute exact 2D hypervolume for minimization clipped at `ref`."""
    r = np.asarray(ref, dtype=np.float64)
    front = pareto_front_2d(points, r)
    if len(front) == 0:
        return 0.0
    hv = (float(r[0]) - float(front[0, 0])) * (float(r[1]) - float(front[0, 1]))
    for i in range(1, len(front)):
        hv += (float(r[0]) - float(front[i, 0])) * (float(front[i - 1, 1]) - float(front[i, 1]))
    return float(hv)


def select_operating_points(
    df: pd.DataFrame,
    baseline_triplet: str = BASELINE_TRIPLET,
    tol: float = 2e-12,
) -> dict[str, Any]:
    """Select Macro-Safe-D and W-Protected points over all exact configurations."""
    if not df.columns.is_unique:
        raise ValueError("DUPLICATE_OBSERVED_HEADER")
    work = _normalize_objective_columns(df)
    metrics = ("D_macro", "W_macro", "PRESENT_W_macro", "ABSENCE_W_macro")
    _validate_observed_values(work, ("triplet", *metrics), metrics)

    base_rows = work.loc[work["triplet"].astype(str) == baseline_triplet]
    if len(base_rows) != 1:
        raise RuntimeError(f"BASELINE_TRIPLET_CARDINALITY_FAIL={len(base_rows)}")
    baseline = base_rows.iloc[0]

    macro_pool = work.loc[work["W_macro"].astype(float) <= float(baseline["W_macro"]) + tol]
    protected_pool = work.loc[
        (work["PRESENT_W_macro"].astype(float) <= float(baseline["PRESENT_W_macro"]) + tol)
        & (work["ABSENCE_W_macro"].astype(float) <= float(baseline["ABSENCE_W_macro"]) + tol)
    ]
    if macro_pool.empty or protected_pool.empty:
        raise RuntimeError("EMPTY_FEASIBLE_OPERATING_POINT_POOL")

    macro = macro_pool.sort_values(["D_macro", "W_macro", "triplet"], kind="mergesort").iloc[0]
    protected = protected_pool.sort_values(["D_macro", "W_macro", "triplet"], kind="mergesort").iloc[0]
    return {
        "baseline": baseline.to_dict(),
        "macro_safe_d": macro.to_dict(),
        "w_protected": protected.to_dict(),
        "macro_safe_feasible": int(len(macro_pool)),
        "w_protected_feasible": int(len(protected_pool)),
    }


def make_byte_mask(flags: Iterable[int]) -> int:
    """Encode a 0/1 sequence into the authoritative little-endian byte-spaced integer."""
    return int.from_bytes(bytes(flags), "little")


def ids_to_byte_mask(ids: Iterable[str], id_to_index: dict[str, int]) -> int:
    """Map truth event IDs to a byte-spaced integer mask, rejecting unknown IDs."""
    flags = bytearray(len(id_to_index))
    for tid in ids:
        if tid not in id_to_index:
            raise RuntimeError(f"ID_OUTSIDE_TRUTH_UNIVERSE={tid}")
        flags[id_to_index[tid]] = 1
    return make_byte_mask(flags)


def read_sparse_detection_groups(path: Path) -> dict[tuple[str, str], set[str]]:
    """Read an any-of-five sparse detection TSV(.gz) grouped by (sample, condition)."""
    path = Path(path)
    grouped: dict[tuple[str, str], set[str]] = defaultdict(set)
    with path.open("rb") as probe:
        is_gz = probe.read(2) == b"\x1f\x8b"
    opener = gzip.open if is_gz else Path.open
    with opener(path, "rt", errors="replace") as fh:  # type: ignore[arg-type]
        reader = csv.DictReader(fh, delimiter="\t")
        if reader.fieldnames is None:
            raise RuntimeError(f"SPARSE_HEADER_MISSING={path}")
        fields = set(reader.fieldnames)
        if not {"sample", "condition"} <= fields:
            raise RuntimeError(f"SPARSE_GROUP_COLUMNS_MISSING={path}")
        id_col = None
        for cand in ("truth_event_id", "truth_id", "historical_truth_id"):
            if cand in fields:
                id_col = cand
                break
        if id_col is None:
            raise RuntimeError(f"SPARSE_ID_COLUMN_MISSING={path} fields={reader.fieldnames}")
        for row in reader:
            tid = row.get(id_col, "")
            if tid:
                grouped[(str(row["sample"]), str(row["condition"]))].add(str(tid))
    return grouped


class ComponentBitsetEngine:
    """Portable, import-safe byte-spaced composition engine backed by a component bundle."""

    def __init__(
        self,
        present_groups: dict[tuple[str, str], dict[str, Any]],
        absence_universe: dict[str, dict[str, Any]],
        present_bits: dict[tuple[str, str, str, str], int],
        absence_bits: dict[tuple[str, str, str, str], int],
        compose_fn: Any,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.present_groups = present_groups
        self.absence_universe = absence_universe
        self.present_bits = present_bits
        self.absence_bits = absence_bits
        self._compose_fn = compose_fn
        self.metadata = metadata or {}

    @classmethod
    def from_bundle(cls, bundle_dir: Path, verify_checksums: bool = True) -> "ComponentBitsetEngine":
        """Load the verified portable component bundle without executing arbitrary top-level I/O."""
        bundle = Path(bundle_dir)
        manifest = json.loads((bundle / "manifest.json").read_text())
        if verify_checksums:
            for name, expected in manifest["files"].items():
                digest = hashlib.sha256((bundle / name).read_bytes()).hexdigest()
                if digest != expected:
                    raise ValueError(f"Bundle checksum mismatch: {name}")

        tree = ast.parse((bundle / "compose_metrics.py").read_text())
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
            raise ValueError("Expected single compose_metrics FunctionDef in bundle")
        ast_sha = hashlib.sha256(ast.dump(tree.body[0], include_attributes=False).encode()).hexdigest()
        if ast_sha != manifest["source_function_ast_sha256"]:
            raise ValueError("Original compose_metrics AST digest mismatch")

        present_groups: dict[tuple[str, str], dict[str, Any]] = {}
        absence_universe: dict[str, dict[str, Any]] = {}
        present_bits: dict[tuple[str, str, str, str], int] = {}
        absence_bits: dict[tuple[str, str, str, str], int] = {}

        with zipfile.ZipFile(bundle / "component_cache.zip") as zf:
            meta = json.loads(zf.read("metadata.json"))
            for g in meta["groups"]:
                group = {
                    "ids": g["ids"],
                    "id_to_index": {tid: idx for idx, tid in enumerate(g["ids"])},
                    "allmask": int.from_bytes(b"\x01" * len(g["ids"]), "little"),
                    "weight": float(meta["weights"][g["condition"]]),
                }
                if g["truth_class"] == "PRESENT":
                    present_groups[(g["sample"], g["condition"])] = group
                else:
                    if (
                        g["sample"] in absence_universe
                        and absence_universe[g["sample"]]["ids"] != g["ids"]
                    ):
                        raise ValueError("ABSENCE universe varies across coverage conditions")
                    absence_universe[g["sample"]] = group

            for m in meta["masks"]:
                data = zf.read(m["path"])
                if verify_checksums:
                    if (
                        len(data) != m["size"]
                        or hashlib.sha256(data).hexdigest() != m["sha256"]
                        or (set(data) - {0, 1})
                    ):
                        raise ValueError(f"Corrupt component mask in bundle: {m['path']}")
                key = (m["sample"], m["condition"], FRAMEWORK_LONG[m["fw"]], m["config"])
                mask_int = int.from_bytes(data, "little")
                if m["truth_class"] == "PRESENT":
                    present_bits[key] = mask_int
                else:
                    absence_bits[key] = mask_int

        ns = {
            "np": np,
            "SAMPLES": list(meta["samples"]),
            "CONDITIONS": list(meta["conditions"]),
            "CONDITION_WEIGHT": dict(meta["weights"]),
            "present_groups": present_groups,
            "absence_universe": absence_universe,
            "present_bits": present_bits,
            "absence_bits": absence_bits,
        }
        exec(compile(tree, str(bundle / "compose_metrics.py"), "exec"), ns)
        return cls(
            present_groups=present_groups,
            absence_universe=absence_universe,
            present_bits=present_bits,
            absence_bits=absence_bits,
            compose_fn=ns["compose_metrics"],
            metadata=meta,
        )

    def has_component(self, framework: str, component_id: str) -> bool:
        """Return True if all 24 PRESENT and 24 ABSENCE masks exist for this component."""
        fw_long = FRAMEWORK_LONG.get(framework, framework)
        for sample in SAMPLES:
            for condition in CONDITIONS:
                k = (sample, condition, fw_long, component_id)
                if k not in self.present_bits or k not in self.absence_bits:
                    return False
        return True

    def install_sparse_component(
        self,
        component_id: str,
        framework: str,
        present_sparse_path: Path,
        absence_sparse_path: Path,
    ) -> dict[str, int]:
        """Install PRESENT and ABSENCE sparse detection artifacts for a component."""
        fw_long = FRAMEWORK_LONG.get(framework, framework)
        p_sparse = read_sparse_detection_groups(present_sparse_path)
        a_sparse = read_sparse_detection_groups(absence_sparse_path)
        p_count = 0
        a_count = 0
        for sample in SAMPLES:
            a_index = self.absence_universe[sample]["id_to_index"]
            a_full = int(self.absence_universe[sample]["allmask"])
            for condition in CONDITIONS:
                key = (sample, condition)
                p_index = self.present_groups[key]["id_to_index"]
                p_full = int(self.present_groups[key]["allmask"])
                p_ids = p_sparse.get(key, set())
                a_ids = a_sparse.get(key, set())
                pmask = ids_to_byte_mask(p_ids, p_index)
                amask = ids_to_byte_mask(a_ids, a_index)
                if (pmask & ~p_full) or (amask & ~a_full):
                    raise RuntimeError(f"BYTE_MASK_OUTSIDE_UNIVERSE={component_id}:{key}")
                if pmask.bit_count() != len(p_ids) or amask.bit_count() != len(a_ids):
                    raise RuntimeError(f"BYTE_MASK_POPCOUNT_FAIL={component_id}:{key}")
                self.present_bits[(sample, condition, fw_long, component_id)] = pmask
                self.absence_bits[(sample, condition, fw_long, component_id)] = amask
                p_count += len(p_ids)
                a_count += len(a_ids)
        return {"present_rows": p_count, "absence_rows": a_count}

    def compose_triplet(self, tv_cfg: str, svb_cfg: str, ev_cfg: str) -> dict[str, float]:
        """Recompute all 13 exact metrics for a (TV, SVB, EV) configuration triplet."""
        metrics = dict(self._compose_fn(tv_cfg, svb_cfg, ev_cfg, use_new_tv=False))
        for legacy, canonical in WRONG_CONSENSUS_ALIASES.items():
            if legacy in metrics:
                if canonical in metrics:
                    _check_alias_agreement(metrics, legacy, canonical)
                else:
                    metrics[canonical] = metrics[legacy]
                del metrics[legacy]
        _require_columns(metrics, METRIC_COLS)
        for name in METRIC_COLS:
            value = metrics[name]
            if value is None or not math.isfinite(float(value)):
                raise ValueError(f"INVALID_COMPOSED_METRIC: {name}")
        return metrics

    def regress_observed_dataframe(
        self,
        observed: pd.DataFrame,
        tol: float = 5e-12,
    ) -> dict[str, Any]:
        """Recompute and verify all prior observed rows within `tol`."""
        max_diff = 0.0
        max_triplet = None
        max_metric = None
        for row in observed.itertuples(index=False):
            m = self.compose_triplet(str(row.truvari), str(row.svbenchmark), str(row.evalsvcallers))
            for col in METRIC_COLS:
                diff = abs(float(m[col]) - float(getattr(row, col)))
                if diff > max_diff:
                    max_diff = diff
                    max_triplet = str(row.triplet)
                    max_metric = col
        if max_diff > tol:
            raise RuntimeError(
                f"EXACT_OBJECTIVE_REGRESSION_FAIL diff={max_diff:.17g} "
                f"triplet={max_triplet} metric={max_metric}"
            )
        return {
            "rows": int(len(observed)),
            "max_abs_diff": float(max_diff),
            "max_triplet": max_triplet,
            "max_metric": max_metric,
            "tolerance": float(tol),
        }

    def build_new_exact_rows(
        self,
        observed: pd.DataFrame,
        component_id: str,
        framework: str,
        component_params: dict[str, float],
        fw_param_fields: dict[str, tuple[str, ...]],
        obs_component_col: dict[str, str],
        component_index_fn: Any,
    ) -> pd.DataFrame:
        """Enumerate and exact-compose all newly unlocked triplets for `(component_id, framework)`."""
        maps: dict[str, dict[str, dict[str, float]]] = {}
        legacy_indices: dict[tuple[str, str], int] = {}
        idx_col = {"TV": "tv_index", "SVB": "svb_index", "EV": "ev_index"}
        for fw, ccol in obs_component_col.items():
            maps[fw] = {}
            for comp, grp in observed.groupby(ccol, sort=False):
                r0 = grp.iloc[0]
                comp_s = str(comp)
                maps[fw][comp_s] = {f: float(r0[f]) for f in fw_param_fields[fw]}
                legacy_indices[(fw, comp_s)] = int(r0[idx_col[fw]])

        def _idx(fw: str, cid: str) -> int:
            if (fw, cid) in legacy_indices:
                return legacy_indices[(fw, cid)]
            return int(component_index_fn(cid))

        tvs = list(maps["TV"])
        svbs = list(maps["SVB"])
        evs = list(maps["EV"])

        def _make_row(tv: str, svb: str, ev: str) -> dict[str, Any]:
            tvp = maps["TV"].get(tv) or (dict(component_params) if framework == "TV" and tv == component_id else None)
            svbp = maps["SVB"].get(svb) or (dict(component_params) if framework == "SVB" and svb == component_id else None)
            evp = maps["EV"].get(ev) or (dict(component_params) if framework == "EV" and ev == component_id else None)
            if tvp is None or svbp is None or evp is None:
                raise RuntimeError(f"NEW_ROW_PARAM_LOOKUP_FAIL={tv}|{svb}|{ev}")
            metrics = self.compose_triplet(tv, svb, ev)
            return {
                "triplet": f"{tv}|{svb}|{ev}",
                "truvari": tv,
                "svbenchmark": svb,
                "evalsvcallers": ev,
                "tv_index": _idx("TV", tv),
                "svb_index": _idx("SVB", svb),
                "ev_index": _idx("EV", ev),
                **tvp,
                **svbp,
                **evp,
                **metrics,
            }

        rows: list[dict[str, Any]] = []
        if framework == "TV":
            for svb in svbs:
                for ev in evs:
                    rows.append(_make_row(component_id, svb, ev))
        elif framework == "SVB":
            for tv in tvs:
                for ev in evs:
                    rows.append(_make_row(tv, component_id, ev))
        elif framework == "EV":
            for tv in tvs:
                for svb in svbs:
                    rows.append(_make_row(tv, svb, component_id))
        else:
            raise RuntimeError(f"UNKNOWN_FRAMEWORK={framework}")

        new_df = pd.DataFrame(rows)
        expected_n = (
            len(svbs) * len(evs)
            if framework == "TV"
            else len(tvs) * len(evs)
            if framework == "SVB"
            else len(tvs) * len(svbs)
        )
        if len(new_df) != expected_n:
            raise RuntimeError(f"NEW_EXACT_ROW_N_FAIL={len(new_df)} expected={expected_n}")
        if new_df["triplet"].duplicated().any():
            raise RuntimeError("NEW_EXACT_DUPLICATE")
        if set(new_df["triplet"]) & set(observed["triplet"].astype(str)):
            raise RuntimeError("NEW_EXACT_OVERLAPS_OBSERVED")
        if not np.allclose(new_df["C_macro"] + new_df["D_macro"] + new_df["W_macro"], 1.0, atol=2e-12, rtol=0):
            raise RuntimeError("NEW_EXACT_CDW_IDENTITY_FAIL")
        if not np.allclose(new_df["weighted_total"], 391816.0, atol=1e-8, rtol=0):
            raise RuntimeError("NEW_EXACT_WEIGHTED_TOTAL_FAIL")
        return new_df[list(observed.columns)]

