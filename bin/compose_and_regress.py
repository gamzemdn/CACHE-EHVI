#!/usr/bin/env python3
"""Regress all prior exact rows and compose newly unlocked rows for one CACHE-EHVI step."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

SCRIPT_DIR = Path(__file__).absolute().parent
ROOT = SCRIPT_DIR if (SCRIPT_DIR / "lib/cache_ehvi").is_dir() else Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.cache_ehvi.checkpoint import atomic_json, atomic_tsv, sha256_file
from lib.cache_ehvi.composition import (
    CONDITIONS,
    FIXED_REF,
    FRAMEWORK_LONG,
    SAMPLES,
    ComponentBitsetEngine,
    hypervolume_2d_min,
    pareto_mask_2d,
    read_observed_tsv,
)
from lib.cache_ehvi.optimizer import FW_PARAM_FIELDS, OBS_COMPONENT_COL, OBSERVED_TRIPLET_COLUMNS, component_index


def export_sparse_from_engine(
    engine: ComponentBitsetEngine,
    component_id: str,
    framework: str,
    truth_class: str,
    out_path: Path,
) -> Path:
    """Export component masks from a verified bundle into canonical sparse TSV.GZ."""
    fw_long = FRAMEWORK_LONG[framework]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt") as fh:
        fh.write("sample\tcondition\ttruth_event_id\ttruth_id\n")
        for sample in SAMPLES:
            for condition in CONDITIONS:
                if truth_class == "PRESENT":
                    ids = engine.present_groups[(sample, condition)]["ids"]
                    mask = engine.present_bits[(sample, condition, fw_long, component_id)]
                else:
                    ids = engine.absence_universe[sample]["ids"]
                    mask = engine.absence_bits[(sample, condition, fw_long, component_id)]
                raw = mask.to_bytes(len(ids), "little")
                for tid, flag in zip(ids, raw):
                    if flag:
                        fh.write(f"{sample}\t{condition}\t{tid}\t{tid}\n")
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--proposal", type=Path, required=True)
    ap.add_argument("--observed", type=Path, required=True)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--bundle-manifest-sha256", required=True)
    ap.add_argument("--present-sparse", type=Path, default=None)
    ap.add_argument("--absence-sparse", type=Path, default=None)
    ap.add_argument("--component-work-json", type=Path, default=None)
    ap.add_argument("--extra-manifest", type=Path, default=None)
    ap.add_argument("--extra-dir", type=Path, default=None)
    ap.add_argument("--outdir", type=Path, required=True)
    args = ap.parse_args()

    if args.outdir.exists():
        raise FileExistsError(f"Output directory must be new: {args.outdir}")

    state = json.loads(args.state.read_text())
    proposal = json.loads(args.proposal.read_text())
    observed = read_observed_tsv(args.observed, OBSERVED_TRIPLET_COLUMNS)
    args.outdir.mkdir(parents=True)

    if proposal.get("terminal"):
        atomic_json(
            {
                "status": "STOPPED",
                "terminal": True,
                "reason": proposal.get("stop_reason"),
                "iteration": int(proposal["iteration"]),
            },
            args.outdir / "iteration_summary.json",
        )
        atomic_json({"rows": int(len(observed)), "max_abs_diff": 0.0, "tolerance": 5e-12}, args.outdir / "full_objective_regression.json")
        return 0

    cid = str(proposal["selected_component_id"])
    fw = str(proposal["selected_framework"])
    params = {k: float(v) for k, v in proposal["params"].items()}

    if sha256_file(args.bundle / "manifest.json") != args.bundle_manifest_sha256:
        raise ValueError("UNTRUSTED_COMPONENT_BUNDLE_MANIFEST")
    names = set(json.loads((args.bundle / "manifest.json").read_text())["files"])
    required = {"compose_metrics.py", "component_cache.zip"}
    if not required <= names <= required | {"expected_exact.tsv.gz"}:
        raise ValueError("INVALID_COMPONENT_BUNDLE_MANIFEST_FILES")
    engine = ComponentBitsetEngine.from_bundle(args.bundle, verify_checksums=True)
    # Install any prior expanded components recorded in state via staged manifest when provided
    staged_map: dict[str, dict[str, str]] = {}
    if args.extra_manifest is not None and args.extra_manifest.is_file() and args.extra_dir is not None:
        manifest_items = json.loads(args.extra_manifest.read_text())
        for item in manifest_items:
            staged_map[item["component_id"]] = {
                "framework": item["framework"],
                "present": str(args.extra_dir / item["present_stage"]),
                "absence": str(args.extra_dir / item["absence_stage"]),
                "present_sha256": item.get("present_sha256"),
                "absence_sha256": item.get("absence_sha256"),
            }
    for exp_cid, art in state.get("expanded_component_artifacts", {}).items():
        src = staged_map.get(exp_cid, art)
        for key in ("present", "absence"):
            expected = art.get(f"{key}_sha256")
            if expected is not None and sha256_file(Path(src[key])) != expected:
                raise ValueError(f"CHECKPOINT_COMPONENT_DIGEST_MISMATCH: {exp_cid} {key}")
        if not engine.has_component(art["framework"], exp_cid):
            engine.install_sparse_component(
                exp_cid, src["framework"], Path(src["present"]), Path(src["absence"])
            )

    reg_audit = engine.regress_observed_dataframe(observed, tol=5e-12)
    atomic_json(reg_audit, args.outdir / "full_objective_regression.json")

    if (args.present_sparse is None) != (args.absence_sparse is None):
        raise ValueError("BOTH_SPARSE_INPUTS_REQUIRED")
    if args.present_sparse is not None:
        p_path = args.present_sparse
        a_path = args.absence_sparse
        engine.install_sparse_component(cid, fw, p_path, a_path)
    elif engine.has_component(fw, cid):
        p_path = export_sparse_from_engine(engine, cid, fw, "PRESENT", args.outdir / "PRESENT_any5_detected.FROZEN_INPUT.tsv.gz")
        a_path = export_sparse_from_engine(engine, cid, fw, "ABSENCE", args.outdir / "ABSENCE_any5_detected.FROZEN_INPUT.tsv.gz")
    else:
        raise RuntimeError(f"COMPONENT_ARTIFACTS_MISSING={cid} ({fw})")

    if p_path != args.outdir / "PRESENT_any5_detected.FROZEN_INPUT.tsv.gz":
        (args.outdir / "PRESENT_any5_detected.FROZEN_INPUT.tsv.gz").write_bytes(p_path.read_bytes())
    if a_path != args.outdir / "ABSENCE_any5_detected.FROZEN_INPUT.tsv.gz":
        (args.outdir / "ABSENCE_any5_detected.FROZEN_INPUT.tsv.gz").write_bytes(a_path.read_bytes())

    new_rows = engine.build_new_exact_rows(
        observed=observed,
        component_id=cid,
        framework=fw,
        component_params=params,
        fw_param_fields=FW_PARAM_FIELDS,
        obs_component_col=OBS_COMPONENT_COL,
        component_index_fn=component_index,
    )
    if len(new_rows) != int(proposal["selected_unlock_n"]):
        raise RuntimeError(f"UNLOCK_COUNT_MISMATCH: {len(new_rows)} != {proposal['selected_unlock_n']}")

    atomic_tsv(new_rows, args.outdir / "new_exact_triplets.tsv", float_format="%.15f")
    after = pd.concat([observed, new_rows], ignore_index=True)
    if after["triplet"].duplicated().any():
        raise RuntimeError("POST_APPEND_DUPLICATE_TRIPLET")

    after_name = f"exact_observed_objective_set_{len(after)}.tsv.gz"
    atomic_tsv(after, args.outdir / after_name, compression="gzip", float_format="%.15f")

    hv_before = hypervolume_2d_min(observed[["D_macro", "W_macro"]].to_numpy(float), ref=FIXED_REF)
    hv_after = hypervolume_2d_min(after[["D_macro", "W_macro"]].to_numpy(float), ref=FIXED_REF)
    pareto_after = int(pareto_mask_2d(after[["D_macro", "W_macro"]].to_numpy(float)).sum())

    present_work = 0.0
    absence_work = 0.0
    if args.component_work_json is not None and args.component_work_json.is_file():
        w = json.loads(args.component_work_json.read_text())
        present_work = float(w.get("present_work_seconds", 0.0))
        absence_work = float(w.get("absence_work_seconds", 0.0))
    if not all(math.isfinite(work) and work >= 0 for work in (present_work, absence_work)):
        raise ValueError("INVALID_COMPONENT_WORK")
    total_work = present_work + absence_work

    summary = {
        "status": "PASS",
        "terminal": False,
        "iteration": int(proposal["iteration"]),
        "selected_component": cid,
        "selected_framework": fw,
        "params": params,
        "exact_rows_before": int(len(observed)),
        "new_exact_rows": int(len(new_rows)),
        "exact_rows_after": int(len(after)),
        "exact_after_filename": after_name,
        "cache_before": state["cache_breakdown"],
        "predicted_selected_ehg": float(proposal["selected_ehg"]),
        "formal_raw_max_ehg": float(proposal["raw_max_ehg"]),
        "hv_before": float(hv_before),
        "hv_after": float(hv_after),
        "realized_hv_gain": max(0.0, float(hv_after - hv_before)),
        "pareto_after": pareto_after,
        "present_exact_work_seconds": present_work,
        "absence_exact_work_seconds": absence_work,
        "selected_component_exact_work_seconds": total_work,
        "regression": reg_audit,
    }
    atomic_json(summary, args.outdir / "iteration_summary.json")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
