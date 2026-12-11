#!/usr/bin/env python3
"""Create a small synthetic CACHE-EHVI bundle with no real sample records."""

import argparse
import ast
import inspect
import itertools
import json
import sys
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.cache_ehvi.checkpoint import atomic_json, atomic_tsv, sha256_file
from lib.cache_ehvi.composition import CONDITIONS, CONDITION_WEIGHT, SAMPLES
from lib.cache_ehvi.optimizer import FW_PARAM_FIELDS
from lib.cache_ehvi.release_contract import STRATEGIES, checkpoint_record
from lib.cache_ehvi.synthetic import synthetic_metrics


def create_fixture(output, strategy):
    output.mkdir(parents=True, exist_ok=False)
    bundle = output / "bundle"
    bundle.mkdir()
    registry = []
    prefixes = {"TV": "TVX", "SVB": "SVBX", "EV": "EVX"}
    for fw, fields in FW_PARAM_FIELDS.items():
        for i in range(1, 5):
            params = {field: (i + j) / 9.0 for j, field in enumerate(fields)}
            registry.append({"component_id": f"{prefixes[fw]}{i:04}", "framework": fw, **params})
    atomic_tsv(pd.DataFrame(registry), output / "registry.tsv", float_format="%.17g")

    rows = []
    for tv, svb, ev in itertools.product(registry[0:2], registry[4:6], registry[8:10]):
        ids = [row["component_id"] for row in (tv, svb, ev)]
        params = {key: row[key] for row in (tv, svb, ev) for key in FW_PARAM_FIELDS[row["framework"]]}
        rows.append(dict(
            triplet="|".join(ids), truvari=ids[0], svbenchmark=ids[1], evalsvcallers=ids[2],
            tv_index=int(ids[0][3:]) - 1, svb_index=int(ids[1][4:]) - 1, ev_index=int(ids[2][3:]) - 1,
            **params, **synthetic_metrics(*ids),
        ))
    observed = output / "observed.tsv"
    atomic_tsv(pd.DataFrame(rows), observed, float_format="%.17g")
    state = {
        "status": "RUNNING", "last_committed_iteration": 0, "next_iteration": 1,
        "exact_file": str(observed.resolve()), "exact_rows": len(rows),
        "cache_breakdown": {"TV": 2, "SVB": 2, "EV": 2}, "cached_components_total": 6,
        "low_gain_streak": 0, "cumulative_exact_work_seconds": 0.0, "expanded_component_artifacts": {},
    }
    if strategy == "b4_exact":
        state["acquisition_checkpoint"] = checkpoint_record(strategy, sha256_file(observed))
    else:
        state["initial_exact_sha256"] = sha256_file(observed)
    atomic_json(state, output / "state.json")

    source = inspect.getsource(synthetic_metrics).replace("def synthetic_metrics(", "def compose_metrics(", 1)
    (bundle / "compose_metrics.py").write_text(source)
    node = ast.parse(source).body[0]
    import hashlib
    ast_digest = hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
    groups, masks = [], []
    with ZipFile(bundle / "component_cache.zip", "w") as archive:
        for truth, sample, condition in itertools.product(("PRESENT", "ABSENCE"), SAMPLES, CONDITIONS):
            groups.append(dict(truth_class=truth, sample=sample, condition=condition, ids=[f"FICTIONAL_{truth}"]))
            for row in registry:
                cid = row["component_id"]
                name = f"masks/{truth}/{sample}/{condition}/{cid}"
                data = bytes([int(truth == "PRESENT")])
                archive.writestr(ZipInfo(name), data)
                masks.append(dict(path=name, size=len(data), sha256=hashlib.sha256(data).hexdigest(),
                                  truth_class=truth, sample=sample, condition=condition,
                                  fw=row["framework"], config=cid))
        archive.writestr(ZipInfo("metadata.json"), json.dumps(dict(
            groups=groups, masks=masks, samples=SAMPLES, conditions=CONDITIONS, weights=CONDITION_WEIGHT,
        ), sort_keys=True))
    atomic_json({
        "source_function_ast_sha256": ast_digest,
        "files": {name: sha256_file(bundle / name) for name in ("component_cache.zip", "compose_metrics.py")},
    }, bundle / "manifest.json")
    print(sha256_file(bundle / "manifest.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--acquisition-strategy", choices=STRATEGIES, default="b1")
    args = parser.parse_args()
    create_fixture(args.outdir, args.acquisition_strategy)
