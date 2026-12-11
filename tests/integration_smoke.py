#!/usr/bin/env python3
"""Run bounded Nextflow release checks in a disposable output directory."""

import csv
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
NEXTFLOW = os.environ.get("CACHE_EHVI_NEXTFLOW", "nextflow")


def read(path):
    return json.loads(path.read_text())


def cmd(argv, cwd, error=None):
    result = subprocess.run(
        [str(arg) for arg in argv], cwd=cwd, capture_output=True, text=True, timeout=120,
    )
    output = result.stdout + result.stderr
    if error is None:
        assert result.returncode == 0, output
    else:
        assert result.returncode != 0 and error in output, output
    return output


def run(root):
    b1, b4 = root / "b1-fixture", root / "b4-fixture"
    for strategy, path in (("b1", b1), ("b4_exact", b4)):
        cmd([PYTHON, ROOT / "bin/make_smoke_inputs.py", "--outdir", path, "--acquisition-strategy", strategy], root)

    session = root / "direct"
    session.mkdir()
    for fixture, strategy, out in ((b1, None, "b1"), (b4, "b4_exact", "b4")):
        params_file = root / f"params-{out}.json"
        parameters = {"fixture_dir": str(fixture), "outdir": str(root / out), "python": PYTHON}
        if strategy:
            parameters["acquisition_strategy"] = strategy
        params_file.write_text(json.dumps(parameters))
        direct = [NEXTFLOW, "run", ROOT / "main.nf", "-profile", "smoke", "-entry", "SMOKE",
                  "-params-file", params_file]
        name = f"release_smoke_{out}"
        cmd([*direct, "-name", name], session)
        if out == "b4":
            accepted_session = read(root / "b4/acquisition-request.json")["session"]
            cached = cmd([*direct, "-resume", accepted_session], session)
            hits = set(re.findall(r"\[([0-9a-f]{2}/[0-9a-f]{6})\][^\n]*cached: 1", cached))
            assert cached.count("Cached process >") == 3 or len(hits) == 3, cached
            cmd(direct, session, "OUTPUT_DIRECTORY_HAS_COMPLETED_COMMIT_USE_RESUME_OR_NEW_OUTPUT")
            cmd([*direct, "-resume"], session, "OUTPUT_DIRECTORY_RESUME_SESSION_MISMATCH")
            override = root / "other-cpus.config"
            override.write_text("process { withLabel: process_gp_scoring { cpus = 2 } }\n")
            cmd([*direct, "-resume", accepted_session, "-c", override], session, "OUTPUT_DIRECTORY_ACQUISITION_REQUEST_MISMATCH")
    print("PASS actual Nextflow B1 default, B4 Exact, pinned parameter files, 3/3 resumed tasks")

    prop = [read(root / m / "proposal/proposal/proposal.json") for m in ("b1", "b4")]
    for key in prop[0]:
        if key in {"raw_max_ehg", "selected_ehg"}:
            assert abs(prop[0][key] - prop[1][key]) <= 1e-15, key
        else:
            assert prop[0][key] == prop[1][key], key
    assert prop[0]["selected_component_id"] != prop[0]["raw_max_component_id"]
    source = root / "b4/proposal/proposal/acquisition"
    with gzip.open(source / "b4_candidate_audit.tsv.gz", "rt") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    bounded = [row for row in rows if row["pruned"] == "True"]
    assert bounded and all(row["upper_bound_ehg"] and row["expected_hv_gain"] == "" for row in bounded)
    assert not (source / "all_candidate_scores.tsv.gz").exists()
    meta = read(source / "acquisition_scan.json")
    print("PASS split decision", prop[0]["selected_component_id"], prop[0]["raw_max_component_id"],
          "bounded", len(bounded), "of", len(rows), "HV calls", len(rows) * 32, "to", meta["hv_evaluations"])

    legacy_observed = root / "legacy-observed.tsv"
    header, data = (b4 / "observed.tsv").read_bytes().split(b"\n", 1)
    aliases = {
        b"W_macro": b"Q_macro", b"PRESENT_W_macro": b"PRESENT_Q_macro",
        b"ABSENCE_W_macro": b"ABSENCE_Q_macro", b"weighted_W_total": b"weighted_Q_total",
    }
    legacy_header = b"\t".join(aliases.get(name, name) for name in header.split(b"\t"))
    legacy_observed.write_bytes(legacy_header + b"\n" + data)
    legacy_state = root / "legacy-state.json"
    state_data = read(b4 / "state.json")
    state_data["acquisition_checkpoint"]["observed_sha256"] = hashlib.sha256(legacy_observed.read_bytes()).hexdigest()
    state_data["exact_file"] = str(legacy_observed)
    legacy_state.write_text(json.dumps(state_data))
    legacy_run = [NEXTFLOW, "run", ROOT / "main.nf", "-profile", "smoke", "-entry", "SMOKE",
                  "--fixture_dir", b4, "--acquisition_strategy", "b4_exact", "--python", PYTHON,
                  "--observed_exact", legacy_observed, "--state_file", legacy_state,
                  "--outdir", root / "legacy"]
    cmd(legacy_run, session)
    assert read(root / "legacy/proposal/proposal/proposal.json") == prop[1]
    canonical_frozen = root / "b4/commit/iteration_commit/scientific_frozen"
    legacy_frozen = root / "legacy/commit/iteration_commit/scientific_frozen"
    for path in canonical_frozen.glob("exact_observed_objective_set_*.tsv.gz"):
        assert gzip.decompress(path.read_bytes()) == gzip.decompress((legacy_frozen / path.name).read_bytes())
        assert gzip.decompress(path.read_bytes()).split(b"\n", 1)[0] == header
    assert (legacy_frozen / "new_exact_triplets.tsv").read_bytes() == (canonical_frozen / "new_exact_triplets.tsv").read_bytes()
    assert legacy_observed.read_bytes() == legacy_header + b"\n" + data
    print("PASS legacy Q aliases through Nextflow with identical proposal and canonical W outputs")

    runner = [PYTHON, ROOT / "bin/run_cache_ehvi_pipeline.py", "--fixture-dir", b4,
              "--run-dir", root / "sequence", "--profile", "smoke", "--nextflow", NEXTFLOW]
    run_b4 = [*runner, "--acquisition-strategy", "b4_exact"]
    cmd([*run_b4, "--target-iteration", "1"], root)
    state = root / "sequence/master_state.json"
    committed = state.read_bytes()
    # Simulate termination after published commit and before advancement of master state.
    state.write_bytes((b4 / "state.json").read_bytes())
    cmd([*run_b4, "--budget-seconds", "1", "--target-iteration", "1"], root,
        "LAUNCHER_ACQUISITION_REQUEST_MISMATCH")
    assert state.read_bytes() == (b4 / "state.json").read_bytes()
    resumed = cmd([*run_b4, "--target-iteration", "1"], root)
    assert "Submitted process" not in resumed and state.read_bytes() == committed
    cmd([*run_b4, "--target-iteration", "2"], root)
    assert read(state)["last_committed_iteration"] == 2
    assert read(state)["exact_rows"] > prop[0]["current_exact_rows"] + prop[0]["selected_unlock_n"]
    print("PASS recovered published commit once and completed a second B4 iteration")

    cmd([*runner, "--target-iteration", "2"], root, "ACQUISITION_STRATEGY_MISMATCH")
    frozen = root / "sequence/iter_002/commit/iteration_commit/scientific_frozen"
    audit = frozen / "b4_candidate_audit.tsv.gz"
    prior = state.read_bytes()
    audit.write_bytes(audit.read_bytes() + b"invalid")
    cmd([*run_b4, "--target-iteration", "2"], root, "COMMITTED_FREEZE_CHECKSUM_MISMATCH")
    assert state.read_bytes() == prior
    print("PASS strategy mismatch and corrupted checkpoint rejected without master-state advance")

    direct_b4 = [NEXTFLOW, "run", ROOT / "main.nf", "-profile", "smoke", "-entry", "SMOKE",
                 "--fixture_dir", b4, "--acquisition_strategy", "b4_exact",
                 "--python", PYTHON, "--outdir", root / "b1"]
    cmd(direct_b4, session, "OUTPUT_DIRECTORY_ACQUISITION_REQUEST_MISMATCH")
    missing = [NEXTFLOW, "run", ROOT / "main.nf", "-profile", "smoke", "-entry", "ACQUIRE_ONE"]
    cmd(missing, session, "ACQUIRE_ONE requires state")
    stopped = root / "terminal-state.json"
    terminal_state = read(b4 / "state.json")
    terminal_state["cumulative_exact_work_seconds"] = 86400.0
    stopped.write_text(json.dumps(terminal_state))
    terminal_run = [NEXTFLOW, "run", ROOT / "main.nf", "-profile", "smoke", "-entry", "SMOKE",
                    "--fixture_dir", b4, "--state_file", stopped, "--acquisition_strategy", "b4_exact",
                    "--python", PYTHON, "--outdir", root / "terminal"]
    cmd(terminal_run, session)
    final = root / "terminal/commit/iteration_commit"
    assert read(final / "FINAL_STOP_SUMMARY.json")["reason"] == "EXACT_WORK_BUDGET_REACHED"
    assert read(final / "state_after.json")["last_committed_iteration"] == 0
    assert not (final / "scientific_frozen/b4_candidate_audit.tsv.gz").exists()
    print("PASS pre-fit terminal state freezes the receipt without generating candidate scores")
    (b4 / "bundle/compose_metrics.py").write_text("broken fixture")
    invalid = [NEXTFLOW, "run", ROOT / "main.nf", "-profile", "smoke", "-entry", "SMOKE",
               "--fixture_dir", b4, "--acquisition_strategy", "b4_exact",
               "--python", PYTHON, "--outdir", root / "invalid"]
    cmd(invalid, session, "COMPONENT_BUNDLE_CONTENT_MISMATCH")
    assert not (root / "invalid/commit").exists()
    print("PASS cross-strategy output reuse, missing input and corrupted bundle rejected")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="cache-ehvi-integration-") as temp:
        run(Path(temp))
