"""Run bounded paired Nextflow executions and resume in independent launch directories."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
for _path in (str(ROOT), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from test_generic import CASES, bytes_tree, copy_case


def workflow(nextflow, root, fixture, strategy, entry_via_main=True):
    name = f"{fixture}-{strategy}"
    case_dir = root / name
    case_dir.mkdir()
    path = copy_case(case_dir, fixture, strategy)
    output = path.parent / "results"
    env = {**os.environ, "NXF_OFFLINE": "true", "PYTHONDONTWRITEBYTECODE": "1"}
    base = [nextflow, "run", str(ROOT / ("main.nf" if entry_via_main else "generic.nf"))]
    if entry_via_main:
        base.extend(["-entry", "GENERIC"])
    base.extend(["-ansi-log", "false", "--python", sys.executable, "--generic_config", str(path)])

    def run(label, args, expected):
        cmd = [*base, *args]
        result = subprocess.run(cmd, env=env, cwd=case_dir, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, timeout=120)
        (case_dir / f"{label}.log").write_text(json.dumps(cmd) + "\n" + result.stdout)
        if expected:
            assert result.returncode == 0, (name, label, result.stdout)
            return json.loads(re.findall(r"^\{.*\}$", result.stdout, re.MULTILINE)[-1])
        assert result.returncode != 0, (name, label, result.stdout)
        return None

    validated = run("validate", ["--generic_validate_only", "true"], True)
    assert validated["status"] == "VALID" and not output.exists(), validated

    paused = run("first", ["--generic_step_limit", "1"], True)
    assert paused["status"] == "PAUSED" and paused["steps"] == 1, paused
    first = bytes_tree(output)
    resumed = run("resume", ["-resume"], True)
    assert resumed["status"] == "COMPLETE" and resumed["steps"] == 2, resumed
    assert paused["run_sha256"] == resumed["run_sha256"]
    after = bytes_tree(output)
    assert all(after[k] == v for k, v in first.items() if k != "latest.json")
    sequence = [json.loads(v) for k, v in sorted(after.items()) if k.endswith("/record.json")]
    decisions = [(r["proposal"]["selected"], r["proposal"]["raw_max"], r["proposal"]["gate"])
                 for r in sequence if r["kind"] == "step"]
    if strategy == "b4_exact":
        original = path.read_bytes()
        config = json.loads(original)
        config["acquisition"]["reference"] = [0, 1]
        path.write_text(json.dumps(config))
        run("invalid-config", ["-resume"], False)
        assert bytes_tree(output) == after
        path.write_bytes(original)
        record = output / "checkpoint-0001/record.json"
        record.write_bytes(record.read_bytes() + b" ")
        corrupt = bytes_tree(output)
        run("corrupt-checkpoint", ["-resume"], False)
        assert bytes_tree(output) == corrupt
        record.write_bytes(after["checkpoint-0001/record.json"])
        run("mixed-legacy-param", ["--state_file", str(path)], False)
        assert bytes_tree(output) == after
    print(f"PASS {name}: Nextflow paused at 1 and resumed to 2 steps, {resumed['observations']} configurations", flush=True)
    return fixture, strategy, decisions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nextflow", required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    jobs = [(args.nextflow, args.scratch, case, strategy, strategy == "b4_exact" or case != "truvari-svmaker")
            for case in CASES for strategy in ("b1", "b4_exact")]
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda job: workflow(*job), jobs))
    outcomes = {(case, strategy): decisions for case, strategy, decisions in results}
    for fixture in CASES:
        assert outcomes[fixture, "b1"] == outcomes[fixture, "b4_exact"], fixture
    print("PASS B1/B4 selected, raw maximum, stopping parity for both Nextflow steps on all three fixtures.")
    print("PASS malformed configuration and corrupt resume rejected without changing committed output on all three fixtures.")


if __name__ == "__main__":
    main()
