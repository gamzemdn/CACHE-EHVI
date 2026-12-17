from copy import deepcopy
import csv
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experimental.cache_ehvi_exp.b4_pruning import compute_b4_coord_err_scale, higham_staircase_guard
from lib.cache_ehvi.composition import pareto_front_2d
from lib.cache_ehvi.optimizer import fit_or_load_gp
from lib.cache_ehvi_generic.acquisition import Acquisition
from lib.cache_ehvi_generic.adapters import load_adapters
from lib.cache_ehvi_generic.checkpoint import canonical_json
from lib.cache_ehvi_generic.config import read_contract
from lib.cache_ehvi_generic.objectives import Truth, candidate_batches, unlocked
from lib.cache_ehvi_generic.run import State, evaluation, execute

EXAMPLES = ROOT / "examples/generic"
CASES = {"truvari-svmaker": [4, 10], "three-frameworks": [4, 4, 2], "four-frameworks": [1, 3, 5, 2]}


def copy_case(directory, name, strategy="b4_exact"):
    case = Path(directory) / name
    shutil.copytree(EXAMPLES / name, case)
    path = case / "config.json"
    data = json.loads(path.read_text())
    data["output"] = "results"
    data["acquisition"]["strategy"] = strategy
    path.write_text(json.dumps(data))
    return path


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def direct_objectives(config, events, verdicts, components):
    by_group = {}
    for event in events:
        truth = event["truth"]
        if truth == "UNKNOWN":
            continue
        detected = sum(verdicts[cid, event["event_id"]] == "DETECTED" for cid in components)
        if 0 < detected < len(components):
            category = "D"
        else:
            category = "C" if (detected > 0) == (truth == "PRESENT") else "W"
        key = event["sample"], event["coverage"], truth
        by_group.setdefault(key, []).append(category)
    result = {}
    for metric in "CDW":
        per_class = {}
        for truth in config.classes:
            per_class[truth] = math.fsum(config.samples[s] * config.coverage[g] * class_rows.count(metric) / len(class_rows)
                                        for (s, g, label), class_rows in by_group.items() if label == truth)
            result[f"{truth}_{metric}_macro"] = per_class[truth]
        result[f"{metric}_macro"] = math.fsum(config.classes[k] * v for k, v in per_class.items())
    return result


def bytes_tree(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


class GenericScientificTests(unittest.TestCase):
    def test_registry_unlock_objectives_draws_bounds_decisions_and_sequential_steps(self):
        expected_flags = {
            "truvari-svmaker": [False, True],
            "three-frameworks": [False, True, True],
            "four-frameworks": [True, True, True, True],
        }
        expected_widths = {"truvari-svmaker": 20, "three-frameworks": 14, "four-frameworks": 19}
        for name, widths in CASES.items():
            with self.subTest(name=name):
                cfg = read_contract(EXAMPLES / name / "config.json")
                self.assertEqual([len(f.parameters) for f in cfg.frameworks], widths)
                self.assertEqual([f.synthetic_demonstration for f in cfg.frameworks], expected_flags[name])
                self.assertEqual(cfg.width, expected_widths[name])
                self.assertEqual(list(range(len(cfg.components))), [c.order for c in cfg.components.values()])
                if name == "four-frameworks":
                    self.assertEqual([c.id for c in cfg.frameworks[0].components],
                                     [f"SyntheticA.{i:04d}" for i in range(1, 5)])
                truth = Truth.read(cfg)
                adapters = load_adapters(cfg, truth)
                events = table(cfg.events)
                verdicts = {(r["component_id"], r["event_id"]): r["verdict"] for f in cfg.frameworks
                            for r in table(f.adapter["verdicts"])}
                masks = {cid: a.evaluate(cfg.components[cid]).mask for f in cfg.frameworks
                         for a in (adapters[f.name],) for cid in f.initial}
                caches = [list(x) for x in cfg.initial]
                observations = [truth.compose(k, masks) for k in product(*caches)]
                for step in range(1, 3):
                    acquired = Acquisition(cfg, caches, observations)
                    self.assertTrue(np.isfinite(acquired.y).all())
                    self.assertEqual(acquired.features(o["components"] for o in observations).shape, (len(observations), cfg.width))
                    front = pareto_front_2d(acquired.y, ref=acquired.ref)
                    coord_err_scale = compute_b4_coord_err_scale(front, acquired.ref, acquired.current_hv)
                    reference_draws, exact_draws = {}, {}
                    ref = acquired.score("b1", step, 0, 0, record_draws=reference_draws)
                    exact = acquired.score("b4_exact", step, 0, 0, record_draws=exact_draws)
                    self.assertEqual(ref["selected"], exact["selected"])
                    self.assertEqual(ref["raw_max"], exact["raw_max"])
                    self.assertEqual(ref["gate"], exact["gate"])
                    self.assertGreater(exact["diagnostics"]["pruned_candidates"], 0)
                    self.assertEqual(len(reference_draws), len(acquired.remaining))
                    self.assertEqual(reference_draws.keys(), exact_draws.keys())
                    for k, values in exact_draws.items():
                        self.assertTrue(values and all(v == reference_draws[k][0] for v in values))
                    for a, b in zip(ref["candidates"], exact["candidates"], strict=True):
                        self.assertEqual(a["component_id"], b["component_id"])
                        self.assertEqual(a["posterior_seed"], b["posterior_seed"])
                        self.assertEqual(a["unlocked_configurations"], b["unlocked_configurations"])
                        self.assertEqual(a["cost_prior_seconds"], b["cost_prior_seconds"])
                        if b["pruned"]:
                            self.assertIsNone(b["ehg"])
                            self.assertIsNone(b["selector_score_ehg_per_second"])
                            self.assertIsNotNone(b["upper_bound_ehg"])
                            self.assertIsNotNone(b["upper_bound_score_per_second"])
                            eps_raw = max(
                                1e-13 + 1e-11 * max(abs(acquired.current_hv), b["upper_bound_ehg"], 1e-30),
                                higham_staircase_guard(len(front), b["unlocked_configurations"], coord_err_scale),
                            )
                            self.assertLessEqual(a["ehg"] - b["upper_bound_ehg"], eps_raw)
                        else:
                            self.assertAlmostEqual(a["ehg"], b["ehg"], places=14)
                            self.assertIsNone(b["upper_bound_ehg"])
                    chosen = cfg.components[ref["selected"]]
                    before = set(product(*caches))
                    new = list(unlocked(cfg.frameworks, caches, chosen))
                    masks[chosen.id] = adapters[chosen.framework].evaluate(chosen).mask
                    f = next(i for i, value in enumerate(cfg.frameworks) if value.name == chosen.framework)
                    caches[f].append(chosen.id)
                    self.assertEqual(set(product(*caches)) - before, set(new))
                    self.assertEqual(len(new), acquired.unlock[chosen.framework])
                    observations.extend(truth.compose(k, masks) for k in new)
                    self.assertEqual(len({tuple(o["components"]) for o in observations}), len(observations))
                    for row in observations:
                        for key, expected in direct_objectives(cfg, events, verdicts, row["components"]).items():
                            self.assertAlmostEqual(row[key], expected, places=14)
                        self.assertAlmostEqual(sum(row[f"{k}_macro"] for k in "CDW"), 1)
                unknown = sum(1 << truth.ids[e["event_id"]] for e in events if e["truth"] == "UNKNOWN")
                flipped = {k: v ^ unknown for k, v in masks.items()}
                self.assertEqual(observations, [truth.compose(row["components"], flipped) for row in observations])

    def test_legacy_ca31_aggregation_equivalence(self):
        samples = {"HG002": 0.25, "HG00514": 0.25, "NA12878": 0.25, "NA19240": 0.25}
        coverages = {"20xA": 0.125, "20xB": 0.125, "25xA": 0.125, "25xB": 0.125, "40x": 0.25, "50x": 0.25}
        with TemporaryDirectory() as temp:
            root = Path(temp)
            events_rows = []
            idx = 0
            for s in samples:
                for g in coverages:
                    for truth_label in ("PRESENT", "ABSENCE", "UNKNOWN"):
                        for _ in range(2):
                            idx += 1
                            events_rows.append({"event_id": f"ev{idx:04d}", "sample": s, "coverage": g, "truth": truth_label})
            with (root / "truth.tsv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["event_id", "sample", "coverage", "truth"], delimiter="\t")
                writer.writeheader()
                writer.writerows(events_rows)
            frameworks = []
            verdicts_all = {}
            for fw_idx, (fw_name, n_params) in enumerate((("TV", 4), ("SVB", 4), ("EV", 2))):
                v_rows = []
                for c_idx in range(1, 3):
                    cid = f"{fw_name}X{c_idx:04d}"
                    for ev_pos, ev in enumerate(events_rows):
                        verdict = "DETECTED" if ((ev_pos + fw_idx + c_idx) % 3 != 0) else "MISSED"
                        v_rows.append({"component_id": cid, "event_id": ev["event_id"], "verdict": verdict})
                        verdicts_all[(cid, ev["event_id"])] = verdict
                with (root / f"{fw_name}.verdicts.tsv").open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=["component_id", "event_id", "verdict"], delimiter="\t")
                    writer.writeheader()
                    writer.writerows(v_rows)
                with (root / f"{fw_name}.work.tsv").open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=["component_id", "measured_work_seconds"], delimiter="\t")
                    writer.writeheader()
                    for c_idx in range(1, 3):
                        writer.writerow({"component_id": f"{fw_name}X{c_idx:04d}", "measured_work_seconds": 1.0})
                frameworks.append({
                    "name": fw_name,
                    "parameters": [{"name": f"p{j}", "type": "numeric", "values": [0.1, 0.9]} for j in range(n_params)],
                    "cost_prior_seconds": float(fw_idx + 1),
                    "initial_components": [f"{fw_name}X0001", f"{fw_name}X0002"] if fw_idx == 0 else [f"{fw_name}X0001"],
                    "adapter": {"kind": "precomputed", "verdicts": f"{fw_name}.verdicts.tsv", "work": f"{fw_name}.work.tsv"},
                    "components": [
                        {"id": f"{fw_name}X0001", "parameters": {f"p{j}": 0.1 for j in range(n_params)}},
                        {"id": f"{fw_name}X0002", "parameters": {f"p{j}": 0.9 for j in range(n_params)}},
                    ],
                })
            cfg_path = root / "config.json"
            cfg_path.write_text(json.dumps({
                "schema_version": 1, "events": "truth.tsv", "output": "results",
                "aggregation": {"samples": samples, "coverage": coverages, "classes": {"PRESENT": 0.5, "ABSENCE": 0.5}},
                "acquisition": {"strategy": "b4_exact", "reference": [1.0, 1.0], "seed": 0, "budget_seconds": 86400,
                                "low_gain_threshold": 0.01, "low_gain_patience": 3, "max_steps": 1},
                "frameworks": frameworks,
            }))
            cfg = read_contract(cfg_path)
            truth = Truth.read(cfg)
            adapters = load_adapters(cfg, truth)
            masks = {c.id: adapters[f.name].evaluate(c).mask for f in cfg.frameworks for c in f.components}
            triplet = ("TVX0001", "SVBX0002", "EVX0001")
            actual = truth.compose(triplet, masks)
            # Compute CA31 class-aware macro rates directly by sample x condition averages.
            ca31 = {}
            for state in ("PRESENT", "ABSENCE"):
                sample_means = {m: [] for m in "CDW"}
                for s in samples:
                    cond_totals = {m: 0.0 for m in "CDW"}
                    for g, w_g in coverages.items():
                        subset = [e for e in events_rows if e["sample"] == s and e["coverage"] == g and e["truth"] == state]
                        for m in "CDW":
                            cnt = 0
                            for e in subset:
                                det = sum(verdicts_all[(cid, e["event_id"])] == "DETECTED" for cid in triplet)
                                cat = "D" if 0 < det < 3 else ("C" if (det > 0) == (state == "PRESENT") else "W")
                                cnt += int(cat == m)
                            cond_totals[m] += w_g * (cnt / len(subset))
                    for m in "CDW":
                        sample_means[m].append(cond_totals[m])
                for m in "CDW":
                    ca31[f"{state}_{m}_macro"] = float(np.mean(sample_means[m]))
            for m in "CDW":
                ca31[f"{m}_macro"] = 0.5 * ca31[f"PRESENT_{m}_macro"] + 0.5 * ca31[f"ABSENCE_{m}_macro"]
                self.assertAlmostEqual(actual[f"{m}_macro"], ca31[f"{m}_macro"], places=15)
            for k, v in ca31.items():
                self.assertAlmostEqual(actual[k], v, places=15)

    def test_incompatible_historical_gp_state_rejected(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = read_contract(copy_case(root, "truvari-svmaker"))
            x20 = np.asarray([[float(i == 0), float(j)] + [0.0] * 18 for i in range(4) for j in range(1)], dtype=np.float64)
            y4 = np.asarray([[0.5, 0.3], [0.4, 0.35], [0.45, 0.25], [0.3, 0.4]], dtype=np.float64)
            state_path = root / "gp_state.pt"
            meta_path = root / "gp_state.meta.json"
            state_path.write_bytes(b"placeholder")
            meta_path.write_text(json.dumps({"model_key": {"feature_dim": 10, "training_n": 2601}}))
            with self.assertRaisesRegex(RuntimeError, "FROZEN_MODEL_KEY_MISMATCH"):
                fit_or_load_gp(x20, y4, frozen_state_path=state_path, frozen_meta_path=meta_path, num_threads=1)
            raw = json.loads(cfg.config.read_text())
            raw["frozen_gp_dir"] = str(root)
            cfg.config.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, "Invalid object fields"):
                read_contract(cfg.config)

    def test_exact_ties_at_reference_boundary_and_zero_hypervolume(self):
        import torch

        class Posterior:
            def __init__(self, x, value):
                self.x, self.value = x, value
                self.mean = torch.zeros((len(x), 2), dtype=torch.float64)
                self.mvn = SimpleNamespace(covariance_matrix=torch.eye(len(x)))

            def rsample(self, sample_shape):
                return -torch.tensor(self.value, dtype=torch.float64).expand((*sample_shape, len(self.x), 2))

        class FixedModel:
            def __init__(self, value):
                self.value = value

            def posterior(self, x):
                return Posterior(x, self.value)

        for name in CASES:
            with self.subTest(name=name):
                cfg = read_contract(EXAMPLES / name / "config.json")
                observations = [{"components": list(k), "D_macro": 0.9, "W_macro": 0.9} for k in product(*cfg.initial)]
                acquired = Acquisition(cfg, cfg.initial, observations, fit=False)
                for samples, zero in ((cfg.settings.reference, True), ((0.1, 0.1), False)):
                    acquired.model = FixedModel(samples)
                    ref = acquired.score("b1", 1, 0, 0)
                    b4 = acquired.score("b4_exact", 1, 0, 0)
                    self.assertEqual((ref["selected"], ref["raw_max"], ref["gate"]),
                                     (b4["selected"], b4["raw_max"], b4["gate"]))
                    self.assertEqual(ref["raw_max"], acquired.remaining[0].id)
                    if zero:
                        self.assertEqual(ref["selected"], acquired.remaining[0].id)
                acquired.current_hv = 0.0
                gate = acquired.stopping(0.0, 0, 0.0)
                self.assertIsNone(gate["relative_max_ehg"])
                self.assertFalse(gate["should_stop"])

    def test_deterministic_ties_stopping_boundaries_and_cost_work_separation(self):
        import torch

        class ConstantGainModel:
            def __init__(self, point):
                self.point = point

            def posterior(self, x):
                mean = torch.zeros((len(x), 2), dtype=torch.float64)
                mvn = SimpleNamespace(covariance_matrix=torch.eye(len(x)))

                class _Post:
                    def __init__(self, n, pt):
                        self.n, self.pt = n, pt
                        self.mean = mean
                        self.mvn = mvn

                    def rsample(self, sample_shape):
                        return -torch.tensor(self.pt, dtype=torch.float64).expand((*sample_shape, self.n, 2))

                return _Post(len(x), self.point)

        with TemporaryDirectory() as temp:
            path = copy_case(temp, "truvari-svmaker")
            data = json.loads(path.read_text())
            data["frameworks"][0]["cost_prior_seconds"] = 2.0
            data["frameworks"][1]["cost_prior_seconds"] = 2.0
            data["acquisition"]["low_gain_threshold"] = 0.01
            data["acquisition"]["low_gain_patience"] = 3
            data["acquisition"]["budget_seconds"] = 10.0
            path.write_text(json.dumps(data))
            cfg = read_contract(path)
            observations = [{"components": list(k), "D_macro": 0.62, "W_macro": 0.57} for k in product(*cfg.initial)]
            acquired = Acquisition(cfg, cfg.initial, observations, fit=False)
            # Current HV at ref [1.12, 1.07] is 0.5 * 0.5 = 0.25; threshold = 0.01 * 0.25 = 0.0025.
            self.assertAlmostEqual(acquired.current_hv, 0.25, places=15)
            # Pick point strictly better than [0.62, 0.57] giving tiny gain < 0.0025.
            acquired.model = ConstantGainModel((0.619, 0.57))
            ref_low = acquired.score("b1", 1, streak=2, work=4.0)
            b4_low = acquired.score("b4_exact", 1, streak=2, work=4.0)
            self.assertEqual((ref_low["selected"], ref_low["raw_max"], ref_low["gate"]),
                             (b4_low["selected"], b4_low["raw_max"], b4_low["gate"]))
            self.assertEqual(ref_low["gate"]["reason"], "LOW_EXPECTED_GAIN_PATIENCE_REACHED")
            self.assertEqual(ref_low["gate"]["new_streak"], 3)
            self.assertTrue(ref_low["gate"]["should_stop"])
            # Equal costs and equal EHG -> deterministic lowest candidate_order wins.
            self.assertEqual(ref_low["selected"], acquired.remaining[0].id)
            self.assertEqual(ref_low["raw_max"], acquired.remaining[0].id)
            # Point right above threshold (gain = 0.005 > 0.0025) resets streak and continues.
            acquired.model = ConstantGainModel((0.61, 0.57))
            ref_ok = acquired.score("b1", 1, streak=2, work=4.0)
            b4_ok = acquired.score("b4_exact", 1, streak=2, work=4.0)
            self.assertEqual((ref_ok["selected"], ref_ok["raw_max"], ref_ok["gate"]),
                             (b4_ok["selected"], b4_ok["raw_max"], b4_ok["gate"]))
            self.assertFalse(ref_ok["gate"]["should_stop"])
            self.assertEqual(ref_ok["gate"]["new_streak"], 0)
            # Verify work budget stop overrides EHG.
            budget_gate = acquired.stopping(ref_ok["raw_max_ehg"], 0, 10.0)
            self.assertEqual(budget_gate["reason"], "EXACT_WORK_BUDGET_REACHED")
            # Verify cost_prior_seconds vs measured_work_seconds vs unlocked_configurations are distinct.
            truth = Truth.read(cfg)
            adapters = load_adapters(cfg, truth)
            first_cand = b4_ok["candidates"][0]
            eval_rec = evaluation(adapters, cfg.components[first_cand["component_id"]])
            self.assertNotEqual(first_cand["cost_prior_seconds"], eval_rec["measured_work_seconds"])
            self.assertEqual(first_cand["unlocked_configurations"], 1)


class GenericContractTests(unittest.TestCase):
    def test_checkpoint_resume_and_corruption_each_fixture(self):
        for name in CASES:
            with self.subTest(name=name), TemporaryDirectory() as temp:
                path = copy_case(temp, name)
                cfg = read_contract(path)
                self.assertEqual(execute(cfg, step_limit=1)["steps"], 1)
                initial = bytes_tree(cfg.output)
                self.assertEqual(execute(cfg, resume=True)["steps"], 2)
                complete = bytes_tree(cfg.output)
                self.assertTrue(all(complete[k] == v for k, v in initial.items() if k != "latest.json"))
                self.assertGreater(json.loads(complete["latest.json"])["index"], json.loads(initial["latest.json"])["index"])
                self.assertEqual(execute(cfg, resume=True)["status"], "COMPLETE")
                self.assertEqual(bytes_tree(cfg.output), complete)
                # Non-resume execution on existing output directory must be rejected cleanly.
                with self.assertRaisesRegex(ValueError, "use resume"):
                    execute(read_contract(path), resume=False)
                self.assertEqual(bytes_tree(cfg.output), complete)
                # Cross-strategy resume rejected without modifying committed files.
                data = json.loads(path.read_text())
                edited = deepcopy(data)
                edited["acquisition"]["strategy"] = "b1"
                path.write_text(json.dumps(edited))
                with self.assertRaisesRegex(ValueError, "Incompatible"):
                    execute(read_contract(path), resume=True)
                self.assertEqual(bytes_tree(cfg.output), complete)
                path.write_text(json.dumps(data))
                # Corrupted record.json rejected without modifying committed files.
                record = cfg.output / "checkpoint-0001/record.json"
                saved_record = record.read_bytes()
                record.write_bytes(saved_record + b" ")
                corrupt = bytes_tree(cfg.output)
                with self.assertRaisesRegex(ValueError, "Corrupt"):
                    execute(read_contract(path), resume=True)
                self.assertEqual(bytes_tree(cfg.output), corrupt)
                record.write_bytes(saved_record)
                # Corrupted receipt.json (chained parent mismatch or tip mismatch) rejected cleanly.
                receipt_p = cfg.output / "checkpoint-0001/receipt.json"
                saved_receipt = receipt_p.read_bytes()
                receipt_p.write_bytes(saved_receipt + b" ")
                with self.assertRaisesRegex(ValueError, "Corrupt|Incompatible|tip digest"):
                    execute(read_contract(path), resume=True)
                receipt_p.write_bytes(saved_receipt)
                # Gap in checkpoint chain rejected.
                shutil.move(str(cfg.output / "checkpoint-0001"), str(cfg.output / "checkpoint-0099"))
                with self.assertRaisesRegex(ValueError, "sequence has a gap|Truncated"):
                    execute(read_contract(path), resume=True)
                shutil.move(str(cfg.output / "checkpoint-0099"), str(cfg.output / "checkpoint-0001"))
                # Truncated chain via tampered tip index rejected.
                tip_p = cfg.output / "latest.json"
                saved_tip = tip_p.read_bytes()
                tip_obj = json.loads(saved_tip)
                tip_obj["index"] = 9
                tip_p.write_bytes(canonical_json(tip_obj))
                with self.assertRaisesRegex(ValueError, "Truncated|inconsistent"):
                    execute(read_contract(path), resume=True)
                tip_p.write_bytes(saved_tip)
                # Missing tip rejected when checkpoints exist.
                tip_p.unlink()
                with self.assertRaisesRegex(ValueError, "Missing generic checkpoint tip"):
                    execute(read_contract(path), resume=True)
                tip_p.write_bytes(saved_tip)
                self.assertEqual(execute(read_contract(path), resume=True)["status"], "COMPLETE")

    def test_cli_exit_codes_on_valid_and_failing_runs(self):
        with TemporaryDirectory() as temp:
            path = copy_case(temp, "truvari-svmaker")
            ok = subprocess.run([sys.executable, "-B", str(ROOT / "bin/run_generic.py"), "--config", str(path),
                                 "--validate-only"], capture_output=True, text=True, timeout=60)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual(json.loads(ok.stdout)["status"], "VALID")
            path.write_text("{invalid json")
            bad = subprocess.run([sys.executable, "-B", str(ROOT / "bin/run_generic.py"), "--config", str(path)],
                                 capture_output=True, text=True, timeout=60)
            self.assertEqual(bad.returncode, 2)
            self.assertIn("GENERIC_WORKFLOW_ERROR", bad.stderr)

    def test_malformed_tsv_quotes_and_oversize_cells_exit_cleanly(self):
        with TemporaryDirectory() as temp:
            path = copy_case(temp, "truvari-svmaker")
            truth_path = path.parent / "truth.tsv"
            original_truth = truth_path.read_text()
            for broken in (
                'event_id\tsample\tcoverage\ttruth\n"unclosed\tSampleA\t20x\tPRESENT\n',
                f"event_id\tsample\tcoverage\ttruth\n{'x' * 200000}\tSampleA\t20x\tPRESENT\n",
            ):
                truth_path.write_text(broken)
                res = subprocess.run([sys.executable, "-B", str(ROOT / "bin/run_generic.py"), "--config", str(path), "--validate-only"],
                                     capture_output=True, text=True, timeout=60)
                self.assertEqual(res.returncode, 2, res.stderr)
                self.assertIn("GENERIC_WORKFLOW_ERROR", res.stderr)
            truth_path.write_text(original_truth)

    def test_invalid_schema_and_verdicts_each_fixture(self):
        mutations = [
            lambda x: x["acquisition"].update({"reference": [0, 1]}),
            lambda x: x["aggregation"]["classes"].update({"ABSENCE": .2}),
            lambda x: x["frameworks"][0].update({"cost_prior_seconds": -1}),
            lambda x: x["frameworks"][0].update({"cost_prior_seconds": True}),
            lambda x: x["frameworks"][0]["parameters"][0]["values"].append(x["frameworks"][0]["parameters"][0]["values"][0]),
            lambda x: x["frameworks"][0].update({"initial_components": ["undefined"]}),
            lambda x: x["frameworks"][0].update({"adapter": {"kind": "executable", "executable": "truth.tsv", "sha256": "0" * 64}}),
            lambda x: x["frameworks"][1].update({"name": x["frameworks"][0]["name"]}),
            lambda x: x["frameworks"][0].update({"synthetic_demonstration": "yes"}),
            lambda x: x.update({"output": "."}),
        ]
        for name in CASES:
            with self.subTest(name=name), TemporaryDirectory() as temp:
                path = copy_case(temp, name)
                data = json.loads(path.read_text())
                for mutation in mutations:
                    changed = deepcopy(data)
                    mutation(changed)
                    path.write_text(json.dumps(changed))
                    with self.assertRaises(ValueError):
                        read_contract(path)
                # Non-finite JSON constant rejected.
                path.write_text(json.dumps(data).replace('"budget_seconds": 500', '"budget_seconds": NaN'))
                with self.assertRaisesRegex(ValueError, "Non-finite"):
                    read_contract(path)
                # Duplicate JSON key rejected.
                path.write_text(json.dumps(data).replace('"schema_version": 1', '"schema_version": 1, "schema_version": 1'))
                with self.assertRaisesRegex(ValueError, "Duplicate"):
                    read_contract(path)
                # Float64 feature collision rejected.
                colliding = deepcopy(data)
                fw_i, param_i = next(
                    (fi, pi) for fi, fw in enumerate(colliding["frameworks"])
                    for pi, p in enumerate(fw["parameters"]) if p["type"] == "numeric"
                )
                colliding["frameworks"][fw_i]["parameters"][param_i]["values"] = [-1e16, 0.0, 0.5, 1.0]
                path.write_text(json.dumps(colliding))
                with self.assertRaisesRegex(ValueError, "Float64 feature collision"):
                    read_contract(path)
                # Symlink output directory rejected.
                sym_out = Path(temp) / "sym_out"
                sym_out.symlink_to(Path(temp) / "real_out")
                sym_cfg = deepcopy(data)
                sym_cfg["output"] = "../sym_out"
                path.write_text(json.dumps(sym_cfg))
                with self.assertRaisesRegex(ValueError, "symlink"):
                    read_contract(path)
                # Valid config check and verdict errors.
                path.write_text(json.dumps(data))
                cfg = read_contract(path)
                self.assertEqual(execute(cfg, validate_only=True)["status"], "VALID")
                self.assertFalse(cfg.output.exists())
                entry = cfg.frameworks[0].adapter["verdicts"]
                lines = entry.read_text().splitlines()
                for malformed in (lines[:-1], lines + [lines[-1]], lines[:1] + [lines[1].rsplit("\t", 1)[0] + "\tINVALID"] + lines[2:]):
                    entry.write_text("\n".join(malformed) + "\n")
                    with self.assertRaises(ValueError):
                        execute(cfg, validate_only=True)
                    self.assertFalse(cfg.output.exists())

    def test_executable_adapter_trust_and_json_contract(self):
        with TemporaryDirectory() as temp:
            path = copy_case(temp, "truvari-svmaker")
            program = path.parent / "synthetic_adapter.py"

            def install(body):
                program.write_text(body)
                program.chmod(0o700)
                data = json.loads(path.read_text())
                data["frameworks"][1]["adapter"] = {
                    "kind": "executable",
                    "executable": program.name,
                    "sha256": hashlib.sha256(program.read_bytes()).hexdigest(),
                    "timeout_seconds": 1,
                }
                path.write_text(json.dumps(data))
                return read_contract(path, trust_executables=True)

            valid_body = (
                "#!/usr/bin/env python3\n"
                "import csv,json,sys\n"
                "r=json.load(sys.stdin)\n"
                "assert r['framework']=='SVMaker' and len(r['parameters'])==10\n"
                "with open(r['truth_tsv']) as f: events=list(csv.DictReader(f, delimiter='\\t'))\n"
                "print(json.dumps(dict(schema_version=1,component_id=r['component_id'],"
                "verdicts={e['event_id']:'MISSED' for e in events},measured_work_seconds=2,provenance={'synthetic':True})))\n"
            )
            install(valid_body)
            with self.assertRaisesRegex(ValueError, "requires explicit"):
                read_contract(path)
            cfg = read_contract(path, trust_executables=True)
            truth = Truth.read(cfg)
            adapters = load_adapters(cfg, truth)
            component = cfg.frameworks[1].components[0]
            result = evaluation(adapters, component)
            self.assertEqual((result["mask"], result["measured_work_seconds"]), ("0x0", 2))
            program.write_text("# changed\n")
            with self.assertRaisesRegex(ValueError, "changed"):
                evaluation(adapters, component)
            # Nonzero exit, timeout, wrong component_id, and missing event rejection.
            for bad_body, regex in (
                ("#!/usr/bin/env python3\nimport sys\nsys.exit(3)\n", "CalledProcessError"),
                ("#!/usr/bin/env python3\nimport time\ntime.sleep(3)\n", "TimeoutExpired"),
                ("#!/usr/bin/env python3\nimport json\nprint(json.dumps(dict(schema_version=1,component_id='WRONG',"
                 "verdicts={},measured_work_seconds=1,provenance={'a':1})))\n", "wrong component identity"),
                ("#!/usr/bin/env python3\nimport json,sys\nr=json.load(sys.stdin)\n"
                 "print(json.dumps(dict(schema_version=1,component_id=r['component_id'],"
                 "verdicts={},measured_work_seconds=1,provenance={'a':1})))\n", "verdict event IDs"),
            ):
                bad_cfg = install(bad_body)
                bad_adapters = load_adapters(bad_cfg, Truth.read(bad_cfg))
                with self.assertRaisesRegex(ValueError, regex):
                    evaluation(bad_adapters, bad_cfg.frameworks[1].components[0])


if __name__ == "__main__":
    unittest.main()
