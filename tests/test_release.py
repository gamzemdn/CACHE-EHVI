from __future__ import annotations

import gzip
import importlib.util
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from experimental.cache_ehvi_exp.b4_pruning import B4PrunedSelector
from lib.cache_ehvi.b4_adapter import adapt_scores, score_b4_exact
from lib.cache_ehvi.checkpoint import freeze_iteration, read_tsv_auto, sha256_file
from lib.cache_ehvi.composition import METRIC_COLS, ComponentBitsetEngine, read_observed_tsv, select_operating_points
from lib.cache_ehvi.optimizer import (
    FRAMEWORK_COST, OBSERVED_TRIPLET_COLUMNS, array_sha256, fit_or_load_gp, remaining_registry,
    score_all_candidates,
)
from lib.cache_ehvi.release_contract import (
    checkpoint_record, checkpoint_strategy, digest_manifest, validate_scoring_state,
)
from lib.cache_ehvi.synthetic import SyntheticFeatureEncoder, load_synthetic_registry

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_smoke_inputs", ROOT / "bin/make_smoke_inputs.py")
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)

LEGACY_COLUMNS = {
    "W_macro": "Q_macro",
    "PRESENT_W_macro": "PRESENT_Q_macro",
    "ABSENCE_W_macro": "ABSENCE_Q_macro",
    "weighted_W_total": "weighted_Q_total",
}


class WrongConsensusNotationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "observed"
        self.fixture = ROOT / "tests/fixtures/observed.tsv"
        self.observed = read_observed_tsv(self.fixture, OBSERVED_TRIPLET_COLUMNS)

    def test_legacy_canonical_and_mixed_preserve_objective_array(self):
        for columns in (LEGACY_COLUMNS, {"W_macro": "Q_macro", "weighted_W_total": "weighted_Q_total"}):
            with self.subTest(aliases=columns):
                header, rows = self.fixture.read_bytes().split(b"\n", 1)
                old = "\t".join(columns.get(col, col) for col in header.decode().split("\t"))
                raw = gzip.compress(old.encode() + b"\n" + rows)
                self.path.write_bytes(raw)
                actual = read_observed_tsv(self.path, OBSERVED_TRIPLET_COLUMNS)
                pd.testing.assert_frame_equal(actual, self.observed, check_exact=True)
                expected_y = self.observed[["D_macro", "W_macro"]].to_numpy()
                self.assertEqual(array_sha256(actual[["D_macro", "W_macro"]].to_numpy()), array_sha256(expected_y))
                self.assertEqual(self.path.read_bytes(), raw)

    def test_equal_aliases_are_consumed_and_conflicts_rejected(self):
        for canonical, legacy in LEGACY_COLUMNS.items():
            with self.subTest(alias=legacy):
                frame = self.observed.assign(**{legacy: self.observed[canonical]})
                frame.to_csv(self.path, sep="\t", index=False, float_format="%.17g")
                actual = read_observed_tsv(self.path, OBSERVED_TRIPLET_COLUMNS)
                pd.testing.assert_frame_equal(actual, self.observed, check_exact=True)
                frame.loc[0, legacy] += 0.01
                frame.to_csv(self.path, sep="\t", index=False, float_format="%.17g")
                with self.assertRaisesRegex(ValueError, f"CONFLICTING_OBJECTIVE_ALIASES: {legacy}"):
                    read_observed_tsv(self.path, OBSERVED_TRIPLET_COLUMNS)

    def test_duplicate_and_missing_headers_are_rejected(self):
        for name in ("W_macro", "triplet"):
            with self.subTest(column=name):
                frame = pd.concat([self.observed, self.observed[[name]]], axis=1)
                frame.to_csv(self.path, sep="\t", index=False)
                with self.assertRaisesRegex(ValueError, "DUPLICATE_OBSERVED_HEADER"):
                    read_observed_tsv(self.path, OBSERVED_TRIPLET_COLUMNS)
                self.observed.drop(columns=name).to_csv(self.path, sep="\t", index=False)
                with self.assertRaisesRegex(ValueError, f"MISSING_OBJECTIVE_FIELDS: {name}"):
                    read_observed_tsv(self.path, OBSERVED_TRIPLET_COLUMNS)

    def test_missing_values_and_nonfinite_metrics_are_rejected(self):
        for canonical in ("PRESENT_W_macro", "ABSENCE_W_macro", "weighted_W_total"):
            for name in (canonical, LEGACY_COLUMNS[canonical]):
                with self.subTest(column=name):
                    frame = self.observed.rename(columns={canonical: name})
                    frame.loc[0, name] = np.nan
                    frame.to_csv(self.path, sep="\t", index=False)
                    with self.assertRaisesRegex(ValueError, f"MISSING_OBSERVED_VALUES: {canonical}"):
                        read_observed_tsv(self.path, OBSERVED_TRIPLET_COLUMNS)
                    frame.loc[0, name] = np.inf
                    frame.to_csv(self.path, sep="\t", index=False)
                    with self.assertRaisesRegex(ValueError, "OBSERVED_NONFINITE"):
                        read_observed_tsv(self.path, OBSERVED_TRIPLET_COLUMNS)

    def test_composer_and_operating_point_keys_are_canonical(self):
        metrics = {LEGACY_COLUMNS.get(name, name): 1.0 for name in METRIC_COLS}

        def compose(*args, **kwargs):
            return metrics

        engine = ComponentBitsetEngine({}, {}, {}, {}, compose)
        row = engine.compose_triplet("TV", "SVB", "EV")
        self.assertEqual(row, dict.fromkeys(METRIC_COLS, 1.0))
        metrics["W_macro"] = 0.5
        with self.assertRaisesRegex(ValueError, "CONFLICTING_OBJECTIVE_ALIASES: Q_macro"):
            engine.compose_triplet("TV", "SVB", "EV")
        del metrics["W_macro"]
        metrics["PRESENT_Q_macro"] = float("nan")
        with self.assertRaisesRegex(ValueError, "INVALID_COMPOSED_METRIC: PRESENT_W_macro"):
            engine.compose_triplet("TV", "SVB", "EV")
        legacy = self.observed.rename(columns=LEGACY_COLUMNS)
        baseline = self.observed["triplet"].iloc[0]
        self.assertEqual(select_operating_points(legacy, baseline), select_operating_points(self.observed, baseline))


class ReleaseCheckpointTests(unittest.TestCase):
    def test_legacy_state_is_b1_only(self):
        self.assertIsNone(checkpoint_strategy({}, "b1"))
        with self.assertRaisesRegex(ValueError, "ACQUISITION_STRATEGY_MISMATCH"):
            checkpoint_strategy({}, "b4_exact")

    def test_versioned_state_is_bound_to_method_version_and_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            observed = Path(directory) / "observed"
            observed.write_text("fixture")
            contract = {"mode": "synthetic"}
            state = dict(status="RUNNING", next_iteration=1, cumulative_exact_work_seconds=1)
            state["acquisition_checkpoint"] = checkpoint_record("b4_exact", sha256_file(observed), contract)
            self.assertEqual(validate_scoring_state(state, observed, "b4_exact", contract, 86400), sha256_file(observed))
            with self.assertRaisesRegex(ValueError, "CHECKPOINT_INPUT_CONTRACT_MISMATCH"):
                validate_scoring_state(state, observed, "b4_exact", {}, 86400)
            with self.assertRaisesRegex(ValueError, "ACQUISITION_STRATEGY_MISMATCH"):
                checkpoint_strategy(state, "b1")
            observed.write_text("changed")
            with self.assertRaisesRegex(ValueError, "CHECKPOINT_OBSERVED_DIGEST_MISMATCH"):
                validate_scoring_state(state, observed, "b4_exact", contract, 86400)
            state["acquisition_checkpoint"]["schema_version"] = 9
            with self.assertRaisesRegex(ValueError, "UNSUPPORTED_ACQUISITION_CHECKPOINT"):
                checkpoint_strategy(state, "b4_exact")

    def test_manifest_rejects_tamper_omission_and_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "raw"
            source.write_text("proof")
            freeze = freeze_iteration(root, [source])
            manifest = freeze / "SHA256.tsv"
            expected = sha256_file(manifest)
            self.assertEqual(digest_manifest(freeze, expected), {"raw": sha256_file(source)})
            saved = manifest.read_text()
            manifest.write_text("file\tsha256\n")
            with self.assertRaisesRegex(ValueError, "FROZEN_MANIFEST_DIGEST_MISMATCH"):
                digest_manifest(freeze, expected)
            manifest.write_text(saved)
            copy = freeze / "raw"
            copy.write_text("altered")
            with self.assertRaisesRegex(ValueError, "COMMITTED_FREEZE_CHECKSUM_MISMATCH"):
                digest_manifest(freeze, expected)
            copy.unlink()
            copy.symlink_to(source)
            with self.assertRaisesRegex(ValueError, "INVALID_FROZEN_ARTIFACT"):
                digest_manifest(freeze, expected)


class ExactAdapterTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        fixture.create_fixture(self.root / "inputs", "b4_exact")
        self.observed = read_observed_tsv(self.root / "inputs/observed.tsv", OBSERVED_TRIPLET_COLUMNS)
        self.registry = load_synthetic_registry(self.root / "inputs/registry.tsv")
        self.encoder = SyntheticFeatureEncoder(self.registry)
        self.remaining = remaining_registry(self.registry, self.observed)

    def results_with_identical_model(self):
        x = self.encoder.build_training_X(self.observed)
        y = self.observed[["D_macro", "W_macro"]].to_numpy()
        model, _, xhash, yhash = fit_or_load_gp(x, y, num_threads=1)
        fingerprints = defaultdict(list)
        current = ["b1"]
        base_posterior = model.posterior

        class TappedPosterior:
            def __init__(self, posterior, key):
                self.posterior = posterior
                self.key = key
            def __getattr__(self, name):
                return getattr(self.posterior, name)
            def rsample(self, sample_shape):
                samples = self.posterior.rsample(sample_shape)
                fingerprints[(current[0], self.key)].append(array_sha256(samples.detach().numpy()))
                return samples

        def posterior(values):
            return TappedPosterior(base_posterior(values), array_sha256(values.detach().numpy()))

        with patch.object(model, "posterior", posterior):
            with patch("lib.cache_ehvi.optimizer.fit_or_load_gp", return_value=(model, 0.0, xhash, yhash)):
                b1 = score_all_candidates(self.observed, self.registry, self.encoder, 1, self.root / "b1")
            current[0] = "b4"
            b4dir = self.root / "b4"
            b4dir.mkdir()
            with patch("lib.cache_ehvi.b4_adapter.fit_or_load_gp", return_value=(model, 0.0, xhash, yhash)):
                b4 = score_b4_exact(self.observed, self.remaining, self.encoder, 1, b4dir, 1)
        return b1, b4, fingerprints

    def test_draws_decisions_and_bounded_rows(self):
        b1, b4, fingerprints = self.results_with_identical_model()
        for a, b in zip(b1[1:3], b4[1:3]):
            self.assertEqual(a["component_id"], b["component_id"])
            self.assertLessEqual(abs(a["expected_hv_gain"] - b["expected_hv_gain"]), 1e-15)
        b1_draws = {key: draws for (method, key), draws in fingerprints.items() if method == "b1"}
        b4_draws = {key: draws for (method, key), draws in fingerprints.items() if method == "b4"}
        self.assertEqual(set(b1_draws), set(b4_draws))
        self.assertEqual(len(b1_draws), len(self.remaining))
        self.assertEqual(sum(len(v)-1 for v in b4_draws.values()), b4[3]["diagnostics"]["finalists_verified"])
        for key, draws in b4_draws.items():
            self.assertEqual(set(draws), set(b1_draws[key]))
        self.assertNotEqual(b4[1]["component_id"], b4[2]["component_id"])
        audit = read_tsv_auto(self.root / "b4/b4_candidate_audit.tsv.gz", float_precision="round_trip")
        bounded = audit[audit["pruned"]]
        self.assertGreater(len(bounded), 0)
        self.assertTrue(bounded["expected_hv_gain"].isna().all())
        self.assertTrue(bounded["selector_score_ehg_per_second"].isna().all())
        self.assertTrue(np.isfinite(bounded["upper_bound_ehg"]).all())
        self.assertTrue(audit[~audit["pruned"]]["upper_bound_ehg"].isna().all())
        self.assertFalse((self.root / "b4/all_candidate_scores.tsv.gz").exists())
        self.assertTrue((self.root / "b1/candidate_scores.partial.tsv").exists())

    def test_adapter_rejects_pruned_row_claiming_exact_ehg(self):
        model, *_ = fit_or_load_gp(
            self.encoder.build_training_X(self.observed),
            self.observed[["D_macro", "W_macro"]].to_numpy(), num_threads=1,
        )
        _, cache = self.encoder.canonical_component_cache(self.observed)
        selector = B4PrunedSelector()
        unlock = dict.fromkeys(FRAMEWORK_COST, 4)
        decision, rows = selector.select(
            model, self.observed[["D_macro", "W_macro"]].to_numpy(), self.remaining,
            lambda cid, fw: self.encoder.candidate_X(cid, fw, cached_vecs=cache), unlock, 1,
        )
        rows.loc[rows["pruned"], "expected_hv_gain"] = rows.loc[rows["pruned"], "upper_bound_ehg"]
        self.assertTrue(rows["pruned"].any())
        with self.assertRaisesRegex(ValueError, "B4_SCORE_AND_BOUND_CONTRACT"):
            adapt_scores(rows, decision, self.remaining, unlock, 1)


if __name__ == "__main__":
    unittest.main()
