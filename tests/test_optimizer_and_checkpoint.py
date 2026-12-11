"""Unit tests for import-safe composition, optimizer parity helpers, and atomic checkpoints."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.cache_ehvi.checkpoint import (
    atomic_json,
    freeze_iteration,
    reconcile_uncommitted_scan_state,
    recover_partial_scores,
    two_phase_commit_iteration,
)
from lib.cache_ehvi.composition import (
    FIXED_REF,
    hypervolume_2d_min,
    pareto_mask_2d,
)
from lib.cache_ehvi.optimizer import (
    FRAMEWORK_COST,
    evaluate_stopping_rules,
    rank_acquisition_scores,
)


class CompositionAndParetoTests(unittest.TestCase):
    def test_pareto_preserves_exact_duplicates_and_strict_dominance(self) -> None:
        pts = np.array(
            [
                [0.01, 0.40],
                [0.01, 0.40],  # identical nondominated duplicate
                [0.02, 0.35],
                [0.02, 0.38],  # dominated by [0.02, 0.35]
                [0.03, 0.36],  # dominated by [0.02, 0.35]
            ],
            dtype=np.float64,
        )
        mask = pareto_mask_2d(pts)
        self.assertEqual(mask.tolist(), [True, True, True, False, False])

    def test_hypervolume_exact_geometry(self) -> None:
        ref = np.array([1.0, 1.0], dtype=np.float64)
        pts = np.array([[0.2, 0.8], [0.5, 0.3], [1.2, 0.1]], dtype=np.float64)
        # (1-0.2)*(1-0.8) + (1-0.5)*(0.8-0.3) = 0.8*0.2 + 0.5*0.5 = 0.16 + 0.25 = 0.41
        self.assertAlmostEqual(hypervolume_2d_min(pts, ref=ref), 0.41, places=12)


class OptimizerEncoderAndStoppingTests(unittest.TestCase):
    def test_deterministic_tie_breaking_and_stopping_rules(self) -> None:
        df = pd.DataFrame(
            [
                {"component_id": "EVX002", "framework": "EV", "candidate_order": 5, "expected_hv_gain": 1e-4, "selector_score_ehg_per_second": 1e-6},
                {"component_id": "EVX001", "framework": "EV", "candidate_order": 2, "expected_hv_gain": 1e-4, "selector_score_ehg_per_second": 1e-6},
            ]
        )
        raw_max, selected = rank_acquisition_scores(df)
        self.assertEqual(raw_max["component_id"], "EVX001")
        self.assertEqual(selected["component_id"], "EVX001")

        s1 = evaluate_stopping_rules(1e-7, 1e-4, prior_low_gain_streak=2, cumulative_exact_work_seconds=100.0, remaining_candidates_n=10)
        self.assertTrue(s1["should_stop"])
        self.assertEqual(s1["reason"], "LOW_EXPECTED_GAIN_PATIENCE_REACHED")

        s2 = evaluate_stopping_rules(1e-4, 1e-4, prior_low_gain_streak=2, cumulative_exact_work_seconds=90000.0, remaining_candidates_n=10)
        self.assertTrue(s2["should_stop"])
        self.assertEqual(s2["reason"], "EXACT_WORK_BUDGET_REACHED")


class CheckpointRecoveryTests(unittest.TestCase):
    def test_uncommitted_streak_partial_and_commit_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            idir = root / "iteration_002"
            acq = idir / "acquisition"
            acq.mkdir(parents=True)
            state_file = root / "master_state.json"

            state = {"last_committed_iteration": 1, "next_iteration": 2, "low_gain_streak": 3}
            atomic_json(state, state_file)
            atomic_json({"prior_low_gain_streak": 1, "low_gain_streak_after_scan": 3}, acq / "proposal_and_stopping_scan.json")
            repaired = reconcile_uncommitted_scan_state(state, idir, state_file)
            self.assertEqual(repaired["low_gain_streak"], 1)

            rem = pd.DataFrame([{"component_id": "EVX001", "framework": "EV", "candidate_order": 0}])
            sig = {"iteration": 2, "candidate_n": 1}
            p_meta = acq / "candidate_scores.partial.meta.json"
            p_tsv = acq / "candidate_scores.partial.tsv"
            atomic_json(sig, p_meta)
            p_tsv.write_text(
                "component_id\tframework\tcandidate_order\tunlocked_triplet_n\tscore_seed\tmc_samples\texpected_hv_gain\tpredicted_component_cost_seconds\tselector_score_ehg_per_second\n"
                f"EVX001\tEV\t0\t10\t1000\t32\t0.001\t{FRAMEWORK_COST['EV']}\t{0.001 / FRAMEWORK_COST['EV']}\n"
                "BROKEN_ROW\tEV\t1"
            )
            recs, done, diag = recover_partial_scores(
                p_tsv, p_meta, sig, rem, {"EV": 10}, 1, FRAMEWORK_COST
            )
            self.assertEqual(done, {"EVX001"})
            self.assertEqual(diag["dropped_incomplete"], 1)
            self.assertEqual(len(recs), 1)

            art = idir / "out.txt"
            art.write_text("ok")
            freeze = freeze_iteration(idir, [art])
            self.assertTrue((freeze / "SHA256.tsv").is_file())
            after = {"last_committed_iteration": 2, "next_iteration": 3}
            two_phase_commit_iteration(idir, state_file, {"status": "COMMITTED", "state_after_commit": after}, after)
            with self.assertRaises(RuntimeError):
                freeze_iteration(idir, [art])


if __name__ == "__main__":
    unittest.main()
