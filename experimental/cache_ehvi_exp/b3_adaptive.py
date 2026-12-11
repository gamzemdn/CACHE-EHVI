"""B3 Adaptive Single/Pairwise CACHE-EHVI acquisition selector.

Switches between single-component (B1) and cross-framework pairwise bundle (B2)
selection by evaluating a deterministic margin condition over every feasible
cross-framework candidate pair, eliminating argmax-B* circularity, wall-clock
nondeterminism, and alpha_B1 == 0 noise triggers.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from .b1_reference import AcquisitionDecision
from .b2_pairwise import B2PairwiseSelector
from lib.cache_ehvi.composition import FIXED_REF
from lib.cache_ehvi.optimizer import ACQUISITION_SEED, FRAMEWORK_COST, MC_SAMPLES


class B3AdaptiveSelector:
    """Adaptive controller balancing B1 efficiency against B2 cross-framework synergy."""

    def __init__(
        self,
        framework_cost: dict[str, float] | None = None,
        ref: np.ndarray = FIXED_REF,
        mc_samples: int = MC_SAMPLES,
        acquisition_seed: int = ACQUISITION_SEED,
        candidate_mode: str = "synergy_probe",
        eta0: float = 0.05,
        beta_stag: float = 0.35,
        beta_bud: float = 0.25,
        beta_unc: float = 0.15,
        beta_ovh: float = 0.50,
        eps_abs: float = 1e-15,
        eps_rel: float = 1e-6,
        top_single_k: int = 8,
        top_slice_k: int = 16,
    ) -> None:
        self.framework_cost = dict(framework_cost or FRAMEWORK_COST)
        self.eta0 = float(eta0)
        self.beta_stag = float(beta_stag)
        self.beta_bud = float(beta_bud)
        self.beta_unc = float(beta_unc)
        self.beta_ovh = float(beta_ovh)
        self.eps_abs = float(eps_abs)
        self.eps_rel = float(eps_rel)
        self._b2 = B2PairwiseSelector(
            framework_cost=self.framework_cost,
            ref=ref,
            mc_samples=mc_samples,
            acquisition_seed=acquisition_seed,
            candidate_mode=candidate_mode,
            top_single_k=top_single_k,
            top_slice_k=top_slice_k,
            include_same_framework_pairs=False,
        )

    def select(
        self,
        model: Any,
        observed_Y: np.ndarray,
        remaining: pd.DataFrame,
        candidate_x_fn: Any,
        component_vec_fn: Any,
        cached_vecs: dict[str, list[np.ndarray]],
        unlock_expected: dict[str, int],
        iteration: int,
        stagnation_streak: int = 0,
        remaining_budget_seconds: float | None = None,
        baseline_sigma_ref: float | None = None,
        precomputed_single_df: pd.DataFrame | None = None,
    ) -> tuple[AcquisitionDecision, pd.DataFrame, pd.DataFrame]:
        import torch

        t0 = time.time()
        b2_decision, single_df, pair_df = self._b2.select(
            model=model,
            observed_Y=observed_Y,
            remaining=remaining,
            candidate_x_fn=candidate_x_fn,
            component_vec_fn=component_vec_fn,
            cached_vecs=cached_vecs,
            unlock_expected=unlock_expected,
            iteration=iteration,
            remaining_budget_seconds=remaining_budget_seconds,
            precomputed_single_df=precomputed_single_df,
        )

        best_single = single_df.sort_values(
            ["selector_score_ehg_per_second", "expected_hv_gain", "candidate_order"],
            ascending=[False, False, True],
            kind="mergesort",
        ).iloc[0]
        raw_max_row = single_df.sort_values(
            ["expected_hv_gain", "candidate_order"],
            ascending=[False, True],
            kind="mergesort",
        ).iloc[0]
        alpha_b1 = float(best_single["selector_score_ehg_per_second"])

        if pair_df.empty:
            decision = AcquisitionDecision(
                strategy="B3_ADAPTIVE",
                selected_components=(str(best_single["component_id"]),),
                selected_frameworks=(str(best_single["framework"]),),
                expected_hv_gain=float(best_single["expected_hv_gain"]),
                predicted_cost_seconds=float(best_single["predicted_component_cost_seconds"]),
                selector_score_ehg_per_second=alpha_b1,
                raw_max_component_id=str(raw_max_row["component_id"]),
                raw_max_ehg=float(raw_max_row["expected_hv_gain"]),
                unlocked_triplet_n=int(best_single["unlocked_triplet_n"]),
                candidates_evaluated=b2_decision.candidates_evaluated,
                hv_evaluations=b2_decision.hv_evaluations,
                cholesky_calls=b2_decision.cholesky_calls,
                acquisition_seconds=float(time.time() - t0),
                decision_mode="single",
                diagnostics={"eta_t": float("inf"), "reason": "no_feasible_cross_framework_pair"},
            )
            return decision, single_df, pair_df

        # Score EVERY feasible pair with its own deterministic eta_t(B)
        stag_factor = float(np.exp(-self.beta_stag * min(max(int(stagnation_streak), 0), 5)))
        n_single_avg = max(1.0, float(single_df["unlocked_triplet_n"].mean()))

        slice_batches = []
        feas_rows = []
        for row in pair_df.to_dict("records"):
            pair_cost = float(row["predicted_cost_seconds"])
            if remaining_budget_seconds is not None and pair_cost > float(remaining_budget_seconds) + 1e-9:
                continue
            fw1, cid1 = str(row["framework_1"]), str(row["component_1"])
            fw2, cid2 = str(row["framework_2"]), str(row["component_2"])
            v1 = np.asarray(component_vec_fn(cid1, fw1), dtype=np.float64)
            v2 = np.asarray(component_vec_fn(cid2, fw2), dtype=np.float64)
            sx = self._b2._interaction_slice_x(fw1, v1, fw2, v2, cached_vecs)
            slice_batches.append(sx)
            feas_rows.append(row)

        if not feas_rows:
            decision = AcquisitionDecision(
                strategy="B3_ADAPTIVE",
                selected_components=(str(best_single["component_id"]),),
                selected_frameworks=(str(best_single["framework"]),),
                expected_hv_gain=float(best_single["expected_hv_gain"]),
                predicted_cost_seconds=float(best_single["predicted_component_cost_seconds"]),
                selector_score_ehg_per_second=alpha_b1,
                raw_max_component_id=str(raw_max_row["component_id"]),
                raw_max_ehg=float(raw_max_row["expected_hv_gain"]),
                unlocked_triplet_n=int(best_single["unlocked_triplet_n"]),
                candidates_evaluated=b2_decision.candidates_evaluated,
                hv_evaluations=b2_decision.hv_evaluations,
                cholesky_calls=b2_decision.cholesky_calls,
                acquisition_seconds=float(time.time() - t0),
                decision_mode="single",
                diagnostics={"eta_t": float("inf"), "reason": "no_budget_feasible_pair"},
            )
            return decision, single_df, pair_df

        all_sx = np.vstack(slice_batches)
        sd_chunks = []
        chunk_size = 512
        with torch.no_grad():
            for start in range(0, len(all_sx), chunk_size):
                xt = torch.tensor(all_sx[start : start + chunk_size], dtype=torch.double, device="cpu")
                post = model.posterior(xt)
                sd_chunks.append(np.sqrt(np.maximum(post.variance.detach().cpu().numpy(), 1e-18)))
        all_sd = np.vstack(sd_chunks)

        evaluated_pairs = []
        offset = 0
        for row, sx in zip(feas_rows, slice_batches):
            n_s = len(sx)
            mean_sd = float(all_sd[offset : offset + n_s].mean())
            offset += n_s
            sigma_ref = float(baseline_sigma_ref) if (baseline_sigma_ref and baseline_sigma_ref > 0) else mean_sd
            sigma_rel = mean_sd / max(sigma_ref, 1e-12)
            pair_cost = float(row["predicted_cost_seconds"])
            bud_ratio = (
                min(1.0, pair_cost / max(float(remaining_budget_seconds), 1e-9))
                if remaining_budget_seconds is not None and float(remaining_budget_seconds) > 0.0
                else 0.0
            )
            det_ovh_ratio = float(row["unlocked_triplet_n"]) / n_single_avg
            # Strictly dimensionless overhead ratio; relative + machine-dust floor
            eta_b = self.eta0 * (
                stag_factor * (1.0 + self.beta_bud * bud_ratio) * (1.0 + self.beta_unc * sigma_rel)
                + self.beta_ovh * max(0.0, det_ovh_ratio - 1.0)
            )
            floor = max(self.eps_abs, self.eps_rel * max(0.0, alpha_b1))
            threshold = (1.0 + eta_b) * alpha_b1 + floor
            alpha_pair = float(row["selector_score_ehg_per_second"])
            margin = alpha_pair - threshold
            rec = dict(row)
            rec["eta_t"] = float(eta_b)
            rec["sigma_rel"] = float(sigma_rel)
            rec["budget_ratio"] = float(bud_ratio)
            rec["threshold_score"] = float(threshold)
            rec["margin"] = float(margin)
            evaluated_pairs.append(rec)

        eval_df = pd.DataFrame(evaluated_pairs).sort_values(
            ["margin", "expected_hv_gain", "order_1", "order_2"],
            ascending=[False, False, True, True],
            kind="mergesort",
        )
        winner = eval_df.iloc[0]
        choose_pair = bool(float(winner["margin"]) > 0.0)

        if choose_pair:
            decision = AcquisitionDecision(
                strategy="B3_ADAPTIVE",
                selected_components=(str(winner["component_1"]), str(winner["component_2"])),
                selected_frameworks=(str(winner["framework_1"]), str(winner["framework_2"])),
                expected_hv_gain=float(winner["expected_hv_gain"]),
                predicted_cost_seconds=float(winner["predicted_cost_seconds"]),
                selector_score_ehg_per_second=float(winner["selector_score_ehg_per_second"]),
                raw_max_component_id=str(raw_max_row["component_id"]),
                raw_max_ehg=float(raw_max_row["expected_hv_gain"]),
                unlocked_triplet_n=int(winner["unlocked_triplet_n"]),
                candidates_evaluated=b2_decision.candidates_evaluated,
                hv_evaluations=b2_decision.hv_evaluations,
                cholesky_calls=b2_decision.cholesky_calls,
                acquisition_seconds=float(time.time() - t0),
                decision_mode="pairwise",
                diagnostics={
                    "eta_t": float(winner["eta_t"]),
                    "alpha_b1": alpha_b1,
                    "alpha_pair": float(winner["selector_score_ehg_per_second"]),
                    "threshold_score": float(winner["threshold_score"]),
                    "margin": float(winner["margin"]),
                    "synergy_excess_ehg": float(winner["synergy_excess_ehg"]),
                    "sigma_rel": float(winner["sigma_rel"]),
                    "stagnation_streak": int(stagnation_streak),
                    "budget_ratio": float(winner["budget_ratio"]),
                },
            )
        else:
            decision = AcquisitionDecision(
                strategy="B3_ADAPTIVE",
                selected_components=(str(best_single["component_id"]),),
                selected_frameworks=(str(best_single["framework"]),),
                expected_hv_gain=float(best_single["expected_hv_gain"]),
                predicted_cost_seconds=float(best_single["predicted_component_cost_seconds"]),
                selector_score_ehg_per_second=alpha_b1,
                raw_max_component_id=str(raw_max_row["component_id"]),
                raw_max_ehg=float(raw_max_row["expected_hv_gain"]),
                unlocked_triplet_n=int(best_single["unlocked_triplet_n"]),
                candidates_evaluated=b2_decision.candidates_evaluated,
                hv_evaluations=b2_decision.hv_evaluations,
                cholesky_calls=b2_decision.cholesky_calls,
                acquisition_seconds=float(time.time() - t0),
                decision_mode="single",
                diagnostics={
                    "eta_t": float(winner["eta_t"]),
                    "alpha_b1": alpha_b1,
                    "alpha_pair": float(winner["selector_score_ehg_per_second"]),
                    "threshold_score": float(winner["threshold_score"]),
                    "margin": float(winner["margin"]),
                    "sigma_rel": float(winner["sigma_rel"]),
                    "stagnation_streak": int(stagnation_streak),
                    "budget_ratio": float(winner["budget_ratio"]),
                },
            )
        return decision, single_df, pair_df
