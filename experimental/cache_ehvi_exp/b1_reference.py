"""B1 Reference Single-Component CACHE-EHVI wrapper.

Preserves the exact Track A mathematical scoring, seeding, tie-breaking, and
cost priors by delegating to `lib.cache_ehvi.optimizer` and `composition`.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.cache_ehvi.composition import FIXED_REF, hypervolume_2d_min
from lib.cache_ehvi.optimizer import (
    ACQUISITION_SEED,
    FRAMEWORK_COST,
    MC_SAMPLES,
    expected_hv_gain,
    rank_acquisition_scores,
)


@dataclass
class AcquisitionDecision:
    strategy: str
    selected_components: tuple[str, ...]
    selected_frameworks: tuple[str, ...]
    expected_hv_gain: float
    predicted_cost_seconds: float
    selector_score_ehg_per_second: float
    raw_max_component_id: str | None
    raw_max_ehg: float
    unlocked_triplet_n: int
    candidates_evaluated: int
    hv_evaluations: int
    cholesky_calls: int
    acquisition_seconds: float
    decision_mode: str
    diagnostics: dict[str, Any]


class B1ReferenceSelector:
    """Reference single-component CACHE-EHVI selector (unmodified math).

    Optional `use_pareto_reduction=True` isolates exact Y_t -> P_t^o Pareto compression
    using the identical posterior sample matrices and canonical seeding, while keeping the
    default (`False`) 100% identical to Track A `expected_hv_gain`.
    """

    def __init__(
        self,
        framework_cost: dict[str, float] | None = None,
        ref: np.ndarray = FIXED_REF,
        mc_samples: int = MC_SAMPLES,
        acquisition_seed: int = ACQUISITION_SEED,
        use_pareto_reduction: bool = False,
        collect_timings: bool = False,
    ) -> None:
        self.framework_cost = dict(framework_cost or FRAMEWORK_COST)
        self.ref = np.asarray(ref, dtype=np.float64)
        self.mc_samples = int(mc_samples)
        self.acquisition_seed = int(acquisition_seed)
        self.use_pareto_reduction = bool(use_pareto_reduction)
        self.collect_timings = bool(collect_timings)

    def select(
        self,
        model: Any,
        observed_Y: np.ndarray,
        remaining: pd.DataFrame,
        candidate_x_fn: Any,
        unlock_expected: dict[str, int],
        iteration: int,
    ) -> tuple[AcquisitionDecision, pd.DataFrame]:
        import torch
        from .b4_pruning import _exact_hv_gain_on_front
        from lib.cache_ehvi.composition import pareto_front_2d

        t0 = time.perf_counter()
        t_par0 = time.perf_counter()
        if self.use_pareto_reduction:
            front = pareto_front_2d(observed_Y, ref=self.ref)
            current_hv = hypervolume_2d_min(front, ref=self.ref) if len(front) else 0.0
        else:
            front = None
            current_hv = hypervolume_2d_min(observed_Y, ref=self.ref)
        pareto_setup_seconds = time.perf_counter() - t_par0

        score_seed_step = int(iteration) - 1
        rows: list[dict[str, Any]] = []
        hv_evals = 0
        chol_calls = 0
        feat_seconds = 0.0
        gp_posterior_seconds = 0.0
        rsample_cholesky_seconds = 0.0
        hv_seconds = 0.0

        use_timed_loop = self.use_pareto_reduction or self.collect_timings
        for r in remaining.to_dict("records"):
            cid = str(r["component_id"])
            fw = str(r["framework"])
            score_seed = self.acquisition_seed * 100000 + score_seed_step * 1000 + int(r["candidate_order"])
            if not use_timed_loop:
                Xc = candidate_x_fn(cid, fw)
                ehg = expected_hv_gain(
                    model=model,
                    Xcand=Xc,
                    observed_Y=observed_Y,
                    current_hv=current_hv,
                    seed=score_seed,
                    ref=self.ref,
                    mc_samples=self.mc_samples,
                )
            else:
                tf0 = time.perf_counter()
                Xc = candidate_x_fn(cid, fw)
                xt = torch.tensor(Xc, dtype=torch.double, device="cpu")
                feat_seconds += time.perf_counter() - tf0

                tp0 = time.perf_counter()
                with torch.no_grad():
                    post = model.posterior(xt)
                    _ = post.mean
                    _ = post.mvn.covariance_matrix
                gp_posterior_seconds += time.perf_counter() - tp0

                tr0 = time.perf_counter()
                torch.manual_seed(int(score_seed))
                with torch.no_grad():
                    samples_bo = post.rsample(sample_shape=torch.Size([self.mc_samples]))
                samples_min = -samples_bo.detach().cpu().numpy()
                rsample_cholesky_seconds += time.perf_counter() - tr0

                th0 = time.perf_counter()
                if self.use_pareto_reduction:
                    gains = np.array(
                        [_exact_hv_gain_on_front(samples_min[m], front, current_hv, self.ref) for m in range(self.mc_samples)],
                        dtype=np.float64,
                    )
                else:
                    gains = np.zeros(self.mc_samples, dtype=np.float64)
                    for m in range(self.mc_samples):
                        combined = np.vstack([observed_Y, samples_min[m]])
                        hv_after = hypervolume_2d_min(combined, ref=self.ref)
                        gains[m] = max(0.0, hv_after - float(current_hv))
                hv_seconds += time.perf_counter() - th0
                ehg = float(gains.mean())

            hv_evals += self.mc_samples
            chol_calls += 1
            cost = float(self.framework_cost[fw])
            rows.append(
                {
                    "component_id": cid,
                    "framework": fw,
                    "candidate_order": int(r["candidate_order"]),
                    "unlocked_triplet_n": int(unlock_expected[fw]),
                    "score_seed": int(score_seed),
                    "mc_samples": self.mc_samples,
                    "expected_hv_gain": float(ehg),
                    "predicted_component_cost_seconds": cost,
                    "selector_score_ehg_per_second": float(ehg / cost),
                }
            )

        score_df = pd.DataFrame(rows).sort_values("candidate_order").reset_index(drop=True)
        raw_max, selected = rank_acquisition_scores(score_df)
        elapsed = time.perf_counter() - t0
        other_seconds = max(
            0.0,
            elapsed - (pareto_setup_seconds + feat_seconds + gp_posterior_seconds + rsample_cholesky_seconds + hv_seconds),
        )
        diag: dict[str, Any] = {
            "current_hv": float(current_hv),
            "use_pareto_reduction": bool(self.use_pareto_reduction),
        }
        if use_timed_loop:
            diag["timings"] = {
                "pareto_setup_seconds": float(pareto_setup_seconds),
                "feature_prep_seconds": float(feat_seconds),
                "gp_posterior_seconds": float(gp_posterior_seconds),
                "rsample_cholesky_seconds": float(rsample_cholesky_seconds),
                "bound_seconds": 0.0,
                "hv_seconds": float(hv_seconds),
                "finalist_verify_seconds": 0.0,
                "other_python_overhead_seconds": float(other_seconds),
                "total_acquisition_seconds": float(elapsed),
            }
        decision = AcquisitionDecision(
            strategy="B1_PARETO_PT" if self.use_pareto_reduction else "B1_REFERENCE",
            selected_components=(str(selected["component_id"]),),
            selected_frameworks=(str(selected["framework"]),),
            expected_hv_gain=float(selected["expected_hv_gain"]),
            predicted_cost_seconds=float(selected["predicted_component_cost_seconds"]),
            selector_score_ehg_per_second=float(selected["selector_score_ehg_per_second"]),
            raw_max_component_id=str(raw_max["component_id"]),
            raw_max_ehg=float(raw_max["expected_hv_gain"]),
            unlocked_triplet_n=int(selected["unlocked_triplet_n"]),
            candidates_evaluated=int(len(score_df)),
            hv_evaluations=int(hv_evals),
            cholesky_calls=int(chol_calls),
            acquisition_seconds=float(elapsed),
            decision_mode="single",
            diagnostics=diag,
        )
        return decision, score_df
