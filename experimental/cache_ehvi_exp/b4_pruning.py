"""B4 Upper-Bound Acquisition Pruning for CACHE-EHVI.

Explicitly distinguishes four mathematically distinct regimes:
  1. ANALYTIC_EXPECTATION: Exact 2D box-decomposition expectation upper bound
     using diagonal GP posterior only (certified for E[Delta HV], NOT finite-M MC draws).
  2. CERTIFIED_SAMPLE_EXACT (Default): Decision-preserving branch-and-bound over
     fixed MC seeds/samples using lossless Pareto reduction P_t^o, Utopia-corner
     bound, 1D-staircase submodular sum bound, progressive MC prefix bound,
     cost-ordered exploration, IEEE-754 float64 guard, and dual raw_max tracking.
  3. PROBABILISTIC_SCREEN: Approximate Cholesky-skipping screen using U_analytic + z*SE.
  4. HEURISTIC_TOPK: Non-admissible pointwise proxy top-K baseline (negative control).
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd

from .b1_reference import AcquisitionDecision
from .b2_pairwise import _exact_2d_ehvi_pointwise
from lib.cache_ehvi.composition import FIXED_REF, hypervolume_2d_min, pareto_front_2d
from lib.cache_ehvi.optimizer import (
    ACQUISITION_SEED,
    FRAMEWORK_COST,
    LOW_GAIN_THRESHOLD,
    MC_SAMPLES,
    expected_hv_gain,
    rank_acquisition_scores,
)


class PruningTier(str, Enum):
    ANALYTIC_EXPECTATION = "analytic_expectation"
    CERTIFIED_SAMPLE_EXACT = "certified_sample_exact"
    PROBABILISTIC_SCREEN = "probabilistic_screen"
    HEURISTIC_TOPK = "heuristic_topk"


def single_point_hv_gains_2d(
    points: np.ndarray,
    front: np.ndarray,
    ref: np.ndarray = FIXED_REF,
) -> np.ndarray:
    """Compute exact 2D HV gain Delta HV(front, {p}; ref) directly in minimization coordinates.

    Operating directly in minimization coordinates avoids catastrophic (r - y) shift
    cancellation when front and sample values are orders of magnitude smaller than `ref`.
    """
    pts = np.asarray(points, dtype=np.float64)
    r1, r2 = float(ref[0]), float(ref[1])
    if len(pts) == 0:
        return np.zeros(0, dtype=np.float64)

    gains = np.zeros(len(pts), dtype=np.float64)
    eligible = np.isfinite(pts).all(axis=1) & (pts[:, 0] < r1) & (pts[:, 1] < r2)
    if not np.any(eligible):
        return gains

    sub = pts[eligible]
    if len(front) == 0:
        w0 = r1 - sub[:, 0]
        h0 = r2 - sub[:, 1]
        raw0 = w0 * h0
        raw0 = np.where((w0 > 0.0) & (h0 > 0.0) & (raw0 == 0.0), np.nextafter(0.0, 1.0), raw0)
        gains[eligible] = raw0
        return gains

    # `front` has strictly increasing d_0 < d_1 < ... < d_{K-1} < r1
    # and strictly decreasing r2 > w_0 > w_1 > ... > w_{K-1}.
    # Partition (-inf, r1] into K+1 vertical strips bounded by x_lo and x_hi;
    # strip k has existing dominated roof height y_ceil[k].
    x_lo = np.concatenate([[-np.inf], front[:, 0]])
    x_hi = np.concatenate([front[:, 0], [r1]])
    y_ceil = np.concatenate([[r2], front[:, 1]])

    left = np.maximum(sub[:, 0:1], x_lo[None, :])
    w = np.maximum(0.0, x_hi[None, :] - left)
    h = np.maximum(0.0, y_ceil[None, :] - sub[:, 1:2])
    raw_areas = np.sum(w * h, axis=1)
    # Guard against float64 subnormal underflow: if any strip strictly improves the front,
    # keep a strictly positive signal (> 0.0) so dominated checks cannot false-negative.
    strictly_improves = np.any((w > 0.0) & (h > 0.0), axis=1)
    raw_areas = np.where(strictly_improves & (raw_areas == 0.0), np.nextafter(0.0, 1.0), raw_areas)
    gains[eligible] = raw_areas
    return gains


def _exact_hv_gain_on_front(
    sample_pts: np.ndarray,
    front: np.ndarray,
    base_hv: float,
    ref: np.ndarray,
) -> float:
    """Compute Delta HV(front, sample_pts; ref) exactly without rescanning dominated rows."""
    r1, r2 = float(ref[0]), float(ref[1])
    elig = sample_pts[(sample_pts[:, 0] < r1) & (sample_pts[:, 1] < r2)]
    if len(elig) == 0:
        return 0.0
    combined = elig if len(front) == 0 else np.vstack([front, elig])
    hv_after = hypervolume_2d_min(combined, ref=ref)
    return max(0.0, hv_after - float(base_hv))


def compute_b4_coord_err_scale(front: np.ndarray, ref: np.ndarray, full_base_hv: float) -> float:
    """Compute coordinate error scale for Higham-style binary64 staircase bounds."""
    if len(front) > 0:
        width_span = abs(float(ref[0]) - float(front[0, 0]))
        height_span = abs(float(ref[1]) - float(front[-1, 1]))
        coord_x_mag = max(abs(float(ref[0])), float(np.max(np.abs(front[:, 0]))))
        coord_y_mag = max(abs(float(ref[1])), float(np.max(np.abs(front[:, 1]))))
        return float(max(abs(full_base_hv), coord_x_mag * height_span + coord_y_mag * width_span, 1e-30))
    return float(max(abs(full_base_hv), abs(float(ref[0])) * abs(float(ref[1])), 1e-30))


def higham_staircase_guard(front_len: int, q_cand: int, coord_err_scale: float) -> float:
    """First-order binary64 rounding envelope scaled by numpy float64 eps (2u)."""
    eps64 = float(np.finfo(np.float64).eps)
    return float(8.0 * (2 * int(front_len) + int(q_cand) + 4) * eps64 * float(coord_err_scale))


def evaluate_b4_prune_predicate(
    ub_ehg: float,
    cost_val: float,
    q_cand: int,
    best_alpha: float,
    best_raw: float,
    full_base_hv: float,
    front_len: int,
    coord_err_scale: float,
    fp_guard: float,
    stop_threshold_only: bool,
    stop_satisfied: bool,
) -> tuple[bool, dict[str, float]]:
    """Evaluate exact Tier-2 pruning condition with shared binary64 safeguards."""
    if best_alpha < 0.0:
        return False, {"eps_raw": 0.0, "eps_alpha": 0.0, "alpha_thresh": -1.0, "raw_thresh": -1.0}
    scale_hv = max(abs(full_base_hv), abs(best_raw), abs(ub_ehg), 1e-30)
    higham_raw = higham_staircase_guard(front_len, q_cand, coord_err_scale)
    eps_raw = max(float(fp_guard) + 1e-11 * scale_hv, higham_raw)
    ub_alpha = float(ub_ehg) / float(cost_val)
    eps_alpha = max(
        (float(fp_guard) / float(cost_val))
        + 1e-11 * max(abs(best_alpha), abs(ub_alpha), scale_hv / float(cost_val), 1e-30),
        higham_raw / float(cost_val),
    )
    alpha_thresh = float(best_alpha) - float(eps_alpha)
    raw_thresh = float(best_raw) - float(eps_raw)
    alpha_pruned = ub_alpha < alpha_thresh
    raw_pruned = True if (stop_threshold_only and stop_satisfied) else (float(ub_ehg) < raw_thresh)
    return bool(alpha_pruned and raw_pruned), {
        "eps_raw": float(eps_raw),
        "eps_alpha": float(eps_alpha),
        "alpha_thresh": float(alpha_thresh),
        "raw_thresh": float(raw_thresh),
    }


def evaluate_b4_stop_certified(
    best_raw: float,
    full_base_hv: float,
    q_cand: int,
    front_len: int,
    coord_err_scale: float,
    fp_guard: float,
    low_gain_threshold: float = LOW_GAIN_THRESHOLD,
) -> tuple[bool, float]:
    """Evaluate whether best_raw safely clears the 0.01 * HV stop threshold plus guards."""
    eps_stop = max(
        float(fp_guard) + 1e-11 * max(abs(full_base_hv), abs(best_raw), 1e-30),
        higham_staircase_guard(front_len, q_cand, coord_err_scale),
    )
    certified = bool(full_base_hv > 0.0 and float(best_raw) >= float(low_gain_threshold) * float(full_base_hv) + eps_stop)
    return certified, float(eps_stop)


class B4PrunedSelector:
    """Four-tier upper-bound acquisition pruning selector for single-component CACHE-EHVI."""

    def __init__(
        self,
        tier: PruningTier | str = PruningTier.CERTIFIED_SAMPLE_EXACT,
        framework_cost: dict[str, float] | None = None,
        ref: np.ndarray = FIXED_REF,
        mc_samples: int = MC_SAMPLES,
        acquisition_seed: int = ACQUISITION_SEED,
        fp_guard: float = 1e-13,
        prob_z: float = 3.5,
        heuristic_topk: int = 30,
        stop_threshold_only: bool = False,
    ) -> None:
        self.tier = PruningTier(tier)
        self.framework_cost = dict(framework_cost or FRAMEWORK_COST)
        self.ref = np.asarray(ref, dtype=np.float64)
        self.mc_samples = int(mc_samples)
        self.acquisition_seed = int(acquisition_seed)
        self.fp_guard = float(fp_guard)
        self.prob_z = float(prob_z)
        self.heuristic_topk = int(heuristic_topk)
        self.stop_threshold_only = bool(stop_threshold_only)

    def _draw_samples_timed(self, model: Any, Xcand: np.ndarray, seed: int) -> tuple[np.ndarray, float, float, float]:
        import torch

        tf0 = time.perf_counter()
        Xc = torch.tensor(Xcand, dtype=torch.double, device="cpu")
        feat_s = time.perf_counter() - tf0

        tp0 = time.perf_counter()
        with torch.no_grad():
            post = model.posterior(Xc)
            _ = post.mean
            _ = post.mvn.covariance_matrix
        gp_s = time.perf_counter() - tp0

        tr0 = time.perf_counter()
        torch.manual_seed(int(seed))
        with torch.no_grad():
            samples_bo = post.rsample(sample_shape=torch.Size([self.mc_samples]))
        samples_min = -samples_bo.detach().cpu().numpy()
        chol_s = time.perf_counter() - tr0
        return samples_min, feat_s, gp_s, chol_s

    def _draw_samples(self, model: Any, Xcand: np.ndarray, seed: int) -> np.ndarray:
        samples_min, _, _, _ = self._draw_samples_timed(model, Xcand, seed)
        return samples_min

    def _analytic_bounds_batch(
        self,
        model: Any,
        candidates: list[dict[str, Any]],
        candidate_x_fn: Any,
        front: np.ndarray,
    ) -> dict[str, tuple[float, float]]:
        """Compute diagonal posterior U_analytic and heuristic SE proxy in one batched diagonal call."""
        import torch

        x_list = []
        slices = []
        offset = 0
        for r in candidates:
            cid, fw = str(r["component_id"]), str(r["framework"])
            Xc = candidate_x_fn(cid, fw)
            x_list.append(Xc)
            slices.append((cid, offset, offset + len(Xc)))
            offset += len(Xc)
        all_x = np.vstack(x_list)
        mu_chunks = []
        var_chunks = []
        chunk_size = 512
        with torch.no_grad():
            for start in range(0, len(all_x), chunk_size):
                xt = torch.tensor(all_x[start : start + chunk_size], dtype=torch.double, device="cpu")
                post = model.posterior(xt)
                mu_chunks.append(-post.mean.detach().cpu().numpy())
                var_chunks.append(np.maximum(post.variance.detach().cpu().numpy(), 1e-18))
        mu_min = np.vstack(mu_chunks)
        sd_min = np.sqrt(np.vstack(var_chunks))

        pt_ehvi = _exact_2d_ehvi_pointwise(mu_min, sd_min, front, self.ref)
        # Also compute 1-sigma optimistic point HV for SE proxy (used only in Tier 3 / 4)
        optimistic = np.column_stack([mu_min[:, 0] - sd_min[:, 0], mu_min[:, 1] - sd_min[:, 1]])
        pt_ucb_hv = single_point_hv_gains_2d(optimistic, front, self.ref)

        out: dict[str, tuple[float, float]] = {}
        for cid, a, b in slices:
            u_ana = float(pt_ehvi[a:b].sum())
            proxy = float(pt_ucb_hv[a:b].sum())
            out[cid] = (u_ana, proxy)
        return out

    def select(
        self,
        model: Any,
        observed_Y: np.ndarray,
        remaining: pd.DataFrame,
        candidate_x_fn: Any,
        unlock_expected: dict[str, int],
        iteration: int,
        sample_provider: Any = None,
    ) -> tuple[AcquisitionDecision, pd.DataFrame]:
        t0 = time.perf_counter()
        t_par0 = time.perf_counter()
        front = pareto_front_2d(observed_Y, ref=self.ref)
        base_hv = hypervolume_2d_min(front, ref=self.ref) if len(front) else 0.0
        full_base_hv = hypervolume_2d_min(observed_Y, ref=self.ref)
        pareto_setup_seconds = time.perf_counter() - t_par0
        score_seed_step = int(iteration) - 1

        recs = remaining.to_dict("records")
        # Cost-ordered evaluation: cheapest framework first (EV -> TV -> SVB) to maximize early pruning
        recs_ordered = sorted(
            recs,
            key=lambda r: (float(self.framework_cost[str(r["framework"])]), int(r["candidate_order"])),
        )

        hv_evals = 0
        chol_calls = 0
        pruned_candidates = 0
        pruned_utopia = 0
        pruned_sum_bound = 0
        pruned_mc_prefix = 0
        evaluated_full_mc = 0
        finalists_verified = 0
        verified_finalist_ids: list[str] = []
        stop_satisfied = False
        skipped_mc_draws = 0
        feat_seconds = 0.0
        gp_posterior_seconds = 0.0
        rsample_cholesky_seconds = 0.0
        bound_seconds = 0.0
        hv_seconds = 0.0
        finalist_verify_seconds = 0.0
        max_guard_ehg_used = 0.0
        rows: list[dict[str, Any]] = []

        if self.tier == PruningTier.ANALYTIC_EXPECTATION:
            # Tier 1: Diagonal analytic bound only (zero Cholesky, zero MC).
            # Ranked by U_analytic(c)/cost — explicitly NOT identical to fixed-seed M=32 MC!
            tb0 = time.perf_counter()
            bounds = self._analytic_bounds_batch(model, recs_ordered, candidate_x_fn, front)
            bound_seconds += time.perf_counter() - tb0
            for r in recs_ordered:
                cid, fw = str(r["component_id"]), str(r["framework"])
                u_ana, _ = bounds[cid]
                cost = float(self.framework_cost[fw])
                rows.append(
                    {
                        "component_id": cid,
                        "framework": fw,
                        "candidate_order": int(r["candidate_order"]),
                        "unlocked_triplet_n": int(unlock_expected[fw]),
                        "expected_hv_gain": float("nan"),
                        "upper_bound_ehg": float(u_ana),
                        "predicted_component_cost_seconds": cost,
                        "selector_score_ehg_per_second": float("nan"),
                        "upper_bound_score_per_second": float(u_ana / cost),
                        "pruned": False,
                        "row_status": "analytic_bound",
                        "prune_stage": "analytic_only",
                        "mc_draws_evaluated": 0,
                    }
                )
        elif self.tier in {PruningTier.PROBABILISTIC_SCREEN, PruningTier.HEURISTIC_TOPK}:
            tb0 = time.perf_counter()
            bounds = self._analytic_bounds_batch(model, recs_ordered, candidate_x_fn, front)
            bound_seconds += time.perf_counter() - tb0
            if self.tier == PruningTier.HEURISTIC_TOPK:
                scored_proxy = sorted(
                    recs_ordered,
                    key=lambda r: (-bounds[str(r["component_id"])][1] / float(self.framework_cost[str(r["framework"])]), int(r["candidate_order"])),
                )
                k_keep = max(1, min(self.heuristic_topk, len(recs_ordered)))
                keep_ids = {str(r["component_id"]) for r in scored_proxy[:k_keep]}
                eval_list = [r for r in recs_ordered if str(r["component_id"]) in keep_ids]
                skip_list = [r for r in recs_ordered if str(r["component_id"]) not in keep_ids]
                pruned_candidates = len(skip_list)
                skipped_mc_draws = pruned_candidates * self.mc_samples
                for r in skip_list:
                    cid, fw = str(r["component_id"]), str(r["framework"])
                    cost = float(self.framework_cost[fw])
                    proxy_ub = float(bounds[cid][1])
                    rows.append(
                        {
                            "component_id": cid,
                            "framework": fw,
                            "candidate_order": int(r["candidate_order"]),
                            "unlocked_triplet_n": int(unlock_expected[fw]),
                            "expected_hv_gain": float("nan"),
                            "upper_bound_ehg": proxy_ub,
                            "predicted_component_cost_seconds": cost,
                            "selector_score_ehg_per_second": float("nan"),
                            "upper_bound_score_per_second": float(proxy_ub / cost),
                            "pruned": True,
                            "row_status": "bounded",
                            "prune_stage": "heuristic_topk",
                            "mc_draws_evaluated": 0,
                        }
                    )
            else:
                eval_list = []
                # Probabilistic concentration screen: evaluate top seeded candidates first to raise incumbents,
                # then screen by U_analytic + prob_z * max(0, ucb_proxy - u_ana)/sqrt(M)
                best_alpha = -1.0
                best_raw = -1.0
                screen_ranked = sorted(
                    recs_ordered,
                    key=lambda r: (
                        -bounds[str(r["component_id"])][0] / float(self.framework_cost[str(r["framework"])]),
                        int(r["candidate_order"]),
                    ),
                )
                for r in screen_ranked:
                    cid, fw = str(r["component_id"]), str(r["framework"])
                    cost = float(self.framework_cost[fw])
                    u_ana, ucb_proxy = bounds[cid]
                    u_prob = u_ana + self.prob_z * max(0.0, ucb_proxy - u_ana) / np.sqrt(self.mc_samples)
                    eps_raw = self.fp_guard + 1e-11 * max(abs(full_base_hv), abs(best_raw), 1e-30)
                    eps_alpha = (self.fp_guard / cost) + 1e-11 * max(abs(best_alpha), abs(full_base_hv) / cost, 1e-30)
                    if best_alpha >= 0.0 and (u_prob / cost) < (best_alpha - eps_alpha) and u_prob < (best_raw - eps_raw):
                        pruned_candidates += 1
                        skipped_mc_draws += self.mc_samples
                        rows.append(
                            {
                                "component_id": cid,
                                "framework": fw,
                                "candidate_order": int(r["candidate_order"]),
                                "unlocked_triplet_n": int(unlock_expected[fw]),
                                "expected_hv_gain": float("nan"),
                                "upper_bound_ehg": float(u_prob),
                                "predicted_component_cost_seconds": cost,
                                "selector_score_ehg_per_second": float("nan"),
                                "upper_bound_score_per_second": float(u_prob / cost),
                                "pruned": True,
                                "row_status": "bounded",
                                "prune_stage": "probabilistic_screen",
                                "mc_draws_evaluated": 0,
                            }
                        )
                        continue
                    tf0 = time.perf_counter()
                    Xc = candidate_x_fn(cid, fw)
                    feat_seconds += time.perf_counter() - tf0
                    seed = self.acquisition_seed * 100000 + score_seed_step * 1000 + int(r["candidate_order"])
                    samples_min, fs, gs, cs = self._draw_samples_timed(model, Xc, seed)
                    feat_seconds += fs
                    gp_posterior_seconds += gs
                    rsample_cholesky_seconds += cs
                    chol_calls += 1
                    th0 = time.perf_counter()
                    gains = np.array([_exact_hv_gain_on_front(samples_min[m], front, base_hv, self.ref) for m in range(self.mc_samples)], dtype=np.float64)
                    hv_seconds += time.perf_counter() - th0
                    hv_evals += self.mc_samples
                    evaluated_full_mc += 1
                    ehg = float(gains.mean())
                    alpha = ehg / cost
                    best_alpha = max(best_alpha, alpha)
                    best_raw = max(best_raw, ehg)
                    rows.append(
                        {
                            "component_id": cid,
                            "framework": fw,
                            "candidate_order": int(r["candidate_order"]),
                            "unlocked_triplet_n": int(unlock_expected[fw]),
                            "expected_hv_gain": ehg,
                            "upper_bound_ehg": float(u_prob),
                            "predicted_component_cost_seconds": cost,
                            "selector_score_ehg_per_second": alpha,
                            "upper_bound_score_per_second": float(u_prob / cost),
                            "pruned": False,
                            "row_status": "exact_front",
                            "prune_stage": "none",
                            "mc_draws_evaluated": int(self.mc_samples),
                        }
                    )
                eval_list = []

            for r in eval_list:
                cid, fw = str(r["component_id"]), str(r["framework"])
                cost = float(self.framework_cost[fw])
                tf0 = time.perf_counter()
                Xc = candidate_x_fn(cid, fw)
                feat_seconds += time.perf_counter() - tf0
                seed = self.acquisition_seed * 100000 + score_seed_step * 1000 + int(r["candidate_order"])
                samples_min, fs, gs, cs = self._draw_samples_timed(model, Xc, seed)
                feat_seconds += fs
                gp_posterior_seconds += gs
                rsample_cholesky_seconds += cs
                chol_calls += 1
                th0 = time.perf_counter()
                gains = np.array([_exact_hv_gain_on_front(samples_min[m], front, base_hv, self.ref) for m in range(self.mc_samples)], dtype=np.float64)
                hv_seconds += time.perf_counter() - th0
                hv_evals += self.mc_samples
                evaluated_full_mc += 1
                ehg = float(gains.mean())
                proxy_ub = float(bounds[cid][1])
                rows.append(
                    {
                        "component_id": cid,
                        "framework": fw,
                        "candidate_order": int(r["candidate_order"]),
                        "unlocked_triplet_n": int(unlock_expected[fw]),
                        "expected_hv_gain": ehg,
                        "upper_bound_ehg": proxy_ub,
                        "predicted_component_cost_seconds": cost,
                        "selector_score_ehg_per_second": float(ehg / cost),
                        "upper_bound_score_per_second": float(proxy_ub / cost),
                        "pruned": False,
                        "row_status": "exact_front",
                        "prune_stage": "none",
                        "mc_draws_evaluated": int(self.mc_samples),
                    }
                )
        else:
            # Tier 2: CERTIFIED_SAMPLE_EXACT (Decision-Preserving Sample-Exact Branch-and-Bound)
            best_alpha_key = (-1.0, -1.0, float("-inf"))
            best_raw_key = (-1.0, float("-inf"))
            nondom_row_indices: set[int] = set()
            coord_err_scale = compute_b4_coord_err_scale(front, self.ref, full_base_hv)

            def _can_prune(ub_ehg: float, cost_val: float, q_cand: int) -> bool:
                nonlocal max_guard_ehg_used
                pruned, marg = evaluate_b4_prune_predicate(
                    ub_ehg=ub_ehg,
                    cost_val=cost_val,
                    q_cand=q_cand,
                    best_alpha=best_alpha_key[0],
                    best_raw=best_raw_key[0],
                    full_base_hv=full_base_hv,
                    front_len=len(front),
                    coord_err_scale=coord_err_scale,
                    fp_guard=self.fp_guard,
                    stop_threshold_only=self.stop_threshold_only,
                    stop_satisfied=stop_satisfied,
                )
                if marg["eps_raw"] > max_guard_ehg_used:
                    max_guard_ehg_used = marg["eps_raw"]
                return pruned

            for r in recs_ordered:
                cid, fw = str(r["component_id"]), str(r["framework"])
                order_i = int(r["candidate_order"])
                cost = float(self.framework_cost[fw])
                tf0 = time.perf_counter()
                Xc = candidate_x_fn(cid, fw)
                feat_seconds += time.perf_counter() - tf0
                q_cand = int(Xc.shape[0])
                seed = self.acquisition_seed * 100000 + score_seed_step * 1000 + order_i
                if sample_provider is not None:
                    samples_min, fs, gs, cs = sample_provider(cid, fw, Xc, int(seed))
                else:
                    samples_min, fs, gs, cs = self._draw_samples_timed(model, Xc, seed)
                feat_seconds += fs
                gp_posterior_seconds += gs
                rsample_cholesky_seconds += cs
                chol_calls += 1

                # Fast O(q + |P|) Utopia corner upper bound for all M draws
                tb0 = time.perf_counter()
                utopia_pts = np.column_stack([samples_min[:, :, 0].min(axis=1), samples_min[:, :, 1].min(axis=1)])
                u_utopia = single_point_hv_gains_2d(utopia_pts, front, self.ref)
                ub_utopia_mean = float(u_utopia.mean())

                if _can_prune(ub_utopia_mean, cost, q_cand):
                    bound_seconds += time.perf_counter() - tb0
                    pruned_candidates += 1
                    pruned_utopia += 1
                    skipped_mc_draws += self.mc_samples
                    rows.append(
                        {
                            "component_id": cid,
                            "framework": fw,
                            "candidate_order": order_i,
                            "unlocked_triplet_n": int(unlock_expected[fw]),
                            "expected_hv_gain": float("nan"),
                            "upper_bound_ehg": ub_utopia_mean,
                            "predicted_component_cost_seconds": cost,
                            "selector_score_ehg_per_second": float("nan"),
                            "upper_bound_score_per_second": float(ub_utopia_mean / cost),
                            "pruned": True,
                            "row_status": "bounded",
                            "prune_stage": "utopia",
                            "mc_draws_evaluated": 0,
                        }
                    )
                    continue

                # Compute fast 1D-staircase sum bound only on draws with u_utopia > 0
                u_sample = u_utopia.copy()
                nonzero_idx = np.where(u_utopia > 0.0)[0]
                if len(nonzero_idx) > 0:
                    flat_pts = samples_min[nonzero_idx].reshape(-1, 2)
                    pt_gains = single_point_hv_gains_2d(flat_pts, front, self.ref).reshape(len(nonzero_idx), q_cand)
                    u_sum = pt_gains.sum(axis=1)
                    u_sample[nonzero_idx] = np.minimum(u_utopia[nonzero_idx], u_sum)

                ub_tight_mean = float(u_sample.mean())
                if _can_prune(ub_tight_mean, cost, q_cand):
                    bound_seconds += time.perf_counter() - tb0
                    pruned_candidates += 1
                    pruned_sum_bound += 1
                    skipped_mc_draws += self.mc_samples
                    rows.append(
                        {
                            "component_id": cid,
                            "framework": fw,
                            "candidate_order": order_i,
                            "unlocked_triplet_n": int(unlock_expected[fw]),
                            "expected_hv_gain": float("nan"),
                            "upper_bound_ehg": ub_tight_mean,
                            "predicted_component_cost_seconds": cost,
                            "selector_score_ehg_per_second": float("nan"),
                            "upper_bound_score_per_second": float(ub_tight_mean / cost),
                            "pruned": True,
                            "row_status": "bounded",
                            "prune_stage": "sum_bound",
                            "mc_draws_evaluated": 0,
                        }
                    )
                    continue

                # Progressive MC exact evaluation (largest upper-bound draws first),
                # storing into canonical indices so gains_arr.mean() matches 0..M-1 summation.
                draw_order = np.argsort(-u_sample, kind="mergesort")
                bound_seconds += time.perf_counter() - tb0
                gains_arr = np.zeros(self.mc_samples, dtype=np.float64)
                running_exact = 0.0
                pruned_mid = False
                for step_m, m_idx in enumerate(draw_order, start=1):
                    if u_sample[m_idx] > 0.0:
                        th0 = time.perf_counter()
                        gm = _exact_hv_gain_on_front(samples_min[m_idx], front, base_hv, self.ref)
                        hv_seconds += time.perf_counter() - th0
                        hv_evals += 1
                    else:
                        gm = 0.0
                    gains_arr[m_idx] = gm
                    running_exact += gm
                    tb1 = time.perf_counter()
                    remaining_ub = float(u_sample[draw_order[step_m:]].sum()) if step_m < self.mc_samples else 0.0
                    ub_prefix = (running_exact + remaining_ub) / self.mc_samples
                    should_prune = step_m < self.mc_samples and _can_prune(ub_prefix, cost, q_cand)
                    bound_seconds += time.perf_counter() - tb1
                    if should_prune:
                        pruned_candidates += 1
                        pruned_mc_prefix += 1
                        skipped_mc_draws += (self.mc_samples - step_m)
                        rows.append(
                            {
                                "component_id": cid,
                                "framework": fw,
                                "candidate_order": order_i,
                                "unlocked_triplet_n": int(unlock_expected[fw]),
                                "expected_hv_gain": float("nan"),
                                "upper_bound_ehg": ub_prefix,
                                "predicted_component_cost_seconds": cost,
                                "selector_score_ehg_per_second": float("nan"),
                                "upper_bound_score_per_second": float(ub_prefix / cost),
                                "pruned": True,
                                "row_status": "bounded",
                                "prune_stage": "mc_prefix",
                                "mc_draws_evaluated": int(step_m),
                            }
                        )
                        pruned_mid = True
                        break

                if not pruned_mid:
                    evaluated_full_mc += 1
                    ehg = float(gains_arr.mean())
                    alpha = ehg / cost
                    cand_alpha_key = (alpha, ehg, -float(order_i))
                    if cand_alpha_key > best_alpha_key:
                        best_alpha_key = cand_alpha_key
                    cand_raw_key = (ehg, -float(order_i))
                    if cand_raw_key > best_raw_key:
                        best_raw_key = cand_raw_key
                    certified_stop, _ = evaluate_b4_stop_certified(
                        best_raw=best_raw_key[0],
                        full_base_hv=full_base_hv,
                        q_cand=q_cand,
                        front_len=len(front),
                        coord_err_scale=coord_err_scale,
                        fp_guard=self.fp_guard,
                        low_gain_threshold=LOW_GAIN_THRESHOLD,
                    )
                    if certified_stop:
                        stop_satisfied = True
                    if np.any(u_utopia > 0.0):
                        nondom_row_indices.add(len(rows))
                    rows.append(
                        {
                            "component_id": cid,
                            "framework": fw,
                            "candidate_order": order_i,
                            "unlocked_triplet_n": int(unlock_expected[fw]),
                            "expected_hv_gain": ehg,
                            "upper_bound_ehg": ehg,
                            "predicted_component_cost_seconds": cost,
                            "selector_score_ehg_per_second": alpha,
                            "upper_bound_score_per_second": alpha,
                            "pruned": False,
                            "row_status": "exact_front",
                            "prune_stage": "none",
                            "mc_draws_evaluated": int(self.mc_samples),
                        }
                    )

            # Finalist re-verification using canonical B1 expected_hv_gain on full observed_Y.
            # Eliminates any <1 ULP rounding shift between P_t^o and full Y_t before ranking/tie-break,
            # while verifying only deterministic winners when all gains are zero unless a candidate
            # retains a strictly nondominated sample draw whose HV gain might have rounded to 0.0.
            tv0 = time.perf_counter()
            non_pruned_idx = [i for i, row in enumerate(rows) if not row["pruned"]]
            if non_pruned_idx:
                best_a_idx = max(
                    non_pruned_idx,
                    key=lambda i: (
                        rows[i]["selector_score_ehg_per_second"],
                        rows[i]["expected_hv_gain"],
                        -float(rows[i]["candidate_order"]),
                    ),
                )
                best_r_idx = max(
                    non_pruned_idx,
                    key=lambda i: (
                        rows[i]["expected_hv_gain"],
                        -float(rows[i]["candidate_order"]),
                    ),
                )
                best_a = float(rows[best_a_idx]["selector_score_ehg_per_second"])
                best_r = float(rows[best_r_idx]["expected_hv_gain"])
                fin_idx: set[int] = {best_a_idx}
                thresh_val = LOW_GAIN_THRESHOLD * full_base_hv
                scale_fin = max(abs(full_base_hv), abs(best_r), 1e-30)
                q_max_fin = max(int(rows[i]["unlocked_triplet_n"]) for i in non_pruned_idx)
                eps_raw_fin = max(self.fp_guard + 1e-11 * scale_fin, higham_staircase_guard(len(front), q_max_fin, coord_err_scale))
                near_thresh_gate = full_base_hv > 0.0 and abs(best_r - thresh_val) <= 10.0 * eps_raw_fin
                if (not self.stop_threshold_only) or near_thresh_gate:
                    fin_idx.add(best_r_idx)

                if best_a > 0.0 or best_r > 0.0:
                    for i in non_pruned_idx:
                        cost_i = float(rows[i]["predicted_component_cost_seconds"])
                        eps_a_i = max(
                            (self.fp_guard / cost_i) + 1e-11 * max(abs(best_a), scale_fin / cost_i, 1e-30),
                            higham_staircase_guard(len(front), int(rows[i]["unlocked_triplet_n"]), coord_err_scale) / cost_i,
                        )
                        near_alpha = best_a > 0.0 and (
                            rows[i]["selector_score_ehg_per_second"] >= best_a * (1.0 - 1e-8) - eps_a_i
                        )
                        near_raw = (
                            (not self.stop_threshold_only or near_thresh_gate)
                            and best_r > 0.0
                            and rows[i]["expected_hv_gain"] >= best_r * (1.0 - 1e-8) - eps_raw_fin
                        )
                        near_thresh_row = (
                            full_base_hv > 0.0
                            and abs(rows[i]["expected_hv_gain"] - thresh_val) <= 10.0 * eps_raw_fin
                        )
                        if near_alpha or near_raw or near_thresh_row:
                            fin_idx.add(i)
                else:
                    # Check 4: Even when exact_front rounded all gains to 0.0, verify any non-pruned
                    # candidate that had a strictly nondominated draw (subnormal / 1-ULP guard).
                    fin_idx.update(nondom_row_indices)

                finalists_verified = len(fin_idx)
                verified_finalist_ids = [str(rows[i]["component_id"]) for i in sorted(fin_idx)]
                for i in sorted(fin_idx):
                    cid = rows[i]["component_id"]
                    fw = rows[i]["framework"]
                    order_i = rows[i]["candidate_order"]
                    cost = rows[i]["predicted_component_cost_seconds"]
                    Xc = candidate_x_fn(cid, fw)
                    seed = self.acquisition_seed * 100000 + score_seed_step * 1000 + order_i
                    exact_ehg = expected_hv_gain(
                        model=model,
                        Xcand=Xc,
                        observed_Y=observed_Y,
                        current_hv=full_base_hv,
                        seed=seed,
                        ref=self.ref,
                        mc_samples=self.mc_samples,
                    )
                    hv_evals += self.mc_samples
                    chol_calls += 1
                    exact_alpha = float(exact_ehg / cost)
                    rows[i]["expected_hv_gain"] = float(exact_ehg)
                    rows[i]["upper_bound_ehg"] = float(exact_ehg)
                    rows[i]["selector_score_ehg_per_second"] = exact_alpha
                    rows[i]["upper_bound_score_per_second"] = exact_alpha
                    rows[i]["row_status"] = "exact_b1_verified"
            finalist_verify_seconds = time.perf_counter() - tv0

        score_df = pd.DataFrame(rows).sort_values("candidate_order").reset_index(drop=True)
        if self.tier == PruningTier.ANALYTIC_EXPECTATION:
            rank_df = score_df.copy()
            rank_df["expected_hv_gain"] = rank_df["upper_bound_ehg"]
            rank_df["selector_score_ehg_per_second"] = rank_df["upper_bound_score_per_second"]
            raw_max, selected = rank_acquisition_scores(rank_df)
        else:
            eval_df = score_df[~score_df["pruned"]] if "pruned" in score_df.columns and (~score_df["pruned"]).any() else score_df
            raw_max, selected = rank_acquisition_scores(eval_df)
        elapsed = time.perf_counter() - t0
        accounted = (
            pareto_setup_seconds
            + feat_seconds
            + gp_posterior_seconds
            + rsample_cholesky_seconds
            + bound_seconds
            + hv_seconds
            + finalist_verify_seconds
        )
        other_python_overhead_seconds = max(0.0, elapsed - accounted)
        decision = AcquisitionDecision(
            strategy=f"B4_{self.tier.name}",
            selected_components=(str(selected["component_id"]),),
            selected_frameworks=(str(selected["framework"]),),
            expected_hv_gain=float(selected["expected_hv_gain"]),
            predicted_cost_seconds=float(selected["predicted_component_cost_seconds"]),
            selector_score_ehg_per_second=float(selected["selector_score_ehg_per_second"]),
            raw_max_component_id=str(raw_max["component_id"]),
            raw_max_ehg=float(raw_max["expected_hv_gain"]),
            unlocked_triplet_n=int(selected["unlocked_triplet_n"]),
            candidates_evaluated=int(len(recs_ordered)),
            hv_evaluations=int(hv_evals),
            cholesky_calls=int(chol_calls),
            acquisition_seconds=float(elapsed),
            decision_mode="single",
            diagnostics={
                "pruning_tier": self.tier.value,
                "pruned_candidates": int(pruned_candidates),
                "pruned_utopia": int(pruned_utopia),
                "pruned_sum_bound": int(pruned_sum_bound),
                "pruned_mc_prefix": int(pruned_mc_prefix),
                "evaluated_full_mc": int(evaluated_full_mc),
                "finalists_verified": int(finalists_verified),
                "verified_finalist_ids": list(verified_finalist_ids),
                "stop_gate_certified": bool(stop_satisfied),
                "skipped_mc_draws": int(skipped_mc_draws),
                "total_mc_draws": int(len(recs_ordered) * self.mc_samples),
                "mc_pruning_fraction": float(skipped_mc_draws / max(1, len(recs_ordered) * self.mc_samples)),
                "max_guard_ehg_used": float(max_guard_ehg_used),
                "timings": {
                    "pareto_setup_seconds": float(pareto_setup_seconds),
                    "feature_prep_seconds": float(feat_seconds),
                    "gp_posterior_seconds": float(gp_posterior_seconds),
                    "rsample_cholesky_seconds": float(rsample_cholesky_seconds),
                    "bound_seconds": float(bound_seconds),
                    "hv_seconds": float(hv_seconds),
                    "finalist_verify_seconds": float(finalist_verify_seconds),
                    "other_python_overhead_seconds": float(other_python_overhead_seconds),
                    "total_acquisition_seconds": float(elapsed),
                },
            },
        )
        return decision, score_df
