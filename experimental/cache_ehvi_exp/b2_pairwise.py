"""B2 Pairwise Component Bundle CACHE-EHVI acquisition strategy.

Implements exact disjoint unlock partitioning (Proposition 1) avoiding double
counting, coupled joint GP posterior sampling over X_{Delta O(B)}, cost-aware
scoring over bundle cost tau_1 + tau_2, and both exact cross-framework pair
enumeration and scalable synergy-probe candidate generation.
"""

from __future__ import annotations

import itertools
import time
from typing import Any

import numpy as np
import pandas as pd

from .b1_reference import AcquisitionDecision, B1ReferenceSelector
from lib.cache_ehvi.composition import FIXED_REF, hypervolume_2d_min
from lib.cache_ehvi.optimizer import (
    ACQUISITION_SEED,
    FRAMEWORK_COST,
    MC_SAMPLES,
    expected_hv_gain,
    rank_acquisition_scores,
)


def _exact_2d_ehvi_pointwise(
    mu: np.ndarray,
    sigma: np.ndarray,
    front: np.ndarray,
    ref: np.ndarray,
) -> np.ndarray:
    """Compute closed-form 2D minimization EHVI for independent Gaussian points.

    Uses exact 2D box decomposition over `front` (sorted ascending D, descending W)
    via Gauss error function / standard normal PDF & CDF. Vectorized over q points.
    """
    from scipy.special import ndtr

    mu = np.asarray(mu, dtype=np.float64)
    sigma = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-12)
    r1, r2 = float(ref[0]), float(ref[1])
    inv_sqrt_2pi = 1.0 / np.sqrt(2.0 * np.pi)

    def _std_norm_pos_part(z: np.ndarray) -> np.ndarray:
        """Compute E[max(0, Z + z)] = z*Phi(z) + phi(z) without far-left cancellation."""
        z_arr = np.asarray(z, dtype=np.float64)
        out = np.zeros_like(z_arr)
        tail = z_arr < -7.5
        mid = ~tail
        if np.any(mid):
            zm = z_arr[mid]
            phi_m = np.exp(-0.5 * zm * zm) * inv_sqrt_2pi
            out[mid] = np.maximum(0.0, zm * ndtr(zm) + phi_m)
        if np.any(tail):
            zt = z_arr[tail]
            phi_t = np.exp(-0.5 * zt * zt) * inv_sqrt_2pi
            u = 1.0 / (zt * zt)
            poly = (
                1.0
                - 3.0 * u
                + 15.0 * (u**2)
                - 105.0 * (u**3)
                + 945.0 * (u**4)
                - 10395.0 * (u**5)
                + 135135.0 * (u**6)
                - 2027025.0 * (u**7)
                + 34459425.0 * (u**8)
            )
            out[tail] = np.maximum(0.0, phi_t * u * poly)
        return out

    # Transform to maximization against origin: Z_1 = r_1 - Y_1, Z_2 = r_2 - Y_2,
    # where Z_i ~ N(r_i - mu_i, sigma_i^2), reference point = (0, 0),
    # and Pareto front becomes P_max with p1 = r_1 - d, p2 = r_2 - w.
    # Sort P_max in increasing first coordinate (i.e. descending d).
    q = len(mu)
    if len(front) == 0:
        # Single cell [0, inf) x [0, inf) for maximization of Z > 0
        m1, s1 = r1 - mu[:, 0], sigma[:, 0]
        m2, s2 = r2 - mu[:, 1], sigma[:, 1]
        ex1 = s1 * _std_norm_pos_part(m1 / s1)
        ex2 = s2 * _std_norm_pos_part(m2 / s2)
        return np.maximum(0.0, ex1 * ex2)

    p_max = np.column_stack([r1 - front[:, 0], r2 - front[:, 1]])
    # front had ascending d => descending r1 - d; reverse to get ascending z1
    p_max = p_max[::-1]
    # p_max[:, 0] strictly increasing, p_max[:, 1] strictly decreasing (since w decreasing -> r2-w increasing? Wait!)
    # Check: d_1 < d_2 => r1 - d_1 > r1 - d_2. Reversed: r1 - d_K < ... < r1 - d_1 (increasing!).
    # w_1 > w_2 => r2 - w_1 < r2 - w_2. Reversed: r2 - w_K > ... > r2 - w_1 (decreasing!).
    # Standard Yang et al. (2019) / Emmerich et al. (2006) maximization decomposition:
    # S_1 = 0 < a_1 < ... < a_K < inf, and b_0 = inf > b_1 > ... > b_K > 0 = b_{K+1}.
    # Wait: the non-dominated region in Z >= 0 outside the staircase is partitioned along vertical strips:
    # For k = 0..K: strip x in [a_k, a_{k+1}] (with a_0=0, a_{K+1}=inf) has lower Pareto roof b_k (with b_0=inf? No: for x in [0, a_1], floor is b_1? Wait!)
    # Draw it carefully for Z >= 0 maximization:
    # Point (a_1, b_1) dominates [0, a_1] x [0, b_1].
    # Point (a_2, b_2) dominates [0, a_2] x [0, b_2], with a_1 < a_2 and b_1 > b_2.
    # Therefore, the ALREADY DOMINATED region in Z >= 0 has height:
    #   for x in [0, a_1]: height is b_1
    #   for x in [a_1, a_2]: height is b_2
    #   ...
    #   for x in [a_{K-1}, a_K]: height is b_K
    #   for x in [a_K, inf): height is 0.
    # For a new point (Z1, Z2), the additional dominated area is partitioned into vertical rectangles above the existing floor:
    # Let x_0 = 0, x_1 = a_1, ..., x_K = a_K, x_{K+1} = +inf,
    # and floor heights h_k = b_{k+1} for strip [x_k, x_{k+1}] (where b_{K+1} = 0),
    # i.e., h_0 = b_1, h_1 = b_2, ..., h_{K-1} = b_K, h_K = 0.
    # A point (Z1, Z2) contributes in strip k = 0..K ONLY for the portion where x_k <= Z1 and h_k <= Z2:
    # Width contribution in strip [x_k, x_{k+1}] is max(0, min(Z1, x_{k+1}) - x_k) = (Z1 - x_k)_+ - (Z1 - x_{k+1})_+
    # Wait: for a general point (Z1, Z2):
    # strip k has x in [x_k, x_{k+1}] and y in [h_k, b_k]? NO! Look at y:
    # Because Z dominates [0, Z1] x [0, Z2], strip k contributes:
    #   [x_k, min(x_{k+1}, Z1)] x [h_k, Z2]  (provided Z1 > x_k and Z2 > h_k).
    # Note width and height factorize cleanly into (1D X-term) * (1D Y-term) because x_k, x_{k+1} depend only on Z1 and h_k, Z2 depend only on Z2!!
    # Let W_k(Z1) = max(0, min(Z1, x_{k+1}) - x_k) and H_k(Z2) = max(0, Z2 - h_k).
    # Then Gain(Z1, Z2) = sum_{k=0}^{K} W_k(Z1) * H_k(Z2)!
    # Under independent Gaussians Z1 ~ N(m1, s1^2), Z2 ~ N(m2, s2^2):
    # E[Gain] = sum_{k=0}^{K} E[W_k(Z1)] * E[H_k(Z2)]!
    # Check: E[(Z - c)_+] = (m - c)*Phi((m-c)/s) + s*phi((m-c)/s).
    # And W_k(Z1) = (Z1 - x_k)_+ - (Z1 - x_{k+1})_+  (for x_{k+1} = +inf, the second term is 0)!
    # Check identity: if Z1 <= x_k: 0 - 0 = 0.
    # If x_k < Z1 <= x_{k+1}: (Z1 - x_k) - 0 = Z1 - x_k.
    # If Z1 > x_{k+1}: (Z1 - x_k) - (Z1 - x_{k+1}) = x_{k+1} - x_k.
    # Exact!! And H_k(Z2) = (Z2 - h_k)_+!
    def _e_pos(m: np.ndarray, s: np.ndarray, c: float) -> np.ndarray:
        if not np.isfinite(c):
            return np.zeros_like(m)
        return s * _std_norm_pos_part((m - c) / s)

    m1, s1 = r1 - mu[:, 0], sigma[:, 0]
    m2, s2 = r2 - mu[:, 1], sigma[:, 1]
    K = len(p_max)
    xs = np.concatenate([[0.0], p_max[:, 0], [np.inf]])
    hs = np.concatenate([p_max[:, 1], [0.0]])
    total = np.zeros(q, dtype=np.float64)
    for k in range(K + 1):
        ew = _e_pos(m1, s1, float(xs[k])) - _e_pos(m1, s1, float(xs[k + 1]))
        eh = _e_pos(m2, s2, float(hs[k]))
        total += np.maximum(0.0, ew) * np.maximum(0.0, eh)
    return total


class B2PairwiseSelector:
    """Pairwise (1 or 2 component) cache-aware EHVI selector.

    Strictly avoids double counting by partitioning:
      Delta O_t({c1, c2}) = Delta O_t(c1) \sqcup Delta O_t(c2) \sqcup S_t(c1, c2)
    with S_t = empty when fw(c1) == fw(c2) (excluded by Theorem 1 unless
    explicitly enabled for diagnostic verification).
    """

    def __init__(
        self,
        framework_cost: dict[str, float] | None = None,
        ref: np.ndarray = FIXED_REF,
        mc_samples: int = MC_SAMPLES,
        acquisition_seed: int = ACQUISITION_SEED,
        candidate_mode: str = "synergy_probe",
        top_single_k: int = 8,
        top_slice_k: int = 16,
        include_same_framework_pairs: bool = False,
    ) -> None:
        self.framework_cost = dict(framework_cost or FRAMEWORK_COST)
        self.ref = np.asarray(ref, dtype=np.float64)
        self.mc_samples = int(mc_samples)
        self.acquisition_seed = int(acquisition_seed)
        if candidate_mode not in {"exact", "synergy_probe"}:
            raise ValueError(f"Unknown candidate_mode: {candidate_mode}")
        self.candidate_mode = candidate_mode
        self.top_single_k = int(top_single_k)
        self.top_slice_k = int(top_slice_k)
        self.include_same_framework_pairs = bool(include_same_framework_pairs)
        self._b1 = B1ReferenceSelector(
            framework_cost=self.framework_cost,
            ref=self.ref,
            mc_samples=self.mc_samples,
            acquisition_seed=self.acquisition_seed,
        )

    def _pairwise_x(
        self,
        c1: dict[str, Any],
        c2: dict[str, Any],
        cached_vecs: dict[str, list[np.ndarray]],
        component_vec_fn: Any,
        candidate_x_fn: Any,
    ) -> tuple[np.ndarray, int]:
        """Build exact disjoint Delta O_t({c1, c2}) feature rows and interaction slice size."""
        fw1, id1 = str(c1["framework"]), str(c1["component_id"])
        fw2, id2 = str(c2["framework"]), str(c2["component_id"])
        x1 = candidate_x_fn(id1, fw1)
        x2 = candidate_x_fn(id2, fw2)
        if fw1 == fw2:
            return np.vstack([x1, x2]), 0

        v1 = np.asarray(component_vec_fn(id1, fw1), dtype=np.float64)
        v2 = np.asarray(component_vec_fn(id2, fw2), dtype=np.float64)
        s_rows = self._interaction_slice_x(fw1, v1, fw2, v2, cached_vecs)
        return np.vstack([x1, x2, s_rows]), len(s_rows)

    @staticmethod
    def _interaction_slice_x(
        fw1: str,
        v1: np.ndarray,
        fw2: str,
        v2: np.ndarray,
        cached_vecs: dict[str, list[np.ndarray]],
    ) -> np.ndarray:
        """Build the cross-framework interaction slice S_t(c1, c2) containing both c1 and c2."""
        fws = {fw1, fw2}
        if fws == {"TV", "SVB"}:
            tv, svb = (v1, v2) if fw1 == "TV" else (v2, v1)
            rows = [np.concatenate([tv, svb, ev]) for ev in cached_vecs["EV"]]
        elif fws == {"TV", "EV"}:
            tv, ev = (v1, v2) if fw1 == "TV" else (v2, v1)
            rows = [np.concatenate([tv, svb, ev]) for svb in cached_vecs["SVB"]]
        elif fws == {"SVB", "EV"}:
            svb, ev = (v1, v2) if fw1 == "SVB" else (v2, v1)
            rows = [np.concatenate([tv, svb, ev]) for tv in cached_vecs["TV"]]
        else:
            raise RuntimeError(f"Invalid pair frameworks: {fw1}, {fw2}")
        return np.asarray(rows, dtype=np.float64)

    def _enumerate_candidate_pairs(
        self,
        model: Any,
        remaining: pd.DataFrame,
        single_df: pd.DataFrame,
        observed_Y: np.ndarray,
        cached_vecs: dict[str, list[np.ndarray]],
        component_vec_fn: Any,
        remaining_budget_seconds: float | None,
    ) -> list[tuple[dict[str, Any], dict[str, Any], float]]:
        import torch
        from lib.cache_ehvi.composition import pareto_front_2d

        recs = remaining.to_dict("records")
        by_id = {str(r["component_id"]): r for r in recs}

        def _budget_ok(r1: dict[str, Any], r2: dict[str, Any]) -> bool:
            if remaining_budget_seconds is None:
                return True
            cost = float(self.framework_cost[str(r1["framework"])]) + float(
                self.framework_cost[str(r2["framework"])]
            )
            return cost <= float(remaining_budget_seconds) + 1e-9

        if self.candidate_mode == "exact":
            pairs: list[tuple[dict[str, Any], dict[str, Any], float]] = []
            for a, b in itertools.combinations(recs, 2):
                if not self.include_same_framework_pairs and a["framework"] == b["framework"]:
                    continue
                if not _budget_ok(a, b):
                    continue
                pairs.append((a, b, 0.0))
            return pairs

        # Synergy-probe generator:
        # (a) Top-K individual components per framework (so strong singletons combine), PLUS
        # (b) Cheap diagonal analytic EHVI screening directly on interaction slices S_t(c1, c2)
        #     so individually weak components with high cross-framework synergy are discovered.
        top_single_ids: set[str] = set()
        for fw in ("TV", "SVB", "EV"):
            sub = single_df[single_df["framework"] == fw].sort_values(
                ["selector_score_ehg_per_second", "expected_hv_gain", "candidate_order"],
                ascending=[False, False, True],
            )
            top_single_ids.update(sub.head(self.top_single_k)["component_id"].astype(str).tolist())

        pair_pool: dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any], float]] = {}
        top_list = [by_id[cid] for cid in sorted(top_single_ids)]
        for a, b in itertools.combinations(top_list, 2):
            if a["framework"] == b["framework"] or not _budget_ok(a, b):
                continue
            key = tuple(sorted((str(a["component_id"]), str(b["component_id"]))))
            pair_pool[key] = (a, b, 0.0)

        # Slice-first diagonal screening across cross-framework pairs
        front = pareto_front_2d(observed_Y, ref=self.ref)
        # Limit pre-screen pool per framework if registry is huge (>300): include top-40 by diagonal
        # singleton analytic EHVI + uniform stride slice representatives so all regions are probed.
        fw_pools: dict[str, list[dict[str, Any]]] = {}
        for fw in ("TV", "SVB", "EV"):
            sub = recs_fw = [r for r in recs if r["framework"] == fw]
            if len(sub) <= 40:
                fw_pools[fw] = sub
            else:
                ranked = single_df[single_df["framework"] == fw].sort_values(
                    ["selector_score_ehg_per_second", "candidate_order"],
                    ascending=[False, True],
                )["component_id"].astype(str).tolist()
                chosen = set(ranked[:25])
                stride = max(1, len(sub) // 15)
                chosen.update(str(r["component_id"]) for r in sub[::stride])
                fw_pools[fw] = [by_id[cid] for cid in sorted(chosen)]

        slice_batches: list[tuple[dict[str, Any], dict[str, Any], np.ndarray]] = []
        for fw1, fw2 in (("TV", "EV"), ("TV", "SVB"), ("SVB", "EV")):
            for a in fw_pools[fw1]:
                v1 = np.asarray(component_vec_fn(str(a["component_id"]), fw1), dtype=np.float64)
                for b in fw_pools[fw2]:
                    if not _budget_ok(a, b):
                        continue
                    v2 = np.asarray(component_vec_fn(str(b["component_id"]), fw2), dtype=np.float64)
                    sx = self._interaction_slice_x(fw1, v1, fw2, v2, cached_vecs)
                    slice_batches.append((a, b, sx))

        if slice_batches:
            all_sx = np.vstack([item[2] for item in slice_batches])
            mu_chunks = []
            sd_chunks = []
            chunk_size = 512
            with torch.no_grad():
                for start in range(0, len(all_sx), chunk_size):
                    xt = torch.tensor(all_sx[start : start + chunk_size], dtype=torch.double, device="cpu")
                    post = model.posterior(xt)
                    mu_chunks.append(-post.mean.detach().cpu().numpy())
                    sd_chunks.append(np.sqrt(np.maximum(post.variance.detach().cpu().numpy(), 1e-18)))
            mu_min = np.vstack(mu_chunks)
            sd_min = np.vstack(sd_chunks)
            s_map = {str(r["component_id"]): float(r["expected_hv_gain"]) for r in single_df.to_dict("records")}
            pt_ehvi = _exact_2d_ehvi_pointwise(mu_min, sd_min, front, self.ref)
            offset = 0
            slice_scores = []
            for a, b, sx in slice_batches:
                n_s = len(sx)
                ub_slice = float(pt_ehvi[offset : offset + n_s].sum())
                offset += n_s
                cid_a, cid_b = str(a["component_id"]), str(b["component_id"])
                cost = float(self.framework_cost[str(a["framework"])]) + float(
                    self.framework_cost[str(b["framework"])]
                )
                ub_pair_total = s_map.get(cid_a, 0.0) + s_map.get(cid_b, 0.0) + ub_slice
                slice_scores.append((ub_pair_total / cost, a, b, ub_slice, ub_pair_total))
            slice_scores.sort(key=lambda z: (-z[0], int(z[1]["candidate_order"]), int(z[2]["candidate_order"])))
            for _, a, b, ub_slice, ub_pair_total in slice_scores[: self.top_slice_k]:
                key = tuple(sorted((str(a["component_id"]), str(b["component_id"]))))
                pair_pool[key] = (a, b, ub_pair_total)

        return list(pair_pool.values())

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
        remaining_budget_seconds: float | None = None,
        precomputed_single_df: pd.DataFrame | None = None,
    ) -> tuple[AcquisitionDecision, pd.DataFrame, pd.DataFrame]:
        t0 = time.time()
        current_hv = hypervolume_2d_min(observed_Y, ref=self.ref)
        if precomputed_single_df is not None:
            single_df = precomputed_single_df.sort_values("candidate_order").reset_index(drop=True)
            raw_max, selected = rank_acquisition_scores(single_df)
            b1_decision = AcquisitionDecision(
                strategy="B1_REFERENCE",
                selected_components=(str(selected["component_id"]),),
                selected_frameworks=(str(selected["framework"]),),
                expected_hv_gain=float(selected["expected_hv_gain"]),
                predicted_cost_seconds=float(selected["predicted_component_cost_seconds"]),
                selector_score_ehg_per_second=float(selected["selector_score_ehg_per_second"]),
                raw_max_component_id=str(raw_max["component_id"]),
                raw_max_ehg=float(raw_max["expected_hv_gain"]),
                unlocked_triplet_n=int(selected["unlocked_triplet_n"]),
                candidates_evaluated=int(len(single_df)),
                hv_evaluations=0,
                cholesky_calls=0,
                acquisition_seconds=0.0,
                decision_mode="single",
                diagnostics={"current_hv": float(current_hv), "precomputed_singletons": True},
            )
        else:
            b1_decision, single_df = self._b1.select(
                model=model,
                observed_Y=observed_Y,
                remaining=remaining,
                candidate_x_fn=candidate_x_fn,
                unlock_expected=unlock_expected,
                iteration=iteration,
            )
        pairs = self._enumerate_candidate_pairs(
            model=model,
            remaining=remaining,
            single_df=single_df,
            observed_Y=observed_Y,
            cached_vecs=cached_vecs,
            component_vec_fn=component_vec_fn,
            remaining_budget_seconds=remaining_budget_seconds,
        )

        hv_evals = int(b1_decision.hv_evaluations)
        chol_calls = int(b1_decision.cholesky_calls)
        pair_rows: list[dict[str, Any]] = []
        score_seed_step = int(iteration) - 1

        for idx, (a, b, slice_ub) in enumerate(pairs):
            if int(a["candidate_order"]) > int(b["candidate_order"]):
                a, b = b, a
            cid1, fw1 = str(a["component_id"]), str(a["framework"])
            cid2, fw2 = str(b["component_id"]), str(b["framework"])
            Xb, slice_n = self._pairwise_x(a, b, cached_vecs, component_vec_fn, candidate_x_fn)
            seed = (
                self.acquisition_seed * 10_000_000
                + score_seed_step * 100_000
                + 5_000_000
                + int(a["candidate_order"]) * 2000
                + int(b["candidate_order"])
            )
            ehg = expected_hv_gain(
                model=model,
                Xcand=Xb,
                observed_Y=observed_Y,
                current_hv=current_hv,
                seed=seed,
                ref=self.ref,
                mc_samples=self.mc_samples,
            )
            hv_evals += self.mc_samples
            chol_calls += 1
            cost = float(self.framework_cost[fw1]) + float(self.framework_cost[fw2])
            s1 = float(single_df.loc[single_df["component_id"] == cid1, "expected_hv_gain"].iloc[0])
            s2 = float(single_df.loc[single_df["component_id"] == cid2, "expected_hv_gain"].iloc[0])
            pair_rows.append(
                {
                    "bundle_id": f"{cid1}+{cid2}",
                    "component_1": cid1,
                    "component_2": cid2,
                    "framework_1": fw1,
                    "framework_2": fw2,
                    "order_1": int(a["candidate_order"]),
                    "order_2": int(b["candidate_order"]),
                    "unlocked_triplet_n": int(len(Xb)),
                    "interaction_slice_n": int(slice_n),
                    "expected_hv_gain": float(ehg),
                    "singleton_ehg_sum": float(s1 + s2),
                    "synergy_excess_ehg": float(ehg - (s1 + s2)),
                    "predicted_cost_seconds": cost,
                    "selector_score_ehg_per_second": float(ehg / cost),
                    "slice_analytic_ub": float(slice_ub),
                }
            )

        pair_df = pd.DataFrame(pair_rows)
        best_single_score = float(b1_decision.selector_score_ehg_per_second)
        best_pair = None
        if not pair_df.empty:
            best_pair = pair_df.sort_values(
                ["selector_score_ehg_per_second", "expected_hv_gain", "order_1", "order_2"],
                ascending=[False, False, True, True],
                kind="mergesort",
            ).iloc[0]

        elapsed = time.time() - t0
        if best_pair is not None and float(best_pair["selector_score_ehg_per_second"]) > best_single_score:
            decision = AcquisitionDecision(
                strategy="B2_PAIRWISE",
                selected_components=(str(best_pair["component_1"]), str(best_pair["component_2"])),
                selected_frameworks=(str(best_pair["framework_1"]), str(best_pair["framework_2"])),
                expected_hv_gain=float(best_pair["expected_hv_gain"]),
                predicted_cost_seconds=float(best_pair["predicted_cost_seconds"]),
                selector_score_ehg_per_second=float(best_pair["selector_score_ehg_per_second"]),
                raw_max_component_id=b1_decision.raw_max_component_id,
                raw_max_ehg=b1_decision.raw_max_ehg,
                unlocked_triplet_n=int(best_pair["unlocked_triplet_n"]),
                candidates_evaluated=int(len(single_df) + len(pair_df)),
                hv_evaluations=int(hv_evals),
                cholesky_calls=int(chol_calls),
                acquisition_seconds=float(elapsed),
                decision_mode="pairwise",
                diagnostics={
                    "b1_best_score": best_single_score,
                    "b1_acquisition_seconds": float(b1_decision.acquisition_seconds),
                    "best_pair_score": float(best_pair["selector_score_ehg_per_second"]),
                    "synergy_excess_ehg": float(best_pair["synergy_excess_ehg"]),
                    "interaction_slice_n": int(best_pair["interaction_slice_n"]),
                    "pairs_scored": int(len(pair_df)),
                },
            )
        else:
            decision = AcquisitionDecision(
                strategy="B2_PAIRWISE",
                selected_components=b1_decision.selected_components,
                selected_frameworks=b1_decision.selected_frameworks,
                expected_hv_gain=b1_decision.expected_hv_gain,
                predicted_cost_seconds=b1_decision.predicted_cost_seconds,
                selector_score_ehg_per_second=best_single_score,
                raw_max_component_id=b1_decision.raw_max_component_id,
                raw_max_ehg=b1_decision.raw_max_ehg,
                unlocked_triplet_n=b1_decision.unlocked_triplet_n,
                candidates_evaluated=int(len(single_df) + len(pair_df)),
                hv_evaluations=int(hv_evals),
                cholesky_calls=int(chol_calls),
                acquisition_seconds=float(elapsed),
                decision_mode="single",
                diagnostics={
                    "b1_best_score": best_single_score,
                    "b1_acquisition_seconds": float(b1_decision.acquisition_seconds),
                    "best_pair_score": float(best_pair["selector_score_ehg_per_second"]) if best_pair is not None else 0.0,
                    "pairs_scored": int(len(pair_df)),
                },
            )
        return decision, single_df, pair_df
