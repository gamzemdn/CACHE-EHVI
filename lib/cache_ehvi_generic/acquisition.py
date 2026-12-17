"""Connect ordered generic observations to the published acquisition selectors."""
import hashlib
import math

import numpy as np
import pandas as pd

from experimental.cache_ehvi_exp.b1_reference import B1ReferenceSelector
from experimental.cache_ehvi_exp.b4_pruning import B4PrunedSelector, PruningTier
from lib.cache_ehvi.composition import hypervolume_2d_min
from lib.cache_ehvi.optimizer import MC_SAMPLES, evaluate_stopping_rules, fit_or_load_gp

from .config import require
from .objectives import candidate_batches, unlocked


class CheckedPosterior:
    def __init__(self, posterior, features, record):
        self.posterior = posterior
        self.features = features
        self.record = record

    def __getattr__(self, name):
        return getattr(self.posterior, name)

    def rsample(self, *args, **kwargs):
        samples = self.posterior.rsample(*args, **kwargs)
        import torch
        require(bool(torch.isfinite(samples).all()), "Non-finite posterior draw")
        if self.record is not None:
            key = hashlib.sha256(self.features.detach().numpy().tobytes()).hexdigest()
            fingerprint = hashlib.sha256(samples.detach().numpy().tobytes()).hexdigest()
            self.record.setdefault(key, []).append(fingerprint)
        return samples


class CheckedModel:
    def __init__(self, model, record=None):
        self.model = model
        self.record = record

    def posterior(self, features):
        return CheckedPosterior(self.model.posterior(features), features, self.record)


class Acquisition:
    def __init__(self, contract, caches, observations, *, fit=True):
        self.contract = contract
        self.caches = caches
        self.components = contract.components
        self.remaining, self.unlock = candidate_batches(contract, caches)
        require(len(observations) >= 2, "At least two observations are required")
        self.y = np.asarray([[row["D_macro"], row["W_macro"]] for row in observations], dtype=np.float64)
        require(bool(np.isfinite(self.y).all()), "Non-finite objective observations")
        self.ref = np.asarray(contract.settings.reference, dtype=np.float64)
        self.current_hv = hypervolume_2d_min(self.y, ref=self.ref)
        require(math.isfinite(self.current_hv) and self.current_hv >= 0, "Invalid observed hypervolume")
        self.model, self.fit_seconds, self.training_x_sha, self.training_y_sha = None, None, None, None
        if fit and self.remaining:
            x = self.features(row["components"] for row in observations)
            require(x.ndim == 2 and x.shape == (len(observations), contract.width) and bool(np.isfinite(x).all()),
                    "Invalid or non-finite training features")
            require(len(np.unique(x, axis=0)) == len(x), "Training feature collision across observed configurations")
            self.model, self.fit_seconds, self.training_x_sha, self.training_y_sha = fit_or_load_gp(x, self.y, num_threads=1)

    def features(self, configurations):
        return np.asarray([tuple(value for cid in configuration for value in self.components[cid].features)
                           for configuration in configurations], dtype=np.float64)

    def candidate_features(self, cid, framework):
        c = self.components[cid]
        require(c.framework == framework and framework in self.unlock, "Candidate lies outside requested framework")
        result = self.features(unlocked(self.contract.frameworks, self.caches, c))
        require(result.shape == (self.unlock[framework], self.contract.width), "Unlock and candidate feature dimensions differ")
        return result

    def stopping(self, raw_max, streak, work):
        settings = self.contract.settings
        result = evaluate_stopping_rules(raw_max, self.current_hv, streak, work, len(self.remaining),
                                         settings.threshold, settings.patience, settings.budget)
        if not math.isfinite(result["relative_max_ehg"]):
            result["relative_max_ehg"] = None
        return result

    def score(self, strategy, iteration, streak, work, *, record_draws=None):
        require(self.model is not None, "Cannot score an unfitted GP")
        rows = pd.DataFrame([{"component_id": c.id, "framework": c.framework, "candidate_order": c.order}
                             for c in self.remaining])
        options = {"ref": self.ref, "framework_cost": {f.name: f.cost_prior for f in self.contract.frameworks},
                   "mc_samples": MC_SAMPLES, "acquisition_seed": self.contract.settings.seed}
        if strategy == "b1":
            selector = B1ReferenceSelector(**options)
        else:
            require(strategy == "b4_exact", "Unknown acquisition strategy")
            selector = B4PrunedSelector(tier=PruningTier.CERTIFIED_SAMPLE_EXACT, stop_threshold_only=False, **options)
        decision, scores = selector.select(CheckedModel(self.model, record_draws), self.y, rows,
                                           self.candidate_features, self.unlock, iteration)
        entries = []
        for row in scores.to_dict("records"):
            cost_prior = float(row["predicted_component_cost_seconds"])
            pruned = bool(row.get("pruned", False))
            ehg = None if pruned else float(row["expected_hv_gain"])
            score_per_s = None if pruned else float(row["selector_score_ehg_per_second"])
            upper = float(row["upper_bound_ehg"]) if pruned else None
            upper_per_s = float(row["upper_bound_score_per_second"]) if pruned else None
            status = str(row.get("row_status", "exact_b1"))
            require(math.isfinite(cost_prior) and cost_prior > 0.0, "Invalid cost prior")
            require(ehg is None or (math.isfinite(ehg) and ehg >= 0.0), "Invalid exact EHG")
            require(score_per_s is None or (math.isfinite(score_per_s) and score_per_s >= 0.0), "Invalid selector score")
            require(upper is None or (math.isfinite(upper) and upper >= 0.0), "Invalid EHG bound")
            require(upper_per_s is None or (math.isfinite(upper_per_s) and upper_per_s >= 0.0), "Invalid upper-bound score")
            if strategy == "b4_exact":
                if pruned:
                    require(
                        ehg is None and score_per_s is None and upper is not None and upper_per_s is not None
                        and status == "bounded",
                        "B4 pruned row violated score-and-bound contract",
                    )
                else:
                    require(
                        ehg is not None and score_per_s is not None and upper is None and upper_per_s is None
                        and status in ("exact_front", "exact_b1_verified")
                        and score_per_s == ehg / cost_prior,
                        "B4 exact row violated score-and-bound contract",
                    )
            entries.append({
                "component_id": row["component_id"], "framework": row["framework"], "order": row["candidate_order"],
                "unlocked_configurations": row["unlocked_triplet_n"], "cost_prior_seconds": cost_prior,
                "posterior_seed": self.contract.settings.seed * 100000 + (iteration - 1) * 1000 + row["candidate_order"],
                "pruned": pruned, "ehg": ehg, "selector_score_ehg_per_second": score_per_s,
                "upper_bound_ehg": upper, "upper_bound_score_per_second": upper_per_s,
                "status": status, "prune_stage": str(row.get("prune_stage", "none")),
                "mc_draws_evaluated": int(row.get("mc_draws_evaluated", MC_SAMPLES)),
            })
        selected, raw = decision.selected_components[0], decision.raw_max_component_id
        indexed = {r["component_id"]: r for r in entries}
        require(len(indexed) == len(self.remaining), "Acquisition omitted or duplicated candidates")
        require(selected in indexed and raw in indexed, "Winning candidates missing from scored entries")
        require(indexed[selected]["ehg"] is not None and indexed[raw]["ehg"] is not None,
                "Winning candidates must have exact EHG values")
        if strategy == "b4_exact":
            verified_ids = set(decision.diagnostics.get("verified_finalist_ids", ()))
            require(selected in verified_ids and raw in verified_ids,
                    "B4 winning candidates missing from verified finalist set")
            require(all(indexed[cid]["status"] == "exact_b1_verified" for cid in (selected, raw)),
                    "B4 winning candidates were not verified")
        raw_ehg = indexed[raw]["ehg"]
        return {"strategy": strategy, "selected": selected, "raw_max": raw, "gate": self.stopping(raw_ehg, streak, work),
                "selected_ehg": indexed[selected]["ehg"],
                "selected_score_per_second": indexed[selected]["selector_score_ehg_per_second"],
                "selected_cost_prior_seconds": indexed[selected]["cost_prior_seconds"],
                "selected_unlocked_configurations": indexed[selected]["unlocked_configurations"],
                "raw_max_ehg": raw_ehg,
                "candidates": entries, "baseline_hv": self.current_hv, "hv_evaluations": decision.hv_evaluations,
                "cholesky_calls": decision.cholesky_calls,
                "diagnostics": {
                    "candidates_evaluated": int(len(entries)),
                    "pruned_candidates": int(sum(1 for r in entries if r["pruned"])),
                    "pruned_utopia": int(decision.diagnostics.get("pruned_utopia", 0)),
                    "pruned_sum_bound": int(decision.diagnostics.get("pruned_sum_bound", 0)),
                    "pruned_mc_prefix": int(decision.diagnostics.get("pruned_mc_prefix", 0)),
                    "finalists_verified": int(decision.diagnostics.get("finalists_verified", len(entries))),
                },
                "training_x_sha256": self.training_x_sha, "training_y_sha256": self.training_y_sha,
                "fit_seconds": self.fit_seconds}
