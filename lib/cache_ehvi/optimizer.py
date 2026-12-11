"""Import-safe CACHE-EHVI surrogate optimization and acquisition engine.

Implements the exact scientific contracts of the original v3 production driver
(`CA31_CORRECTED_FRESH_2601_v3_lowmem_serial_resume.py`) with explicit path
arguments, no hardcoded global host directories, and no top-level I/O side
effects.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .checkpoint import atomic_json, atomic_tsv, read_tsv_auto, recover_partial_scores
from .composition import (
    FIXED_REF,
    hypervolume_2d_min,
    pareto_mask_2d,
)

FRAMEWORK_COST: dict[str, float] = {
    "TV": 424.201404,
    "SVB": 43399.896991,
    "EV": 222.718288,
}

LOW_GAIN_THRESHOLD: float = 0.01
LOW_GAIN_PATIENCE: int = 3
EXACT_WORK_BUDGET_SECONDS: float = 24.0 * 3600.0
MC_SAMPLES: int = 32
KNOWN_NOISE_VAR: float = 1e-8
ACQUISITION_SEED: int = 0

FEATURES: tuple[str, ...] = (
    "tv_refdist",
    "tv_pctsize",
    "tv_pctseq",
    "tv_pctovl",
    "svb_maxdist",
    "svb_normshift",
    "svb_normsizediff",
    "svb_normdist",
    "ev_min_ovl",
    "ev_min_ins",
)
TV_X_FEATURES: tuple[str, ...] = ("x_tv_refdist", "x_tv_pctsize", "x_tv_pctseq", "x_tv_pctovl")
SVB_X_FEATURES: tuple[str, ...] = (
    "x_svb_maxdist",
    "x_svb_normshift",
    "x_svb_normsizediff",
    "x_svb_normdist",
)
EV_X_FEATURES: tuple[str, ...] = ("x_ev_min_ovl", "x_ev_min_ins")

FW_PARAM_FIELDS: dict[str, tuple[str, ...]] = {
    "TV": ("tv_refdist", "tv_pctsize", "tv_pctseq", "tv_pctovl"),
    "SVB": ("svb_maxdist", "svb_normshift", "svb_normsizediff", "svb_normdist"),
    "EV": ("ev_min_ovl", "ev_min_ins"),
}
OBS_COMPONENT_COL: dict[str, str] = {
    "TV": "truvari",
    "SVB": "svbenchmark",
    "EV": "evalsvcallers",
}
OBSERVED_TRIPLET_COLUMNS = (
    "triplet", *OBS_COMPONENT_COL.values(), "tv_index", "svb_index", "ev_index",
    *(name for fields in FW_PARAM_FIELDS.values() for name in fields),
)
FRAMEWORK_ORDER: dict[str, int] = {"TV": 0, "SVB": 1, "EV": 2}
EXPECTED_X2601_SHA256 = "bc840cc05260cdbf6523b52225366727df667a2b6a2d189b1b5abfd19eaa4a68"


def array_sha256(x: np.ndarray) -> str:
    """Hash contiguous float64 raw C-order bytes using the CA31 acquisition contract."""
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
    return hashlib.sha256(arr.tobytes(order="C")).hexdigest()


def normalized_fw(value: str) -> str:
    """Normalize long/short framework names to TV, SVB, or EV."""
    u = str(value).strip().upper()
    if u in {"TV", "TRUVARI"}:
        return "TV"
    if u in {"SVB", "SVBENCHMARK"}:
        return "SVB"
    if u in {"EV", "EVALSVCALLERS"}:
        return "EV"
    raise RuntimeError(f"UNKNOWN_FRAMEWORK={value}")


def numeric_suffix(component_id: str) -> int:
    """Extract trailing integer index from an expanded component identifier."""
    m = re.search(r"(\d+)$", str(component_id))
    if not m:
        raise RuntimeError(f"COMPONENT_NUMERIC_SUFFIX_FAIL={component_id}")
    return int(m.group(1))


def component_index(component_id: str) -> int:
    """Convert 1-based expanded component IDs into 0-based indices."""
    return numeric_suffix(component_id) - 1


def float_key(value: Any) -> float:
    """Canonical rounded key matching v3 parameter matching semantics."""
    return round(float(value), 12)


def params_key(row_or_dict: Any, fw: str) -> tuple[float, ...]:
    """Return canonical rounded parameter tuple for framework `fw`."""
    return tuple(float_key(row_or_dict[f]) for f in FW_PARAM_FIELDS[fw])


def load_registry(registry_path: Path) -> pd.DataFrame:
    """Load and validate the 1,275-component expanded registry."""
    registry_path = Path(registry_path)
    reg = read_tsv_auto(registry_path)

    id_col = next(
        (c for c in ("expanded_component_id", "component_id", "component", "id") if c in reg.columns),
        None,
    )
    if id_col is None:
        raise RuntimeError(f"REGISTRY_ID_COLUMN_FAIL columns={list(reg.columns)}")

    fw_col = next(
        (c for c in ("framework", "expanded_framework", "framework_code") if c in reg.columns),
        None,
    )
    if fw_col is None:
        raise RuntimeError(f"REGISTRY_FW_COLUMN_FAIL columns={list(reg.columns)}")

    rows = []
    for _, r in reg.iterrows():
        cid = str(r[id_col])
        fw = normalized_fw(str(r[fw_col]))
        payload: dict[str, float] = {}
        for f in FW_PARAM_FIELDS[fw]:
            if f in reg.columns:
                payload[f] = float(r[f])
            else:
                short = f.replace("tv_", "").replace("svb_", "").replace("ev_", "")
                if short not in reg.columns:
                    raise RuntimeError(f"REGISTRY_PARAM_MISSING={f}")
                payload[f] = float(r[short])
        rows.append({"component_id": cid, "framework": fw, **payload})

    rdf = pd.DataFrame(rows)
    counts = rdf["framework"].value_counts().to_dict()
    if counts != {"TV": 625, "SVB": 625, "EV": 25}:
        raise RuntimeError(f"REGISTRY_COUNT_FAIL={counts}")
    if rdf["component_id"].duplicated().any():
        raise RuntimeError("REGISTRY_DUPLICATE_COMPONENT")
    return rdf


def component_param_maps(observed: pd.DataFrame) -> dict[str, dict[str, dict[str, float]]]:
    """Return observed framework->component_id->parameter dict preserving first-seen order."""
    maps: dict[str, dict[str, dict[str, float]]] = {}
    for fw, ccol in OBS_COMPONENT_COL.items():
        maps[fw] = {}
        for comp, grp in observed.groupby(ccol, sort=False):
            row = grp.iloc[0]
            maps[fw][str(comp)] = {f: float(row[f]) for f in FW_PARAM_FIELDS[fw]}
    return maps


def cached_param_keys(observed: pd.DataFrame) -> dict[str, set[tuple[float, ...]]]:
    """Return canonical rounded parameter keys already cached per framework."""
    maps = component_param_maps(observed)
    return {fw: {params_key(v, fw) for v in maps[fw].values()} for fw in maps}


def remaining_registry(registry: pd.DataFrame, observed: pd.DataFrame) -> pd.DataFrame:
    """Return unevaluated candidate components with deterministic `candidate_order`."""
    cached = cached_param_keys(observed)
    rows = []
    for rec in registry.to_dict("records"):
        fw = str(rec["framework"])
        if params_key(rec, fw) in cached[fw]:
            continue
        rows.append(rec)
    if not rows:
        cols = list(registry.columns) + ["_fw_order", "_num", "candidate_order"]
        return pd.DataFrame(columns=cols)
    rem = pd.DataFrame(rows)
    rem["_fw_order"] = rem["framework"].map(FRAMEWORK_ORDER)
    rem["_num"] = rem["component_id"].map(numeric_suffix)
    rem = rem.sort_values(["_fw_order", "component_id"]).reset_index(drop=True)
    rem["candidate_order"] = np.arange(len(rem), dtype=int)
    return rem


class FeatureEncoder:
    """Branch-aware CA31K/CA31AI feature encoder preserving bit-identical X2601 slices."""

    def __init__(
        self,
        x2601_path: Path,
        mapping_path: Path,
        feature_table_path: Path,
        registry: pd.DataFrame,
    ) -> None:
        self.x2601 = np.load(Path(x2601_path)).astype(np.float64)
        if self.x2601.shape != (2601, 10):
            raise RuntimeError(f"X2601_FROZEN_SHAPE_FAIL={self.x2601.shape}")
        x_sha = array_sha256(self.x2601)
        if x_sha != EXPECTED_X2601_SHA256:
            raise RuntimeError(f"X2601_FROZEN_SHA_FAIL observed={x_sha}")

        self.mapping = read_tsv_auto(Path(mapping_path))
        if len(self.mapping) != 2601:
            raise RuntimeError(f"CA31K_MAPPING_ROWS_FAIL={len(self.mapping)}")

        ft = read_tsv_auto(Path(feature_table_path))
        self.cf = ft.set_index("expanded_component_id", drop=False)

        self.canonical_vectors: dict[str, np.ndarray] = {}
        self.canonical_framework: dict[str, str] = {}

        def _register(cid: str, fw: str, vec: np.ndarray) -> None:
            cid_s = str(cid)
            arr = np.asarray(vec, dtype=np.float64).copy()
            if cid_s in self.canonical_vectors:
                if not np.array_equal(self.canonical_vectors[cid_s], arr):
                    raise RuntimeError(f"CANONICAL_VECTOR_INCONSISTENT={cid_s}")
                return
            self.canonical_vectors[cid_s] = arr
            self.canonical_framework[cid_s] = fw

        for i, r in enumerate(self.mapping.itertuples(index=False)):
            _register(str(r.expanded_tv_component_id), "TV", self.x2601[i, 0:4])
            _register(str(r.expanded_svb_component_id), "SVB", self.x2601[i, 4:8])
            _register(str(r.expanded_ev_component_id), "EV", self.x2601[i, 8:10])

        if len(self.canonical_vectors) != 43:
            raise RuntimeError(f"CANONICAL_COMPONENT_N_FAIL={len(self.canonical_vectors)}")

        self.valid_ids_by_fw: dict[str, set[str]] = {
            fw: set(registry.loc[registry["framework"] == fw, "component_id"].astype(str))
            for fw in ("TV", "SVB", "EV")
        }
        self._legacy_lookup: dict[tuple[str, str], str] = {}
        for col_orig, col_exp, fw in (
            ("truvari", "expanded_tv_component_id", "TV"),
            ("svbenchmark", "expanded_svb_component_id", "SVB"),
            ("evalsvcallers", "expanded_ev_component_id", "EV"),
        ):
            pairs = (
                self.mapping[[col_orig, col_exp]]
                .astype(str)
                .drop_duplicates()
                .itertuples(index=False)
            )
            for orig_id, exp_id in pairs:
                if (fw, orig_id) in self._legacy_lookup and self._legacy_lookup[(fw, orig_id)] != exp_id:
                    raise RuntimeError(f"AMBIGUOUS_LEGACY_MAPPING={fw}:{orig_id}")
                self._legacy_lookup[(fw, orig_id)] = exp_id

    def resolve_one(self, value: str, framework: str) -> str:
        """Resolve an expanded or legacy component identifier to canonical expanded ID."""
        val = str(value)
        if val in self.valid_ids_by_fw[framework]:
            return val
        hit = self._legacy_lookup.get((framework, val))
        if hit is not None:
            return hit
        raise KeyError(f"COMPONENT_ID_RESOLUTION_FAIL value={val} framework={framework}")

    def resolve_ids(self, row: Any) -> tuple[str, str, str]:
        """Resolve a triplet row into canonical (TV, SVB, EV) expanded IDs."""
        if isinstance(row, dict) or isinstance(row, pd.Series):
            tv_v, svb_v, ev_v = row["truvari"], row["svbenchmark"], row["evalsvcallers"]
        else:
            tv_v, svb_v, ev_v = row.truvari, row.svbenchmark, row.evalsvcallers
        return (
            self.resolve_one(str(tv_v), "TV"),
            self.resolve_one(str(svb_v), "SVB"),
            self.resolve_one(str(ev_v), "EV"),
        )

    def component_vector(self, cid: str, fw: str) -> np.ndarray:
        """Return normalized feature sub-vector for `cid` in `fw`."""
        cid_s = str(cid)
        if cid_s in self.canonical_vectors:
            if self.canonical_framework[cid_s] != fw:
                raise RuntimeError(f"CANONICAL_COMPONENT_FW_FAIL={cid_s}")
            return self.canonical_vectors[cid_s].copy()
        if cid_s not in self.cf.index:
            raise RuntimeError(f"COMPONENT_FEATURE_MISSING={cid_s}")
        r = self.cf.loc[cid_s]
        if normalized_fw(str(r["framework"])) != fw:
            raise RuntimeError(f"COMPONENT_FW_FAIL={cid_s}")
        cols = {"TV": list(TV_X_FEATURES), "SVB": list(SVB_X_FEATURES), "EV": list(EV_X_FEATURES)}[fw]
        x = r[cols].to_numpy(dtype=np.float64)
        if not np.isfinite(x).all():
            raise RuntimeError(f"COMPONENT_NONFINITE={cid_s}")
        return x

    def triplet_vector(self, tv: str, svb: str, ev: str) -> np.ndarray:
        """Concatenate normalized component vectors into a 10D global feature vector."""
        return np.concatenate(
            [
                self.component_vector(tv, "TV"),
                self.component_vector(svb, "SVB"),
                self.component_vector(ev, "EV"),
            ]
        )

    def canonical_component_cache(
        self, observed: pd.DataFrame
    ) -> tuple[dict[str, list[str]], dict[str, list[np.ndarray]]]:
        """Extract cached canonical IDs and feature vectors in first-observed order."""
        ids: dict[str, list[str]] = {"TV": [], "SVB": [], "EV": []}
        seen: dict[str, set[str]] = {"TV": set(), "SVB": set(), "EV": set()}
        for row in observed.itertuples(index=False):
            resolved = self.resolve_ids(row)
            for fw, cid in zip(("TV", "SVB", "EV"), resolved):
                if cid not in seen[fw]:
                    seen[fw].add(cid)
                    ids[fw].append(cid)
        vecs = {
            fw: [self.component_vector(cid, fw) for cid in ids[fw]]
            for fw in ("TV", "SVB", "EV")
        }
        return ids, vecs

    def build_training_X(self, observed: pd.DataFrame) -> np.ndarray:
        """Build full (N, 10) training feature matrix preserving frozen X2601 prefix."""
        if len(observed) < 2601:
            raise RuntimeError(f"TRAINING_ROWS_LT_2601={len(observed)}")
        if len(observed) == 2601:
            return self.x2601.copy()
        expanded_rows = []
        for row in observed.iloc[2601:].itertuples(index=False):
            tv, svb, ev = self.resolve_ids(row)
            expanded_rows.append(self.triplet_vector(tv, svb, ev))
        expanded = np.asarray(expanded_rows, dtype=np.float64).reshape((-1, 10))
        return np.vstack([self.x2601.copy(), expanded])

    def candidate_X(
        self,
        component_id: str,
        framework: str,
        observed: pd.DataFrame | None = None,
        cached_vecs: dict[str, list[np.ndarray]] | None = None,
    ) -> np.ndarray:
        """Build exact Cartesian candidate rows unlocked by `component_id` in `framework`."""
        if cached_vecs is None:
            if observed is None:
                raise ValueError("Provide either observed or cached_vecs")
            _, cached_vecs = self.canonical_component_cache(observed)

        x = self.component_vector(component_id, framework)
        rows: list[np.ndarray] = []
        if framework == "TV":
            for svb in cached_vecs["SVB"]:
                for ev in cached_vecs["EV"]:
                    rows.append(np.concatenate([x, svb, ev]))
        elif framework == "SVB":
            for tv in cached_vecs["TV"]:
                for ev in cached_vecs["EV"]:
                    rows.append(np.concatenate([tv, x, ev]))
        elif framework == "EV":
            for tv in cached_vecs["TV"]:
                for svb in cached_vecs["SVB"]:
                    rows.append(np.concatenate([tv, svb, x]))
        else:
            raise RuntimeError(f"UNKNOWN_FRAMEWORK={framework}")
        arr = np.asarray(rows, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 10 or not np.isfinite(arr).all():
            raise RuntimeError(f"CANDIDATE_X_INVALID={component_id}:{arr.shape}")
        return arr


def fit_or_load_gp(
    X: np.ndarray,
    Y_min: np.ndarray,
    acq_dir: Path | None = None,
    frozen_state_path: Path | None = None,
    frozen_meta_path: Path | None = None,
    num_threads: int = 8,
):
    """Fit or load the exact CPU float64 SingleTaskGP surrogate model."""
    import torch
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from gpytorch.mlls import ExactMarginalLogLikelihood

    torch.set_default_dtype(torch.double)
    torch.set_num_threads(min(int(num_threads), torch.get_num_threads()))

    train_X = torch.tensor(X, dtype=torch.double, device="cpu")
    train_Y = torch.tensor(-Y_min, dtype=torch.double, device="cpu")
    train_Yvar = torch.full_like(train_Y, KNOWN_NOISE_VAR)

    model = SingleTaskGP(
        train_X=train_X,
        train_Y=train_Y,
        train_Yvar=train_Yvar,
        outcome_transform=Standardize(m=2),
    )

    xsha = array_sha256(X)
    ysha = array_sha256(Y_min)

    if frozen_state_path is not None and frozen_meta_path is not None:
        frozen_meta = json.loads(Path(frozen_meta_path).read_text())
        key = frozen_meta.get("model_key", {})
        expected = {
            "X_sha256": xsha,
            "Y_sha256": ysha,
            "training_n": int(len(X)),
            "feature_dim": int(X.shape[1]),
            "objective_dim": 2,
            "known_noise_var": KNOWN_NOISE_VAR,
            "device": "cpu",
            "dtype": "torch.double",
            "fixed_reference": [float(v) for v in FIXED_REF],
        }
        mismatches = {k: (key.get(k), v) for k, v in expected.items() if key.get(k) != v}
        if mismatches:
            raise RuntimeError(f"FROZEN_MODEL_KEY_MISMATCH={mismatches}")
        payload = torch.load(Path(frozen_state_path), map_location="cpu", weights_only=False)
        state_dict = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
        model.load_state_dict(state_dict)
        model.eval()
        return model, 0.0, xsha, ysha

    if acq_dir is not None:
        acq_dir = Path(acq_dir)
        acq_dir.mkdir(parents=True, exist_ok=True)
        meta_file = acq_dir / "gp_state.meta.json"
        state_file = acq_dir / "gp_state.pt"
        if meta_file.is_file() and state_file.is_file():
            meta = json.loads(meta_file.read_text())
            if meta.get("X_sha256") == xsha and meta.get("Y_sha256") == ysha:
                model.load_state_dict(torch.load(state_file, map_location="cpu", weights_only=False))
                model.eval()
                return model, 0.0, xsha, ysha

    torch.manual_seed(0)
    np.random.seed(0)
    t0 = time.time()
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)
    model.eval()
    elapsed = time.time() - t0

    if acq_dir is not None:
        torch.save(model.state_dict(), acq_dir / "gp_state.pt")
        atomic_json(
            {
                "X_sha256": xsha,
                "Y_sha256": ysha,
                "training_rows": int(len(X)),
                "feature_dim": int(X.shape[1]),
                "known_noise_var": KNOWN_NOISE_VAR,
                "fit_seconds": elapsed,
            },
            acq_dir / "gp_state.meta.json",
        )
    return model, elapsed, xsha, ysha


def expected_hv_gain(
    model: Any,
    Xcand: np.ndarray,
    observed_Y: np.ndarray,
    current_hv: float,
    seed: int,
    ref: np.ndarray = FIXED_REF,
    mc_samples: int = MC_SAMPLES,
) -> float:
    """Compute exact joint Monte Carlo expected hypervolume gain for `Xcand`."""
    import torch

    if len(Xcand) == 0:
        return float("-inf")
    Xc = torch.tensor(Xcand, dtype=torch.double, device="cpu")
    torch.manual_seed(int(seed))
    with torch.no_grad():
        posterior = model.posterior(Xc)
        samples_bo = posterior.rsample(sample_shape=torch.Size([mc_samples]))

    samples_min = -samples_bo.detach().cpu().numpy()
    gains = np.zeros(mc_samples, dtype=float)
    for m in range(mc_samples):
        combined = np.vstack([observed_Y, samples_min[m]])
        hv_after = hypervolume_2d_min(combined, ref=ref)
        gains[m] = max(0.0, hv_after - float(current_hv))
    return float(gains.mean())


def rank_acquisition_scores(score_df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Deterministically pick `raw_max` and cost-aware `selected` candidates."""
    if score_df.empty:
        raise RuntimeError("EMPTY_SCORE_TABLE")
    raw_max = score_df.sort_values(
        ["expected_hv_gain", "candidate_order"],
        ascending=[False, True],
        kind="mergesort",
    ).iloc[0]
    selected = score_df.sort_values(
        ["selector_score_ehg_per_second", "expected_hv_gain", "candidate_order"],
        ascending=[False, False, True],
        kind="mergesort",
    ).iloc[0]
    return raw_max, selected


def evaluate_stopping_rules(
    raw_max_ehg: float,
    current_hv: float,
    prior_low_gain_streak: int,
    cumulative_exact_work_seconds: float,
    remaining_candidates_n: int,
    low_gain_threshold: float = LOW_GAIN_THRESHOLD,
    low_gain_patience: int = LOW_GAIN_PATIENCE,
    budget_seconds: float = EXACT_WORK_BUDGET_SECONDS,
) -> dict[str, Any]:
    """Apply the three frozen CACHE-EHVI terminal criteria cleanly."""
    if remaining_candidates_n <= 0:
        return {
            "should_stop": True,
            "reason": "CANDIDATE_EXHAUSTION",
            "relative_max_ehg": 0.0,
            "below_threshold": True,
            "new_streak": int(prior_low_gain_streak),
        }
    if float(cumulative_exact_work_seconds) >= float(budget_seconds):
        return {
            "should_stop": True,
            "reason": "EXACT_WORK_BUDGET_REACHED",
            "relative_max_ehg": float(raw_max_ehg / current_hv) if current_hv > 0 else float("inf"),
            "below_threshold": False,
            "new_streak": int(prior_low_gain_streak),
        }
    rho = float(raw_max_ehg / current_hv) if current_hv > 0 else float("inf")
    below = bool(rho < low_gain_threshold)
    new_streak = int(prior_low_gain_streak) + 1 if below else 0
    if new_streak >= low_gain_patience:
        return {
            "should_stop": True,
            "reason": "LOW_EXPECTED_GAIN_PATIENCE_REACHED",
            "relative_max_ehg": rho,
            "below_threshold": below,
            "new_streak": new_streak,
        }
    return {
        "should_stop": False,
        "reason": None,
        "relative_max_ehg": rho,
        "below_threshold": below,
        "new_streak": new_streak,
    }


def score_all_candidates(
    observed: pd.DataFrame,
    registry: pd.DataFrame,
    feature_encoder: FeatureEncoder,
    iteration: int,
    acq_dir: Path,
    frozen_state_path: Path | None = None,
    frozen_meta_path: Path | None = None,
    partial_checkpoint_every: int = 25,
    num_threads: int = 8,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, dict[str, Any]]:
    """Run one deterministic CACHE-EHVI acquisition scan over all remaining candidates."""
    acq_dir = Path(acq_dir)
    acq_dir.mkdir(parents=True, exist_ok=True)

    X_obs = feature_encoder.build_training_X(observed)
    Y_obs = observed[["D_macro", "W_macro"]].to_numpy(dtype=np.float64)
    if not np.isfinite(X_obs).all() or not np.isfinite(Y_obs).all():
        raise RuntimeError("TRAINING_NONFINITE")
    if len(np.unique(X_obs, axis=0)) != len(X_obs):
        raise RuntimeError("TRAINING_FEATURE_COLLISION")

    current_hv = hypervolume_2d_min(Y_obs, ref=FIXED_REF)
    remaining = remaining_registry(registry, observed)
    cached_maps = component_param_maps(observed)
    unlock_expected = {
        "TV": len(cached_maps["SVB"]) * len(cached_maps["EV"]),
        "SVB": len(cached_maps["TV"]) * len(cached_maps["EV"]),
        "EV": len(cached_maps["TV"]) * len(cached_maps["SVB"]),
    }
    lazy_expected = int(
        sum((remaining["framework"] == fw).sum() * unlock_expected[fw] for fw in ("TV", "SVB", "EV"))
    )
    _, candidate_cache_vecs = feature_encoder.canonical_component_cache(observed)

    model, fit_seconds, xsha, ysha = fit_or_load_gp(
        X_obs,
        Y_obs,
        acq_dir=acq_dir,
        frozen_state_path=frozen_state_path,
        frozen_meta_path=frozen_meta_path,
        num_threads=num_threads,
    )

    score_seed_step = int(iteration) - 1
    if score_seed_step < 0:
        raise RuntimeError(f"NEGATIVE_SCORE_SEED_STEP={score_seed_step}")

    state_sig = {
        "implementation_revision": "lib_cache_ehvi_v3_parity",
        "iteration": int(iteration),
        "score_seed_policy": "historical_scientific_acquisition_constant_iteration_minus_1",
        "score_seed_step": score_seed_step,
        "training_X_sha256": xsha,
        "training_Y_sha256": ysha,
        "candidate_n": int(len(remaining)),
        "current_hv": current_hv,
        "mc_samples": MC_SAMPLES,
        "reference": FIXED_REF.tolist(),
        "frozen_replay": bool(frozen_state_path is not None),
    }

    partial_file = acq_dir / "candidate_scores.partial.tsv"
    partial_meta = acq_dir / "candidate_scores.partial.meta.json"
    scores, done_ids, _ = recover_partial_scores(
        partial_file=partial_file,
        partial_meta=partial_meta,
        state_sig=state_sig,
        remaining=remaining,
        unlock_expected=unlock_expected,
        score_seed_step=score_seed_step,
        framework_cost=FRAMEWORK_COST,
        acquisition_seed=ACQUISITION_SEED,
        mc_samples=MC_SAMPLES,
    )

    tscore = time.time()
    since_checkpoint = 0
    for r in remaining.to_dict("records"):
        cid = str(r["component_id"])
        if cid in done_ids:
            continue
        fw = str(r["framework"])
        Xc = feature_encoder.candidate_X(cid, fw, cached_vecs=candidate_cache_vecs)
        expected_n = int(unlock_expected[fw])
        if Xc.shape != (expected_n, 10):
            raise RuntimeError(f"CANDIDATE_UNLOCK_SHAPE_FAIL={cid}:{Xc.shape}!={expected_n}")
        score_seed = ACQUISITION_SEED * 100000 + score_seed_step * 1000 + int(r["candidate_order"])
        ehg = expected_hv_gain(model, Xc, Y_obs, current_hv, score_seed, ref=FIXED_REF, mc_samples=MC_SAMPLES)
        cost = float(FRAMEWORK_COST[fw])
        rec = {
            "component_id": cid,
            "framework": fw,
            "candidate_order": int(r["candidate_order"]),
            "unlocked_triplet_n": expected_n,
            "score_seed": int(score_seed),
            "mc_samples": MC_SAMPLES,
            "expected_hv_gain": float(ehg),
            "predicted_component_cost_seconds": cost,
            "selector_score_ehg_per_second": float(ehg / cost),
        }
        for f in FW_PARAM_FIELDS[fw]:
            rec[f] = float(r[f])
        scores.append(rec)
        done_ids.add(cid)
        since_checkpoint += 1
        if since_checkpoint >= partial_checkpoint_every or len(scores) == len(remaining):
            atomic_tsv(pd.DataFrame(scores).sort_values("candidate_order"), partial_file)
            atomic_json(state_sig, partial_meta)
            since_checkpoint = 0

    scoring_seconds = time.time() - tscore
    score_df = pd.DataFrame(scores).sort_values("candidate_order").reset_index(drop=True)
    if len(score_df) != len(remaining):
        raise RuntimeError(f"FULL_SCORE_N_FAIL={len(score_df)} expected={len(remaining)}")

    raw_max, selected = rank_acquisition_scores(score_df)
    atomic_tsv(score_df, acq_dir / "all_candidate_scores.tsv.gz", compression="gzip")
    atomic_tsv(
        score_df.sort_values(
            ["selector_score_ehg_per_second", "expected_hv_gain", "candidate_order"],
            ascending=[False, False, True],
        ).head(50),
        acq_dir / "top50_candidate_scores.tsv",
    )

    meta = {
        "iteration": int(iteration),
        "score_seed_policy": "historical_scientific_acquisition_constant_iteration_minus_1",
        "score_seed_step": score_seed_step,
        "training_rows": int(len(observed)),
        "training_X_sha256": xsha,
        "training_Y_sha256": ysha,
        "model_fit_seconds": float(fit_seconds),
        "scoring_seconds": float(scoring_seconds),
        "candidate_n": int(len(remaining)),
        "lazy_prediction_row_n": lazy_expected,
        "unlock_per_framework": unlock_expected,
        "current_hv": float(current_hv),
        "current_pareto_n": int(np.asarray(pareto_mask_2d(Y_obs), dtype=bool).sum()),
        "frozen_replay": bool(frozen_state_path is not None),
        "raw_max_component_id": str(raw_max["component_id"]),
        "raw_max_ehg": float(raw_max["expected_hv_gain"]),
        "selected_component_id": str(selected["component_id"]),
        "selected_framework": str(selected["framework"]),
        "selected_ehg": float(selected["expected_hv_gain"]),
        "selected_score": float(selected["selector_score_ehg_per_second"]),
        "selected_cost": float(selected["predicted_component_cost_seconds"]),
    }
    atomic_json(meta, acq_dir / "acquisition_scan.json")
    return score_df, raw_max, selected, meta
