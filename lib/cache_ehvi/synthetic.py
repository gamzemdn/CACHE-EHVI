"""Small, fictional inputs used exclusively by the SMOKE workflow."""


import numpy as np
import pandas as pd

from .checkpoint import read_tsv_auto
from .optimizer import FW_PARAM_FIELDS, FeatureEncoder, normalized_fw


def load_synthetic_registry(path):
    registry = read_tsv_auto(path)
    expected = {"component_id", "framework"} | {p for names in FW_PARAM_FIELDS.values() for p in names}
    if set(registry.columns) != expected or not registry["component_id"].is_unique:
        raise ValueError("INVALID_SYNTHETIC_REGISTRY")
    counts = registry["framework"].value_counts().to_dict()
    if counts != {"TV": 4, "SVB": 4, "EV": 4}:
        raise ValueError("INVALID_SYNTHETIC_REGISTRY_COUNTS")
    return registry


class SyntheticFeatureEncoder(FeatureEncoder):
    """Provide synthetic 4+4+2 vectors while retaining canonical unlock order."""

    def __init__(self, registry):
        self.valid_ids_by_fw = {}
        self.canonical_framework = {}
        self.canonical_vectors = {}
        for row in registry.to_dict("records"):
            cid, framework = str(row["component_id"]), normalized_fw(row["framework"])
            values = np.array([row[name] for name in FW_PARAM_FIELDS[framework]], dtype=np.float64)
            if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
                raise ValueError("INVALID_SYNTHETIC_FEATURES")
            self.canonical_framework[cid] = framework
            self.canonical_vectors[cid] = values
            self.valid_ids_by_fw.setdefault(framework, set()).add(cid)
        self._legacy_lookup = {}

    def build_training_X(self, observed):
        return np.asarray(
            [self.triplet_vector(*self.resolve_ids(row)) for row in observed.itertuples(index=False)],
            dtype=np.float64,
        )


def synthetic_metrics(tv_cfg, svb_cfg, ev_cfg, use_new_tv=False):
    """Fictional arithmetic for testing the container format and exact commit."""
    tv, svb, ev = (int(tv_cfg[3:]), int(svb_cfg[4:]), int(ev_cfg[3:]))
    d = (9 - (tv + svb + ev) + 2 * int((tv + ev) % 3 == 0)) * 0.0014 + 0.010
    w = 0.375 - 0.005 * (2 * tv + svb + ev) + 0.003 * ((svb + ev) % 2)
    c = 1.0 - d - w
    total = 391816.0  # Required by the production row-format integrity check.
    return {
        "C_macro": c,
        "D_macro": d,
        "W_macro": w,
        "PRESENT_C_macro": c,
        "PRESENT_D_macro": d,
        "PRESENT_W_macro": w,
        "ABSENCE_C_macro": c,
        "ABSENCE_D_macro": d,
        "ABSENCE_W_macro": w,
        "weighted_C_total": c * total,
        "weighted_D_total": d * total,
        "weighted_W_total": w * total,
        "weighted_total": total,
    }
