"""Read standardized verdicts or invoke a digest-pinned trusted adapter."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import subprocess
import tempfile

from .config import (MAX_VERDICT_CELLS, canonical_json, digest_file, fields, number,
                     parse_json, require)
from .objectives import tsv


@dataclass(frozen=True)
class Evaluated:
    mask: int
    seconds: float
    provenance: dict


class Precomputed:
    def __init__(self, contract, framework, truth):
        self.files = framework.adapter
        component_ids = {c.id for c in framework.components}
        require(len(component_ids) * len(truth.ids) <= MAX_VERDICT_CELLS,
                f"Precomputed verdict cell limit exceeded: {framework.name}")
        observed = {cid: {} for cid in component_ids}
        v_path = self.files["verdicts"]
        for cid, eid, verdict in tsv(v_path, ("component_id", "event_id", "verdict")):
            require(cid in observed and eid in truth.ids, f"Unknown component or event in {v_path.name}")
            require(eid not in observed[cid], f"Duplicate verdict pair: {cid}/{eid}")
            observed[cid][eid] = verdict
        self.masks = {cid: truth.mask(values) for cid, values in observed.items()}
        self.work = {}
        w_path = self.files["work"]
        for cid, value in tsv(w_path, ("component_id", "measured_work_seconds")):
            require(cid in component_ids and cid not in self.work, f"Invalid work row for {cid}")
            self.work[cid] = number(float(value), "exact work", 0, 1e12)
        require(component_ids == self.work.keys(), f"Missing measured work records: {framework.name}")
        self.identity = {"adapter": "precomputed", "verdicts_sha256": digest_file(v_path), "work_sha256": digest_file(w_path)}

    def evaluate(self, component):
        return Evaluated(self.masks[component.id], self.work[component.id], self.identity)


class Executable:
    def __init__(self, contract, framework, truth):
        self.adapter = framework.adapter
        self.truth = truth
        self.events = contract.events
        self.inputs = {"truth": self.events, **{f"input:{k}": v for k, v in self.adapter["inputs"].items()}}
        self.digests = {k: digest_file(path) for k, path in self.inputs.items()}

    def verify_inputs(self):
        require(all(digest_file(p) == self.digests[k] for k, p in self.inputs.items()),
                "Trusted adapter input changed during execution")
        require(digest_file(self.adapter["executable"]) == self.adapter["sha256"], "Trusted adapter executable changed")

    def evaluate(self, component):
        self.verify_inputs()
        request = {
            "schema_version": 1, "framework": component.framework, "component_id": component.id,
            "parameters": component.parameters, "truth_tsv": str(self.events),
            "inputs": {k: str(p) for k, p in self.adapter["inputs"].items()},
        }
        request["evaluation_sha256"] = hashlib.sha256(canonical_json({
            "component_id": component.id, "parameters": component.parameters,
            "inputs": self.digests, "executable": self.adapter["sha256"],
        })).hexdigest()
        with tempfile.TemporaryDirectory(prefix="cache-ehvi-adapter-") as scratch:
            out = Path(scratch) / "response.json"
            with out.open("wb") as stream:
                try:
                    subprocess.run([str(self.adapter["executable"])], input=canonical_json(request), stdout=stream,
                                   stderr=subprocess.DEVNULL, check=True, cwd=scratch,
                                   timeout=self.adapter["timeout_seconds"])
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                    raise ValueError(f"Trusted adapter failed for {component.id}: {type(error).__name__}") from error
            require(out.stat().st_size <= 16_000_000, "Adapter response exceeds 16 MB")
            response = fields(parse_json(out.read_bytes()),
                              ("schema_version", "component_id", "verdicts", "measured_work_seconds", "provenance"))
        self.verify_inputs()
        require(type(response["schema_version"]) is int and response["schema_version"] == 1, "Adapter protocol version differs")
        require(response["component_id"] == component.id, "Adapter returned the wrong component identity")
        provenance = response["provenance"]
        require(isinstance(provenance, dict) and bool(provenance), "Adapter must report provenance")
        return Evaluated(self.truth.mask(response["verdicts"]),
                         number(response["measured_work_seconds"], "exact work", 0, 1e12),
                         {"adapter": "executable", "executable_sha256": self.adapter["sha256"],
                          "input_digests": self.digests, "reported": provenance})


def load_adapters(contract, truth):
    return {f.name: (Precomputed if f.adapter["kind"] == "precomputed" else Executable)(contract, f, truth)
            for f in contract.frameworks}
