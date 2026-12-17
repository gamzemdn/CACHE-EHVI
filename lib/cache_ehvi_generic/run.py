"""Run the generic optimization and reconstruct committed state on resume."""
from itertools import product
import math
import re

import numpy as np

from lib.cache_ehvi.composition import hypervolume_2d_min
from lib.cache_ehvi.optimizer import evaluate_stopping_rules

from .acquisition import Acquisition
from .adapters import load_adapters
from .checkpoint import TIP, commit, identity, input_digests, output_lock, recover, write_tip
from .config import fields, number, require
from .objectives import Truth, candidate_batches, unlocked

MASK = re.compile(r"0x[0-9a-f]+")


class State:
    def __init__(self, contract, truth):
        self.contract = contract
        self.truth = truth
        self.components = contract.components
        self.masks = {}
        self.observations = []
        self.work = []
        self.caches = [list(c) for c in contract.initial]
        self.streak = 0
        self.steps = 0
        self.terminal = None

    def exact_work(self):
        return math.fsum(self.work)

    def compositions(self, combinations, masks):
        return [self.truth.compose(config, masks) for config in combinations]

    def checked_evaluation(self, record):
        fields(record, ("component_id", "mask", "measured_work_seconds", "provenance"))
        cid = record["component_id"]
        require(cid in self.components and cid not in self.masks, "Duplicate/unknown evaluated component")
        mask_text = record["mask"]
        require(isinstance(mask_text, str) and len(mask_text) <= 2 + (len(self.truth.ids) + 3) // 4
                and MASK.fullmatch(mask_text), "Invalid evaluated component mask")
        mask = int(mask_text, 16)
        require(0 <= mask <= self.truth.full_mask, "Evaluated mask exceeds truth universe")
        require(isinstance(record["provenance"], dict) and record["provenance"], "Evaluation provenance missing")
        return cid, mask, number(record["measured_work_seconds"], "exact work", 0, 1e12)

    def checked_gate(self, gate):
        fields(gate, ("should_stop", "reason", "relative_max_ehg", "below_threshold", "new_streak"))
        require(type(gate["should_stop"]) is bool, "Invalid gate stop flag")
        require(gate["reason"] is None or isinstance(gate["reason"], str), "Invalid gate reason")
        if gate["relative_max_ehg"] is not None:
            number(gate["relative_max_ehg"], "relative_max_ehg", 0, 1e300)
        require(gate["below_threshold"] is None or type(gate["below_threshold"]) is bool, "Invalid gate threshold flag")
        require(type(gate["new_streak"]) is int and gate["new_streak"] >= 0, "Invalid gate streak")
        return gate

    def checked_proposal(self, proposal):
        required_keys = ("selected", "raw_max", "gate", "candidates", "baseline_hv",
                         "hv_evaluations", "cholesky_calls", "training_x_sha256", "training_y_sha256", "fit_seconds")
        optional_keys = ("strategy", "selected_ehg", "selected_score_per_second", "selected_cost_prior_seconds",
                         "selected_unlocked_configurations", "raw_max_ehg", "diagnostics")
        fields(proposal, required_keys, optional_keys)
        if "strategy" in proposal:
            require(proposal["strategy"] == self.contract.settings.strategy, "Proposal strategy mismatch")
        selected = proposal["selected"]
        raw_max = proposal["raw_max"]
        require(selected in self.components and selected not in self.masks, "Invalid proposal selected component")
        require(raw_max in self.components and raw_max not in self.masks, "Invalid proposal raw_max component")
        self.checked_gate(proposal["gate"])
        candidates = proposal["candidates"]
        require(isinstance(candidates, list) and bool(candidates), "Proposal candidates missing")
        seen = set()
        for entry in candidates:
            require(isinstance(entry, dict) and entry.get("component_id") in self.components
                    and entry["component_id"] not in self.masks and entry["component_id"] not in seen,
                    "Invalid candidate entry in committed proposal")
            seen.add(entry["component_id"])
        require(selected in seen and raw_max in seen, "Proposal winners missing from candidate list")
        return proposal

    def add(self, payload):
        require(self.terminal is None, "Checkpoint appears after a terminal record")
        kind = payload["kind"]
        if kind == "initial":
            fields(payload, ("kind", "contract", "evaluations", "observations"))
            require(not self.observations, "Duplicated initial checkpoint")
            expected = [cid for cache in self.caches for cid in cache]
            require([entry["component_id"] for entry in payload["evaluations"]] == expected, "Initial cache does not match configuration")
            for record in payload["evaluations"]:
                cid, mask, _ = self.checked_evaluation(record)
                self.masks[cid] = mask
            expected_rows = self.compositions(product(*self.caches), self.masks)
        elif kind == "step":
            fields(payload, ("kind", "proposal", "evaluation", "observations"))
            require(bool(self.observations), "Step precedes initial checkpoint")
            proposal = self.checked_proposal(payload["proposal"])
            cid, mask, work = self.checked_evaluation(payload["evaluation"])
            require(proposal["selected"] == cid and proposal["gate"]["should_stop"] is False, "Step does not match proposal")
            component = self.components[cid]
            self.masks[cid] = mask
            expected_rows = self.compositions(unlocked(self.contract.frameworks, self.caches, component), self.masks)
            f = next(i for i, framework in enumerate(self.contract.frameworks) if framework.name == component.framework)
            self.caches[f].append(cid)
            self.steps += 1
            self.streak = proposal["gate"]["new_streak"]
            self.work.append(work)
        else:
            fields(payload, ("kind", "proposal", "gate"))
            require(kind == "terminal" and bool(self.observations), "Invalid terminal checkpoint")
            gate = self.checked_gate(payload["gate"])
            require(gate["should_stop"] is True, "Terminal checkpoint must stop optimization")
            if payload["proposal"] is not None:
                proposal = self.checked_proposal(payload["proposal"])
                require(proposal["gate"] == gate, "Terminal gate differs from proposal gate")
            self.terminal = gate
            return
        require(expected_rows == payload["observations"], "Committed observations differ from exact recomposition")
        self.observations.extend(expected_rows)
        require(len({tuple(row["components"]) for row in self.observations}) == len(self.observations),
                "Duplicate configuration in committed observations")

    def preterminal(self):
        n = len(self.components) - len(self.masks)
        settings = self.contract.settings
        if n and self.exact_work() < settings.budget and self.steps < settings.max_steps:
            return None
        points = np.asarray([[row["D_macro"], row["W_macro"]] for row in self.observations])
        ref = np.asarray(settings.reference)
        hv = hypervolume_2d_min(points, ref=ref)
        if n and self.exact_work() < settings.budget:
            return {"should_stop": True, "reason": "MAX_STEPS_REACHED", "relative_max_ehg": None,
                    "below_threshold": None, "new_streak": self.streak}
        gate = evaluate_stopping_rules(0, hv, self.streak, self.exact_work(), n,
                                       settings.threshold, settings.patience, settings.budget)
        # No candidate score was evaluated for this pre-fit decision.
        gate["relative_max_ehg"] = None
        return gate


def evaluation(adapters, component):
    answer = adapters[component.framework].evaluate(component)
    return {"component_id": component.id, "mask": hex(answer.mask),
            "measured_work_seconds": answer.seconds, "provenance": answer.provenance}


def execute(contract, *, resume=False, step_limit=None, validate_only=False):
    from .config import digest_file

    inputs = input_digests(contract)

    def verify_inputs():
        require(inputs == input_digests(contract) and contract.config_sha256 == digest_file(contract.config),
                "Run inputs changed during validation or execution")

    truth = Truth.read(contract)
    adapters = load_adapters(contract, truth)
    verify_inputs()
    fingerprint, metadata = identity(contract, inputs)
    state = State(contract, truth)
    if validate_only:
        candidate_batches(contract, state.caches)
        return {"status": "VALID", "frameworks": len(contract.frameworks), "components": len(state.components),
                "feature_width": contract.width, "events": len(truth.ids), "run_sha256": fingerprint}

    with output_lock(contract.output) as output_fd:
        parent, index = None, 0
        unacknowledged = False
        for record, parent, unacknowledged in recover(contract.output, fingerprint, resume=resume):
            if index == 0:
                require(record.get("kind") == "initial" and
                        record.get("contract", {}).get("config_sha256") == contract.config_sha256,
                        "Missing or incompatible initial checkpoint metadata")
            state.add(record)
            index += 1
        if unacknowledged:
            verify_inputs()
            write_tip(contract.output, output_fd, fingerprint, index - 1, parent)

        def append(payload):
            nonlocal parent, index
            verify_inputs()
            state.add(payload)
            parent = commit(contract.output, output_fd, fingerprint, index, parent, payload)
            index += 1

        if index == 0:
            candidate_batches(contract, state.caches)
            if not (contract.output / TIP).exists():
                write_tip(contract.output, output_fd, fingerprint, -1, None)
            records = [evaluation(adapters, state.components[cid]) for cache in state.caches for cid in cache]
            masks = {row["component_id"]: int(row["mask"], 16) for row in records}
            append({"kind": "initial", "contract": metadata, "evaluations": records,
                    "observations": state.compositions(product(*state.caches), masks)})
        initial_steps = state.steps
        while state.terminal is None:
            before_fit = state.preterminal()
            if before_fit is not None:
                append({"kind": "terminal", "proposal": None, "gate": before_fit})
                break
            if step_limit is not None and state.steps - initial_steps >= step_limit:
                break
            verify_inputs()
            acquisition = Acquisition(contract, state.caches, state.observations)
            proposal = acquisition.score(contract.settings.strategy, state.steps + 1, state.streak, state.exact_work())
            if proposal["gate"]["should_stop"]:
                append({"kind": "terminal", "proposal": proposal, "gate": proposal["gate"]})
                break
            chosen = state.components[proposal["selected"]]
            record = evaluation(adapters, chosen)
            masks = {**state.masks, chosen.id: int(record["mask"], 16)}
            observations = state.compositions(unlocked(contract.frameworks, state.caches, chosen), masks)
            append({"kind": "step", "proposal": proposal, "evaluation": record, "observations": observations})
        return {"status": "COMPLETE" if state.terminal is not None else "PAUSED",
                "steps": state.steps, "observations": len(state.observations),
                "measured_work_seconds": state.exact_work(), "last_receipt_sha256": parent,
                "run_sha256": fingerprint, "stop": state.terminal}
