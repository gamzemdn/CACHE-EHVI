"""Aligned truth and framework-count-independent exact consensus composition."""
from collections import defaultdict
import csv
from dataclasses import dataclass
from itertools import product
import math

from .config import (MAX_BATCH, MAX_EVENTS, MAX_OBSERVATIONS, MAX_SCAN_ROWS,
                     identifier, require)

VERDICTS = {"DETECTED", "MISSED"}


def tsv(path, header):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t", strict=True)
        try:
            require(next(reader, None) == list(header), f"Unexpected TSV header: {path.name}")
            for row_number, row in enumerate(reader, 2):
                require(len(row) == len(header) and all(row), f"Malformed row {row_number}: {path.name}")
                yield row
        except csv.Error as error:
            raise ValueError(f"Malformed TSV row in {path.name}: {error}") from error


@dataclass(frozen=True)
class Truth:
    ids: dict
    groups: tuple
    full_mask: int

    @classmethod
    def read(cls, contract):
        ids, bits = {}, defaultdict(bytearray)
        recognized = set(contract.samples)
        coverage = set(contract.coverage)
        for event, sample, condition, state in tsv(contract.events, ("event_id", "sample", "coverage", "truth")):
            identifier(event)
            require(event not in ids, f"Duplicate event: {event}")
            require(sample in recognized and condition in coverage, f"Undeclared group for event: {event}")
            require(state in {"PRESENT", "ABSENCE", "UNKNOWN"}, f"Invalid truth state for event: {event}")
            require(len(ids) < MAX_EVENTS, "Truth-event limit exceeded")
            byte_index, offset = divmod(len(ids), 8)
            ids[event] = len(ids)
            if state != "UNKNOWN":
                mask = bits[sample, condition, state]
                mask.extend(b"\0" * (byte_index + 1 - len(mask)))
                mask[byte_index] |= 1 << offset
        groups = []
        for (sample, condition, state) in product(contract.samples, contract.coverage, contract.classes):
            mask = int.from_bytes(bits[sample, condition, state], "little")
            require(mask != 0, f"Empty supervised group: {sample}/{condition}/{state}")
            weight = contract.samples[sample] * contract.coverage[condition]
            groups.append((state, mask, mask.bit_count(), weight, contract.classes[state]))
        require(bool(ids) and bool(groups), "Truth table must contain at least one supervised group")
        return cls(ids, tuple(groups), (1 << len(ids)) - 1)

    def mask(self, verdicts):
        require(isinstance(verdicts, dict) and verdicts.keys() == self.ids.keys(),
                "Adapter verdict event IDs do not exactly match truth event IDs")
        packed = bytearray((len(self.ids) + 7) // 8)
        for event, verdict in verdicts.items():
            require(isinstance(verdict, str) and verdict in VERDICTS, f"Unknown verdict for event: {event}")
            if verdict == "DETECTED":
                index, offset = divmod(self.ids[event], 8)
                packed[index] |= 1 << offset
        return int.from_bytes(packed, "little")

    def compose(self, configuration, evaluated):
        consensus_detected, any_detected = self.full_mask, 0
        for cid in configuration:
            mask = evaluated[cid]
            consensus_detected &= mask
            any_detected |= mask
        consensus_missed = self.full_mask ^ any_detected
        cells = defaultdict(list)
        for state, mask, count, weight, _ in self.groups:
            correct_mask, wrong_mask = ((consensus_detected, consensus_missed) if state == "PRESENT"
                                        else (consensus_missed, consensus_detected))
            correct, wrong = (mask & correct_mask).bit_count(), (mask & wrong_mask).bit_count()
            for metric, count_ in (("C", correct), ("D", count - correct - wrong), ("W", wrong)):
                cells[state, metric].append(weight * count_ / count)
        by_class = {f"{state}_{metric}_macro": math.fsum(values)
                    for (state, metric), values in cells.items()}
        class_weights = {state: weight for state, _, _, _, weight in self.groups}
        outcomes = {f"{metric}_macro": math.fsum(weight * by_class[f"{state}_{metric}_macro"]
                                                for state, weight in class_weights.items()) for metric in "CDW"}
        require(abs(math.fsum(outcomes.values()) - 1.0) <= 1e-12, "C/D/W conservation failed")
        return {"components": list(configuration), **by_class, **outcomes}


def candidate_batches(contract, caches):
    """Use counts first and form only one candidate's unlocked product when needed."""
    cache_sizes = [len(c) for c in caches]
    total = math.prod(cache_sizes)
    remaining = []
    counts = {}
    for f, current in zip(contract.frameworks, caches, strict=True):
        cached = set(current)
        missing = [component for component in f.components if component.id not in cached]
        if missing:
            counts[f.name] = total // len(cached)
            remaining.extend(missing)
    for name, count in counts.items():
        require(count <= MAX_BATCH, f"Joint candidate batch exceeds {MAX_BATCH}: {name}")
        require(total + count <= MAX_OBSERVATIONS,
                f"Observation limit ({MAX_OBSERVATIONS}) exceeded after next unlock: {name}")
    require(sum(counts[c.framework] for c in remaining) <= MAX_SCAN_ROWS,
            f"Candidate scan exceeds {MAX_SCAN_ROWS:,} feature rows")
    return remaining, counts


def unlocked(frameworks, caches, component):
    return product(*((component.id,) if f.name == component.framework else cache
                      for f, cache in zip(frameworks, caches, strict=True)))
