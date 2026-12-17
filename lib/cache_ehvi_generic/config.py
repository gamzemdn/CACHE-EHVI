"""Versioned input and registry contracts for the generic workflow."""
from dataclasses import dataclass
import os
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import re

IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}")
SHA256 = re.compile(r"[0-9a-f]{64}")
MAX_COMPONENTS = 1000  # Fixed seed stride in the published selectors.
MAX_FRAMEWORKS = 32
MAX_FEATURES = 256
MAX_OBSERVATIONS = 50_000
MAX_BATCH = 4_096
MAX_SCAN_ROWS = 2_000_000
MAX_EVENTS = 1_000_000
MAX_SUPERVISED_GROUPS = 256
MAX_VERDICT_CELLS = 50_000_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical_json(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def parse_json(data):
    def unique(items):
        result = {}
        for key, value in items:
            require(key not in result, f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def invalid(value):
        raise ValueError(f"Non-finite JSON constant: {value}")

    return json.loads(data, object_pairs_hook=unique, parse_constant=invalid)


def fields(value, required, optional=()):
    require(isinstance(value, dict), "Expected a JSON object")
    require(not (set(required) - value.keys()) and not (value.keys() - set(required) - set(optional)),
            f"Invalid object fields: expected {', '.join(required)}; got {', '.join(value)}")
    return value


def sequence(value, label):
    require(isinstance(value, list) and value, f"{label} must be a nonempty array")
    return value


def identifier(value):
    require(isinstance(value, str) and IDENTIFIER.fullmatch(value), f"Invalid identifier: {value!r}")
    return value


def integer(value, label, lower, upper):
    require(type(value) is int and lower <= value <= upper, f"{label} must be an integer in [{lower}, {upper}]")
    return value


def number(value, label, lower, upper):
    require(type(value) in (int, float) and math.isfinite(value) and lower <= value <= upper,
            f"{label} must be a finite number in [{lower}, {upper}]")
    return float(value)


def boolean(value, label):
    require(type(value) is bool, f"{label} must be a boolean")
    return value


def description_text(value, label):
    require(isinstance(value, str) and 0 < len(value) <= 512 and value.isprintable(),
            f"{label} must be a printable string of at most 512 characters")
    return value


def data_path(base, value):
    require(isinstance(value, str) and value and "\0" not in value, "Invalid input file path")
    path = (base / value).resolve(strict=True)
    require(path.is_file(), f"Expected a regular input file: {path}")
    return path


def weights(value, label):
    require(isinstance(value, dict) and value, f"{label} must be a nonempty weight object")
    items = {identifier(k): number(v, label, 1e-12, 1) for k, v in sorted(value.items())}
    total = math.fsum(items.values())
    require(abs(total - 1.0) <= 1e-12, f"{label} must sum to one")
    return {key: weight / total for key, weight in items.items()}


@dataclass(frozen=True)
class Parameter:
    name: str
    kind: str
    values: tuple

    def encode(self, value):
        if self.kind == "categorical":
            return tuple(float(value == item) for item in self.values)
        lo, hi = min(self.values), max(self.values)
        return (0.0 if lo == hi else (value - lo) / (hi - lo),)


@dataclass(frozen=True)
class Component:
    id: str
    framework: str
    order: int
    parameters: dict
    features: tuple


@dataclass(frozen=True)
class Framework:
    name: str
    parameters: tuple
    components: tuple
    initial: tuple
    cost_prior: float
    adapter: dict
    description: str = ""
    synthetic_demonstration: bool = False


@dataclass(frozen=True)
class Settings:
    strategy: str
    reference: tuple
    seed: int
    budget: float
    threshold: float
    patience: int
    max_steps: int


@dataclass(frozen=True)
class Contract:
    config: Path
    config_sha256: str
    events: Path
    output: Path
    frameworks: tuple
    samples: dict
    coverage: dict
    classes: dict
    settings: Settings
    files: dict
    description: str = ""

    @property
    def components(self):
        return {c.id: c for f in self.frameworks for c in f.components}

    @property
    def initial(self):
        return tuple(f.initial for f in self.frameworks)

    @property
    def width(self):
        return sum(len(f.components[0].features) for f in self.frameworks)


def parameter_value(kind, value):
    if kind == "integer":
        return integer(value, "grid value", -(2**53), 2**53)
    if kind == "numeric":
        return number(value, "grid value", -1e100, 1e100)
    require(kind == "categorical", f"Unsupported parameter type: {kind}")
    require(isinstance(value, str) and 0 < len(value) <= 128 and value.isprintable(), "Invalid categorical value")
    return value


def parse_parameter(raw):
    fields(raw, ("name", "type", "values"))
    kind = raw["type"]
    values = tuple(parameter_value(kind, value) for value in sequence(raw["values"], "grid"))
    require(len(set(values)) == len(values), "Grid contains duplicate values")
    p = Parameter(identifier(raw["name"]), kind, values)
    if kind == "categorical":
        require(len(values) <= MAX_FEATURES, "Categorical grid exceeds feature dimension limit")
    else:
        require(len({p.encode(value) for value in values}) == len(values), f"Float64 feature collision: {p.name}")
    return p


def parse_adapter(raw, base, trusted):
    fields(raw, ("kind",), ("verdicts", "work", "executable", "sha256", "inputs", "timeout_seconds"))
    if raw["kind"] == "precomputed":
        fields(raw, ("kind", "verdicts", "work"))
        paths = {key: data_path(base, raw[key]) for key in ("verdicts", "work")}
        return {"kind": "precomputed", **paths}, paths
    require(raw["kind"] == "executable", "Unknown adapter kind")
    fields(raw, ("kind", "executable", "sha256"), ("inputs", "timeout_seconds"))
    require(trusted, "Executable adapter requires explicit --trust-executables")
    exe = data_path(base, raw["executable"])
    require(os.access(exe, os.X_OK), "Trusted adapter must be an executable file")
    expected = raw["sha256"]
    require(isinstance(expected, str) and SHA256.fullmatch(expected)
            and digest_file(exe) == expected, f"Executable adapter digest mismatch: {exe.name}")
    inputs = raw.get("inputs", {})
    require(isinstance(inputs, dict), "Adapter inputs must be an object")
    paths = {identifier(k): data_path(base, v) for k, v in sorted(inputs.items())}
    timeout = integer(raw.get("timeout_seconds", 60), "adapter timeout", 1, 3600)
    return ({"kind": "executable", "executable": exe, "sha256": expected,
             "inputs": paths, "timeout_seconds": timeout},
            {"executable": exe, **{f"input:{name}": path for name, path in paths.items()}})


def make_framework(raw, order, base, trusted):
    fields(raw, ("name", "parameters", "cost_prior_seconds", "initial_components", "adapter"),
           ("components", "description", "synthetic_demonstration"))
    name = identifier(raw["name"])
    desc = description_text(raw["description"], f"description for {name}") if "description" in raw else ""
    synthetic_demo = boolean(raw["synthetic_demonstration"], f"synthetic_demonstration for {name}") if "synthetic_demonstration" in raw else False
    params = tuple(parse_parameter(item) for item in sequence(raw["parameters"], "parameters"))
    names = tuple(p.name for p in params)
    width = sum(len(p.values) if p.kind == "categorical" else 1 for p in params)
    require(width <= MAX_FEATURES, f"Feature dimension exceeds 256 in {name}")
    require(len(set(names)) == len(names), f"Duplicate parameter name in {name}")
    if "components" in raw:
        definitions = []
        for item in sequence(raw["components"], "valid components"):
            fields(item, ("id", "parameters"))
            values = fields(item["parameters"], names)
            grid = tuple(parameter_value(p.kind, values[p.name]) for p in params)
            require(all(v in p.values for v, p in zip(grid, params, strict=True)), "Component value outside declared grid")
            definitions.append((identifier(item["id"]), grid))
    else:
        count = math.prod(len(p.values) for p in params)
        require(order + count <= MAX_COMPONENTS, f"Component limit exceeded by automatic grid for {name}")
        definitions = [(identifier(f"{name}.{i:04d}"), values)
                       for i, values in enumerate(product(*(p.values for p in params)), 1)]
    require(order + len(definitions) <= MAX_COMPONENTS, "Registry exceeds 1,000 components")
    require(len({d[0] for d in definitions}) == len({d[1] for d in definitions}) == len(definitions),
            f"Duplicate component identity or parameter combination in {name}")
    components = tuple(
        Component(cid, name, i, dict(zip(names, values, strict=True)),
                  tuple(x for p, v in zip(params, values, strict=True) for x in p.encode(v)))
        for i, (cid, values) in enumerate(definitions, order)
    )
    require(len({c.features for c in components}) == len(components), f"Component feature encoding collision in {name}")
    supplied = tuple(identifier(value) for value in sequence(raw["initial_components"], "initial components"))
    valid_ids = {c.id for c in components}
    require(len(set(supplied)) == len(supplied) and set(supplied) <= valid_ids, f"Invalid initial cache in {name}")
    cost = number(raw["cost_prior_seconds"], "cost prior", 1e-12, 1e12)
    adapter, paths = parse_adapter(raw["adapter"], base, trusted)
    return Framework(name, params, components, supplied, cost, adapter, desc, synthetic_demo), paths


def read_contract(path, *, trust_executables=False):
    path = path.resolve(strict=True)
    require(path.is_file() and path.stat().st_size <= 2_000_000, "Configuration must be a JSON file under 2 MB")
    data = path.read_bytes()
    raw = fields(parse_json(data), ("schema_version", "events", "output", "frameworks", "aggregation", "acquisition"),
                 ("description",))
    require(type(raw["schema_version"]) is int and raw["schema_version"] == 1, "Unsupported generic input schema version")
    desc = description_text(raw["description"], "config description") if "description" in raw else ""
    base = path.parent
    events = data_path(base, raw["events"])
    out = raw["output"]
    require(isinstance(out, str) and out and "\0" not in out, "Invalid output directory")
    raw_out = base / out
    require(not raw_out.is_symlink(), "Output directory cannot be a symlink")
    output = raw_out.resolve()
    require(not output.exists() or output.is_dir(), f"Output path must be a directory: {output}")
    aggregation = fields(raw["aggregation"], ("samples", "coverage", "classes"))
    samples, coverage, classes = (weights(aggregation[k], k) for k in ("samples", "coverage", "classes"))
    require(len(samples) * len(coverage) * 2 <= MAX_SUPERVISED_GROUPS, "Supervised group limit exceeds 256")
    require(set(classes) == {"PRESENT", "ABSENCE"}, "Class weights require PRESENT and ABSENCE")
    items = sequence(raw["frameworks"], "frameworks")
    require(2 <= len(items) <= MAX_FRAMEWORKS, f"Expected 2–{MAX_FRAMEWORKS} frameworks")
    frameworks, files, order = [], {"events": events}, 0
    for item in items:
        framework, paths = make_framework(item, order, base, trust_executables)
        require(framework.name not in {f.name for f in frameworks}, "Duplicate framework name")
        frameworks.append(framework)
        order += len(framework.components)
        files.update({f"{framework.name}:{key}": value for key, value in paths.items()})
    require(len({c.id for f in frameworks for c in f.components}) == order, "Component IDs must be globally unique")
    initial_count = math.prod(len(f.initial) for f in frameworks)
    require(2 <= initial_count <= MAX_OBSERVATIONS, f"Initial cache must produce 2–{MAX_OBSERVATIONS:,} observations")
    require(not any(p == output or p.is_relative_to(output) for p in [path, *files.values()]),
            "Output directory cannot own an input")
    a = fields(raw["acquisition"], ("strategy", "reference", "seed", "budget_seconds",
                                    "low_gain_threshold", "low_gain_patience", "max_steps"))
    require(a["strategy"] in ("b1", "b4_exact"), "Supported strategies are b1 and b4_exact")
    ref = sequence(a["reference"], "reference")
    require(len(ref) == 2, "Reference needs two coordinates ordered D, W")
    settings = Settings(a["strategy"], tuple(number(x, "reference", 1e-9, 2) for x in ref),
                        integer(a["seed"], "seed", 0, 1_000_000),
                        number(a["budget_seconds"], "budget", 1e-12, 1e15),
                        number(a["low_gain_threshold"], "low-gain threshold", 0, 1),
                        integer(a["low_gain_patience"], "patience", 1, 1000),
                        integer(a["max_steps"], "max_steps", 1, 1000))
    c = Contract(path, hashlib.sha256(data).hexdigest(), events, output, tuple(frameworks),
                 samples, coverage, classes, settings, files, desc)
    require(c.width <= MAX_FEATURES, "Feature dimension exceeds 256")
    return c
