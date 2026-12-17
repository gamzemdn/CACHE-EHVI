"""Immutable, chained local-filesystem checkpoints for generic runs."""
from contextlib import contextmanager
import fcntl
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import platform
import re
import tempfile

from . import VERSION
from .config import canonical_json, digest_file, fields, parse_json, require

ENTRY = re.compile(r"checkpoint-(\d{4})")
TIP = "latest.json"
ATTEMPT = re.compile(r"\.attempt-[A-Za-z0-9_]+")


def input_digests(contract):
    return {name: digest_file(path) for name, path in sorted(contract.files.items())}


def identity(contract, inputs):
    root = Path(__file__).resolve().parents[2]
    files = [*Path(__file__).resolve().parent.glob("*.py"),
             *(root / "lib/cache_ehvi").glob("*.py"),
             *(root / "experimental/cache_ehvi_exp").glob("*.py"),
             root / "bin/run_generic.py", root / "envs/linux-x86_64-py311.lock",
             root / "generic.nf", root / "main.nf", root / "nextflow.config",
             root / "schemas/generic-config.schema.json", root / "schemas/params.schema.json"]
    payload = {
        "version": VERSION, "checkpoint_schema": 1, "config_sha256": contract.config_sha256,
        "inputs": inputs, "strategy": contract.settings.strategy,
        "scientific_settings": {
            "reference": contract.settings.reference,
            "seed": contract.settings.seed,
            "budget_seconds": contract.settings.budget,
            "low_gain_threshold": contract.settings.threshold,
            "low_gain_patience": contract.settings.patience,
            "max_steps": contract.settings.max_steps,
            "aggregation": {
                "samples": contract.samples,
                "coverage": contract.coverage,
                "classes": contract.classes,
            },
        },
        "frameworks": [
            {
                "name": f.name,
                "cost_prior_seconds": f.cost_prior,
                "initial_components": f.initial,
                "synthetic_demonstration": f.synthetic_demonstration,
                "adapter_kind": f.adapter["kind"],
            }
            for f in contract.frameworks
        ],
        "registry": [{"id": c.id, "framework": c.framework, "order": c.order, "parameters": c.parameters,
                      "features": c.features} for c in contract.components.values()],
        "sources": {p.relative_to(root).as_posix(): digest_file(p) for p in sorted(files)},
        "runtime": {"python": platform.python_version(), "architecture": platform.machine(),
                    **{p: version(p) for p in ("torch", "botorch", "gpytorch", "numpy", "pandas", "scipy")}},
    }
    return hashlib.sha256(canonical_json(payload)).hexdigest(), payload


@contextmanager
def output_lock(output):
    require(not output.is_symlink(), "Output directory cannot be a symlink")
    output.mkdir(parents=True, exist_ok=True)
    require(not output.is_symlink() and output.is_dir(), "Output path must be a directory")
    fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Another generic run owns this output directory") from error
        yield fd
    finally:
        os.close(fd)


def write_tip(output, fd, fingerprint, index, receipt_digest):
    """Record the latest acknowledged commit to detect accidental tail loss."""
    temporary = Path(tempfile.mkdtemp(dir=output, prefix=".attempt-"))
    candidate = temporary / TIP
    with candidate.open("xb") as stream:
        stream.write(canonical_json({"index": index, "receipt_sha256": receipt_digest, "run_sha256": fingerprint}))
        stream.flush()
        os.fsync(stream.fileno())
    candidate.replace(output / TIP)
    os.fsync(fd)
    temporary.rmdir()


def recover(output, fingerprint, *, resume):
    entries = []
    tip_path = output / TIP
    require(not tip_path.is_symlink(), "Invalid generic checkpoint tip")
    tip = fields(parse_json(tip_path.read_bytes()), ("index", "receipt_sha256", "run_sha256")) if tip_path.exists() else None
    for path in sorted(output.iterdir()):
        if path == tip_path:
            continue
        require(not path.is_symlink() and path.is_dir(), f"Unrecognized generic output member: {path.name}")
        if ATTEMPT.fullmatch(path.name):
            continue  # Incomplete preparations cannot become commits.
        match = ENTRY.fullmatch(path.name)
        require(match is not None, f"Unrecognized checkpoint directory: {path.name}")
        entries.append(path)
    require(resume or (not entries and tip is None), "Checkpoint directory already exists; use resume")
    require(not entries or tip is not None, "Missing generic checkpoint tip")
    tip_index = -1
    if tip is not None:
        tip_index = tip["index"]
        require(tip["run_sha256"] == fingerprint, "Incompatible generic checkpoint tip")
        require(type(tip_index) is int and -1 <= tip_index < len(entries)
                and len(entries) <= tip_index + 2, "Truncated or inconsistent checkpoint chain")
        require(tip_index != -1 or tip["receipt_sha256"] is None, "Invalid empty checkpoint tip")
    parent = None
    for index, path in enumerate(entries):
        require(path.name == f"checkpoint-{index:04d}", "Checkpoint sequence has a gap")
        files = {p.name: p for p in path.iterdir()}
        require(set(files) == {"record.json", "receipt.json"} and
                all(f.is_file() and not f.is_symlink() for f in files.values()), f"Unexpected checkpoint contents: {path.name}")
        raw_receipt = files["receipt.json"].read_bytes()
        receipt = fields(parse_json(raw_receipt), ("index", "run_sha256", "parent_sha256", "record_sha256"))
        require(type(receipt["index"]) is int and receipt["index"] == index and
                receipt["run_sha256"] == fingerprint and receipt["parent_sha256"] == parent,
                f"Incompatible or unchained checkpoint: {path.name}")
        raw_data = files["record.json"].read_bytes()
        require(receipt["record_sha256"] == hashlib.sha256(raw_data).hexdigest(), f"Corrupt checkpoint record: {path.name}")
        parent = hashlib.sha256(raw_receipt).hexdigest()
        if index == tip_index:
            require(parent == tip["receipt_sha256"], "Checkpoint tip digest differs from chained receipt")
        yield parse_json(raw_data), parent, index > tip_index


def commit(output, output_fd, fingerprint, index, parent, payload):
    record = canonical_json(payload)
    receipt = canonical_json({
        "index": index, "parent_sha256": parent, "run_sha256": fingerprint,
        "record_sha256": hashlib.sha256(record).hexdigest(),
    })
    temp = Path(tempfile.mkdtemp(dir=output, prefix=".attempt-"))
    for name, data in (("record.json", record), ("receipt.json", receipt)):
        with (temp / name).open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    temp_fd = os.open(temp, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(temp_fd)
    finally:
        os.close(temp_fd)
    target = output / f"checkpoint-{index:04d}"
    require(not target.exists() and not target.is_symlink(), f"Checkpoint already exists: {target.name}")
    temp.rename(target)
    os.fsync(output_fd)
    receipt_hash = hashlib.sha256(receipt).hexdigest()
    write_tip(output, output_fd, fingerprint, index, receipt_hash)
    return receipt_hash
