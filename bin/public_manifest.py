#!/usr/bin/env python3
"""Verify the declared clean release inventory."""

import argparse
import hashlib
import json
import re
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
NAME = "PUBLIC_ARTIFACT_MANIFEST.json"


def verify(root):
    manifest = json.loads((root / NAME).read_text())
    files = manifest["files"]
    if manifest["manifest_schema_version"] != 1 or manifest["file_count"] != len(files):
        raise ValueError("INVALID_PUBLIC_MANIFEST")
    byte_count = 0
    for name, record in files.items():
        path = PurePosixPath(name)
        if path.is_absolute() or str(path) != name or ".." in path.parts or name in (".", NAME):
            raise ValueError(f"UNSAFE_MANIFEST_PATH: {name}")
        file = root / path
        if any((root / Path(*path.parts[:index])).is_symlink() for index in range(1, len(path.parts) + 1)):
            raise ValueError(f"SYMLINK_IN_RELEASE_PATH: {name}")
        if not file.is_file() or file.stat().st_size != record["size_bytes"]:
            raise ValueError(f"SIZE_OR_FILE_MISMATCH: {name}")
        if not re.fullmatch("[0-9a-f]{64}", record["sha256"]):
            raise ValueError(f"INVALID_SHA256: {name}")
        with file.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != record["sha256"]:
                raise ValueError(f"SHA256_MISMATCH: {name}")
        byte_count += record["size_bytes"]
    if byte_count != manifest["size_bytes"]:
        raise ValueError("PUBLIC_MANIFEST_TOTAL_MISMATCH")
    print(f"Verified {len(files)} release files and {byte_count} bytes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", required=True)
    parser.parse_args()
    verify(ROOT)
