#!/usr/bin/env python3
"""Validate or run the separate CACHE-EHVI generic verdict-data workflow."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.cache_ehvi_generic.config import read_contract
from lib.cache_ehvi_generic.run import execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--trust-executables", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--step-limit", type=int)
    args = parser.parse_args()
    if args.step_limit is not None and not 1 <= args.step_limit <= 1000:
        parser.error("--step-limit must be between 1 and 1,000")
    try:
        contract = read_contract(args.config, trust_executables=args.trust_executables)
        result = execute(contract, resume=args.resume, step_limit=args.step_limit, validate_only=args.validate_only)
    except (ValueError, OSError, TypeError, KeyError) as error:
        parser.exit(2, f"GENERIC_WORKFLOW_ERROR: {error}\n")
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
