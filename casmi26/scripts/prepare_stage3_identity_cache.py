#!/usr/bin/env python3
"""Compute exact official identities, canonical masses and formulas once in parallel."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.data.stage3_identity_cache import build_identity_cache


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args(argv)
    manifest = build_identity_cache(args.metadata, args.output, workers=args.workers)
    print(json.dumps({"status": "MECHANICAL_IDENTITY_CACHE_READY", "rows": manifest["rows"],
                      "invalid_structures": manifest["invalid_structures"], "learned_features": False}))


if __name__ == "__main__":
    main()
