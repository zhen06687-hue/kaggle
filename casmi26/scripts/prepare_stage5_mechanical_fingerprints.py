#!/usr/bin/env python3
"""Create a new row-aligned Stage5 mechanical FP matrix, preserving old inputs."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("old-catalogue", "old-mechanical-manifest", "candidate-db", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--task-rows", type=int, default=256)
    parser.add_argument("--shard-rows", type=int, default=65536)
    parser.add_argument("--max-pending", type=int)
    parser.add_argument("--reserve-bytes", type=int, default=1024**3)
    parser.add_argument("--budget-bytes", type=int, default=8 * 1024**3)
    parser.add_argument("--resume", action="store_true")
    from src.retrieval.stage5_mechanical_fingerprints import prepare_stage5_mechanical_fingerprints
    result = prepare_stage5_mechanical_fingerprints(**vars(parser.parse_args(argv)))
    print(json.dumps({"complete": result["complete"], "rows": result["rows"],
        "counts": result["counts"], "learned_vectors_used": False}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
