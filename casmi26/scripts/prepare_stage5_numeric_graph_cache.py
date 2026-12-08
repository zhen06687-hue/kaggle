#!/usr/bin/env python3
"""Prepare source-bound compressed numeric graphs while GPU training continues."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate-db", "mechanical-manifest", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--task-rows", type=int, default=256)
    parser.add_argument("--shard-rows", type=int, default=65536)
    parser.add_argument("--max-pending", type=int)
    parser.add_argument("--compression-level", type=int, default=3)
    parser.add_argument("--budget-bytes", type=int, default=20 * 1024**3)
    parser.add_argument("--reserve-bytes", type=int, default=1024**3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    from src.retrieval.stage5_numeric_graph_cache import prepare_numeric_graph_cache
    result = prepare_numeric_graph_cache(**vars(args))
    print(json.dumps({"complete": result["complete"], "rows": result["rows"],
        "compressed_cache_bytes": result["compressed_cache_bytes"],
        "learned_vectors": False, "new_rows_prepared_this_run": result["new_rows_prepared_this_run"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
