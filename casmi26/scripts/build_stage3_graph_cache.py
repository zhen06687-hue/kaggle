#!/usr/bin/env python3
"""Precompute immutable CPU graph bytes; never load CUDA or learned weights."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.stage3_graph_cache import build_graph_cache


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--smiles-column", default="normalized_smiles")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--require-single-component", action="store_true")
    parser.add_argument("--disallow-unknown-elements", action="store_true")
    args = parser.parse_args(argv)
    result = build_graph_cache(args.metadata, args.output, workers=args.workers,
        smiles_column=args.smiles_column, batch_size=args.batch_size,
        require_single_component=args.require_single_component,
        allow_unknown_elements=not args.disallow_unknown_elements)
    print(json.dumps({"status": "MECHANICAL_GRAPH_CACHE_BUILT", "unique_inputs": result["unique_inputs"],
                      "counts": result["counts"], "learned_features": False}), flush=True)
    return result


if __name__ == "__main__":
    main()
