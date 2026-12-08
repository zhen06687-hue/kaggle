#!/usr/bin/env python3
"""Collect actual Stage5 five-outer-model contexts using audited file assets."""
from pathlib import Path
import argparse
import json
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.stage5_evaluation import Stage5ManifestEvaluationRunner, collect_outer_contexts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--smoke-molecules", type=int)
    args = parser.parse_args(argv)
    if args.device != "cuda" and not args.development:
        parser.error("Formal Stage5 collection requires actual CUDA")
    if args.smoke_molecules is not None and not args.development:
        parser.error("Partial real-query smoke requires --development")
    os.umask(0o077)
    runner = Stage5ManifestEvaluationRunner(json.loads(args.manifest.read_text()), args.manifest.resolve().parent,
        output=args.output, device=args.device, development=args.development)
    report = collect_outer_contexts(runner, smoke_molecules=args.smoke_molecules)
    print(json.dumps({key: report[key] for key in ("status", "development", "query_molecules",
        "natural_product_molecules", "full_five_fold_contexts_collected", "elapsed_seconds")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
