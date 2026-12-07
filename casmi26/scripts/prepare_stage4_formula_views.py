#!/usr/bin/env python3
"""Prepare small audited formula label views; never allocate a CUDA model."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw-train", "metadata", "cv-root", "store-dir", "shared-universe-dir", "legacy-model-root", "output", "config"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--identity-cache-path", type=Path)
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--allow-missing-generation", action="store_true")
    parser.add_argument("--cpu-threads", type=int, default=2)
    args = parser.parse_args(argv)
    if not 1 <= args.cpu_threads <= 64:
        raise ValueError("CPU thread count must be1..64")
    # This CLI is a standalone CPU child, never the shared training process.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS"):
        os.environ[name] = str(args.cpu_threads)
    from src.pipeline.stage4_formula_training import Stage4FormulaTrainingConfig
    from src.pipeline.stage4_shared_formula_cache import prepare_shared_formula_views
    cfg = Stage4FormulaTrainingConfig(**json.loads(args.config.read_text()))
    report = prepare_shared_formula_views(args.raw_train, args.metadata, args.cv_root, args.store_dir,
        args.identity_cache_path, args.shared_universe_dir, args.output, cfg,
        legacy_model_root=args.legacy_model_root, folds=args.folds,
        allow_missing_generation=args.allow_missing_generation)
    print(json.dumps({"status": report["status"], "elapsed_seconds": report["elapsed_seconds"],
        "folds": [{"fold": item["fold"], "audited_training_molecules": item["audited_training_molecules"],
                   "counts": item["counts"]} for item in report["folds"]], "truth_candidate_injection": False}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
