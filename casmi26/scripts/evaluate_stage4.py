#!/usr/bin/env python3
"""Actual Stage4 outer-fold features/CV; never submits or controls remote power."""
from pathlib import Path
import argparse
import json
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.stage4_evaluation import ManifestEvaluationRunner

EXAMPLE = {"raw_train": "raw/train.parquet", "metadata": "processed/clean_train_meta.parquet",
    "identity_cache":"identity_cache", "identity_cache_manifest_sha256":"27915df28469243ee80ecc71eada148d0a5eded448538ffcd13a1ae2cad19aa7",
    "cv_root": "cv_splits", "stage2_index": "stage2/index", "catalog_root": "candidate_db",
    "embedding_root": "stage4/fold_embeddings", "observed_cache_manifest": "spectral_cache/manifest.json",
    "folds": [{"fold": f, "retriever_checkpoint": f"stage4/models/fold_{f}/retriever/retriever_weights.pt",
        "retriever_report": f"stage4/models/fold_{f}/retriever/training_report.json",
        "retriever_audit": f"stage4/models/fold_{f}/retriever/fold_training_audit.json",
        "formula_checkpoint": f"stage4/models/fold_{f}/formula/formula_weights.pt",
        "formula_report": f"stage4/models/fold_{f}/formula/formula_training_report.json",
        "formula_audit": f"stage4/models/fold_{f}/formula/formula_training_audit.json"} for f in range(5)],
    "options": {"query_batch_size": 32, "candidate_batch_size": 4096, "formula_batch_size": 16,
        "formula_workers": 4, "enable_virtual_np": True, "enable_network": True, "enable_metfrag": True},
    "ranker_params": {"num_threads": 22}, "ranker_rounds": 300}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path); p.add_argument('--output', type=Path)
    p.add_argument('--device', default='cuda', choices=('cuda', 'cpu'))
    p.add_argument('--folds', nargs='+', type=int); p.add_argument('--limit-per-fold', type=int)
    p.add_argument('--features-only', action='store_true'); p.add_argument('--development', action='store_true')
    p.add_argument('--allow-smoke-checkpoints', action='store_true', help='Development features-only use of actual bound Stage4 smoke steps')
    p.add_argument('--example', action='store_true'); args = p.parse_args(argv)
    if args.example: print(json.dumps(EXAMPLE, indent=2)); return 0
    if args.manifest is None or args.output is None: p.error('--manifest and --output are required')
    if args.device != 'cuda' and not args.development: p.error('Formal evaluation requires CUDA; CPU is explicit development only')
    if args.limit_per_fold is not None and args.limit_per_fold < 1: p.error('Positive limit required')
    os.umask(0o077)
    spec = json.loads(args.manifest.read_text())
    runner = ManifestEvaluationRunner(spec, args.manifest.resolve().parent, output=args.output,
        device=args.device, development=args.development, allow_smoke_checkpoints=args.allow_smoke_checkpoints)
    report = runner.run(folds=args.folds, limit_per_fold=args.limit_per_fold, features_only=args.features_only)
    print(json.dumps({key: report[key] for key in ('status', 'full_five_fold_cv_completed',
        'validation_molecules', 'natural_product_molecules', 'elapsed_seconds')}, sort_keys=True))
    return 0


if __name__ == '__main__': raise SystemExit(main())
