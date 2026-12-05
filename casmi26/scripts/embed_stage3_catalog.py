#!/usr/bin/env python3
"""Encode audited production or five outer-fold towers into FP16 release assets.

No training, data download, submission, or power-state change is performed.
Use a new work output or --resume its exactly matching completed row shards.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.retrieval.catalog_embeddings import embed_production_catalogue, embed_fold_ensemble_catalogue


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate-db", "raw-train", "metadata",
                 "cv-selection-report", "observed-cache-manifest", "cv-manifest", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ('checkpoint', 'training-audit', 'train-indices', 'fold-models', 'cv-root', 'graph-cache'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--shard-rows", type=int)
    parser.add_argument("--max-pending", type=int, help="Defaults to twice workers; cannot exceed that bound")
    parser.add_argument("--progress-rows", type=int, default=2048)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument('--precision', choices=['bf16', 'fp16', 'fp32'], default='bf16')
    parser.add_argument('--max-nodes', type=int, default=750000)
    parser.add_argument('--max-edges', type=int, default=2000000)
    args = parser.parse_args(argv)
    options = vars(args)
    if args.fold_models:
        if args.cv_root is None:
            parser.error('--fold-models requires --cv-root')
        for key in ('checkpoint', 'training_audit', 'train_indices'):
            options.pop(key)
        options['batch_size'] = args.batch_size or 4096
        options['shard_rows'] = args.shard_rows or 65536
        report = embed_fold_ensemble_catalogue(**options)
    else:
        if any(getattr(args, key) is None for key in ('checkpoint', 'training_audit', 'train_indices')):
            parser.error('Production mode requires --checkpoint --training-audit --train-indices')
        for key in ('fold_models', 'cv_root', 'graph_cache', 'precision', 'max_nodes', 'max_edges'):
            options.pop(key)
        options['batch_size'] = args.batch_size or 128
        options['shard_rows'] = args.shard_rows or 8192
        report = embed_production_catalogue(**options)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
