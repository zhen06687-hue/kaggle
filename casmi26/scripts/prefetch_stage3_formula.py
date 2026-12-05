#!/usr/bin/env python3
"""Prefetch observed-only formula universes ahead of an active fold preparer.

Run with nice -n 5 when sharing an AutoDL host. This writes the shared universe
cache and scalar progress metadata, never targets, examples SQLite or NN state.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.pipeline.stage3 import ObservedSpectrumStore
from src.pipeline.stage3_formula import (FormulaTrainingConfig, ObservedPrecursorTable,
    audit_formula_training, derive_training_bounds, prefetch_formula_universes)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-train', type=Path, required=True)
    parser.add_argument('--metadata', type=Path, required=True)
    parser.add_argument('--cv-root', type=Path, required=True)
    parser.add_argument('--fold', type=int, choices=range(5), required=True)
    parser.add_argument('--exclude-fold', type=int, choices=range(5), action='append', default=[])
    parser.add_argument('--identity-cache', type=Path)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--universe-cache', type=Path, required=True)
    parser.add_argument('--skip-prepared-examples', type=Path,
                        help='Read-only active ordered examples SQLite; a contiguous audited-key prefix is required')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    cfg = replace(FormulaTrainingConfig(**json.loads(args.config.read_text())), preparation_workers=args.workers)
    cfg.validate()
    molecules, _ = audit_formula_training(args.metadata, args.cv_root / f'fold_{args.fold}',
        [args.cv_root / f'fold_{fold}' for fold in args.exclude_fold], identity_cache_path=args.identity_cache)
    if cfg.bounds_from_training:
        cfg = replace(cfg, max_counts=derive_training_bounds(molecules, cfg.training_bound_margin), bounds_from_training=False)
    store = ObservedSpectrumStore(args.cache, verify_hashes=True)
    precursors = ObservedPrecursorTable(args.raw_train)
    report = prefetch_formula_universes(molecules, store, precursors, args.output, cfg,
        universe_cache_path=args.universe_cache, skip_prepared_examples=args.skip_prepared_examples)
    print(json.dumps(report), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
