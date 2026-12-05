#!/usr/bin/env python3
"""Prepare, train, evaluate or aggregate the strict Stage 3 formula model.

Formal train mode requires remote CUDA BF16. This command never starts local CPU
training, changes AutoDL power state, or submits to Kaggle. Preparation records
candidate failures and truth coverage without injecting true formulas.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.pipeline.stage3 import ObservedSpectrumStore, build_observed_cache, write_json
from src.pipeline.stage3_formula import (
    FormulaPredictor, FormulaTrainingConfig, ObservedPrecursorTable,
    audit_formula_training, bind_formula_training_audit, derive_training_bounds, evaluate_formula_fold,
    load_fold_formula_queries, prepare_formula_training_cache,
    summarize_five_fold_formula, train_formula_fold,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['prepare', 'train', 'evaluate', 'aggregate'], required=True)
    parser.add_argument('--raw-train', type=Path)
    parser.add_argument('--metadata', type=Path)
    parser.add_argument('--identity-cache', type=Path)
    parser.add_argument('--production-all-clean', action='store_true')
    parser.add_argument('--cv-selection-report', type=Path)
    parser.add_argument('--cv-root', type=Path)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--universe-cache', type=Path, help='Shared observed-only formula universe cache directory')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, help='CPU processes for bounded-memory formula preparation')
    parser.add_argument('--config', type=Path, help='JSON FormulaTrainingConfig; chemistry bounds are recorded')
    parser.add_argument('--fold', type=int, choices=range(5))
    parser.add_argument('--exclude-fold', type=int, choices=range(5), action='append', default=[],
                        help='Additional audited fold exclusion for nested OOF training')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--init-spectrum-checkpoint', type=Path,
                        help='Optional audited final retriever spectrum tower; loaded only during actual training')
    parser.add_argument('--training-audit', type=Path)
    parser.add_argument('--train-indices', type=Path)
    parser.add_argument('--reports', type=Path, nargs=5)
    parser.add_argument('--device', default='cuda', choices=['cuda', 'cpu'], help='Inference device only')
    parser.add_argument('--resume', action='store_true', help='Require saved optimizer state; matching existing states otherwise resume automatically')
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--smoke-seconds', type=float, default=120.)
    parser.add_argument('--expected-molecules', type=int)
    args = parser.parse_args(argv)
    if args.init_spectrum_checkpoint is not None and args.mode not in {'prepare', 'train'}:
        parser.error('--init-spectrum-checkpoint applies only to prepare/train modes')
    if args.resume and args.mode != 'train':
        parser.error('--resume applies only to train mode')
    if args.mode == 'aggregate':
        if not args.reports:
            parser.error('--reports requires five fold evaluation JSON reports')
        report = summarize_five_fold_formula([json.loads(path.read_text()) for path in args.reports],
                                             expected_molecules=args.expected_molecules or 1250)
        write_json(args.output / 'five_fold_formula_recall.json', report)
        print(json.dumps(report, ensure_ascii=False))
        return 0
    if args.production_all_clean and (args.mode not in {'train', 'prepare'} or not args.cv_selection_report
            or args.fold is not None or args.exclude_fold or args.smoke_test):
        parser.error('--production-all-clean requires --cv-selection-report, prepare/train mode, and no fold/smoke arguments')
    required = ('raw_train',) if args.production_all_clean else ('raw_train', 'cv_root', 'fold')
    for name in required:
        if getattr(args, name) is None:
            parser.error('--' + name.replace('_', '-') + ' is required for ' + args.mode)
    cfg = FormulaTrainingConfig(**(json.loads(args.config.read_text()) if args.config else {}))
    if args.workers is not None:
        cfg = replace(cfg, preparation_workers=args.workers)
    if args.smoke_test:
        if args.mode == 'evaluate':
            parser.error('Smoke checkpoints cannot be reported as formal evaluation')
        cfg = replace(cfg, smoke_seconds=args.smoke_seconds)
    cfg.validate()
    fold_dir = None if args.production_all_clean else args.cv_root / f'fold_{args.fold}'
    if args.mode == 'evaluate':
        if not args.checkpoint:
            parser.error('--checkpoint is required for evaluate mode')
        if not args.metadata:
            parser.error('--metadata is required to verify evaluation checkpoint provenance')
        import polars as pl
        from src.pipeline.stage3_evaluation import validate_checkpoint_provenance
        import torch
        checkpoint_metadata = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        excluded = checkpoint_metadata.get('excluded_training_folds', [])
        train_indices = args.train_indices
        if train_indices is None and len(excluded) > 1:
            train_indices = args.checkpoint.parent / 'formula_train_indices.parquet'
        audit_path = args.training_audit or args.checkpoint.parent / 'formula_training_audit.json'
        provenance = validate_checkpoint_provenance(args.checkpoint, audit_path, cv_root=args.cv_root,
            excluded_folds=excluded, metadata_path=args.metadata, raw_train_path=args.raw_train,
            train_indices_path=train_indices)
        predictor = FormulaPredictor.from_checkpoint(args.checkpoint, device=args.device, provenance=provenance)
        queries = load_fold_formula_queries(args.raw_train, fold_dir)
        truth = pl.read_parquet(fold_dir / 'ground_truth.parquet').to_dicts()
        report = evaluate_formula_fold(predictor, queries, truth, fold=args.fold,
                                       expected_molecules=args.expected_molecules or 250)
        write_json(args.output / 'formula_recall.json', report)
        print(json.dumps({'fold': args.fold, 'metrics': report['metrics']}, ensure_ascii=False))
        return 0
    for name in ('metadata', 'cache'):
        if getattr(args, name) is None:
            parser.error('--' + name.replace('_', '-') + ' is required for ' + args.mode)
    additional = [args.cv_root / f'fold_{fold}' for fold in args.exclude_fold]
    if args.mode == 'train':
        # GPU validation occurs before any neural training or heavy preparation.
        report = train_formula_fold(args.raw_train, args.metadata, fold_dir, args.cache,
                                    args.output, cfg, additional_excluded_fold_dirs=additional, identity_cache_path=args.identity_cache,
                                    production_all_clean=args.production_all_clean, cv_selection_report_path=args.cv_selection_report,
                                    universe_cache_path=args.universe_cache, require_resume=args.resume,
                                    init_spectrum_checkpoint=args.init_spectrum_checkpoint)
        print(json.dumps({'kind': report['kind'], 'fold': args.fold,
                          'optimizer_steps': report['optimizer_steps'],
                          'checkpoint_sha256': report['checkpoint_sha256']}, ensure_ascii=False))
        return 0
    if args.production_all_clean:
        from src.pipeline.stage3 import audit_production_training
        from src.utils.artifacts import sha256_file
        molecules, audit = audit_production_training(args.metadata, args.output,
            identity_cache_path=args.identity_cache, cv_selection_report_path=args.cv_selection_report,
            raw_train_sha256=sha256_file(args.raw_train))
    else:
        molecules, audit = audit_formula_training(args.metadata, fold_dir, additional, identity_cache_path=args.identity_cache)
    if cfg.bounds_from_training:
        cfg = replace(cfg, max_counts=derive_training_bounds(molecules, cfg.training_bound_margin),
                      bounds_from_training=False)
        audit['formula_bound_source'] = 'audited_training_maxima_plus_configured_margin'
    else:
        audit['formula_bound_source'] = 'explicit_config' if cfg.max_counts is not None else 'mass_limited_all_elements'
    build_observed_cache(args.raw_train, args.cache, top_peaks=cfg.top_peaks)
    store = ObservedSpectrumStore(args.cache, verify_hashes=True)
    precursors = ObservedPrecursorTable(args.raw_train)
    audit, _ = bind_formula_training_audit(molecules, audit, args.metadata, fold_dir, args.output, store=store)
    report = prepare_formula_training_cache(molecules, store, precursors, args.output / 'examples', cfg, audit,
                                             universe_cache_path=args.universe_cache)
    write_json(args.output / ('production_training_audit.json' if args.production_all_clean else 'formula_training_audit.json'), audit)
    print(json.dumps({'kind': 'formula_examples_prepared', 'gpu_training_executed': False,
                      'counts': report['counts']}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
