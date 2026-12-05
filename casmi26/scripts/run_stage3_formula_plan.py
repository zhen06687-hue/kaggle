#!/usr/bin/env python3
"""Run verified formula plan jobs, optionally evaluate folds and reclaim examples.

Only completed, formally trained, data-bound checkpoints can trigger cleanup.
The shared observed-only universe cache is never deleted. The controller owns
remote process lifetime, archival and shutdown; this driver performs none of
those actions and never submits/pushes anything.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import gc
import hashlib
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from scripts.run_stage3_plan import RetrievalPlanRunner, _timestamp
from src.pipeline.stage3 import write_json
from src.pipeline.stage3_formula import (FORMULA_PIPELINE_VERSION, FormulaPredictor, FormulaTrainingConfig,
    audit_formula_training, derive_training_bounds, summarize_five_fold_formula, summarize_formula_recall)
from src.pipeline.stage3_evaluation import validate_checkpoint_provenance
from src.utils.artifacts import sha256_file


def formula_job_context(job):
    argv = job.get('argv')
    if not isinstance(argv, list) or len(argv) < 3 or Path(argv[1]).resolve() != (PROJECT / 'scripts/train_stage3_formula.py').resolve():
        raise ValueError('Formula plan must target this checkout\'s train_stage3_formula.py')
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--mode', choices=['train'], required=True)
    for name in ('raw-train', 'metadata', 'cv-root', 'output', 'cache', 'identity-cache'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--workers', type=int)
    parser.add_argument('--universe-cache', type=Path)
    parser.add_argument('--init-spectrum-checkpoint', type=Path)
    parser.add_argument('--fold', type=int, choices=range(5), required=True)
    parser.add_argument('--exclude-fold', type=int, choices=range(5), action='append', default=[])
    args = parser.parse_args(argv[2:])
    config = FormulaTrainingConfig(**(json.loads(args.config.read_text()) if args.config else {}))
    if args.workers is not None:
        config = replace(config, preparation_workers=args.workers)
    config.validate()
    if config.smoke_seconds is not None:
        raise ValueError('A formal formula plan cannot contain smoke training')
    excluded = sorted({args.fold, *args.exclude_fold})
    if excluded != sorted(job.get('excluded_training_folds', [])):
        raise ValueError('Formula plan exclusions disagree with trainer arguments')
    output = args.output.resolve()
    if (Path(job['expected_checkpoint']).resolve() != output / 'formula_weights.pt'
            or Path(job['training_report']).resolve() != output / 'formula_training_report.json'):
        raise ValueError('Formula plan artifact paths disagree with trainer output')
    return {'args': args, 'output': output, 'excluded': excluded, 'config': config,
        'checkpoint': output / 'formula_weights.pt', 'report': output / 'formula_training_report.json',
        'audit': output / 'formula_training_audit.json', 'state': output / 'formula_training_state.pt',
        'examples': output / 'examples/formula_examples.sqlite',
        'examples_manifest': output / 'examples/formula_examples_manifest.json',
        'evaluation': output / 'evaluation/formula_recall.json'}


def _recipe(config):
    result = asdict(config)
    # These options alter throughput/checkpoint frequency, not learned results.
    # The examples-cache key currently includes checkpoint_interval, so keep
    # that field strict even though the optimizer restore itself ignores it.
    for name in ('preparation_workers',):
        result.pop(name, None)
    return result


class FormulaPlanRunner(RetrievalPlanRunner):
    def __init__(self, plan_path, journal_path, *, train_entrypoint=None, include=None, exclude=None,
                 shard_count=1, shard_index=0, cleanup_examples=False, evaluate_single_folds=False,
                 evaluation_output=None, device='cuda'):
        self.plan_path, self.journal_path = Path(plan_path), Path(journal_path)
        plan = json.loads(self.plan_path.read_text())
        self.all_jobs = [job for job in plan['jobs'] if job.get('kind') == 'formula']
        names = {job['name'] for job in self.all_jobs}
        if not self.all_jobs or len(names) != len(self.all_jobs):
            raise ValueError('Plan requires uniquely named formula jobs')
        include, exclude = set(include or []), set(exclude or [])
        if (include | exclude) - names:
            raise ValueError('Requested include/exclude names are absent from formula plan')
        if shard_count < 1 or not 0 <= shard_index < shard_count:
            raise ValueError('Require positive shard count and a valid zero-based shard index')
        selected = [j for j in self.all_jobs if (not include or j['name'] in include) and j['name'] not in exclude]
        self.jobs = [job for index, job in enumerate(selected) if index % shard_count == shard_index]
        if not self.jobs:
            raise ValueError('The selected formula plan shard contains no jobs')
        signature = hashlib.sha256(json.dumps(self.jobs, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        if self.journal_path.exists():
            self.journal = json.loads(self.journal_path.read_text())
            if self.journal.get('formula_plan_sha256') != signature:
                raise ValueError('Existing journal belongs to a different formula plan')
        else:
            self.journal = {'version': 1, 'status': 'created', 'formula_plan_sha256': signature,
                'plan_sha256': sha256_file(self.plan_path), 'created_at_utc': _timestamp(), 'jobs': {}}
        if train_entrypoint is None:
            from scripts.train_stage3_formula import main
            train_entrypoint = main
        self.train_entrypoint = train_entrypoint
        self.cleanup_requested, self.evaluate_requested = bool(cleanup_examples), bool(evaluate_single_folds)
        self.evaluation_output = Path(evaluation_output) if evaluation_output else self.journal_path.parent / 'formula_evaluation'
        self.device = device
        self._hash_cache = {}
        self._derived_config = {}

    def event(self, name, status, **details):
        record = {'status': status, 'updated_at_utc': _timestamp(), **details}
        self.journal['jobs'][name] = record
        self.journal['updated_at_utc'] = record['updated_at_utc']
        write_json(self.journal_path, self.journal)
        print(json.dumps({'event': 'formula_plan', 'job': name, **record}), flush=True)

    def actual_config(self, context):
        cfg, args = context['config'], context['args']
        if not cfg.bounds_from_training:
            return cfg
        key = (str(context['output']), self.known_hash(args.metadata))
        if key not in self._derived_config:
            molecules, _ = audit_formula_training(args.metadata, args.cv_root / f'fold_{args.fold}',
                [args.cv_root / f'fold_{fold}' for fold in args.exclude_fold], identity_cache_path=args.identity_cache)
            self._derived_config[key] = replace(cfg, max_counts=derive_training_bounds(molecules, cfg.training_bound_margin),
                                                 bounds_from_training=False)
        return self._derived_config[key]

    def provenance(self, context, path):
        args = context['args']
        indices = context['output'] / 'formula_train_indices.parquet' if len(context['excluded']) > 1 else None
        return validate_checkpoint_provenance(path, context['audit'], cv_root=args.cv_root,
            excluded_folds=context['excluded'], metadata_path=args.metadata, raw_train_path=args.raw_train,
            train_indices_path=indices, observed_cache_manifest_path=args.cache / 'manifest.json',
            known_metadata_sha256=self.known_hash(args.metadata), known_raw_sha256=self.known_hash(args.raw_train))

    def validate_initialization(self, context, payload):
        source = context['args'].init_spectrum_checkpoint
        binding = payload.get('training_provenance', {})
        initialized = binding.get('spectrum_initialization')
        if source is None:
            if initialized is not None or payload.get('init_spectrum_checkpoint_sha256') is not None:
                raise ValueError('Formula plan requested scratch training but checkpoint used spectrum initialization')
            return
        expected = self.known_hash(source)
        if (not isinstance(initialized, dict) or initialized.get('checkpoint_sha256') != expected
                or payload.get('init_spectrum_checkpoint_sha256', expected) != expected
                or set(initialized.get('required_excluded_training_folds', [])) != set(context['excluded'])
                or not set(context['excluded']) <= set(initialized.get('source_excluded_training_folds', []))):
            raise ValueError('Formula checkpoint initialization differs from the planned source/exclusions')

    def validate_completed(self, context):
        import torch
        if not context['checkpoint'].exists() or not context['report'].exists():
            return None
        proof = self.provenance(context, context['checkpoint'])
        report = json.loads(context['report'].read_text())
        config = self.actual_config(context)
        if (report.get('kind') != 'formula_training' or report.get('formal_training_completed') is not True
                or report.get('optimizer_steps') != config.steps
                or _recipe(FormulaTrainingConfig(**report.get('config', {}))) != _recipe(config)
                or report.get('checkpoint_sha256') != proof['checkpoint_sha256']
                or sorted(report.get('excluded_training_folds', [])) != context['excluded']):
            raise ValueError('Completed formula training report conflicts with planned steps/configuration')
        predictor = FormulaPredictor.from_checkpoint(context['checkpoint'], device='cpu', provenance=proof)
        payload = predictor.provenance
        if (payload.get('optimizer_steps') != config.steps or _recipe(predictor.config) != _recipe(config)
                or payload.get('formal_training_completed') is not True
                or payload.get('training_provenance') != report.get('training_provenance')):
            raise ValueError('Formula checkpoint and training report disagree')
        manifest_sha = sha256_file(context['examples_manifest'])
        if (payload.get('formula_examples_manifest_sha256') != manifest_sha
                or report.get('formula_examples_manifest_sha256') != manifest_sha):
            raise ValueError('Formula checkpoint does not bind the retained examples manifest')
        self.validate_initialization(context, payload)
        if report.get('init_spectrum_checkpoint_sha256') != payload.get('init_spectrum_checkpoint_sha256'):
            raise ValueError('Formula report initialization source differs from its checkpoint')
        del predictor
        gc.collect()
        return proof

    def validate_resume(self, context):
        import torch
        if not context['state'].exists():
            return None
        proof = self.provenance(context, context['state'])
        payload = torch.load(context['state'], map_location='cpu', weights_only=True)
        config = self.actual_config(context)
        if (payload.get('kind') != 'formula_optimizer_resume' or payload.get('version') != FORMULA_PIPELINE_VERSION
                or _recipe(FormulaTrainingConfig(**payload.get('config', {}))) != _recipe(config)):
            raise ValueError('Formula optimizer state differs from the planned recipe')
        steps = payload.get('optimizer_steps')
        if type(steps) is not int or not 0 <= steps <= config.steps:
            raise ValueError('Invalid formula optimizer resume progress')
        binding = payload.get('training_provenance', {})
        if any(binding.get(key) != proof[key] for key in ('training_audit_sha256', 'train_indices_sha256',
                'metadata_sha256', 'raw_train_sha256', 'observed_cache_manifest_sha256', 'excluded_training_folds')):
            raise ValueError('Formula optimizer state data bindings disagree')
        if binding.get('formula_examples_manifest_sha256') != sha256_file(context['examples_manifest']):
            raise ValueError('Formula optimizer state examples manifest differs')
        if (not context['examples'].is_file()
                or sha256_file(context['examples']) != json.loads(context['examples_manifest'].read_text()).get('sqlite_sha256')):
            raise ValueError('Incomplete formula resume requires its intact examples SQLite')
        self.validate_initialization(context, payload)
        for field in ('formula', 'optimizer', 'history', 'python_rng_state', 'torch_rng_state', 'cuda_rng_state'):
            if field not in payload:
                raise ValueError('Formula optimizer state lacks model/optimizer/RNG fields')
        return {'optimizer_steps': steps, 'target_steps': config.steps}

    def validated_evaluation(self, context, proof):
        path, fold = context['evaluation'], context['args'].fold
        if not path.exists():
            return None
        report = json.loads(path.read_text())
        provenance = report.get('checkpoint_provenance', {})
        details = report.get('details', [])
        identifiers = [row.get('molecule_id') for row in details]
        import polars as pl
        truth = pl.read_parquet(context['args'].cv_root / f'fold_{fold}' / 'ground_truth.parquet')
        expected_ids = set(truth['molecule_id'].to_list())
        if (report.get('fold') != fold or report.get('formal_formula_checkpoint_verified') is not True
                or report.get('truth_candidate_injection') is not False
                or report.get('enumeration_failures_counted_as_misses') is not True
                or report.get('metrics', {}).get('molecules') != 250 or len(identifiers) != 250
                or len(set(identifiers)) != 250 or set(identifiers) != expected_ids
                or any(row.get('fold') != fold for row in details)
                or report.get('metrics') != summarize_formula_recall(details)
                or any(provenance.get(key) != proof[key] for key in ('checkpoint_sha256', 'metadata_sha256', 'raw_train_sha256'))):
            raise ValueError('Existing formula recall report conflicts with this actual fold checkpoint')
        return report

    def evaluate_single(self, context, proof):
        if len(context['excluded']) != 1:
            return None
        if self.validated_evaluation(context, proof) is None:
            args = context['args']
            result = self.train_entrypoint(['--mode', 'evaluate', '--raw-train', str(args.raw_train),
                '--metadata', str(args.metadata), '--cv-root', str(args.cv_root), '--fold', str(args.fold),
                '--checkpoint', str(context['checkpoint']), '--training-audit', str(context['audit']),
                '--output', str(context['evaluation'].parent), '--device', self.device, '--expected-molecules', '250'])
            if result not in (None, 0):
                raise RuntimeError('Formula evaluation returned a nonzero status')
        if self.validated_evaluation(context, proof) is None:
            raise RuntimeError('Formula evaluator returned without a valid 250-query report')
        return sha256_file(context['evaluation'])

    def cleanup_examples(self, context):
        # Revalidate immediately before deletion, including strict state_dict load.
        proof = self.validate_completed(context)
        if proof is None:
            raise ValueError('Only verified completed formula models can delete examples')
        manifest_path = context['examples_manifest']
        examples_directory = context['output'] / 'examples'
        if examples_directory.is_symlink() or examples_directory.resolve() != examples_directory:
            raise ValueError('Examples cleanup refuses a symlinked/redirected examples directory')
        manifest = json.loads(manifest_path.read_text())
        original_sha = manifest.get('sqlite_sha256')
        if not isinstance(original_sha, str) or len(original_sha) != 64 or any(c not in '0123456789abcdef' for c in original_sha):
            raise ValueError('Retained formula examples manifest lacks the original SQLite SHA')
        receipt_path = manifest_path.parent / 'cleanup_receipt.json'
        receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else None
        identity = {'checkpoint_sha256': proof['checkpoint_sha256'], 'examples_manifest_sha256': sha256_file(manifest_path),
                    'original_sqlite_sha256': original_sha}
        if receipt is not None and any(receipt.get(key) != value for key, value in identity.items()):
            raise ValueError('Examples cleanup receipt belongs to a different model or manifest')
        database = context['examples']
        targets = [database, database.with_name(database.name + '-wal'), database.with_name(database.name + '-shm')]
        if any(path.is_symlink() for path in targets):
            raise ValueError('Examples cleanup refuses symlinks')
        if database.exists() and sha256_file(database) != original_sha:
            raise ValueError('Completed formula SQLite changed after its manifest was published')
        if receipt is not None and receipt.get('status') == 'completed':
            if any(path.exists() for path in targets):
                raise ValueError('Examples reappeared after recorded successful cleanup')
            return receipt
        original_files = receipt.get('files', {}) if receipt else {}
        if (not isinstance(original_files, dict) or set(original_files) - {path.name for path in targets}
                or any(type(size) is not int or size < 0 for size in original_files.values())):
            raise ValueError('Examples cleanup receipt contains invalid target/size records')
        files = dict(original_files)
        for path in targets:
            if path.exists():
                if not path.is_file():
                    raise ValueError('Examples cleanup target must be a regular file')
                previous = files.get(path.name)
                size = path.stat().st_size
                if previous is not None and previous != size:
                    raise ValueError('Partially cleaned example sidecar changed size')
                files[path.name] = size
        receipt = {**identity, 'status': 'deleting', 'files': files,
                   'database_initially_present': bool(database.exists() or database.name in original_files),
                   'updated_at_utc': _timestamp()}
        write_json(receipt_path, receipt)
        deleted_this_run = 0
        for path in targets:
            if path.exists():
                deleted_this_run += path.stat().st_size
                path.unlink()
        receipt.update(status='completed', updated_at_utc=_timestamp(),
                       deleted_bytes_this_invocation=deleted_this_run, reclaimed_bytes=sum(files.values()))
        write_json(receipt_path, receipt)
        return receipt

    def run_one(self, job):
        context, name = formula_job_context(job), job['name']
        with self.job_lock(context['output']):
            proof = self.validate_completed(context)
            skipped = proof is not None
            if proof is None:
                resume = self.validate_resume(context)
                if resume is None and (context['checkpoint'].exists() or context['report'].exists()
                        or (context['output'] / 'formula_training_progress.json').exists()):
                    raise ValueError('Incomplete formula artifacts have no validated optimizer resume state')
                argv = list(job['argv'][2:]) + (['--resume'] if resume is not None else [])
                self.event(name, 'resuming' if resume else 'starting', resume_progress=resume)
                result = self.train_entrypoint(argv)
                if result not in (None, 0):
                    raise RuntimeError('Formula trainer returned a nonzero status')
                proof = self.validate_completed(context)
                if proof is None:
                    raise RuntimeError('Formula trainer returned without validated completed artifacts')
            evaluation_sha = self.evaluate_single(context, proof) if self.evaluate_requested else None
            cleanup = self.cleanup_examples(context) if self.cleanup_requested else None
            self.event(name, 'skipped_validated_complete' if skipped else 'completed',
                       checkpoint_sha256=proof['checkpoint_sha256'], formula_recall_report_sha256=evaluation_sha,
                       examples_cleanup=cleanup)

    def aggregate_if_ready(self):
        if not self.evaluate_requested:
            return None
        import fcntl
        self.evaluation_output.mkdir(parents=True, exist_ok=True)
        # Different shard journals may finish together and share this output.
        # Hold one output lock through validation and atomic publication.
        with (self.evaluation_output / '.formula_aggregate.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return self._aggregate_unlocked()

    def _aggregate_unlocked(self):
        reports = []
        for job in self.all_jobs:
            if len(job.get('excluded_training_folds', [])) != 1:
                continue
            context = formula_job_context(job)
            proof = self.validate_completed(context)
            if proof is None:
                return None
            report = self.validated_evaluation(context, proof)
            if report is None:
                return None
            reports.append(report)
        if len(reports) != 5:
            return None
        aggregate = summarize_five_fold_formula(reports, expected_molecules=1250)
        write_json(self.evaluation_output / 'five_fold_formula_recall.json', aggregate)
        return {'path': str(self.evaluation_output / 'five_fold_formula_recall.json'),
                'sha256': sha256_file(self.evaluation_output / 'five_fold_formula_recall.json')}

    def run(self):
        import fcntl
        self.journal_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.journal_path.with_name(self.journal_path.name + '.lock')
        with lock_path.open('a+') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError('This formula plan journal is already running') from exc
            self.journal['status'] = 'running'
            write_json(self.journal_path, self.journal)
            for job in self.jobs:
                try:
                    self.run_one(job)
                except BaseException as exc:
                    self.journal['status'] = 'failed'
                    self.event(job['name'], 'failed', error_class=type(exc).__name__)
                    raise
                finally:
                    self.cleanup()
            try:
                self.journal['status'] = 'aggregating' if self.evaluate_requested else 'finalizing'
                write_json(self.journal_path, self.journal)
                aggregate = self.aggregate_if_ready()
            except BaseException as exc:
                self.journal.update(status='failed', aggregation_error_class=type(exc).__name__)
                write_json(self.journal_path, self.journal)
                raise
            self.journal.update(status='completed', completed_at_utc=_timestamp(),
                five_fold_formula_evaluation_completed=aggregate is not None, formula_aggregate=aggregate)
            write_json(self.journal_path, self.journal)
            return self.journal


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--journal', type=Path, required=True)
    parser.add_argument('--include', nargs='+')
    parser.add_argument('--exclude', nargs='+')
    parser.add_argument('--shard-count', type=int, default=1)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--cleanup-examples', action='store_true')
    parser.add_argument('--evaluate-single-folds', action='store_true')
    parser.add_argument('--evaluation-output', type=Path)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args(argv)
    runner = FormulaPlanRunner(args.plan, args.journal, include=args.include, exclude=args.exclude,
        shard_count=args.shard_count, shard_index=args.shard_index, cleanup_examples=args.cleanup_examples,
        evaluate_single_folds=args.evaluate_single_folds, evaluation_output=args.evaluation_output, device=args.device)
    result = runner.run()
    print(json.dumps({'status': result['status'], 'formula_jobs': len(runner.jobs),
                      'five_fold_formula_evaluation_completed': result['five_fold_formula_evaluation_completed']}))


if __name__ == '__main__':
    main()
