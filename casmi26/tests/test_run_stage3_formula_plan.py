"""Formula queue validation, precise opt-in cleanup and real fold-report binding."""
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import polars as pl
import pytest
import torch

from scripts.plan_stage3_training import build_plan
from scripts.run_stage3_formula_plan import FormulaPlanRunner, formula_job_context
from src.chemistry.official_identity import canonicalize_smiles_to_ik14
from src.pipeline.stage3 import write_json
from src.pipeline.stage3_formula import (
    FORMULA_PIPELINE_VERSION, FormulaTrainingConfig, _model,
    audit_formula_training, bind_formula_training_audit, summarize_formula_recall,
)
from src.utils.artifacts import sha256_file


def _plan(tmp_path):
    arguments = {name: tmp_path / name for name in ('raw_train', 'metadata', 'cv_root', 'cache', 'identity_cache',
        'models_root', 'candidate_db', 'stage2_index', 'stage2_fold_configs', 'formula_config')}
    write_json(arguments['formula_config'], {'steps': 2, 'batch_size': 2, 'd_model': 32, 'spectrum_layers': 1,
                                            'aggregation_layers': 1, 'embedding_dim': 16})
    plan, _ = build_plan(**arguments)
    path = tmp_path / 'plan.json'
    write_json(path, plan)
    return path, plan


def _complete_artifacts(job):
    context = formula_job_context(job)
    args, output = context['args'], context['output']
    output.mkdir(parents=True)
    smiles = ['c1ccccc1', 'CCO', 'Cn1c(=O)c2c(ncn2C)n(C)c1=O']
    pl.DataFrame({'row_id': [0, 1, 2], 'normalized_smiles': smiles,
        'tautomer_inchikey14': [canonicalize_smiles_to_ik14(s) for s in smiles], 'is_clean': [True] * 3,
        'spectrum_fingerprint': ['a', 'b', 'c'], 'ingest_lib': ['enveda-180', 'gnps', 'gnps'],
        'instrument_type': ['timsTOF', 'qtof', 'qtof']}).write_parquet(args.metadata)
    folder = args.cv_root / 'fold_0'
    folder.mkdir(parents=True)
    pl.DataFrame({'row_id': [1, 2]}).write_parquet(folder / 'train_indices.parquet')
    pl.DataFrame({'row_id': [0], 'molecule_id': ['q']}).write_parquet(folder / 'query_indices.parquet')
    pl.DataFrame({'normalized_smiles': [smiles[0]], 'tautomer_inchikey14': [canonicalize_smiles_to_ik14(smiles[0])],
        'molecule_id': ['q'], 'novelty_class': [2]}).write_parquet(folder / 'ground_truth.parquet')
    args.raw_train.write_bytes(b'fixture actual raw identity')
    args.cache.mkdir()
    write_json(args.cache / 'manifest.json', {'raw_sha256': sha256_file(args.raw_train)})
    molecules, audit = audit_formula_training(args.metadata, folder)
    store = SimpleNamespace(root=args.cache, manifest={'raw_sha256': sha256_file(args.raw_train)})
    _, binding = bind_formula_training_audit(molecules, audit, args.metadata, folder, output, store=store)
    context['examples'].parent.mkdir()
    with sqlite3.connect(context['examples']) as connection:
        connection.execute('CREATE TABLE examples(key TEXT, features BLOB)')
        connection.execute('INSERT INTO examples VALUES(?,?)', ('fixture', b'kept only until valid formal weights'))
    manifest = {'version': FORMULA_PIPELINE_VERSION, 'sqlite_sha256': sha256_file(context['examples']), 'counts': {'ok': 2}}
    write_json(context['examples_manifest'], manifest)
    if args.init_spectrum_checkpoint is not None:
        binding['spectrum_initialization'] = {'checkpoint_sha256': sha256_file(args.init_spectrum_checkpoint),
            'required_excluded_training_folds': [0], 'source_excluded_training_folds': [0]}
    payload = {'version': FORMULA_PIPELINE_VERSION, 'config': asdict(context['config']),
        'formula': _model(context['config']).state_dict(), 'audit': audit, 'fold': 0,
        'excluded_training_folds': [0], 'training_provenance': binding,
        'formula_examples_manifest_sha256': sha256_file(context['examples_manifest']),
        'formal_training_completed': True, 'optimizer_steps': 2, 'precision': 'bf16'}
    if args.init_spectrum_checkpoint is not None:
        payload['init_spectrum_checkpoint_sha256'] = sha256_file(args.init_spectrum_checkpoint)
    torch.save(payload, context['checkpoint'])
    report = {key: value for key, value in payload.items() if key != 'formula'}
    report.update(kind='formula_training', checkpoint_sha256=sha256_file(context['checkpoint']))
    write_json(context['report'], report)
    return context, payload, report


def test_completed_formula_requires_real_bound_checkpoint_exact_steps_and_manifest(tmp_path):
    plan_path, plan = _plan(tmp_path)
    job = next(job for job in plan['jobs'] if job['name'] == 'fold_0_formula')
    context, payload, report = _complete_artifacts(job)
    runner = FormulaPlanRunner(plan_path, tmp_path / 'journal.json', include=[job['name']])
    assert runner.validate_completed(context)['training_rows'] == 2
    report['optimizer_steps'] = 1
    write_json(context['report'], report)
    with pytest.raises(ValueError, match='planned steps'):
        runner.validate_completed(context)
    report['optimizer_steps'] = 2
    write_json(context['report'], report)
    context['examples_manifest'].write_text('{}')
    with pytest.raises(ValueError, match='retained examples manifest'):
        runner.validate_completed(context)


def test_cleanup_deletes_only_completed_local_sqlite_and_sidecars_retaining_proofs(tmp_path):
    plan_path, plan = _plan(tmp_path)
    job = next(job for job in plan['jobs'] if job['name'] == 'fold_0_formula')
    context, _, _ = _complete_artifacts(job)
    database = context['examples']
    sidecars = [database.with_name(database.name + suffix) for suffix in ('-wal', '-shm')]
    for path in sidecars:
        path.write_bytes(b'test sidecar')
    original_size = sum(path.stat().st_size for path in [database, *sidecars])
    original_sha = sha256_file(database)
    context['state'].write_bytes(b'optimizer state must remain')
    shared = context['args'].universe_cache
    shared.mkdir()
    marker = shared / 'shared.sqlite'
    marker.write_bytes(b'shared cache must remain')
    runner = FormulaPlanRunner(plan_path, tmp_path / 'journal.json', include=[job['name']])
    receipt = runner.cleanup_examples(context)
    assert receipt['status'] == 'completed' and receipt['reclaimed_bytes'] == original_size
    assert receipt['original_sqlite_sha256'] == original_sha
    assert not any(path.exists() for path in [database, *sidecars])
    assert all(context[name].exists() for name in ('checkpoint', 'report', 'audit', 'state', 'examples_manifest'))
    assert marker.read_bytes() == b'shared cache must remain'
    assert runner.validate_completed(context) is not None
    assert runner.cleanup_examples(context) == receipt


def test_cleanup_refuses_incomplete_or_redirected_examples_directory(tmp_path, monkeypatch):
    plan_path, plan = _plan(tmp_path)
    job = next(job for job in plan['jobs'] if job['name'] == 'fold_0_formula')
    context, _, _ = _complete_artifacts(job)
    runner = FormulaPlanRunner(plan_path, tmp_path / 'journal.json', include=[job['name']])
    monkeypatch.setattr(runner, 'validate_completed', lambda context: None)
    with pytest.raises(ValueError, match='Only verified completed'):
        runner.cleanup_examples(context)
    assert context['examples'].exists()
    outside = tmp_path / 'other_examples'
    context['examples'].parent.rename(outside)
    context['examples'].parent.symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(runner, 'validate_completed', lambda context: {'checkpoint_sha256': 'a' * 64})
    with pytest.raises(ValueError, match='redirected examples directory'):
        runner.cleanup_examples(context)
    assert (outside / 'formula_examples.sqlite').exists()


def test_cleanup_rejects_changed_sqlite_even_for_valid_complete_model(tmp_path):
    plan_path, plan = _plan(tmp_path)
    context, _, _ = _complete_artifacts(next(j for j in plan['jobs'] if j['name'] == 'fold_0_formula'))
    with context['examples'].open('ab') as stream:
        stream.write(b'changed')
    runner = FormulaPlanRunner(plan_path, tmp_path / 'journal.json', include=['fold_0_formula'])
    with pytest.raises(ValueError, match='SQLite changed'):
        runner.cleanup_examples(context)
    assert context['examples'].exists()


def test_formula_shards_disjoint_and_only_actual_resume_is_requested(tmp_path, monkeypatch):
    plan_path, _ = _plan(tmp_path)
    shards = [FormulaPlanRunner(plan_path, tmp_path / f'j{i}.json', shard_count=3, shard_index=i) for i in range(3)]
    names = [{job['name'] for job in runner.jobs} for runner in shards]
    assert list(map(len, names)) == [5, 5, 5] and len(set.union(*names)) == 15 and not names[0] & names[1]
    runner = FormulaPlanRunner(plan_path, tmp_path / 'run.json', include=['fold_0_formula'])
    complete, calls = [], []
    monkeypatch.setattr(runner, 'validate_completed', lambda context: {'checkpoint_sha256': 'a' * 64} if complete else None)
    monkeypatch.setattr(runner, 'validate_resume', lambda context: {'optimizer_steps': 1, 'target_steps': 2})
    monkeypatch.setattr(runner, 'cleanup', lambda: None)
    def train(argv):
        calls.append(argv)
        complete.append(True)
    runner.train_entrypoint = train
    result = runner.run()
    assert len(calls) == 1 and calls[0][-1] == '--resume'
    assert result['status'] == 'completed' and result['five_fold_formula_evaluation_completed'] is False


def test_aggregate_error_never_leaves_completed_journal(tmp_path, monkeypatch):
    plan_path, _ = _plan(tmp_path)
    runner = FormulaPlanRunner(plan_path, tmp_path / 'journal.json', include=['fold_0_formula'], evaluate_single_folds=True)
    monkeypatch.setattr(runner, 'run_one', lambda job: None)
    monkeypatch.setattr(runner, 'cleanup', lambda: None)
    def fail():
        raise ValueError('invalid aggregate')
    monkeypatch.setattr(runner, 'aggregate_if_ready', fail)
    with pytest.raises(ValueError, match='invalid aggregate'):
        runner.run()
    result = json.loads((tmp_path / 'journal.json').read_text())
    assert result['status'] == 'failed' and result['aggregation_error_class'] == 'ValueError'


def test_existing_recall_must_match_actual_query_ids_fold_and_recomputed_metrics(tmp_path):
    plan_path, plan = _plan(tmp_path)
    context = formula_job_context(next(j for j in plan['jobs'] if j['name'] == 'fold_0_formula'))
    truth = context['args'].cv_root / 'fold_0/ground_truth.parquet'
    truth.parent.mkdir(parents=True)
    pl.DataFrame({'molecule_id': [f'q{i}' for i in range(250)]}).write_parquet(truth)
    details = [{'fold': 0, 'molecule_id': f'q{i}', 'rank': None, 'status': 'no_formula_candidates'} for i in range(250)]
    proof = {'checkpoint_sha256': 'a' * 64, 'metadata_sha256': 'b' * 64, 'raw_train_sha256': 'c' * 64}
    report = {'fold': 0, 'details': details, 'metrics': summarize_formula_recall(details), 'checkpoint_provenance': proof,
              'formal_formula_checkpoint_verified': True, 'truth_candidate_injection': False,
              'enumeration_failures_counted_as_misses': True}
    write_json(context['evaluation'], report)
    runner = FormulaPlanRunner(plan_path, tmp_path / 'journal.json', include=['fold_0_formula'])
    assert runner.validated_evaluation(context, proof) is not None
    report['details'][0]['molecule_id'] = 'unknown'
    write_json(context['evaluation'], report)
    with pytest.raises(ValueError, match='actual fold checkpoint'):
        runner.validated_evaluation(context, proof)
    report['details'][0]['molecule_id'] = 'q0'
    report['metrics']['top_1'] = 1.
    write_json(context['evaluation'], report)
    with pytest.raises(ValueError, match='actual fold checkpoint'):
        runner.validated_evaluation(context, proof)


def test_formula_requested_initialization_sha_must_still_match_saved_proof(tmp_path):
    plan_path, plan = _plan(tmp_path)
    job = next(job for job in plan['jobs'] if job['name'] == 'fold_0_formula')
    source = tmp_path / 'source.pt'
    source.write_bytes(b'fixture source identity')
    job['argv'] += ['--init-spectrum-checkpoint', str(source)]
    write_json(plan_path, plan)
    context, _, _ = _complete_artifacts(job)
    runner = FormulaPlanRunner(plan_path, tmp_path / 'journal.json', include=[job['name']])
    assert runner.validate_completed(context) is not None
    source.write_bytes(b'changed fixture source identity')
    with pytest.raises(ValueError, match='planned source/exclusions'):
        runner.validate_completed(context)


def test_actual_formula_resume_binding_requires_intact_original_examples(tmp_path):
    import random
    plan_path, plan = _plan(tmp_path)
    context, payload, _ = _complete_artifacts(next(job for job in plan['jobs'] if job['name'] == 'fold_0_formula'))
    binding = {**payload['training_provenance'],
               'formula_examples_manifest_sha256': sha256_file(context['examples_manifest'])}
    state = {'kind': 'formula_optimizer_resume', 'version': FORMULA_PIPELINE_VERSION,
        'config': payload['config'], 'training_provenance': binding, 'optimizer_steps': 1,
        'formula': payload['formula'], 'optimizer': {'state': {}, 'param_groups': []}, 'history': [],
        'python_rng_state': random.Random(1).getstate(), 'torch_rng_state': torch.random.get_rng_state(),
        'cuda_rng_state': []}
    torch.save(state, context['state'])
    runner = FormulaPlanRunner(plan_path, tmp_path / 'journal.json', include=['fold_0_formula'])
    assert runner.validate_resume(context) == {'optimizer_steps': 1, 'target_steps': 2}
    context['examples'].unlink()
    with pytest.raises(ValueError, match='intact examples SQLite'):
        runner.validate_resume(context)


def test_requested_evaluation_finishes_before_cleanup(tmp_path, monkeypatch):
    plan_path, _ = _plan(tmp_path)
    runner = FormulaPlanRunner(plan_path, tmp_path / 'journal.json', include=['fold_0_formula'],
                               evaluate_single_folds=True, cleanup_examples=True)
    events = []
    monkeypatch.setattr(runner, 'validate_completed', lambda context: {'checkpoint_sha256': 'a' * 64})
    monkeypatch.setattr(runner, 'evaluate_single', lambda context, proof: events.append('evaluate') or 'b' * 64)
    def cleanup(context):
        assert events == ['evaluate']
        events.append('cleanup')
        return {'original_sqlite_sha256': 'c' * 64, 'reclaimed_bytes': 100}
    monkeypatch.setattr(runner, 'cleanup_examples', cleanup)
    runner.run_one(runner.jobs[0])
    assert events == ['evaluate', 'cleanup']


def test_separate_formula_shards_serialize_shared_aggregate_output(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    plan_path, _ = _plan(tmp_path)
    output = tmp_path / 'common_evaluation'
    first = FormulaPlanRunner(plan_path, tmp_path / 'a.json', include=['fold_0_formula'],
                               evaluate_single_folds=True, evaluation_output=output)
    second = FormulaPlanRunner(plan_path, tmp_path / 'b.json', include=['fold_1_formula'],
                                evaluate_single_folds=True, evaluation_output=output)
    entered_first, attempted_second, entered_second, release_first = Event(), Event(), Event(), Event()
    def hold_first():
        entered_first.set()
        assert release_first.wait(2)
        return None
    def enter_second():
        entered_second.set()
        return None
    monkeypatch.setattr(first, '_aggregate_unlocked', hold_first)
    monkeypatch.setattr(second, '_aggregate_unlocked', enter_second)
    def try_second():
        attempted_second.set()
        return second.aggregate_if_ready()
    with ThreadPoolExecutor(max_workers=2) as pool:
        one = pool.submit(first.aggregate_if_ready)
        assert entered_first.wait(2)
        two = pool.submit(try_second)
        assert attempted_second.wait(2)
        assert not entered_second.wait(.05)
        release_first.set()
        assert one.result(timeout=2) is None and two.result(timeout=2) is None
    assert entered_second.is_set()
