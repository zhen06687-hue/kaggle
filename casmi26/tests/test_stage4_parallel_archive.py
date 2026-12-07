"""Archive gates distinguish restored CPU producers from fresh full inference."""
import copy
import hashlib
import math

import pytest

from scripts.archive_stage4_run import (
    ArchiveRejected, semantic_hash, validate_parallel_application, validate_parallel_cv,
)
from src.inference.stage4_bundle import validate_chemistry_execution_report


@pytest.fixture
def evidence(tmp_path):
    worker = tmp_path / 'src/pipeline/stage4_parallel.py'
    worker.parent.mkdir(parents=True)
    worker.write_text('# isolated synthetic worker source\n')
    source_sha = hashlib.sha256(worker.read_bytes()).hexdigest()
    binding = {'pipeline/stage4_parallel.py': source_sha, 'inference/stage4_runtime.py': 'a' * 64}
    pool = {'requested_workers': 20, 'max_workers': 20, 'start_method': 'spawn',
            'tasks_submitted': 2, 'tasks_completed': 2, 'failures': 0,
            'actual_initialized_worker_count': 1,
            'worker_initializations': [{'pid': 123, 'readonly_mmap': True,
                'cuda_initialized': False, 'python_ip_audit_guard_installed': True,
                'module_source_sha256': source_sha, 'module_origin': str(worker)}]}
    report = {'chemistry_pool': pool, 'cached_chemistry_execution_reports': [],
              'cached_producer_proofs_are_current_process_execution': False}
    kwargs = dict(validator=validate_chemistry_execution_report,
                  expected_source_sha256=source_sha, expected_source_root=tmp_path,
                  expected_implementation_binding=binding)
    summary = {'execution': [{'fold': fold, 'parallel_execution': copy.deepcopy(report)}
                              for fold in range(5)]}
    return summary, kwargs, report


def cached_origin(pool, binding):
    body = {'format': 'casmi26-stage4-cached-chemistry-producer-v1',
            'source_binding': binding, 'chemistry_pool': pool}
    return {**body, 'producer_id': semantic_hash(body)}


def test_every_fold_requires_an_actual_complete_cpu_producer(evidence):
    summary, kwargs, _ = evidence
    result = validate_parallel_cv(summary, **kwargs)
    assert {row['fold'] for row in result} == set(range(5))
    assert all(row['current_process']['actual_initialized_worker_count'] == 1 for row in result)
    summary['execution'][4]['parallel_execution']['chemistry_pool']['tasks_completed'] = 1
    with pytest.raises(ArchiveRejected, match='current_worker'):
        validate_parallel_cv(summary, **kwargs)


def test_all_cached_contexts_keep_original_producer_scope(evidence):
    summary, kwargs, report = evidence
    row = summary['execution'][0]['parallel_execution']
    row['cached_chemistry_execution_reports'] = [cached_origin(copy.deepcopy(report['chemistry_pool']),
                                                              kwargs['expected_implementation_binding'])]
    row['chemistry_pool'] = {'backend': 'serial_development_fixture', 'requested_workers': 0}
    result = validate_parallel_cv(summary, **kwargs)
    assert result[0]['current_process'] is None and result[0]['verified_cached_producers'] == 1
    assert result[0]['cached_producers_are_current_process'] is False
    row['cached_producer_proofs_are_current_process_execution'] = True
    with pytest.raises(ArchiveRejected, match='mislabelled'):
        validate_parallel_cv(summary, **kwargs)


def test_cached_producer_cannot_hide_stale_source_or_current_failure(evidence):
    summary, kwargs, report = evidence
    row = summary['execution'][0]['parallel_execution']
    origin = cached_origin(copy.deepcopy(report['chemistry_pool']), kwargs['expected_implementation_binding'])
    row['cached_chemistry_execution_reports'] = [origin]
    row['chemistry_pool']['failures'] = 1
    with pytest.raises(ArchiveRejected):
        validate_parallel_cv(summary, **kwargs)
    row['chemistry_pool'] = {'backend': 'serial_development_fixture', 'requested_workers': 0}
    origin['source_binding'] = {**origin['source_binding'], 'inference/stage4_runtime.py': 'b' * 64}
    origin['producer_id'] = semantic_hash({k: v for k, v in origin.items() if k != 'producer_id'})
    with pytest.raises(ArchiveRejected, match='source_or_hash'):
        validate_parallel_cv(summary, **kwargs)


def application(evidence):
    _, kwargs, report = evidence
    expected = validate_chemistry_execution_report(report, expected_workers=20,
        expected_source_sha256=kwargs['expected_source_sha256'], bundle_root=kwargs['expected_source_root'])
    value = {'parallel_execution': report, 'chemistry_execution_validation': expected,
             'learned_score_cache_scope': 'fresh_per_process_for_all_current_queries'}
    options = dict(validator=validate_chemistry_execution_report,
        expected_source_sha256=kwargs['expected_source_sha256'],
        expected_bundle_root=kwargs['expected_source_root'])
    return value, options


@pytest.mark.parametrize('seconds', [1500., 1799.99])
def test_native30minute_goal_is_separate_from_kaggle25minute_goal(evidence, seconds):
    value, options = application(evidence)
    assert validate_parallel_application(value, whole_wall_seconds=seconds, **options)['validated']


@pytest.mark.parametrize('seconds', [1800., 32400., math.inf, math.nan, True])
def test_full400_complete_does_not_bypass_actual_performance_goal(evidence, seconds):
    value, options = application(evidence)
    with pytest.raises(ArchiveRejected, match='performance_goal'):
        validate_parallel_application(value, whole_wall_seconds=seconds, **options)


def test_fresh_current_cpu_and_learned_inference_cannot_use_old_context_claims(evidence):
    value, options = application(evidence)
    value['learned_score_cache_scope'] = 'previous_completed_scores'
    with pytest.raises(ArchiveRejected, match='fresh_worker'):
        validate_parallel_application(value, whole_wall_seconds=100., **options)
