"""Exact public-commit gate, real format validation and mocked process launches."""
from __future__ import annotations

import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

from src.inference import stage3_commit_smoke as S
from src.inference.submission import ASSERTION_NAMES, write_submission

MODULES = {'numpy', 'polars', 'pyarrow', 'rdkit', 'numba', 'llvmlite', 'PIL', 'torch'}


def worker_report(count, validation=None):
    """Synthetic execution evidence; tests never start Torch or a subprocess."""
    if validation is None:
        validation = {'molecules': count, 'assertions_count': 10, 'all_passed': True,
            'assertions': {name: True for name in ASSERTION_NAMES}}
    return {'status': 'STAGE3_OFFLINE_INFERENCE_COMPLETED', 'model_scope': '5fold_ensemble',
        'inference_device': 'cuda', 'gpu_name': 'Tesla T4', 'test_molecules': count,
        'execution_environment': {'fresh_python_process': True, 'python_target_executed': '3.13',
            'cpu_only_torch': False, 'cuda_available': True, 'torch_provider': 'system_cuda',
            'system_cuda_torch_preserved': True, 'inference_device': 'cuda',
            'native_cuda_probe_passed': True, 'gpu_name': 'Tesla T4',
            'module_origins_verified': {name: True for name in MODULES}},
        'bundle_verification': {'verified': True, 'model_scope': '5fold_ensemble',
            'bundle_manifest_sha256': 'a' * 64},
        'python_socket_network_blocked': True, 'network_isolation_verified': False,
        'production_cv_blacklist_loaded': False, 'kaggle_submitted': False,
        'submission_validation': validation, 'formula_failure_queries': 0,
        'formula_ensemble_successful_models_distribution': {'5': count},
        'formula_ensemble_status_counts_by_fold': {str(fold): {'ok': count} for fold in range(5)},
        'cold_start_seconds': 12., 'inference_loop_elapsed_seconds': 6., 'elapsed_seconds': 18.,
        'peak_cuda_memory_bytes': 123456, 'gpu_execution_settings': {'gpu_name': 'Tesla T4'}}


@pytest.fixture
def public_input(tmp_path, monkeypatch):
    ids = ['fixture-z', 'fixture-a', 'fixture-m'] + [f'fixture-{i:03d}' for i in range(3, 400)]
    rows = [{'molecule_id': name, 'precursor_mz': 201.1, 'adduct': '[M+H]+',
             'ms2_mzs': [50., 70.], 'ms2_normalized_intensities': [0.4, 0.6],
             'collision_energy_ev': 10. + repeat}
            for repeat in range(2) for name in ids]
    rows.append({**rows[0], 'collision_energy_ev': 30.})
    frame = pl.DataFrame(rows)
    path = tmp_path / 'current_test.parquet'
    frame.write_parquet(path)
    monkeypatch.setattr(S, 'EXPECTED_PUBLIC_TEST_SHA256', S.file_sha256(path))
    monkeypatch.setattr(S, 'PUBLIC_TEST_SPECTRA', frame.height)
    monkeypatch.delenv('KAGGLE_IS_COMPETITION_RERUN', raising=False)
    return path, frame, ids


def smoke_files(public_input, tmp_path):
    path, _, ids = public_input
    selected = ids[:3]
    csv = tmp_path / 'actual-three' / 'submission.csv'
    validation = write_submission(pl.DataFrame({'molecule_id': selected,
        'smiles': ['CC;CCC', 'CO;CCO', 'CN;CCN']}), selected, csv)
    report_path = csv.with_name(S.REPORT_NAME)
    report = worker_report(3, validation)
    report_path.write_text(json.dumps(report))
    return csv, report_path


def test_fixed_public_gate_and_three_query_contract_are_explicit():
    assert S.SMOKE_INFERENCE_MOLECULES == 3
    assert S.PUBLIC_TEST_MOLECULES == 400
    assert S.PUBLIC_TEST_SPECTRA == 1213
    assert S.EXPECTED_PUBLIC_TEST_SHA256 == '2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0'


@pytest.mark.parametrize('rerun, permitted', [(None, True), ('', True), ('0', False),
    ('false', False), ('true', False), ('arbitrary-nonempty-value', False)])
def test_nonempty_rerun_always_disables_smoke_even_with_exact_public_hash(public_input, rerun, permitted):
    path, _, _ = public_input
    environment = {} if rerun is None else {'KAGGLE_IS_COMPETITION_RERUN': rerun}
    gate = S.public_commit_gate(path, environment)
    assert gate['kaggle_is_competition_rerun'] is bool(rerun)
    assert S.use_public_commit_smoke(gate) is permitted


def test_changed_input_hash_disables_smoke(public_input):
    path, _, _ = public_input
    with path.open('ab') as stream: stream.write(b'synthetic mutation')
    gate = S.public_commit_gate(path, {})
    assert gate['public_test_hash_matched'] is False
    assert S.use_public_commit_smoke(gate) is False


def test_prepare_keeps_all_spectra_of_first_three_ids_and_original_order(public_input, tmp_path):
    path, frame, ids = public_input
    subset_path = tmp_path / 'subset.parquet'
    summary = S.prepare_smoke_subset(path, subset_path)
    subset = pl.read_parquet(subset_path)
    assert subset.equals(frame.filter(pl.col('molecule_id').is_in(ids[:3])))
    assert subset['molecule_id'].to_list() == ids[:3] + ids[:3] + [ids[0]]
    assert summary['actual_inference_molecules'] == 3 and summary['test_molecules'] == 400
    assert summary['smoke_spectra'] == 7 and summary['test_spectra'] == frame.height


@pytest.mark.parametrize('violation', ['rerun', 'hash'])
def test_prepare_and_merge_cannot_bypass_gate_when_called_directly(public_input, tmp_path, monkeypatch, violation):
    path, _, _ = public_input
    csv, report = smoke_files(public_input, tmp_path)
    if violation == 'rerun': monkeypatch.setenv('KAGGLE_IS_COMPETITION_RERUN', 'false')
    else: monkeypatch.setattr(S, 'EXPECTED_PUBLIC_TEST_SHA256', '0' * 64)
    with pytest.raises(RuntimeError): S.prepare_smoke_subset(path, tmp_path / 'forbidden.parquet')
    with pytest.raises(RuntimeError): S.merge_smoke_predictions(path, csv, report, tmp_path / 'forbidden.csv')
    assert not (tmp_path / 'forbidden.parquet').exists() and not (tmp_path / 'forbidden.csv').exists()


def test_merge_uses_three_real_predictions_and_397_explicit_carbon_fallback_with_ten_real_assertions(public_input, tmp_path):
    path, _, ids = public_input
    csv, report = smoke_files(public_input, tmp_path)
    output = tmp_path / 'submission.csv'
    result = S.merge_smoke_predictions(path, csv, report, output)
    actual = pl.read_csv(output)
    assert actual.columns == ['molecule_id', 'smiles'] and actual['molecule_id'].to_list() == ids
    assert actual['smiles'].to_list()[:3] == ['CC;CCC', 'CO;CCO', 'CN;CCN']
    assert actual['smiles'].to_list()[3:] == ['C'] * 397
    assert result['actual_inference_molecules'] == 3 and result['fallback_molecules'] == 397
    validation = result['submission_validation']
    assert validation['assertions_count'] == 10 and validation['all_passed'] is True
    assert set(validation['assertions']) == set(ASSERTION_NAMES) and all(validation['assertions'].values())
    assert result['submission_csv_sha256'] == S.file_sha256(output)


@pytest.mark.parametrize('violation', ['formula_failure', 'incomplete_five_model_coverage', 'module_origin'])
def test_smoke_worker_requires_genuine_five_formula_models_and_complete_cuda_contract(violation):
    report = worker_report(3)
    if violation == 'formula_failure': report['formula_failure_queries'] = 1
    elif violation == 'incomplete_five_model_coverage':
        report['formula_ensemble_successful_models_distribution'] = {'5': 2, '4': 1}
    else: report['execution_environment']['module_origins_verified']['torch'] = False
    with pytest.raises(ValueError): S.validate_worker_report(report, expected_molecules=3)


def test_full_worker_validation_does_not_add_smoke_only_formula_health_restrictions():
    report = worker_report(17)
    report['formula_failure_queries'] = 4
    report['formula_ensemble_successful_models_distribution'] = {'5': 13, '0': 4}
    S.validate_worker_report(report)


def test_timing_uses_actual_three_query_loop_and_labels_estimate():
    timing = S._timing(worker_report(3), elapsed=25.)
    assert timing['cold_start_seconds'] == 12. and timing['inference_loop_elapsed_seconds'] == 6.
    assert timing['mean_inference_loop_seconds_per_query'] == 2.
    assert timing['estimated_400_inference_loop_seconds'] == 800.
    assert timing['estimated_400_total_seconds'] == 812.
    assert timing['estimated_400_under_two_hours'] is True
    assert timing['independent_model_phase_timings_measured'] is False
    assert 'estimate' in timing['estimate_scope'] and 'batch effects unknown' in timing['estimate_scope']


def test_timing_at_two_hours_is_unhealthy():
    report = worker_report(3)
    report['cold_start_seconds'], report['inference_loop_elapsed_seconds'] = 0., 54.
    assert S._timing(report, elapsed=60.)['estimated_400_total_seconds'] == 7200.
    assert S._timing(report, elapsed=60.)['estimated_400_under_two_hours'] is False


@pytest.mark.parametrize('rerun, count', [('true', 17), ('false', 401), ('', 29)])
def test_full_branch_only_probes_then_runs_original_worker_on_complete_current_input(tmp_path, monkeypatch, rerun, count):
    path = tmp_path / 'current_test.parquet'
    path.write_bytes(b'synthetic replacement file never projected by full wrapper')
    monkeypatch.setenv('KAGGLE_IS_COMPETITION_RERUN', rerun)
    if rerun: monkeypatch.setattr(S, 'EXPECTED_PUBLIC_TEST_SHA256', S.file_sha256(path))
    else: monkeypatch.setattr(S, 'EXPECTED_PUBLIC_TEST_SHA256', '0' * 64)
    args = SimpleNamespace(test_path=path, output_path=tmp_path / 'output/submission.csv',
        working_root=tmp_path / 'working', bundle_root=tmp_path / 'immutable-bundle',
        dependency_root=tmp_path / 'scientific-overrides', timeout_seconds=10000.)
    calls = []
    def forbidden(*a, **kw): pytest.fail('Full branch prepared or merged fallback')
    monkeypatch.setattr(S, 'prepare_smoke_subset', forbidden)
    monkeypatch.setattr(S, 'merge_smoke_predictions', forbidden)
    def runner(command, **kwargs):
        calls.append(command)
        assert command[1:3] == ['-I', '-B'] and kwargs['check'] is True and kwargs['timeout'] > 0
        if '--internal-stage' in command:
            assert command[command.index('--internal-stage') + 1] == 'gpu-probe'
            result = Path(command[command.index('--stage-result') + 1])
            result.write_text(json.dumps({'cuda_available': True, 'gpu_name': 'Tesla T4',
                'gpu_model_matched': True, 'native_cuda_probe_passed': True}))
        else:
            assert command[3] == str(args.bundle_root / 'src/inference/stage3_bundle.py')
            assert command[command.index('--test-path') + 1] == str(path)
            for flag in ('--expected-molecules', '--subset-path', '--smoke-csv', '--smoke-report'):
                assert flag not in command
            args.output_path.with_name(S.REPORT_NAME).write_text(json.dumps(worker_report(count)))
    result = S.run(args, runner=runner, monotonic=itertools.count().__next__)
    assert len(calls) == 2
    assert result['test_molecules'] == result['actual_inference_molecules'] == count
    assert result['fallback_molecules'] == 0 and result['full_current_test_inference_executed'] is True
    assert result['actual_400_inference_executed'] is False


@pytest.mark.parametrize('loop_seconds, healthy', [(6., True), (60., False)])
def test_smoke_wrapper_reports_only_three_real_queries_and_preserves_failed_health(public_input, tmp_path, loop_seconds, healthy):
    path, _, ids = public_input
    working = tmp_path / 'working'
    args = SimpleNamespace(test_path=path, output_path=working / 'submission.csv', working_root=working,
        bundle_root=tmp_path / 'immutable-bundle', dependency_root=tmp_path / 'overrides', timeout_seconds=10000.)
    calls = []
    def option(command, name): return Path(command[command.index(name) + 1])
    def runner(command, **kwargs):
        calls.append(command)
        assert kwargs['check'] is True and command[1:3] == ['-I', '-B']
        if '--internal-stage' in command:
            stage = command[command.index('--internal-stage') + 1]
            if stage == 'gpu-probe':
                value = {'cuda_available': True, 'gpu_name': 'Tesla T4', 'gpu_model_matched': True,
                    'native_cuda_probe_passed': True}
            elif stage == 'prepare':
                value = S.prepare_smoke_subset(path, option(command, '--subset-path'))
            else:
                assert stage == 'merge'
                value = S.merge_smoke_predictions(path, option(command, '--smoke-csv'),
                    option(command, '--smoke-report'), args.output_path)
            S._write_json(option(command, '--stage-result'), value)
        else:
            assert command[command.index('--expected-molecules') + 1] == '3'
            subset = pl.read_parquet(option(command, '--test-path'))
            assert subset['molecule_id'].unique(maintain_order=True).to_list() == ids[:3]
            output = option(command, '--output-path')
            validation = write_submission(pl.DataFrame({'molecule_id': ids[:3], 'smiles': ['CC', 'CO', 'CN']}), ids[:3], output)
            report = worker_report(3, validation)
            report.update(inference_loop_elapsed_seconds=loop_seconds, elapsed_seconds=12. + loop_seconds)
            S._write_json(output.with_name(S.REPORT_NAME), report)
    if healthy:
        result = S.run(args, runner=runner, monotonic=itertools.count().__next__)
    else:
        with pytest.raises(TimeoutError, match='linear estimate'):
            S.run(args, runner=runner, monotonic=itertools.count().__next__)
        result = json.loads(args.output_path.with_name(S.REPORT_NAME).read_text())
    assert len(calls) == 4
    assert result['status'] == (S.SMOKE_STATUS if healthy else 'FAST_PUBLIC_COMMIT_SMOKE_HEALTH_FAILED')
    assert result['actual_inference_molecules'] == 3 and result['fallback_molecules'] == 397
    assert result['actual_400_inference_executed'] is False and result['full_current_test_inference_executed'] is False
    assert result['fallback_is_model_prediction'] is False and result['scores'] == {'cv': None, 'leaderboard': None}
    assert result['formula_failure_queries'] == 0 and result['formula_ensemble_successful_models_distribution'] == {'5': 3}
    assert result['smoke_health_limit_passed'] is healthy
    assert result['submission_validation']['assertions_count'] == 10 and result['submission_validation']['all_passed'] is True


def test_explicit_public_spectrum_count_recheck_fails_closed_before_subset_or_fallback(public_input, tmp_path, monkeypatch):
    path, frame, _ = public_input
    csv, report = smoke_files(public_input, tmp_path)
    monkeypatch.setattr(S, 'PUBLIC_TEST_SPECTRA', frame.height + 1)
    with pytest.raises(ValueError, match='1213 spectra'):
        S.prepare_smoke_subset(path, tmp_path / 'wrong.parquet')
    with pytest.raises(ValueError, match='1213 spectra'):
        S.merge_smoke_predictions(path, csv, report, tmp_path / 'wrong.csv')
    assert not (tmp_path / 'wrong.parquet').exists() and not (tmp_path / 'wrong.csv').exists()
