"""Branch/format contracts on CPU fixtures; no claims of real GPU inference."""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

from src.inference import stage4_smoke_notebook as S
from src.inference.submission import validate_submission, write_submission


@pytest.mark.parametrize('flag', [None, '', '0', 'false', 'False', '1', 'True', ' '])
@pytest.mark.parametrize('hash_matches', [True, False])
def test_double_lock_any_nonempty_flag_or_changed_input_runs_full(monkeypatch, flag, hash_matches):
    if flag is None: monkeypatch.delenv('KAGGLE_IS_COMPETITION_RERUN', raising=False)
    else: monkeypatch.setenv('KAGGLE_IS_COMPETITION_RERUN', flag)
    digest = S.PUBLIC_TEST_SHA256 if hash_matches else 'f' * 64
    smoke = S.is_public_commit_smoke(digest)
    assert smoke == (not bool(flag) and hash_matches)
    ids = ['query-' + str(i) for i in range(400)]
    assert S.select_inference_ids(ids, smoke) == (ids[:3] if smoke else ids)


def test_public_hash_is_exact_official_controller_constant_without_importing_controller():
    controller = Path(__file__).resolve().parents[1] / 'scripts/submit_stage4_kaggle.py'
    value = next(node.value.value for node in ast.parse(controller.read_text()).body
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'PUBLIC_TEST_SHA' for target in node.targets))
    assert S.PUBLIC_TEST_SHA256 == value


def test_hidden_selection_retains_every_actual_id_and_public_is_first_seen_three():
    ids = ['third', 'first', 'third', 'second'] + ['query-' + str(i) for i in range(397)]
    unique = list(dict.fromkeys(ids))
    assert len(unique) == 400
    assert S.select_inference_ids(ids, True) == ['third', 'first', 'second']
    assert S.select_inference_ids(ids, False) == unique
    assert S.select_inference_ids(['one', 'two', 'one'], False) == ['one', 'two']
    with pytest.raises(ValueError): S.select_inference_ids(['one', 'two'], True)
    with pytest.raises(ValueError): S.select_inference_ids([''], False)


def test_three_real_rankings_and_397_legal_fallbacks_pass_actual_ten_format_checks(tmp_path):
    ids = ['query-' + str(i) for i in range(400)]
    real = [{'molecule_id': ids[2], 'smiles': 'CCC'}, {'molecule_id': ids[0], 'smiles': 'CCN;CCO'},
        {'molecule_id': ids[1], 'smiles': 'CCCO'}]
    rows = S.compose_public_smoke_rows(ids, real, 'CCO')
    assert [row['molecule_id'] for row in rows] == ids
    assert [row['smiles'] for row in rows[:3]] == ['CCN;CCO', 'CCCO', 'CCC']
    assert len(rows[3:]) == 397 and all(row['smiles'] == 'CCO' for row in rows[3:])
    path = tmp_path / 'submission.csv'
    result = write_submission(rows, ids, path)
    assert result['assertions_count'] == 10 and result['all_passed'] and result['molecules'] == 400
    assert validate_submission(path, ids, csv_path=path)['all_passed']
    with pytest.raises(ValueError): S.compose_public_smoke_rows(ids, real[:2], 'CCO')
    with pytest.raises(ValueError): S.compose_public_smoke_rows(ids, [*real[:2], real[0]], 'CCO')
    with pytest.raises(ValueError): S.compose_public_smoke_rows(ids, [*real[:2], {'molecule_id': ids[3], 'smiles': 'CCO'}], 'CCO')


def test_notebook_preserves_exact_full_branch_bootstrap_cuda_and_compiles():
    from src.inference.stage4_bundle import NOTEBOOK_BOOTSTRAP, NOTEBOOK_INFERENCE
    notebook = S.stage4_smoke_notebook('a' * 64)
    assert notebook['metadata']['gpu'] is True
    code = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
    assert code[1] == NOTEBOOK_BOOTSTRAP
    namespace = {}; exec(code[0], namespace)
    assert namespace['ORIGINAL_FULL_INFERENCE_SOURCE'] == NOTEBOOK_INFERENCE
    assert hashlib.sha256(namespace['PUBLIC3_WORKER_SOURCE'].encode()).hexdigest() == namespace['EXPECTED_PUBLIC3_WORKER_SHA256']
    assert '--no-index' in code[1] and 'plan["torch_installation_allowed"] is False' in code[1]
    assert 'exec(ORIGINAL_FULL_INFERENCE_SOURCE, globals())' in code[2]
    for i, cell in enumerate(code): compile(cell, '<notebook-cell-' + str(i) + '>', 'exec')
    compile(namespace['PUBLIC3_WORKER_SOURCE'], '<public3-worker>', 'exec')
    with pytest.raises(ValueError): S.stage4_smoke_notebook('a' * 63)
    with pytest.raises(ValueError): S.stage4_smoke_notebook('a' * 64, 'b' * 64)


@pytest.mark.parametrize('flag,digest', [('0', S.PUBLIC_TEST_SHA256), ('false', S.PUBLIC_TEST_SHA256),
    ('', 'f' * 64), (None, 'f' * 64)])
def test_generated_notebook_dispatches_hidden_to_original_full_cell(monkeypatch, tmp_path, flag, digest):
    if flag is None: monkeypatch.delenv('KAGGLE_IS_COMPETITION_RERUN', raising=False)
    else: monkeypatch.setenv('KAGGLE_IS_COMPETITION_RERUN', flag)
    notebook = S.stage4_smoke_notebook('a' * 64)
    code = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
    input_path = tmp_path / 'test.parquet'; input_path.touch()
    bundle = tmp_path / 'bundle'; bundle.mkdir()
    def path_factory(value):
        if value == '/kaggle/input': return SimpleNamespace(rglob=lambda name: iter([input_path]))
        return Path(value)
    ids = ['query-' + str(i) for i in range(400)]
    namespace = {}; exec(code[0], namespace)
    namespace.update(Path=path_factory, BUNDLE_ROOT=bundle, os=__import__('os'), sha=lambda path: digest,
        ORIGINAL_FULL_INFERENCE_SOURCE='FULL_IDS_ACTUALLY_DISPATCHED = list(CURRENT_IDS)', CURRENT_IDS=ids)
    exec(code[2], namespace)
    assert namespace['FULL_IDS_ACTUALLY_DISPATCHED'] == ids
    assert namespace['is_public_commit_smoke'] is False
    assert not (tmp_path / 'stage4_public3_smoke_worker.py').exists()


def _fixture_worker(monkeypatch, tmp_path, flag, public_hash):
    """Mock hardware/model work; exercise real branch/subset/formatter plumbing."""
    if flag is None: monkeypatch.delenv('KAGGLE_IS_COMPETITION_RERUN', raising=False)
    else: monkeypatch.setenv('KAGGLE_IS_COMPETITION_RERUN', flag)
    source = S.smoke_worker_source()
    worker_path = tmp_path / 'worker.py'; worker_path.write_text(source)
    namespace = {'__name__': 'worker_test_fixture', '__file__': str(worker_path)}; exec(source, namespace)
    test = tmp_path / 'test.parquet'
    ids = ['query-' + str(i) for i in range(400)]
    pl.DataFrame({'molecule_id': [query for query in ids for _ in range(2)], 'fixture': list(range(800))}).write_parquet(test)
    original_sha = namespace['file_sha']
    namespace['file_sha'] = lambda path: public_hash if Path(path) == test else original_sha(path)
    calls = []
    def full(root, path, output, **kwargs):
        actual = pl.read_parquet(path)['molecule_id'].unique(maintain_order=True).to_list()
        calls.append({'path': Path(path), 'ids': actual, 'options': kwargs})
        validation = write_submission([{'molecule_id': query, 'smiles': 'CCN'} for query in actual], actual, output)
        sample = {'status': 'STAGE4_FULL_INFERENCE_COMPLETED', 'model_scope': '5fold_ensemble',
            'test_molecules': len(actual), 'actual_inference_molecules': len(actual), 'fallback_molecules': 0,
            'all_current_test_molecules_inferred': True, 'public_commit_shortcut_used': False,
            'actual_cuda_scoring_verified': True, 'catalogue': {'rows': 4230315},
            'production_loading': {'chemistry_execution_options': {'chemistry_workers': 4, 'chemistry_parallel_backend': 'spawn'}},
            'execution_environment': {'fresh_python_process': True, 'python_target_executed': '3.13', 'system_cuda_torch_preserved': True},
            'submission_validation': validation, 'inference_loop_elapsed_seconds': 0., 'cold_start_seconds': 0.,
            'bundle_verification': {'manifest_sha256': 'a' * 64}}
        Path(output).with_name('stage4_offline_inference_report.json').write_text(json.dumps(sample))
        return sample
    api = {'run_full_inference': full, 'verify_small_assets_stdlib': lambda *args, **kw: None,
        '_system_cuda_snapshot': lambda *args, **kw: None,
        'validate_cuda_inventory': lambda names, **kw: names == ['Tesla T4', 'Tesla T4']}
    namespace['checked_bundle_api'] = lambda *args: api
    fake_torch = SimpleNamespace(version=SimpleNamespace(cuda='fixture'), cuda=SimpleNamespace(
        is_available=lambda: True, device_count=lambda: 2, get_device_name=lambda index: 'Tesla T4'))
    monkeypatch.setitem(__import__('sys').modules, 'torch', fake_torch)
    monkeypatch.setattr(namespace['signal'], 'signal', lambda *args: None)
    monkeypatch.setattr(namespace['signal'], 'setitimer', lambda *args: None)
    output = tmp_path / 'submission.csv'
    result = namespace['main'](['--bundle-root', str(tmp_path / 'bundle'), '--dependency-root', str(tmp_path / 'deps'),
        '--test-path', str(test), '--output-path', str(output), '--cache-root', str(tmp_path / 'cache'),
        '--bundle-manifest-sha256', 'a' * 64, '--timeout-seconds', '120'])
    return result, calls, output, ids


def test_standalone_public_worker_runs_three_original_pipeline_queries_and_honest_full_csv(monkeypatch, tmp_path):
    result, calls, output, ids = _fixture_worker(monkeypatch, tmp_path, '', S.PUBLIC_TEST_SHA256)
    assert result == 0 and len(calls) == 1
    assert calls[0]['ids'] == ids[:3] and calls[0]['path'] != tmp_path / 'test.parquet'
    assert calls[0]['options']['expected_molecules'] == 3
    assert calls[0]['options']['require_t4x2'] is True and calls[0]['options']['chemistry_workers'] == 4
    report = json.loads(output.with_name('stage4_offline_inference_report.json').read_text())
    assert report['status'] == S.SMOKE_STATUS
    assert report['actual_inference_molecules'] == 3 and report['fallback_molecules'] == 397
    assert report['test_molecules'] == 400 and not report['all_current_test_molecules_inferred']
    assert report['public_commit_shortcut_used'] is True
    assert report['sample_molecule_ids'] == ids[:3]
    assert report['smoke_policy']['doublelock_environment_empty'] and report['smoke_policy']['doublelock_public_hash_matched']
    assert report['timing_estimate']['projection_is_unverified']
    assert not report['actual_full400_under_25_minutes'] and not report['native_hidden_or_full400_success_claimed']
    sample = output.parent / report['sample_submission']['path']
    raw_report = output.parent / report['sample_report']['path']
    assert hashlib.sha256(sample.read_bytes()).hexdigest() == report['sample_submission']['sha256']
    assert hashlib.sha256(raw_report.read_bytes()).hexdigest() == report['sample_report']['sha256']
    assert json.loads(raw_report.read_text())['actual_inference_molecules'] == 3
    assert validate_submission(output, ids, csv_path=output)['assertions_count'] == 10


@pytest.mark.parametrize('flag,digest', [('0', S.PUBLIC_TEST_SHA256), ('false', S.PUBLIC_TEST_SHA256), ('', 'f' * 64)])
def test_standalone_worker_rechecks_lock_and_dispatches_full_original_input(monkeypatch, tmp_path, flag, digest):
    result, calls, output, ids = _fixture_worker(monkeypatch, tmp_path, flag, digest)
    assert result == 0 and len(calls) == 1
    assert calls[0]['path'] == tmp_path / 'test.parquet' and calls[0]['ids'] == ids
    assert 'expected_molecules' not in calls[0]['options']
    assert not (tmp_path / 'stage4_public3').exists()
    report = json.loads(output.with_name('stage4_offline_inference_report.json').read_text())
    assert report['status'] == 'STAGE4_FULL_INFERENCE_COMPLETED'
    assert report['actual_inference_molecules'] == 400 and report['fallback_molecules'] == 0


def test_projection_includes_measured_bootstrap_and_never_claims_actual_full400():
    base = {'status': S.SMOKE_STATUS, 'whole_worker_elapsed_seconds': 20.,
        'timing_estimate': {'fixed_startup_seconds': 14., 'sample_loop_seconds': 6.,
            'sample_mean_seconds_per_molecule': 2., 'projected_400_seconds': 814., 'projection_is_unverified': True}}
    report = S.finish_notebook_report(base, 35.)
    timing = report['timing_estimate']
    assert timing['notebook_overhead_seconds'] == 15.
    assert timing['worker_fixed_startup_seconds'] == 14. and timing['fixed_startup_seconds'] == 29.
    assert timing['worker_projected_400_seconds'] == 814.
    assert timing['projected_400_seconds'] == timing['projected_400_whole_notebook_seconds'] == 829.
    assert base['timing_estimate']['projected_400_seconds'] == 814.
    assert report['whole_notebook_budget_seconds'] == 32400
    assert not report['actual_400_under_25_minutes_including_bootstrap']
    assert not report['actual_400_under_30_minutes_including_bootstrap']
    # The Notebook reports a bad projection for the independent controller to
    # diagnose; it must not replace the actual nine-hour wall deadline with it.
    slow = {**base, 'timing_estimate': {**base['timing_estimate'], 'projected_400_seconds': 40000.}}
    assert S.finish_notebook_report(slow, 35.)['timing_estimate']['projected_400_seconds'] == 40015.
    with pytest.raises(ValueError): S.finish_notebook_report(base, 19.)
    with pytest.raises(ValueError): S.finish_notebook_report(base, 32400.)
    with pytest.raises(ValueError): S.finish_notebook_report({**base, 'timing_estimate': {**base['timing_estimate'], 'projected_400_seconds': float('nan')}}, 35.)
