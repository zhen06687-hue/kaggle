"""Synthetic local controller checks; no API, GPU, or inference claims."""
import copy
import fcntl
import importlib
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.inference import stage4_public3_control as C
from src.inference import stage4_smoke_notebook as G
from src.inference.submission import write_submission


def timing_report():
    return {'whole_notebook_elapsed_seconds': 35., 'whole_worker_elapsed_seconds': 20.,
        'timing_estimate': {'fixed_startup_seconds': 29., 'sample_mean_seconds_per_molecule': 2.,
            'notebook_overhead_seconds': 15., 'worker_fixed_startup_seconds': 14.,
            'projected_400_whole_notebook_seconds': 829., 'sample_loop_seconds': 6.,
            'projected_400_seconds': 829., 'projection_is_unverified': True}}


def test_whole_estimate_includes_measured_bootstrap_exactly_once():
    assert C.estimated_whole400(timing_report()) == 829
    invalid = timing_report()
    invalid['timing_estimate']['fixed_startup_seconds'] = 14.
    with pytest.raises(RuntimeError): C.estimated_whole400(invalid)


@pytest.mark.parametrize('field', tuple(k for k in timing_report()['timing_estimate'] if k != 'projection_is_unverified'))
@pytest.mark.parametrize('invalid', [None, float('nan'), float('inf'), -1., True])
def test_estimate_rejects_unmeasured_or_nonfinite_components(field, invalid):
    report = timing_report(); report['timing_estimate'][field] = invalid
    with pytest.raises((RuntimeError, TypeError)): C.estimated_whole400(report)


def fixture_controller(tmp_path, estimate):
    output = tmp_path / 'output-v2'
    (output / 'stage4_public3').mkdir(parents=True)
    for name in ('submission.csv', C.S.REPORT, C.SAMPLE_CSV, C.SAMPLE_REPORT, C.SAMPLE_TEST):
        p = output / name; p.write_bytes(('FAKE_UNIT_ARTIFACT:' + name).encode()); p.chmod(0o600)
    c = object.__new__(C.SmokeController)
    c.work_dir = tmp_path; c.journal = tmp_path / 'FAKE-controller.json'; c.binding_sha = 'f' * 64
    value = {'status': 'VERIFIED_PUBLIC3', 'kernel_version': 2, 'kernel_id': C.KERNEL_ID,
        'dataset_version': 1, 'binding_sha256': c.binding_sha,
        'csv_sha256': C.sha(output / 'submission.csv'), 'report_sha256': C.sha(output / C.S.REPORT),
        'sample_artifact_sha256': {n: C.sha(output / n) for n in (C.SAMPLE_CSV, C.SAMPLE_REPORT, C.SAMPLE_TEST)},
        'actual_inference_molecules': 3, 'fallback_molecules': 397,
        'independent_csv_assertions_count': 10, 'sample_independent_csv_assertions_count': 10,
        'projected_whole400_seconds': estimate}
    state = {'format': 'FAKE_UNIT_FIXTURE', 'push': {'kernel_version': 2, 'kernel_id': C.KERNEL_ID, 'dataset_version': 1}, 'verification': value}
    c._load = lambda: state; c._complete = lambda current: 2
    c._reconcile_submission = lambda current: None; c.public_state = lambda current: current
    return c, state


@pytest.mark.parametrize('estimate,allowed', [(32399.999, True), (0., True), (32400., False),
    (32400.1, False), (float('nan'), False), (float('inf'), False), (-1., False),
    (None, False), (True, False), ('829', False)])
def test_submit_actual_fcntl_lock_honest_message_budget_and_no_duplicate(tmp_path, estimate, allowed):
    c, state = fixture_controller(tmp_path, estimate); submitted = []
    def submit(*args):
        with (tmp_path / 'operation.lock').open('a') as lock:
            with pytest.raises(BlockingIOError): fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert state['submission']['status'] == 'SUBMIT_STARTED'
        assert 'public3 plus397 format verified' in args[2] and 'full400 verified' not in args[2]
        submitted.append(args); return {'ref': 123}
    c.backend = SimpleNamespace(limits=lambda: {'allowed_now': 1}, submit=submit)
    if allowed:
        c.submit(); c.submit(); assert len(submitted) == 1
        assert state['submission']['status'] == 'CODE_SUBMITTED'
    else:
        with pytest.raises((C.S.SubmitError, RuntimeError)): c.submit()
        assert submitted == [] and 'submission' not in state


def test_changed_nested_real_sample_cannot_reuse_verification(tmp_path):
    c, state = fixture_controller(tmp_path, 829.)
    (tmp_path / 'output-v2' / C.SAMPLE_CSV).write_text('FAKE_CHANGED')
    c.backend = SimpleNamespace(limits=lambda: {'allowed_now': 1}, submit=lambda *a: pytest.fail('API must not run'))
    with pytest.raises(RuntimeError): c.submit()


def test_native_push_explicit_save_run_all_and_persists_request_before_exactly_one_call(tmp_path, monkeypatch):
    # Only SDK schema imports; no authentication and no native client/network.
    sdk = Path('/workspace/kaggle-api-venv/lib/python3.12/site-packages')
    if sdk.is_dir(): monkeypatch.syspath_prepend(str(sdk))
    service = pytest.importorskip('kagglesdk.kernels.types.kernels_api_service')
    enums = importlib.import_module('kagglesdk.kernels.types.kernels_enums')
    backend = object.__new__(C.OfficialBackend); backend.work_dir = tmp_path
    backend._owner = lambda: None; calls = []
    def save(req):
        recorded = C.P.read_json(tmp_path / 'actual_save_request_before_call_private.json')
        assert recorded['kernel_execution_type_numeric'] == 1
        assert req.kernel_execution_type == enums.KernelExecutionType.SAVE_AND_RUN_ALL
        assert req.is_private is True and req.enable_gpu is True and req.enable_internet is False
        assert req.enable_tpu is False and req.dataset_data_sources == [C.S.DATASET + '/1']
        assert req.competition_data_sources == [C.S.COMPETITION] and req.machine_shape == 'NvidiaTeslaT4'
        calls.append(req)
        response = SimpleNamespace(error=None, invalid_dataset_sources=[], invalid_competition_sources=[],
            invalid_kernel_sources=[], invalid_model_sources=[], invalid_tags=[], ref=C.S.KERNEL,
            url=None, version_number=2, kernel_id=C.KERNEL_ID)
        response.to_dict = lambda **kwargs: {'error': None, 'versionNumber': 2, 'kernelId': C.KERNEL_ID}
        return response
    @contextmanager
    def client(): yield SimpleNamespace(kernels=SimpleNamespace(kernels_api_client=SimpleNamespace(save_kernel=save)))
    backend._native_client = client
    notebook = {'cells': [{'cell_type': 'code', 'source': 'FAKE_UNIT_TEST_ONLY = True'}]}
    result = backend.push(notebook, kernel_ref=C.S.KERNEL, dataset_ref=C.S.DATASET, dataset_version=1, timeout=7200)
    assert len(calls) == 1 and result == {'ref': C.S.KERNEL, 'version': 2, 'kernel_id': C.KERNEL_ID}
    assert (tmp_path / 'actual_push_response_private.json').exists()


@pytest.mark.parametrize('field,value', [('is_private', False), ('enable_gpu', False), ('enable_internet', True),
    ('competitions', []), ('kernels', ['other']), ('models', ['other']), ('code_sha256', '0' * 64)])
def test_provider_base_projection_does_not_relax_other_metadata(tmp_path, field, value):
    c = object.__new__(C.SmokeController); c.work_dir = tmp_path; c.binding = {'code_sha256': 'a' * 64}
    c._dataset = lambda version: version
    c._load = lambda: {'push': {'kernel_id': C.KERNEL_ID, 'kernel_version': 2}}
    C.P.write_json(tmp_path / 'actual_push_response_private.json', {'kernelId': C.KERNEL_ID, 'versionNumber': 2,
        'error': None, **{k: [] for k in ('invalidDatasetSources','invalidCompetitionSources','invalidKernelSources','invalidModelSources','invalidTags')}})
    info = {'ref': C.S.KERNEL, 'version': 2, 'kernel_id': C.KERNEL_ID, 'datasets': [C.S.DATASET],
        'is_private': True, 'enable_gpu': True, 'enable_internet': False, 'competitions': [C.S.COMPETITION],
        'kernels': [], 'models': [], 'code_sha256': 'a' * 64}
    c._kernel_matches(info, 2, 1, C.KERNEL_ID)
    assert info['datasets'] == [C.S.DATASET]
    info[field] = value
    with pytest.raises((RuntimeError, C.S.SubmitError)): c._kernel_matches(info, 2, 1, C.KERNEL_ID)


def complete_smoke_fixture(tmp_path, monkeypatch):
    """Real local parquet/subset/formatter; hardware assertions are explicit unit fixtures."""
    import polars as pl
    ids = ['FAKE_UNIT_QUERY_' + str(i) for i in range(400)]
    test = tmp_path / 'public.parquet'; sample_test = tmp_path / 'first3.parquet'
    frame = pl.DataFrame({'molecule_id': [q for q in ids for _ in range(2)], 'FAKE_UNIT_SPECTRUM': list(range(800))})
    frame.write_parquet(test); frame.filter(pl.col('molecule_id').is_in(ids[:3])).write_parquet(sample_test)
    monkeypatch.setattr(C.S, 'PUBLIC_TEST_SHA', C.sha(test))
    csv_path = tmp_path / 'submission.csv'; sample_csv = tmp_path / 'sample.csv'
    raw_rows = [{'molecule_id': q, 'smiles': 'CCO'} for q in ids[:3]]
    full_check = write_submission(G.compose_public_smoke_rows(ids, raw_rows, 'CCO'), ids, csv_path)
    sample_check = write_submission(raw_rows, ids[:3], sample_csv)
    independent = copy.deepcopy(full_check)
    independent.update(independent_controller_validation=True, rdkit_version='2026.03.3', python_version='3.13.11',
        actual_test_sha256=C.sha(test), submission_sha256=C.sha(csv_path))
    independent_sample = copy.deepcopy(sample_check)
    independent_sample.update(independent_controller_validation=True, rdkit_version='2026.03.3', python_version='3.13.11',
        actual_test_sha256=C.sha(sample_test), submission_sha256=C.sha(sample_csv))
    manifest = {'format': 'FAKE_UNIT_MANIFEST', 'feature_schema_sha256': 'a' * 64,
        'source_membership_policy_sha256': 'b' * 64, 'files': []}
    sample = {'status': 'STAGE4_FULL_INFERENCE_COMPLETED', 'model_scope': '5fold_ensemble', 'test_molecules': 3,
        'actual_inference_molecules': 3, 'fallback_molecules': 0, 'all_current_test_molecules_inferred': True,
        'public_commit_shortcut_used': False, 'kaggle_submitted': False, 'actual_test_sha256': C.sha(sample_test),
        'submission_sha256': C.sha(sample_csv), 'submission_validation': sample_check, 'inference_loop_elapsed_seconds': 6.,
        'actual_cuda_scoring_verified': True, 'production_cv_blacklist_loaded': False,
        'execution_environment': {'fresh_python_process': True, 'cuda_available': True,
            'system_cuda_torch_preserved': True, 'native_cuda_probe_passed': True, 'python_target_executed': '3.13',
            'torch_provider': 'system_cuda', 'cpu_only_torch': False, 'inference_device': 'cuda',
            'cuda_device_count': 2, 'gpu_names': ['FAKE UNIT Tesla T4', 'FAKE UNIT Tesla T4'],
            'native_cuda_devices_probed': [0, 1], 'module_origins_verified': {k: True for k in
                ('torch','rdkit','lightgbm','numpy','polars','pyarrow','numba','llvmlite','PIL','scipy')}},
        'feature_contract': {'schema_version': C.S.FEATURE_SCHEMA_VERSION, 'schema_sha256': 'a' * 64,
            'source_membership_policy_sha256': 'b' * 64},
        'network_guard': {'python_ip_network_blocked': True, 'platform_internet_off_independently_required': True},
        'bundle_verification': {'verified': True, 'format': manifest['format'], 'manifest_sha256': C.MANIFEST_SHA,
            'candidate_rows': 4230315, 'asset_files': 0, 'model_scope': '5fold_ensemble',
            'verification_asset_bytes_copied': 0, 'same_process_verifier_required': True}}
    report = copy.deepcopy(sample)
    report.update(timing_report(), status='STAGE4_PUBLIC3_SMOKE_COMPLETED', test_molecules=400,
        fallback_molecules=397, all_current_test_molecules_inferred=False, public_commit_shortcut_used=True,
        native_hidden_or_full400_success_claimed=False, actual_test_sha256=C.sha(test), submission_sha256=C.sha(csv_path),
        submission_validation=full_check, sample_molecule_ids=ids[:3], elapsed_seconds=20., whole_notebook_budget_seconds=32400,
        sample_report={'path': C.SAMPLE_REPORT, 'sha256': 'FAKE_UNIT_REPORT_DIGEST'},
        sample_submission={'path': C.SAMPLE_CSV, 'sha256': C.sha(sample_csv)},
        sample_test={'path': C.SAMPLE_TEST, 'sha256': C.sha(sample_test)},
        smoke_worker_sha256=C.hashlib.sha256(G.smoke_worker_source().encode()).hexdigest(),
        smoke_policy={'format': 'casmi26-public3-exact-placeholder-doublelock-v1',
            'public_test_sha256': C.sha(test), 'actual_test_sha256': C.sha(test),
            'competition_rerun_environment_is_nonempty': False, 'doublelock_environment_empty': True,
            'doublelock_public_hash_matched': True, 'hidden_full_inference_enforced': True})
    return dict(report=report, csv_path=csv_path, manifest=manifest, binding={'test_sha256': C.sha(test)},
        independent=independent, sample=sample, sample_csv=sample_csv, sample_test=sample_test,
        sample_check=independent_sample, gen=G, public_test_path=test)


def test_complete_real_local_formatter_subset_and_all_report_fields(tmp_path, monkeypatch):
    fixture = complete_smoke_fixture(tmp_path, monkeypatch)
    result = C.validate_smoke(**fixture)
    assert result['actual_inference_molecules'] == 3 and result['fallback_molecules'] == 397
    assert result['hidden400_execution_claimed'] is False and result['projected_whole400_seconds'] == 829


@pytest.mark.parametrize('change', ['raw_loop', 'subset', 'fallback', 'fake_full400', 'missing_sample_test'])
def test_complete_smoke_rejects_false_timing_subset_fallback_and_full400_claim(tmp_path, monkeypatch, change):
    fixture = complete_smoke_fixture(tmp_path, monkeypatch)
    if change == 'raw_loop': fixture['sample']['inference_loop_elapsed_seconds'] = 7.
    elif change == 'subset':
        import polars as pl
        pl.read_parquet(fixture['sample_test']).with_columns(pl.lit(-1).alias('FAKE_UNIT_SPECTRUM')).write_parquet(fixture['sample_test'])
        digest = C.sha(fixture['sample_test'])
        fixture['sample']['actual_test_sha256'] = digest
        fixture['sample_check']['actual_test_sha256'] = digest
        fixture['report']['sample_test']['sha256'] = digest
    elif change == 'fallback':
        text = fixture['csv_path'].read_text().replace('FAKE_UNIT_QUERY_3,CCO', 'FAKE_UNIT_QUERY_3,CCC')
        fixture['csv_path'].write_text(text)
        digest = C.sha(fixture['csv_path']); fixture['report']['submission_sha256'] = digest
        fixture['independent']['submission_sha256'] = digest
    elif change == 'fake_full400': fixture['report']['actual_inference_molecules'] = 400
    else: fixture['report'].pop('sample_test')
    with pytest.raises(RuntimeError): C.validate_smoke(**fixture)


@pytest.mark.parametrize('count', [3, 400])
def test_real_isolated_python313_official_rdkit_accepts_actual_true_count(tmp_path, count):
    import polars as pl
    python = Path('/workspace/stage3-offline-runtime/venv/bin/python')
    if not python.exists(): pytest.skip('Optional local pinned Python3.13 formatter runtime unavailable')
    ids = ['FAKE_FORMAT_ONLY_' + str(i) for i in range(count)]
    test = tmp_path / 'test.parquet'; pl.DataFrame({'molecule_id': ids}).write_parquet(test)
    path = tmp_path / 'submission.csv'
    write_submission([{'molecule_id': q, 'smiles': 'CCO'} for q in ids], ids, path)
    result = C.independent_csv_validation(path, test, expected_molecules=count, python=python,
        project=Path(__file__).resolve().parents[1], private_dir=tmp_path / 'validator')
    assert result['molecules'] == count and result['assertions_count'] == 10 and result['all_passed'] is True
    assert result['python_version'].startswith('3.13.') and result['rdkit_version'] == '2026.03.3'
    with pytest.raises(RuntimeError):
        C.independent_csv_validation(path, test, expected_molecules=400 if count == 3 else 3, python=python,
            project=Path(__file__).resolve().parents[1], private_dir=tmp_path / 'incorrect-count')
