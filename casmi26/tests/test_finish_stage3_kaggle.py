"""Local synthetic files and mocked API only; never credentials or network."""
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as N
from unittest.mock import MagicMock
import zipfile

import pytest

from scripts import finish_stage3_kaggle as F


def put(path, value):
    F.write_json(path, value)


@pytest.fixture
def setup(tmp_path):
    assets = tmp_path / 'assets'; assets.mkdir(mode=0o700)
    payload = {f'models/fold_{fold}/{kind}.pt': b'small mock weights'
        for fold in range(5) for kind in ('retriever', 'formula')}
    payload.update({f'fold_embeddings/fold_{fold}/embeddings.npy': b'small mock index' for fold in range(5)})
    manifest = {'format': 'casmi26-stage3-offline-v1', 'model_scope': '5fold_ensemble',
        'torch_provider': 'system_cuda', 'cuda_required': True, 'python_target': '3.13',
        'rdkit_runtime': '2026.03.3', 'redistribution_scope': 'private_competition',
        'public_release_allowed': False, 'candidate_rows': 4230315,
        'files': [{'path': name, 'size_bytes': len(value), 'sha256': hashlib.sha256(value).hexdigest()}
            for name, value in payload.items()]}
    raw = json.dumps(manifest).encode()
    with zipfile.ZipFile(assets / F.ARCHIVE, 'w') as z:
        for name, value in payload.items(): z.writestr(name, value)
        z.writestr(F.MANIFEST, raw)
    (assets / F.ARCHIVE).chmod(0o600)
    put(assets / F.WRAPPER, {'format': 'casmi26-stage3-upload-v1', 'archive': F.ARCHIVE,
        'sha256': F.sha256(assets / F.ARCHIVE), 'size_bytes': (assets / F.ARCHIVE).stat().st_size,
        'bundle_manifest_sha256': hashlib.sha256(raw).hexdigest(),
        'uncompressed_bytes': sum(map(len, payload.values())) + len(raw)})
    notebook = tmp_path / 'notebook.ipynb'
    notebook.write_text(json.dumps({'metadata': {'gpu': True}, 'cells': [
        {'cell_type': 'code', 'source': ['print("synthetic fixture")\n'], 'execution_count': 99, 'outputs': []}]}))
    def args(command, *extra):
        return F.parser().parse_args([command, '--work-dir', str(tmp_path / 'work'), '--assets-dir', str(assets),
            '--notebook', str(notebook), *extra])
    return args


class FakeBackend:
    def __init__(self):
        self.info = None; self.created = 0; self.pushed = 0; self.submitted = 0; self.downloaded = 0
        self.kernel_override = {}; self.report_mutator = lambda report: None
        self.csv_mutator = lambda data: data; self.allowed = 5; self.kernel_state = 'COMPLETE'

    def dataset_info(self, ref): return copy.deepcopy(self.info)
    def create_dataset(self, folder):
        self.created += 1
        metadata = F.read_json(folder / 'dataset-metadata.json')
        assert metadata['licenses'] == [{'name': 'other'}]
        self.info = {'ref': F.DATASET, 'is_private': True, 'version': 1, 'status': 'READY',
            'files': [{'name': name, 'bytes': (folder / name).stat().st_size} for name in (F.ARCHIVE, F.WRAPPER)]}
        return {'ref': F.DATASET, 'status': 'OK'}
    def quota(self): return {'available_seconds': 3601}
    def push(self, folder, timeout):
        self.pushed += 1; self.metadata = F.read_json(folder / 'kernel-metadata.json')
        assert timeout == 1800
        self.code = F.code_sha256(F.read_json(folder / 'stage3_offline_submission.ipynb'))
        return {'ref': F.KERNEL, 'version': 7}
    def kernel_status(self, ref, version):
        assert ref == F.KERNEL and version == 7
        return {'status': self.kernel_state, 'has_failure_message': False}
    def kernel_info(self, ref, version):
        assert ref == F.KERNEL and version == 7
        return {'ref': ref, 'version': version, 'is_private': True, 'enable_gpu': True, 'enable_internet': False,
            'datasets': [F.DATASET], 'competitions': [F.COMPETITION], 'code_sha256': self.code, **self.kernel_override}
    def download_outputs(self, ref, version, destination):
        self.downloaded += 1
        assert ref == F.KERNEL and version == 7
        report = {'status': 'STAGE3_OFFLINE_INFERENCE_COMPLETED', 'model_scope': '5fold_ensemble',
            'test_molecules': 400, 'elapsed_seconds': 123.5, 'production_cv_blacklist_loaded': False,
            'kaggle_submitted': False, 'python_socket_network_blocked': True,
            'execution_environment': {'fresh_python_process': True, 'cuda_available': True,
                'system_cuda_torch_preserved': True, 'native_cuda_probe_passed': True,
                'python_target_executed': '3.13', 'cpu_only_torch': False, 'torch_provider': 'system_cuda',
                'inference_device': 'cuda', 'module_origins_verified': {name: True for name in F.MODULES}},
            'submission_validation': {'assertions_count': 10, 'all_passed': True,
                'assertions': {name: True for name in F.ASSERTIONS}, 'molecules': 400, 'candidates': 400},
            'bundle_verification': {'verified': True, 'model_scope': '5fold_ensemble',
                'bundle_manifest_sha256': self.bundle_sha}}
        self.report_mutator(report)
        put(destination / 'stage3_offline_inference_report.json', report)
        data = 'molecule_id,smiles\n' + ''.join(f'fixture-{i},C\n' for i in range(400))
        (destination / 'submission.csv').write_text(self.csv_mutator(data))
        (destination / 'submission.csv').chmod(0o600)
        return [str(destination / name) for name in ('submission.csv', 'stage3_offline_inference_report.json')]
    def limits(self): return {'allowed_now': self.allowed}
    def submit(self, ref, version, message):
        self.submitted += 1
        assert ref == F.KERNEL and version == 7 and 'verified offline' in message
        return {'ref': 60000001}
    def submission_info(self, submission_ref):
        return {'submission_ref': submission_ref, 'status': 'PENDING', 'public_score': None}


def ready(setup):
    backend = FakeBackend()
    result = F.upload(setup('upload', '--license-name', 'other'), backend)
    backend.bundle_sha = result['bundle_manifest_sha256']
    F.push(setup('push', '--session-timeout-seconds', '1800'), backend)
    return backend


@pytest.mark.parametrize('command', ['plan', 'upload', 'push', 'status', 'verify', 'submit'])
def test_default_commands_are_offline_and_do_not_initialize_backend_or_write(setup, monkeypatch, command):
    monkeypatch.setattr(F, 'Backend', lambda: pytest.fail('authentication was attempted'))
    args = setup(command)
    value = F.run(args)
    assert value['network_executed'] is False and value['status'] == 'OFFLINE_PLAN'
    assert not args.work_dir.exists()


def test_upload_links_single_archive_without_rebuilding_and_is_idempotent(setup):
    backend = FakeBackend(); args = setup('upload', '--license-name', 'other')
    result = F.upload(args, backend)
    assert result['status'] == 'DATASET_READY_VERIFIED' and result['is_private'] is True
    assert result['server_file_hashes_verified'] is False
    assert (args.assets_dir / F.ARCHIVE).stat().st_ino == (args.work_dir / 'upload' / F.ARCHIVE).stat().st_ino
    assert sorted(p.name for p in (args.work_dir / 'upload').iterdir()) == sorted([F.ARCHIVE, F.WRAPPER, 'dataset-metadata.json'])
    assert F.upload(args, backend)['status'] == 'DATASET_READY_VERIFIED' and backend.created == 1


def test_archive_tamper_prevents_dataset_creation(setup):
    args = setup('upload', '--license-name', 'other'); backend = FakeBackend()
    with (args.assets_dir / F.ARCHIVE).open('ab') as stream: stream.write(b'tamper')
    with pytest.raises(F.FinishError, match='archive_size_mismatch'): F.upload(args, backend)
    assert backend.created == 0


def test_existing_remote_dataset_is_not_overwritten(setup):
    backend = FakeBackend(); backend.info = {'ref': F.DATASET}
    with pytest.raises(F.FinishError, match='new_dataset_ref_required'):
        F.upload(setup('upload', '--license-name', 'other'), backend)
    assert backend.created == 0


def test_ambiguous_upload_does_not_create_another_dataset(setup):
    backend = ready(setup); backend.info = None
    with pytest.raises(F.FinishError, match='ambiguous_upload'):
        F.upload(setup('upload', '--license-name', 'other'), backend)
    assert backend.created == 1


def test_push_sets_private_gpu_offline_flags_and_does_not_modify_source(setup):
    backend = ready(setup)
    m = backend.metadata
    assert m['is_private'] is True and m['enable_gpu'] is True and m['enable_internet'] is False
    assert m['machine_shape'] == 'NvidiaTeslaT4'
    assert m['competition_sources'] == [F.COMPETITION] and m['dataset_sources'] == [F.DATASET]
    args = setup('push', '--session-timeout-seconds', '1800')
    assert json.loads(args.notebook.read_text())['cells'][0]['execution_count'] == 99
    assert F.push(args, backend)['kernel_version'] == 7 and backend.pushed == 1


def test_insufficient_actual_quota_prevents_push(setup):
    backend = FakeBackend()
    F.upload(setup('upload', '--license-name', 'other'), backend)
    backend.quota = lambda: {'available_seconds': 1799.9}
    with pytest.raises(F.FinishError, match='insufficient_actual_gpu_quota'):
        F.push(setup('push', '--session-timeout-seconds', '1800'), backend)
    assert backend.pushed == 0


def test_real_complete_version_and_cuda_report_produce_one_verified_receipt(setup):
    backend = ready(setup); args = setup('verify')
    receipt = F.verify(args, backend)
    assert receipt['status'] == 'VERIFIED' and receipt['kernel_version'] == 7
    assert receipt['test_molecules'] == 400 and receipt['assertions_count'] == 10
    assert receipt['bundle_manifest_sha256'] == backend.bundle_sha
    assert receipt['native_external_network_isolation_retested_by_controller'] is False
    assert F.verify(args, backend) == receipt and backend.downloaded == 1
    assert (args.work_dir / 'verified.json').stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize('override', [
    {'enable_gpu': False}, {'enable_internet': True}, {'is_private': False},
    {'version': 8}, {'code_sha256': 'f' * 64}, {'datasets': [F.DATASET + '/9']}, {'competitions': []}])
def test_complete_is_insufficient_without_exact_source_flags_version_and_dataset(setup, override):
    backend = ready(setup); backend.kernel_override = override
    with pytest.raises(F.FinishError): F.verify(setup('verify'), backend)
    assert backend.downloaded == 0
    assert not (setup('verify').work_dir / 'verified.json').exists()


@pytest.mark.parametrize('change', [
    lambda r: r.update(test_molecules=399),
    lambda r: r['execution_environment'].update(cuda_available=False),
    lambda r: r['execution_environment'].update(native_cuda_probe_passed=False),
    lambda r: r['execution_environment'].update(cpu_only_torch=True),
    lambda r: r['execution_environment']['module_origins_verified'].update(torch=False),
    lambda r: r['submission_validation'].update(assertions_count=9),
    lambda r: r['submission_validation']['assertions'].update(pinned_rdkit_version=False),
    lambda r: r['bundle_verification'].update(bundle_manifest_sha256='f' * 64),
    lambda r: r.update(production_cv_blacklist_loaded=True)])
def test_incomplete_real_inference_or_wrong_bundle_never_verifies(setup, change):
    backend = ready(setup); backend.report_mutator = change
    with pytest.raises(F.FinishError): F.verify(setup('verify'), backend)
    assert not (setup('verify').work_dir / 'verified.json').exists()


def test_duplicate_csv_ids_are_rejected_despite_passing_report(setup):
    backend = ready(setup); backend.csv_mutator = lambda data: data.replace('fixture-1,', 'fixture-0,')
    with pytest.raises(F.FinishError, match='csv_400_unique'): F.verify(setup('verify'), backend)


def public_smoke_report(report):
    report.update(status=F.FAST_PUBLIC_STATUS, model_scope='5fold_ensemble', test_molecules=400,
        actual_inference_molecules=3,
        fallback_molecules=397, actual_400_inference_executed=False,
        smoke_inference_report_sha256='a' * 64,
        cold_start_seconds=10., inference_loop_elapsed_seconds=30.,
        mean_inference_loop_seconds_per_query=10., estimated_400_inference_loop_seconds=4000.,
        estimated_400_total_seconds=4010., estimated_400_under_two_hours=True,
        formula_failure_queries=0, formula_ensemble_successful_models_distribution={'5': 3},
        public_commit_gate={'actual_test_sha256': F.PUBLIC_TEST_SHA256,
            'expected_public_test_sha256': F.PUBLIC_TEST_SHA256,
            'kaggle_is_competition_rerun': False, 'public_test_hash_matched': True})


def test_public_smoke_verifies_400_format_without_claiming_400_inference_and_submits_once(setup):
    backend = ready(setup); backend.report_mutator = public_smoke_report
    receipt = F.verify(setup('verify'), backend)
    assert receipt['status'] == 'VERIFIED' and receipt['verification_scope'] == F.FAST_PUBLIC_STATUS
    assert receipt['actual_inference_molecules'] == 3 and receipt['fallback_molecules'] == 397
    assert receipt['actual_400_inference_executed'] is False
    assert receipt['public_test_sha256'] == F.PUBLIC_TEST_SHA256
    assert receipt['smoke_inference_report_sha256'] == 'a' * 64
    assert receipt['estimated_400_total_seconds'] == 4010. and receipt['estimated_400_under_two_hours'] is True
    assert receipt['runtime_estimate_scope'] == 'linear_three_query_extrapolation_not_guaranteed'
    assert receipt['smoke_formula_all_five_models_successful'] is True
    assert F.public_projection(receipt)['actual_400_inference_executed'] is False
    assert F.verify(setup('verify'), backend) == receipt and backend.downloaded == 1
    original_submit, messages = backend.submit, []
    def submit_exact(ref, version, message):
        messages.append(message)
        return original_submit(ref, version, message)
    backend.submit = submit_exact
    result = F.submit(setup('submit'), backend)
    assert result['verification_scope'] == F.FAST_PUBLIC_STATUS
    assert result['actual_400_inference_executed'] is False and result['kernel_version'] == 7
    assert 'public smoke 3 actual, 397 fallback' in messages[0]
    assert F.submit(setup('submit'), backend)['status'] == 'PENDING' and backend.submitted == 1


@pytest.mark.parametrize('change', [
    lambda r: r['public_commit_gate'].update(kaggle_is_competition_rerun=True),
    lambda r: r['public_commit_gate'].update(kaggle_is_competition_rerun='false'),
    lambda r: r['public_commit_gate'].update(kaggle_is_competition_rerun=0),
    lambda r: r['public_commit_gate'].pop('kaggle_is_competition_rerun'),
    lambda r: r['public_commit_gate'].update(actual_test_sha256='f' * 64),
    lambda r: r['public_commit_gate'].update(expected_public_test_sha256='f' * 64),
    lambda r: r['public_commit_gate'].update(actual_test_sha256='f' * 64, expected_public_test_sha256='f' * 64),
    lambda r: r['public_commit_gate'].update(public_test_hash_matched=1),
    lambda r: r.pop('public_commit_gate'),
    lambda r: r.update(public_commit_gate=None),
    lambda r: r.update(actual_inference_molecules=7, fallback_molecules=393),
    lambda r: r.update(actual_inference_molecules=8, fallback_molecules=392),
    lambda r: r.update(actual_inference_molecules='3'),
    lambda r: r.update(actual_inference_molecules=True),
    lambda r: r.update(fallback_molecules=391),
    lambda r: r.update(fallback_molecules='397'),
    lambda r: r.update(actual_400_inference_executed=True),
    lambda r: r.update(actual_400_inference_executed=0),
    lambda r: r.pop('actual_400_inference_executed'),
    lambda r: r.pop('smoke_inference_report_sha256'),
    lambda r: r.update(smoke_inference_report_sha256='not-a-sha'),
    lambda r: r.update(status='STAGE3_OFFLINE_INFERENCE_COMPLETED'),
    lambda r: r['execution_environment'].update(cuda_available=False),
    lambda r: r['execution_environment']['module_origins_verified'].update(torch=False),
    lambda r: r['bundle_verification'].update(bundle_manifest_sha256='f' * 64),
    lambda r: r['submission_validation'].update(assertions_count=9),
    lambda r: r['submission_validation']['assertions'].update(exact_query_id_coverage=False),
])
def test_public_smoke_never_relaxes_public_gate_counts_or_common_runtime_proof(setup, change):
    backend = ready(setup)
    def mutate(report):
        public_smoke_report(report); change(report)
    backend.report_mutator = mutate
    with pytest.raises(F.FinishError): F.verify(setup('verify'), backend)
    assert not (setup('verify').work_dir / 'verified.json').exists()
    assert backend.submitted == 0


def test_public_smoke_still_requires_exact_source_and_csv_coverage(setup):
    backend = ready(setup); backend.report_mutator = public_smoke_report
    backend.kernel_override = {'code_sha256': 'f' * 64}
    with pytest.raises(F.FinishError, match='kernel_code_or_competition_mismatch'):
        F.verify(setup('verify'), backend)
    assert backend.downloaded == 0
    backend.kernel_override = {}
    backend.csv_mutator = lambda data: data.replace('fixture-1,', 'fixture-0,')
    with pytest.raises(F.FinishError, match='csv_400_unique'): F.verify(setup('verify'), backend)


@pytest.mark.parametrize('counts', [
    {'actual_inference_molecules': 3},
    {'fallback_molecules': 397},
    {'actual_400_inference_executed': False},
    {'public_commit_gate': {'kaggle_is_competition_rerun': False}},
    {'smoke_inference_report_sha256': 'a' * 64},
    {'actual_inference_molecules': 400, 'fallback_molecules': False, 'actual_400_inference_executed': True},
])
def test_full_status_rejects_explicit_partial_or_mistyped_counts(setup, counts):
    backend = ready(setup); backend.report_mutator = lambda r: r.update(counts)
    with pytest.raises(F.FinishError, match='full_inference_counts_invalid'): F.verify(setup('verify'), backend)


def test_full_status_accepts_explicit_400_real_and_zero_fallback(setup):
    backend = ready(setup)
    backend.report_mutator = lambda r: r.update(actual_inference_molecules=400,
        fallback_molecules=0, actual_400_inference_executed=True)
    receipt = F.verify(setup('verify'), backend)
    assert receipt['status'] == 'VERIFIED' and 'verification_scope' not in receipt


def test_public_smoke_cannot_be_relabelled_legacy_full_by_removing_only_counts(setup):
    backend = ready(setup)
    def mutate(report):
        public_smoke_report(report)
        report['status'] = 'STAGE3_OFFLINE_INFERENCE_COMPLETED'
        for key in ('actual_inference_molecules', 'fallback_molecules', 'actual_400_inference_executed'):
            report.pop(key)
    backend.report_mutator = mutate
    with pytest.raises(F.FinishError, match='full_inference_counts_invalid'): F.verify(setup('verify'), backend)


SMOKE_TIMING_FIELDS = ('cold_start_seconds', 'inference_loop_elapsed_seconds',
    'mean_inference_loop_seconds_per_query', 'estimated_400_inference_loop_seconds',
    'estimated_400_total_seconds')


@pytest.mark.parametrize('field', SMOKE_TIMING_FIELDS)
@pytest.mark.parametrize('bad', [None, True, '30', -0.1, float('nan'), float('inf')])
def test_public_smoke_rejects_nonfinite_negative_or_mistyped_timing(field, bad):
    report = {}; public_smoke_report(report); report[field] = bad
    with pytest.raises(F.FinishError, match='public_smoke_timing_invalid'):
        F.validate_output(report, None, {})


@pytest.mark.parametrize('field', SMOKE_TIMING_FIELDS)
def test_public_smoke_requires_all_actual_and_estimated_timing_fields(field):
    report = {}; public_smoke_report(report); report.pop(field)
    with pytest.raises(F.FinishError, match='public_smoke_timing_invalid'):
        F.validate_output(report, None, {})


@pytest.mark.parametrize('field', ['mean_inference_loop_seconds_per_query',
    'estimated_400_inference_loop_seconds', 'estimated_400_total_seconds'])
def test_public_smoke_recomputes_estimates_from_three_actual_query_loop_seconds(field):
    report = {}; public_smoke_report(report); report[field] += 1
    with pytest.raises(F.FinishError, match='public_smoke_timing_formula_invalid'):
        F.validate_output(report, None, {})


@pytest.mark.parametrize('bad', [False, 1, 'true', None])
def test_public_smoke_rejects_false_or_mistyped_runtime_health(bad):
    report = {}; public_smoke_report(report); report['estimated_400_under_two_hours'] = bad
    with pytest.raises(F.FinishError, match='public_smoke_runtime_health_failed'):
        F.validate_output(report, None, {})


@pytest.mark.parametrize('loop', [54., 60.])
def test_public_smoke_rejects_two_hour_boundary_and_slower_despite_true_health(loop):
    report = {}; public_smoke_report(report)
    report.update(cold_start_seconds=0., inference_loop_elapsed_seconds=loop,
        mean_inference_loop_seconds_per_query=loop / 3,
        estimated_400_inference_loop_seconds=loop / 3 * 400,
        estimated_400_total_seconds=loop / 3 * 400, estimated_400_under_two_hours=True)
    with pytest.raises(F.FinishError, match='public_smoke_runtime_health_failed'):
        F.validate_output(report, None, {})


@pytest.mark.parametrize('change', [
    lambda r: r.pop('formula_failure_queries'),
    lambda r: r.update(formula_failure_queries=False),
    lambda r: r.update(formula_failure_queries=1),
    lambda r: r.pop('formula_ensemble_successful_models_distribution'),
    lambda r: r.update(formula_ensemble_successful_models_distribution={'5': 2}),
    lambda r: r.update(formula_ensemble_successful_models_distribution={'5': 3.}),
    lambda r: r.update(formula_ensemble_successful_models_distribution={'5': 3, '4': 0}),
    lambda r: r.update(formula_ensemble_successful_models_distribution={'4': 3}),
])
def test_public_smoke_requires_all_five_formula_models_successful_for_all_three_queries(change):
    report = {}; public_smoke_report(report); change(report)
    with pytest.raises(F.FinishError, match='public_smoke_formula_health_failed'):
        F.validate_output(report, None, {})


def test_pending_kernel_never_downloads_or_verifies(setup):
    backend = ready(setup); backend.kernel_state = 'RUNNING'
    with pytest.raises(F.FinishError, match='kernel_not_complete'): F.verify(setup('verify'), backend)
    assert backend.downloaded == 0


def test_submit_only_uses_verified_exact_version_and_never_repeats_write(setup):
    backend = ready(setup); F.verify(setup('verify'), backend)
    result = F.submit(setup('submit'), backend)
    assert result['status'] == 'CODE_SUBMITTED' and result['submission_ref'] == 60000001
    assert result['kernel_version'] == 7 and backend.submitted == 1
    assert F.submit(setup('submit'), backend)['status'] == 'PENDING' and backend.submitted == 1


def test_submit_without_verified_receipt_never_writes(setup):
    backend = ready(setup)
    with pytest.raises(FileNotFoundError): F.submit(setup('submit'), backend)
    assert backend.submitted == 0


def test_tampered_verified_receipt_or_output_prevents_submit(setup):
    backend = ready(setup); F.verify(setup('verify'), backend)
    args = setup('submit'); path = args.work_dir / 'verified.json'
    receipt = F.read_json(path); receipt['kernel_version'] = 8; put(path, receipt)
    with pytest.raises(F.FinishError, match='true_verification_receipt'): F.submit(args, backend)
    assert backend.submitted == 0


def test_changed_verified_csv_prevents_submit(setup):
    backend = ready(setup); F.verify(setup('verify'), backend)
    args = setup('submit'); (args.work_dir / 'output-v7' / 'submission.csv').write_text('tamper')
    with pytest.raises(F.FinishError, match='verified_outputs_changed'): F.submit(args, backend)
    assert backend.submitted == 0


def test_zero_daily_allowance_does_not_submit(setup):
    backend = ready(setup); F.verify(setup('verify'), backend); backend.allowed = 0
    with pytest.raises(F.FinishError, match='daily_submission_limit'): F.submit(setup('submit'), backend)
    assert backend.submitted == 0


def test_new_dataset_or_server_inventory_mismatch_blocks_verify(setup):
    backend = ready(setup); backend.info['version'] = 2
    with pytest.raises(F.FinishError, match='dataset_version_changed'): F.verify(setup('verify'), backend)
    backend.info['version'] = 1; backend.info['files'][0]['bytes'] -= 1
    with pytest.raises(F.FinishError, match='dataset_inventory_mismatch'): F.verify(setup('verify'), backend)


def test_expanded_dataset_layout_matches_exact_manifest_inventory(setup):
    args = setup('upload', '--license-name', 'other'); assets = F.inspect_assets(args.assets_dir)
    names = {'casmi26-stage3-runtime/' + name: size for name, size in assets['files'].items()}
    names[F.WRAPPER] = assets['wrapper_bytes']
    info = {'ref': F.DATASET, 'is_private': True, 'version': 1, 'status': 'READY',
        'files': [{'name': name, 'bytes': size} for name, size in names.items()]}
    assert F.dataset_matches(info, assets, F.DATASET)['layout'] == 'server_expanded'
    info['is_private'] = False
    with pytest.raises(F.FinishError, match='dataset_not_private'): F.dataset_matches(info, assets, F.DATASET)


def test_public_projection_cannot_include_tokens_signed_urls_or_raw_response():
    value = F.public_projection({'status': 'PENDING', 'token': 'secret', 'create_url': 'https://secret',
        'dataset': {'dataset_ref': F.DATASET, 'raw_response': 'secret'}, 'rows': [{'smiles': 'C'}]})
    assert value == {'status': 'PENDING', 'dataset': {'dataset_ref': F.DATASET}}


def test_unknown_exception_prints_only_type_not_private_text(monkeypatch, capsys):
    def failing(args): raise ValueError('secret-token-and-endpoint')
    monkeypatch.setattr(F, 'run', failing)
    assert F.main(['plan']) == 1
    captured = capsys.readouterr()
    assert 'secret-token-and-endpoint' not in captured.err + captured.out
    assert json.loads(captured.err)['error_class'] == 'ValueError'


def test_real_sdk_request_field_names_and_extended_method_arguments():
    # SDK definitions only. No import of auto-authenticating `kaggle` package.
    pytest.importorskip('kagglesdk.datasets.types.dataset_api_service')
    client = N(datasets=N(dataset_api_client=N(get_dataset=MagicMock(return_value=N(is_private=True, current_version_number=3)))),
        kernels=N(kernels_api_client=N(get_kernel=MagicMock(return_value=N(
            metadata=N(ref=F.KERNEL, current_version_number=7, is_private=True, enable_gpu=True,
                enable_internet=False, dataset_data_sources=[F.DATASET], competition_data_sources=[F.COMPETITION]),
            blob=N(source=json.dumps({'cells': [{'cell_type': 'code', 'source': 'print(1)'}]})))))))
    context = MagicMock(); context.__enter__.return_value = client
    api = N(build_kaggle_client=lambda: context,
        dataset_status=lambda *a, **kw: json.dumps({'status': 'ready'}),
        dataset_list_files=lambda *a, **kw: N(error_message='', files=[], next_page_token=''),
        dataset_create_new=MagicMock(return_value=N(ref=F.DATASET, error='', status='ok')),
        kernels_push=MagicMock(return_value=N(ref=F.KERNEL, version_number=7, error='',
            invalid_dataset_sources=[], invalid_competition_sources=[], invalid_kernel_sources=[])),
        competition_submit_code=MagicMock(return_value=N(ref=60000001)))
    b = F.Backend(api=api)
    assert b.dataset_info(F.DATASET)['version'] == 3
    req = client.datasets.dataset_api_client.get_dataset.call_args.args[0]
    assert req.owner_slug == F.OWNER and req.dataset_slug == F.DATASET.split('/')[1]
    assert b.kernel_info(F.KERNEL, 7)['version'] == 7
    req = client.kernels.kernels_api_client.get_kernel.call_args.args[0]
    assert req.user_name == F.OWNER and req.version_label == 'v7'
    b.create_dataset(Path('/synthetic'))
    assert api.dataset_create_new.call_args.kwargs == {'public': False, 'quiet': True, 'convert_to_csv': False, 'dir_mode': 'skip'}
    b.push(Path('/synthetic'), 1800)
    assert api.kernels_push.call_args.kwargs == {'timeout': '1800', 'no_run': False}
    b.submit(F.KERNEL, 7, 'synthetic')
    assert api.competition_submit_code.call_args.kwargs['kernel_version'] == 7
    assert api.competition_submit_code.call_args.kwargs['file_name'] == 'submission.csv'
    assert api.competition_submit_code.call_args.kwargs['competition'] == F.COMPETITION


def test_receipt_publication_interruption_recovers_missing_state_without_redownload(setup):
    backend = ready(setup); args = setup('verify')
    receipt = F.verify(args, backend)
    (args.work_dir / 'verification_state.json').unlink()
    assert F.verify(args, backend) == receipt and backend.downloaded == 1
    assert F.submit(setup('submit'), backend)['status'] == 'CODE_SUBMITTED'


def test_existing_wrong_verification_state_is_not_overwritten(setup):
    backend = ready(setup); args = setup('verify')
    F.verify(args, backend)
    state = args.work_dir / 'verification_state.json'
    bad = {'status': 'VERIFIED', 'verified_receipt_sha256': 'f' * 64}
    put(state, bad)
    with pytest.raises(F.FinishError, match='verification_state_mismatch'): F.verify(args, backend)
    assert F.read_json(state) == bad



def owned_listing_backend(pages, username=F.OWNER):
    api = N(get_config_value=MagicMock(return_value=username),
        dataset_list=MagicMock(side_effect=pages))
    return F.Backend(api=api)


def test_owned_dataset_absence_requires_completed_owned_pagination():
    backend = owned_listing_backend([[N(ref=F.OWNER + '/synthetic-a')],
        [N(ref=F.OWNER + '/synthetic-b')], []])
    assert backend._owned_dataset_absent(F.DATASET) is True
    assert backend.api.get_config_value.call_args.args == ('username',)
    assert [call.kwargs for call in backend.api.dataset_list.call_args_list] == [
        {'mine': True, 'page': page} for page in (1, 2, 3)]


def test_owned_dataset_target_exists_is_not_absent():
    backend = owned_listing_backend([[N(ref=F.DATASET)]])
    assert backend._owned_dataset_absent(F.DATASET) is False
    assert backend.api.dataset_list.call_count == 1


def test_empty_owned_listing_is_not_identity_evidence():
    backend = owned_listing_backend([[]])
    with pytest.raises(F.FinishError, match='owned_dataset_identity_unproven'):
        backend._owned_dataset_absent(F.DATASET)


def test_foreign_target_owner_fails_before_listing():
    backend = owned_listing_backend([[]])
    with pytest.raises(F.FinishError, match='owned_dataset_identity_unproven'):
        backend._owned_dataset_absent('different-owner/synthetic-target')
    backend.api.dataset_list.assert_not_called()


@pytest.mark.parametrize('username', [None, '', 'different-owner'])
def test_unproven_or_wrong_authenticated_username_fails_before_listing(username):
    backend = owned_listing_backend([[]], username=username)
    with pytest.raises(F.FinishError, match='owned_dataset_identity_unproven'):
        backend._owned_dataset_absent(F.DATASET)
    backend.api.dataset_list.assert_not_called()


@pytest.mark.parametrize('rows', [None, (), {'datasets': []}])
def test_non_list_owned_page_is_rejected(rows):
    backend = owned_listing_backend([rows])
    with pytest.raises(F.FinishError, match='owned_dataset_listing_incomplete'):
        backend._owned_dataset_absent(F.DATASET)


@pytest.mark.parametrize('row', [N(ref='different-owner/synthetic-a'), N(ref=F.OWNER + '/bad/path'), N()])
def test_owned_listing_cannot_contain_foreign_or_malformed_refs(row):
    backend = owned_listing_backend([[row], []])
    with pytest.raises(F.FinishError, match='owned_dataset_owner_mismatch'):
        backend._owned_dataset_absent(F.DATASET)


@pytest.mark.parametrize('pages', [
    [[N(ref=F.OWNER + '/synthetic-a'), N(ref=F.OWNER + '/synthetic-a')]],
    [[N(ref=F.OWNER + '/synthetic-a')], [N(ref=F.OWNER + '/synthetic-a')]],
])
def test_repeated_owned_row_or_page_fails_closed(pages):
    backend = owned_listing_backend(pages)
    with pytest.raises(F.FinishError, match='owned_dataset_pagination_stalled'):
        backend._owned_dataset_absent(F.DATASET)


def test_owned_pagination_cap_never_implies_absence():
    assert F.OWNED_DATASET_MAX_PAGES == 100
    pages = [[N(ref=F.OWNER + '/synthetic-' + str(page))]
        for page in range(F.OWNED_DATASET_MAX_PAGES)]
    backend = owned_listing_backend(pages)
    with pytest.raises(F.FinishError, match='owned_dataset_pagination_limit'):
        backend._owned_dataset_absent(F.DATASET)
    assert backend.api.dataset_list.call_count == F.OWNED_DATASET_MAX_PAGES


def http_error(code):
    requests = pytest.importorskip('requests')
    response = requests.Response()
    response.status_code = code
    return requests.HTTPError('synthetic denied request; never printed', response=response)


def test_denied_owned_listing_error_is_propagated():
    error = http_error(403)
    backend = owned_listing_backend([])
    backend.api.dataset_list.side_effect = error
    with pytest.raises(type(error)) as caught:
        backend._owned_dataset_absent(F.DATASET)
    assert caught.value is error


@pytest.fixture
def dataset_get_error_backend(monkeypatch):
    # The adapter behavior needs one writable request object, not SDK auth.
    # Install stub modules only within this test and restore any real SDK.
    import sys as modules
    from types import ModuleType
    for name in ('kagglesdk', 'kagglesdk.datasets', 'kagglesdk.datasets.types',
                 'kagglesdk.datasets.types.dataset_api_service'):
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(modules.modules, name, module)
    modules.modules['kagglesdk.datasets.types.dataset_api_service'].ApiGetDatasetRequest = N
    def build(code, pages):
        backend = owned_listing_backend(pages)
        error = http_error(code)
        get_dataset = MagicMock(side_effect=error)
        context = MagicMock()
        context.__enter__.return_value = N(datasets=N(dataset_api_client=N(get_dataset=get_dataset)))
        backend.api.build_kaggle_client = lambda: context
        return backend, error, get_dataset
    return build


def test_actual_http403_is_absence_only_after_full_owned_listing(dataset_get_error_backend):
    backend, _, get_dataset = dataset_get_error_backend(403,
        [[N(ref=F.OWNER + '/synthetic-a')], [N(ref=F.OWNER + '/synthetic-b')], []])
    assert backend.dataset_info(F.DATASET) is None
    assert backend.api.dataset_list.call_count == 3
    request = get_dataset.call_args.args[0]
    assert request.owner_slug == F.OWNER and request.dataset_slug == F.DATASET.split('/')[1]


def test_known_existing_target403_is_preserved(dataset_get_error_backend):
    backend, error, _ = dataset_get_error_backend(403, [[N(ref=F.DATASET)]])
    with pytest.raises(type(error)) as caught:
        backend.dataset_info(F.DATASET)
    assert caught.value is error


def test_ambiguous403_empty_listing_is_never_absence(dataset_get_error_backend):
    backend, _, _ = dataset_get_error_backend(403, [[]])
    with pytest.raises(F.FinishError, match='owned_dataset_identity_unproven'):
        backend.dataset_info(F.DATASET)


def test_existing404_behavior_needs_no_owned_listing(dataset_get_error_backend):
    backend, _, _ = dataset_get_error_backend(404, [])
    assert backend.dataset_info(F.DATASET) is None
    backend.api.dataset_list.assert_not_called()


@pytest.mark.parametrize('code', [401, 500])
def test_other_http_errors_are_not_treated_as_missing(dataset_get_error_backend, code):
    backend, error, _ = dataset_get_error_backend(code, [])
    with pytest.raises(type(error)) as caught:
        backend.dataset_info(F.DATASET)
    assert caught.value is error
    backend.api.dataset_list.assert_not_called()



def interrupted_upload(setup):
    """Real local intent/staging, synthetic interruption before create RPC."""
    backend = FakeBackend()
    original_create = backend.create_dataset
    backend.create_dataset = MagicMock(side_effect=ConnectionError('synthetic early RPC interruption'))
    args = setup('upload', '--license-name', 'other')
    with pytest.raises(ConnectionError):
        F.upload(args, backend)
    record = F.read_json(args.work_dir / 'upload.json')
    assert record['status'] == 'UPLOAD_STARTED' and record['dataset_metadata_sha256']
    backend.create_dataset = MagicMock(wraps=original_create)
    backend._owned_dataset_absent = MagicMock(return_value=True)
    return backend, args, record, original_create


@pytest.mark.parametrize('legacy_without_metadata_hash', [False, True])
def test_explicit_upload_resume_reuses_exact_staging_cache_and_original_start(setup, legacy_without_metadata_hash):
    backend, args, before, _ = interrupted_upload(setup)
    if legacy_without_metadata_hash:
        before.pop('dataset_metadata_sha256')
        put(args.work_dir / 'upload.json', before)
    cache = args.work_dir / 'sdk-temp' / 'synthetic-resumable-state'
    cache.parent.mkdir(mode=0o700)
    cache.write_bytes(b'synthetic existing cached SDK upload state')
    cache.chmod(0o600)
    cache_before = cache.stat()
    archive_inode = (args.assets_dir / F.ARCHIVE).stat().st_ino
    result = F.upload(setup('upload', '--license-name', 'other', '--resume-upload'), backend)
    assert result['status'] == 'DATASET_READY_VERIFIED'
    backend.create_dataset.assert_called_once_with(args.work_dir / 'upload')
    backend._owned_dataset_absent.assert_called_once_with(F.DATASET)
    after = F.read_json(args.work_dir / 'upload.json')
    assert after['started_at_utc'] == before['started_at_utc']
    assert len(after['resume_history']) == 1
    assert after['dataset_metadata_sha256'] == F.sha256(args.work_dir / 'upload' / 'dataset-metadata.json')
    assert (args.work_dir / 'upload' / F.ARCHIVE).stat().st_ino == archive_inode
    assert (args.assets_dir / F.ARCHIVE).stat().st_ino == archive_inode
    assert (args.work_dir / 'upload' / F.WRAPPER).stat().st_ino == (args.assets_dir / F.WRAPPER).stat().st_ino
    assert cache.read_bytes() == b'synthetic existing cached SDK upload state'
    assert cache.stat().st_ino == cache_before.st_ino


def test_interrupted_upload_still_fails_closed_without_explicit_resume_flag(setup):
    backend, args, before, _ = interrupted_upload(setup)
    with pytest.raises(F.FinishError, match='ambiguous_upload_reconcile_required'):
        F.upload(args, backend)
    backend.create_dataset.assert_not_called()
    backend._owned_dataset_absent.assert_not_called()
    assert F.read_json(args.work_dir / 'upload.json') == before


def test_explicit_resume_requires_existing_started_intent(setup):
    backend = FakeBackend()
    args = setup('upload', '--license-name', 'other', '--resume-upload')
    with pytest.raises(F.FinishError, match='resume_upload_intent_required'):
        F.upload(args, backend)
    assert backend.created == 0 and not (args.work_dir / 'upload.json').exists()
    backend, _, record, _ = interrupted_upload(setup)
    record['status'] = 'DATASET_CREATED_PENDING'
    put(args.work_dir / 'upload.json', record)
    with pytest.raises(F.FinishError, match='resume_upload_started_intent_required'):
        F.upload(args, backend)
    backend.create_dataset.assert_not_called()


def test_resume_rejects_equal_bytes_staged_archive_that_is_not_the_same_hardlink(setup):
    backend, args, _, _ = interrupted_upload(setup)
    staged = args.work_dir / 'upload' / F.ARCHIVE
    content = staged.read_bytes()
    staged.unlink(); staged.write_bytes(content); staged.chmod(0o600)
    assert staged.stat().st_ino != (args.assets_dir / F.ARCHIVE).stat().st_ino
    with pytest.raises(F.FinishError, match='resume_staging_hardlink_required'):
        F.upload(setup('upload', '--license-name', 'other', '--resume-upload'), backend)
    backend.create_dataset.assert_not_called()


@pytest.mark.parametrize('change', ['legacy_metadata_value', 'stored_metadata_hash_bytes'])
def test_resume_rejects_changed_metadata_even_when_legacy_hash_is_optional(setup, change):
    backend, args, record, _ = interrupted_upload(setup)
    metadata_path = args.work_dir / 'upload' / 'dataset-metadata.json'
    metadata = F.read_json(metadata_path)
    if change == 'legacy_metadata_value':
        record.pop('dataset_metadata_sha256')
        put(args.work_dir / 'upload.json', record)
        metadata['description'] = 'synthetic changed metadata value'
        put(metadata_path, metadata)
        expected = 'resume_dataset_metadata_mismatch'
    else:
        metadata_path.write_text(json.dumps(metadata, separators=(',', ':')) + '\n')
        assert F.read_json(metadata_path) == metadata
        assert F.sha256(metadata_path) != record['dataset_metadata_sha256']
        expected = 'resume_dataset_metadata_sha_mismatch'
    with pytest.raises(F.FinishError, match=expected):
        F.upload(setup('upload', '--license-name', 'other', '--resume-upload'), backend)
    backend.create_dataset.assert_not_called()


def test_resume_never_creates_when_owned_absence_is_unproven(setup):
    backend, args, record, _ = interrupted_upload(setup)
    backend._owned_dataset_absent.return_value = False
    with pytest.raises(F.FinishError, match='resume_owned_absence_unproven'):
        F.upload(setup('upload', '--license-name', 'other', '--resume-upload'), backend)
    backend.create_dataset.assert_not_called()
    assert F.read_json(args.work_dir / 'upload.json') == record


def test_resume_adopts_an_already_ready_dataset_without_another_create(setup):
    backend, args, record, original_create = interrupted_upload(setup)
    original_create(args.work_dir / 'upload')  # Model server success before a lost response.
    result = F.upload(setup('upload', '--license-name', 'other', '--resume-upload'), backend)
    assert result['status'] == 'DATASET_READY_VERIFIED'
    backend.create_dataset.assert_not_called()
    backend._owned_dataset_absent.assert_not_called()
    assert F.read_json(args.work_dir / 'upload.json')['started_at_utc'] == record['started_at_utc']



def _save_push_response(**changes):
    values = dict(ref='synthetic-owner/synthetic-kernel', version_number=7, error='',
        invalid_dataset_sources=[], invalid_competition_sources=[], invalid_kernel_sources=[])
    return N(**{**values, **changes})


def _push_response_adapter(result):
    api = N(kernels_push=MagicMock(return_value=result))
    return F.Backend(api=api), api


@pytest.mark.parametrize('version', [1, 7, '1', '27'])
def test_push_response_normalizes_only_positive_int_or_canonical_digits(version):
    backend, api = _push_response_adapter(_save_push_response(version_number=version))
    result = backend.push(Path('/synthetic'), 1800)
    assert result == {'ref': 'synthetic-owner/synthetic-kernel', 'version': int(version)}
    assert type(result['version']) is int
    api.kernels_push.assert_called_once()


@pytest.mark.parametrize('version', [True, False, 0, -1, None, 1.0, '', '0', '01', '+1', '1.0', ' 1', '1 ', '１'])
def test_push_response_rejects_invalid_or_ambiguous_version(version):
    backend, api = _push_response_adapter(_save_push_response(version_number=version))
    with pytest.raises(F.FinishError, match='kernel_push_identity_invalid'):
        backend.push(Path('/synthetic'), 1800)
    api.kernels_push.assert_called_once()


@pytest.mark.parametrize('host', ['kaggle.com', 'www.kaggle.com'])
@pytest.mark.parametrize('ref', ['', None])
def test_push_response_missing_ref_uses_only_strict_official_url(host, ref):
    backend, _ = _push_response_adapter(_save_push_response(ref=ref,
        url='https://' + host + '/code/synthetic-owner/synthetic-kernel'))
    assert backend.push(Path('/synthetic'), 1800)['ref'] == 'synthetic-owner/synthetic-kernel'


@pytest.mark.parametrize('url', [
    'http://www.kaggle.com/code/synthetic-owner/synthetic-kernel',
    'https://foreign.example/code/synthetic-owner/synthetic-kernel',
    'https://www.kaggle.com.foreign.example/code/synthetic-owner/synthetic-kernel',
    'https://user:synthetic-password@www.kaggle.com/code/synthetic-owner/synthetic-kernel',
    'https://www.kaggle.com:443/code/synthetic-owner/synthetic-kernel',
    'https://www.kaggle.com/code/synthetic-owner/synthetic-kernel?scriptVersionId=7',
    'https://www.kaggle.com/code/synthetic-owner/synthetic-kernel?',
    'https://www.kaggle.com/code/synthetic-owner/synthetic-kernel#fragment',
    'https://www.kaggle.com/code/synthetic-owner/synthetic-kernel/',
    'https://www.kaggle.com/code/synthetic-owner/synthetic-kernel/7',
    'https://www.kaggle.com/code/synthetic-owner%2Fother/synthetic-kernel',
    'https://www.kaggle.com/code/../synthetic-kernel', 'not-a-url', 7, False])
def test_push_response_rejects_foreign_query_auth_fragment_and_bad_url(url):
    backend, api = _push_response_adapter(_save_push_response(ref='', url=url))
    with pytest.raises(F.FinishError, match='kernel_push_identity_invalid'):
        backend.push(Path('/synthetic'), 1800)
    api.kernels_push.assert_called_once()


def test_push_response_conflicting_ref_and_url_is_rejected():
    backend, _ = _push_response_adapter(_save_push_response(
        url='https://www.kaggle.com/code/different-owner/different-kernel'))
    with pytest.raises(F.FinishError, match='kernel_push_identity_invalid'):
        backend.push(Path('/synthetic'), 1800)


def test_push_response_matching_ref_and_official_url_keeps_identity():
    backend, _ = _push_response_adapter(_save_push_response(version_number='7',
        url='https://www.kaggle.com/code/synthetic-owner/synthetic-kernel'))
    assert backend.push(Path('/synthetic'), 1800) == {'ref': 'synthetic-owner/synthetic-kernel', 'version': 7}


@pytest.mark.parametrize('url', ['', 'https://www.kaggle.com/code/synthetic-owner/synthetic-kernel'])
def test_push_response_exact_code_path_ref_normalizes_before_url_identity_check(url):
    backend, api = _push_response_adapter(_save_push_response(
        ref='/code/synthetic-owner/synthetic-kernel', url=url))
    assert backend.push(Path('/synthetic'), 1800) == {'ref': 'synthetic-owner/synthetic-kernel', 'version': 7}
    api.kernels_push.assert_called_once()


@pytest.mark.parametrize('ref', [
    '/code/../synthetic-kernel', '/code/./synthetic-kernel',
    '/code/synthetic-owner/..', '/code/synthetic-owner/.',
    '/code/synthetic-owner/synthetic-kernel/', '/code/synthetic-owner/synthetic-kernel/3',
    '/code/synthetic-owner/synthetic-kernel?version=3', '/code/synthetic-owner/synthetic-kernel#fragment',
    '/code/synthetic-owner%2Fother/synthetic-kernel', '/code//synthetic-kernel',
    '//code/synthetic-owner/synthetic-kernel', 'code/synthetic-owner/synthetic-kernel',
    '/other/synthetic-owner/synthetic-kernel', '/code/synthetic-owner/synthetic-kernel\n'])
def test_push_response_code_path_ref_rejects_malformed_or_nonexact_path_even_with_valid_url(ref):
    backend, api = _push_response_adapter(_save_push_response(ref=ref,
        url='https://www.kaggle.com/code/synthetic-owner/synthetic-kernel'))
    with pytest.raises(F.FinishError, match='kernel_push_identity_invalid'):
        backend.push(Path('/synthetic'), 1800)
    api.kernels_push.assert_called_once()


def test_push_response_code_path_ref_must_agree_with_official_url():
    backend, _ = _push_response_adapter(_save_push_response(ref='/code/synthetic-owner/synthetic-kernel',
        url='https://www.kaggle.com/code/different-owner/different-kernel'))
    with pytest.raises(F.FinishError, match='kernel_push_identity_invalid'):
        backend.push(Path('/synthetic'), 1800)


def test_actual_sdk_save_response_official_code_path_ref_and_int_version_regression():
    sdk = pytest.importorskip('kagglesdk.kernels.types.kernels_api_service')
    result = sdk.ApiSaveKernelResponse.from_dict({'ref': '/code/synthetic-owner/synthetic-kernel',
        'versionNumber': 3, 'url': 'https://www.kaggle.com/code/synthetic-owner/synthetic-kernel'})
    assert type(result.version_number) is int
    backend, api = _push_response_adapter(result)
    assert backend.push(Path('/synthetic'), 1800) == {'ref': 'synthetic-owner/synthetic-kernel', 'version': 3}
    api.kernels_push.assert_called_once()


@pytest.mark.parametrize('payload', [
    {'ref': 'synthetic-owner/synthetic-kernel', 'versionNumber': '7'},
    {'url': 'https://www.kaggle.com/code/synthetic-owner/synthetic-kernel', 'versionNumber': '7'}])
def test_actual_sdk_from_dict_keeps_string_version_and_normalization_recovers(payload):
    sdk = pytest.importorskip('kagglesdk.kernels.types.kernels_api_service')
    result = sdk.ApiSaveKernelResponse.from_dict(payload)
    assert type(result.version_number) is str
    backend, api = _push_response_adapter(result)
    assert backend.push(Path('/synthetic'), 1800) == {'ref': 'synthetic-owner/synthetic-kernel', 'version': 7}
    api.kernels_push.assert_called_once()


def test_actual_sdk_missing_version_zero_stays_rejected():
    sdk = pytest.importorskip('kagglesdk.kernels.types.kernels_api_service')
    result = sdk.ApiSaveKernelResponse.from_dict({'ref': 'synthetic-owner/synthetic-kernel'})
    assert type(result.version_number) is int and result.version_number == 0
    backend, _ = _push_response_adapter(result)
    with pytest.raises(F.FinishError, match='kernel_push_identity_invalid'):
        backend.push(Path('/synthetic'), 1800)


def test_push_caller_keeps_expected_ref_check_and_ambiguous_intent_without_second_push(setup):
    backend = FakeBackend()
    F.upload(setup('upload', '--license-name', 'other'), backend)
    backend.push = MagicMock(return_value={'ref': 'different-owner/different-kernel', 'version': 7})
    args = setup('push', '--session-timeout-seconds', '1800')
    with pytest.raises(F.FinishError, match='kernel_push_identity_invalid'):
        F.push(args, backend)
    assert F.read_json(args.work_dir / 'push.json')['status'] == 'PUSH_STARTED'
    with pytest.raises(F.FinishError, match='kernel_push_state_missing'):
        F.push(args, backend)
    backend.push.assert_called_once()



def _code_submit_adapter(result):
    api = N(competition_submit_code=MagicMock(return_value=result))
    return F.Backend(api=api), api


@pytest.mark.parametrize('submission_id', [1, 60000001, '1', '60000001'])
def test_code_submit_normalizes_positive_id_without_changing_exact_version(submission_id):
    backend, api = _code_submit_adapter(N(ref=submission_id))
    value = backend.submit('synthetic-owner/synthetic-kernel', 7, 'synthetic verified intent')
    assert value == {'ref': int(submission_id)} and type(value['ref']) is int
    api.competition_submit_code.assert_called_once_with(file_name='submission.csv',
        message='synthetic verified intent', competition=F.COMPETITION,
        kernel='synthetic-owner/synthetic-kernel', kernel_version=7, quiet=True)


@pytest.mark.parametrize('submission_id', [True, False, 0, -1, None, 1.0, float('nan'),
    '', '0', '01', '+7', ' 7', '7 ', '7.0', 'https://www.kaggle.com/submissions/7', '７'])
def test_code_submit_rejects_noncanonical_or_missing_submission_identity(submission_id):
    backend, api = _code_submit_adapter(N(ref=submission_id))
    with pytest.raises(F.FinishError, match='code_submission_rejected'):
        backend.submit('synthetic-owner/synthetic-kernel', 7, 'synthetic verified intent')
    api.competition_submit_code.assert_called_once()


def test_actual_sdk_code_submission_quoted_numeric_id_regression():
    sdk = pytest.importorskip('kagglesdk.competitions.types.competition_api_service')
    result = sdk.ApiCreateCodeSubmissionResponse.from_dict({'ref': '60000001'})
    assert type(result.ref) is str
    backend, api = _code_submit_adapter(result)
    assert backend.submit('synthetic-owner/synthetic-kernel', 7, 'synthetic') == {'ref': 60000001}
    api.competition_submit_code.assert_called_once()


@pytest.mark.parametrize('payload', [{}, {'ref': None}, {'ref': True}, {'ref': 3.5}])
def test_actual_sdk_code_submission_missing_or_invalid_id_is_not_guessed(payload):
    sdk = pytest.importorskip('kagglesdk.competitions.types.competition_api_service')
    backend, _ = _code_submit_adapter(sdk.ApiCreateCodeSubmissionResponse.from_dict(payload))
    with pytest.raises(F.FinishError, match='code_submission_rejected'):
        backend.submit('synthetic-owner/synthetic-kernel', 7, 'synthetic')


@pytest.mark.parametrize('lost_response', [True, False])
def test_submit_loss_or_untrusted_caller_identity_retains_exact_intent_and_never_reposts(setup, lost_response):
    backend = ready(setup)
    verified = F.verify(setup('verify'), backend)
    args = setup('submit')
    if lost_response:
        backend.submit = MagicMock(side_effect=TimeoutError('synthetic response lost'))
        expected = TimeoutError
    else:
        backend.submit = MagicMock(return_value={'ref': '60000001'})
        expected = F.FinishError
    with pytest.raises(expected): F.submit(args, backend)
    intent = F.read_json(args.work_dir / 'submission.json')
    assert intent['status'] == 'SUBMIT_STARTED'
    assert intent['kernel_ref'] == verified['kernel_ref'] and intent['kernel_version'] == verified['kernel_version']
    assert intent['verified_receipt_sha256'] == F.sha256(args.work_dir / 'verified.json')
    with pytest.raises(F.FinishError, match='ambiguous_submission_reconcile_required'):
        F.submit(args, backend)
    assert F.read_json(args.work_dir / 'submission.json') == intent
    backend.submit.assert_called_once()
