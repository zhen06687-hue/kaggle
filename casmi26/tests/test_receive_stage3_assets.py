"""Tiny local fixtures and fakes only: no live credentials, remote calls or sync."""
import copy
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import struct
import sys
from unittest.mock import Mock
import zipfile

import pytest

SOURCE = Path(__file__).resolve().parents[1] / 'scripts/receive_stage3_assets.py'
SPEC = importlib.util.spec_from_file_location('repository_asset_receiver_test_target', SOURCE)
H = importlib.util.module_from_spec(SPEC); sys.modules[SPEC.name] = H; SPEC.loader.exec_module(H)


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def make_archive(tmp_path, *, member='models/fixture.pt', compression=zipfile.ZIP_STORED, duplicate=False, symlink=False):
    payload = b'actual fixture bytes'
    manifest = {'format': 'casmi26-stage3-offline-v1', 'status': 'STAGE3_BUNDLE_PREPARED',
        'model_scope': '5fold_ensemble', 'files': [{'path': member, 'size_bytes': len(payload),
                                                 'sha256': hashlib.sha256(payload).hexdigest()}]}
    blob = json.dumps(manifest).encode()
    archive = tmp_path / 'remote-fixture.zip'
    with zipfile.ZipFile(archive, 'w', compression=compression) as stream:
        info = zipfile.ZipInfo(member)
        info.compress_type = compression
        if symlink: info.external_attr = 0o120777 << 16
        stream.writestr(info, payload)
        if duplicate: stream.writestr(member, payload)
        stream.writestr('stage3_bundle_manifest.json', blob)
    wrapper = {'format': 'casmi26-stage3-upload-v1', 'archive': 'deployment.zip',
        'sha256': H.file_sha256(archive), 'size_bytes': archive.stat().st_size,
        'bundle_manifest_sha256': hashlib.sha256(blob).hexdigest(),
        'uncompressed_bytes': len(payload) * (2 if duplicate else 1) + len(blob)}
    return archive, wrapper


@pytest.fixture
def fixture(tmp_path):
    archive, wrapper = make_archive(tmp_path)
    config = H.Config(session=tmp_path / 'session.json', env_file=tmp_path / 'environment.json',
        output=tmp_path / 'returned-assets', pid_file=tmp_path / 'sync.pid', report=tmp_path / 'report.json',
        execute=True, timeout_seconds=5., poll_seconds=.01)
    state = {'started_at_utc': '2026-12-04T00:00:00+00:00', 'phases': []}
    put(config.session, state); put(config.env_file, {}); config.env_file.chmod(0o600)
    return config, state, archive, wrapper


class Clock:
    def __init__(self, callback=None): self.t = 0.; self.callback = callback
    def now(self): return self.t
    def sleep(self, seconds):
        self.t += seconds
        if self.callback: self.callback()


class Client:
    def __init__(self, archive, wrapper, events):
        self.archive, self.wrapper, self.events = archive, wrapper, events
    def fetch(self, config):
        assert H.completed(H.read_session(config.session), config.release_phase)
        self.events.append('fetch'); return copy.deepcopy(self.wrapper)
    def download(self, config, remote, local, wrapper):
        self.events.append('download'); shutil.copyfile(self.archive, local); local.chmod(0o600)
        assert H.file_sha256(local) == wrapper['sha256']
        return {'verified': True, 'sha256': wrapper['sha256'], 'bytes': wrapper['size_bytes'], 'resumed_bytes': 0}
    def close(self): self.events.append('close')


def run(config, client, clock=None, **kwargs):
    clock = clock or Clock()
    return H.run(config, client=client, clock=clock.now, sleep=clock.sleep,
                 disk_free=lambda path: 10 * H.MARGIN, **kwargs)


def test_default_plan_does_not_read_credentials_or_write_anything(tmp_path, monkeypatch):
    config = H.Config(output=tmp_path / 'not-created')
    monkeypatch.setattr(H, 'RemoteClient', Mock(side_effect=AssertionError('must not connect')))
    monkeypatch.setattr(H, 'read_session', Mock(side_effect=AssertionError('must not read private session')))
    monkeypatch.setattr(H, 'safe_path', Mock(side_effect=AssertionError('must not inspect private paths')))
    assert H.run(config)['status'] == 'PLAN_ONLY'
    assert not config.output.exists()


def test_release_completion_starts_copy_before_offline400_and_never_signs_ack(fixture):
    config, state, archive, wrapper = fixture; events = []
    def tick():
        if not state['phases']: state['phases'].append({'id': 'release-package', 'exit_code': 0})
        elif (config.output / wrapper['archive']).exists(): state['phases'].append({'id': 'offline-400', 'exit_code': 0})
        put(config.session, state)
    result = run(config, Client(archive, wrapper, events), Clock(tick))
    assert result['status'] == 'ZIP_RETURN_VERIFIED_AWAITING_LOG_RETURN'
    assert events[:2] == ['fetch', 'download']
    assert result['cloud_copy_sha256'] == wrapper['sha256'] and result['cloud_copy_bytes'] == wrapper['size_bytes']
    assert result['offline400_exit_code'] == 0 and result['archive_extracted'] is False
    assert result['ack_signed'] is False and result['log_return_verified'] is False
    assert result['root_must_verify_logs_before_signing_ack'] is True
    assert result['queue_modified'] is False and result['shutdown_performed'] is False
    assert not config.pid_file.exists() and config.report.stat().st_mode & 0o777 == 0o600
    assert list(config.output.glob('*.zip')) == [config.output / wrapper['archive']]
    assert not (config.output / 'models').exists()


@pytest.mark.parametrize('failure', [{'error': 'private-token-response'}, {'finished_at_utc': 'done'}])
def test_stopped_controller_is_rejected_before_network_or_copy(fixture, failure):
    config, state, archive, wrapper = fixture; state.update(failure); put(config.session, state)
    client = Client(archive, wrapper, [])
    result = run(config, client)
    assert result['status'] == 'ASSET_RETURN_FAILED' and result['download_started'] is False
    assert client.events == ['close']
    assert 'private-token-response' not in json.dumps(result)


def test_copy_rechecks_session_after_remote_metadata_before_start(fixture):
    config, state, archive, wrapper = fixture
    state['phases'] = [{'id': 'release-package', 'exit_code': 0}]; put(config.session, state)
    client = Client(archive, wrapper, []); fetch = client.fetch
    def changed(config):
        result = fetch(config); state['error'] = 'private-native-response'; put(config.session, state); return result
    client.fetch = changed
    result = run(config, client)
    assert result['status'] == 'ASSET_RETURN_FAILED' and result['download_started'] is False
    assert 'download' not in client.events


def test_disk_budget_rejects_before_allocating_a_second_large_file(fixture):
    config, state, archive, wrapper = fixture
    state['phases'] = [{'id': 'release-package', 'exit_code': 0}]; put(config.session, state)
    client = Client(archive, wrapper, [])
    result = H.run(config, client=client, disk_free=lambda path: wrapper['size_bytes'] + H.MARGIN - 1)
    assert result['error_category'] == 'insufficient_cloud_disk'
    assert 'download' not in client.events and not list(config.output.glob('*.zip'))


def test_five_bounded_retries_keep_partial_and_do_not_leak_response(fixture):
    config, state, archive, wrapper = fixture
    state['phases'] = [{'id': 'release-package', 'exit_code': 0}]; put(config.session, state)
    config.timeout_seconds = 30.
    client = Client(archive, wrapper, []); calls = []
    def interrupted(config, remote, local, wrapper):
        calls.append(1); local.with_name(local.name + '.parallel.partial').write_bytes(b'real-retained-partial')
        raise OSError('https://private-service/?token=private-token')
    client.download = interrupted
    result = run(config, client, Clock())
    assert len(calls) == 5 and len(result['retry_journal']) == 5
    assert result['error_category'] == 'network_attempts_exhausted'
    assert (config.output / 'deployment.zip.parallel.partial').read_bytes() == b'real-retained-partial'
    assert not (config.output / 'deployment.zip').exists()
    assert 'private-token' not in json.dumps(result) and 'private-service' not in config.report.read_text()


def test_pid_lock_prevents_duplicate_receiver(fixture):
    config, _, archive, wrapper = fixture
    lock_path = config.pid_file.with_name(config.pid_file.name + '.lock')
    with lock_path.open('w') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        client = Client(archive, wrapper, [])
        assert run(config, client)['status'] == 'SYNC_ALREADY_RUNNING'
        assert client.events == []


@pytest.mark.parametrize('kwargs', [{'member': '../escape'}, {'duplicate': True},
    {'compression': zipfile.ZIP_DEFLATED}, {'symlink': True}])
def test_zip_metadata_rejects_unsafe_names_duplicates_compression_or_symlinks(tmp_path, kwargs):
    archive, wrapper = make_archive(tmp_path, **kwargs)
    with pytest.raises(H.SyncError): H.validate_zip(archive, wrapper)


def test_central_budget_checked_before_zipfile_memory_allocation(tmp_path, monkeypatch):
    archive, wrapper = make_archive(tmp_path)
    monkeypatch.setattr(H, 'MAX_CENTRAL_BYTES', 1)
    monkeypatch.setattr(H.zipfile, 'ZipFile', Mock(side_effect=AssertionError('must reject before parsing')))
    with pytest.raises(H.SyncError, match='central_directory_budget'): H.validate_zip(archive, wrapper)


def test_zip64_end_records_are_supported_without_large_fixture(tmp_path):
    archive, wrapper = make_archive(tmp_path)
    data = archive.read_bytes(); position = data.rfind(b'PK\x05\x06')
    values = list(struct.unpack('<4s4H2LH', data[position:position + 22]))
    count, central_size, offset = values[4:7]
    record = struct.pack('<4sQ2H2L4Q', b'PK\x06\x06', 44, 45, 45, 0, 0, count, count, central_size, offset)
    locator = struct.pack('<4sLQL', b'PK\x06\x07', 0, position, 1)
    values[3:7] = [0xFFFF, 0xFFFF, 0xFFFFFFFF, 0xFFFFFFFF]
    archive.write_bytes(data[:position] + record + locator + struct.pack('<4s4H2LH', *values))
    wrapper.update(size_bytes=archive.stat().st_size, sha256=H.file_sha256(archive))
    assert H.validate_zip(archive, wrapper)['zip_entries'] == 2


def test_parallel_adapter_enforces_requested_real_resume_contract(fixture, monkeypatch):
    config, _, _, wrapper = fixture
    sys.path.insert(0, str(H.PROJECT))
    from src.utils import autodl_parallel_download
    module = H.RemoteClient.__new__(H.RemoteClient); module.executor = object(); module.connect = Mock()
    download = Mock(return_value={'verified': True})
    monkeypatch.setattr(autodl_parallel_download, 'download_stream_parallel', download)
    module.download(config, '/remote/release.zip', config.output / 'deployment.zip', wrapper)
    assert download.call_args.kwargs == {'expected_sha256': wrapper['sha256'], 'expected_bytes': wrapper['size_bytes'],
        'workers': 16, 'segment_bytes': 8 * 1024 ** 2, 'resume': True, 'keep_partial': True}


def test_only_private_environment_supplies_api_credentials(fixture, monkeypatch):
    config, _, _, _ = fixture
    from src.utils import autodl_remote
    put(config.env_file, {'AUTODL_JUPYTER_URL': 'https://synthetic-unit.example/?token=synthetic-private-token'})
    config.env_file.chmod(0o600)
    monkeypatch.setenv('AUTODL_SSH_HOST', 'inherited-host-must-not-be-used')
    captured = []
    monkeypatch.setattr(autodl_remote, 'RemoteExecutor', lambda supplied: captured.append(supplied))
    H.RemoteClient(config)
    assert captured[0].host == ''
    assert captured[0].jupyter_url == 'https://synthetic-unit.example/?token=synthetic-private-token'


def test_release_wait_is_bounded_and_never_starts_copy(fixture):
    config, _, archive, wrapper = fixture
    client = Client(archive, wrapper, [])
    result = run(config, client, Clock())
    assert result['error_category'] == 'release_wait_deadline' and result['download_started'] is False
    assert client.events == ['close']


def test_recovery_release_phase_accepts_its_actual_success_without_rewriting_failure(fixture):
    config, state, archive, wrapper = fixture
    config.release_phase = 'release-package-recovery1'
    failure = {'id': 'release-package', 'exit_code': 1}
    state['failed_phase_history'] = [failure.copy()]
    state['phases'] = [{'id': config.release_phase, 'exit_code': 0}, {'id': 'offline-400', 'exit_code': 0}]
    put(config.session, state)
    client = Client(archive, wrapper, [])
    result = run(config, client)
    assert result['status'] == 'ZIP_RETURN_VERIFIED_AWAITING_LOG_RETURN'
    assert result['release_phase'] == 'release-package-recovery1' and 'download' in client.events
    assert H.read_session(config.session)['failed_phase_history'] == [failure]


@pytest.mark.parametrize('recovery_code', [None, 1])
def test_recovery_binding_never_accepts_old_release_success(fixture, recovery_code):
    config, state, archive, wrapper = fixture
    config.release_phase = 'release-package-recovery1'
    state['phases'] = [{'id': 'release-package', 'exit_code': 0}, {'id': 'offline-400', 'exit_code': 0}]
    if recovery_code is not None: state['phases'].append({'id': config.release_phase, 'exit_code': recovery_code})
    put(config.session, state)
    client = Client(archive, wrapper, [])
    result = run(config, client, Clock())
    assert result['status'] == 'ASSET_RETURN_FAILED' and result['download_started'] is False
    assert result['error_category'] == ('release_wait_deadline' if recovery_code is None else 'required_phase_failed')
    assert client.events == ['close']


def test_cli_accepts_explicit_recovery_phase_without_changing_default(monkeypatch, capsys):
    assert H.Config().release_phase == 'release-package'
    captured = []
    def planned(config):
        captured.append(config)
        return {'status': 'PLAN_ONLY', 'release_phase': config.release_phase}
    monkeypatch.setattr(H, 'run', planned)
    assert H.main(['--release-phase', 'release-package-recovery1']) == 0
    assert captured[0].release_phase == 'release-package-recovery1'
    assert json.loads(capsys.readouterr().out)['release_phase'] == 'release-package-recovery1'


def test_existing_corrupt_final_zip_is_not_duplicated_or_overwritten(fixture):
    config, state, archive, wrapper = fixture
    state['phases'] = [{'id': 'release-package', 'exit_code': 0}]; put(config.session, state)
    config.output.mkdir(); original = config.output / wrapper['archive']; original.write_bytes(b'preserve-corrupt-existing-for-review')
    client = Client(archive, wrapper, [])
    result = run(config, client)
    assert result['error_category'] == 'existing_local_archive_mismatch'
    assert original.read_bytes() == b'preserve-corrupt-existing-for-review'
    assert 'download' not in client.events and not list(config.output.glob('*.parallel.partial'))


def test_resume_space_counts_retained_allocation_without_a_second_archive(fixture):
    config, state, archive, wrapper = fixture
    state['phases'] = [{'id': 'release-package', 'exit_code': 0}, {'id': 'offline-400', 'exit_code': 0}]
    put(config.session, state); config.output.mkdir()
    partial = config.output / 'deployment.zip.parallel.partial'; partial.write_bytes(archive.read_bytes())
    client = Client(archive, wrapper, []); original = client.download
    def resume(config, remote, local, wrapper):
        assert partial.exists()
        result = original(config, remote, local, wrapper); partial.unlink()
        return {**result, 'resumed_bytes': wrapper['size_bytes']}
    client.download = resume
    result = H.run(config, client=client, disk_free=lambda path: H.MARGIN)
    assert result['status'] == 'ZIP_RETURN_VERIFIED_AWAITING_LOG_RETURN'
    assert result['resumed_bytes'] == wrapper['size_bytes'] and not partial.exists()
