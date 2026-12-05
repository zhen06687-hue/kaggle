"""Small real files and fake clocks; no remote, download, queue or power actions."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import zipfile

import pytest

from scripts import wait_stage3_asset_return as G


@pytest.fixture
def config(tmp_path):
    archive = tmp_path / 'deployment.zip'
    with zipfile.ZipFile(archive, 'w') as stream:
        stream.writestr('weights/fixture', b'actual-small-deployment-fixture')
    return G.GateConfig(run_id='unit-return', receipt_nonce='private-unit-receipt-nonce-1234567890',
        archive_path=archive, receipt_path=tmp_path / 'ack.json', report_path=tmp_path / 'report.json',
        timeout_seconds=2., poll_seconds=.25)


def signed(config, **changes):
    payload = {'run_id': config.run_id, 'archive_sha256': hashlib.sha256(config.archive_path.read_bytes()).hexdigest(),
        'archive_bytes': config.archive_path.stat().st_size,
        'cloud_copy_sha256': hashlib.sha256(config.archive_path.read_bytes()).hexdigest(),
        'cloud_copy_bytes': config.archive_path.stat().st_size, 'completed_at_utc': '2026-12-04T12:00:00Z'}
    payload.update(changes)
    return {**payload, 'hmac_sha256': G.receipt_hmac(payload, config.receipt_nonce)}


class Clock:
    def __init__(self, callback=None): self.value = 0.; self.callback = callback
    def now(self): return self.value
    def sleep(self, seconds):
        self.value += seconds
        if self.callback: self.callback()


def run(config, clock=None):
    clock = clock or Clock()
    return G.wait_for_asset_return(config, clock=clock.now, sleep=clock.sleep)


def put(path, value): path.write_text(json.dumps(value))


def test_real_archive_and_delayed_signed_receipt_are_verified_without_nonce_output(config):
    before = config.archive_path.read_bytes()
    clock = Clock(lambda: put(config.receipt_path, signed(config)))
    report = run(config, clock)
    assert report['status'] == 'ASSETS_RETURN_VERIFIED'
    assert report['actual_archive_hashed'] and report['signed_receipt_verified']
    assert report['archive_sha256'] == hashlib.sha256(before).hexdigest()
    assert report['archive_bytes'] == len(before) and config.archive_path.read_bytes() == before
    assert config.receipt_nonce not in json.dumps(report) + config.report_path.read_text()
    assert 'hmac_sha256' not in report
    assert config.report_path.stat().st_mode & 0o777 == 0o600
    assert not report['shutdown_performed'] and not report['queue_modified']


def test_preexisting_ack_cannot_bypass_hashing_actual_archive(config):
    receipt = signed(config, archive_sha256='0' * 64, cloud_copy_sha256='0' * 64)
    put(config.receipt_path, receipt)
    report = run(config)
    assert report['actual_archive_hashed']
    assert report['status'] == 'ASSETS_RETURN_FAILED'
    assert report['error_category'] == 'receipt_archive_binding_mismatch'


@pytest.mark.parametrize('change', [
    {'run_id': 'another-run'}, {'cloud_copy_bytes': 1}, {'archive_bytes': 1},
    {'cloud_copy_sha256': 'f' * 64}, {'completed_at_utc': '2026-12-04T12:00:00'}])
def test_correctly_signed_mismatched_or_invalid_payload_is_rejected(config, change):
    put(config.receipt_path, signed(config, **change))
    report = run(config)
    assert report['status'] == 'ASSETS_RETURN_FAILED' and not report['signed_receipt_verified']


def test_tampered_receipt_and_wrong_nonce_are_rejected(config):
    receipt = signed(config); receipt['cloud_copy_bytes'] += 1
    put(config.receipt_path, receipt)
    assert run(config)['error_category'] == 'receipt_signature_mismatch'
    put(config.receipt_path, signed(config))
    assert run(replace(config, receipt_nonce='another-private-nonce-1234567890abcdef'))['error_category'] == 'receipt_signature_mismatch'


def test_missing_receipt_really_times_out_without_claiming_success(config):
    clock = Clock()
    report = run(config, clock)
    assert clock.value == config.timeout_seconds
    assert report['status'] == 'ASSETS_RETURN_FAILED' and report['error_category'] == 'asset_return_timeout'
    assert report['actual_archive_hashed'] and not report['signed_receipt_verified']


@pytest.mark.parametrize('kind', ['archive', 'receipt', 'ancestor'])
def test_symlink_files_or_ancestors_are_rejected(config, tmp_path, kind):
    target = tmp_path / 'real-file'
    if kind == 'archive':
        config.archive_path.rename(target); config.archive_path.symlink_to(target)
    elif kind == 'receipt':
        put(target, signed(config)); config.receipt_path.symlink_to(target)
    else:
        directory = tmp_path / 'real-directory'; directory.mkdir()
        link = tmp_path / 'linked-directory'; link.symlink_to(directory, target_is_directory=True)
        config = replace(config, receipt_path=link / 'receipt.json')
    with pytest.raises(G.AssetReturnError, match='symlink'):
        run(config)


@pytest.mark.parametrize('mutation', ['rewrite', 'replace'])
def test_archive_entity_change_while_waiting_is_rejected(config, mutation):
    receipt = signed(config)
    def change():
        if mutation == 'rewrite':
            before = config.archive_path.stat()
            config.archive_path.write_bytes(b'changed-archive')
            # Even resetting mtime cannot conceal ctime/size changes.
            import os
            os.utime(config.archive_path, ns=(before.st_atime_ns, before.st_mtime_ns))
        else:
            replacement = config.archive_path.with_name('replacement.zip')
            replacement.write_bytes(config.archive_path.read_bytes())
            replacement.replace(config.archive_path)
        put(config.receipt_path, receipt)
    report = run(config, Clock(change))
    assert report['status'] == 'ASSETS_RETURN_FAILED' and report['error_category'] == 'archive_entity_changed'


def test_private_config_and_cli_emit_only_sanitized_report(config, tmp_path, capsys):
    path = tmp_path / 'private-config.json'
    value = {key: str(item) if isinstance(item, Path) else item for key, item in vars(config).items()}
    put(path, value); path.chmod(0o600)
    put(config.receipt_path, signed(config))
    assert G.main(['--config', str(path)]) == 0
    output = capsys.readouterr().out
    assert json.loads(output)['status'] == 'ASSETS_RETURN_VERIFIED' and config.receipt_nonce not in output
    assert config.receipt_nonce not in repr(G.GateConfig.from_file(path))
    path.chmod(0o644)
    assert G.main(['--config', str(path)]) == 1
    assert config.receipt_nonce not in capsys.readouterr().out


@pytest.mark.parametrize('seconds', [0, 7201, float('inf'), True])
def test_wait_has_a_hard_two_hour_upper_bound(config, seconds):
    with pytest.raises(G.AssetReturnError, match='bounds'):
        run(replace(config, timeout_seconds=seconds))


@pytest.mark.parametrize('seconds', [3601, 7200])
def test_extended_wait_accepts_up_to_exactly_two_hours(config, seconds):
    config = replace(config, timeout_seconds=seconds, poll_seconds=60)
    put(config.receipt_path, signed(config))
    report = run(config)
    assert report['status'] == 'ASSETS_RETURN_VERIFIED'
    assert report['actual_archive_hashed'] and report['signed_receipt_verified']


@pytest.mark.parametrize('seconds', [0, 60.1, float('inf'), True])
def test_poll_interval_still_has_a_hard_sixty_second_upper_bound(config, seconds):
    with pytest.raises(G.AssetReturnError, match='bounds'):
        run(replace(config, poll_seconds=seconds))
