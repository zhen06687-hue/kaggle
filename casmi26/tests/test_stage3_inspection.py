import json
from pathlib import Path
from types import SimpleNamespace

from scripts.inspect_stage3_remote import inspect


def test_initial_connection_failure_never_claims_shutdown(tmp_path, monkeypatch):
    monkeypatch.setenv('AUTODL_SSH_PASSWORD', 'fixture-secret-password')
    def unavailable(config):
        raise RuntimeError('fixture-secret-password access denied')
    output = tmp_path / 'inspection.json'
    report = inspect(output, connect=unavailable)
    assert report['status'] == 'STAGE3_REMOTE_UNAVAILABLE'
    assert not report['autodl_shutdown_verified']
    assert not report['autodl_shutdown_command_sent']
    assert not report['training_started']
    assert 'fixture-secret-password' not in output.read_text()


def test_hardware_inspection_does_not_claim_data_ready(tmp_path):
    class Remote:
        backend = 'fixture'
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def run(self, command, **kwargs):
            assert 'shutdown' not in command
            return SimpleNamespace(stdout=json.dumps({'gpu': {'binary_missing': True}}))
    report = inspect(tmp_path / 'inspection.json', connect=lambda cfg: Remote())
    assert report['remote_inspected']
    assert 'DATA_NOT_YET_VERIFIED' in report['status']
    assert not report['autodl_shutdown_verified']


def test_invalid_refreshed_config_still_archives_diagnostic(tmp_path, monkeypatch):
    monkeypatch.setenv('AUTODL_SSH_PORT', 'invalid-port-fixture')
    output = tmp_path / 'inspection.json'
    report = inspect(output, connect=lambda config: (_ for _ in ()).throw(AssertionError()))
    assert report['status'] == 'STAGE3_REMOTE_UNAVAILABLE'
    assert report['error_type'] == 'RemoteError'
    assert json.loads(output.read_text()) == report
    assert not report['autodl_shutdown_command_sent']
