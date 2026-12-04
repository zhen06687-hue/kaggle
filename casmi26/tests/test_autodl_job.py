"""The remote job guard must archive and stop the remote on failure as well."""
import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location('autodl_job', Path(__file__).parents[1] / 'scripts/run_autodl_job.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class FakeRemote:
    def __init__(self, fail=False):
        self.fail = fail
        self.events = []

    def connect(self):
        return 'fake'

    def run(self, command):
        pass

    def upload(self, *args):
        pass

    def start_job(self, *args, **kwargs):
        if self.fail:
            raise RuntimeError('remote command failed')

    def poll_job(self, **kwargs):
        return {'exit_code': 0, 'alive': False}

    def download(self, source, target):
        self.events.append('archive')
        target.write_text('safe log')

    def shutdown_and_verify(self, *, authorized):
        assert authorized
        self.events.append('shutdown')
        return {'autodl_shutdown_verified': True}

    def close(self):
        self.events.append('close')


def test_success_and_failure_both_archive_before_remote_shutdown(tmp_path):
    for failure in (False, True):
        remote = FakeRemote(failure)
        result = MODULE.execute_guarded(remote, tmp_path / 'job.sh', tmp_path / str(failure))
        assert remote.events == ['archive', 'shutdown', 'close']
        assert result['autodl_shutdown_verified']
        assert ('error' in result) == failure


def test_download_failure_still_shuts_remote_and_cleans_temp(tmp_path):
    remote = FakeRemote()

    def fail_download(source, target):
        target.write_text('partial log')
        raise OSError('download failed')

    remote.download = fail_download
    result = MODULE.execute_guarded(remote, tmp_path / 'job.sh', tmp_path)
    assert 'archive_error' in result
    assert remote.events == ['shutdown', 'close']
    assert not (tmp_path / 'private-remote-log.tmp').exists()
