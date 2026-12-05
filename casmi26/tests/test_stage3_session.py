# Legacy behavior tests explicitly select the separately authorized auto policy.
import importlib.util
import json
from pathlib import Path

SPEC = importlib.util.spec_from_file_location('stage3_session', Path(__file__).parents[1] / 'scripts/control_stage3_session.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class FakeRemote:
    def __init__(self, code=0):
        self.code = code
        self.events = []

    def connect(self):
        return 'test'

    def run(self, cmd):
        pass

    def start_job(self, command, **kwargs):
        self.events.append('start')

    def poll_job(self, **kwargs):
        return {'exit_code': self.code, 'alive': False}

    def download(self, source, target):
        self.events.append('archive')
        target.write_text('log')

    def shutdown_and_verify(self, **kwargs):
        self.events.append('shutdown')
        return {'autodl_shutdown_verified': True}

    def close(self):
        self.events.append('close')


def test_adopting_live_phase_does_not_launch_duplicate_job(tmp_path):
    queue = tmp_path / 'queue.json'
    queue.write_text(json.dumps({'phases': [{'id': 'stage1', 'command': 'unused', 'adopt_existing': True}], 'finish': True}))
    remote = FakeRemote()
    record = MODULE.control(remote, queue, tmp_path / 'reports', shutdown_policy='auto')
    assert remote.events == ['archive', 'shutdown', 'close']
    assert record['phases'][0]['exit_code'] == 0


def test_phase_failure_archives_before_shutdown_and_skips_later_phases(tmp_path):
    queue = tmp_path / 'queue.json'
    queue.write_text(json.dumps({'phases': [{'id': 'one', 'command': 'fail'}, {'id': 'two', 'command': 'must-not-start'}], 'finish': True}))
    remote = FakeRemote(1)
    record = MODULE.control(remote, queue, tmp_path / 'reports', shutdown_policy='auto')
    assert remote.events == ['start', 'archive', 'shutdown', 'close']
    assert len(record['phases']) == 1 and 'error' in record


class ConcurrentRemote(FakeRemote):
    def __init__(self, states):
        super().__init__()
        self.states = {name: list(sequence) for name, sequence in states.items()}
        self.calls = {name: 0 for name in states}
        self.checkpoint = None

    def start_job(self, command, **kwargs):
        name = Path(kwargs['pid_path']).stem
        self.events.append('start:' + name)
        if self.checkpoint:
            record = json.loads(self.checkpoint.read_text())
            assert record['active_phases'][name]['state'] == 'launching'

    def poll_job(self, **kwargs):
        name = Path(kwargs['pid_path']).stem
        self.events.append('poll:' + name)
        self.calls[name] += 1
        sequence = self.states[name]
        state = sequence.pop(0) if len(sequence) > 1 else sequence[0]
        return dict(state, pid=100 + list(self.states).index(name))

    def download(self, source, target):
        self.events.append('archive:' + Path(source).stem)
        target.write_text('log ' + Path(source).stem)


ALIVE = {'exit_code': None, 'alive': True}
OK = {'exit_code': 0, 'alive': False}
FAIL = {'exit_code': 7, 'alive': False}


def test_background_overlaps_foreground_and_finish_waits_for_both(tmp_path):
    queue = tmp_path / 'queue.json'
    queue.write_text(json.dumps({'phases': [
        {'id': 'catalog', 'command': 'cpu', 'background': True},
        {'id': 'train', 'command': 'gpu'},
        {'id': 'evaluate', 'command': 'eval', 'depends_on': ['catalog', 'train']},
    ], 'finish': True}))
    remote = ConcurrentRemote({'catalog': [ALIVE, ALIVE, OK], 'train': [OK], 'evaluate': [OK]})
    output = tmp_path / 'reports'
    remote.checkpoint = output / 'session.json'
    record = MODULE.control(remote, queue, output, poll_seconds=0, shutdown_policy='auto')
    assert 'error' not in record
    assert {item['id'] for item in record['phases']} == {'catalog', 'train', 'evaluate'}
    assert not record['active_phases']
    assert remote.events.index('start:train') < remote.events.index('archive:catalog')
    assert remote.events.index('start:evaluate') > remote.events.index('archive:catalog')
    assert remote.events.index('start:evaluate') > remote.events.index('archive:train')
    assert remote.events.index('shutdown') > remote.events.index('archive:evaluate')
    assert remote.calls['catalog'] == 3


def test_phase_failure_archives_every_other_running_log_before_shutdown(tmp_path):
    queue = tmp_path / 'queue.json'
    queue.write_text(json.dumps({'phases': [
        {'id': 'catalog', 'command': 'cpu', 'background': True},
        {'id': 'train', 'command': 'gpu'},
        {'id': 'later', 'command': 'never'},
    ], 'finish': True}))
    remote = ConcurrentRemote({'catalog': [ALIVE], 'train': [FAIL]})
    record = MODULE.control(remote, queue, tmp_path / 'reports', poll_seconds=0, shutdown_policy='auto')
    assert 'error' in record
    assert 'start:later' not in remote.events
    assert remote.events.index('archive:catalog') < remote.events.index('shutdown')
    assert remote.events.index('archive:train') < remote.events.index('shutdown')
    assert record['active_phases']['catalog']['state'] == 'interrupted'


def test_resume_never_duplicates_persisted_active_or_completed_jobs(tmp_path):
    output = tmp_path / 'reports'
    output.mkdir()
    previous = {'started_at_utc': 'earlier', 'phases': [{'id': 'bootstrap', 'exit_code': 0}],
        'active_phases': {'catalog': {'id': 'catalog', 'background': True, 'state': 'launching',
            'log_path': '/root/autodl-tmp/casmi26/runtime/session/catalog.log',
            'pid_path': '/root/autodl-tmp/casmi26/runtime/session/catalog.pid'}},
        'autodl_shutdown_verified': False}
    (output / 'session.json').write_text(json.dumps(previous))
    queue = tmp_path / 'queue.json'
    queue.write_text(json.dumps({'phases': [
        {'id': 'bootstrap', 'command': 'must-not-rerun'},
        {'id': 'catalog', 'command': 'must-not-relaunch', 'background': True},
        {'id': 'train', 'command': 'new', 'depends_on': ['catalog']},
    ], 'finish': True}))
    remote = ConcurrentRemote({'catalog': [ALIVE, OK], 'train': [OK]})
    record = MODULE.control(remote, queue, output, resume=True, poll_seconds=0, shutdown_policy='auto')
    assert 'error' not in record
    assert 'start:catalog' not in remote.events and 'start:bootstrap' not in remote.events
    assert remote.events.count('start:train') == 1
    assert record['started_at_utc'] == 'earlier'
    assert len(record['resumptions']) == 1
    assert len(record['phases']) == 3


def test_ambiguous_dispatch_resume_fails_without_relaunch(tmp_path):
    output = tmp_path / 'reports'
    output.mkdir()
    (output / 'session.json').write_text(json.dumps({'phases': [], 'active_phases': {
        'train': {'background': False, 'state': 'launching', 'pid_path': '/tmp/train.pid', 'log_path': '/tmp/train.log'}}}))
    queue = tmp_path / 'queue.json'
    queue.write_text(json.dumps({'phases': [{'id': 'train', 'command': 'must-not-relaunch'}], 'finish': True}))
    remote = ConcurrentRemote({'train': [{'exit_code': None, 'alive': False}]})
    record = MODULE.control(remote, queue, output, resume=True, poll_seconds=0, shutdown_policy='auto')
    assert 'refusing to restart' in record['error']
    assert 'start:train' not in remote.events
    assert remote.events.index('archive:train') < remote.events.index('shutdown')


def test_existing_active_session_requires_explicit_resume(tmp_path):
    import pytest
    output = tmp_path / 'reports'
    output.mkdir()
    (output / 'session.json').write_text(json.dumps({'active_phases': {'train': {}}}))
    remote = FakeRemote()
    with pytest.raises(ValueError, match='use --resume'):
        MODULE.control(remote, tmp_path / 'unused.json', output, shutdown_policy='auto')
    assert remote.events == []


def test_archival_failure_does_not_skip_other_running_logs_or_shutdown(tmp_path):
    queue = tmp_path / 'queue.json'
    queue.write_text(json.dumps({'phases': [
        {'id': 'catalog', 'command': 'cpu', 'background': True},
        {'id': 'index', 'command': 'cpu2', 'background': True},
        {'id': 'train', 'command': 'gpu'},
    ], 'finish': True}))
    remote = ConcurrentRemote({'catalog': [ALIVE], 'index': [ALIVE], 'train': [FAIL]})
    download = remote.download
    def partly_unavailable(source, target):
        if Path(source).stem == 'catalog':
            remote.events.append('archive-failed:catalog')
            raise OSError('fixture unavailable log')
        download(source, target)
    remote.download = partly_unavailable
    record = MODULE.control(remote, queue, tmp_path / 'reports', poll_seconds=0, read_attempts=1, shutdown_policy='auto')
    assert 'Read-only operation failed after 1 attempts: archive:catalog' in record['archive_errors']['catalog']
    assert remote.events.index('archive-failed:catalog') < remote.events.index('shutdown')
    assert remote.events.index('archive:index') < remote.events.index('shutdown')
    assert remote.events.index('archive:train') < remote.events.index('shutdown')


def test_resume_polls_active_jobs_even_if_queue_is_finished_and_empty(tmp_path):
    output = tmp_path / 'reports'
    output.mkdir()
    (output / 'session.json').write_text(json.dumps({'phases': [], 'active_phases': {
        'catalog': {'background': True, 'state': 'running', 'pid_path': '/tmp/catalog.pid', 'log_path': '/tmp/catalog.log'}}}))
    queue = tmp_path / 'queue.json'
    queue.write_text(json.dumps({'phases': [], 'finish': True}))
    remote = ConcurrentRemote({'catalog': [ALIVE, OK]})
    record = MODULE.control(remote, queue, output, resume=True, poll_seconds=0, shutdown_policy='auto')
    assert 'error' not in record
    assert remote.calls['catalog'] == 2
    assert remote.events == ['poll:catalog', 'poll:catalog', 'archive:catalog', 'shutdown', 'close']


def test_checkpoint_error_cannot_bypass_shutdown(monkeypatch, tmp_path):
    import pytest
    queue = tmp_path / 'queue.json'
    queue.write_text(json.dumps({'phases': [], 'finish': True}))
    remote = FakeRemote()
    def disk_failure(*args):
        raise OSError('fixture disk full')
    monkeypatch.setattr(MODULE, '_checkpoint', disk_failure)
    # The final state cannot be written either, but the paid host was stopped first.
    with pytest.raises(OSError, match='disk full'):
        MODULE.control(remote, queue, tmp_path / 'reports', shutdown_policy='auto')
    assert remote.events == ['shutdown', 'close']


def test_cli_resume_flag_is_forwarded_without_remote_actions(monkeypatch, tmp_path):
    from unittest.mock import Mock
    remote = FakeRemote()
    monkeypatch.setattr(MODULE.RemoteExecutor, 'from_environment', lambda: remote)
    control = Mock(return_value={'autodl_shutdown_verified': False, 'shutdown_pending_approval': True})
    monkeypatch.setattr(MODULE, 'control', control)
    monkeypatch.setattr(MODULE.signal, 'signal', Mock())
    monkeypatch.setattr(MODULE.sys, 'argv', ['session', '--queue', str(tmp_path / 'queue.json'),
        '--output', str(tmp_path / 'reports'), '--resume'])
    assert MODULE.main() == 0
    assert control.call_args.kwargs['resume'] is True
    assert control.call_args.kwargs['shutdown_policy'] == 'require-approval'
    assert remote.events == []


def _one_phase_queue(tmp_path):
    queue = tmp_path / 'queue.json'
    queue.write_text(json.dumps({'phases': [{'id': 'train', 'command': 'single-dispatch'}], 'finish': True}))
    return queue


def test_transient_poll_transport_failure_reconnects_without_restarting_job(tmp_path):
    from unittest.mock import Mock
    remote = FakeRemote()
    remote.poll_job = Mock(side_effect=[MODULE.RemoteError('<html>Set-Cookie: sensitive-private-value</html>' + 'x' * 4000),
                                       {'exit_code': 0, 'alive': False}])
    record = MODULE.control(remote, _one_phase_queue(tmp_path), tmp_path / 'reports',
                            poll_seconds=0, read_backoff_seconds=0, shutdown_policy='auto')
    assert 'error' not in record
    assert remote.events.count('start') == 1
    assert remote.poll_job.call_count == 2
    journal = record['read_retry_journal']
    assert len(journal) == 1 and journal[0]['operation'] == 'poll:train'
    assert journal[0]['exception_type'] == 'RemoteError' and journal[0]['retry_scheduled']
    assert 'sensitive-private-value' not in json.dumps(record)
    assert '<html>' not in json.dumps(record)
    assert remote.events.index('archive') < remote.events.index('shutdown')


def test_transient_archive_read_failure_is_retried_before_shutdown(tmp_path):
    remote = FakeRemote()
    attempts = []
    original = remote.download
    def flaky_download(source, target):
        attempts.append(source)
        if len(attempts) == 1:
            raise MODULE.RemoteError('Handshake status 404: private HTTP response')
        original(source, target)
    remote.download = flaky_download
    record = MODULE.control(remote, _one_phase_queue(tmp_path), tmp_path / 'reports',
                            poll_seconds=0, read_backoff_seconds=0, shutdown_policy='auto')
    assert 'error' not in record
    assert len(attempts) == 2 and remote.events.count('start') == 1
    assert record['read_retry_journal'][0]['operation'] == 'archive:train'
    assert remote.events.index('archive') < remote.events.index('shutdown')


def test_initial_control_connection_has_same_bounded_read_retry_policy(tmp_path):
    from unittest.mock import Mock
    remote = FakeRemote()
    remote.connect = Mock(side_effect=[MODULE.RemoteError('gateway body'), MODULE.RemoteError('gateway body'), 'test'])
    record = MODULE.control(remote, _one_phase_queue(tmp_path), tmp_path / 'reports',
                            poll_seconds=0, read_backoff_seconds=0, shutdown_policy='auto')
    assert 'error' not in record
    assert remote.connect.call_count == 3 and remote.events.count('start') == 1
    assert [entry['operation'] for entry in record['read_retry_journal']] == ['connect', 'connect']


def test_exhausted_poll_retries_still_archive_all_jobs_and_shutdown(tmp_path):
    from unittest.mock import Mock
    remote = ConcurrentRemote({'catalog': [ALIVE], 'train': [ALIVE]})
    queue = tmp_path / 'queue.json'
    queue.write_text(json.dumps({'phases': [{'id': 'catalog', 'command': 'cpu', 'background': True},
                                          {'id': 'train', 'command': 'gpu'}], 'finish': True}))
    polling = Mock(side_effect=MODULE.RemoteError('private raw HTML response'))
    remote.poll_job = polling
    record = MODULE.control(remote, queue, tmp_path / 'reports', poll_seconds=0, read_backoff_seconds=0, shutdown_policy='auto')
    assert polling.call_count == 5
    assert 'Read-only operation failed after 5 attempts: poll:catalog' in record['error']
    assert remote.events.count('start:catalog') == remote.events.count('start:train') == 1
    assert remote.events.index('archive:catalog') < remote.events.index('shutdown')
    assert remote.events.index('archive:train') < remote.events.index('shutdown')
    assert len(record['read_retry_journal']) == 5
    assert record['read_retry_journal'][-1]['retry_scheduled'] is False
    assert 'private raw HTML response' not in json.dumps(record)


def test_mutating_job_dispatch_is_never_retried_even_when_ack_is_ambiguous(tmp_path):
    from unittest.mock import Mock
    remote = FakeRemote()
    remote.start_job = Mock(side_effect=MODULE.RemoteError('<html>Set-Cookie: unknown-cookie-secret</html>'))
    record = MODULE.control(remote, _one_phase_queue(tmp_path), tmp_path / 'reports',
                            poll_seconds=0, read_backoff_seconds=0, shutdown_policy='auto')
    assert remote.start_job.call_count == 1
    assert record['active_phases']['train']['state'] == 'interrupted'
    assert record['read_retry_policy']['mutation_retry_enabled'] is False
    assert 'read_retry_journal' not in record
    assert 'unknown-cookie-secret' not in json.dumps(record)
    assert 'response payload omitted' in record['error']
    assert remote.events.index('archive') < remote.events.index('shutdown')


def test_retry_backoff_is_bounded_and_reconnect_failures_consume_attempts(monkeypatch):
    import pytest
    from unittest.mock import Mock
    callback = Mock(side_effect=MODULE.RemoteError('secret body'))
    reconnect = Mock(side_effect=MODULE.RemoteError('secret reconnect body'))
    sleep = Mock()
    monkeypatch.setattr(MODULE.time, 'sleep', sleep)
    record = {}
    with pytest.raises(MODULE.ReadOnlyOperationFailed):
        MODULE.read_only_retry('poll:train', callback, record=record, reconnect=reconnect)
    assert callback.call_count == 1 and reconnect.call_count == 4
    assert [call.args[0] for call in sleep.call_args_list] == [1., 2., 4., 8.]
    assert len(record['read_retry_journal']) == 5
    assert 'secret' not in json.dumps(record)


def test_jupyter_reconnect_preserves_shutdown_endpoints_after_success_and_failure():
    import pytest
    from src.utils.autodl_remote import RemoteConfig
    from unittest.mock import Mock
    remote = FakeRemote()
    original = RemoteConfig(host='private-unit-host', jupyter_url='https://unit.example/jupyter/lab')
    remote.config = original
    observed_hosts = []
    def connect():
        observed_hosts.append(remote.config.host)
        return 'jupyter-https'
    remote.connect = connect
    assert MODULE._connect_selected(remote, prefer_jupyter=True) == 'jupyter-https'
    assert remote.config is original and observed_hosts == ['']
    remote.connect = Mock(side_effect=MODULE.RemoteError('not available'))
    with pytest.raises(MODULE.RemoteError):
        MODULE._connect_selected(remote, prefer_jupyter=True)
    assert remote.config is original


def test_late_archive_interruption_cannot_bypass_shutdown_and_handlers_restore(tmp_path):
    remote = ConcurrentRemote({'train': [{'exit_code': None, 'alive': False}]})
    def interrupted_download(source, target):
        remote.events.append('archive-interrupted')
        raise KeyboardInterrupt('fixture late termination')
    remote.download = interrupted_download
    before = {signum: MODULE.signal.getsignal(signum) for signum in
              (MODULE.signal.SIGTERM, MODULE.signal.SIGHUP, MODULE.signal.SIGINT)}
    shutdown = remote.shutdown_and_verify
    def protected_shutdown(**kwargs):
        assert all(MODULE.signal.getsignal(signum) == MODULE.signal.SIG_IGN for signum in before)
        return shutdown(**kwargs)
    remote.shutdown_and_verify = protected_shutdown
    record = MODULE.control(remote, _one_phase_queue(tmp_path), tmp_path / 'reports',
                            poll_seconds=0, read_backoff_seconds=0, shutdown_policy='auto')
    assert remote.events.index('archive-interrupted') < remote.events.index('shutdown')
    assert record['autodl_shutdown_verified']
    assert 'KeyboardInterrupt' in record['archive_errors']['train']
    assert {signum: MODULE.signal.getsignal(signum) for signum in before} == before


def test_resume_scrubs_historical_remote_response_payloads(tmp_path):
    output = tmp_path / 'reports'
    output.mkdir()
    (output / 'session.json').write_text(json.dumps({'phases': [], 'active_phases': {},
        'error': 'RemoteError: <html>Set-Cookie: historical-unknown-secret</html>',
        'resumptions': [{'previous_outcome': {'shutdown_error': 'Handshake status 404: historical-unknown-secret'}}]}))
    queue = tmp_path / 'queue.json'
    queue.write_text(json.dumps({'phases': [], 'finish': True}))
    record = MODULE.control(FakeRemote(), queue, output, resume=True, poll_seconds=0, shutdown_policy='auto')
    serialized = json.dumps(record)
    assert 'historical-unknown-secret' not in serialized and '<html>' not in serialized
    assert 'Stored remote error payload omitted' in serialized


def test_default_policy_success_archives_and_waits_for_fresh_approval(tmp_path):
    remote = FakeRemote()
    output = tmp_path / 'manual-reports'
    record = MODULE.control(remote, _one_phase_queue(tmp_path), output, poll_seconds=0)
    assert remote.events == ['start', 'archive', 'close']
    assert record['shutdown_policy'] == 'require-approval'
    assert record['shutdown_pending_approval'] is True
    assert record['shutdown']['shutdown_command_attempted'] is False
    assert record['autodl_shutdown_verified'] is False
    assert record['phases'][0]['exit_code'] == 0 and 'error' not in record
    assert json.loads((output / 'session.json').read_text())['shutdown_pending_approval'] is True


def test_approval_policy_phase_failure_archives_all_jobs_without_power(tmp_path):
    queue = tmp_path / 'queue.json'
    queue.write_text(json.dumps({'phases': [
        {'id': 'catalog', 'command': 'background', 'background': True},
        {'id': 'train', 'command': 'failure'}, {'id': 'later', 'command': 'never'}], 'finish': True}))
    remote = ConcurrentRemote({'catalog': [ALIVE], 'train': [FAIL]})
    record = MODULE.control(remote, queue, tmp_path / 'reports', poll_seconds=0,
                            shutdown_policy='require-approval')
    assert 'archive:catalog' in remote.events and 'archive:train' in remote.events
    assert 'shutdown' not in remote.events and 'start:later' not in remote.events
    assert record['phases'][0]['exit_code'] == 7 and record['shutdown_pending_approval'] is True
    assert 'error' in record and record['autodl_shutdown_verified'] is False


def test_approval_policy_interrupt_archives_then_records_pending_without_power(tmp_path):
    from unittest.mock import Mock
    remote = FakeRemote()
    remote.poll_job = Mock(side_effect=KeyboardInterrupt('test interruption'))
    record = MODULE.control(remote, _one_phase_queue(tmp_path), tmp_path / 'reports', poll_seconds=0)
    assert remote.events == ['start', 'archive', 'close']
    assert record['shutdown_pending_approval'] is True and 'KeyboardInterrupt' in record['error']
    assert record['shutdown']['shutdown_command_attempted'] is False


def test_approval_policy_late_archive_interrupt_cannot_trigger_power(tmp_path):
    remote = ConcurrentRemote({'train': [{'exit_code': None, 'alive': False}]})
    def interrupted(source, target):
        remote.events.append('archive-interrupted')
        raise KeyboardInterrupt('test late interruption')
    remote.download = interrupted
    record = MODULE.control(remote, _one_phase_queue(tmp_path), tmp_path / 'reports', poll_seconds=0)
    assert remote.events[-1] == 'close' and 'shutdown' not in remote.events
    assert 'KeyboardInterrupt' in record['archive_errors']['train']
    assert record['shutdown_pending_approval'] is True


def test_approval_policy_checkpoint_failure_never_dispatches_power(tmp_path, monkeypatch):
    import pytest
    remote = FakeRemote(); observed = []
    def unavailable(output, record):
        observed.append(dict(record))
        raise OSError('fixture disk full')
    monkeypatch.setattr(MODULE, '_checkpoint', unavailable)
    with pytest.raises(OSError, match='disk full'):
        MODULE.control(remote, _one_phase_queue(tmp_path), tmp_path / 'reports')
    assert remote.events == ['close']
    assert observed[-1]['shutdown_pending_approval'] is True
    assert observed[-1]['shutdown']['shutdown_command_attempted'] is False


def test_resume_never_inherits_previous_auto_shutdown_authorization(tmp_path):
    output = tmp_path / 'reports'; output.mkdir()
    previous = {'started_at_utc': 'old-session', 'phases': [], 'active_phases': {},
        'shutdown_policy': 'auto', 'finished_at_utc': 'old-finish',
        'shutdown': {'shutdown_command_attempted': True, 'autodl_shutdown_verified': True}}
    (output / 'session.json').write_text(json.dumps(previous))
    queue = tmp_path / 'queue.json'; queue.write_text(json.dumps({'phases': [], 'finish': True}))
    remote = FakeRemote()
    record = MODULE.control(remote, queue, output, resume=True, poll_seconds=0)
    assert remote.events == ['close']
    assert record['shutdown_policy'] == 'require-approval' and record['shutdown_pending_approval'] is True
    assert record['shutdown']['shutdown_command_attempted'] is False
    assert record['resumptions'][-1]['previous_outcome']['shutdown']['shutdown_command_attempted'] is True


def test_approval_policy_connect_failure_still_records_pending_without_power(tmp_path):
    from unittest.mock import Mock
    remote = FakeRemote()
    remote.connect = Mock(side_effect=MODULE.RemoteError('test transport failed'))
    record = MODULE.control(remote, _one_phase_queue(tmp_path), tmp_path / 'reports',
                            read_attempts=1, read_backoff_seconds=0)
    assert remote.events == ['close']
    assert record['shutdown_pending_approval'] is True and record['shutdown']['shutdown_command_attempted'] is False


def test_invalid_shutdown_policy_rejected_before_connect(tmp_path):
    import pytest
    remote = FakeRemote()
    with pytest.raises(ValueError, match='shutdown policy'):
        MODULE.control(remote, tmp_path / 'queue.json', tmp_path / 'reports', shutdown_policy='from-queue')
    assert remote.events == []
