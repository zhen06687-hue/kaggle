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
    record = MODULE.control(remote, queue, tmp_path / 'reports')
    assert remote.events == ['archive', 'shutdown', 'close']
    assert record['phases'][0]['exit_code'] == 0


def test_phase_failure_archives_before_shutdown_and_skips_later_phases(tmp_path):
    queue = tmp_path / 'queue.json'
    queue.write_text(json.dumps({'phases': [{'id': 'one', 'command': 'fail'}, {'id': 'two', 'command': 'must-not-start'}], 'finish': True}))
    remote = FakeRemote(1)
    record = MODULE.control(remote, queue, tmp_path / 'reports')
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
    record = MODULE.control(remote, queue, output, poll_seconds=0)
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
    record = MODULE.control(remote, queue, tmp_path / 'reports', poll_seconds=0)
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
    record = MODULE.control(remote, queue, output, resume=True, poll_seconds=0)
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
    record = MODULE.control(remote, queue, output, resume=True, poll_seconds=0)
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
        MODULE.control(remote, tmp_path / 'unused.json', output)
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
    record = MODULE.control(remote, queue, tmp_path / 'reports', poll_seconds=0)
    assert record['archive_errors']['catalog'] == 'fixture unavailable log'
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
    record = MODULE.control(remote, queue, output, resume=True, poll_seconds=0)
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
        MODULE.control(remote, queue, tmp_path / 'reports')
    assert remote.events == ['shutdown', 'close']


def test_cli_resume_flag_is_forwarded_without_remote_actions(monkeypatch, tmp_path):
    from unittest.mock import Mock
    remote = FakeRemote()
    monkeypatch.setattr(MODULE.RemoteExecutor, 'from_environment', lambda: remote)
    control = Mock(return_value={'autodl_shutdown_verified': True})
    monkeypatch.setattr(MODULE, 'control', control)
    monkeypatch.setattr(MODULE.signal, 'signal', Mock())
    monkeypatch.setattr(MODULE.sys, 'argv', ['session', '--queue', str(tmp_path / 'queue.json'),
        '--output', str(tmp_path / 'reports'), '--resume'])
    assert MODULE.main() == 0
    assert control.call_args.kwargs['resume'] is True
    assert remote.events == []
