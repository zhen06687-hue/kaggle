"""Fake local/remote controls only: never signal, connect, train or stop a host."""
import copy
import json
import shlex
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import handoff_stage3_evaluation as H


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def fixture(tmp_path):
    output = tmp_path / 'reports'; output.mkdir()
    queue = {'phases': [
        {'id': 'prepare', 'command': 'done'},
        {'id': 'old-eval', 'command': 'old', 'depends_on': ['prepare']},
        {'id': 'embedding', 'command': 'same-running-job', 'background': True},
        {'id': 'release', 'command': 'release', 'depends_on': ['old-eval', 'embedding']},
        {'id': 'archive-final', 'command': 'archive', 'depends_on': ['release']}], 'finish': False}
    session = {'started_at_utc': '2026-12-04T00:00:00+00:00',
        'phases': [{'id': 'prepare', 'exit_code': 0}], 'resumptions': [],
        'active_phases': {
            'old-eval': {'id': 'old-eval', 'pid': 20, 'pid_path': '/data/old-eval.pid', 'log_path': '/data/old-eval.log'},
            'embedding': {'id': 'embedding', 'pid': 30, 'background': True, 'pid_path': '/data/embed.pid'}}}
    put(tmp_path / 'queue.json', queue); put(output / 'session.json', session)
    (tmp_path / 'controller.pid').write_text('10\n')
    (tmp_path / 'command').write_text('bash /data/new-evaluation.sh\n')
    receipts = []
    for fold in (0, 1):
        scope = f'fold_{fold}'
        path = tmp_path / (scope + '.json'); receipts.append(path)
        put(path, {'scope': scope, 'fingerprint_sha256': 'a' * 64,
            'provenance': {kind: {'checkpoint_sha256': char * 64} for kind, char in [('retriever', 'b'), ('formula', 'c')]},
            'files': {contrast: {'name': scope + '_' + contrast + '.json', 'sha256': 'd' * 64,
                                'bytes': 100, 'molecules': 250} for contrast in ('original', 'expanded')}})
    cfg = H.Config(queue=tmp_path / 'queue.json', output=output, env_file=tmp_path / 'private-env.json',
        controller_pid_file=tmp_path / 'controller.pid', old_phase='old-eval', new_phase='resumed-eval',
        new_command_file=tmp_path / 'command', retirement_receipt=tmp_path / 'retired.json', status=tmp_path / 'status.json',
        context_receipts=receipts, snapshot_fingerprint='a' * 64, evaluator_pid=21,
        receipt_wait_seconds=1, adoption_wait_seconds=1)
    return cfg, queue, session


def receipt():
    return {'old_phase': 'old-eval', 'wrapper_pid': 20, 'actual_exit_code': 143,
            'evaluator_pid': 21, 'evaluator_start_ticks': 2100}


def test_pure_rewrite_preserves_true143_and_every_other_job(fixture):
    cfg, queue, session = fixture
    original = copy.deepcopy((queue, session))
    newq, news = H.rewrite_plan(queue, session, old_id=cfg.old_phase, new_id=cfg.new_phase,
        replacement_command='new', retirement_receipt={**receipt(), 'untrusted_payload': 'private-secret'})
    assert (queue, session) == original
    assert news['started_at_utc'] == session['started_at_utc']
    assert news['active_phases'] == {'embedding': session['active_phases']['embedding']}
    assert news['phases'] == session['phases']
    assert news['intentional_retirements'][0]['actual_exit_code'] == 143
    assert 'untrusted_payload' not in news['intentional_retirements'][0]
    phases = {p['id']: p for p in newq['phases']}
    assert 'old-eval' not in phases and phases['resumed-eval']['depends_on'] == ['prepare']
    assert phases['release']['depends_on'] == ['resumed-eval', 'embedding']
    assert set(phases['archive-final']['depends_on']) == set(phases) - {'archive-final'}
    assert newq['finish'] is False


def test_explicit_full_queue_supports_scope_change_but_cannot_drop_active_job(fixture):
    cfg, queue, session = fixture
    replacement = {'finish': False, 'new_user_scope': 'five-fold', 'phases': [
        {'id': 'resumed-eval', 'command': 'new', 'depends_on': ['prepare']},
        {'id': 'embedding', 'command': 'same-running-job', 'background': True},
        {'id': 'archive-final', 'command': 'archive'}]}
    q, _ = H.rewrite_plan(queue, session, old_id='old-eval', new_id='resumed-eval',
                         replacement_command='new', retirement_receipt=receipt(), new_queue=replacement)
    assert q['new_user_scope'] == 'five-fold'
    replacement['phases'].pop(1)
    with pytest.raises(H.HandoffError, match='omits_active'):
        H.rewrite_plan(queue, session, old_id='old-eval', new_id='resumed-eval',
                       replacement_command='new', retirement_receipt=receipt(), new_queue=replacement)


@pytest.mark.parametrize('code', [0, 1, -15, True])
def test_non143_receipt_never_becomes_operational_success(fixture, code):
    cfg, queue, session = fixture
    with pytest.raises(H.HandoffError, match='unverified_retirement'):
        H.rewrite_plan(queue, session, old_id='old-eval', new_id='resumed-eval',
                       replacement_command='new', retirement_receipt={**receipt(), 'actual_exit_code': code})


def test_default_plan_does_not_construct_controls_or_write_files(fixture, monkeypatch):
    cfg, _, _ = fixture
    before = {p: p.read_bytes() for p in cfg.output.parent.rglob('*') if p.is_file()}
    monkeypatch.setattr(H, 'LocalControl', Mock(side_effect=AssertionError('no local actions')))
    monkeypatch.setattr(H, 'RemoteControl', Mock(side_effect=AssertionError('no remote access')))
    assert H.execute_handoff(cfg)['status'] == 'PLAN_ONLY'
    assert before == {p: p.read_bytes() for p in cfg.output.parent.rglob('*') if p.is_file()}


class FakeRemote:
    def __init__(self, events, fail_retirement=False):
        self.events, self.fail_retirement, self.stops = events, fail_retirement, 0
    def verify_before(self, *args):
        self.events.append('verify-before')
        return {'wrapper_pid': 20, 'evaluator_start_ticks': 2100,
                'processes': [{'pid': 21, 'start_ticks': 2100}]}
    def verify_retirement(self, *args):
        self.events.append('verify-143')
        if self.fail_retirement: raise OSError('private endpoint HTML secret')
    def shutdown(self):
        self.stops += 1; self.events.append('shutdown')
        return {'autodl_shutdown_verified': True}
    def close(self): self.events.append('close')


class FakeLocal:
    def __init__(self, cfg, events, *, exits=False, dispatch_marker=False, adopt_embedding=True):
        self.cfg, self.events = cfg, events
        self.processes = {10: {'state': 'S', 'start_ticks': 1000}}
        self.exits, self.dispatch_marker, self.adopt_embedding = exits, dispatch_marker, adopt_embedding
    def guardian_pids(self, config): return sorted(self.processes)
    def process(self, pid): return self.processes.get(pid)
    def freeze(self, pid, ticks):
        assert (pid, ticks) == (10, 1000)
        self.events.append('freeze'); self.processes[pid]['state'] = 'T'
    def spawn(self, config, marker, token):
        self.events.append('spawn')
        if self.dispatch_marker: put(marker, {'token': token, 'power_command_attempted': True})
        if not self.exits: self.processes[11] = {'state': 'S', 'start_ticks': 1100}
        return SimpleNamespace(pid=11, poll=lambda: 1 if self.exits else None)
    def kill_frozen(self, pid, ticks):
        assert self.processes[pid]['state'] == 'T'
        self.events.append('kill-frozen-old'); del self.processes[pid]


def run_fake(cfg, *, exits=False, marker=False, adopt_embedding=True, fail_retirement=False):
    cfg.execute = True
    events = []; remote = FakeRemote(events, fail_retirement)
    local = FakeLocal(cfg, events, exits=exits, dispatch_marker=marker, adopt_embedding=adopt_embedding)
    clock = [0.]
    def sleep(seconds):
        clock[0] += seconds
        status = H.read_json(cfg.status)
        if status['status'] == 'FROZEN_AWAITING_RETIREMENT_RECEIPT':
            put(cfg.retirement_receipt, {**receipt(), 'token': status['token'],
                                       'context_receipt_sha256': status['context_receipt_sha256']})
        elif status['status'] == 'NEW_GUARDIAN_STARTING':
            state = H.read_json(cfg.output / 'session.json')
            state['resumptions'] = [{}]
            state['active_phases']['resumed-eval'] = {'state': 'running', 'pid': 22,
                                                     'last_polled_at_utc': '2099-01-01T00:00:00+00:00'}
            if adopt_embedding:
                state['active_phases']['embedding']['last_polled_at_utc'] = '2099-01-01T00:00:00+00:00'
            put(cfg.output / 'session.json', state)
            events.append('actual-polls')
    result = H.execute_handoff(cfg, local=local, remote=remote, clock=lambda: clock[0], sleep=sleep)
    return result, events, local, remote


def test_handoff_requires_real_polls_then_kills_only_frozen_local_guardian(fixture):
    cfg, _, _ = fixture
    result, events, local, remote = run_fake(cfg)
    assert result['status'] == 'HANDOFF_COMPLETE'
    assert events == ['verify-before', 'freeze', 'verify-143', 'spawn', 'actual-polls', 'kill-frozen-old', 'close']
    assert result['shutdown_owner'] == 'new_guardian' and remote.stops == 0
    assert result['other_active_jobs_adopted'] == ['embedding']
    assert cfg.controller_pid_file.read_text().strip() == '11'
    assert cfg.queue.stat().st_mode & 0o777 == 0o600
    assert (cfg.output / 'session.json').stat().st_mode & 0o777 == 0o600
    assert local.processes == {11: {'state': 'S', 'start_ticks': 1100}}


def test_missing_background_adoption_never_kills_old_or_competes_with_live_new_guardian(fixture):
    result, events, local, remote = run_fake(fixture[0], adopt_embedding=False)
    assert result['status'] == 'HANDOFF_FAILED' and result['error_category'] == 'new_guardian_adoption_deadline'
    assert result['shutdown_owner'] == 'new_guardian'
    assert 'kill-frozen-old' not in events and remote.stops == 0 and local.processes[10]['state'] == 'T'


def test_failed_remote_proof_after_freeze_never_resumes_old_and_coordinator_stops_once(fixture):
    result, events, local, remote = run_fake(fixture[0], fail_retirement=True)
    assert result['status'] == 'HANDOFF_FAILED' and result['shutdown_owner'] == 'coordinator'
    assert remote.stops == 1 and local.processes[10]['state'] == 'T'
    assert 'private endpoint' not in json.dumps(result) and 'spawn' not in events


@pytest.mark.parametrize('marker,expected_stops', [(False, 1), (True, 0)])
def test_dead_new_guardian_transfers_shutdown_only_without_dispatch_evidence(fixture, marker, expected_stops):
    result, _, local, remote = run_fake(fixture[0], exits=True, marker=marker)
    assert result['status'] == 'HANDOFF_FAILED' and remote.stops == expected_stops
    assert result['shutdown_owner'] == ('new_guardian' if marker else 'coordinator')
    assert local.processes[10]['state'] == 'T'


def test_count_only_context_receipt_rejected(fixture):
    cfg, _, _ = fixture
    value = H.read_json(cfg.context_receipts[0]); value.pop('provenance'); put(cfg.context_receipts[0], value)
    with pytest.raises(H.HandoffError, match='provenance_missing'): H.plan_handoff(cfg)


def test_guardian_child_marks_power_dispatch_before_original_run(tmp_path, monkeypatch):
    from src.utils.autodl_remote import RemoteExecutor, RemoteConfig, RemoteResult
    marker = tmp_path / 'marker.json'
    args = SimpleNamespace(execute=True, power_marker=marker, handoff_token='unit-nonce',
        controller_script=H.CONTROLLER, queue=tmp_path / 'q', output=tmp_path / 'o', env_file=tmp_path / 'e')
    observed = []
    def original(self, command, *positional, **kwargs):
        observed.append(command)
        if command == '/usr/bin/shutdown -h now':
            assert H.read_json(marker)['power_command_attempted'] is True
        else: assert not marker.exists()
        return RemoteResult(0, '')
    monkeypatch.setattr(RemoteExecutor, 'run', original)
    monkeypatch.setattr(H.sys, 'argv', ['test-original'])
    def child(*args, **kwargs):
        executor = RemoteExecutor(RemoteConfig())
        executor.run('python -c readonly')
        executor.run('/usr/bin/shutdown -h now')
        assert '--resume' in H.sys.argv
    monkeypatch.setattr(H.runpy, 'run_path', child)
    H.guardian_child(args)
    assert observed == ['python -c readonly', '/usr/bin/shutdown -h now']


def test_guardian_child_cannot_dispatch_if_marker_write_fails(tmp_path, monkeypatch):
    from src.utils.autodl_remote import RemoteExecutor, RemoteConfig
    args = SimpleNamespace(execute=True, power_marker=tmp_path / 'marker', handoff_token='unit-nonce',
        controller_script=H.CONTROLLER, queue=tmp_path / 'q', output=tmp_path / 'o', env_file=tmp_path / 'e')
    original = Mock()
    monkeypatch.setattr(RemoteExecutor, 'run', original)
    monkeypatch.setattr(H.sys, 'argv', ['test-original'])
    monkeypatch.setattr(H, 'atomic_json', Mock(side_effect=OSError('full disk')))
    monkeypatch.setattr(H.runpy, 'run_path', lambda *a, **k: RemoteExecutor(RemoteConfig()).run('/usr/bin/shutdown -h now'))
    with pytest.raises(OSError): H.guardian_child(args)
    original.assert_not_called()


@pytest.mark.parametrize('interpreter', [H.DEFAULT_REMOTE_PYTHON, '/root/autodl-tmp/venv with spaces/bin/python'])
def test_remote_validator_reads_use_explicit_venv_not_global_python(fixture, monkeypatch, interpreter):
    from src.utils.autodl_remote import RemoteExecutor, RemoteConfig
    cfg, _, _ = fixture
    cfg.remote_python = interpreter
    put(cfg.env_file, {}); cfg.env_file.chmod(0o600)
    original = RemoteConfig(host='unit-private-host', jupyter_url='https://unit.example/jupyter/lab')
    executor = SimpleNamespace(config=original, close=Mock())
    def run(command, **kwargs):
        assert shlex.split(command) == [interpreter, '-c', 'import polars; print(123)']
        assert executor.config.host == ''  # Existing Jupyter-only read routing stays intact.
        return SimpleNamespace(stdout='{"verified": true}')
    executor.run = Mock(side_effect=run)
    monkeypatch.setattr(RemoteExecutor, 'from_environment', Mock(return_value=executor))
    control = H.RemoteControl(cfg)
    assert control.read('import polars; print(123)') == {'verified': True}
    assert executor.config is original
    executor.run.assert_called_once()
