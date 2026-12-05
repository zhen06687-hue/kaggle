"""No live credentials, connections, training, or shutdowns in these tests."""
import json
import logging
from pathlib import Path
import subprocess
from types import SimpleNamespace
import sys
from unittest.mock import Mock

import pytest

from src.utils import autodl_remote as remote
from src.utils import runtime


@pytest.mark.parametrize('path,base', [('/jupyter/lab?token=example', '/jupyter/'),
    ('/lab?token=example', '/'), ('/jupyter/', '/jupyter/'),
    ('/prefix/jupyter/lab', '/prefix/jupyter/')])
def test_jupyter_base_url(path, base):
    api, ws, token = remote.jupyter_endpoints('https://unit.example:8443' + path)
    assert api == 'https://unit.example:8443' + base
    assert ws == 'wss://unit.example:8443' + base
    assert token == ('example' if 'token=' in path else '')


def test_jupyter_rejects_insecure_url():
    with pytest.raises(remote.RemoteError, match='HTTPS'):
        remote.jupyter_endpoints('http://unit.example/lab')


def test_environment_port_errors_do_not_echo_input(monkeypatch):
    monkeypatch.setenv('AUTODL_SSH_PORT', 'not-an-integer-secret')
    with pytest.raises(remote.RemoteError) as error:
        remote.RemoteConfig.from_environment()
    assert 'not-an-integer-secret' not in str(error.value)


def test_transport_fallback_and_sanitized_failure(monkeypatch):
    cfg = remote.RemoteConfig(host='private-unit-host', password='unit-password',
                              jupyter_url='https://unit-tenant.example/jupyter/lab')
    executor = remote.RemoteExecutor(cfg)
    attempts = []
    def ssh(proxy):
        attempts.append(proxy)
        raise OSError('private-unit-host unit-password resolved 192.0.2.123:2222')
    monkeypatch.setattr(executor, '_connect_ssh', ssh)
    monkeypatch.setattr(executor, '_connect_jupyter', lambda: None)
    assert executor.connect() == 'jupyter-https'
    assert attempts == [False, True]
    assert all('private-unit-host' not in msg and 'unit-password' not in msg for msg in executor.failures)
    assert all('192.0.2.123' not in msg and '2222' not in msg for msg in executor.failures)
    assert 'unit-password' not in repr(cfg)


def test_refuses_missing_all_remote_channels():
    with pytest.raises(remote.RemoteError, match='refusing local training'):
        remote.RemoteExecutor(remote.RemoteConfig()).connect()


def test_run_masks_success_output_and_failure(monkeypatch):
    executor = remote.RemoteExecutor(remote.RemoteConfig(host='private-unit-host', password='unit-password'))
    executor.transport = 'ssh-direct'
    monkeypatch.setattr(executor, '_run_ssh', lambda *a: remote.RemoteResult(0, 'unit-password', 'private-unit-host'))
    result = executor.run('irrelevant')
    assert result.stdout == result.stderr == '[REDACTED]'
    monkeypatch.setattr(executor, '_run_ssh', lambda *a: remote.RemoteResult(2, '', 'unit-password'))
    with pytest.raises(remote.RemoteError) as error:
        executor.run('irrelevant')
    assert 'unit-password' not in str(error.value)


def test_jupyter_terminal_protocol_ignores_echo_and_cleans_up(monkeypatch):
    executor = remote.RemoteExecutor(remote.RemoteConfig())
    executor.transport = 'jupyter-https'
    executor._api_base = 'https://unit.example/jupyter/'
    executor._ws_base = 'wss://unit.example/jupyter/'
    executor._jupyter_origin = 'https://unit.example'
    executor._http = SimpleNamespace(cookies=[])
    marker = 'CASMI_fixed'
    packets = [json.dumps(['stdout', "echo printf '\\nCASMI_fixed_BEGIN\\n'; command\r\n"]),
               json.dumps(['stdout', marker + '_BEGIN\r\nhello\r\n' + marker + '_END:0\r\n'])]
    ws = Mock()
    ws.recv.side_effect = packets
    websocket = SimpleNamespace(create_connection=Mock(return_value=ws),
                                WebSocketTimeoutException=TimeoutError)
    monkeypatch.setitem(sys.modules, 'websocket', websocket)
    monkeypatch.setattr(remote.uuid, 'uuid4', lambda: SimpleNamespace(hex='fixed'))
    request = Mock(return_value=SimpleNamespace(json=lambda: {'name': '17'}))
    monkeypatch.setattr(executor, '_request', request)
    assert executor.run('echo hello').stdout == 'hello'
    assert request.call_args.args == ('DELETE', 'api/terminals/17')
    assert websocket.create_connection.call_args.kwargs['origin'] == 'https://unit.example'
    ws.close.assert_called_once()


def test_staged_blob_scanning_instead_of_working_tree(monkeypatch, tmp_path):
    # A staged credential remains unsafe even when the working copy was corrected.
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    fixture = tmp_path / 'report.md'
    fixture.write_text('synthetic-autodl-password')
    subprocess.run(['git', 'add', 'report.md'], cwd=tmp_path, check=True)
    fixture.write_text('[REDACTED]')
    monkeypatch.setenv('AUTODL_SSH_PASSWORD', 'synthetic-autodl-password')
    with pytest.raises(RuntimeError, match='credential/connection'):
        runtime.assert_git_payload_safe(tmp_path)


@pytest.mark.parametrize('key', ['AUTODL_SSH_PASSWORD', 'AUTODL_SSH_HOST', 'AUTODL_JUPYTER_URL', 'KAGGLE_API_TOKEN'])
def test_all_required_values_masked(monkeypatch, key):
    monkeypatch.setenv(key, 'unique-secret-value')
    assert runtime.redact_sensitive('prefix unique-secret-value suffix') == 'prefix [REDACTED] suffix'


def test_url_components_and_logging_exception_masked(monkeypatch):
    monkeypatch.setenv('AUTODL_JUPYTER_URL', 'https://private-unit.example/jupyter/lab?token=synthetic-token')
    assert 'private-unit.example' not in runtime.redact_sensitive('https://private-unit.example/jupyter/api/status')
    assert 'synthetic-token' not in runtime.redact_sensitive('token synthetic-token')
    try:
        raise ValueError('synthetic-token')
    except ValueError:
        record = logging.LogRecord('test', logging.ERROR, __file__, 1, 'failed %s', ('synthetic-token',), sys.exc_info())
    assert runtime.SensitiveLogFilter().filter(record)
    assert record.exc_info is None
    assert 'synthetic-token' not in record.getMessage() + record.exc_text


def test_jupyter_upload_chunks_via_rest_and_atomically_renames(monkeypatch, tmp_path):
    fixture = tmp_path / 'upload.bin'
    fixture.write_bytes(b'abcdefghij')
    executor = remote.RemoteExecutor(remote.RemoteConfig())
    executor.transport = 'jupyter-https'
    request, run = Mock(), Mock()
    monkeypatch.setattr(executor, '_request', request)
    monkeypatch.setattr(executor, 'run', run)
    executor.upload(fixture, '/root/autodl-tmp/upload.bin', chunk_bytes=4)
    models = [call.kwargs['json'] for call in request.call_args_list]
    assert [model['chunk'] for model in models] == [1, 2, 3, -1]
    assert all(call.args[0] == 'PUT' and call.args[1].startswith('api/contents/autodl-tmp/casmi26-transfer-') and call.args[1].endswith('/payload')
               for call in request.call_args_list)
    assert b''.join(remote.base64.b64decode(model['content']) for model in models) == fixture.read_bytes()
    assert run.call_count == 3
    assert run.call_args_list[0].args[0].startswith('test -d /root/autodl-tmp && (umask 077; mkdir -- ')
    assert '&& mv -- ' in run.call_args_list[1].args[0]
    assert run.call_args.args[0].startswith('rm -f -- ')


def test_jupyter_upload_empty_file_and_outside_root(monkeypatch, tmp_path):
    fixture = tmp_path / 'empty.bin'
    fixture.touch()
    executor = remote.RemoteExecutor(remote.RemoteConfig())
    executor.transport = 'jupyter-https'
    request = Mock()
    monkeypatch.setattr(executor, '_request', request)
    monkeypatch.setattr(executor, 'run', Mock())
    executor.upload(fixture, '/root/autodl-tmp/empty.bin')
    assert [call.kwargs['json']['chunk'] for call in request.call_args_list] == [1, -1]
    with pytest.raises(remote.RemoteError, match='outside Jupyter'):
        executor.upload(fixture, '/etc/not-under-notebook-root')
    with pytest.raises(remote.RemoteError, match='normalized'):
        executor._contents_path('/root/../etc/escape')


def test_background_job_records_exit_status_and_uses_persistent_caches(monkeypatch, tmp_path):
    executor = remote.RemoteExecutor(remote.RemoteConfig())
    run = Mock()
    monkeypatch.setattr(executor, 'run', run)
    executor.start_job('false', log_path='/root/autodl-tmp/log', pid_path='/root/autodl-tmp/pid')
    command = run.call_args.args[0]
    parts = remote.shlex.split(command)
    assert parts[:3] == ['nohup', 'bash', '-c']
    script = parts[3]
    assert 'PIP_CACHE_DIR=/root/autodl-tmp/.cache/' in script
    assert 'PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple' in script
    # Execute only the status wrapper locally; never execute the AutoDL setup.
    wrapper = script[script.index('( false )'):]
    exit_path = tmp_path / 'pid.exit'
    wrapper = wrapper.replace('/root/autodl-tmp/pid.exit', remote.shlex.quote(str(exit_path)))
    result = subprocess.run(['bash', '-c', wrapper])
    assert result.returncode == 1
    assert exit_path.read_text() == '1\n'


def test_hidden_jupyter_destination_only_uses_visible_rest_path(monkeypatch, tmp_path):
    fixture = tmp_path / 'bootstrap.py'
    fixture.write_text('print(1)')
    executor = remote.RemoteExecutor(remote.RemoteConfig())
    executor.transport = 'jupyter-https'
    request, run = Mock(), Mock()
    monkeypatch.setattr(executor, '_request', request)
    monkeypatch.setattr(executor, 'run', run)
    executor.upload(fixture, '/root/autodl-tmp/casmi26/.runtime/bootstrap.py')
    assert all('/.runtime/' not in call.args[1] for call in request.call_args_list)
    assert '/root/autodl-tmp/casmi26/.runtime/bootstrap.py' in run.call_args_list[1].args[0]
    assert 'chmod 600' in run.call_args_list[1].args[0]


def test_direct_request_failure_is_sanitized_without_exception_chaining():
    executor = remote.RemoteExecutor(remote.RemoteConfig(jupyter_url='https://private-unit.example/jupyter/lab?token=secret-token'))
    executor._api_base = 'https://private-unit.example/jupyter/'
    executor._http = SimpleNamespace(cookies=[], request=Mock(side_effect=RuntimeError(
        '400 for https://private-unit.example/jupyter/api/contents?token=secret-token')))
    with pytest.raises(remote.RemoteError) as error:
        executor._request('PUT', 'api/contents/x')
    assert 'private-unit.example' not in str(error.value)
    assert 'secret-token' not in str(error.value)
    assert error.value.__suppress_context__


def test_deleted_working_data_file_still_rejected_from_index(tmp_path):
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    fixture = tmp_path / 'small.parquet'
    fixture.write_text('small staged data')
    subprocess.run(['git', 'add', 'small.parquet'], cwd=tmp_path, check=True)
    fixture.unlink()
    with pytest.raises(RuntimeError, match='data/weight'):
        runtime.assert_git_payload_safe(tmp_path)


def _shutdown_fixture(monkeypatch, *, identity=True, dispatch=None, states=None):
    executor = remote.RemoteExecutor(remote.RemoteConfig(jupyter_url='https://unit.example/jupyter/lab'))
    if dispatch is None:
        dispatch = remote.RemoteResult(0, '')
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        if command.startswith('python -c '):
            return remote.RemoteResult(0, json.dumps(dict(autodl_marker=identity, persistent_directory=True)))
        if isinstance(dispatch, Exception):
            raise dispatch
        return dispatch
    monkeypatch.setattr(executor, 'run', run)
    monkeypatch.setattr(executor, 'close', Mock())
    probe = Mock(side_effect=states) if states else Mock(return_value={'ssh': 'unavailable', 'jupyter': 'unavailable'})
    monkeypatch.setattr(executor, '_probe_availability', probe)
    return executor, calls, probe


def test_shutdown_requires_explicit_authorization_and_identified_remote(monkeypatch):
    executor, calls, probe = _shutdown_fixture(monkeypatch, identity=False)
    with pytest.raises(remote.RemoteError, match='authorization'):
        executor.shutdown_and_verify(authorized=False)
    assert not calls
    with pytest.raises(remote.RemoteError, match='identified AutoDL'):
        executor.shutdown_and_verify(authorized=True)
    assert len(calls) == 1
    probe.assert_not_called()


def test_shutdown_verification_requires_three_consecutive_all_channel_losses(monkeypatch):
    down = {'ssh': 'unavailable', 'jupyter': 'unavailable'}
    up = {'ssh': 'unavailable', 'jupyter': 'reachable'}
    executor, calls, probe = _shutdown_fixture(monkeypatch, states=[down, up, down, down, down])
    report = executor.shutdown_and_verify(authorized=True, timeout=1, interval=0.001)
    assert calls[-1] == '/usr/bin/shutdown -h now'
    assert report['shutdown_acknowledged']
    assert report['autodl_shutdown_verified']
    assert len(report['probes']) == probe.call_count == 5
    assert report['verification_completed_at']
    assert 'billing' in report['limitation']


def test_shutdown_can_disconnect_before_acknowledgement(monkeypatch):
    executor, calls, probe = _shutdown_fixture(monkeypatch, dispatch=remote.RemoteError('terminal disconnected'))
    report = executor.shutdown_and_verify(authorized=True, timeout=1, interval=0.001)
    assert not report['shutdown_acknowledged']
    assert report['autodl_shutdown_verified']
    assert 'shutdown_dispatch_error' in report
    assert calls.count('/usr/bin/shutdown -h now') == 1


@pytest.mark.parametrize('disconnect_at_dispatch', [False, True])
def test_shutdown_preflight_retries_fresh_transport_and_power_dispatches_once(monkeypatch, disconnect_at_dispatch):
    config = remote.RemoteConfig(host='private-unit-host', password='unit-password',
        jupyter_url='https://unit.example/jupyter/lab?token=unit-token')
    executor = remote.RemoteExecutor(config)
    executor.transport = 'jupyter-https'
    old_connection = Mock()
    executor._http = old_connection
    connect = Mock(side_effect=[OSError('private-unit-host unit-token <html>unknown-cookie</html>'), None])
    ssh = Mock(side_effect=AssertionError('A selected Jupyter transport must stay selected'))
    monkeypatch.setattr(executor, '_connect_jupyter', connect)
    monkeypatch.setattr(executor, '_connect_ssh', ssh)
    calls = []
    def run_jupyter(command, timeout, max_output_bytes):
        calls.append(command)
        if command.startswith('python -c '):
            assert timeout == 15 and max_output_bytes == 4096
            if len(calls) == 1:
                raise remote.RemoteError('unit-password unit-token Handshake status 404 <html>unknown-cookie</html>')
            return remote.RemoteResult(0, json.dumps({'autodl_marker': True, 'persistent_directory': True}))
        assert command == '/usr/bin/shutdown -h now'
        if disconnect_at_dispatch:
            raise remote.RemoteError('terminal disconnected')
        return remote.RemoteResult(0, '')
    monkeypatch.setattr(executor, '_run_jupyter', run_jupyter)
    probe = Mock(return_value={'ssh': 'unavailable', 'jupyter': 'unavailable'})
    monkeypatch.setattr(executor, '_probe_availability', probe)
    sleep = Mock()
    monkeypatch.setattr(remote.time, 'sleep', sleep)
    report = executor.shutdown_and_verify(authorized=True, timeout=1, interval=.001)
    assert report['preflight_attempts'] == 3
    assert report['preflight_retry_journal'] == [
        {'attempt': 1, 'operation': 'shutdown_preflight', 'error_class': 'RemoteError'},
        {'attempt': 2, 'operation': 'shutdown_preflight', 'error_class': 'RemoteError'}]
    assert [call.args[0] for call in sleep.call_args_list[:2]] == [1, 2]
    assert calls.count('/usr/bin/shutdown -h now') == 1
    assert sum(command.startswith('python -c ') for command in calls) == 2
    assert connect.call_count == 2
    old_connection.close.assert_called_once()
    ssh.assert_not_called()
    assert executor.config is config
    assert report['autodl_shutdown_verified']
    assert report['shutdown_acknowledged'] is not disconnect_at_dispatch
    for forbidden in ('unit-password', 'unit-token', 'private-unit-host', 'unknown-cookie', '<html>'):
        assert forbidden not in json.dumps(report)


def test_shutdown_persistent_preflight_failure_exhausts_five_reads_without_power(monkeypatch):
    executor = remote.RemoteExecutor(remote.RemoteConfig(jupyter_url='https://unit.example/jupyter/lab'))
    executor.transport = 'jupyter-https'
    run = Mock(side_effect=remote.RemoteError('unknown-secret Handshake status 404 <html>private</html>'))
    connect = Mock(side_effect=OSError('unknown-secret 192.0.2.123'))
    probe, sleep = Mock(), Mock()
    monkeypatch.setattr(executor, '_run_jupyter', run)
    monkeypatch.setattr(executor, '_connect_jupyter', connect)
    monkeypatch.setattr(executor, '_probe_availability', probe)
    monkeypatch.setattr(remote.time, 'sleep', sleep)
    with pytest.raises(remote.RemoteError, match='preflight unavailable after 5 attempts') as error:
        executor.shutdown_and_verify(authorized=True)
    assert [call.args[0] for call in sleep.call_args_list] == [1, 2, 4, 8]
    assert run.call_count == 1 and connect.call_count == 4
    assert all(call.args[0].startswith('python -c ') for call in run.call_args_list)
    assert executor.transport is None
    probe.assert_not_called()
    assert str(error.value) == 'Shutdown preflight unavailable after 5 attempts (RemoteError)'
    assert error.value.__suppress_context__


@pytest.mark.parametrize('document', ['invalid-json-private-value', '[]',
    '{"autodl_marker": false, "persistent_directory": true}',
    '{"autodl_marker": true, "persistent_directory": false}',
    '{"autodl_marker": 1, "persistent_directory": true}'])
def test_shutdown_invalid_or_wrong_identity_fails_without_retry_or_power(monkeypatch, document):
    executor = remote.RemoteExecutor(remote.RemoteConfig(jupyter_url='https://unit.example/jupyter/lab'))
    run = Mock(return_value=remote.RemoteResult(0, document))
    close, sleep, probe = Mock(), Mock(), Mock()
    monkeypatch.setattr(executor, 'run', run)
    monkeypatch.setattr(executor, 'close', close)
    monkeypatch.setattr(executor, '_probe_availability', probe)
    monkeypatch.setattr(remote.time, 'sleep', sleep)
    with pytest.raises(remote.RemoteError) as error:
        executor.shutdown_and_verify(authorized=True)
    assert run.call_count == 1 and run.call_args.args[0].startswith('python -c ')
    close.assert_not_called()
    sleep.assert_not_called()
    probe.assert_not_called()
    assert 'invalid-json-private-value' not in str(error.value)


def test_nonzero_shutdown_never_marks_verified(monkeypatch):
    executor, _, _ = _shutdown_fixture(monkeypatch, dispatch=remote.RemoteResult(1, '', 'permission denied'))
    report = executor.shutdown_and_verify(authorized=True, timeout=1, interval=0.001)
    assert not report['autodl_shutdown_verified']
    assert report['shutdown_error'] == 'permission denied'


def test_unknown_channel_or_auth_failure_prevents_shutdown_verification(monkeypatch):
    executor, _, _ = _shutdown_fixture(monkeypatch)
    monkeypatch.setattr(executor, '_probe_availability', lambda **kw: {'ssh': 'unavailable', 'jupyter': 'unknown'})
    report = executor.shutdown_and_verify(authorized=True, timeout=0.004, interval=0.001)
    assert not report['autodl_shutdown_verified']


@pytest.mark.parametrize('status,document,expected', [
    (200, {'kernels': 0, 'connections': 0}, 'reachable'),
    (200, {'login_page': True}, 'unknown'),
    (403, {}, 'unknown'), (302, {}, 'unknown'), (503, {}, 'unavailable'),
])
def test_fresh_jupyter_shutdown_probe_distinguishes_auth_from_unavailability(monkeypatch, status, document, expected):
    executor = remote.RemoteExecutor(remote.RemoteConfig(jupyter_url='https://unit.example/jupyter/lab'))
    response = SimpleNamespace(status_code=status, json=lambda: document)
    session = Mock()
    session.get.return_value = response
    manager = Mock()
    manager.__enter__ = Mock(return_value=session)
    manager.__exit__ = Mock(return_value=None)
    monkeypatch.setitem(sys.modules, 'requests', SimpleNamespace(Session=lambda: manager))
    states = executor._probe_availability(timeout=0.05)
    assert states == {'ssh': 'not_configured', 'jupyter': expected}
    assert session.get.call_args.kwargs['allow_redirects'] is False


def test_jupyter_parent_stays_alive_until_delete_preventing_numeric_name_reuse(monkeypatch):
    """A second client may allocate between WebSocket close and REST DELETE."""
    executor = remote.RemoteExecutor(remote.RemoteConfig())
    executor.transport = 'jupyter-https'
    executor._api_base = 'https://unit.example/jupyter/'
    executor._ws_base = 'wss://unit.example/jupyter/'
    executor._jupyter_origin = 'https://unit.example'
    executor._http = SimpleNamespace(cookies=[])
    active, allocated, deleted = set(), [], []
    pending_second = []
    sent = []
    def allocate():
        name = str(next(number for number in range(1, 100) if str(number) not in active))
        active.add(name)
        allocated.append(name)
        return name
    def request(method, suffix, **kwargs):
        if method == 'POST':
            name = allocate()
            return SimpleNamespace(json=lambda: {'name': name})
        assert method == 'DELETE'
        name = suffix.rsplit('/', 1)[-1]
        deleted.append(name)
        active.discard(name)
    class Socket:
        def __init__(self, name):
            self.name, self.marker = name, None
        def send(self, packet):
            command = json.loads(packet)[1]
            sent.append(command)
            self.marker = remote.re.search(r'(CASMI_[0-9a-f]+)_BEGIN', command).group(1)
            # Model Jupyter's automatic numeric-name reclamation if the
            # interactive shell exits before the client's explicit cleanup.
            if remote.re.search(r';\s*exit\s*\n?$', command):
                active.remove(self.name)
        def settimeout(self, timeout):
            pass
        def recv(self):
            return json.dumps(['stdout', self.marker + '_BEGIN\r\nresult\r\n' + self.marker + '_END:0\r\n'])
        def close(self):
            # Concurrent client has POSTed but has not opened its WebSocket
            # yet. The first client's forthcoming DELETE must not remove it.
            pending_second.append(allocate())
    def connect(url, **kwargs):
        name = url.rsplit('/', 1)[-1]
        if name not in active:
            raise RuntimeError('Handshake status 404: terminal was deleted')
        return Socket(name)
    monkeypatch.setattr(executor, '_request', request)
    monkeypatch.setitem(sys.modules, 'websocket', SimpleNamespace(
        create_connection=connect, WebSocketTimeoutException=TimeoutError))
    assert executor.run('exit 0').stdout == 'result'
    assert not remote.re.search(r';\s*exit\s*\n?$', sent[0])
    assert allocated == ['1', '2'] and deleted == ['1']
    assert pending_second[0] in active
    # The second client's handshake remains valid after the first cleanup.
    connect('wss://unit.example/jupyter/terminals/websocket/' + pending_second[0])


def test_jupyter_websocket_close_error_cannot_skip_own_terminal_delete(monkeypatch):
    executor = remote.RemoteExecutor(remote.RemoteConfig())
    executor.transport = 'jupyter-https'
    executor._api_base = 'https://unit.example/jupyter/'
    executor._ws_base = 'wss://unit.example/jupyter/'
    executor._jupyter_origin = 'https://unit.example'
    executor._http = SimpleNamespace(cookies=[])
    monkeypatch.setattr(remote.uuid, 'uuid4', lambda: SimpleNamespace(hex='fixed'))
    ws = Mock()
    ws.recv.return_value = json.dumps(['stdout', 'CASMI_fixed_BEGIN\r\nresult\r\nCASMI_fixed_END:0\r\n'])
    ws.close.side_effect = OSError('already disconnected')
    request = Mock(return_value=SimpleNamespace(json=lambda: {'name': '17'}))
    monkeypatch.setattr(executor, '_request', request)
    monkeypatch.setitem(sys.modules, 'websocket', SimpleNamespace(
        create_connection=Mock(return_value=ws), WebSocketTimeoutException=TimeoutError))
    assert executor.run('true').stdout == 'result'
    assert request.call_args.args == ('DELETE', 'api/terminals/17')
