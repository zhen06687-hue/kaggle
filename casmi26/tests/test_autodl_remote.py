"""Transport contract checks without connecting to or modifying a real host."""
import base64
import hashlib
import json
import os
import socket
import subprocess
import time
from types import SimpleNamespace
from urllib.parse import unquote

import pytest

from src.utils.autodl_remote import (
    AutoDLRemote, BackgroundJob, CommandResult, RemoteConfig, RemoteError, _connect_tunnel,
    jupyter_endpoint,
)


@pytest.mark.parametrize("url,base", [
    ("https://fixture.invalid:8443/jupyter/lab?token=example", "/jupyter/"),
    ("https://fixture.invalid/lab", "/"),
    ("https://fixture.invalid/prefix/tree/folder", "/prefix/"),
    ("https://fixture.invalid/jupyter/", "/jupyter/"),
])
def test_jupyter_base_url(url, base):
    origin, actual, token = jupyter_endpoint(url)
    assert origin.startswith("https://fixture.invalid")
    assert actual == base


@pytest.mark.parametrize("url", ["http://fixture.invalid/lab", "https://user:pass@fixture.invalid/lab", "invalid"])
def test_jupyter_requires_verified_https_without_userinfo(url):
    with pytest.raises(RemoteError):
        jupyter_endpoint(url)


def test_credentials_never_appear_in_config_repr(monkeypatch):
    monkeypatch.setenv("AUTODL_SSH_PASSWORD", "fixture-password")
    monkeypatch.setenv("AUTODL_SSH_HOST", "fixture.invalid")
    config = RemoteConfig.from_env()
    assert config.password == "fixture-password"
    assert "fixture" not in repr(config)


def test_channel_precedence_and_sanitized_failure(monkeypatch):
    monkeypatch.setenv("AUTODL_SSH_HOST", "fixture.invalid")
    monkeypatch.setenv("AUTODL_SSH_PASSWORD", "fixture-password")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid")
    calls = []
    def ssh(self, mode):
        calls.append(mode)
        raise OSError("fixture.invalid fixture-password")
    def jupyter(self):
        calls.append("jupyter")
    monkeypatch.setattr(AutoDLRemote, "_open_ssh", ssh)
    monkeypatch.setattr(AutoDLRemote, "_open_jupyter", jupyter)
    config = RemoteConfig.from_env()
    config.jupyter_url = "https://fixture-jupyter.invalid/jupyter/lab"
    remote = AutoDLRemote.connect(config)
    assert calls == ["ssh", "ssh-connect", "jupyter"]
    assert remote.backend == "jupyter"
    assert "fixture-password" not in str(remote.attempts)
    assert "fixture.invalid" not in str(remote.attempts)


def test_all_channels_fail_without_local_execution(monkeypatch):
    monkeypatch.setattr(AutoDLRemote, "_open_jupyter", lambda self: (_ for _ in ()).throw(OSError("offline")))
    with pytest.raises(RemoteError, match="No AutoDL channel"):
        AutoDLRemote.connect(RemoteConfig(jupyter_url="https://fixture.invalid/lab"))


def test_untrusted_proxy_exception_text_is_never_logged(monkeypatch):
    def fail(self):
        raise OSError("https://user:unconfigured-proxy-password@proxy.invalid path?token=unconfigured-token")
    monkeypatch.setattr(AutoDLRemote, "_open_jupyter", fail)
    with pytest.raises(RemoteError) as error:
        AutoDLRemote.connect(RemoteConfig(jupyter_url="https://fixture.invalid/lab"))
    assert "OSError" in str(error.value)
    assert "unconfigured" not in str(error.value)


def test_connect_preserves_ssh_banner_and_proxy_auth(monkeypatch):
    class Sock:
        def __init__(self):
            self.data = bytearray(b"HTTP/1.1 200 Connection established\r\n\r\nSSH-2.0-fixture\n")
            self.sent = b""
        def sendall(self, value): self.sent += value
        def recv(self, length):
            value = self.data[:length]
            del self.data[:length]
            return bytes(value)
        def close(self): pass
    sock = Sock()
    monkeypatch.setattr(socket, "create_connection", lambda *args: sock)
    assert _connect_tunnel("fixture.invalid", 4321, "http://user:pass@proxy.invalid:8080", 1) is sock
    assert sock.recv(100).startswith(b"SSH-2.0")
    assert b"CONNECT fixture.invalid:4321 HTTP/1.1" in sock.sent
    assert b"Proxy-Authorization: Basic dXNlcjpwYXNz" in sock.sent


def test_connect_refusal_does_not_expose_raw_proxy_response(monkeypatch):
    class Sock:
        data = bytearray(b"HTTP/1.1 403 fixture-secret\r\n\r\n")
        closed = False
        def sendall(self, value): pass
        def recv(self, length):
            value = self.data[:length]
            del self.data[:length]
            return bytes(value)
        def close(self): self.closed = True
    sock = Sock()
    monkeypatch.setattr(socket, "create_connection", lambda *args: sock)
    with pytest.raises(RemoteError, match="HTTP 403") as error:
        _connect_tunnel("fixture.invalid", 4321, "http://proxy.invalid", 1)
    assert "fixture-secret" not in str(error.value)
    assert sock.closed


def test_explicit_ssh_pin_cannot_be_bypassed_by_known_hosts(monkeypatch):
    import paramiko
    class Client:
        closed = False
        loaded = False
        def load_system_host_keys(self): self.loaded = True
        def set_missing_host_key_policy(self, policy): self.policy = policy
        def connect(self, **kwargs): pass
        def get_transport(self):
            return SimpleNamespace(get_remote_server_key=lambda: SimpleNamespace(asbytes=lambda: b"actual-key"))
        def close(self): self.closed = True
    client = Client()
    monkeypatch.setattr(paramiko, "SSHClient", lambda: client)
    remote = AutoDLRemote(RemoteConfig(host="fixture.invalid", password="fixture-password", host_key_sha256="SHA256:wrong"))
    with pytest.raises(RemoteError, match="fingerprint mismatch"):
        remote._open_ssh("ssh")
    assert not client.loaded
    assert client.closed


class LocalTerminal:
    """Exercise the actual wrapper and wire format on harmless local fixtures."""
    def send(self, payload):
        packet = json.loads(payload)
        assert packet[0] == "stdin"
        result = subprocess.run(packet[1], shell=True, capture_output=True, text=True, timeout=5)
        self.output = json.dumps(["stdout", result.stdout])
        assert not result.stderr
    def recv(self): return self.output
    def settimeout(self, value): pass


def test_terminal_binary_safe_command_protocol_and_redaction(monkeypatch):
    monkeypatch.setenv("AUTODL_SSH_PASSWORD", "fixture-password")
    remote = AutoDLRemote(RemoteConfig())
    remote.backend = "jupyter"
    remote.ws = LocalTerminal()
    result = remote.run("printf 'fixture-password\\n'; printf 'diagnostic' >&2; exit 7")
    assert result.returncode == 7
    assert result.stdout == "[REDACTED]\n"
    assert result.stderr == "diagnostic"
    with pytest.raises(RemoteError, match="exited 7"):
        result.check()


def test_terminal_timeout_kills_process_group_and_returns_status():
    remote = AutoDLRemote(RemoteConfig())
    remote.backend = "jupyter"
    remote.ws = LocalTerminal()
    result = remote.run("sleep 5", timeout=.05)
    assert result.returncode != 0
    assert "timed out" in result.stderr


def test_terminal_rejects_oversized_command_and_output():
    remote = AutoDLRemote(RemoteConfig())
    remote.backend = "jupyter"
    remote.ws = LocalTerminal()
    with pytest.raises(RemoteError, match="too long"):
        remote.run("echo " + "x" * 5000)
    with pytest.raises(RemoteError, match="output exceeded"):
        remote.run("printf 123456789", max_output_bytes=5)


def test_background_job_persists_log_and_terminal_exit_status(tmp_path):
    remote = AutoDLRemote(RemoteConfig())
    remote.backend = "jupyter"
    remote.ws = LocalTerminal()
    job = remote.start_background("printf training-fixture; exit 6", workdir=str(tmp_path),
                                  log_path=str(tmp_path / "job.log"), status_path=str(tmp_path / "job.json"))
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        state = remote.poll_background(job)
        if state["state"] == "complete":
            break
        time.sleep(.02)
    assert state["state"] == "complete"
    assert state["returncode"] == 6
    assert (tmp_path / "job.log").read_text() == "training-fixture"


@pytest.mark.parametrize("pid,starttime", [(2147483647, "0"), (os.getpid(), "wrong-identity")])
def test_background_monitor_detects_dead_runner_and_reused_pid(tmp_path, pid, starttime):
    remote = AutoDLRemote(RemoteConfig())
    remote.backend = "jupyter"
    remote.ws = LocalTerminal()
    status = tmp_path / "job.json"
    status.write_text(json.dumps({"state": "running", "pid": pid, "process_starttime": starttime}))
    job = BackgroundJob(pid, str(status), str(tmp_path / "job.log"))
    assert remote.poll_background(job)["state"] == "lost"


def test_jupyter_landing_cookie_then_json_validation(monkeypatch):
    import requests
    calls = []
    class Response:
        status_code = 200
        def json(self): return {"kernels": 0}
    class Session:
        headers = {}
        cookies = {}
        def get(self, url, **kwargs):
            calls.append("landing")
            return Response()
        def request(self, method, url, **kwargs):
            calls.append("status")
            assert url == "https://fixture.invalid/jupyter/api/status"
            return Response()
    monkeypatch.setattr(requests, "Session", Session)
    remote = AutoDLRemote(RemoteConfig(jupyter_url="https://fixture.invalid/jupyter/lab"))
    remote._open_jupyter()
    assert calls == ["landing", "status"]


def test_html_status_cannot_be_mistaken_for_authenticated_server(monkeypatch):
    import requests
    class Response:
        status_code = 200
        def json(self): raise ValueError("html")
    class Session:
        headers = {}
        cookies = {}
        def get(self, *args, **kwargs): return Response()
        def request(self, *args, **kwargs): return Response()
    monkeypatch.setattr(requests, "Session", Session)
    remote = AutoDLRemote(RemoteConfig(jupyter_url="https://fixture.invalid/jupyter/lab"))
    with pytest.raises(RemoteError, match="did not return JSON"):
        remote._open_jupyter()


def test_transfer_rejects_invalid_chunk_size(tmp_path):
    remote = AutoDLRemote(RemoteConfig())
    with pytest.raises(ValueError): remote.upload(tmp_path / "x", "/tmp/x", chunk_bytes=0)
    with pytest.raises(ValueError): remote.download("/tmp/x", tmp_path / "x", chunk_bytes=-1)


def test_jupyter_transfer_paths_are_relative_to_root_not_filesystem():
    remote = AutoDLRemote(RemoteConfig(jupyter_root="/root"))
    assert remote._api_file_path("/root/autodl-tmp/a b.bin") == "autodl-tmp/a%20b.bin"
    with pytest.raises(RemoteError, match="outside Jupyter"):
        remote._api_file_path("/root/../etc/passwd")
    with pytest.raises(RemoteError, match="absolute"):
        remote._api_file_path("relative.txt")


@pytest.mark.parametrize("payload", [b"", bytes(range(256)) * 3])
def test_chunked_upload_is_lossless_and_atomic(tmp_path, payload):
    from pathlib import Path
    local = tmp_path / "input.bin"
    local.write_bytes(payload)
    remote_root = tmp_path / "remote"
    remote_root.mkdir()
    target = remote_root / "quoted ' name.bin"
    remote = AutoDLRemote(RemoteConfig(jupyter_root=str(remote_root)))
    remote.backend = "jupyter"
    remote.ws = LocalTerminal()
    calls = []
    def api(method, path, **kwargs):
        assert path.startswith("contents/")
        destination = remote_root / unquote(path[len("contents/"):])
        calls.append(method)
        if method == "PUT":
            destination.write_bytes(base64.b64decode(kwargs["json"]["content"]))
        elif method == "DELETE":
            destination.unlink()
    remote._api = api
    remote.upload(local, str(target), chunk_bytes=71)
    assert target.read_bytes() == payload
    assert list(remote_root.iterdir()) == [target]
    assert calls.count("PUT") == calls.count("DELETE")


def test_upload_rejects_manifest_hash_before_mutation(tmp_path):
    local = tmp_path / "input.bin"
    local.write_bytes(b"fixture")
    remote = AutoDLRemote(RemoteConfig())
    with pytest.raises(RemoteError, match="does not match manifest"):
        remote.upload(local, "/root/autodl-tmp/target.bin", expected_sha256="0" * 64)


@pytest.mark.parametrize("content_type,payload,valid", [
    ("application/octet-stream", b"fixture-bytes", True),
    ("application/octet-stream", b"corrupted-bytes", False),
    ("text/html; charset=utf-8", b"<html>login</html>", False),
])
def test_streaming_download_checks_hash_and_rejects_login(tmp_path, content_type, payload, valid):
    class Response:
        status_code = 200
        headers = {"Content-Type": content_type}
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def iter_content(self, chunk_size):
            for offset in range(0, len(payload), chunk_size):
                yield payload[offset:offset + chunk_size]
    class Session:
        def get(self, url, **kwargs):
            assert url == "https://fixture.invalid/jupyter/files/autodl-tmp/file.bin"
            return Response()
    remote = AutoDLRemote(RemoteConfig(jupyter_root="/root"))
    remote.backend = "jupyter"
    remote.origin, remote.base = "https://fixture.invalid", "/jupyter/"
    remote.http = Session()
    target = tmp_path / "file.bin"
    target.write_bytes(b"preserve-existing")
    digest = hashlib.sha256(b"fixture-bytes").hexdigest()
    if valid:
        remote.download("/root/autodl-tmp/file.bin", target, chunk_bytes=3, expected_sha256=digest)
        assert target.read_bytes() == payload
    else:
        with pytest.raises(RemoteError):
            remote.download("/root/autodl-tmp/file.bin", target, chunk_bytes=3, expected_sha256=digest)
        assert target.read_bytes() == b"preserve-existing"
        assert list(tmp_path.iterdir()) == [target]
