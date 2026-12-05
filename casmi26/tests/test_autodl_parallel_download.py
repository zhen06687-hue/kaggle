"""Bounded parallel download tests using fake HTTP; no network or credentials."""
import copy
import hashlib
import json
from pathlib import Path
import re
import threading
import time
from types import SimpleNamespace

import pytest

from src.utils import autodl_parallel_download as parallel
from src.utils.autodl_remote import RemoteConfig, RemoteError, RemoteExecutor


DATA = b"0123456789abcdefghijklmnopqrstuvwxyz"
REMOTE = "/root/autodl-tmp/private unit.bin"


class Response:
    def __init__(self, server, start, end, *, data=None, status=206, headers=None, error=None, barrier=None, wait=None):
        self.server, self.start, self.end = server, start, end
        self.status_code = status
        self.headers = {"ETag": '"entity-v1"', "Content-Length": str(end - start + 1),
                        "Content-Range": f"bytes {start}-{end}/{len(server.data)}"}
        if headers is not None:
            self.headers.update(headers)
        self.data = server.data[start:end + 1] if data is None else data
        self.error, self.barrier, self.wait = error, barrier, wait
        self.closed = threading.Event()

    def raise_for_status(self):
        if self.status_code >= 400:
            raise OSError("private-unit.example endpoint-private-token HTTP failure")

    def iter_content(self, chunk_size):
        if self.barrier:
            self.barrier.wait(timeout=3)
        if self.wait:
            self.wait.set()
            self.closed.wait(timeout=3)
            raise OSError("private-unit.example cancelled HTTP stream")
        for offset in range(0, len(self.data), min(3, chunk_size)):
            if self.closed.is_set():
                raise OSError("private-unit.example closed HTTP stream")
            yield self.data[offset:offset + min(3, chunk_size)]
        if self.error:
            raise self.error

    def close(self):
        if not self.closed.is_set():
            self.closed.set()
            with self.server.lock:
                self.server.active -= 1


class Server:
    def __init__(self, data=DATA, plan=None, barrier_workers=0):
        self.data, self.plan = data, plan
        self.calls, self.sessions, self.responses = [], [], []
        self.lock = threading.Lock()
        self.active = self.max_active = self.range_count = 0
        self.barrier_workers = barrier_workers
        self.barrier = threading.Barrier(barrier_workers) if barrier_workers else None

    def new_session(self):
        session = Session(self)
        self.sessions.append(session)
        return session

    def response(self, method, url, kwargs):
        assert method == "GET" and url.endswith("/files/autodl-tmp/private%20unit.bin")
        assert kwargs["stream"] is True and kwargs["allow_redirects"] is False
        assert kwargs["headers"]["Accept-Encoding"] == "identity"
        assert kwargs["headers"]["X-XSRFToken"] == "synthetic-xsrf"
        match = re.fullmatch(r"bytes=(\d+)-(\d+)", kwargs["headers"]["Range"])
        start, end = map(int, match.groups())
        with self.lock:
            self.calls.append((start, end, copy.deepcopy(kwargs)))
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            probe = start == end == 0
            if not probe:
                self.range_count += 1
            barrier = self.barrier if not probe and self.range_count <= self.barrier_workers else None
        result = self.plan(self, start, end) if self.plan else None
        result = result or Response(self, start, end, barrier=barrier)
        self.responses.append(result)
        return result


class Session:
    def __init__(self, server):
        self.server, self.closed = server, False
        self.headers = {"Authorization": "token endpoint-private-token"}
        self.cookies = [SimpleNamespace(name="_xsrf", value="synthetic-xsrf")]
        self.auth, self.verify, self.cert = None, True, None
        self.proxies, self.trust_env = {}, True

    def request(self, method, url, **kwargs):
        return self.server.response(method, url, kwargs)

    def close(self):
        self.closed = True


def executor(server, monkeypatch):
    value = RemoteExecutor(RemoteConfig(jupyter_url="https://private-unit.example/jupyter/lab?token=endpoint-private-token"))
    value.transport, value._api_base = "jupyter-https", "https://private-unit.example/jupyter/"
    value._http = Session(server)
    monkeypatch.setattr(parallel, "_clone_http_session", lambda source: server.new_session())
    return value


def download(value, target, *, data=DATA, workers=2, segment_bytes=4, **kwargs):
    return parallel.download_stream_parallel(value, REMOTE, target,
        expected_sha256=hashlib.sha256(data).hexdigest(), expected_bytes=len(data),
        workers=workers, segment_bytes=segment_bytes, **kwargs)


def paths(target):
    return target.with_name(target.name + ".parallel.partial"), target.with_name(target.name + ".parallel.partial.json")


def test_exact_disjoint_ranges_publish_only_verified_private_file(tmp_path, monkeypatch):
    server = Server()
    value, target = executor(server, monkeypatch), tmp_path / "artifact.bin"
    report = download(value, target)
    assert target.read_bytes() == DATA and target.stat().st_mode & 0o777 == 0o600
    assert report["verified"] is True and report["bytes"] == len(DATA)
    assert report["resumed_bytes"] == 0 and report["downloaded_bytes"] == len(DATA)
    ranges = sorted((start, end) for start, end, _ in server.calls if (start, end) != (0, 0))
    assert ranges == [(i, min(i + 4, len(DATA)) - 1) for i in range(0, len(DATA), 4)]
    assert all(call[2]["headers"].get("If-Range") == '"entity-v1"' for call in server.calls[1:])
    assert server.active == 0 and all(session.closed for session in server.sessions)
    assert not value._http.closed and all(not p.exists() for p in paths(target))


@pytest.mark.parametrize("workers", [8, 16])
def test_worker_concurrency_is_real_and_bounded_without_network(tmp_path, monkeypatch, workers):
    data = bytes(range(128))
    server = Server(data, barrier_workers=workers)
    value = executor(server, monkeypatch)
    download(value, tmp_path / "artifact.bin", data=data, workers=workers, segment_bytes=4)
    assert server.max_active == workers and len(server.sessions) == workers
    assert server.active == 0 and not any(t.name.startswith("autodl-range") for t in threading.enumerate())


def interrupted(tmp_path, monkeypatch, *, keep_partial=True):
    def plan(server, start, end):
        if (start, end) == (4, 7):
            return Response(server, start, end, data=server.data[4:6], error=OSError("private-unit.example endpoint-private-token interrupted"))
    server = Server(plan=plan)
    value, target = executor(server, monkeypatch), tmp_path / "artifact.bin"
    with pytest.raises(RemoteError):
        download(value, target, workers=1, keep_partial=keep_partial)
    return server, value, target


def test_resume_rehashes_completed_segments_and_never_trusts_partial_segment(tmp_path, monkeypatch):
    server, value, target = interrupted(tmp_path, monkeypatch)
    partial, state_path = paths(target)
    state = json.loads(state_path.read_text())
    assert set(state["completed"]) == {"0"}
    assert state["completed"]["0"] == hashlib.sha256(DATA[:4]).hexdigest()
    assert partial.stat().st_size == len(DATA)
    assert all(p.stat().st_mode & 0o777 == 0o600 for p in paths(target))
    text = state_path.read_text()
    assert "private-unit.example" not in text and "endpoint-private-token" not in text and REMOTE not in text
    # Junk in an unverified segment must be overwritten, never counted as done.
    with partial.open("r+b") as handle:
        handle.seek(4)
        handle.write(b"x" * 4)
    server.plan, server.calls = None, []
    report = download(value, target)
    assert report["resumed_bytes"] == 4 and target.read_bytes() == DATA
    assert (0, 3) not in [(s, e) for s, e, _ in server.calls]
    assert all(not p.exists() for p in paths(target))


@pytest.mark.parametrize("mutation", ["segment_bytes", "source_sha256", "segment_digest", "completed_index", "oversized_index", "unbound"])
def test_invalid_resume_state_or_corrupt_completed_segment_fails_before_http(tmp_path, monkeypatch, mutation):
    server, value, target = interrupted(tmp_path, monkeypatch)
    partial, state_path = paths(target)
    document = json.loads(state_path.read_text())
    if mutation == "segment_digest":
        with partial.open("r+b") as handle:
            handle.write(b"evil")
    elif mutation == "completed_index":
        document["completed"]["999"] = "0" * 64
    elif mutation == "oversized_index":
        document["completed"]["9" * 5000] = "0" * 64
    elif mutation == "unbound":
        state_path.unlink()
    else:
        document[mutation] = 2 if mutation == "segment_bytes" else "0" * 64
    if mutation != "unbound":
        state_path.write_text(json.dumps(document))
    previous = len(server.calls)
    with pytest.raises(RemoteError):
        download(value, target)
    assert len(server.calls) == previous and not target.exists()
    assert all(not p.exists() for p in paths(target))


def test_keep_partial_false_cleans_interrupted_transfer(tmp_path, monkeypatch):
    _, _, target = interrupted(tmp_path, monkeypatch, keep_partial=False)
    assert all(not p.exists() for p in paths(target))


def test_resume_false_restarts_all_ranges(tmp_path, monkeypatch):
    server, value, target = interrupted(tmp_path, monkeypatch)
    server.plan, server.calls = None, []
    report = download(value, target, resume=False)
    assert report["resumed_bytes"] == 0 and (0, 3) in [(s, e) for s, e, _ in server.calls]


@pytest.mark.parametrize("fault", ["ignored_range", "redirect", "start", "end", "total", "length", "encoding", "etag", "extra_bytes", "last_modified"])
def test_protocol_or_entity_failure_discards_every_partial(tmp_path, monkeypatch, fault):
    def plan(server, start, end):
        if (start, end) == (0, 0):
            return None
        changes = {}
        status, data = 206, None
        if fault == "ignored_range":
            status = 200
        elif fault == "redirect":
            status = 302
        elif fault in {"start", "end", "total"}:
            values = [start, end, len(DATA)]
            values[{"start": 0, "end": 1, "total": 2}[fault]] += 1
            changes["Content-Range"] = f"bytes {values[0]}-{values[1]}/{values[2]}"
        elif fault == "length":
            changes["Content-Length"] = "999"
        elif fault == "encoding":
            changes["Content-Encoding"] = "gzip"
        elif fault == "etag":
            changes["ETag"] = '"entity-v2"'
        elif fault == "last_modified":
            changes["Last-Modified"] = "Wed, 21 Oct 2015 07:28:00 GMT"
        elif fault == "extra_bytes":
            data = server.data[start:end + 1] + b"x"
        return Response(server, start, end, status=status, data=data, headers=changes)
    server = Server(plan=plan)
    value, target = executor(server, monkeypatch), tmp_path / "artifact.bin"
    target.write_bytes(b"previous complete artifact")
    with pytest.raises(RemoteError):
        download(value, target)
    assert target.read_bytes() == b"previous complete artifact"
    assert all(not p.exists() for p in paths(target))
    assert server.active == 0 and all(s.closed for s in server.sessions)


def test_last_modified_fallback_is_bound_across_all_ranges(tmp_path, monkeypatch):
    def plan(server, start, end):
        return Response(server, start, end, headers={"ETag": 'W/"weak"', "Last-Modified": "Wed, 21 Oct 2015 07:28:00 GMT"})
    server = Server(plan=plan)
    value = executor(server, monkeypatch)
    download(value, tmp_path / "artifact.bin")
    assert all(c[2]["headers"]["If-Range"] == "Wed, 21 Oct 2015 07:28:00 GMT" for c in server.calls[1:])


def test_no_resume_validator_is_rejected_before_creating_partial(tmp_path, monkeypatch):
    server = Server(plan=lambda s, a, b: Response(s, a, b, headers={"ETag": None}))
    value, target = executor(server, monkeypatch), tmp_path / "artifact.bin"
    with pytest.raises(RemoteError, match="strong ETag"):
        download(value, target)
    assert len(server.calls) == 1 and all(not p.exists() for p in paths(target))


def test_whole_file_sha_is_required_after_all_segments_complete(tmp_path, monkeypatch):
    server = Server(data=b"x" * len(DATA))
    value, target = executor(server, monkeypatch), tmp_path / "artifact.bin"
    with pytest.raises(RemoteError, match="Whole downloaded artifact"):
        download(value, target)
    assert not target.exists() and all(not p.exists() for p in paths(target))


def test_integrity_failure_cancels_blocked_peer_and_joins_workers(tmp_path, monkeypatch):
    waiting = threading.Event()
    def plan(server, start, end):
        if (start, end) == (0, 3):
            return Response(server, start, end, wait=waiting)
        if (start, end) == (4, 7):
            assert waiting.wait(timeout=2)
            return Response(server, start, end, status=200)
    server = Server(plan=plan)
    value, target = executor(server, monkeypatch), tmp_path / "artifact.bin"
    started = time.monotonic()
    with pytest.raises(RemoteError):
        download(value, target)
    assert time.monotonic() - started < 2
    assert server.active == 0 and all(r.closed.is_set() for r in server.responses)
    assert all(s.closed for s in server.sessions)
    assert not any(t.name.startswith("autodl-range") for t in threading.enumerate())
    assert all(not p.exists() for p in paths(target))


@pytest.mark.parametrize("remote", ["relative", "/etc/escape", "/root/../etc/x", "/root/x\x00y"])
def test_remote_path_escape_is_rejected_before_http_or_local_mutation(tmp_path, monkeypatch, remote):
    server = Server()
    value, target = executor(server, monkeypatch), tmp_path / "missing" / "artifact.bin"
    with pytest.raises(RemoteError):
        parallel.download_stream_parallel(value, remote, target, expected_sha256=hashlib.sha256(DATA).hexdigest(), expected_bytes=len(DATA))
    assert server.calls == [] and not target.parent.exists()


def test_symlink_and_hardlinked_partials_are_rejected_without_touching_other_file(tmp_path, monkeypatch):
    server = Server()
    value, target = executor(server, monkeypatch), tmp_path / "artifact.bin"
    other = tmp_path / "other"
    other.write_bytes(b"original")
    partial, _ = paths(target)
    partial.symlink_to(other)
    with pytest.raises(RemoteError):
        download(value, target)
    partial.unlink()
    import os
    os.link(other, partial)
    with pytest.raises(RemoteError):
        download(value, target)
    assert other.read_bytes() == b"original" and server.calls == []


def test_known_final_and_empty_artifacts_need_no_connection(tmp_path, monkeypatch):
    server = Server()
    value = executor(server, monkeypatch)
    monkeypatch.setattr(value, "connect", lambda: pytest.fail("must not connect"))
    target = tmp_path / "artifact.bin"
    target.write_bytes(DATA)
    assert download(value, target)["verified"] is True
    empty = tmp_path / "empty.bin"
    assert download(value, empty, data=b"")["verified"] is True and empty.read_bytes() == b""
    assert server.calls == []


def test_http_errors_never_echo_endpoint_token_or_untrusted_exception_text(tmp_path, monkeypatch):
    server = Server(plan=lambda s, a, b: Response(s, a, b, status=500))
    value = executor(server, monkeypatch)
    with pytest.raises(RemoteError) as caught:
        download(value, tmp_path / "artifact.bin")
    assert str(caught.value) == "Parallel streaming download failed: Server ignored the exact requested range or redirected it"
    assert all(s.closed for s in server.sessions)
    assert server.active == 0 and all(r.closed.is_set() for r in server.responses)


@pytest.mark.parametrize("options", [{"workers": 0}, {"workers": 17}, {"workers": True},
    {"segment_bytes": 0}, {"segment_bytes": 65 * 1024 * 1024}, {"expected_bytes": -1},
    {"resume": "yes"}, {"keep_partial": "yes"}, {"expected_sha256": "wrong"}])
def test_invalid_bounds_are_rejected_before_http(tmp_path, monkeypatch, options):
    server = Server()
    value = executor(server, monkeypatch)
    args = {"expected_sha256": hashlib.sha256(DATA).hexdigest(), "expected_bytes": len(DATA), **options}
    with pytest.raises(RemoteError):
        parallel.download_stream_parallel(value, REMOTE, tmp_path / "artifact.bin", **args)
    assert server.calls == []


def test_session_clone_preserves_auth_tls_and_isolates_mutable_headers_cookies():
    requests = pytest.importorskip("requests")
    source = requests.Session()
    source.headers["Authorization"] = "token synthetic-auth"
    source.cookies.set("_xsrf", "original")
    source.verify, source.cert, source.proxies, source.trust_env = "/unit/ca.pem", "/unit/cert.pem", {"https": "http://unit-proxy"}, False
    clone = parallel._clone_http_session(source)
    try:
        assert clone.headers["Authorization"] == source.headers["Authorization"]
        assert (clone.verify, clone.cert, clone.proxies, clone.trust_env) == (source.verify, source.cert, source.proxies, False)
        clone.headers["Authorization"] = "changed"
        clone.cookies.set("_xsrf", "changed")
        assert source.headers["Authorization"] == "token synthetic-auth"
        assert source.cookies.get("_xsrf") == "original"
    finally:
        clone.close()
        source.close()
