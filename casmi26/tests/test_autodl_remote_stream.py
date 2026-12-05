"""Streaming protocol tests; all HTTP and SSH objects are local fakes."""
import hashlib
import json
from types import SimpleNamespace

import pytest

from src.utils.autodl_remote import RemoteConfig, RemoteError, RemoteExecutor


PAYLOAD = b"abcdefghij"
REMOTE = "/root/autodl-tmp/a file.bin"
ETAG = '"unit-artifact-v1"'
MODIFIED = "Wed, 21 Oct 2015 07:28:00 GMT"


def sha(value):
    return hashlib.sha256(value).hexdigest()


class Response:
    def __init__(self, chunks, *, status=200, headers=None, error=None):
        self.chunks = chunks
        self.status_code = status
        self.headers = dict(headers or {})
        self.error = error
        self.closed = False
        self.chunk_sizes = []

    def raise_for_status(self):
        if self.status_code >= 400:
            raise OSError("private-unit.example secret-token HTTP error")

    def iter_content(self, chunk_size):
        self.chunk_sizes.append(chunk_size)
        yield from self.chunks
        if self.error:
            raise self.error

    def close(self):
        self.closed = True


class Session:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.cookies = [SimpleNamespace(name="_xsrf", value="synthetic-xsrf")]

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def executor(*responses):
    value = RemoteExecutor(RemoteConfig(jupyter_url="https://private-unit.example/jupyter/lab?token=secret-token"))
    value.transport = "jupyter-https"
    value._api_base = "https://private-unit.example/jupyter/"
    value._http = Session(responses)
    return value


def transfer(value, target, **kwargs):
    return value.download_stream(REMOTE, target, expected_sha256=sha(PAYLOAD),
                                 expected_bytes=len(PAYLOAD), **kwargs)


def paths(target):
    return (target.with_name(target.name + ".download.partial"),
            target.with_name(target.name + ".download.partial.json"))


def interrupt(value, target, *, etag=ETAG, modified=None, keep_partial=True, error=None):
    headers = {"Content-Length": str(len(PAYLOAD))}
    if etag is not None:
        headers["ETag"] = etag
    if modified is not None:
        headers["Last-Modified"] = modified
    response = Response([PAYLOAD[:4]], headers=headers, error=error)
    value._http.responses.append(response)
    with pytest.raises(RemoteError):
        transfer(value, target, keep_partial=keep_partial)
    return response


def remaining(*, etag=ETAG, modified=None, status=206, content_range="bytes 4-9/10", chunks=None):
    headers = {"Content-Length": "6", "Content-Range": content_range}
    if etag is not None:
        headers["ETag"] = etag
    if modified is not None:
        headers["Last-Modified"] = modified
    return Response([PAYLOAD[4:]] if chunks is None else chunks, status=status, headers=headers)


def test_raw_stream_is_private_verified_and_uses_existing_authenticated_request(tmp_path):
    response = Response([b"", PAYLOAD[:4], PAYLOAD[4:]], headers={"ETag": ETAG, "Content-Length": "10"})
    value, target = executor(response), tmp_path / "artifact.bin"
    report = transfer(value, target)
    assert target.read_bytes() == PAYLOAD
    assert target.stat().st_mode & 0o777 == 0o600
    assert report["verified"] is True and report["sha256"] == sha(PAYLOAD)
    assert report["bytes"] == 10 and report["resumed_bytes"] == 0
    assert report["transport"] == "jupyter-https" and report["elapsed_seconds"] >= 0
    assert all(not path.exists() for path in paths(target))
    method, url, options = value._http.calls[0]
    assert method == "GET" and url.endswith("/files/autodl-tmp/a%20file.bin")
    assert options["stream"] is True and options["allow_redirects"] is False
    assert options["headers"] == {"Accept-Encoding": "identity", "X-XSRFToken": "synthetic-xsrf"}
    assert response.chunk_sizes == [4 * 1024 * 1024] and response.closed


@pytest.mark.parametrize("error", [None, OSError("private-unit.example secret-token socket interrupted")])
def test_interruption_retains_validator_bound_private_partial_and_strict_range_resumes(tmp_path, error):
    value, target = executor(), tmp_path / "artifact.bin"
    first = interrupt(value, target, error=error)
    partial, metadata = paths(target)
    assert partial.read_bytes() == PAYLOAD[:4]
    assert all(path.stat().st_mode & 0o777 == 0o600 for path in paths(target))
    document = json.loads(metadata.read_text())
    assert document["expected_sha256"] == sha(PAYLOAD)
    assert document["validators"]["strong_etag"] == ETAG
    assert "private-unit.example" not in metadata.read_text() and "secret-token" not in metadata.read_text()
    second = remaining()
    value._http.responses.append(second)
    report = transfer(value, target, chunk_bytes=1024 * 1024)
    assert target.read_bytes() == PAYLOAD and report["resumed_bytes"] == 4
    assert value._http.calls[-1][2]["headers"]["Range"] == "bytes=4-"
    assert value._http.calls[-1][2]["headers"]["If-Range"] == ETAG
    assert all(not path.exists() for path in paths(target))
    assert first.closed and second.closed


@pytest.mark.parametrize("etag,keep_partial", [(ETAG, False), (None, True), ('W/"weak-only"', True)])
def test_interruption_discards_nonresumable_or_explicitly_unwanted_partial(tmp_path, etag, keep_partial):
    value, target = executor(), tmp_path / "artifact.bin"
    interrupt(value, target, etag=etag, keep_partial=keep_partial)
    assert not target.exists() and all(not path.exists() for path in paths(target))


def test_last_modified_resume_fallback_is_bound_and_verified(tmp_path):
    value, target = executor(), tmp_path / "artifact.bin"
    interrupt(value, target, etag='W/"weak"', modified=MODIFIED)
    value._http.responses.append(remaining(etag='W/"weak"', modified=MODIFIED))
    transfer(value, target)
    assert value._http.calls[-1][2]["headers"]["If-Range"] == MODIFIED
    assert target.read_bytes() == PAYLOAD


@pytest.mark.parametrize("response", [
    remaining(status=200),
    remaining(content_range="bytes 3-9/10"),
    remaining(content_range="bytes 4-8/10"),
    remaining(content_range="bytes 4-9/11"),
    remaining(content_range="bytes 4-9/*"),
    remaining(content_range=""),
    remaining(etag='"changed-entity"'),
    remaining(modified=MODIFIED),
])
def test_ignored_range_wrong_range_or_changed_entity_fail_closed_and_discard(tmp_path, response):
    value, target = executor(), tmp_path / "artifact.bin"
    interrupt(value, target)
    value._http.responses.append(response)
    with pytest.raises(RemoteError):
        transfer(value, target)
    assert not target.exists() and all(not path.exists() for path in paths(target))
    assert response.closed


@pytest.mark.parametrize("response", [
    Response([b"x" * 10], headers={"ETag": ETAG, "Content-Length": "10"}),
    Response([PAYLOAD + b"x"], headers={"ETag": ETAG}),
    Response([PAYLOAD], headers={"ETag": ETAG, "Content-Length": "11"}),
    Response([PAYLOAD], headers={"ETag": ETAG, "Content-Encoding": "gzip"}),
    Response([PAYLOAD], headers={"ETag": ETAG, "Content-Range": "bytes 0-9/10"}),
    Response([PAYLOAD], status=206, headers={"ETag": ETAG}),
    Response([PAYLOAD], status=302, headers={"Location": "https://unrelated.example/"}),
])
def test_integrity_failures_never_replace_existing_final_and_discard_state(tmp_path, response):
    value, target = executor(response), tmp_path / "artifact.bin"
    target.write_bytes(b"previous artifact")
    with pytest.raises(RemoteError):
        transfer(value, target)
    assert target.read_bytes() == b"previous artifact"
    assert all(not path.exists() for path in paths(target))
    assert response.closed


@pytest.mark.parametrize("remote", ["relative/file", "/etc/outside", "/root/../etc/escape", "/root/a\x00b"])
def test_remote_path_rejection_happens_before_http_or_local_mutation(tmp_path, remote):
    value, target = executor(), tmp_path / "missing" / "artifact.bin"
    with pytest.raises(RemoteError):
        value.download_stream(remote, target, expected_sha256=sha(PAYLOAD), expected_bytes=10)
    assert value._http.calls == [] and not target.parent.exists()


def test_symlink_partial_is_rejected_without_touching_its_target(tmp_path):
    value, target = executor(), tmp_path / "artifact.bin"
    other = tmp_path / "other"
    other.write_bytes(b"private original")
    paths(target)[0].symlink_to(other)
    with pytest.raises(RemoteError, match="symbolic link"):
        transfer(value, target)
    assert other.read_bytes() == b"private original" and value._http.calls == []


@pytest.mark.parametrize("mutation", ["source_sha256", "expected_sha256", "unbound", "oversized_metadata"])
def test_wrong_resume_binding_is_rejected_before_request(tmp_path, mutation):
    value, target = executor(), tmp_path / "artifact.bin"
    interrupt(value, target)
    partial, metadata = paths(target)
    if mutation == "unbound":
        metadata.unlink()
    elif mutation == "oversized_metadata":
        metadata.write_bytes(b" " * 16385)
    else:
        document = json.loads(metadata.read_text())
        document[mutation] = "0" * 64
        metadata.write_text(json.dumps(document))
    calls = len(value._http.calls)
    with pytest.raises(RemoteError):
        transfer(value, target)
    assert len(value._http.calls) == calls
    assert not partial.exists() and not metadata.exists()


def test_resume_false_restarts_with_complete_response(tmp_path):
    value, target = executor(), tmp_path / "artifact.bin"
    interrupt(value, target)
    value._http.responses.append(Response([PAYLOAD], headers={"ETag": '"v2"'}))
    report = transfer(value, target, resume=False)
    assert report["resumed_bytes"] == 0 and target.read_bytes() == PAYLOAD
    assert "Range" not in value._http.calls[-1][2]["headers"]


def test_already_verified_local_file_needs_no_connection(tmp_path, monkeypatch):
    value, target = executor(), tmp_path / "artifact.bin"
    target.write_bytes(PAYLOAD)
    monkeypatch.setattr(value, "connect", lambda: pytest.fail("must not connect"))
    report = transfer(value, target)
    assert report["sha256"] == sha(PAYLOAD) and value._http.calls == []


def test_complete_validator_bound_partial_is_verified_before_publish(tmp_path):
    value, target = executor(), tmp_path / "artifact.bin"
    interrupt(value, target)
    paths(target)[0].write_bytes(PAYLOAD)
    calls = len(value._http.calls)
    report = transfer(value, target)
    assert report["resumed_bytes"] == 10 and len(value._http.calls) == calls
    assert target.read_bytes() == PAYLOAD and all(not path.exists() for path in paths(target))


def test_zero_byte_artifact_is_verified_without_a_validator(tmp_path):
    response = Response([], headers={"Content-Length": "0"})
    value, target = executor(response), tmp_path / "empty.bin"
    report = value.download_stream(REMOTE, target, expected_sha256=sha(b""), expected_bytes=0)
    assert report["verified"] is True and report["bytes"] == 0
    assert target.read_bytes() == b"" and target.stat().st_mode & 0o777 == 0o600
    assert all(not path.exists() for path in paths(target)) and response.closed


def test_cleanup_failure_stays_categorical_and_does_not_echo_local_paths(tmp_path, monkeypatch):
    value, target = executor(Response([b"wrong"])), tmp_path / "private-output.bin"
    partial, _ = paths(target)
    from pathlib import Path
    original = Path.unlink
    def unlink(path, *args, **kwargs):
        if path == partial:
            raise PermissionError("sensitive local path or filesystem diagnostics")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "unlink", unlink)
    with pytest.raises(RemoteError) as caught:
        transfer(value, target)
    assert "partial cleanup failed" in str(caught.value)
    assert "sensitive local path" not in str(caught.value)
    assert str(target) not in str(caught.value)


def test_unknown_http_errors_cannot_echo_endpoint_credentials_or_server_text(tmp_path):
    value = executor(OSError("private-unit.example secret-token arbitrary sensitive server text"))
    with pytest.raises(RemoteError) as caught:
        transfer(value, tmp_path / "artifact.bin")
    assert str(caught.value) == "Streaming download failed: RemoteError"


@pytest.mark.parametrize("correct", [True, False])
def test_ssh_compatibility_stages_privately_and_checks_artifact_before_publish(tmp_path, monkeypatch, correct):
    value, target = executor(), tmp_path / "artifact.bin"
    value.transport = "ssh-direct"
    target.write_bytes(b"previous artifact")
    def download(remote, staged, *, chunk_bytes):
        assert remote == REMOTE and chunk_bytes == 4 * 1024 * 1024
        assert staged.parent.stat().st_mode & 0o777 == 0o700
        staged.write_bytes(PAYLOAD if correct else b"wrong")
    monkeypatch.setattr(value, "download", download)
    if correct:
        assert transfer(value, target)["transport"] == "ssh-direct"
        assert target.read_bytes() == PAYLOAD and target.stat().st_mode & 0o777 == 0o600
    else:
        with pytest.raises(RemoteError, match="SFTP payload"):
            transfer(value, target)
        assert target.read_bytes() == b"previous artifact"
    assert list(tmp_path.glob("*.sftp-*")) == [] and value._http.calls == []


@pytest.mark.parametrize("options", [
    {"expected_sha256": "x" * 64}, {"expected_bytes": -1},
    {"expected_bytes": True}, {"chunk_bytes": 0}, {"chunk_bytes": 65 * 1024 * 1024},
    {"resume": "yes"}, {"keep_partial": "yes"},
])
def test_bad_transfer_options_are_rejected_before_http(tmp_path, options):
    value = executor()
    arguments = {"expected_sha256": sha(PAYLOAD), "expected_bytes": 10, **options}
    with pytest.raises(RemoteError):
        value.download_stream(REMOTE, tmp_path / "artifact.bin", **arguments)
    assert value._http.calls == []
