"""Local fake-only tests: no credentials, requests or Kaggle server calls."""
import base64
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from scripts import probe_stage3_kaggle_upload as control
from scripts import stage3_kaggle_blob_upload_worker as worker


PAYLOAD = b"public-wheel-prefix" * 1000
URL = "https://storage.googleapis.com/upload/unit?upload_id=capability-secret"


def fixture_source(tmp_path, *, offset=0, length=None):
    source = tmp_path / "public-wheel.whl"
    source.write_bytes(PAYLOAD)
    manifest = worker.describe_source(str(source), offset=offset, length=length)
    config = {"format": worker.CONFIG_FORMAT, "create_url": URL, "expected_bytes": manifest["bytes"],
              "source_sha256": manifest["sha256"], "source_md5_base64": manifest["md5_base64"],
              "source_manifest_sha256": worker.manifest_sha256(manifest)}
    return source, manifest, config


class Response:
    def __init__(self, *, status=200, md5=None, crc=None, body=b""):
        self.status_code, self.body = status, body
        self.closed = False
        parts = []
        if md5 is not None:
            parts.append("md5=" + md5)
        if crc is not None:
            parts.append("crc32c=" + crc)
        self.headers = {"x-goog-hash": ",".join(parts)}

    def iter_content(self, chunk_size):
        for index in range(0, len(self.body), chunk_size):
            yield self.body[index:index + chunk_size]

    def close(self):
        self.closed = True


class Session:
    def __init__(self, response, *, consume=True, after_read=None, error=None):
        self.response, self.consume, self.after_read, self.error = response, consume, after_read, error
        self.headers = {"Authorization": "must-be-cleared"}
        self.auth, self.trust_env = "ambient-auth", True
        self.calls, self.received = [], b""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def put(self, url, *, data, **kwargs):
        self.calls.append((url, kwargs))
        assert self.headers == {} and self.auth is None and self.trust_env is False
        if self.error:
            raise self.error
        if self.consume:
            while block := data.read(731):
                self.received += block
        if self.after_read:
            self.after_read()
        return self.response


def test_inspection_selects_exact_source_range_and_matches_hashes(tmp_path):
    _, manifest, _ = fixture_source(tmp_path, offset=7, length=201)
    assert manifest["bytes"] == 201 and manifest["offset"] == 7
    assert manifest["sha256"] == hashlib.sha256(PAYLOAD[7:208]).hexdigest()
    assert manifest["md5_base64"] == base64.b64encode(hashlib.md5(PAYLOAD[7:208]).digest()).decode()
    worker.validate_manifest(manifest)


def test_dry_run_never_creates_session_or_authenticates(tmp_path, monkeypatch):
    _, manifest, config = fixture_source(tmp_path)
    def forbidden():
        pytest.fail("dry run must not instantiate a session or authenticate")
    report = worker.upload(manifest, config, session_factory=forbidden)
    assert report["execute"] is False and report["cloud_copy_verified"] is False
    report = control.start_probe(manifest, name="probe.bin", cloud_state=tmp_path / "cloud.json",
        worker_config=tmp_path / "worker.json", api_factory=forbidden)
    assert report["execute"] is False and report["dataset_created"] is False
    assert not (tmp_path / "cloud.json").exists() and not (tmp_path / "worker.json").exists()


@pytest.mark.parametrize("status", [200, 201])
def test_upload_exact_range_uses_no_ambient_auth_and_verifies_optional_server_md5(tmp_path, status):
    _, manifest, config = fixture_source(tmp_path, offset=19, length=1001)
    response = Response(status=status, md5=manifest["md5_base64"], crc="AAAAAA==")
    session = Session(response)
    report = worker.upload(manifest, config, execute=True, session_factory=lambda: session)
    assert session.received == PAYLOAD[19:1020]
    assert session.calls[0][1]["headers"]["Content-Length"] == "1001"
    assert session.calls[0][1]["allow_redirects"] is False and session.calls[0][1]["stream"] is True
    assert report["body_bytes"] == 1001 and report["request_body_verified"] is True
    assert report["source_entity_unchanged"] is True and report["server_md5_verified"] is True
    assert report["server_crc32c_verified"] is False and report["server_sha256_verified"] is False
    assert report["cloud_copy_verified"] is False and report["dataset_created"] is False
    assert report["elapsed_seconds"] > 0 and report["mib_per_second"] > 0
    assert "capability-secret" not in json.dumps(report) and "storage.googleapis.com" not in json.dumps(report)
    assert response.closed


def test_absent_server_checksum_is_honestly_unverified(tmp_path):
    _, manifest, config = fixture_source(tmp_path)
    report = worker.upload(manifest, config, execute=True, session_factory=lambda: Session(Response()))
    assert report["server_md5_verified"] is False and report["server_md5_base64"] is None


@pytest.mark.parametrize("case", ["md5_mismatch", "body_not_consumed", "redirect", "source_changed", "oversize_response", "checksum_conflict"])
def test_failed_upload_cannot_report_acceptance(tmp_path, case):
    source, manifest, config = fixture_source(tmp_path)
    response = Response(md5=manifest["md5_base64"])
    options = {}
    if case == "md5_mismatch":
        response = Response(md5=base64.b64encode(b"x" * 16).decode())
    elif case == "body_not_consumed":
        options["consume"] = False
    elif case == "redirect":
        response = Response(status=307)
    elif case == "source_changed":
        options["after_read"] = lambda: source.write_bytes(PAYLOAD + b"x")
    elif case == "oversize_response":
        response = Response(body=b"x" * 65537)
    elif case == "checksum_conflict":
        response.body = json.dumps({"md5Hash": base64.b64encode(b"x" * 16).decode()}).encode()
    with pytest.raises(worker.ProbeError):
        worker.upload(manifest, config, execute=True, session_factory=lambda: Session(response, **options))
    assert response.closed


def test_source_mutation_before_upload_is_rejected_before_network(tmp_path):
    source, manifest, config = fixture_source(tmp_path)
    source.write_bytes(b"different-content" * 1000)
    with pytest.raises(worker.ProbeError, match="Source differs"):
        worker.upload(manifest, config, execute=True, session_factory=lambda: pytest.fail("must not connect"))


@pytest.mark.parametrize("url", ["http://storage.googleapis.com/x", "https://user:pass@storage.googleapis.com/x",
    "https://storage.googleapis.com/x#fragment", "https://storage.googleapis.com/\nsecret", "file:///tmp/x"])
def test_unsafe_upload_capability_is_rejected_without_connecting(tmp_path, url):
    _, manifest, config = fixture_source(tmp_path)
    config["create_url"] = url
    with pytest.raises(worker.ProbeError):
        worker.upload(manifest, config, execute=True, session_factory=lambda: pytest.fail("must not connect"))


def test_remote_config_cannot_include_blob_token_or_change_source_binding(tmp_path):
    _, manifest, config = fixture_source(tmp_path)
    for field, value in (("token", "cloud-only-token"), ("source_manifest_sha256", "0" * 64)):
        with pytest.raises(worker.ProbeError, match="does not match"):
            worker.upload(manifest, {**config, field: value})


def test_control_plane_splits_capability_from_cloud_only_blob_token(tmp_path, monkeypatch):
    _, manifest, _ = fixture_source(tmp_path)
    request_type = type("Request", (), {})
    monkeypatch.setitem(sys.modules, "kagglesdk.blobs.types.blob_api_service", SimpleNamespace(
        ApiStartBlobUploadRequest=request_type, ApiBlobType=SimpleNamespace(DATASET=1)))
    class Client:
        def __enter__(self):
            return SimpleNamespace(blobs=SimpleNamespace(blob_api_client=SimpleNamespace(start_blob_upload=self.start)))
        def __exit__(self, *args):
            pass
        def start(self, request):
            assert request.type == 1 and request.name == "probe.bin"
            assert request.content_length == len(PAYLOAD)
            return SimpleNamespace(token="cloud-only-token", create_url=URL)
    class Api:
        authenticated = False
        def authenticate(self):
            self.authenticated = True
        def build_kaggle_client(self):
            assert self.authenticated
            return Client()
    cloud_path, worker_path = tmp_path / "cloud.json", tmp_path / "worker.json"
    report = control.start_probe(manifest, name="probe.bin", cloud_state=cloud_path,
        worker_config=worker_path, execute=True, api_factory=Api)
    assert report["blob_token_retained_in_cloud"] is True
    assert report["worker_has_kaggle_credentials"] is False and report["capability_expiry_known"] is False
    cloud_state, remote_config = worker.read_private_json(cloud_path), worker.read_private_json(worker_path)
    assert cloud_state["token"] == "cloud-only-token" and "token" not in remote_config
    assert "cloud-only-token" not in json.dumps(remote_config) and "cloud-only-token" not in json.dumps(report)
    assert cloud_path.stat().st_mode & 0o777 == 0o600 and worker_path.stat().st_mode & 0o777 == 0o600
    worker.upload(manifest, remote_config)  # Exact exported schema is consumable.


def test_control_refuses_overwrite_or_shared_state_paths_before_auth(tmp_path):
    _, manifest, _ = fixture_source(tmp_path)
    existing = tmp_path / "existing.json"
    existing.write_text("original capability")
    for cloud, remote in ((existing, tmp_path / "remote.json"), (tmp_path / "same", tmp_path / "same")):
        with pytest.raises(worker.ProbeError):
            control.start_probe(manifest, name="probe.bin", cloud_state=cloud, worker_config=remote,
                execute=True, api_factory=lambda: pytest.fail("must not authenticate"))
    assert existing.read_text() == "original capability"


def test_cli_sanitizes_unknown_request_errors_without_url_or_arbitrary_text(tmp_path, monkeypatch, capsys):
    _, manifest, config = fixture_source(tmp_path)
    manifest_path, config_path = tmp_path / "source.json", tmp_path / "config.json"
    worker.private_json(manifest_path, manifest)
    worker.private_json(config_path, config)
    session = Session(Response(), error=OSError(URL + " arbitrary sensitive diagnostics"))
    monkeypatch.setitem(sys.modules, "requests", SimpleNamespace(Session=lambda: session))
    status = worker.main(["upload", "--manifest", str(manifest_path), "--config", str(config_path),
        "--report", str(tmp_path / "report.json"), "--execute"])
    output = capsys.readouterr()
    assert status == 1 and json.loads(output.err)["reason"] == "OSError"
    assert URL not in output.err and "sensitive diagnostics" not in output.err
    assert not (tmp_path / "report.json").exists()


def test_private_input_rejects_symlinks_and_public_permissions(tmp_path):
    target, link = tmp_path / "target.json", tmp_path / "link.json"
    worker.private_json(target, {"private": True})
    link.symlink_to(target)
    with pytest.raises(worker.ProbeError):
        worker.read_private_json(link)
    target.chmod(0o644)
    with pytest.raises(worker.ProbeError):
        worker.read_private_json(target)


def test_source_symlink_and_out_of_bounds_ranges_are_rejected(tmp_path):
    source, _, _ = fixture_source(tmp_path)
    link = tmp_path / "source-link"
    link.symlink_to(source)
    with pytest.raises(OSError):
        worker.describe_source(str(link))
    with pytest.raises(worker.ProbeError):
        worker.describe_source(str(source), length=len(PAYLOAD) + 1)


def test_segment_reader_memory_is_bounded_even_for_unbounded_read_request(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"x" * (worker.BLOCK_BYTES + 10))
    manifest = worker.describe_source(str(source))
    with source.open("rb") as handle:
        reader = worker.SegmentReader(handle, manifest)
        assert reader.read(0) == b"" and reader.sent == 0
        assert len(reader.read()) == worker.BLOCK_BYTES
        assert len(reader.read()) == 10 and reader.read() == b""


def test_real_requests_prepare_keeps_exact_segment_length_without_network(tmp_path):
    requests = pytest.importorskip("requests")
    source, manifest, _ = fixture_source(tmp_path, offset=3, length=101)
    with source.open("rb") as handle:
        reader = worker.SegmentReader(handle, manifest)
        prepared = requests.Request("PUT", URL, data=reader,
            headers={"Content-Length": "101"}).prepare()
        assert prepared.headers["Content-Length"] == "101"
        assert "Transfer-Encoding" not in prepared.headers
        assert reader.sent == 0 and prepared.body is reader


def test_existing_report_is_rejected_before_upload_attempt(tmp_path, monkeypatch, capsys):
    report = tmp_path / "report.json"
    report.write_text("prior report")
    monkeypatch.setattr(worker, "upload", lambda *a, **k: pytest.fail("must not upload"))
    assert worker.main(["upload", "--manifest", "unused", "--config", "unused", "--report", str(report), "--execute"]) == 1
    assert report.read_text() == "prior report"
    assert "Refusing to overwrite" in capsys.readouterr().err
