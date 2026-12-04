"""Acquisition boundaries: authentication, atomic checksums, raw identity and licenses."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
from pathlib import Path
import urllib.request
import zipfile

import pytest


_SPEC = importlib.util.spec_from_file_location(
    "stage3_acquisition", Path(__file__).resolve().parents[1] / "scripts" / "fetch_stage3_sources.py")
acquisition = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(acquisition)


def _source(payload=b"trusted provider snapshot", **overrides):
    return {"name": "public", "filename": "source.tsv", "url": "https://provider.example/data",
            "license_id": "CC0-1.0", "sha256": hashlib.sha256(payload).hexdigest(), **overrides}


def _network(monkeypatch, payload):
    requests = []

    class FakeOpener:
        def open(self, request, timeout):
            requests.append(request)
            return io.BytesIO(payload)

    monkeypatch.setattr(acquisition.urllib.request, "build_opener", lambda *args: FakeOpener())
    return requests


def test_hash_failure_never_publishes_unverified_payload(tmp_path, monkeypatch):
    _network(monkeypatch, b"unexpected contents")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        acquisition.fetch(_source(), tmp_path)
    assert not (tmp_path / "source.tsv").exists()
    assert not list(tmp_path.glob("*.partial"))


def test_failed_refetch_preserves_existing_cache(tmp_path, monkeypatch):
    path = tmp_path / "source.tsv"
    path.write_bytes(b"previous cache")
    _network(monkeypatch, b"bad new contents")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        acquisition.fetch(_source(), tmp_path)
    assert path.read_bytes() == b"previous cache"
    assert not list(tmp_path.glob("*.partial"))


def test_md5_only_source_retries_a_corrupt_cache(tmp_path, monkeypatch):
    payload = b"authentic provider contents"
    source = _source(sha256=None, md5=hashlib.md5(payload).hexdigest())
    (tmp_path / "source.tsv").write_bytes(b"corrupted")
    requests = _network(monkeypatch, payload)
    result = acquisition.fetch(source, tmp_path)
    assert len(requests) == 1
    assert (tmp_path / "source.tsv").read_bytes() == payload
    assert result["sha256"] == hashlib.sha256(payload).hexdigest()
    assert result["provider_checksum_verified"] is True


def test_verified_cache_avoids_network(tmp_path, monkeypatch):
    payload = b"trusted provider snapshot"
    (tmp_path / "source.tsv").write_bytes(payload)
    requests = _network(monkeypatch, b"must not be used")
    acquisition.fetch(_source(payload, md5=hashlib.md5(payload).hexdigest()), tmp_path)
    assert requests == []


def test_download_size_budget_cleans_partial(tmp_path, monkeypatch):
    _network(monkeypatch, b"123456")
    with pytest.raises(ValueError, match="size budget"):
        acquisition.fetch(_source(sha256=None, max_bytes=5), tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("filename", ["../escape", "/tmp/escape", "", ".", ".."])
def test_download_filename_cannot_escape_directory(tmp_path, filename):
    with pytest.raises(ValueError, match="single basename"):
        acquisition.fetch(_source(filename=filename), tmp_path)


@pytest.mark.parametrize("redirect", ["https://other.example/data", "https://provider.example:444/data",
                                        "https://provider.example.evil/data"])
def test_cross_origin_redirect_strips_authorization(redirect):
    request = urllib.request.Request("https://provider.example/data", headers={"Authorization": "Bearer SECRET"})
    redirected = acquisition.SafeRedirect().redirect_request(request, None, 302, "Found", {}, redirect)
    assert not redirected.has_header("Authorization")


def test_same_origin_redirect_preserves_auth_with_explicit_default_port():
    request = urllib.request.Request("https://provider.example/data", headers={"Authorization": "Bearer SECRET"})
    redirected = acquisition.SafeRedirect().redirect_request(
        request, None, 302, "Found", {}, "https://provider.example:443/path")
    assert redirected.get_header("Authorization") == "Bearer SECRET"


def test_https_downgrade_is_refused_before_auth_can_escape():
    request = urllib.request.Request("https://provider.example/data", headers={"Authorization": "Bearer SECRET"})
    with pytest.raises(ValueError, match="insecure download redirect"):
        acquisition.SafeRedirect().redirect_request(
            request, None, 302, "Found", {}, "http://provider.example/data")


def _official_archive(tmp_path, *, bad_train=False, duplicate=False):
    payloads = {"train.parquet": b"official train", "test.parquet": b"official test",
                "sample_submission.csv": b"molecule_id,smiles\n"}
    manifest = {"files": [{"path": "/old/cache/" + name,
                            "sha256": hashlib.sha256(payload).hexdigest()}
                           for name, payload in payloads.items()]}
    archive = tmp_path / "official.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        for name, payload in payloads.items():
            handle.writestr("data/" + name, b"incorrect raw bytes" if name == "train.parquet" and bad_train else payload)
        if duplicate:
            handle.writestr("ambiguous/train.parquet", payloads["train.parquet"])
        handle.writestr("../../outside.txt", b"ignored unrelated input")
    return archive, manifest, payloads


def test_official_raw_files_require_existing_stage1_hashes(tmp_path):
    archive, manifest, payloads = _official_archive(tmp_path)
    root = tmp_path / "raw"
    report = acquisition.extract_official(archive, root, manifest)
    assert {Path(row["path"]).name for row in report} == set(payloads)
    for row in report:
        assert Path(row["path"]).read_bytes() == payloads[Path(row["path"]).name]
        assert row["sha256"] == hashlib.sha256(Path(row["path"]).read_bytes()).hexdigest()
    assert not (tmp_path / "outside.txt").exists()


def test_official_wrong_raw_hash_never_publishes(tmp_path):
    archive, manifest, _ = _official_archive(tmp_path, bad_train=True)
    root = tmp_path / "raw"
    with pytest.raises(ValueError, match="Official raw input hash mismatch: train.parquet"):
        acquisition.extract_official(archive, root, manifest)
    assert not (root / "train.parquet").exists()
    assert not list(root.glob("*.partial"))


def test_official_archive_duplicate_basename_is_ambiguous(tmp_path):
    archive, manifest, _ = _official_archive(tmp_path, duplicate=True)
    with pytest.raises(ValueError, match="ambiguous duplicate"):
        acquisition.extract_official(archive, tmp_path / "raw", manifest)


def test_official_manifest_requires_all_raw_inputs(tmp_path):
    archive, manifest, _ = _official_archive(tmp_path)
    manifest["files"].pop()
    with pytest.raises(ValueError, match="all three raw inputs"):
        acquisition.extract_official(archive, tmp_path / "raw", manifest)


def test_license_sidecars_are_hashed_and_downloaded_without_auth(tmp_path, monkeypatch):
    license_text = b"Creative Commons Attribution 4.0 International"
    requests = _network(monkeypatch, license_text)
    source = _source(license_id="CC-BY-4.0", license_sidecars=[{
        "name": "license", "filename": "LICENSE", "url": "https://license.example/LICENSE",
        "sha256": hashlib.sha256(license_text).hexdigest()}])
    report = acquisition.fetch_license_sidecars(source, tmp_path)
    assert len(requests) == 1
    assert not requests[0].has_header("Authorization")
    assert report[0]["sha256"] == hashlib.sha256(license_text).hexdigest()
    assert report[0]["license_id"] == "CC-BY-4.0"
    assert report[0]["source"] == "public:license"
    assert (tmp_path / "LICENSE").read_bytes() == license_text


def test_license_sidecar_checksum_failure_is_not_recorded_as_success(tmp_path, monkeypatch):
    _network(monkeypatch, b"wrong license page")
    source = _source(license_sidecars=[{"name": "license", "filename": "LICENSE",
                                      "url": "https://license.example/LICENSE", "sha256": "0" * 64}])
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        acquisition.fetch_license_sidecars(source, tmp_path)
    assert not (tmp_path / "LICENSE").exists()


def test_manifest_records_only_actual_completed_sources(tmp_path, monkeypatch):
    payload = b"actual source payload"
    _network(monkeypatch, payload)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"sources": [_source(payload, name="verified", filename="ok.tsv"),
                                                   _source(name="failed", filename="bad.tsv")]}))
    root = tmp_path / "storage"
    monkeypatch.setattr(acquisition.sys, "argv", ["fetch", "--root", str(root), "--plan", str(plan)])
    assert acquisition.main() == 1
    report = json.loads((root / "acquisition_manifest.json").read_text())
    assert report["requested_sources"] == ["verified", "failed"]
    assert report["completed_sources"] == ["verified"]
    assert report["all_sources_completed"] is False
    assert report["sources"][0]["status"] == "complete"
    assert report["errors"] == [{"source": "failed", "error_class": "ValueError"}]
    assert report["stage1_ready"] is False
    assert report["candidate_index_built"] is False


def test_sidecar_failure_marks_data_download_as_partial(tmp_path, monkeypatch):
    payload = b"actual source payload"
    _network(monkeypatch, payload)
    source = _source(payload, license_sidecars=[{"name": "license", "filename": "LICENSE",
                                               "url": "https://license.example/LICENSE", "sha256": "0" * 64}])
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"sources": [source]}))
    root = tmp_path / "storage"
    monkeypatch.setattr(acquisition.sys, "argv", ["fetch", "--root", str(root), "--plan", str(plan)])
    assert acquisition.main() == 1
    report = json.loads((root / "acquisition_manifest.json").read_text())
    assert report["sources"][0]["status"] == "partial"
    assert report["sources"][0]["error_class"] == "ValueError"
    assert report["completed_sources"] == []
    assert report["all_sources_completed"] is False
    assert (root / "downloads" / "source.tsv").read_bytes() == payload
