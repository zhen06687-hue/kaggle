"""Temporary real tar fixtures only; no remote, credentials or actual run reads."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import tarfile

import pytest


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, (Path(__file__).resolve().parents[1] / "scripts" / filename if filename == "verify_stage3_private_log_return.py" else Path(__file__).resolve().with_name(filename)))
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


V = load("private_return_verifier_fixture", "verify_stage3_private_log_return.py")
F = load("private_collector_fixture_source", "test_collect_stage3_private_logs.py")


def snapshot(tmp_path):
    root, archive = F.fixture(tmp_path)
    result = F.collector.collect(root, archive)
    return root, archive, result


def check(archive, result, **options):
    return V.verify(archive, expected_sha256=result["archive_sha256"], expected_bytes=result["archive_bytes"], **options)


def rewrite(archive, mutate):
    with tarfile.open(archive, "r:gz") as stream:
        files = [(member.name, stream.extractfile(member).read()) for member in stream]
    with tarfile.open(archive, "w:gz") as stream:
        for name, payload in mutate(files):
            member = tarfile.TarInfo(name)
            member.mode, member.size = 0o600, len(payload)
            stream.addfile(member, io.BytesIO(payload))
    return {"archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(), "archive_bytes": archive.stat().st_size}


def test_downloaded_cloud_tar_verified_without_remote_source_tree(tmp_path):
    root, archive, result = snapshot(tmp_path)
    root_sha = hashlib.sha256(str(root).encode()).hexdigest()
    copied = tmp_path / "cloud-return.tar.gz"
    copied_manifest = copied.with_name(copied.name + ".manifest.json")
    shutil.copyfile(archive, copied)
    shutil.copyfile(archive.with_name(archive.name + ".manifest.json"), copied_manifest)
    copied.chmod(0o600)
    copied_manifest.chmod(0o600)
    shutil.rmtree(root)
    report = check(copied, result, external_manifest=copied_manifest, expected_root_sha256=root_sha)
    assert report["status"] == "PRIVATE_LOGS_RETURN_VERIFIED"
    assert report["actual_cloud_file_hashed"] and report["archive_member_hashes_verified"]
    assert report["source_live_revalidated"] is False and report["ack_signed"] is False
    assert report["kaggle_dataset_input_allowed"] is False and report["kaggle_inference_substitute"] is False


def test_wrong_download_hash_or_bytes_is_rejected(tmp_path):
    _, archive, result = snapshot(tmp_path)
    for changed in ({**result, "archive_sha256": "0" * 64}, {**result, "archive_bytes": result["archive_bytes"] + 1}):
        with pytest.raises(V.ReturnRejected):
            check(archive, changed)


@pytest.mark.parametrize("case", ["member_hash", "extra_weights", "missing_proof", "bad_gate", "private_flag"])
def test_manifest_member_scope_and_actual_gate_contents_are_verified(tmp_path, case):
    _, archive, _ = snapshot(tmp_path)
    def mutate(files):
        for name, payload in files:
            if case == "missing_proof" and name == "release/stage3_offline_guard_proof.json":
                continue
            if case == "member_hash" and name.endswith("train.log"):
                payload += b"changed"
            if case == "bad_gate" and name == V.C.GATES[0]:
                payload = b"1\n"
            if case == "private_flag" and name == V.C.INTERNAL_MANIFEST:
                data = json.loads(payload)
                data["kaggle_dataset_input_allowed"] = True
                payload = json.dumps(data).encode()
            yield name, payload
        if case == "extra_weights":
            yield "stage3/models/private.pt", b"unapproved"
    result = rewrite(archive, mutate)
    with pytest.raises(V.ReturnRejected):
        check(archive, result)


def test_private_cli_report_is_create_once_and_never_signs_ack(tmp_path, capsys):
    _, archive, result = snapshot(tmp_path)
    report = tmp_path / "verify.json"
    args = ["--archive", str(archive), "--expected-sha256", result["archive_sha256"],
            "--expected-bytes", str(result["archive_bytes"]), "--report", str(report)]
    assert V.main(args) == 0
    output = capsys.readouterr()
    assert str(archive) not in output.out and "fixture-query" not in output.out
    assert report.stat().st_mode & 0o777 == 0o600
    assert json.loads(report.read_text())["ack_signed"] is False
    original = report.read_bytes()
    assert V.main(args) == 1 and report.read_bytes() == original


def test_nonprivate_or_symlink_archive_is_rejected(tmp_path):
    _, archive, result = snapshot(tmp_path)
    archive.chmod(0o644)
    with pytest.raises(V.ReturnRejected):
        check(archive, result)
    archive.chmod(0o600)
    link = tmp_path / "link.tar.gz"
    link.symlink_to(archive)
    with pytest.raises(V.ReturnRejected):
        check(link, result)


@pytest.mark.parametrize("global_header", [True, False])
def test_hidden_oversized_pax_metadata_is_rejected_before_parsing(tmp_path, global_header):
    _, archive, _ = snapshot(tmp_path)
    with tarfile.open(archive, "r:gz") as source:
        files = [(member.name, source.extractfile(member).read()) for member in source]
    kwargs = {"pax_headers": {"comment": "x" * (512 * 1024)}} if global_header else {}
    with tarfile.open(archive, "w:gz", **kwargs) as target:
        for index, (name, payload) in enumerate(files):
            info = tarfile.TarInfo(name)
            info.mode, info.size = 0o600, len(payload)
            if not global_header and index == 0:
                info.pax_headers = {"comment": "x" * (512 * 1024)}
            target.addfile(info, io.BytesIO(payload))
    result = {"archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(), "archive_bytes": archive.stat().st_size}
    with pytest.raises(V.ReturnRejected):
        check(archive, result)


def test_normal_collector_long_path_pax_record_remains_supported(tmp_path):
    root, archive = F.fixture(tmp_path)
    log = root / "runtime/session" / ("a" * 110 + ".log")
    log.write_text("fixture long-path log")
    result = F.collector.collect(root, archive)
    assert check(archive, result)["status"] == "PRIVATE_LOGS_RETURN_VERIFIED"
