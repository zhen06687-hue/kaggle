"""Pure temporary-file tests for the private collector; no real run is read."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile

import pytest

spec = importlib.util.spec_from_file_location("repository_private_collector", Path(__file__).resolve().parents[1] / "scripts/collect_stage3_private_logs.py")
collector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collector)


def fixture(tmp_path):
    root = tmp_path / "run"
    files = {name: b"{}" for name in collector.REQUIRED}
    files.update({name: b"0\n" for name in collector.GATES})
    files.update({"runtime/session/train.log": b"private training log\n",
        "runtime/session/assets-return-gate.log": b"still active\n", "runtime/session/archive-final.log": b"still active\n",
        "stage3/oof/worker_logs/fold_0.log": b"private worker log\n", "stage3/oof/oof_fixed_prior.csv": b"id,rank\na,1\n",
        "stage3/models/fold_0/training.log": b"training\n", "stage3/models/fold_0/fold_training_audit.json": b"{}",
        "stage3/models/fold_0/training_progress.json": b"{}", "stage3/models/fold_0/formula_training_audit.json": b"{}",
        "stage3/models/fold_0/formula_training_progress.json": b"{}", "stage3/models/fold_0/retriever_weights.pt": b"do not collect",
        "runtime/session/command.sh": b"do not collect", "stage3/oof/private_features/fold_0_original.json": b"do not collect",
        "stage3/models/fold_0/examples/cache.json": b"do not collect"})
    files["release/submission.csv"] = b"molecule_id,predictions\nfixture-query,fixture-candidate\n"
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return root, root / "release/private_logs_snapshot.tar.gz"


def test_complete_private_snapshot_contains_only_requested_sources_and_manifest(tmp_path):
    root, output = fixture(tmp_path)
    report = collector.collect(root, output)
    external = output.with_name(output.name + ".manifest.json")
    manifest = json.loads(external.read_text())
    assert report["status"] == "PRIVATE_LOGS_SNAPSHOT_VERIFIED"
    assert report["archive_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    assert output.stat().st_mode & 0o777 == 0o600 and external.stat().st_mode & 0o777 == 0o600
    assert manifest["private_only"] is True and manifest["purpose"] == "cloud_private_verification"
    assert manifest["kaggle_dataset_input_allowed"] is False and manifest["kaggle_inference_substitute"] is False
    with tarfile.open(output, "r:gz") as archive:
        members = archive.getmembers()
        names = {member.name for member in members}
        assert collector.INTERNAL_MANIFEST in names
        assert set(collector.REQUIRED) <= names
        assert all(member.isfile() and member.mode == 0o600 for member in members)
        assert not any(name.endswith((".pt", ".sh", "_original.json", "assets-return-gate.log", "archive-final.log", "cache.json")) for name in names)
        for entry in manifest["files"]:
            assert hashlib.sha256(archive.extractfile(entry["path"]).read()).hexdigest() == entry["sha256"]
        assert archive.extractfile("release/submission.csv").read() == (root / "release/submission.csv").read_bytes()
    assert set(report) == {"status", "file_count", "total_bytes", "archive_sha256", "archive_bytes"}


def test_optional_exact_gpu_runtime_report_is_collected_with_hash_and_private_flags(tmp_path):
    root, output = fixture(tmp_path)
    runtime = root / collector.OPTIONAL_RUNTIME_REPORT
    runtime.parent.mkdir(parents=True)
    runtime.write_bytes(b'{"fixture_gpu_report":true}')
    collector.collect(root, output)
    manifest = json.loads(output.with_name(output.name + ".manifest.json").read_text())
    entry = next(item for item in manifest["files"] if item["path"] == collector.OPTIONAL_RUNTIME_REPORT)
    assert entry["sha256"] == hashlib.sha256(runtime.read_bytes()).hexdigest()
    assert entry["bytes"] == runtime.stat().st_size and manifest["private_only"] is True
    assert manifest["kaggle_dataset_input_allowed"] is False and manifest["kaggle_inference_substitute"] is False


@pytest.mark.parametrize("gate", collector.GATES)
def test_actual_nonzero_completion_gate_blocks_collection(tmp_path, gate):
    root, output = fixture(tmp_path)
    (root / gate).write_text("1\n")
    with pytest.raises(collector.SnapshotRejected):
        collector.collect(root, output)
    assert not output.exists()


def test_symlink_source_is_rejected_without_following(tmp_path):
    root, output = fixture(tmp_path)
    path = root / "runtime/session/train.log"
    path.unlink()
    private = tmp_path / "outside"
    private.write_text("secret outside content")
    path.symlink_to(private)
    with pytest.raises(collector.SnapshotRejected):
        collector.collect(root, output)
    assert not output.exists()


def test_source_mutation_during_read_refuses_publication_and_cleans_partial(tmp_path, monkeypatch):
    root, output = fixture(tmp_path)
    original = collector.HashReader.read
    changed = False
    def mutate(self, count):
        nonlocal changed
        data = original(self, count)
        if data and not changed:
            changed = True
            (root / collector.GATES[0]).write_bytes(b"0 \n")
        return data
    monkeypatch.setattr(collector.HashReader, "read", mutate)
    with pytest.raises(collector.SnapshotRejected):
        collector.collect(root, output)
    assert not output.exists() and list(output.parent.glob("*.partial-*")) == []


def test_verified_resume_never_overwrites_and_changed_or_corrupt_snapshot_is_rejected(tmp_path):
    root, output = fixture(tmp_path)
    first = collector.collect(root, output)
    before = output.stat().st_mtime_ns
    resumed = collector.collect(root, output)
    assert resumed["archive_sha256"] == first["archive_sha256"]
    assert output.stat().st_mtime_ns == before
    (root / "runtime/session/train.log").write_text("changed source")
    with pytest.raises(collector.SnapshotRejected):
        collector.collect(root, output)
    assert output.stat().st_mtime_ns == before


def test_real_completed_snapshot_second_cli_call_succeeds_with_unchanged_allowlist(tmp_path, capsys):
    root, output = fixture(tmp_path)
    argv = ["--root", str(root), "--output", str(output)]
    assert collector.main(argv) == 0
    first = json.loads(capsys.readouterr().out)
    before = output.stat()
    manifest_path = output.with_name(output.name + ".manifest.json")
    assert json.loads(manifest_path.read_text())["complete"] is True
    with tarfile.open(output, "r:gz") as archive:
        assert json.loads(archive.extractfile(collector.INTERNAL_MANIFEST).read())["complete"] is True
    # This is the real completed-file branch, not a mocked summary/validator.
    assert collector.main(argv) == 0
    second = json.loads(capsys.readouterr().out)
    assert second == first
    assert set(second) == {"status", "file_count", "total_bytes", "archive_sha256", "archive_bytes"}
    assert (output.stat().st_ino, output.stat().st_mtime_ns) == (before.st_ino, before.st_mtime_ns)


def test_tar_reads_are_explicit_positive_and_reader_rejects_unbounded_calls(tmp_path, monkeypatch):
    root, output = fixture(tmp_path)
    (root / "runtime/session/train.log").write_bytes(b"log\n" * 20000)
    counts = []
    original = collector.HashReader.read
    def observed(self, count):
        counts.append(count)
        return original(self, count)
    monkeypatch.setattr(collector.HashReader, "read", observed)
    collector.collect(root, output)
    assert counts and all(0 < count <= 16 * 1024 for count in counts)
    reader = collector.HashReader(io.BytesIO(b"small"))
    with pytest.raises(collector.SnapshotRejected):
        reader.read(-1)
    with pytest.raises(collector.SnapshotRejected):
        reader.read(collector.BLOCK_BYTES + 1)
    assert reader.read(0) == b""


@pytest.mark.parametrize("kind", ["single", "total"])
def test_strict_source_size_bounds_fail_before_archive(tmp_path, monkeypatch, kind):
    root, output = fixture(tmp_path)
    monkeypatch.setattr(collector, "MAX_FILE_BYTES" if kind == "single" else "MAX_TOTAL_BYTES", 10)
    with pytest.raises(collector.SnapshotRejected):
        collector.collect(root, output)
    assert not output.exists()


def test_unknown_errors_print_only_class_and_no_private_paths(tmp_path, capsys):
    root, output = fixture(tmp_path)
    (root / collector.GATES[0]).unlink()
    assert collector.main(["--root", str(root), "--output", str(output)]) == 1
    captured = capsys.readouterr()
    assert json.loads(captured.err)["reason"] == "FileNotFoundError"
    assert str(root) not in captured.err and "secret" not in captured.err
