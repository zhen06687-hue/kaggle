"""Readiness must fail on incomplete evidence, even when supplied files pass."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from src.pipeline.stage3_readiness import (
    REQUIRED_ARTIFACTS, classify_hardware, main, probe_hardware,
    remap_artifact_path, validate_stage1_artifacts,
)


@pytest.fixture
def complete_artifacts(tmp_path):
    root = tmp_path / "persistent"
    entries = []
    for relative in sorted(REQUIRED_ARTIFACTS):
        payload = ("fixture:" + relative).encode()
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        source = ("/old/competition/data/" + path.name if relative.startswith("raw/")
                  else "/old/artifacts/" + relative)
        entries.append({"path": source, "size_bytes": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest()})
    return root, {"schema_version": 1, "storage_root": "/old/artifacts", "files": entries}


def test_full_frozen_manifest_streams_all_35_hashes(complete_artifacts):
    root, manifest = complete_artifacts
    result = validate_stage1_artifacts(manifest, root, chunk_size=3)
    assert result["ready"] is True
    assert result["all_required_hashes_verified"] is True
    assert result["required_count"] == result["verified_count"] == 35
    assert result["status_counts"] == {"verified": 35}
    assert result["scope"] == "frozen_stage1_artifact_integrity_only"


def test_same_size_corruption_fails_hash_check(complete_artifacts):
    root, manifest = complete_artifacts
    path = root / "raw/train.parquet"
    path.write_bytes(b"X" * path.stat().st_size)
    result = validate_stage1_artifacts(manifest, root)
    assert result["ready"] is False
    assert result["verified_count"] == 34
    assert next(r for r in result["files"] if r["path"] == "raw/train.parquet")["status"] == "mismatch"


def test_missing_file_never_counts_as_verified(complete_artifacts):
    root, manifest = complete_artifacts
    (root / "cv_splits/fold_4/train_indices.parquet").unlink()
    result = validate_stage1_artifacts(manifest, root)
    assert not result["ready"]
    assert result["status_counts"] == {"verified": 34, "missing": 1}


def test_truncated_manifest_cannot_verify_only_its_subset(complete_artifacts):
    root, manifest = complete_artifacts
    manifest["files"].pop()
    result = validate_stage1_artifacts(manifest, root)
    assert result["verified_count"] == 34
    assert not result["ready"]
    assert result["missing_manifest_entries"]


def test_duplicate_mapped_target_fails_closed(complete_artifacts):
    root, manifest = complete_artifacts
    manifest["files"].append(copy.deepcopy(manifest["files"][0]))
    result = validate_stage1_artifacts(manifest, root)
    assert not result["ready"]
    assert any(error.startswith("duplicate_target:") for error in result["manifest_errors"])


@pytest.mark.parametrize("source", [
    "/old/artifacts/processed/../../raw/train.parquet", "raw/train.parquet",
    "/unrelated/train.parquet", "/old/artifacts/processed/not-required.parquet",
])
def test_path_mapper_rejects_traversal_and_unknown_locations(tmp_path, source):
    with pytest.raises(ValueError):
        remap_artifact_path(source, tmp_path, "/old/artifacts")


def test_target_symlink_cannot_escape_storage(complete_artifacts, tmp_path):
    root, manifest = complete_artifacts
    path = root / "raw/train.parquet"
    external = tmp_path / "outside"
    external.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(external)
    result = validate_stage1_artifacts(manifest, root)
    assert not result["ready"]
    assert "raw/train.parquet" in result["missing_manifest_entries"]
    assert result["manifest_errors"]


@pytest.mark.parametrize("change", [
    {"sha256": "not-a-hash"}, {"size_bytes": -1}, {"size_bytes": True},
])
def test_malformed_expected_metadata_blocks_ready(complete_artifacts, change):
    root, manifest = complete_artifacts
    manifest["files"][0].update(change)
    result = validate_stage1_artifacts(manifest, root)
    assert not result["ready"]
    assert result["manifest_errors"]


def test_manifest_unreadable_reports_failure_without_exception(tmp_path):
    result = validate_stage1_artifacts(tmp_path / "missing.json", tmp_path)
    assert not result["ready"]
    assert len(result["missing_manifest_entries"]) == 35


def test_hardware_missing_binary_is_cpu_but_failed_driver_blocks():
    assert classify_hardware(binary_missing=True)["mode"] == "cpu"
    assert classify_hardware(returncode=127)["mode"] == "blocked"
    assert classify_hardware(returncode=9)["mode"] == "blocked"
    assert classify_hardware(returncode=0, stdout="No devices were found")["mode"] == "blocked"
    assert classify_hardware(timed_out=True)["mode"] == "blocked"


def test_hardware_healthy_gpu_parses_actual_memory():
    result = classify_hardware(returncode=0, stdout="NVIDIA RTX 6000 Ada Generation, 49140 MiB\n")
    assert result["mode"] == "gpu"
    assert result["gpus"] == [{"name": "NVIDIA RTX 6000 Ada Generation", "memory_mib": 49140.0}]


@pytest.mark.parametrize("stdout", ["", "GPU, 0 MiB", "GPU, N/A", "GPU, 10, extra"])
def test_empty_or_malformed_success_output_is_not_gpu(stdout):
    assert classify_hardware(returncode=0, stdout=stdout)["mode"] == "blocked"


def test_probe_distinguishes_os_missing_from_timeout_and_other_errors():
    def missing(*args, **kwargs):
        raise FileNotFoundError()
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("nvidia-smi", 10)
    def permission_error(*args, **kwargs):
        raise PermissionError("not executable")
    assert probe_hardware(runner=missing)["mode"] == "cpu"
    assert probe_hardware(runner=timeout)["mode"] == "blocked"
    assert probe_hardware(runner=permission_error)["mode"] == "blocked"


def test_probe_uses_bounded_shell_free_command():
    calls = []
    def runner(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout="NVIDIA RTX 6000, 49140 MiB\n")
    assert probe_hardware(runner=runner)["mode"] == "gpu"
    command, options = calls[0]
    assert command == ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]
    assert options["timeout"] == 10
    assert "shell" not in options


def test_cli_returns_failure_for_missing_artifacts(complete_artifacts, tmp_path, capsys):
    root, manifest = complete_artifacts
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    (root / "raw/test.parquet").unlink()
    assert main(["--manifest", str(manifest_path), "--storage-root", str(root)]) == 1
    assert json.loads(capsys.readouterr().out)["ready"] is False
