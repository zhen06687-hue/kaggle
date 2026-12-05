import json
from pathlib import Path
import pytest

from src.pipeline.stage3_feature_artifacts import (
    FOLD_FILES, FROZEN_SOURCE_FILES, capture_evaluation_snapshot, validate_evaluation_snapshot,
    evaluation_input_paths, scientific_source_hashes,
)
from src.utils.artifacts import sha256_file


def test_real_project_frozen_source_inventory_exists_and_hashes():
    project = Path(__file__).resolve().parents[1]
    hashes = scientific_source_hashes(project)
    assert set(FROZEN_SOURCE_FILES) <= set(hashes)
    assert all(len(digest) == 64 for digest in hashes.values())
    assert "src/analog/analog_propagation.py" in hashes
    assert "src/analog/transformations.py" in hashes


def _fixture(tmp_path):
    project = tmp_path / "project"
    for name in FROZEN_SOURCE_FILES:
        path = project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# frozen source\n")
    (project / "scripts").mkdir()
    (project / "scripts/evaluate_stage3.py").write_text("class EvaluationRunner:\n    def collect(self):\n        return 1\n")
    spec = {"raw_train": "raw", "metadata": "metadata", "stage2_fold_configs": "configs",
            "candidate_db": "candidates", "stage2_index": "index", "cv_root": "cv",
            "folds": [{"fold": 0, "checkpoint": "weights", "training_audit": "audit"}], "nested": []}
    for name in ("raw", "metadata", "configs", "weights", "audit"):
        (tmp_path / name).write_bytes(name.encode())
    for name in ("candidates", "index"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "payload").write_bytes(b"immutable")
        files = {"payload": {"sha256": sha256_file(folder / "payload")}}
        if name == "index":
            files = [{"name": "payload", "sha256": sha256_file(folder / "payload")}]
        (folder / "manifest.json").write_text(json.dumps({"files": files}))
        (folder / "mutable-progress.json").write_text("ignored")
    for fold in range(5):
        folder = tmp_path / "cv" / f"fold_{fold}"
        folder.mkdir(parents=True)
        for name in FOLD_FILES:
            (folder / name).write_bytes(b"frozen parquet fixture")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(spec))
    return project, manifest, spec


def test_snapshot_allows_only_driver_wrapper_or_deployment_changes(tmp_path):
    project, manifest, _ = _fixture(tmp_path)
    snapshot = capture_evaluation_snapshot(manifest, project)
    driver = project / "scripts/evaluate_stage3.py"
    driver.write_text(driver.read_text() + "\ndef new_wrapper():\n    return 2\n")
    (project / "src/inference").mkdir()
    (project / "src/inference/deployment.py").write_text("# new deployment\n")
    current = validate_evaluation_snapshot(snapshot, manifest, project)
    assert current["fingerprint_sha256"] == snapshot["fingerprint_sha256"]
    assert current["driver_source_sha256"] != snapshot["driver_source_sha256"]
    driver.write_text(driver.read_text().replace("return 1", "return 3"))
    with pytest.raises(ValueError):
        validate_evaluation_snapshot(snapshot, manifest, project)


@pytest.mark.parametrize("path", ["raw", "metadata", "weights", "audit", "cv/fold_2/query_indices.parquet"])
def test_changed_actual_input_is_rejected(tmp_path, path):
    project, manifest, _ = _fixture(tmp_path)
    snapshot = capture_evaluation_snapshot(manifest, project)
    (tmp_path / path).write_bytes(b"changed")
    with pytest.raises(ValueError):
        validate_evaluation_snapshot(snapshot, manifest, project)


def test_manifest_payloads_are_verified_and_mutable_status_is_excluded(tmp_path):
    project, manifest, spec = _fixture(tmp_path)
    snapshot = capture_evaluation_snapshot(manifest, project)
    (tmp_path / "candidates/mutable-progress.json").write_text("changed status")
    validate_evaluation_snapshot(snapshot, manifest, project)
    assert not any("mutable-progress" in str(path) for path in evaluation_input_paths(spec, tmp_path))
    (tmp_path / "candidates/payload").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="payload hash"):
        capture_evaluation_snapshot(manifest, project)


def test_payload_path_traversal_and_changed_science_are_rejected(tmp_path):
    project, manifest, spec = _fixture(tmp_path)
    snapshot = capture_evaluation_snapshot(manifest, project)
    (project / FROZEN_SOURCE_FILES[0]).write_text("# changed chemistry\n")
    with pytest.raises(ValueError):
        validate_evaluation_snapshot(snapshot, manifest, project)
    (tmp_path / "candidates/manifest.json").write_text(json.dumps({"files": {"../raw": {"sha256": "a" * 64}}}))
    with pytest.raises(ValueError, match="escapes"):
        evaluation_input_paths(spec, tmp_path)


def test_snapshot_body_tampering_is_rejected(tmp_path):
    project, manifest, _ = _fixture(tmp_path)
    snapshot = capture_evaluation_snapshot(manifest, project)
    snapshot["input_files"][str(tmp_path / "raw")]["sha256"] = "a" * 64
    with pytest.raises(ValueError):
        validate_evaluation_snapshot(snapshot, manifest, project)
