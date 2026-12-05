"""Local I/O cache and Notebook/helper identity, with no CUDA or network needed."""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.inference import stage3_commit_smoke as smoke

PROJECT = Path(__file__).resolve().parents[1]


def _bundle(tmp_path):
    root = tmp_path / "bundle"
    source = root / "src/inference/worker.py"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"immutable runtime fixture\n")
    manifest = {"files": [{"path": "src/inference/worker.py", "size_bytes": source.stat().st_size,
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}]}
    (root / "stage3_bundle_manifest.json").write_text(json.dumps(manifest))
    return root


def test_notebook_embeds_exact_public_helper_and_current_three_query_contract():
    notebook = json.loads((PROJECT / "notebooks/stage3_offline_submission.ipynb").read_text())
    source = (PROJECT / "src/inference/stage3_commit_smoke.py").read_text()
    cell = "".join(notebook["cells"][2]["source"])
    tree = ast.parse(cell)
    embedded = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "COMMIT_SMOKE_HELPER_SOURCE" for target in node.targets))
    assert embedded == source
    assert hashlib.sha256(source.encode()).hexdigest() in cell
    final = "".join(notebook["cells"][3]["source"])
    assert 'report["actual_inference_molecules"] == 3' in final
    assert 'report["fallback_molecules"] == 397' in final
    assert 'report["formula_ensemble_successful_models_distribution"] == {"5": 3}' in final
    assert 'report["actual_400_inference_executed"] is False' in final
    assert 'report["full_current_test_inference_executed"] is True' in final
    assert 'report["estimated_400_total_seconds"] < 7200' in final
    for item in notebook["cells"]:
        if item["cell_type"] == "code":
            compile("".join(item["source"]), "<notebook>", "exec")
            assert item["outputs"] == [] and item["execution_count"] is None


def test_cache_copies_exact_bytes_checks_sha_in_stream_and_uses_private_modes(tmp_path):
    root = _bundle(tmp_path)
    before = {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    proof = smoke.cache_bundle_to_tmp(root, tmp_path, reserve_bytes=0)
    cached = Path(proof["bundle_root"])
    assert proof["cache_used"] is True and proof["copy_stream_sha256_verified"] is True
    assert proof["copied_bytes"] == sum(map(len, before.values()))
    assert proof["source_bundle_manifest_sha256"] == smoke.file_sha256(root / "stage3_bundle_manifest.json")
    assert {path.relative_to(cached).as_posix(): path.read_bytes() for path in cached.rglob("*") if path.is_file()} == before
    assert {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()} == before
    for path in [cached, *cached.rglob("*")]:
        assert path.stat().st_mode & 0o777 == (0o700 if path.is_dir() else 0o600)


def test_cache_insufficient_space_preserves_original_without_creating_large_outputs(tmp_path, monkeypatch):
    root = _bundle(tmp_path)
    monkeypatch.setattr(smoke.shutil, "disk_usage", lambda path: SimpleNamespace(free=10))
    proof = smoke.cache_bundle_to_tmp(root, tmp_path)
    assert proof["cache_used"] is False and proof["bundle_root"] == str(root)
    assert proof["reason"] == "insufficient_local_disk_with_reserve"
    assert proof["copied_bytes"] == 0
    assert list(tmp_path.iterdir()) == [root]


@pytest.mark.parametrize("fault", ["unlisted", "symlink", "bad_hash", "escape"])
def test_cache_rejects_inventory_or_sha_changes_without_leaving_partial_payload(tmp_path, fault):
    root = _bundle(tmp_path)
    manifest_path = root / "stage3_bundle_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if fault == "unlisted":
        (root / "unexpected.txt").write_text("not frozen")
    elif fault == "symlink":
        (root / "link").symlink_to(root / "src/inference/worker.py")
    elif fault == "bad_hash":
        manifest["files"][0]["sha256"] = "0" * 64
    else:
        manifest["files"][0]["path"] = "../outside"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        smoke.cache_bundle_to_tmp(root, tmp_path, reserve_bytes=0)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["bundle"]


@pytest.mark.parametrize("cold,loop", [(True, 3), (1, False), (float("nan"), 3), (0, float("inf")), (-1, 3), (1, 0)])
def test_timing_rejects_unmeasured_or_invalid_numbers(cold, loop):
    with pytest.raises(ValueError):
        smoke._timing({"cold_start_seconds": cold, "inference_loop_elapsed_seconds": loop}, 10)
