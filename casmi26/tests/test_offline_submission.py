import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import ModuleType, SimpleNamespace
import zipfile

import nbformat
import polars as pl
import pytest

from src.evaluation.metrics import SubmissionValidationError
from src.inference.bundle import locate_bundle, materialize_bundle, verify_bundle
from src.inference.submission import ASSERTION_NAMES, validate_submission, write_submission


def test_ten_assertions_use_actual_ids_and_roundtrip(tmp_path):
    actual_ids = ["replacement-alpha", "replacement-beta"]
    predictions = pl.DataFrame({"molecule_id": actual_ids, "smiles": ["CCO;CCN", "CC(=O)C"]})
    path = tmp_path / "submission.csv"
    report = write_submission(predictions, actual_ids, path)
    assert report["all_passed"] and report["assertions_count"] == 10
    assert tuple(report["assertions"]) == ASSERTION_NAMES
    assert all(report["assertions"].values())
    assert pl.read_csv(path).equals(predictions)
    assert report["candidate_count_min"] == 1 and report["candidate_count_max"] == 2


@pytest.mark.parametrize("predictions,ids,failed", [
    ({"molecule_id": ["new-a"], "smiles": ["CCO"], "score": [1.]}, ["new-a"], "exact_two_column_schema"),
    ({"molecule_id": ["new-a"], "smiles": [None]}, ["new-a"], "nonempty_string_values"),
    ({"molecule_id": ["new-a", "new-a"], "smiles": ["CCO", "CCN"]}, ["new-a"], "unique_molecule_ids"),
    ({"molecule_id": ["example-id"], "smiles": ["CCO"]}, ["replacement-id"], "exact_query_id_coverage"),
    ({"molecule_id": ["new-a"], "smiles": ["CCO;;CCN"]}, ["new-a"], "one_to_twenty_five_nonempty_candidates"),
    ({"molecule_id": ["new-a"], "smiles": [";".join(["CCO"] * 26)]}, ["new-a"], "one_to_twenty_five_nonempty_candidates"),
    ({"molecule_id": ["new-a"], "smiles": ["invalid SMILES"]}, ["new-a"], "all_candidates_have_valid_identity"),
    ({"molecule_id": ["new-a"], "smiles": ["CC(=O)C;C=C(O)C"]}, ["new-a"], "unique_canonical_candidates_per_molecule"),
])
def test_invalid_submissions_fail_specific_assertion(predictions, ids, failed):
    with pytest.raises(SubmissionValidationError, match=failed):
        validate_submission(pl.DataFrame(predictions), ids)


def test_written_csv_corruption_is_rejected(tmp_path):
    predictions = pl.DataFrame({"molecule_id": ["new-a"], "smiles": ["CCO"]})
    altered = tmp_path / "altered.csv"
    altered.write_text("molecule_id,smiles\nnew-a,CCN\n")
    with pytest.raises(SubmissionValidationError, match="csv_roundtrip_integrity"):
        validate_submission(predictions, ["new-a"], csv_path=altered)


def test_numeric_looking_replacement_ids_preserve_leading_zeroes(tmp_path):
    frame = pl.DataFrame({"molecule_id": ["0001", "0002"], "smiles": ["CCO", "CCN"]})
    path = tmp_path / "submission.csv"
    report = write_submission(frame, ["0001", "0002"], path)
    assert report["all_passed"]
    assert validate_submission(path, ["0001", "0002"])["molecules"] == 2


def install_fake_predictor(monkeypatch, seen):
    pipeline_package = ModuleType("src.pipeline")
    pipeline_package.__path__ = []
    stage2 = ModuleType("src.pipeline.stage2")
    def predict(spectra, library, allowed_reference_ids, **kwargs):
        seen.append((spectra, list(allowed_reference_ids), kwargs))
        return ["CC(=O)C", "C=C(O)C", "CCO"]
    stage2.predict_molecule = predict
    retrieval_package = ModuleType("src.retrieval")
    retrieval_package.__path__ = []
    spectral = ModuleType("src.retrieval.spectral_library")
    spectral.SpectrumLibrary = lambda path: SimpleNamespace(
        index_path=Path(path), metadata=pl.read_parquet(Path(path) / "metadata.parquet"))
    for name, value in (("src.pipeline", pipeline_package), ("src.pipeline.stage2", stage2),
                        ("src.retrieval", retrieval_package), ("src.retrieval.spectral_library", spectral)):
        monkeypatch.setitem(sys.modules, name, value)


def test_offline_runner_groups_replacement_ids_and_drops_truth_columns(tmp_path, monkeypatch):
    from src.inference.pipeline import run_inference
    seen = []
    install_fake_predictor(monkeypatch, seen)
    bundle = tmp_path / "bundle"
    (bundle / "index").mkdir(parents=True)
    index_keys = ["LFQSCWFLJHTTHZ", "QUSNBJAOOMFDIB", "LFQSCWFLJHTTHZ"]
    pl.DataFrame({"row_id": [7, 9, 12], "tautomer_inchikey14": index_keys}).write_parquet(bundle / "index/metadata.parquet")
    query = pl.DataFrame({"molecule_id": ["hidden-z", "hidden-q", "hidden-z"],
        "spectrum_id": ["s-a", "s-b", "s-c"], "ms2_mzs": [[10., 20.]] * 3,
        "ms2_normalized_intensities": [[1., .1]] * 3, "precursor_mz": [59., 60., 59.],
        "adduct": ["[M+H]+"] * 3, "normalized_smiles": ["PRIVATE_TRUTH"] * 3,
        "exact_neutral_mass": [999.] * 3, "precursor_error_ppm": [0.] * 3,
        "tautomer_inchikey14": ["PRIVATE_TEST_KEY"] * 3})
    query_path = tmp_path / "current_test.parquet"
    query.write_parquet(query_path)
    output = tmp_path / "submission.csv"
    report = run_inference(bundle, query_path, output,
        config={"pipeline_config": {"variant": "entropy_multi_analog"}})
    result = pl.read_csv(output)
    assert result["molecule_id"].to_list() == ["hidden-z", "hidden-q"]
    assert result["smiles"].to_list() == ["CC(=O)C;CCO"] * 2
    assert [len(item[0]) for item in seen] == [2, 1]
    for spectra, references, kwargs in seen:
        assert references == [7, 9, 12] and kwargs["enable_analog"] is True
        assert kwargs["candidate_keys"] == set(index_keys)
        assert "PRIVATE_TEST_KEY" not in kwargs["candidate_keys"]
        assert not ({"molecule_id", "normalized_smiles", "exact_neutral_mass", "precursor_error_ppm", "tautomer_inchikey14"} & set(spectra[0]))
    assert seen[0][2]["candidate_keys"] is seen[1][2]["candidate_keys"]
    assert report["known_training_structures"] == 2
    assert report["test_molecules"] == 2 and report["test_spectra"] == 3
    assert report["submission_validation"]["assertions_count"] == 10
    assert report["scores"] == {"cv": None, "leaderboard": None}


def packager_module():
    path = Path(__file__).resolve().parents[1] / "scripts/prepare_kaggle_dataset.py"
    spec = importlib.util.spec_from_file_location("casmi_offline_packager_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_package_inputs(tmp_path, monkeypatch):
    packager = packager_module()
    project = tmp_path / "repo/casmi26"
    project.mkdir(parents=True)
    for filename in packager.SOURCE_ALLOWLIST:
        path = project / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# allowlisted inference source\n")
    lock = [name + ("==2026.3.3" if name == "rdkit" else "==1.0") for name in packager.RUNTIME_PACKAGES]
    (project / "requirements_lock.txt").write_text("\n".join(lock) + "\n")
    (project / "secrets.env").write_text("DO_NOT_PACKAGE=secret\n")
    index = tmp_path / "index"
    index.mkdir()
    for filename in packager.INDEX_ALLOWLIST:
        (index / filename).write_bytes(b"minimal index fixture")
    (index / "ground_truth.parquet").write_bytes(b"must not enter the bundle")
    (index / "test.parquet").write_bytes(b"must not enter the bundle")
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    (wheels / "fixture-1.0-py3-none-any.whl").write_bytes(b"wheel fixture; pip resolution is mocked")
    config = tmp_path / "production.json"
    config.write_text(json.dumps({"pipeline_config": {"variant": "entropy_multi_analog"}}))
    commands = []
    monkeypatch.setattr(packager.subprocess, "run", lambda command, **kwargs: commands.append(command))
    monkeypatch.setattr(packager.subprocess, "check_output", lambda *args, **kwargs: "fixture-revision")
    return packager, project, index, wheels, config, commands


def test_packaging_allowlist_excludes_truth_credentials_and_cached_test(tmp_path, monkeypatch):
    packager, project, index, wheels, config, commands = fake_package_inputs(tmp_path, monkeypatch)
    output = tmp_path / "offline-bundle"
    result = packager.prepare_bundle(index, output, config, project=project, wheelhouse=wheels)
    assert result["files"] > 0
    assert commands and all("--no-index" in command for command in commands)
    verified = verify_bundle(output)
    assert verified["verified"]
    names = {path.name for path in output.rglob("*") if path.is_file()}
    assert not {"ground_truth.parquet", "test.parquet", "secrets.env"} & names
    (output / "src/inference/pipeline.py").write_text("tampered source\n")
    with pytest.raises(ValueError, match="checksum"):
        verify_bundle(output)


def test_packaging_refuses_output_inside_repository(tmp_path, monkeypatch):
    packager, project, index, wheels, config, _ = fake_package_inputs(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="outside the Git"):
        packager.prepare_bundle(index, project / "bundle", config, project=project, wheelhouse=wheels)


def test_bundle_rejects_unlisted_assets_and_path_traversal(tmp_path, monkeypatch):
    packager, project, index, wheels, config, _ = fake_package_inputs(tmp_path, monkeypatch)
    output = tmp_path / "offline-bundle"
    packager.prepare_bundle(index, output, config, project=project, wheelhouse=wheels)
    (output / "cached_predictions.csv").write_text("not permitted\n")
    with pytest.raises(ValueError, match="unlisted"):
        verify_bundle(output)
    manifest_path = output / "bundle_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"][0]["path"] = "../outside.py"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Unsafe"):
        verify_bundle(output)


def test_flat_upload_archive_preserves_all_runtime_payloads(tmp_path, monkeypatch):
    packager, project, index, wheels, config, _ = fake_package_inputs(tmp_path, monkeypatch)
    output, upload = tmp_path / "offline-bundle", tmp_path / "flat-upload"
    packager.prepare_bundle(index, output, config, project=project, wheelhouse=wheels)
    result = packager.prepare_upload_archive(output, upload)
    assert {path.name for path in upload.iterdir()} == {"runtime_archive.json", "casmi26-runtime.zip"}
    wrapper = json.loads((upload / "runtime_archive.json").read_text())
    assert wrapper["sha256"] == packager.sha256(upload / "casmi26-runtime.zip")
    assert result["runtime_files"] == len(json.loads((output / "bundle_manifest.json").read_text())["files"])
    with zipfile.ZipFile(upload / "casmi26-runtime.zip") as archive:
        assert "src/inference/pipeline.py" in archive.namelist()
        assert "index/metadata.parquet" in archive.namelist()
        assert "bundle_manifest.json" in archive.namelist()
        assert "index/test.parquet" not in archive.namelist()
        assert sum(info.file_size for info in archive.infolist()) == wrapper["uncompressed_bytes"]


def actual_autoexpanded_layout(tmp_path, monkeypatch):
    packager, project, index, wheels, config, _ = fake_package_inputs(tmp_path, monkeypatch)
    original, flat = tmp_path / "original-runtime", tmp_path / "flat"
    packager.prepare_bundle(index, original, config, project=project, wheelhouse=wheels)
    packager.prepare_upload_archive(original, flat)
    inputs = tmp_path / "kaggle-input"
    dataset = inputs / "private-assets"
    expanded = dataset / "casmi26-runtime"
    shutil.copytree(original, expanded)
    shutil.copy2(flat / "runtime_archive.json", dataset / "runtime_archive.json")
    # This reproduces the observed Kaggle v2 file listing exactly: wrapper at
    # dataset root, complete runtime in archive-stem directory, ZIP absent.
    assert not (dataset / "casmi26-runtime.zip").exists()
    return packager, inputs, dataset, expanded


def notebook_discovery_helpers():
    path = Path(__file__).resolve().parents[1] / "notebooks/stage2_offline_infer.ipynb"
    notebook = nbformat.read(path, as_version=4)
    parsed = ast.parse(next(cell.source for cell in notebook.cells if cell.cell_type == "code"))
    names = {"file_sha256", "_bundle_record", "_upload_wrapper", "_materialize_archive", "locate_bundle", "materialize_bundle"}
    definitions = [node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in definitions} == names
    namespace = {"Path": Path, "hashlib": hashlib, "json": json, "re": re,
                 "shutil": shutil, "zipfile": zipfile, "BUNDLE_FORMAT": "casmi26-stage2-offline-v1"}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace, definitions


def test_kaggle_autoexpanded_archive_is_one_runtime_not_two(tmp_path, monkeypatch):
    _, inputs, dataset, expanded = actual_autoexpanded_layout(tmp_path, monkeypatch)
    assert locate_bundle(input_root=inputs) == expanded
    assert materialize_bundle(dataset) == expanded
    assert locate_bundle(configured_root=dataset) == expanded
    assert verify_bundle(expanded)["verified"]
    notebook, _ = notebook_discovery_helpers()
    assert notebook["locate_bundle"](input_root=inputs) == expanded
    assert notebook["materialize_bundle"](dataset) == expanded


def test_discovery_rejects_genuinely_different_runtime_identities(tmp_path, monkeypatch):
    packager, inputs, _, expanded = actual_autoexpanded_layout(tmp_path, monkeypatch)
    other_source = tmp_path / "other-source"
    shutil.copytree(expanded, other_source)
    config = other_source / "config.json"
    config.write_text(json.dumps({"pipeline_config": {"variant": "different-runtime"}}))
    manifest_path = other_source / "bundle_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    item = next(item for item in manifest["files"] if item["path"] == "config.json")
    item.update(size_bytes=config.stat().st_size, sha256=packager.sha256(config))
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    other_flat = tmp_path / "other-flat"
    packager.prepare_upload_archive(other_source, other_flat)
    other_dataset = inputs / "different-assets"
    shutil.copytree(other_source, other_dataset / "casmi26-runtime")
    shutil.copy2(other_flat / "runtime_archive.json", other_dataset / "runtime_archive.json")
    for resolve in (locate_bundle, notebook_discovery_helpers()[0]["locate_bundle"]):
        with pytest.raises(ValueError, match="multiple distinct"):
            resolve(input_root=inputs)


def test_expanded_wrapper_with_mismatched_manifest_hash_is_rejected(tmp_path, monkeypatch):
    _, inputs, dataset, _ = actual_autoexpanded_layout(tmp_path, monkeypatch)
    wrapper_path = dataset / "runtime_archive.json"
    wrapper = json.loads(wrapper_path.read_text())
    wrapper["bundle_manifest_sha256"] = "0" * 64
    wrapper_path.write_text(json.dumps(wrapper))
    with pytest.raises(ValueError, match="multiple distinct"):
        locate_bundle(input_root=inputs)


def test_flat_archive_still_materializes_when_server_does_not_expand_it(tmp_path, monkeypatch):
    packager, project, index, wheels, config, _ = fake_package_inputs(tmp_path, monkeypatch)
    bundle, upload = tmp_path / "original", tmp_path / "flat"
    packager.prepare_bundle(index, bundle, config, project=project, wheelhouse=wheels)
    packager.prepare_upload_archive(bundle, upload)
    result = materialize_bundle(upload, working_root=tmp_path / "working")
    assert result.is_relative_to(tmp_path / "working")
    assert verify_bundle(result)["verified"]


def test_notebook_embeds_identical_safe_discovery_helpers():
    import src.inference.bundle as bundle_module
    _, notebook_nodes = notebook_discovery_helpers()
    module = ast.parse(Path(bundle_module.__file__).read_text())
    definitions = {node.name: node for node in module.body if isinstance(node, ast.FunctionDef)}
    for node in notebook_nodes:
        assert ast.dump(node) == ast.dump(definitions[node.name])


def test_notebook_is_unexecuted_and_bootstraps_with_no_index():
    path = Path(__file__).resolve().parents[1] / "notebooks/stage2_offline_infer.ipynb"
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert len(code_cells) == 2 and all(not cell.outputs and cell.execution_count is None for cell in code_cells)
    source = "\n".join(cell.source for cell in code_cells)
    assert '"--no-index"' in source and '"--find-links"' in source
    assert 'str(BUNDLE_ROOT / "src/inference/worker.py")' in source
    assert 'subprocess.run([sys.executable' in source
    assert 'from src.inference.pipeline import' not in code_cells[1].source
    assert notebook.metadata["kaggle"]["isInternetEnabled"] is False
    for cell in code_cells:
        compile(cell.source, str(path), "exec")


def fake_worker_runtime(tmp_path, *, include_module=True):
    bundle = tmp_path / "bundle"
    dependencies = tmp_path / "dependencies"
    bundle.mkdir()
    dependencies.mkdir()
    (bundle / "offline_requirements.txt").write_text("numpy==2.5.5\n")
    metadata = dependencies / "numpy-2.5.5.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Metadata-Version: 2.1\nName: numpy\nVersion: 2.5.5\n")
    if include_module:
        package = dependencies / "numpy"
        package.mkdir()
        (package / "__init__.py").write_text("__version__ = '2.5.5'\n")
    worker = Path(__file__).resolve().parents[1] / "src/inference/worker.py"
    command = [sys.executable, str(worker), "--bundle-root", str(bundle),
        "--dependency-root", str(dependencies), "--check-environment-only"]
    return bundle, dependencies, command


def test_fresh_worker_ignores_preloaded_kernel_numpy(tmp_path, monkeypatch):
    # Tiny stand-in distributions test process/module isolation without loading
    # a spectrum library or additional native numerical modules in the child.
    _, dependencies, command = fake_worker_runtime(tmp_path)
    stale = ModuleType("numpy")
    stale.__version__ = "old-kernel-version"
    monkeypatch.setitem(sys.modules, "numpy", stale)
    completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=15)
    result = json.loads(completed.stdout)
    assert result["fresh_python_process"]
    assert result["pinned_distributions"] == {"numpy": "2.5.5"}
    assert result["module_origins_within_dependency_root"] == {"numpy": True}
    assert sys.modules["numpy"].__version__ == "old-kernel-version"


def test_worker_rejects_missing_pinned_local_distribution(tmp_path):
    _, dependencies, command = fake_worker_runtime(tmp_path)
    (dependencies / "numpy-2.5.5.dist-info/METADATA").write_text(
        "Metadata-Version: 2.1\nName: numpy\nVersion: 0.0.1\n")
    completed = subprocess.run(command, capture_output=True, text=True, timeout=15)
    assert completed.returncode != 0
    assert "does not match the pinned runtime" in completed.stderr


def test_worker_rejects_global_module_even_with_matching_version(tmp_path):
    _, _, command = fake_worker_runtime(tmp_path, include_module=False)
    foreign = tmp_path / "foreign"
    (foreign / "numpy").mkdir(parents=True)
    (foreign / "numpy/__init__.py").write_text("__version__ = '2.5.5'\n")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(foreign)
    completed = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=15)
    assert completed.returncode != 0
    assert "outside the local wheel installation" in completed.stderr
