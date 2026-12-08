"""Native wrapper binding/status boundaries; fixtures never claim real400."""
import importlib.util
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from src.inference import stage5_native_offline as N

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("stage5_native_wrapper_test", ROOT / "scripts/run_stage5_offline_guard.py")
W = importlib.util.module_from_spec(spec)
spec.loader.exec_module(W)


def test_exact_existing_helper_loaded_without_importing_repository_package_again():
    path = ROOT / "src/utils/offline_guard.py"
    assert N.sha(path) == N.HELPER_SHA256 == W.HELPER_SHA256
    assert N.load_helper(path).file_sha256(path) == N.HELPER_SHA256


def _bound_bundle(tmp_path):
    bundle = tmp_path / "bundle"; bundle.mkdir()
    names = ("src/utils/offline_guard.py", "scripts/run_stage5_offline_guard.py",
        "src/inference/stage5_native_offline.py", "src/inference/stage5_bundle.py",
        "src/inference/stage5_runtime.py", "src/pipeline/stage4_parallel.py")
    files = []
    for name in names:
        target = bundle / name; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
        files.append({"path": name, "role": "source", "sha256": N.sha(target), "size_bytes": target.stat().st_size})
    manifest = bundle / "stage5_bundle_manifest.json"
    manifest.write_text(json.dumps({"format": "casmi26-stage5-loose-offline-v1", "model_scope": "5fold_ensemble",
        "python_target": "3.13", "release_stage": "development_rehearsal", "files": files}))
    test = tmp_path / "test.fixture"; test.write_bytes(b"observed-input-binding-fixture")
    return SimpleNamespace(bundle_root=bundle, bundle_manifest_sha256=N.sha(manifest), test_path=test,
        helper_path=ROOT / "src/utils/offline_guard.py")


def test_stage5_development_bundle_is_bound_for_actual_rehearsal_without_fake_formal_claim(tmp_path):
    args = _bound_bundle(tmp_path)
    h = W.helper(args.helper_path)
    manifest, binding = W.initial_bindings(args, h)
    assert manifest["release_stage"] == "development_rehearsal"
    assert binding["helper_source_sha256"] == N.HELPER_SHA256
    assert binding["native_worker_module_sha256"] == N.sha(ROOT / "src/inference/stage5_native_offline.py")
    assert binding["actual_test_sha256"] == N.sha(args.test_path)


def test_unbound_stage5_entry_and_changed_helper_are_rejected(tmp_path):
    args = _bound_bundle(tmp_path)
    h = W.helper(args.helper_path)
    (args.bundle_root / "src/inference/stage5_bundle.py").write_text("# tampered fixture\n")
    with pytest.raises(h.GuardRejected, match="unbound"):
        W.initial_bindings(args, h)
    other = tmp_path / "wrong-helper.py"; other.write_text("# not the audited helper\n")
    with pytest.raises(ValueError, match="exact existing"):
        N.load_helper(other)


def test_public3_or_old_stage4_report_cannot_be_native_full400_proof(tmp_path):
    args = _bound_bundle(tmp_path)
    args.output_path = tmp_path / "submission.csv"
    report = args.output_path.with_name(W.REPORT_NAME)
    report.write_text(json.dumps({"status": "STAGE5_PUBLIC3_SMOKE_COMPLETED", "actual_inference_molecules": 3,
        "fallback_molecules": 397, "test_molecules": 400}))
    h = W.helper(args.helper_path)
    with pytest.raises(h.GuardRejected, match="Actual Stage5 full400"):
        W.validate_result(args, {}, {}, h, {}, 0, N)


def test_missing_actual_spawn_worker_receipts_are_rejected():
    with pytest.raises(ValueError, match="real spawn-worker tasks"):
        N.verify_worker_receipts({"chemistry_pool": {"worker_initializations": []}}, module_sha256="a" * 64)
