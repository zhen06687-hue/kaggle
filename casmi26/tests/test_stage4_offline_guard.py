"""Disposable native CPU guard probes and synthetic report-contract fixtures.

No test executes trained CUDA inference. A schema fixture with authored CUDA
flags is never an actual GPU400 proof; native smoke explicitly reports false.
The shared, previously validated Stage3 seccomp helper remains unchanged.
"""
from copy import deepcopy
import errno
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import polars as pl
import pytest

from src.utils import offline_guard
from src.inference.submission import validate_submission
from stage4_properties_fixture import attach_properties_overlay

PROJECT = Path(__file__).resolve().parents[1]
LAUNCHER = PROJECT / "scripts/run_stage4_offline_guard.py"
HELPER = PROJECT / "src/utils/offline_guard.py"
SHA = "a" * 64


def launcher():
    spec = importlib.util.spec_from_file_location("stage4_guard_under_test", LAUNCHER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def launch(proof, *args):
    return subprocess.run([sys.executable, str(LAUNCHER), "--proof", str(proof), *args],
        capture_output=True, text=True, timeout=45)


def test_native_smoke_has_real_libc_dns_and_proc_probes_but_no_gpu400_claim(tmp_path):
    before = offline_guard.proc_seccomp_status()
    path = tmp_path / "proof.json"
    result = launch(path, "--smoke-test")
    assert result.returncode == 0, (result.stdout, result.stderr)
    proof = json.loads(path.read_text())
    assert proof["format"] == "casmi26-stage4-native-offline-proof-v1"
    assert proof["status"] == "GUARD_SMOKE_PASSED"
    assert proof["external_guard_verified"] and proof["native_network_isolation_verified"]
    assert proof["pid"] == proof["observed_child_pid"]
    assert proof["proc_status_after"]["Seccomp_filters"] > proof["proc_status_before"]["Seccomp_filters"]
    assert proof["proc_status_after"]["NoNewPrivs"] == 1
    assert proof["proc_status_after_execution"]["Seccomp"] == 2
    assert proof["scientific_modules_loaded_before_filter"] == []
    assert proof["inherited_socket_descriptors"] == []
    assert proof["same_process_filter_reverified"]
    for family in ("AF_INET", "AF_INET6"):
        assert proof["native_libc_probes_before_target_imports"][family] == {
            "returncode": -1, "errno": errno.EPERM, "denied_by_os": True}
    assert proof["native_libc_probes_before_target_imports"]["AF_UNIX_socketpair"]["local_roundtrip_verified"]
    assert proof["native_libc_probes_before_target_imports"]["AF_UNIX_SEQPACKET_driver_IPC"]["connect_verified"]
    dns = proof["native_libc_dns_probe_before_target_imports"]
    assert dns["used_libc_direct"] and dns["python_socket_audit_bypassed"]
    assert dns["numeric_no_dns_control"]["gai_returncode"] == 0
    assert type(dns["reserved_name_lookup"]["gai_returncode"]) is int
    assert dns["resolver_failure_alone_proves_network_denial"] is False
    assert dns["local_name_resolution_can_succeed_without_network"] is True
    assert proof["actual_test_inference_executed"] is False
    assert proof["actual_400_assertions_passed"] is False
    assert "whole_fresh_process_wall_seconds" not in proof
    assert proof["helper_source_sha256"] == offline_guard.file_sha256(HELPER)
    assert offline_guard.proc_seccomp_status() == before


def test_missing_native_library_cannot_reuse_a_stale_success(tmp_path):
    path = tmp_path / "proof.json"
    path.write_text(json.dumps({"status": "ACTUAL_400_OS_OFFLINE_INFERENCE_VERIFIED", "actual_400_assertions_passed": True}))
    result = launch(path, "--smoke-test", "--libseccomp", str(tmp_path / "absent.so"))
    assert result.returncode != 0
    proof = json.loads(path.read_text())
    assert proof["status"] == "GUARD_OR_INFERENCE_FAILED"
    assert proof["external_guard_verified"] is False and proof["native_network_isolation_verified"] is False
    assert proof["actual_400_assertions_passed"] is False
    assert proof["error_class"] == "GuardUnavailable"
    assert "whole_fresh_process_wall_seconds" not in proof


def test_actual_branch_requires_sha_and_cannot_overwrite_input_or_bundle(tmp_path):
    test = tmp_path / "test.parquet"; test.write_bytes(b"preserve actual input")
    common = ["--bundle-root", str(tmp_path / "bundle"), "--dependency-root", str(tmp_path / "deps"),
        "--test-path", str(test), "--output-path", str(tmp_path / "out.csv")]
    assert launch(tmp_path / "proof.json", *common).returncode != 0
    assert launch(test, *common, "--bundle-manifest-sha256", SHA).returncode != 0
    args = common[:-1] + [str(tmp_path / "bundle/out.csv"), "--bundle-manifest-sha256", SHA]
    assert launch(tmp_path / "proof.json", *args).returncode != 0
    assert test.read_bytes() == b"preserve actual input"


def test_native_guard_rejects_invalid_chemistry_capacity_before_starting_guard(tmp_path):
    proof = tmp_path / "proof.json"
    result = launch(proof, "--smoke-test", "--chemistry-workers", "21")
    assert result.returncode != 0
    assert not proof.exists()


def test_failed_actual_target_never_counts_an_exit_or_old_report_as_gpu400(tmp_path):
    path = tmp_path / "proof.json"
    path.write_text(json.dumps({"status": "OLD_SUCCESS", "actual_400_assertions_passed": True}))
    result = launch(path, "--bundle-root", str(tmp_path / "missing_bundle"),
        "--dependency-root", str(tmp_path / "deps"), "--test-path", str(tmp_path / "test.parquet"),
        "--output-path", str(tmp_path / "out.csv"), "--bundle-manifest-sha256", SHA)
    assert result.returncode != 0
    proof = json.loads(path.read_text())
    assert proof["status"] == "GUARD_OR_INFERENCE_FAILED"
    assert proof["actual_test_inference_executed"] is False
    assert proof["actual_400_assertions_passed"] is False
    assert not (tmp_path / "out.csv").exists()


def source_fixture(tmp_path, module):
    root = tmp_path / "bundle"
    records = []
    for relative in ("src/inference/stage4_bundle.py", "src/utils/offline_guard.py", "scripts/run_stage4_offline_guard.py",
                     "src/pipeline/stage4_parallel.py"):
        source = PROJECT / relative
        dest = root / relative; dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(source.read_bytes())
        records.append(dict(path=relative, role="source", size_bytes=dest.stat().st_size, sha256=offline_guard.file_sha256(dest)))
    manifest = dict(format="casmi26-stage4-loose-offline-v1", formal_training_and_cv_verified=True,
        public_commit_shortcut_allowed=False, fallback_predictions_allowed=False, files=records)
    attach_properties_overlay(root, manifest)
    path = root / "stage4_bundle_manifest.json"; path.write_text(json.dumps(manifest))
    test = tmp_path / "test.parquet"; test.write_bytes(b"synthetic binding bytes, not test spectra")
    return SimpleNamespace(bundle_root=root, test_path=test, bundle_manifest_sha256=offline_guard.file_sha256(path))


def test_native_entry_helper_and_wrapper_must_match_exact_packaged_sources(tmp_path):
    module = launcher(); args = source_fixture(tmp_path, module)
    proof = module._initial_bundle_bindings(args)
    assert proof["bundle_manifest_sha256"] == args.bundle_manifest_sha256
    assert proof["helper_source_sha256"] == offline_guard.file_sha256(HELPER)
    entry = args.bundle_root / "src/inference/stage4_bundle.py"
    entry.write_text("raise RuntimeError('must not execute changed entry')")
    with pytest.raises(RuntimeError, match="source snapshot is not bound"):
        module._initial_bundle_bindings(args)


def report_fixture(tmp_path):
    ids = [f"synthetic-{i}" for i in range(400)]
    test, output = tmp_path / "test.parquet", tmp_path / "submission.csv"
    pl.DataFrame({"molecule_id": ids}).write_parquet(test)
    pl.DataFrame({"molecule_id": ids, "smiles": ["CCO"] * 400}).write_csv(output)
    validation = validate_submission(output, ids, csv_path=output)
    initial = {"actual_test_sha256": offline_guard.file_sha256(test), "bundle_manifest_sha256": SHA,
               "chemistry_worker_source_sha256": "c" * 64,
               "catalogue_mass_overlay_sha256": "d" * 64, "catalogue_properties_overlay_sha256": "e" * 64,
               "catalogue_mass_overlay_policy": "serialized_structure_properties_overlay_v1",
               "catalogue_fingerprint_policy": "frozen_model_mechanics_retained_v1"}
    bundle = tmp_path / "bundle"
    worker = dict(pid=12345, readonly_mmap=True, cuda_initialized=False, python_ip_audit_guard_installed=True,
                  module_origin=str(bundle / "src/pipeline/stage4_parallel.py"), module_source_sha256="c" * 64)
    report = dict(status="STAGE4_FULL_INFERENCE_COMPLETED", model_scope="5fold_ensemble", test_molecules=400, test_spectra=400,
        actual_inference_molecules=400, fallback_molecules=0, all_current_test_molecules_inferred=True,
        public_commit_shortcut_used=False, actual_cuda_scoring_verified=True, submission_validation=validation,
        actual_test_sha256=initial["actual_test_sha256"], submission_sha256=offline_guard.file_sha256(output),
        **{key: initial[key] for key in ("catalogue_mass_overlay_sha256", "catalogue_properties_overlay_sha256",
            "catalogue_mass_overlay_policy", "catalogue_fingerprint_policy")},
        execution_environment=dict(fresh_python_process=True, python_target_executed="3.13", cpu_only_torch=False,
            cuda_available=True, torch_provider="system_cuda", system_cuda_torch_preserved=True, inference_device="cuda",
            module_origins_verified={k: True for k in ("numpy", "polars", "pyarrow", "rdkit", "numba", "llvmlite", "PIL", "torch", "scipy", "lightgbm")}),
        bundle_verification={"verified": True, "manifest_sha256": SHA}, kaggle_submitted=False,
        parallel_execution={"chemistry_pool": dict(requested_workers=20, max_workers=20, start_method="spawn",
            tasks_submitted=400, tasks_completed=400, failures=0, worker_initializations=[worker],
            actual_initialized_worker_count=1)},
        network_guard={"native_network_isolation_verified": False})
    args = SimpleNamespace(output_path=output, test_path=test, bundle_root=bundle, chemistry_workers=20)
    return args, initial, report


@pytest.mark.parametrize("change", [
    lambda p: p.update(requested_workers=4),
    lambda p: p.update(start_method="fork"),
    lambda p: p.update(tasks_completed=399),
    lambda p: p.update(failures=1),
    lambda p: p["worker_initializations"][0].update(readonly_mmap=False),
    lambda p: p["worker_initializations"][0].update(cuda_initialized=True),
    lambda p: p["worker_initializations"][0].update(python_ip_audit_guard_installed=False),
    lambda p: p["worker_initializations"][0].update(module_source_sha256="d"*64),
    lambda p: p["worker_initializations"][0].update(module_origin="/tmp/unverified/stage4_parallel.py"),
    lambda p: p.update(actual_initialized_worker_count=20),
])
def test_native_actual_report_requires_real_source_bound_parallel_cpu_evidence(tmp_path, change):
    module = launcher(); args, initial, report = report_fixture(tmp_path)
    change(report["parallel_execution"]["chemistry_pool"])
    args.output_path.with_name(module.REPORT_NAME).write_text(json.dumps(report))
    with pytest.raises(RuntimeError, match="CPU chemistry parallel execution"):
        module._validate_real_result(args, {}, 0, initial)


@pytest.mark.parametrize("change", [
    lambda r: r.update(status="STAGE3_OFFLINE_INFERENCE_COMPLETED"),
    lambda r: r.update(test_molecules=3),
    lambda r: r.update(actual_inference_molecules=3),
    lambda r: r.update(fallback_molecules=397),
    lambda r: r.update(public_commit_shortcut_used=True),
    lambda r: r.update(actual_cuda_scoring_verified=False),
    lambda r: r["submission_validation"]["assertions"].update(csv_roundtrip_integrity=False),
    lambda r: r["execution_environment"].update(python_target_executed="3.12"),
    lambda r: r["execution_environment"].update(system_cuda_torch_preserved=False),
    lambda r: r["bundle_verification"].update(manifest_sha256="b"*64),
    lambda r: r.update(actual_test_sha256="b"*64),
    lambda r: r.update(submission_sha256="b"*64),
])
def test_authored_report_contract_rejects_partial_or_unbound_execution(tmp_path, change):
    module = launcher(); args, initial, report = report_fixture(tmp_path)
    change(report)
    args.output_path.with_name(module.REPORT_NAME).write_text(json.dumps(report))
    with pytest.raises(RuntimeError, match="400-molecule inference checks"):
        module._validate_real_result(args, {}, 0, initial)


def test_independent_csv_replay_catches_invalid_rows_despite_authored_success_flags(tmp_path):
    module = launcher(); args, initial, report = report_fixture(tmp_path)
    pl.DataFrame({"molecule_id": ["synthetic-0"], "smiles": ["CCO"]}).write_csv(args.output_path)
    report["submission_sha256"] = offline_guard.file_sha256(args.output_path)
    args.output_path.with_name(module.REPORT_NAME).write_text(json.dumps(report))
    with pytest.raises(ValueError, match="exact_query_id_coverage"):
        module._validate_real_result(args, {}, 0, initial)


def test_stale_application_report_is_not_fresh_actual_inference(tmp_path):
    module = launcher(); args, initial, report = report_fixture(tmp_path)
    path = args.output_path.with_name(module.REPORT_NAME); path.write_text(json.dumps(report))
    with pytest.raises(RuntimeError, match="Fresh actual inference report"):
        module._validate_real_result(args, {}, path.stat().st_mtime_ns + 1, initial)
