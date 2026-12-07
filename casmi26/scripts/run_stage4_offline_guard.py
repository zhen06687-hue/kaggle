#!/usr/bin/env python3
"""Run the actual Python3.13 bundle in a fresh, native-IP-isolated child.

The parent forwards bounded stdout chunks and records whole child-process wall
time only after actual 400-molecule inference and independent ten-check replay.
--smoke-test verifies only the guard and never claims an inference rehearsal.
AF_UNIX stream pairs and SEQPACKET driver endpoints remain available for CUDA
local IPC; all IP/non-UNIX socket creation is blocked before scientific imports.
Local driver peers are trusted; this is not an adversarial UNIX-IPC sandbox.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

REPORT_NAME = "stage4_offline_inference_report.json"
FORMAT = "casmi26-stage4-native-offline-proof-v1"


def _valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _helper():
    # Do not import the repository's "src" package before bundle activation:
    # its cached __path__ would otherwise bypass the packaged source snapshot.
    name = "_casmi26_native_offline_guard"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parents[1] / "src/utils/offline_guard.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.pending")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _initial_bundle_bindings(args):
    """Bind this exact trusted stdlib entry/helper before executing bundle code."""
    helper = _helper()
    manifest_path = args.bundle_root / "stage4_bundle_manifest.json"
    digest = helper.file_sha256(manifest_path)
    if not _valid_sha(args.bundle_manifest_sha256) or digest != args.bundle_manifest_sha256:
        raise helper.GuardRejected("Exact Stage4 bundle manifest SHA is required")
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("format") != "casmi26-stage4-loose-offline-v1"
            or manifest.get("formal_training_and_cv_verified") is not True
            or manifest.get("public_commit_shortcut_allowed") is not False
            or manifest.get("fallback_predictions_allowed") is not False):
        raise helper.GuardRejected("Formal full-test Stage4 bundle is required")
    records = {row["path"]: row for row in manifest.get("files", [])}
    if len(records) != len(manifest.get("files", [])):
        raise helper.GuardRejected("Bundle contains duplicate asset records")
    required = ("src/inference/stage4_bundle.py", "src/utils/offline_guard.py", "scripts/run_stage4_offline_guard.py",
                "src/pipeline/stage4_parallel.py")
    for relative in required:
        row = records.get(relative, {})
        path = args.bundle_root / relative
        if (row.get("role") != "source" or not _valid_sha(row.get("sha256"))
                or path.is_symlink() or not path.is_file() or path.stat().st_size != row.get("size_bytes")
                or helper.file_sha256(path) != row["sha256"]):
            raise helper.GuardRejected("Native wrapper entry/helper source snapshot is not bound")
    if (records[required[1]]["sha256"] != helper.file_sha256(Path(helper.__file__))
            or records[required[2]]["sha256"] != helper.file_sha256(__file__)):
        raise helper.GuardRejected("Executing native guard differs from the packaged source snapshot")
    try:
        api = runpy.run_path(str(args.bundle_root / required[0]))
        overlay = api["verify_catalogue_properties_overlay"](args.bundle_root, manifest)
    except (ValueError, KeyError, TypeError):
        raise helper.GuardRejected("Canonical properties correction closure is not bound to the actual bundle") from None
    return {"entrypoint_sha256": records[required[0]]["sha256"],
            "actual_test_sha256": helper.file_sha256(args.test_path),
            "bundle_manifest_sha256": digest,
            "helper_source_sha256": records[required[1]]["sha256"],
            "wrapper_source_sha256": records[required[2]]["sha256"],
            "chemistry_worker_source_sha256": records[required[3]]["sha256"],
            "catalogue_mass_overlay_sha256": overlay["sha256"],
            "catalogue_properties_overlay_sha256": overlay["properties_sha256"],
            "catalogue_mass_overlay_policy": overlay["policy"],
            "catalogue_fingerprint_policy": overlay["fingerprint_policy"],
            "canonical_mechanics_producer_proof_sha256": overlay["producer_proof"]["sha256"]}


def _native_dns_probe():
    """Exercise libc's resolver after the independently verified IP filter.

    A lookup failure alone never proves network isolation: /etc/hosts, NSS,
    caches and reserved-name handling can all complete without network I/O.
    The filter's /proc evidence and direct socket EPERM probes establish the
    unavailable IP transport. Keep actual resolver return/errno observations.
    """
    import ctypes
    class AddrInfo(ctypes.Structure):
        _fields_ = [("flags", ctypes.c_int), ("family", ctypes.c_int),
                    ("socktype", ctypes.c_int), ("protocol", ctypes.c_int),
                    ("addrlen", ctypes.c_uint), ("addr", ctypes.c_void_p),
                    ("canonname", ctypes.c_void_p), ("next", ctypes.c_void_p)]
    native = ctypes.CDLL(None, use_errno=True)
    native.getaddrinfo.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(AddrInfo), ctypes.POINTER(ctypes.c_void_p)]
    native.getaddrinfo.restype = ctypes.c_int
    native.freeaddrinfo.argtypes = [ctypes.c_void_p]
    native.freeaddrinfo.restype = None
    def resolve(name, flags):
        hints, result = AddrInfo(), ctypes.c_void_p()
        hints.family, hints.socktype, hints.flags = 2, 1, flags  # AF_INET, STREAM, Linux flags.
        ctypes.set_errno(0)
        started = time.monotonic()
        code = native.getaddrinfo(name, b"443", ctypes.byref(hints), ctypes.byref(result))
        observed = ctypes.get_errno()
        if result: native.freeaddrinfo(result)
        return {"gai_returncode": code, "native_errno": observed, "elapsed_seconds": time.monotonic()-started,
                "resolution_succeeded": code == 0}
    # Numeric parsing must work under the same native resolver, without any DNS.
    numeric = resolve(b"192.0.2.1", 4)  # AI_NUMERICHOST; documentation-only TEST-NET address.
    if numeric["gai_returncode"] != 0:
        raise _helper().GuardRejected("Native resolver numeric control failed")
    old = {name: os.environ.get(name) for name in ("RES_OPTIONS", "LOCALDOMAIN")}
    try:
        os.environ["RES_OPTIONS"], os.environ["LOCALDOMAIN"] = "attempts:1 timeout:1", ""
        lookup = resolve(b"casmi26-" + os.urandom(12).hex().encode() + b".invalid", 0)
    finally:
        for name, value in old.items():
            if value is None: os.environ.pop(name, None)
            else: os.environ[name] = value
    return {"used_libc_direct": True, "numeric_no_dns_control": numeric, "reserved_name_lookup": lookup,
            "query_name_scope": "fresh random reserved .invalid name", "python_socket_audit_bypassed": True,
            "resolver_failure_alone_proves_network_denial": False,
            "ip_transport_denial_proof": "independent /proc seccomp and direct native AF_INET/AF_INET6 EPERM probes",
            "local_name_resolution_can_succeed_without_network": True}


def _validate_real_result(args, guard, report_mtime_floor_ns, initial_hashes):
    """Recheck actual test IDs and CSV; no fixture inference or fixed ID list."""
    helper = _helper()
    report_path = args.output_path.with_name(REPORT_NAME)
    if not report_path.is_file() or report_path.stat().st_mtime_ns < report_mtime_floor_ns:
        raise helper.GuardRejected("Fresh actual inference report was not produced")
    report = json.loads(report_path.read_text())
    validation = report.get("submission_validation", {})
    environment = report.get("execution_environment", {})
    verification = report.get("bundle_verification", {})
    required_imports = {"numpy", "polars", "pyarrow", "rdkit", "numba", "llvmlite", "PIL", "torch", "scipy", "lightgbm"}
    origins = environment.get("module_origins_verified", {})
    if (report.get("status") != "STAGE4_FULL_INFERENCE_COMPLETED"
            or report.get("test_molecules") != 400
            or report.get("actual_inference_molecules") != 400
            or report.get("fallback_molecules") != 0
            or report.get("all_current_test_molecules_inferred") is not True
            or report.get("public_commit_shortcut_used") is not False
            or report.get("actual_cuda_scoring_verified") is not True
            or validation.get("molecules") != 400 or validation.get("all_passed") is not True
            or validation.get("assertions_count") != 10 or len(validation.get("assertions", {})) != 10
            or any(value is not True for value in validation.get("assertions", {}).values())
            or environment.get("fresh_python_process") is not True
            or environment.get("python_target_executed") != "3.13"
            or report.get("model_scope") != "5fold_ensemble"
            or environment.get("cpu_only_torch") is not False
            or environment.get("cuda_available") is not True
            or environment.get("torch_provider") != "system_cuda"
            or environment.get("system_cuda_torch_preserved") is not True
            or environment.get("inference_device") != "cuda"
            or not required_imports <= set(origins) or any(origins[name] is not True for name in required_imports)
            or verification.get("verified") is not True
            or verification.get("manifest_sha256") != initial_hashes["bundle_manifest_sha256"]
            or report.get("actual_test_sha256") != initial_hashes["actual_test_sha256"]
            or any(report.get(key) != initial_hashes[key] for key in
                ("catalogue_mass_overlay_sha256", "catalogue_properties_overlay_sha256",
                 "catalogue_mass_overlay_policy", "catalogue_fingerprint_policy"))
            or report.get("submission_sha256") != helper.file_sha256(args.output_path)
            or report.get("kaggle_submitted") is not False):
        raise helper.GuardRejected("Actual Python3.13 400-molecule inference checks were not completed")
    if helper.file_sha256(args.test_path) != initial_hashes["actual_test_sha256"]:
        raise helper.GuardRejected("Actual test input changed during inference")
    from src.inference.stage4_bundle import validate_chemistry_execution_report
    try:
        chemistry_validation = validate_chemistry_execution_report(report.get("parallel_execution"),
            expected_workers=args.chemistry_workers,
            expected_source_sha256=initial_hashes["chemistry_worker_source_sha256"], bundle_root=args.bundle_root)
    except (ValueError, KeyError, TypeError):
        raise helper.GuardRejected("Actual CPU chemistry parallel execution was not source-bound and complete") from None
    # Scientific modules were imported by the guarded real target, not by guard
    # startup. Reuse its exact current-test validator for independent CSV replay.
    import polars as pl
    from src.inference.submission import validate_submission
    ids = pl.read_parquet(args.test_path, columns=["molecule_id"])["molecule_id"]
    if ids.null_count() or ids.n_unique() != 400 or report.get("test_spectra") != len(ids):
        raise helper.GuardRejected("Actual input does not contain 400 non-null distinct molecule IDs")
    replay = validate_submission(args.output_path, ids.unique().to_list(), csv_path=args.output_path)
    if replay["all_passed"] is not True or replay["assertions_count"] != 10 or replay["molecules"] != 400:
        raise helper.GuardRejected("Independent actual CSV assertion replay failed")
    guard.update(helper.verify_guard_still_active(guard))
    guard["native_libc_dns_probe_after_execution"] = _native_dns_probe()
    return {"actual_test_inference_executed": True, "actual_400_assertions_passed": True,
            "model_scope": "5fold_ensemble", "inference_device": "cuda", "system_cuda_torch_preserved": True,
            "independent_submission_validation": replay, "actual_test_spectra": len(ids),
            "actual_test_molecules": 400, "inference_report_sha256": helper.file_sha256(report_path),
            "submission_sha256": helper.file_sha256(args.output_path), **initial_hashes,
            "native_network_isolation_verified": True,
            "application_python_guard": report.get("network_guard"),
            "chemistry_execution_validation": chemistry_validation,
            "platform_internet_off_independently_required": True,
            "platform_internet_off_verified_by_this_wrapper": False,
            "external_guard_proof_is_separate_from_application_report": True}


def _child(args):
    helper = _helper()
    proof = {"format": FORMAT, "status": "GUARD_INITIALIZING", "created_at_utc": datetime.now(timezone.utc).isoformat(),
             "pid": os.getpid(), "external_guard_verified": False,
             "actual_test_inference_executed": False, "actual_400_assertions_passed": False,
             "native_network_isolation_verified": False,
             "kaggle_submitted": False}
    try:
        proof.update(helper.install_process_network_guard(library_path=args.libseccomp))
        proof["native_network_isolation_verified"] = True
        proof["native_libc_dns_probe_before_target_imports"] = _native_dns_probe()
        proof["status"] = "OS_NETWORK_GUARD_VERIFIED"
        _write_json(args.proof, proof)
        if args.smoke_test:
            if args.smoke_import_science or args.smoke_cuda:
                import numpy as np
                import torch
                if float(np.arange(4).sum()) != 6. or float(torch.arange(4).sum()) != 6.:
                    raise helper.GuardRejected("Post-isolation scientific import smoke failed")
                proof["scientific_import_smoke_after_guard"] = {"numpy": True, "torch": True}
                if args.smoke_cuda:
                    if not torch.cuda.is_available() or torch.version.cuda is None:
                        raise helper.GuardRejected("Guard CUDA probe requires the preserved CUDA Torch runtime")
                    with torch.inference_mode():
                        matrix = torch.ones((8, 8), device="cuda")
                        if float((matrix @ matrix).sum().item()) != 512.:
                            raise helper.GuardRejected("Guard CUDA allocation/GEMM probe failed")
                    proof["cuda_allocation_and_matmul_verified"] = True
                    proof["inference_device"] = "cuda"
            proof.update(helper.verify_guard_still_active(proof))
            proof["status"] = "GUARD_SMOKE_PASSED"
        else:
            if sys.version_info[:2] != (3, 13):
                raise helper.GuardRejected("Actual offline rehearsal requires a fresh Python3.13 child")
            if any(name == "src" or name.startswith("src.") for name in sys.modules):
                raise helper.GuardRejected("Repository source package was imported before bundle activation")
            entrypoint = args.bundle_root / "src/inference/stage4_bundle.py"
            initial_hashes = _initial_bundle_bindings(args)
            report_mtime_floor_ns = time.time_ns()
            sys.argv = [str(entrypoint), "--bundle-root", str(args.bundle_root),
                        "--dependency-root", str(args.dependency_root), "--test-path", str(args.test_path),
                        "--output-path", str(args.output_path), "--expected-molecules", "400",
                        "--bundle-manifest-sha256", args.bundle_manifest_sha256,
                        "--chemistry-workers", str(args.chemistry_workers),
                        "--chemistry-cache-root", str(args.chemistry_cache_root or
                            (args.output_path.parent / "stage4-runtime-cache"))]
            try:
                runpy.run_path(str(entrypoint), run_name="__main__")
            except SystemExit as exit_value:
                if exit_value.code not in (None, 0):
                    raise helper.GuardRejected("Actual offline bundle entrypoint failed") from exit_value
            proof.update(_validate_real_result(args, proof, report_mtime_floor_ns, initial_hashes))
            proof["status"] = "ACTUAL_400_OS_OFFLINE_INFERENCE_VERIFIED"
        _write_json(args.proof, proof)
        return 0
    except BaseException as error:
        proof.update(status="GUARD_OR_INFERENCE_FAILED", error_class=type(error).__name__,
                     actual_400_assertions_passed=False)
        # Guard-defined messages are static categories; arbitrary native/service
        # exception text may contain URLs or credentials and is not archived.
        if isinstance(error, (helper.GuardUnavailable, helper.GuardRejected)):
            proof["guard_error"] = str(error)
        _write_json(args.proof, proof)
        print(json.dumps({"status": proof["status"], "error_class": proof["error_class"],
                          "guard_error": proof.get("guard_error")}), file=sys.stderr, flush=True)
        return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proof", type=Path, required=True)
    parser.add_argument("--libseccomp", type=Path, help="Optional installed Linux libseccomp shared library")
    parser.add_argument("--bundle-root", type=Path)
    parser.add_argument("--dependency-root", type=Path)
    parser.add_argument("--test-path", type=Path)
    parser.add_argument("--output-path", type=Path)
    parser.add_argument("--bundle-manifest-sha256", help="Exact formal Stage4 manifest SHA, required for actual400")
    parser.add_argument("--chemistry-workers", type=int, choices=range(1, 21), default=20,
                        help="CPU-only spawn preparation capacity for the AutoDL rehearsal (default twenty)")
    parser.add_argument("--chemistry-cache-root", type=Path,
                        help="Writable data-disk cache root; defaults beside the actual400 output")
    parser.add_argument("--smoke-test", "--probe", dest="smoke_test", action="store_true",
                        help="Guard verification only; never an actual400 rehearsal")
    parser.add_argument("--smoke-import-science", action="store_true", help="Additionally import NumPy/Torch after guard in smoke mode")
    parser.add_argument("--smoke-cuda", action="store_true", help="Require an actual CUDA allocation/GEMM after the native guard in probe mode")
    parser.add_argument("--_child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.smoke_import_science and not args.smoke_test:
        parser.error("--smoke-import-science requires --smoke-test")
    if args.smoke_cuda and not args.smoke_test:
        parser.error("--smoke-cuda requires --smoke-test")
    if not args.smoke_test and any(value is None for value in
            (args.bundle_root, args.dependency_root, args.test_path, args.output_path, args.bundle_manifest_sha256)):
        parser.error("Actual400 rehearsal requires bundle, dependency, test, output and manifest SHA")
    for name in ("proof", "bundle_root", "dependency_root", "test_path", "output_path", "libseccomp", "chemistry_cache_root"):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).resolve())
    if not args.smoke_test and (args.proof in {args.output_path, args.test_path}
            or args.proof == args.output_path.with_name("stage4_offline_inference_report.json")):
        parser.error("Guard proof must be separate from input, submission and application report")
    if not args.smoke_test and args.output_path == args.test_path:
        parser.error("Submission output must not overwrite the actual input")
    if not args.smoke_test and (args.output_path.is_relative_to(args.bundle_root) or args.proof.is_relative_to(args.bundle_root)):
        parser.error("Guard outputs must not modify the immutable bundle")
    if args._child:
        return _child(args)
    # Capture the entire fresh child's lifetime, including interpreter startup,
    # scientific imports, bundle verification, actual inference and CSV replay.
    child_arguments = list(sys.argv[1:] if argv is None else argv)
    command = [sys.executable, "-I", str(Path(__file__).resolve()), *child_arguments, "--_child"]
    _write_json(args.proof, {"status": "GUARD_CHILD_PENDING", "external_guard_verified": False,
        "format": FORMAT, "native_network_isolation_verified": False,
        "actual_test_inference_executed": False, "actual_400_assertions_passed": False,
        "kaggle_submitted": False})
    started = time.monotonic()
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, close_fds=True)
    try:
        while chunk := process.stdout.read1(64 * 1024):
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
        returncode = process.wait()
    except BaseException:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        raise
    finally:
        process.stdout.close()
    elapsed = time.monotonic() - started
    if not args.proof.is_file():
        _write_json(args.proof, {"status": "GUARD_CHILD_FAILED_WITHOUT_PROOF", "child_exit_code": returncode,
            "external_guard_verified": False, "actual_400_assertions_passed": False, "kaggle_submitted": False})
        return 1
    proof = json.loads(args.proof.read_text())
    proof["child_exit_code"] = returncode
    proof["observed_child_pid"] = process.pid
    if returncode != 0 or proof.get("pid") != process.pid:
        proof.update(status="GUARD_OR_INFERENCE_FAILED", actual_400_assertions_passed=False)
        if proof.get("pid") != process.pid:
            proof["external_guard_verified"] = False
        proof.pop("whole_fresh_process_wall_seconds", None)
        _write_json(args.proof, proof)
        return 1
    if args.smoke_test:
        if proof.get("status") != "GUARD_SMOKE_PASSED" or proof.get("actual_400_assertions_passed") is not False:
            raise RuntimeError("Guard smoke produced an invalid proof status")
        proof["guard_smoke_process_wall_seconds"] = elapsed
    else:
        if proof.get("status") != "ACTUAL_400_OS_OFFLINE_INFERENCE_VERIFIED" or proof.get("actual_400_assertions_passed") is not True:
            raise RuntimeError("Actual400 guarded child did not complete its assertions")
        proof["whole_fresh_process_wall_seconds"] = elapsed
        proof["whole_fresh_process_budget_seconds"] = 9 * 3600
        proof["actual_full400_under_25_minutes_including_external_guard"] = elapsed < 1500
        proof["actual_full400_under_30_minutes_including_external_guard"] = elapsed < 1800
        proof["whole_fresh_process_within_competition_budget"] = elapsed < 9 * 3600
        if not proof["whole_fresh_process_within_competition_budget"]:
            proof.update(status="GUARD_OR_INFERENCE_FAILED", actual_400_assertions_passed=False,
                         guard_error="Whole actual400 rehearsal exceeded the nine-hour competition budget")
            _write_json(args.proof, proof)
            return 1
    _write_json(args.proof, proof)
    print(json.dumps({"status": proof["status"], "external_guard_verified": proof["external_guard_verified"],
                      "ip_network_isolated": proof.get("ip_network_isolated"),
                      "local_ipc_policy": proof.get("local_ipc_policy"),
                      "actual_400_assertions_passed": proof["actual_400_assertions_passed"],
                      "proof": str(args.proof), "kaggle_submitted": False}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
