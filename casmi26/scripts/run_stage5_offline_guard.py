#!/usr/bin/env python3
"""Fresh Python3.13 Stage5 full400 with actual native IP denial and CSV replay.

The native guard is installed before scientific imports and inherited by spawn
workers, whose direct libc EPERM probes are archived separately. A guard smoke
never claims molecule inference. This wrapper does not upload, submit or power
resources, and does not modify frozen model/runtime source files.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import selectors
import signal
import subprocess
import sys
import time
import traceback

HELPER_SHA256 = "fb76dcec183af607804a8944001eccb26bab596d3e9c14b1c87e8d9b1840d140"
FORMAT = "casmi26-stage5-native-offline-proof-v1"
REPORT_NAME = "stage5_offline_inference_report.json"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, body):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + "." + str(os.getpid()) + ".pending")
    pending.write_text(json.dumps(body, sort_keys=True, indent=2, allow_nan=False) + "\n")
    pending.chmod(0o600)
    pending.replace(path)


def helper(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or sha(path) != HELPER_SHA256:
        raise ValueError("Exact previously audited native guard helper required")
    name = "_casmi26_stage5_native_helper"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def initial_bindings(args, guard_helper):
    path = args.bundle_root / "stage5_bundle_manifest.json"
    if sha(path) != args.bundle_manifest_sha256:
        raise guard_helper.GuardRejected("Exact Stage5 manifest SHA required")
    manifest = json.loads(path.read_text())
    if (manifest.get("format") != "casmi26-stage5-loose-offline-v1" or manifest.get("model_scope") != "5fold_ensemble"
            or manifest.get("python_target") != "3.13" or manifest.get("release_stage") not in {"development_rehearsal", "formal"}):
        raise guard_helper.GuardRejected("A real Stage5 development/formal fivefold bundle is required")
    records = {row["path"]: row for row in manifest["files"]}
    if len(records) != len(manifest["files"]):
        raise guard_helper.GuardRejected("Duplicate bundle asset path")
    required = ("src/utils/offline_guard.py", "scripts/run_stage5_offline_guard.py",
        "src/inference/stage5_native_offline.py", "src/inference/stage5_bundle.py",
        "src/inference/stage5_runtime.py", "src/pipeline/stage4_parallel.py")
    for relative in required:
        asset = args.bundle_root / relative
        row = records.get(relative, {})
        if (not asset.resolve().is_relative_to(args.bundle_root) or asset.is_symlink() or not asset.is_file()
                or row.get("role") != "source" or row.get("size_bytes") != asset.stat().st_size or row.get("sha256") != sha(asset)):
            raise guard_helper.GuardRejected("Actual Stage5 native wrapper/helper/entry source is unbound")
    if (records[required[0]]["sha256"] != HELPER_SHA256 or records[required[1]]["sha256"] != sha(__file__)
            or sha(args.helper_path) != HELPER_SHA256):
        raise guard_helper.GuardRejected("Executing native wrapper differs from its packaged source")
    return manifest, {"bundle_manifest_sha256": sha(path), "actual_test_sha256": sha(args.test_path),
        "helper_source_sha256": HELPER_SHA256, "wrapper_source_sha256": sha(__file__),
        "native_worker_module_sha256": records[required[2]]["sha256"],
        "entrypoint_sha256": records[required[3]]["sha256"],
        "scientific_runtime_sha256": records[required[4]]["sha256"],
        "chemistry_core_source_sha256": records[required[5]]["sha256"]}


def activate_native_module(root):
    sys.path.insert(0, str(root))
    from src.inference import stage5_native_offline
    if Path(stage5_native_offline.__file__).resolve() != (root / "src/inference/stage5_native_offline.py").resolve():
        raise ValueError("Native worker module originated outside its bound source root")
    return stage5_native_offline


def fresh_loader(original, fresh_root):
    """Execution cache policy only: preserve mechanical caches and prior scores."""
    fresh_root = Path(fresh_root)
    fresh_root.mkdir(parents=True, exist_ok=False)
    def load(*args, **kwargs):
        engine, ranker, loading = original(*args, **kwargs)
        from src.inference.stage4_mechanical_cache import QueryCandidateScoreCache
        previous = engine.retriever.score_cache
        engine.learned_cache_directory = fresh_root
        engine.retriever.set_caches(mechanical_cache=engine.retriever.mechanical_cache,
            score_cache=QueryCandidateScoreCache(fresh_root / "scores"))
        if previous is not None:
            previous.close()
        for name, simulator in engine.forward_simulators.items():
            target = fresh_root / "forward" / name
            target.mkdir(parents=True, exist_ok=False)
            simulator.cache_dir = target
            simulator._cache.clear()
        loading = {**loading, "native_wrapper_fresh_learned_cache": True,
            "learned_cache_directory_was_new_empty": True, "prior_weights_scores_and_mechanical_caches_deleted": False}
        return engine, ranker, loading
    return load


def validate_result(args, initial, manifest, guard_helper, guard, mtime_floor, native_module):
    report_path = args.output_path.with_name(REPORT_NAME)
    if not report_path.is_file() or report_path.stat().st_mtime_ns < mtime_floor:
        raise guard_helper.GuardRejected("A fresh actual Stage5 application report is required")
    report = json.loads(report_path.read_text())
    checks = report.get("submission_validation", {})
    env = report.get("execution_environment", {})
    if (report.get("status") != "STAGE5_FULL_INFERENCE_COMPLETED" or report.get("test_molecules") != 400
            or report.get("actual_inference_molecules") != 400 or report.get("fallback_molecules") != 0
            or report.get("all_current_test_molecules_inferred") is not True or report.get("public_commit_shortcut_used") is not False
            or report.get("model_scope") != "5fold_ensemble" or report.get("actual_cuda_scoring_verified") is not True
            or checks.get("molecules") != 400 or checks.get("assertions_count") != 10 or checks.get("all_passed") is not True
            or len(checks.get("assertions", {})) != 10 or any(v is not True for v in checks["assertions"].values())
            or env.get("python_target_executed") != "3.13" or env.get("system_cuda_torch_preserved") is not True
            or env.get("torch_provider") != "system_cuda" or env.get("cuda_available") is not True
            or report.get("bundle_verification", {}).get("manifest_sha256") != initial["bundle_manifest_sha256"]
            or report.get("actual_test_sha256") != initial["actual_test_sha256"]
            or report.get("submission_sha256") != sha(args.output_path)
            or report.get("production_loading", {}).get("native_wrapper_fresh_learned_cache") is not True
            or not any(p.get("actual_cuda") is True for p in report.get("runtime_profiles", []))):
        raise guard_helper.GuardRejected("Actual Stage5 full400 Python3.13 CUDA inference was not established")
    if sha(args.test_path) != initial["actual_test_sha256"]:
        raise guard_helper.GuardRejected("Actual test input changed during native-offline inference")
    from src.inference.stage4_bundle import validate_chemistry_execution_report
    chemistry = validate_chemistry_execution_report(report["parallel_execution"], expected_workers=args.chemistry_workers,
        expected_source_sha256=initial["chemistry_core_source_sha256"], bundle_root=args.bundle_root)
    workers = native_module.verify_worker_receipts(report["parallel_execution"], module_sha256=initial["native_worker_module_sha256"])
    import polars as pl
    from src.inference.submission import validate_submission
    ids = pl.read_parquet(args.test_path, columns=["molecule_id"])["molecule_id"]
    if ids.null_count() or ids.n_unique() != 400 or report.get("test_spectra") != len(ids):
        raise guard_helper.GuardRejected("Actual input ID coverage changed")
    independent = validate_submission(args.output_path, ids.unique().to_list(), csv_path=args.output_path)
    if independent["assertions_count"] != 10 or independent["molecules"] != 400 or independent["all_passed"] is not True:
        raise guard_helper.GuardRejected("Independent actual CSV replay did not pass ten checks")
    guard.update(guard_helper.verify_guard_still_active(guard))
    return {**initial, "actual_test_inference_executed": True, "actual_400_assertions_passed": True,
        "independent_submission_validation": independent, "inference_report_sha256": sha(report_path),
        "submission_sha256": sha(args.output_path), "native_spawn_worker_validation": workers,
        "chemistry_execution_validation": chemistry, "native_network_isolation_verified": True,
        "application_python_socket_guard_is_separate": True, "fresh_learned_scores_executed_on_actual_cuda": True,
        "prior_weights_optimizers_and_score_caches_deleted": False, "pure_mechanical_cache_reuse_allowed": True,
        "full_runtime_sha_of_bulk_catalogue_claimed": False,
        "actual_bulk_integrity_policy": report["bundle_verification"]["policy"],
        "platform_internet_off_verified_by_this_wrapper": False}


def child(args):
    h = helper(args.helper_path)
    proof = {"format": FORMAT, "status": "STAGE5_NATIVE_GUARD_INITIALIZING", "pid": os.getpid(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "external_guard_verified": False,
        "actual_test_inference_executed": False, "actual_400_assertions_passed": False,
        "native_network_isolation_verified": False, "kaggle_submitted": False}
    try:
        def expired(signum, frame):
            raise TimeoutError("Actual guarded inference deadline expired")
        signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, args.timeout_seconds)
        proof.update(h.install_process_network_guard(library_path=args.libseccomp))
        proof["native_network_isolation_verified"] = True
        write_json(args.proof, proof)
        if args.smoke_test:
            if args.smoke_cuda:
                import torch
                if not torch.cuda.is_available() or torch.version.cuda is None:
                    raise h.GuardRejected("Native guard CUDA smoke requires actual preserved CUDA Torch")
                with torch.inference_mode():
                    x = torch.ones((8, 8), device="cuda")
                    if not bool(torch.all(x @ x == 8).item()):
                        raise h.GuardRejected("Actual post-guard CUDA matmul failed")
                    torch.cuda.synchronize()
                proof["native_guard_cuda_smoke_passed"] = True
            if args.smoke_spawn_spec:
                root = Path(__file__).resolve().parents[1]
                native = activate_native_module(root)
                native.install_worker_checks(helper_path=args.helper_path, parent_guard=proof,
                    proof_directory=args.proof.parent / ("spawn-smoke-" + str(os.getpid())))
                from src.pipeline.stage4_parallel import CPUWorkerDescriptor
                from src.inference.stage5_runtime import Stage5ParallelChemistry
                specification = json.loads(args.smoke_spawn_spec.read_text())
                descriptor = CPUWorkerDescriptor(**specification["descriptor"])
                with Stage5ParallelChemistry(descriptor, max_workers=2, tiered_audit={}) as pool:
                    pool.prepare_queries(specification["tasks"])
                proof["native_spawn_fixture_validation"] = native.verify_worker_receipts(
                    {"chemistry_pool": pool.report()}, module_sha256=sha(native.__file__))
                proof["spawn_smoke_is_not_actual400_inference"] = True
            proof.update(h.verify_guard_still_active(proof))
            proof["status"] = "STAGE5_NATIVE_GUARD_SMOKE_PASSED"
        else:
            if sys.version_info[:2] != (3, 13):
                raise h.GuardRejected("Actual native full400 requires the real Python3.13 interpreter")
            if any(name == "src" or name.startswith("src.") for name in sys.modules):
                raise h.GuardRejected("Source package was imported before bundle activation")
            manifest, initial = initial_bindings(args, h)
            sys.path[:0] = [str(args.dependency_root), str(args.bundle_root)]
            native = activate_native_module(args.bundle_root)
            if sha(native.__file__) != initial["native_worker_module_sha256"]:
                raise h.GuardRejected("Native spawn module SHA changed on import")
            proof["spawn_setup"] = native.install_worker_checks(helper_path=args.helper_path, parent_guard=proof,
                proof_directory=args.proof.parent / ("spawn-native-" + str(os.getpid())))
            api = runpy.run_path(str(args.bundle_root / "src/inference/stage5_bundle.py"))
            run = api["run_full_inference"]
            namespace = run.__globals__
            original = namespace["load_production_engine"]
            fresh = args.fresh_learned_cache_root or args.proof.parent / ("fresh-learned-" + str(os.getpid()))
            namespace["load_production_engine"] = fresh_loader(original, fresh)
            floor = time.time_ns()
            try:
                run(args.bundle_root, args.test_path, args.output_path, dependency_root=args.dependency_root,
                    expected_manifest_sha256=args.bundle_manifest_sha256, expected_molecules=400,
                    require_t4x2=args.require_t4x2, chemistry_workers=args.chemistry_workers,
                    chemistry_cache_root=args.chemistry_cache_root)
            finally:
                namespace["load_production_engine"] = original
            proof.update(validate_result(args, initial, manifest, h, proof, floor, native))
            proof["status"] = "STAGE5_ACTUAL_400_NATIVE_OFFLINE_INFERENCE_VERIFIED"
        write_json(args.proof, proof)
        return 0
    except BaseException as exc:
        proof.update(status="STAGE5_NATIVE_GUARD_OR_INFERENCE_FAILED", error_class=type(exc).__name__,
            actual_400_assertions_passed=False, error_stack=[{"path": frame.filename, "line": frame.lineno,
                "function": frame.name} for frame in traceback.extract_tb(exc.__traceback__)[-12:]])
        if isinstance(exc, (h.GuardRejected, h.GuardUnavailable)):
            proof["guard_error"] = str(exc)
        write_json(args.proof, proof)
        print(json.dumps({"status": proof["status"], "error_class": proof["error_class"],
            "guard_error": proof.get("guard_error")}), flush=True)
        return 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--proof", type=Path, required=True)
    p.add_argument("--helper-path", type=Path, default=Path(__file__).resolve().parents[1] / "src/utils/offline_guard.py")
    p.add_argument("--libseccomp", type=Path)
    for name in ("bundle-root", "dependency-root", "test-path", "output-path", "chemistry-cache-root", "fresh-learned-cache-root"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--bundle-manifest-sha256")
    p.add_argument("--chemistry-workers", type=int, choices=range(1, 21), default=20)
    p.add_argument("--require-t4x2", action="store_true")
    p.add_argument("--timeout-seconds", type=float, default=9 * 3600 - 120)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--smoke-cuda", action="store_true")
    p.add_argument("--smoke-spawn-spec", type=Path)
    p.add_argument("--_child", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if not 0 < args.timeout_seconds < 9 * 3600:
        p.error("Actual timeout must fit the official nine-hour runtime budget")
    if (args.smoke_cuda or args.smoke_spawn_spec) and not args.smoke_test:
        p.error("Guard-only smoke options require --smoke-test")
    if not args.smoke_test and any(getattr(args, name) is None for name in
            ("bundle_root", "dependency_root", "test_path", "output_path", "bundle_manifest_sha256", "chemistry_cache_root")):
        p.error("Actual400 requires exact bundle/dependency/test/output/cache/manifest arguments")
    for key in vars(args):
        if isinstance(getattr(args, key), Path):
            setattr(args, key, getattr(args, key).resolve())
    if not args.smoke_test:
        if (args.output_path == args.test_path or args.output_path.is_relative_to(args.bundle_root)
                or args.proof.is_relative_to(args.bundle_root) or args.proof == args.output_path
                or args.proof == args.output_path.with_name(REPORT_NAME)
                or args.chemistry_cache_root.is_relative_to(args.bundle_root)
                or (args.fresh_learned_cache_root is not None and args.fresh_learned_cache_root.is_relative_to(args.bundle_root))):
            p.error("Native proof and outputs must be separate, writable and outside immutable assets")
        if not args._child and (args.output_path.exists() or args.output_path.with_name(REPORT_NAME).exists()):
            p.error("Use a fresh output directory; preserve previous actual inference evidence")
    if args._child:
        return child(args)
    if args.proof.exists():
        p.error("Use a fresh proof path; never overwrite previous native evidence")
    write_json(args.proof, {"format": FORMAT, "status": "STAGE5_NATIVE_CHILD_PENDING",
        "actual_400_assertions_passed": False, "native_network_isolation_verified": False})
    command = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), *(sys.argv[1:] if argv is None else argv), "--_child"]
    env = dict(os.environ)
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
    started = time.monotonic()
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        close_fds=True, env=env, start_new_session=True)
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ)
    parent_error = None
    try:
        eof = False
        while not eof:
            if time.monotonic() - started > args.timeout_seconds + 30:
                raise TimeoutError("Actual native-offline process lifetime exceeded its deadline")
            for key, _ in selector.select(timeout=1):
                block = key.fileobj.read1(64 * 1024)
                if not block:
                    eof = True; break
                sys.stdout.buffer.write(block); sys.stdout.buffer.flush()
            if process.poll() is not None and not selector.select(timeout=0):
                eof = True
        rc = process.wait(timeout=15)
    except BaseException as exc:
        parent_error = type(exc).__name__
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=15)
        except ProcessLookupError:
            pass
        rc = process.returncode if process.returncode is not None else -1
    finally:
        selector.close()
        process.stdout.close()
    elapsed = time.monotonic() - started
    proof = json.loads(args.proof.read_text())
    proof.update(child_exit_code=rc, observed_child_pid=process.pid)
    if parent_error is not None or rc != 0 or proof.get("pid") != process.pid:
        proof.update(status="STAGE5_NATIVE_GUARD_OR_INFERENCE_FAILED", actual_400_assertions_passed=False)
        if parent_error is not None:
            proof["parent_error_class"] = parent_error
        write_json(args.proof, proof)
        return 1
    if args.smoke_test:
        if proof.get("status") != "STAGE5_NATIVE_GUARD_SMOKE_PASSED" or proof.get("actual_400_assertions_passed") is not False:
            raise RuntimeError("Guard smoke falsely claimed actual full400 inference")
        proof["guard_smoke_wall_seconds"] = elapsed
    else:
        if proof.get("status") != "STAGE5_ACTUAL_400_NATIVE_OFFLINE_INFERENCE_VERIFIED" or proof.get("actual_400_assertions_passed") is not True:
            raise RuntimeError("Actual native-offline full400 proof did not complete")
        proof.update(whole_fresh_process_wall_seconds=elapsed, whole_fresh_process_budget_seconds=9 * 3600,
            actual_full400_within_45_minutes_including_native_guard=elapsed <= 2700,
            whole_fresh_process_within_competition_budget=elapsed < 9 * 3600)
        if elapsed >= 9 * 3600:
            proof.update(status="STAGE5_NATIVE_GUARD_OR_INFERENCE_FAILED", actual_400_assertions_passed=False)
            write_json(args.proof, proof); return 1
    write_json(args.proof, proof)
    if not args.smoke_test:
        receipt = args.output_path.with_name("probe_receipt.json")
        if receipt.exists():
            raise FileExistsError("Preserve previous offline replay receipts")
        write_json(receipt, {"status": "STAGE5_FULL400_REPLAY_COMPLETED", "actual_molecules": 400,
            "report_sha256": proof["inference_report_sha256"], "native_guard_proof_sha256": sha(args.proof),
            "actual_native_ip_isolation_verified": True, "actual_spawn_inheritance_verified": True,
            "target_t4_45min_proven": bool(args.require_t4x2 and elapsed <= 2700),
            "elapsed_control_wall_seconds": elapsed, "actual_400_assertions_passed": True})
    print(json.dumps({"status": proof["status"], "native_network_isolation_verified": proof["native_network_isolation_verified"],
        "actual_400_assertions_passed": proof["actual_400_assertions_passed"], "actual_kaggle_submit_performed": False}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
