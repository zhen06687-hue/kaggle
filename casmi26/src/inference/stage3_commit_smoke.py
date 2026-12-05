"""Public-commit rehearsal, gated by the exact public input and rerun environment.

Only the unchanged public example outside a competition rerun may use three
real predictions plus explicitly labelled format-only fallback rows. Every
other input runs the immutable bundle worker on the entire current test file.
This module imports only the standard library until a fresh child activates
verified scientific overrides. It never changes the mounted runtime bundle.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import shutil
import tempfile
import sys
import time

EXPECTED_PUBLIC_TEST_SHA256 = "2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0"
PUBLIC_TEST_MOLECULES = 400
PUBLIC_TEST_SPECTRA = 1213
SMOKE_INFERENCE_MOLECULES = 3
SMOKE_STATUS = "FAST_PUBLIC_COMMIT_SMOKE_VERIFIED"
SMOKE_HEALTH_LIMIT_SECONDS = 7200
REPORT_NAME = "stage3_offline_inference_report.json"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cache_bundle_to_tmp(bundle_root, cache_parent="/tmp", reserve_bytes=2 * 1024 ** 3):
    """Copy immutable assets to local disk with SHA checked in the copy stream.

    The original worker still performs all its own bundle verification. This
    cache only changes the storage location; it never rewrites asset bytes.
    It lives outside /kaggle/working and therefore outside Notebook outputs.
    """
    started = time.monotonic()
    root, parent = Path(bundle_root).resolve(), Path(cache_parent).resolve()
    manifest_path = root / "stage3_bundle_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    identity = hashlib.sha256(manifest_bytes).hexdigest()
    manifest = json.loads(manifest_bytes)
    records, seen = [], set()
    for item in manifest["files"]:
        relative = Path(item["path"])
        source = root / relative
        if (relative.is_absolute() or ".." in relative.parts or relative.as_posix() in seen
                or source.is_symlink() or not source.resolve().is_relative_to(root)
                or not source.is_file() or source.stat().st_size != item["size_bytes"]
                or not re.fullmatch(r"[0-9a-f]{64}", item["sha256"])):
            raise ValueError("Unsafe or incomplete source bundle for local cache")
        seen.add(relative.as_posix())
        records.append((relative, source, item))
    actual_files = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    if (any(path.is_symlink() for path in root.rglob("*"))
            or actual_files != seen | {"stage3_bundle_manifest.json"}):
        raise ValueError("Local cache must preserve the complete manifest inventory without symlinks")
    total = len(manifest_bytes) + sum(item["size_bytes"] for _, _, item in records)
    available = shutil.disk_usage(parent).free
    proof = {"bundle_root": str(root), "source_bundle_manifest_sha256": identity,
        "cache_used": False, "required_bytes": total, "available_bytes_before": available,
        "reserve_bytes": reserve_bytes, "copied_bytes": 0,
        "copy_stream_sha256_verified": False}
    if available < total + reserve_bytes:
        proof.update(reason="insufficient_local_disk_with_reserve", elapsed_seconds=time.monotonic() - started)
        print(json.dumps({"event": "local_bundle_cache", **proof}), flush=True)
        return proof
    destination = Path(tempfile.mkdtemp(prefix="casmi-stage3-" + identity[:12] + "-", dir=parent))
    os.chmod(destination, 0o700)
    try:
        for relative, source, item in records:
            target = destination / relative
            parent_directory = destination
            for part in relative.parts[:-1]:
                parent_directory = parent_directory / part
                parent_directory.mkdir(mode=0o700, exist_ok=True)
            digest, copied = hashlib.sha256(), 0
            with source.open("rb") as input_stream, target.open("xb") as output_stream:
                os.chmod(target, 0o600)
                for block in iter(lambda: input_stream.read(8 * 1024 * 1024), b""):
                    output_stream.write(block); digest.update(block); copied += len(block)
            if copied != item["size_bytes"] or digest.hexdigest() != item["sha256"]:
                raise ValueError("Source asset changed or failed its local copy SHA verification")
            proof["copied_bytes"] += copied
        target_manifest = destination / "stage3_bundle_manifest.json"
        target_manifest.write_bytes(manifest_bytes)
        os.chmod(target_manifest, 0o600)
        proof.update(bundle_root=str(destination), cache_used=True,
            copied_bytes=proof["copied_bytes"] + len(manifest_bytes), copy_stream_sha256_verified=True,
            elapsed_seconds=time.monotonic() - started)
    except BaseException:
        shutil.rmtree(destination)
        raise
    print(json.dumps({"event": "local_bundle_cache", **proof}), flush=True)
    return proof


def public_commit_gate(test_path, environ=None):
    """A nonempty rerun value, including '0' or 'false', always means rerun."""
    environment = os.environ if environ is None else environ
    actual = file_sha256(test_path)
    return {"actual_test_sha256": actual,
        "expected_public_test_sha256": EXPECTED_PUBLIC_TEST_SHA256,
        "kaggle_is_competition_rerun": bool(environment.get("KAGGLE_IS_COMPETITION_RERUN")),
        "public_test_hash_matched": actual == EXPECTED_PUBLIC_TEST_SHA256}


def use_public_commit_smoke(gate):
    return (gate.get("kaggle_is_competition_rerun") is False
        and gate.get("public_test_hash_matched") is True
        and gate.get("actual_test_sha256") == EXPECTED_PUBLIC_TEST_SHA256
        and gate.get("expected_public_test_sha256") == EXPECTED_PUBLIC_TEST_SHA256)


def _require_smoke_gate(test_path):
    gate = public_commit_gate(test_path)
    if not use_public_commit_smoke(gate):
        raise RuntimeError("Subset preparation/fallback is forbidden for this current test or rerun")
    return gate


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def _activate_data_environment(bundle_root, dependency_root):
    # Called only in isolated fresh data children, never in the notebook kernel.
    sys.path[:0] = [str(Path(dependency_root).resolve()), str(Path(bundle_root).resolve())]
    sys.dont_write_bytecode = True


def _current_ids(frame):
    import polars as pl
    if (frame.is_empty() or frame.schema.get("molecule_id") != pl.String
            or frame["molecule_id"].null_count()):
        raise ValueError("Current test molecule IDs must be nonempty strings")
    ids = frame["molecule_id"].unique(maintain_order=True).to_list()
    if any(not value.strip() for value in ids):
        raise ValueError("Current test molecule IDs must be nonempty strings")
    return ids


def prepare_smoke_subset(test_path, subset_path):
    """Keep every observed spectrum of the first three current IDs, in order."""
    _require_smoke_gate(test_path)
    import polars as pl
    frame = pl.read_parquet(test_path)
    ids = _current_ids(frame)
    if len(ids) != PUBLIC_TEST_MOLECULES or frame.height != PUBLIC_TEST_SPECTRA:
        raise ValueError("Hash-gated public test does not contain its expected 400 IDs/1213 spectra")
    selected = ids[:SMOKE_INFERENCE_MOLECULES]
    subset = frame.filter(pl.col("molecule_id").is_in(selected))
    if _current_ids(subset) != selected:
        raise ValueError("Public smoke subset changed query order or coverage")
    subset_path = Path(subset_path)
    subset_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = subset_path.with_name(subset_path.name + ".tmp")
    subset.write_parquet(temporary)
    temporary.replace(subset_path)
    return {"test_molecules": len(ids), "test_spectra": frame.height,
        "actual_inference_molecules": len(selected), "smoke_spectra": subset.height,
        "selection": "first current molecule IDs, maintain_order=True; all their spectra"}


def validate_worker_report(report, *, expected_molecules=None):
    environment = report.get("execution_environment", {})
    verification = report.get("bundle_verification", {})
    validation = report.get("submission_validation", {})
    required_modules = {"numpy", "polars", "pyarrow", "rdkit", "numba", "llvmlite", "PIL", "torch"}
    origins = environment.get("module_origins_verified", {})
    assertions = validation.get("assertions", {})
    if (report.get("status") != "STAGE3_OFFLINE_INFERENCE_COMPLETED"
            or report.get("model_scope") != "5fold_ensemble"
            or report.get("inference_device") != "cuda"
            or environment.get("fresh_python_process") is not True
            or environment.get("python_target_executed") != "3.13"
            or environment.get("cpu_only_torch") is not False
            or environment.get("cuda_available") is not True
            or environment.get("torch_provider") != "system_cuda"
            or environment.get("system_cuda_torch_preserved") is not True
            or environment.get("inference_device") != "cuda"
            or set(origins) != required_modules or not all(value is True for value in origins.values())
            or verification.get("verified") is not True
            or report.get("python_socket_network_blocked") is not True
            or report.get("production_cv_blacklist_loaded") is not False
            or report.get("kaggle_submitted") is not False
            or validation.get("assertions_count") != 10 or len(assertions) != 10
            or validation.get("all_passed") is not True or not all(value is True for value in assertions.values())):
        raise ValueError("Fresh five-fold CUDA worker report did not satisfy its execution contract")
    count = report.get("test_molecules")
    if type(count) is not int or count < 1 or validation.get("molecules") != count:
        raise ValueError("Worker validation does not cover its actual query count")
    if expected_molecules is not None and count != expected_molecules:
        raise ValueError("Smoke worker did not execute exactly three actual queries")
    if expected_molecules == SMOKE_INFERENCE_MOLECULES and (
            type(report.get("formula_failure_queries")) is not int or report.get("formula_failure_queries") != 0
            or report.get("formula_ensemble_successful_models_distribution") != {"5": SMOKE_INFERENCE_MOLECULES}):
        raise ValueError("Three-query health check requires all five FormulaNet models to succeed")


def merge_smoke_predictions(test_path, smoke_csv, smoke_report_path, output_path):
    """Independently validate all 400 rows; fallback is allowed only by both gates."""
    gate = _require_smoke_gate(test_path)
    import polars as pl
    from src.chemistry.official_identity import canonicalize_smiles_to_ik14
    from src.inference.submission import validate_submission, write_submission
    current = pl.read_parquet(test_path, columns=["molecule_id"])
    ids = _current_ids(current)
    if len(ids) != PUBLIC_TEST_MOLECULES or current.height != PUBLIC_TEST_SPECTRA:
        raise ValueError("Public commit fallback requires the hash-bound 400 IDs/1213 spectra")
    selected = ids[:SMOKE_INFERENCE_MOLECULES]
    report = json.loads(Path(smoke_report_path).read_text())
    validate_worker_report(report, expected_molecules=SMOKE_INFERENCE_MOLECULES)
    predictions = pl.read_csv(smoke_csv, schema_overrides={"molecule_id": pl.String, "smiles": pl.String})
    validate_submission(predictions, selected, csv_path=smoke_csv)
    if predictions["molecule_id"].to_list() != selected:
        raise ValueError("Actual three-query predictions changed the selected input order")
    if not canonicalize_smiles_to_ik14("C"):
        raise ValueError("Official identity validator rejected the explicit carbon fallback")
    real = dict(predictions.iter_rows())
    merged = pl.DataFrame({"molecule_id": ids,
        "smiles": [real[molecule_id] if molecule_id in real else "C" for molecule_id in ids]})
    validation = write_submission(merged, ids, output_path)
    return {"test_molecules": len(ids), "test_spectra": current.height,
        "actual_inference_molecules": len(real), "fallback_molecules": len(ids) - len(real),
        "submission_validation": validation, "submission_csv_sha256": file_sha256(output_path),
        "smoke_inference_report_sha256": file_sha256(smoke_report_path), "public_commit_gate": gate}


def probe_system_t4(dependency_root, output_path):
    """Measure native system CUDA before model startup; never install Torch."""
    dependency_root = Path(dependency_root).resolve()
    if (dependency_root / "torch/__init__.py").exists():
        raise RuntimeError("Scientific overrides must not shadow system CUDA Torch")
    # Missing scientific packages may be needed by system Torch; keep system first.
    sys.path.append(str(dependency_root))
    import torch
    available = bool(torch.version.cuda is not None and torch.cuda.is_available())
    name = torch.cuda.get_device_name() if available else None
    matched = isinstance(name, str) and re.search(r"(?:^|\W)T4(?:$|\W)", name) is not None
    proof = {"cuda_available": available, "gpu_name": name, "expected_gpu_model": "T4",
        "gpu_model_matched": matched, "native_cuda_probe_passed": False}
    if available and matched:
        tensor = torch.ones((8, 8), device="cuda")
        proof["native_cuda_probe_passed"] = bool(torch.all(tensor @ tensor == 8).item())
        torch.cuda.synchronize()
    _write_json(output_path, proof)
    print(json.dumps({"event": "actual_cuda_device_probe", **proof}), flush=True)
    if not available or not matched or proof["native_cuda_probe_passed"] is not True:
        raise RuntimeError("This Kaggle run requires an actual working system CUDA T4; measured device proof was saved")
    return proof


def _timing(report, elapsed):
    cold, loop = report.get("cold_start_seconds"), report.get("inference_loop_elapsed_seconds")
    if (type(cold) not in (int, float) or type(loop) not in (int, float)
            or not math.isfinite(cold) or not math.isfinite(loop) or cold < 0 or loop <= 0):
        raise ValueError("Actual smoke worker timings are missing or invalid")
    mean = loop / SMOKE_INFERENCE_MOLECULES
    estimate_loop = mean * PUBLIC_TEST_MOLECULES
    estimate_total = cold + estimate_loop
    return {"wrapper_elapsed_seconds": elapsed, "cold_start_seconds": cold,
        "cold_start_scope": "worker bundle reverification plus model/catalogue loading; combined timing",
        "inference_loop_elapsed_seconds": loop,
        "inference_loop_scope": "CPU preparation, features, retrieval, scoring and CSV validation; combined timing",
        "mean_inference_loop_seconds_per_query": mean,
        "estimated_400_inference_loop_seconds": estimate_loop,
        "estimated_400_total_seconds": estimate_total,
        "estimated_400_under_two_hours": estimate_total < SMOKE_HEALTH_LIMIT_SECONDS,
        "estimate_scope": "linear estimate from three real queries; excludes wrapper/bootstrap overhead; batch effects unknown",
        "independent_model_phase_timings_measured": False}


def run(args, *, runner=None, monotonic=None):
    """Run fresh children; the full branch never constructs a subset or fallback."""
    runner = subprocess.run if runner is None else runner
    monotonic = time.monotonic if monotonic is None else monotonic
    started = monotonic()
    gate = public_commit_gate(args.test_path)
    smoke = use_public_commit_smoke(gate)
    output = Path(args.output_path).resolve()
    working = Path(args.working_root).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    private = working / "stage3-public-commit-smoke"
    private.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve()
    environment = dict(os.environ)
    environment["PYTHONNOUSERSITE"] = "1"
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONPATH"] = str(Path(args.bundle_root).resolve())

    def launch(command):
        remaining = args.timeout_seconds - (monotonic() - started)
        if smoke:
            remaining = min(remaining, SMOKE_HEALTH_LIMIT_SECONDS - (monotonic() - started))
        if remaining <= 0:
            raise TimeoutError("Current-test execution budget expired; no success report was issued")
        runner(command, check=True, env=environment, timeout=remaining)

    common = ["--bundle-root", str(args.bundle_root), "--dependency-root", str(args.dependency_root),
        "--test-path", str(args.test_path), "--output-path", str(output), "--working-root", str(working)]
    gpu_proof = private / "actual_cuda_device.json"
    launch([sys.executable, "-I", "-B", str(script), "--internal-stage", "gpu-probe", *common,
        "--stage-result", str(gpu_proof)])
    worker = [sys.executable, "-I", "-B", str(Path(args.bundle_root) / "src/inference/stage3_bundle.py"),
        "--bundle-root", str(args.bundle_root), "--dependency-root", str(args.dependency_root)]
    if not smoke:
        # No expected count, input projection or fallback: Kaggle's complete live file.
        launch([*worker, "--test-path", str(args.test_path), "--output-path", str(output)])
        report_path = output.with_name(REPORT_NAME)
        report = json.loads(report_path.read_text())
        validate_worker_report(report)
        report.update(public_commit_gate=gate, actual_inference_molecules=report["test_molecules"],
            fallback_molecules=0, full_current_test_inference_executed=True,
            actual_400_inference_executed=report["test_molecules"] == PUBLIC_TEST_MOLECULES,
            commit_wrapper_elapsed_seconds=monotonic() - started)
        _write_json(report_path, report)
        return report

    subset = private / "public_first_three.parquet"
    prepared_path = private / "subset_preparation.json"
    launch([sys.executable, "-I", "-B", str(script), "--internal-stage", "prepare", *common,
        "--subset-path", str(subset), "--stage-result", str(prepared_path)])
    smoke_output = private / "actual-three" / "submission.csv"
    smoke_output.parent.mkdir(parents=True, exist_ok=True)
    launch([*worker, "--test-path", str(subset), "--output-path", str(smoke_output),
        "--expected-molecules", str(SMOKE_INFERENCE_MOLECULES)])
    smoke_report_path = smoke_output.with_name(REPORT_NAME)
    actual = json.loads(smoke_report_path.read_text())
    validate_worker_report(actual, expected_molecules=SMOKE_INFERENCE_MOLECULES)
    merged_path = private / "full_csv_validation.json"
    launch([sys.executable, "-I", "-B", str(script), "--internal-stage", "merge", *common,
        "--smoke-csv", str(smoke_output), "--smoke-report", str(smoke_report_path),
        "--stage-result", str(merged_path)])
    merged = json.loads(merged_path.read_text())
    elapsed = monotonic() - started
    if elapsed >= SMOKE_HEALTH_LIMIT_SECONDS:
        raise TimeoutError("Public smoke exceeded the two-hour health limit; no verified smoke report was issued")
    timing = _timing(actual, elapsed)
    inherited = ("execution_environment", "bundle_verification", "python_socket_network_blocked",
        "network_isolation_verified", "production_cv_blacklist_loaded", "kaggle_submitted",
        "inference_device", "gpu_name", "peak_cuda_memory_bytes", "gpu_execution_settings")
    report = {key: actual[key] for key in inherited if key in actual}
    report.update(merged, status=SMOKE_STATUS if timing["estimated_400_under_two_hours"] else "FAST_PUBLIC_COMMIT_SMOKE_HEALTH_FAILED", model_scope="5fold_ensemble",
        elapsed_seconds=elapsed, actual_400_inference_executed=False,
        full_current_test_inference_executed=False, smoke_health_limit_seconds=SMOKE_HEALTH_LIMIT_SECONDS,
        smoke_health_limit_passed=timing["estimated_400_under_two_hours"], timing=timing,
        cold_start_seconds=timing["cold_start_seconds"],
        inference_loop_elapsed_seconds=timing["inference_loop_elapsed_seconds"],
        mean_inference_loop_seconds_per_query=timing["mean_inference_loop_seconds_per_query"],
        estimated_400_inference_loop_seconds=timing["estimated_400_inference_loop_seconds"],
        estimated_400_total_seconds=timing["estimated_400_total_seconds"],
        estimated_400_under_two_hours=timing["estimated_400_under_two_hours"],
        formula_failure_queries=actual["formula_failure_queries"],
        formula_ensemble_successful_models_distribution=actual["formula_ensemble_successful_models_distribution"],
        actual_cuda_device_probe=json.loads(gpu_proof.read_text()),
        smoke_inference_report_path=str(smoke_report_path.relative_to(working)),
        smoke_inference_report_path_base="working_root",
        inference_statistics_scope="Only three real predictions; other 397 rows are explicit format-only C fallback",
        fallback_is_model_prediction=False, scores={"cv": None, "leaderboard": None})
    _write_json(output.with_name(REPORT_NAME), report)
    print(json.dumps({"status": report["status"], "actual_inference_molecules": 3,
        "fallback_molecules": 397, "test_molecules": 400, "actual_400_inference_executed": False,
        "elapsed_seconds": elapsed, "timing": timing, "kaggle_submitted": False}), flush=True)
    if not timing["estimated_400_under_two_hours"]:
        raise TimeoutError("Actual three-query linear estimate exceeds two hours; health-failed report was saved")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle-root", "dependency-root", "test-path", "output-path", "working-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=9 * 3600 - 30)
    parser.add_argument("--internal-stage", choices=("gpu-probe", "prepare", "merge"))
    for name in ("subset-path", "smoke-csv", "smoke-report", "stage-result"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args(argv)
    if not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0:
        parser.error("timeout must be positive and finite")
    if args.internal_stage:
        if args.stage_result is None:
            parser.error("Internal fresh stages require --stage-result")
        if args.internal_stage == "gpu-probe":
            probe_system_t4(args.dependency_root, args.stage_result)
        else:
            _activate_data_environment(args.bundle_root, args.dependency_root)
            if args.internal_stage == "prepare":
                if args.subset_path is None:
                    parser.error("Subset stage requires its output path")
                _write_json(args.stage_result, prepare_smoke_subset(args.test_path, args.subset_path))
            else:
                if args.smoke_csv is None or args.smoke_report is None:
                    parser.error("Merge stage requires real three-query CSV and report")
                _write_json(args.stage_result, merge_smoke_predictions(args.test_path, args.smoke_csv,
                    args.smoke_report, args.output_path))
        return 0
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
