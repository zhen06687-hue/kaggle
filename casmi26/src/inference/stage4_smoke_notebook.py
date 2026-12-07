"""Public three-query rehearsal outside the unchanged full-inference release.

Only the exact official placeholder input, with an empty competition-rerun
flag, may use this wrapper. Every other input runs the original full Notebook
cell verbatim. The three real predictions still use the sealed ten-model,
full-catalogue Stage4 callable; fallback rows are explicitly counted.
"""
from __future__ import annotations

import hashlib
import inspect
import os
import re

PUBLIC_TEST_SHA256 = "2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0"
SMOKE_MOLECULES = 3
PUBLIC_MOLECULES = 400
SMOKE_STATUS = "STAGE4_PUBLIC3_SMOKE_COMPLETED"


def is_public_commit_smoke(test_sha256, public_test_sha256=PUBLIC_TEST_SHA256):
    return (not bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN"))) and (test_sha256 == public_test_sha256)


def select_inference_ids(molecule_ids, smoke_mode):
    ids = list(dict.fromkeys(molecule_ids))
    if not ids or any(not isinstance(value, str) or not value.strip() for value in ids):
        raise ValueError("Current test IDs must be nonempty strings")
    if smoke_mode:
        if len(ids) != PUBLIC_MOLECULES:
            raise ValueError("The exact public rehearsal must contain 400 unique IDs")
        return ids[:SMOKE_MOLECULES]
    return ids


def compose_public_smoke_rows(molecule_ids, real_predictions, canonical_fallback):
    ids = select_inference_ids(molecule_ids, True)
    all_ids = list(dict.fromkeys(molecule_ids))
    rows = list(real_predictions)
    actual = {row["molecule_id"]: row["smiles"] for row in rows}
    if len(rows) != SMOKE_MOLECULES or len(actual) != SMOKE_MOLECULES or set(actual) != set(ids):
        raise ValueError("Exactly the first three current IDs must have real predictions")
    if not isinstance(canonical_fallback, str) or not canonical_fallback:
        raise ValueError("A separately RDKit-validated canonical fallback is required")
    return [{"molecule_id": query, "smiles": actual[query] if query in actual else canonical_fallback}
            for query in all_ids]


def finish_notebook_report(report, whole_seconds):
    """Include measured Notebook bootstrap in the explicitly unverified estimate."""
    import math
    if not math.isfinite(whole_seconds) or not 0 <= whole_seconds < 9*3600:
        raise ValueError("The actual whole Notebook must stay within nine hours")
    report = dict(report)
    report.update(whole_notebook_elapsed_seconds=whole_seconds, whole_notebook_budget_seconds=9*3600,
        whole_notebook_runtime_scope="bootstrap + fresh worker + final output validation")
    if report["status"] == "STAGE4_PUBLIC3_SMOKE_COMPLETED":
        timing = dict(report["timing_estimate"])
        worker_elapsed = report["whole_worker_elapsed_seconds"]
        values = [worker_elapsed, timing["fixed_startup_seconds"], timing["sample_loop_seconds"],
            timing["sample_mean_seconds_per_molecule"], timing["projected_400_seconds"]]
        if any(not math.isfinite(value) or value < 0 for value in values) or worker_elapsed > whole_seconds:
            raise ValueError("Measured public timing components must be finite and consistent")
        overhead = whole_seconds-worker_elapsed
        timing.update(worker_fixed_startup_seconds=timing["fixed_startup_seconds"],
            worker_projected_400_seconds=timing["projected_400_seconds"], notebook_overhead_seconds=overhead,
            fixed_startup_seconds=timing["fixed_startup_seconds"]+overhead,
            projected_400_seconds=timing["projected_400_seconds"]+overhead,
            projected_400_whole_notebook_seconds=timing["projected_400_seconds"]+overhead,
            projection_scope="measured Notebook overhead + worker fixed startup + 400 times measured three-query mean")
        report.update(timing_estimate=timing,
            actual_400_under_25_minutes_including_bootstrap=False,
            actual_400_under_30_minutes_including_bootstrap=False)
    return report


_WORKER_MAIN = r'''
def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b""): h.update(block)
    return h.hexdigest()


def checked_bundle_api(root, expected):
    manifest_path = root / "stage4_bundle_manifest.json"
    assert file_sha(manifest_path) == expected
    manifest = json.loads(manifest_path.read_text())
    row = next(row for row in manifest["files"] if row["path"] == "src/inference/stage4_bundle.py" and row["role"] == "source")
    entry = root / row["path"]
    assert not entry.is_symlink() and entry.is_file() and file_sha(entry) == row["sha256"]
    assert entry.resolve().is_relative_to(root.resolve())
    return runpy.run_path(str(entry))


def main(argv=None):
    parser = argparse.ArgumentParser()
    for name in ("bundle-root", "dependency-root", "test-path", "output-path", "cache-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--bundle-manifest-sha256", required=True)
    parser.add_argument("--timeout-seconds", type=float, required=True)
    args = parser.parse_args(argv)
    assert 0 < args.timeout_seconds < 9*3600
    def expired(signum, frame): raise TimeoutError("Public rehearsal runtime budget expired")
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, args.timeout_seconds)
    worker_started = time.monotonic()
    input_sha = file_sha(args.test_path)
    api = checked_bundle_api(args.bundle_root, args.bundle_manifest_sha256)
    # Recheck in this fresh child: a nonempty flag (including '0') always runs
    # the original complete current input, without creating a subset/fallback.
    if not is_public_commit_smoke(input_sha):
        api["run_full_inference"](args.bundle_root, args.test_path, args.output_path,
            dependency_root=args.dependency_root, expected_manifest_sha256=args.bundle_manifest_sha256,
            require_t4x2=True, chemistry_workers=4, chemistry_cache_root=args.cache_root)
        return 0
    api["verify_small_assets_stdlib"](args.bundle_root, expected_manifest_sha256=args.bundle_manifest_sha256)
    api["_system_cuda_snapshot"](args.dependency_root)
    sys.path[:0] = [str(args.dependency_root), str(args.bundle_root)]
    sys.dont_write_bytecode = True
    import torch
    assert torch.cuda.is_available() is True and torch.version.cuda is not None
    names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    api["validate_cuda_inventory"](names, require_t4x2=True)
    print(json.dumps({"event": "public3_real_gpu_verified", "cuda_available": True, "gpu_names": names,
        "system_cuda_torch_preserved": True, "actual_inference_molecules_planned": SMOKE_MOLECULES}), flush=True)
    import polars as pl
    frame = pl.read_parquet(args.test_path)
    all_ids = frame["molecule_id"].unique(maintain_order=True).to_list()
    selected = select_inference_ids(all_ids, True)
    trial_root = args.output_path.parent / "stage4_public3"
    trial_root.mkdir(parents=True, exist_ok=True)
    subset_path = trial_root / "test_first3.parquet"
    frame.filter(pl.col("molecule_id").is_in(selected)).write_parquet(subset_path)
    sample_csv = trial_root / "submission.csv"
    sample = api["run_full_inference"](args.bundle_root, subset_path, sample_csv,
        dependency_root=args.dependency_root, expected_manifest_sha256=args.bundle_manifest_sha256,
        expected_molecules=SMOKE_MOLECULES, require_t4x2=True, chemistry_workers=4,
        chemistry_cache_root=args.cache_root)
    measured_before_fallback = time.monotonic() - worker_started
    assert sample["status"] == "STAGE4_FULL_INFERENCE_COMPLETED" and sample["actual_inference_molecules"] == SMOKE_MOLECULES
    assert sample["fallback_molecules"] == 0 and sample["actual_cuda_scoring_verified"] is True
    assert sample["catalogue"]["rows"] == 4230315
    assert sample["production_loading"]["chemistry_execution_options"] == {"chemistry_workers": 4, "chemistry_parallel_backend": "spawn"}
    from rdkit import Chem, rdBase
    from src.chemistry.official_identity import canonicalize_smiles_to_ik14
    from src.inference.submission import write_submission
    assert rdBase.rdkitVersion == "2026.03.3"
    molecule = Chem.MolFromSmiles("CCO")
    fallback = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=False)
    assert canonicalize_smiles_to_ik14(fallback)
    predictions = pl.read_csv(sample_csv, schema_overrides={"molecule_id": pl.String, "smiles": pl.String}).to_dicts()
    composed = compose_public_smoke_rows(all_ids, predictions, fallback)
    # Input/flag must still agree before exposing a public fallback artifact.
    assert file_sha(args.test_path) == input_sha and is_public_commit_smoke(input_sha)
    validation = write_submission(pl.DataFrame(composed), all_ids, args.output_path)
    assert validation["assertions_count"] == 10 and validation["all_passed"] and validation["molecules"] == PUBLIC_MOLECULES
    sample_report_path = sample_csv.with_name("stage4_offline_inference_report.json")
    sample_loop = sample["inference_loop_elapsed_seconds"]
    fixed_seconds = measured_before_fallback - sample_loop
    assert fixed_seconds >= 0 and sample_loop >= 0
    report = {**sample, "status": SMOKE_STATUS, "test_molecules": PUBLIC_MOLECULES,
        "test_spectra": frame.height, "actual_inference_molecules": SMOKE_MOLECULES,
        "fallback_molecules": PUBLIC_MOLECULES-SMOKE_MOLECULES,
        "all_current_test_molecules_inferred": False, "public_commit_shortcut_used": True,
        "submission_validation": validation, "actual_test_sha256": input_sha,
        "submission_sha256": file_sha(args.output_path),
        "whole_worker_elapsed_seconds": time.monotonic()-worker_started,
        "elapsed_seconds": time.monotonic()-worker_started,
        "elapsed_scope": "public rehearsal: fixed startup + three full-pipeline queries + 397 canonical fallbacks + 400-row format validation",
        "sample_molecule_ids": selected,
        "actual_full400_under_25_minutes": False, "actual_full400_under_30_minutes": False,
        "sample_report": {"path": "stage4_public3/stage4_offline_inference_report.json", "sha256": file_sha(sample_report_path)},
        "sample_submission": {"path": "stage4_public3/submission.csv", "sha256": file_sha(sample_csv)},
        "sample_test": {"path": "stage4_public3/test_first3.parquet", "sha256": file_sha(subset_path)},
        "smoke_worker_sha256": file_sha(Path(__file__)),
        "smoke_policy": {"format": "casmi26-public3-exact-placeholder-doublelock-v1",
            "public_test_sha256": PUBLIC_TEST_SHA256, "actual_test_sha256": input_sha,
            "competition_rerun_environment_is_nonempty": bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")),
            "doublelock_environment_empty": not bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")),
            "doublelock_public_hash_matched": input_sha == PUBLIC_TEST_SHA256,
            "hidden_full_inference_enforced": True, "public_sample_size": SMOKE_MOLECULES,
            "canonical_valid_fallback_rows": PUBLIC_MOLECULES-SMOKE_MOLECULES,
            "sealed_full_inference_dataset_modified": False},
        "timing_estimate": {"fixed_startup_seconds": fixed_seconds, "sample_loop_seconds": sample_loop,
            "sample_mean_seconds_per_molecule": sample_loop/SMOKE_MOLECULES,
            "projected_400_seconds": fixed_seconds+PUBLIC_MOLECULES*sample_loop/SMOKE_MOLECULES,
            "method": "observed fixed startup + 400 times measured three-query mean",
            "projection_is_unverified": True, "performance_target_enforced_from_projection": False},
        "inference_scope": "exact public placeholder: first 3 IDs full Stage4; remaining 397 canonical fallback; hidden input always full",
        "native_hidden_or_full400_success_claimed": False}
    destination = args.output_path.with_name("stage4_offline_inference_report.json")
    destination.write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"status": SMOKE_STATUS, "actual_inference_molecules": SMOKE_MOLECULES,
        "fallback_molecules": PUBLIC_MOLECULES-SMOKE_MOLECULES, "all_ten_format_assertions_passed": True,
        "timing_estimate": report["timing_estimate"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def smoke_worker_source():
    preamble = ("from __future__ import annotations\nimport argparse, hashlib, json, os, runpy, signal, sys, time\n"
                "from pathlib import Path\n"
                f"PUBLIC_TEST_SHA256 = {PUBLIC_TEST_SHA256!r}\nSMOKE_MOLECULES = 3\nPUBLIC_MOLECULES = 400\nSMOKE_STATUS = {SMOKE_STATUS!r}\n")
    helpers = "\n\n".join(inspect.getsource(function) for function in
        (is_public_commit_smoke, select_inference_ids, compose_public_smoke_rows))
    return preamble + helpers + "\n" + _WORKER_MAIN


def stage4_smoke_notebook(bundle_manifest_sha256, public_test_sha256=PUBLIC_TEST_SHA256):
    if not isinstance(bundle_manifest_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", bundle_manifest_sha256) is None:
        raise ValueError("Bind the real sealed bundle manifest SHA")
    if public_test_sha256 != PUBLIC_TEST_SHA256:
        raise ValueError("Only the exact official public-placeholder test hash is authorized")
    from src.inference.stage4_bundle import NOTEBOOK_BOOTSTRAP, NOTEBOOK_INFERENCE
    worker = smoke_worker_source()
    worker_sha = hashlib.sha256(worker.encode()).hexdigest()
    inference = '''# Hash + environment double lock: every hidden rerun follows the original full cell.
test_candidates = [p for p in Path("/kaggle/input").rglob("test.parquet") if not p.resolve().is_relative_to(BUNDLE_ROOT)]
assert len(test_candidates) == 1
TEST_PATH = test_candidates[0]
is_public_commit_smoke = (not bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN"))) and (sha(TEST_PATH) == PUBLIC_TEST_SHA256)
if not is_public_commit_smoke:
    exec(ORIGINAL_FULL_INFERENCE_SOURCE, globals())
else:
    worker_path = TEMP_ROOT / "stage4_public3_smoke_worker.py"
    worker_path.write_text(PUBLIC3_WORKER_SOURCE)
    assert sha(worker_path) == EXPECTED_PUBLIC3_WORKER_SHA256
    OUTPUT_PATH = WORKING_ROOT / "submission.csv"
    remaining = 9*3600 - (time.monotonic()-NOTEBOOK_STARTED) - 30
    assert remaining > 0
    worker_environment = dict(os.environ)
    worker_environment["PYTHONNOUSERSITE"] = "1"
    worker_environment["PYTHONDONTWRITEBYTECODE"] = "1"
    worker_environment["NUMBA_CACHE_DIR"] = str(TEMP_ROOT / "stage4_numba_cache")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "POLARS_MAX_THREADS"):
        worker_environment[name] = "1"
    subprocess.run([sys.executable, "-I", "-B", str(worker_path), "--bundle-root", str(BUNDLE_ROOT),
        "--dependency-root", str(DEPENDENCY_ROOT), "--test-path", str(TEST_PATH), "--output-path", str(OUTPUT_PATH),
        "--bundle-manifest-sha256", EXPECTED_STAGE4_MANIFEST_SHA256,
        "--cache-root", str(TEMP_ROOT / "runtime-cache"), "--timeout-seconds", str(remaining)],
        env=worker_environment, check=True, timeout=remaining)
    report = json.loads(OUTPUT_PATH.with_name("stage4_offline_inference_report.json").read_text())
    # A child independently rechecks the lock; if input/flag was replaced, it
    # must perform complete inference and return the original full report.
    if report["status"] == "STAGE4_FULL_INFERENCE_COMPLETED":
        assert report["all_current_test_molecules_inferred"] and report["fallback_molecules"] == 0
        assert report["actual_inference_molecules"] == report["test_molecules"]
    else:
        assert report["status"] == "STAGE4_PUBLIC3_SMOKE_COMPLETED"
        assert report["test_molecules"] == 400 and report["actual_inference_molecules"] == 3 and report["fallback_molecules"] == 397
        assert not report["all_current_test_molecules_inferred"] and report["public_commit_shortcut_used"]
        assert report["smoke_worker_sha256"] == EXPECTED_PUBLIC3_WORKER_SHA256
        assert report["smoke_policy"]["public_test_sha256"] == PUBLIC_TEST_SHA256
        assert report["actual_test_sha256"] == sha(TEST_PATH) == PUBLIC_TEST_SHA256
        assert not report["smoke_policy"]["competition_rerun_environment_is_nonempty"]
    assert report["actual_cuda_scoring_verified"] and report["execution_environment"]["system_cuda_torch_preserved"]
    assert report["execution_environment"]["python_target_executed"] == "3.13"
    assert report["bundle_verification"]["manifest_sha256"] == EXPECTED_STAGE4_MANIFEST_SHA256
    assert report["submission_validation"]["assertions_count"] == 10 and report["submission_validation"]["all_passed"]
    assert time.monotonic()-NOTEBOOK_STARTED < 9*3600
    report = finish_notebook_report(report, time.monotonic()-NOTEBOOK_STARTED)
    OUTPUT_PATH.with_name("stage4_offline_inference_report.json").write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False)+"\\n")
    print(json.dumps({"status": report["status"], "actual_inference_molecules": report["actual_inference_molecules"],
        "fallback_molecules": report["fallback_molecules"], "whole_notebook_elapsed_seconds": report["whole_notebook_elapsed_seconds"]}), flush=True)
'''
    configuration = (f"EXPECTED_STAGE4_MANIFEST_SHA256 = {bundle_manifest_sha256!r}\n"
        f"PUBLIC_TEST_SHA256 = {public_test_sha256!r}\n"
        f"EXPECTED_PUBLIC3_WORKER_SHA256 = {worker_sha!r}\n"
        f"PUBLIC3_WORKER_SOURCE = {worker!r}\nORIGINAL_FULL_INFERENCE_SOURCE = {NOTEBOOK_INFERENCE!r}\n"
        + inspect.getsource(finish_notebook_report) + "\n")
    cells = [{"cell_type": "markdown", "metadata": {}, "source": [
        "# CASMI26 Stage4 — public three-query GPU rehearsal\n",
        "Exact public placeholder only: 3 real full-pipeline predictions and 397 explicitly reported legal fallback rows. Hidden reruns and changed inputs run complete original five-fold inference.\n"]}]
    for text in (configuration, NOTEBOOK_BOOTSTRAP, inference):
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(keepends=True)})
    return {"nbformat": 4, "nbformat_minor": 5, "metadata": {"gpu": True,
        "kernelspec": {"display_name": "Python3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"}}, "cells": cells}
