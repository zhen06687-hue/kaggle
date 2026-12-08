#!/usr/bin/env python3
"""Real fresh-process Stage5 24-smoke or full400 offline replay, never a mock.

This script performs local inference only. It does not start/stop resources,
upload, submit, or claim a short sample establishes full400 T4 performance.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle-root", "dependency-root", "test-path", "output-root", "cache-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--bundle-manifest-sha256", required=True)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--smoke24", action="store_true")
    parser.add_argument("--expected-molecules", type=int, default=400)
    parser.add_argument("--chemistry-workers", type=int, default=20)
    parser.add_argument("--require-t4x2", action="store_true")
    args = parser.parse_args(argv)
    os.umask(0o077)
    args.output_root.mkdir(parents=True, exist_ok=True)
    test = args.test_path.resolve()
    if args.smoke24:
        # This control step only creates an observed-input subset. The real
        # fresh Python3.13/CUDA child below must infer every selected molecule.
        import polars as pl
        frame = pl.read_parquet(test)
        ids = frame["molecule_id"].unique(maintain_order=True).to_list()[:24]
        if len(ids) != 24:
            raise ValueError("A smoke24 replay requires at least 24 real test IDs")
        test = args.output_root / "observed_smoke24.parquet"
        frame.filter(pl.col("molecule_id").is_in(ids)).write_parquet(test)
    count = 24 if args.smoke24 else args.expected_molecules
    output = args.output_root / "submission.csv"
    environment = dict(os.environ)
    environment.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    for option in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "POLARS_MAX_THREADS"):
        environment[option] = "1"
    command = [str(args.python), "-I", "-B", str(args.bundle_root / "src/inference/stage5_bundle.py"),
        "--bundle-root", str(args.bundle_root.resolve()), "--dependency-root", str(args.dependency_root.resolve()),
        "--test-path", str(test), "--output-path", str(output.resolve()),
        "--bundle-manifest-sha256", args.bundle_manifest_sha256, "--expected-molecules", str(count),
        "--chemistry-workers", str(args.chemistry_workers), "--chemistry-cache-root", str(args.cache_root.resolve())]
    if args.require_t4x2:
        command.append("--require-t4x2")
    started = time.monotonic()
    log = args.output_root / "fresh_process.log"
    with log.open("wb") as stream:
        subprocess.run(command, env=environment, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=9 * 3600)
    report_path = args.output_root / "stage5_offline_inference_report.json"
    report = json.loads(report_path.read_text())
    if (report["status"] != "STAGE5_FULL_INFERENCE_COMPLETED" or report["actual_inference_molecules"] != count
            or report["fallback_molecules"] or report["submission_validation"]["assertions_count"] != 10
            or not report["submission_validation"]["all_passed"] or not report["actual_cuda_scoring_verified"]):
        raise RuntimeError("Actual replay did not satisfy its declared scope")
    receipt = {"status": "STAGE5_SMOKE24_COMPLETED" if args.smoke24 else "STAGE5_FULL400_REPLAY_COMPLETED",
        "actual_molecules": count, "elapsed_control_wall_seconds": time.monotonic() - started,
        "report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
        "log_sha256": hashlib.sha256(log.read_bytes()).hexdigest(),
        "target_t4_45min_proven": bool(count == 400 and args.require_t4x2 and report["timing"]["actual_full400_within_45_minutes"]),
        "small_sample_is_not_full400_timing_evidence": True}
    (args.output_root / "probe_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
