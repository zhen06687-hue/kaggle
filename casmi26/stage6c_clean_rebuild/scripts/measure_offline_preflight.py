"""Measure the 30-molecule AutoDL run inside the verified offline wrapper."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path


MIB = 1024**2
GIB = 1024**3
RUNTIME_MODULES = (
    "clean_pipeline.py", "prepare_isomers.py", "library_core.py", "clean_ranker.py",
    "negphys.py", "ablate_stage5.py", "forward_clean.py", "verify_forward_assets.py",
    "build_massbank_library.py",
)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def measure_gpu_memory():
    response = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True, timeout=8,
    )
    values = [int(row.strip()) * MIB for row in response.stdout.splitlines() if row.strip()]
    if not values:
        raise RuntimeError("The GPU memory probe returned no devices")
    return values


def projected_t4_seconds(report, wall_seconds, *, cuda_activity_seconds=None):
    # Single T4 scaling even when Kaggle exposes two devices. All recorded time
    # inside a neural/forward stage receives the GPU factor, including its CPU
    # preprocessing. Factors are declared assumptions, not Kaggle benchmarks.
    total_s = float(report["elapsed_seconds"])
    if cuda_activity_seconds is None:
        gpu_s = sum(float(report["stage_seconds"].get(stage, 0.0))
                    for stage in ("stage3_neural", "stage5_forward"))
        timing_method = "entire mixed neural and forward stage walls treated as GPU"
    else:
        gpu_s = float(cuda_activity_seconds)
        timing_method = "CUPTI interval union for kernels, copies and CUDA host API; measured residual wall"
    if not 0 <= gpu_s <= total_s <= wall_seconds + 1:
        raise ValueError("Pipeline stage timings disagree with external elapsed time")
    cpu_s = max(0.0, total_s - gpu_s)
    startup_s = max(0.0, wall_seconds - total_s)
    cpu_factor = 3.0
    gpu_factor = 10.0
    headroom_factor = 1.25
    kaggle_bootstrap_s = 15 * 60
    startup_factor = cpu_factor if cuda_activity_seconds is None else gpu_factor
    seconds = kaggle_bootstrap_s + headroom_factor * (
        startup_s * startup_factor + (400.0 / 30) * (cpu_s * cpu_factor + gpu_s * gpu_factor))
    return seconds, {
        "timing_method": timing_method, "startup_slowdown": startup_factor,
        "modelled_t4_gpus_used": 1, "gpu_stage_slowdown": gpu_factor,
        "cpu_and_startup_slowdown": cpu_factor, "headroom_factor": headroom_factor,
        "additional_kaggle_unpack_and_bootstrap_seconds": kaggle_bootstrap_s,
        "auto_dl_cpu_and_other_seconds": cpu_s, "auto_dl_neural_and_forward_seconds": gpu_s,
        "auto_dl_startup_seconds": startup_s,
    }


def measure(config, input_file, output, evidence_path, *, profile_cuda_work=False):
    source = Path(__file__).resolve().parents[1]
    offline = source / "scripts/run_offline_smoke.py"
    pipeline = source / "src/clean_pipeline.py"
    log = evidence_path.parent / "offline_preflight.log"
    if output.exists() or evidence_path.exists():
        raise FileExistsError("Offline validation destinations must be new")
    command = [
        sys.executable, "-u", str(offline), sys.executable, "-u", str(pipeline), "run",
        "--config", str(config), "--test-parquet", str(input_file),
        "--max-molecules", "30", "--output-dir", str(output),
    ]
    timing_receipt = None
    if profile_cuda_work:
        profile_source = source / "scripts/profile_pipeline_cuda.py"
        profile_source_sha = sha256(profile_source)
        timing_receipt = evidence_path.parent / "offline_cuda_activity.json"
        command = [
            sys.executable, "-u", str(offline), sys.executable, "-u", str(profile_source),
            "--config", str(config), "--test-parquet", str(input_file),
            "--output-dir", str(output), "--timing-receipt", str(timing_receipt),
        ]
    source_digests = {name: sha256(source / "src" / name) for name in RUNTIME_MODULES}
    initial = measure_gpu_memory()
    samples = 1
    observed = initial[:]
    start = time.monotonic()
    with log.open("x", encoding="utf-8") as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        while process.poll() is None:
            rows = measure_gpu_memory()
            if len(rows) != len(initial):
                raise RuntimeError("The number of visible devices changed during measurement")
            observed = [max(previous, current) for previous, current in zip(observed, rows, strict=True)]
            samples += 1
            time.sleep(1.0)
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command)
    wall = time.monotonic() - start
    network_events = []
    with log.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.startswith("{"):
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("event") == "offline_network_filter_ready":
                network_events.append(row)
    network = len(network_events) == 1 and all(
        network_events[0].get(key) == "EPERM" for key in ("ipv4", "ipv6"))
    if source_digests != {name: sha256(source / "src" / name) for name in RUNTIME_MODULES}:
        raise RuntimeError("Runtime module bytes changed during the offline test")
    report_path = output / "run_summary.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    resources = report["resources"]
    allocator_peak = max((device["peak_reserved_bytes"] for device in resources["cuda_devices"]), default=0)
    driver_peak = max(observed)
    ram_peak = int(resources["peak_process_rss_bytes"] or 0)
    cuda_activity = None
    if profile_cuda_work:
        if sha256(profile_source) != profile_source_sha:
            raise RuntimeError("The CUDA profiler changed during preflight")
        cuda_activity = json.loads(timing_receipt.read_text(encoding="utf-8"))["cuda_activity_seconds"]
    projection, assumptions = projected_t4_seconds(report, wall, cuda_activity_seconds=cuda_activity)
    checks = {
        "at_least_one_gpu_measurement": samples >= 2 and allocator_peak > 0,
        "offline": network, "exactly_30_real_molecules": report["real_molecules_processed"] == 30,
        "ten_submission_assertions": len(report["assertions"]) == 10 and all(report["assertions"].values()),
        "gpu_memory_below_12_gib": 0 < max(allocator_peak, driver_peak) < 12 * GIB,
        "ram_below_24_gib": 0 < ram_peak < 24 * GIB,
        "estimated_under_4_5h": 0 < projection <= 4.5 * 3600,
    }
    status = "READY" if all(checks.values()) and report["status"] == "READY" else "FAILED"
    evidence = {
        "runtime_source_sha256": source_digests,
        "status": status, "preflight_count": report["real_molecules_processed"],
        "report_sha256": sha256(report_path), "config_sha256": sha256(config),
        "actual_input_sha256": sha256(input_file), "offline_wrapper_sha256": sha256(offline),
        "offline_log_sha256": sha256(log), "network_filter_proven": network,
        "cuda_peak_bytes": max(allocator_peak, driver_peak), "ram_peak_bytes": ram_peak,
        "t4_400_extrapolated_hours": projection / 3600, "t4_assumptions": assumptions,
        "driver_samples": samples, "driver_per_device_peak_sampled_bytes": observed,
        "torch_peak_reserved_bytes": allocator_peak, "whole_command_seconds": wall,
        "checks": checks,
    }
    if profile_cuda_work:
        evidence["cuda_activity_receipt_sha256"] = sha256(timing_receipt)
        evidence["cuda_profiler_sha256"] = profile_source_sha
    with evidence_path.open("x", encoding="utf-8") as stream:
        json.dump(evidence, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    if status != "READY":
        raise RuntimeError(f"Offline preflight acceptance failed: {checks}")
    return evidence


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--test-parquet", type=Path, required=True)
    parser.add_argument("--pipeline-output", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--profile-cuda-work", action="store_true")
    args = parser.parse_args(argv)
    measure(args.config, args.test_parquet, args.pipeline_output, args.evidence,
            profile_cuda_work=args.profile_cuda_work)


if __name__ == "__main__":
    main()
