"""Offline Stage 1 artifact integrity and explicit AutoDL hardware probes.

Passing this check establishes the frozen Stage 1 inputs, not completion of the
external candidate library, training, shutdown, or the complete Stage 3 task.
This module intentionally needs only the Python standard library.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import subprocess
from typing import Mapping


RAW_FILES = ("train.parquet", "test.parquet", "sample_submission.csv")
FOLD_FILES = (
    "candidate_structures.parquet", "forbidden_candidate_keys.parquet",
    "ground_truth.parquet", "query_indices.parquet", "reference_indices.parquet",
    "train_indices.parquet",
)
REQUIRED_ARTIFACTS = frozenset(
    [f"raw/{name}" for name in RAW_FILES]
    + ["processed/unique_molecules.parquet", "processed/clean_train_meta.parquet"]
    + [f"cv_splits/fold_{fold}/{name}" for fold in range(5) for name in FOLD_FILES]
)


def _absolute_source_path(value: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ValueError("Artifact paths must be nonempty absolute POSIX paths")
    path = PurePosixPath(value)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("Artifact paths must be absolute and cannot contain traversal")
    return path


def remap_artifact_path(source_path: str, storage_root: str | Path,
                        source_storage_root: str) -> Path:
    """Map the frozen manifest's CPU paths to raw/processed/cv_splits on disk.

    Legacy official downloads lived outside ``storage_root`` under a ``data``
    directory. Only the three known raw filenames may use that legacy mapping.
    Unknown locations, traversal and symlinks escaping the target root fail.
    """
    source = _absolute_source_path(source_path)
    original_root = _absolute_source_path(source_storage_root)
    try:
        relative = source.relative_to(original_root).as_posix()
    except ValueError:
        if source.name not in RAW_FILES or source.parent.name != "data":
            raise ValueError("Artifact is outside the recognized source locations") from None
        relative = f"raw/{source.name}"
    if relative not in REQUIRED_ARTIFACTS:
        raise ValueError("Artifact does not map to a required Stage 1 file")
    target_root = Path(storage_root).resolve()
    target = target_root / relative
    if not target.resolve().is_relative_to(target_root):
        raise ValueError("Artifact target escapes storage root")
    return target


def _sha256(path: Path, chunk_size: int) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_stage1_artifacts(manifest: Mapping | str | Path,
                              storage_root: str | Path, *,
                              chunk_size: int = 8 * 1024 * 1024) -> dict:
    """Stream-check every required SHA-256; missing/invalid evidence is failure.

    Each report contains only target-relative filenames, counts and hashes.
    A shortened or duplicate manifest can never pass by verifying its subset.
    """
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    report = {
        "scope": "frozen_stage1_artifact_integrity_only",
        "ready": False,
        "all_required_hashes_verified": False,
        "required_count": len(REQUIRED_ARTIFACTS),
        "verified_count": 0,
        "manifest_errors": [],
        "missing_manifest_entries": [],
        "files": [],
    }
    try:
        data = (json.loads(Path(manifest).read_text())
                if isinstance(manifest, (str, Path)) else manifest)
        if not isinstance(data, Mapping) or data.get("schema_version") != 1:
            raise ValueError("Unsupported manifest schema")
        entries = data.get("files")
        if not isinstance(entries, list):
            raise ValueError("Manifest files must be a list")
        source_root = data.get("storage_root")
        _absolute_source_path(source_root)
    except (OSError, UnicodeError, ValueError, TypeError):
        report["manifest_errors"].append("manifest_unreadable_or_invalid")
        report["missing_manifest_entries"] = sorted(REQUIRED_ARTIFACTS)
        return report

    target_root = Path(storage_root).resolve()
    mapped = []
    for entry_index, entry in enumerate(entries):
        try:
            if not isinstance(entry, Mapping):
                raise ValueError("Invalid entry")
            target = remap_artifact_path(entry.get("path"), target_root, source_root)
            relative = target.relative_to(target_root).as_posix()
            expected_hash = entry.get("sha256")
            expected_size = entry.get("size_bytes")
            if not isinstance(expected_hash, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_hash):
                raise ValueError("Invalid digest")
            if (not isinstance(expected_size, int) or isinstance(expected_size, bool)
                    or expected_size < 0):
                raise ValueError("Invalid size")
            mapped.append((relative, target, expected_hash.lower(), expected_size))
        except (OSError, ValueError, TypeError):
            report["manifest_errors"].append(f"invalid_entry_{entry_index}")

    counts = Counter(item[0] for item in mapped)
    report["missing_manifest_entries"] = sorted(REQUIRED_ARTIFACTS - counts.keys())
    for relative in sorted(counts):
        if counts[relative] != 1:
            report["manifest_errors"].append(f"duplicate_target:{relative}")
    for relative, target, expected_hash, expected_size in mapped:
        row = {"path": relative, "status": "unverified"}
        try:
            if not target.is_file():
                row["status"] = "missing"
            else:
                actual_size = target.stat().st_size
                # Hash even when size differs: all present artifacts get a real
                # integrity check, never a metadata-only verification claim.
                actual_hash = _sha256(target, chunk_size)
                row.update(size_bytes=actual_size, sha256=actual_hash)
                row["status"] = ("verified" if actual_size == expected_size
                                 and actual_hash == expected_hash else "mismatch")
        except OSError:
            row["status"] = "unreadable"
        report["files"].append(row)
    report["verified_count"] = sum(
        row["status"] == "verified" and counts[row["path"]] == 1
        for row in report["files"]
    )
    report["status_counts"] = dict(Counter(row["status"] for row in report["files"]))
    report["all_required_hashes_verified"] = (
        not report["manifest_errors"] and not report["missing_manifest_entries"]
        and report["verified_count"] == len(REQUIRED_ARTIFACTS)
    )
    report["ready"] = report["all_required_hashes_verified"]
    return report


def classify_hardware(*, returncode: int | None = None, stdout: str = "",
                      binary_missing: bool = False, timed_out: bool = False) -> dict:
    """Distinguish a missing NVIDIA binary from a broken or unknown GPU probe.

    Only an actual FileNotFoundError (or an equivalent explicit remote probe)
    may set binary_missing. Exit 127 or a driver error alone never proves CPU
    mode. Raw stdout/stderr are intentionally excluded from failure reports.
    """
    result = {"mode": "blocked", "gpu_available": None, "gpus": []}
    if binary_missing and returncode is None and not timed_out and not stdout.strip():
        return {**result, "mode": "cpu", "gpu_available": False,
                "reason": "nvidia_smi_binary_missing"}
    if timed_out:
        return {**result, "reason": "nvidia_smi_timeout"}
    if binary_missing or returncode != 0:
        return {**result, "reason": "nvidia_smi_failed", "returncode": returncode}
    try:
        rows = list(csv.reader(line for line in stdout.splitlines() if line.strip()))
        if not rows:
            raise ValueError("Empty probe")
        for row in rows:
            if len(row) != 2 or not row[0].strip():
                raise ValueError("Invalid probe")
            # With the requested default CSV format memory is in MiB.
            match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(?:MiB)?\s*", row[1])
            if not match:
                raise ValueError("Invalid memory")
            memory = float(match.group(1))
            if not math.isfinite(memory) or memory <= 0:
                raise ValueError("Invalid memory")
            result["gpus"].append({"name": row[0].strip(), "memory_mib": memory})
    except (ValueError, TypeError, csv.Error):
        return {"mode": "blocked", "gpu_available": None, "gpus": [],
                "reason": "nvidia_smi_output_invalid"}
    return {**result, "mode": "gpu", "gpu_available": True,
            "reason": "nvidia_smi_healthy"}


def probe_hardware(*, timeout_seconds: float = 10, runner=None) -> dict:
    """Probe this machine only; never starts, connects to, or stops an instance."""
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    runner = runner or subprocess.run
    try:
        completed = runner(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, check=False, timeout=timeout_seconds,
        )
    except FileNotFoundError:
        return classify_hardware(binary_missing=True)
    except subprocess.TimeoutExpired:
        return classify_hardware(timed_out=True)
    except OSError:
        return {"mode": "blocked", "gpu_available": None, "gpus": [],
                "reason": "nvidia_smi_execution_error"}
    return classify_hardware(returncode=completed.returncode, stdout=completed.stdout)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--storage-root", type=Path, required=True)
    parser.add_argument("--probe-hardware", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = validate_stage1_artifacts(args.manifest, args.storage_root)
    if args.probe_hardware:
        report["hardware"] = probe_hardware()
        report["ready"] = report["ready"] and report["hardware"]["mode"] != "blocked"
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text, end="")
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
