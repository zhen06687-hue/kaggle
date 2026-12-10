#!/usr/bin/env python3
"""Bounded, read-only asset inventory; data and model payloads are never opened.

Only the explicitly requested JSON report is written. Source hashing is optional
and restricted to regular UTF-8 .py files no larger than 2 MiB. Inventory entries
prove existence/stat metadata only, never provenance, licence, or model quality.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import sys
from typing import Any

SOURCE_LIMIT = 2 * 1024 * 1024
EXCLUDED_DIRS = {".git", ".ssh", "__pycache__", ".aws", ".azure", ".kaggle", ".gnupg"}
SENSITIVE_NAME = re.compile(
    r"(^|[._-])(secret|secrets|token|tokens|password|passwords|passwd|"
    r"credential|credentials|connection|private_key|id_rsa|id_ed25519)([._-]|$)",
    re.IGNORECASE,
)
PACKAGES = (
    "torch", "numpy", "pandas", "pyarrow", "rdkit", "lightgbm", "scipy",
    "scikit-learn", "lightning", "transformers", "kaggle",
)


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def is_sensitive_name(name: str) -> bool:
    lower = name.lower()
    return (
        lower in EXCLUDED_DIRS
        or lower == ".env"
        or lower.startswith(".env.")
        or lower == "kaggle.json"
        or lower.endswith((".pem", ".key", ".p12", ".pfx"))
        or bool(SENSITIVE_NAME.search(lower))
    )


def lexical_absolute(path: str | Path) -> Path:
    """Make an absolute lexical path, without following symlinks."""
    return Path(os.path.abspath(os.fspath(path)))


def reject_symlink_components(path: Path) -> None:
    """Reject a symlink root/output or symlink ancestor before any traversal."""
    for component in reversed((path, *path.parents)):
        try:
            mode = component.lstat().st_mode
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(mode):
            raise ValueError("symlink path components are not accepted")


def source_sha256(path: Path, expected: os.stat_result) -> dict[str, str]:
    """Read a bounded regular .py source, without following a symlink."""
    if path.suffix.lower() != ".py" or not stat.S_ISREG(expected.st_mode):
        return {"source_hash_state": "ineligible"}
    if expected.st_size > SOURCE_LIMIT:
        return {"source_hash_state": "source_size_limit"}
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        # Windows DirEntry.stat may omit inode/device; lstat still provides them.
        if not expected.st_ino or not expected.st_dev:
            expected = path.lstat()
            if not stat.S_ISREG(expected.st_mode) or expected.st_size > SOURCE_LIMIT:
                return {"source_hash_state": "changed_or_ineligible"}
        descriptor = os.open(path, flags)
        with os.fdopen(descriptor, "rb") as stream:
            actual = os.fstat(stream.fileno())
            if (
                not stat.S_ISREG(actual.st_mode)
                or actual.st_size > SOURCE_LIMIT
                or (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino)
            ):
                return {"source_hash_state": "changed_or_ineligible"}
            content = stream.read(SOURCE_LIMIT + 1)
        if len(content) > SOURCE_LIMIT:
            return {"source_hash_state": "source_size_limit"}
        if b"\0" in content:
            return {"source_hash_state": "not_text_source"}
        content.decode("utf-8-sig")
        return {"source_hash_state": "hashed_utf8_py_source", "source_sha256": hashlib.sha256(content).hexdigest()}
    except UnicodeDecodeError:
        return {"source_hash_state": "not_utf8_source"}
    except (OSError, ValueError) as exc:
        return {"source_hash_state": "unavailable", "error_type": type(exc).__name__}


def collect_tree(root: str | Path, max_depth: int = 3, max_entries: int = 10000,
                 hash_source: bool = False) -> dict[str, Any]:
    if max_depth < 0 or max_entries < 1:
        raise ValueError("max_depth must be >= 0 and max_entries must be >= 1")
    root = lexical_absolute(root)
    reject_symlink_components(root)
    root_stat = root.lstat()
    if not stat.S_ISDIR(root_stat.st_mode):
        raise ValueError("inventory root must be a real directory")
    report: dict[str, Any] = {
        "root": str(root), "max_depth": max_depth, "max_entries": max_entries,
        "source_hashing_requested": hash_source, "visited_entries": 0,
        "excluded_name_count": 0, "depth_limited_directory_count": 0,
        "symlink_count": 0, "truncated": False, "entries": [], "errors": [],
    }
    queue = collections.deque([(root, 0)]) if max_depth else collections.deque()
    while queue and not report["truncated"]:
        directory, parent_depth = queue.popleft()
        # Recheck each directory before scanning, guarding replacement by symlink.
        try:
            if not stat.S_ISDIR(directory.lstat().st_mode):
                report["errors"].append({"operation": "scan", "error_type": "DirectoryChanged"})
                continue
            with os.scandir(directory) as children:
                for entry in children:
                    if report["visited_entries"] >= max_entries:
                        report["truncated"] = True
                        break
                    report["visited_entries"] += 1
                    if is_sensitive_name(entry.name):
                        report["excluded_name_count"] += 1
                        continue
                    try:
                        metadata = entry.stat(follow_symlinks=False)
                        path = Path(entry.path)
                        relative = path.relative_to(root).as_posix()
                        if stat.S_ISLNK(metadata.st_mode):
                            kind = "symlink_not_followed"
                            report["symlink_count"] += 1
                        elif stat.S_ISDIR(metadata.st_mode):
                            kind = "directory"
                        elif stat.S_ISREG(metadata.st_mode):
                            kind = "file"
                        else:
                            kind = "other_not_opened"
                        row: dict[str, Any] = {
                            "path": relative, "kind": kind,
                            "size_bytes": metadata.st_size,
                            "modified_utc": dt.datetime.fromtimestamp(metadata.st_mtime, dt.timezone.utc).isoformat(),
                        }
                        if hash_source and kind == "file" and path.suffix.lower() == ".py":
                            row.update(source_sha256(path, metadata))
                        report["entries"].append(row)
                        depth = parent_depth + 1
                        if kind == "directory" and depth < max_depth:
                            queue.append((path, depth))
                        elif kind == "directory":
                            report["depth_limited_directory_count"] += 1
                    except (OSError, ValueError, OverflowError) as exc:
                        report["errors"].append({"operation": "stat", "error_type": type(exc).__name__})
        except OSError as exc:
            report["errors"].append({"operation": "scan", "error_type": type(exc).__name__})
    if queue and report["visited_entries"] >= max_entries:
        report["truncated"] = True
    report["entries"].sort(key=lambda item: item["path"])
    report["recorded_entry_count"] = len(report["entries"])
    report["evidence_limit"] = "Existence/stat metadata only; no provenance, licence, payload integrity, or quality claim. Model/data payloads were not opened."
    return report


def package_versions() -> dict[str, str | None]:
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def memory_info() -> dict[str, Any]:
    path = Path("/proc/meminfo")
    if not path.is_file():
        return {"status": "unavailable", "reason": "proc_meminfo_not_available"}
    try:
        fields = {}
        for line in path.read_text(encoding="ascii").splitlines():
            name, _, value = line.partition(":")
            if name in {"MemTotal", "MemAvailable", "MemFree", "SwapTotal", "SwapFree"}:
                parts = value.split()
                fields[name + "_bytes"] = int(parts[0]) * 1024
        return {"status": "ok", **fields}
    except (OSError, ValueError) as exc:
        return {"status": "unavailable", "error_type": type(exc).__name__}


def gpu_info() -> dict[str, Any]:
    command = ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,driver_version", "--format=csv,noheader,nounits"]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": "unavailable", "error_type": type(exc).__name__}
    if result.returncode:
        return {"status": "unavailable", "return_code": result.returncode}
    devices = []
    try:
        for row in csv.reader(io.StringIO(result.stdout)):
            if len(row) != 5:
                raise ValueError("unexpected GPU query format")
            index, name, total, used, driver = (value.strip() for value in row)
            devices.append({"index": int(index), "name": name, "memory_total_mib": int(total), "memory_used_mib": int(used), "driver_version": driver})
    except ValueError:
        return {"status": "unavailable", "reason": "unexpected_query_format"}
    return {"status": "ok", "devices": devices}


def own_process_names(limit: int = 512) -> dict[str, Any]:
    proc = Path("/proc")
    if not proc.is_dir() or not hasattr(os, "geteuid"):
        return {"status": "unavailable", "reason": "proc_or_uid_not_available"}
    uid = os.geteuid()
    rows = []
    unavailable = 0
    truncated = False
    try:
        with os.scandir(proc) as children:
            for entry in children:
                if not entry.name.isdecimal():
                    continue
                try:
                    if entry.stat(follow_symlinks=False).st_uid != uid:
                        continue
                    if len(rows) >= limit:
                        truncated = True
                        break
                    name = (Path(entry.path) / "comm").read_text(encoding="utf-8", errors="replace").strip()
                    rows.append({"pid": int(entry.name), "name": name[:64]})
                except OSError:
                    unavailable += 1
    except OSError as exc:
        return {"status": "unavailable", "error_type": type(exc).__name__}
    rows.sort(key=lambda row: row["pid"])
    return {"status": "ok", "scope": "current_uid_process_names_only", "processes": rows,
            "truncated": truncated, "unavailable_count": unavailable,
            "evidence_limit": "No command lines, environments, or job state inspected; names alone cannot establish whether a job is safe to interrupt."}


def build_report(root: str | Path, max_depth: int = 3, max_entries: int = 10000,
                 hash_source: bool = False) -> dict[str, Any]:
    inventory = collect_tree(root, max_depth, max_entries, hash_source)
    usage = shutil.disk_usage(inventory["root"])
    return {
        "schema_version": 1, "captured_utc": utc_now(),
        "python": {"version": platform.python_version(), "executable": sys.executable},
        "platform": {"system": platform.system(), "release": platform.release(), "machine": platform.machine()},
        "packages": package_versions(), "memory": memory_info(), "gpu": gpu_info(),
        "disk": {"path": inventory["root"], "total_bytes": usage.total, "used_bytes": usage.used, "free_bytes": usage.free},
        "own_processes": own_process_names(), "inventory": inventory,
        "safety": {"data_and_model_payloads_opened": False, "writes": "explicit_output_json_only", "network_requests": False, "shutdown_or_process_changes": False},
    }


def bounded_integer(minimum: int, maximum: int):
    def parse(value: str) -> int:
        number = int(value)
        if not minimum <= number <= maximum:
            raise argparse.ArgumentTypeError(f"must be between {minimum} and {maximum}")
        return number
    return parse


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="/root/autodl-tmp/casmi26")
    parser.add_argument("--output", required=True, help="JSON report file; its parent directory must already exist")
    parser.add_argument("--max-depth", type=bounded_integer(0, 20), default=3)
    parser.add_argument("--max-entries", "--max-files", dest="max_entries", type=bounded_integer(1, 100000), default=10000, help="Maximum visited directory entries, including excluded entries")
    parser.add_argument("--hash-source", action="store_true", help="Hash only regular UTF-8 .py source files up to 2 MiB")
    args = parser.parse_args(argv)
    output = lexical_absolute(args.output)
    try:
        reject_symlink_components(output)
        if not output.parent.is_dir():
            raise ValueError("output parent directory must already exist")
        if output.exists() and not output.is_file():
            raise ValueError("output must be a regular JSON report file")
        report = build_report(args.root, args.max_depth, args.max_entries, args.hash_source)
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        descriptor = os.open(output, flags, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    except (OSError, ValueError) as exc:
        # Report type only: exception strings can expose unrelated paths/data.
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}), file=sys.stderr)
        return 2
    print(json.dumps({"status": "ok", "output": str(output), "entries": report["inventory"]["recorded_entry_count"], "truncated": report["inventory"]["truncated"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())