#!/usr/bin/env python3
"""Create a private, bounded, immutable Stage3 log/report snapshot; no network."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import stat
import sys
import tarfile
import uuid


FORMAT = "casmi26-private-logs-snapshot-v1"
MAX_FILE_BYTES = 1024 ** 3
MAX_TOTAL_BYTES = 2 * 1024 ** 3
MAX_FILES = 10000
BLOCK_BYTES = 1024 * 1024
GATES = ("runtime/session/offline-400.pid.exit", "runtime/session/stage3-full-evaluation-gpu.pid.exit")
REQUIRED = ("stage3/oof/stage3_oof_results.json", "stage3/oof/outer_protocol.json",
            "stage3/formula_cv/five_fold_formula_recall.json",
            "release/stage3_offline_inference_report.json", "release/stage3_offline_guard_proof.json",
            "release/submission.csv", "release/stage3_bundle/stage3_bundle_manifest.json",
            "release/stage3_attachment/stage3_runtime_archive.json",
            *(f"stage3/oof/private_features/fold_{i}.receipt.json" for i in range(5)))
OPTIONAL_RUNTIME_REPORT = "release/python313/gpu_runtime/runtime_report.json"
MODEL_JSON = frozenset({"fold_training_audit.json", "formula_training_audit.json", "production_training_audit.json",
                        "training_progress.json", "formula_training_progress.json", "formula_preparation_progress.json"})
EXCLUDED_LOGS = frozenset({"assets-return-gate.log", "archive-final.log"})
INTERNAL_MANIFEST = "private_logs_manifest.json"


class SnapshotRejected(RuntimeError):
    """Static, secret-free diagnostic; never echo source paths or contents."""


def identity(info):
    return {"device": info.st_dev, "inode": info.st_ino, "bytes": info.st_size,
            "mtime_ns": info.st_mtime_ns, "ctime_ns": info.st_ctime_ns}


def checked_file(root, relative):
    relative = PurePosixPath(relative)
    if relative.is_absolute() or not relative.parts or any(p in {"..", "."} for p in relative.parts):
        raise SnapshotRejected("Invalid snapshot relative path")
    if any(ord(c) < 32 or ord(c) == 127 for c in str(relative)):
        raise SnapshotRejected("Snapshot paths must not contain control characters")
    current = root
    for component in relative.parts:
        current = current / component
        info = current.lstat()
        if stat.S_ISLNK(info.st_mode) or info.st_uid != os.geteuid():
            raise SnapshotRejected("Snapshot sources must be owned and contain no symlinks")
        if current != root / str(relative) and not stat.S_ISDIR(info.st_mode):
            raise SnapshotRejected("Snapshot source parent must be a directory")
    if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_FILE_BYTES:
        raise SnapshotRejected("Snapshot source must be a bounded regular file")
    return current, identity(info)


def checked_root(root):
    root = Path(os.path.abspath(root))
    # Resolving must not silently turn a symlinked root into an authorized root.
    if root.resolve() != root:
        raise SnapshotRejected("Snapshot root must not contain symlinks")
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid():
        raise SnapshotRejected("Snapshot root must be an owned directory")
    return root


def check_gates(root):
    for name in GATES:
        path, before = checked_file(root, name)
        if before["bytes"] > 32:
            raise SnapshotRejected("Completion gate has invalid size")
        with path.open("rb") as handle:
            content = handle.read(33)
            after = identity(os.fstat(handle.fileno()))
        if before != after or checked_file(root, name)[1] != before or content.strip() != b"0":
            raise SnapshotRejected("Both actual completion exits must be zero and stable")


def walk_files(root, directory):
    base = root / directory
    if not base.exists():
        return
    # Check each ancestor, even when the directory itself contains no matches.
    current = root
    for part in PurePosixPath(directory).parts:
        current = current / part
        info = current.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or stat.S_ISLNK(info.st_mode):
            raise SnapshotRejected("Snapshot source directories must be owned and contain no symlinks")
    for current, directories, files in os.walk(base, followlinks=False):
        kept = []
        for name in directories:
            path = Path(current) / name
            if path.is_symlink():
                raise SnapshotRejected("Snapshot source directories must not be symlinks")
            kept.append(name)
        directories[:] = sorted(kept)
        for name in sorted(files):
            yield (Path(current) / name).relative_to(root).as_posix(), name


def select_files(root):
    selected = set(GATES) | set(REQUIRED)
    optional_runtime = root / OPTIONAL_RUNTIME_REPORT
    if optional_runtime.exists() or optional_runtime.is_symlink():
        selected.add(OPTIONAL_RUNTIME_REPORT)
    for name, basename in walk_files(root, "runtime"):
        if basename.endswith(".log") and basename not in EXCLUDED_LOGS:
            selected.add(name)
    for name, basename in walk_files(root, "stage3/models"):
        if basename.endswith(".log") or basename in MODEL_JSON:
            selected.add(name)
    worker_dir = root / "stage3/oof/worker_logs"
    if worker_dir.exists():
        for entry in worker_dir.iterdir():
            if entry.name.endswith(".log"):
                selected.add(entry.relative_to(root).as_posix())
    oof = root / "stage3/oof"
    csvs = [entry for entry in oof.iterdir() if entry.name.startswith("oof_") and entry.name.endswith(".csv")]
    if not csvs:
        raise SnapshotRejected("Actual OOF CSV tables are required")
    selected.update(entry.relative_to(root).as_posix() for entry in csvs)
    # Include the five per-fold formula recalls if present, in addition to the
    # required aggregate. No formula examples, raw features or caches are read.
    for name, basename in walk_files(root, "stage3/formula_cv"):
        if basename == "formula_recall.json":
            selected.add(name)
    if len(selected) > MAX_FILES:
        raise SnapshotRejected("Snapshot file count exceeds the bound")
    result, total = {}, 0
    for name in sorted(selected):
        _, info = checked_file(root, name)
        total += info["bytes"]
        if total > MAX_TOTAL_BYTES:
            raise SnapshotRejected("Snapshot source total exceeds the bound")
        result[name] = info
    return result


class HashReader:
    def __init__(self, handle):
        self.handle, self.sha256 = handle, hashlib.sha256()

    def read(self, count):
        # TarFile.addfile supplies a fixed positive size (normally <=16 KiB).
        # Reject read-all requests instead of allowing an accidental large read.
        if type(count) is not int or not 0 <= count <= BLOCK_BYTES:
            raise SnapshotRejected("Snapshot reader requires a bounded explicit read size")
        block = self.handle.read(count)
        self.sha256.update(block)
        return block


def file_sha(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(BLOCK_BYTES), b""):
            value.update(block)
    return value.hexdigest()


def private_output(path):
    if path.is_symlink():
        raise SnapshotRejected("Snapshot outputs must not be symlinks")
    if path.exists():
        info = path.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise SnapshotRejected("Existing snapshot outputs must be private owned regular files")


def verify_existing(root, output, manifest_path, sources):
    private_output(output)
    private_output(manifest_path)
    if not output.is_file() or not manifest_path.is_file() or manifest_path.stat().st_size > 8 * BLOCK_BYTES:
        raise SnapshotRejected("Both complete snapshot files must exist for verified resume")
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("format") != FORMAT or manifest.get("source_root_sha256") != hashlib.sha256(str(root).encode()).hexdigest()
            or manifest.get("archive_bytes") != output.stat().st_size or output.stat().st_size > MAX_TOTAL_BYTES
            or manifest.get("archive_sha256") != file_sha(output) or manifest.get("complete") is not True
            or manifest.get("private_only") is not True or manifest.get("purpose") != "cloud_private_verification"
            or manifest.get("kaggle_dataset_input_allowed") is not False
            or manifest.get("kaggle_inference_substitute") is not False):
        raise SnapshotRejected("Existing snapshot archive or manifest verification failed")
    files = manifest.get("files")
    if (not isinstance(files, list) or len(files) != len(sources)
            or {entry["path"]: entry["source_entity"] for entry in files} != sources
            or manifest.get("file_count") != len(sources)
            or manifest.get("total_bytes") != sum(value["bytes"] for value in sources.values())):
        raise SnapshotRejected("Existing snapshot differs from the current complete source set")
    expected = {entry["path"]: entry for entry in files}
    seen = set()
    with tarfile.open(output, "r|gz") as archive:
        for member in archive:
            if not member.isfile() or member.name in seen or member.mode != 0o600:
                raise SnapshotRejected("Existing snapshot has unexpected archive entries")
            seen.add(member.name)
            handle = archive.extractfile(member)
            if member.name == INTERNAL_MANIFEST:
                if member.size > 8 * BLOCK_BYTES:
                    raise SnapshotRejected("Existing internal manifest exceeds the bound")
                internal = json.loads(handle.read())
                if internal != {key: value for key, value in manifest.items() if key not in {"archive_sha256", "archive_bytes"}}:
                    raise SnapshotRejected("Internal and external snapshot manifests differ")
            else:
                entry = expected.get(member.name)
                if entry is None or member.size != entry["bytes"] or member.size > MAX_FILE_BYTES:
                    raise SnapshotRejected("Existing snapshot has unexpected file coverage")
                value = hashlib.sha256()
                for block in iter(lambda: handle.read(BLOCK_BYTES), b""):
                    value.update(block)
                if value.hexdigest() != entry["sha256"]:
                    raise SnapshotRejected("Existing snapshot member SHA-256 mismatch")
    if seen != set(expected) | {INTERNAL_MANIFEST}:
        raise SnapshotRejected("Existing snapshot is incomplete")
    if select_files(root) != sources:
        raise SnapshotRejected("Sources changed while verifying the existing snapshot")
    check_gates(root)
    return manifest


def collect(root, output):
    root, output = checked_root(root), Path(os.path.abspath(output))
    manifest_path = output.with_name(output.name + ".manifest.json")
    check_gates(root)
    sources = select_files(root)
    if output.exists() or output.is_symlink() or manifest_path.exists() or manifest_path.is_symlink():
        manifest = verify_existing(root, output, manifest_path, sources)
        return summary(manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".partial-" + uuid.uuid4().hex)
    metadata_tmp = manifest_path.with_name(manifest_path.name + ".partial-" + uuid.uuid4().hex)
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        files = []
        with os.fdopen(descriptor, "wb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as compressed:
                with tarfile.open(fileobj=compressed, mode="w|") as archive:
                    for name, before in sources.items():
                        path, current = checked_file(root, name)
                        if current != before:
                            raise SnapshotRejected("Source changed before snapshot read")
                        source_fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
                        with os.fdopen(source_fd, "rb", buffering=0) as handle:
                            if identity(os.fstat(handle.fileno())) != before:
                                raise SnapshotRejected("Source changed while opening")
                            reader = HashReader(handle)
                            info = tarfile.TarInfo(name)
                            info.mode, info.size, info.mtime = 0o600, before["bytes"], before["mtime_ns"] // 1_000_000_000
                            archive.addfile(info, reader)
                            if identity(os.fstat(handle.fileno())) != before or checked_file(root, name)[1] != before:
                                raise SnapshotRejected("Source changed while snapshotting")
                            files.append({"path": name, "bytes": before["bytes"], "sha256": reader.sha256.hexdigest(), "source_entity": before})
                    manifest = {"format": FORMAT, "complete": True, "source_root_sha256": hashlib.sha256(str(root).encode()).hexdigest(),
                        "created_at_utc": datetime.now(timezone.utc).isoformat(), "file_count": len(files),
                        "total_bytes": sum(entry["bytes"] for entry in files), "files": files,
                        "excluded_active_log_basenames": sorted(EXCLUDED_LOGS), "network_used": False, "shutdown_performed": False,
                        "private_only": True, "purpose": "cloud_private_verification",
                        "kaggle_dataset_input_allowed": False, "kaggle_inference_substitute": False}
                    payload = json.dumps(manifest, sort_keys=True).encode()
                    info = tarfile.TarInfo(INTERNAL_MANIFEST)
                    info.mode, info.size = 0o600, len(payload)
                    archive.addfile(info, io.BytesIO(payload))
            raw.flush()
            os.fsync(raw.fileno())
        if select_files(root) != sources:
            raise SnapshotRejected("Source set or source identity changed before publication")
        check_gates(root)
        if temporary.stat().st_size > MAX_TOTAL_BYTES:
            raise SnapshotRejected("Compressed snapshot exceeds the total bound")
        manifest.update(archive_sha256=file_sha(temporary), archive_bytes=temporary.stat().st_size)
        descriptor = os.open(metadata_tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w") as handle:
            json.dump(manifest, handle, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if select_files(root) != sources:
            raise SnapshotRejected("Source set or source identity changed before final publication")
        check_gates(root)
        # link publishes atomically only if absent, so errors never overwrite a
        # completed archive. A crash between the two links fails closed on resume.
        os.link(temporary, output)
        os.link(metadata_tmp, manifest_path)
        return summary(manifest)
    finally:
        temporary.unlink(missing_ok=True)
        metadata_tmp.unlink(missing_ok=True)


def summary(manifest):
    return {"status": "PRIVATE_LOGS_SNAPSHOT_VERIFIED", "file_count": manifest["file_count"],
            "total_bytes": manifest["total_bytes"], "archive_sha256": manifest["archive_sha256"],
            "archive_bytes": manifest["archive_bytes"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(collect(args.root, args.output), sort_keys=True))
        return 0
    except Exception as error:
        # Filesystem/JSON/tar errors can embed source paths or private content.
        reason = str(error) if isinstance(error, SnapshotRejected) else type(error).__name__
        print(json.dumps({"status": "PRIVATE_LOGS_SNAPSHOT_REJECTED", "reason": reason}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
