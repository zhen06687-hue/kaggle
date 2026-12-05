#!/usr/bin/env python3
"""Verify an already downloaded private Stage3 log tar; never extract or ACK."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import tarfile


SPEC = importlib.util.spec_from_file_location("_private_log_collector_contract", Path(__file__).with_name("collect_stage3_private_logs.py"))
C = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(C)
DIGEST = re.compile(r"[0-9a-f]{64}")
MANIFEST_KEYS = {"format", "complete", "source_root_sha256", "created_at_utc", "file_count", "total_bytes", "files",
    "excluded_active_log_basenames", "network_used", "shutdown_performed", "private_only", "purpose",
    "kaggle_dataset_input_allowed", "kaggle_inference_substitute"}


class ReturnRejected(RuntimeError):
    """A static reason safe to print without private file paths or content."""


class BoundedTarInfo(tarfile.TarInfo):
    """Reject hidden extension inflation before tarfile allocates its payload."""
    @classmethod
    def frombuf(cls, buf, encoding, errors):
        info = super().frombuf(buf, encoding, errors)
        if info.type == tarfile.XHDTYPE:
            if not 0 < info.size <= 65536:
                raise ReturnRejected("Private path extension exceeds the metadata budget")
        elif info.type not in {tarfile.REGTYPE, tarfile.AREGTYPE} or not 0 <= info.size <= C.MAX_FILE_BYTES:
            raise ReturnRejected("Private return contains an unsupported tar header")
        return info

    def _proc_pax(self, archive):
        # The collector emits only per-file UTF-8 path records when a source
        # name needs PAX. Global/GNU/sparse/size extensions are never needed.
        if getattr(archive, "_private_inside_pax", False):
            raise ReturnRejected("Nested private tar extensions are forbidden")
        used = getattr(archive, "_private_metadata_bytes", 0) + self._block(self.size) + 512
        if used > 8 * C.BLOCK_BYTES:
            raise ReturnRejected("Private tar extensions exceed the total metadata budget")
        archive._private_metadata_bytes = used
        payload = archive.fileobj.read(self._block(self.size))[:self.size]
        prefix, separator, body = payload.partition(b" ")
        if (not separator or not re.fullmatch(rb"[0-9]{1,6}", prefix) or int(prefix) != self.size
                or not body.startswith(b"path=") or not body.endswith(b"\n")):
            raise ReturnRejected("Only one bounded private PAX path record is allowed")
        name = body[5:-1].decode("utf-8")
        archive._private_inside_pax = True
        try:
            following = self.fromtarfile(archive)
        finally:
            archive._private_inside_pax = False
        following.name, following.offset = name, self.offset
        following.pax_headers = {"path": name}
        return following


def private_file(path, *, limit):
    path = Path(os.path.abspath(path))
    if path.resolve() != path:
        raise ReturnRejected("Private return paths must not contain symlinks")
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
            or info.st_mode & 0o077 or info.st_size > limit):
        raise ReturnRejected("A bounded owned owner-only regular file is required")
    return path, C.identity(info)


def allowed_name(name):
    p = PurePosixPath(name)
    if (not name or p.is_absolute() or ".." in p.parts or p.as_posix() != name or "\\" in name
            or any(ord(c) < 32 or ord(c) == 127 for c in name)):
        return False
    if name in set(C.REQUIRED) | set(C.GATES) | {C.OPTIONAL_RUNTIME_REPORT}:
        return True
    if name.startswith("runtime/"):
        return p.suffix == ".log" and p.name not in C.EXCLUDED_LOGS
    if name.startswith("stage3/models/"):
        return p.suffix == ".log" or p.name in C.MODEL_JSON
    if p.parent.as_posix() == "stage3/oof/worker_logs":
        return p.suffix == ".log"
    if p.parent.as_posix() == "stage3/oof":
        return p.name.startswith("oof_") and p.suffix == ".csv"
    return name.startswith("stage3/formula_cv/") and p.name == "formula_recall.json"


def validate_manifest(value, observed, *, expected_root_sha256=None):
    if (not isinstance(value, dict) or set(value) != MANIFEST_KEYS or value.get("format") != C.FORMAT
            or value.get("complete") is not True or value.get("private_only") is not True
            or value.get("purpose") != "cloud_private_verification"
            or value.get("kaggle_dataset_input_allowed") is not False or value.get("kaggle_inference_substitute") is not False
            or value.get("network_used") is not False or value.get("shutdown_performed") is not False
            or not isinstance(value.get("source_root_sha256"), str) or not DIGEST.fullmatch(value["source_root_sha256"])
            or (expected_root_sha256 is not None and value["source_root_sha256"] != expected_root_sha256)
            or value.get("excluded_active_log_basenames") != sorted(C.EXCLUDED_LOGS)
            or type(value.get("file_count")) is not int or value["file_count"] != len(observed)
            or type(value.get("total_bytes")) is not int or value["total_bytes"] != sum(v["bytes"] for v in observed.values())
            or not isinstance(value.get("files"), list) or len(value["files"]) != len(observed)):
        raise ReturnRejected("Private snapshot purpose, scope or manifest totals are invalid")
    expected = {}
    for entry in value["files"]:
        if not isinstance(entry, dict) or set(entry) != {"path", "bytes", "sha256", "source_entity"}:
            raise ReturnRejected("Invalid per-file private manifest schema")
        name, entity = entry["path"], entry["source_entity"]
        if (not isinstance(name, str) or not allowed_name(name) or name in expected
                or type(entry["bytes"]) is not int or not 0 <= entry["bytes"] <= C.MAX_FILE_BYTES
                or not isinstance(entry["sha256"], str) or not DIGEST.fullmatch(entry["sha256"])
                or not isinstance(entity, dict) or set(entity) != {"device", "inode", "bytes", "mtime_ns", "ctime_ns"}
                or any(type(item) is not int or item < 0 for item in entity.values()) or entity["bytes"] != entry["bytes"]):
            raise ReturnRejected("Invalid private source identity or file hash record")
        expected[name] = {"bytes": entry["bytes"], "sha256": entry["sha256"]}
    if expected != observed or not set(C.GATES) | set(C.REQUIRED) <= set(expected):
        raise ReturnRejected("Private return has missing, unexpected or mismatched evidence files")
    if not any(PurePosixPath(n).parent.as_posix() == "stage3/oof" and PurePosixPath(n).name.startswith("oof_")
               and n.endswith(".csv") for n in expected):
        raise ReturnRejected("Actual OOF CSV evidence is missing")


def verify(archive_path, *, expected_sha256, expected_bytes, external_manifest=None, expected_root_sha256=None):
    if (not isinstance(expected_sha256, str) or not DIGEST.fullmatch(expected_sha256)
            or type(expected_bytes) is not int or not 0 < expected_bytes <= C.MAX_TOTAL_BYTES
            or (expected_root_sha256 is not None and not DIGEST.fullmatch(expected_root_sha256))):
        raise ReturnRejected("Expected local return SHA-256 and byte bounds are required")
    path, before = private_file(archive_path, limit=C.MAX_TOTAL_BYTES)
    if before["bytes"] != expected_bytes:
        raise ReturnRejected("Downloaded private archive byte count differs from the collector")
    observed, gates, internal, total = {}, {}, None, 0
    with path.open("rb", buffering=0) as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(C.BLOCK_BYTES), b""):
            digest.update(block)
        if digest.hexdigest() != expected_sha256:
            raise ReturnRejected("Downloaded private archive SHA-256 differs from the collector")
        handle.seek(0)
        with tarfile.open(fileobj=handle, mode="r|gz", tarinfo=BoundedTarInfo) as archive:
            for member in archive:
                if not member.isfile() or member.mode != 0o600:
                    raise ReturnRejected("Private return contains a nonregular or nonprivate member")
                if member.name == C.INTERNAL_MANIFEST:
                    if internal is not None or not 0 < member.size <= 8 * C.BLOCK_BYTES:
                        raise ReturnRejected("Private internal manifest is duplicated or oversized")
                    internal = json.loads(archive.extractfile(member).read())
                    continue
                if (not allowed_name(member.name) or member.name in observed or not 0 <= member.size <= C.MAX_FILE_BYTES
                        or len(observed) >= C.MAX_FILES):
                    raise ReturnRejected("Private return contains an unallowlisted or oversized member")
                total += member.size
                if total > C.MAX_TOTAL_BYTES:
                    raise ReturnRejected("Expanded private return exceeds the source budget")
                stream, digest, read_bytes = archive.extractfile(member), hashlib.sha256(), 0
                gate_content = bytearray()
                if member.name in C.GATES and member.size > 32:
                    raise ReturnRejected("Archived completion gate exceeds the bound")
                for block in iter(lambda: stream.read(C.BLOCK_BYTES), b""):
                    digest.update(block)
                    read_bytes += len(block)
                    if member.name in C.GATES:
                        gate_content.extend(block)
                if read_bytes != member.size:
                    raise ReturnRejected("Private return member was truncated")
                observed[member.name] = {"bytes": read_bytes, "sha256": digest.hexdigest()}
                if member.name in C.GATES:
                    gates[member.name] = gate_content.strip() == b"0"
        if before != C.identity(os.fstat(handle.fileno())) or before != private_file(path, limit=C.MAX_TOTAL_BYTES)[1]:
            raise ReturnRejected("Local private archive entity changed during verification")
    if internal is None or set(gates) != set(C.GATES) or not all(gates.values()):
        raise ReturnRejected("Both actual archived completion gates must be zero")
    validate_manifest(internal, observed, expected_root_sha256=expected_root_sha256)
    if external_manifest is not None:
        metadata, metadata_before = private_file(external_manifest, limit=8 * C.BLOCK_BYTES)
        value = json.loads(metadata.read_text())
        if metadata_before != private_file(metadata, limit=8 * C.BLOCK_BYTES)[1]:
            raise ReturnRejected("External private manifest changed during verification")
        if value != {**internal, "archive_sha256": expected_sha256, "archive_bytes": expected_bytes}:
            raise ReturnRejected("External and embedded private manifests differ")
    return {"status": "PRIVATE_LOGS_RETURN_VERIFIED", "archive_sha256": expected_sha256, "archive_bytes": expected_bytes,
            "file_count": len(observed), "total_bytes": total, "actual_cloud_file_hashed": True,
            "archive_member_hashes_verified": True, "archived_completion_gates_zero": True,
            "source_live_revalidated": False, "private_only": True, "kaggle_dataset_input_allowed": False,
            "kaggle_inference_substitute": False, "ack_signed": False, "network_used": False, "shutdown_performed": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--expected-bytes", required=True, type=int)
    parser.add_argument("--manifest")
    parser.add_argument("--expected-root-sha256")
    parser.add_argument("--report", required=True)
    args = parser.parse_args(argv)
    try:
        output = Path(args.report)
        if output.exists() or output.is_symlink():
            raise ReturnRejected("Use a fresh private verification report path")
        result = verify(args.archive, expected_sha256=args.expected_sha256, expected_bytes=args.expected_bytes,
            external_manifest=args.manifest, expected_root_sha256=args.expected_root_sha256)
        output.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(descriptor, "w") as handle:
            json.dump(result, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        print(json.dumps(result, sort_keys=True))
        return 0
    except Exception as error:
        reason = str(error) if isinstance(error, ReturnRejected) else type(error).__name__
        print(json.dumps({"status": "PRIVATE_LOGS_RETURN_REJECTED", "reason": reason}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
