#!/usr/bin/env python3
"""Standalone local source inspector and opt-in direct Kaggle blob uploader.

No Kaggle credentials or SDK are needed here. The private upload capability is
provided by the Cloud control plane. Inspection and dry runs never use network.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import time
from urllib.parse import urlsplit


BLOCK_BYTES = 1024 * 1024
MANIFEST_FORMAT = "casmi26-kaggle-blob-source-v1"
CONFIG_FORMAT = "casmi26-kaggle-blob-worker-v1"


class ProbeError(RuntimeError):
    """Only static, credential-free reasons may appear in this exception."""


def private_json(path, value):
    """Create once; never overwrite an existing capability or follow symlinks."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(descriptor, "w") as handle:
        os.fchmod(handle.fileno(), 0o600)
        json.dump(value, handle, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_private_json(path):
    path = Path(path)
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
            or info.st_mode & 0o077 or info.st_size > 65536):
        raise ProbeError("Input must be a bounded owner-only regular file")
    return json.loads(path.read_text())


def manifest_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def entity(info):
    return {"device": info.st_dev, "inode": info.st_ino, "file_size": info.st_size,
            "mtime_ns": info.st_mtime_ns, "ctime_ns": info.st_ctime_ns}


def open_source(path):
    if not isinstance(path, str) or not Path(path).is_absolute() or any(ord(c) < 32 for c in path):
        raise ProbeError("Source must be an absolute file path without control characters")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    handle = os.fdopen(descriptor, "rb", buffering=0)
    if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
        handle.close()
        raise ProbeError("Source must be a regular file")
    return handle


def hashes(handle, offset, length):
    handle.seek(offset)
    sha256, md5 = hashlib.sha256(), hashlib.md5(usedforsecurity=False)
    remaining = length
    while remaining:
        block = handle.read(min(BLOCK_BYTES, remaining))
        if not block:
            raise ProbeError("Source ended before the selected range")
        sha256.update(block)
        md5.update(block)
        remaining -= len(block)
    return sha256.hexdigest(), base64.b64encode(md5.digest()).decode("ascii")


def unchanged(handle, manifest):
    return (entity(os.fstat(handle.fileno())) == manifest["entity"]
            and entity(os.stat(manifest["source_path"], follow_symlinks=False)) == manifest["entity"])


def describe_source(path, *, offset=0, length=None):
    if type(offset) is not int or offset < 0 or (length is not None and (type(length) is not int or length <= 0)):
        raise ProbeError("Source offset and length are invalid")
    with open_source(str(path)) as handle:
        identity = entity(os.fstat(handle.fileno()))
        length = identity["file_size"] - offset if length is None else length
        if length <= 0 or offset + length > identity["file_size"]:
            raise ProbeError("Selected source range is outside the file")
        value = {"format": MANIFEST_FORMAT, "source_path": str(path), "offset": offset,
                 "bytes": length, "entity": identity}
        value["sha256"], value["md5_base64"] = hashes(handle, offset, length)
        if not unchanged(handle, value):
            raise ProbeError("Source entity changed while inspecting")
        return value


def validate_manifest(value):
    if (not isinstance(value, dict) or set(value) != {"format", "source_path", "offset", "bytes", "entity", "sha256", "md5_base64"}
            or value["format"] != MANIFEST_FORMAT or type(value["offset"]) is not int or value["offset"] < 0
            or type(value["bytes"]) is not int or value["bytes"] <= 0
            or not isinstance(value["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", value["sha256"])
            or not isinstance(value["entity"], dict)
            or set(value["entity"]) != {"device", "inode", "file_size", "mtime_ns", "ctime_ns"}
            or any(type(v) is not int or v < 0 for v in value["entity"].values())
            or value["offset"] + value["bytes"] > value["entity"]["file_size"]):
        raise ProbeError("Invalid source manifest")
    checked_checksum(value["md5_base64"], 16)
    if not isinstance(value["source_path"], str) or not Path(value["source_path"]).is_absolute():
        raise ProbeError("Invalid source path in manifest")
    return value


def checked_url(value):
    if not isinstance(value, str) or len(value) > 32768 or any(ord(c) <= 32 or ord(c) == 127 for c in value):
        raise ProbeError("Invalid HTTPS upload capability")
    parsed = urlsplit(value)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.fragment:
        raise ProbeError("Upload capability must be credential-free HTTPS without redirects")
    return value


def checked_checksum(value, size):
    try:
        decoded = base64.b64decode(value, validate=True)
    except Exception:
        raise ProbeError("Invalid server or source checksum encoding") from None
    if len(decoded) != size:
        raise ProbeError("Invalid server or source checksum length")
    return value


class SegmentReader:
    """A bounded file range with hashes over the exact bytes given to HTTP."""
    def __init__(self, handle, manifest):
        self.handle, self.length = handle, manifest["bytes"]
        self.sent = 0
        self.sha256 = hashlib.sha256()
        self.md5 = hashlib.md5(usedforsecurity=False)
        handle.seek(manifest["offset"])

    def __len__(self):
        return self.length

    def tell(self):
        return self.sent

    def read(self, size=-1):
        if size == 0:
            return b""
        remaining = self.length - self.sent
        if not remaining:
            return b""
        block = self.handle.read(min(remaining, BLOCK_BYTES, size if size >= 0 else BLOCK_BYTES))
        if not block:
            raise ProbeError("Source truncated during upload")
        self.sent += len(block)
        self.sha256.update(block)
        self.md5.update(block)
        return block


def server_checksums(response):
    """Retain only validated checksum fields, never arbitrary response content."""
    md5, crc = [], []
    header = response.headers.get("x-goog-hash", "")
    if not isinstance(header, str) or len(header) > 4096:
        raise ProbeError("Invalid server checksum header")
    for item in header.split(","):
        key, separator, value = item.strip().partition("=")
        if separator and key in {"md5", "crc32c"}:
            (md5 if key == "md5" else crc).append(checked_checksum(value, 16 if key == "md5" else 4))
    body = bytearray()
    for block in response.iter_content(chunk_size=8192):
        body.extend(block)
        if len(body) > 65536:
            raise ProbeError("Upload response exceeds the metadata limit")
    if body:
        try:
            value = json.loads(body)
        except (ValueError, UnicodeError):
            value = None
        if isinstance(value, dict):
            for key, values, size in (("md5Hash", md5, 16), ("crc32c", crc, 4)):
                if key in value:
                    values.append(checked_checksum(value[key], size))
    if len(set(md5)) > 1 or len(set(crc)) > 1:
        raise ProbeError("Server checksum metadata is inconsistent")
    return (md5[0] if md5 else None), (crc[0] if crc else None)


def upload(manifest, config, *, execute=False, session_factory=None):
    validate_manifest(manifest)
    keys = {"format", "create_url", "expected_bytes", "source_sha256", "source_md5_base64", "source_manifest_sha256"}
    if (not isinstance(config, dict) or set(config) != keys or config["format"] != CONFIG_FORMAT
            or config["expected_bytes"] != manifest["bytes"] or config["source_sha256"] != manifest["sha256"]
            or config["source_md5_base64"] != manifest["md5_base64"]
            or config["source_manifest_sha256"] != manifest_sha256(manifest)):
        raise ProbeError("Upload capability does not match the inspected source")
    checked_url(config["create_url"])
    if not execute:
        return {"status": "KAGGLE_BLOB_UPLOAD_PLANNED", "execute": False, "bytes": manifest["bytes"],
                "source_sha256": manifest["sha256"], "dataset_created": False, "cloud_copy_verified": False}
    started = time.monotonic()
    with open_source(manifest["source_path"]) as handle:
        if not unchanged(handle, manifest) or hashes(handle, manifest["offset"], manifest["bytes"]) != (manifest["sha256"], manifest["md5_base64"]):
            raise ProbeError("Source differs from the inspected entity or hashes")
        if not unchanged(handle, manifest):
            raise ProbeError("Source entity changed before upload")
        if session_factory is None:
            import requests
            session_factory = requests.Session
        with session_factory() as session:
            session.trust_env = False  # No netrc credentials, proxies or ambient auth.
            session.auth = None
            session.headers.clear()
            reader = SegmentReader(handle, manifest)
            response = session.put(config["create_url"], data=reader,
                headers={"Content-Length": str(manifest["bytes"]), "Content-Type": "application/octet-stream"},
                allow_redirects=False, timeout=(15, 120), stream=True)
            try:
                if response.status_code not in (200, 201):
                    raise ProbeError("Direct blob upload was not accepted")
                if (reader.sent != manifest["bytes"] or reader.sha256.hexdigest() != manifest["sha256"]
                        or base64.b64encode(reader.md5.digest()).decode("ascii") != manifest["md5_base64"]
                        or not unchanged(handle, manifest)):
                    raise ProbeError("Uploaded bytes or source entity differ from the inspected artifact")
                server_md5, server_crc = server_checksums(response)
                if server_md5 is not None and server_md5 != manifest["md5_base64"]:
                    raise ProbeError("Server MD5 differs from the exact uploaded bytes")
                elapsed = time.monotonic() - started
                if not math.isfinite(elapsed) or elapsed <= 0:
                    raise ProbeError("Invalid upload timing")
                return {"status": "KAGGLE_BLOB_UPLOAD_ACCEPTED", "execute": True, "http_status": response.status_code,
                        "body_bytes": reader.sent, "source_sha256": manifest["sha256"], "source_md5_base64": manifest["md5_base64"],
                        "request_body_verified": True, "source_entity_unchanged": True, "server_md5_base64": server_md5,
                        "server_md5_verified": server_md5 is not None, "server_crc32c_base64": server_crc,
                        "server_crc32c_verified": False, "server_sha256_verified": False,
                        "elapsed_seconds": elapsed, "mib_per_second": reader.sent / 1024 ** 2 / elapsed,
                        "dataset_created": False, "cloud_copy_verified": False}
            finally:
                response.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    describe = sub.add_parser("describe")
    describe.add_argument("--source", required=True)
    describe.add_argument("--offset", type=int, default=0)
    describe.add_argument("--length", type=int)
    describe.add_argument("--output", required=True)
    send = sub.add_parser("upload")
    send.add_argument("--manifest", required=True)
    send.add_argument("--config", required=True)
    send.add_argument("--report", required=True)
    send.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.operation == "describe":
            value = describe_source(args.source, offset=args.offset, length=args.length)
            private_json(args.output, value)
            report = {"status": "KAGGLE_BLOB_SOURCE_INSPECTED", "bytes": value["bytes"], "source_sha256": value["sha256"], "network_used": False}
        else:
            if Path(args.report).exists() or Path(args.report).is_symlink():
                raise ProbeError("Refusing to overwrite an existing upload report")
            report = upload(read_private_json(args.manifest), read_private_json(args.config), execute=args.execute)
            private_json(args.report, report)
        print(json.dumps(report, sort_keys=True))
        return 0
    except Exception as error:
        # Unknown service/requests errors can embed signed URLs or credentials.
        detail = str(error) if isinstance(error, ProbeError) else type(error).__name__
        print(json.dumps({"status": "KAGGLE_BLOB_PROBE_FAILED", "reason": detail}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
