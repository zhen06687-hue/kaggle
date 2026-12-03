"""Verify a small, explicitly inventoried offline dataset before importing it."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

BUNDLE_FORMAT = "casmi26-stage2-offline-v1"


def file_sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def verify_bundle(bundle_root, *, require_wheels=True):
    root = Path(bundle_root).resolve()
    manifest = json.loads((root / "bundle_manifest.json").read_text())
    if manifest.get("format") != BUNDLE_FORMAT:
        raise ValueError("Unsupported offline bundle format")
    seen = set()
    for item in manifest["files"]:
        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe bundle manifest path")
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or relative.as_posix() in seen:
            raise ValueError("Unsafe or repeated bundle manifest entry")
        seen.add(relative.as_posix())
        if not path.is_file() or path.stat().st_size != item["size_bytes"] or file_sha256(path) != item["sha256"]:
            raise ValueError("Offline bundle checksum mismatch")
    mandatory = {"config.json", "offline_requirements.txt", "src/inference/pipeline.py", "src/inference/worker.py",
                 "index/manifest.json", "index/metadata.parquet"}
    if not mandatory <= seen:
        raise ValueError("Offline bundle is missing required runtime assets")
    if require_wheels and not any(name.startswith("wheels/") and name.endswith(".whl") for name in seen):
        raise ValueError("Offline bundle has no local dependency wheels")
    # Kaggle's CLI uses top-level dataset-metadata.json as upload control data;
    # it is not a runtime payload and need not be present after attachment.
    control_files = {"bundle_manifest.json", "dataset-metadata.json"}
    actual = {path.relative_to(root).as_posix() for path in root.rglob("*")
              if path.is_file() and path.relative_to(root).as_posix() not in control_files}
    if actual != seen:
        raise ValueError("Offline bundle contains unlisted files")
    return {"verified": True, "files": len(seen), "bytes": sum(item["size_bytes"] for item in manifest["files"]),
            "format": BUNDLE_FORMAT}
