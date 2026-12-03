"""Verify a small, explicitly inventoried offline dataset before importing it."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import zipfile

BUNDLE_FORMAT = "casmi26-stage2-offline-v1"


def file_sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def _bundle_record(manifest_path, search_root):
    manifest_path, search_root = Path(manifest_path), Path(search_root).resolve()
    root = manifest_path.parent.resolve()
    if not manifest_path.resolve().is_relative_to(search_root) or not root.is_relative_to(search_root):
        raise ValueError("Bundle manifest escapes the selected input directory")
    try:
        manifest = json.loads(manifest_path.read_text())
    except (ValueError, OSError):
        return None
    if manifest.get("format") != BUNDLE_FORMAT:
        return None
    seen = set()
    for item in manifest.get("files", []):
        relative = Path(item["path"])
        path = (root / relative).resolve()
        if relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(root) or relative.as_posix() in seen:
            raise ValueError("Unsafe or repeated bundle manifest asset")
        seen.add(relative.as_posix())
        # Discovery only checks readiness and identity. All file checksums are
        # verified by bootstrap before installation and again by the worker.
        if not path.is_file() or path.stat().st_size != item["size_bytes"]:
            return None
    required = {"config.json", "offline_requirements.txt", "src/inference/worker.py",
                "src/inference/pipeline.py", "index/manifest.json", "index/metadata.parquet"}
    if not required <= seen:
        return None
    return {"root": root, "identity": file_sha256(manifest_path)}


def _upload_wrapper(wrapper_path, search_root):
    wrapper_path, search_root = Path(wrapper_path), Path(search_root).resolve()
    if not wrapper_path.resolve().is_relative_to(search_root):
        raise ValueError("Upload wrapper escapes the selected input directory")
    try:
        wrapper = json.loads(wrapper_path.read_text())
    except (ValueError, OSError):
        return None
    if wrapper.get("format") != "casmi26-stage2-upload-v1":
        return None
    if not re.fullmatch(r"[0-9a-f]{64}", wrapper.get("bundle_manifest_sha256", "")):
        raise ValueError("Upload wrapper has an invalid bundle identity")
    archive = wrapper.get("archive", "")
    if not archive or Path(archive).name != archive or archive in {".", ".."}:
        raise ValueError("Unsafe upload archive name")
    return {"root": wrapper_path.parent.resolve(), "wrapper": wrapper,
            "identity": wrapper["bundle_manifest_sha256"]}


def _materialize_archive(record, working_root):
    root, wrapper = record["root"], record["wrapper"]
    archive_path = (root / wrapper["archive"]).resolve()
    if not archive_path.is_relative_to(root) or not archive_path.is_file():
        raise ValueError("Runtime archive is absent and no matching expanded bundle is ready")
    if archive_path.stat().st_size != wrapper["size_bytes"] or file_sha256(archive_path) != wrapper["sha256"]:
        raise ValueError("Runtime archive checksum mismatch")
    working = Path(working_root).resolve()
    destination = (working / ("casmi-runtime-" + wrapper["sha256"][:16])).resolve()
    if not destination.is_relative_to(working):
        raise ValueError("Runtime extraction directory escapes the working directory")
    existing = destination / "bundle_manifest.json"
    if existing.is_file() and file_sha256(existing) == record["identity"]:
        ready = _bundle_record(existing, destination)
        if ready is not None:
            return destination
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        entries = archive.infolist()
        if sum(entry.file_size for entry in entries) != wrapper["uncompressed_bytes"]:
            raise ValueError("Runtime archive unpacked size mismatch")
        names = set()
        for entry in entries:
            relative = Path(entry.filename)
            target = (destination / relative).resolve()
            if relative.is_absolute() or ".." in relative.parts or not target.is_relative_to(destination) or relative.as_posix() in names:
                raise ValueError("Unsafe or repeated runtime archive entry")
            names.add(relative.as_posix())
            if ((entry.external_attr >> 16) & 0o170000) == 0o120000:
                raise ValueError("Runtime archive symlinks are forbidden")
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
    if not existing.is_file() or file_sha256(existing) != record["identity"] or _bundle_record(existing, destination) is None:
        raise ValueError("Extracted runtime bundle does not match the upload wrapper")
    return destination


def locate_bundle(input_root="/kaggle/input", configured_root=None, working_root="/kaggle/working"):
    """Resolve direct, flat-ZIP and Kaggle-auto-expanded layouts by identity.

    Kaggle can remove the uploaded ZIP and expose its files in a directory
    named after the archive. Its top-level wrapper and nested bundle manifest
    refer to one runtime, not two. Identical copies are deduplicated by the
    exact manifest SHA; genuinely different runtimes remain ambiguous.
    """
    search = Path(configured_root if configured_root is not None else input_root).resolve()
    if not search.is_dir():
        raise ValueError("Offline dataset directory is unavailable")
    ready = []
    for path in sorted(search.rglob("bundle_manifest.json")):
        record = _bundle_record(path, search)
        if record is not None:
            ready.append(record)
    wrappers = []
    for path in sorted(search.rglob("runtime_archive.json")):
        record = _upload_wrapper(path, search)
        if record is not None:
            wrappers.append(record)
    identities = {record["identity"] for record in ready + wrappers}
    if len(identities) != 1:
        raise ValueError("Attach exactly one runtime identity; multiple distinct or no complete bundles were found")
    if ready:
        # Prefer an already complete directory. No ZIP is required after
        # Kaggle's server has expanded it and removed the original archive.
        return min((record["root"] for record in ready), key=lambda path: (len(path.parts), path.as_posix()))
    for record in wrappers:
        if (record["root"] / record["wrapper"]["archive"]).is_file():
            return _materialize_archive(record, working_root)
    raise ValueError("Runtime archive is absent and no matching expanded bundle is ready")


def materialize_bundle(root, working_root="/kaggle/working"):
    """Accept a configured dataset root, including Kaggle's expanded ZIP layout."""
    return locate_bundle(configured_root=root, working_root=working_root)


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
