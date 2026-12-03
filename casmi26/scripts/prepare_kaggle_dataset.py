#!/usr/bin/env python3
"""Assemble an explicitly allowlisted Stage 2 offline dataset outside Git.

The bundle contains an index, inference source, configuration and local wheels.
It never bundles raw competition files, CV truths, credentials, environments or
cached test predictions. Uploading or publishing is deliberately separate.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

PROJECT = Path(__file__).resolve().parents[1]
SOURCE_ALLOWLIST = (
    "LICENSE", "NOTICE.md",
    "src/__init__.py", "src/chemistry/__init__.py", "src/chemistry/adducts.py",
    "src/chemistry/mol_utils.py", "src/chemistry/mass_triangulation.py",
    "src/chemistry/official_identity.py",
    "src/data/__init__.py", "src/data/spectra.py", "src/data/parquet.py",
    "src/retrieval/__init__.py", "src/retrieval/index.py", "src/retrieval/spectral_library.py",
    "src/analog/__init__.py", "src/analog/transformations.py", "src/analog/analog_propagation.py",
    "src/pipeline/__init__.py", "src/pipeline/stage2.py", "src/evaluation/metrics.py",
    "src/inference/__init__.py", "src/inference/bundle.py", "src/inference/submission.py", "src/inference/pipeline.py", "src/inference/worker.py",
)
INDEX_ALLOWLIST = ("manifest.json", "metadata.parquet", "mz.npy", "intensity.npy",
    "entropy_intensity.npy", "offsets.npy", "mass_order.npy", "sorted_masses.npy", "row_id_to_index.npy")
RUNTIME_PACKAGES = {"numpy", "polars", "pyarrow", "rdkit", "pillow", "polars-runtime-32", "numba", "llvmlite"}
BUNDLE_FORMAT = "casmi26-stage2-offline-v1"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def runtime_requirements(project):
    selected = []
    found = set()
    for line in (Path(project) / "requirements_lock.txt").read_text().splitlines():
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([^\s]+)", line.strip())
        if match and match[1].lower().replace("_", "-") in RUNTIME_PACKAGES:
            selected.append(line.strip())
            found.add(match[1].lower().replace("_", "-"))
    if found != RUNTIME_PACKAGES:
        raise ValueError("Pinned offline runtime dependencies are missing from the project lock")
    if "rdkit==2026.3.3" not in selected:
        raise ValueError("Offline scoring identity requires rdkit==2026.3.3")
    return sorted(selected, key=str.lower)


def copy_asset(source, destination, *, link=False):
    if link:
        try:
            os.link(source, destination)
            return
        except OSError:
            pass
    shutil.copy2(source, destination)


def copy_allowlisted(source_root, destination_root, paths, *, link=False):
    source_root, destination_root = Path(source_root).resolve(), Path(destination_root)
    for name in paths:
        source = source_root / name
        if not source.is_file() or source.is_symlink() or not source.resolve().is_relative_to(source_root):
            raise ValueError("Missing or unsafe allowlisted runtime asset: " + name)
        destination = destination_root / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        copy_asset(source, destination, link=link)


def prepare_bundle(index_dir, output_dir, config_path, *, project=PROJECT, wheelhouse=None,
                   download_wheels=False, python_version="3.13", platform=None,
                   manifest_output=None, link_assets=False):
    project, index_dir, output_dir = Path(project).resolve(), Path(index_dir).resolve(), Path(output_dir).resolve()
    # A dataset may contain hundreds of MB; do not let it enter ordinary Git.
    repo = project.parent
    if output_dir.is_relative_to(repo):
        raise ValueError("The offline bundle must be created outside the Git repository")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Bundle output must be empty; use a new versioned directory")
    requirements = runtime_requirements(project)
    configuration = json.loads(Path(config_path).read_text())
    output_dir.mkdir(parents=True, exist_ok=True)
    copy_allowlisted(project, output_dir, SOURCE_ALLOWLIST)
    copy_allowlisted(index_dir, output_dir / "index", INDEX_ALLOWLIST, link=link_assets)
    (output_dir / "config.json").write_text(json.dumps(configuration, indent=2) + "\n")
    (output_dir / "offline_requirements.txt").write_text("\n".join(requirements) + "\n")
    wheels = output_dir / "wheels"
    wheels.mkdir()
    if wheelhouse is not None:
        for wheel in sorted(Path(wheelhouse).glob("*.whl")):
            if wheel.is_symlink():
                raise ValueError("Dependency wheel must be a regular file")
            copy_asset(wheel, wheels / wheel.name, link=link_assets)
    if download_wheels:
        command = [sys.executable, "-m", "pip", "download", "--disable-pip-version-check",
            "--only-binary=:all:", "--python-version", python_version,
            "--dest", str(wheels), "-r", str(output_dir / "offline_requirements.txt")]
        if platform:
            command += ["--platform", platform]
        subprocess.run(command, check=True, timeout=1200)
    if not list(wheels.glob("*.whl")):
        raise ValueError("No local wheels supplied; use --wheelhouse or --download-wheels")
    # Resolve from this directory alone. This catches incomplete transitive
    # dependencies without installing anything or consulting the internet.
    offline_command = [sys.executable, "-m", "pip", "download", "--disable-pip-version-check",
        "--no-index", "--find-links", str(wheels), "--only-binary=:all:",
        "--python-version", python_version, "--dest", str(wheels),
        "-r", str(output_dir / "offline_requirements.txt")]
    if platform:
        offline_command += ["--platform", platform]
    subprocess.run(offline_command, check=True, timeout=120)
    files = [{"path": path.relative_to(output_dir).as_posix(), "size_bytes": path.stat().st_size,
              "sha256": sha256(path)} for path in sorted(output_dir.rglob("*")) if path.is_file()]
    revision, dirty = None, None
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True, timeout=10).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True, timeout=10).strip())
    except (OSError, subprocess.SubprocessError):
        pass
    manifest = {"format": BUNDLE_FORMAT, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "asset_copy_mode": "hardlink immutable index/wheels when possible; independent source copies" if link_assets else "independent copies",
        "python_target": python_version, "rdkit_runtime": "2026.03.3", "source_git_revision": revision,
        "source_git_dirty": dirty, "source_allowlist": list(SOURCE_ALLOWLIST),
        "index_allowlist": list(INDEX_ALLOWLIST), "runtime_requirements": requirements,
        "entrypoint": "src.inference.pipeline.run_inference", "files": files,
        "provenance": "Allowlisted source and precomputed reference index; fresh test inference required.",
        "excluded": ["raw competition train/test", "CV truths and manifests", "credentials", "cached test predictions", "proprietary NIST data or weights"]}
    text = json.dumps(manifest, indent=2) + "\n"
    (output_dir / "bundle_manifest.json").write_text(text)
    if manifest_output:
        Path(manifest_output).parent.mkdir(parents=True, exist_ok=True)
        Path(manifest_output).write_text(text)
    return {"output_dir": str(output_dir), "files": len(files), "bytes": sum(item["size_bytes"] for item in files),
            "bundle_manifest_sha256": sha256(output_dir / "bundle_manifest.json")}


def prepare_upload_archive(bundle_root, upload_dir):
    """Create flat Kaggle uploads; the CLI otherwise skips nested directories.

    ZIP_STORED keeps preparation predictable on a CPU host. Every runtime file
    retains its relative name inside one ZIP64 archive. Notebook bootstrap
    verifies the archive and safely materializes it in a writable work folder.
    """
    root, destination = Path(bundle_root).resolve(), Path(upload_dir).resolve()
    if destination.is_relative_to(PROJECT.parent):
        raise ValueError("Kaggle upload archives must remain outside the Git repository")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Upload directory must be empty")
    manifest = json.loads((root / "bundle_manifest.json").read_text())
    if manifest.get("format") != BUNDLE_FORMAT:
        raise ValueError("Unsupported offline bundle")
    destination.mkdir(parents=True, exist_ok=True)
    archive_path = destination / "casmi26-runtime.zip"
    names = set()
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for item in manifest["files"]:
            relative = Path(item["path"])
            source = (root / relative).resolve()
            if relative.is_absolute() or ".." in relative.parts or not source.is_relative_to(root) or str(relative) in names:
                raise ValueError("Unsafe runtime asset path")
            names.add(str(relative))
            if source.stat().st_size != item["size_bytes"] or sha256(source) != item["sha256"]:
                raise ValueError("Runtime asset changed before upload packaging")
            archive.write(source, relative.as_posix())
        archive.write(root / "bundle_manifest.json", "bundle_manifest.json")
    wrapper = {"format": "casmi26-stage2-upload-v1", "archive": archive_path.name,
        "size_bytes": archive_path.stat().st_size, "sha256": sha256(archive_path),
        "bundle_manifest_sha256": sha256(root / "bundle_manifest.json"),
        "uncompressed_bytes": sum(item["size_bytes"] for item in manifest["files"]) + (root / "bundle_manifest.json").stat().st_size,
        "runtime_files": len(manifest["files"]), "compression": "ZIP_STORED",
        "reason": "Flat files upload intact with Kaggle CLI default directory handling."}
    (destination / "runtime_archive.json").write_text(json.dumps(wrapper, indent=2) + "\n")
    return {"upload_dir": str(destination), "archive_bytes": wrapper["size_bytes"],
            "archive_sha256": wrapper["sha256"], "runtime_files": wrapper["runtime_files"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=PROJECT / "configs/stage2.json")
    parser.add_argument("--wheelhouse", type=Path)
    parser.add_argument("--download-wheels", action="store_true")
    parser.add_argument("--python-version", default="3.13", help="Observed Kaggle Python target; must match its actual interpreter")
    parser.add_argument("--platform")
    parser.add_argument("--manifest-output", type=Path)
    parser.add_argument("--upload-dir", type=Path, help="Also create a flat ZIP64 Kaggle upload directory")
    parser.add_argument("--link-assets", action="store_true", help="Hardlink immutable index/wheels when possible to save local disk; always copy source")
    args = parser.parse_args()
    result = prepare_bundle(args.index_dir, args.output_dir, args.config,
        wheelhouse=args.wheelhouse, download_wheels=args.download_wheels,
        python_version=args.python_version, platform=args.platform, manifest_output=args.manifest_output,
        link_assets=args.link_assets)
    if args.upload_dir:
        result["upload"] = prepare_upload_archive(args.output_dir, args.upload_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
