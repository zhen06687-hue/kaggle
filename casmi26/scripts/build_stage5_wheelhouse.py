#!/usr/bin/env python3
"""Control-side public-PyPI CPython3.13 inference wheels, never Torch/CUDA.

Reuses SHA-verified Stage4 wheels read-only. Downloads only explicit wheels with
--no-deps semantics; LinSATNet's Torch requirement is satisfied by the preserved
system CUDA provider. The output inventories actual bytes and embedded licenses.
It performs no AutoDL, Kaggle, Git or package-install operation.
"""
from __future__ import annotations

import argparse
from email.parser import BytesParser
import hashlib
import json
from pathlib import Path
import re
import shutil
import urllib.request
import zipfile

from packaging.tags import cpython_tags, compatible_tags
from packaging.utils import canonicalize_name, parse_wheel_filename

PINNED = {
    "catboost": ("1.2.8", "catboost", True),
    "LinSATNet": ("0.1.3", "LinSATNet", True),
    "graphviz": ("0.20.3", "graphviz", False),
    "platformdirs": ("4.3.8", "platformdirs", False),
    "pandas": ("2.2.3", "pandas", False),
    "matplotlib": ("3.10.3", "matplotlib", False),
    "plotly": ("5.24.1", "plotly", False),
    "six": ("1.17.0", "six", False),
    "python-dateutil": ("2.9.0.post0", "dateutil", False),
    "pytz": ("2025.2", "pytz", False),
    "tzdata": ("2025.2", "tzdata", False),
    "contourpy": ("1.3.2", "contourpy", False),
    "cycler": ("0.12.1", "cycler", False),
    "fonttools": ("4.58.2", "fontTools", False),
    "kiwisolver": ("1.4.8", "kiwisolver", False),
    "packaging": ("25.0", "packaging", False),
    "pyparsing": ("3.2.3", "pyparsing", False),
    "tenacity": ("9.1.2", "tenacity", False),
}
LEGACY_MODULES = {"pillow": "PIL", "polars-runtime-32": None}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def permitted(name):
    value = canonicalize_name(name)
    if value in {"torch", "torchvision", "torchaudio", "triton"} or value.startswith("nvidia-"):
        raise ValueError("System CUDA Torch is mandatory; forbidden wheel: " + value)


def inspect_wheel(path):
    name, version, _, tags = parse_wheel_filename(path.name)
    permitted(name)
    with zipfile.ZipFile(path) as archive:
        candidates = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
        if len(candidates) != 1:
            raise ValueError("Exactly one wheel METADATA file required")
        metadata = BytesParser().parsebytes(archive.read(candidates[0]))
        licenses = []
        for entry in archive.namelist():
            if not entry.endswith("/") and any(p in Path(entry).name.lower() for p in ("license", "copying", "notice")):
                body = archive.read(entry)
                licenses.append({"path_in_wheel": entry, "size_bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()})
    if canonicalize_name(metadata["Name"]) != canonicalize_name(name) or str(version) != metadata["Version"]:
        raise ValueError("Wheel filename and METADATA disagree")
    text = lambda key: str(metadata[key]) if metadata.get(key) is not None else None
    return {"name": canonicalize_name(name), "version": str(version), "filename": path.name,
        "sha256": sha(path), "size_bytes": path.stat().st_size, "tags": sorted(map(str, tags)),
        "license_metadata": text("License"), "license_expression": text("License-Expression"),
        "license_classifiers": [str(c) for c in metadata.get_all("Classifier", []) if str(c).startswith("License ::")],
        "license_files": licenses, "requires_python": text("Requires-Python"),
        "requires_dist": list(map(str, metadata.get_all("Requires-Dist", []))), "torch_wheel_installed_or_downloaded": False}


def target_tag_order():
    platforms = ["manylinux_2_" + str(v) + "_x86_64" for v in range(28, 16, -1)] + ["manylinux2014_x86_64"]
    sequence = list(cpython_tags((3, 13), ["cp313"], platforms))
    sequence += list(compatible_tags((3, 13), interpreter="cp313", platforms=platforms))
    return {tag: i for i, tag in reversed(list(enumerate(sequence)))}


def acquire(name, version, directory):
    permitted(name)
    api = f"https://pypi.org/pypi/{name}/{version}/json"
    with urllib.request.urlopen(api, timeout=45) as response:
        release = json.load(response)
    priorities = target_tag_order()
    options = []
    for row in release["urls"]:
        if row["packagetype"] != "bdist_wheel" or row.get("yanked"):
            continue
        _, _, _, tags = parse_wheel_filename(row["filename"])
        matches = [priorities[tag] for tag in tags if tag in priorities]
        if matches:
            options.append((min(matches), row["filename"], row))
    if not options:
        raise ValueError("No explicit compatible CPython3.13 Linux x86_64 wheel: " + name)
    row = min(options)[2]
    url = row["url"]
    if not url.startswith("https://files.pythonhosted.org/"):
        raise ValueError("The PyPI release did not return an official wheel host")
    path = directory / row["filename"]
    expected = row["digests"]["sha256"]
    if path.exists() and (path.stat().st_size != row["size"] or sha(path) != expected):
        raise ValueError("Existing wheel differs from actual PyPI bytes; never overwrite silently")
    if not path.exists():
        pending = path.with_suffix(path.suffix + ".pending")
        with urllib.request.urlopen(url, timeout=90) as source, pending.open("xb") as target:
            shutil.copyfileobj(source, target, 1024 * 1024)
        if pending.stat().st_size != row["size"] or sha(pending) != expected:
            raise ValueError("Actual downloaded wheel does not match official PyPI SHA/size")
        pending.replace(path)
    result = inspect_wheel(path)
    result.update(public_release_api=api, download_url=url, pypi_sha256=expected,
        actual_bytes_match_pypi_sha256=True, acquisition="explicit_no_deps_public_pypi_wheel")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--legacy-manifest", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    wheel_dir = args.output / "wheels"; wheel_dir.mkdir(exist_ok=True)
    previous = json.loads(args.legacy_manifest.read_text())
    if previous.get("non_torch_wheels_only") is not True or previous.get("cp313_compatible") is not True:
        raise ValueError("The reused Stage4 wheel receipt must state its actual compatibility policy")
    records, assets, dependencies = [], [], []
    legacy_root = Path(previous["wheelhouse"])
    for row in previous["wheels"]:
        permitted(row["name"])
        path = legacy_root / row["filename"]
        actual = inspect_wheel(path)
        if actual["sha256"] != row["sha256"] or actual["size_bytes"] != row["size_bytes"]:
            raise ValueError("Actual reused Stage4 wheel differs from its prior verified receipt")
        actual.update(acquisition="readonly_reuse_prior_verified_stage4_wheel", prior_receipt_sha256=sha(args.legacy_manifest))
        records.append(actual)
        assets.append({"source": str(path), "path": "wheels/" + path.name, "role": "wheel", "sha256": actual["sha256"]})
        name = actual["name"]
        dependencies.append({"distribution": name, "module": LEGACY_MODULES.get(name, name.replace("-", "_")),
            "version": actual["version"], "wheel_path": "wheels/" + path.name,
            "require_exact": name in {"rdkit", "lightgbm"}})
    for name, (version, module, exact) in PINNED.items():
        row = acquire(name, version, wheel_dir)
        records.append(row)
        assets.append({"source": str(wheel_dir / row["filename"]), "path": "wheels/" + row["filename"],
            "role": "wheel", "sha256": row["sha256"]})
        dependencies.append({"distribution": row["name"], "module": module, "version": version,
            "wheel_path": "wheels/" + row["filename"], "require_exact": exact})
        print(json.dumps({"event": "public_wheel_verified", "distribution": row["name"], "version": version,
            "filename": row["filename"], "size_bytes": row["size_bytes"], "sha256": row["sha256"]}), flush=True)
    manifest = {"format": "casmi26-stage5-cp313-inference-wheelhouse-v1", "target": "CPython3.13 Linux x86_64",
        "system_cuda_torch_preserved": True, "any_torch_cuda_wheel_downloaded": False,
        "actual_kaggle_missing_packages_observed_here": False,
        "fallback_wheels": "shipped for conditional missing-module install; availability must be checked inside Kaggle",
        "license_scope": "embedded wheel metadata, classifiers and license-file actual hashes; no invented relicensing",
        "wheels": records, "assets": assets, "dependencies": dependencies}
    destination = args.output / "wheelhouse_manifest.json"
    destination.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    print(json.dumps({"status": "STAGE5_CONTROL_WHEELHOUSE_VERIFIED", "wheels": len(records),
        "total_bytes": sum(r["size_bytes"] for r in records), "manifest_sha256": sha(destination),
        "any_torch_cuda_wheel_downloaded": False, "actual_kaggle_execution_claimed": False}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
