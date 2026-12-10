"""Audit a sealed runtime recipe and its independent Kaggle notebook inputs."""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import re
from pathlib import Path

from pack_runtime_assets import regular_under, safe_relative


COMPETITION = "enveda-casmi26-molecule-id-mass-spectra"
METRIC_WHEEL = "metric/rdkit-2026-3-3-wheel"
LEGACY_NAMES = (
    "ranker-features", "simulated-ranker-rows", "ranker_0.pkl", "analog_ranker3.txt",
    "casmi26-fp-models-v2", "casmi26-pubchem-tier", "forward-simulation-shared",
)
CODE_SUFFIXES = {".py", ".pyx", ".ipynb"}


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


FORWARD_ADAPTER_IDENTIFIERS = {
    "forward/r1/project/src/models/stage5_iceberg_tensor.py": (
        "7cc84bd8711a696aa224c62a56f149af56616334545fb8908be88bd32c7c1353",
        ('ADAPTER_VERSION = "casmi26-iceberg-author-methods-torch-v1"',
         '    namespace = "_casmi26_iceberg_author_" + suffix'),
    ),
    "forward/r1/project/src/models/stage5_glacier_tensor.py": (
        "f03f771403816719ce30aff22ece440c6cbd54964e1e55153e90124f3f3cc716",
        ('ADAPTER_VERSION = "casmi26-glacier-author-methods-torch-v1"',
         '    namespace = "_casmi26_glacier_author_" + suffix'),
    ),
}


def normalized(value):
    return re.sub(r"[-_]+", "-", value.lower())


def audit(root, baseline_file, recipe_file, notebook_root):
    baseline = json_file(baseline_file)
    recipe = json_file(recipe_file)
    metadata_file = notebook_root / "kernel-metadata.json"
    kernel = json_file(metadata_file)
    allowed_datasets = {recipe["dataset_id"], METRIC_WHEEL}
    if (set(kernel["dataset_sources"]) != allowed_datasets
            or len(kernel["dataset_sources"]) != len(allowed_datasets)
            or kernel["competition_sources"] != [COMPETITION]
            or kernel["kernel_sources"] or kernel["model_sources"]
            or kernel["is_private"] is not True or kernel["enable_internet"] is not False
            or kernel["machine_shape"] != "NvidiaTeslaT4"):
        raise ValueError("Unexpected runtime settings or Kaggle mounts")
    if (kernel["id"] == baseline["ref"] or "clean-rebuild" not in kernel["id"].split("/")[-1]
            or kernel["enable_gpu"] is not True):
        raise ValueError("Expected the independent private T4 ×2 notebook")
    legacy_mounts = set(baseline["inputs"]["dataset"]) | set(baseline["inputs"]["kernel"])
    legacy_mounts.discard(METRIC_WHEEL)
    literals = {normalized(value) for value in legacy_mounts | set(LEGACY_NAMES)}
    literals.update(normalized(value.split("/")[-1]) for value in legacy_mounts)
    patterns = {f"*{value}*" for value in literals}
    code_files = []
    hits = []
    reviewed_identifiers = []

    def scan(label, data, reviewed_sha=None):
        marker = FORWARD_ADAPTER_IDENTIFIERS.get(label)
        if marker is not None and reviewed_sha == marker[0]:
            # These frozen assignments name a report version and an in-memory module.
            source_lines = data.splitlines()
            for assignment in marker[1]:
                if source_lines.count(assignment) != 1:
                    raise ValueError("Pinned forward adapter identifier assignment changed")
                source_lines.remove(assignment)
            data = "\n".join(source_lines)
            reviewed_identifiers.append({"file": label, "sha256": reviewed_sha, "assignments": list(marker[1])})
        text = normalized(data)
        found = sorted(value for value in literals if value in text)
        if found:
            hits.append({"file": label, "legacy_name_matches": found})

    code_file = notebook_root / safe_relative(kernel["code_file"])
    notebook = json_file(code_file)
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            scan(code_file.name, "".join(cell["source"]))
    for entry in recipe["files"]:
        member = str(safe_relative(entry["member"]))
        if any(fnmatch.fnmatchcase(normalized(member), pattern) for pattern in patterns):
            hits.append({"file": member, "legacy_path_glob": True})
        suffix = Path(member).suffix.lower()
        if suffix not in CODE_SUFFIXES and not (member.startswith("config/") and suffix == ".json"):
            continue
        path = regular_under(root, entry["path"])
        if path.stat().st_size > 2_000_000 or digest(path) != entry["sha256"]:
            raise ValueError(f"Unreviewed runtime code/config bytes: {member}")
        scan(member, path.read_text(encoding="utf-8"), entry["sha256"])
        code_files.append(member)

    return {
        "status": "FAILED" if hits else "PASS",
        "baseline_metadata_sha256": digest(baseline_file),
        "runtime_recipe_sha256": digest(recipe_file),
        "notebook_metadata_sha256": digest(metadata_file),
        "notebook_source_sha256": digest(code_file),
        "notebook_id": kernel["id"],
        "runtime_mounts": {
            key: kernel[key] for key in ("dataset_sources", "competition_sources", "kernel_sources", "model_sources")
        },
        "checked_recipe_paths": len(recipe["files"]),
        "checked_runtime_code_and_config": len(code_files),
        "checked_legacy_names": len(literals),
        "reviewed_forward_identifiers": reviewed_identifiers,
        "matches": hits,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--baseline-metadata", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--notebook", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = audit(args.project.resolve(strict=True), args.baseline_metadata, args.recipe, args.notebook)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    if report["matches"]:
        raise SystemExit("Legacy payload references found in runtime code, paths or notebook")
    print(json.dumps({"event": "runtime_input_audit_pass", "checked_files": report["checked_recipe_paths"]}))


if __name__ == "__main__":
    main()
