"""Fresh-process notebook entrypoint, isolated from preloaded kernel modules.

Keep top-level imports in the standard library: dependency provenance and pinned
versions must be checked before importing any scientific or project module.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys


MODULE_DISTRIBUTIONS = {
    "numpy": "numpy", "polars": "polars", "pyarrow": "pyarrow", "rdkit": "rdkit",
    "numba": "numba", "llvmlite": "llvmlite", "PIL": "pillow",
}


def _normalized(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def check_dependency_environment(bundle_root, dependency_root):
    root, dependencies = Path(bundle_root).resolve(), Path(dependency_root).resolve()
    expected = {}
    for line in (root / "offline_requirements.txt").read_text().splitlines():
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([^\s]+)", line.strip())
        if not match:
            raise RuntimeError("Offline runtime requirements must contain exact version pins")
        expected[_normalized(match[1])] = match[2]
    installed = {_normalized(distribution.metadata["Name"]): distribution.version
                 for distribution in importlib.metadata.distributions(path=[str(dependencies)])}
    if any(installed.get(name) != version for name, version in expected.items()):
        raise RuntimeError("The local wheel installation does not match the pinned runtime")
    # A notebook may have loaded different versions before cell 1. A fresh
    # interpreter plus explicit import origins ensures those objects cannot
    # leak into inference or interact with a new version's native extensions.
    origins = {}
    for module_name, distribution_name in MODULE_DISTRIBUTIONS.items():
        if distribution_name not in expected:
            continue
        module = importlib.import_module(module_name)
        path = Path(module.__file__).resolve()
        if not path.is_relative_to(dependencies):
            raise RuntimeError("Scientific dependency loaded outside the local wheel installation")
        version = getattr(module, "__version__", None)
        expected_version = expected[distribution_name]
        # RDKit exposes YYYY.MM.patch while package metadata uses YYYY.M.patch.
        if distribution_name == "rdkit":
            matches = tuple(map(int, str(version).split("."))) == tuple(map(int, expected_version.split(".")))
        else:
            matches = str(version) == expected_version
        if not matches:
            raise RuntimeError("Imported scientific dependency has the wrong runtime version")
        origins[module_name] = True
    return {"fresh_python_process": True, "pinned_distributions": expected,
            "module_origins_within_dependency_root": origins,
            "all_dependency_checks_passed": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--dependency-root", type=Path, required=True)
    parser.add_argument("--test-path", type=Path)
    parser.add_argument("--output-path", type=Path, default=Path("/kaggle/working/submission.csv"))
    parser.add_argument("--check-environment-only", action="store_true")
    args = parser.parse_args()
    # Prepend before the first scientific import, even when called outside the
    # notebook. Children inherit the same order if a later stage needs them.
    paths = [str(args.dependency_root.resolve()), str(args.bundle_root.resolve())]
    sys.path[:0] = paths
    os.environ["PYTHONPATH"] = os.pathsep.join(paths + [os.environ.get("PYTHONPATH", "")])
    sys.dont_write_bytecode = True
    environment = check_dependency_environment(args.bundle_root, args.dependency_root)
    if args.check_environment_only:
        print(json.dumps(environment, indent=2))
        return 0
    if args.test_path is None:
        parser.error("--test-path is required for production inference")
    from src.inference.bundle import verify_bundle
    from src.inference.pipeline import run_inference
    verify_bundle(args.bundle_root)
    result = run_inference(args.bundle_root, args.test_path, args.output_path)
    result["execution_environment"] = environment
    args.output_path.with_name("offline_inference_report.json").write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
