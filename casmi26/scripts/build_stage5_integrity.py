#!/usr/bin/env python3
"""Perform one full private mechanical-asset audit for reused CPU spawn workers.

No asset copying/publication is performed. Existing audit manifests are never
overwritten. The returned pinned audit config is passed as spec.tiered_audit.
"""
from pathlib import Path
import argparse
import json
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.inference.stage5_bundle import build_runtime_integrity_manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--asset-spec", type=Path, required=True)
    parser.add_argument("--output-config", type=Path, required=True)
    args = parser.parse_args(argv)
    os.umask(0o077)
    spec = json.loads(args.asset_spec.read_text())
    assets = list(spec.get("assets", []))
    for entry in spec.get("directories", []):
        directory = Path(entry["root"])
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                assets.append({"source": str(path), "role": entry.get("role", "bulk")})
    if not assets:
        raise ValueError("Declare the actual catalogue/base/external index assets to audit")
    result = build_runtime_integrity_manifest(args.root, assets)
    args.output_config.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(json.dumps({"status": "STAGE5_PRIVATE_MMAP_PREFLIGHT_AUDITED", "files": len(assets),
        "expected_manifest_sha256": result["expected_manifest_sha256"],
        "publication_or_cv_claimed": False}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
