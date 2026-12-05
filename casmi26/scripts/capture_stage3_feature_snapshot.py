#!/usr/bin/env python3
"""Capture/verify frozen inputs before a controlled Stage3 context handoff.

Upload this NEW script and NEW stage3_feature_artifacts module before replacing
the active evaluation driver. Capture does not read feature rows or touch jobs.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(args.project))
    adjacent = Path(__file__).with_name("stage3_feature_artifacts.py")
    if adjacent.is_file():
        module_spec = importlib.util.spec_from_file_location("isolated_stage3_feature_artifacts", adjacent)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
    else:
        from src.pipeline import stage3_feature_artifacts as module
    if args.verify:
        snapshot = json.loads(args.output.read_text())
        module.validate_evaluation_snapshot(snapshot, args.manifest, args.project)
    else:
        if args.output.exists():
            raise ValueError("Refusing to overwrite an existing handoff snapshot")
        snapshot = module.capture_evaluation_snapshot(args.manifest, args.project)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".pending")
        temporary.write_text(json.dumps(snapshot, indent=2, allow_nan=False) + "\n")
        temporary.chmod(0o600)
        temporary.replace(args.output)
    print(json.dumps({"status": "STAGE3_FEATURE_INPUTS_VERIFIED" if args.verify else "STAGE3_FEATURE_INPUTS_CAPTURED",
                      "fingerprint_sha256": snapshot["fingerprint_sha256"],
                      "input_files": len(snapshot["input_files"]),
                      "scientific_source_files": len(snapshot["scientific_sources"])}))


if __name__ == "__main__":
    main()
