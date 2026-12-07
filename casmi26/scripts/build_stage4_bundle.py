#!/usr/bin/env python3
"""Export a real completed Stage4 loose-asset bundle; no upload or power action."""
from pathlib import Path
import argparse
import json
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.inference.stage4_bundle import build_stage4_bundle, write_stage4_notebook


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--project-root", type=Path, default=PROJECT)
    parser.add_argument("--notebook-output", type=Path)
    args = parser.parse_args(argv)
    result = build_stage4_bundle(json.loads(args.spec.read_text()), args.output, project_root=args.project_root)
    if args.notebook_output:
        result["notebook"] = write_stage4_notebook(args.notebook_output, manifest_sha256=result["manifest_sha256"])
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
