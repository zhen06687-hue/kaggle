#!/usr/bin/env python3
"""Build and fully audit an explicit Stage5 inference-only asset package."""
from pathlib import Path
import argparse
import json
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.inference.stage5_bundle import build_stage5_bundle
from src.inference.stage5_smoke_notebook import write_stage5_notebook


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--notebook", type=Path)
    parser.add_argument("--full400-benchmark-notebook", type=Path)
    args = parser.parse_args(argv)
    os.umask(0o077)
    spec = json.loads(args.spec.read_text())
    result = build_stage5_bundle(spec, args.output, project_root=Path(__file__).resolve().parents[1])
    if args.notebook:
        write_stage5_notebook(args.notebook, bundle_manifest_sha256=result["manifest_sha256"])
    if args.full400_benchmark_notebook:
        write_stage5_notebook(args.full400_benchmark_notebook, bundle_manifest_sha256=result["manifest_sha256"], full400_benchmark=True)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
