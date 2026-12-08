#!/usr/bin/env python3
"""Rebuild auditable historical-parent/current-child membership evidence only."""
from pathlib import Path
import argparse
import json
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.inference.stage5_membership_ancestry import build_ancestry


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    os.umask(0o077)
    spec = json.loads(args.spec.read_text())
    result = build_ancestry(spec, args.output, base_directory=args.spec.resolve().parent)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
