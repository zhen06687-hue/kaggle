#!/usr/bin/env python3
"""Hash all relocated Stage 1 artifacts and verify the Stage 3 candidate index."""
import argparse
import json
import runpy
from pathlib import Path
import sys

# Loading this stdlib-only module directly avoids src.data's NumPy exports.
check_stage3_readiness = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / 'src/data/stage3_ready.py')
)['check_stage3_readiness']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=Path(__file__).resolve().parents[1] / 'artifacts_manifest.json')
    parser.add_argument('--raw-dir', type=Path)
    parser.add_argument('--candidate-dir', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = check_stage3_readiness(args.manifest, args.root, args.raw_dir, args.candidate_dir)
    text = json.dumps(report, ensure_ascii=False, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text, end='')
    return 0 if report['stage3_data_ready_for_gpu'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
