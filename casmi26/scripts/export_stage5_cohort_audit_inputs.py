#!/usr/bin/env python3
"""Export private own-fold cohort audit inputs after completed Stage5 CV."""
from pathlib import Path
import argparse
import json
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.stage5_reference_cohort_audit import export_private_ownfold_index


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cv-input", "cv-report", "anonymous-oof", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cv-input-sha256")
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(export_private_ownfold_index(**vars(args)), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
