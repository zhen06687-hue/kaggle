#!/usr/bin/env python3
"""Audit downloaded CASMI26 data without starting a GPU instance."""

from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.audit import run_eda


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--molecule-map", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=65536)
    parser.add_argument("--sample-spectra-per-library", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    stats = run_eda(args.train, args.test, args.molecule_map, args.report_dir,
                    args.batch_size, args.sample_spectra_per_library, args.seed)
    print(f"Audited {stats['train']['file']['rows']} train and {stats['test']['file']['rows']} test spectra")


if __name__ == "__main__":
    main()
