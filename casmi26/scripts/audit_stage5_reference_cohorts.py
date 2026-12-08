#!/usr/bin/env python3
"""Audit completed Stage5 OOF by public-reference cohorts, without fitting."""
from pathlib import Path
import argparse
import json
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.stage5_reference_cohort_audit import PINNED_REFERENCE_AUDIT_SHA256, audit_reference_cohorts


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cv-input", "cv-report", "anonymous-oof", "hmac-key", "membership-audit", "msg-tsv", "author-labels", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--reference-audit-sha256", default=PINNED_REFERENCE_AUDIT_SHA256)
    p.add_argument("--cv-input-sha256")
    p.add_argument("--cv-report-sha256")
    p.add_argument("--expected-overlap", type=Path)
    p.add_argument("--ownfold-index", type=Path)
    p.add_argument("--ownfold-index-sha256")
    p.add_argument("--include-expanded", action="store_true")
    p.add_argument("--development", action="store_true")
    args = p.parse_args(argv)
    report = audit_reference_cohorts(**vars(args))
    print(json.dumps({"status": report["status"], "development": report["development"],
        "np_molecules": report["population"]["NP"], "reference_cohorts": len(report["cohorts"]),
        "verified_oof_rows": report["verified_anonymous_oof"]["verified_rows"],
        "model_fit_or_inference_executed": False, "exact_historical_exposure_claimed": False}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
