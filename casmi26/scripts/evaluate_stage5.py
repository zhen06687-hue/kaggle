#!/usr/bin/env python3
"""Fit Stage5 NP rankers on verified fresh outer-context features and score CV.

No AutoDL/Kaggle/power operations. Private manifest paths are relative to the
manifest file. Each outer context contains *all* training/validation records
made by that single held-out fold model, not a pool of other-fold OOF scores.
"""
from pathlib import Path
import argparse
import json
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.stage5_cv import evaluate_contexts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args(argv)
    os.umask(0o077)
    spec = json.loads(args.manifest.read_text())
    if spec.get("format") != "casmi26-stage5-outer-context-input-v1":
        parser.error("Explicit fresh Stage5 feature input format required")
    contexts = {}
    for item in spec.get("contexts", []):
        fold = item.get("fold")
        if type(fold) is not int or fold not in range(5) or fold in contexts:
            parser.error("Exactly one feature context per existing outer fold required")
        path = args.manifest.resolve().parent / item["records"]
        import hashlib
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != item.get("sha256"):
            parser.error("Feature-context bytes differ from the verified manifest")
        context = json.loads(payload)
        if not isinstance(context, list):
            parser.error("Each context must contain a JSON list of fresh feature records")
        contexts[fold] = context
    report = evaluate_contexts(contexts, args.output,
        expected_molecules=int(spec.get("expected_molecules", 1250)), expected_np=int(spec.get("expected_np", 250)),
        development=args.development, rounds=int(spec.get("ranker_rounds", 300)),
        lgbm_params=spec.get("lgbm_params"), catboost_params=spec.get("catboost_params"),
        fit_production=spec.get("fit_production", True))
    print(json.dumps({key: report[key] for key in ("status", "development", "validation_molecules",
        "natural_product_molecules", "strict_nested", "unbiased_estimate_claimed", "elapsed_seconds")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
