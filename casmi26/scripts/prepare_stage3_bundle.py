#!/usr/bin/env python3
"""Prepare a trained and evaluated Stage3 Python3.13 offline bundle, without upload.

All inputs must already exist. No dependencies or external datasets are fetched.
Use --example for the manifest contract. The bundle stays outside the Git tree
and is restricted to private competition use because it includes training spectra.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.inference.stage3_bundle import prepare_bundle, prepare_archive, verify_bundle

EXAMPLE = {
    "raw_train": "/root/autodl-tmp/casmi26/raw/train.parquet",
    "metadata": "/root/autodl-tmp/casmi26/processed/clean_train_meta.parquet",
    "observed_cache_manifest": "/root/autodl-tmp/casmi26/stage3/observed_cache/manifest.json",
    "candidate_db": "/root/autodl-tmp/casmi26/candidate_db",
    "candidate_db_cv_manifest": "/root/autodl-tmp/casmi26/release/candidate_db_cv_manifest.json",
    "original_candidates": "/root/autodl-tmp/casmi26/release/original_candidates.parquet",
    "original_identity_cache": "/root/autodl-tmp/casmi26/release/original_identity_cache",
    "stage2_index": "/root/autodl-tmp/casmi26/stage2/index",
    "stage2_config": "/root/autodl-tmp/casmi26/release/stage2_production_config.json",
    "cv_selection_report": "/root/autodl-tmp/casmi26/stage3/oof/stage3_oof_results.json",
    "formula_cv_report": "/root/autodl-tmp/casmi26/stage3/formula_cv/five_fold_formula_recall.json",
    "retriever_checkpoint": "/root/autodl-tmp/casmi26/stage3/models/production/retriever/retriever_weights.pt",
    "retriever_training_audit": "/root/autodl-tmp/casmi26/stage3/models/production/retriever/production_training_audit.json",
    "retriever_train_indices": "/root/autodl-tmp/casmi26/stage3/models/production/retriever/production_manifest/train_indices.parquet",
    "formula_checkpoint": "/root/autodl-tmp/casmi26/stage3/models/production/formula/formula_weights.pt",
    "formula_training_audit": "/root/autodl-tmp/casmi26/stage3/models/production/formula/production_training_audit.json",
    "formula_train_indices": "/root/autodl-tmp/casmi26/stage3/models/production/formula/production_manifest/train_indices.parquet",
    "wheelhouse": "/root/autodl-tmp/casmi26/release/python313/wheels",
    "license_evidence": {"coconut": "/root/autodl-tmp/casmi26/sources/coconut_license.txt",
                         "train": "/root/autodl-tmp/casmi26/sources/competition_rules.txt"},
    "candidate_batch_size": 128,
    "max_runtime_seconds": 30600,
}

# The active fast deployment reuses the five real outer NN/CF pairs. The legacy
# all-clean schema remains accepted by prepare_bundle for existing artifacts.
for _kind in ("retriever", "formula"):
    for _suffix in ("checkpoint", "training_audit", "train_indices"):
        EXAMPLE.pop(_kind + "_" + _suffix)
EXAMPLE.update(model_scope="5fold_ensemble", cv_root="/root/autodl-tmp/casmi26/cv_splits",
    fold_embeddings_root="/root/autodl-tmp/casmi26/release/fold_embeddings",
    query_batch_size=32, candidate_batch_size=4096, formula_batch_size=16, formula_workers=8, preparation_workers=0)
EXAMPLE["folds"] = []
for _fold in range(5):
    _entry = {"fold": _fold}
    for _kind in ("retriever", "formula"):
        _directory = f"/root/autodl-tmp/casmi26/stage3/models/fold_{_fold}/{_kind}"
        _entry[_kind + "_checkpoint"] = _directory + ("/retriever_weights.pt" if _kind == "retriever" else "/formula_weights.pt")
        _entry[_kind + "_training_audit"] = _directory + ("/fold_training_audit.json" if _kind == "retriever" else "/formula_training_audit.json")
        _entry[_kind + "_train_indices"] = f"/root/autodl-tmp/casmi26/cv_splits/fold_{_fold}/train_indices.parquet"
    EXAMPLE["folds"].append(_entry)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--link-assets", action="store_true", help="Hardlink immutable arrays/weights/wheels when possible")
    parser.add_argument("--verify", type=Path, help="Verify an existing bundle without loading models")
    parser.add_argument("--example", action="store_true")
    parser.add_argument("--archive-output", type=Path, help="Optionally create a flat ZIP64 attachment directory")
    args = parser.parse_args(argv)
    if args.example:
        print(json.dumps(EXAMPLE, indent=2))
        return 0
    if args.verify:
        print(json.dumps(verify_bundle(args.verify), indent=2))
        return 0
    if args.spec is None or args.output is None:
        parser.error("--spec and --output are required")
    result = prepare_bundle(json.loads(args.spec.read_text()), args.output, project=PROJECT,
                            base_directory=args.spec.parent, link_assets=args.link_assets)
    if args.archive_output:
        result["archive"] = prepare_archive(args.output, args.archive_output, repo_root=PROJECT.parent)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
