#!/usr/bin/env python3
"""Prepare strict fold data, or train the retriever on the selected AutoDL GPU.

This command never shuts down the control-plane computer and never submits to
Kaggle. The controller owns remote cleanup, archival and actual shutdown checks.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.pipeline.stage3 import (TrainingConfig, ObservedSpectrumStore, audit_training_exclusions, audit_production_training,
                                 build_observed_cache, train_fold, write_json)
from src.utils.artifacts import sha256_file


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-train", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--cv-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--fold", type=int, choices=range(5))
    parser.add_argument("--production-all-clean", action="store_true", help="Final all-clean retrain, prohibited in OOF")
    parser.add_argument("--cv-selection-report", type=Path, help="Completed strict same-input Nested OOF report")
    parser.add_argument("--exclude-fold", type=int, choices=range(5), action="append", default=[],
                        help="Additional held-out fold for strict nested OOF training")
    parser.add_argument("--identity-cache", type=Path,
                        help="Verified mechanical official identities/masses/formulas computed once in parallel")
    parser.add_argument("--graph-cache", type=Path,
                        help="Optional prebuilt immutable CPU graph-byte cache; opened read-only")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--smoke-seconds", type=float, default=120.)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--pretrain-steps", type=int, default=10000)
    parser.add_argument("--finetune-steps", type=int, default=2000)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--finetune-learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-spectra", type=int, default=16)
    parser.add_argument("--checkpoint-interval", type=int, default=250)
    parser.add_argument("--progress-interval", type=int, default=20)
    parser.add_argument("--resume", type=Path, help="Exact formal training_state.pt; preserves optimizer and RNG")
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--spectrum-layers", type=int, default=6)
    args = parser.parse_args(argv)
    if args.production_all_clean == (args.fold is not None):
        parser.error("Choose exactly one of --fold or --production-all-clean")
    if args.production_all_clean and (args.exclude_fold or args.cv_selection_report is None):
        parser.error("Production training requires --cv-selection-report and cannot exclude folds")
    args.output.mkdir(parents=True, exist_ok=True)
    if not (args.cache / "manifest.json").exists():
        build_observed_cache(args.raw_train, args.cache)
    store = ObservedSpectrumStore(args.cache, verify_hashes=True)
    if store.manifest["raw_sha256"] != sha256_file(args.raw_train) or store.manifest["top_peaks"] != 256:
        raise RuntimeError("Observed cache provenance or peak schema differs from training input")
    exclusions = [] if args.production_all_clean else sorted({args.fold, *args.exclude_fold})
    if args.production_all_clean:
        molecules, audit = audit_production_training(args.metadata, args.output,
            identity_cache_path=args.identity_cache, cv_selection_report_path=args.cv_selection_report,
            raw_train_sha256=store.manifest["raw_sha256"])
    else:
        molecules, audit = audit_training_exclusions(args.metadata, args.cv_root, exclusions, args.output,
                                                    identity_cache_path=args.identity_cache)
    audit_path = args.output / ("production_training_audit.json" if args.production_all_clean else "fold_training_audit.json")
    write_json(audit_path, audit)
    provenance = {"training_audit_sha256": sha256_file(audit_path),
                  "train_indices_sha256": audit["train_indices_sha256"],
                  "metadata_sha256": audit["metadata_sha256"],
                  "raw_train_sha256": store.manifest["raw_sha256"],
                  "observed_cache_manifest_sha256": sha256_file(args.cache / "manifest.json"),
                  "excluded_training_folds": exclusions}
    if args.production_all_clean:
        provenance.update(purpose="production_all_clean", training_scope="all_clean_release",
                          cv_selection_report_sha256=audit["cv_selection_report_sha256"])
    if args.prepare_only:
        write_json(args.output / "training_data_ready.json", {"audit": audit, "gpu_training_executed": False,
                                                             "full_five_fold_cv_completed": False})
        print(json.dumps({"status": "FOLD_DATA_PREPARED", "fold": args.fold, "training_molecules": len(molecules)}))
        return
    cfg = TrainingConfig(batch_size=args.batch_size, pretrain_steps=args.pretrain_steps,
                          finetune_steps=args.finetune_steps, d_model=args.d_model,
                          learning_rate=args.learning_rate, finetune_learning_rate=args.finetune_learning_rate,
                          max_spectra=args.max_spectra, checkpoint_interval=args.checkpoint_interval,
                          graph_disk_cache=str(args.graph_cache.resolve()) if args.graph_cache else None,
                          progress_interval=args.progress_interval,
                          spectrum_layers=args.spectrum_layers,
                          smoke_seconds=args.smoke_seconds if args.smoke_test else None)
    report = train_fold(molecules, store, args.output, cfg,
                        training_provenance=provenance, resume_path=args.resume)
    print(json.dumps({"status": "GPU_SMOKE_COMPLETED" if args.smoke_test else "RETRIEVER_TRAINING_COMPLETED",
                      "fold": args.fold, "full_five_fold_cv_completed": False,
                      "formula_model_trained": report["formula_model_trained"]}))


if __name__ == "__main__":
    main()
