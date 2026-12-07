#!/usr/bin/env python3
"""Audited epoch training or an explicitly non-release full-batch GPU probe."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.pipeline.stage3 import ObservedSpectrumStore, audit_training_exclusions, write_json
from src.pipeline.stage4_training import (Stage4RetrieverTrainingConfig,
    load_fold_fingerprint_diagnostics, run_stage4_retriever_smoke, train_stage4_retriever_fold)
from src.utils.artifacts import sha256_file


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw-train", "metadata", "cv-root", "cache", "identity-cache", "graph-cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-steps", type=int, default=4)
    parser.add_argument("--smoke-subset-molecules", type=int, default=1024)
    parser.add_argument("--diagnostic-molecules", type=int, default=16)
    args = parser.parse_args(argv)
    started = time.monotonic()
    cfg = Stage4RetrieverTrainingConfig(**(json.loads(args.config.read_text()) if args.config else {}))
    cfg.graph_disk_cache = str(args.graph_cache.resolve())
    cfg.validate()
    args.output.mkdir(parents=True, exist_ok=True)
    store = ObservedSpectrumStore(args.cache, verify_hashes=True)
    if store.manifest["raw_sha256"] != sha256_file(args.raw_train):
        raise ValueError("Observed cache is not bound to the actual training data")
    molecules, audit = audit_training_exclusions(args.metadata, args.cv_root,
        [args.fold], args.output, identity_cache_path=args.identity_cache)
    audit_file = args.output / "fold_training_audit.json"
    write_json(audit_file, audit)
    original_indices = args.cv_root / f"fold_{args.fold}" / "train_indices.parquet"
    if audit["train_indices_sha256"] != sha256_file(original_indices):
        raise ValueError("Preserve the original audited single-fold molecular split")
    provenance = {"stage": 4, "training_audit_sha256": sha256_file(audit_file),
        "train_indices_sha256": audit["train_indices_sha256"],
        "metadata_sha256": audit["metadata_sha256"],
        "raw_train_sha256": store.manifest["raw_sha256"],
        "observed_cache_manifest_sha256": sha256_file(args.cache / "manifest.json"),
        "excluded_training_folds": [args.fold]}
    diagnostics = load_fold_fingerprint_diagnostics(args.metadata,
        args.cv_root / f"fold_{args.fold}", identity_cache_path=args.identity_cache)
    diagnostics = diagnostics[:args.diagnostic_molecules]
    full_count = len(molecules)
    if args.smoke:
        if args.smoke_subset_molecules < cfg.batch_size:
            raise ValueError("Capacity smoke must include a complete requested batch")
        # Stress heavy spectral windows instead of accidentally testing only
        # singleton spectra. This selection is never a formal training pool.
        molecules = sorted(molecules,
            key=lambda m: (min(len(m.row_ids), cfg.max_spectra), len(m.row_ids)), reverse=True)
        molecules = molecules[:args.smoke_subset_molecules]
        provenance.update(smoke_only_subset=True, full_fold_training_molecules=full_count,
            smoke_molecules=len(molecules), smoke_selection="heaviest spectral windows")
        write_json(args.output / "smoke_input_scope.json", {"training_provenance": provenance,
            "formal_recipe": asdict(cfg), "audit_and_cache_loading_seconds": time.monotonic()-started})
        report = run_stage4_retriever_smoke(molecules, store, args.output, cfg,
            training_provenance=provenance, diagnostic_molecules=diagnostics,
            init_checkpoint=args.init_checkpoint, steps=args.smoke_steps, time_budget_seconds=180)
    else:
        state = args.output / "training_state.pt"
        resume = state if args.auto_resume and state.is_file() else None
        report = train_stage4_retriever_fold(molecules, store, args.output, cfg,
            training_provenance=provenance, diagnostic_molecules=diagnostics,
            init_checkpoint=None if resume is not None else args.init_checkpoint,
            resume_path=resume)
    write_json(args.output / "harness_wall_clock.json", {
        "whole_process_seconds": time.monotonic()-started,
        "includes_actual_input_hashing_and_fold_audit": True,
        "release_eligible": not args.smoke and report.get("formal_training_completed") is True})
    print(json.dumps({"status": report.get("status"), "fold": args.fold,
        "smoke_only": args.smoke, "formal_training_completed": report.get("formal_training_completed"),
        "whole_process_seconds": time.monotonic()-started}), flush=True)


if __name__ == "__main__":
    main()
