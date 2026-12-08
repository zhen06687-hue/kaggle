#!/usr/bin/env python3
"""Fine tune one audited Stage4 fold; preserve every parent and mechanical cache."""
from __future__ import annotations
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw-train", "metadata", "cv-root", "cache", "identity-cache", "graph-cache",
                 "candidate-db", "parent-checkpoint", "parent-source-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--parent-report", type=Path)
    parser.add_argument("--parent-audit", type=Path)
    parser.add_argument("--parent-state", type=Path)
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--config", type=Path, default=PROJECT / "configs/stage5_retriever.json")
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-steps", type=int, default=2)
    parser.add_argument("--diagnostic-molecules", type=int, default=24)
    args = parser.parse_args(argv)
    import polars as pl
    from src.pipeline.stage3 import ObservedSpectrumStore, audit_training_exclusions, write_json
    from src.pipeline.stage4_training import load_fold_fingerprint_diagnostics
    from src.pipeline.stage5_training import (Stage5RetrieverTrainingConfig, build_stage5_pool,
        load_np_membership, train_stage5_retriever)
    from src.utils.artifacts import sha256_file
    cfg = Stage5RetrieverTrainingConfig(**json.loads(args.config.read_text()))
    cfg.graph_disk_cache = str(args.graph_cache.resolve())
    if args.smoke:
        cfg = replace(cfg, smoke_steps=args.smoke_steps, smoke_seconds=180.)
    cfg.validate()
    parent = args.parent_checkpoint.resolve()
    output = args.output.resolve()
    if output == parent.parent or output.is_relative_to(parent.parent) or parent.is_relative_to(output):
        raise ValueError("New Stage5 output must be disjoint from Stage4 parent before any writes")
    output.mkdir(parents=True, exist_ok=True)
    store = ObservedSpectrumStore(args.cache, verify_hashes=True)
    if sha256_file(args.raw_train) != store.manifest["raw_sha256"]:
        raise ValueError("Observed-only cache does not match the actual official training data")
    molecules, audit = audit_training_exclusions(args.metadata, args.cv_root,
        [args.fold], output, identity_cache_path=args.identity_cache)
    audit_path = output / "fold_training_audit.json"
    write_json(audit_path, audit)
    provenance = {"stage": 5, "training_audit_sha256": sha256_file(audit_path),
        "train_indices_sha256": audit["train_indices_sha256"],
        "metadata_sha256": audit["metadata_sha256"], "raw_train_sha256": store.manifest["raw_sha256"],
        "observed_cache_manifest_sha256": sha256_file(args.cache / "manifest.json"),
        "excluded_training_folds": [args.fold]}
    # The parent audit remains separately bound; its full original fold is not
    # confused with the Stage5 selected source subset.
    np_keys, membership = load_np_membership(args.candidate_db, (m.key for m in molecules))
    metadata = pl.read_parquet(args.metadata,
        columns=["row_id", "ingest_lib", "instrument_type", "is_clean"])
    selected, selection = build_stage5_pool(molecules, metadata.iter_rows(named=True),
        np_membership_keys=np_keys)
    selection.update(np_membership=membership, official_fold_audit_sha256=provenance["training_audit_sha256"],
        metadata_sha256=provenance["metadata_sha256"],
        data_origin="official_competition_train_only", original_fold_molecules=len(molecules))
    write_json(output / "stage5_pool_selection_audit.json", selection)
    diagnostics = load_fold_fingerprint_diagnostics(args.metadata,
        args.cv_root / f"fold_{args.fold}", identity_cache_path=args.identity_cache)[:args.diagnostic_molecules]
    state = output / ("smoke_training_state.pt" if args.smoke else "training_state.pt")
    result = train_stage5_retriever(selected, store, output, cfg, training_provenance=provenance,
        parent_checkpoint=parent, parent_report=args.parent_report or parent.with_name("training_report.json"),
        parent_audit=args.parent_audit or parent.with_name("fold_training_audit.json"),
        parent_source_root=args.parent_source_root, parent_state=args.parent_state,
        pool_selection_audit=selection, diagnostic_molecules=diagnostics,
        resume_path=state if args.auto_resume and state.is_file() else None)
    print(json.dumps({"fold": args.fold, "formal_training_completed": result["formal_training_completed"],
        "optimizer_steps": result["optimizer_steps"], "elapsed_seconds": result["elapsed_seconds"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
