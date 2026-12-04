#!/usr/bin/env python3
"""Run the real-data Stage 1 pipeline; smoke runs are explicitly marked as such."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import rdBase

from src.chemistry.mol_utils import normalize_unique_molecules
from src.chemistry.ppm_audit import audit_precursor_ppm
from src.data.parquet import inspect_parquet, validate_schema, write_clean_train_meta
from src.data.audit import run_eda
from src.evaluation.cv import CVConfig, build_cv_splits
from src.evaluation.metrics import compute_mrr_at_25
from src.utils.artifacts import write_artifact_manifest
from src.utils.runtime import is_autodl_gpu_host, kaggle_environment, run_guarded, sync_git


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")


def subset_parquet(source, target, rows):
    file = pq.ParquetFile(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    with pq.ParquetWriter(target, file.schema_arrow, compression="zstd") as writer:
        remaining = rows
        for batch in file.iter_batches(batch_size=min(rows, 65536)):
            batch = batch.slice(0, remaining)
            writer.write_batch(batch)
            remaining -= batch.num_rows
            if remaining <= 0:
                break


def mapping_audit(train_path, mapping_path):
    pairs = (pl.scan_parquet(train_path).select("normalized_smiles", "inchikey14")
             .unique().collect())
    mapping = pl.read_parquet(mapping_path)
    joined = pairs.join(mapping.select("normalized_smiles", "tautomer_inchikey14"),
                        on="normalized_smiles", how="left")
    comparable = joined.filter(pl.col("inchikey14").is_not_null()
                               & pl.col("tautomer_inchikey14").is_not_null())
    changed = comparable.filter(pl.col("inchikey14") != pl.col("tautomer_inchikey14"))
    return {
        "unique_smiles": mapping.height,
        "normalization_status_counts": mapping.group_by("normalization_status").len().to_dicts(),
        "enumeration_status_counts": mapping.group_by("enumeration_status").len().to_dicts(),
        "shipped_key_comparable_unique_smiles": comparable["normalized_smiles"].n_unique(),
        "shipped_key_changed_unique_smiles": changed["normalized_smiles"].n_unique(),
        "shipped_key_changed_fraction": (changed["normalized_smiles"].n_unique()
                                          / comparable["normalized_smiles"].n_unique())
                                         if comparable.height else None,
        "denominator": "Unique normalized_smiles with nonnull shipped and recomputed keys",
        "prompt_1_82_percent_claim": "not assumed; measure from this exact input version",
    }


def run(args):
    started = time.monotonic()
    def progress(stage):
        print(f"Stage 1 [{time.monotonic() - started:.1f}s]: {stage}", flush=True)

    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError(f"Official metric requires RDKit 2026.03.3; found {rdBase.rdkitVersion}")
    config = json.loads(args.config.read_text())
    if is_autodl_gpu_host() and not args.smoke_test:
        smoke = copy.copy(args)
        smoke.smoke_test = True
        run(smoke)
    raw = args.raw_dir
    required = [raw / name for name in ("train.parquet", "test.parquet", "sample_submission.csv")]
    if args.download and any(not path.exists() for path in required):
        raw.mkdir(parents=True, exist_ok=True)
        auth_dir = PROJECT / ".runtime" / "kaggle"
        auth_dir.mkdir(parents=True, exist_ok=True)
        env = kaggle_environment(auth_dir)
        subprocess.run([str(Path(sys.executable).with_name("kaggle")), "competitions", "download", "-c",
                        "enveda-CASMI26-molecule-id-mass-spectra", "-p", str(raw)],
                       check=True, env=env)
        import zipfile
        for archive in raw.glob("*.zip"):
            with zipfile.ZipFile(archive) as source:
                # Downloaded archives may not escape the selected raw directory.
                for item in source.infolist():
                    dest = (raw / item.filename).resolve()
                    if not dest.is_relative_to(raw.resolve()):
                        raise ValueError("Unsafe archive path")
                source.extractall(raw)
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Official inputs unavailable: " + ", ".join(missing))

    args.storage_root.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or datetime.now(timezone.utc).strftime("stage1-%Y%m%dT%H%M%SZ")
    if args.smoke_test:
        run_id += "-smoke"
    kind = "synthetic_fixture" if args.synthetic_fixture else "official_download"
    if args.smoke_test:
        kind += "_1000_row_smoke"
    report_dir = PROJECT / "reports" / run_id
    report_dir.mkdir(parents=True, exist_ok=True)
    inputs = {path.name: inspect_parquet(path) for path in required[:2]}
    for name, mode in (("train.parquet", "train"), ("test.parquet", "test")):
        inputs[name]["schema_validation"] = validate_schema(raw / name, mode)
    submission = pl.read_csv(raw / "sample_submission.csv")
    if set(submission.columns) != {"molecule_id", "smiles"}:
        raise ValueError("Sample submission columns must be molecule_id,smiles")
    if submission.is_empty() or submission["molecule_id"].n_unique() != submission.height:
        raise ValueError("Sample submission has empty or duplicated IDs")
    test_ids = set(pl.read_parquet(raw / "test.parquet", columns=["molecule_id"])["molecule_id"])
    if test_ids != set(submission["molecule_id"]):
        raise ValueError("Sample submission coverage differs from visible test IDs")
    inputs["sample_submission.csv"] = {"rows": submission.height, "columns": submission.columns}
    write_json(report_dir / "input_schema.json", inputs)
    progress("input schemas and submission coverage verified")
    train = raw / "train.parquet"
    if args.smoke_test:
        train = args.storage_root / "smoke" / run_id / "train.parquet"
        subset_parquet(raw / "train.parquet", train, 1000)
        if not getattr(args, "control_plane_managed", False):
            sync_git(PROJECT.parent, "Stage 1 smoke preflight", dry_run=True)

    run_storage = args.storage_root / (Path("smoke") / run_id if args.smoke_test else Path("."))
    processed = run_storage / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    mapping_path = processed / "unique_molecules.parquet"
    progress("normalizing unique molecules")
    normalize_unique_molecules(train, mapping_path, workers=args.workers,
                               timeout_seconds=config["normalization_timeout_seconds"])
    molecule_audit = mapping_audit(train, mapping_path)
    write_json(report_dir / "molecule_normalization_audit.json", molecule_audit)
    progress("molecule normalization complete")
    sane = pl.read_parquet(mapping_path).filter(pl.col("normalization_status") == "ok").head(10)
    if sane.is_empty():
        raise ValueError("No valid molecules available for metric smoke validation")
    truth = [{"molecule_id": f"sanity-{i}", "smiles": row["normalized_smiles"]}
             for i, row in enumerate(sane.iter_rows(named=True))]
    sanity_result = compute_mrr_at_25(truth, truth)
    if sanity_result["mrr_at_25"] != 1.0:
        raise AssertionError("Self-match metric sanity validation failed")
    write_json(report_dir / "metric_self_match_sanity.json", {
        "purpose": "Internal evaluator self-match sanity only; not a CV or leaderboard score",
        "n_molecules": len(truth), "passed": True,
    })
    meta_path = processed / "clean_train_meta.parquet"
    progress("building clean metadata")
    meta_stats = write_clean_train_meta(
        train, mapping_path, meta_path,
        batch_size=min(config["batch_size"], 8192),
        max_abs_ppm=config["max_abs_precursor_error_ppm"],
        relative_intensity_floor=config["intensity_floor"], top_k=config["top_k"],
    )
    write_json(report_dir / "clean_train_metadata.json", meta_stats)
    progress("clean metadata complete; checking adduct ppm")
    ppm_stats = audit_precursor_ppm(meta_path, report_dir / "adduct_ppm_crosscheck.json")
    progress("adduct ppm audit complete; scanning full EDA")
    eda = run_eda(train, raw / "test.parquet", mapping_path, report_dir,
                  batch_size=config["batch_size"],
                  sample_spectra_per_library=config["sample_spectra_per_library"],
                  seed=config["seed"])
    progress("full EDA complete; building five-fold CV")
    if args.synthetic_fixture or args.smoke_test:
        eda_report = report_dir / "stage1_eda_report.md"
        banner = (f"> **Dataset kind: {kind}. This is an integration/smoke report, "
                  "not a full competition-data EDA or validation score.**\n\n")
        eda_report.write_text(banner + eda_report.read_text())
    cv_summary_path = (report_dir / "cv_protocol_summary.json" if args.smoke_test
                       else PROJECT / "experiments" / "cv_protocol_summary.json")
    cv_config = CVConfig(**{key: config[key] for key in (
        "n_folds", "seed", "enveda_sample_size", "mass_min", "mass_max", "max_query_spectra",
        "class_fractions")})
    try:
        cv = build_cv_splits(pl.read_parquet(meta_path), run_storage / "cv_splits",
                             cv_summary_path, config=cv_config)
    except ValueError as error:
        # A 1,000-row file prefix need not contain five distinct timsTOF molecules.
        # Do not make full-data processing depend on that accidental file order.
        insufficient_pool = ("fewer than" in str(error) and "folds" in str(error))
        if not args.smoke_test or not insufficient_pool:
            raise
        cv = {"status": "not_evaluated_insufficient_smoke_pool", "reason": str(error),
              "note": "Full-data CV remains mandatory; separate synthetic integration tests cover the five-fold protocol."}
    cv["dataset_kind"] = kind
    cv["synthetic"] = args.synthetic_fixture
    write_json(cv_summary_path, cv)
    if not args.smoke_test and not cv.get("all_required_checks_verified"):
        raise AssertionError("Full Stage 1 requires all five-fold checks to pass")
    progress("CV verified; hashing artifact inventory")
    artifact_paths = list(processed.glob("*.parquet")) + list((run_storage / "cv_splits").rglob("*.parquet"))
    artifact_paths += [train, raw / "test.parquet", raw / "sample_submission.csv"]
    manifest_path = (report_dir / "artifacts_manifest.json" if args.smoke_test
                     else PROJECT / "artifacts_manifest.json")
    manifest = write_artifact_manifest(artifact_paths, manifest_path,
                                       storage_root=args.storage_root, run_id=run_id, dataset_kind=kind)
    result = {
        "status": "smoke_passed" if args.smoke_test else "STAGE1_COMPLETED",
        "run_id": run_id, "dataset_kind": kind, "synthetic": args.synthetic_fixture,
        "full_official_eda_completed": not args.smoke_test and not args.synthetic_fixture,
        "rdkit_version": rdBase.rdkitVersion, "molecule_audit": molecule_audit,
        "clean_metadata": meta_stats, "cv": cv, "adduct_ppm_crosscheck": ppm_stats,
        "artifact_count": len(manifest["files"]), "report_dir": str(report_dir),
        "storage_root": str(args.storage_root), "cv_scores": None,
        "elapsed_seconds": time.monotonic() - started,
        "notes": "No trained model or leaderboard performance is claimed by Stage 1.",
    }
    write_json(PROJECT / "experiments" / f"{run_id}.json", result)
    if not args.smoke_test:
        (PROJECT / "reports" / "stage1_eda_report.md").write_text(
            (report_dir / "stage1_eda_report.md").read_text()
            + f"\n本次运行：`{run_id}`，数据来源：`{kind}`。\n\n"
            f"[完整产物目录]({run_id}/stage1_eda_report.md)；"
            f"[规范化审计]({run_id}/molecule_normalization_audit.json)；"
            f"[ppm 核验]({run_id}/adduct_ppm_crosscheck.json)。\n")
        if not args.synthetic_fixture:
            (PROJECT / "STATUS.md").write_text(
                f"# Stage 1 completed on supplied competition files\n\n"
                f"Status: **STAGE1_COMPLETED**.\n\n"
                f"Run: `{run_id}`. RDKit: `{rdBase.rdkitVersion}`.\n\n"
                f"Input file provenance and hashes: [artifacts_manifest.json](artifacts_manifest.json).\n\n"
                f"Reports: [reports/{run_id}/stage1_eda_report.md](reports/{run_id}/stage1_eda_report.md).\n\n"
                f"Mapping: `{mapping_path.resolve()}`.\n\nClean metadata: `{meta_path.resolve()}`.\n\n"
                f"CV indices: `{(run_storage / 'cv_splits').resolve()}`; schema/counts/assertions: "
                "[experiments/cv_protocol_summary.json](experiments/cv_protocol_summary.json).\n\n"
                f"All required split checks verified: `{cv['all_required_checks_verified']}`.\n\n"
                "Stage 2 must keep labels out of query inputs and reapply each fold's Class 3 blocklist to external candidates. "
                "No model was trained; best genuine CV score remains unavailable. "
                "See README.md and docs/metric_compatibility.md for callable interfaces.\n")
    print(json.dumps({"status": result["status"], "run_id": run_id, "report_dir": str(report_dir)}, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_root = Path("/root/autodl-tmp/casmi26") if os.path.isdir("/root/autodl-tmp") else Path("/workspace/casmi26-artifacts")
    parser.add_argument("--storage-root", type=Path, default=default_root)
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--config", type=Path, default=PROJECT / "configs/stage1.json")
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--run-id")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--synthetic-fixture", action="store_true", help="Explicitly label synthetic integration data")
    parser.add_argument("--sync-git", action="store_true")
    parser.add_argument("--autodl-shutdown", action="store_true")
    parser.add_argument("--control-plane-managed", action="store_true",
                        help="Run computation only; the external controller owns Git, archival, and shutdown")
    args = parser.parse_args()
    if args.control_plane_managed and (args.sync_git or args.autodl_shutdown):
        parser.error("--control-plane-managed cannot be combined with --sync-git or --autodl-shutdown")
    args.storage_root = args.storage_root.resolve()
    args.raw_dir = (args.raw_dir or args.storage_root / "raw").resolve()
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.synthetic_fixture and not args.smoke_test:
        parser.error("--synthetic-fixture requires --smoke-test to protect official output files")
    if args.control_plane_managed:
        # The control-plane run_autodl_job wrapper archives results and shuts down
        # the selected remote in its finally block. Never push or stop it here.
        return run(args)
    return run_guarded(lambda: run(args), repo_root=PROJECT.parent,
                error_log=PROJECT / "logs/stage1_error.log", sync=args.sync_git,
                autodl_shutdown=args.autodl_shutdown)


if __name__ == "__main__":
    main()
