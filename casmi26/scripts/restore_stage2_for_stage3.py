#!/usr/bin/env python3
"""Restore frozen Stage2 reference data/configs, optionally remeasure its baseline.

This is a data-plane command: it never commits, pushes, shuts down a computer,
trains a neural model or submits to Kaggle. Index restoration alone does not
establish that the historical0.20375135975135975 score was reproduced.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.pipeline.stage2 import configuration, collect_molecule_features, rank_feature_candidates
from src.pipeline.stage3 import evaluate_rankings, write_json
from src.pipeline.stage3_evaluation import load_query_groups, query_np_flags
from src.retrieval.index import prepare_library
from src.utils.artifacts import sha256_file

FROZEN_MRR = 0.20375135975135975
FROZEN_MOLECULES = 1250
FROZEN_QUERY_SPECTRA = 7414
FROZEN_INDEX_COUNTS = {"raw_rows": 2539608, "considered_raw_rows": 2539608,
                       "eligible_clean_rows": 2418827, "indexed_spectra": 2418827,
                       "indexed_peaks": 145467009}
FROZEN_INDEX_OPTIONS = {"top_k": 128, "intensity_floor": 1e-4, "max_rows": None,
                        "peak_storage_dtype": "float32", "mass_storage_dtype": "float64",
                        "entropy_log_base": "e",
                        "entropy_weighting": "S<3: p**(0.25+0.25*S), renormalized"}


def frozen_fold_configs(stage2_report):
    """Reconstruct run_stage2.tune.make_config without fitting or retuning."""
    report = json.loads(Path(stage2_report).read_text()) if isinstance(stage2_report, (str, Path)) else stage2_report
    if (report.get("status") != "STAGE2_LOCAL_CV_COMPLETED" or report.get("synthetic") is not False
            or report.get("smoke") is not False or report.get("molecules") != FROZEN_MOLECULES
            or report.get("query_spectra") != FROZEN_QUERY_SPECTRA):
        raise ValueError("Frozen full official Stage2 report is required")
    expected = report.get("ablations", {}).get("entropy_multi_analog", {}).get("overall", {})
    if expected.get("n_molecules") != FROZEN_MOLECULES or expected.get("mrr_at_25") != FROZEN_MRR:
        raise ValueError("Stage2 historical baseline differs from the frozen experiment")
    tuning = report.get("tuning", {})
    if set(tuning) != {str(fold) for fold in range(5)}:
        raise ValueError("Frozen Stage2 report must contain all five fold configurations")
    output = {}
    required = {"entropy", "loss", "cosine", "instrument", "adduct", "energy", "max_aggregation"}
    for fold in range(5):
        record = tuning[str(fold)]
        if (record.get("excluded_reporting_fold") != fold
                or record.get("outer_and_inner_reference_and_candidate_intersections") is not True
                or record.get("all_outer_validation_molecules_absent_from_tuning_references") is not True):
            raise ValueError("Frozen Stage2 fusion lacks reporting-fold isolation")
        params = record.get("params", {})
        if set(params) != required or any(not isinstance(params[name], (int, float))
                                           or not math.isfinite(params[name]) or params[name] < 0 for name in required):
            raise ValueError("Malformed frozen Stage2 tuning parameters")
        total = params["entropy"] + params["loss"] + params["cosine"]
        if total <= 0 or params["max_aggregation"] > 1:
            raise ValueError("Invalid frozen Stage2 spectral/aggregation weights")
        config = configuration()
        config["weights"].update(entropy=params["entropy"] / total,
            neutral_loss_entropy=params["loss"] / total, sqrt_cosine=params["cosine"] / total,
            instrument_match=params["instrument"], adduct_match=params["adduct"], energy_match=params["energy"],
            max_aggregation_weight=params["max_aggregation"], top3_aggregation_weight=0.)
        config["analog_weight"] = .7
        output[str(fold)] = config
    return output


def verify_frozen_inputs(stage1_manifest_path, cv_summary_path, stage2_report_path, *, root, raw_train, metadata, cv_root):
    """Verify all35 frozen files after relocation, before using raw row IDs."""
    from src.data.stage3_ready import EXPECTED_ARTIFACTS, _artifact_key
    stage1 = json.loads(Path(stage1_manifest_path).read_text())
    cv = json.loads(Path(cv_summary_path).read_text())
    report = json.loads(Path(stage2_report_path).read_text())
    frozen_fold_configs(report)
    if stage1.get("dataset_kind") != "official_download":
        raise ValueError("Stage1 artifact manifest must identify the official download")
    if (cv.get("all_required_checks_verified") is not True or cv.get("synthetic") is not False
            or cv.get("validation_pool_molecules") != FROZEN_MOLECULES
            or cv.get("input_rows") != FROZEN_INDEX_COUNTS["raw_rows"]
            or cv.get("eligible_clean_rows") != FROZEN_INDEX_COUNTS["eligible_clean_rows"]
            or {int(row["fold"]) for row in cv.get("folds", [])} != set(range(5))):
        raise ValueError("Frozen full Stage1 CV protocol is required")
    if sha256_file(Path(cv_summary_path)) != report.get("stage1_summary_sha256"):
        raise ValueError("Stage1 CV summary differs from the Stage2 scoring protocol")
    root, raw_train, metadata, cv_root = map(Path, (root, raw_train, metadata, cv_root))
    seen, verified = set(), []
    for entry in stage1["files"]:
        key = _artifact_key(entry["path"], stage1["storage_root"])
        if key in seen or key not in EXPECTED_ARTIFACTS:
            raise ValueError("Unexpected or duplicate frozen Stage1 artifact")
        seen.add(key)
        if key.startswith("raw/"):
            actual = raw_train.parent / Path(key).name
        elif key == "processed/clean_train_meta.parquet":
            actual = metadata
        elif key.startswith("cv_splits/"):
            actual = cv_root / key.removeprefix("cv_splits/")
        else:
            actual = root / key
        actual_sha = sha256_file(actual)
        if actual.stat().st_size != entry["size_bytes"] or actual_sha != entry["sha256"]:
            raise ValueError("Frozen Stage1 artifact mismatch: " + key)
        verified.append({"artifact": key, "sha256": actual_sha, "size_bytes": actual.stat().st_size})
    if seen != EXPECTED_ARTIFACTS:
        raise ValueError("All35 frozen Stage1 artifacts are required")
    # An overridden raw filename must also be exactly the frozen train input.
    expected_raw = next(row for row in verified if row["artifact"] == "raw/train.parquet")
    if sha256_file(raw_train) != expected_raw["sha256"]:
        raise ValueError("Explicit raw training file differs from frozen train.parquet")
    return {"verified_files": len(verified), "all_frozen_files_verified": True,
            "stage1_manifest_sha256": sha256_file(Path(stage1_manifest_path)),
            "cv_summary_sha256": sha256_file(Path(cv_summary_path)), "files": verified}


def restore_reference_index(raw_train, metadata, index_dir, frozen_reference, *, batch_size=8192):
    """Rebuild using the existing Stage2 builder, then compare every payload.

    A relocated manifest has different paths/timestamps and a different hash.
    The eight actual array/metadata payloads and counts must still match exactly.
    """
    manifest = prepare_library(raw_train, metadata, index_dir, top_k=128,
                               intensity_floor=1e-4, batch_size=batch_size, max_rows=None)
    if manifest.get("options") != FROZEN_INDEX_OPTIONS:
        raise ValueError("Restored reference index options differ from Stage2")
    if manifest.get("counts") != frozen_reference["counts"]:
        raise ValueError("Restored reference index counts differ from the frozen index")
    expected = {row["name"]: row for row in frozen_reference["files"]}
    actual = {row["name"]: row for row in manifest["files"]}
    if len(expected) != 8 or set(actual) != set(expected):
        raise ValueError("Frozen reference index requires the same eight payload files")
    for name, entry in expected.items():
        path = Path(index_dir) / name
        if (path.stat().st_size != entry["size_bytes"] or sha256_file(path) != entry["sha256"]
                or actual[name]["sha256"] != entry["sha256"]):
            raise ValueError("Restored reference payload differs from frozen Stage2: " + name)
    return manifest


def verify_baseline(raw_train, metadata, cv_root, index_dir, configs, stage2_report, output):
    """Fresh1250-query Stage2 predictions; no NN checkpoint or new truth oracle."""
    import polars as pl
    from src.retrieval.spectral_library import SpectrumLibrary
    cv_root, output = Path(cv_root), Path(output)
    source = json.loads(Path(stage2_report).read_text())
    library = SpectrumLibrary(index_dir)
    query_manifests, truth_by_fold = [], {}
    for fold in range(5):
        folder = cv_root / f"fold_{fold}"
        query_manifests.append(pl.read_parquet(folder / "query_indices.parquet"))
        truth_by_fold[fold] = pl.read_parquet(folder / "ground_truth.parquet").to_dicts()
    combined = pl.concat(query_manifests, how="vertical_relaxed")
    if combined.height != FROZEN_QUERY_SPECTRA:
        raise ValueError("Frozen baseline requires exactly7414 observed query rows")
    spectra = load_query_groups(raw_train, combined)
    natural = query_np_flags(metadata, combined)
    records, started = [], time.monotonic()
    for fold in range(5):
        folder = cv_root / f"fold_{fold}"
        allowed = library.prepare_reference_mask(pl.read_parquet(folder / "reference_indices.parquet")["row_id"].to_numpy())
        candidates = set(pl.read_parquet(folder / "candidate_structures.parquet")["tautomer_inchikey14"].to_list())
        config = configs[str(fold)]
        for ordinal, truth in enumerate(truth_by_fold[fold], 1):
            molecule_id = truth["molecule_id"]
            features = collect_molecule_features(spectra[molecule_id], library, allowed,
                candidate_keys=candidates, config=config, enable_analog=True)
            ranked = rank_feature_candidates(features, config=config, variant="entropy_multi_analog")
            records.append({"fold": fold, "molecule_id": molecule_id,
                "novelty_class": int(truth["novelty_class"]), "truth_smiles": truth["normalized_smiles"],
                "is_natural_product_example": natural[molecule_id],
                "predictions": [row["smiles"] for row in ranked]})
            if ordinal % 25 == 0 or ordinal == len(truth_by_fold[fold]):
                print(f"Frozen Stage2 baseline: fold{fold} {ordinal}/{len(truth_by_fold[fold])}", flush=True)
    measured = evaluate_rankings(records, expected_molecules=FROZEN_MOLECULES)
    expected = source["ablations"]["entropy_multi_analog"]["overall"]["mrr_at_25"]
    actual = measured["overall"]["mrr_at_25"]
    reproduced = abs(actual - expected) < 1e-12
    report = {"status": "STAGE2_BASELINE_REPRODUCED" if reproduced else "STAGE2_BASELINE_MISMATCH",
              "baseline_verified": reproduced, "expected_mrr_at_25": expected,
              "measured_mrr_at_25": actual, "absolute_difference": abs(actual - expected),
              "elapsed_seconds": time.monotonic() - started, "metrics": measured,
              "index_manifest_sha256": sha256_file(Path(index_dir) / "manifest.json"),
              "historical_report_sha256": sha256_file(Path(stage2_report)),
              "prediction_policy": "Unmodified frozen Stage2 allowed reference/candidate masks; independent analog products remain predictions and are never screened by the truth blacklist.",
              "neural_checkpoint_used": False}
    write_json(output, report)
    if not reproduced:
        raise RuntimeError("Measured Stage2 MRR differs from frozen0.20375135975135975; see baseline verification report")
    return report


def restore(args):
    started = time.monotonic()
    root = args.root.resolve()
    raw = args.raw_train or root / "raw/train.parquet"
    metadata = args.metadata or root / "processed/clean_train_meta.parquet"
    cv_root = args.cv_root or root / "cv_splits"
    output = args.output_root or root / "stage2"
    output.mkdir(parents=True, exist_ok=True)
    # Publish an honest initial status so a later failure cannot inherit an old
    # successful verification from the same output directory.
    report_path = output / "stage2_restore_report.json"
    write_json(report_path, {"status": "STAGE2_RESTORATION_RUNNING", "baseline_verified": False})
    source = json.loads(args.stage2_report.read_text())
    configs = frozen_fold_configs(source)
    inputs = verify_frozen_inputs(args.stage1_manifest, args.cv_summary, args.stage2_report,
        root=root, raw_train=raw, metadata=metadata, cv_root=cv_root)
    frozen_reference = json.loads(args.stage2_manifest.read_text())["reference_index"]
    if frozen_reference.get("counts") != FROZEN_INDEX_COUNTS:
        raise ValueError("Historical reference index is not the frozen full Stage2 index")
    write_json(output / "fold_configs.json", configs)
    index = restore_reference_index(raw, metadata, output / "index", frozen_reference, batch_size=args.batch_size)
    report = {"status": "STAGE2_ASSETS_RESTORED", "baseline_verified": False,
              "full_frozen_inputs_verified": True, "frozen_inputs": inputs,
              "index_payloads_identical_to_historical": True, "index_counts": index["counts"],
              "index_manifest_sha256": sha256_file(output / "index/manifest.json"),
              "historical_index_manifest_sha256": frozen_reference["manifest_sha256"],
              "manifest_hash_note": "Paths/timestamp change after relocation; all eight payload hashes match the frozen index.",
              "fold_configs_sha256": sha256_file(output / "fold_configs.json"),
              "historical_report_sha256": sha256_file(args.stage2_report),
              "restoration_elapsed_seconds": time.monotonic() - started}
    write_json(report_path, report)
    if args.verify_baseline:
        baseline = verify_baseline(raw, metadata, cv_root, output / "index", configs,
                                   args.stage2_report, output / "stage2_baseline_verification.json")
        report.update(status="STAGE2_BASELINE_REPRODUCED", baseline_verified=True,
                      measured_mrr_at_25=baseline["measured_mrr_at_25"],
                      baseline_report_sha256=sha256_file(output / "stage2_baseline_verification.json"))
        write_json(report_path, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--raw-train", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--cv-root", type=Path)
    parser.add_argument("--stage1-manifest", type=Path, default=PROJECT / "artifacts_manifest.json")
    parser.add_argument("--cv-summary", type=Path, default=PROJECT / "experiments/cv_protocol_summary.json")
    parser.add_argument("--stage2-report", type=Path, default=PROJECT / "reports/stage2-20261204-full/stage2_cv_results.json")
    parser.add_argument("--stage2-manifest", type=Path, default=PROJECT / "stage2_artifacts_manifest.json")
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--verify-baseline", action="store_true")
    args = parser.parse_args(argv)
    report = restore(args)
    print(json.dumps({"status": report["status"], "baseline_verified": report["baseline_verified"],
                      "index_counts": report["index_counts"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
