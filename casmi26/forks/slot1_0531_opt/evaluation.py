"""Explicit exploratory NP replay for the isolated 0.531 fork.

Preparation recovers the original Stage5 molecular folds and original query
row sets before selecting a smaller observed-spectrum view.  The public
baseline has known/unknown training exposure, so this is never labelled an
unbiased or fully leak-free evaluation.  No API, submission, or remote action
occurs here.  Truth files and reference-denial keys are private outputs.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import time


HERE = Path(__file__).resolve().parent
FORMAL_MANIFEST_SHA256 = "6c48fc79ba12144c9b078ff8b26a4a46ac9cab95138d80ace38045a12e4ffea1"
ORIGINAL_CV_CONTRACT_SHA256 = "8928f0672fbb809b488e75900711666cac272a2f4a6882512c167d19f3e669f3"
OBSERVED_COLUMNS = ("molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities",
    "base_peak_intensity", "adduct", "ionization_mode", "instrument_type", "precursor_mz",
    "collision_energy_ev", "collision_energy_orig", "collision_energy_orig_units")


def source_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def reconstruction_module():
    return source_module("_stage6b_original_fold_reconstruction", HERE / "fold_reconstruction.py")


def _private_json(path, value):
    path = Path(path)
    with path.open("x", encoding="utf8") as stream:
        os.chmod(path, 0o600)
        json.dump(value, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


def read_original_query_observations(train_path, wanted_rows):
    """Stream observed acquisition fields plus source annotation for selection only."""
    import pyarrow.parquet as pq
    import pyarrow as pa
    import pyarrow.compute as pc
    import numpy as np
    reader = pq.ParquetFile(train_path)
    names = reader.schema_arrow.names
    columns = [k for k in (*OBSERVED_COLUMNS, "ingest_lib") if k in names]
    required = {"ingest_lib", "instrument_type", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"}
    if not required <= set(columns):
        raise ValueError("Original train acquisition fields are missing")
    wanted = pa.array(sorted(wanted_rows), type=pa.int64())
    result, offset = {}, 0
    for batch in reader.iter_batches(columns=columns, batch_size=8192):
        row_ids = pa.array(np.arange(offset, offset + len(batch), dtype=np.int64))
        mask = pc.is_in(row_ids, value_set=wanted)
        kept = pc.filter(row_ids, mask).to_pylist()
        for row_id, source in zip(kept, batch.filter(mask).to_pylist()):
            source.pop("molecule_id", None)
            result[row_id] = source
        offset += len(batch)
    if set(result) != set(wanted_rows):
        raise ValueError("Original query rows are absent from exact official train bytes")
    return result


def subsample_query_rows(cases, *, target_mean=3.03, seed=20261208):
    """Deterministic subset only: no spectrum replacement or target information."""
    if not cases or not math.isfinite(target_mean) or not 1 <= target_mean <= 16:
        raise ValueError("A nonempty population and a finite 1..16 target are required")
    rows = [dict(row) for row in cases]
    if len({r["molecule_id"] for r in rows}) != len(rows):
        raise ValueError("Molecular resampling cannot duplicate a query")
    for row in rows:
        if not 1 <= len(row["row_ids"]) <= 16 or len(set(row["row_ids"])) != len(row["row_ids"]):
            raise ValueError("Subsampling requires 1..16 distinct original query rows")
    capacities = {r["molecule_id"]: len(r["row_ids"]) for r in rows}
    selected_counts = {mid: min(3, cap) for mid, cap in capacities.items()}
    budget = min(round(target_mean * len(rows)), sum(capacities.values()))
    order = sorted(capacities, key=lambda mid: hashlib.sha256(f"{seed}:{mid}".encode()).digest())
    while sum(selected_counts.values()) > budget:
        changed = False
        for mid in order:
            if sum(selected_counts.values()) <= budget:
                break
            if selected_counts[mid] > 1:
                selected_counts[mid] -= 1; changed = True
        if not changed:
            raise ValueError("Requested subsample budget is below one spectrum per molecule")
    while sum(selected_counts.values()) < budget:
        changed = False
        for mid in order:
            if sum(selected_counts.values()) >= budget:
                break
            if selected_counts[mid] < capacities[mid]:
                selected_counts[mid] += 1; changed = True
        if not changed:
            break
    for row in rows:
        # Original order already round-robins polarity/adduct/energy strata.
        row["row_ids"] = row["row_ids"][:selected_counts[row["molecule_id"]]]
    counts = [len(r["row_ids"]) for r in rows]
    return rows, {"protocol": "fixed_budget_prefix_of_original_acquisition_diverse_query_rows_v1",
        "seed": seed, "molecules": len(rows), "target_mean_spectra": target_mean,
        "actual_spectra": sum(counts), "actual_mean_spectra": sum(counts) / len(counts),
        "actual_count_histogram": {str(k): v for k, v in sorted(Counter(counts).items())},
        "all_observations_from_original_audited_query_rows": True,
        "replacement_sampling_used": False,
        "matches_entire_hidden_spectrum_count_distribution_claimed": False}


def write_masked_reference_train(train_path, output_path, *, denied_keys, witness, identity):
    """Remove every held-out identity, all libraries/replicates, preserving schema.

    The exact-byte-bound inherited row mapping is used for known clean rows;
    literal official identity is computed for any unmapped original row.  This
    is a reference view only.  Existing neural training exposure is unchanged.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    reader = pq.ParquetFile(train_path)
    if "normalized_smiles" not in reader.schema_arrow.names:
        raise ValueError("Raw reference identity cannot be checked")
    offset = removed = fallback_identities = 0
    writer = pq.ParquetWriter(output_path, reader.schema_arrow, compression="zstd")
    os.chmod(output_path, 0o600)
    try:
        for batch in reader.iter_batches(batch_size=8192):
            smiles = batch.column(batch.schema.get_field_index("normalized_smiles")).to_pylist()
            keep = []
            for i, value in enumerate(smiles):
                key = witness.row_keys.get(offset + i)
                if key is None:
                    key = identity(value); fallback_identities += 1
                allowed = key not in denied_keys
                keep.append(allowed); removed += not allowed
            writer.write_batch(batch.filter(pa.array(keep, type=pa.bool_())))
            offset += len(batch)
    finally:
        writer.close()
    return {"original_rows": offset, "kept_rows": offset - removed, "removed_rows": removed,
        "identity_denials": len(denied_keys), "unmapped_rows_literal_identity_checked": fallback_identities,
        "all_original_libraries_and_replicates_masked": True,
        "external_reference_inputs_also_masked_here": False,
        "precomputed_baseline_library_caches_must_be_rebuilt_or_identity_filtered": True}


def prepare_validation_view(bundle_root, train_path, contract_path, output_dir, *,
        manifest_sha256=FORMAL_MANIFEST_SHA256, contract_sha256=ORIGINAL_CV_CONTRACT_SHA256,
        target_mean=3.03, seed=20261208):
    """Create actual 250-NP replay inputs; heavy work starts only on this call."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    started = time.monotonic()
    f = reconstruction_module()
    bundle_root, train_path, contract_path, output_dir = map(Path, (bundle_root, train_path, contract_path, output_dir))
    f.require(f.sha_file(contract_path) == contract_sha256, "original_cv_contract_bytes_changed")
    f.require(not output_dir.exists(), "preserve_existing_validation_view_no_implicit_overwrite")
    output_dir.mkdir(mode=0o700, parents=True)
    contract = json.loads(contract_path.read_text())
    manifest = json.loads((bundle_root / "stage5_bundle_manifest.json").read_text())
    files = {r["path"]: r for r in manifest["files"]}
    identity_source = f.checked_asset(bundle_root, "src/chemistry/official_identity.py", files)
    spectra_source = f.checked_asset(bundle_root, "src/data/spectra.py", files)
    identity_module = source_module("_stage6b_exact_official_identity", identity_source)
    identity_module.assert_rdkit_version()
    spectrum_module = source_module("_stage6b_original_exact_spectrum_fingerprint", spectra_source)
    witness = f.load_bundle_membership(bundle_root, manifest_sha256=manifest_sha256)
    actual_raw_sha = f.sha_file(train_path)
    cases, fold_receipt = f.reconstruct_original_folds(witness,
        f.iter_official_train_metadata(train_path, witness.domain_rows), contract,
        identity=identity_module.canonicalize_smiles_to_ik14, actual_raw_sha256=actual_raw_sha)
    observations = read_original_query_observations(train_path, {row_id for c in cases for row_id in c["row_ids"]})
    cases, row_receipt = f.recover_original_query_rowsets(cases, observations, contract,
        fingerprint=spectrum_module.spectrum_fingerprint)
    for fold in range(5):
        for index, case in enumerate(c for c in cases if c["fold"] == fold):
            case["molecule_id"] = f"stage6b_np{fold}_{index:05d}"
    np_cases = [c for c in cases if c["natural_product"]]
    f.require(len(np_cases) == 250 and len({c["truth_key"] for c in np_cases}) == 250,
              "complete_original_unique_np250_population_required")
    chosen, selection_receipt = subsample_query_rows(np_cases, target_mean=target_mean, seed=seed)
    requests, tests, truths = [], [], []
    for case in chosen:
        observed = []
        for row_id in case["row_ids"]:
            row = {k: v for k, v in observations[row_id].items() if k in OBSERVED_COLUMNS and k != "molecule_id"}
            row["molecule_id"] = case["molecule_id"]
            observed.append(row); tests.append(row)
        modes = {str(row.get("ionization_mode", "")).lower() for row in observed}
        has_negative = any("neg" in mode or mode == "-" for mode in modes)
        has_positive = any("pos" in mode or mode == "+" for mode in modes)
        requests.append({"molecule_id": case["molecule_id"], "fold": case["fold"], "spectra": observed})
        truths.append({"molecule_id": case["molecule_id"], "fold": case["fold"], "truth_key": case["truth_key"],
            "np_eligible": True, "has_negative": has_negative, "has_positive": has_positive})
    original_schema = pq.ParquetFile(train_path).schema_arrow
    observed_fields = [pa.field("molecule_id", pa.string())] + [original_schema.field(k) for k in OBSERVED_COLUMNS
        if k != "molecule_id" and k in original_schema.names]
    test_path = output_dir / "test.parquet"
    pq.write_table(pa.Table.from_pylist(tests, schema=pa.schema(observed_fields)), test_path, compression="zstd")
    os.chmod(test_path, 0o600)
    pq.write_table(pa.Table.from_pylist(truths), output_dir / "private_truth.parquet", compression="zstd")
    os.chmod(output_dir / "private_truth.parquet", 0o600)
    with (output_dir / "sample_submission.csv").open("x", newline="") as stream:
        os.chmod(output_dir / "sample_submission.csv", 0o600)
        writer = csv.DictWriter(stream, fieldnames=["molecule_id", "smiles"]); writer.writeheader()
        writer.writerows({"molecule_id": row["molecule_id"], "smiles": "CCO"} for row in chosen)
    _private_json(output_dir / "private_adapter_requests.json", requests)
    denials = {c["truth_key"] for c in np_cases}
    _private_json(output_dir / "reference_identity_denials.json", {"format": "stage6b-evaluation-reference-denials-v1",
        "keys": sorted(denials), "evaluation_mask_only_not_model_query_feature": True})
    reference_receipt = write_masked_reference_train(train_path, output_dir / "train.parquet", denied_keys=denials,
        witness=witness, identity=identity_module.canonicalize_smiles_to_ik14)
    summary = {"format": "casmi26-stage6b-exploratory-np250-input-view-v1", "status": "NP250_VALIDATION_VIEW_PREPARED",
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": time.monotonic() - started,
        "formal_manifest_sha256": manifest_sha256, "cv_contract_sha256": contract_sha256,
        "original_molecular_folds": fold_receipt, "original_query_rows": row_receipt,
        "spectrum_selection": selection_receipt, "reference_train": reference_receipt,
        "query_input_contains_labels": False, "truth_stored_separately": True,
        "stage5_cv_model_scope": "reporting-fold NN and CF only; no other-fold model ensemble",
        "baseline_training_exposure": "known X1Full exposure and unknown other checkpoint/ranker exposure; not undone by reference masks",
        "fully_leak_free_or_unbiased_pipeline_claimed": False,
        "np_class_views_generated_here": False,
        "reference_policy_intended": "NP_CLASS_2_STYLE_EXPLORATORY; candidate structures retained, all validation identities denied in references",
        "candidate_generation_and_all_external_reference_masks_must_be_proved_by_pipeline_runner": True,
        "prepared_files": {name: {"size_bytes": (output_dir / name).stat().st_size,
            "sha256": f.sha_file(output_dir / name)} for name in ("test.parquet", "train.parquet", "sample_submission.csv",
            "private_truth.parquet", "private_adapter_requests.json", "reference_identity_denials.json")}}
    _private_json(output_dir / "actualselectionaudit.json", summary)
    return summary


def paired_metrics(baseline, proposed, truth, *, identity, bootstrap=2000, seed=20261208):
    """Cheap cached-score comparison; retain misses and report measured changes."""
    ids = set(truth)
    if not ids or set(baseline) != ids or set(proposed) != ids:
        raise ValueError("Paired evaluation requires identical complete actual query sets")
    if type(bootstrap) is not int or bootstrap < 1:
        raise ValueError("A positive bootstrap replicate count is required")
    paired = []
    for mid in sorted(ids):
        truth_key = truth[mid]["truth_key"]
        records = []
        for predictions in (baseline, proposed):
            candidates = predictions[mid]
            if not isinstance(candidates, (list, tuple)) or not 1 <= len(candidates) <= 25:
                raise ValueError("Every paired output requires one to twenty-five candidates")
            keys = [identity(smiles) for smiles in candidates]
            if not all(keys) or len(set(keys)) != len(keys):
                raise ValueError("Invalid or repeated official candidate identity")
            rank = keys.index(truth_key) + 1 if truth_key in keys else None
            records.append({"keys": keys, "rank": rank, "rr": 1 / rank if rank else 0.0})
        paired.append({"fold": truth[mid]["fold"], "has_negative": bool(truth[mid].get("has_negative")),
            "forward_available": truth[mid].get("forward_available"),
            "baseline": records[0], "proposed": records[1],
            "delta": records[1]["rr"] - records[0]["rr"],
            "rank1_changed": records[0]["keys"][0] != records[1]["keys"][0],
            "ranking_changed": records[0]["keys"] != records[1]["keys"]})

    def summary(rows):
        if not rows:
            return {"molecules": 0, "mean_paired_rr_delta": None}
        n = len(rows)
        result = {"molecules": n, "improved": sum(r["delta"] > 0 for r in rows),
            "declined": sum(r["delta"] < 0 for r in rows), "tied": sum(r["delta"] == 0 for r in rows),
            "mean_paired_rr_delta": sum(r["delta"] for r in rows) / n,
            "ranking_change_fraction": sum(r["ranking_changed"] for r in rows) / n,
            "rank1_change_fraction": sum(r["rank1_changed"] for r in rows) / n}
        for method in ("baseline", "proposed"):
            result[method] = {"mrr_at_25": sum(r[method]["rr"] for r in rows) / n,
                "recall_at_1": sum(r[method]["rank"] == 1 for r in rows) / n,
                "recall_at_25": sum(r[method]["rank"] is not None for r in rows) / n}
        return result
    result = summary(paired)
    rng = random.Random(seed)
    deltas = [r["delta"] for r in paired]
    sampled = sorted(sum(rng.choices(deltas, k=len(deltas))) / len(deltas) for _ in range(bootstrap))
    result.update({"format": "stage6b-exploratory-paired-metrics-v1",
        "bootstrap": {"replicates": bootstrap, "seed": seed, "unit": "molecule, paired predictions together",
            "mean_delta_percentile_95_interval": [sampled[int(.025 * (bootstrap - 1))], sampled[int(.975 * (bootstrap - 1))]]},
        "by_original_fold": {str(f): summary([r for r in paired if r["fold"] == f]) for f in range(5)},
        "by_negative_observation": {str(flag): summary([r for r in paired if r["has_negative"] == flag]) for flag in (False, True)},
        "by_actual_forward_coverage": {str(flag): summary([r for r in paired if r["forward_available"] is flag])
                                      for flag in (False, True, None)},
        "known_and_unknown_baseline_training_exposure": True,
        "unbiased_or_strict_nested_estimate_claimed": False,
        "change_fraction_target_enforced": False,
        "non_destructive_checks": {"all_prediction_identities_valid_and_unique": True,
            "complete_paired_population": True, "mean_rr_not_declined": result["mean_paired_rr_delta"] >= 0,
            "rank1_recall_not_declined": result["proposed"]["recall_at_1"] >= result["baseline"]["recall_at_1"],
            "widespread_ranking_change_warning": result["ranking_change_fraction"] > .5},
        "scientific_improvement_proven_by_format_tests": False})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--train-path", type=Path, required=True)
    parser.add_argument("--cv-contract", type=Path, required=True)
    parser.add_argument("--private-output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = prepare_validation_view(args.bundle_root, args.train_path, args.cv_contract, args.private_output)
    print(json.dumps({"status": report["status"], "molecules": report["spectrum_selection"]["molecules"],
        "spectra": report["spectrum_selection"]["actual_spectra"], "elapsed_seconds": report["elapsed_seconds"],
        "fully_leak_free_or_unbiased_pipeline_claimed": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
