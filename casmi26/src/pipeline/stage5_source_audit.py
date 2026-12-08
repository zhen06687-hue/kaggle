"""Read-only aggregate audit of actual Stage4 source features and Stage5 repair.

Run on the producer, where the private complete contexts and candidate index
already exist.  No molecule identity, SMILES, query ID or per-row feature data
is written to the report.  Reprojected old scores are explicitly an audit, not
evidence that Stage5 fine-tuning, reranking or CV has finished.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from src.pipeline import stage4_features as legacy
from src.pipeline import stage5_features as clean

FORMAT = "casmi26-stage5-actual-source-feature-audit-v1"


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _no_duplicate_object_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Producer JSON contains duplicate object keys")
        result[key] = value
    return result


def _ordered_legacy_record(record):
    """Restore only serialization-lost dictionary order, never its values.

    Stage4's immutable producer writes JSON with sort_keys=True, so a loaded
    feature mapping is alphabetized even though its feature_names list keeps
    the declared scientific column order. The enclosing features digest is
    verified *before* calling this helper. No file or saved digest is changed.
    Missing/extra/misdeclared columns are genuine failures, not repaired here.
    """
    if record.get("feature_names") != list(legacy.FEATURE_NAMES):
        raise ValueError("Producer feature_names differ from the actual legacy schema")
    result = deepcopy(record)
    for row in result.get("candidates", []):
        values = row.get("features")
        if not isinstance(values, dict) or set(values) != set(legacy.FEATURE_NAMES):
            raise ValueError("Producer named feature columns are missing or unexpected")
        row["features"] = {name: values[name] for name in legacy.FEATURE_NAMES}
    legacy.feature_matrix(result)
    return result


def audit_catalogue(root):
    root = Path(root)
    manifest_path = root / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    mapping = clean._mapping(manifest["source_flags"])
    path = root / "source_flags.npy"
    expected = manifest["files"]["source_flags.npy"]
    if (path.stat().st_size != expected["bytes"] or _file_sha(path) != expected["sha256"]):
        raise ValueError("Actual catalogue provenance array differs from its immutable manifest")
    flags = np.load(path, mmap_mode="r", allow_pickle=False)
    if flags.shape != (manifest["rows"],) or flags.dtype.kind != "u":
        raise ValueError("Catalogue source array shape/type changed")
    external_mask = sum(mapping.get(name, 0) for name in clean.EXTERNAL_SOURCE_NAMES)
    values, counts = np.unique(flags, return_counts=True)
    histogram = Counter()
    legacy_zero = external_zero = train_only = msg_only = 0
    membership = Counter()
    for value, count in zip(values, counts):
        value, count = int(value), int(count)
        external = (value & external_mask).bit_count()
        histogram[str(external)] += count
        legacy_zero += count * (value == 0)
        external_zero += count * (external == 0)
        train_only += count * (value == mapping.get("train", -1))
        msg_only += count * (value == mapping.get("massspecgym", -1))
        for name in mapping:
            membership[name] += count * bool(value & mapping[name])
    return {"catalog_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "source_flags_array_sha256": expected["sha256"], "source_array_full_sha_verified": True,
        "actual_catalogue_rows": len(flags), "all_rows_have_physical_catalogue_membership": True,
        "raw_source_flags_zero_rows": legacy_zero,
        "raw_source_count_is_runtime_effective_count": False,
        "external_source_count_zero_catalogue_rows": external_zero,
        "external_source_count_histogram": dict(sorted(histogram.items())),
        "raw_train_only_catalogue_rows": train_only, "raw_massspecgym_only_catalogue_rows": msg_only,
        "raw_source_membership_rows": dict(sorted(membership.items())),
        "production_zero_external_semantics": "valid_physical_rows_not_a_cv_only_state"}, flags, mapping


def audit_context(path, mapping, catalogue_flags):
    path = Path(path)
    data = path.read_bytes()
    document = json.loads(data, object_pairs_hook=_no_duplicate_object_keys)
    records = document.get("features")
    if (not isinstance(records, dict) or document.get("complete_network_context") is not True
            or document.get("features_sha256") != _digest(records)
            or set(records) != set(document.get("query_ids", []))):
        raise ValueError("Only genuine complete unmodified producer contexts can be audited")
    counts = Counter()
    for saved_record in records.values():
        record = _ordered_legacy_record(saved_record)
        projected = clean.clean_stage4_record(record, source_flag_mapping=mapping, purpose="audit_only")
        before = clean.feature_matrix(projected)
        toggled = deepcopy(record)
        train = mapping.get("train", 0)
        for old, row in zip(record["candidates"], toggled["candidates"]):
            f = old["features"]
            in_catalog = old["catalog_row_id"] is not None
            flags = old["source_flags_audit"]["raw_source_flags"]
            counts["candidate_rows"] += 1
            counts["legacy_catalogue_and_source_count_zero"] += in_catalog and f["source_count"] == 0
            counts["clean_catalogue_and_external_source_count_zero"] += in_catalog and clean.source_features(flags, mapping=mapping)["external_source_count"] == 0
            counts["legacy_effective_train_candidates"] += f["in_train"] == 1
            counts["legacy_physical_catalogue_membership_mismatch"] += f["candidate_in_catalog"] != float(in_catalog)
            if in_catalog:
                row_id = old["catalog_row_id"]
                if row_id >= len(catalogue_flags):
                    raise ValueError("Cached candidate row is outside the actual catalogue")
                counts["cached_vs_catalogue_raw_flags_mismatch"] += flags != int(catalogue_flags[row_id])
            # Flip BOTH raw global history and the contextual train membership.
            # Old Stage4 features are deliberately updated accordingly. The
            # Stage5 matrix must remain exactly the same for this observed pool.
            row["source_flags_audit"]["raw_source_flags"] ^= train
            member = not row["source_flags_audit"]["effective_train_membership"]
            row["source_flags_audit"]["effective_train_membership"] = member
            row["features"]["in_train"] = float(member)
            new_flags = (row["source_flags_audit"]["raw_source_flags"] & ~train) | (train if member else 0)
            row["features"]["source_count"] = sum(bool(new_flags & bit) for bit in mapping.values())
        after = clean.feature_matrix(clean.clean_stage4_record(toggled, source_flag_mapping=mapping))
        if not np.array_equal(before, after):
            raise ValueError("A real Stage5 projected candidate feature changed when only train membership changed")
        counts["actual_query_records_train_toggle_verified"] += 1
    return {"fold": int(path.parent.parent.name.removeprefix("fold_")), "view": path.parent.name,
        "actual_context_sha256": hashlib.sha256(data).hexdigest(), "complete_context_verified": True,
        "actual_cuda_evidence": document.get("actual_cuda_evidence") is True,
        "actual_queries": len(records), **dict(sorted(counts.items())),
        "serialized_feature_order_restored_in_memory_after_digest_verification": True,
        "original_context_bytes_rewritten": False,
        "train_bit_and_context_membership_toggle_matrix_exactly_invariant": True,
        "scores_recomputed": False, "new_stage5_cv_claimed": False}


def audit(catalogue_root, contexts_root):
    catalogue, flags, mapping = audit_catalogue(catalogue_root)
    paths = sorted(Path(contexts_root).glob("fold_[0-4]/*/context.json"))
    allowed = {"EXPANDED", "NP_CLASS_1", "NP_CLASS_2", "NP_CLASS_3"}
    contexts = [audit_context(path, mapping, flags) for path in paths if path.parent.name in allowed]
    if not contexts:
        raise ValueError("No complete real Stage4 producer contexts found")
    full = {(entry["fold"], entry["view"]) for entry in contexts} == {(fold, view) for fold in range(5) for view in allowed}
    return {"format": FORMAT, "source_audit_only": True, "complete_fivefold_four_view_contexts": full,
        "contexts_checked": len(contexts), "catalogue": catalogue, "contexts": contexts,
        "new_feature_contract": clean.dataset_feature_contract(),
        "symmetry_claim": "identical_source_rules_and_train_toggle_invariance_not_equal_empirical_distributions",
        "score_drop_causal_attribution": "not_established_by_this_source_feature_audit",
        "production_effective_stage4_train_membership_reconstructed": False,
        "privacy": "aggregate_counts_and_digests_only_no_raw_molecule_or_query_data",
        "stage5_finetuning_or_full_cv_completed": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue-root", required=True)
    parser.add_argument("--contexts-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    result = audit(args.catalogue_root, args.contexts_root)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Producer report is privacy-safe, but never make a world-readable working
    # file or overwrite an existing proof receipt by accident.
    fd = os.open(output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"event": "stage5_actual_source_audit_complete", "contexts_checked": result["contexts_checked"],
        "complete_fivefold_four_view_contexts": result["complete_fivefold_four_view_contexts"],
        "catalogue_rows": result["catalogue"]["actual_catalogue_rows"], "raw_molecule_data_printed": False}))


if __name__ == "__main__":
    main()
