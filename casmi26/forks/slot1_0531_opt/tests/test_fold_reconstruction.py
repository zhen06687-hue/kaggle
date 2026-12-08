"""Synthetic boundary fixtures test proof handling, never a real CV result."""
from __future__ import annotations

from copy import deepcopy
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest


PATH = Path(__file__).resolve().parents[1] / "fold_reconstruction.py"
SPEC = importlib.util.spec_from_file_location("_stage6b_fold_reconstruction_test", PATH)
m = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = m
SPEC.loader.exec_module(m)


def molecular_row(index, *, natural=False):
    return {"key": chr(65 + index) * 14, "smiles": f"fixture_{index}", "formula": "C10H20",
        "exact_mass": 140.0 + index, "row_ids": [2 * index, 2 * index + 1],
        "domain_row_ids": [2 * index, 2 * index + 1], "natural_row_ids": []}


def fixture():
    molecules = [molecular_row(i) for i in range(5)]
    folds = {}
    for fold in range(5):
        pool = [deepcopy(row) for i, row in enumerate(molecules) if i != fold]
        report = {"molecule_pool_sha256": m.pool_digest(m.canonical_pool(pool))}
        folds[fold] = {"parent_rows": pool, "child_rows": deepcopy(pool),
            "parent_report": report, "child_report": deepcopy(report),
            "source_bindings": {"raw_train_sha256": "a" * 64, "metadata_sha256": "b" * 64,
                "observed_cache_manifest_sha256": "c" * 64, "train_indices_sha256": str(fold) * 64}}
    contract = {"dataset_kind": "official_download", "synthetic": False,
        "all_required_checks_verified": True, "validation_pool_molecules": 5,
        "validation_pool_sha256": m.digest_strings(row["key"] for row in molecules),
        "folds": [{"fold": f, "validation_molecules": 1, "natural_product_molecules": 1,
                   "validation_keys_sha256": m.digest_strings([molecules[f]["key"]])} for f in range(5)]}
    raw = [{"row_id": 2 * i + j, "ingest_lib": "enveda-np-examples" if j == 0 else "enveda-180",
        "instrument_type": "timsTOF", "normalized_smiles": row["smiles"]}
        for i, row in enumerate(molecules) for j in range(2)]
    identities = {row["smiles"]: row["key"] for row in molecules}
    return folds, contract, raw, identities


def reconstruct(folds=None, contract=None, raw=None, identities=None, **kwargs):
    default = fixture()
    folds, contract, raw, identities = [d if v is None else v for d, v in zip(default, (folds, contract, raw, identities))]
    return m.reconstruct_original_folds(m.combine_verified_pools(folds), raw, contract,
        identity=identities.get, actual_raw_sha256=kwargs.get("actual_raw_sha256", "a" * 64))


def test_original_digest_and_training_membership_both_required():
    rows, receipt = reconstruct()
    assert [r["fold"] for r in rows] == list(range(5))
    assert receipt["molecules"] == receipt["natural_product_molecules"] == 5
    assert receipt["original_molecular_folds_verified"]
    assert not receipt["new_random_split_created"]
    assert not receipt["original_query_spectrum_rowsets_reproduced"]
    assert not receipt["baseline_blackbox_training_exclusion_verified"]
    encoded = json.dumps(receipt)
    assert "fixture_" not in encoded and "AAAAAAAAAAAAAA" not in encoded


def test_matching_counts_cannot_replace_original_key_digest():
    folds, contract, raw, ids = fixture()
    contract["folds"][0]["validation_keys_sha256"] = "f" * 64
    with pytest.raises(m.ReconstructionBlocked, match="original_fold_validation_key_digest_mismatch"):
        reconstruct(folds, contract, raw, ids)


def test_all_fold_ensemble_or_training_exposed_query_is_not_heldout():
    folds, contract, raw, ids = fixture()
    folds[0]["parent_rows"].append(molecular_row(0))
    folds[0]["child_rows"].append(molecular_row(0))
    for role in ("parent", "child"):
        folds[0][role + "_report"]["molecule_pool_sha256"] = m.pool_digest(m.canonical_pool(folds[0][role + "_rows"]))
    with pytest.raises(m.ReconstructionBlocked, match="inferred_original_validation_population_count_mismatch"):
        reconstruct(folds, contract, raw, ids)


def test_ambiguous_missing_two_training_folds_is_not_assigned_arbitrarily():
    folds, contract, raw, ids = fixture()
    for role in ("parent", "child"):
        folds[1][role + "_rows"] = [r for r in folds[1][role + "_rows"] if r["key"] != "A" * 14]
        folds[1][role + "_report"]["molecule_pool_sha256"] = m.pool_digest(m.canonical_pool(folds[1][role + "_rows"]))
    with pytest.raises(m.ReconstructionBlocked, match="eligible_identity_missing_from_multiple"):
        reconstruct(folds, contract, raw, ids)


def test_np_annotation_requires_actual_acquisition_library():
    folds, contract, raw, ids = fixture()
    raw[0]["ingest_lib"] = "enveda-180"
    with pytest.raises(m.ReconstructionBlocked, match="original_fold_np_acquisition_count_mismatch"):
        reconstruct(folds, contract, raw, ids)


def test_unknown_or_wrong_polarity_instrument_is_not_used_as_query_source():
    folds, contract, raw, ids = fixture()
    for r in raw[:2]:
        r["instrument_type"] = "Orbitrap"
    with pytest.raises(m.ReconstructionBlocked, match="population_count_mismatch"):
        reconstruct(folds, contract, raw, ids)


def test_raw_identity_must_agree_with_training_witness():
    folds, contract, raw, ids = fixture()
    raw[0]["normalized_smiles"] = "fixture_1"
    with pytest.raises(m.ReconstructionBlocked, match="raw_row_official_identity_differs"):
        reconstruct(folds, contract, raw, ids)


def test_actual_raw_hash_is_checked_even_with_same_row_count():
    with pytest.raises(m.ReconstructionBlocked, match="actual_raw_train_sha_mismatch"):
        reconstruct(actual_raw_sha256="f" * 64)


def test_duplicate_raw_row_ids_fail_before_any_scoring():
    folds, contract, raw, ids = fixture()
    raw.append(deepcopy(raw[0]))
    with pytest.raises(m.ReconstructionBlocked, match="raw_metadata_row_ids_invalid"):
        reconstruct(folds, contract, raw, ids)


def test_label_injection_fields_do_not_override_verified_membership():
    folds, contract, raw, ids = fixture()
    for row in raw:
        row.update(truth_key="Z" * 14, fold=4, molecular_formula="invalid", is_natural_product=False)
    queries, _ = reconstruct(folds, contract, raw, ids)
    assert {q["truth_key"] for q in queries} == {chr(65 + i) * 14 for i in range(5)}


def test_parent_pool_digest_detects_truncation():
    folds, *_ = fixture()
    folds[0]["parent_rows"].pop()
    with pytest.raises(m.ReconstructionBlocked, match="parent_pool_digest_mismatch"):
        m.combine_verified_pools(folds)


def test_child_cannot_sneak_new_supervised_rows_into_parent_witness():
    folds, *_ = fixture()
    row = folds[0]["child_rows"][0]
    row["row_ids"].append(500); row["domain_row_ids"].append(500)
    folds[0]["child_report"]["molecule_pool_sha256"] = m.pool_digest(m.canonical_pool(folds[0]["child_rows"]))
    with pytest.raises(m.ReconstructionBlocked, match="child_pool_is_not_parent_subset"):
        m.combine_verified_pools(folds)


def test_conflicting_row_identity_across_folds_fails():
    folds, *_ = fixture()
    row = folds[1]["parent_rows"][0]
    row["row_ids"] = [2, 3]; row["domain_row_ids"] = [2, 3]
    folds[1]["child_rows"][0] = deepcopy(row)
    for role in ("parent", "child"):
        folds[1][role + "_report"]["molecule_pool_sha256"] = m.pool_digest(m.canonical_pool(folds[1][role + "_rows"]))
    with pytest.raises(m.ReconstructionBlocked, match="conflicting_pool_identity"):
        m.combine_verified_pools(folds)


def test_all_five_fold_witnesses_required_and_streaming_generator_supported():
    folds, *_ = fixture()
    witness = m.combine_verified_pools((item for item in sorted(folds.items())))
    assert witness.presence["A" * 14] == 30
    del folds[4]
    with pytest.raises(m.ReconstructionBlocked, match="all_five_original_pool_witnesses_required"):
        m.combine_verified_pools(folds)


@pytest.mark.parametrize("suffix", [".gz", ".gz.bin"])
def test_opaque_gzip_suffix_preserves_exact_pool_semantics(tmp_path, suffix):
    path = tmp_path / ("pool" + suffix)
    rows = [molecular_row(0)]
    path.write_bytes(gzip.compress(json.dumps(rows).encode()))
    assert m.read_pool(path) == rows


def test_gzip_decompression_is_bounded(tmp_path, monkeypatch):
    path = tmp_path / "pool.gz.bin"
    path.write_bytes(gzip.compress(b"[" + b" " * 20 + b"]"))
    monkeypatch.setattr(m, "MAX_POOL_BYTES", 10)
    with pytest.raises(m.ReconstructionBlocked, match="decoded_pool_exceeds_bound"):
        m.read_pool(path)


def training_proof_fixture():
    provenance = {"excluded_training_folds": [0], "raw_train_sha256": "a" * 64,
        "metadata_sha256": "b" * 64, "train_indices_sha256": "c" * 64,
        "observed_cache_manifest_sha256": "d" * 64}
    audits = {role: {"excluded_training_folds": [0], "train_indices_sha256": "c" * 64,
        "metadata_sha256": "b" * 64, "official_identity_overlap": 0, "legacy_identity_overlap": 0,
        "exact_spectrum_overlap": 0} for role in ("parent", "child", "formula")}
    hashes = {role + "_audit": hashlib.sha256(json.dumps(audits[role], sort_keys=True).encode()).hexdigest()
        for role in audits}
    hashes.update(child_checkpoint="2" * 64, formula_checkpoint="3" * 64)
    reports = {role: {"formal_training_completed": True,
        "checkpoint_sha256": {"parent": "1" * 64, "child": "2" * 64, "formula": "3" * 64}[role],
        "training_provenance": {**deepcopy(provenance), "training_audit_sha256": hashes[role + "_audit"]}}
        for role in audits}
    reports["child"]["initialization"] = {"parent_checkpoint_sha256": "1" * 64}
    return {"fold": 0, **{role + "_report": value for role, value in reports.items()},
        **{role + "_audit": value for role, value in audits.items()}, "asset_sha256": hashes,
        "retriever_payload": {"training_provenance": deepcopy(reports["child"]["training_provenance"]),
            "initialization": deepcopy(reports["child"]["initialization"])},
        "formula_payload": {"training_provenance": deepcopy(reports["formula"]["training_provenance"])}}


def test_embedded_nn_and_formula_provenance_match_actual_audit_commitments():
    fixture = training_proof_fixture()
    proof = m.verify_training_provenance(**fixture)
    assert proof["train_indices_sha256"] == "c" * 64


@pytest.mark.parametrize("role", ["parent", "child", "formula"])
def test_wrong_fold_in_any_model_or_ancestor_is_blocked(role):
    fixture = training_proof_fixture()
    fixture[role + "_report"]["training_provenance"]["excluded_training_folds"] = [1]
    with pytest.raises(m.ReconstructionBlocked, match="weight_not_heldout_for_original_fold"):
        m.verify_training_provenance(**fixture)


def test_cf_same_fold_label_is_insufficient_if_training_rows_differ():
    fixture = training_proof_fixture()
    fixture["formula_report"]["training_provenance"]["train_indices_sha256"] = "e" * 64
    with pytest.raises(m.ReconstructionBlocked, match="fold_training_sources_differ"):
        m.verify_training_provenance(**fixture)


def test_same_shaped_checkpoint_with_unrelated_embedded_proof_is_blocked():
    fixture = training_proof_fixture()
    fixture["retriever_payload"]["training_provenance"]["training_audit_sha256"] = "e" * 64
    with pytest.raises(m.ReconstructionBlocked, match="embedded_checkpoint_provenance_differs"):
        m.verify_training_provenance(**fixture)


def test_actual_asset_hash_and_symlink_boundaries(tmp_path):
    path = tmp_path / "pool.bin"; path.write_bytes(b"actual fixture")
    files = {"pool.bin": {"size_bytes": path.stat().st_size, "sha256": m.sha_file(path)}}
    assert m.checked_asset(tmp_path, "pool.bin", files) == path
    path.write_bytes(b"changed fixture")
    with pytest.raises(m.ReconstructionBlocked, match="asset_bytes_differ"):
        m.checked_asset(tmp_path, "pool.bin", files)
    link = tmp_path / "alias.bin"; link.symlink_to(path)
    files["alias.bin"] = {"size_bytes": path.stat().st_size, "sha256": m.sha_file(path)}
    with pytest.raises(m.ReconstructionBlocked, match="symlink_asset_refused"):
        m.checked_asset(tmp_path, "alias.bin", files)


def test_metadata_stream_uses_implicit_original_rowids_and_projects_no_spectrum_arrays(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    path = tmp_path / "train.parquet"
    pq.write_table(pa.Table.from_pylist([
        {"ingest_lib": "enveda-180", "instrument_type": "timsTOF", "normalized_smiles": "fixture_0", "ms2_mzs": [5.0]},
        {"ingest_lib": "enveda-np-examples", "instrument_type": "timsTOF", "normalized_smiles": "fixture_1", "ms2_mzs": [6.0]},
    ]), path)
    result = list(m.iter_official_train_metadata(path, {1: "B" * 14}))
    assert result == [{"row_id": 1, "ingest_lib": "enveda-np-examples", "instrument_type": "timsTOF", "normalized_smiles": "fixture_1"}]


def test_original_spectrum_selector_preserves_acquisition_diversity_and_exact_dedup():
    rows = [
        {"row_id": 1, "ingest_lib": "enveda-np-examples", "ionization_mode": "positive", "adduct": "H", "spectrum_fingerprint": "a" * 64},
        {"row_id": 2, "ingest_lib": "enveda-np-examples", "ionization_mode": "negative", "adduct": "-H", "spectrum_fingerprint": "b" * 64},
        {"row_id": 3, "ingest_lib": "enveda-180", "ionization_mode": "positive", "adduct": "H", "spectrum_fingerprint": "a" * 64},
        {"row_id": 4, "ingest_lib": "enveda-180", "ionization_mode": "positive", "adduct": "H", "spectrum_fingerprint": "c" * 64},
    ]
    result = m.select_original_query_rows(rows, maximum=3)
    assert set(result) == {1, 2, 4} and len(result) == 3


def original_query_fixture():
    folds, contract, raw, ids = fixture()
    cases, _ = reconstruct(folds, contract, raw, ids)
    observations = {row["row_id"]: {**row, "ms2_mzs": [float(row["row_id"] + 10)],
        "ms2_normalized_intensities": [1.0]} for row in raw}
    for record in contract["folds"]:
        f = record["fold"]
        record["query_spectra"] = 2
        record["query_row_ids_sha256"] = m.digest_row_ids([2 * f, 2 * f + 1])
    fingerprint = lambda mz, intensity: hashlib.sha256(json.dumps([mz, intensity]).encode()).hexdigest()
    return cases, observations, contract, fingerprint


def test_resampling_is_only_allowed_after_exact_original_query_rowset_proof():
    cases, observations, contract, fingerprint = original_query_fixture()
    actual, receipt = m.recover_original_query_rowsets(cases, observations, contract, fingerprint=fingerprint)
    assert receipt["original_query_spectrum_rowsets_reproduced"] and receipt["original_query_spectra"] == 10
    assert sum(len(r["row_ids"]) for r in actual) == 10


def test_same_original_query_count_with_changed_rowset_is_blocked():
    cases, observations, contract, fingerprint = original_query_fixture()
    contract["folds"][0]["query_row_ids_sha256"] = "e" * 64
    with pytest.raises(m.ReconstructionBlocked, match="original_query_rowset_digest_mismatch"):
        m.recover_original_query_rowsets(cases, observations, contract, fingerprint=fingerprint)


def test_missing_fingerprint_does_not_silently_restore_unaudited_query_rows():
    cases, observations, contract, _ = original_query_fixture()
    with pytest.raises(m.ReconstructionBlocked, match="exact_spectrum_fingerprint_required"):
        m.recover_original_query_rowsets(cases, observations, contract, fingerprint=lambda *_: None)
