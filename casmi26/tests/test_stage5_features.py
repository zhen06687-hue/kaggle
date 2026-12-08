"""Scientific invariants for the new clean provenance and score namespaces."""
from copy import deepcopy
import json
import math

import numpy as np
import pytest

from src.pipeline import stage4_features as old
from src.pipeline import stage5_features as clean
from src.pipeline import stage5_source_audit as audit


def _pool():
    return [dict(key="A" * 14, smiles="CCO", exact_mass=46.04186, catalog_row_id=17, source_flags=1),
        dict(key="B" * 14, smiles="CCN", exact_mass=45.05785, catalog_row_id=20, source_flags=1 | 2 | 64),
        dict(key="C" * 14, smiles="CO", exact_mass=32.0262, catalog_row_id=None, source_flags=0,
             origin="virtual_np", parent_source_flags=2, parent_key="B" * 14)]


def _old(**kwargs):
    return old.build_query_features(_pool(), training_membership_keys=kwargs.pop("training_membership_keys", frozenset()), **kwargs)


def _binding(fold=2, digit="a"):
    keys = [str(fold)] if fold is not None else [str(f) for f in range(5)]
    return clean.make_score_binding(retriever_checkpoints_sha256={k: digit * 64 for k in keys},
        embedding_manifests_sha256={k: "b" * 64 for k in keys},
        formula_checkpoints_sha256={k: "c" * 64 for k in keys}, reporting_fold=fold,
        calibration={"pos_weight": 20., "temperature": 1.})


def test_schema_excludes_every_training_membership_proxy_and_binds_six_sources():
    contract = clean.dataset_feature_contract()
    assert not set(clean.FEATURE_NAMES) & clean.REMOVED_FEATURE_NAMES
    assert len(clean.FEATURE_NAMES) == len(set(clean.FEATURE_NAMES)) == 79
    assert contract["schema_sha256"] != old.dataset_feature_contract()["schema_sha256"]
    assert contract["source_membership_policy"]["external_sources"] == ["coconut", "lotus", "npatlas", "hmdb", "chebi", "pubchem"]
    assert contract["source_membership_policy"]["training_membership_keys_used"] is False
    assert contract["source_membership_policy"]["train_bit_used"] is False


def test_all_256_source_masks_train_and_massspecgym_bits_have_no_effect():
    for flags in range(256):
        values = clean.source_features(flags)
        assert values == clean.source_features(flags ^ 1)
        assert values == clean.source_features(flags ^ 64)
        assert values == clean.source_features(flags | 512)
        assert values["external_source_count"] == sum(values["in_" + name] for name in clean.EXTERNAL_SOURCE_NAMES)
    assert clean.source_features(1)["external_source_count"] == 0
    assert clean.source_features(64)["external_source_count"] == 0
    assert clean.source_features(255)["external_source_count"] == 6


def test_custom_manifest_flags_do_not_assume_fixed_train_or_external_bit_position():
    mapping = {"train": 8, "coconut": 1, "lotus": 1024, "pubchem": 64, "massspecgym": 128}
    assert clean.source_features(1 | 64 | 1024 | 8, mapping=mapping) == clean.source_features(1 | 64 | 1024, mapping=mapping)
    assert clean.source_features(1 | 64 | 1024, mapping=mapping)["external_source_count"] == 3
    for flags in (True, -1, 1.0):
        with pytest.raises(ValueError):
            clean.source_features(flags)
    with pytest.raises(ValueError):
        clean.source_features(1, mapping={"train": 1, "lotus": 1})


def test_real_legacy_feature_semantics_change_with_context_but_clean_matrix_does_not():
    cv = _old()
    production = _old(training_membership_keys=frozenset(("A" * 14, "B" * 14)))
    old_cv = {r["key"]: r for r in cv["candidates"]}
    old_prod = {r["key"]: r for r in production["candidates"]}
    # Demonstrates the exact mechanism, without asserting any measured CV/LB
    # score or falsely claiming this toy fixture is actual producer telemetry.
    assert old_cv["A" * 14]["features"]["source_count"] == 0
    assert old_prod["A" * 14]["features"]["source_count"] == 1
    clean_cv = clean.clean_stage4_record(cv)
    clean_prod = clean.clean_stage4_record(production)
    assert np.array_equal(clean.feature_matrix(clean_cv), clean.feature_matrix(clean_prod))
    for record in (clean_cv, clean_prod):
        row = next(r for r in record["candidates"] if r["key"] == "A" * 14)
        assert row["features"]["candidate_in_catalog"] == 1
        assert row["features"]["external_source_count"] == 0


def test_no_gold_row_or_parent_source_is_inherited_by_a_dynamic_masked_product(monkeypatch):
    def forbidden(*a, **kw):
        raise AssertionError("Feature construction must not resolve a masked identity")
    monkeypatch.setattr("src.chemistry.official_identity.canonicalize_smiles_to_ik14", forbidden)
    record = clean.build_query_features(_pool(), training_membership_keys=frozenset(("C" * 14,)))
    row = next(r for r in record["candidates"] if r["key"] == "C" * 14)
    assert row["catalog_row_id"] is None and row["features"]["candidate_in_catalog"] == 0
    assert row["features"]["external_source_count"] == row["features"]["in_coconut"] == 0
    assert row["features"]["virtual_np_candidate"] == 1


def test_train_history_toggle_and_duplicate_source_merge_cannot_change_clean_matrix():
    pool = _pool()
    pool.append({**pool[1], "catalog_row_id": None, "source_flags": 1 | 4, "origin": "virtual_np"})
    before = clean.build_query_features(pool)
    for row in pool:
        row["source_flags"] ^= 1
    after = clean.build_query_features(pool, training_membership_keys=frozenset(r["key"] for r in pool))
    assert np.array_equal(clean.feature_matrix(before), clean.feature_matrix(after))
    duplicate = next(r for r in after["candidates"] if r["key"] == "B" * 14)
    assert duplicate["features"]["external_source_count"] == 2
    assert duplicate["features"]["in_coconut"] == duplicate["features"]["in_lotus"] == 1


def test_stage2_evidence_is_current_view_and_not_implicitly_borrowed_across_masks():
    permitted = {"multi": [{"key": "B" * 14, "score": .9, "components": {"entropy": .9}}]}
    hit = clean.build_query_features(_pool(), stage2_evidence=permitted)
    masked = clean.build_query_features(_pool(), stage2_evidence={"multi": []})
    by = lambda rec: next(r["features"] for r in rec["candidates"] if r["key"] == "B" * 14)
    assert by(hit)["stage2_best_entropy_sim"] == .9
    assert by(masked)["stage2_best_entropy_sim"] == 0
    assert by(masked)["stage2_evidence_present"] == 0
    assert by(hit)["external_source_count"] == by(masked)["external_source_count"] == 1


def test_old_scores_remain_audit_only_and_cannot_be_used_as_new_finetuned_inference():
    record = clean.clean_stage4_record(_old())
    clean.feature_matrix(record)
    with pytest.raises(ValueError):
        clean.feature_matrix(record, require_inference=True)
    with pytest.raises(ValueError, match="Legacy scores"):
        clean.clean_stage4_record(_old(), purpose="stage5_inference", model_binding=_binding())
    actual = clean.build_query_features(_pool(), model_binding=_binding())
    clean.feature_matrix(actual, require_inference=True)
    wrong = deepcopy(actual)
    wrong["model_score_binding"]["retriever_checkpoints_sha256"]["2"] = "f" * 64
    with pytest.raises(ValueError):
        clean.feature_matrix(wrong, require_inference=True)
    with pytest.raises(ValueError):
        old.feature_matrix(actual)


def test_new_weight_or_index_never_hits_previous_learned_score_namespace():
    a = clean.learned_score_cache_binding(_binding(), observed_spectra_sha256="d" * 64, candidate_representations_sha256="e" * 64)
    b = clean.learned_score_cache_binding(_binding(digit="f"), observed_spectra_sha256="d" * 64, candidate_representations_sha256="e" * 64)
    c = clean.learned_score_cache_binding(_binding(), observed_spectra_sha256="e" * 64, candidate_representations_sha256="d" * 64)
    assert len({a["sha256"], b["sha256"], c["sha256"]}) == 3
    with pytest.raises(ValueError):
        clean.make_score_binding(retriever_checkpoints_sha256={"0": "a" * 64, "1": "a" * 64},
            embedding_manifests_sha256={"0": "b" * 64}, formula_checkpoints_sha256={"0": "c" * 64}, reporting_fold=0)
    production = _binding(None)
    assert set(production["retriever_checkpoints_sha256"]) == set(map(str, range(5)))


def test_citation_prior_is_real_log1p_and_missingness_does_not_impersonate_zero_citations():
    record = clean.build_query_features(_pool(), aligned_stage5_channels={"B" * 14: {"pubchem_pmid_count": 7}})
    features = {r["key"]: r["features"] for r in record["candidates"]}
    assert features["B" * 14]["pubchem_pmid_log1p"] == math.log(8)
    assert features["B" * 14]["pubchem_pmid_available"] == 1
    assert features["A" * 14]["pubchem_pmid_log1p"] == features["A" * 14]["pubchem_pmid_available"] == 0
    for bad in ({"pubchem_pmid_count": -1}, {"pubchem_pmid_count": True},
            {"pubchem_pmid_log1p": 4}, {"pubchem_pmid_count": 7, "pubchem_pmid_log1p": 4}):
        with pytest.raises(ValueError):
            clean.build_query_features(_pool(), aligned_stage5_channels={"B" * 14: bad})


def test_aligned_new_channels_follow_full_pool_before_reordering_and_topk():
    record = clean.build_query_features(_pool(), aligned_channels={"cosine": [.1, .9, .2]}, top_k=1,
        aligned_stage5_channels={"pubchem_pmid_count": [1, 7, 2]})
    row = record["candidates"][0]
    assert row["key"] == "B" * 14
    assert row["features"]["pubchem_pmid_log1p"] == math.log(8)


def test_supported_forward_scores_and_availability_are_never_fabricated():
    record = clean.build_query_features(_pool(), aligned_stage5_channels={"A" * 14: {
        "iceberg_available": 1, "iceberg_entropy": .8, "iceberg_cosine": .7,
        "z_iceberg": 1.2, "z_forward_mean": 1.2}})
    f = next(r["features"] for r in record["candidates"] if r["key"] == "A" * 14)
    assert f["iceberg_available"] == f["forward_any_available"] == 1
    assert f["glacier_available"] == f["glacier_entropy"] == f["z_glacier"] == 0
    for bad in ({"iceberg_entropy": .8}, {"iceberg_available": 1}, {"z_glacier": 1.},
            {"forward_any_available": 1}, {"iceberg_available": 1, "iceberg_entropy": 1.1, "iceberg_cosine": .8}):
        with pytest.raises(ValueError):
            clean.build_query_features(_pool(), aligned_stage5_channels={"A" * 14: bad})


def test_labels_and_cv_view_metadata_cannot_be_used_as_ranking_features():
    for field in ("truth_key", "view", "is_natural_product_example", "novelty_class", "gold_key"):
        with pytest.raises(ValueError):
            clean.build_query_features([{**_pool()[0], field: "ignored"}])
    wrong = clean.clean_stage4_record(_old())
    wrong["candidates"][0]["features"]["in_train"] = 1
    with pytest.raises(ValueError):
        clean.feature_matrix(wrong)


def test_tampering_source_flags_or_physical_catalogue_feature_is_rejected():
    record = clean.clean_stage4_record(_old())
    changed = deepcopy(record)
    changed["candidates"][0]["source_flags_audit"]["raw_source_flags"] ^= 2
    with pytest.raises(ValueError):
        clean.feature_matrix(changed)
    changed = deepcopy(record)
    changed["candidates"][0]["features"]["candidate_in_catalog"] = 0
    with pytest.raises(ValueError):
        clean.feature_matrix(changed)


def test_aggregate_auditor_checks_real_file_hashes_counts_and_never_exports_raw_ids(tmp_path):
    # Fixture verifies the audit implementation, not actual scientific results.
    catalog = tmp_path / "catalog"
    catalog.mkdir()
    flags = np.array([1, 1 | 2 | 64, 64], dtype="<u4")
    path = catalog / "source_flags.npy"
    np.save(path, flags)
    manifest = {"rows": 3, "source_flags": clean.DEFAULT_SOURCE_FLAGS,
        "files": {"source_flags.npy": {"bytes": path.stat().st_size, "sha256": audit._file_sha(path)}}}
    (catalog / "manifest.json").write_text(json.dumps(manifest))
    raw = _old()
    for row in raw["candidates"]:
        if row["catalog_row_id"] is not None:
            row["catalog_row_id"] = {17: 0, 20: 1}[row["catalog_row_id"]]
    contexts = tmp_path / "contexts"
    ctx = contexts / "fold_0" / "EXPANDED" / "context.json"
    ctx.parent.mkdir(parents=True)
    records = {"PRIVATE_QUERY_DO_NOT_EXPORT": raw}
    ctx.write_text(json.dumps({"features": records, "features_sha256": audit._digest(records),
        "query_ids": list(records), "complete_network_context": True, "actual_cuda_evidence": False}, sort_keys=True))
    original_bytes = ctx.read_bytes()
    # Real producer serialization alphabetizes object fields; the declared
    # feature_names array is the authoritative column order after digest check.
    saved = json.loads(original_bytes)["features"]["PRIVATE_QUERY_DO_NOT_EXPORT"]
    assert list(saved["candidates"][0]["features"]) != saved["feature_names"]
    with pytest.raises(ValueError, match="ordering"):
        old.feature_matrix(saved)
    result = audit.audit(catalog, contexts)
    assert ctx.read_bytes() == original_bytes
    assert result["catalogue"]["external_source_count_zero_catalogue_rows"] == 2
    assert result["catalogue"]["raw_source_flags_zero_rows"] == 0
    assert result["contexts"][0]["legacy_catalogue_and_source_count_zero"] == 1
    assert result["contexts"][0]["actual_query_records_train_toggle_verified"] == 1
    assert result["contexts"][0]["cached_vs_catalogue_raw_flags_mismatch"] == 0
    assert result["complete_fivefold_four_view_contexts"] is False
    text = json.dumps(result)
    assert "PRIVATE_QUERY_DO_NOT_EXPORT" not in text and "A" * 14 not in text and "CCO" not in text
    assert result["stage5_finetuning_or_full_cv_completed"] is False


def test_order_restoration_refuses_missing_extra_or_wrong_declared_columns():
    record = json.loads(json.dumps(_old(), sort_keys=True))
    restored = audit._ordered_legacy_record(record)
    assert np.array_equal(old.feature_matrix(restored), old.feature_matrix(_old()))
    for mode in ("missing", "extra", "declared"):
        wrong = deepcopy(record)
        if mode == "missing":
            wrong["candidates"][0]["features"].pop("in_train")
        elif mode == "extra":
            wrong["candidates"][0]["features"]["invented_feature"] = 0
        else:
            wrong["feature_names"] = sorted(wrong["feature_names"])
        with pytest.raises(ValueError):
            audit._ordered_legacy_record(wrong)
