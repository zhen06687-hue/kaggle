"""Real evaluation contracts, exercised with small CPU-only synthetic fixtures."""
import json
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from src.chemistry.official_identity import canonicalize_smiles_to_ik14
from src.pipeline.stage3 import audit_training_exclusions, write_json
from src.pipeline.stage3_evaluation import (
    Candidate, FoldCandidatePolicy, OriginalCandidateCatalogue, collect_query_features,
    collate_observed, database_candidates, load_query_groups, rank_feature_rows,
    summarize_oof, tune_nested_fusion, validate_checkpoint_provenance,
)
from src.utils.artifacts import sha256_file

BENZENE = "c1ccccc1"
ETHANOL = "CCO"
CAFFEINE = "Cn1c(=O)c2c(ncn2C)n(C)c1=O"


def _mass(smiles):
    return float(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(smiles)))


def _observed(mass):
    return [{"precursor_mz": mass + 1.007276452, "adduct": "[M+H]+", "ionization_mode": "positive",
             "ms2_mzs": [20., 30.], "ms2_normalized_intensities": [.3, 1.], "collision_energy_ev": [10.]}]


def _fold(tmp_path, originals, *, blacklisted=(), truth=None):
    tmp_path.mkdir(exist_ok=True, parents=True)
    pl.DataFrame({"normalized_smiles": originals,
                  "tautomer_inchikey14": [canonicalize_smiles_to_ik14(s) for s in originals],
                  "exact_neutral_mass": [_mass(s) for s in originals]}).write_parquet(tmp_path / "candidate_structures.parquet")
    pl.DataFrame({"tautomer_inchikey14": list(blacklisted)}, schema={"tautomer_inchikey14": pl.String}).write_parquet(tmp_path / "forbidden_candidate_keys.parquet")
    truth = truth or [{"normalized_smiles": ETHANOL, "tautomer_inchikey14": canonicalize_smiles_to_ik14(ETHANOL),
                       "novelty_class": 2, "molecule_id": "query"}]
    pl.DataFrame(truth).write_parquet(tmp_path / "ground_truth.parquet")
    return tmp_path


class FakeRetriever:
    provenance = {"excluded_training_folds": [0]}
    def score(self, observed, candidates):
        assert not any(set(row) & {"normalized_smiles", "exact_neutral_mass", "molecular_formula"} for row in observed)
        return np.asarray([[.2, .3] for _ in candidates]).reshape((-1, 2))


def test_query_groups_project_before_materializing_and_keep_raw_row_ids(tmp_path):
    raw = tmp_path / "raw.parquet"
    pq.write_table(pa.table({"precursor_mz": [80., 150., 200.], "adduct": ["[M+H]+"] * 3,
                            "ms2_mzs": [[10.]] * 3, "ms2_normalized_intensities": [[1.]] * 3,
                            "exact_neutral_mass": [-123.] * 3, "normalized_smiles": ["secret"] * 3,
                            "molecular_formula": ["secret"] * 3}), raw, row_group_size=1)
    indices = pl.DataFrame({"row_id": [2, 0], "molecule_id": ["a", "b"]})
    groups = load_query_groups(raw, indices)
    assert groups["a"][0]["precursor_mz"] == 200.
    assert groups["b"][0]["precursor_mz"] == 80.
    assert all("exact_neutral_mass" not in row for rows in groups.values() for row in rows)
    with pytest.raises(ValueError, match="missing"):
        load_query_groups(raw, pl.DataFrame({"row_id": [3], "molecule_id": ["x"]}))


def test_original_contrast_retains_actual_fold_table_without_expanded_db_intersection(tmp_path):
    folder = _fold(tmp_path / "fold_0", [BENZENE])
    originals = OriginalCandidateCatalogue(folder / "candidate_structures.parquet")
    policy = FoldCandidatePolicy(folder)
    candidates, masses = database_candidates(_observed(_mass(BENZENE)), originals, policy)
    assert [c.smiles for c in candidates] == [BENZENE]
    assert masses and candidates[0].key == canonicalize_smiles_to_ik14(BENZENE)


def test_database_blacklist_decodes_final_serialized_alias_not_claimed_legacy_key(tmp_path):
    official = canonicalize_smiles_to_ik14(BENZENE)
    folder = _fold(tmp_path / "fold_0", ["C1=CC=CC=C1"], blacklisted=[official],
                   truth=[{"normalized_smiles": BENZENE, "tautomer_inchikey14": "LEGACYKEYXXXXX", "novelty_class": 3, "molecule_id": "q"}])
    originals = OriginalCandidateCatalogue(folder / "candidate_structures.parquet")
    policy = FoldCandidatePolicy(folder)
    candidates, _ = database_candidates(_observed(_mass(BENZENE)), originals, policy)
    assert candidates == []
    fake = Candidate(BENZENE, "FAKEKEYXXXXXXX", _mass(BENZENE), "C6H6")
    with pytest.raises(ValueError, match="serialized official"):
        policy.permits(fake)


def test_blacklist_is_not_an_oracle_for_independent_rule_generated_predictions(tmp_path):
    key = canonicalize_smiles_to_ik14(BENZENE)
    folder = _fold(tmp_path / "fold_0", [BENZENE], blacklisted=[key],
        truth=[{"normalized_smiles": BENZENE, "tautomer_inchikey14": key, "novelty_class": 3, "molecule_id": "q"}])
    originals, policy = OriginalCandidateCatalogue(folder / "candidate_structures.parquet"), FoldCandidatePolicy(folder)
    def stage2(observed):
        return [{"smiles": BENZENE, "fused_score": .8,
                 "candidate_origin": "generated_from_allowed_reference_parent"}]
    result = collect_query_features(_observed(_mass(BENZENE)), originals, policy, FakeRetriever(), stage2_predictor=stage2)
    assert len(result["candidates"]) == 1
    row = result["candidates"][0]
    assert row["independently_generated"] and not row["database_candidate"]
    assert rank_feature_rows(result, {"stage2": 1.}) == [BENZENE]
    with pytest.raises(ValueError, match="unavailable"):
        rank_feature_rows(result, {"formula": 1.})


def _feature(fold, *, exclusions=None, formula_exclusions=None):
    candidates = [{"smiles": BENZENE, "key": canonicalize_smiles_to_ik14(BENZENE),
                   "features": {"stage2": 0., "cosine": .9, "fingerprint": .8, "formula": 0., "np_prior": .5},
                   "database_candidate": True, "independently_generated": False},
                  {"smiles": ETHANOL, "key": canonicalize_smiles_to_ik14(ETHANOL),
                   "features": {"stage2": 1., "cosine": .1, "fingerprint": .2, "formula": 0., "np_prior": .5},
                   "database_candidate": True, "independently_generated": False}]
    active = ["stage2", "cosine", "fingerprint", "np_prior"]
    if formula_exclusions is not None:
        active.append("formula")
    return {"fold": fold, "molecule_id": f"q{fold}", "truth_smiles": BENZENE,
            "novelty_class": fold % 3 + 1, "is_natural_product_example": fold == 0,
            "features": {"candidates": candidates, "active_features": active,
                         "checkpoint_provenance": {"excluded_training_folds": exclusions or [fold]},
                         "formula_checkpoint_provenance": {"excluded_training_folds": formula_exclusions or []}}}


def test_nested_fusion_rejects_ordinary_other_fold_models_containing_outer_supervision():
    with pytest.raises(ValueError, match="outer/inner"):
        tune_nested_fusion([_feature(1)], 0, trials=2)
    with pytest.raises(ValueError, match="Reporting fold labels"):
        tune_nested_fusion([_feature(0)], 0, trials=2)
    with pytest.raises(ValueError, match="Nested formula"):
        tune_nested_fusion([_feature(1, exclusions=[0, 1], formula_exclusions=[1])], 0, trials=2)
    weights, audit = tune_nested_fusion([_feature(1, exclusions=[0, 1])], 0, trials=2)
    assert weights["cosine"] == 1.
    assert audit["outer_labels_used"] == 0 and audit["required_model_exclusions_verified"]


def test_full_oof_requires_all_checkpoints_counts_and_np_subset():
    records = [_feature(fold) for fold in range(5)]
    for row, truth in zip(records, [BENZENE, ETHANOL, CAFFEINE, "CCCO", "CC(C)O"]):
        row["truth_smiles"] = truth
        row["features"]["candidates"][0].update(smiles=truth, key=canonicalize_smiles_to_ik14(truth))
        row["features"]["candidates"][1].update(smiles="CC(=O)O", key=canonicalize_smiles_to_ik14("CC(=O)O"))
    weights = {fold: {"cosine": 1.} for fold in range(5)}
    result = summarize_oof(records, weights, expected_molecules=5, expected_np=1)
    assert result["overall"]["mrr_at_25"] == 1.
    assert result["coverage"]["database_covered_queries"] == 5
    with pytest.raises(ValueError, match="all five"):
        summarize_oof(records[:-1], weights, expected_molecules=5)
    with pytest.raises(ValueError, match="natural-product"):
        summarize_oof(records, weights, expected_molecules=5, expected_np=250)


def test_collate_observed_ignores_poisoned_labels_and_preserves_ce_metadata():
    spectra = _observed(200.)
    tensors = collate_observed(spectra)
    poisoned = [dict(spectra[0], exact_neutral_mass=-999., normalized_smiles="secret", molecular_formula="secret")]
    again = collate_observed(poisoned)
    assert all(torch.equal(tensors[key], again[key]) for key in tensors)
    assert tensors["metadata"][0, 0, 2].item() == pytest.approx(.1)


def _training_fixture(tmp_path):
    cv = tmp_path / "cv"
    for fold in range(2):
        folder = cv / f"fold_{fold}"
        folder.mkdir(parents=True)
        # Both folds exclude their held-out query, while row2 is shared training.
        pl.DataFrame({"row_id": [1, 2] if fold == 0 else [0, 2]}).write_parquet(folder / "train_indices.parquet")
        pl.DataFrame({"row_id": [fold], "molecule_id": [f"q{fold}"]}).write_parquet(folder / "query_indices.parquet")
        smile = [BENZENE, ETHANOL][fold]
        pl.DataFrame({"normalized_smiles": [smile], "tautomer_inchikey14": [canonicalize_smiles_to_ik14(smile)],
                      "novelty_class": [2], "molecule_id": [f"q{fold}"]}).write_parquet(folder / "ground_truth.parquet")
    smiles = [BENZENE, ETHANOL, CAFFEINE]
    metadata = tmp_path / "meta.parquet"
    pl.DataFrame({"row_id": [0, 1, 2], "is_clean": [True] * 3,
                  "tautomer_inchikey14": [canonicalize_smiles_to_ik14(s) for s in smiles],
                  "normalized_smiles": smiles, "spectrum_fingerprint": ["fp0", "fp1", "fp2"],
                  "ingest_lib": ["enveda-180", "enveda-180", "gnps"], "instrument_type": ["timsTOF", "timsTOF", "qtof"]}).write_parquet(metadata)
    return cv, metadata


def test_nested_training_manifests_intersect_rows_and_checkpoint_binds_to_exact_audit(tmp_path):
    cv, metadata = _training_fixture(tmp_path)
    molecules, audit = audit_training_exclusions(metadata, cv, [0, 1], tmp_path / "nested")
    assert len(molecules) == 1 and molecules[0].row_ids == [2]
    assert audit["excluded_training_folds"] == [0, 1]
    audit_path = tmp_path / "audit.json"
    write_json(audit_path, audit)
    checkpoint = tmp_path / "model.pt"
    raw = tmp_path / "raw.parquet"
    raw.write_bytes(b"raw-spectra-ordered-fixture")
    cache_manifest = tmp_path / "observed_cache.json"
    write_json(cache_manifest, {"raw_sha256": sha256_file(raw)})
    binding = {"training_audit_sha256": sha256_file(audit_path), "train_indices_sha256": audit["train_indices_sha256"],
               "metadata_sha256": sha256_file(metadata), "excluded_training_folds": [0, 1],
               "raw_train_sha256": sha256_file(raw), "observed_cache_manifest_sha256": sha256_file(cache_manifest)}
    torch.save({"training_provenance": binding}, checkpoint)
    result = validate_checkpoint_provenance(checkpoint, audit_path, cv_root=cv, metadata_path=metadata, raw_train_path=raw,
        observed_cache_manifest_path=cache_manifest, excluded_folds=[0, 1], train_indices_path=audit["training_indices_path"])
    assert result["excluded_training_folds"] == [0, 1]
    assert result["raw_train_sha256"] == sha256_file(raw)
    other_raw = tmp_path / "different_raw.parquet"
    other_raw.write_bytes(b"different-row-order")
    with pytest.raises(ValueError, match="raw spectrum"):
        validate_checkpoint_provenance(checkpoint, audit_path, cv_root=cv, metadata_path=metadata,
            raw_train_path=other_raw, excluded_folds=[0, 1], train_indices_path=audit["training_indices_path"])
    other_cache = tmp_path / "different_cache.json"
    write_json(other_cache, {"raw_sha256": sha256_file(raw), "different_preprocessing": True})
    with pytest.raises(ValueError, match="cache manifest"):
        validate_checkpoint_provenance(checkpoint, audit_path, cv_root=cv, metadata_path=metadata,
            raw_train_path=raw, observed_cache_manifest_path=other_cache,
            excluded_folds=[0, 1], train_indices_path=audit["training_indices_path"])
    # Identical model shape and a valid audit cannot establish matching training.
    torch.save({"training_provenance": {**binding, "excluded_training_folds": [1]}}, checkpoint)
    with pytest.raises(ValueError, match="not bound"):
        validate_checkpoint_provenance(checkpoint, audit_path, cv_root=cv, metadata_path=metadata, raw_train_path=raw,
            observed_cache_manifest_path=cache_manifest, excluded_folds=[0, 1], train_indices_path=audit["training_indices_path"])
    with pytest.raises(ValueError, match="actual training-row"):
        validate_checkpoint_provenance(checkpoint, audit_path, cv_root=cv, metadata_path=metadata, raw_train_path=raw,
            observed_cache_manifest_path=cache_manifest, excluded_folds=[0, 1])


def test_real_towers_score_candidates_on_cpu_end_to_end():
    from src.models.jestr_mist_retriever import HierarchicalSpectrumEncoder, MolecularGraphEncoder
    from src.pipeline.stage3_evaluation import RetrieverPredictor, candidate_from_smiles
    torch.manual_seed(3)
    spectrum = HierarchicalSpectrumEncoder(d_model=32, num_layers=1, aggregation_layers=1, dropout=0.)
    molecule = MolecularGraphEncoder(hidden=32, layers=1)
    predictor = RetrieverPredictor(spectrum, molecule, provenance={"excluded_training_folds": [0]})
    scores = predictor.score(_observed(_mass(BENZENE)), [candidate_from_smiles(BENZENE)])
    assert scores.shape == (1, 2) and np.isfinite(scores).all()
    assert -1 <= scores[0, 0] <= 1 and 0 <= scores[0, 1] <= 1


def test_smoke_checkpoint_cannot_be_counted_as_trained_reporting_fold(tmp_path):
    from src.pipeline.stage3_evaluation import RetrieverPredictor
    checkpoint = tmp_path / "smoke.pt"
    torch.save({"config": {"smoke_seconds": 120.}, "completed_phases": []}, checkpoint)
    with pytest.raises(ValueError, match="smoke or incomplete"):
        RetrieverPredictor.from_checkpoint(checkpoint, provenance={"checkpoint_sha256": sha256_file(checkpoint)})


def test_offline_runner_uses_actual_ids_and_all_ten_submission_assertions(tmp_path):
    from src.pipeline.stage3_evaluation import run_offline_inference
    folder = _fold(tmp_path / "fold_0", [BENZENE])
    originals = OriginalCandidateCatalogue(folder / "candidate_structures.parquet")
    rows = [dict(_observed(_mass(BENZENE))[0], molecule_id=name,
                 normalized_smiles="secret", exact_neutral_mass=-999.) for name in ["real_a", "real_b"]]
    test = tmp_path / "test.parquet"
    pq.write_table(pa.Table.from_pylist(rows), test)
    output = tmp_path / "submission.csv"
    result = run_offline_inference(test, output, originals, FakeRetriever(), weights={"cosine": 1.}, expected_molecules=2)
    assert result["test_molecules"] == 2 and result["submission_validation"]["assertions_count"] == 10
    assert result["submission_validation"]["all_passed"]
    assert not result["network_isolation_verified"] and not result["kaggle_submitted"]
    assert set(pl.read_csv(output)["molecule_id"]) == {"real_a", "real_b"}


def test_stage2_only_ablation_never_pads_with_zero_evidence_database_rows():
    row = _feature(0)
    assert rank_feature_rows(row["features"], {"stage2": 1., "cosine": 0.}) == [ETHANOL]
    row["features"]["candidates"] = [row["features"]["candidates"][0]]
    assert rank_feature_rows(row["features"], {"stage2": 1.}) == []


def test_formula_probability_lookup_is_element_count_invariant(tmp_path):
    # RDKit uses Hill order C/H/Cl/N; the formula generator's supported element
    # order can spell the same counts C/H/N/Cl. String equality loses evidence.
    smile = "NCCCl"
    folder = _fold(tmp_path / "fold_0", [smile])
    originals = OriginalCandidateCatalogue(folder / "candidate_structures.parquet")
    class Formula:
        provenance = {"excluded_training_folds": [0]}
        def predict(self, observed):
            return {"status": "ok", "probabilities": {"C2H6NCl": .7}, "diagnostics": {}}
    record = collect_query_features(_observed(_mass(smile)), originals, FoldCandidatePolicy(folder), FakeRetriever(), formula_predictor=Formula())
    assert record["candidates"][0]["features"]["formula"] == pytest.approx(.7)


def test_runner_loads_requested_query_folds_with_one_raw_scan(tmp_path, monkeypatch):
    from scripts import evaluate_stage3 as script
    cv, metadata = _training_fixture(tmp_path)
    raw = tmp_path / "raw_queries.parquet"
    pq.write_table(pa.Table.from_pylist([dict(_observed(mass)[0]) for mass in [80., 100., 200.]]), raw)
    runner = script.EvaluationRunner.__new__(script.EvaluationRunner)
    runner.cv, runner.raw, runner.metadata = cv, raw, metadata
    runner.spec = {"folds": [{"fold": 0}, {"fold": 1}], "nested": []}
    runner._groups, runner._truth, runner._np = {}, {}, {}
    real_loader, calls = script.load_query_groups, []
    def counted_loader(*args, **kwargs):
        calls.append(1)
        return real_loader(*args, **kwargs)
    monkeypatch.setattr(script, "load_query_groups", counted_loader)
    first, _, _ = runner.queries(0)
    second, _, _ = runner.queries(1)
    assert list(first) == ["q0"] and list(second) == ["q1"]
    assert first["q0"][0]["precursor_mz"] == pytest.approx(81.007276452)
    assert len(calls) == 1


def test_runner_reuses_nested_fold_context_and_metadata_alias_scan(tmp_path, monkeypatch):
    from scripts import evaluate_stage3 as script
    cv, metadata = _training_fixture(tmp_path)
    for fold in [0, 1]:
        folder = cv / f"fold_{fold}"
        pl.DataFrame({"row_id": [0, 1, 2]}).write_parquet(folder / "reference_indices.parquet")
        pl.DataFrame({"tautomer_inchikey14": [canonicalize_smiles_to_ik14(s) for s in [BENZENE, ETHANOL, CAFFEINE]]}).write_parquet(folder / "candidate_structures.parquet")
    class Library:
        metadata = pl.DataFrame({"tautomer_inchikey14": [canonicalize_smiles_to_ik14(s) for s in [BENZENE, ETHANOL, CAFFEINE]]})
        calls = 0
        def prepare_reference_mask(self, ids):
            self.calls += 1
            return np.ones(3, dtype=bool)
    runner = script.EvaluationRunner.__new__(script.EvaluationRunner)
    runner.cv, runner.metadata, runner.stage2_library = cv, metadata, Library()
    runner._stage2_contexts, runner._validation_keys = {}, {}
    runner._reference_masks, runner._legacy_candidate_keys, runner._stage2_predictions = {}, {}, {}
    runner.stage2_configs = {"0": {}, "1": {}}
    real_read, metadata_reads = pl.read_parquet, []
    def counted_read(path, *args, **kwargs):
        if Path(path) == metadata:
            metadata_reads.append(1)
        return real_read(path, *args, **kwargs)
    monkeypatch.setattr(pl, "read_parquet", counted_read)
    runner.stage2_predictor(1, 0, "first")
    runner.stage2_predictor(1, 0, "second")
    assert len(runner._stage2_contexts) == 1
    assert runner.stage2_library.calls == 2
    assert len(metadata_reads) == 1


def test_all_clean_release_audit_requires_completed_same_input_cv_and_never_becomes_oof(tmp_path):
    from src.pipeline.stage3 import audit_production_training
    from src.pipeline.stage3_evaluation import validate_release_checkpoint_provenance, RetrieverPredictor
    cv, metadata = _training_fixture(tmp_path)
    raw = tmp_path / "raw.parquet"
    raw.write_bytes(b"fixture raw identity")
    raw_sha = sha256_file(raw)
    report = {"status": "STAGE3_NESTED_OOF_EVALUATED", "full_five_fold_cv_completed": True,
              "nested_fusion_completed": True, "metadata_sha256": sha256_file(metadata),
              "raw_train_sha256": raw_sha, "candidate_contrasts": {contrast: {"ablations": {"nested_fusion": {
                  "overall": {"molecules": 1250, "mrr_at_25": .25}, "natural_products": {"molecules": 250}}}}
                  for contrast in ("original", "expanded")}}
    selection = tmp_path / "selection.json"
    write_json(selection, report)
    output = tmp_path / "production"
    molecules, audit = audit_production_training(metadata, output, cv_selection_report_path=selection, raw_train_sha256=raw_sha)
    assert sum(len(m.row_ids) for m in molecules) == 3
    assert audit["train_spectra"] == 3 and audit["validation_molecules"] == 0
    assert audit["excluded_training_folds"] == [] and audit["training_scope"] == "all_clean_release"
    audit_path = output / "production_training_audit.json"
    write_json(audit_path, audit)
    cache_manifest = tmp_path / "cache.json"
    write_json(cache_manifest, {"raw_sha256": raw_sha})
    binding = {"purpose": "production_all_clean", "training_scope": "all_clean_release", "excluded_training_folds": [],
               "training_audit_sha256": sha256_file(audit_path), "train_indices_sha256": audit["train_indices_sha256"],
               "metadata_sha256": sha256_file(metadata), "raw_train_sha256": raw_sha,
               "observed_cache_manifest_sha256": sha256_file(cache_manifest), "cv_selection_report_sha256": sha256_file(selection)}
    checkpoint = output / "retriever_weights.pt"
    torch.save({"training_provenance": binding, "config": {}}, checkpoint)
    proof = validate_release_checkpoint_provenance(checkpoint, audit_path, metadata_path=metadata, raw_train_path=raw,
        train_indices_path=audit["training_indices_path"], cv_selection_report_path=selection,
        observed_cache_manifest_path=cache_manifest)
    assert proof["training_rows"] == 3 and proof["training_scope"] == "all_clean_release"
    with pytest.raises(ValueError, match="explicit verified release"):
        RetrieverPredictor.from_checkpoint(checkpoint, provenance=proof)
    pl.DataFrame({"row_id": [2]}).write_parquet(output / "incomplete.parquet")
    with pytest.raises(ValueError, match="every actual clean"):
        validate_release_checkpoint_provenance(checkpoint, audit_path, metadata_path=metadata, raw_train_path=raw,
            train_indices_path=output / "incomplete.parquet", cv_selection_report_path=selection)
    report["nested_fusion_completed"] = False
    write_json(selection, report)
    with pytest.raises(ValueError, match="completed strict CV"):
        audit_production_training(metadata, tmp_path / "bad", cv_selection_report_path=selection, raw_train_sha256=raw_sha)


def test_nested_stage2_features_use_outer_frozen_fit_and_ignore_inner_fit_mutation(tmp_path, monkeypatch):
    from scripts import evaluate_stage3 as script
    import src.pipeline.stage2 as pipeline
    cv, metadata = _training_fixture(tmp_path)
    keys = [canonicalize_smiles_to_ik14(s) for s in [BENZENE, ETHANOL, CAFFEINE]]
    for fold in [0, 1]:
        folder = cv / f"fold_{fold}"
        pl.DataFrame({"row_id": [0, 1, 2]}).write_parquet(folder / "reference_indices.parquet")
        pl.DataFrame({"tautomer_inchikey14": keys}).write_parquet(folder / "candidate_structures.parquet")
    class Library:
        metadata = pl.DataFrame({"tautomer_inchikey14": keys})
        def prepare_reference_mask(self, ids):
            return np.ones(3, dtype=bool)
    runner = script.EvaluationRunner.__new__(script.EvaluationRunner)
    runner.cv, runner.metadata, runner.stage2_library = cv, metadata, Library()
    runner._stage2_contexts, runner._validation_keys = {}, {}
    runner._reference_masks, runner._legacy_candidate_keys, runner._stage2_predictions = {}, {}, {}
    runner.stage2_configs = {
        "0": {"weights": {"entropy": .123, "sqrt_cosine": .321}, "analog_weight": .37, "mass_ppm": 13.},
        "1": {"weights": {"entropy": .987, "sqrt_cosine": .001}, "analog_weight": .99, "mass_ppm": 29.}}
    captured = []
    def collect(observed, library, allowed, *, candidate_keys, config, enable_analog):
        captured.append({"config": dict(config), "allowed": allowed.copy()})
        return {}
    monkeypatch.setattr(pipeline, "collect_molecule_features", collect)
    monkeypatch.setattr(pipeline, "rank_feature_candidates", lambda *args, **kwargs: [])
    runner.stage2_predictor(1, 0, "first")(_observed(200.))
    runner.stage2_configs["1"]["weights"]["entropy"] = 1000.
    runner.stage2_configs["1"]["analog_weight"] = 1000.
    runner._stage2_contexts.clear()
    runner.stage2_predictor(1, 0, "second")(_observed(200.))
    runner.stage2_predictor(0, None, "outer")(_observed(200.))
    assert [r["config"]["analog_weight"] for r in captured] == [.37, .37, .37]
    assert [r["config"]["weights"]["entropy"] for r in captured] == [.123, .123, .123]
    assert all(r["config"]["mass_ppm"] == 13. for r in captured)
    # Reporting-fold identities are absent in inner contexts, while the outer
    # context retains the independent reference rows permitted by its own mask.
    assert not captured[0]["allowed"][0] and not captured[1]["allowed"][0]
    assert captured[2]["allowed"][0]


def test_remote_eval_opts_into_verified_disk_cache_and_large_lru_without_changing_features(tmp_path):
    from scripts.evaluate_stage3 import EvaluationRunner
    from src.data.stage3_graph_cache import GraphByteCache
    from src.models import jestr_mist_retriever as graphs
    old_capacity = graphs.molecular_graph_cache_info().maxsize
    graphs.configure_molecular_graph_disk_cache(None)
    graphs.clear_molecular_graph_cache()
    baseline = graphs.molecular_graph_batch([ETHANOL, BENZENE])
    directory = tmp_path / 'mechanical_graph_cache'
    features = graphs._immutable_molecular_features.__wrapped__(ETHANOL, False, True, graphs.GRAPH_FEATURE_SCHEMA_VERSION)
    with GraphByteCache(directory) as cache:
        cache.put(ETHANOL, False, True, graphs.GRAPH_FEATURE_SCHEMA_VERSION, features)
    write_json(directory / 'prebuild_manifest.json', {'fixture': True, 'learned_features': False})
    graphs.clear_molecular_graph_cache()
    runner = EvaluationRunner.__new__(EvaluationRunner)
    runner.spec = {'mechanical_graph_cache': 'mechanical_graph_cache'}
    runner.base, runner._mechanical_cache_config = tmp_path, None
    try:
        runner.configure_mechanical_graph_cache()
        first = graphs.molecular_graph_batch([ETHANOL, BENZENE])
        second = graphs.molecular_graph_batch([ETHANOL, BENZENE])
        assert all(torch.equal(baseline[key], first[key]) and torch.equal(first[key], second[key]) for key in baseline)
        report = runner.mechanical_cache_report()
        assert report['graph_cache_size'] == report['final_lru']['maxsize'] == 300000
        assert report['disk_delta'] == {'hits': 2, 'misses': 2, 'writes': 0}
        assert report['lru_delta'] == {'hits': 1, 'misses': 1}
        assert report['prebuild_manifest_sha256'] == sha256_file(directory / 'prebuild_manifest.json')
        assert report['final_disk']['read_only'] and not report['learned_features_cached']
        assert report['final_disk']['source_bindings']
    finally:
        graphs.configure_molecular_graph_disk_cache(None)
        graphs.configure_molecular_graph_cache(maxsize=old_capacity)


def test_eval_without_remote_cache_manifest_options_does_not_change_default_cache(tmp_path, monkeypatch):
    from scripts.evaluate_stage3 import EvaluationRunner
    from src.models import jestr_mist_retriever as graphs
    def forbidden(*args, **kwargs):
        pytest.fail('Default/offline evaluation must not reconfigure the graph cache')
    monkeypatch.setattr(graphs, 'configure_molecular_graph_cache', forbidden)
    monkeypatch.setattr(graphs, 'configure_molecular_graph_disk_cache', forbidden)
    runner = EvaluationRunner.__new__(EvaluationRunner)
    runner.spec, runner.base, runner._mechanical_cache_config = {}, tmp_path, None
    runner.configure_mechanical_graph_cache()
    assert runner.mechanical_cache_report() is None
