"""Stage 2 boundary tests: raw query projection, fold masks and de novo output."""

from types import SimpleNamespace
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import polars as pl

from scripts.run_stage2 import load_query_spectra, nested_reference_mask
from src.pipeline.stage2 import collect_molecule_features, configuration, rank_feature_candidates


FORBIDDEN_QUERY_FIELDS = {
    "exact_neutral_mass", "molecular_formula", "normalized_smiles",
    "tautomer_inchikey14", "inchikey14", "precursor_error_ppm",
}


def test_raw_query_loader_preserves_row_ids_across_batches_and_never_loads_labels(tmp_path):
    n_rows = 8200
    raw = tmp_path / "train.parquet"
    pq.write_table(pa.table({
        "precursor_mz": 100.0 + np.arange(n_rows) / 1000.0,
        "adduct": ["[M+H]+"] * n_rows,
        "ionization_mode": ["positive"] * n_rows,
        "ms2_mzs": [[30.0, 50.0]] * n_rows,
        "ms2_normalized_intensities": [[0.5, 0.5]] * n_rows,
        "exact_neutral_mass": [99999.0] * n_rows,
        "molecular_formula": ["secret_label"] * n_rows,
        "normalized_smiles": ["secret_structure"] * n_rows,
        "tautomer_inchikey14": ["secret_key"] * n_rows,
        "precursor_error_ppm": [-1234.0] * n_rows,
    }), raw, row_group_size=8192)
    selected = [1, 8191, 8192, 8199]
    loaded = load_query_spectra(raw, selected + [8192])
    assert sorted(loaded) == selected
    for row_id, record in loaded.items():
        assert record["precursor_mz"] == pytest.approx(100.0 + row_id / 1000.0)
        assert not (set(record) & FORBIDDEN_QUERY_FIELDS)
    with pytest.raises(AssertionError, match="Missing query raw rows"):
        load_query_spectra(raw, [n_rows])


def test_fold_masks_cover_every_library_path_but_generated_predictions_remain_allowed(monkeypatch):
    import src.analog.analog_propagation as analog

    mask = np.array([False, True, False])
    allowed_keys = {"OK_PARENT"}
    calls = []
    generated_key = "LFQSCWFLJHTTHZ"  # Ethanol is deliberately absent from the fold database.

    class RestrictedLibrary:
        def _check(self, kind, spectra, allowed_reference_ids, candidate_keys):
            assert allowed_reference_ids is mask
            assert candidate_keys is allowed_keys
            assert all(not (set(row) & FORBIDDEN_QUERY_FIELDS) for row in spectra)
            calls.append(kind)

        def search(self, spectra, allowed_reference_ids, *, candidate_keys, **kwargs):
            self._check("exact", spectra, allowed_reference_ids, candidate_keys)
            return []

        def search_analog_parents(self, spectra, allowed_reference_ids, specs, *, candidate_keys, **kwargs):
            self._check("analog_parent", spectra, allowed_reference_ids, candidate_keys)
            return [{"normalized_smiles": "CO", "tautomer_inchikey14": "OK_PARENT",
                     "transform_id": "methyl", "components": {"modified_entropy": 0.9}}]

        def nearest_mass_candidates(self, spectra, allowed_reference_ids, *, candidate_keys, **kwargs):
            self._check("fallback", spectra, allowed_reference_ids, candidate_keys)
            return [{"normalized_smiles": "CO", "tautomer_inchikey14": "OK_PARENT"}]

    def products(parent_smiles, target_neutral_mass, *, query_spectra, **kwargs):
        assert parent_smiles == "CO" and target_neutral_mass > 0
        assert all(not (set(row) & FORBIDDEN_QUERY_FIELDS) for row in query_spectra)
        # No query truth or forbidden-key oracle is an enumeration argument.
        assert not ({"truth_key", "forbidden_candidate_keys"} & set(kwargs))
        return [{"smiles": "CCO", "tautomer_inchikey14": generated_key}]

    monkeypatch.setattr(analog, "transformation_specs", lambda: [SimpleNamespace(id="methyl")])
    monkeypatch.setattr(analog, "enumerate_analog_candidates", products)
    query = {"precursor_mz": 47.0491413, "adduct": "[M+H]+", "ionization_mode": "positive",
             "ms2_mzs": [20.0, 30.0], "ms2_normalized_intensities": [0.4, 0.6],
             "base_peak_intensity": 1000.0}
    contaminated = dict(query, **{key: "hidden_truth" for key in FORBIDDEN_QUERY_FIELDS})
    features = collect_molecule_features([contaminated], RestrictedLibrary(), mask,
                                        candidate_keys=allowed_keys)
    assert calls == ["exact", "exact", "analog_parent", "fallback"]
    assert features["generated"]
    assert all(row["known_structure_prior"] == 0 for row in features["generated"])
    predictions = rank_feature_candidates(features)
    assert predictions[0]["tautomer_inchikey14"] == generated_key
    assert predictions[0]["candidate_origin"] == "generated_from_allowed_reference_parent"
    # Replacing every hidden annotation leaves the entire inference result unchanged.
    assert features == collect_molecule_features([query], RestrictedLibrary(), mask,
                                                candidate_keys=allowed_keys)


def test_nested_reference_intersection_cannot_reintroduce_an_outer_blocked_row():
    outer = np.array([True, False, False, False, True, True])
    inner = np.array([True, True, True, True, True, False])
    nested = nested_reference_mask(outer, inner)
    np.testing.assert_array_equal(nested, [True, False, False, False, True, False])
    assert not np.any(nested & ~outer)
    assert not np.any(nested & ~inner)
    with pytest.raises(ValueError):
        nested_reference_mask(np.array([1, 0]), np.array([True, False]))
    with pytest.raises(ValueError):
        nested_reference_mask(outer, inner[:2])


def test_nested_cv_recomputes_exact_features_without_any_outer_molecule_reference(tmp_path, monkeypatch):
    """Exercise the coordinator, including permitted outer Class 1 references.

    Outer evaluation keeps its legitimate independent Class 1 reference. Inner
    tuning must additionally remove that row, not merely intersect fold masks.
    """
    import scripts.run_stage2 as runner

    project = tmp_path / "project"
    artifacts = tmp_path / "artifacts"
    storage = artifacts / "stage2"
    (project / "experiments").mkdir(parents=True)
    (project / "experiments/cv_protocol_summary.json").write_text(json.dumps({
        "all_required_checks_verified": True, "synthetic": False,
        "folds": [{"fold": fold} for fold in range(5)],
    }))
    truth_keys = [f"fold_{fold}_class_{category}" for fold in range(5) for category in (1, 2, 3)]
    reference_keys = truth_keys + ["common_training_molecule"]
    key_universe = set(reference_keys)
    for fold in range(5):
        folder = artifacts / "cv_splits" / f"fold_{fold}"
        folder.mkdir(parents=True)
        molecule_ids = [f"cv{fold}_{category}" for category in (1, 2, 3)]
        pl.DataFrame({"molecule_id": molecule_ids,
                      "novelty_class": [1, 2, 3],
                      "normalized_smiles": ["C" * (fold * 3 + category + 2) for category in (1, 2, 3)],
                      "tautomer_inchikey14": truth_keys[fold * 3:(fold + 1) * 3]}).write_parquet(folder / "ground_truth.parquet")
        pl.DataFrame({"row_id": [fold * 10 + c for c in (1, 2, 3)],
                      "molecule_id": molecule_ids}).write_parquet(folder / "query_indices.parquet")
        # The real Class 1 protocol permits this fold's independently acquired
        # class_1 reference; Class 2/3 references are unavailable.
        ids = [index for index in range(16) if index not in {fold * 3 + 1, fold * 3 + 2}]
        pl.DataFrame({"row_id": ids}).write_parquet(folder / "reference_indices.parquet")
        keys = sorted(key_universe - {truth_keys[fold * 3 + 2]})
        pl.DataFrame({"tautomer_inchikey14": keys}).write_parquet(folder / "candidate_structures.parquet")

    class Library:
        metadata = pl.DataFrame({"tautomer_inchikey14": reference_keys})

        def __init__(self, index):
            pass

        def prepare_reference_mask(self, ids):
            mask = np.zeros(16, dtype=bool)
            mask[ids] = True
            return mask

    collected = []

    def features(spectra, library, allowed, *, candidate_keys, enable_analog, **kwargs):
        query_fold, category = map(int, spectra[0]["spectrum_id"].split(":"))
        assert all(not (set(row) & FORBIDDEN_QUERY_FIELDS) for row in spectra)
        forbidden = set(np.flatnonzero(~allowed).tolist())
        if enable_analog:
            assert forbidden == {query_fold * 3 + 1, query_fold * 3 + 2}
            assert allowed[query_fold * 3]  # Class 1 evaluation reference remains legitimate.
            assert candidate_keys == key_universe - {truth_keys[query_fold * 3 + 2]}
            outer_fold = None
        else:
            assert category == 1
            outer_folds = [f for f in range(5) if set(range(f * 3, f * 3 + 3)) <= forbidden]
            assert len(outer_folds) == 1
            outer_fold = outer_folds[0]
            assert outer_fold != query_fold
            expected = set(range(outer_fold * 3, outer_fold * 3 + 3)) | {query_fold * 3 + 1, query_fold * 3 + 2}
            assert forbidden == expected
            outer_keys = set(truth_keys[outer_fold * 3:outer_fold * 3 + 3])
            assert candidate_keys == key_universe - outer_keys - {truth_keys[query_fold * 3 + 2]}
            assert set(library.metadata.filter(pl.Series(allowed))["tautomer_inchikey14"]).isdisjoint(outer_keys)
        collected.append((outer_fold, query_fold, category, enable_analog))
        candidate = {"smiles": "CCO", "tautomer_inchikey14": "LFQSCWFLJHTTHZ", "components": {"entropy": 0.5}}
        return {"single": [candidate], "multi": [candidate], "generated": [], "fallback": [],
                "test_outer_fold": outer_fold, "test_analog_enabled": enable_analog}

    tuned = []

    def tune(records, trials, seed):
        assert len(records) in (4, 5)
        assert all(row["class"] == 1 for row in records)
        if seed == 142:
            assert {row["fold"] for row in records} == set(range(5))
        else:
            outer_fold = seed - 42
            assert {row["fold"] for row in records} == set(range(5)) - {outer_fold}
            assert all(row["features"]["test_outer_fold"] == outer_fold for row in records)
            assert all(row["features"]["test_analog_enabled"] is False for row in records)
        tuned.append(seed)
        return configuration(), {"class1_molecules": len(records), "trials": trials}

    def queries(raw_train, ids):
        return {row_id: {"spectrum_id": f"{row_id // 10}:{row_id % 10}",
                         "precursor_mz": 100.0, "adduct": "[M+H]+", "ionization_mode": "positive"}
                for row_id in ids}

    monkeypatch.setattr(runner, "PROJECT", project)
    monkeypatch.setattr(runner, "SpectrumLibrary", Library)
    monkeypatch.setattr(runner, "sha256_file", lambda path: "test_digest")
    monkeypatch.setattr(runner, "collect_molecule_features", features)
    monkeypatch.setattr(runner, "load_query_spectra", queries)
    monkeypatch.setattr(runner, "tune", tune)
    args = SimpleNamespace(storage_root=storage, run_id="protocol_test", index=tmp_path / "index",
                           raw_train=tmp_path / "raw.parquet", smoke_test=False, fold=None,
                           features_only=False, trials=1)
    result = runner.run(args)
    assert result["molecules"] == 15
    assert len([row for row in collected if row[3]]) == 15
    assert len([row for row in collected if not row[3]]) == 20
    assert tuned == [42, 43, 44, 45, 46, 142]
    assert result["fixed_default_weights_control"]["overall"]["n_molecules"] == 15


def test_optuna_objective_tunes_exact_fusion_and_keeps_analog_promotion_fixed(monkeypatch):
    import scripts.run_stage2 as runner

    calls = []

    def evaluate(records, config, variant):
        assert variant == "entropy_multi"
        assert config["analog_weight"] == 0.7
        calls.append(variant)
        return [{"rank": 1, "rr": 1.0} for _ in records]

    monkeypatch.setattr(runner, "evaluate", evaluate)
    config, summary = runner.tune([{"class": 1}], trials=2, seed=123)
    assert config["analog_weight"] == 0.7
    assert "analog_weight" not in summary["params"]
    assert calls == ["entropy_multi", "entropy_multi"]


def test_coordinator_evaluates_actual_final_smiles_instead_of_cached_keys(monkeypatch):
    import scripts.run_stage2 as runner

    monkeypatch.setattr(runner, "rank_feature_candidates", lambda *args, **kwargs: [
        {"smiles": "CC(=O)C", "normalized_smiles": "CCN",
         "tautomer_inchikey14": "WRONG_CACHED_CANDIDATE_KEY"},
    ])
    records = [{"fold": 2, "class": 3, "truth_key": "WRONG_LEGACY_TRUTH_KEY",
                "truth_smiles": "C=C(O)C", "features": {}}]
    result = runner.evaluate(records, configuration(), "entropy_multi_analog")
    assert result == [{"fold": 2, "class": 3, "rank": 1, "rr": 1.0}]


def test_coordinator_scoring_keeps_invalid_and_duplicate_guesses_in_rank(monkeypatch):
    import scripts.run_stage2 as runner

    candidates = [{"smiles": value, "tautomer_inchikey14": "LEGACY_TRUTH_KEY"}
                  for value in ("invalid SMILES", "CCN", "CCN", "CC(=O)C")]
    monkeypatch.setattr(runner, "rank_feature_candidates", lambda *args, **kwargs: candidates)
    records = [{"fold": 0, "class": 2, "truth_key": "LEGACY_TRUTH_KEY",
                "truth_smiles": "C=C(O)C", "features": {}}]
    result = runner.evaluate(records, configuration(), "entropy_multi")
    assert result[0]["rank"] == 4
    assert result[0]["rr"] == 0.25


def test_coordinator_rejects_invalid_truth_instead_of_matching_invalid_keys(monkeypatch):
    import scripts.run_stage2 as runner

    monkeypatch.setattr(runner, "rank_feature_candidates", lambda *args, **kwargs: [
        {"smiles": "invalid prediction", "tautomer_inchikey14": None}])
    with pytest.raises(ValueError, match="Ground-truth SMILES"):
        runner.evaluate([{"fold": 0, "class": 1, "truth_key": None,
                          "truth_smiles": "invalid truth", "features": {}}], configuration(), "entropy_single")


def test_optuna_objective_uses_literal_smiles_and_reuses_identity_lru(monkeypatch):
    import scripts.run_stage2 as runner
    from src.chemistry import official_identity

    official_identity._canonicalize_cached.cache_clear()
    monkeypatch.setattr(runner, "rank_feature_candidates", lambda *args, **kwargs: [
        {"smiles": "CCN", "tautomer_inchikey14": "WRONG"},
        {"smiles": "CC(=O)C", "tautomer_inchikey14": "WRONG"},
    ])
    records = [{"fold": 1, "class": 1, "truth_key": "UNRELATED_LEGACY_KEY",
                "truth_smiles": "C=C(O)C", "features": {}}]
    _, summary = runner.tune(records, trials=2, seed=919)
    assert summary["tuning_mrr_at_25"] == 0.5
    cache = official_identity._canonicalize_cached.cache_info()
    assert cache.misses == 3
    assert cache.hits >= 3
