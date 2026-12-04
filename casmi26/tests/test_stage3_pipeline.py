"""Stage 3 observed feature, fold alias and official score boundaries."""
import json
import random

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.pipeline.stage3 import (
    FORBIDDEN_QUERY_FIELDS, HardNegativeIndex, ObservedSpectrumStore, TrainingMolecule,
    audit_fold_training, build_observed_cache, evaluate_rankings, metadata_features,
    sample_training_groups,
)
from src.chemistry.official_identity import canonicalize_smiles_to_ik14


def test_observed_cache_never_loads_labels_and_keeps_raw_row_ids(tmp_path):
    raw = tmp_path / "raw.parquet"
    pq.write_table(pa.table({
        "precursor_mz": [150., 250., 350.],
        "ms2_mzs": [[20., 40.], [10., 500., 100.], []],
        "ms2_normalized_intensities": [[.1, 1.], [1., .1, .3], []],
        "adduct": ["[M+H]+"] * 3,
        "ionization_mode": ["positive"] * 3,
        "collision_energy_ev": [[10., 20.], [30.], []],
        "exact_neutral_mass": [-999.] * 3,
        "normalized_smiles": ["secret"] * 3,
        "molecular_formula": ["SECRET"] * 3,
    }), raw, row_group_size=1)
    report = build_observed_cache(raw, tmp_path / "cache", batch_size=1)
    assert not (FORBIDDEN_QUERY_FIELDS & set(report["observed_columns"]))
    assert report["rows"] == 3 and report["peaks"] == 4
    store = ObservedSpectrumStore(tmp_path / "cache", verify_hashes=True)
    assert store.spectrum(1)["mz"].tolist() == [10., 100.]
    assert store.spectrum(1)["precursor_mz"] == 250.
    assert len(store.spectrum(2)["mz"]) == 0
    with pytest.raises(IndexError):
        store.spectrum(3)
    with pytest.raises(ValueError, match="empty"):
        store.collate([[2]])
    tensors = store.collate([[0, 1], [1]])
    assert tuple(tensors["mz"].shape) == (2, 2, 2)
    assert tensors["spectrum_mask"].tolist() == [[True, True], [True, False]]
    assert not tensors["peak_mask"][1, 1].any()
    # Provenance cannot silently reuse a cache with different peak limits.
    with pytest.raises(RuntimeError, match="provenance"):
        build_observed_cache(raw, tmp_path / "cache", top_peaks=1)


def test_metadata_features_are_stable_and_ce_list_aware():
    row = {"adduct": "[M+H]+", "ionization_mode": "positive", "collision_energy_ev": [10, 30],
           "instrument_type": "timsTOF"}
    features = metadata_features(row)
    assert features.dtype == np.dtype("<f4")
    assert features.shape == (8,)
    assert features[:6] == pytest.approx([1, 0, .2, .1, .3, 1])
    assert np.array_equal(features, metadata_features(dict(row, normalized_smiles="secret")))


def _fold_fixture(tmp_path):
    fold = tmp_path / "fold_0"
    fold.mkdir()
    ethanol = canonicalize_smiles_to_ik14("CCO")
    benzene = canonicalize_smiles_to_ik14("c1ccccc1")
    pl.DataFrame({"row_id": [0]}).write_parquet(fold / "train_indices.parquet")
    pl.DataFrame({"row_id": [1], "molecule_id": ["q"]}).write_parquet(fold / "query_indices.parquet")
    pl.DataFrame({"normalized_smiles": ["CCO"], "tautomer_inchikey14": [ethanol],
                  "molecule_id": ["q"], "novelty_class": [2]}).write_parquet(fold / "ground_truth.parquet")
    metadata = tmp_path / "meta.parquet"
    pl.DataFrame({"row_id": [0, 1], "is_clean": [True, True],
                  "tautomer_inchikey14": [benzene, ethanol],
                  "normalized_smiles": ["c1ccccc1", "CCO"],
                  "spectrum_fingerprint": ["train_fp", "query_fp"],
                  "ingest_lib": ["gnps", "enveda-180"],
                  "instrument_type": ["qtof", "timsTOF"]}).write_parquet(metadata)
    return fold, metadata


def test_fold_audit_rejects_official_alias_even_if_legacy_keys_differ(tmp_path):
    fold, metadata = _fold_fixture(tmp_path)
    frame = pl.read_parquet(metadata).with_columns(
        pl.when(pl.col("row_id") == 0).then(pl.lit("OCC")).otherwise(pl.col("normalized_smiles")).alias("normalized_smiles"))
    frame.write_parquet(metadata)
    with pytest.raises(ValueError, match="Official validation identity alias"):
        audit_fold_training(metadata, fold)


def test_fold_audit_rejects_duplicate_query_peak_alias(tmp_path):
    fold, metadata = _fold_fixture(tmp_path)
    pl.read_parquet(metadata).with_columns(pl.lit("query_fp").alias("spectrum_fingerprint")).write_parquet(metadata)
    with pytest.raises(ValueError, match="Exact query spectrum alias"):
        audit_fold_training(metadata, fold)


def test_fold_audit_accepts_disjoint_and_returns_only_training_labels(tmp_path):
    fold, metadata = _fold_fixture(tmp_path)
    molecules, report = audit_fold_training(metadata, fold)
    assert len(molecules) == 1 and molecules[0].row_ids == [0]
    assert molecules[0].natural_row_ids == [0]
    assert report["official_identity_overlap"] == report["exact_spectrum_overlap"] == 0
    assert report["train_spectra"] == report["query_spectra"] == 1
    assert len(report["metadata_sha256"]) == 64


def _molecule(i, *, domain=False, natural=False, mass=200., formula="C10H16O4"):
    return TrainingMolecule(f"KEY{i}", "c1ccccc1", [i * 10, i * 10 + 1],
                            [i * 10] if domain else [], [i * 10 + 1] if natural else [], mass, formula)


def test_domain_sampling_requires_distinct_80_20_pools_and_uses_only_domain_rows():
    molecules = [_molecule(i, domain=i < 8, natural=i >= 8) for i in range(10)]
    selected, groups = sample_training_groups(molecules, 5, random.Random(42), domain=True)
    assert len(set(selected)) == 5
    assert sum(i < 8 for i in selected) == 4
    assert all(group == ([i * 10] if i < 8 else [i * 10 + 1]) for i, group in zip(selected, groups))
    with pytest.raises(ValueError, match="requires both"):
        sample_training_groups(molecules[:8], 5, random.Random(0), domain=True)


def test_hard_negative_mass_or_formula_only_and_never_positive_alias():
    molecules = [_molecule(0), _molecule(1, mass=200.0005, formula="C9H12O5"),
                 _molecule(2, mass=500., formula="C10H16O4"), _molecule(3, mass=300., formula="other")]
    index = HardNegativeIndex(molecules)
    assert set(index.sample(0, random.Random(1))) == {1, 2}
    assert index.sample(3, random.Random(0)) == []


def test_official_score_preserves_invalid_and_duplicate_rank_positions():
    result = evaluate_rankings([{"fold": 0, "molecule_id": "q", "novelty_class": 2,
                                 "truth_smiles": "CCO", "predictions": ["invalid", "c1ccccc1", "OCC"],
                                 "is_natural_product_example": True}], expected_molecules=1)
    assert result["overall"]["mrr_at_25"] == pytest.approx(1 / 3)
    assert result["natural_products"]["molecules"] == 1
    with pytest.raises(ValueError, match="Incomplete"):
        evaluate_rankings([], expected_molecules=1250)


def test_fold_audit_checks_all_official_aliases_in_held_out_legacy_group(tmp_path):
    fold, metadata = _fold_fixture(tmp_path)
    frame = pl.read_parquet(metadata)
    # Simulate a historical key grouping two different literal identities.
    val_legacy = frame["tautomer_inchikey14"][1]
    rows = frame.to_dicts()
    rows[0]["normalized_smiles"] = "CCCO"
    rows.append({**rows[1], "row_id": 2, "normalized_smiles": "CCCO",
                 "spectrum_fingerprint": "another_val_peak", "tautomer_inchikey14": val_legacy})
    pl.DataFrame(rows).write_parquet(metadata)
    with pytest.raises(ValueError, match="Official validation identity alias"):
        audit_fold_training(metadata, fold)


def test_reusable_sampler_does_not_scan_molecule_pool_per_batch_and_preserves_weight_ratio():
    from src.pipeline.stage3 import TrainingSampler
    class CountedList(list):
        scans = 0
        def __iter__(self):
            self.scans += 1
            return super().__iter__()
    molecules = CountedList(_molecule(i, domain=i == 0, natural=i != 0) for i in range(1000))
    sampler = TrainingSampler(molecules)
    molecules.scans = 0
    rng = random.Random(12)
    for _ in range(10):
        selected, groups = sample_training_groups(molecules, 16, rng, sampler=sampler)
        assert len(set(selected)) == 16 and all(groups)
    assert molecules.scans == 0
    two = TrainingSampler([_molecule(0, domain=True), _molecule(1)])
    counts = sum(two.select(1, rng)[0] == 0 for _ in range(6000))
    assert counts / 6000 == pytest.approx(5 / 6, abs=.02)
