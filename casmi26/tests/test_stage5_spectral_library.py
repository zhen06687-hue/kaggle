import numpy as np
import pytest

from src.retrieval.spectral_library import SearchParams
from src.retrieval.stage5_spectral_library import (Stage5SpectrumLibrary, MultiSourceSpectrumLibrary,
    cross_polarity_loss_eligible, collect_continuous_stage2_evidence)


def _query(mode="positive", adduct="[M+H]+"):
    return {"ionization_mode": mode, "adduct": adduct, "precursor_mz": 300.,
            "mz": np.array([200.]), "p": np.array([1.]), "w": np.array([1.]),
            "energy": float("nan"), "instrument_type": "fixture"}


def _reference(mode="negative", adduct="[M-H]-"):
    return {"ionization_mode": mode, "adduct": adduct, "precursor_mz": 298.,
            "instrument_type": "fixture", "collision_energy_ev": None}


@pytest.mark.parametrize("adduct", ["[M-2H]2-", "", "unknown", "[M+H]+"])
def test_cross_polarity_requires_correct_explicit_single_charge(adduct):
    assert not cross_polarity_loss_eligible(_query(), _reference(adduct=adduct))


def test_loss_only_score_cannot_look_like_exact_fragment_library_hit():
    library = object.__new__(Stage5SpectrumLibrary)
    library._reference = lambda _: (np.array([198.]), np.array([1.]), np.array([1.]), _reference())
    score = library._score(_query(), 0, SearchParams())
    assert score["neutral_loss_entropy"] == pytest.approx(1.)
    assert score["entropy"] == score["sqrt_cosine"] == 0.
    assert score["adduct_match"] == 0.
    assert library._score(_query(), 0, SearchParams(), analog=True) is None


def test_polarity_aliases_are_not_misclassified_as_different_modes():
    library = object.__new__(Stage5SpectrumLibrary)
    library._reference = lambda _: (np.array([200.]), np.array([1.]), np.array([1.]),
                                   {**_reference("+", "[M+H]+"), "precursor_mz": 300.})
    score = library._score(_query(), 0, SearchParams())
    assert score["entropy"] == pytest.approx(1.)


def test_unknown_mode_does_not_qualify_for_cross_polarity():
    assert not cross_polarity_loss_eligible(_query(""), _reference())


def _tiny_library(keys, mapping):
    import polars as pl
    class Tiny:
        pass
    library = Tiny()
    library.index_dir = "authored-fixture-base-index"
    row_ids = [i for i, value in enumerate(mapping) if value >= 0]
    library.metadata = pl.DataFrame({"row_id": row_ids, "tautomer_inchikey14": keys,
                                     "exact_neutral_mass": [200.] * len(keys)})
    library.row_id_to_index = np.array(mapping)
    library.manifest = {"inputs": {"clean_meta": {"sha256": "fixture"}}}
    library._reference = lambda index: (np.array([100.]), np.array([1.]), np.array([1.]),
                                       library.metadata.row(index, named=True))
    library._window = lambda mass, ppm, allowed: (np.arange(len(keys)) if allowed is None
                                                else np.flatnonzero(allowed))
    return library


def test_multi_source_keeps_official_ids_and_offsets_external_raw_and_index_ids_separately():
    base = _tiny_library(["A" * 14, "B" * 14], [0, -1, 1])
    external = _tiny_library(["A" * 14, "C" * 14], [0, 1])
    library = MultiSourceSpectrumLibrary(base, [external])
    assert library.metadata["row_id"].to_list() == [0, 2, 3, 4]
    assert library.row_id_to_index.tolist() == [0, -1, 1, 2, 3]
    assert library._reference(2)[3]["row_id"] == 3
    mask = library.mask_for_view(np.array([True, False]), ["A" * 14])
    assert mask.tolist() == [False, False, False, True]
    assert library._window(200., 15., mask).tolist() == [3]
    # Integer source row IDs refer to official rows before external extension.
    assert library.prepare_reference_mask([2]).tolist() == [False, True, True, True]


def test_multi_source_rejects_ambiguous_or_out_of_range_masks():
    library = MultiSourceSpectrumLibrary(_tiny_library(["A" * 14], [0]),
                                         [_tiny_library(["B" * 14], [0])])
    with pytest.raises(ValueError, match="mask must match"):
        library.prepare_reference_mask(np.array([True, True, True]))
    with pytest.raises(ValueError, match="out of range"):
        library.prepare_reference_mask([2])


def test_all_mode_scan_unsupported_cross_pair_is_zero_evidence_not_exception():
    library = object.__new__(Stage5SpectrumLibrary)
    library._reference = lambda _: (np.array([198.]), np.array([1.]), np.array([1.]),
                                   _reference(adduct="[M-2H]2-"))
    assert all(value == 0 for value in library._score(_query(), 0, SearchParams(same_mode_only=False)).values())


def test_continuous_collector_does_not_count_coincidental_cross_mode_fragment_peaks(monkeypatch):
    import polars as pl
    from src.pipeline import stage2
    key = "A" * 14
    monkeypatch.setattr(stage2, "collect_molecule_features", lambda *a, **k: {
        "multi": [], "mass": {"mass_hypotheses": [{"neutral_mass": 299., "ppm_window": 15.}]}})
    library = object.__new__(Stage5SpectrumLibrary)
    library.metadata = pl.DataFrame({"tautomer_inchikey14": [key]})
    library.prepare_reference_mask = lambda ids: np.asarray(ids, dtype=bool)
    library._window = lambda mass, ppm, mask: np.flatnonzero(mask)
    reference = {**_reference(), "tautomer_inchikey14": key, "normalized_smiles": "fixture",
                 "exact_neutral_mass": 299., "row_id": 0}
    library._reference = lambda _: (np.array([100., 198.]), np.array([.5, .5]), np.array([.5, .5]), reference)
    observed = [{"ionization_mode": "positive", "adduct": "[M+H]+", "precursor_mz": 300.,
                 "ms2_mzs": [100., 200.], "ms2_normalized_intensities": [.5, .5]}]
    result = collect_continuous_stage2_evidence(observed, library, [True], enable_analog=False)
    row = result["multi"][0]
    assert row["matched_peaks"] == 0
    assert row["cross_mode_best_entropy"] == 0.
    assert row["same_mode_best_entropy"] == 0.
    assert row["cross_mode_best_neutral_loss_entropy"] > 0.
    assert row["components"]["neutral_loss_entropy"] > 0.
    denied = collect_continuous_stage2_evidence(observed, library, [True], enable_analog=False,
                                               denied_reference_keys=[key])
    assert denied["multi"] == []
    # Existing same-candidate rows use query_components ahead of components in
    # the actual Stage4-compatible ranker; the real loss must reach that path.
    monkeypatch.setattr(stage2, "collect_molecule_features", lambda *a, **k: {
        "multi": [{"tautomer_inchikey14": key, "score": 0., "components": {},
                   "query_components": [{"entropy": 0., "neutral_loss_entropy": 0., "sqrt_cosine": 0.}]}],
        "mass": {"mass_hypotheses": [{"neutral_mass": 299., "ppm_window": 15.}]}})
    updated = collect_continuous_stage2_evidence(observed, library, [True], enable_analog=False)
    from src.pipeline.stage4_features import stage2_continuous_features
    features = stage2_continuous_features(updated)[key]
    assert features["stage2_nl_entropy_sim"] > 0.
    assert features["stage2_best_entropy_sim"] == features["stage2_matched_peaks"] == 0.
