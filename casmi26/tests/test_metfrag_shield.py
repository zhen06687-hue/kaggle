"""Physical mass, bounded enumeration and train-only calibration boundaries."""
from __future__ import annotations
from dataclasses import replace
import json

import numpy as np
import pytest
from rdkit import Chem

from src.chemistry.adducts import ELECTRON_MASS_DA, formula_monoisotopic_mass, neutral_mass_to_precursor_mz
from src.reranker import metfrag_shield as M

SHA = "a" * 64
CFG = M.FragmentationConfig(use_numba=False)


def spectrum(smiles="CCO", adduct="[M+H]+", ppm=0., peaks=None, intensities=None):
    record = M.FragmentLibrary(CFG).prepare(smiles)
    mz = neutral_mass_to_precursor_mz(record.neutral_mass, adduct) * (1 + ppm * 1e-6)
    return {"precursor_mz": mz, "adduct": adduct, "instrument_type": "Bruker timsTOF Pro",
        "ms2_mzs": peaks if peaks is not None else [29.038576580090933],
        "ms2_normalized_intensities": intensities if intensities is not None else [1.]}


def calibration_rows(errors=(-4., -1., 1., 2., 2., 3., 8., 12.), adduct="[M+H]+"):
    mass = formula_monoisotopic_mass("C2H6O")
    return [{"key": f"train-{index}", "fold": 1, "ingest_lib": "enveda-np-examples",
        "instrument_type": "timsTOF", "adduct": adduct, "exact_neutral_mass": mass,
        "precursor_mz": neutral_mass_to_precursor_mz(mass, adduct) * (1 + error * 1e-6)}
        for index, error in enumerate(errors)]


def calibrate(rows=None, **kwargs):
    rows = calibration_rows() if rows is None else rows
    return M.AsymmetricPPMModel.fit(rows, allowed_training_keys={row["key"] for row in rows},
        held_out_keys={"validation-only"}, excluded_folds=[0], training_manifest_sha256=SHA, **kwargs)


def test_same_formula_isomers_have_distinct_connected_fragment_evidence():
    shield = M.MetFragShield(CFG)
    target = formula_monoisotopic_mass("C2H5") - ELECTRON_MASS_DA
    query = spectrum(peaks=[target, 43.123], intensities=[.9, .1])
    ethanol, ether = shield.score_candidates([{"smiles": "CCO"}, {"smiles": "COC"}], [query])
    assert M.FragmentLibrary(CFG).prepare("CCO").neutral_mass == M.FragmentLibrary(CFG).prepare("COC").neutral_mass
    assert ethanol["metfrag_weighted_explained_intensity"] == pytest.approx(.9)
    assert ethanol["metfrag_top15_explained_fraction"] == .5
    assert ethanol["metfrag_neutral_loss_score"] == pytest.approx(.9)
    assert ether["metfrag_weighted_explained_intensity"] == 0.
    assert ether["metfrag_neutral_loss_score"] == 0.


@pytest.mark.parametrize("adduct, expected", [
    ("[M+H]+", formula_monoisotopic_mass("C2H6") - ELECTRON_MASS_DA),
    ("[M-H]-", formula_monoisotopic_mass("C2H4") + ELECTRON_MASS_DA),
    ("[M+Na]+", formula_monoisotopic_mass("C2H5Na") - ELECTRON_MASS_DA),
    ("[M+Cl]-", formula_monoisotopic_mass("C2H5Cl") + ELECTRON_MASS_DA),
    ("[M+2H]2+", (formula_monoisotopic_mass("C2H7") - 2 * ELECTRON_MASS_DA) / 2),
])
def test_fragment_ion_masses_include_electrons_and_explicit_charge(adduct, expected):
    record = M.FragmentLibrary(CFG).prepare("CCO")
    theory, _ = M.fragment_ion_hypotheses(record, adduct, CFG)
    assert np.min(abs(theory - expected)) < 1e-9
    actual = M.MetFragShield(CFG).score_candidates([{"smiles": "CCO"}], [spectrum(adduct=adduct, peaks=[expected])])[0]
    assert actual["metfrag_weighted_explained_intensity"] == 1.


def test_double_charge_does_not_discard_legitimate_fragment_above_precursor_mz():
    query = spectrum(adduct="[M+2H]2+")
    assert query["ms2_mzs"][0] > query["precursor_mz"]
    result = M.MetFragShield(CFG).score_candidates([{"smiles": "CCO"}], [query])[0]
    assert result["metfrag_weighted_explained_intensity"] == result["metfrag_neutral_loss_score"] == 1.


def test_fragment_tolerance_uses_theoretical_mz_not_neutral_mass():
    assert M._matches(np.array([100.001, 100.0011]), np.array([100.]), ppm=10.).tolist() == [True, False]


def test_aromatic_bonds_not_cut_but_two_cuts_can_fragment_nonaromatic_ring():
    aromatic = M.FragmentLibrary(CFG).prepare("c1ccccc1")
    single = M.FragmentLibrary(replace(CFG, max_broken_bonds=1)).prepare("C1CCCCC1")
    double = M.FragmentLibrary(CFG).prepare("C1CCCCC1")
    assert aromatic.status == "ok" and len(aromatic.rows) == 0 and aromatic.possible_cut_sets == 0
    assert len(single.rows) == 0 and len(double.rows) > 0


def test_limits_are_reported_and_never_called_exhaustive():
    record = M.FragmentLibrary(replace(CFG, max_cut_sets=3, max_fragments=1)).prepare("CCCCCOCC")
    assert record.cut_sets_evaluated == 3 and record.possible_cut_sets > 3
    assert record.truncated and len(record.rows) <= 1
    too_large = M.FragmentLibrary(replace(CFG, max_atoms=4)).prepare("CCCCCC")
    assert too_large.status == "atom_limit" and not len(too_large.rows)


@pytest.mark.parametrize("smiles, status", [("bad SMILES", "invalid_structure"), ("", "raise"),
    ("CC.O", "disconnected_structure"), ("[NH4+]", "nonneutral_candidate"), ("*CC", "unsupported_atom")])
def test_invalid_or_unsupported_candidates_are_explicit(smiles, status):
    library = M.FragmentLibrary(CFG)
    if status == "raise":
        with pytest.raises(ValueError): library.prepare(smiles)
    else:
        record = library.prepare(smiles)
        assert record.status == status and not len(record.rows)


@pytest.mark.parametrize("smiles", ["[13CH3]CO", "[2H]OCC", "CC[N+](C)(C)CC[O-]"])
def test_explicit_isotopes_and_internal_charges_preserve_parent_mass(smiles):
    record = M.FragmentLibrary(CFG).prepare(smiles)
    assert record.status == "ok" and record.neutral_mass > 0 and np.isfinite(record.rows).all()


def test_cached_catalogue_rows_are_never_reparsed_or_canonicalized(monkeypatch):
    library = M.FragmentLibrary(CFG)
    first = library.prepare("CCO", catalog_row_id=np.int64(7), catalogue_manifest_sha256=SHA)
    monkeypatch.setattr(Chem, "MolFromSmiles", lambda *a, **k: pytest.fail("Unexpected repeated parsing"))
    assert library.prepare("CCO", catalog_row_id=7, catalogue_manifest_sha256=SHA) is first
    assert library.report()["cache_hits"] == 1 and library.report()["canonicalize_calls"] == 0


def test_cache_binding_includes_exact_structure_and_catalogue_manifest():
    library = M.FragmentLibrary(CFG)
    a = library.prepare("CCO", catalog_row_id=7, catalogue_manifest_sha256=SHA)
    b = library.prepare("COC", catalog_row_id=7, catalogue_manifest_sha256=SHA)
    c = library.prepare("CCO", catalog_row_id=7, catalogue_manifest_sha256="b" * 64)
    assert len({a.cache_key, b.cache_key, c.cache_key}) == 3
    with pytest.raises(ValueError): library.prepare("CCO", catalog_row_id=7)


def test_numba_and_python_connectivity_have_matching_fragment_rows():
    pytest.importorskip("numba")
    for smiles in ("CCO", "C1CCCCC1", "CC(=O)OC1=CC=CC=C1C(=O)O", "[13CH3]CO"):
        python = M.FragmentLibrary(CFG).prepare(smiles)
        compiled = M.FragmentLibrary(replace(CFG, use_numba=True)).prepare(smiles)
        assert compiled.engine == "numba"
        np.testing.assert_allclose(compiled.rows, python.rows, rtol=0, atol=1e-12)
        assert compiled.cut_sets_evaluated == python.cut_sets_evaluated


def test_precursor_bias_fit_is_signed_molecule_balanced_and_fold_bound():
    rows = calibration_rows()
    model = calibrate(rows)
    assert model.location_ppm == pytest.approx(np.mean([-4, -1, 1, 2, 2, 3, 8, 12]), abs=1e-7)
    repeated = calibrate(rows + [dict(rows[0])] * 50)
    assert repeated.location_ppm == pytest.approx(model.location_ppm)
    assert model.sigma_left_ppm != pytest.approx(model.sigma_right_ppm)
    assert model.log_likelihood(model.location_ppm, reporting_fold=0) > model.log_likelihood(20., reporting_fold=0)
    with pytest.raises(ValueError): model.log_likelihood(0., reporting_fold=1)
    with pytest.raises(ValueError): model.log_likelihood(0.)
    report = json.loads(json.dumps(model.report()))
    loaded = M.AsymmetricPPMModel.from_report(report, expected_training_manifest_sha256=SHA, required_excluded_folds=[0])
    assert loaded.location_ppm == model.location_ppm
    assert not any(row["key"] in json.dumps(report) for row in rows)
    with pytest.raises(ValueError): M.AsymmetricPPMModel.from_report(report, expected_training_manifest_sha256="b" * 64)


@pytest.mark.parametrize("change", [{"fold": 0}, {"key": "validation-only"}, {"fold": None}])
def test_calibration_rejects_validation_or_unknown_fold_rows(change):
    rows = calibration_rows(); rows[0].update(change)
    with pytest.raises(ValueError):
        M.AsymmetricPPMModel.fit(rows, allowed_training_keys={f"train-{i}" for i in range(8)},
            held_out_keys={"validation-only"}, excluded_folds=[0], training_manifest_sha256=SHA)


def test_only_target_acquisition_trains_ppm_and_recorded_error_is_ignored():
    rows = calibration_rows()
    for row in rows: row["precursor_error_ppm"] = 999999
    assert calibrate(rows).location_ppm < 4
    wrong_source = [{**row, "ingest_lib": "other"} for row in rows]
    wrong_instrument = [{**row, "instrument_type": "Orbitrap"} for row in rows]
    for bad in (wrong_source, wrong_instrument):
        with pytest.raises(ValueError): calibrate(bad)


def test_polarity_specific_calibration_and_query_error_not_fitted_bias():
    rows = calibration_rows([3.] * 8) + [{**row, "key": row["key"] + "-neg"} for row in calibration_rows([-4.] * 8, "[M-H]-")]
    model = calibrate(rows)
    assert model.log_likelihood(3., adduct="[M+H]+", reporting_fold=0) > model.log_likelihood(3., adduct="[M-H]-", reporting_fold=0)
    result = M.MetFragShield(CFG).score_candidates([{"smiles": "CCO"}], [spectrum(ppm=7)],
        ppm_model=model, reporting_fold=0)[0]
    assert result["metfrag_precursor_ppm_mean"] == pytest.approx(7., abs=1e-7)
    assert result["metfrag_ppm_available"] == 1.
    with pytest.raises(ValueError): M.MetFragShield(CFG).score_candidates([{"smiles": "CCO"}], [spectrum()], ppm_model=model)


def test_zero_or_unsupported_spectra_and_large_intensities_never_create_nan():
    queries = [spectrum(peaks=[], intensities=[]), spectrum(adduct="[2M+H]+"),
        {**spectrum(), "ms2_mzs": [29., 30.]}, {**spectrum(), "ionization_mode": "negative"}]
    result = M.MetFragShield(CFG).score_candidates([{"smiles": "CCO"}], queries)[0]
    assert result["diagnostics"]["empty_spectra"] == 1
    assert result["diagnostics"]["unsupported_spectra"] == 3
    assert all(np.isfinite(result[name]) for name in M.FEATURE_NAMES)
    big = M.MetFragShield(CFG).score_candidates([{"smiles": "CCO"}],
        [spectrum(peaks=[29.038576580090933, 43.123], intensities=[1e308, 1e308])])[0]
    assert big["metfrag_weighted_explained_intensity"] == .5


def test_observed_query_truth_fields_do_not_influence_features():
    q = spectrum()
    poisoned = {**q, "normalized_smiles": "made-up truth", "exact_neutral_mass": 9999., "molecular_formula": "H2"}
    a = M.MetFragShield(CFG).score_candidates([{"smiles": "CCO"}], [q])[0]
    b = M.MetFragShield(CFG).score_candidates([{"smiles": "CCO"}], [poisoned])[0]
    assert a == b


def test_candidate_cap_does_not_consume_beyond_top80():
    def candidates():
        for _ in range(80): yield {"smiles": "CCO"}
        pytest.fail("Fragment reranker consumed candidate81")
    assert len(M.MetFragShield(CFG).score_candidates(candidates(), [spectrum()])) == 80
    with pytest.raises(ValueError): M.MetFragShield(CFG).score_candidates([], [], limit=81)


def test_precursor_ppm_survives_unsupported_multimer_fragmentation_and_empty_peaks():
    model = calibrate()
    a = M.MetFragShield(CFG).score_candidates([{"smiles": "CCO"}],
        [spectrum(adduct="[2M+H]+", ppm=6)], ppm_model=model, reporting_fold=0)[0]
    assert a["metfrag_supported_spectra"] == 0.
    assert a["metfrag_precursor_ppm_mean"] == pytest.approx(6., abs=1e-7)
    assert a["metfrag_ppm_available"] == 1.
    b = M.MetFragShield(CFG).score_candidates([{"smiles": "CCO"}],
        [spectrum(ppm=3, peaks=[], intensities=[])], ppm_model=model, reporting_fold=0)[0]
    assert b["metfrag_precursor_ppm_mean"] == pytest.approx(3., abs=1e-7)
    assert b["metfrag_ppm_available"] == 1.


def test_global_ppm_fit_weights_each_molecule_once_even_with_both_polarities():
    rows = calibration_rows([0.] * 8)
    extra = dict(rows[0], adduct="[M-H]-")
    extra["precursor_mz"] = neutral_mass_to_precursor_mz(extra["exact_neutral_mass"], "[M-H]-") * (1 + 8e-6)
    model = calibrate(rows + [extra])
    assert model.location_ppm == pytest.approx(.5, abs=1e-7)  # molecule0 mean4, others0


def test_ion_hypothesis_bank_is_shared_across_same_adduct_replicate_spectra(monkeypatch):
    original = M.fragment_ion_hypotheses
    calls = []
    def counted(*args, **kwargs):
        calls.append(args[1])
        return original(*args, **kwargs)
    monkeypatch.setattr(M, "fragment_ion_hypotheses", counted)
    queries = [spectrum(), spectrum(), spectrum(adduct="[M-H]-")]
    M.MetFragShield(CFG).score_candidates([{"smiles": "CCO"}], queries)
    assert calls == ["[M+H]+", "[M-H]-"]
