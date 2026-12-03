"""Physics, ambiguity, leakage and robustness checks for precursor triangulation."""

import math

import polars as pl
import pytest

from src.chemistry.adducts import neutral_mass_to_precursor_mz, parse_adduct
from src.chemistry.mass_triangulation import C13_MASS_DIFFERENCE_DA, triangulate_mass


def spectrum(mass, adduct="[M+H]+", isotope=0, intensity=100.0, **extra):
    spec = parse_adduct(adduct)
    row = {
        "molecule_id": "one_molecule", "adduct": adduct,
        "ionization_mode": "positive" if spec.charge > 0 else "negative",
        "precursor_mz": neutral_mass_to_precursor_mz(mass, adduct) + isotope * C13_MASS_DIFFERENCE_DA / abs(spec.charge),
        "base_peak_intensity": intensity,
    }
    row.update(extra)
    return row


def test_multi_adduct_positive_negative_uses_ionic_masses():
    mass = 300.123456789
    rows = [spectrum(mass, adduct) for adduct in ("[M+H]+", "[M+Na]+", "[M+Cl]-", "[M-H]-")]
    result = triangulate_mass(rows)
    assert result["neutral_mass"] == pytest.approx(mass, abs=1e-9)
    assert result["consistent"] and result["multi_adduct_consistent"]
    assert result["mass_hypotheses"][0]["support_count"] == 4
    assert result["ambiguous"]  # Common heavier-isotope selection cannot be excluded by precursors alone.


def test_charge_and_adduct_multiplier_change_isotope_correction():
    mass = 375.23456789
    rows = [
        spectrum(mass, "[M+H]+", isotope=0),
        spectrum(mass, "[M+2H]2+", isotope=1),
        spectrum(mass, "[2M+2H]2+", isotope=2),
    ]
    result = triangulate_mass(rows)
    hypothesis = result["mass_hypotheses"][0]
    assert hypothesis["neutral_mass"] == pytest.approx(mass, abs=1e-9)
    assert hypothesis["isotope_offsets"] == [0, 1, 2]
    assert hypothesis["support_count"] == 3
    assert hypothesis["isotope_adjustments"][1]["mz_shift_da"] == pytest.approx(C13_MASS_DIFFERENCE_DA / 2)
    assert hypothesis["isotope_adjustments"][1]["neutral_mass_shift_da"] == pytest.approx(C13_MASS_DIFFERENCE_DA)
    assert hypothesis["isotope_adjustments"][2]["neutral_mass_shift_da"] == pytest.approx(C13_MASS_DIFFERENCE_DA)


def test_single_spectrum_preserves_all_monoisotope_alternatives():
    result = triangulate_mass([spectrum(250.1234)])
    assert result["ambiguous"]
    assert [h["neutral_mass"] for h in result["mass_hypotheses"]] == pytest.approx([
        250.1234 - k * C13_MASS_DIFFERENCE_DA for k in range(3)
    ])
    assert all(h["ppm_window"] >= 15.0 - 1e-9 for h in result["mass_hypotheses"])
    truncated = triangulate_mass([spectrum(250.1234)], max_hypotheses=1)
    assert truncated["ambiguous"] and truncated["hypotheses_truncated"]


def test_extreme_intensity_outlier_does_not_override_majority():
    mass = 412.23456
    rows = [spectrum(mass, adduct, intensity=1.0) for adduct in ("[M+H]+", "[M+Na]+", "[M-H]-")]
    rows.append(spectrum(700.0, intensity=1e250))
    result = triangulate_mass(rows)
    assert result["neutral_mass"] == pytest.approx(mass, abs=1e-8)
    assert result["outlier_indices"] == [3]
    assert not result["consistent"]
    assert result["mass_hypotheses"][0]["support_fraction"] == 0.75


def test_decimal_rounding_is_retained_in_mass_window():
    mass = 100.123456
    rows = [spectrum(mass, adduct) for adduct in ("[M+H]+", "[M+Na]+")]
    for row in rows:
        row["precursor_mz"] = round(row["precursor_mz"], 3)
    result = triangulate_mass(rows, ppm_tolerance=2, mz_rounding_decimals=3)
    assert result["mass_hypotheses"][0]["support_count"] == 2
    assert result["mass_window_da"][0] <= mass <= result["mass_window_da"][1]
    assert result["ppm_window"] > 2


def test_mode_conflicts_bad_adduct_and_invalid_mz_fail_closed():
    good = spectrum(300.1)
    rows = [good, spectrum(300.1, ionization_mode="negative"),
            {**good, "adduct": "bad"}, {**good, "precursor_mz": math.nan}]
    result = triangulate_mass(rows)
    assert result["valid_spectra"] == 1 and result["rejected_spectra"] == 3
    assert {issue["reason"] for issue in result["issues"]} == {
        "invalid_precursor_mz", "unsupported_adduct_or_nonpositive_mass", "ionization_mode_adduct_charge_conflict",
    }
    assert result["mass_hypotheses"][0]["support_indices"] == [0]
    assert triangulate_mass([])["neutral_mass"] is None
    assert triangulate_mass([{"precursor_mz": -10}])["mass_hypotheses"] == []


def test_forbidden_label_and_recorded_ppm_fields_are_ignored():
    rows = [spectrum(321.12345), spectrum(321.12345, "[M+Na]+")]
    expected = triangulate_mass(rows)
    contaminated = [dict(row, exact_neutral_mass=1, molecular_formula="nonsense", normalized_smiles="invalid", precursor_error_ppm=1e12) for row in rows]
    assert triangulate_mass(contaminated) == expected
    assert triangulate_mass(pl.DataFrame(contaminated)) == expected


def test_disagreeing_spectra_keep_alternatives_and_cannot_claim_consensus():
    result = triangulate_mass([spectrum(300.0), spectrum(500.0, "[M+Na]+")])
    assert not result["consistent"] and result["ambiguous"]
    assert all(h["support_count"] == 1 for h in result["mass_hypotheses"])
    assert not result["multi_adduct_consistent"]


def test_input_validation_and_molecule_grouping():
    with pytest.raises(ValueError, match="one molecule_id"):
        triangulate_mass([spectrum(300.0), spectrum(300.0, molecule_id="another")])
    for kwargs in ({"ppm_tolerance": 0}, {"max_isotope_offset": -1}, {"max_hypotheses": 0}, {"mz_rounding_decimals": -1}):
        with pytest.raises(ValueError):
            triangulate_mass([], **kwargs)
