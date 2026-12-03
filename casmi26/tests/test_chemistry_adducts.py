import numpy as np
import pytest

from src.chemistry.adducts import (
    ELECTRON_MASS_DA, TEST_ADDUCTS, formula_monoisotopic_mass,
    neutral_mass_to_precursor_mz, parse_adduct, precursor_error_ppm,
    precursor_mz_to_neutral_mass, precursor_ppm_metadata_residual,
)


@pytest.mark.parametrize("adduct", TEST_ADDUCTS + ("[M+2H]2+", "[M-2H]2-", "[2M+H]+", "[M]+", "[M]-", "[M+ACN+H]+"))
def test_inverse_mass_conversions(adduct):
    mass = np.array([157.0, 348.15, 1159.0])
    mz = neutral_mass_to_precursor_mz(mass, adduct)
    np.testing.assert_allclose(precursor_mz_to_neutral_mass(mz, adduct), mass, rtol=1e-13)


def test_electron_mass_and_known_sodium_chloride_offsets():
    # NIST atomic masses; not a proprietary spectral-library dependency.
    expected_na = 22.9897692820 - ELECTRON_MASS_DA
    expected_cl = 34.968852682 + ELECTRON_MASS_DA
    actual_na = neutral_mass_to_precursor_mz(300.0, "[M+Na]+") - 300
    actual_cl = neutral_mass_to_precursor_mz(300.0, "[M+Cl]-") - 300
    assert abs(actual_na - expected_na) / 300 * 1e6 < 0.01
    assert abs(actual_cl - expected_cl) / 300 * 1e6 < 0.01
    assert parse_adduct("[M+Na]+").ionic_mass_delta < formula_monoisotopic_mass("Na")
    assert parse_adduct("[M+Cl]-").ionic_mass_delta > formula_monoisotopic_mass("Cl")


def test_formula_aliases_and_water_loss():
    assert parse_adduct("[M+FA-H]-") == parse_adduct("[M+CH2O2-H]-")
    assert parse_adduct("[M+H-H2O]+").ionic_mass_delta == pytest.approx(parse_adduct("[M-H2O+H]+").ionic_mass_delta)


def test_recorded_ppm_comparison_does_not_assert_acquisition_error_is_zero():
    expected = neutral_mass_to_precursor_mz(400, "[M+H]+")
    observed = expected * (1 + 25e-6)
    assert precursor_error_ppm(observed, 400, "[M+H]+") == pytest.approx(25, abs=1e-8)
    assert precursor_ppm_metadata_residual(observed, 400, "[M+H]+", 25) == pytest.approx(0, abs=1e-8)


@pytest.mark.parametrize("adduct", ["M+H", "[M+foo]+", "[M+H]0+", "[0M+H]+", None])
def test_unsupported_adducts_are_explicit(adduct):
    with pytest.raises(ValueError):
        parse_adduct(adduct)


@pytest.mark.parametrize("mass", [0, -1, None, np.nan, np.inf])
def test_invalid_mass(mass):
    with pytest.raises((ValueError, TypeError)):
        neutral_mass_to_precursor_mz(mass, "[M+H]+")
