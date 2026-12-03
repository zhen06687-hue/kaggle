import polars as pl
import pytest

from src.chemistry.adducts import neutral_mass_to_precursor_mz
from src.chemistry.ppm_audit import audit_precursor_ppm


def test_ppm_compares_metadata_not_zero_measurement_noise(tmp_path):
    theoretical = neutral_mass_to_precursor_mz(200., "[M+H]+")
    path = tmp_path / "meta.parquet"
    pl.DataFrame({"precursor_mz": [theoretical * (1 + 12e-6), theoretical],
                  "exact_neutral_mass": [200., 200.], "adduct": ["[M+H]+", "[M+H]+"],
                  "precursor_error_ppm": [12., 7.]}).write_parquet(path)
    result = audit_precursor_ppm(path)
    assert result["counts"]["comparable_rows"] == 2
    assert result["fraction_abs_residual_below_0_01_ppm"] == .5
    assert result["metadata_residual_ppm"]["min"] == pytest.approx(-7.)


def test_ppm_audit_missing_and_unknown_adducts(tmp_path):
    path = tmp_path / "meta.parquet"
    pl.DataFrame({"precursor_mz": [201., 201.], "exact_neutral_mass": [None, 200.],
                  "adduct": ["[M+H]+", "unknown"], "precursor_error_ppm": [0., 0.]}).write_parquet(path)
    result = audit_precursor_ppm(path)
    assert result["counts"]["missing_or_invalid_mass_mz_or_recorded_ppm"] == 1
    assert result["unsupported_adduct_counts"] == {"unknown": 1}
    assert result["fraction_abs_residual_below_0_01_ppm"] is None
