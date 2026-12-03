import json

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.data.audit import NumericSummary, run_eda
from src.data.parquet import inspect_parquet, iter_unique_smiles, validate_schema, write_clean_train_meta


def make_inputs(tmp_path):
    train_rows = []
    for index, (source, smiles, ppm, mzs, intensities) in enumerate([
        ("enveda-np-examples", "CCO", 0.1, [10., 30.], [.1, 1.]),
        ("enveda-np-examples", "CCO", 22., [10., 30.], [.1, 1.]),
        ("gnps", "CCO", 51., [30., 10.], [1., .1]),
        ("gnps", "CO", None, [], []),
        ("gnps", "invalid", 1., [10.], [1.]),
    ]):
        train_rows.append({
            "normalized_smiles": smiles, "inchikey": "original-full-key",
            "inchikey14": "ORIGINALKEYAAA", "molecular_formula": "C2H6O", "ingest_lib": source,
            "adduct_orig": "[M+H]+", "precursor_error_ppm": ppm, "num_peaks": len(mzs),
            "ms2_mzs": mzs, "ms2_normalized_intensities": intensities,
            "base_peak_intensity": 2000., "adduct": "[M+H]+", "ionization_mode": "positive",
            "instrument_type": "timsTOF" if source.startswith("enveda") else "Orbitrap",
            "precursor_mz": 100., "collision_energy_ev": [20., 40.] if index % 2 == 0 else None,
            "collision_energy_orig": "20 40", "collision_energy_orig_units": "eV",
        })
    train = tmp_path / "train.parquet"
    pq.write_table(pa.Table.from_pylist(train_rows), train)
    test_rows = []
    for index in range(2):
        row = {key: train_rows[0][key] for key in [
            "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity", "adduct",
            "ionization_mode", "instrument_type", "precursor_mz", "collision_energy_ev",
            "collision_energy_orig", "collision_energy_orig_units"]}
        test_rows.append({"molecule_id": "m1", "spectrum_id": f"s{index}", **row})
    test = tmp_path / "test.parquet"
    pq.write_table(pa.Table.from_pylist(test_rows), test)
    mapping = tmp_path / "molecules.parquet"
    pl.DataFrame({
        "normalized_smiles": ["CCO", "CO", "invalid"],
        "tautomer_inchikey14": ["CANONICALKEYAA", "ANOTHERKEYAAAA", None],
        "exact_neutral_mass": [46., 32., None],
        "normalization_status": ["ok", "ok", "invalid"],
    }).write_parquet(mapping)
    return train, test, mapping


def test_train_does_not_require_test_ids_and_energy_must_be_list(tmp_path):
    train, test, _ = make_inputs(tmp_path)
    assert validate_schema(train, "train")["schema_valid"]
    assert inspect_parquet(train)["rows"] == 5
    assert "molecule_id" not in inspect_parquet(train)["columns"]
    malformed = tmp_path / "scalar_energy.parquet"
    pl.read_parquet(test).with_columns(pl.lit(20.).alias("collision_energy_ev")).write_parquet(malformed)
    with pytest.raises(ValueError, match="collision_energy_ev must be a list"):
        validate_schema(malformed, "test")


def test_unique_smiles_are_streamed_and_deduplicated(tmp_path):
    train, _, _ = make_inputs(tmp_path)
    assert list(iter_unique_smiles(train, batch_size=1)) == ["CCO", "CO", "invalid"]


def test_clean_index_flags_bad_mass_empty_and_failed_canonicalization(tmp_path):
    train, _, mapping = make_inputs(tmp_path)
    output = tmp_path / "clean_train_meta.parquet"
    result = write_clean_train_meta(train, mapping, output, batch_size=2)
    meta = pl.read_parquet(output)
    assert meta["row_id"].to_list() == [0, 1, 2, 3, 4]
    assert meta["is_clean"].to_list() == [True, True, False, False, False]
    assert meta["precursor_ppm_missing"].to_list() == [False, False, False, True, False]
    assert "canonicalization_failed_or_unmapped" in meta["clean_exclusion_reasons"][4].to_list()
    assert meta["spectrum_fingerprint"][0] == meta["spectrum_fingerprint"][2]
    assert "ms2_mzs" not in meta.columns
    assert result["counts"]["clean_rows"] == 2


def test_non_ok_mapping_key_never_becomes_clean(tmp_path):
    train, _, mapping = make_inputs(tmp_path)
    pl.read_parquet(mapping).with_columns(pl.lit("timeout").alias("normalization_status")).write_parquet(mapping)
    output = tmp_path / "clean.parquet"
    write_clean_train_meta(train, mapping, output)
    assert not pl.read_parquet(output)["is_clean"].any()


def test_smoke_index_limits_rows_explicitly(tmp_path):
    train, _, mapping = make_inputs(tmp_path)
    output = tmp_path / "smoke.parquet"
    result = write_clean_train_meta(train, mapping, output, batch_size=2, max_rows=3)
    assert result["rows_limited"]
    assert pl.read_parquet(output).height == 3


def test_eda_measures_real_counts_and_safe_aggregates(tmp_path):
    train, test, mapping = make_inputs(tmp_path)
    report = tmp_path / "reports"
    stats = run_eda(train, test, mapping, report, batch_size=2, sample_spectra_per_library=2)
    assert stats["train"]["file"]["rows"] == 5
    assert stats["test"]["unique_molecule_ids"] == 1
    lib = stats["train"]["libraries"]["gnps"]
    assert lib["spectra"] == 3
    assert lib["canonical_mapping_failed_rows"] == 1
    assert lib["abs_precursor_ppm_over_50"] == 1
    assert lib["precursor_error_ppm"]["missing_or_nonfinite_count"] == 1
    assert lib["abs_precursor_ppm_over_50_fraction_of_finite"] == .5
    assert stats["train"]["canonicalization_change"]["changed_fraction"] == 1
    assert lib["collision_energy_list_length"]["quantiles"]["0.5"] == 2
    assert lib["spectrum_sample"]["sampled_spectra"] == 2
    assert (report / "stage1_eda_report.md").exists()
    assert json.loads((report / "stage1_eda_stats.json").read_text())["status"] == "measured_from_supplied_files"
    assert "normalized_smiles" not in (report / "stage1_library_summary.csv").read_text()


def test_eda_reservoir_sampling_is_batch_size_independent(tmp_path):
    train, test, mapping = make_inputs(tmp_path)
    first = run_eda(train, test, mapping, tmp_path / "a", batch_size=1, sample_spectra_per_library=1)
    second = run_eda(train, test, mapping, tmp_path / "b", batch_size=4, sample_spectra_per_library=1)
    assert first["train"]["libraries"] == second["train"]["libraries"]


def test_missing_files_raise_instead_of_producing_fabricated_report(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_eda(tmp_path / "missing", tmp_path / "test", tmp_path / "mapping", tmp_path / "reports")
    assert not (tmp_path / "reports").exists()


def test_numeric_summary_labels_approximate_quantiles_and_ignores_nonfinite():
    summary = NumericSummary(seed=7, capacity=2)
    for value in [1, 2, 3, 4, None, np.nan]:
        summary.add(value)
    result = summary.result()
    assert result["finite_count"] == 4
    assert result["missing_or_nonfinite_count"] == 2
    assert result["mean"] == 2.5
    assert result["quantiles_exact"] is False
    assert result["quantile_sample_size"] == 2
