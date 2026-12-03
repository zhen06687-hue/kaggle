"""Bounded-batch Parquet access, schema checks, and clean metadata indexing."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import math
from typing import Iterable, Iterator

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from .spectra import clean_spectrum, spectrum_fingerprint


SHARED_COLUMNS = {
    "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity", "adduct",
    "ionization_mode", "instrument_type", "precursor_mz", "collision_energy_ev",
    "collision_energy_orig", "collision_energy_orig_units",
}
TRAIN_COLUMNS = SHARED_COLUMNS | {
    "normalized_smiles", "inchikey", "inchikey14", "molecular_formula",
    "ingest_lib", "adduct_orig", "precursor_error_ppm", "num_peaks",
}
TEST_COLUMNS = SHARED_COLUMNS | {"molecule_id", "spectrum_id"}


def inspect_parquet(path: str | Path) -> dict:
    path = Path(path)
    file = pq.ParquetFile(path)
    return {
        "path": str(path.resolve()), "size_bytes": path.stat().st_size,
        "rows": file.metadata.num_rows, "row_groups": file.metadata.num_row_groups,
        "columns": {field.name: str(field.type) for field in file.schema_arrow},
    }


def validate_schema(path: str | Path, kind: str, *, strict: bool = True) -> dict:
    if kind not in {"train", "test"}:
        raise ValueError("kind must be train or test")
    schema = pq.read_schema(path)
    required = TRAIN_COLUMNS if kind == "train" else TEST_COLUMNS
    missing = sorted(required - set(schema.names))
    errors = []
    for name in ("ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"):
        if name in schema.names:
            dtype = schema.field(name).type
            if not (pa.types.is_list(dtype) or pa.types.is_large_list(dtype)
                    or pa.types.is_fixed_size_list(dtype) or pa.types.is_null(dtype)):
                errors.append(f"{name} must be a list/array or null, got {dtype}")
    result = {"kind": kind, "missing_columns": missing, "type_errors": errors,
              "schema_valid": not missing and not errors}
    if strict and not result["schema_valid"]:
        raise ValueError(f"Invalid {kind} schema: missing={missing}; errors={errors}")
    return result


def iter_parquet_batches(path: str | Path, columns: Iterable[str] | None = None,
                         batch_size: int = 65536) -> Iterator[pa.RecordBatch]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    yield from pq.ParquetFile(path).iter_batches(batch_size=batch_size,
                                                columns=None if columns is None else list(columns))


def iter_unique_smiles(path: str | Path, batch_size: int = 65536) -> Iterator[str]:
    """Yield each nonempty SMILES once; memory scales with unique molecules."""
    seen: set[str] = set()
    for batch in iter_parquet_batches(path, ["normalized_smiles"], batch_size):
        for value in batch.column(0).to_pylist():
            if value and value not in seen:
                seen.add(value)
                yield value


def load_molecule_mapping(path: str | Path) -> dict[str, dict]:
    table = pl.read_parquet(path)
    required = {"normalized_smiles", "tautomer_inchikey14", "exact_neutral_mass"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"Molecule mapping missing columns: {sorted(missing)}")
    if table["normalized_smiles"].n_unique() != table.height:
        raise ValueError("Molecule mapping must have exactly one row per normalized_smiles")
    return {row["normalized_smiles"]: row for row in table.iter_rows(named=True)}


def _finite(value):
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _iter_peak_arrays(array: pa.Array):
    """Yield NumPy views of Arrow lists without boxing every peak as a float.

    Keep null lists distinct from empty lists, and respect list-array offsets.
    Nullable elements become NaN on conversion, as they do when the existing
    spectrum helpers convert a Python list containing None to float64.
    """
    if pa.types.is_null(array.type):
        yield from (None for _ in range(len(array)))
        return
    values = array.values.to_numpy(zero_copy_only=False)
    valid = array.is_valid().to_numpy(zero_copy_only=False) if array.null_count else None
    if pa.types.is_fixed_size_list(array.type):
        size = array.type.list_size
        for index in range(len(array)):
            start = (array.offset + index) * size
            yield None if valid is not None and not valid[index] else values[start:start + size]
    else:
        offsets = array.offsets.to_numpy(zero_copy_only=False)
        for index in range(len(array)):
            yield (None if valid is not None and not valid[index]
                   else values[offsets[index]:offsets[index + 1]])


def write_clean_train_meta(
    train_path: str | Path,
    molecule_map_path: str | Path,
    output_path: str | Path,
    *, batch_size: int = 8192, max_abs_ppm: float = 50.0,
    relative_intensity_floor: float = 1e-4, top_k: int | None = 256,
    max_rows: int | None = None,
) -> dict:
    """Stream a train file into metadata with explicit exclusion flags.

    All input rows are represented; ``is_clean`` controls eligibility. Spectrum
    arrays stay in raw data and are not copied to this index. Missing ppm is
    recorded separately and is not interpreted as an observed mass error.
    """
    validate_schema(train_path, "train")
    if not math.isfinite(max_abs_ppm) or max_abs_ppm < 0:
        raise ValueError("max_abs_ppm must be nonnegative and finite")
    if max_rows is not None and max_rows < 1:
        raise ValueError("max_rows must be positive or None")
    molecules = load_molecule_mapping(molecule_map_path)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    raw_schema = pq.read_schema(train_path)
    new_fields = [
        pa.field("row_id", pa.int64()), pa.field("tautomer_inchikey14", pa.string()),
        pa.field("exact_neutral_mass", pa.float64()), pa.field("is_clean", pa.bool_()),
        pa.field("clean_exclusion_reasons", pa.list_(pa.string())),
        pa.field("cleaned_num_peaks", pa.int64()), pa.field("spectrum_fingerprint", pa.string()),
        pa.field("precursor_ppm_missing", pa.bool_()),
        pa.field("canonicalization_valid", pa.bool_()),
    ]
    excluded = {field.name for field in new_fields} | {"ms2_mzs", "ms2_normalized_intensities"}
    meta_fields = [field for field in raw_schema if field.name not in excluded]
    schema = pa.schema(meta_fields + new_fields)
    counter: Counter = Counter()
    rows_seen = 0
    with pq.ParquetWriter(output, schema, compression="zstd") as writer:
        for batch in iter_parquet_batches(train_path, batch_size=batch_size):
            if max_rows is not None:
                batch = batch.slice(0, max_rows - rows_seen)
            # Spectra dominate the input size. Only box the small metadata
            # columns; both spectrum helpers accept the underlying NumPy views.
            rows = batch.select([field.name for field in meta_fields]).to_pylist()
            mz_arrays = _iter_peak_arrays(batch.column("ms2_mzs"))
            intensity_arrays = _iter_peak_arrays(batch.column("ms2_normalized_intensities"))
            out_rows = []
            for source, mzs, intensities in zip(rows, mz_arrays, intensity_arrays):
                molecule = molecules.get(source.get("normalized_smiles"), {})
                key = molecule.get("tautomer_inchikey14")
                mass = molecule.get("exact_neutral_mass")
                status_ok = molecule.get("normalization_status", "ok") == "ok"
                canonical_valid = (status_ok and isinstance(key, str) and len(key) == 14
                                   and _finite(mass) and float(mass) > 0)
                reasons = []
                if not canonical_valid:
                    reasons.append("canonicalization_failed_or_unmapped")
                ppm = source.get("precursor_error_ppm")
                ppm_missing = not _finite(ppm)
                if not ppm_missing and abs(float(ppm)) > max_abs_ppm:
                    reasons.append("precursor_error_ppm_exceeds_limit")
                if source.get("num_peaks") == 0:
                    reasons.append("reported_num_peaks_zero")
                try:
                    cleaned = clean_spectrum(mzs, intensities,
                                             source.get("precursor_mz"),
                                             relative_intensity_floor=relative_intensity_floor,
                                             top_k=top_k)
                    cleaned_count = len(cleaned.mzs)
                    if not cleaned_count:
                        reasons.append("no_valid_peaks_after_cleaning")
                except (ValueError, TypeError):
                    cleaned_count = 0
                    reasons.append("invalid_precursor_or_peak_arrays")
                fingerprint = spectrum_fingerprint(mzs, intensities)
                if fingerprint is None:
                    reasons.append("invalid_exact_spectrum_fingerprint")
                row = {field.name: source.get(field.name) for field in meta_fields}
                row.update({
                    "row_id": rows_seen, "tautomer_inchikey14": key if canonical_valid else None,
                    "exact_neutral_mass": float(mass) if _finite(mass) else None,
                    "is_clean": not reasons, "clean_exclusion_reasons": reasons,
                    "cleaned_num_peaks": cleaned_count, "spectrum_fingerprint": fingerprint,
                    "precursor_ppm_missing": ppm_missing, "canonicalization_valid": canonical_valid,
                })
                rows_seen += 1
                counter["rows"] += 1
                counter["clean_rows"] += int(not reasons)
                counter["ppm_missing_rows"] += int(ppm_missing)
                counter.update(reasons)
                out_rows.append(row)
            if out_rows:
                writer.write_table(pa.Table.from_pylist(out_rows, schema=schema))
            if max_rows is not None and rows_seen >= max_rows:
                break
    return {
        "output_path": str(output.resolve()), "counts": dict(counter),
        "schema": {field.name: str(field.type) for field in schema},
        "max_abs_ppm": max_abs_ppm, "relative_intensity_floor": relative_intensity_floor,
        "top_k": top_k, "rows_limited": max_rows is not None,
        "fingerprint_method": "sha256 exact sorted float64 m/z-intensity pairs; no near-duplicate rounding",
    }
