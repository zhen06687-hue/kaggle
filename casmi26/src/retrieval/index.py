"""Stream a private, mass-sorted, memory-mapped reference spectrum index.

The index contains reference labels and must remain outside ordinary Git. The
search layer must apply each fold's permitted reference row IDs before scoring;
indexing a spectrum does not itself authorize using it in a validation fold.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.data.parquet import _iter_peak_arrays
from src.data.spectra import clean_spectrum

INDEX_SCHEMA_VERSION = 1
_REQUIRED_META = {"row_id", "is_clean", "tautomer_inchikey14", "normalized_smiles", "exact_neutral_mass"}
_OPTIONAL_META = {
    "ingest_lib": pa.string(), "instrument_type": pa.string(), "adduct": pa.string(),
    "collision_energy_ev": pa.list_(pa.float64()), "precursor_mz": pa.float64(),
    "ionization_mode": pa.string(), "base_peak_intensity": pa.float64(),
}
_META_COLUMNS = ["row_id", "tautomer_inchikey14", "normalized_smiles", "exact_neutral_mass", *_OPTIONAL_META]


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _source_info(path: Path) -> dict:
    return {"path": str(path.resolve()), "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path)}


def probability_weights(intensities) -> tuple[np.ndarray, np.ndarray, float]:
    """Return sum-one intensities and Li et al.'s entropy-dependent weights.

    Entropy uses natural logarithms. When Shannon entropy S < 3, probabilities
    are raised to 0.25 + 0.25*S and renormalized; S >= 3 uses the original values.
    This does not perform peak matching or change fragment masses.
    """
    values = np.asarray(intensities, dtype=np.float64)
    if values.ndim != 1 or not values.size or np.any(~np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("Intensities must be a nonempty positive finite vector")
    probability = values / values.sum()
    entropy = float(-np.dot(probability, np.log(probability)))
    weighted = probability ** (0.25 + 0.25 * entropy) if entropy < 3 else probability.copy()
    weighted /= weighted.sum()
    return probability, weighted, entropy


def _binary_to_npy(binary: Path, target: Path, length: int, dtype="<f4") -> None:
    # Copy bounded chunks into the .npy format. Never hold all peaks in RAM.
    source = np.memmap(binary, mode="r", dtype=dtype, shape=(length,))
    output = np.lib.format.open_memmap(target, mode="w+", dtype=dtype, shape=(length,))
    step = 8 * 1024 * 1024 // np.dtype(dtype).itemsize
    for start in range(0, length, step):
        output[start:start + step] = source[start:start + step]
    output.flush()
    del output, source
    binary.unlink()


def prepare_library(
    raw_train: str | Path,
    clean_meta: str | Path,
    output_dir: str | Path,
    *,
    top_k: int = 128,
    intensity_floor: float = 1e-4,
    batch_size: int = 8192,
    max_rows: int | None = None,
) -> dict:
    """Create or reuse an exact-input private index of Stage 1 clean spectra.

    ``row_id`` is the zero-based raw Parquet row position. Stage 1 metadata must
    include every raw row in the same order; this alignment is checked, rather
    than guessed from the number of clean records. ``max_rows`` explicitly
    limits the raw prefix for small integration fixtures.

    The output is atomically published after all arrays and hashes are complete.
    Existing outputs are reused only for identical inputs/options and complete
    recorded files. A mismatched existing index is never silently overwritten.
    """
    started = time.monotonic()
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not math.isfinite(intensity_floor) or not 0 <= intensity_floor <= 1:
        raise ValueError("intensity_floor must lie in [0, 1]")
    if max_rows is not None and (isinstance(max_rows, bool) or max_rows < 1):
        raise ValueError("max_rows must be positive or None")
    raw_train, clean_meta, output_dir = map(Path, (raw_train, clean_meta, output_dir))
    for path in (raw_train, clean_meta):
        if not path.is_file():
            raise FileNotFoundError(path)
    options = {"top_k": top_k, "intensity_floor": intensity_floor, "max_rows": max_rows,
               "peak_storage_dtype": "float32", "mass_storage_dtype": "float64",
               "entropy_log_base": "e", "entropy_weighting": "S<3: p**(0.25+0.25*S), renormalized"}
    inputs = {"raw_train": _source_info(raw_train), "clean_meta": _source_info(clean_meta)}
    manifest_path = output_dir / "manifest.json"
    if output_dir.exists():
        if not manifest_path.is_file():
            raise FileExistsError("Output exists without a completed index manifest")
        previous = json.loads(manifest_path.read_text())
        if previous.get("schema_version") != INDEX_SCHEMA_VERSION or previous.get("inputs") != inputs or previous.get("options") != options:
            raise FileExistsError("Existing index input/options differ; choose a new output directory")
        for entry in previous["files"]:
            path = output_dir / entry["name"]
            if (not path.is_file() or path.stat().st_size != entry["size_bytes"]
                    or sha256_file(path) != entry["sha256"]):
                raise ValueError("Existing index artifact does not match its manifest")
        return previous

    raw_file = pq.ParquetFile(raw_train)
    required_raw = {"ms2_mzs", "ms2_normalized_intensities", "precursor_mz"}
    if missing := required_raw - set(raw_file.schema_arrow.names):
        raise ValueError(f"Raw spectra missing columns: {sorted(missing)}")
    meta_schema = pq.read_schema(clean_meta)
    if missing := _REQUIRED_META - set(meta_schema.names):
        raise ValueError(f"Clean metadata missing columns: {sorted(missing)}")
    read_columns = [name for name in [*_META_COLUMNS, "is_clean"] if name in meta_schema.names]
    metadata = pq.read_table(clean_meta, columns=read_columns)
    n_raw_rows = raw_file.metadata.num_rows
    row_ids = metadata["row_id"].to_numpy(zero_copy_only=False)
    if (len(metadata) != n_raw_rows or not pa.types.is_integer(metadata.schema.field("row_id").type)
            or metadata["row_id"].null_count or not np.array_equal(row_ids, np.arange(n_raw_rows, dtype=np.int64))):
        raise ValueError("Clean metadata must retain every raw row with contiguous aligned row_id")
    # Optional observed/reference metadata is kept with explicit nulls if absent
    # from a minimal fixture; label fields remain mandatory.
    for name, dtype in _OPTIONAL_META.items():
        if name not in metadata.column_names:
            metadata = metadata.append_column(name, pa.nulls(n_raw_rows, dtype))
    masses = metadata["exact_neutral_mass"].to_numpy(zero_copy_only=False)
    eligible = (pc.fill_null(metadata["is_clean"], False).to_numpy(zero_copy_only=False)
                & np.isfinite(masses) & (masses > 0)
                & pc.is_valid(metadata["tautomer_inchikey14"]).to_numpy(zero_copy_only=False)
                & pc.is_valid(metadata["normalized_smiles"]).to_numpy(zero_copy_only=False))
    n_considered = min(n_raw_rows, max_rows) if max_rows is not None else n_raw_rows
    n_eligible = int(eligible[:n_considered].sum())
    if not n_eligible:
        raise ValueError("No clean, finite-mass labelled spectra are eligible for indexing")
    offsets = np.zeros(n_eligible + 1, dtype="<i8")
    retained_ids = np.empty(n_eligible, dtype="<i8")
    row_id_to_index = np.full(n_raw_rows, -1, dtype="<i8")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    working = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}-building-", dir=output_dir.parent))
    binaries = {name: working / (name + ".bin") for name in ("mz", "intensity", "entropy_intensity")}
    counts = Counter({"raw_rows": n_raw_rows, "considered_raw_rows": n_considered,
                      "eligible_clean_rows": n_eligible, "indexed_spectra": 0, "indexed_peaks": 0})
    raw_start = 0
    try:
        with binaries["mz"].open("wb") as mz_out, binaries["intensity"].open("wb") as p_out, binaries["entropy_intensity"].open("wb") as e_out:
            for batch in raw_file.iter_batches(batch_size=batch_size, columns=sorted(required_raw)):
                if raw_start >= n_considered:
                    break
                batch = batch.slice(0, min(len(batch), n_considered - raw_start))
                mz_arrays = _iter_peak_arrays(batch.column("ms2_mzs"))
                intensity_arrays = _iter_peak_arrays(batch.column("ms2_normalized_intensities"))
                precursors = batch.column("precursor_mz").to_numpy(zero_copy_only=False)
                batch_mz, batch_p, batch_e = [], [], []
                for local, (mzs, intensities) in enumerate(zip(mz_arrays, intensity_arrays)):
                    row_id = raw_start + local
                    if not eligible[row_id]:
                        continue
                    try:
                        spectrum = clean_spectrum(mzs, intensities, precursors[local],
                                                  relative_intensity_floor=intensity_floor, top_k=top_k)
                        if not spectrum.mzs.size:
                            counts["eligible_but_empty_after_index_cleaning"] += 1
                            continue
                        probability, weighted, _ = probability_weights(spectrum.intensities)
                    except (ValueError, TypeError):
                        counts["eligible_but_invalid_index_spectrum"] += 1
                        continue
                    index = counts["indexed_spectra"]
                    retained_ids[index] = row_id
                    row_id_to_index[row_id] = index
                    counts["indexed_spectra"] += 1
                    counts["indexed_peaks"] += spectrum.mzs.size
                    offsets[index + 1] = counts["indexed_peaks"]
                    batch_mz.append(spectrum.mzs.astype("<f4"))
                    batch_p.append(probability.astype("<f4"))
                    batch_e.append(weighted.astype("<f4"))
                if batch_mz:
                    np.concatenate(batch_mz).tofile(mz_out)
                    np.concatenate(batch_p).tofile(p_out)
                    np.concatenate(batch_e).tofile(e_out)
                raw_start += len(batch)
                if raw_start % (batch_size * 32) == 0:
                    print(f"Reference index: {raw_start}/{n_considered} raw rows, {counts['indexed_spectra']} retained", flush=True)
        n_spectra, n_peaks = counts["indexed_spectra"], counts["indexed_peaks"]
        if not n_spectra:
            raise ValueError("No usable reference spectra remain after index cleaning")
        retained_ids = retained_ids[:n_spectra]
        indexed_metadata = metadata.select(_META_COLUMNS).take(pa.array(retained_ids))
        pq.write_table(indexed_metadata, working / "metadata.parquet", compression="zstd")
        np.save(working / "offsets.npy", offsets[:n_spectra + 1], allow_pickle=False)
        np.save(working / "row_id_to_index.npy", row_id_to_index, allow_pickle=False)
        mass_order = np.argsort(masses[retained_ids], kind="stable").astype("<i8")
        np.save(working / "mass_order.npy", mass_order, allow_pickle=False)
        np.save(working / "sorted_masses.npy", np.asarray(masses[retained_ids][mass_order], dtype="<f8"), allow_pickle=False)
        for name, binary in binaries.items():
            _binary_to_npy(binary, working / (name + ".npy"), n_peaks)
        arrays = {name: {"dtype": str(np.load(working / name, mmap_mode="r").dtype),
                         "shape": list(np.load(working / name, mmap_mode="r").shape)}
                  for name in ("mz.npy", "intensity.npy", "entropy_intensity.npy", "offsets.npy",
                               "row_id_to_index.npy", "mass_order.npy", "sorted_masses.npy")}
        files = [{"name": path.name, "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
                 for path in sorted(working.iterdir()) if path.is_file()]
        manifest = {"schema_version": INDEX_SCHEMA_VERSION, "status": "complete",
                    "created_at_utc": datetime.now(timezone.utc).isoformat(), "inputs": inputs,
                    "options": options, "counts": dict(counts), "arrays": arrays,
                    "metadata_columns": {field.name: str(field.type) for field in indexed_metadata.schema},
                    "reference_policy": "Runtime searches must apply permitted reference row IDs before scoring; labels in this index are reference-only.",
                    "elapsed_seconds": time.monotonic() - started, "files": files}
        (working / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        working.rename(output_dir)
        return manifest
    except BaseException as error:
        # Preserve partial private files for diagnosis; they are never treated
        # as a completed index and do not overwrite the requested output path.
        (working / "build_failure.json").write_text(json.dumps({"status": "failed", "error_type": type(error).__name__}) + "\n")
        raise
