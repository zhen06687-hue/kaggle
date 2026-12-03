import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.retrieval.index import prepare_library, probability_weights


def make_inputs(tmp_path):
    raw = tmp_path / "train.parquet"
    meta = tmp_path / "clean.parquet"
    pq.write_table(pa.table({
        "ms2_mzs": [[10., 20., 30.], [10.], [20., 50.], [10.], [500.], [10., 100.]],
        "ms2_normalized_intensities": [[.01, .2, 1.], [1.], [.2, 1.], [1.], [1.], [.1, 1.]],
        "precursor_mz": [100., 100., 100., 100., 100., 200.],
    }), raw)
    pq.write_table(pa.table({
        "row_id": np.arange(6, dtype=np.int64),
        "is_clean": [True, False, True, True, True, True],
        "tautomer_inchikey14": ["AAAAAAAAAAAAAA"] * 6,
        "normalized_smiles": ["CCO"] * 6,
        "exact_neutral_mass": [90., 10., 60., None, 80., 45.],
        "ingest_lib": ["enveda-180"] * 6,
        "instrument_type": ["timsTOF"] * 6,
        "precursor_mz": [100., 100., 100., 100., 100., 200.],
        "adduct": ["[M+H]+"] * 6,
    }), meta)
    return raw, meta


def test_entropy_weighting_uses_natural_shannon_entropy():
    p, weighted, entropy = probability_weights([1., 9.])
    expected_p = np.array([.1, .9])
    expected_entropy = -np.dot(expected_p, np.log(expected_p))
    expected_weighted = expected_p ** (.25 + .25 * expected_entropy)
    expected_weighted /= expected_weighted.sum()
    np.testing.assert_allclose(p, expected_p)
    np.testing.assert_allclose(weighted, expected_weighted)
    assert entropy == pytest.approx(expected_entropy)
    assert weighted[0] > p[0]
    uniform, weighted_uniform, entropy = probability_weights(np.ones(25))
    assert entropy >= 3
    np.testing.assert_allclose(uniform, weighted_uniform)


@pytest.mark.parametrize("bad", [[], [0., 1.], [np.nan], [-1., 2.], [[1.]]])
def test_invalid_intensities_rejected(bad):
    with pytest.raises(ValueError):
        probability_weights(bad)


def test_private_index_is_mass_sorted_and_preserves_raw_reference_ids(tmp_path):
    raw, meta = make_inputs(tmp_path)
    output = tmp_path / "index"
    manifest = prepare_library(raw, meta, output, top_k=2, batch_size=2)
    assert manifest["status"] == "complete"
    assert manifest["counts"] == {
        "raw_rows": 6, "considered_raw_rows": 6, "eligible_clean_rows": 4,
        "indexed_spectra": 3, "indexed_peaks": 6,
        "eligible_but_empty_after_index_cleaning": 1,
    }
    assert len(manifest["files"]) == 8
    np.testing.assert_array_equal(np.load(output / "row_id_to_index.npy"), [0, -1, 1, -1, -1, 2])
    np.testing.assert_array_equal(np.load(output / "offsets.npy"), [0, 2, 4, 6])
    np.testing.assert_array_equal(np.load(output / "mass_order.npy"), [2, 1, 0])
    np.testing.assert_allclose(np.load(output / "sorted_masses.npy"), [45., 60., 90.])
    metadata = pq.read_table(output / "metadata.parquet")
    assert metadata["row_id"].to_pylist() == [0, 2, 5]
    assert metadata["ionization_mode"].null_count == 3
    np.testing.assert_allclose(np.load(output / "mz.npy")[:2], [20., 30.])
    assert np.load(output / "mz.npy", mmap_mode="r").dtype == np.float32
    offsets = np.load(output / "offsets.npy")
    p = np.load(output / "intensity.npy", mmap_mode="r")
    e = np.load(output / "entropy_intensity.npy", mmap_mode="r")
    for start, stop in zip(offsets[:-1], offsets[1:]):
        assert p[start:stop].sum() == pytest.approx(1., abs=1e-6)
        assert e[start:stop].sum() == pytest.approx(1., abs=1e-6)
    for info in manifest["files"]:
        path = output / info["name"]
        assert path.stat().st_size == info["size_bytes"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"]
    assert prepare_library(raw, meta, output, top_k=2, batch_size=3) == manifest
    assert not list(tmp_path.glob(".index-building-*"))


def test_raw_prefix_limit_is_explicit_and_mapping_retains_full_raw_length(tmp_path):
    raw, meta = make_inputs(tmp_path)
    output = tmp_path / "index"
    manifest = prepare_library(raw, meta, output, max_rows=3)
    assert manifest["counts"]["considered_raw_rows"] == 3
    assert manifest["counts"]["indexed_spectra"] == 2
    np.testing.assert_array_equal(np.load(output / "row_id_to_index.npy"), [0, -1, 1, -1, -1, -1])
    with pytest.raises(FileExistsError, match="input/options differ"):
        prepare_library(raw, meta, output)


def test_changed_or_corrupt_existing_index_is_not_silently_reused(tmp_path):
    raw, meta = make_inputs(tmp_path)
    output = tmp_path / "index"
    prepare_library(raw, meta, output)
    with (output / "mz.npy").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="does not match its manifest"):
        prepare_library(raw, meta, output)


def test_metadata_alignment_and_empty_clean_pool_fail_closed(tmp_path):
    raw, meta = make_inputs(tmp_path)
    table = pq.read_table(meta)
    bad = table.set_column(0, "row_id", pa.array([1, 0, 2, 3, 4, 5], type=pa.int64()))
    pq.write_table(bad, meta)
    with pytest.raises(ValueError, match="contiguous aligned row_id"):
        prepare_library(raw, meta, tmp_path / "misaligned")
    pq.write_table(table.set_column(table.schema.get_field_index("is_clean"), "is_clean", pa.array([False] * 6)), meta)
    with pytest.raises(ValueError, match="No clean"):
        prepare_library(raw, meta, tmp_path / "empty")
