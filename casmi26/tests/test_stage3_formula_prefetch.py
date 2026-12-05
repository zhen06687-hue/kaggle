"""Bounded work conservation and label-free sidecar cache parity."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, replace
import hashlib
import json
from pathlib import Path
import sqlite3
import threading

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.chemistry.adducts import neutral_mass_to_precursor_mz
from src.chemistry.official_identity import canonicalize_smiles_to_ik14
from src.models.formula_net import exact_formula_mass, formula_counts
from src.pipeline.stage3 import ObservedSpectrumStore, build_observed_cache
from src.pipeline.stage3_formula import (
    FormulaTrainingConfig, ObservedPrecursorTable, _FormulaPrefetchInput,
    _FormulaUniverseCache, _bounded_formula_completion_results,
    _prepare_formula_cache_row, _prepared_formula_examples,
    _prefetch_formula_inputs_after_prefix, _universe_cache_namespace,
    audit_formula_training, prefetch_formula_universes,
)


def fixture(tmp_path):
    raw = tmp_path / 'raw.parquet'
    smiles, formulas = ['CCO', 'c1ccccc1', 'CCCO'], ['C2H6O', 'C6H6', 'C3H8O']
    rows = []
    for formula in formulas:
        mass = exact_formula_mass(formula_counts(formula))
        rows.append({'precursor_mz': neutral_mass_to_precursor_mz(mass, '[M+H]+'),
                     'adduct': '[M+H]+', 'ionization_mode': 'positive',
                     'ms2_mzs': [20., 30.], 'ms2_normalized_intensities': [.3, 1.]})
    pq.write_table(pa.Table.from_pylist(rows), raw)
    metadata = tmp_path / 'metadata.parquet'
    keys = [canonicalize_smiles_to_ik14(text) for text in smiles]
    pl.DataFrame({'row_id': [0, 1, 2], 'is_clean': [True]*3,
        'normalized_smiles': smiles, 'tautomer_inchikey14': keys,
        'spectrum_fingerprint': ['a', 'b', 'c'], 'ingest_lib': ['gnps']*3,
        'instrument_type': ['qtof']*3}).write_parquet(metadata)
    fold = tmp_path / 'fold_0'
    fold.mkdir()
    pl.DataFrame({'row_id': [0, 1]}).write_parquet(fold / 'train_indices.parquet')
    pl.DataFrame({'row_id': [2], 'molecule_id': ['q']}).write_parquet(fold / 'query_indices.parquet')
    pl.DataFrame({'normalized_smiles': [smiles[2]], 'tautomer_inchikey14': [keys[2]],
                  'molecule_id': ['q']}).write_parquet(fold / 'ground_truth.parquet')
    build_observed_cache(raw, tmp_path / 'observed')
    store = ObservedSpectrumStore(tmp_path / 'observed', verify_hashes=True)
    molecules, _ = audit_formula_training(metadata, fold)
    cfg = FormulaTrainingConfig(preparation_workers=1, max_counts={'C':8,'H':20,'N':2,'O':4},
                                max_isotope_offset=0, fragment_explanation=False)
    return raw, metadata, store, ObservedPrecursorTable(raw), molecules, cfg


def test_completion_scheduler_refills_before_oldest_finishes():
    release_oldest, beyond_initial_window = threading.Event(), threading.Event()
    def worker(index):
        if index == 0:
            assert release_oldest.wait(3), 'test failed to release oldest task'
        if index == 4:
            beyond_initial_window.set()
        return index
    with ThreadPoolExecutor(max_workers=2) as executor:
        iterator = _bounded_formula_completion_results(executor, worker, range(6), window=4)
        try:
            first = next(iterator)
            assert first != 0
            assert beyond_initial_window.wait(1)
            assert not release_oldest.is_set()
        finally:
            release_oldest.set()
        assert sorted([first, *iterator]) == list(range(6))


def test_unordered_preparation_preserves_every_semantic_record(tmp_path):
    _, _, store, precursors, molecules, cfg = fixture(tmp_path)
    serial = {row[0]: (row, counts) for row, counts in _prepared_formula_examples(molecules, store, precursors, cfg)}
    parallel = {row[0]: (row, counts) for row, counts in _prepared_formula_examples(
        molecules, store, precursors, replace(cfg, preparation_workers=2))}
    assert parallel == serial


@pytest.mark.parametrize('workers', [1, 2])
def test_sidecar_writes_only_same_observed_universes_and_skips_readonly_prefix(tmp_path, workers):
    _, _, store, precursors, molecules, cfg = fixture(tmp_path)
    cfg = replace(cfg, preparation_workers=workers)
    ordered = sorted(molecules, key=lambda item: item.key)
    active = tmp_path / 'active_examples.sqlite'
    connection = sqlite3.connect(active)
    connection.execute('CREATE TABLE examples(key TEXT PRIMARY KEY)')
    connection.execute('INSERT INTO examples VALUES(?)', (ordered[0].key,))
    connection.commit()
    connection.close()
    original_sha = hashlib.sha256(active.read_bytes()).hexdigest()
    shared, output = tmp_path / 'shared', tmp_path / 'sidecar'
    namespace_before = _universe_cache_namespace(store, cfg)[0]
    report = prefetch_formula_universes(molecules, store, precursors, output, cfg,
        universe_cache_path=shared, skip_prepared_examples=active)
    assert report['processed_molecules'] == report['skipped_prepared_molecules'] == 1
    assert report['cache_misses'] == 1 and report['cache_hits'] == 0
    assert report['neural_training_executed'] is False and report['examples_database_written'] is False
    assert report['workers_receive_supervised_labels'] is False
    assert _universe_cache_namespace(store, cfg)[0] == namespace_before
    assert hashlib.sha256(active.read_bytes()).hexdigest() == original_sha
    assert not list(output.glob('*.sqlite')) and not list(output.glob('*.pt'))
    cache = _FormulaUniverseCache(shared, *_universe_cache_namespace(store, cfg))
    try:
        # Active preparation obtains a verified hit with exactly its own seeded
        # observation group; only it subsequently matches the supervised label.
        _, counts = _prepare_formula_cache_row(ordered[1], store, precursors, cfg, cache)
        assert counts['universe_cache_hit'] == 1
        assert counts['training_truth_covered'] == 1
        tables = {row[0] for row in cache.connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert tables == {'namespaces', 'universes'}
    finally:
        cache.close()
    assert {field.name for field in fields(_FormulaPrefetchInput)} == {'key', 'row_ids'}


def test_prefix_skip_refuses_unordered_holes(tmp_path):
    _, _, _, _, molecules, _ = fixture(tmp_path)
    ordered = sorted(molecules, key=lambda item: item.key)
    active = tmp_path / 'unordered.sqlite'
    connection = sqlite3.connect(active)
    connection.execute('CREATE TABLE examples(key TEXT PRIMARY KEY)')
    connection.execute('INSERT INTO examples VALUES(?)', (ordered[-1].key,))
    connection.commit()
    connection.close()
    with pytest.raises(ValueError, match='contiguous audited-key prefix'):
        _prefetch_formula_inputs_after_prefix(molecules, active)
