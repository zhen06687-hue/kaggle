"""Real candidate-cache reuse and CPU-only epoch/recovery integration fixtures."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from src.chemistry.adducts import neutral_mass_to_precursor_mz
from src.chemistry.official_identity import canonicalize_smiles_to_ik14
from src.models.formula_net import exact_formula_mass, formula_counts
from src.pipeline.stage3 import build_observed_cache, ObservedSpectrumStore
from src.pipeline.stage3_formula import (
    FormulaTrainingConfig, _model, audit_formula_training, bind_formula_training_audit,
    ObservedPrecursorTable, prepare_formula_training_cache,
)
from src.pipeline.stage4_formula_training import (
    Stage4FormulaTrainingConfig, _check_training_rows, _plain_config, _restore_state,
    _initialize_from_formula, _completed_formula_report, _semantic_config, STAGE4_FORMULA_VERSION,
    execute_formula_epochs, open_verified_formula_examples, train_stage4_formula_fold,
)
from src.pipeline.stage4_training import epoch_index_batches


def config(**changes):
    values = dict(epochs=2, batch_size=2, checkpoint_interval=1,
        d_model=32, spectrum_layers=1, aggregation_layers=1, embedding_dim=16, heads=4,
        max_counts={'C': 8, 'H': 20, 'N': 2, 'O': 4}, max_isotope_offset=0,
        fragment_explanation=False, steps=7)
    values.update(changes)
    return Stage4FormulaTrainingConfig(**values)


@pytest.fixture(autouse=True)
def bounded_torch_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture
def prepared(tmp_path):
    smiles = ['CCO', 'c1ccccc1', 'CCCO', 'CCCC', 'CC(=O)O', 'CCC=O']
    formulas = ['C2H6O', 'C6H6', 'C3H8O', 'C4H10', 'C2H4O2', 'C3H6O']
    rows = []
    for formula in formulas:
        mass = exact_formula_mass(formula_counts(formula))
        rows.append({'molecule_id': 'untrusted-raw-id', 'precursor_mz': neutral_mass_to_precursor_mz(mass, '[M+H]+'),
            'adduct': '[M+H]+', 'ionization_mode': 'positive', 'ms2_mzs': [20., 30.],
            'ms2_normalized_intensities': [.3, 1.], 'collision_energy_ev': [10., 20.],
            'instrument_type': 'timsTOF', 'molecular_formula': 'POISON', 'normalized_smiles': 'POISON'})
    raw, meta, fold = tmp_path / 'raw.parquet', tmp_path / 'metadata.parquet', tmp_path / 'fold_0'
    pq.write_table(pa.Table.from_pylist(rows), raw)
    keys = [canonicalize_smiles_to_ik14(value) for value in smiles]
    pl.DataFrame({'row_id': list(range(6)), 'is_clean': [True] * 6,
        'normalized_smiles': smiles, 'tautomer_inchikey14': keys,
        'spectrum_fingerprint': [f'fp-{i}' for i in range(6)],
        'ingest_lib': ['gnps'] * 6, 'instrument_type': ['timsTOF'] * 6}).write_parquet(meta)
    fold.mkdir()
    pl.DataFrame({'row_id': list(range(5))}).write_parquet(fold / 'train_indices.parquet')
    pl.DataFrame({'row_id': [5], 'molecule_id': ['held-out']}).write_parquet(fold / 'query_indices.parquet')
    pl.DataFrame({'molecule_id': ['held-out'], 'normalized_smiles': [smiles[5]],
        'tautomer_inchikey14': [keys[5]]}).write_parquet(fold / 'ground_truth.parquet')
    build_observed_cache(raw, tmp_path / 'observed')
    store = ObservedSpectrumStore(tmp_path / 'observed')
    molecules, audit = audit_formula_training(meta, fold)
    audit, provenance = bind_formula_training_audit(molecules, audit, meta, fold, tmp_path / 'audit', store=store)
    cfg = config()
    legacy = FormulaTrainingConfig(**_plain_config(cfg))
    directory = tmp_path / 'existing-examples'
    prepare_formula_training_cache(molecules, store, ObservedPrecursorTable(raw), directory, legacy, audit)
    return dict(raw=raw, meta=meta, fold=fold, store=store, molecules=molecules,
        audit=audit, provenance=provenance, config=cfg, directory=directory)


def opened(prepared, **changes):
    return open_verified_formula_examples(prepared['directory'], prepared['molecules'], prepared['audit'],
        prepared['store'], replace(prepared['config'], **changes))


def test_formal_config_requires_realistic_complete_epochs_and_large_batches():
    Stage4FormulaTrainingConfig().validate(formal=True)
    for values in ({'epochs': 4}, {'batch_size': 16}, {'smoke_seconds': 2.}):
        with pytest.raises(ValueError, match='five complete epochs'):
            Stage4FormulaTrainingConfig(**values).validate(formal=True)
    with pytest.raises(ValueError):
        config(batch_size=True).validate()
    assert 'epochs' not in _plain_config(config())
    FormulaTrainingConfig(**_plain_config(config())).validate()


def test_reuses_legacy_database_when_only_optimizer_batch_and_steps_change(prepared):
    database = prepared['directory'] / 'formula_examples.sqlite'
    manifest = prepared['directory'] / 'formula_examples_manifest.json'
    before = (hashlib.sha256(database.read_bytes()).hexdigest(), manifest.read_bytes())
    connection, pool, cfg, binding = opened(prepared, epochs=5, batch_size=64, steps=999)
    try:
        assert len(pool) == 5 and cfg.batch_size == 64 and cfg.epochs == 5 and cfg.steps == 999
        assert binding['eligible_training_molecules'] == 5
        assert binding['not_optimized_due_to_independent_universe_miss_or_failure'] == 0
        assert binding['truth_candidate_injection'] is False and binding['legacy_cache_modified'] is False
        with pytest.raises(sqlite3.OperationalError):
            connection.execute('DELETE FROM examples')
    finally:
        connection.close()
    assert (hashlib.sha256(database.read_bytes()).hexdigest(), manifest.read_bytes()) == before


def test_cache_adoption_is_explicit_and_reports_actual_preparation(prepared):
    cfg = replace(prepared['config'], max_counts=None, max_spectra=1, seed=999)
    with pytest.raises(ValueError, match='preparation differs'):
        open_verified_formula_examples(prepared['directory'], prepared['molecules'], prepared['audit'],
            prepared['store'], cfg, adopt_cache_preparation=False)
    connection, _, effective, binding = open_verified_formula_examples(prepared['directory'], prepared['molecules'],
        prepared['audit'], prepared['store'], cfg)
    connection.close()
    assert effective.seed == prepared['config'].seed
    assert effective.max_counts == prepared['config'].max_counts
    assert binding['adopted_preparation_fields']['seed'] == 42


@pytest.mark.parametrize('field,value', [
    ('excluded_training_folds', [1]), ('training_row_ids_sha256', 'bad'),
    ('metadata_sha256', 'bad'), ('train_indices_sha256', 'bad'), ('training_molecules', 4),
])
def test_fold_and_data_provenance_changes_are_rejected(prepared, field, value):
    audit = {**prepared['audit'], field: value}
    with pytest.raises(ValueError, match='supervision differs'):
        open_verified_formula_examples(prepared['directory'], prepared['molecules'], audit,
            prepared['store'], prepared['config'])


def rewrite_cache_manifest(prepared):
    path = prepared['directory'] / 'formula_examples_manifest.json'
    # Test mutations are explicitly finalized before presenting another frozen
    # fixture. Production rejects any live WAL instead of ignoring its writes.
    connection = sqlite3.connect(prepared['directory'] / 'formula_examples.sqlite')
    connection.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    connection.close()
    value = json.loads(path.read_text())
    value['sqlite_sha256'] = hashlib.sha256((prepared['directory'] / 'formula_examples.sqlite').read_bytes()).hexdigest()
    path.write_text(json.dumps(value))


def test_cached_validation_row_in_training_is_rejected_even_with_updated_digest(prepared):
    path = prepared['directory'] / 'formula_examples.sqlite'
    with sqlite3.connect(path) as connection:
        connection.execute('UPDATE examples SET row_ids=? WHERE key=(SELECT key FROM examples LIMIT 1)', ('[5]',))
    rewrite_cache_manifest(prepared)
    with pytest.raises(ValueError, match='exceed audited'):
        opened(prepared)


def test_missing_cached_molecule_cannot_be_called_a_complete_epoch_pool(prepared):
    with sqlite3.connect(prepared['directory'] / 'formula_examples.sqlite') as connection:
        connection.execute('DELETE FROM examples WHERE key=(SELECT key FROM examples LIMIT 1)')
    rewrite_cache_manifest(prepared)
    with pytest.raises(ValueError, match='complete audited molecule set'):
        opened(prepared)


def test_formula_universe_misses_are_excluded_and_counted_not_injected(prepared):
    with sqlite3.connect(prepared['directory'] / 'formula_examples.sqlite') as connection:
        connection.execute("UPDATE examples SET target=-1,status='training_truth_outside_universe' WHERE key=(SELECT key FROM examples LIMIT 1)")
    rewrite_cache_manifest(prepared)
    connection, keys, _, binding = opened(prepared)
    connection.close()
    assert len(keys) == 4
    assert binding['audited_training_molecules'] == 5
    assert binding['not_optimized_due_to_independent_universe_miss_or_failure'] == 1
    assert binding['cache_status_counts']['training_truth_outside_universe'] == 1


def test_cache_digest_and_active_transaction_protection(prepared):
    database = prepared['directory'] / 'formula_examples.sqlite'
    with database.open('ab') as stream:
        stream.write(b'corrupt')
    with pytest.raises(ValueError, match='digest differs'):
        opened(prepared)
    Path(str(database) + '-wal').write_bytes(b'active')
    with pytest.raises(ValueError, match='active transaction'):
        opened(prepared)


def test_target_formula_must_match_actual_audited_molecule(prepared):
    connection, keys, _, _ = opened(prepared)
    try:
        row = list(connection.execute('SELECT * FROM examples WHERE key=?', (keys[0],)).fetchone())
        row[2] = json.dumps(['C90H182'])
        row[4] = 0
        with pytest.raises(ValueError, match='not the audited'):
            _check_training_rows([row], {m.key: m for m in prepared['molecules']})
    finally:
        connection.close()


def run_fixture(prepared, output, *, stop=None, binding=None):
    connection, keys, cfg, cache_binding = opened(prepared)
    try:
        torch.manual_seed(123)
        model = _model(cfg).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
        result = execute_formula_epochs(model, optimizer, connection, keys, prepared['molecules'],
            prepared['store'], cfg, output, binding or {'cache': cache_binding['eligible_pool_sha256']},
            device='cpu', stop_after_steps=stop)
        return result, {key: value.detach().clone() for key, value in model.state_dict().items()}
    finally:
        connection.close()


def test_complete_no_replacement_epochs_retain_singleton_tail_without_formal_claim(prepared, tmp_path):
    result, _ = run_fixture(prepared, tmp_path / 'complete')
    assert result['complete_schedule'] is True and result['formal_training_completed'] is False
    assert result['execution_mode'] == 'local_cpu_fixture'
    assert result['training_molecule_examples'] == 10
    assert result['progress'] == {'phase_index': 1, 'epoch_index': 0, 'next_batch': 0, 'optimizer_steps': 6}
    assert len(result['completed_epochs']) == 2
    assert all(row['molecules_optimized'] == 5 and row['tail_batch_size'] == 1
               and not row['replacement_sampling'] for row in result['completed_epochs'])
    for epoch in range(2):
        order = [index for batch in epoch_index_batches(5, 2, seed=42, epoch=epoch, phase='formula_train') for index in batch]
        assert sorted(order) == list(range(5)) and len(order) == len(set(order))


def test_interrupted_resume_matches_uninterrupted_weights_and_coverage(prepared, tmp_path):
    whole, expected = run_fixture(prepared, tmp_path / 'whole')
    partial, _ = run_fixture(prepared, tmp_path / 'resumed', stop=2)
    assert partial['complete_schedule'] is False and partial['progress']['next_batch'] == 2
    assert partial['training_molecule_examples'] == 4
    resumed, actual = run_fixture(prepared, tmp_path / 'resumed')
    assert resumed['resumed_from_step'] == 2
    assert resumed['completed_epochs'] == whole['completed_epochs']
    assert resumed['progress'] == whole['progress']
    for key in expected:
        assert torch.equal(actual[key], expected[key]), key


@pytest.mark.parametrize('change', ['binding', 'cursor', 'coverage', 'config', 'mode'])
def test_resume_rejects_changed_binding_or_forged_coverage(prepared, tmp_path, change):
    path = tmp_path / 'run'
    run_fixture(prepared, path, stop=3)
    state_path = path / 'formula_training_state.pt'
    state = torch.load(state_path, weights_only=True)
    if change == 'binding':
        state['training_provenance'] = {'different': True}
    elif change == 'cursor':
        state['progress']['optimizer_steps'] += 1
    elif change == 'coverage':
        state['completed_epochs'][0]['molecules_optimized'] = 4
    elif change == 'config':
        state['config']['epoch_seed'] += 1
    else:
        state['execution_mode'] = 'cuda_bf16'
    torch.save(state, state_path)
    with pytest.raises(ValueError):
        run_fixture(prepared, path)


def test_formal_entry_cannot_run_or_publish_success_on_cpu(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='actual CUDA BF16'):
        train_stage4_formula_fold('missing', 'missing', 'missing', 'missing', tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('change', [None, 'fold', 'cache', 'audit', 'architecture', 'smoke',
                                    'config_smoke', 'incomplete_steps', 'optimizer_state'])
def test_full_formula_warm_start_is_audited_and_same_fold_only(prepared, change):
    # A synthetic final-payload fixture exercises loader/binding semantics; it
    # is not a claim that these randomly initialized CPU weights were trained.
    from src.pipeline.stage3_formula import FORMULA_PIPELINE_VERSION
    directory = prepared['directory'].parent / 'audit'
    checkpoint = directory / 'formula_weights.pt'
    cfg = prepared['config']
    torch.manual_seed(71)
    source = _model(cfg)
    manifest_sha = hashlib.sha256((prepared['directory'] / 'formula_examples_manifest.json').read_bytes()).hexdigest()
    bound = dict(prepared['provenance'])
    payload = {'formula': source.state_dict(), 'version': FORMULA_PIPELINE_VERSION,
        'config': _plain_config(cfg), 'training_provenance': bound, 'excluded_training_folds': [0],
        'formal_training_completed': True, 'optimizer_steps': 7,
        'formula_examples_manifest_sha256': manifest_sha}
    if change == 'fold':
        bound['excluded_training_folds'] = [1]
        payload['excluded_training_folds'] = [1]
    elif change == 'cache':
        payload['formula_examples_manifest_sha256'] = 'b' * 64
    elif change == 'audit':
        bound['training_audit_sha256'] = 'c' * 64
    elif change == 'smoke':
        payload['formal_training_completed'] = False
    elif change == 'config_smoke':
        payload['config']['smoke_seconds'] = 1.
    elif change == 'incomplete_steps':
        payload['optimizer_steps'] = 1
    elif change == 'optimizer_state':
        payload['optimizer'] = {}
    torch.save(payload, checkpoint)
    model = _model(cfg)
    target = replace(cfg, spectrum_layers=2) if change == 'architecture' else cfg
    if change:
        with pytest.raises(ValueError):
            _initialize_from_formula(model, checkpoint, target, prepared['provenance'], manifest_sha)
    else:
        proof = _initialize_from_formula(model, checkpoint, target, prepared['provenance'], manifest_sha)
        assert proof['scope'] == 'identical_audited_fold_and_example_cache'
        for key, value in source.state_dict().items():
            assert torch.equal(model.state_dict()[key], value), key


def test_conflicting_warm_start_sources_fail_before_any_gpu_or_data_access(tmp_path):
    with pytest.raises(ValueError, match='Choose a full FormulaNet'):
        train_stage4_formula_fold('missing', 'missing', 'missing', 'missing', tmp_path / 'out',
            init_checkpoint='cf.pt', init_spectrum_checkpoint='nn.pt')


def test_completed_result_reuse_checks_payload_and_preserves_existing_bytes(tmp_path):
    # A synthetic completed receipt/payload fixture, not actual GPU evidence.
    from dataclasses import asdict
    directory = tmp_path / 'finished'
    directory.mkdir()
    cfg, binding = config(epochs=5, batch_size=64, steps=5), {'audit': 'synthetic-test'}
    checkpoint = directory / 'formula_weights.pt'
    payload = {'formal_training_completed': True, 'training_provenance': binding,
        'optimizer_steps': 5, 'stage4_training_version': STAGE4_FORMULA_VERSION, 'formula': {}}
    torch.save(payload, checkpoint)
    before = checkpoint.read_bytes()
    report = {**payload, 'stage4_config': asdict(cfg), 'eligible_training_molecules': 5,
        'completed_molecular_epochs': 5, 'progress': {'phase_index': 1, 'epoch_index': 0,
            'next_batch': 0, 'optimizer_steps': 5},
        'checkpoint_sha256': hashlib.sha256(before).hexdigest()}
    del report['formula']
    report_path = directory / 'formula_training_report.json'
    report_path.write_text(json.dumps(report))
    result = _completed_formula_report(directory, cfg, binding, pool_size=5)
    assert result['reused_completed_checkpoint'] is True and checkpoint.read_bytes() == before
    assert _completed_formula_report(directory, replace(cfg, checkpoint_interval=20), binding, pool_size=5)
    with pytest.raises(ValueError):
        _completed_formula_report(directory, cfg, {'audit': 'changed'}, pool_size=5)
    checkpoint.write_bytes(before + b'changed')
    with pytest.raises(ValueError):
        _completed_formula_report(directory, cfg, binding, pool_size=5)


def test_runtime_only_configuration_does_not_change_resume_semantics():
    cfg = config()
    assert _semantic_config(cfg) == _semantic_config(replace(cfg, preparation_workers=4, checkpoint_interval=20))
    assert _semantic_config(cfg) != _semantic_config(replace(cfg, batch_size=4))
