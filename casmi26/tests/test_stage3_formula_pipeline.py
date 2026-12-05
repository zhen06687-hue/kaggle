"""Observed-only candidate generation, optimizer integration and honest OOF recall."""
from dataclasses import replace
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
from src.pipeline.stage3 import ObservedSpectrumStore, build_observed_cache
from src.pipeline.stage3_formula import (
    FORMULA_PIPELINE_VERSION, FormulaPredictor, FormulaTrainingConfig,
    ObservedPrecursorTable, _model, audit_formula_training,
    collate_observed_formula_spectra, derive_training_bounds,
    evaluate_formula_fold, formula_optimization_step, generate_formula_universe,
    load_fold_formula_queries, prepare_formula_training_cache,
    score_formula_candidates, summarize_five_fold_formula, train_formula_fold,
)


def config(**kwargs):
    options = dict(max_counts={'C': 8, 'H': 20, 'N': 2, 'O': 4},
                   max_isotope_offset=0, fragment_explanation=False,
                   d_model=32, spectrum_layers=1, aggregation_layers=1,
                   embedding_dim=16, heads=4, batch_size=2, steps=2)
    options.update(kwargs)
    return FormulaTrainingConfig(**options)


def observation(formula='C2H6O'):
    mass = exact_formula_mass(formula_counts(formula))
    return {'precursor_mz': neutral_mass_to_precursor_mz(mass, '[M+H]+'),
            'adduct': '[M+H]+', 'ionization_mode': 'positive',
            'ms2_mzs': [20., 30.], 'ms2_normalized_intensities': [.3, 1.],
            'collision_energy_ev': [10., 20.], 'instrument_type': 'timsTOF'}


def fixture(tmp_path):
    smiles = ['CCO', 'c1ccccc1', 'CCCO']
    formulas = ['C2H6O', 'C6H6', 'C3H8O']
    raw = tmp_path / 'raw.parquet'
    rows = [{**observation(formula), 'normalized_smiles': 'FORBIDDEN',
             'molecular_formula': 'POISON', 'exact_neutral_mass': -999.,
             'molecule_id': 'raw_label_id'} for formula in formulas]
    pq.write_table(pa.Table.from_pylist(rows), raw, row_group_size=1)
    meta = tmp_path / 'meta.parquet'
    keys = [canonicalize_smiles_to_ik14(value) for value in smiles]
    pl.DataFrame({'row_id': [0, 1, 2], 'is_clean': [True] * 3,
                  'normalized_smiles': smiles, 'tautomer_inchikey14': keys,
                  'spectrum_fingerprint': ['fp0', 'fp1', 'fp2'],
                  'ingest_lib': ['enveda-180', 'gnps', 'enveda-180'],
                  'instrument_type': ['timsTOF', 'qtof', 'timsTOF']}).write_parquet(meta)
    for fold, train, query in ((0, [0, 1], 2), (1, [0, 2], 1)):
        directory = tmp_path / f'fold_{fold}'
        directory.mkdir()
        pl.DataFrame({'row_id': train}).write_parquet(directory / 'train_indices.parquet')
        pl.DataFrame({'row_id': [query], 'molecule_id': [f'q{fold}']}).write_parquet(directory / 'query_indices.parquet')
        pl.DataFrame({'molecule_id': [f'q{fold}'], 'normalized_smiles': [smiles[query]],
                      'tautomer_inchikey14': [keys[query]]}).write_parquet(directory / 'ground_truth.parquet')
    return raw, meta


def test_candidates_ignore_poisoned_labels_and_use_observed_mass():
    row = observation()
    baseline = generate_formula_universe([row], config())
    poisoned = generate_formula_universe([{**row, 'exact_neutral_mass': 500.,
                                           'molecular_formula': 'C30H99',
                                           'normalized_smiles': 'c1ccccc1',
                                           'precursor_error_ppm': 9000.}], config())
    assert baseline.status == poisoned.status == 'ok'
    assert [c.counts for c in baseline.candidates] == [c.counts for c in poisoned.candidates]
    assert any(c.formula == 'C2H6O' for c in baseline.candidates)
    assert np.array_equal(baseline.features, poisoned.features)
    different = generate_formula_universe([observation('C6H6')], config())
    assert all(c.formula != 'C2H6O' for c in different.candidates)


def test_mass_and_enumeration_failures_are_explicit_never_partial():
    assert generate_formula_universe([{'precursor_mz': 50., 'adduct': 'bad'}], config()).status == 'mass_failure'
    failed = generate_formula_universe([observation()], config(max_states=1))
    assert failed.status == 'enumeration_budget_exceeded'
    assert not failed.candidates and failed.features.shape == (0, 16)
    absent = generate_formula_universe([observation()], config(max_counts={'C': 1, 'H': 4}))
    assert absent.status == 'no_formula_candidates'


def test_audited_nested_fold_intersection_uses_only_common_train_indices(tmp_path):
    raw, meta = fixture(tmp_path)
    molecules, audit = audit_formula_training(meta, tmp_path / 'fold_0', [tmp_path / 'fold_1'])
    assert [row for molecule in molecules for row in molecule.row_ids] == [0]
    assert audit['excluded_training_folds'] == [0, 1]
    assert audit['training_spectra'] == 1
    bounds = derive_training_bounds(molecules, margin=0)
    assert bounds['C'] == 2 and bounds['H'] == 6 and bounds['O'] == 1
    assert bounds['N'] == 0  # The validation benzene/propanol labels are absent.


def test_observed_adduct_sidecar_and_query_loader_project_out_all_labels(tmp_path):
    raw, meta = fixture(tmp_path)
    cache = tmp_path / 'cache'
    build_observed_cache(raw, cache)
    store = ObservedSpectrumStore(cache)
    precursor = ObservedPrecursorTable(raw)
    assert set(precursor.table.column_names) <= set(ObservedPrecursorTable.COLUMNS)
    records = precursor.records([0], store)
    assert records[0]['adduct'] == '[M+H]+'
    assert 'normalized_smiles' not in records[0] and 'exact_neutral_mass' not in records[0]
    queries = load_fold_formula_queries(raw, tmp_path / 'fold_0', batch_size=1)
    assert set(queries) == {'q0'}
    assert queries['q0'][0]['molecule_id'] == 'q0'
    assert 'molecular_formula' not in queries['q0'][0]


def test_prepared_training_cache_does_not_inject_unobserved_truth_formula(tmp_path):
    raw, meta = fixture(tmp_path)
    rows = pq.read_table(raw).to_pylist()
    # Training ethanol has a benzene-mass observation. Its supervised truth must
    # stay absent instead of being force-added to make the loss trainable.
    rows[0]['precursor_mz'] = observation('C6H6')['precursor_mz']
    pq.write_table(pa.Table.from_pylist(rows), raw)
    build_observed_cache(raw, tmp_path / 'cache')
    store = ObservedSpectrumStore(tmp_path / 'cache')
    molecules, audit = audit_formula_training(meta, tmp_path / 'fold_0')
    report = prepare_formula_training_cache(molecules, store, ObservedPrecursorTable(raw),
                                            tmp_path / 'examples', config(), audit)
    db = sqlite3.connect(tmp_path / 'examples/formula_examples.sqlite')
    key = canonicalize_smiles_to_ik14('CCO')
    row = db.execute('SELECT formula_keys,target,status FROM examples WHERE key=?', (key,)).fetchone()
    db.close()
    assert 'C2H6O' not in json.loads(row[0])
    assert row[1] == -1 and row[2] == 'training_truth_outside_universe'
    assert report['counts']['training_truth_not_covered'] == 1
    # Cache reuse checks raw/config/audit provenance and actual SQLite bytes.
    with pytest.raises(ValueError, match='provenance'):
        prepare_formula_training_cache(molecules, store, ObservedPrecursorTable(raw),
                                        tmp_path / 'examples', config(ppm=10.), audit)


def test_actual_optimizer_step_updates_formula_ranker_on_cpu_fixture():
    torch.manual_seed(17)
    torch.set_num_threads(2)
    cfg = config()
    model = _model(cfg).train()
    inputs = collate_observed_formula_spectra([[observation()], [observation('C6H6')]])
    features = torch.randn(2, 3, 16)
    mask = torch.tensor([[True, True, False], [True, True, True]])
    targets = torch.tensor([1, 2])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    old = model.ranker[0].weight.detach().clone()
    loss = formula_optimization_step(model, optimizer, inputs, features, mask, targets)
    assert np.isfinite(loss) and loss > 0
    assert not torch.equal(old, model.ranker[0].weight)
    with pytest.raises(ValueError, match='CUDA'):
        formula_optimization_step(model, optimizer, inputs, features, mask, targets, bf16=True)


def test_formal_training_refuses_cpu_before_preparation_or_file_writes(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='CUDA BF16'):
        train_formula_fold('missing', 'missing', 'missing', 'missing', tmp_path / 'output', config())
    assert not (tmp_path / 'output').exists()


def test_checkpoint_roundtrip_requires_real_formal_provenance_and_predicts_observed_only(tmp_path):
    cfg = config()
    model = _model(cfg)
    payload = {'formula': model.state_dict(), 'version': FORMULA_PIPELINE_VERSION,
               'config': __import__('dataclasses').asdict(cfg), 'formal_training_completed': False,
               'optimizer_steps': 0, 'excluded_training_folds': [0],
               'training_provenance': {'training_audit_sha256': 'a'*64, 'train_indices_sha256': 'b'*64,
                                       'metadata_sha256': 'c'*64, 'excluded_training_folds': [0],
                                       'raw_train_sha256': 'd'*64, 'observed_cache_manifest_sha256': 'e'*64}}
    checkpoint = tmp_path / 'formula.pt'
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match='Smoke or untrained'):
        FormulaPredictor.from_checkpoint(checkpoint, device='cpu')
    # Unit fixture checkpoint is explicitly synthetic; this verifies loading and
    # inference mechanics, not an experimental claim about trained quality.
    payload['formal_training_completed'], payload['optimizer_steps'] = True, 1
    torch.save(payload, checkpoint)
    predictor = FormulaPredictor.from_checkpoint(checkpoint, device='cpu')
    prediction = predictor.predict([observation()])
    assert prediction['status'] == 'ok' and prediction['candidate_count'] >= 1
    assert sum(prediction['probabilities'].values()) == pytest.approx(1.)
    scores = score_formula_candidates(predictor, [observation()], ['C2H6O', 'H6C2O', 'C100H202'])
    assert scores[0] == scores[1] and scores[2] == 0


def test_recall_denominator_includes_missing_budget_and_out_of_universe_queries():
    class Spy:
        provenance = {'excluded_training_folds': [0]}
        seen = []
        def predict(self, rows):
            self.seen.append(rows)
            if not rows:
                return {'status': 'mass_failure', 'probabilities': {}, 'candidate_count': 0}
            if rows[0]['spectrum_id'] == 'budget':
                return {'status': 'enumeration_budget_exceeded', 'probabilities': {}, 'candidate_count': 0}
            return {'status': 'ok', 'probabilities': {'C2H6O': 1.}, 'candidate_count': 1}
    predictor = Spy()
    truth = [{'molecule_id': key, 'normalized_smiles': smiles} for key, smiles in
             [('hit', 'CCO'), ('outside', 'CCCO'), ('budget', 'CCO'), ('missing', 'CCO')]]
    queries = {key: [{'spectrum_id': key, 'precursor_mz': 47.}] for key in ('hit', 'outside', 'budget')}
    report = evaluate_formula_fold(predictor, queries, truth, fold=0, expected_molecules=4)
    assert report['metrics']['molecules'] == 4
    assert report['metrics']['top_1'] == report['metrics']['top_5'] == report['metrics']['top_10'] == .25
    assert report['metrics']['status_counts']['enumeration_budget_exceeded'] == 1
    assert all('normalized_smiles' not in row for group in predictor.seen for row in group)
    with pytest.raises(ValueError, match='excluded'):
        evaluate_formula_fold(predictor, queries, truth, fold=1)


def test_five_fold_formula_summary_requires_all_folds_and_full_denominator():
    reports = [{'fold': fold, 'details': [{'fold': fold, 'molecule_id': f'q{fold}',
                                          'rank': 1 if fold == 0 else None, 'status': 'ok'}],
                'metrics': {'molecules': 1}, 'formal_formula_checkpoint_verified': True,
                'checkpoint_provenance': {'formal_training_completed': True, 'optimizer_steps': 1,
                                          'excluded_training_folds': [fold], 'checkpoint_sha256': str(fold+1)*64,
                                          'metadata_sha256': 'a'*64, 'raw_train_sha256': 'b'*64},
                'truth_candidate_injection': False, 'enumeration_failures_counted_as_misses': True}
               for fold in range(5)]
    summary = summarize_five_fold_formula(reports, expected_molecules=5)
    assert summary['metrics']['top_1'] == .2
    assert summary['checkpoint_provenance_by_fold']['0']['checkpoint_sha256'] == '1'*64
    assert summary['checkpoint_provenance_by_fold']['4']['excluded_training_folds'] == [4]
    with pytest.raises(ValueError, match='five formula folds'):
        summarize_five_fold_formula(reports[:4], expected_molecules=4)
    with pytest.raises(ValueError, match='Incomplete'):
        summarize_five_fold_formula(reports, expected_molecules=1250)


def test_checkpoint_is_bound_to_actual_nested_training_rows_and_audit(tmp_path):
    from dataclasses import asdict
    from src.pipeline.stage3_formula import bind_formula_training_audit
    from src.pipeline.stage3_evaluation import validate_checkpoint_provenance
    from src.utils.artifacts import sha256_file
    raw, meta = fixture(tmp_path)
    molecules, audit = audit_formula_training(meta, tmp_path / 'fold_0', [tmp_path / 'fold_1'])
    folder = tmp_path / 'model'
    build_observed_cache(raw, tmp_path / 'cache')
    store = ObservedSpectrumStore(tmp_path / 'cache')
    audit, binding = bind_formula_training_audit(molecules, audit, meta, tmp_path / 'fold_0', folder, store=store)
    assert pl.read_parquet(folder / 'formula_train_indices.parquet')['row_id'].to_list() == [0]
    cfg = config()
    model = _model(cfg)
    payload = {'formula': model.state_dict(), 'version': FORMULA_PIPELINE_VERSION, 'config': asdict(cfg),
               'formal_training_completed': True, 'optimizer_steps': 1,
               'excluded_training_folds': [0, 1], 'training_provenance': binding}
    checkpoint = folder / 'weights.pt'
    torch.save(payload, checkpoint)
    provenance = validate_checkpoint_provenance(checkpoint, folder / 'formula_training_audit.json',
        cv_root=tmp_path, excluded_folds=[0, 1], metadata_path=meta, raw_train_path=raw,
        train_indices_path=folder / 'formula_train_indices.parquet')
    predictor = FormulaPredictor.from_checkpoint(checkpoint, device='cpu', provenance=provenance)
    assert predictor.provenance['excluded_training_folds'] == [0, 1]
    bad = {**provenance, 'training_audit_sha256': 'd' * 64}
    with pytest.raises(ValueError, match='provenance mismatch'):
        FormulaPredictor.from_checkpoint(checkpoint, device='cpu', provenance=bad)
    payload.pop('training_provenance')
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match='actual training audit'):
        FormulaPredictor.from_checkpoint(checkpoint, device='cpu')


def test_cli_preparation_publishes_matching_audit_and_cache_without_training(tmp_path):
    import subprocess
    import sys
    from dataclasses import asdict
    raw, meta = fixture(tmp_path)
    options = tmp_path / 'config.json'
    options.write_text(json.dumps(asdict(config())))
    script = Path(__file__).resolve().parents[1] / 'scripts/train_stage3_formula.py'
    output = tmp_path / 'prepared'
    result = subprocess.run([sys.executable, str(script), '--mode', 'prepare',
        '--raw-train', str(raw), '--metadata', str(meta), '--cv-root', str(tmp_path),
        '--cache', str(tmp_path / 'cache'), '--output', str(output), '--fold', '0',
        '--exclude-fold', '1', '--config', str(options), '--workers', '2', '--universe-cache', str(tmp_path / 'shared_cli'),
        '--init-spectrum-checkpoint', str(tmp_path / 'future_retriever.pt')], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['gpu_training_executed'] is False
    audit = json.loads((output / 'formula_training_audit.json').read_text())
    manifest = json.loads((output / 'examples/formula_examples_manifest.json').read_text())
    assert manifest['provenance']['audit'] == audit
    assert audit['excluded_training_folds'] == [0, 1]
    assert not list(output.glob('*.pt'))


def test_unsupported_training_and_validation_formula_elements_are_explicit_misses(tmp_path):
    raw, meta = fixture(tmp_path)
    build_observed_cache(raw, tmp_path / 'cache')
    store = ObservedSpectrumStore(tmp_path / 'cache')
    molecules, audit = audit_formula_training(meta, tmp_path / 'fold_0')
    molecules = [replace(molecules[0], formula='NaCl')]
    report = prepare_formula_training_cache(molecules, store, ObservedPrecursorTable(raw),
                                            tmp_path / 'examples', config(), audit)
    assert report['counts']['unsupported_training_formula'] == 1
    assert report['counts']['training_truth_not_covered'] == 1
    with pytest.raises(ValueError, match='No supported training formulas'):
        derive_training_bounds(molecules)
    class ObservedOnly:
        provenance = {'excluded_training_folds': [0]}
        def predict(self, rows):
            return {'status': 'ok', 'probabilities': {'C2H6O': 1.}, 'candidate_count': 1}
    result = evaluate_formula_fold(ObservedOnly(), {'q': [observation()]},
        [{'molecule_id': 'q', 'normalized_smiles': '[Na+].[Cl-]'}], fold=0)
    assert result['metrics']['top_1'] == 0
    assert result['details'][0]['status'] == 'unsupported_truth_formula'


def test_production_formula_loader_requires_opt_in_locked_selection_and_completed_weights(tmp_path):
    from dataclasses import asdict
    from src.utils.artifacts import sha256_file
    cfg = config()
    binding = {'training_audit_sha256': 'a'*64, 'train_indices_sha256': 'b'*64,
               'metadata_sha256': 'c'*64, 'raw_train_sha256': 'd'*64,
               'observed_cache_manifest_sha256': 'e'*64, 'excluded_training_folds': [],
               'purpose': 'production_all_clean', 'training_scope': 'all_clean_release',
               'cv_selection_report_sha256': 'f'*64}
    payload = {'formula': _model(cfg).state_dict(), 'version': FORMULA_PIPELINE_VERSION,
               'config': asdict(cfg), 'formal_training_completed': True, 'optimizer_steps': 1,
               'excluded_training_folds': [], 'training_provenance': binding}
    checkpoint = tmp_path / 'production.pt'
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match='release authorization'):
        FormulaPredictor.from_checkpoint(checkpoint, device='cpu')
    provenance = {**binding, 'checkpoint_sha256': sha256_file(checkpoint)}
    predictor = FormulaPredictor.from_checkpoint(checkpoint, device='cpu', allow_production=True,
                                                  provenance=provenance)
    assert predictor.provenance['excluded_training_folds'] == []
    with pytest.raises(ValueError, match='not trained with this validation fold'):
        evaluate_formula_fold(predictor, {}, [], fold=0)
    wrong = {**provenance, 'cv_selection_report_sha256': '0'*64}
    with pytest.raises(ValueError, match='release provenance mismatch'):
        FormulaPredictor.from_checkpoint(checkpoint, device='cpu', allow_production=True, provenance=wrong)
    payload['formal_training_completed'] = False
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match='release authorization'):
        FormulaPredictor.from_checkpoint(checkpoint, device='cpu', require_formal=False, allow_production=True)


def test_declared_formula_bound_misses_are_counted_in_full_validation_denominator():
    class Bounded:
        provenance = {'excluded_training_folds': [0]}
        config = config(max_counts={'C': 8, 'H': 20, 'O': 4})
        def predict(self, rows):
            return {'status': 'ok', 'probabilities': {'C2H6O': 1.}, 'candidate_count': 1}
    result = evaluate_formula_fold(Bounded(), {'q': [observation()]},
        [{'molecule_id': 'q', 'normalized_smiles': 'CCCl'}], fold=0)
    assert result['metrics']['molecules'] == 1 and result['metrics']['top_10'] == 0
    assert result['metrics']['truth_outside_declared_bounds_molecules'] == 1
    assert result['metrics']['incomplete_candidate_search_molecules'] == 0
    assert result['details'][0]['truth_within_declared_bounds'] is False


def test_shared_universe_cache_reuses_observations_across_folds_without_labels(tmp_path):
    from src.pipeline.stage3_formula import _FormulaUniverseCache, _universe_cache_namespace, _observed_formula_digest
    raw, meta = fixture(tmp_path)
    build_observed_cache(raw, tmp_path / 'cache')
    store = ObservedSpectrumStore(tmp_path / 'cache')
    precursors = ObservedPrecursorTable(raw)
    shared = tmp_path / 'shared_universes'
    for fold in (0, 1):
        molecules, audit = audit_formula_training(meta, tmp_path / f'fold_{fold}')
        report = prepare_formula_training_cache(molecules, store, precursors, tmp_path / f'examples{fold}',
                                                config(preparation_workers=2), audit, universe_cache_path=shared)
        assert report['counts']['universe_cache_miss'] == (2 if fold == 0 else 1)
        assert report['counts'].get('universe_cache_hit', 0) == (0 if fold == 0 else 1)
        assert report['shared_universe_cache']['contains_supervised_labels'] is False
    db = sqlite3.connect(shared / 'formula_universes.sqlite')
    assert db.execute('SELECT COUNT(*) FROM universes').fetchone()[0] == 3
    stored, storage_type = db.execute('SELECT candidates,typeof(candidates) FROM universes LIMIT 1').fetchone()
    assert storage_type == 'blob' and isinstance(stored, bytes)
    import zlib
    assert isinstance(json.loads(zlib.decompress(stored)), list)
    columns = {row[1] for row in db.execute('PRAGMA table_info(universes)')}
    assert not columns.intersection({'target', 'truth_formula', 'molecule_key', 'fold'})
    db.close()
    observed = precursors.records([0], store)
    assert _observed_formula_digest(observed) == _observed_formula_digest([
        {**observed[0], 'normalized_smiles': 'SECRET', 'molecular_formula': 'C999', 'exact_neutral_mass': 900.}])
    assert _universe_cache_namespace(store, config())[0] != _universe_cache_namespace(store, config(max_states=20))[0]


@pytest.mark.parametrize('corrupt_column', ['features', 'candidates'])
def test_shared_universe_cache_rejects_corruption_and_matches_target_only_after_lookup(tmp_path, corrupt_column):
    raw, meta = fixture(tmp_path)
    build_observed_cache(raw, tmp_path / 'cache')
    store = ObservedSpectrumStore(tmp_path / 'cache')
    precursors = ObservedPrecursorTable(raw)
    molecules, audit = audit_formula_training(meta, tmp_path / 'fold_0')
    first = [next(m for m in molecules if m.formula == 'C2H6O')]
    shared = tmp_path / 'shared'
    prepare_formula_training_cache(first, store, precursors, tmp_path / 'first', config(), audit, universe_cache_path=shared)
    poisoned_label = [replace(first[0], formula='C6H6')]
    result = prepare_formula_training_cache(poisoned_label, store, precursors, tmp_path / 'second', config(), audit,
                                           universe_cache_path=shared)
    assert result['counts']['universe_cache_hit'] == 1
    assert result['counts']['training_truth_not_covered'] == 1
    db = sqlite3.connect(shared / 'formula_universes.sqlite')
    db.execute(f"UPDATE universes SET {corrupt_column}=?", (b'corrupt',))
    db.commit()
    db.close()
    with pytest.raises(ValueError, match='record integrity'):
        prepare_formula_training_cache(first, store, precursors, tmp_path / 'third', config(), audit,
                                        universe_cache_path=shared)


def test_formula_optimizer_resume_preserves_weights_optimizer_and_rng(tmp_path):
    import random
    from src.pipeline.stage3_formula import _save_formula_training_state, _restore_formula_training_state
    cfg = config()
    torch.manual_seed(61)
    model = _model(cfg).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    inputs = collate_observed_formula_spectra([[observation()], [observation('C6H6')]])
    features = torch.randn(2, 3, 16)
    mask = torch.ones(2, 3, dtype=torch.bool)
    targets = torch.tensor([1, 2])
    rng = random.Random(43)
    binding = {'audit': 'actual-fixture-binding'}
    formula_optimization_step(model, optimizer, inputs, features, mask, targets)
    state_path = tmp_path / 'resume.pt'
    _save_formula_training_state(state_path, model, optimizer, cfg, binding, rng, 1, [{'step': 0}])
    expected_choice = rng.random()
    formula_optimization_step(model, optimizer, inputs, features, mask, targets)
    expected = {key: value.detach().clone() for key, value in model.state_dict().items()}
    resumed = _model(cfg).train()
    resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=1e-3)
    step, history = _restore_formula_training_state(state_path, resumed, resumed_optimizer, cfg, binding, rng)
    assert step == 1 and history == [{'step': 0}] and rng.random() == expected_choice
    formula_optimization_step(resumed, resumed_optimizer, inputs, features, mask, targets)
    for key, value in resumed.state_dict().items():
        assert torch.equal(value, expected[key]), key
    with pytest.raises(ValueError, match='provenance/configuration'):
        _restore_formula_training_state(state_path, resumed, resumed_optimizer, cfg, {'audit': 'wrong'}, rng)
    with pytest.raises(ValueError, match='provenance/configuration'):
        _restore_formula_training_state(state_path, resumed, resumed_optimizer, replace(cfg, steps=3), binding, rng)


def _warm_start_fixture(tmp_path, *, source_folds=(0,), production=False):
    tmp_path.mkdir(parents=True, exist_ok=True)
    from dataclasses import asdict
    from src.models.jestr_mist_retriever import HierarchicalSpectrumEncoder, GRAPH_FEATURE_SCHEMA_VERSION
    from src.pipeline.stage3 import audit_training_exclusions, audit_production_training, TrainingConfig, write_json
    from src.utils.artifacts import sha256_file
    raw, meta = fixture(tmp_path)
    build_observed_cache(raw, tmp_path / 'observed')
    store = ObservedSpectrumStore(tmp_path / 'observed', verify_hashes=True)
    folder = tmp_path / 'retriever'
    cfg = replace(config(), aggregation_layers=2, embedding_dim=256, heads=8)
    selected_path = None
    if production:
        selected_path = tmp_path / 'selected_cv.json'
        metrics = {'overall': {'molecules': 1250, 'mrr_at_25': .2},
                   'natural_products': {'molecules': 250}}
        # A small schema fixture exercises binding checks; it is not a CV result.
        write_json(selected_path, {'status': 'STAGE3_NESTED_OOF_EVALUATED',
            'full_five_fold_cv_completed': True, 'nested_fusion_completed': True,
            'metadata_sha256': sha256_file(meta), 'raw_train_sha256': sha256_file(raw),
            'candidate_contrasts': {contrast: {'ablations': {'nested_fusion': metrics}}
                                    for contrast in ('original', 'expanded')}})
        _, audit = audit_production_training(meta, folder, cv_selection_report_path=selected_path,
                                             raw_train_sha256=sha256_file(raw))
        audit_path = folder / 'production_training_audit.json'
    else:
        _, audit = audit_training_exclusions(meta, tmp_path, source_folds, folder)
        audit_path = folder / 'fold_training_audit.json'
    write_json(audit_path, audit)
    binding = {'training_audit_sha256': sha256_file(audit_path),
               'train_indices_sha256': audit['train_indices_sha256'], 'metadata_sha256': sha256_file(meta),
               'raw_train_sha256': sha256_file(raw),
               'observed_cache_manifest_sha256': sha256_file(store.root / 'manifest.json'),
               'excluded_training_folds': [] if production else list(source_folds)}
    if production:
        binding.update(purpose='production_all_clean', training_scope='all_clean_release',
                       cv_selection_report_sha256=sha256_file(selected_path))
    source = HierarchicalSpectrumEncoder(d_model=cfg.d_model, num_layers=cfg.spectrum_layers)
    payload = {'spectrum': source.state_dict(), 'molecular': {},
               'config': asdict(TrainingConfig(d_model=cfg.d_model, spectrum_layers=cfg.spectrum_layers,
                                              pretrain_steps=1, finetune_steps=1)),
               'completed_phases': ['pretrain', 'domain_finetune'],
               'graph_feature_schema': GRAPH_FEATURE_SCHEMA_VERSION, 'training_provenance': binding}
    checkpoint = folder / 'retriever_weights.pt'
    torch.save(payload, checkpoint)
    return raw, meta, store, cfg, payload, checkpoint, selected_path


def _initialize_from_fixture(data, *, target_folds=(0,), target_production=False, cfg=None, rows=None):
    from src.pipeline.stage3_formula import _initialize_formula_spectrum
    raw, meta, store, original_cfg, payload, checkpoint, selected = data
    cfg = cfg or original_cfg
    target = dict(payload['training_provenance'])
    target['excluded_training_folds'] = [] if target_production else list(target_folds)
    if target_production:
        target.update(purpose='production_all_clean', training_scope='all_clean_release')
    else:
        target.pop('purpose', None)
        target.pop('training_scope', None)
        target.pop('cv_selection_report_sha256', None)
    model = _model(cfg)
    before_ranker = {name: tensor.clone() for name, tensor in model.ranker.state_dict().items()}
    proof = _initialize_formula_spectrum(model, checkpoint, cfg, target, metadata_path=meta,
        raw_train_path=raw, observed_cache_manifest_path=store.root / 'manifest.json',
        target_row_ids=rows if rows is not None else ([0, 1, 2] if target_production else [0, 1]),
        cv_root=raw.parent, cv_selection_report_path=selected)
    for name, tensor in before_ranker.items():
        assert torch.equal(tensor, model.ranker.state_dict()[name])
    return model, proof


def test_formula_warm_start_loads_only_audited_matching_spectrum_tower(tmp_path):
    data = _warm_start_fixture(tmp_path)
    model, proof = _initialize_from_fixture(data)
    for name, tensor in model.spectrum_encoder.state_dict().items():
        assert torch.equal(tensor, data[4]['spectrum'][name])
    assert proof['initialization_scope'] == 'same_fold'
    assert proof['source_excluded_training_folds'] == [0]
    assert proof['required_excluded_training_folds'] == [0]
    assert len(proof['checkpoint_sha256']) == 64


def test_formula_warm_start_allows_stricter_source_exclusions_without_relabeling(tmp_path):
    data = _warm_start_fixture(tmp_path, source_folds=(0, 1))
    _, proof = _initialize_from_fixture(data)
    assert proof['initialization_scope'] == 'stricter_fold_exclusions'
    assert proof['excluded_training_folds'] == [0, 1]
    assert proof['required_excluded_training_folds'] == [0]
    with pytest.raises(ValueError, match='supervised rows exceed'):
        _initialize_from_fixture(data, rows=[1])


def test_formula_warm_start_rejects_foreign_fold_and_missing_inner_exclusion(tmp_path):
    data = _warm_start_fixture(tmp_path, source_folds=(1,))
    with pytest.raises(ValueError, match='every FormulaNet held-out fold'):
        _initialize_from_fixture(data, target_folds=(0,))
    same = _warm_start_fixture(tmp_path / 'other', source_folds=(0,))
    with pytest.raises(ValueError, match='every FormulaNet held-out fold'):
        _initialize_from_fixture(same, target_folds=(0, 1))


@pytest.mark.parametrize('change', ['smoke', 'incomplete', 'zero_steps', 'resume_state'])
def test_formula_warm_start_rejects_unfinished_retriever_sources(tmp_path, change):
    data = _warm_start_fixture(tmp_path)
    payload = data[4]
    if change == 'smoke':
        payload['config']['smoke_seconds'] = 120.
    elif change == 'incomplete':
        payload['completed_phases'] = ['pretrain']
    elif change == 'zero_steps':
        payload['config']['pretrain_steps'] = 0
    else:
        payload['training_progress'] = {'phase_index': 1}
    torch.save(payload, data[5])
    with pytest.raises(ValueError, match='smoke or incomplete'):
        _initialize_from_fixture(data)


@pytest.mark.parametrize('override', [{'d_model': 64}, {'heads': 4}, {'aggregation_layers': 1}, {'embedding_dim': 16}])
def test_formula_warm_start_checks_architecture_even_when_head_weight_shapes_match(tmp_path, override):
    data = _warm_start_fixture(tmp_path)
    with pytest.raises(ValueError, match='architecture differs'):
        _initialize_from_fixture(data, cfg=replace(data[3], **override))


def test_formula_warm_start_checks_actual_source_audit_and_observation_binding(tmp_path):
    from src.utils.artifacts import sha256_file
    data = _warm_start_fixture(tmp_path)
    audit_path = data[5].parent / 'fold_training_audit.json'
    audit = json.loads(audit_path.read_text())
    audit['official_identity_overlap'] = 1
    audit_path.write_text(json.dumps(audit))
    data[4]['training_provenance']['training_audit_sha256'] = sha256_file(audit_path)
    torch.save(data[4], data[5])
    with pytest.raises(ValueError, match='zero-leakage'):
        _initialize_from_fixture(data)
    other = _warm_start_fixture(tmp_path / 'other')
    raw, meta, store, cfg, payload, checkpoint, _ = other
    from src.pipeline.stage3_formula import _initialize_formula_spectrum
    wrong_target = {**payload['training_provenance'], 'raw_train_sha256': '0'*64}
    with pytest.raises(ValueError, match='data/cache binding mismatch'):
        _initialize_formula_spectrum(_model(cfg), checkpoint, cfg, wrong_target,
            metadata_path=meta, raw_train_path=raw, observed_cache_manifest_path=store.root/'manifest.json',
            target_row_ids=[0, 1], cv_root=raw.parent)


def test_formula_warm_start_enforces_cv_production_separation_and_locked_release(tmp_path):
    cv_data = _warm_start_fixture(tmp_path / 'cv')
    with pytest.raises(ValueError, match='mix CV and production'):
        _initialize_from_fixture(cv_data, target_production=True)
    production = _warm_start_fixture(tmp_path / 'production', production=True)
    with pytest.raises(ValueError, match='mix CV and production'):
        _initialize_from_fixture(production)
    _, proof = _initialize_from_fixture(production, target_production=True)
    assert proof['initialization_scope'] == 'production_all_clean'
    assert proof['excluded_training_folds'] == []
    assert proof['cv_selection_report_sha256'] == production[4]['training_provenance']['cv_selection_report_sha256']


def test_formula_universe_namespace_tracks_generation_not_training_initialization(tmp_path, monkeypatch):
    import src.pipeline.stage3_formula as module
    raw, _ = fixture(tmp_path)
    build_observed_cache(raw, tmp_path / 'cache')
    store = ObservedSpectrumStore(tmp_path / 'cache')
    before, payload = module._universe_cache_namespace(store, config())
    assert 'pipeline/stage3_formula.py' not in json.loads(payload)['source_sha256']
    monkeypatch.setattr(module, '_initialize_formula_spectrum', lambda *args, **kwargs: None)
    assert module._universe_cache_namespace(store, config())[0] == before
    original = module.generate_formula_universe
    def changed_generation(*args, **kwargs):
        return original(*args, **kwargs)
    monkeypatch.setattr(module, 'generate_formula_universe', changed_generation)
    assert module._universe_cache_namespace(store, config())[0] != before


def test_formula_warm_start_provenance_protects_resume_and_never_overwrites_cf_weights(tmp_path):
    import random
    from src.pipeline.stage3_formula import _save_formula_training_state, _restore_formula_training_state
    data = _warm_start_fixture(tmp_path)
    model, proof = _initialize_from_fixture(data)
    cfg = data[3]
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    inputs = collate_observed_formula_spectra([[observation()], [observation('C6H6')]])
    features = torch.randn(2, 2, 16)
    mask, targets = torch.ones(2, 2, dtype=torch.bool), torch.tensor([0, 1])
    formula_optimization_step(model, optimizer, inputs, features, mask, targets)
    trained = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    binding = {'spectrum_initialization': proof, 'actual_cf_audit': 'fixture'}
    state_path = tmp_path / 'cf_state.pt'
    rng = random.Random(41)
    _save_formula_training_state(state_path, model, optimizer, cfg, binding, rng, 1, [])
    restored, same_proof = _initialize_from_fixture(data)
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
    _restore_formula_training_state(state_path, restored, restored_optimizer, cfg,
        {'spectrum_initialization': same_proof, 'actual_cf_audit': 'fixture'}, rng)
    for name, tensor in restored.state_dict().items():
        assert torch.equal(tensor, trained[name])
    # A different valid source may share every data/fold binding, but its SHA
    # still prevents silently resuming the CF optimizer under another init.
    data[4]['spectrum']['retrieval_head.bias'].add_(.1)
    torch.save(data[4], data[5])
    different, different_proof = _initialize_from_fixture(data)
    assert different_proof['checkpoint_sha256'] != proof['checkpoint_sha256']
    with pytest.raises(ValueError, match='provenance/configuration'):
        _restore_formula_training_state(state_path, different,
            torch.optim.AdamW(different.parameters(), lr=1e-3), cfg,
            {'spectrum_initialization': different_proof, 'actual_cf_audit': 'fixture'}, rng)
