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
                                          'excluded_training_folds': [fold]},
                'truth_candidate_injection': False, 'enumeration_failures_counted_as_misses': True}
               for fold in range(5)]
    summary = summarize_five_fold_formula(reports, expected_molecules=5)
    assert summary['metrics']['top_1'] == .2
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
        '--exclude-fold', '1', '--config', str(options), '--workers', '2'], capture_output=True, text=True)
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
