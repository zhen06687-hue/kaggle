"""Small real model/chemistry tests; these are not production-CV evidence."""
from __future__ import annotations

import importlib.util
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

SPEC = importlib.util.spec_from_file_location('stage6b_ours_adapter', Path(__file__).parents[1] / 'ours_adapter.py')
adapter_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(adapter_module)
Stage5TopKAdapter = adapter_module.Stage5TopKAdapter
formula_subset_features = adapter_module.formula_subset_features
stable_z = adapter_module.stable_z


def config(**changes):
    from src.pipeline.stage3_formula import FormulaTrainingConfig
    values = dict(d_model=16, spectrum_layers=1, aggregation_layers=1, embedding_dim=8,
        heads=4, max_counts={'C': 6, 'H': 20, 'O': 4, 'N': 2}, fragment_explanation=True,
        max_isotope_offset=0, max_hypotheses=8, max_states=100_000, max_fragment_states=50_000)
    values.update(changes)
    return FormulaTrainingConfig(**values)


def spectra(formula='C3H8O'):
    from src.models.formula_net import exact_formula_mass, formula_counts
    mass = exact_formula_mass(formula_counts(formula))
    return [{'molecule_id': 'query', 'spectrum_id': 'spectrum', 'precursor_mz': mass + 1.007276466621,
        'adduct': '[M+H]+', 'ionization_mode': 'positive', 'instrument_type': 'Orbitrap',
        'collision_energy_ev': 20., 'ms2_mzs': [19.018, 31.018, 43.054],
        'ms2_normalized_intensities': [0.2, 1., 0.7]}]


def request():
    return {'molecule_id': 'query', 'spectra': spectra(), 'candidates': [
        {'candidate_id': 'propanol', 'smiles': 'CCCO'},
        {'candidate_id': 'isopropanol', 'smiles': 'CC(O)C'},
        {'candidate_id': 'bad', 'smiles': 'this is not smiles'},
    ]}


def tiny_models(fold, *, rotated=False):
    from src.models.jestr_mist_retriever import HierarchicalSpectrumEncoder, MolecularGraphEncoder
    from src.pipeline.stage3_evaluation import RetrieverPredictor
    from src.pipeline.stage3_formula import FormulaPredictor, _model
    torch.manual_seed(1234)
    spectrum = HierarchicalSpectrumEncoder(d_model=16, num_layers=1, aggregation_layers=1,
        heads=4, embedding_dim=8, dropout=0.)
    molecular = MolecularGraphEncoder(hidden=16, embedding_dim=8, layers=1)
    if rotated:
        # Independently permute each fold's latent coordinate axes on BOTH sides.
        shift = fold + 1
        order = torch.arange(8).roll(shift)
        with torch.no_grad():
            for head in (spectrum.retrieval_head, molecular.output[-1]):
                head.weight.copy_(head.weight[order].clone())
                head.bias.copy_(head.bias[order].clone())
    proof = {'excluded_training_folds': [fold], 'checkpoint_sha256': str(fold) * 64}
    retriever = RetrieverPredictor(spectrum, molecular, device='cpu', provenance=proof)
    cf = FormulaPredictor(_model(config()), config(), device='cpu', provenance=proof)
    return retriever, cf


def test_stable_z_unavailable_constant_and_extreme_values():
    assert np.array_equal(stable_z([1., 1., np.nan, np.inf]), [0., 0., 0., 0.])
    values = stable_z([-1e308, 1e308, np.nan])
    assert np.allclose(values, [-1., 1., 0.])
    assert np.allclose(stable_z([1., 2., 99.], [True, True, False]), [-1., 1., 0.])
    with pytest.raises(ValueError):
        stable_z([1., 2.], [True])


@pytest.mark.parametrize('fragment_explanation', [False, True])
def test_proposed_formula_features_match_real_independent_universe(fragment_explanation):
    from src.pipeline.stage3_formula import generate_formula_universe
    cfg = config(fragment_explanation=fragment_explanation)
    rows = spectra()
    universe = generate_formula_universe(rows, cfg)
    assert universe.status == 'ok' and universe.candidates
    formulas = [candidate.formula for candidate in universe.candidates]
    actual, available, diagnostics = formula_subset_features(rows, formulas + ['C100H200'], cfg)
    assert available[:-1].all() and not available[-1]
    np.testing.assert_allclose(actual[:-1], universe.features, rtol=0., atol=1e-7)
    assert diagnostics['formula_universe_enumerated'] is False
    # Query truth columns have no pathway into feature generation.
    dirty = [{**row, 'formula': 'C100H200', 'normalized_smiles': 'CC',
              'ground_truth': 'incorrect', 'target': 1} for row in rows]
    repeated = formula_subset_features(dirty, formulas + ['C100H200'], cfg)
    np.testing.assert_array_equal(repeated[0], actual)
    np.testing.assert_array_equal(repeated[1], available)


def test_formula_raw_logits_match_real_predictor_on_matching_candidates():
    from src.pipeline.stage3_formula import generate_formula_universe, collate_observed_formula_spectra
    nn, cf = tiny_models(0)
    rows = spectra()
    universe = generate_formula_universe(rows, cf.config)
    formulas = [candidate.formula for candidate in universe.candidates]
    actual, _ = adapter_module._formula_logits_many(cf, [rows], [formulas], batch_size=2)
    with torch.inference_mode():
        expected = cf.model(**collate_observed_formula_spectra([rows], device='cpu'),
            formula_features=torch.tensor(universe.features[None])).numpy()[0]
    np.testing.assert_allclose(actual[0], expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize('offset,expected_available', [(0.5e-9, True), (2e-9, False)])
def test_formula_ppm_boundary_uses_existing_one_nanodalton_tolerance(monkeypatch, offset, expected_available):
    import src.chemistry.mass_triangulation as triangulation
    from src.models.formula_net import exact_formula_mass, formula_counts
    from src.pipeline.stage3_formula import generate_formula_universe
    mass = exact_formula_mass(formula_counts('C3H8O'))
    center = (mass + offset) / (1 - 15e-6)
    observation = {'mass_hypotheses': [{'neutral_mass': center, 'ppm_window': 15.}],
        'hypotheses_truncated': False}
    monkeypatch.setattr(triangulation, 'triangulate_mass', lambda *a, **kw: observation)
    # stage3_formula imported its own alias, which must point to the same observed proof.
    import src.pipeline.stage3_formula as formula_pipeline
    monkeypatch.setattr(formula_pipeline, 'triangulate_mass', lambda *a, **kw: observation)
    cfg = config(fragment_explanation=False)
    universe = generate_formula_universe(spectra(), cfg)
    present = any(candidate.formula == 'C3H8O' for candidate in universe.candidates)
    assert present is expected_available
    _, actual, _ = formula_subset_features(spectra(), ['C3H8O'], cfg)
    assert bool(actual[0]) is expected_available


def test_five_fold_scalar_scores_invariant_to_independent_latent_rotations(monkeypatch):
    calls = []
    preparation_calls = []
    original_prepare = adapter_module.formula_subset_features
    def counted_prepare(*args):
        preparation_calls.append(1)
        return original_prepare(*args)
    monkeypatch.setattr(adapter_module, 'formula_subset_features', counted_prepare)
    def loader(fold, device):
        calls.append(fold)
        return tiny_models(fold, rotated=True)
    adapter = Stage5TopKAdapter(loader, device='cpu', require_cuda=False, query_batch_size=2)
    result = adapter.score_requests([request()])
    assert calls == [0, 1, 2, 3, 4]
    assert result[0]['candidate_ids'] == ['propanol', 'isopropanol', 'bad']
    assert result[0]['smiles'] == ['CCCO', 'CC(O)C', 'this is not smiles']
    assert result[0]['spec_available'] == [True, True, False]
    assert result[0]['formula_available'] == [True, True, False]
    assert result[0]['cosine_mean'][-1] is None
    assert result[0]['z_ours_spec'][-1] == 0.
    assert len(preparation_calls) == 1  # Real chemistry reused across all five compatible folds.
    single = Stage5TopKAdapter(lambda f, d: tiny_models(f), reporting_fold=0,
        device='cpu', require_cuda=False).score_requests([request()])
    np.testing.assert_allclose(result[0]['cosine_mean'][:2], single[0]['cosine_mean'][:2], atol=1e-6)
    assert adapter.last_report['latent_vectors_averaged'] is False
    assert adapter.last_report['catalogue_or_embedding_index_opened'] is False
    assert adapter.last_report['cuda_used'] is False
    assert adapter.last_report['unique_formula_preparation_configurations'] == 1
    json.dumps(result, allow_nan=False)


def test_wrong_heldout_fold_fails_instead_of_using_training_seen_model():
    adapter = Stage5TopKAdapter(lambda f, d: tiny_models(1), reporting_fold=0,
        device='cpu', require_cuda=False)
    with pytest.raises(ValueError, match='matching held-out'):
        adapter.score_requests([request()])


def test_explicit_device_cannot_be_misreported_by_loader():
    def bad_loader(fold, device):
        nn, cf = tiny_models(fold)
        nn.device = 'meta'
        return nn, cf
    adapter = Stage5TopKAdapter(bad_loader, reporting_fold=0, device='cpu', require_cuda=False)
    with pytest.raises(ValueError, match='model device differs'):
        adapter.score_requests([request()])


def test_candidate_cap_duplicate_ids_and_cuda_guard_precede_inference():
    def forbidden_loader(*args):
        raise AssertionError('No model should load for invalid input')
    adapter = Stage5TopKAdapter(forbidden_loader, reporting_fold=0, device='cpu', require_cuda=False)
    oversized = request()
    oversized['candidates'] = [{'candidate_id': str(i), 'smiles': 'CCCO'} for i in range(41)]
    with pytest.raises(ValueError, match='1..40'):
        adapter.score_requests([oversized])
    duplicated = request()
    duplicated['candidates'][1]['candidate_id'] = 'propanol'
    with pytest.raises(ValueError, match='Duplicate candidate'):
        adapter.score_requests([duplicated])
    with pytest.raises(RuntimeError, match='Real CUDA'):
        Stage5TopKAdapter(forbidden_loader, device='cpu')


def test_from_bundle_rejects_wrong_manifest_without_opening_bulk(tmp_path):
    (tmp_path / 'stage5_bundle_manifest.json').write_text('{}')
    with pytest.raises(ValueError, match='manifest SHA'):
        Stage5TopKAdapter.from_bundle(tmp_path, expected_manifest_sha256='0' * 64,
            device='cpu', require_cuda=False)


def bundle_fixture(root):
    files, folds = [], []
    for fold in range(5):
        row = {'fold': fold}
        for name, filename in [('retriever', 'retriever.pt'), ('formula', 'formula.pt')]:
            relative = f'models/fold_{fold}/{filename}'
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f'synthetic_test_binding_{fold}_{name}'.encode())
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            files.append({'path': relative, 'sha256': digest, 'size_bytes': path.stat().st_size, 'role': 'model'})
            row[name] = {'path': relative, 'checkpoint_sha256': digest,
                'training_provenance': {'excluded_training_folds': [fold]}}
        folds.append(row)
    provenance = root / 'model_provenance.json'
    provenance.write_text(json.dumps({'folds': folds}))
    files.append({'path': provenance.name, 'sha256': hashlib.sha256(provenance.read_bytes()).hexdigest(),
        'size_bytes': provenance.stat().st_size, 'role': 'metadata'})
    # A deliberately absent bulk asset: opening the entire catalogue would fail.
    files.append({'path': 'catalog/not_present.npy', 'sha256': '0' * 64,
        'size_bytes': 100_000_000_000, 'role': 'catalog'})
    manifest = root / 'stage5_bundle_manifest.json'
    manifest.write_text(json.dumps({'layout': {'model_provenance': provenance.name}, 'files': files}))
    return hashlib.sha256(manifest.read_bytes()).hexdigest()


def test_bound_bundle_loads_only_requested_fold_models_and_not_missing_catalogue(tmp_path, monkeypatch):
    from src.pipeline.stage3_evaluation import RetrieverPredictor
    from src.pipeline.stage3_formula import FormulaPredictor
    digest = bundle_fixture(tmp_path)
    opened = []
    def load(cls, path, *, provenance, device, allow_production):
        assert provenance['checkpoint_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
        fold = int(path.parent.name.split('_')[1])
        opened.append(str(path.relative_to(tmp_path)))
        return tiny_models(fold)[0 if cls is RetrieverPredictor else 1]
    monkeypatch.setattr(RetrieverPredictor, 'from_checkpoint', classmethod(load))
    monkeypatch.setattr(FormulaPredictor, 'from_checkpoint', classmethod(load))
    adapter = Stage5TopKAdapter.from_bundle(tmp_path, expected_manifest_sha256=digest,
        reporting_fold=2, device='cpu', require_cuda=False)
    result = adapter.score_requests([request()])
    assert len(result) == 1
    assert opened == ['models/fold_2/retriever.pt', 'models/fold_2/formula.pt']


def test_provenance_bytes_are_verified_before_loader_runs(tmp_path):
    digest = bundle_fixture(tmp_path)
    (tmp_path / 'model_provenance.json').write_text('{"changed": true}')
    with pytest.raises(ValueError, match='provenance SHA'):
        Stage5TopKAdapter.from_bundle(tmp_path, expected_manifest_sha256=digest,
            device='cpu', require_cuda=False)
