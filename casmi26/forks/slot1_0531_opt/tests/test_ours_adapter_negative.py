"""CPU polarity logic checks, not actual negative-ion GPU/CV evidence.

The frozen adapter and diagnostic Notebook are deliberately unchanged. Real
RDKit chemistry and tiny instances of the production model classes exercise
negative and mixed-polarity observations through their existing interfaces.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

SPEC = importlib.util.spec_from_file_location('_stage6b_negative_test_helpers',
    Path(__file__).with_name('test_ours_adapter.py'))
helpers = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(helpers)
adapter_module = helpers.adapter_module


def observations(adducts=('[M-H]-',)):
    from src.chemistry.adducts import neutral_mass_to_precursor_mz, parse_adduct
    from src.models.formula_net import exact_formula_mass, formula_counts
    parent = exact_formula_mass(formula_counts('C3H8O'))
    fragments = [exact_formula_mass(formula_counts(formula)) for formula in ('H2O', 'CH2O', 'C2H4')]
    return [{'molecule_id': 'polarity_query', 'spectrum_id': f'polarity_{index}',
        'precursor_mz': neutral_mass_to_precursor_mz(parent, adduct),
        'adduct': adduct, 'ionization_mode': 'negative' if parse_adduct(adduct).charge < 0 else 'positive',
        'instrument_type': 'Orbitrap', 'collision_energy_ev': 20. + 5 * index,
        'ms2_mzs': [neutral_mass_to_precursor_mz(mass, adduct) for mass in fragments],
        'ms2_normalized_intensities': [0.2, 1., 0.7]}
        for index, adduct in enumerate(adducts)]


@pytest.mark.parametrize('adducts', [('[M-H]-',), ('[M-H]-', '[M+H]+')])
def test_negative_and_mixed_formula_features_match_actual_full_universe(adducts):
    from src.pipeline.stage3_formula import generate_formula_universe
    rows, cfg = observations(adducts), helpers.config()
    universe = generate_formula_universe(rows, cfg)
    assert universe.status == 'ok' and universe.candidates
    formulas = [candidate.formula for candidate in universe.candidates]
    matrix, available, report = adapter_module.formula_subset_features(rows, formulas, cfg)
    assert available.all()
    np.testing.assert_allclose(matrix, universe.features, rtol=0., atol=1e-7)
    assert report['fragment_features']['fragment_spectra'] == len(adducts)
    assert report['fragment_features']['unsupported_fragment_adduct_spectra'] == 0
    assert report['full_universe_probability_claimed'] is False


@pytest.mark.parametrize('adducts', [('[M-H]-',), ('[M-H]-', '[M+H]+')])
def test_negative_and_mixed_actual_tiny_formula_logits_match_full_universe_features(adducts):
    from src.pipeline.stage3_formula import generate_formula_universe, collate_observed_formula_spectra
    _, cf = helpers.tiny_models(0)
    rows = observations(adducts)
    universe = generate_formula_universe(rows, cf.config)
    assert universe.status == 'ok'
    formulas = [candidate.formula for candidate in universe.candidates]
    actual, diagnostics = adapter_module._formula_logits_many(cf, [rows], [formulas], batch_size=2)
    with torch.inference_mode():
        expected = cf.model(**collate_observed_formula_spectra([rows], device='cpu'),
            formula_features=torch.tensor(universe.features[None])).numpy()[0]
    np.testing.assert_allclose(actual[0], expected, rtol=1e-6, atol=1e-7)
    assert diagnostics[0]['status'] == 'ok'
    assert next(cf.model.parameters()).device.type == 'cpu'


def test_chloride_mass_supported_but_fragment_explanation_explicitly_unavailable():
    from src.pipeline.stage3_formula import generate_formula_universe
    cfg = helpers.config()
    rows = observations(('[M+Cl]-',))
    universe = generate_formula_universe(rows, cfg)
    assert universe.status == 'ok'
    formulas = [candidate.formula for candidate in universe.candidates]
    actual, available, diagnostics = adapter_module.formula_subset_features(rows, formulas, cfg)
    assert available.all()  # Chloride precursor arithmetic is supported.
    np.testing.assert_allclose(actual, universe.features, rtol=0., atol=1e-7)
    fragment = diagnostics['fragment_features']
    assert fragment['precursor_ppm_spectra'] == 1
    assert fragment['fragment_spectra'] == 0
    assert fragment['unsupported_fragment_adduct_spectra'] == 1
    assert np.array_equal(actual[:, 14], np.zeros(len(formulas)))


def test_negative_supported_and_unsupported_formula_and_smiles_masks_preserve_row_identity():
    rows = observations()
    adapter = adapter_module.Stage5TopKAdapter(lambda f, d: helpers.tiny_models(f),
        reporting_fold=0, device='cpu', require_cuda=False)
    request = {'molecule_id': 'polarity_query', 'spectra': rows, 'candidates': [
        {'candidate_id': 'supported_a', 'smiles': 'CCCO'},
        {'candidate_id': 'supported_b', 'smiles': 'CC(O)C'},
        {'candidate_id': 'unsupported_formula_element', 'smiles': 'C[Si](C)(C)C'},
        {'candidate_id': 'invalid_smiles', 'smiles': 'not a molecule'},
    ]}
    result = adapter.score_requests([request])[0]
    assert result['candidate_ids'] == [row['candidate_id'] for row in request['candidates']]
    assert result['smiles'] == [row['smiles'] for row in request['candidates']]
    assert result['spec_available'] == [True, True, False, False]
    assert result['formula_available'] == [True, True, False, False]
    assert result['cosine_mean'][2:] == [None, None]
    assert result['formula_logit_mean'][2:] == [None, None]
    assert result['z_ours_spec'][2:] == [0., 0.]
    assert result['z_ours_formula'][2:] == [0., 0.]
    assert np.isfinite(result['z_ours_spec']).all()
    assert np.isfinite(result['z_ours_formula']).all()
    json.dumps(result, allow_nan=False)
    assert adapter.last_report['cuda_used'] is False


@pytest.mark.parametrize('bad_observation', ['unsupported_adduct', 'polarity_charge_conflict'])
def test_invalid_negative_mass_evidence_is_missing_not_fake_formula_prediction(bad_observation):
    rows = observations()
    if bad_observation == 'unsupported_adduct':
        rows[0]['adduct'] = 'not-a-supported-adduct'
    else:
        rows[0]['ionization_mode'] = 'positive'  # The actual [M-H]- charge is negative.
    matrix, available, diagnostic = adapter_module.formula_subset_features(rows, ['C3H8O'], helpers.config())
    assert available.tolist() == [False]
    assert np.array_equal(matrix, np.zeros((1, 16)))
    assert diagnostic['status'] == 'mass_unavailable'
    adapter = adapter_module.Stage5TopKAdapter(lambda f, d: helpers.tiny_models(f),
        reporting_fold=0, device='cpu', require_cuda=False)
    result = adapter.score_requests([{'molecule_id': 'polarity_query', 'spectra': rows,
        'candidates': [{'candidate_id': 'candidate', 'smiles': 'CCCO'}]}])[0]
    assert result['spec_available'] == [True]  # The independent spectrum tower ran.
    assert result['formula_available'] == [False]
    assert result['formula_logit_mean'] == [None]
    assert result['z_ours_formula'] == [0.]
    assert adapter.last_report['fold_timings'][0]['formula_status_counts'] == {'mass_unavailable': 1}


def test_mixed_polarity_spectrum_order_is_not_a_learned_ordering_signal():
    rows = observations(('[M-H]-', '[M+H]+'))
    adapter = adapter_module.Stage5TopKAdapter(lambda f, d: helpers.tiny_models(f),
        reporting_fold=0, device='cpu', require_cuda=False)
    candidates = [{'candidate_id': 'a', 'smiles': 'CCCO'}, {'candidate_id': 'b', 'smiles': 'CC(O)C'}]
    first = adapter.score_requests([{'molecule_id': 'polarity_query', 'spectra': rows,
        'candidates': candidates}])[0]
    second = adapter.score_requests([{'molecule_id': 'polarity_query', 'spectra': list(reversed(rows)),
        'candidates': candidates}])[0]
    np.testing.assert_allclose(first['cosine_mean'], second['cosine_mean'], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(first['formula_logit_mean'], second['formula_logit_mean'], rtol=1e-5, atol=1e-6)
