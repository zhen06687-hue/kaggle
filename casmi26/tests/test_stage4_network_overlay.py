"""Observed-only edge construction and independent, one-hop model propagation."""
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from src.chemistry.adducts import neutral_mass_to_precursor_mz
from src.chemistry.official_identity import canonicalize_smiles_to_ik14
from src.denovo.test_network_overlay import AnchorPrediction, build_test_network, propagate_network_candidates


def mass(smiles):
    return rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(smiles))


def scans(smiles, adduct='[M+H]+', shift=0):
    return [{'precursor_mz': neutral_mass_to_precursor_mz(mass(smiles), adduct), 'adduct': adduct,
        'ms2_mzs': [10. + shift, 20. + shift, 30. + shift],
        'ms2_normalized_intensities': [1., 1., 1.]}]


def network():
    return build_test_network({'a': scans('CCN'), 'b': scans('CCNC'), 'c': scans('CCN(C)C')},
        context_id='production-v4', max_seconds=60)


def anchor(smiles='CCN', **kw):
    return AnchorPrediction(smiles, kw.get('confidence', .99), kw.get('margin', .3),
        kw.get('context_id', 'production-v4'), kw.get('model_scope', 'production_model'))


def test_entropy_and_known_mass_delta_are_both_required():
    n = network()
    assert any(e['target_id'] == 'b' and e['parent_id'] == 'a' for e in n['edges'])
    assert not any(e['target_id'] == 'c' and e['parent_id'] == 'a' for e in n['edges'])
    unrelated = build_test_network({'a': scans('CCN'), 'z': scans('c1ccccc1CO')},
        context_id='production-v4', max_seconds=60)
    assert not unrelated['edges']
    values = {'a': scans('CCN'), 'b': scans('CCNC')}
    values['b'][0]['ms2_mzs'] = [11.111, 21.111, 31.111]
    assert not build_test_network(values, context_id='production-v4', max_seconds=60)['edges']


def test_precursor_shift_is_in_observed_mz_units_and_multicharge_is_omitted():
    delta = mass('CCNC') - mass('CCN')
    n = build_test_network({'a': scans('CCN'), 'b': scans('CCNC', shift=delta)},
        context_id='production-v4', max_seconds=60)
    assert n['edges'] and min(e['modified_entropy'] for e in n['edges']) == pytest.approx(1)
    charged = build_test_network({'a': scans('CCN', '[M+2H]2+'), 'b': scans('CCNC', '[M+2H]2+')},
        context_id='production-v4', max_seconds=60)
    assert not charged['edges'] and charged['audit']['incompatible_charge_or_adduct_pairs'] > 0
    cross = build_test_network({'a': scans('CCN'), 'b': scans('CCNC', '[M+Na]+')},
        context_id='production-v4', max_seconds=60)
    assert not cross['edges']


def test_truth_fields_are_rejected_and_too_few_peaks_do_not_form_edges():
    values = {'a': scans('CCN'), 'b': scans('CCNC')}
    values['a'][0]['truth_smiles'] = 'CCN'
    with pytest.raises(ValueError, match='observed'):
        build_test_network(values, context_id='production-v4')
    values = {'a': scans('CCN'), 'b': scans('CCNC')}
    values['a'][0]['ms2_mzs'] = [10.]
    values['a'][0]['ms2_normalized_intensities'] = [1.]
    assert not build_test_network(values, context_id='production-v4')['edges']


def test_pair_runtime_caps_are_visible_not_an_implicit_full_network_claim():
    n = build_test_network({'a': scans('CCN'), 'b': scans('CCNC'), 'c': scans('CCN(C)C')},
        context_id='production-v4', max_pair_evaluations=1, max_seconds=60)
    assert n['audit']['pair_evaluations'] == 1 and n['audit']['pair_cap_reached']
    ticks = iter([0., 9., 10.])
    n = build_test_network({'a': scans('CCN'), 'b': scans('CCNC')},
        context_id='production-v4', max_seconds=1, clock=lambda: next(ticks))
    assert not n['edges'] and n['audit']['deadline_reached']


def test_original_anchor_snapshot_prevents_recursive_self_confirmation():
    n = network(); predictions = {'a': anchor()}
    before = dict(predictions)
    result = propagate_network_candidates(n, predictions, max_seconds=60)
    assert result['candidates_by_query']['b']
    assert not result['candidates_by_query'].get('c')
    assert predictions == before and result['audit']['new_candidates_used_as_anchors'] == 0
    item = result['candidates_by_query']['b'][0]
    assert item['network_parent_id'] == 'a' and item['propagation_hops'] == 1
    assert item['catalog_row_id'] is None and 'source_flags' not in item
    assert item['origin'] == 'test_network' and item['is_virtual_np'] is False
    assert item['catalog_lookup_permitted'] is False
    assert 0 <= item['test_network_score'] <= 1
    result = propagate_network_candidates(n, {'a': anchor(), 'b': anchor('CCNC')}, max_seconds=60)
    assert result['candidates_by_query']['c']


@pytest.mark.parametrize('kw', [{'confidence': .84}, {'margin': .14}])
def test_low_confidence_or_margin_cannot_generate_predictions(kw):
    result = propagate_network_candidates(network(), {'a': anchor(**kw)}, max_seconds=60)
    assert not result['candidates_by_query']


def test_model_contexts_cannot_mix_or_accept_truth_as_prediction_scope():
    with pytest.raises(ValueError, match='context'):
        propagate_network_candidates(network(), {'a': anchor(context_id='fold_2')})
    heldout = build_test_network({'a': scans('CCN'), 'b': scans('CCNC')},
        context_id='fold_2', context_kind='heldout', max_seconds=60)
    with pytest.raises(ValueError, match='context'):
        propagate_network_candidates(heldout, {'a': anchor(context_id='fold_2')})
    result = propagate_network_candidates(heldout,
        {'a': anchor(context_id='fold_2', model_scope='heldout_model')}, max_seconds=60)
    assert result['candidates_by_query']['b']
    with pytest.raises(ValueError, match='Anchors'):
        anchor(model_scope='ground_truth')
    with pytest.raises(ValueError, match='Anchors'):
        anchor(confidence=True)


def test_mask_excludes_parent_alias_but_allows_other_parent_to_generate_truth():
    n = network(); truth = canonicalize_smiles_to_ik14('CCNC'); parent = canonicalize_smiles_to_ik14('CCN')
    result = propagate_network_candidates(n, {'a': anchor()},
        excluded_seed_keys_by_query={'b': {parent.encode()}}, max_seconds=60)
    assert not result['candidates_by_query']
    result = propagate_network_candidates(n, {'a': anchor()},
        excluded_seed_keys_by_query={'b': {truth}}, denied_catalog_keys_by_query={'b': {truth}}, max_seconds=60)
    item = next(x for x in result['candidates_by_query']['b'] if x['key'] == truth)
    assert item['network_parent_key'] != truth and item['catalog_lookup_permitted'] is False


def test_structure_must_match_its_parent_query_mass_even_if_model_confident():
    result = propagate_network_candidates(network(), {'a': anchor('CCCC')}, max_seconds=60)
    assert not result['candidates_by_query'] and result['audit']['inconsistent_parent_mass']


def test_propagation_budget_does_not_turn_partial_results_into_new_anchors():
    ticks = iter([0., 9., 10.])
    result = propagate_network_candidates(network(), {'a': anchor()},
        max_seconds=1, clock=lambda: next(ticks))
    assert not result['candidates_by_query'] and result['audit']['deadline_reached']
