"""Chemistry witnesses, mass safety and label-free spectral propagation checks."""
from dataclasses import replace

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from src.analog import (
    TransformationSpec, analog_parent_mass_windows, enumerate_analog_candidates,
    natural_product_heuristic_score, propagate_analog_candidates,
    shifted_cosine_similarity, transformation_specs,
)
from src.chemistry.mol_utils import normalize_smiles


def mass(smiles):
    return rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(smiles))


SPECS = transformation_specs()
BY_ID = {spec.id: spec for spec in SPECS}


def test_library_has_real_rules_and_compositions_with_formula_balanced_deltas():
    assert len(SPECS) >= 60
    assert len(BY_ID) == len(SPECS)
    assert sum(not spec.steps for spec in SPECS) == 44
    assert sum(bool(spec.steps) for spec in SPECS) == 24
    table = Chem.GetPeriodicTable()
    for spec in SPECS:
        formula_mass = sum(table.GetMostCommonIsotopeMass(table.GetAtomicNumber(atom)) * count
                           for atom, count in spec.formula_delta)
        assert spec.delta_mass == pytest.approx(formula_mass, abs=1e-10)
        assert bool(spec.reaction_smarts) != bool(spec.steps)
        if spec.steps:
            assert len(spec.steps) == 2
            assert spec.delta_mass == pytest.approx(sum(BY_ID[step].delta_mass for step in spec.steps))


@pytest.mark.parametrize('spec', SPECS, ids=lambda spec: spec.id)
def test_every_transformation_has_an_executable_mass_correct_witness(spec):
    target = mass(spec.example_parent) + spec.delta_mass
    candidates = enumerate_analog_candidates(
        spec.example_parent, target, transforms=[spec.id],
        max_products_per_transform=64, max_intermediates=64, max_candidates=64,
    )
    assert candidates, f'{spec.id} did not produce its atom-balanced chemistry witness'
    keys = set()
    for candidate in candidates:
        assert candidate['transform_id'] == spec.id
        assert abs(candidate['exact_mass'] - target) < 1e-6
        assert abs(candidate['mass_error_ppm']) <= 12
        assert len(candidate['key']) == 14
        assert candidate['key'] not in keys
        assert normalize_smiles(candidate['smiles']).tautomer_inchikey14 == candidate['key']
        keys.add(candidate['key'])


@pytest.mark.parametrize('transformation,parent', [
    ('ketone_reduction_add', 'CC(=O)OC'),
    ('ketone_reduction_add', 'CC(=O)N'),
    ('aldehyde_reduction_add', 'NC=O'),
    ('o_acetyl_add', 'CC(=O)O'),
    ('o_acetyl_add', 'CS(=O)(=O)O'),
    ('o_acetyl_add', 'OP(=O)(O)O'),
    ('n_primary_acetyl_add', 'CC(=O)N'),
])
def test_reaction_scopes_do_not_confuse_acids_amides_and_ketones(transformation, parent):
    target = mass(parent) + BY_ID[transformation].delta_mass
    assert not enumerate_analog_candidates(parent, target, transforms=[transformation])


def test_regioisomers_are_bounded_deduplicated_and_deterministic():
    parent = 'Oc1ccccc1CO'
    target = mass(parent) + BY_ID['o_methyl_add'].delta_mass
    first = enumerate_analog_candidates(parent, target, transforms=['o_methyl_add'])
    second = enumerate_analog_candidates(parent, target, transforms=['o_methyl_add'])
    assert first == second
    assert len(first) == 2  # Phenolic oxygen and benzylic-alcohol oxygen.
    assert len({row['key'] for row in first}) == 2
    assert len(enumerate_analog_candidates(parent, target, transforms=['o_methyl_add'], max_candidates=1)) == 1
    assert len(enumerate_analog_candidates(parent, target, transforms=['o_methyl_add'], max_products_per_transform=1)) == 1


def test_actual_product_mass_is_checked_and_final_tolerance_is_capped_at_12ppm():
    spec = BY_ID['o_methyl_add']
    target = mass('CCO') + spec.delta_mass
    assert enumerate_analog_candidates('CCO', target / (1 + 11.9e-6), transforms=[spec])
    assert not enumerate_analog_candidates('CCO', target / (1 + 12.1e-6), transforms=[spec])
    incorrect_delta = replace(spec, reaction_smarts=('[O;H1:1]>>[O;H0:1]CO',))
    assert not enumerate_analog_candidates('CCO', target, transforms=[incorrect_delta])
    with pytest.raises(ValueError, match='12'):
        enumerate_analog_candidates('CCO', target, ppm_tolerance=15)
    assert not enumerate_analog_candidates('[NH4+]', target)
    assert not enumerate_analog_candidates('CCO.C', target)
    assert not enumerate_analog_candidates('invalid SMILES', target)


def test_glycoside_loss_support_uses_only_observed_singly_charged_spectrum_fields():
    parent = 'CCO'
    spec = BY_ID['o_hexosyl_add']
    target = mass(parent) + spec.delta_mass
    base = enumerate_analog_candidates(parent, target, transforms=[spec])[0]
    scan = {'precursor_mz': target + 1.007276, 'adduct': '[M+H]+',
            'ms2_mzs': [mass(parent) + 1.007276], 'ms2_normalized_intensities': [1.]}
    supported = enumerate_analog_candidates(parent, target, transforms=[spec], query_spectra=[scan])[0]
    assert base['key'] == supported['key']
    assert base['neutral_loss_evidence'] == 0
    assert supported['neutral_loss_evidence'] == 1
    assert supported['score'] == pytest.approx(base['score'] + .05)
    scan['adduct'] = '[M+2H]2+'
    assert enumerate_analog_candidates(parent, target, transforms=[spec], query_spectra=[scan])[0]['neutral_loss_evidence'] == 0


def test_np_prior_is_explicit_optional_reference_only_and_heuristic_is_not_a_model():
    target = mass('CCO') + BY_ID['o_methyl_add'].delta_mass
    base = enumerate_analog_candidates('CCO', target, transforms=['o_methyl_add'])[0]
    prior = enumerate_analog_candidates('CCO', target, transforms=['o_methyl_add'],
                                         natural_product_reference_keys={base['key']})[0]
    assert prior['prior'] == 1 and base['prior'] == 0
    assert prior['score'] == pytest.approx(base['score'] + .02)
    assert 'untrained' in prior['np_score_method']
    assert 0 <= natural_product_heuristic_score(prior['smiles']) <= 1


def test_multi_parent_cap_and_molecule_level_dedup():
    target = mass('CCO') + BY_ID['o_methyl_add'].delta_mass
    parents = [{'smiles': 'CCO', 'score': .9}, {'smiles': 'OCC', 'score': .8},
               {'smiles': 'COC', 'score': .7}]
    result = propagate_analog_candidates(parents, target, transforms=['o_methyl_add'], max_parents=1)
    assert len(result) == 1 and result[0]['parent_smiles'] == 'CCO'
    assert propagate_analog_candidates(parents, target, transforms=['o_methyl_add']) == result


def test_parent_mass_windows_support_binary_search_without_query_structures():
    target = 300.
    windows = analog_parent_mass_windows(target, transforms=['o_methyl_add', 'o_methyl_remove'])
    assert len(windows) == 2
    for window in windows:
        spec = BY_ID[window['transform_id']]
        assert window['parent_mass'] == pytest.approx(target - spec.delta_mass)
        assert window['lower_mass'] < window['parent_mass'] < window['upper_mass']


def test_shifted_cosine_recovers_shared_and_shifted_fragments_without_double_counting():
    args = ([100., 164.], [1., 1.], [100., 150.], [1., 1.])
    assert shifted_cosine_similarity(*args, 0.) == pytest.approx(.5)
    assert shifted_cosine_similarity(*args, 14.) == pytest.approx(1.)
    # Both query peaks can align to the same parent through different edge types;
    # only one can contribute to the dot product.
    assert shifted_cosine_similarity([100., 114.], [1., 1.], [100.], [1.], 14.) == pytest.approx(1 / np.sqrt(2))
    assert shifted_cosine_similarity([], [], [100.], [1.], 14.) == 0
    with pytest.raises(ValueError, match='aligned'):
        shifted_cosine_similarity([100.], [1., 2.], [100.], [1.], 14.)
