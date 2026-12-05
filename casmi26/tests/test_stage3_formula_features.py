"""Observed-only formula evidence and bounded neutral-fragment approximation."""
from copy import deepcopy

import numpy as np
import pytest

from src.chemistry.adducts import neutral_mass_to_precursor_mz, parse_adduct
from src.models.formula_features import (observed_formula_feature_details,
                                         observed_formula_features)
from src.models.formula_net import (EnumerationBudgetExceeded, FormulaCandidate,
                                    exact_formula_mass, formula_counts, rdbe)


def _candidate(formula='C6H12O6'):
    counts = formula_counts(formula)
    return FormulaCandidate(formula, counts, exact_formula_mass(counts), rdbe(counts))


def _spectrum(adduct='[M+H]+', *, ppm=0.):
    candidate = _candidate()
    shift = parse_adduct(adduct).ionic_mass_delta
    precursor = neutral_mass_to_precursor_mz(candidate.exact_mass, adduct)
    return {'precursor_mz': precursor*(1+ppm*1e-6), 'adduct': adduct,
            # Dehydrated glucose fits parent atom caps; the second peak has no
            # supported CHO subformula at this exact mass and tolerance.
            'ms2_mzs': [exact_formula_mass(formula_counts('C6H10O5'))+shift,
                        73.12345+shift],
            'ms2_normalized_intensities': [9., 1.]}


@pytest.mark.parametrize('adduct', ['[M+H]+', '[M-H]-'])
def test_neutral_subformula_dehydration_and_impossible_peak(adduct):
    candidate = _candidate()
    features, details = observed_formula_feature_details(candidate, candidate.exact_mass,
                                                         [_spectrum(adduct)])
    assert features.shape == (16,) and features.dtype == np.float32
    assert features[14] == pytest.approx(.5)
    assert details['fragment_spectra'] == 1
    assert details['selected_peaks'] == 2
    assert details['explained_peaks'] == 1
    assert details['intensity_weighted_explanation_rate'] == pytest.approx(.9)
    assert details['neutral_fragment_approximation'] is True
    assert details['complete_fragment_recall'] is False


def test_precursor_ppm_uses_observed_adduct_and_mz():
    candidate = _candidate()
    spectra = [_spectrum(ppm=2.), _spectrum(ppm=-2.)]
    features, details = observed_formula_feature_details(candidate, candidate.exact_mass, spectra)
    assert details['precursor_ppm_spectra'] == 2
    assert features[15] == pytest.approx(2/15, abs=1e-7)
    assert features[11] == 0.


def test_top_peak_limit_and_forbidden_fields_do_not_affect_features():
    candidate = _candidate()
    spectra = [_spectrum()]
    expected, details = observed_formula_feature_details(candidate, candidate.exact_mass, spectra,
                                                        explain_top_peaks=1)
    assert expected[14] == 1. and details['selected_peaks'] == 1
    altered = deepcopy(spectra)
    altered[0].update({'exact_neutral_mass': -999., 'molecular_formula': 'SECRET',
                       'normalized_smiles': 'secret', 'tautomer_inchikey14': 'truth',
                       'query_truth': {'formula': 'C999'}, 'label': 42})
    actual, altered_details = observed_formula_feature_details(
        candidate, candidate.exact_mass, altered, explain_top_peaks=1)
    np.testing.assert_array_equal(actual, expected)
    assert altered_details == details


def test_unsupported_fragment_adduct_is_explicit_and_still_supplies_precursor_error():
    candidate = _candidate()
    row = _spectrum('[M+Na]+', ppm=3.)
    features, details = observed_formula_feature_details(candidate, candidate.exact_mass, [row])
    assert np.isfinite(features).all()
    assert features[14] == 0.
    assert details['fragment_spectra'] == 0
    assert details['unsupported_fragment_adduct_spectra'] == 1
    assert details['precursor_ppm_spectra'] == 1
    assert details['selected_peaks'] == 0
    row.pop('adduct')
    _, missing = observed_formula_feature_details(candidate, candidate.exact_mass, [row])
    assert missing['missing_or_invalid_adduct_spectra'] == 1
    assert missing['precursor_ppm_spectra'] == 0


def test_cache_peak_aliases_are_equivalent_and_missing_adduct_is_never_guessed():
    candidate = _candidate()
    raw = _spectrum()
    aliased = {'mz': raw['ms2_mzs'], 'intensity': raw['ms2_normalized_intensities'],
               'adduct': raw['adduct'], 'precursor_mz': raw['precursor_mz']}
    np.testing.assert_array_equal(observed_formula_features(candidate, candidate.exact_mass, [raw]),
                                  observed_formula_features(candidate, candidate.exact_mass, [aliased]))
    aliased.pop('adduct')
    aliased['metadata'] = [1., 0., 0., 0., 0., 0., 0., 0.]
    features, details = observed_formula_feature_details(candidate, candidate.exact_mass, [aliased])
    assert features[14] == 0. and details['fragment_spectra'] == 0


def test_candidate_atom_caps_prevent_larger_formula_fragment_matches():
    small = _candidate('C2H6O')
    shift = parse_adduct('[M+H]+').ionic_mass_delta
    row = {'adduct': '[M+H]+', 'precursor_mz': small.exact_mass+shift,
           'mz': [exact_formula_mass(formula_counts('C3H8O'))+shift], 'intensity': [1.]}
    features, details = observed_formula_feature_details(small, small.exact_mass, [row])
    assert features[14] == 0. and details['over_parent_mass_peaks'] == 1


def test_budget_failure_propagates_instead_of_becoming_unexplained():
    candidate = _candidate()
    with pytest.raises(EnumerationBudgetExceeded, match='incomplete'):
        observed_formula_features(candidate, candidate.exact_mass, [_spectrum()],
                                  max_fragment_states=1)


@pytest.mark.parametrize('field,value', [
    ('ms2_mzs', [-1., 20.]), ('ms2_mzs', [np.nan, 20.]),
    ('ms2_normalized_intensities', [-1., 1.]),
    ('ms2_normalized_intensities', [np.inf, 1.]), ('precursor_mz', -1.),
    ('precursor_mz', np.nan),
])
def test_invalid_observed_numeric_fields_are_rejected(field, value):
    candidate = _candidate()
    row = _spectrum()
    row[field] = value
    with pytest.raises(ValueError):
        observed_formula_features(candidate, candidate.exact_mass, [row])


def test_zero_intensity_peaks_and_empty_spectra_have_explicit_empty_evidence():
    candidate = _candidate()
    row = _spectrum()
    row['ms2_normalized_intensities'] = [0., 0.]
    features, details = observed_formula_feature_details(candidate, candidate.exact_mass, [row])
    assert features[14] == 0. and details['selected_peaks'] == 0
    empty, empty_details = observed_formula_feature_details(candidate, candidate.exact_mass, [])
    assert np.isfinite(empty).all() and empty_details['spectra'] == 0


def test_batch_matches_single_features_across_parents_adducts_and_uses_fewer_searches(monkeypatch):
    import src.models.formula_features as module
    parents = [_candidate(), _candidate('C8H16O4'), _candidate('C2H6O')]
    masses = [p.exact_mass*(1+1e-6) for p in parents]
    spectra = [_spectrum('[M+H]+', ppm=2.), _spectrum('[M-H]-', ppm=-3.),
               _spectrum('[M+Na]+', ppm=4.)]
    original = module.enumerate_formulas
    calls = []

    def counted(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(module, 'enumerate_formulas', counted)
    expected = np.stack([module.observed_formula_features(p, m, spectra)
                         for p, m in zip(parents, masses)])
    individual_calls = len(calls)
    calls.clear()
    actual, summary = module.observed_formula_features_batch(parents, masses, spectra)
    np.testing.assert_array_equal(actual, expected)
    assert len(calls) < individual_calls
    assert summary['union_fragment_searches'] == len(calls)
    assert summary['mode'] == 'union_subformula_search'
    assert summary['fragment_spectra'] == 2
    assert summary['unsupported_fragment_adduct_spectra'] == 1
    assert summary['selected_peaks'] == 4
    assert summary['explained_peak_parent_pairs'] == 2
    # The small parent must not inherit a match from a heavier union candidate.
    assert actual[2, 14] == 0.
    altered = deepcopy(spectra)
    for row in altered:
        row.update({'exact_neutral_mass': -999., 'molecular_formula': 'SECRET',
                    'normalized_smiles': 'truth', 'query_truth': {'formula': 'C999'}})
    after, altered_summary = module.observed_formula_features_batch(parents, masses, altered)
    np.testing.assert_array_equal(after, actual)
    assert altered_summary == summary


def test_batch_union_budget_falls_back_to_exact_original_parent_searches(monkeypatch):
    import src.models.formula_features as module
    parents = [_candidate(), _candidate('C8H16O4')]
    masses = [p.exact_mass for p in parents]
    spectra = [_spectrum()]
    expected = np.stack([module.observed_formula_features(p, m, spectra)
                         for p, m in zip(parents, masses)])
    original = module.enumerate_formulas
    calls = []

    def broad_union_budget(*args, **kwargs):
        caps = kwargs['max_counts']
        calls.append(dict(caps))
        if caps['C'] == 8 and caps['H'] == 16 and caps['O'] == 6:
            raise EnumerationBudgetExceeded('synthetic broad union budget; incomplete')
        return original(*args, **kwargs)

    monkeypatch.setattr(module, 'enumerate_formulas', broad_union_budget)
    actual, summary = module.observed_formula_features_batch(parents, masses, spectra)
    np.testing.assert_array_equal(actual, expected)
    assert summary['mode'] == 'partitioned_union_subformula_search'
    assert summary['union_budget_failures'] == 2
    assert summary['per_candidate_fallbacks'] == 2
    assert len(calls) > 1
    assert summary['explained_peak_parent_pairs'] == 1


def test_batch_individual_budget_failure_still_propagates(monkeypatch):
    import src.models.formula_features as module

    def incomplete(*args, **kwargs):
        raise EnumerationBudgetExceeded('synthetic individual budget; incomplete')

    monkeypatch.setattr(module, 'enumerate_formulas', incomplete)
    parent = _candidate()
    with pytest.raises(EnumerationBudgetExceeded, match='incomplete'):
        module.observed_formula_features_batch([parent], [parent.exact_mass], [_spectrum()])


def test_batch_empty_shape_and_explicit_mass_hypothesis_shape():
    from src.models.formula_features import observed_formula_features_batch
    features, summary = observed_formula_features_batch([], [], [])
    assert features.shape == (0, 16) and features.dtype == np.float32
    assert summary['candidates'] == 0
    with pytest.raises(ValueError, match='one finite positive mass'):
        observed_formula_features_batch([_candidate()], [], [])


def test_union_budget_partition_reuses_completed_other_peaks(monkeypatch):
    import src.models.formula_features as module
    parents = [_candidate(), _candidate('C8H16O4')]
    masses = [parent.exact_mass for parent in parents]
    spectrum = _spectrum()
    # The easy peak is searched before the expensive union. Its completed search
    # must not be repeated separately for each parent when the other peak splits.
    spectrum['ms2_mzs'].reverse()
    spectrum['ms2_normalized_intensities'].reverse()
    expected = np.stack([module.observed_formula_features(parent, mass, [spectrum])
                         for parent, mass in zip(parents, masses)])
    original = module.enumerate_formulas
    calls = []
    def one_broad_peak_budget(neutral_mass, *args, **kwargs):
        calls.append(neutral_mass)
        caps = kwargs['max_counts']
        if neutral_mass > 160 and caps['C'] == 8 and caps['O'] == 6:
            raise EnumerationBudgetExceeded('broad peak union incomplete')
        return original(neutral_mass, *args, **kwargs)
    monkeypatch.setattr(module, 'enumerate_formulas', one_broad_peak_budget)
    actual, diagnostics = module.observed_formula_features_batch(parents, masses, [spectrum])
    np.testing.assert_array_equal(actual, expected)
    assert sum(mass < 100 for mass in calls) == 1
    assert diagnostics['union_budget_failures'] == 1
    assert diagnostics['per_candidate_fallbacks'] == 2
    assert diagnostics['per_candidate_peak_searches'] == 2
