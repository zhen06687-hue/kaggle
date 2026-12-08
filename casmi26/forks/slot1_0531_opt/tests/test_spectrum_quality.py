"""Real acquisition arithmetic and shared-view tests, not CV-gain evidence."""
from __future__ import annotations

from copy import deepcopy
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pytest

SPEC = importlib.util.spec_from_file_location('_stage6b_spectrum_quality',
    Path(__file__).parents[1] / 'spectrum_quality.py')
quality = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = quality
SPEC.loader.exec_module(quality)


def row(index, mass=500., *, adduct='[M+H]+', mode=None, energy=20., instrument='Orbitrap', bad_fragments=False):
    from src.chemistry.adducts import neutral_mass_to_precursor_mz, parse_adduct
    if mode is None:
        mode = 'positive' if parse_adduct(adduct).charge > 0 else 'negative'
    return {'molecule_id': 'query', 'spectrum_id': f'spectrum_{index}',
        'precursor_mz': neutral_mass_to_precursor_mz(mass, adduct),
        'adduct': adduct, 'ionization_mode': mode, 'instrument_type': instrument,
        'collision_energy_ev': energy,
        'ms2_mzs': [float(value + index * .0001) for value in
            ([210, 230, 250, 270, 290, 310] if bad_fragments else [110, 130, 150, 170, 190, 200])],
        'ms2_normalized_intensities': [1., .9 + index * .001, .8, .7, .6, .5]}


def test_true_mass_outlier_is_real_prune_not_fake_point_one_weight():
    rows = [row(0), row(1, mass=500.0002), row(2, mass=499.9998), row(3, mass=500.05)]
    original = deepcopy(rows)
    report = quality.evaluate_spectrum_quality(rows)
    assert report['reliable_main_cluster'] is True
    assert report['consensus_indices'] == [0, 1, 2]
    assert report['prune_indices'] == [3]
    assert report['proposed_weights'] == [1., 1., 1., .1]
    assert report['effective_weights'] == [1., 1., 1., 0.]
    assert report['application'] == 'actual_row_pruning_not_0.1_aggregation'
    assert rows == original


@pytest.mark.parametrize('count', [1, 2, 3])
def test_small_query_groups_are_never_changed(count):
    rows = [row(i, mass=500. + i) for i in range(count)]
    report = quality.evaluate_spectrum_quality(rows)
    assert report['prune_indices'] == []
    assert report['effective_weights'] == [1.] * count


def test_half_half_mass_groups_are_not_a_reliable_main_consensus():
    report = quality.evaluate_spectrum_quality([row(0), row(1), row(2, mass=501.), row(3, mass=501.)])
    assert report['reliable_main_cluster'] is False
    assert report['prune_indices'] == []


def test_unknown_adducts_stay_in_total_consensus_denominator_and_are_protected():
    rows = [row(i) for i in range(16)]
    for value in rows[4:]:
        value['adduct'] = 'unknown-adduct'
    report = quality.evaluate_spectrum_quality(rows)
    assert report['reliable_main_cluster'] is False  # 4 usable /16, not 4/4.
    assert report['prune_indices'] == []
    assert report['consensus_fraction_denominator'] == 'all_input_spectra'


@pytest.mark.parametrize('bad', ['unknown_adduct', 'polarity_conflict', 'unknown_polarity', 'invalid_precursor'])
def test_inapplicable_minor_spectrum_is_kept_instead_of_default_adduct_guess(bad):
    rows = [row(i) for i in range(4)]
    if bad == 'unknown_adduct':
        rows[-1]['adduct'] = 'unrecognized'
    elif bad == 'polarity_conflict':
        rows[-1]['ionization_mode'] = 'negative'
    elif bad == 'unknown_polarity':
        rows[-1]['ionization_mode'] = 'unknown'
    else:
        rows[-1]['precursor_mz'] = None
    report = quality.evaluate_spectrum_quality(rows)
    assert report['reliable_main_cluster'] is True  # Three normal votes /four actual spectra.
    assert report['prune_indices'] == []
    assert any('protected' in reason for reason in report['spectrum_reasons'][-1])


@pytest.mark.parametrize('adduct,offset', [('[M+H]+', 1), ('[M+H]+', 2), ('[2M+H]+', 1), ('[2M+H]+', -1), ('[M-H]-', -2)])
def test_bidirectional_isotope_offsets_and_multimer_spacing_are_not_bad_spectra(adduct, offset):
    from src.chemistry.adducts import parse_adduct
    multiplier = parse_adduct(adduct).multiplier
    rows = [row(i, adduct=adduct) for i in range(4)]
    rows[-1] = row(3, mass=500. + offset * quality.C13_DELTA / multiplier, adduct=adduct,
        bad_fragments=True)
    report = quality.evaluate_spectrum_quality(rows)
    assert report['reliable_main_cluster'] is True
    assert report['prune_indices'] == []
    assert 'isotope_explained_protected' in report['spectrum_reasons'][-1]


def test_same_condition_severe_fragment_outlier_is_pruned_with_three_independent_peers():
    rows = [row(i) for i in range(3)] + [row(3, bad_fragments=True)]
    report = quality.evaluate_spectrum_quality(rows)
    assert report['prune_indices'] == [3]
    assert report['fragment_consensus_checks'][0]['independent_peer_count'] == 3
    assert report['fragment_consensus_checks'][0]['maximum_target_cosine'] == 0.
    assert report['fragment_consensus_checks'][0]['minimum_peer_cosine'] > .99


@pytest.mark.parametrize('difference', ['mean_equal_energy_ramp', 'unknown_energy', 'instrument', 'negative_polarity', 'adduct'])
def test_different_or_unknown_conditions_are_not_fragment_outliers(difference):
    rows = [row(i) for i in range(3)] + [row(3, bad_fragments=True)]
    if difference == 'mean_equal_energy_ramp':
        rows[-1]['collision_energy_ev'] = [10., 30.]  # mean20 is not exact observed [20].
    elif difference == 'unknown_energy':
        rows[-1]['collision_energy_ev'] = None
    elif difference == 'instrument':
        rows[-1]['instrument_type'] = 'Q Exactive'
    elif difference == 'negative_polarity':
        rows[-1] = row(3, adduct='[M-H]-', bad_fragments=True)
    else:
        rows[-1] = row(3, adduct='[M+Na]+', bad_fragments=True)
    report = quality.evaluate_spectrum_quality(rows)
    assert report['prune_indices'] == []


def test_matching_full_energy_vectors_are_compared_without_mean_or_rounding():
    rows = [row(i, energy=[10., 30.]) for i in range(3)] + [row(3, energy=[10., 30.], bad_fragments=True)]
    assert quality.evaluate_spectrum_quality(rows)['prune_indices'] == [3]


def test_duplicate_peak_payloads_cannot_manufacture_independent_fragment_consensus():
    rows = [row(0), row(0), row(0), row(3, bad_fragments=True)]
    for index, value in enumerate(rows):
        value['spectrum_id'] = f'new_label_{index}'
    report = quality.evaluate_spectrum_quality(rows)
    assert report['prune_indices'] == []


def test_duplicate_spectrum_ids_force_abstention():
    rows = [row(i) for i in range(3)] + [row(3, mass=505.)]
    rows[-1]['spectrum_id'] = rows[0]['spectrum_id']
    report = quality.evaluate_spectrum_quality(rows)
    assert report['prune_indices'] == []
    assert report['abstention_reason'] == 'duplicate_spectrum_ids'


def test_sparse_fragments_and_ambiguous_fragment_subgroups_do_not_trigger():
    rows = [row(i) for i in range(3)] + [row(3, bad_fragments=True)]
    rows[-1]['ms2_mzs'] = rows[-1]['ms2_mzs'][:4]
    rows[-1]['ms2_normalized_intensities'] = rows[-1]['ms2_normalized_intensities'][:4]
    assert quality.evaluate_spectrum_quality(rows)['prune_indices'] == []
    rows = [row(0), row(1), row(2, bad_fragments=True), row(3, bad_fragments=True)]
    assert quality.evaluate_spectrum_quality(rows)['prune_indices'] == []


def test_truth_fields_are_ignored_by_detector():
    rows = [row(0), row(1), row(2), row(3, mass=505.)]
    dirty = [{**value, 'formula': 'unrelated', 'known_key': 'poison', 'normalized_smiles': 'CC',
              'fold': 4, 'trainmask': [0, 1], 'ground_truth': 1} for value in rows]
    assert quality.evaluate_spectrum_quality(dirty) == quality.evaluate_spectrum_quality(rows)


def test_mass_and_fragment_actions_cannot_reduce_retained_coverage_below_75_percent():
    rows = [row(i) for i in range(5)] + [row(5, bad_fragments=True),
        row(6, mass=500.05), row(7, mass=500.07)]
    report = quality.evaluate_spectrum_quality(rows)
    assert report['reliable_main_cluster'] is True
    assert report['proposed_weights'][5:] == [.1, .1, .1]
    assert report['prune_indices'] == [6, 7]
    assert report['effective_weights'][5:] == [1., 0., 0.]
    assert report['fragment_actions_abstained_to_preserve_75_percent'] is True


def test_combined_actions_apply_when_six_of_eight_normal_spectra_remain():
    rows = [row(i) for i in range(6)] + [row(6, bad_fragments=True), row(7, mass=500.05)]
    report = quality.evaluate_spectrum_quality(rows)
    assert report['prune_indices'] == [6, 7]
    assert sum(value == 1. for value in report['effective_weights']) == 6


def test_equal_size_overlapping_mass_clusters_abstain_instead_of_picking_a_row_order():
    rows = [row(0, mass=500.), row(1, mass=500.005), row(2, mass=500.01), row(3, mass=500.015)]
    report = quality.evaluate_spectrum_quality(rows)
    assert report['reliable_main_cluster'] is False
    assert report['prune_indices'] == []


def test_arrow_take_retains_schema_positions_ids_and_duplicate_dataframe_index_values():
    import pandas as pd
    rows = [row(0), row(1), row(2), row(3, mass=505.)]
    rows += [{**row(4), 'molecule_id': 'second'}, {**row(5), 'molecule_id': 'third'}]
    # Retain unrelated columns/index as source data, but never consult them for quality.
    for index, value in enumerate(rows):
        value['unrelated_passthrough'] = f'original_{index}'
    frame = pd.DataFrame(rows, index=['repeat', 'repeat', 'other', 'repeat', 'z', 'z'])
    table = pa.Table.from_pandas(frame, preserve_index=True)
    filtered, report = quality.prune_arrow_table(table)
    assert table.schema == filtered.schema
    assert report['retained_source_row_positions'] == [0, 1, 2, 4, 5]
    assert filtered['spectrum_id'].to_pylist() == ['spectrum_0', 'spectrum_1', 'spectrum_2', 'spectrum_4', 'spectrum_5']
    assert filtered['unrelated_passthrough'].to_pylist() == ['original_0', 'original_1', 'original_2', 'original_4', 'original_5']
    assert report['input_molecules'] == report['output_molecules'] == 3
    assert report['pruned_spectra'] == 1 and report['changed_molecules'] == 1
    assert report['source_rows_reordered'] is False and report['spectra_duplicated'] is False
    assert table.num_rows == 6  # No in-place source edit.


def test_policy_cannot_be_tuned_through_hidden_or_validation_data():
    with pytest.raises(ValueError, match='fixed, untuned'):
        quality.evaluate_spectrum_quality([row(i) for i in range(4)],
            quality.SpectrumQualityPolicy(neutral_mass_ppm=30.))
