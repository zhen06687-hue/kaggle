"""Observed-only, conservative spectrum pruning for the isolated 6B fork.

The proposed contamination weight is 0.1, but heterogeneous pretrained models
do not share an exact weighted aggregation interface. The authorized application
is therefore real row removal, with effective weight zero. Multiplying peak
intensities or copying other spectra is never used to simulate a weight.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from collections import defaultdict

import numpy as np


OBSERVED_COLUMNS = ('molecule_id', 'spectrum_id', 'precursor_mz', 'adduct',
    'ionization_mode', 'instrument_type', 'collision_energy_ev',
    'ms2_mzs', 'ms2_normalized_intensities', 'base_peak_intensity')
POSITIVE = frozenset(('positive', 'pos', '+', '+1', '1', 'positive mode', 'positive ion mode'))
NEGATIVE = frozenset(('negative', 'neg', '-', '-1', 'negative mode', 'negative ion mode'))
C13_DELTA = 1.00335483507


@dataclass(frozen=True)
class SpectrumQualityPolicy:
    min_spectra: int = 4
    min_remaining_spectra: int = 3
    main_consensus_fraction: float = .75
    neutral_mass_ppm: float = 20.
    proposed_outlier_weight: float = .1
    max_isotope_offset: int = 2
    fragment_peer_cosine_min: float = .65
    fragment_outlier_cosine_max: float = .05
    min_fragment_peaks: int = 5
    max_fragment_peaks: int = 64
    min_relative_intensity: float = .01
    fragment_match_ppm: float = 20.
    fragment_match_absolute_da: float = .005


def _positive(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _mass_observation(row):
    from src.chemistry.adducts import parse_adduct, precursor_mz_to_neutral_mass
    mode = str(row.get('ionization_mode', '')).strip().lower()
    sign = 1 if mode in POSITIVE else -1 if mode in NEGATIVE else None
    if sign is None:
        return None, 'unknown_polarity'
    try:
        spec = parse_adduct(row.get('adduct'))
        if sign != (1 if spec.charge > 0 else -1):
            return None, 'polarity_adduct_conflict'
        precursor = _positive(row.get('precursor_mz'))
        if precursor is None:
            return None, 'invalid_precursor'
        mass = float(precursor_mz_to_neutral_mass(precursor, row['adduct']))
    except (TypeError, ValueError, OverflowError):
        return None, 'unsupported_adduct_or_mass'
    return {'mass': mass, 'multiplier': spec.multiplier, 'sign': sign}, None


def _main_cluster(observations, total, policy):
    ordered = sorted((item['mass'], index) for index, item in enumerate(observations) if item is not None)
    clusters = set()
    for left in range(len(ordered)):
        for right in range(left, len(ordered)):
            section = ordered[left:right + 1]
            center = float(np.median([item[0] for item in section]))
            # A cluster's entire observed span, not only distance to an anchor,
            # must fit the threshold. No rounded mass bins are introduced.
            if (section[-1][0] - section[0][0]) / center * 1e6 <= policy.neutral_mass_ppm:
                clusters.add(frozenset(item[1] for item in section))
    if not clusters:
        return None
    size = max(map(len, clusters))
    winners = [group for group in clusters if len(group) == size]
    if (size < policy.min_remaining_spectra or size < math.ceil(policy.main_consensus_fraction * total)
            or len(winners) != 1):
        return None
    members = winners[0]
    return members, float(np.median([observations[index]['mass'] for index in members]))


def _isotope_explained(observation, center, reference_multipliers, policy):
    delta = observation['mass'] - center
    for multiplier in reference_multipliers:
        for reference_k in range(policy.max_isotope_offset + 1):
            for observed_k in range(policy.max_isotope_offset + 1):
                expected = C13_DELTA * (observed_k / observation['multiplier'] - reference_k / multiplier)
                if abs(expected) > 1e-12 and abs(delta - expected) / center * 1e6 <= policy.neutral_mass_ppm:
                    return True
    return False


def _energy_vector(value):
    if isinstance(value, np.ndarray):
        if value.ndim != 1:
            return None
        value = value.tolist()
    values = value if isinstance(value, (tuple, list)) else [value]
    if not values:
        return None
    output = []
    for item in values:
        if isinstance(item, (list, tuple, dict, bool)):
            return None
        try:
            number = float(item)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(number) or number < 0:
            return None
        output.append(number)
    return tuple(output)


def _fragment_input(row, observation, policy):
    if observation is None:
        return None
    energy = _energy_vector(row.get('collision_energy_ev'))
    instrument = str(row.get('instrument_type', '') or '').strip().lower()
    if energy is None or not instrument or instrument in {'unknown', 'other', 'n/a', 'none'}:
        return None
    try:
        mz = np.asarray(row.get('ms2_mzs', []), dtype=np.float64)
        intensity = np.asarray(row.get('ms2_normalized_intensities', []), dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if mz.ndim != 1 or mz.shape != intensity.shape or not len(mz):
        return None
    if not np.isfinite(mz).all() or not np.isfinite(intensity).all() or np.any(mz <= 0) or np.any(intensity < 0):
        return None
    if not intensity.max() > 0:
        return None
    selected = np.flatnonzero(intensity >= policy.min_relative_intensity * intensity.max())
    selected = selected[np.argsort(-intensity[selected], kind='stable')[:policy.max_fragment_peaks]]
    if len(selected) < policy.min_fragment_peaks:
        return None
    selected = selected[np.argsort(mz[selected], kind='stable')]
    masses = mz[selected].copy()
    scaled = intensity[selected] / intensity[selected].max()
    amplitude = np.sqrt(scaled / scaled.sum())
    condition = (str(row['adduct']).replace(' ', ''), observation['sign'], instrument, energy)
    # Exact observation fingerprints reject duplicated payloads as independent
    # fragment-consensus votes, even if someone assigned them new IDs.
    signature = hashlib.sha256(mz.astype('<f8').tobytes() + intensity.astype('<f8').tobytes()
        + json.dumps((condition, float(row['precursor_mz'])), separators=(',', ':')).encode()).hexdigest()
    return {'condition': condition, 'masses': masses, 'amplitude': amplitude, 'signature': signature}


def _fragment_cosine(left, right, policy):
    candidates = []
    for i, mass in enumerate(left['masses']):
        for j, other in enumerate(right['masses']):
            tolerance = max(policy.fragment_match_absolute_da,
                (mass + other) * .5 * policy.fragment_match_ppm * 1e-6)
            if abs(mass - other) <= tolerance:
                candidates.append((float(left['amplitude'][i] * right['amplitude'][j]), i, j))
    used_left, used_right, score = set(), set(), 0.
    for product, i, j in sorted(candidates, reverse=True):
        if i not in used_left and j not in used_right:
            used_left.add(i); used_right.add(j); score += product
    return min(1., max(0., score))


def evaluate_spectrum_quality(observed_rows, policy=SpectrumQualityPolicy()):
    """Return a positional pruning plan from acquisition observations only."""
    if not isinstance(policy, SpectrumQualityPolicy) or policy != SpectrumQualityPolicy():
        raise ValueError('Production uses the one fixed, untuned conservative policy')
    rows = [{name: row[name] for name in OBSERVED_COLUMNS if name in row} for row in observed_rows]
    count = len(rows)
    identifiers = {str(row['molecule_id']) for row in rows if row.get('molecule_id') is not None}
    if len(identifiers) > 1:
        raise ValueError('Quality evaluation accepts one molecule at a time')
    report = {'format': 'stage6b-observed-spectrum-pruning-v1', 'spectra': count,
        'molecule_id': next(iter(identifiers), None), 'policy': asdict(policy),
        'reliable_main_cluster': False, 'consensus_mass': None, 'consensus_indices': [],
        'consensus_fraction_denominator': 'all_input_spectra', 'prune_indices': [],
        'proposed_weights': [1.] * count, 'effective_weights': [1.] * count,
        'application': 'unchanged', 'intensity_scaling_used': False,
        'spectra_duplicated': False, 'CV_or_leaderboard_gain_claimed': False,
        'spectrum_reasons': [[] for _ in rows]}
    if count < policy.min_spectra:
        report['abstention_reason'] = 'fewer_than_four_spectra'
        return report
    known_ids = [str(row['spectrum_id']) for row in rows if row.get('spectrum_id') is not None]
    if len(set(known_ids)) != len(known_ids):
        report['abstention_reason'] = 'duplicate_spectrum_ids'
        return report
    parsed = [_mass_observation(row) for row in rows]
    observations = [item[0] for item in parsed]
    for index, (_, reason) in enumerate(parsed):
        if reason:
            report['spectrum_reasons'][index].append(reason + '_protected')
    cluster = _main_cluster(observations, count, policy)
    if cluster is None:
        report['abstention_reason'] = 'no_unique_75_percent_mass_consensus'
        return report
    members, center = cluster
    report.update(reliable_main_cluster=True, consensus_mass=center, consensus_indices=sorted(members))
    multipliers = {observations[index]['multiplier'] for index in members}
    mass_bad, protected = set(), set()
    for index, observation in enumerate(observations):
        if observation is None:
            protected.add(index)
            continue
        deviation = abs(observation['mass'] - center) / center * 1e6
        if deviation <= policy.neutral_mass_ppm:
            continue
        if _isotope_explained(observation, center, multipliers, policy):
            report['spectrum_reasons'][index].append('isotope_explained_protected')
            protected.add(index)
        else:
            report['spectrum_reasons'][index].append('neutral_mass_disagrees_over_20ppm')
            mass_bad.add(index)
    fragment_inputs, condition_groups = {}, defaultdict(list)
    for index in sorted(members):
        if index in protected:
            continue
        value = _fragment_input(rows[index], observations[index], policy)
        if value is not None:
            fragment_inputs[index] = value
            condition_groups[value['condition']].append(index)
    fragment_bad = set()
    fragment_checks = []
    for group in condition_groups.values():
        if len(group) < 4:
            continue
        similarities = {(left, right): _fragment_cosine(fragment_inputs[left], fragment_inputs[right], policy)
                        for position, left in enumerate(group) for right in group[position + 1:]}
        similarity = lambda a, b: similarities[tuple(sorted((a, b)))]
        for target in group:
            peers = [index for index in group if index != target]
            if len({fragment_inputs[index]['signature'] for index in peers}) != len(peers):
                continue
            peer_min = min(similarity(left, right) for position, left in enumerate(peers) for right in peers[position + 1:])
            target_max = max(similarity(target, index) for index in peers)
            if peer_min >= policy.fragment_peer_cosine_min and target_max <= policy.fragment_outlier_cosine_max:
                fragment_bad.add(target)
                report['spectrum_reasons'][target].append('severe_same_condition_fragment_disagreement')
                fragment_checks.append({'target_index': target, 'independent_peer_count': len(peers),
                    'minimum_peer_cosine': peer_min, 'maximum_target_cosine': target_max})
    proposed = mass_bad | fragment_bad
    for index in proposed:
        report['proposed_weights'][index] = policy.proposed_outlier_weight
    maximum_pruned = count - max(policy.min_remaining_spectra, math.ceil(policy.main_consensus_fraction * count))
    selected = proposed
    if len(selected) > maximum_pruned:
        # Do not select arbitrary fragment rows to satisfy a count budget.
        # Preserve the stronger complete mass consensus and abstain on fragments.
        selected = mass_bad
        report['fragment_actions_abstained_to_preserve_75_percent'] = True
    if len(selected) > maximum_pruned:
        selected = set()
        report['abstention_reason'] = 'pruning_would_break_consensus_safety_floor'
    report['prune_indices'] = sorted(selected)
    report['fragment_consensus_checks'] = fragment_checks
    for index in selected:
        report['effective_weights'][index] = 0.
    if selected:
        report['application'] = 'actual_row_pruning_not_0.1_aggregation'
    return report


def prune_arrow_table(table, policy=SpectrumQualityPolicy()):
    """Materialize a shared observed-test view with original schema and row order.

    Only the observed projection is converted to Python. Arrow.take preserves
    all retained source columns/IDs without reading labels into the detector.
    This function never writes a file or alters a source table in place.
    """
    import pyarrow as pa
    if 'molecule_id' not in table.column_names:
        raise ValueError('molecule_id is required for the shared test view')
    columns = [name for name in OBSERVED_COLUMNS if name in table.column_names]
    observed = table.select(columns).to_pylist()
    groups = defaultdict(list)
    for position, row in enumerate(observed):
        if row.get('molecule_id') is None:
            raise ValueError('Null molecule IDs are not allowed')
        groups[str(row['molecule_id'])].append(position)
    keep = np.ones(len(observed), dtype=bool)
    group_reports = []
    for query, positions in groups.items():
        report = evaluate_spectrum_quality([observed[position] for position in positions], policy)
        for index in report['prune_indices']:
            keep[positions[index]] = False
        if report['prune_indices'] and sum(keep[positions]) < policy.min_remaining_spectra:
            raise RuntimeError('Pruning would remove too many spectra from a molecule')
        group_reports.append(report)
    positions = np.flatnonzero(keep).tolist()
    filtered = table.take(pa.array(positions, type=pa.int64()))
    actual_ids = {str(value.as_py()) for value in filtered['molecule_id']}
    if actual_ids != set(groups):
        raise RuntimeError('Shared test pruning changed molecule coverage')
    report = {'format': 'stage6b-shared-test-pruning-v1', 'input_rows': table.num_rows,
        'output_rows': filtered.num_rows, 'input_molecules': len(groups), 'output_molecules': len(actual_ids),
        'pruned_spectra': int((~keep).sum()), 'changed_molecules': sum(bool(row['prune_indices']) for row in group_reports),
        'retained_source_row_positions': positions, 'application': 'real_row_pruning',
        'proposed_0_1_weight_was_not_used_as_model_aggregation_weight': True,
        'source_rows_reordered': False, 'spectra_duplicated': False,
        'CV_or_leaderboard_gain_claimed': False, 'molecule_reports': group_reports}
    return filtered, report
