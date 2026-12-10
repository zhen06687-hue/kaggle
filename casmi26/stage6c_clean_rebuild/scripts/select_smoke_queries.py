"""Select one fixed 30-molecule public-test smoke cohort without labels."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

PUBLIC_TEST_SHA = '2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0'


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def characteristics(rows):
    adducts = {str(row['adduct']) for row in rows}
    modes = {str(row['ionization_mode']).lower() for row in rows}
    return {'labels': {*(f'adduct={name}' for name in adducts), *(f'mode={name}' for name in modes)},
            'views': len(rows), 'largest_precursor': max(float(row['precursor_mz']) for row in rows),
            'smallest_peak_list': min(len(row['ms2_mzs']) for row in rows)}


def select(path, output):
    if file_hash(path) != PUBLIC_TEST_SHA:
        raise ValueError('30-molecule smoke requires the verified public placeholder-test snapshot')
    table = pq.read_table(path)
    groups = defaultdict(list)
    for row in table.to_pylist():
        peaks = row['ms2_mzs']
        intensities = row['ms2_normalized_intensities']
        if peaks and intensities and len(peaks) == len(intensities) and all(np.isfinite(peaks)) and all(np.isfinite(intensities)):
            groups[str(row['molecule_id'])].append(row)
    if len(groups) < 30:
        raise ValueError('too few real public-test molecules')
    features = {key: characteristics(group) for key, group in groups.items()}
    precursor_cutoff = float(np.quantile([values['largest_precursor'] for values in features.values()], .90))
    for values in features.values():
        if values['views'] >= 4:
            values['labels'].add('four_or_more_spectra')
        if values['views'] == 1:
            values['labels'].add('single_spectrum')
        if values['largest_precursor'] >= precursor_cutoff:
            values['labels'].add('high_precursor_mz')
        if values['smallest_peak_list'] <= 8:
            values['labels'].add('sparse_spectrum')
        if {'mode=positive', 'mode=negative'} <= values['labels']:
            values['labels'].add('mixed_polarity')
    coverage = Counter(label for values in features.values() for label in values['labels'])
    remaining = set(coverage)
    selected = []
    selected_counts = Counter()
    while len(selected) < 30:
        options = set(features).difference(selected)
        def priority(key):
            labels = features[key]['labels']
            gain = sum(1.0 / coverage[label] ** 0.5 for label in labels & remaining)
            diversity = sum(1.0 / (1 + selected_counts[label]) / coverage[label] ** 0.25 for label in labels)
            return -gain, -diversity, hashlib.sha256(f'casmi26-6c-smoke|{key}'.encode()).hexdigest()
        choice = min(options, key=priority)
        selected.append(choice)
        remaining.difference_update(features[choice]['labels'])
        selected_counts.update(features[choice]['labels'])
    if remaining:
        raise RuntimeError(f'30-molecule cohort missed available strata: {sorted(remaining)}')
    output.mkdir(parents=True, exist_ok=False)
    subset = pa.Table.from_pylist([row for key in selected for row in groups[key]], schema=table.schema)
    data = output / 'test30.parquet'
    pq.write_table(subset, data, compression='zstd')
    report = {'status': 'READY', 'molecule_count': len(selected), 'spectrum_count': subset.num_rows,
              'coverage': dict(sorted(selected_counts.items())), 'available_label_counts': dict(sorted(coverage.items())),
              'public_snapshot_sha256': PUBLIC_TEST_SHA, 'test30_sha256': file_hash(data),
              'molecule_ids_in_fixed_order': selected, 'high_precursor_decile_cutoff': precursor_cutoff,
              'scope': 'Public test runtime and format smoke only. No reference labels or public score measured.',
              'competition_data_do_not_commit': True}
    (output / 'test30_manifest.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
    print(json.dumps({key: value for key, value in report.items() if key != 'molecule_ids_in_fixed_order'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test-parquet', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    select(args.test_parquet, args.output_dir)