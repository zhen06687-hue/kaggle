"""Completed feature contexts are immutable, ordered, checkpoint-bound artifacts."""
from copy import deepcopy
import json

import pytest

from src.pipeline.stage3_feature_artifacts import (
    SNAPSHOT_VERSION,
    load_context_artifact,
    ordered_contexts,
    validate_context_records,
    write_context_receipt,
)


def _specification():
    # Preserve this deliberately nonnumeric manifest order, including directions.
    folds = [3, 0, 4, 1, 2]
    pairs = [(outer, inner) for outer in folds for inner in reversed(folds) if outer != inner]
    return {
        'folds': [{'fold': fold, 'checkpoint': f'models/fold_{fold}.pt'} for fold in folds],
        'nested': [{'outer_fold': outer, 'query_fold': inner,
                    'checkpoint': f'models/pair_{min(outer, inner)}_{max(outer, inner)}.pt'}
                   for outer, inner in pairs],
    }


def _context(*, formula=True):
    task = next(task for task in ordered_contexts(_specification()) if task['scope'] == 'outer_0_inner_1')
    snapshot = {'version': SNAPSHOT_VERSION, 'fingerprint_sha256': 'f' * 64}
    provenance = {
        'retriever': {'checkpoint_sha256': 'a' * 64, 'training_audit_sha256': 'b' * 64,
                      'excluded_training_folds': [0, 1]},
        'formula': ({'checkpoint_sha256': 'c' * 64, 'training_audit_sha256': 'd' * 64,
                     'excluded_training_folds': [0, 1]} if formula else None),
    }
    truth = [
        {'molecule_id': 'query-z', 'normalized_smiles': 'CCO', 'novelty_class': 3,
         'is_natural_product_example': True},
        {'molecule_id': 'query-a', 'normalized_smiles': 'c1ccccc1', 'novelty_class': 2,
         'is_natural_product_example': False},
    ]
    records = {}
    for contrast in ('original', 'expanded'):
        rows = []
        for position, row in enumerate(truth):
            # Insertion order is semantically relevant to floating point fusion.
            values = {'stage2': 1. / (position + 1), 'cosine': .75,
                      'fingerprint': .3, 'formula': .2 if formula else 0., 'np_prior': .5}
            features = {
                'candidates': [{'smiles': row['normalized_smiles'],
                                'key': ('LFQSCWFLJHTTHZ' if position == 0 else 'UHOVQNZJYSORNB'),
                                'formula': 'C2H6O' if position == 0 else 'C6H6',
                                'features': values, 'stage2_rank': position + 1,
                                'stage2_raw_score': .8, 'origin': 'original_database',
                                'database_candidate': True, 'independently_generated': False}],
                'mass_hypotheses': [{'neutral_mass': 46.041864812 if position == 0 else 78.046950193}],
                'formula_status': 'ok' if formula else 'excluded_ablation',
                'formula_diagnostics': {}, 'formula_probabilities': {},
                'active_features': ['stage2', 'cosine', 'fingerprint'] + (['formula'] if formula else []) + ['np_prior'],
                'checkpoint_provenance': deepcopy(provenance['retriever']),
                'formula_checkpoint_provenance': deepcopy(provenance['formula']),
                'contrast': contrast,
                'policy_audit': {'database_class3_leakage_count': 0},
            }
            rows.append({'fold': task['query_fold'], 'molecule_id': row['molecule_id'],
                         'novelty_class': row['novelty_class'], 'truth_smiles': row['normalized_smiles'],
                         'is_natural_product_example': row['is_natural_product_example'],
                         'features': features})
        records[contrast] = rows
    return task, snapshot, provenance, truth, records


def _write_records(output, task, records):
    directory = output / 'private_features'
    directory.mkdir(parents=True, exist_ok=True)
    for contrast, rows in records.items():
        (directory / f"{task['scope']}_{contrast}.json").write_text(json.dumps(rows))


def _publish(output, *, formula=True):
    task, snapshot, provenance, truth, records = _context(formula=formula)
    _write_records(output, task, records)
    receipt = write_context_receipt(output, task, snapshot, provenance, truth, expected_molecules=2)
    return task, snapshot, provenance, truth, records, receipt


def test_manifest_context_order_and_pair_directions_are_distinct():
    spec = _specification()
    tasks = ordered_contexts(spec)
    assert [task['scope'] for task in tasks[:5]] == [f"fold_{entry['fold']}" for entry in spec['folds']]
    assert [task['entry'] for task in tasks] == spec['folds'] + spec['nested']
    assert [task['scope'] for task in tasks[5:]] == [
        f"outer_{entry['outer_fold']}_inner_{entry['query_fold']}" for entry in spec['nested']]
    forward = next(task for task in tasks if task['scope'] == 'outer_0_inner_1')
    reverse = next(task for task in tasks if task['scope'] == 'outer_1_inner_0')
    assert forward['entry']['checkpoint'] == reverse['entry']['checkpoint']
    assert forward['scope'] != reverse['scope']
    assert forward['outer_fold'] == 0 and forward['query_fold'] == 1
    assert reverse['outer_fold'] == 1 and reverse['query_fold'] == 0
    assert forward['excluded_folds'] == reverse['excluded_folds'] == [0, 1]
    assert tasks[0]['outer_fold'] is None and tasks[0]['excluded_folds'] == [3]


@pytest.mark.parametrize('formula', [False, True])
def test_receipt_roundtrip_preserves_source_query_and_feature_key_order(tmp_path, formula):
    task, snapshot, provenance, truth, records, receipt = _publish(tmp_path, formula=formula)
    assert isinstance(receipt, dict)
    assert (tmp_path / 'private_features' / f"{task['scope']}.receipt.json").is_file()
    loaded = load_context_artifact(tmp_path, task, snapshot, provenance, truth, expected_molecules=2)
    assert loaded == records
    for contrast in ('original', 'expanded'):
        assert [row['molecule_id'] for row in loaded[contrast]] == ['query-z', 'query-a']
        assert list(loaded[contrast][0]['features']['candidates'][0]['features']) == [
            'stage2', 'cosine', 'fingerprint', 'formula', 'np_prior']


@pytest.mark.parametrize('mutation', [
    'reordered', 'missing', 'duplicate', 'extra', 'wrong_fold', 'wrong_contrast',
    'retriever_checkpoint', 'retriever_exclusions', 'formula_checkpoint', 'missing_formula',
    'truth_smiles', 'novelty_class', 'np_flag',
])
def test_context_validation_rejects_wrong_identity_order_truth_and_provenance(mutation):
    task, _, provenance, truth, records = _context()
    rows = records['original']
    if mutation == 'reordered':
        rows.reverse()
    elif mutation == 'missing':
        rows.pop()
    elif mutation == 'duplicate':
        rows[1]['molecule_id'] = rows[0]['molecule_id']
    elif mutation == 'extra':
        rows.append(deepcopy(rows[0]))
    elif mutation == 'wrong_fold':
        rows[0]['fold'] = 0
    elif mutation == 'wrong_contrast':
        rows[0]['features']['contrast'] = 'expanded'
    elif mutation == 'retriever_checkpoint':
        rows[0]['features']['checkpoint_provenance']['checkpoint_sha256'] = '0' * 64
    elif mutation == 'retriever_exclusions':
        rows[0]['features']['checkpoint_provenance']['excluded_training_folds'] = [1]
    elif mutation == 'formula_checkpoint':
        rows[0]['features']['formula_checkpoint_provenance']['checkpoint_sha256'] = '0' * 64
    elif mutation == 'missing_formula':
        rows[0]['features']['formula_checkpoint_provenance'] = None
    elif mutation == 'truth_smiles':
        rows[0]['truth_smiles'] = 'CO'
    elif mutation == 'novelty_class':
        rows[0]['novelty_class'] = 2
    elif mutation == 'np_flag':
        rows[0]['is_natural_product_example'] = False
    with pytest.raises(ValueError):
        validate_context_records(rows, task, truth, provenance, 'original', expected_molecules=2)


def test_formula_features_require_the_exact_formula_model_proof():
    task, _, provenance, truth, records = _context()
    provenance['formula'] = None
    with pytest.raises(ValueError):
        validate_context_records(records['original'], task, truth, provenance, 'original', expected_molecules=2)


@pytest.mark.parametrize('contrast', ['original', 'expanded'])
def test_changed_feature_output_bytes_cannot_reuse_completed_receipt(tmp_path, contrast):
    task, snapshot, provenance, truth, records, _ = _publish(tmp_path)
    records[contrast][0]['features']['candidates'][0]['features']['cosine'] = .7500000000000001
    _write_records(tmp_path, task, records)
    with pytest.raises(ValueError):
        load_context_artifact(tmp_path, task, snapshot, provenance, truth, expected_molecules=2)


def test_changed_snapshot_cannot_adopt_a_completed_context(tmp_path):
    task, snapshot, provenance, truth, _, _ = _publish(tmp_path)
    changed = {**snapshot, 'fingerprint_sha256': 'e' * 64}
    with pytest.raises(ValueError):
        load_context_artifact(tmp_path, task, changed, provenance, truth, expected_molecules=2)


def test_missing_contrast_and_receipt_never_count_as_a_complete_context(tmp_path):
    task, snapshot, provenance, truth, records = _context()
    _write_records(tmp_path, task, {'original': records['original']})
    with pytest.raises(ValueError):
        write_context_receipt(tmp_path, task, snapshot, provenance, truth, expected_molecules=2)
    _write_records(tmp_path, task, records)
    with pytest.raises(ValueError):
        load_context_artifact(tmp_path, task, snapshot, provenance, truth, expected_molecules=2)


def test_context_receipt_cannot_cross_pair_directions(tmp_path):
    task, snapshot, provenance, truth, records, _ = _publish(tmp_path)
    reverse = next(task for task in ordered_contexts(_specification()) if task['scope'] == 'outer_1_inner_0')
    _write_records(tmp_path, reverse, records)
    # Even the same unordered-pair model does not authorize the opposite role.
    with pytest.raises(ValueError):
        write_context_receipt(tmp_path, reverse, snapshot, provenance, truth, expected_molecules=2)
