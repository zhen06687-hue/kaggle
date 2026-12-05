"""Only verified immutable batches may advance a resumable feature prefix."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from src.pipeline.stage3_feature_artifacts import (
    PARTIAL_VERSION,
    SNAPSHOT_VERSION,
    load_context_artifact,
    load_partial_context,
    ordered_contexts,
    save_partial_batch,
    write_context_receipt,
)


CONTRASTS = ('original', 'expanded')


def _context(*, formula=True):
    task = ordered_contexts({'folds': [{'fold': 3}]})[0]
    snapshot = {'version': SNAPSHOT_VERSION, 'fingerprint_sha256': 'f' * 64}
    provenance = {
        'retriever': {'checkpoint_sha256': 'a' * 64, 'training_audit_sha256': 'b' * 64,
                      'excluded_training_folds': [3]},
        'formula': ({'checkpoint_sha256': 'c' * 64, 'training_audit_sha256': 'd' * 64,
                     'excluded_training_folds': [3]} if formula else None),
    }
    truth = [
        {'molecule_id': 'query-z', 'normalized_smiles': 'CCO', 'novelty_class': 3,
         'is_natural_product_example': True},
        {'molecule_id': 'query-a', 'normalized_smiles': 'CCN', 'novelty_class': 2,
         'is_natural_product_example': False},
        {'molecule_id': 'query-y', 'normalized_smiles': 'CCCC', 'novelty_class': 1,
         'is_natural_product_example': False},
        {'molecule_id': 'query-b', 'normalized_smiles': 'CCOC', 'novelty_class': 3,
         'is_natural_product_example': True},
    ]
    records = {}
    for contrast in CONTRASTS:
        rows = []
        for position, target in enumerate(truth):
            # Deliberately nonalphabetical: floating-point fusion uses this order.
            values = {'stage2': 1. / (position + 1), 'cosine': .7500000000000001,
                      'fingerprint': .3, 'formula': .2 if formula else 0., 'np_prior': .5}
            features = {
                'candidates': [{'smiles': target['normalized_smiles'],
                                'key': f'candidate-{position}', 'features': values,
                                'stage2_rank': position + 1, 'stage2_raw_score': .8,
                                'origin': 'original_database', 'database_candidate': True,
                                'independently_generated': False}],
                'mass_hypotheses': [{'neutral_mass': 46.041864812 + position}],
                'formula_status': 'ok' if formula else 'excluded_ablation',
                'formula_diagnostics': {}, 'formula_probabilities': {},
                'active_features': ['stage2', 'cosine', 'fingerprint'] +
                                   (['formula'] if formula else []) + ['np_prior'],
                'checkpoint_provenance': deepcopy(provenance['retriever']),
                'formula_checkpoint_provenance': deepcopy(provenance['formula']),
                'contrast': contrast, 'policy_audit': {'database_class3_leakage_count': 0},
            }
            rows.append({'fold': task['query_fold'], 'molecule_id': target['molecule_id'],
                         'novelty_class': target['novelty_class'],
                         'truth_smiles': target['normalized_smiles'],
                         'is_natural_product_example': target['is_natural_product_example'],
                         'features': features})
        records[contrast] = rows
    return {'task': task, 'snapshot': snapshot, 'provenance': provenance, 'truth': truth,
            'records': records,
            'execution_sources': {'src/pipeline/stage3_gpu_scoring.py': '1' * 64,
                                  'src/pipeline/stage3_batched_formula.py': '2' * 64}}


def _arguments(context):
    return {key: context[key] for key in
            ('task', 'snapshot', 'provenance', 'truth', 'execution_sources')}


def _recipe(batch_size):
    return {'molecule_batch_size': batch_size, 'formula_batch_size': 96,
            'candidate_chunk_size': 256, 'device': 'cuda', 'dtype': 'float32'}


def _save(output, context, *, start=0, stop=2, previous=None, batch_size=8):
    return save_partial_batch(
        output, **_arguments(context), start=start,
        batch_records={contrast: deepcopy(context['records'][contrast][start:stop])
                       for contrast in CONTRASTS},
        execution_recipe=_recipe(batch_size), previous=previous,
        batch_report={'completed_molecules': stop - start, 'candidate_chunks': 1},
    )


def _load(output, context):
    return load_partial_context(output, **_arguments(context))


def _directory(output, context):
    return output / 'private_features' / 'partials' / context['task']['scope']


def _write_head(output, context, head):
    (_directory(output, context) / 'prefix.json').write_text(json.dumps(head))


def _rewrite_shard(output, context, head, contrast, mutate, *, batch_index=0):
    """Rebind the bytes, so semantic validation cannot rely on hash failure."""
    entry = head['batches'][batch_index]['files'][contrast]
    path = _directory(output, context) / entry['name']
    rows = json.loads(path.read_text())
    mutate(rows)
    blob = json.dumps(rows, allow_nan=False).encode()
    path.write_bytes(blob)
    entry.update(bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest())
    _write_head(output, context, head)


def test_absent_head_returns_no_prefix_even_with_unreferenced_shards(tmp_path):
    context = _context()
    directory = _directory(tmp_path, context)
    directory.mkdir(parents=True)
    for contrast in CONTRASTS:
        (directory / f'batch_0000_0002_{contrast}_orphan.json').write_text('interrupted bytes')
    assert _load(tmp_path, context) == ({'original': [], 'expanded': []}, 0, None)


@pytest.mark.parametrize('formula', [False, True])
def test_resume_preserves_json_query_and_feature_order_and_each_actual_recipe(tmp_path, formula):
    context = _context(formula=formula)
    first = _save(tmp_path, context)
    first_loaded, count, verified = _load(tmp_path, context)
    assert count == 2
    assert first_loaded == {contrast: context['records'][contrast][:2] for contrast in CONTRASTS}
    assert verified == first
    assert verified['version'] == PARTIAL_VERSION
    assert verified['fingerprint_sha256'] == context['snapshot']['fingerprint_sha256']
    assert verified['provenance'] == context['provenance']
    assert verified['execution_sources'] == context['execution_sources']
    ordered_ids = [row['molecule_id'] for row in context['truth']]
    truth_blob = json.dumps(ordered_ids, sort_keys=True, separators=(',', ':')).encode()
    assert verified['ordered_truth_ids_sha256'] == hashlib.sha256(truth_blob).hexdigest()
    assert verified['complete_context'] is False
    assert verified['batches'][0]['execution_recipe'] == _recipe(8)
    assert verified['batches'][0]['report']['completed_molecules'] == 2

    directory = _directory(tmp_path, context)
    first_bytes = {}
    for contrast in CONTRASTS:
        entry = first['batches'][0]['files'][contrast]
        blob = (directory / entry['name']).read_bytes()
        assert entry['bytes'] == len(blob)
        assert entry['sha256'] == hashlib.sha256(blob).hexdigest()
        assert len(json.loads(blob)) == 2
        first_bytes[entry['name']] = blob

    # A resumed run may tune batch size without changing numerical source/weights.
    final = _save(tmp_path, context, start=2, stop=4, previous=verified, batch_size=32)
    loaded, count, verified_final = _load(tmp_path, context)
    assert loaded == context['records']
    assert count == len(context['truth']) == 4
    assert final == verified_final
    assert final['completed_prefix_molecules'] == 4
    assert final['complete_context'] is False
    assert [(batch['start'], batch['stop']) for batch in final['batches']] == [(0, 2), (2, 4)]
    assert [batch['execution_recipe'] for batch in final['batches']] == [_recipe(8), _recipe(32)]
    names = [entry['name'] for batch in final['batches'] for entry in batch['files'].values()]
    assert len(set(names)) == 4
    for name, blob in first_bytes.items():
        assert (directory / name).read_bytes() == blob
    for contrast in CONTRASTS:
        assert [row['molecule_id'] for row in loaded[contrast]] == [
            'query-z', 'query-a', 'query-y', 'query-b']
        for row in loaded[contrast]:
            assert list(row['features']['candidates'][0]['features']) == [
                'stage2', 'cosine', 'fingerprint', 'formula', 'np_prior']
    assert not (tmp_path / 'private_features' / f"{context['task']['scope']}.receipt.json").exists()


@pytest.mark.parametrize('failure_target', ['expanded', 'prefix'])
def test_failed_publication_keeps_old_head_and_ignores_orphan_shards(tmp_path, monkeypatch,
                                                                  failure_target):
    from src.pipeline import stage3

    context = _context()
    first = _save(tmp_path, context)
    directory = _directory(tmp_path, context)
    head_bytes = (directory / 'prefix.json').read_bytes()
    shard_bytes = {entry['name']: (directory / entry['name']).read_bytes()
                   for entry in first['batches'][0]['files'].values()}
    write_json = stage3.write_json

    def interrupted_write(path, value):
        if ((failure_target == 'prefix' and path.name == 'prefix.json') or
                (failure_target == 'expanded' and '_expanded_' in path.name)):
            raise OSError('simulated interrupted publication')
        write_json(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(stage3, 'write_json', interrupted_write)
        with pytest.raises(OSError, match='interrupted publication'):
            _save(tmp_path, context, start=2, stop=4, previous=first, batch_size=32)
    assert (directory / 'prefix.json').read_bytes() == head_bytes
    loaded, count, head = _load(tmp_path, context)
    assert count == 2 and head == first
    assert loaded == {contrast: context['records'][contrast][:2] for contrast in CONTRASTS}
    for name, blob in shard_bytes.items():
        assert (directory / name).read_bytes() == blob
    referenced = set(shard_bytes)
    assert any(path.name not in referenced for path in directory.glob('batch_*.json'))
    # The retry must publish new immutable names and may safely leave old orphans.
    _save(tmp_path, context, start=2, stop=4, previous=head, batch_size=32)
    assert _load(tmp_path, context)[0] == context['records']


def test_head_replacement_is_atomic_after_both_contrast_shards_exist(tmp_path, monkeypatch):
    context = _context()
    first = _save(tmp_path, context)
    directory = _directory(tmp_path, context)
    head_path = directory / 'prefix.json'
    old_bytes = head_path.read_bytes()
    replace = Path.replace
    reached_head_replacement = False

    def interrupted_replace(source, target):
        nonlocal reached_head_replacement
        if Path(target) == head_path:
            reached_head_replacement = True
            assert source != head_path
            assert head_path.read_bytes() == old_bytes
            pending = json.loads(source.read_text())
            assert pending['completed_prefix_molecules'] == 4
            assert pending['complete_context'] is False
            for batch in pending['batches']:
                assert set(batch['files']) == set(CONTRASTS)
                for entry in batch['files'].values():
                    blob = (directory / entry['name']).read_bytes()
                    assert len(blob) == entry['bytes']
                    assert hashlib.sha256(blob).hexdigest() == entry['sha256']
            raise OSError('simulated interrupted atomic head replacement')
        return replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, 'replace', interrupted_replace)
        with pytest.raises(OSError, match='atomic head replacement'):
            _save(tmp_path, context, start=2, stop=4, previous=first)
    assert reached_head_replacement
    assert head_path.read_bytes() == old_bytes
    assert _load(tmp_path, context)[1:] == (2, first)


@pytest.mark.parametrize('change', [
    'snapshot', 'retriever_weights', 'formula_weights', 'execution_source', 'truth_order',
])
@pytest.mark.parametrize('operation', ['load', 'append'])
def test_resume_rejects_changed_input_weights_and_execution_sources(tmp_path, change, operation):
    context = _context()
    first = _save(tmp_path, context)
    changed = deepcopy(context)
    if change == 'snapshot':
        changed['snapshot']['fingerprint_sha256'] = 'e' * 64
    elif change == 'retriever_weights':
        changed['provenance']['retriever']['checkpoint_sha256'] = 'e' * 64
    elif change == 'formula_weights':
        changed['provenance']['formula']['checkpoint_sha256'] = 'e' * 64
    elif change == 'execution_source':
        changed['execution_sources']['src/pipeline/stage3_gpu_scoring.py'] = 'e' * 64
    elif change == 'truth_order':
        changed['truth'].reverse()
    with pytest.raises(ValueError):
        if operation == 'load':
            _load(tmp_path, changed)
        else:
            _save(tmp_path, changed, start=2, stop=4, previous=first)


@pytest.mark.parametrize('tamper', [
    'missing_shard', 'corrupt_json', 'wrong_hash', 'wrong_byte_count', 'missing_contrast',
    'missing_contrast_descriptor', 'prefix_count', 'complete_claim', 'gap', 'overlap',
    'duplicate_batch', 'missing_recipe',
])
def test_loader_rejects_missing_corrupt_and_noncontiguous_prefixes(tmp_path, tamper):
    context = _context()
    first = _save(tmp_path, context)
    head = _save(tmp_path, context, start=2, stop=4, previous=first)
    entry = head['batches'][0]['files']['original']
    shard = _directory(tmp_path, context) / entry['name']
    if tamper == 'missing_shard':
        shard.unlink()
    elif tamper == 'corrupt_json':
        blob = b'{corrupt json'
        shard.write_bytes(blob)
        entry.update(bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest())
    elif tamper == 'wrong_hash':
        entry['sha256'] = '0' * 64
    elif tamper == 'wrong_byte_count':
        entry['bytes'] += 1
    elif tamper == 'missing_contrast':
        (_directory(tmp_path, context) / head['batches'][0]['files']['expanded']['name']).unlink()
    elif tamper == 'missing_contrast_descriptor':
        del head['batches'][0]['files']['expanded']
    elif tamper == 'prefix_count':
        head['completed_prefix_molecules'] = 3
    elif tamper == 'complete_claim':
        head['complete_context'] = True
    elif tamper == 'gap':
        head['batches'][1]['start'] = 3
    elif tamper == 'overlap':
        head['batches'][1]['start'] = 1
    elif tamper == 'duplicate_batch':
        head['batches'].append(deepcopy(head['batches'][0]))
    elif tamper == 'missing_recipe':
        del head['batches'][0]['execution_recipe']
    _write_head(tmp_path, context, head)
    with pytest.raises(ValueError):
        _load(tmp_path, context)


@pytest.mark.parametrize('contrast', CONTRASTS)
@pytest.mark.parametrize('tamper', [
    'reordered', 'duplicate_id', 'missing_row', 'extra_row', 'wrong_contrast',
    'wrong_fold', 'wrong_truth', 'wrong_weights', 'nonnumeric',
])
def test_loader_validates_actual_rows_even_when_shard_hashes_are_rebound(tmp_path, contrast, tamper):
    context = _context()
    head = _save(tmp_path, context)

    def mutate(rows):
        if tamper == 'reordered':
            rows.reverse()
        elif tamper == 'duplicate_id':
            rows[1]['molecule_id'] = rows[0]['molecule_id']
        elif tamper == 'missing_row':
            rows.pop()
        elif tamper == 'extra_row':
            rows.append(deepcopy(rows[0]))
        elif tamper == 'wrong_contrast':
            rows[0]['features']['contrast'] = 'expanded' if contrast == 'original' else 'original'
        elif tamper == 'wrong_fold':
            rows[0]['fold'] = 0
        elif tamper == 'wrong_truth':
            rows[0]['truth_smiles'] = 'CO'
        elif tamper == 'wrong_weights':
            rows[0]['features']['checkpoint_provenance']['checkpoint_sha256'] = '0' * 64
        elif tamper == 'nonnumeric':
            rows[0]['features']['candidates'][0]['features']['cosine'] = '0.75'

    _rewrite_shard(tmp_path, context, head, contrast, mutate)
    with pytest.raises(ValueError):
        _load(tmp_path, context)


@pytest.mark.parametrize('duplicate_position', [1, 2])
def test_duplicate_source_truth_ids_are_rejected_within_and_across_batches(tmp_path,
                                                                         duplicate_position):
    context = _context()
    duplicate_id = context['truth'][0]['molecule_id']
    context['truth'][duplicate_position]['molecule_id'] = duplicate_id
    for contrast in CONTRASTS:
        context['records'][contrast][duplicate_position]['molecule_id'] = duplicate_id
    with pytest.raises(ValueError):
        first = _save(tmp_path, context)
        _save(tmp_path, context, start=2, stop=4, previous=first)
        _load(tmp_path, context)


@pytest.mark.parametrize('tamper', ['empty', 'unequal_contrasts', 'gap', 'duplicate', 'reordered'])
def test_writer_cannot_publish_invalid_batch_or_advance_head(tmp_path, tamper):
    context = _context()
    first = _save(tmp_path, context)
    directory = _directory(tmp_path, context)
    before = (directory / 'prefix.json').read_bytes()
    batch = {contrast: deepcopy(context['records'][contrast][2:4]) for contrast in CONTRASTS}
    start = 2
    if tamper == 'empty':
        batch = {contrast: [] for contrast in CONTRASTS}
    elif tamper == 'unequal_contrasts':
        batch['expanded'].pop()
    elif tamper == 'gap':
        start = 3
    elif tamper == 'duplicate':
        batch['original'][1]['molecule_id'] = batch['original'][0]['molecule_id']
    elif tamper == 'reordered':
        batch['expanded'].reverse()
    with pytest.raises(ValueError):
        save_partial_batch(tmp_path, **_arguments(context), start=start, batch_records=batch,
                           execution_recipe=_recipe(32), previous=first)
    assert (directory / 'prefix.json').read_bytes() == before
    assert _load(tmp_path, context)[1] == 2


def test_full_prefix_and_completed_context_receipt_remain_separate(tmp_path):
    context = _context()
    head = _save(tmp_path, context, stop=4)
    assert head['completed_prefix_molecules'] == len(context['truth'])
    assert head['complete_context'] is False
    with pytest.raises(ValueError, match='completed receipt'):
        load_context_artifact(tmp_path, **_arguments(context), expected_molecules=4)
    # A complete receipt requires its own verified full original/expanded files.
    with pytest.raises(ValueError, match='contrast artifact'):
        write_context_receipt(tmp_path, context['task'], context['snapshot'],
                              context['provenance'], context['truth'], expected_molecules=4)
    directory = tmp_path / 'private_features'
    for contrast in CONTRASTS:
        (directory / f"{context['task']['scope']}_{contrast}.json").write_text(
            json.dumps(context['records'][contrast]))
    receipt = write_context_receipt(
        tmp_path, context['task'], context['snapshot'], context['provenance'], context['truth'],
        expected_molecules=4, execution_sources=context['execution_sources'],
    )
    assert receipt['version'] != PARTIAL_VERSION
    assert load_context_artifact(tmp_path, **_arguments(context), expected_molecules=4) == context['records']
    assert _load(tmp_path, context)[2]['complete_context'] is False
    # Completion proof can stand alone after partial cleanup.
    (_directory(tmp_path, context) / 'prefix.json').unlink()
    assert _load(tmp_path, context) == ({'original': [], 'expanded': []}, 0, None)
    assert load_context_artifact(tmp_path, **_arguments(context), expected_molecules=4) == context['records']
