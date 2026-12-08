"""Small actual file/array checks; fixtures are not scientific model evidence."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location('stage6b_reference_masking_tested', ROOT / 'reference_masking.py')
mask = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = mask
SPEC.loader.exec_module(mask)

KEYS = ['A'*14, 'B'*14, 'C'*14]


def context():
    return mask.MaskContext(frozenset([KEYS[1]]), lambda value: {'left': KEYS[0], 'deny': KEYS[1],
        'alias': KEYS[1], 'right': KEYS[2]}.get(value), '1'*64, '2'*64)


def files(tmp_path):
    structs = tmp_path/'structs.parquet'
    pq.write_table(pa.table({'sid': [0, 1, 2], 'inchikey14': KEYS,
                            'key': KEYS, 'smiles': ['left', 'deny', 'right']}), structs)
    reference = tmp_path/'filtered_train.parquet'
    pq.write_table(pa.table({'inchikey14': [KEYS[0], KEYS[2], KEYS[0]]}), reference)
    cache = tmp_path/'spec_meta.parquet'
    pq.write_table(pa.table({'sid': [0, 2, 0]}), cache)
    fp = tmp_path/'train_fp.npy'; np.save(fp, np.zeros((3, 4), dtype=np.uint8))
    pool = tmp_path/'pool.parquet'; pq.write_table(pa.table({'train_sid': [0, -1, 2, 1]}), pool)
    return reference, structs, cache, fp, pool


def test_deleted_middle_raw_rows_keep_original_sid_and_fingerprint_alignment(tmp_path):
    reference, structs, cache, fp, pool = files(tmp_path)
    result = mask.audit_sid_alignment(reference, structs, spec_meta_path=cache,
        train_fp_path=fp, pool_meta_path=pool, context=context())
    assert result['verified'] and result['cache_sid_sequence_matches_original_key_map']
    assert result['base_reference_rows'] == 3 and result['original_structure_rows'] == 3
    assert result['active_structure_rows'] == 2 and result['original_fingerprint_rows'] == 3
    assert result['remaining_denied_ref_rows'] == 0
    assert not result['original_structure_and_pool_tables_reindexed']
    assert not result['all_structure_smiles_recanonicalized']
    pq.write_table(pa.table({'sid': [0, 1, 0]}), cache)
    with pytest.raises(ValueError, match='sequence differs'):
        mask.audit_sid_alignment(reference, structs, spec_meta_path=cache)


@pytest.mark.parametrize('bad_sid', [-1, 3])
def test_unknown_sid_cannot_silently_index_the_last_structure(tmp_path, bad_sid):
    reference, structs, cache, *_ = files(tmp_path)
    pq.write_table(pa.table({'sid': [0, bad_sid, 0]}), cache)
    with pytest.raises(ValueError, match='unknown or out-of-range'):
        mask.audit_sid_alignment(reference, structs, spec_meta_path=cache)


def test_unknown_original_key_and_reindexed_structure_or_fp_are_rejected(tmp_path):
    reference, structs, cache, fp, _ = files(tmp_path)
    pq.write_table(pa.table({'inchikey14': ['Z'*14]}), reference)
    with pytest.raises(ValueError, match='absent from the original'):
        mask.audit_sid_alignment(reference, structs)
    reference, structs, cache, fp, _ = files(tmp_path)
    pq.write_table(pa.table({'sid': [0, 2, 1], 'inchikey14': KEYS, 'key': KEYS}), structs)
    with pytest.raises(ValueError, match='dense array-row order'):
        mask.audit_sid_alignment(reference, structs)
    reference, structs, cache, fp, _ = files(tmp_path)
    np.save(fp, np.zeros((2, 4), dtype=np.uint8))
    with pytest.raises(ValueError, match='fingerprints are not aligned'):
        mask.audit_sid_alignment(reference, structs, train_fp_path=fp)


def test_pool_nullable_unmapped_ids_are_explicitly_counted_not_renumbered(tmp_path):
    reference, structs, cache, fp, pool = files(tmp_path)
    pq.write_table(pa.table({'train_sid': [0., None, float('nan'), -1., 2.]}), pool)
    result = mask.audit_sid_alignment(reference, structs, spec_meta_path=cache,
        train_fp_path=fp, pool_meta_path=pool, context=context())
    assert result['candidate_pool_rows'] == 5 and result['candidate_pool_unmapped_null_rows'] == 2
    assert result['cache_sid_sequence_matches_original_key_map']
    pq.write_table(pa.table({'train_sid': [0., 1.5]}), pool)
    with pytest.raises(ValueError, match='Candidate-pool'):
        mask.audit_sid_alignment(reference, structs, pool_meta_path=pool)


def test_extension_cache_requires_exact_append_and_masks_precomputed_scorer_alias(tmp_path):
    reference, structs, cache, *_ = files(tmp_path)
    pq.write_table(pa.table({'sid': [0, 2, 0, 2]}), cache)
    result = mask.audit_sid_alignment(reference, structs, spec_meta_path=cache,
        expected_extra_sids=[2], context=context())
    assert result['extension_reference_rows'] == 1
    with pytest.raises(ValueError, match='Extended cache'):
        mask.audit_sid_alignment(reference, structs, spec_meta_path=cache)
    pq.write_table(pa.table({'sid': [0, 2, 0, 1]}), cache)
    with pytest.raises(ValueError, match='denied identities'):
        mask.audit_sid_alignment(reference, structs, spec_meta_path=cache,
            expected_extra_sids=[1], context=context())


def test_external_record_mask_preserves_original_tuples_and_peak_arrays():
    peaks = [np.array([i, i+1], np.float32) for i in range(4)]
    refs = [(1, 200., 199., 'H', peaks[i], peaks[i], '', smi)
            for i,smi in enumerate(['left','alias','invalid','right'])]
    kept, report = mask.filter_reference_records(refs, context=context())
    assert kept[0] is refs[0] and kept[1] is refs[3]
    assert kept[1][4] is peaks[3]
    assert report['removed_denied_ref_rows'] == report['removed_invalid_identity_rows'] == 1
    assert report['remaining_denied_ref_rows'] == 0


def test_extension_mask_is_synchronized_and_uses_both_source_and_canonical_identity():
    meta = [{'sid': 0}, {'sid': 1}, {'sid': 2}, {'sid': 3}]
    mz = [np.array([i], np.float32) for i in range(4)]
    intensity = [np.array([10+i], np.float32) for i in range(4)]
    values = mask.filter_external_extension(meta, mz, intensity,
        [KEYS[0], KEYS[0], KEYS[1], KEYS[2]], context=context(),
        sid_to_smiles={0:'left',1:'alias',2:'right',3:'right'})
    out_meta,out_mz,out_it,keys,report = values
    assert out_meta == [meta[0],meta[3]] and out_meta[0] is meta[0]
    assert out_mz[1] is mz[3] and out_it[1] is intensity[3]
    assert keys == {KEYS[0],KEYS[2]}
    assert report['removed_denied_ref_rows'] == 2 and report['extension_smiles_canonicalized']
    with pytest.raises(ValueError, match='not aligned'):
        mask.filter_external_extension(meta, mz[:-1], intensity, KEYS, context=context())


def event_fixture(tmp_path):
    reference, structs, cache, *_ = files(tmp_path)
    ctx = context()
    base = mask.audit_sid_alignment(reference, structs, spec_meta_path=cache, context=ctx)
    extended = dict(base, extension_reference_rows=0)
    common = {'verified': True, 'remaining_denied_ref_rows': 0,
              'denials_sha256': ctx.denials_sha256, 'identity_source_sha256': ctx.identity_source_sha256}
    audits = [base,
        {'original_integrity_checks_passed':True,'original_eligible_rows':751,'original_eligible_keys':469},
        {**common,'all_extension_arrays_filtered_together':True,'extension_smiles_canonicalized':True,
         'retained_reference_rows':0},
        extended,
        {**common,'order_and_original_array_indices_preserved':True,'input_reference_rows':2}]
    events = [{'event':name,'actual':True,'denials_sha256':ctx.denials_sha256,
               'identity_source_sha256':ctx.identity_source_sha256,'audit':audit}
              for name,audit in zip(mask.EVENTS,audits)]
    path = tmp_path/'events.jsonl'
    path.write_text(''.join(json.dumps(e)+'\n' for e in events))
    return path, events, ctx, cache


def test_closure_needs_all_real_helper_receipts_and_current_files(tmp_path):
    path, events, ctx, cache = event_fixture(tmp_path)
    result = mask.verify_event_closure(path, context=ctx)
    assert result['verified'] and not result['scientific_execution_proven_by_events_alone']
    assert not result['np_class3_candidate_removal_verified']
    pq.write_table(pa.table({'sid': [0, 0, 2]}), cache)
    assert 'audited_reference_file_sha_changed' in mask.verify_event_closure(path, context=ctx)['blocked_reasons']
    path.write_text(''.join(json.dumps(e)+'\n' for e in events[:-1]))
    result = mask.verify_event_closure(path, context=ctx)
    assert not result['verified'] and any(r.startswith('missing_event:') for r in result['blocked_reasons'])


def test_closure_rejects_context_substitution_and_extension_count_mismatch(tmp_path):
    path, events, ctx, _ = event_fixture(tmp_path)
    bad = mask.MaskContext(ctx.denied_keys, ctx.identity, '3'*64, ctx.identity_source_sha256)
    assert not mask.verify_event_closure(path, context=bad)['verified']
    events[2]['audit']['retained_reference_rows'] = 1
    path.write_text(''.join(json.dumps(e)+'\n' for e in events))
    assert 'extension_mask_rows_do_not_match_materialized_cache' in mask.verify_event_closure(path, context=ctx)['blocked_reasons']
    path.write_text('null\n{"event":"base_spec_cache_sid_alignment","actual":true,"denials_sha256":[],"audit":{}}\n')
    assert not mask.verify_event_closure(path, context=ctx)['verified']


def test_context_and_event_loader_are_explicit_development_only(tmp_path, monkeypatch):
    source = tmp_path/'identity.py'
    source.write_text('def assert_rdkit_version(): pass\ndef canonicalize_smiles_to_ik14(value): return value\n')
    denials = tmp_path/'denials.json'
    denials.write_text(json.dumps({'format':'stage6b-evaluation-reference-denials-v1',
        'keys':[KEYS[1]],'evaluation_mask_only_not_model_query_feature':True}))
    target=tmp_path/'events.jsonl'
    monkeypatch.setenv('S6B_DEV_MODE','1');monkeypatch.delenv('KAGGLE_IS_COMPETITION_RERUN',raising=False)
    monkeypatch.setenv('S6B_REFERENCE_DENIALS',str(denials));monkeypatch.setenv('S6B_REFERENCE_EVENTS',str(target))
    monkeypatch.setenv('S6B_IDENTITY_SOURCE',str(source))
    monkeypatch.setenv('S6B_IDENTITY_SOURCE_SHA256',hashlib.sha256(source.read_bytes()).hexdigest())
    ctx=mask.load_context_from_env();assert KEYS[1] in ctx.denied_keys
    mask.record_event(mask.EVENTS[1],{'original_eligible_rows':751,'original_eligible_keys':469,
        'original_integrity_checks_passed':True})
    assert json.loads(target.read_text())['actual'] is True and target.stat().st_mode & 0o777 == 0o600
    with pytest.raises(ValueError,match='aggregate'):
        mask.record_event(mask.EVENTS[0],{'keys':[KEYS[1]]})
    monkeypatch.setenv('KAGGLE_IS_COMPETITION_RERUN','0')
    with pytest.raises(ValueError,match='development'):
        mask.load_context_from_env()
