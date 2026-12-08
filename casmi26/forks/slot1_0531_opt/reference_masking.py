"""Development-only reference masks and original-SID alignment checks.

No action occurs on import. These checks establish runtime reference masking
and key/row alignment; they do not undo historical checkpoint exposure, prove
NP-Class 3 candidate removal, or constitute scientific validation by themselves.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys


EVENTS = (
    'base_spec_cache_sid_alignment',
    'external_delta_original_eligible_verified',
    'external_extension_identity_masked',
    'external_extension_cache_sid_alignment',
    'apex_extlib_reference_identity_masked',
)
_HASH = re.compile(r'[0-9a-f]{64}\Z')


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


@dataclass(frozen=True)
class MaskContext:
    denied_keys: frozenset[str]
    identity: object
    denials_sha256: str
    identity_source_sha256: str


def load_context_from_env():
    """Load explicitly prepared denials and the manifest-bound metric helper."""
    if os.environ.get('S6B_DEV_MODE') != '1' or bool(os.environ.get('KAGGLE_IS_COMPETITION_RERUN')):
        raise ValueError('Reference masks belong only to an explicit development run')
    denial_path = Path(os.environ['S6B_REFERENCE_DENIALS'])
    source = Path(os.environ['S6B_IDENTITY_SOURCE'])
    expected = os.environ['S6B_IDENTITY_SOURCE_SHA256']
    if not _HASH.fullmatch(expected) or _sha(source) != expected:
        raise ValueError('Official identity source does not match its manifest binding')
    doc = json.loads(denial_path.read_text())
    keys = doc.get('keys')
    if (doc.get('format') != 'stage6b-evaluation-reference-denials-v1' or
            doc.get('evaluation_mask_only_not_model_query_feature') is not True or
            not isinstance(keys, list) or not keys or len(set(keys)) != len(keys) or
            not all(isinstance(key, str) and re.fullmatch(r'[A-Z]{14}', key) for key in keys)):
        raise ValueError('A unique, prepared official-identity denial set is required')
    name = '_stage6b_reference_identity_' + expected[:20]
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    module.assert_rdkit_version()
    return MaskContext(frozenset(keys), module.canonicalize_smiles_to_ik14,
                       _sha(denial_path), expected)


def _context_fields(context):
    return {} if context is None else {
        'denials_sha256': context.denials_sha256,
        'identity_source_sha256': context.identity_source_sha256,
        'denial_identity_count': len(context.denied_keys),
    }


def audit_sid_alignment(reference_train_path, structs_path, *, spec_meta_path=None,
                        train_fp_path=None, pool_meta_path=None, context=None,
                        expected_extra_sids=()):
    """Check cache SID sequence against the ORIGINAL structure key-to-SID map.

    The downloaded build.py maps raw inchikey14 through original train_structs;
    it does not number raw rows. Library/Engine index arrays by SID, so dense
    original structure rows and absence of -1 are mandatory. An extension cache
    must equal the filtered base sequence followed by expected_extra_sids.
    No structure/FP/pool table is rewritten here. The optional denial check uses
    both original declared scorer keys and raw keys; it does not pretend to
    recanonicalize every original structure. The filtered raw input has its own
    literal-identity masking receipt from evaluation.prepare_validation_view.
    """
    import numpy as np
    import pyarrow.parquet as pq

    reference_train_path, structs_path = map(Path, (reference_train_path, structs_path))
    schema = pq.ParquetFile(structs_path).schema_arrow.names
    wanted = ['sid', 'inchikey14'] + [name for name in ('key',) if name in schema]
    rows = pq.read_table(structs_path, columns=wanted).to_pydict()
    raw_sids = np.asarray(rows['sid'])
    count = len(raw_sids)
    if (count < 1 or raw_sids.dtype.kind not in 'iu' or
            not np.array_equal(raw_sids, np.arange(count, dtype=np.int64))):
        raise ValueError('Original train_structs SID must equal its dense array-row order')
    raw_keys = rows['inchikey14']
    if not all(isinstance(key, str) and key for key in raw_keys) or len(set(raw_keys)) != count:
        raise ValueError('Original raw structure keys must be unique and nonempty')
    key_to_sid = dict(zip(raw_keys, range(count)))
    if context is not None and 'key' not in rows:
        raise ValueError('Original scorer-key column is required for the denial audit')
    scorer_keys = rows.get('key', raw_keys)
    if not all(isinstance(key, str) and key for key in scorer_keys):
        raise ValueError('Original scorer keys must be present for every structure row')

    fp_rows = pool_rows = None
    pool_null_rows = 0
    if train_fp_path is not None:
        fp = np.load(train_fp_path, mmap_mode='r', allow_pickle=False)
        if fp.ndim != 2 or fp.dtype != np.uint8 or fp.shape[0] != count:
            raise ValueError('Original packed train fingerprints are not aligned to structure rows')
        fp_rows = int(fp.shape[0])
        del fp
    if pool_meta_path is not None:
        pool_sid = pq.read_table(pool_meta_path, columns=['train_sid']).column('train_sid').to_pylist()
        # VT's actual source explicitly applies notna() and >=0 before its SID
        # join. Preserve that legitimate unmapped state rather than mistaking a
        # nullable Arrow integer's NumPy float representation for bad IDs.
        for sid in pool_sid:
            if sid is None or (isinstance(sid, float) and math.isnan(sid)):
                pool_null_rows += 1
                continue
            if (isinstance(sid, bool) or not isinstance(sid, (int, float)) or
                    not math.isfinite(sid) or int(sid) != sid or not -1 <= sid < count):
                raise ValueError('Candidate-pool train_sid escapes the original structure array')
        pool_rows = len(pool_sid)

    cached = None
    if spec_meta_path is not None:
        cached = pq.read_table(spec_meta_path, columns=['sid']).column('sid').to_numpy()
        if cached.dtype.kind not in 'iu' or ((cached < 0) | (cached >= count)).any():
            raise ValueError('Cache contains an unknown or out-of-range SID; -1 must never index the last structure')
    offset = denied_rows = 0
    active_sids = set()
    for batch in pq.ParquetFile(reference_train_path).iter_batches(columns=['inchikey14'], batch_size=65536):
        keys = batch.column('inchikey14').to_pylist()
        mapped = np.asarray([key_to_sid.get(key, -1) for key in keys], dtype=np.int64)
        if (mapped < 0).any():
            raise ValueError('A filtered raw reference key is absent from the original structure map')
        if cached is not None and not np.array_equal(cached[offset:offset+len(mapped)], mapped):
            raise ValueError('Cache SID sequence differs from the original raw-key lookup')
        active_sids.update(mapped.tolist())
        if context is not None:
            denied_rows += sum(raw_keys[sid] in context.denied_keys or
                               scorer_keys[sid] in context.denied_keys for sid in mapped)
        offset += len(mapped)
    extra = np.asarray(list(expected_extra_sids))
    if extra.size:
        if extra.ndim != 1 or extra.dtype.kind not in 'iu' or ((extra < 0) | (extra >= count)).any():
            raise ValueError('Extension SID sequence is invalid')
        active_sids.update(extra.tolist())
        if context is not None:
            denied_rows += sum(raw_keys[sid] in context.denied_keys or
                               scorer_keys[sid] in context.denied_keys for sid in extra)
    else:
        extra = np.empty(0, dtype=np.int64)
    if cached is not None and (len(cached) != offset + len(extra) or
                               not np.array_equal(cached[offset:], extra)):
        raise ValueError('Extended cache does not equal filtered base references followed by the audited extension')
    if denied_rows:
        raise ValueError('Active reference SIDs still resolve to denied identities')
    bound = {str(reference_train_path): _sha(reference_train_path), str(structs_path): _sha(structs_path)}
    if spec_meta_path is not None:
        bound[str(Path(spec_meta_path))] = _sha(spec_meta_path)
    return {
        'format': 'stage6b-original-sid-reference-alignment-v1', 'verified': True,
        'base_reference_rows': offset, 'extension_reference_rows': len(extra),
        'cache_reference_rows': None if cached is None else len(cached),
        'original_structure_rows': count, 'active_structure_rows': len(active_sids),
        'original_fingerprint_rows': fp_rows, 'candidate_pool_rows': pool_rows,
        'candidate_pool_unmapped_null_rows': pool_null_rows,
        'original_structure_and_pool_tables_reindexed': False,
        'cache_sid_sequence_matches_original_key_map': cached is not None,
        'remaining_denied_ref_rows': 0 if context is not None else None,
        'denial_check': 'original_structs_scorer_key_and_raw_key' if context is not None else 'not_performed',
        'all_structure_smiles_recanonicalized': False,
        'files_sha256': bound,
        'full_fingerprint_bytes_rehashed_here': False,
        'scope': 'reference identity/row alignment only; historical weight exposure unchanged',
        **_context_fields(context),
    }


def filter_reference_records(records, *, context, smiles_index=7):
    """Filter fully assembled external references without changing array indices.

    Original tuples and ordering are retained; their mz/intensity views continue
    to point at the corresponding original rows. Invalid identities are removed
    rather than treated as proven eligible references.
    """
    kept, removed, invalid = [], 0, 0
    digest = hashlib.sha256()
    for position, row in enumerate(records):
        key = context.identity(row[smiles_index])
        if not key:
            invalid += 1
        elif key in context.denied_keys:
            removed += 1
        else:
            kept.append(row)
            digest.update(f'{position}:{key}\n'.encode())
    return kept, {
        'format': 'stage6b-external-reference-identity-mask-v1', 'verified': True,
        'input_reference_rows': len(records), 'retained_reference_rows': len(kept),
        'removed_denied_ref_rows': removed, 'removed_invalid_identity_rows': invalid,
        'remaining_denied_ref_rows': 0, 'order_and_original_array_indices_preserved': True,
        'retained_position_identity_sha256': digest.hexdigest(), **_context_fields(context),
    }


def filter_external_extension(extra_meta, extra_mz, extra_it, extra_keys, *, context,
                              sid_to_smiles=None):
    """Apply one synchronized mask AFTER original 751/469/integrity checks.

    extra_keys are the pinned source's original declared scorer keys. When an
    original SID-to-SMILES map is supplied, canonical identity is recomputed for
    that small extension as well; either alias being denied removes the row.
    """
    count = len(extra_meta)
    if not all(len(values) == count for values in (extra_mz, extra_it, extra_keys)):
        raise ValueError('External extension metadata, peaks and keys are not aligned')
    meta, mz, intensity, keys = [], [], [], []
    removed = invalid = different = 0
    digest = hashlib.sha256()
    for position, (row, peaks, values, source_key) in enumerate(zip(extra_meta, extra_mz, extra_it, extra_keys)):
        canonical = source_key
        if sid_to_smiles is not None:
            sid = row['sid']
            if sid not in sid_to_smiles:
                raise ValueError('Extension SID is absent from the original structure-to-SMILES map')
            canonical = context.identity(sid_to_smiles[sid])
            different += bool(canonical and canonical != source_key)
        if not source_key or not canonical:
            invalid += 1
        elif source_key in context.denied_keys or canonical in context.denied_keys:
            removed += 1
        else:
            meta.append(row); mz.append(peaks); intensity.append(values); keys.append(source_key)
            digest.update(f'{position}:{source_key}:{canonical}\n'.encode())
    report = {
        'format': 'stage6b-external-extension-identity-mask-v1', 'verified': True,
        'input_reference_rows': count, 'input_unique_source_keys': len(set(extra_keys)),
        'retained_reference_rows': len(meta), 'retained_unique_source_keys': len(set(keys)),
        'removed_denied_ref_rows': removed, 'removed_invalid_identity_rows': invalid,
        'source_vs_canonical_key_differences': different, 'remaining_denied_ref_rows': 0,
        'extension_smiles_canonicalized': sid_to_smiles is not None,
        'all_extension_arrays_filtered_together': True,
        'retained_position_identity_sha256': digest.hexdigest(), **_context_fields(context),
    }
    return meta, mz, intensity, set(keys), report


def record_event(event, audit, *, path=None):
    """Append one actual helper execution's aggregate receipt, never row data."""
    import fcntl
    if event not in EVENTS or not isinstance(audit, dict):
        raise ValueError('A reviewed reference-audit event and aggregate dictionary are required')
    context = load_context_from_env()
    def aggregate(value):
        if value is None or isinstance(value, (bool, int)):
            return True
        if isinstance(value, float):
            return math.isfinite(value)
        if isinstance(value, str):
            return len(value) <= 1024 and '\n' not in value
        if isinstance(value, dict):
            return all(isinstance(key, str) and key not in {'keys', 'truth_key', 'smiles', 'records', 'denied_keys'}
                       and aggregate(item) for key, item in value.items())
        return False
    if not aggregate(audit):
        raise ValueError('Reference events accept aggregate scalars/dictionaries only')
    target = Path(path or os.environ.get('S6B_REFERENCE_EVENTS') or
                  Path(os.environ['S6B_REFERENCE_DENIALS']).with_name('reference_mask_events.jsonl'))
    payload = json.dumps({'event': event, 'actual': True, 'audit': audit,
                          **_context_fields(context)}, sort_keys=True, allow_nan=False) + '\n'
    fd = os.open(target, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'a') as stream:
        os.fchmod(stream.fileno(), 0o600)
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())
        fcntl.flock(stream, fcntl.LOCK_UN)


def verify_event_closure(events_path, *, required_events=EVENTS, context=None):
    """Verify actual runtime receipts and their current file hashes, or block.

    This is one component of the controller's real-run evidence. A fixture file
    passing this function alone is never an actual Kaggle/scientific result.
    """
    required_events = tuple(required_events)
    if not required_events or not set(required_events) <= set(EVENTS):
        raise ValueError('Only reviewed reference events may define a closure')
    from collections import Counter
    blocked, counts, bindings = [], {event: 0 for event in required_events}, set()
    masked_counts, extension_counts = [], []
    if context is None:
        try:
            context = load_context_from_env()
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, ImportError, SyntaxError):
            blocked.append('current_reference_context_unavailable')
    expected_binding = None if context is None else (context.denials_sha256, context.identity_source_sha256)
    path = Path(events_path)
    try:
        if path.stat().st_size > 32 << 20:
            raise ValueError('Reference event file is unbounded')
        entries = [json.loads(line) for line in path.read_text().splitlines() if line]
    except (OSError, ValueError, TypeError):
        entries = []; blocked.append('event_file_missing_or_invalid')
    for entry in entries:
        if not isinstance(entry, dict):
            blocked.append('nonobject_event_receipt'); continue
        event, audit = entry.get('event'), entry.get('audit')
        if event not in required_events:
            continue
        counts[event] += 1
        if entry.get('actual') is not True or not isinstance(audit, dict):
            blocked.append('actual_aggregate_receipt_required'); continue
        binding = (entry.get('denials_sha256'), entry.get('identity_source_sha256'))
        if not all(isinstance(value, str) and _HASH.fullmatch(value) for value in binding):
            blocked.append('reference_context_binding_missing'); continue
        bindings.add(binding)
        if expected_binding is not None and binding != expected_binding:
            blocked.append('event_context_differs_from_current_prepared_view')
        if event == 'external_delta_original_eligible_verified':
            if not (audit.get('original_integrity_checks_passed') is True and
                    audit.get('original_eligible_rows') == 751 and audit.get('original_eligible_keys') == 469):
                blocked.append('original_external_delta_proof_missing')
        else:
            if (audit.get('verified') is not True or
                    type(audit.get('remaining_denied_ref_rows')) is not int or audit['remaining_denied_ref_rows'] != 0):
                blocked.append('reference_identity_mask_not_verified')
            if (audit.get('denials_sha256'), audit.get('identity_source_sha256')) != binding:
                blocked.append('audit_context_binding_differs_from_event')
        if event in {'base_spec_cache_sid_alignment', 'external_extension_cache_sid_alignment'}:
            if not (audit.get('cache_sid_sequence_matches_original_key_map') is True and
                    audit.get('original_structure_and_pool_tables_reindexed') is False and
                    isinstance(audit.get('files_sha256'), dict) and audit['files_sha256']):
                blocked.append('actual_cache_sid_alignment_missing')
            files = audit.get('files_sha256')
            if not isinstance(files, dict):
                files = {}
            for filename, expected in files.items():
                try:
                    if _sha(filename) != expected:
                        blocked.append('audited_reference_file_sha_changed')
                except (OSError, ValueError, TypeError):
                    blocked.append('audited_reference_file_unavailable')
        if event == 'external_extension_identity_masked' and not (
                audit.get('all_extension_arrays_filtered_together') is True and
                audit.get('extension_smiles_canonicalized') is True):
            blocked.append('extension_canonical_identity_or_array_binding_missing')
        if event == 'external_extension_identity_masked':
            masked_counts.append(audit.get('retained_reference_rows'))
        if event == 'external_extension_cache_sid_alignment':
            extension_counts.append(audit.get('extension_reference_rows'))
        if event == 'apex_extlib_reference_identity_masked' and audit.get('order_and_original_array_indices_preserved') is not True:
            blocked.append('external_array_index_binding_missing')
        if event == 'apex_extlib_reference_identity_masked' and not (
                type(audit.get('input_reference_rows')) is int and audit['input_reference_rows'] > 0):
            blocked.append('external_reference_channel_never_loaded')
    if len(bindings) != 1:
        blocked.append('reference_events_do_not_share_one_context')
    for event, count in counts.items():
        if not count:
            blocked.append('missing_event:' + event)
    if {'external_extension_identity_masked', 'external_extension_cache_sid_alignment'} <= set(required_events):
        if (not all(type(value) is int and value >= 0 for value in masked_counts + extension_counts) or
                Counter(masked_counts) != Counter(extension_counts)):
            blocked.append('extension_mask_rows_do_not_match_materialized_cache')
    return {'format': 'stage6b-reference-mask-runtime-closure-v1',
            'verified': not blocked, 'status': 'REFERENCE_MASK_CLOSURE_VERIFIED' if not blocked else 'BLOCKED_REFERENCE_MASK_CLOSURE',
            'blocked_reasons': sorted(set(blocked)), 'event_counts': counts,
            'files_rehashed_at_closure': True, 'events_sha256': _sha(path) if path.is_file() else None,
            'candidate_policy': 'retain_original_candidates_np_class2_style',
            'np_class3_candidate_removal_verified': False,
            'scientific_execution_proven_by_events_alone': False,
            'historical_checkpoint_exposure_unchanged': True}
