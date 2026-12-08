#!/usr/bin/env python3
"""Independent post-preservation audit; never changes an alias or array payload.

Reads the exact approved 390-leaf preservation schema and its completed journal.
All 390 target/alias identities and prior full-SHA evidence are reconciled here;
only the lexicographic first three and last three array payloads are rehashed.
The sole writes are exact-byte small evidence copies and a new audit receipt in
a fresh private small-return subdirectory. No retry, repair, job/API or GPU action.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys

sys.dont_write_bytecode = True
PRESERVER_SHA = '46a70ba02d0419c77412b8fdc841efc3517facefbe5585e61a9342e29529cb69'
SAFETY_SHA = '15f6f1342f9da1ad771f6fbbf75a8cc614fae5b0e8d6d03022030c23e3a3740f'
OUTPUT_NAME = 'legacy-shards-relief-v1-independent-v1'
SMALL_MAX = 4 * 1024**2


def need(value, reason):
    if not value:
        raise RuntimeError(reason)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_pinned(path, expected, name):
    path = Path(path)
    need(not any(p.is_symlink() for p in (path, *path.parents)), 'pinned_source_symlink_refused')
    need(path.is_file() and digest(path) == expected, 'pinned_source_SHA_required')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_small(H, path):
    path = Path(path)
    H.no_symlinks(path)
    before = H.fact(path.stat())
    need(stat.S_ISREG(path.stat().st_mode) and before['uid'] == H.OWNER
         and before['nlink'] == 1 and 0 < before['size_bytes'] < SMALL_MAX,
         'owned_small_regular_evidence_required')
    raw = path.read_bytes()
    need(H.fact(path.stat()) == before, 'small_evidence_changed_while_reading')
    return raw, hashlib.sha256(raw).hexdigest(), before


def read_json(H, path):
    raw, sha, fact = read_small(H, path)
    return json.loads(raw), raw, sha, fact


def disk(path):
    s = os.statvfs(path)
    return {'path': str(path), 'device': Path(path).stat().st_dev,
            'total_bytes': s.f_blocks * s.f_frsize,
            'available_bytes': s.f_bavail * s.f_frsize,
            'free_bytes': s.f_bfree * s.f_frsize}


def check_journal(events, leaves, total):
    """Require the complete original one-shot sequence, with no omitted leaf."""
    expected = [('PREFLIGHT_METADATA_ONLY_PASSED', None)]
    expected += [('LEAF_TARGET_VERIFIED', i) for i in range(len(leaves))]
    expected += [('ALL_TARGETS_DURABLE_BEFORE_FIRST_ALIAS', None)]
    for i in range(len(leaves)):
        expected += [('ALIAS_SWITCH_INTENT', i), ('ALIAS_SWITCH_DURABLY_VERIFIED', i)]
    expected += [('PRESERVATION_COMPLETED', None)]
    need(len(events) == len(expected), 'journal_event_count_invalid')
    for event, (name, index) in zip(events, expected):
        need(event.get('event') == name and isinstance(event.get('utc'), str)
             and bool(event['utc']), 'journal_order_or_event_invalid')
        if index is not None:
            row = leaves[index]
            need(type(event.get('leaf_index')) is int and event['leaf_index'] == index
                 and event.get('relative') == row['relative'], 'journal_leaf_scope_invalid')
            if name == 'LEAF_TARGET_VERIFIED':
                need(event.get('size_bytes') == row['snapshot']['size_bytes'], 'journal_leaf_bytes_invalid')
        elif name in ('ALL_TARGETS_DURABLE_BEFORE_FIRST_ALIAS', 'PRESERVATION_COMPLETED'):
            need(event.get('leaves') == len(leaves) and event.get('unique_bytes') == total,
                 'journal_global_scope_invalid')


def exclusive_raw(H, path, raw):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    H.fsdir(Path(path).parent)
    need(Path(path).read_bytes() == raw, 'new_exact_byte_evidence_copy_failed')


def audit(m, *, verifier_source_sha256):
    """Core accepts the pinned schema module; local tests use tiny fixtures only."""
    H = m.H
    d, leaves, metadata = m.load_snapshot()
    m.metadata_checks(d, metadata)
    target, control = m.PARENT / m.PHASE, m.control()
    H.no_symlinks(target)
    H.no_symlinks(control)
    need(target.stat().st_dev == m.TARGET_DEV and target.stat().st_uid == m.OWNER
         and stat.S_IMODE(target.stat().st_mode) == 0o700, 'private_canonical_target_required')
    H.no_symlinks(m.PARENT)
    need(m.PARENT.stat().st_dev == m.TARGET_DEV, 'canonical_target_mount_changed')
    output_parent = m.ROOT / 'stage5/preflight/small-return-storage'
    output = output_parent / OUTPUT_NAME
    H.no_symlinks(output)
    need(not output.exists(), 'fresh_independent_evidence_output_required')

    complete, complete_raw, complete_sha, _ = read_json(H, control / 'completed_receipt_private.json')
    complete_target, complete_target_raw, _, _ = read_json(H, target / 'completed_receipt_private.json')
    need(complete_target_raw == complete_raw and complete_target == complete,
         'control_and_target_completed_receipts_differ')
    need(complete.get('phase') == m.PHASE and complete.get('status') == 'SUCCEEDED'
         and complete.get('aliases_replaced') == m.COUNT
         and complete.get('unique_preserved_bytes') == m.TOTAL
         and complete.get('source_complete_json_count_unchanged') == m.SHARDS
         and complete.get('snapshot_sha256') == m.SNAPSHOT_SHA
         and complete.get('helper_sha256') == PRESERVER_SHA
         and complete.get('safety_helper_sha256') == SAFETY_SHA,
         'completed_receipt_scope_or_source_invalid')
    for key in ('source_top_metadata_SHA_unchanged', 'all_targets_durable_before_any_alias',
                'all_alias_full_SHA_readbacks_verified',
                'current_models_optimizers_active_caches_science_DAG_GPU_lock_untouched',
                'old_builder_future_resume_requires_regular_leaf_restoration'):
        need(complete.get(key) is True, 'completed_receipt_truth_claim_missing:' + key)
    status, _, status_sha, _ = read_json(H, control / 'status.json')
    need(status.get('phase') == m.PHASE and status.get('status') == 'SUCCEEDED'
         and status.get('aliases_replaced_count') == m.COUNT and status.get('result') == complete,
         'terminal_worker_status_disagrees_with_completed_receipt')
    intent, _, intent_sha, _ = read_json(H, control / 'intent.json')
    need(intent.get('phase') == m.PHASE and intent.get('helper_sha256') == PRESERVER_SHA
         and intent.get('safety_helper_sha256') == SAFETY_SHA
         and intent.get('snapshot_sha256') == m.SNAPSHOT_SHA
         and intent.get('automatic_retry_or_resume') is False, 'original_intent_changed')

    global_proof, global_raw, global_sha, _ = read_json(H, target / 'all_targets_verified_before_any_alias.json')
    need(global_proof.get('phase') == m.PHASE
         and global_proof.get('status') == 'ALL_390_TARGETS_DURABLY_PRESERVED_NO_SOURCE_ALIAS_CHANGED'
         and global_proof.get('snapshot_sha256') == m.SNAPSHOT_SHA
         and global_proof.get('helper_sha256') == PRESERVER_SHA
         and global_proof.get('safety_helper_sha256') == SAFETY_SHA
         and global_proof.get('unique_bytes') == m.TOTAL
         and len(global_proof.get('leaves', [])) == m.COUNT, 'global_proof_scope_invalid')
    preserved_snapshot_raw, preserved_snapshot_sha, _ = read_small(H, target / 'metadata_snapshot_actual.json')
    need(preserved_snapshot_sha == m.SNAPSHOT_SHA and preserved_snapshot_raw == m.SNAPSHOT.read_bytes(),
         'raw_preserved_metadata_snapshot_differs')
    journal_raw, journal_sha, _ = read_small(H, control / 'journal.jsonl')
    events = [json.loads(line) for line in journal_raw.splitlines()]
    check_journal(events, leaves, m.TOTAL)
    pf = events[0].get('result', {})
    need(pf.get('status') == 'PREFLIGHT_METADATA_ONLY_PASSED' and pf.get('phase') == m.PHASE
         and pf.get('snapshot_sha256') == m.SNAPSHOT_SHA and pf.get('helper_sha256') == PRESERVER_SHA
         and pf.get('safety_helper_sha256') == SAFETY_SHA
         and pf.get('source_stat_verified_leaves') == m.COUNT
         and pf.get('complete_json_full_SHA_verified') == m.SHARDS
         and pf.get('source_array_payload_SHA_recomputed') is False
         and pf.get('stat_only_expected_array_bytes') == m.TOTAL, 'journal_original_preflight_invalid')

    need(set(p.name for p in (target / 'shards').iterdir()) == {r['name'] for r in d['shards']},
         'target_shard_directory_set_changed')
    need(set(p.name for p in (m.SOURCE / 'shards').iterdir()) == {r['name'] for r in d['shards']},
         'source_shard_directory_set_changed')
    for shard in d['shards']:
        src_dir, dst_dir = m.SOURCE / 'shards' / shard['name'], target / 'shards' / shard['name']
        H.no_symlinks(src_dir)
        H.no_symlinks(dst_dir)
        need(set(p.name for p in src_dir.iterdir()) == m.LEAVES | {'complete.json'},
             'source_shard_members_changed')
        expected = {name + suffix for name in m.LEAVES for suffix in ('', '.verified.json', '.alias_published.json')}
        need(set(p.name for p in dst_dir.iterdir()) == expected, 'target_shard_members_changed')

    target_inodes, alias_facts = set(), []
    for row, proof in zip(leaves, global_proof['leaves']):
        relative = row['relative']
        need(proof.get('phase') == m.PHASE and proof.get('relative') == relative
             and proof.get('status') == 'TARGET_DURABLY_PRESERVED_SOURCE_UNCHANGED'
             and proof.get('sha256') == row['sha256'] and proof.get('snapshot_sha256') == m.SNAPSHOT_SHA
             and proof.get('safety_helper_sha256') == SAFETY_SHA
             and proof.get('target_file_and_directory_fsync_passed') is True
             and proof.get('full_source_stream_target_SHA_verified') is True,
             'leaf_original_durable_proof_invalid')
        original = proof['source_fact']
        need(original.get('mode') == m.SOURCE_MODE
             and all(original.get(k) == row['snapshot'][k] for k in
                     ('device', 'inode', 'size_bytes', 'uid', 'nlink', 'mtime_ns', 'ctime_ns')),
             'original_leaf_physical_binding_changed')
        dst, src = target / relative, row['source']
        H.no_symlinks(dst)
        tf = H.fact(dst.stat())
        need(stat.S_ISREG(dst.stat().st_mode) and tf == proof['target_fact']
             and tf['device'] == m.TARGET_DEV and tf['uid'] == m.OWNER and tf['nlink'] == 1
             and tf['mode'] == 0o600 and tf['size_bytes'] == row['snapshot']['size_bytes'],
             'target_physical_identity_or_stat_changed')
        key = (tf['device'], tf['inode'])
        need(key not in target_inodes, 'duplicate_target_physical_identity')
        target_inodes.add(key)
        H.no_symlinks(src.parent)
        ls = src.lstat()
        need(stat.S_ISLNK(ls.st_mode) and ls.st_uid == m.OWNER and ls.st_nlink == 1
             and os.readlink(src) == str(dst) and src.resolve(strict=True) == dst
             and H.fact(src.stat()) == tf, 'alias_target_or_physical_identity_changed')
        side, _, _, _ = read_json(H, dst.with_name(dst.name + '.verified.json'))
        need(side == proof, 'per_leaf_durable_proof_differs_from_global_proof')
        alias_side, _, _, _ = read_json(H, dst.with_name(dst.name + '.alias_published.json'))
        need(alias_side == {'phase': m.PHASE, 'relative': relative, 'sha256': row['sha256'],
                          'full_alias_readback_verified': True,
                          'source_replaced_with_recoverable_symlink': True}, 'alias_publication_sidecar_changed')
        alias_facts.append({'relative': relative, 'target_fact': tf,
                            'alias_lstat': H.fact(ls), 'absolute_link_target': str(dst)})

    ordered = sorted(leaves, key=lambda r: r['relative'])
    need(len(ordered) >= 6, 'six_distinct_array_sample_leaves_required')
    samples = ordered[:3] + ordered[-3:]
    sample_proofs = []
    for row in samples:
        path = target / row['relative']
        before = H.fact(path.stat())
        actual = digest(path)
        need(actual == row['sha256'] and H.fact(path.stat()) == before,
             'sampled_full_array_SHA_or_stat_changed')
        sample_proofs.append({'relative': row['relative'], 'sha256': actual,
                              'size_bytes': before['size_bytes'], 'full_payload_read': True})

    # Reconcile identities and original small metadata once more after sampled I/O.
    for row, observed in zip(leaves, alias_facts):
        dst = target / row['relative']
        need(H.fact(dst.stat()) == observed['target_fact']
             and H.fact(row['source'].lstat()) == observed['alias_lstat']
             and os.readlink(row['source']) == observed['absolute_link_target']
             and H.fact(row['source'].stat()) == observed['target_fact'], 'alias_or_target_changed_during_audit')
    m.metadata_checks(d, metadata)
    need((control / 'journal.jsonl').read_bytes() == journal_raw
         and (control / 'completed_receipt_private.json').read_bytes() == complete_raw
         and (target / 'all_targets_verified_before_any_alias.json').read_bytes() == global_raw,
         'original_durable_evidence_changed_during_audit')
    result = {'format': 'casmi26-legacy-shards-independent-audit-v1',
              'status': 'ACTUAL_ALIAS_STAT_JOURNAL_AND_SIX_PAYLOAD_SHA_VERIFIED',
              'phase': m.PHASE, 'verifier_source_sha256': verifier_source_sha256,
              'original_preserver_source_sha256': PRESERVER_SHA, 'safety_source_sha256': SAFETY_SHA,
              'snapshot_sha256': m.SNAPSHOT_SHA, 'original_completed_receipt_sha256': complete_sha,
              'original_global_proof_sha256': global_sha, 'original_journal_sha256': journal_sha,
              'original_intent_sha256': intent_sha, 'original_terminal_status_sha256': status_sha,
              'all_aliases_stat_inode_and_exact_link_verified': len(leaves),
              'all_target_inodes_unique': len(target_inodes), 'all_original_per_leaf_proofs_reconciled': len(leaves),
              'prior_full_390_payload_SHA_evidence_reconciled': True,
              'all_390_payloads_rehashed_here': False, 'sample_selection': 'lexicographic_first_three_and_last_three',
              'full_payload_SHA_samples': sample_proofs,
              'payload_bytes_read_by_this_audit': sum(p['size_bytes'] for p in sample_proofs),
              'preserved_total_bytes': m.TOTAL, 'original_journal_order_and_all_leaf_events_verified': True,
              'source_original_small_metadata_SHA_and_complete_identity_reverified': True,
              'source_arrays_aliases_targets_modified_by_audit': False,
              'scientific_models_optimizers_active_caches_or_GPU_jobs_touched': False,
              'disk_observation': [disk(m.ROOT), disk(m.PARENT)],
              'disk_free_change_or_bill_stoppage_proven_here': False,
              'verified_at_utc': H.utc(), 'alias_stat_observations': alias_facts,
              'return_directory': str(output),
              'raw_evidence_copies': {
                  'all_targets_verified_before_any_alias.json': global_sha,
                  'completed_receipt_private.json': complete_sha}}
    # Audit completed before any copy. New output only: no overwrite or cleanup.
    if not output_parent.exists():
        H.private_dir(output_parent, new=True)
    else:
        H.private_dir(output_parent)
    H.private_dir(output, new=True)
    exclusive_raw(H, output / 'all_targets_verified_before_any_alias.json', global_raw)
    exclusive_raw(H, output / 'completed_receipt_private.json', complete_raw)
    H.write_exclusive(output / 'independent_verification_private.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preservation-helper', type=Path, required=True)
    parser.add_argument('--safety-helper', type=Path, required=True)
    parser.add_argument('--expected-self-sha256', required=True)
    args = parser.parse_args(argv)
    os.umask(0o077)
    need(digest(__file__) == args.expected_self_sha256, 'executing_verifier_SHA_changed')
    m = load_pinned(args.preservation_helper, PRESERVER_SHA, '_audit_pinned_shards_schema')
    need(m.SAFETY_SHA == SAFETY_SHA, 'safety_source_pin_disagrees')
    m.H = m.safety(args.safety_helper)
    result = audit(m, verifier_source_sha256=args.expected_self_sha256)
    # Compact terminal summary; full private identity proof is in the new file.
    print(json.dumps({k: v for k, v in result.items() if k not in
                      ('alias_stat_observations', 'full_payload_SHA_samples')}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
