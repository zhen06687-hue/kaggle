"""Tiny local synthetic proof fixtures; no remote, API, real arrays or jobs."""
import importlib.util
import json
from pathlib import Path

import pytest

P = Path(__file__).resolve().parents[1]
TESTS = P / 'tests'
SCRIPTS = P / 'scripts'


def module(name, filename, folder):
    spec = importlib.util.spec_from_file_location(name, folder / filename)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


original_tests = module('_shards_test_fixture_for_audit', 'test_preserve_legacy_stage3_shards_v1.py', TESTS)
v = module('_independent_shards_verifier', 'verify_legacy_shards_preservation_v1.py', SCRIPTS)
env = original_tests.env
m = original_tests.m


@pytest.fixture
def completed(env):
    control = m.control()
    control.mkdir(parents=True)
    observations, _ = m.preflight(worker=True, proc_root=env['proc'])
    result = env['object'].execute()
    m.H.write_exclusive(control / 'intent.json', {
        'phase': m.PHASE, 'helper_sha256': v.PRESERVER_SHA,
        'safety_helper_sha256': v.SAFETY_SHA, 'snapshot_sha256': m.SNAPSHOT_SHA,
        'automatic_retry_or_resume': False})
    m.H.write_exclusive(control / 'status.json', {
        'phase': m.PHASE, 'status': 'SUCCEEDED', 'aliases_replaced_count': m.COUNT,
        'result': result})
    return {**env, 'result': result, 'preflight': observations}


def run():
    return v.audit(m, verifier_source_sha256='f' * 64)


def output():
    return m.ROOT / 'stage5/preflight/small-return-storage' / v.OUTPUT_NAME


def rewrite(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + '\n')


def test_exact_preserver_source_pin():
    assert v.digest(SCRIPTS / 'preserve_legacy_stage3_shards_v1.py') == v.PRESERVER_SHA
    assert v.digest(SCRIPTS / 'preserve_legacy_stage3_vectors_v2.py') == v.SAFETY_SHA


def test_all_alias_stat_journal_and_exact_byte_copies_without_full_payload_scan(completed, monkeypatch):
    before = {str(p): (p.lstat().st_ino, p.lstat().st_mtime_ns, p.lstat().st_ctime_ns)
              for p in m.SOURCE.rglob('*')}
    calls = []
    old = v.digest

    def tracked(path):
        if str(path).endswith('.npy'):
            calls.append(str(path))
        return old(path)

    monkeypatch.setattr(v, 'digest', tracked)
    result = run()
    _, leaves, _ = m.load_snapshot()
    ordered = sorted(leaves, key=lambda r: r['relative'])
    expected = [r['relative'] for r in ordered[:3] + ordered[-3:]]
    assert len(calls) == len(set(calls)) == 6
    assert [p['relative'] for p in result['full_payload_SHA_samples']] == expected
    assert result['all_aliases_stat_inode_and_exact_link_verified'] == 12
    assert result['all_390_payloads_rehashed_here'] is False
    assert result['payload_bytes_read_by_this_audit'] < m.TOTAL
    assert result['source_arrays_aliases_targets_modified_by_audit'] is False
    assert before == {str(p): (p.lstat().st_ino, p.lstat().st_mtime_ns, p.lstat().st_ctime_ns)
                      for p in m.SOURCE.rglob('*')}
    for name in ('all_targets_verified_before_any_alias.json', 'completed_receipt_private.json'):
        assert (output() / name).read_bytes() == (env_target() / name).read_bytes()
    assert json.loads((output() / 'independent_verification_private.json').read_text()) == result
    assert result['disk_free_change_or_bill_stoppage_proven_here'] is False


def env_target():
    return m.PARENT / m.PHASE


def test_wrong_alias_is_refused_before_any_output(completed):
    _, leaves, _ = m.load_snapshot()
    leaves[0]['source'].unlink()
    leaves[0]['source'].symlink_to(env_target() / leaves[1]['relative'])
    with pytest.raises(RuntimeError, match='alias_target_or_physical_identity_changed'):
        run()
    assert not output().exists()


def test_changed_target_stat_is_refused_before_any_output(completed):
    _, leaves, _ = m.load_snapshot()
    (env_target() / leaves[0]['relative']).chmod(0o644)
    with pytest.raises(RuntimeError, match='target_physical_identity_or_stat_changed'):
        run()
    assert not output().exists()


def test_per_leaf_sidecar_cannot_disagree_with_global_original_proof(completed):
    _, leaves, _ = m.load_snapshot()
    path = env_target() / leaves[0]['relative']
    side = path.with_name(path.name + '.verified.json')
    data = json.loads(side.read_text())
    data['sha256'] = '0' * 64
    rewrite(side, data)
    with pytest.raises(RuntimeError, match='per_leaf_durable_proof_differs'):
        run()
    assert not output().exists()


def test_incomplete_journal_cannot_be_replaced_by_success_flag(completed):
    p = m.control() / 'journal.jsonl'
    lines = p.read_text().splitlines()
    p.write_text('\n'.join(lines[:4] + lines[5:]) + '\n')
    with pytest.raises(RuntimeError, match='journal_event_count_invalid'):
        run()
    assert not output().exists()


def test_wrong_order_is_rejected_even_with_every_event(completed):
    p = m.control() / 'journal.jsonl'
    lines = p.read_text().splitlines()
    lines[m.COUNT], lines[m.COUNT + 1] = lines[m.COUNT + 1], lines[m.COUNT]
    p.write_text('\n'.join(lines) + '\n')
    with pytest.raises(RuntimeError, match='journal_order_or_event_invalid'):
        run()
    assert not output().exists()


def test_completed_receipts_must_be_exact_original_bytes(completed):
    p = m.control() / 'completed_receipt_private.json'
    p.write_text(json.dumps(json.loads(p.read_text())))
    with pytest.raises(RuntimeError, match='control_and_target_completed_receipts_differ'):
        run()
    assert not output().exists()


def test_completed_result_does_not_override_running_status(completed):
    p = m.control() / 'status.json'
    status = json.loads(p.read_text())
    status['status'] = 'RUNNING'
    rewrite(p, status)
    with pytest.raises(RuntimeError, match='terminal_worker_status_disagrees'):
        run()
    assert not output().exists()


def test_sample_hash_failure_is_not_suppressed(completed, monkeypatch):
    old = v.digest

    def bad_sample(path):
        if str(path).endswith('.npy'):
            return '0' * 64
        return old(path)

    monkeypatch.setattr(v, 'digest', bad_sample)
    with pytest.raises(RuntimeError, match='sampled_full_array_SHA_or_stat_changed'):
        run()
    assert not output().exists()


def test_refuses_existing_output_without_overwrite(completed):
    run()
    before = {p.name: p.read_bytes() for p in output().iterdir()}
    with pytest.raises(RuntimeError, match='fresh_independent_evidence_output_required'):
        run()
    assert before == {p.name: p.read_bytes() for p in output().iterdir()}


def test_output_parent_symlink_is_rejected_before_writes(completed, tmp_path):
    parent = m.ROOT / 'stage5/preflight/small-return-storage'
    other = tmp_path / 'wrong-return'
    other.mkdir()
    parent.symlink_to(other)
    with pytest.raises(m.H.Rejected, match='symlink_in_approved_physical_path'):
        run()
    assert list(other.iterdir()) == []


def test_symlinked_proof_is_rejected(completed, tmp_path):
    p = env_target() / 'all_targets_verified_before_any_alias.json'
    other = tmp_path / 'proof-copy.json'
    other.write_bytes(p.read_bytes())
    p.unlink()
    p.symlink_to(other)
    with pytest.raises(m.H.Rejected, match='symlink_in_approved_physical_path'):
        run()
    assert not output().exists()


def test_public_actual_summary_keeps_private_identity_evidence_outside_git():
    summary = json.loads((P / 'reports/stage5-20261207/storage_preservation_actual_summary.json').read_text())
    assert summary['preserved_arrays'] == 390
    assert summary['preserved_shard_directories'] == 65
    assert summary['preserved_bytes'] == 13084414215
    assert summary['independent_audit_supervisor_exit_code'] == 0
    assert summary['independent_audit_child_returncode'] == 0
    assert summary['all_390_payloads_rehashed_in_independent_audit'] is False
    assert summary['independent_audit_full_payload_SHA_samples'] == 6
    assert summary['independent_audit_payload_bytes_read'] == 157353216
    assert summary['net_disk_space_release_or_billing_stop_proven'] is False
    assert summary['initial_direct_attempt_transport_succeeded'] is False
    assert summary['initial_direct_timeout_is_reclassified_as_success'] is False
    assert summary['before_supervised_retry_no_active_matching_verifier_assertion_executed'] is True
    assert summary['before_supervised_retry_output_absent_assertion_executed'] is True
    assert summary['independent_proc_snapshot_collected'] is False
    assert summary['private_raw_receipts_paths_and_physical_identifiers_published'] is False
    assert all(isinstance(value, (str, int, bool)) for key, value in summary.items()
               if key != 'evidence_sha256')
    assert all(len(value) == 64 and set(value) <= set('0123456789abcdef')
               for value in summary['evidence_sha256'].values())
    public = json.dumps(summary)
    for forbidden in ('/root/', '/autodl-', '/workspace/', 'https://', 'alias_stat_observations',
                      'absolute_link_target', 'target_fact', 'alias_lstat', 'return_directory'):
        assert forbidden not in public
