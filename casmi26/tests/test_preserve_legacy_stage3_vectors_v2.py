"""Tiny temporary-file safety tests; no real assets, remote call or launcher."""
import importlib.util
import json
import os
from pathlib import Path

import pytest

FILE = Path(__file__).resolve().parents[1] / 'scripts/preserve_legacy_stage3_vectors_v2.py'
spec = importlib.util.spec_from_file_location('private_legacy_preservation', FILE)
h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + '\n')


@pytest.fixture
def env(tmp_path, monkeypatch):
    root, target = tmp_path / 'remote', tmp_path / 'mount/private'
    target.parent.mkdir()
    preserver = h.Preserver(root, target, tmp_path / 'proc')
    preserver.proc_root.mkdir()
    monkeypatch.setattr(h, 'OWNER', os.getuid())
    monkeypatch.setattr(h, 'SOURCE_DEV', tmp_path.stat().st_dev)
    monkeypatch.setattr(h, 'TARGET_DEV', tmp_path.stat().st_dev)  # Fixture has one temp filesystem only.
    monkeypatch.setattr(h, 'SIZE', 4096)
    monkeypatch.setattr(h, 'RESERVE', 0)  # Production keeps its independent 512MiB reserve.
    constants, rows = {}, []
    for f in (3, 4):
        a, b = preserver.aliases(f)
        a.parent.mkdir(parents=True); b.parent.mkdir(parents=True)
        a.write_bytes(bytes([f]) * h.SIZE); os.link(a, b)
        constants[f] = {'inode': a.stat().st_ino, 'sha256': h.digest(a)}
        rows.append({'fold': f, 'path': f'fold_{f}/embeddings.npy', 'sha256': constants[f]['sha256']})
    monkeypatch.setattr(h, 'FOLDS', constants)
    body = {'folds': rows}
    for path in preserver.roots:
        write(path / 'fold_embeddings_manifest.json', body)
    monkeypatch.setattr(h, 'MANIFEST_SHA', h.digest(preserver.roots[0] / 'fold_embeddings_manifest.json'))
    for p in (root / 'stage4/fold_embeddings', root / 'stage4/release/bundle-v9/fold_embeddings', root / 'stage5/fold_embeddings'):
        p.mkdir(parents=True, exist_ok=True)
        (p / 'different.npy').write_bytes(b'protected active fixture')
        write(p / 'fold_embeddings_manifest.json', {'folds': [{'path': 'different.npy'}], 'mechanical_fingerprints': {'path': 'different.npy'}})
    write(root / 'stage5/evaluation/stage5-r6-eval-v2/evaluation-spec.json', {'folds': [], 'initialization_checkpoints': []})
    preserver.control.mkdir(parents=True, mode=0o700)
    monkeypatch.setattr(h, 'ROOT', root)
    return preserver


def test_both_full_copies_durable_before_first_alias_and_success(env):
    observed = []
    old_switch = env.switch_alias
    def checked(fold, index, fact, target):
        marker = h.read(env.target / 'both_targets_verified_before_any_alias.json')
        assert marker['status'] == 'BOTH_TARGETS_DURABLY_PRESERVED_NO_SOURCE_ALIAS_CHANGED'
        assert all((env.target / f'fold_{f}/verified_preservation_private.json').is_file() for f in (3, 4))
        observed.append((fold, index))
        return old_switch(fold, index, fact, target)
    env.switch_alias = checked
    manifests = [p.read_bytes() for p in [r / 'fold_embeddings_manifest.json' for r in env.roots]]
    result = env.execute()
    assert result['status'] == 'SUCCEEDED' and observed == [(3, 0), (3, 1), (4, 0), (4, 1)]
    for f in (3, 4):
        assert all(p.is_symlink() and h.digest(p) == h.FOLDS[f]['sha256'] for p in env.aliases(f))
        assert (env.target / f'fold_{f}/embeddings.npy').stat().st_nlink == 1
    assert [p.read_bytes() for p in [r / 'fold_embeddings_manifest.json' for r in env.roots]] == manifests


def test_closed_fd_map_alias_name_and_deleted_name_are_physical_blocks(env):
    source = env.aliases(3)[0].stat(); p = env.proc_root / '123'; (p / 'fd').mkdir(parents=True)
    line = '1000-2000 r--p 00000000 %x:%x %d /other-name (deleted)\n' % (os.major(source.st_dev), os.minor(source.st_dev), source.st_ino)
    (p / 'maps').write_text(line)
    with pytest.raises(h.Rejected, match='active_FD_or_mmap'):
        env.execute()
    assert all(not x.is_symlink() for f in (3, 4) for x in env.aliases(f))
    assert not (env.target / 'both_targets_verified_before_any_alias.json').exists()


def test_source_inode_or_nlink_change_rejected(env):
    third = env.root / 'third-unknown-hardlink'; os.link(env.aliases(3)[0], third)
    with pytest.raises(h.Rejected, match='inode_uid_device_size_or_nlink'):
        env.execute()
    assert all(not x.is_symlink() for f in (3, 4) for x in env.aliases(f))


def test_source_inode_replacement_rejected(env):
    other = env.root / 'replacement'; other.write_bytes(bytes([3]) * h.SIZE)
    os.replace(other, env.aliases(3)[0])
    with pytest.raises(h.Rejected, match='inode_uid_device_size_or_nlink'):
        env.execute()


def test_original_manifest_mismatch_never_changes_alias(env):
    (env.roots[0] / 'fold_embeddings_manifest.json').write_text('{}')
    with pytest.raises(h.Rejected, match='manifest_SHA'):
        env.execute()
    assert all(not x.is_symlink() for f in (3, 4) for x in env.aliases(f))


def test_source_sha_mismatch_never_changes_alias(env):
    env.aliases(3)[0].write_bytes(b'Q' * h.SIZE)
    with pytest.raises(h.Rejected, match='source_full_SHA'):
        env.execute()
    assert all(not x.is_symlink() for f in (3, 4) for x in env.aliases(f))


def test_target_modified_after_durable_proof_blocks_before_any_switch(env):
    old_event = env.event
    def sabotage(**value):
        old_event(**value)
        if value['event'] == 'BOTH_TARGETS_DURABLY_VERIFIED_BEFORE_ANY_ALIAS':
            (env.target / 'fold_3/embeddings.npy').write_bytes(b'X' * h.SIZE)
    env.event = sabotage
    with pytest.raises(h.Rejected, match='preserved_target_changed'):
        env.execute()
    assert all(not x.is_symlink() for f in (3, 4) for x in env.aliases(f))
    assert not (env.control / 'completed_receipt_private.json').exists()


def test_target_fsync_failure_keeps_originals(env, monkeypatch):
    original = h.fsdir
    def fail(path):
        if Path(path) == env.target / 'fold_3' and (Path(path) / 'embeddings.npy').exists():
            raise OSError('fixture unsupported NFS fsync')
        return original(path)
    monkeypatch.setattr(h, 'fsdir', fail)
    with pytest.raises(OSError, match='NFS fsync'):
        env.execute()
    assert (env.target / 'fold_3/embeddings.npy').is_file()
    assert all(not x.is_symlink() for f in (3, 4) for x in env.aliases(f))


def test_failure_after_one_switch_retains_verified_targets_and_one_original(env, monkeypatch):
    original = os.replace
    def fail(source, destination):
        if Path(destination) == env.aliases(3)[1]: raise OSError('fixture second alias failure')
        return original(source, destination)
    monkeypatch.setattr(h.os, 'replace', fail)
    with pytest.raises(OSError, match='second alias'):
        env.execute()
    assert env.aliases(3)[0].is_symlink() and not env.aliases(3)[1].is_symlink()
    assert env.aliases(3)[1].stat().st_nlink == 1
    assert (env.target / 'both_targets_verified_before_any_alias.json').is_file()
    assert (env.target / 'fold_3/alias_0_published_private.json').is_file()
    assert not (env.target / 'completed_receipt_private.json').exists()
    assert all(h.digest(env.target / f'fold_{f}/embeddings.npy') == h.FOLDS[f]['sha256'] for f in (3, 4))


def test_active_protected_inode_rejected(env):
    p = env.root / 'stage5/fold_embeddings/different.npy'
    p.unlink(); os.link(env.aliases(3)[0], p)
    # Simulate an active alias without relying only on link count.
    facts = {f: h.fact(env.aliases(f)[0].stat()) for f in (3, 4)}
    with pytest.raises(h.Rejected, match='current_scientific_input'):
        env.check_protected(facts)


def test_status_readonly_never_creates_unlaunched_directories(tmp_path, monkeypatch):
    monkeypatch.setattr(h, 'ROOT', tmp_path / 'never-created')
    assert h.status()['status'] == 'NOT_LAUNCHED'
    assert not (tmp_path / 'never-created').exists()


def test_run_worker_marks_partial_failure_without_false_success(env, monkeypatch):
    digest = h.digest(FILE)
    write(env.control / 'intent.json', {'phase': h.PHASE, 'helper_sha256': digest})
    original = os.replace
    def fail(source, destination):
        if Path(destination) == env.aliases(3)[1]: raise OSError('fixture second alias failure')
        return original(source, destination)
    monkeypatch.setattr(h.os, 'replace', fail)
    monkeypatch.setattr(h, 'Preserver', lambda: env)
    assert h.run_worker(digest) == 1
    assert h.read(env.control / 'status.json')['status'] == 'FAILED_ROOT_RECONCILIATION_REQUIRED'
    assert env.aliases(3)[0].is_symlink() and not env.aliases(3)[1].is_symlink()
    before = (env.control / 'status.json').read_bytes()
    assert h.run_worker(digest) == 1  # No replay and no change of durable failed state.
    assert (env.control / 'status.json').read_bytes() == before


def test_status_derives_interruption_readonly(env):
    write(env.control / 'intent.json', {'phase': h.PHASE, 'helper_sha256': 'a' * 64, 'helper': '/nonexistent/helper.py'})
    write(env.control / 'status.json', {'phase': h.PHASE, 'status': 'RUNNING', 'pid': 999999999})
    before = (env.control / 'status.json').read_bytes()
    assert h.status()['status'] == 'INTERRUPTED_OR_UNVERIFIED_ROOT_RECONCILIATION_REQUIRED'
    assert (env.control / 'status.json').read_bytes() == before


def test_symlink_mount_entry_is_rejected_but_explicit_canonical_mount_is_safe(env):
    # Reproduce AutoDL's logical mount entry without weakening no_symlinks.
    logical = env.target_parent.parent.parent / 'logical-autodl-fs'
    logical.symlink_to(env.target_parent.parent, target_is_directory=True)
    with pytest.raises(h.Rejected, match='symlink_in_approved_physical_path'):
        h.no_symlinks(logical)
    physical = logical.resolve(strict=True)
    assert physical == env.target_parent.parent
    h.no_symlinks(physical)
    result = env.execute()  # Constructor uses the explicitly verified physical path.
    assert result['status'] == 'SUCCEEDED'
    assert logical.is_symlink()  # Original logical entry remains untouched.
