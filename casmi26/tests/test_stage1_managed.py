"""CLI execution ownership: managed compute must leave Git/shutdown to its controller."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import run_stage1 as stage1


def test_managed_cli_runs_directly_without_local_gpu_guard(monkeypatch, tmp_path):
    operation, guard = Mock(return_value={'status': 'managed'}), Mock()
    monkeypatch.setattr(stage1, 'run', operation)
    monkeypatch.setattr(stage1, 'run_guarded', guard)
    monkeypatch.setattr(stage1.sys, 'argv', ['stage1', '--control-plane-managed',
        '--storage-root', str(tmp_path), '--workers', '1'])
    assert stage1.main() == {'status': 'managed'}
    guard.assert_not_called()
    args = operation.call_args.args[0]
    assert args.control_plane_managed
    assert args.storage_root == tmp_path.resolve()
    assert args.raw_dir == (tmp_path / 'raw').resolve()


@pytest.mark.parametrize('conflict', ['--sync-git', '--autodl-shutdown'])
def test_managed_cli_rejects_conflicting_ownership_flags(monkeypatch, conflict):
    operation, guard = Mock(), Mock()
    monkeypatch.setattr(stage1, 'run', operation)
    monkeypatch.setattr(stage1, 'run_guarded', guard)
    monkeypatch.setattr(stage1.sys, 'argv', ['stage1', '--control-plane-managed', conflict])
    with pytest.raises(SystemExit) as error:
        stage1.main()
    assert error.value.code == 2
    operation.assert_not_called()
    guard.assert_not_called()


def test_legacy_cli_preserves_existing_guard_and_explicit_options(monkeypatch, tmp_path):
    operation = Mock(return_value='legacy-result')
    def guard(callback, **kwargs):
        assert kwargs['sync'] and kwargs['autodl_shutdown']
        return callback()
    guarded = Mock(side_effect=guard)
    monkeypatch.setattr(stage1, 'run', operation)
    monkeypatch.setattr(stage1, 'run_guarded', guarded)
    monkeypatch.setattr(stage1.sys, 'argv', ['stage1', '--sync-git', '--autodl-shutdown',
        '--storage-root', str(tmp_path), '--workers', '1'])
    assert stage1.main() == 'legacy-result'
    assert not operation.call_args.args[0].control_plane_managed
    guarded.assert_called_once()


@pytest.mark.parametrize('managed', [False, True])
def test_smoke_git_preflight_belongs_only_to_legacy_mode(monkeypatch, tmp_path, managed):
    # Stop at normalization: exercise real smoke routing without heavy processing.
    raw = tmp_path / 'raw'
    raw.mkdir()
    for name in ('train.parquet', 'test.parquet', 'sample_submission.csv'):
        (raw / name).touch()
    config = tmp_path / 'config.json'
    config.write_text('{}')
    project = tmp_path / 'project'
    args = SimpleNamespace(config=config, smoke_test=True, raw_dir=raw, download=False,
        storage_root=tmp_path / 'storage', run_id='managed-routing', synthetic_fixture=False,
        workers=1, control_plane_managed=managed)
    monkeypatch.setattr(stage1, 'PROJECT', project)
    monkeypatch.setattr(stage1.rdBase, 'rdkitVersion', '2026.03.3')
    monkeypatch.setattr(stage1, 'is_autodl_gpu_host', lambda: True)
    monkeypatch.setattr(stage1, 'inspect_parquet', lambda path: {})
    monkeypatch.setattr(stage1, 'validate_schema', lambda *args: {})
    submission = stage1.pl.DataFrame({'molecule_id': ['id-1'], 'smiles': ['CCO']})
    monkeypatch.setattr(stage1.pl, 'read_csv', lambda path: submission)
    monkeypatch.setattr(stage1.pl, 'read_parquet', lambda *args, **kw: submission.select('molecule_id'))
    subset, sync = Mock(), Mock()
    monkeypatch.setattr(stage1, 'subset_parquet', subset)
    monkeypatch.setattr(stage1, 'sync_git', sync)
    class StopBeforeHeavyWork(Exception):
        pass
    # Access to config happens before the normalizer is called, so supply its key.
    config.write_text('{"normalization_timeout_seconds": 10}')
    monkeypatch.setattr(stage1, 'normalize_unique_molecules', Mock(side_effect=StopBeforeHeavyWork))
    with pytest.raises(StopBeforeHeavyWork):
        stage1.run(args)
    subset.assert_called_once()
    if managed:
        sync.assert_not_called()
    else:
        sync.assert_called_once_with(project.parent, 'Stage 1 smoke preflight', dry_run=True)
