"""Public source fixtures only: no data, credentials, network or remote actions."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import pytest

from scripts import prepare_stage3_source as S

PROJECT = Path(__file__).resolve().parents[1]
LOCKS = ('requirements_stage2_lock.txt', 'requirements_stage3_models.txt')
SEEDS = {'numpy', 'polars', 'polars-runtime-32', 'pyarrow', 'rdkit', 'pillow', 'numba', 'llvmlite', 'torch'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def project(tmp_path):
    """Copy small public source/pin files, never the project's artifact tree."""
    root = tmp_path / 'source'
    root.mkdir()
    for tree, suffixes in {'src': {'.py'}, 'scripts': {'.py', '.sh'}, 'configs': {'.json'}}.items():
        for source in sorted((PROJECT / tree).rglob('*')):
            if '__pycache__' in source.parts or not source.is_file() or source.suffix not in suffixes:
                continue
            assert not source.is_symlink()
            target = root / source.relative_to(PROJECT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    names = set(S.REQUIRED_STATIC_FILES) | {p.name for p in PROJECT.glob('requirements*.txt')}
    for name in names:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT / name, target)
    return root


def actual_runtime_pins(project):
    """Independent call to the copied project's real resolver, not a pin parser."""
    code = '''import importlib.util,json,pathlib,sys
root=pathlib.Path(sys.argv[1])
spec=importlib.util.spec_from_file_location("fixture_real_bundle",root/"src/inference/stage3_bundle.py")
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
print(json.dumps(module.runtime_requirements(root)))
'''
    result = subprocess.run([sys.executable, '-I', '-B', '-c', code, str(project)], cwd=project,
        env={'PATH': os.defpath, 'PYTHONDONTWRITEBYTECODE': '1'}, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30, check=True)
    return json.loads(result.stdout)


def outputs(project):
    return project.parent / 'release-source.tar.gz', project.parent / 'release-source.json'


def assert_no_outputs(archive, inventory):
    assert not archive.exists() and not inventory.exists()
    assert not list(archive.parent.glob('.stage3-source-*'))


def test_inventory_hashes_every_file_and_resolves_all_real_runtime_pins(project):
    result = S.collect_release_inventory(project)
    rows = result['files']
    assert result['file_count'] == len(rows) and result['payload_bytes'] == sum(r['size_bytes'] for r in rows)
    assert [r['path'] for r in rows] == sorted({r['path'] for r in rows})
    for row in rows:
        source = project / row['path']
        assert row['size_bytes'] == source.stat().st_size
        assert row['sha256'] == digest(source)
    assert set(LOCKS) <= {r['path'] for r in rows}
    assert result['runtime_seed_requirements'] == actual_runtime_pins(project)
    assert {pin.split('==')[0] for pin in result['runtime_seed_requirements']} == SEEDS
    assert 'rdkit==2026.3.3' in result['runtime_seed_requirements']
    assert result['source_contains_private_data'] is False and result['network_used'] is False


@pytest.mark.parametrize('missing', S.REQUIRED_STATIC_FILES)
def test_each_required_lock_notice_runtime_or_release_script_is_required_before_publish(project, missing):
    (project / missing).unlink()
    archive, inventory = outputs(project)
    with pytest.raises(S.SourceSnapshotError, match='required_source_file_missing'):
        S.prepare_source_archive(project, archive, inventory)
    assert_no_outputs(archive, inventory)


@pytest.mark.parametrize('missing', [
    'src/pipeline/stage3_gpu_scoring.py',
    'src/retrieval/catalog_embeddings.py',
    'src/inference/stage3_deployment_preparation.py',
])
def test_missing_nonstatic_runtime_allowlisted_source_is_rejected(project, missing):
    assert missing not in S.REQUIRED_STATIC_FILES
    (project / missing).unlink()
    archive, inventory = outputs(project)
    with pytest.raises(S.SourceSnapshotError, match='required_source_file_missing'):
        S.prepare_source_archive(project, archive, inventory)
    assert_no_outputs(archive, inventory)


def test_the_snapshots_own_allowlist_is_used_instead_of_the_callers_copy(project):
    bundle = project / 'src/inference/stage3_bundle.py'
    bundle.write_text(bundle.read_text().replace('SOURCE_ALLOWLIST = (\n',
        "SOURCE_ALLOWLIST = (\n    'src/inference/fixture_dynamic_required.py',\n", 1))
    archive, inventory = outputs(project)
    with pytest.raises(S.SourceSnapshotError, match='required_source_file_missing'):
        S.prepare_source_archive(project, archive, inventory)
    assert_no_outputs(archive, inventory)
    (project / 'src/inference/fixture_dynamic_required.py').write_text('VALUE = 1\n')
    result = S.collect_release_inventory(project)
    assert 'src/inference/fixture_dynamic_required.py' in {row['path'] for row in result['files']}


def test_modified_allowlist_cannot_include_an_unrelated_private_report(project):
    target = project / 'reports/private-unrelated.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text('{"fixture": "synthetic public test value"}\n')
    bundle = project / 'src/inference/stage3_bundle.py'
    bundle.write_text(bundle.read_text().replace('SOURCE_ALLOWLIST = (\n',
        "SOURCE_ALLOWLIST = (\n    'reports/private-unrelated.json',\n", 1))
    archive, inventory = outputs(project)
    with pytest.raises(S.SourceSnapshotError, match='source_name_outside_public_contract'):
        S.collect_release_inventory(project)
    assert_no_outputs(archive, inventory)


def test_incomplete_real_pin_closure_is_rejected_even_when_both_locks_exist(project):
    (project / 'requirements_stage3_models.txt').write_text('-r requirements_stage2_lock.txt\n')
    archive, inventory = outputs(project)
    with pytest.raises(S.SourceSnapshotError, match='runtime_requirement_resolution_failed'):
        S.prepare_source_archive(project, archive, inventory)
    assert_no_outputs(archive, inventory)


@pytest.mark.parametrize('kind', ['required_file', 'discovered_file', 'discovered_directory'])
def test_source_symlinks_are_rejected_before_output_creation(project, kind):
    if kind == 'required_file':
        path = project / LOCKS[0]
        original = project / 'original-lock.txt'
        path.rename(original)
        path.symlink_to(original)
    elif kind == 'discovered_file':
        (project / 'scripts/fixture-link.py').symlink_to(project / 'scripts/prepare_stage3_bundle.py')
    else:
        (project / 'src/fixture-linked-directory').symlink_to(project / 'src/data', target_is_directory=True)
    archive, inventory = outputs(project)
    with pytest.raises(S.SourceSnapshotError, match='symlink'):
        S.prepare_source_archive(project, archive, inventory)
    assert_no_outputs(archive, inventory)


@pytest.mark.parametrize('existing', ['archive', 'inventory'])
def test_existing_output_is_preserved_and_no_other_output_is_created(project, existing):
    archive, inventory = outputs(project)
    target = archive if existing == 'archive' else inventory
    target.write_bytes(b'preexisting unrelated sentinel')
    with pytest.raises(S.SourceSnapshotError, match='source_outputs_already_exist'):
        S.prepare_source_archive(project, archive, inventory)
    assert target.read_bytes() == b'preexisting unrelated sentinel'
    assert not (inventory if existing == 'archive' else archive).exists()
    assert not list(archive.parent.glob('.stage3-source-*'))


@pytest.mark.parametrize('inside', ['archive', 'inventory'])
def test_outputs_inside_source_tree_are_rejected_without_partial_files(project, inside):
    archive, inventory = outputs(project)
    if inside == 'archive': archive = project / 'release-source.tar.gz'
    else: inventory = project / 'release-source.json'
    with pytest.raises(S.SourceSnapshotError, match='outside_repository'):
        S.prepare_source_archive(project, archive, inventory)
    assert_no_outputs(archive, inventory)


def test_outputs_elsewhere_in_the_same_git_repository_are_also_rejected(project):
    (project.parent / '.git').mkdir()
    archive, inventory = outputs(project)
    with pytest.raises(S.SourceSnapshotError, match='outside_repository'):
        S.prepare_source_archive(project, archive, inventory)
    assert_no_outputs(archive, inventory)


def test_archive_roundtrip_is_deterministic_and_reexecutes_the_real_pins(project, tmp_path):
    archive, inventory = outputs(project)
    result = S.prepare_source_archive(project, archive, inventory)
    assert result['status'] == 'STAGE3_RELEASE_SOURCE_ARCHIVE_VERIFIED'
    assert result['source_files_verified'] is True and result['roundtrip_runtime_requirements_verified'] is True
    assert result['archive_sha256'] == digest(archive) and result['archive_bytes'] == archive.stat().st_size
    assert json.loads(inventory.read_text()) == result
    assert archive.stat().st_mode & 0o777 == 0o600 and inventory.stat().st_mode & 0o777 == 0o600
    restored = tmp_path / 'restored'; restored.mkdir()
    with tarfile.open(archive, 'r:gz') as source:
        members = source.getmembers()
        assert [m.name for m in members] == [r['path'] for r in result['files']]
        for member, record in zip(members, result['files']):
            assert member.isfile() and member.uid == member.gid == member.mtime == 0
            assert member.uname == member.gname == ''
            raw = source.extractfile(member).read()
            assert len(raw) == record['size_bytes'] and hashlib.sha256(raw).hexdigest() == record['sha256']
            target = restored / member.name
            target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(raw)
    assert actual_runtime_pins(restored) == result['runtime_seed_requirements']
    second = S.prepare_source_archive(project, tmp_path / 'second.tar.gz', tmp_path / 'second.json')
    assert second['archive_sha256'] == result['archive_sha256']
    assert (tmp_path / 'second.tar.gz').read_bytes() == archive.read_bytes()
    assert not list(tmp_path.glob('.stage3-source-*'))


def test_discovery_includes_nested_source_scripts_configs_and_root_requirements_only(project):
    additions = {'src/data/fixture_extra.py': 'VALUE = 1\n', 'scripts/fixture/extra.sh': '#!/bin/sh\nexit 0\n',
        'configs/fixture_extra.json': '{"fixture": true}\n', 'requirements_fixture.txt': 'unused-fixture==1.0\n'}
    for name, content in additions.items():
        path = project / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_text(content)
    excluded = ('src/data/fixture_extra.npy', 'scripts/__pycache__/fixture.pyc', 'reports/unrelated.csv')
    for name in excluded:
        path = project / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b'synthetic non-source fixture')
    names = {row['path'] for row in S.collect_release_inventory(project)['files']}
    assert set(additions) <= names
    assert not set(excluded) & names


def test_runtime_probe_is_isolated_and_does_not_inherit_credentials(project, monkeypatch):
    actual = S.subprocess.run
    seen = []
    monkeypatch.setenv('KAGGLE_API_TOKEN', 'synthetic-unit-test-value')
    def checked(argv, **kwargs):
        assert '-I' in argv and '-B' in argv
        assert set(kwargs['env']) == {'PATH', 'PYTHONDONTWRITEBYTECODE'}
        seen.append(tuple(argv))
        return actual(argv, **kwargs)
    monkeypatch.setattr(S.subprocess, 'run', checked)
    assert S.collect_release_inventory(project)['runtime_seed_requirements']
    assert seen


def test_check_only_reports_inventory_without_publishing_files(project, capsys):
    archive, inventory = outputs(project)
    assert S.main(['--project', str(project), '--check-only']) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['file_count'] > 0 and {pin.split('==')[0] for pin in result['runtime_seed_requirements']} == SEEDS
    assert_no_outputs(archive, inventory)
