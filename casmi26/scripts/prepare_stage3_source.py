#!/usr/bin/env python3
"""Build and round-trip-verify the complete local Stage3 release source snapshot.

No network, credentials, queue, data acquisition or power operation is used.
Only allowlisted public source trees, root dependency pins, notices, the exact
historical Stage2 aggregate and Stage3 Notebook/template are included. Output
paths are explicit and must be outside the repository. Missing files/symlinks
are rejected before artifact creation. Published outputs are create-only.
"""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import stat
import subprocess
import sys
import tarfile
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
FORMAT = 'casmi26-stage3-source-snapshot-v1'
SOURCE_TREE_SUFFIXES = {'src': frozenset({'.py'}), 'scripts': frozenset({'.py', '.sh'}),
                        'configs': frozenset({'.json'})}
REQUIRED_STATIC_FILES = (
    'LICENSE', 'NOTICE.md', 'pyproject.toml',
    'requirements_stage2_lock.txt', 'requirements_stage3_models.txt',
    'configs/stage2.json', 'reports/stage2-20261204-full/stage2_cv_results.json',
    'notebooks/stage3_offline_submission.ipynb', 'notebooks/kernel-metadata.stage3.json.template',
    'scripts/prepare_stage3_source.py', 'scripts/prepare_stage3_release_inputs.py',
    'scripts/prepare_stage3_bundle.py', 'scripts/run_stage3_offline_guard.py',
    'scripts/archive_stage3_run.py', 'scripts/wait_stage3_asset_return.py',
    'scripts/prepare_stage3_gpu_runtime.py', 'scripts/prepare_stage3_runtime.py',
    'src/inference/stage3_bundle.py', 'src/utils/offline_guard.py',
)
_RUNTIME_PROBE = '''import importlib.util,json,pathlib,sys
root=pathlib.Path(sys.argv[1])
spec=importlib.util.spec_from_file_location("_stage3_source_contract",root/"src/inference/stage3_bundle.py")
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
print(json.dumps(module.runtime_requirements(root),sort_keys=True))
'''


class SourceSnapshotError(RuntimeError):
    """Static category only; no private file contents are included."""


def require(condition, category):
    if not condition:
        raise SourceSnapshotError(category)


def _normalized(path):
    path = Path(path)
    require(path.is_absolute() and '..' not in path.parts, 'absolute_normalized_path_required')
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current /= part
        require(not current.is_symlink(), 'symlink_path_rejected')
    return path


def _regular(path):
    path = _normalized(path)
    require(path.is_file() and stat.S_ISREG(path.stat().st_mode), 'required_source_file_missing')
    return path


def _identity(path):
    value = path.stat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def _sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _safe_name(name):
    p = PurePosixPath(name)
    return bool(name) and not p.is_absolute() and '..' not in p.parts and '\\' not in name and p.as_posix() == name


def _allowed_source_name(name):
    """A changed runtime allowlist cannot silently add data or broad reports."""
    p = PurePosixPath(name)
    if name in REQUIRED_STATIC_FILES:
        return True
    if len(p.parts) == 1 and p.name.startswith('requirements') and p.suffix == '.txt':
        return True
    return (len(p.parts) > 1 and p.parts[0] in SOURCE_TREE_SUFFIXES
        and p.suffix in SOURCE_TREE_SUFFIXES[p.parts[0]]
        and all(not part.startswith('.') and part != '__pycache__' for part in p.parts))


def _runtime_requirements(project):
    """Run the snapshot's real stdlib-only resolver, not a duplicate pin parser."""
    result = subprocess.run([sys.executable, '-I', '-B', '-c', _RUNTIME_PROBE, str(project)],
        cwd=project, env={'PATH': os.defpath, 'PYTHONDONTWRITEBYTECODE': '1'},
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, timeout=30, check=False)
    require(result.returncode == 0, 'runtime_requirement_resolution_failed')
    try:
        requirements = json.loads(result.stdout)
    except (ValueError, TypeError):
        raise SourceSnapshotError('runtime_requirement_output_invalid') from None
    require(isinstance(requirements, list) and requirements and
        all(isinstance(item, str) and '==' in item and '\n' not in item for item in requirements),
        'runtime_requirement_output_invalid')
    return requirements


def _runtime_allowlist(project):
    source = _regular(project / 'src/inference/stage3_bundle.py')
    module = ast.parse(source.read_text())
    entries = [node.value for node in module.body if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == 'SOURCE_ALLOWLIST' for target in node.targets)]
    require(len(entries) == 1, 'runtime_source_allowlist_missing')
    try:
        names = ast.literal_eval(entries[0])
    except (ValueError, TypeError):
        raise SourceSnapshotError('runtime_source_allowlist_not_literal') from None
    require(isinstance(names, (tuple, list)) and names and len(set(names)) == len(names)
        and all(isinstance(name, str) and _safe_name(name) for name in names), 'runtime_source_allowlist_invalid')
    return names


def _tree_files(project, directory, suffixes):
    base = _normalized(project / directory)
    require(base.is_dir(), 'required_source_tree_missing')
    result = set()
    for current, directories, files in os.walk(base, followlinks=False):
        root = Path(current)
        for name in directories + files:
            require(not (root / name).is_symlink(), 'source_tree_symlink_rejected')
        directories[:] = sorted(name for name in directories if name != '__pycache__' and not name.startswith('.'))
        for name in sorted(files):
            if Path(name).suffix in suffixes and not name.startswith('.'):
                result.add((root / name).relative_to(project).as_posix())
    return result


def collect_release_inventory(project):
    project = _normalized(Path(project).absolute())
    require(project.is_dir(), 'project_root_missing')
    names = set(REQUIRED_STATIC_FILES) | set(_runtime_allowlist(project))
    names.update(path.name for path in project.glob('requirements*.txt'))
    for directory, suffixes in SOURCE_TREE_SUFFIXES.items():
        names.update(_tree_files(project, directory, suffixes))
    # Validate the complete file set before importing the resolver or creating
    # an artifact directory. This catches both mandatory lockfile omissions.
    for name in sorted(names):
        require(_safe_name(name), 'source_name_unsafe')
        require(_allowed_source_name(name), 'source_name_outside_public_contract')
        _regular(project / name)
    requirements = _runtime_requirements(project)
    records = []
    for name in sorted(names):
        source = _regular(project / name)
        before = _identity(source)
        content_sha256 = _sha(source)
        require(before == _identity(source), 'source_changed_during_inventory')
        if source.suffix == '.py':
            ast.parse(source.read_text())
        elif source.suffix in ('.json', '.ipynb') or name.endswith('.json.template'):
            json.loads(source.read_text())
        require(before == _identity(source), 'source_changed_during_inventory')
        records.append({'path': name, 'size_bytes': before[2], 'sha256': content_sha256})
    return {'format': FORMAT, 'files': records, 'file_count': len(records),
        'payload_bytes': sum(item['size_bytes'] for item in records),
        'runtime_seed_requirements': requirements,
        'source_allowlist_entries': len(_runtime_allowlist(project)),
        'source_contains_private_data': False, 'network_used': False}


def _output_paths(project, archive_path, inventory_path):
    project = _normalized(Path(project).absolute())
    archive, manifest = (_normalized(Path(value).absolute()) for value in (archive_path, inventory_path))
    repository = project.parent if (project.parent / '.git').exists() else project
    require(archive != manifest and not archive.is_relative_to(repository) and not manifest.is_relative_to(repository),
            'source_outputs_must_be_distinct_and_outside_repository')
    require(archive.name.endswith('.tar.gz') and manifest.suffix == '.json', 'explicit_tar_gz_and_json_outputs_required')
    require(not archive.exists() and not manifest.exists(), 'source_outputs_already_exist')
    return archive, manifest


def _roundtrip_requirements(archive_path, records, expected, *, directory):
    expected_files = {item['path']: item for item in records}
    with tempfile.TemporaryDirectory(prefix='.stage3-source-roundtrip-', dir=directory) as temporary:
        root = Path(temporary)
        with tarfile.open(archive_path, 'r:gz') as archive:
            members = archive.getmembers()
            require(len(members) == len(expected_files) and {item.name for item in members} == set(expected_files),
                    'source_archive_inventory_mismatch')
            for member in members:
                require(member.isfile() and _safe_name(member.name), 'source_archive_member_unsafe')
                record = expected_files[member.name]
                require(member.size == record['size_bytes'], 'source_archive_member_size_mismatch')
                source = archive.extractfile(member)
                require(source is not None, 'source_archive_member_missing')
                content = source.read()
                require(hashlib.sha256(content).hexdigest() == record['sha256'], 'source_archive_member_hash_mismatch')
                destination = root / member.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(content)
        require(_runtime_requirements(root) == expected, 'roundtrip_runtime_requirements_mismatch')


def prepare_source_archive(project, archive_path, inventory_path):
    project = _normalized(Path(project).absolute())
    archive_path, inventory_path = _output_paths(project, archive_path, inventory_path)
    inventory = collect_release_inventory(project)  # Preflight before any output.
    archive_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    inventory_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    archive_fd, temporary_archive = tempfile.mkstemp(prefix='.stage3-source-', suffix='.tar.gz', dir=archive_path.parent)
    inventory_fd, temporary_inventory = tempfile.mkstemp(prefix='.stage3-source-', suffix='.json', dir=inventory_path.parent)
    os.close(inventory_fd)
    published_archive = False
    try:
        os.fchmod(archive_fd, 0o600)
        with os.fdopen(archive_fd, 'wb') as output, gzip.GzipFile(fileobj=output, mode='wb', filename='', mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode='w', format=tarfile.PAX_FORMAT) as archive:
                for record in inventory['files']:
                    source = _regular(project / record['path'])
                    before = _identity(source)
                    content = source.read_bytes()
                    require(len(content) == record['size_bytes'] and hashlib.sha256(content).hexdigest() == record['sha256']
                        and before == _identity(source), 'source_changed_before_archiving')
                    entry = tarfile.TarInfo(record['path'])
                    entry.size = len(content); entry.mode = 0o644; entry.mtime = 0; entry.uid = entry.gid = 0
                    entry.uname = entry.gname = ''
                    archive.addfile(entry, io.BytesIO(content))
        _roundtrip_requirements(temporary_archive, inventory['files'], inventory['runtime_seed_requirements'], directory=archive_path.parent)
        inventory.update(archive_sha256=_sha(Path(temporary_archive)), archive_bytes=Path(temporary_archive).stat().st_size,
            source_files_verified=True, roundtrip_runtime_requirements_verified=True,
            status='STAGE3_RELEASE_SOURCE_ARCHIVE_VERIFIED')
        with open(temporary_inventory, 'w') as output:
            os.chmod(temporary_inventory, 0o600)
            json.dump(inventory, output, sort_keys=True, indent=2, allow_nan=False)
            output.write('\n'); output.flush(); os.fsync(output.fileno())
        # Create-only publication avoids replacing another source snapshot.
        os.link(temporary_archive, archive_path)
        published_archive = True
        os.link(temporary_inventory, inventory_path)
        return inventory
    except BaseException:
        if published_archive and archive_path.exists() and os.path.samefile(archive_path, temporary_archive):
            archive_path.unlink()
        raise
    finally:
        for path in (temporary_archive, temporary_inventory):
            if os.path.exists(path): os.unlink(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=PROJECT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--inventory', type=Path)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    try:
        if args.check_only:
            result = collect_release_inventory(args.project)
        else:
            if args.output is None or args.inventory is None:
                parser.error('--output and --inventory are required unless --check-only is used')
            result = prepare_source_archive(args.project, args.output, args.inventory)
        print(json.dumps({key: result[key] for key in ('format', 'status', 'file_count', 'payload_bytes',
            'archive_sha256', 'archive_bytes', 'runtime_seed_requirements', 'source_files_verified',
            'roundtrip_runtime_requirements_verified') if key in result}, sort_keys=True))
        return 0
    except Exception as error:
        value = {'status': 'SOURCE_ARCHIVE_PREPARATION_FAILED', 'error_class': type(error).__name__}
        if isinstance(error, SourceSnapshotError): value['error_category'] = str(error)
        print(json.dumps(value, sort_keys=True), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
