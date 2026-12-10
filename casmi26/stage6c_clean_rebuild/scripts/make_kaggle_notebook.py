"""Create a fresh private CASMI26 notebook from an approved runtime bundle receipt."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

BOOT = r'''
import base64
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile
from zipfile import ZipFile

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def exactly_one(paths, title):
    found = list(dict.fromkeys(path.resolve() for path in paths if path.is_file()))
    if len(found) != 1:
        raise RuntimeError(f'Expected exactly one {title} mount, found {len(found)}')
    return found[0]

def replace_paths(value, root):
    if isinstance(value, str) and value.startswith('@BUNDLE@/'):
        relative = PurePosixPath(value.removeprefix('@BUNDLE@/'))
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Malformed bundle-relative configuration path')
        return str(root.joinpath(*relative.parts))
    if isinstance(value, list):
        return [replace_paths(v, root) for v in value]
    if isinstance(value, dict):
        return {k: replace_paths(v, root) for k, v in value.items()}
    return value

def restore_author_archives(mount, package_root, staging, files, missing, extras):
    transport_files = {
        'forward/models/iceberg_msg_all/author-release.zip': 'iceberg-author.b64',
        'forward/models/glacier_msg/author-release.zip': 'glacier-author.b64',
    }
    if not ARCHIVE_TRANSPORT or missing != set(transport_files):
        raise RuntimeError('Unexpected missing runtime asset after Kaggle extraction')
    owner, dataset = ARCHIVE_TRANSPORT.split('/')
    transport_mounts = (mount / 'datasets' / owner / dataset, mount / dataset)
    remaining = set(extras)
    for relative, filename in transport_files.items():
        encoded = exactly_one([location / filename for location in transport_mounts],
                              'private author archive transport')
        receipt = files[relative]
        if encoded.stat().st_size > 2 * receipt['bytes']:
            raise RuntimeError('Unexpected author archive transport size')
        target = staging / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with encoded.open('rb') as source, target.open('xb') as destination:
            base64.decode(source, destination)
        if target.stat().st_size != receipt['bytes'] or digest(target) != receipt['sha256']:
            raise RuntimeError(f'Restored author archive differs from reviewed bytes: {relative}')
        prefix = relative.removesuffix('.zip') + '/'
        with ZipFile(target) as original:
            for entry in original.infolist():
                derived = prefix + entry.filename
                if derived not in remaining:
                    continue
                nested = package_root / derived
                with original.open(entry) as stream:
                    expected_member_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
                if nested.stat().st_size != entry.file_size or digest(nested) != expected_member_sha:
                    raise RuntimeError(f'Auto-extracted author member differs from the original ZIP: {derived}')
                remaining.remove(derived)
    if remaining:
        raise RuntimeError('Unexpected files in the auto-extracted runtime dataset')
    return set(transport_files)


mount = Path('/kaggle/input')
user, dataset = DATASET.split('/')
mounts = (mount / 'datasets' / user / dataset, mount / dataset)
archive_name = 'casmi26_clean_runtime.tar'
manifest_name = 'runtime_assets.json'
work = Path('/kaggle/working')
root = Path(tempfile.mkdtemp(prefix='casmi26_6c_'))
archives = [location / archive_name for location in mounts]
if any(path.is_file() for path in archives):
    archive = exactly_one(archives, 'verified private runtime archive')
    if digest(archive) != ARCHIVE_SHA:
        raise RuntimeError('Kaggle private runtime archive SHA-256 mismatch')
    with tarfile.open(archive, 'r:') as package:
        entries = package.getmembers()
        unique_names = set()
        for item in entries:
            name = PurePosixPath(item.name)
            if name.is_absolute() or '..' in name.parts or not item.isfile() or item.name in unique_names:
                raise ValueError('Unsafe or duplicate runtime archive member')
            unique_names.add(item.name)
        if sum(item.size for item in entries) > 8_000_000_000 or len(entries) > 2000:
            raise RuntimeError('Unexpected runtime bundle size')
        package.extractall(root, members=entries, filter='data')
    package_root = root
    package_layout = 'sealed_archive'
else:
    mounted_manifest = exactly_one([location / manifest_name for location in mounts],
                                   'extracted private runtime manifest')
    package_root = mounted_manifest.parent
    unique_names = set()
    for path in package_root.rglob('*'):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise RuntimeError('An extracted runtime entry is not a regular file or directory')
        if path.is_file():
            unique_names.add(path.relative_to(package_root).as_posix())
    package_layout = 'extracted_by_kaggle'

manifest = package_root / manifest_name
if digest(manifest) != MANIFEST_SHA:
    raise RuntimeError('Runtime manifest SHA-256 mismatch')
bound = json.loads(manifest.read_text())
files = bound['files']
declared = set(files) | {manifest_name}
restored = set()
if declared != unique_names:
    if package_layout != 'extracted_by_kaggle':
        raise RuntimeError('Bundle contains an undeclared or missing asset')
    restored = restore_author_archives(mount, package_root, root, files,
                                       declared - unique_names, unique_names - declared)
if sum(receipt['bytes'] for receipt in files.values()) > 8_000_000_000 or len(unique_names) > 2000:
    raise RuntimeError('Unexpected runtime bundle size')
for relative, receipt in files.items():
    name = PurePosixPath(relative)
    if name.is_absolute() or '..' in name.parts or name.as_posix() != relative:
        raise ValueError('Malformed runtime asset name')
    path = root / relative if relative in restored else package_root / relative
    if path.stat().st_size != receipt['bytes']:
        raise RuntimeError(f'Runtime asset size differs from reviewed release: {relative}')
    if package_root != root and relative not in restored:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        path = target
    if digest(path) != receipt['sha256']:
        raise RuntimeError(f'Runtime asset differs from reviewed release: {relative}')
print(json.dumps({'runtime_bundle_layout': package_layout, 'runtime_manifest_sha256': MANIFEST_SHA,
                  'verified_asset_files': len(files), 'restored_author_archives': len(restored)}))

config = replace_paths(json.loads((root / 'config/pipeline.json').read_text()), root)
try:
    from rdkit import rdBase
    actual_rdkit = rdBase.rdkitVersion
except ImportError:
    actual_rdkit = None
if actual_rdkit != '2026.03.3':
    import packaging.tags
    from packaging.utils import parse_wheel_filename
    supported = set(packaging.tags.sys_tags())
    wheel_mounts = [mount / 'rdkit-2026-3-3-wheel', mount / 'datasets/metric/rdkit-2026-3-3-wheel']
    wheels = []
    for location in wheel_mounts:
        if location.is_dir():
            for path in location.iterdir():
                if path.name.startswith('rdkit-2026.3.3-') and path.suffix == '.whl':
                    if supported.intersection(parse_wheel_filename(path.name)[3]):
                        wheels.append(path)
    wheel = exactly_one(wheels, 'ABI-compatible metric RDKit wheel')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--force-reinstall', str(wheel)], check=True)
    subprocess.run([sys.executable, '-c', 'from rdkit import rdBase; assert rdBase.rdkitVersion == "2026.03.3"'], check=True)

wheel = root / 'wheels' / 'LinSATNet-0.1.3-py3-none-any.whl'
if 'wheels/LinSATNet-0.1.3-py3-none-any.whl' not in bound['files']:
    raise RuntimeError('The official forward runtime needs the verified LinSATNet wheel')
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps',
                '--force-reinstall', str(wheel)], check=True)
subprocess.run([sys.executable, '-c', 'import importlib.metadata as m; import LinSATNet; assert m.version("LinSATNet") == "0.1.3"'], check=True)

import torch
devices = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
if not devices:
    raise RuntimeError('No CUDA device available')
if RESILIENT_RUNNER is None and (len(devices) != 2 or any('T4' not in name for name in devices)):
    raise RuntimeError(f'Expected two T4 GPUs, observed {devices}')
print(json.dumps({'accelerator_devices': devices, 'gpu_count': len(devices)}))

sys.path.insert(0, str(root / 'src'))
if config['pipeline']['stage5_enabled']:
    gain = replace_paths(json.loads((root / 'config/stage5_gain.json').read_text()), root)
    gain_path = work / 'stage5_gain_6c.json'
    gain_path.write_text(json.dumps(gain, sort_keys=True) + '\n')
    config['stage5']['gain_receipt'] = {'path': str(gain_path), 'sha256': digest(gain_path)}
if config['pipeline']['forward_enabled']:
    from verify_forward_assets import verify_assets
    forward = config['forward']
    report = verify_assets(forward['root'], own_source_root=forward['own_source_root'])
    report_path = work / 'forward_gate_6c.json'
    report_path.write_text(json.dumps(report, sort_keys=True) + '\n')
    forward.update({'gate_report': str(report_path), 'expected_gate_sha256': digest(report_path)})
validated_config = work / 'pipeline_6c.json'
validated_config.write_text(json.dumps(config, sort_keys=True) + '\n')
competition_parents = (mount, mount / 'competitions')
competition_roots = {child.resolve() for parent in competition_parents if parent.is_dir()
                     for child in parent.iterdir()
                     if child.is_dir() and child.name.casefold() == COMPETITION.casefold()}
test_files = [child for location in competition_roots for child in location.rglob('test.parquet')
              if child.resolve().is_relative_to(location)]
if not competition_roots:
    inventory = {str(parent): sorted(child.name for child in parent.iterdir())
                 for parent in competition_parents if parent.is_dir()}
    raise RuntimeError(f'Approved competition mount is absent: {inventory}')
test = exactly_one(test_files, 'competition test file')
print(json.dumps({'competition_mount': test.parent.relative_to(mount).as_posix(),
                  'test_file': test.name}))
runtime_environment = {**os.environ, 'OMP_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '1'}
run_flags = ['--test-parquet', str(test), '--config', str(validated_config),
             '--output-dir', str(work / 'run_6c')]
if RESILIENT_RUNNER is None:
    command = [sys.executable, str(root / 'src/clean_pipeline.py'), 'run',
               *run_flags, '--full-hidden-run']
else:
    runner = work / 'run_6c_production_guard.py'
    runner.write_bytes(RESILIENT_RUNNER.encode('utf-8'))
    if digest(runner) != RESILIENT_RUNNER_SHA:
        raise RuntimeError('Production input guard differs from the reviewed source')
    runtime_environment['PYTHONPATH'] = str(root / 'src')
    command = [sys.executable, str(runner), *run_flags]
subprocess.run(command, check=True, env=runtime_environment)
summary = json.loads((work / 'run_6c/run_summary.json').read_text())
if summary.get('status') != 'READY' or len(summary['assertions']) != 10 or not all(summary['assertions'].values()):
    raise RuntimeError('6C full submission checks did not pass')
shutil.copyfile(work / 'run_6c/submission.csv', work / 'submission.csv')
print(json.dumps({k: summary[k] for k in ('real_molecules_processed', 'elapsed_seconds', 'assertions', 'final_sha256')}))
'''.strip()


def write_notebook(output, notebook, dataset, archive_sha, manifest_sha, *,
                   archive_transport=None, resilient_runner=None):
    identity = r'[a-z0-9][a-z0-9-]*/[a-z0-9][a-z0-9-]*'
    if not re.fullmatch(identity, notebook) or not re.fullmatch(identity, dataset):
        raise ValueError('Use full Kaggle owner and resource slugs')
    if 'clean-rebuild' not in notebook.split('/')[1] or '0-531' in notebook:
        raise ValueError('The independent 6C notebook requires its own clean-rebuild slug')
    if archive_transport is not None and (not re.fullmatch(identity, archive_transport)
            or archive_transport.split('/')[0] != dataset.split('/')[0]
            or '6c-author-archives' not in archive_transport.split('/')[1]
            or archive_transport == dataset):
        raise ValueError('The author archive transport requires a separate approved private slug')
    if not all(re.fullmatch('[0-9a-f]{64}', value) for value in (archive_sha, manifest_sha)):
        raise ValueError('Both actual release hashes are required')
    output.mkdir(parents=True, exist_ok=False)
    competition = 'enveda-casmi26-molecule-id-mass-spectra'
    constants = f'DATASET = {dataset!r}\nARCHIVE_SHA = {archive_sha!r}\nMANIFEST_SHA = {manifest_sha!r}\nCOMPETITION = {competition!r}\n'
    constants += f'ARCHIVE_TRANSPORT = {archive_transport!r}\n'
    runner_source = runner_sha = None
    if resilient_runner is not None:
        runner_bytes = Path(resilient_runner).read_bytes()
        runner_source = runner_bytes.decode('utf-8')
        compile(runner_source, 'casmi26_production_input_guard', 'exec')
        runner_sha = hashlib.sha256(runner_bytes).hexdigest()
    constants += f'RESILIENT_RUNNER = {runner_source!r}\nRESILIENT_RUNNER_SHA = {runner_sha!r}\n'
    source = constants + BOOT + '\n'
    compile(source, 'casmi26_clean_bootstrap', 'exec')
    document = {'cells': [{'cell_type': 'markdown', 'id': 'casmi26-6c', 'metadata': {},
                            'source': ['# CASMI26 6C clean rebuild\n', 'Offline inference from the SHA-pinned private runtime bundle.']},
                           {'cell_type': 'code', 'id': 'offline-inference', 'execution_count': None,
                            'metadata': {}, 'outputs': [], 'source': source.splitlines(keepends=True)}],
                'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
                'nbformat': 4, 'nbformat_minor': 5}
    (output / 'casmi26_clean_rebuild.ipynb').write_text(json.dumps(document, indent=2) + '\n', encoding='utf8')
    title = notebook.split("/", 1)[1].replace("-", " ").title()
    metadata = {'id': notebook, 'title': title, 'code_file': 'casmi26_clean_rebuild.ipynb',
                'language': 'python', 'kernel_type': 'notebook', 'is_private': True, 'enable_gpu': True,
                'enable_tpu': False, 'enable_internet': False, 'machine_shape': 'NvidiaTeslaT4',
                'competition_sources': [competition], 'dataset_sources': [dataset, 'metric/rdkit-2026-3-3-wheel'],
                'kernel_sources': [], 'model_sources': []}
    if archive_transport is not None:
        metadata['dataset_sources'].append(archive_transport)
    (output / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--notebook', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--archive-sha', required=True)
    parser.add_argument('--manifest-sha', required=True)
    parser.add_argument('--archive-transport')
    parser.add_argument('--resilient-runner', type=Path)
    arg = parser.parse_args()
    write_notebook(arg.output, arg.notebook, arg.dataset, arg.archive_sha, arg.manifest_sha,
                   archive_transport=arg.archive_transport, resilient_runner=arg.resilient_runner)