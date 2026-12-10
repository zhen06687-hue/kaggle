"""Seal the reviewed runtime bundle after the actual 30-molecule offline smoke."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import tempfile

MAX_RUNTIME_BYTES = 8_000_000_000
MIN_FREE_BYTES = 40 * 1024**3


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def safe_relative(value):
    if not isinstance(value, str) or not value or '\\' in value:
        raise ValueError('Expected a POSIX archive member name')
    relative = PurePosixPath(value)
    if relative.is_absolute() or str(relative) != value or '..' in relative.parts or '.' in relative.parts:
        raise ValueError('Archive path cannot escape the bundle')
    if any(re.search(r'(?i)(?:credential|kaggle\.json|password|\.env$|\.git$|token)', part) for part in relative.parts):
        raise ValueError('Credential-like files cannot be included')
    return relative


def regular_under(root, relative):
    name = safe_relative(relative)
    path = root
    for part in name.parts:
        path /= part
        if path.is_symlink():
            raise ValueError(f'Use a regular reviewed input file: {relative}')
    if not path.is_file():
        raise FileNotFoundError(relative)
    return path


def atomic_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n', encoding='utf8')


def validate_smoke(project, spec):
    smoke = regular_under(project, spec['smoke_report']['path'])
    expected = spec['smoke_report']['sha256']
    if digest(smoke) != expected:
        raise ValueError('Offline smoke report differs from the reviewed file')
    report = json.loads(smoke.read_text())
    if (report.get('status') != 'READY' or report.get('real_molecules_processed') != 30
            or len(report.get('assertions', {})) != 10 or not all(report['assertions'].values())):
        raise ValueError('Expected 30 real offline molecules passing all submission assertions')
    runtime = spec['runtime_evidence']
    if (runtime.get('network_filter_proven') is not True
            or not 0 < runtime['cuda_peak_bytes'] < 12 * 1024**3
            or not 0 < runtime['ram_peak_bytes'] < 24 * 1024**3
            or not 0 < runtime['t4_400_extrapolated_hours'] <= 4.5):
        raise ValueError('Smoke runtime/memory acceptance criteria have not passed')
    return report


def package(project, spec_path, output):
    project = project.resolve(strict=True)
    spec = json.loads(spec_path.read_text())
    dataset_id = spec['dataset_id']
    if not re.fullmatch('[a-z0-9][a-z0-9-]*/[a-z0-9][a-z0-9-]*clean[a-z0-9-]*', dataset_id):
        raise ValueError('Expected an independent private clean dataset slug')
    smoke = validate_smoke(project, spec)
    if output.exists():
        raise FileExistsError('Choose an independent new dataset staging folder')
    if shutil.disk_usage(output.parent).free < MIN_FREE_BYTES + MAX_RUNTIME_BYTES:
        raise ValueError('Preserve the required 40 GiB after staging the runtime archive')
    rows = {}
    for source in spec['files']:
        relative = str(safe_relative(source['member']))
        if relative == 'runtime_assets.json' or relative in rows:
            raise ValueError('Duplicate or reserved bundle file name')
        file_path = regular_under(project, source['path'])
        actual = digest(file_path)
        if actual != source['sha256'] or not source.get('evidence'):
            raise ValueError(f'Input {relative} needs valid provenance and matching SHA-256')
        rows[relative] = {'path': file_path, 'bytes': file_path.stat().st_size,
                          'sha256': actual, 'evidence': source['evidence']}
    required = {'src/clean_pipeline.py', 'src/prepare_isomers.py', 'src/library_core.py',
                'src/clean_ranker.py', 'config/pipeline.json', 'candidate/candidate_assets_manifest.json',
                'library/manifest.json'}
    if not required <= rows.keys():
        raise ValueError(f'Runtime bundle is incomplete: {sorted(required - rows.keys())}')
    config = json.loads(rows['config/pipeline.json']['path'].read_text())
    if config['pipeline'].get('calibration_status') == 'unvalidated_defaults':
        raise ValueError('Runtime config still uses unvalidated fusion weights')
    if any(path.suffix in {'.pt', '.ckpt'} and 'unknown' in row['evidence'].lower()
           for row in rows.values() for path in [row['path']]):
        raise ValueError('A runtime checkpoint lacks provenance')
    assets_size = sum(row['bytes'] for row in rows.values())
    if assets_size > MAX_RUNTIME_BYTES or len(rows) > 1999:
        raise ValueError('Runtime exceeds its declared bundle size')
    manifest = {'schema': 1, 'dataset_id': dataset_id,
                'files': {name: {key: value for key, value in row.items() if key != 'path'} for name, row in rows.items()},
                'smoke_summary_sha256': spec['smoke_report']['sha256'], 'offline_acceptance': spec['runtime_evidence'],
                'smoke_molecules': smoke['real_molecules_processed'], 'competition_data_private_only': True}
    with tempfile.TemporaryDirectory(prefix='.6c_bundle_', dir=output.parent) as temporary:
        staging = Path(temporary)
        serialized = staging / 'runtime_assets.json'
        atomic_json(serialized, manifest)
        archive = staging / 'casmi26_clean_runtime.tar'
        with tarfile.open(archive, 'w:', format=tarfile.PAX_FORMAT) as stream:
            for name, source in sorted(rows.items()):
                stream.add(source['path'], arcname=name, recursive=False)
            stream.add(serialized, arcname=serialized.name, recursive=False)
        receipt = {'dataset_id': dataset_id, 'archive_sha256': digest(archive), 'archive_bytes': archive.stat().st_size,
                   'runtime_manifest_sha256': digest(serialized), 'file_count': len(rows)}
        atomic_json(staging / 'dataset-metadata.json', {'id': dataset_id, 'title': 'CASMI26 6C clean runtime',
                'licenses': [{'name': 'other'}],
                'description': 'Private competition runtime. See individual source and license receipts in runtime_assets.json.'})
        output.mkdir(exist_ok=False)
        for name in ('casmi26_clean_runtime.tar', 'dataset-metadata.json'):
            (staging / name).replace(output / name)
        atomic_json(output.parent / (output.name + '_seal.json'), receipt)
        print(json.dumps(receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    package(args.project, args.spec, args.output)