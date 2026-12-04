"""Stdlib-only, streaming readiness checks for relocated Stage 3 data.

Acquiring raw archives is not Stage 1 readiness. The GPU-ready status requires
all official/Stage 1 artifacts and a verified, licensed, >=10M-row candidate
index. This checker does not rebuild data, train, or infer completion from a
saved status string. It is safe to run on a small CPU-only remote instance.
"""
from __future__ import annotations

import ast
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import struct

TARGET_CANDIDATES = 10_000_000
RAW_FILES = {'train.parquet', 'test.parquet', 'sample_submission.csv'}
FOLD_FILES = {'candidate_structures.parquet', 'forbidden_candidate_keys.parquet',
              'ground_truth.parquet', 'query_indices.parquet',
              'reference_indices.parquet', 'train_indices.parquet'}
EXPECTED_ARTIFACTS = ({'raw/' + name for name in RAW_FILES}
                      | {'processed/clean_train_meta.parquet', 'processed/unique_molecules.parquet'}
                      | {f'cv_splits/fold_{fold}/{name}' for fold in range(5) for name in FOLD_FILES})
CANDIDATE_FILES = {'masses.npy', 'formula_hashes.npy', 'source_flags.npy',
                   'np_likeness.npy', 'fingerprints.npy', 'keys.npy',
                   'smiles_offsets.npy', 'smiles.utf8', 'structures.parquet'}
CANDIDATE_SOURCE_NAMES = {'train', 'coconut', 'lotus', 'npatlas', 'hmdb',
                          'chebi', 'massspecgym', 'pubchem'}


def sha256_file(path: Path) -> str:
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def _artifact_key(original: str, storage_root: str) -> str:
    path = Path(original)
    if path.name in RAW_FILES:
        return 'raw/' + path.name
    try:
        relative = path.relative_to(Path(storage_root))
    except ValueError as exc:
        raise ValueError('Artifact is outside declared storage root') from exc
    key = relative.as_posix()
    if key not in EXPECTED_ARTIFACTS:
        raise ValueError('Unexpected artifact path in Stage 1 manifest')
    return key


def verify_stage1_artifacts(manifest_path: str | Path, root: str | Path,
                            raw_dir: str | Path | None = None) -> dict:
    root = Path(root)
    raw = Path(raw_dir) if raw_dir is not None else root / 'raw'
    report = {'expected_files': len(EXPECTED_ARTIFACTS), 'manifest_files': 0,
              'verified_files': 0, 'files': [], 'missing': [], 'mismatches': [],
              'errors': [], 'missing_expected_paths': [], 'ready': False}
    try:
        manifest = json.loads(Path(manifest_path).read_text())
        if not isinstance(manifest, dict):
            raise ValueError('Stage 1 manifest must be an object')
        entries = manifest['files']
        storage_root = manifest['storage_root']
        if manifest.get('dataset_kind') != 'official_download':
            report['errors'].append('Stage 1 manifest is not an official download')
        if not isinstance(entries, list):
            raise ValueError('Manifest files must be a list')
        report['manifest_files'] = len(entries)
        seen = set()
        for entry in entries:
            key = _artifact_key(entry['path'], storage_root)
            if key in seen:
                report['errors'].append('Duplicate artifact: ' + key)
                continue
            seen.add(key)
            expected_hash = entry['sha256']
            if not re.fullmatch('[0-9a-f]{64}', expected_hash):
                raise ValueError('Invalid artifact SHA-256')
            path = raw / Path(key).name if key.startswith('raw/') else root / key
            row = {'artifact': key, 'path': str(path), 'expected_sha256': expected_hash}
            if not path.is_file():
                row['status'] = 'missing'
                report['missing'].append(key)
            else:
                row['actual_sha256'] = sha256_file(path)
                row['actual_size_bytes'] = path.stat().st_size
                if (row['actual_sha256'] != expected_hash
                        or row['actual_size_bytes'] != entry['size_bytes']):
                    row['status'] = 'mismatch'
                    report['mismatches'].append(key)
                else:
                    row['status'] = 'verified'
                    report['verified_files'] += 1
            report['files'].append(row)
        report['missing_expected_paths'] = sorted(EXPECTED_ARTIFACTS - seen)
        report['ready'] = (not any(report[name] for name in
                          ('missing', 'mismatches', 'errors', 'missing_expected_paths'))
                          and report['verified_files'] == len(EXPECTED_ARTIFACTS))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        report['errors'].append(type(exc).__name__ + ': ' + str(exc))
    return report


def _npy_header(path: Path) -> dict:
    """Read and validate only a NumPy header; NumPy itself is not imported."""
    with path.open('rb') as handle:
        if handle.read(6) != b'\x93NUMPY':
            raise ValueError('Invalid NPY magic')
        version = tuple(handle.read(2))
        if version not in {(1, 0), (2, 0), (3, 0)}:
            raise ValueError('Unsupported NPY format version')
        size_bytes = 2 if version == (1, 0) else 4
        raw_length = handle.read(size_bytes)
        if len(raw_length) != size_bytes:
            raise ValueError('Truncated NPY header')
        length = struct.unpack('<H' if size_bytes == 2 else '<I', raw_length)[0]
        if length > 65_536:
            raise ValueError('Unexpectedly large NPY header')
        header = ast.literal_eval(handle.read(length).decode('utf-8' if version == (3, 0) else 'latin1'))
        shape, dtype = header['shape'], header['descr']
        if (not isinstance(shape, tuple) or not all(type(n) is int and n >= 0 for n in shape)
                or header['fortran_order'] is not False
                or not isinstance(dtype, str) or not re.fullmatch('[<|>][fuiS][0-9]+', dtype)):
            raise ValueError('Unsupported candidate NPY header')
        itemsize = int(dtype[2:])
        if itemsize < 1 or path.stat().st_size != handle.tell() + math.prod(shape) * itemsize:
            raise ValueError('Candidate array size does not match header')
        return {'shape': list(shape), 'dtype': dtype, 'data_offset': handle.tell()}


def _check_sorted_masses(path: Path, offset: int) -> None:
    previous = -math.inf
    with path.open('rb') as handle:
        handle.seek(offset)
        while chunk := handle.read(1024 * 1024):
            for (mass,) in struct.iter_unpack('<d', chunk):
                if not math.isfinite(mass) or mass < previous or not 140 <= mass <= 1200:
                    raise ValueError('Candidate masses are unsorted, nonfinite or outside 140..1200Da')
                previous = mass


def _check_smiles_offsets(path: Path, offset: int, total_bytes: int) -> None:
    previous = None
    with path.open('rb') as handle:
        handle.seek(offset)
        while chunk := handle.read(1024 * 1024):
            for (value,) in struct.iter_unpack('<Q', chunk):
                if previous is None:
                    if value != 0:
                        raise ValueError('SMILES offsets must begin at zero')
                elif value <= previous:
                    raise ValueError('SMILES offsets do not describe nonempty structures')
                previous = value
    if previous != total_bytes:
        raise ValueError('SMILES offsets do not match actual UTF8 payload size')


def verify_candidate_database(directory: str | Path, *, target_rows: int = TARGET_CANDIDATES) -> dict:
    directory = Path(directory).resolve()
    report = {'directory': str(directory), 'manifest_present': False,
              'rows': 0, 'target_rows': target_rows, 'ten_million_target_verified': False,
              'verified_files': 0, 'missing': [], 'mismatches': [], 'errors': [],
              'ready': False}
    manifest_path = directory / 'manifest.json'
    if not manifest_path.is_file():
        report['missing'].append('manifest.json')
        return report
    report['manifest_present'] = True
    try:
        manifest = json.loads(manifest_path.read_text())
        if not isinstance(manifest, dict):
            raise ValueError('Candidate manifest must be an object')
        rows = manifest['rows']
        if type(rows) is not int or rows <= 0:
            raise ValueError('Candidate row count must be a positive integer')
        report['rows'] = rows
        if (manifest.get('format_version') != 1 or manifest.get('rdkit_version') != '2026.03.3'
                or manifest.get('mass_range_da') != [140., 1200.]):
            raise ValueError('Candidate format, RDKit or mass policy is incompatible')
        if 'development_record_limit' not in manifest or manifest['development_record_limit'] is not None:
            report['errors'].append('Candidate import used a development record limit')
        if manifest.get('counts', {}).get('unique_molecules') != rows:
            report['errors'].append('Candidate unique-molecule count is inconsistent')
        sources = manifest.get('sources')
        if not isinstance(sources, list) or not sources:
            report['errors'].append('Candidate source provenance is absent')
        else:
            for source in sources:
                if (not isinstance(source, dict)
                        or not all(source.get(field) is True for field in (
                            'license_reviewed', 'training_allowed', 'redistribution_allowed'))
                        or not all(source.get(field) for field in (
                            'review_date', 'license_id', 'license_url', 'provenance_url'))
                        or not all(str(source.get(field, '')).startswith('https://')
                                   for field in ('license_url', 'provenance_url'))):
                    report['errors'].append('Candidate source lacks reviewed license evidence')
                if isinstance(source, dict):
                    if source.get('name') not in CANDIDATE_SOURCE_NAMES:
                        report['errors'].append('Candidate source name is not in the supported provenance registry')
                    scope = source.get('redistribution_scope')
                    if scope not in {'public', 'private_competition'}:
                        report['errors'].append('Candidate source lacks explicit valid redistribution scope')
                    if source.get('name') == 'train' and (
                            scope != 'private_competition' or source.get('license_id') != 'competition-private'):
                        report['errors'].append('Official training structures require private competition terms')
            scopes = {source.get('redistribution_scope') for source in sources if isinstance(source, dict)}
            expected_scope = 'private_competition' if 'private_competition' in scopes else 'public'
            if manifest.get('redistribution_scope') != expected_scope:
                report['errors'].append('Combined candidate redistribution scope contradicts source scopes')
            if manifest.get('public_release_allowed') is not (expected_scope == 'public'):
                report['errors'].append('Candidate public-release permission contradicts source scopes')
            report['redistribution_scope'] = manifest.get('redistribution_scope')
            report['public_release_allowed'] = manifest.get('public_release_allowed')
        files = manifest['files']
        if not isinstance(files, dict):
            raise ValueError('Candidate files must be an object')
        missing_declarations = CANDIDATE_FILES - files.keys()
        if missing_declarations:
            report['errors'].append('Candidate manifest omits: ' + ', '.join(sorted(missing_declarations)))
        for name, expected in files.items():
            path = (directory / name).resolve()
            if path.parent != directory:
                raise ValueError('Candidate file escapes index directory')
            if not path.is_file():
                report['missing'].append(name)
            elif (not re.fullmatch('[0-9a-f]{64}', expected['sha256'])
                  or path.stat().st_size != expected['bytes']
                  or sha256_file(path) != expected['sha256']):
                report['mismatches'].append(name)
            else:
                report['verified_files'] += 1
        if not report['missing'] and not report['mismatches'] and not missing_declarations:
            expected_arrays = {'masses.npy': ([rows], '<f8'),
                               'formula_hashes.npy': ([rows], '<u8'),
                               'source_flags.npy': ([rows], '<u4'),
                               'np_likeness.npy': ([rows], '<f2'),
                               'fingerprints.npy': ([rows, 533], '|u1'),
                               'keys.npy': ([rows], '|S14'),
                               'smiles_offsets.npy': ([rows + 1], '<u8')}
            if manifest.get('embeddings') is not None:
                expected_arrays['embeddings.npy'] = ([rows, 256], '<f2')
                if 'embeddings.npy' not in files:
                    report['errors'].append('Candidate embeddings missing hash declaration')
            for name, (shape, dtype) in expected_arrays.items():
                header = _npy_header(directory / name)
                if header['shape'] != shape or header['dtype'] != dtype:
                    raise ValueError('Candidate array shape/dtype mismatch: ' + name)
                if name == 'masses.npy':
                    _check_sorted_masses(directory / name, header['data_offset'])
                if name == 'smiles_offsets.npy':
                    _check_smiles_offsets(directory / name, header['data_offset'],
                                          (directory / 'smiles.utf8').stat().st_size)
        if rows < target_rows:
            report['errors'].append(f'Candidate rows {rows} do not meet target {target_rows}')
        report['ready'] = not any(report[key] for key in ('missing', 'mismatches', 'errors'))
        report['ten_million_target_verified'] = report['ready'] and rows >= TARGET_CANDIDATES
    except (OSError, ValueError, KeyError, TypeError, SyntaxError, struct.error) as exc:
        report['errors'].append(type(exc).__name__ + ': ' + str(exc))
    return report


def check_stage3_readiness(manifest_path: str | Path, root: str | Path,
                           raw_dir: str | Path | None = None,
                           candidate_dir: str | Path | None = None) -> dict:
    root = Path(root)
    stage1 = verify_stage1_artifacts(manifest_path, root, raw_dir)
    candidates = verify_candidate_database(candidate_dir if candidate_dir is not None else root / 'candidate_db')
    ready = stage1['ready'] and candidates['ready'] and candidates['ten_million_target_verified']
    blockers = []
    if not stage1['ready']:
        blockers.append('Official raw and all 35 Stage 1 artifacts are not hash-verified')
    if not candidates['ready'] or not candidates['ten_million_target_verified']:
        blockers.append('Complete unrestricted >=10M-row compliant candidate database is not verified')
    return {'schema_version': 1, 'checked_at_utc': datetime.now(timezone.utc).isoformat(),
            'status': 'STAGE3_DATA_READY_FOR_GPU' if ready else 'STAGE3_DATA_NOT_READY',
            'stage3_data_ready_for_gpu': ready, 'stage1': stage1,
            'candidate_database': candidates, 'blockers': blockers}
