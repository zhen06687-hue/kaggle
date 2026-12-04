"""A download or edited status string cannot satisfy readiness requirements."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from src.data.stage3_ready import (
    CANDIDATE_FILES, EXPECTED_ARTIFACTS, check_stage3_readiness,
    verify_candidate_database, verify_stage1_artifacts,
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage1_fixture(tmp_path, *, custom_raw=False):
    root = tmp_path / 'remote'
    raw = tmp_path / 'other_raw' if custom_raw else root / 'raw'
    entries = []
    for key in sorted(EXPECTED_ARTIFACTS):
        target = raw / Path(key).name if key.startswith('raw/') else root / key
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(('fixture:' + key).encode())
        historical = ('/old/repo/data/' + Path(key).name if key.startswith('raw/')
                      else '/old/stage1/' + key)
        entries.append({'path': historical, 'sha256': digest(target),
                        'size_bytes': target.stat().st_size})
    manifest = tmp_path / 'stage1_manifest.json'
    manifest.write_text(json.dumps({'storage_root': '/old/stage1',
                                   'dataset_kind': 'official_download', 'files': entries}))
    return root, raw, manifest


def candidate_fixture(tmp_path):
    folder = tmp_path / 'candidate_db'
    folder.mkdir()
    rows = 2
    arrays = {'masses': np.array([180., 200.], dtype='<f8'),
              'formula_hashes': np.zeros(rows, dtype='<u8'),
              'source_flags': np.ones(rows, dtype='<u4'),
              'np_likeness': np.zeros(rows, dtype='<f2'),
              'fingerprints': np.zeros((rows, 533), dtype='u1'),
              'keys': np.array(['ABCDEFGHIJKLMN', 'NOPQRSTUVWXYZA'], dtype='S14'),
              'smiles_offsets': np.array([0, 1, 2], dtype='<u8')}
    for name, value in arrays.items():
        np.save(folder / (name + '.npy'), value)
    (folder / 'smiles.utf8').write_bytes(b'CC')
    (folder / 'structures.parquet').write_bytes(b'PAR1fixture')
    source = dict(name='coconut', license_reviewed=True, training_allowed=True, redistribution_allowed=True,
                  review_date='2026-12-04', license_id='CC0-1.0',
                  redistribution_scope='public',
                  license_url='https://example.org/license', provenance_url='https://example.org/data')
    manifest = {'format_version': 1, 'rdkit_version': '2026.03.3', 'rows': rows,
                'mass_range_da': [140., 1200.], 'development_record_limit': None,
                'counts': {'unique_molecules': rows}, 'sources': [source],
                'redistribution_scope': 'public', 'public_release_allowed': True,
                'embeddings': None,
                'files': {name: {'bytes': (folder / name).stat().st_size,
                                 'sha256': digest(folder / name)} for name in CANDIDATE_FILES}}
    (folder / 'manifest.json').write_text(json.dumps(manifest))
    return folder, manifest


def test_relocated_all_35_artifacts_hash_verified_and_raw_override(tmp_path):
    root, raw, manifest = stage1_fixture(tmp_path, custom_raw=True)
    report = verify_stage1_artifacts(manifest, root, raw)
    assert report['ready']
    assert report['manifest_files'] == report['verified_files'] == report['expected_files'] == 35
    assert not report['missing'] and not report['mismatches']
    assert not verify_stage1_artifacts(manifest, root)['ready']


def test_missing_and_tampered_artifacts_are_reported_separately(tmp_path):
    root, raw, manifest = stage1_fixture(tmp_path)
    (raw / 'train.parquet').unlink()
    (root / 'processed/unique_molecules.parquet').write_bytes(b'tampered')
    report = verify_stage1_artifacts(manifest, root)
    assert not report['ready']
    assert report['missing'] == ['raw/train.parquet']
    assert report['mismatches'] == ['processed/unique_molecules.parquet']
    assert report['verified_files'] == 33


def test_manifest_omission_and_duplicate_do_not_pass(tmp_path):
    root, raw, manifest_path = stage1_fixture(tmp_path)
    manifest = json.loads(manifest_path.read_text())
    omitted = manifest['files'].pop()
    manifest['files'].append(manifest['files'][0])
    manifest_path.write_text(json.dumps(manifest))
    report = verify_stage1_artifacts(manifest_path, root)
    assert not report['ready']
    assert report['errors'] and report['missing_expected_paths']


def test_candidate_files_are_hashed_actual_shapes_checked_and_target_not_forged(tmp_path):
    folder, manifest = candidate_fixture(tmp_path)
    # An intentionally tiny fixture can verify format, but cannot claim10M.
    small = verify_candidate_database(folder, target_rows=2)
    assert small['ready'] and small['verified_files'] == len(CANDIDATE_FILES)
    assert not small['ten_million_target_verified']
    strict = verify_candidate_database(folder)
    assert not strict['ready'] and strict['rows'] == 2
    manifest['rows'] = 10_000_000
    manifest['counts']['unique_molecules'] = 10_000_000
    (folder / 'manifest.json').write_text(json.dumps(manifest))
    forged = verify_candidate_database(folder)
    assert not forged['ready'] and not forged['ten_million_target_verified']
    assert any('shape/dtype' in e for e in forged['errors'])


def test_candidate_corruption_and_development_limit_block_readiness(tmp_path):
    folder, manifest = candidate_fixture(tmp_path)
    manifest['development_record_limit'] = 20
    (folder / 'manifest.json').write_text(json.dumps(manifest))
    (folder / 'fingerprints.npy').write_bytes(b'broken')
    report = verify_candidate_database(folder, target_rows=2)
    assert not report['ready']
    assert report['mismatches'] == ['fingerprints.npy']
    assert any('development' in error for error in report['errors'])


def test_raw_or_stage1_alone_never_uses_gpu_ready_status(tmp_path):
    root, raw, manifest = stage1_fixture(tmp_path)
    (root / 'STATUS.md').write_text('STAGE3_DATA_READY_FOR_GPU')
    report = check_stage3_readiness(manifest, root)
    assert report['stage1']['ready']
    assert not report['stage3_data_ready_for_gpu']
    assert report['status'] == 'STAGE3_DATA_NOT_READY'
    assert report['candidate_database']['missing'] == ['manifest.json']


def test_cli_works_without_site_packages_and_returns_nonready_exit_code(tmp_path):
    root, raw, manifest = stage1_fixture(tmp_path)
    script = Path(__file__).resolve().parents[1] / 'scripts/check_stage3_readiness.py'
    process = subprocess.run([sys.executable, '-S', str(script), '--root', str(root),
                              '--manifest', str(manifest)], capture_output=True, text=True)
    assert process.returncode == 2, process.stderr
    report = json.loads(process.stdout)
    assert report['stage1']['verified_files'] == 35
    assert not report['stage3_data_ready_for_gpu']


def test_self_consistent_hashes_do_not_hide_unsorted_or_broken_index_arrays(tmp_path):
    folder, manifest = candidate_fixture(tmp_path)
    np.save(folder / 'masses.npy', np.array([200., 180.], dtype='<f8'))
    manifest['files']['masses.npy'] = {'bytes': (folder / 'masses.npy').stat().st_size,
                                      'sha256': digest(folder / 'masses.npy')}
    (folder / 'manifest.json').write_text(json.dumps(manifest))
    report = verify_candidate_database(folder, target_rows=2)
    assert not report['ready']
    assert any('unsorted' in e for e in report['errors'])
    np.save(folder / 'masses.npy', np.array([180., 200.], dtype='<f8'))
    manifest['files']['masses.npy']['sha256'] = digest(folder / 'masses.npy')
    np.save(folder / 'smiles_offsets.npy', np.array([0, 1, 500], dtype='<u8'))
    manifest['files']['smiles_offsets.npy']['sha256'] = digest(folder / 'smiles_offsets.npy')
    (folder / 'manifest.json').write_text(json.dumps(manifest))
    report = verify_candidate_database(folder, target_rows=2)
    assert not report['ready']
    assert any('UTF8 payload' in e for e in report['errors'])


def test_private_competition_catalogue_is_usable_but_never_public(tmp_path):
    folder, manifest = candidate_fixture(tmp_path)
    private = {**manifest['sources'][0], 'name': 'train', 'license_id': 'competition-private',
               'redistribution_scope': 'private_competition'}
    manifest['sources'].append(private)
    manifest.update(redistribution_scope='private_competition', public_release_allowed=False)
    (folder / 'manifest.json').write_text(json.dumps(manifest))
    report = verify_candidate_database(folder, target_rows=2)
    assert report['ready'] and report['redistribution_scope'] == 'private_competition'
    assert report['public_release_allowed'] is False
    manifest['public_release_allowed'] = True
    (folder / 'manifest.json').write_text(json.dumps(manifest))
    assert not verify_candidate_database(folder, target_rows=2)['ready']
    manifest.update(public_release_allowed=False, redistribution_scope='public')
    (folder / 'manifest.json').write_text(json.dumps(manifest))
    assert not verify_candidate_database(folder, target_rows=2)['ready']


def test_scope_missing_or_official_train_labeled_public_fails_closed(tmp_path):
    folder, manifest = candidate_fixture(tmp_path)
    manifest['sources'][0]['name'] = 'train'
    (folder / 'manifest.json').write_text(json.dumps(manifest))
    report = verify_candidate_database(folder, target_rows=2)
    assert not report['ready']
    assert any('private competition' in error for error in report['errors'])
    manifest['sources'][0]['name'] = 'coconut'
    del manifest['sources'][0]['redistribution_scope']
    (folder / 'manifest.json').write_text(json.dumps(manifest))
    assert not verify_candidate_database(folder, target_rows=2)['ready']
