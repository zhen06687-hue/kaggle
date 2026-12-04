"""Acquisition-to-catalogue checks on real tiny archives and metadata Parquet."""
import importlib.util
import json
from pathlib import Path
import zipfile

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.retrieval.candidate_db import load_sources, sha256_file


_spec = importlib.util.spec_from_file_location(
    'prepare_stage3_catalog', Path(__file__).resolve().parents[1] / 'scripts/prepare_stage3_catalog.py')
prepare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prepare)


def record(path, **values):
    return {'path': str(path), 'size_bytes': path.stat().st_size, 'sha256': sha256_file(path), **values}


def fixture(tmp_path):
    archive = tmp_path / 'coconut.zip'
    with zipfile.ZipFile(archive, 'w') as stream:
        stream.writestr('../../coconut.csv', 'canonical_smiles,name\nCC(=O)Oc1ccccc1C(=O)O,aspirin\n')
    evidence = tmp_path / 'license.html'
    evidence.write_text('Author-created test snapshot licensed CC0')
    source_url = prepare.AUDITED['coconut']['url']
    evidence_url = 'https://coconut.naturalproducts.net/download'
    acquired = record(archive, source='coconut', status='complete', provenance_url=source_url,
                      license_id='CC0-1.0', license_sidecars=[record(
                          evidence, source='coconut:license', provenance_url=evidence_url, license_id='CC0-1.0')])
    plan = {'sources': [{'name': 'coconut', 'url': source_url, 'sha256': acquired['sha256'],
                          'license_id': 'CC0-1.0', 'license_sidecars': [{'url': evidence_url}]}]}
    acquisition_path, plan_path = tmp_path / 'acquisition.json', tmp_path / 'plan.json'
    acquisition_path.write_text(json.dumps({'sources': [acquired]}))
    plan_path.write_text(json.dumps(plan))
    return acquisition_path, plan_path, archive, evidence


def clean_fixture(tmp_path):
    path = tmp_path / 'clean_train_meta.parquet'
    pq.write_table(pa.table({'normalized_smiles': ['CCO', 'CCO', 'bad', 'CCN', 'CCC'],
                            'is_clean': [True, True, False, None, True]}), path)
    manifest = tmp_path / 'stage1.json'
    manifest.write_text(json.dumps({'dataset_kind': 'official_download', 'files': [{
        'path': '/historical/clean_train_meta.parquet', 'size_bytes': path.stat().st_size,
        'sha256': sha256_file(path)}]}))
    return path, manifest


def test_archive_and_private_clean_inputs_preserve_scope_and_provenance(tmp_path):
    acquisition, plan, archive, _ = fixture(tmp_path)
    clean, stage1 = clean_fixture(tmp_path)
    output = tmp_path / 'inputs'
    result = prepare.prepare_catalog(acquisition, plan, output, clean_meta=clean,
                                     stage1_manifest=stage1, selected=['coconut'])
    assert result['redistribution_scope'] == 'private_competition'
    assert result['public_release_allowed'] is False
    sources = load_sources(output / 'reviewed_sources.json')
    assert [source.name for source in sources] == ['coconut', 'train']
    for source in sources:
        source.validate()
    assert sources[0].snapshot_metadata['acquired_sha256'] == sha256_file(archive)
    assert sources[1].redistribution_scope == 'private_competition'
    assert sources[1].license_id == 'competition-private'
    assert sources[1].snapshot_metadata['clean_spectrum_rows'] == 3
    assert pq.read_table(sources[1].path).column('normalized_smiles').to_pylist() == ['CCC', 'CCO']
    assert (output / 'coconut-reviewed.csv').is_file()
    assert not (tmp_path / 'coconut.csv').exists()
    assert not list(output.glob('*.partial')) and not list(output.glob('*.sqlite'))


def test_public_catalogue_does_not_implicitly_import_official_data(tmp_path):
    acquisition, plan, _, _ = fixture(tmp_path)
    output = tmp_path / 'public'
    result = prepare.prepare_catalog(acquisition, plan, output, selected=['coconut'])
    assert result['redistribution_scope'] == 'public' and result['public_release_allowed'] is True
    assert [source['name'] for source in result['sources']] == ['coconut']


def test_license_evidence_corruption_blocks_reviewed_manifest(tmp_path):
    acquisition, plan, _, evidence = fixture(tmp_path)
    evidence.write_text('tampered')
    output = tmp_path / 'inputs'
    with pytest.raises(ValueError, match='hash/size mismatch'):
        prepare.prepare_catalog(acquisition, plan, output, selected=['coconut'])
    assert not (output / 'reviewed_sources.json').exists()


def test_unverified_or_unpinned_source_does_not_become_reviewed(tmp_path):
    acquisition, plan, _, _ = fixture(tmp_path)
    raw = json.loads(acquisition.read_text())
    raw['sources'][0]['status'] = 'partial'
    acquisition.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match='audited snapshot'):
        prepare.prepare_catalog(acquisition, plan, tmp_path / 'inputs', selected=['coconut'])
    with pytest.raises(ValueError, match='audited source'):
        prepare.prepare_catalog(acquisition, plan, tmp_path / 'inputs', selected=['hmdb'])


def test_train_rows_require_exact_stage1_bytes_and_boolean_clean_column(tmp_path):
    output = tmp_path / 'inputs'
    output.mkdir()
    clean, manifest = clean_fixture(tmp_path)
    expected = json.loads(manifest.read_text())
    pq.write_table(pa.table({'normalized_smiles': ['CCO'], 'is_clean': ['true']}), clean)
    with pytest.raises(ValueError, match='differs'):
        prepare.prepare_clean_train(clean, manifest, output)
    expected['files'][0].update(sha256=sha256_file(clean), size_bytes=clean.stat().st_size)
    manifest.write_text(json.dumps(expected))
    with pytest.raises(ValueError, match='Boolean'):
        prepare.prepare_clean_train(clean, manifest, output)


def test_ambiguous_coconut_archive_is_rejected(tmp_path):
    archive = tmp_path / 'coconut.zip'
    with zipfile.ZipFile(archive, 'w') as stream:
        stream.writestr('one.csv', 'canonical_smiles\nCCO\n')
        stream.writestr('two.csv', 'canonical_smiles\nCCN\n')
    with pytest.raises(ValueError, match='exactly one CSV'):
        prepare.expand_coconut(archive, tmp_path)
