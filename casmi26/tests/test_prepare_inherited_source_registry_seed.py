"""Local contract fixtures, never production provenance or approval evidence."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest

MODULE = (Path(__file__).resolve().parents[1] / 'scripts' / 'prepare_inherited_source_registry_seed.py')


def module():
    spec = importlib.util.spec_from_file_location('inherited_seed_local_test', MODULE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode())
    return path


def artifact(m, path):
    return {'path': str(path), 'sha256': m.sha(path), 'size_bytes': path.stat().st_size}


def fixture(tmp_path, monkeypatch):
    m = module()
    cache = tmp_path/'cache'
    cache.mkdir()
    raw = b'UNIT_COCONUT_ONLY_NOT_ACTUAL_CHEMISTRY'
    monkeypatch.setattr(m, 'COCONUT_MEMBER_BYTES', len(raw))
    monkeypatch.setattr(m, 'COCONUT_MEMBER_SHA', hashlib.sha256(raw).hexdigest())
    official = write(cache/'official.zip', b'UNIT_COMPETITION_ARCHIVE_NOT_REAL_QUERY_OR_GT')
    source_records = [{**artifact(m, official), 'source': 'official', 'status': 'complete',
        'license_id': 'competition-private', 'provider_checksum_verified': False,
        'provenance_url': 'https://www.kaggle.com/api/v1/competitions/data/download-all/enveda-CASMI26-molecule-id-mass-spectra',
        'license_sidecars': []}]
    for name, (_, filename, license_id) in m.EXPECTED.items():
        path = cache/filename
        if name == 'coconut':
            with zipfile.ZipFile(path, 'w') as z:
                z.writestr(m.COCONUT_MEMBER, raw)
        else:
            write(path, b'UNIT_SOURCE_PAYLOAD_' + name.encode())
        texts = {'coconut': [('download.html', b'Creative Commons CC0 license')],
            'lotus': [('zenodo-7534062.json', {'metadata': {'title': 'frozen LOTUS fixture', 'version': None,
                'doi': '10.5281/zenodo.7534062', 'license': {'id': 'cc-by-4.0'}, 'creators': [{'name': 'Unit Author'}]}})],
            'npatlas': [('zenodo-8144459.json', {'metadata': {'title': 'old NPAtlas fixture', 'version': 'v2024_03',
                'doi': '10.5281/zenodo.8144459', 'license': {'id': 'cc-by-4.0'}, 'creators': [{'name': 'Unit Author'}]}})],
            'chebi': [('LICENSE', b'CC BY 4.0'), ('README', b'ChEBI Release: 257\n2026-11-05\nAttribution 4.0')],
            'massspecgym': [('README.md', b'license: mit\nUnit source card')]}
        evidence = []
        for filename_, data in texts[name]:
            sidecar = write(cache/'provenance'/name/filename_, data)
            evidence.append({**artifact(m, sidecar), 'source': name+':permission', 'license_id': license_id})
        url = {'coconut': 'https://coconut.s3.uni-jena.de/prod/downloads/2026-12/file.zip',
               'lotus': 'https://zenodo.org/api/records/7534062/files/data/content',
               'npatlas': 'https://zenodo.org/api/records/8144459/files/data/content',
               'chebi': 'https://ftp.ebi.ac.uk/pub/databases/chebi/SDF/chebi_lite.sdf.gz',
               'massspecgym': 'https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/resolve/pin/data.tsv'}[name]
        source_records.append({**artifact(m, path), 'source': name, 'status': 'complete', 'license_id': license_id,
            'provider_checksum_verified': False, 'provenance_url': url, 'license_sidecars': evidence})
    acquisition = write(tmp_path/'acquisition.json', {'sources': source_records, 'all_sources_completed': True, 'errors': []})
    monkeypatch.setattr(m, 'ACQUISITION_SHA', m.sha(acquisition))
    catalogue = write(tmp_path/'catalogue.json', {'rows': 4230315, 'sources': [{'name': 'coconut',
        'sha256': m.COCONUT_MEMBER_SHA, 'snapshot_metadata': {'acquired_sha256': m.sha(cache/m.EXPECTED['coconut'][1])}}]})
    monkeypatch.setattr(m, 'CATALOGUE_SHA', m.sha(catalogue))
    hosts = tmp_path/'host'
    host_pins = {}
    for topic in m.HOST_RECEIPTS:
        path = write(hosts/f'topic-{topic}.json', {'topic': {'id': int(topic)}, 'fixture': True})
        host_pins[topic] = m.sha(path)
    monkeypatch.setattr(m, 'HOST_RECEIPTS', host_pins)
    args = SimpleNamespace(acquisition=acquisition, cache_root=cache, catalogue_manifest=catalogue,
        host_root=hosts, output=tmp_path/'seed-output')
    return m, args


def test_source_seed_real_bytes_and_readonly_bridge_are_explicit_not_approval(tmp_path, monkeypatch):
    m, args = fixture(tmp_path, monkeypatch)
    result = m.prepare(args)
    seed = json.loads(Path(result['seed']['path']).read_text())
    assert len(seed['source_registry']) == 6
    assert seed['meta']['actual_inherited_public_payloads_hashed'] == 5
    assert seed['meta']['actual_inherited_license_sidecars_hashed'] == 6
    assert seed['meta']['original_host_receipts_verified'] == 5
    assert not seed['meta']['final_compliance_or_legal_certification']
    assert not seed['meta']['remote_mapping_executed']
    assert not seed['meta']['actual_dev_bundle_considered']
    assert not seed['source_registry']['official_competition']['rules_body_available']
    assert seed['source_registry']['lotus']['source_metadata']['version'] is None
    bridge = json.loads(Path(seed['coconut_readonly_member_identity_bridge']['path']).read_text())
    assert bridge['actual_member']['sha256'] == m.COCONUT_MEMBER_SHA
    assert bridge['inputs']['current_verifier_source_sha256'] == m.sha(MODULE)
    assert not bridge['legacy_pipeline_reexecuted']
    assert not bridge['archive_extracted_or_source_rows_parsed']
    assert not bridge['historical_execution_code_sha_claimed']
    raw = Path(result['seed']['path']).read_text()
    assert 'UNIT_SOURCE_PAYLOAD' not in raw and 'UNIT_COMPETITION_ARCHIVE' not in raw


def test_changed_primary_file_blocks_before_output_creation(tmp_path, monkeypatch):
    m, args = fixture(tmp_path, monkeypatch)
    (args.cache_root/'lotus_v7.tsv.gz').write_bytes(b'changed source')
    with pytest.raises(ValueError, match='actual size differs|actual SHA differs'):
        m.prepare(args)
    assert not args.output.exists()


def test_changed_license_evidence_blocks_before_output_creation(tmp_path, monkeypatch):
    m, args = fixture(tmp_path, monkeypatch)
    (args.cache_root/'provenance/chebi/LICENSE').write_bytes(b'changed license')
    with pytest.raises(ValueError, match='actual size differs|actual SHA differs'):
        m.prepare(args)
    assert not args.output.exists()


def test_source_receipt_cannot_be_relabelled_or_modified(tmp_path, monkeypatch):
    m, args = fixture(tmp_path, monkeypatch)
    doc = json.loads(args.acquisition.read_text())
    doc['sources'][3]['license_id'] = 'CC-BY-NC-4.0'
    write(args.acquisition, doc)
    with pytest.raises(ValueError, match='actual SHA differs'):
        m.prepare(args)
    assert not args.output.exists()


def test_extra_coconut_member_rejected_despite_archive_receipt_refresh_in_fixture(tmp_path, monkeypatch):
    m, args = fixture(tmp_path, monkeypatch)
    path = args.cache_root/'coconut_csv_lite-12-2026.zip'
    with zipfile.ZipFile(path, 'a') as z:
        z.writestr('unexpected.csv', b'cannot silently choose one of two sources')
    acquisition = json.loads(args.acquisition.read_text())
    acquisition['sources'][1].update(artifact(m, path))
    write(args.acquisition, acquisition)
    monkeypatch.setattr(m, 'ACQUISITION_SHA', m.sha(args.acquisition))
    with pytest.raises(ValueError, match='pinned single CSV'):
        m.prepare(args)
    assert not args.output.exists()


def test_absent_official_archive_is_omitted_honestly_not_approved(tmp_path, monkeypatch):
    m, args = fixture(tmp_path, monkeypatch)
    (args.cache_root/'official.zip').unlink()
    result = m.prepare(args)
    seed = json.loads(Path(result['seed']['path']).read_text())
    assert not result['official_source_included']
    assert 'official_competition' not in seed['source_registry']
    assert seed['meta']['official_source_omission_reason'] == 'actual_official_zip_absent'


def test_corrupt_present_official_archive_fails_closed(tmp_path, monkeypatch):
    m, args = fixture(tmp_path, monkeypatch)
    (args.cache_root/'official.zip').write_bytes(b'corrupt official bytes')
    with pytest.raises(ValueError, match='actual size differs|actual SHA differs'):
        m.prepare(args)
    assert not args.output.exists()


def test_missing_host_receipt_keeps_official_root_unapproved(tmp_path, monkeypatch):
    m, args = fixture(tmp_path, monkeypatch)
    (args.host_root/'topic-764288.json').unlink()
    result = m.prepare(args)
    seed = json.loads(Path(result['seed']['path']).read_text())
    assert 'official_competition' not in seed['source_registry']
    assert seed['meta']['missing_original_host_receipts'] == ['764288']
    assert seed['meta']['official_source_omission_reason'] == 'original_host_evidence_incomplete'


def test_existing_seed_never_overwritten(tmp_path, monkeypatch):
    m, args = fixture(tmp_path, monkeypatch)
    result = m.prepare(args)
    before = Path(result['seed']['path']).read_bytes()
    with pytest.raises(FileExistsError):
        m.prepare(args)
    assert Path(result['seed']['path']).read_bytes() == before


def test_mismatched_legacy_catalogue_member_binding_is_rejected(tmp_path, monkeypatch):
    m, args = fixture(tmp_path, monkeypatch)
    d = json.loads(args.catalogue_manifest.read_text())
    d['sources'][0]['sha256'] = '0'*64
    write(args.catalogue_manifest, d)
    monkeypatch.setattr(m, 'CATALOGUE_SHA', m.sha(args.catalogue_manifest))
    with pytest.raises(ValueError, match='catalogue does not bind'):
        m.prepare(args)
    assert not args.output.exists()
