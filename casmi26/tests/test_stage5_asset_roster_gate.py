"""Evidence-closure unit fixtures; these do not produce production approval."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def module():
    path = Path(__file__).parents[1] / 'scripts/audit_stage5_asset_roster.py'
    spec = importlib.util.spec_from_file_location('stage5_asset_roster_gate_tested', path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def file(tmp_path, name, value):
    path = tmp_path / name
    data = value if isinstance(value, bytes) else json.dumps(value).encode()
    path.write_bytes(data)
    return {'path': str(path), 'sha256': hashlib.sha256(data).hexdigest(), 'size_bytes': len(data)}


def fixture(tmp_path):
    m = module()
    raw_sha = 'a' * 64
    source = file(tmp_path, 'source.py', b'# This explicit NIST prohibition is documentation, not a data asset.\n')
    data = file(tmp_path, 'derived.bin', b'UNIT_FIXTURE_NOT_MODEL_OR_REAL_SCIENCE')
    license_ = file(tmp_path, 'license.txt', b'unit fixture source permission evidence')
    acquisition = file(tmp_path, 'acquired.json', {'payload': raw_sha})
    inventory = file(tmp_path, 'inventory.json', {'members': [{'path': 'source.py', 'sha256': source['sha256']}]})
    produced = file(tmp_path, 'produced.json', {'output': data['sha256'], 'inputs': {'data': raw_sha, 'code': source['sha256']}})
    rows = {name: {'path': name, 'role': role, 'size_bytes': info['size_bytes'], 'sha256': info['sha256']}
            for name, role, info in [('source.py', 'source', source), ('derived.bin', 'catalog', data)]}
    locations = {'source.py': Path(source['path']), 'derived.bin': Path(data['path'])}
    review = {'source_registry': {'pubchem': {'family': 'pubchem_pmid_counts',
        'primary_url': 'https://ftp.ncbi.nlm.nih.gov/pubchem/Extras/CID-PMID.gz',
        'sha256': raw_sha, 'receipt': acquisition, 'receipt_payload_sha_pointer': '/payload',
        'permission_basis': 'permissive_source_license', 'license_evidence': [license_]}},
        'nodes': [
            {'id': 'data', 'kind': 'reviewed_primary', 'source_id': 'pubchem', 'sha256': raw_sha},
            {'id': 'code', 'kind': 'authored_inventory_member', 'author': 'project_authored',
             'sha256': source['sha256'], 'inventory': inventory, 'member_sha_pointer': '/members/0/sha256',
             'member_path': 'source.py', 'member_path_pointer': '/members/0/path'},
            {'id': 'derived', 'kind': 'self_produced', 'sha256': data['sha256'],
             'receipt': produced, 'output_sha_pointer': '/output', 'parents': [
                 {'id': 'data', 'category': 'data', 'input_sha_pointer': '/inputs/data'},
                 {'id': 'code', 'category': 'code', 'input_sha_pointer': '/inputs/code'}]}],
        'assets': [{**rows['source.py'], 'node': 'code'}, {**rows['derived.bin'], 'node': 'derived'}]}
    return m, review, rows, locations


def test_actual_producer_dag_binds_code_and_data_without_keyword_false_positive(tmp_path):
    m, review, rows, locations = fixture(tmp_path)
    result = m.validate_lineage(review, rows, locations, tmp_path)
    assert result['node_count'] == 3
    assert result['primary_source_families'] == ['pubchem_pmid_counts']


def test_model_cannot_be_relabelled_as_source_or_asserted_approved(tmp_path):
    m, review, rows, locations = fixture(tmp_path)
    rows['source.py']['role'] = 'model'
    review['assets'][0]['role'] = 'model'
    with pytest.raises(ValueError, match='relabelled|provenance'):
        m.validate_lineage(review, rows, locations, tmp_path)
    review['nodes'][1]['kind'] = 'approved_by_reviewer'
    with pytest.raises(ValueError, match='Unknown provenance'):
        m.validate_lineage(review, rows, locations, tmp_path)


@pytest.mark.parametrize('family', ['nist23', 'hmdb', 'gnps_external', 'third_party_kaggle_features'])
def test_unknown_or_direct_restricted_root_is_not_admitted(tmp_path, family):
    m, review, rows, locations = fixture(tmp_path)
    review['source_registry']['pubchem']['family'] = family
    with pytest.raises(ValueError, match='Unknown/restricted'):
        m.validate_lineage(review, rows, locations, tmp_path)


def test_known_family_does_not_approve_arbitrary_kaggle_source(tmp_path):
    m, review, rows, locations = fixture(tmp_path)
    review['source_registry']['pubchem']['primary_url'] = 'https://www.kaggle.com/datasets/someone/opaque-features'
    with pytest.raises(ValueError, match='outside'):
        m.validate_lineage(review, rows, locations, tmp_path)


def test_missing_parent_and_cycle_and_unbound_actual_input_are_rejected(tmp_path):
    m, review, rows, locations = fixture(tmp_path)
    node = review['nodes'][2]
    node['parents'][0]['id'] = 'missing'
    with pytest.raises(ValueError, match='Unresolved'):
        m.validate_lineage(review, rows, locations, tmp_path)
    node['parents'][0]['id'] = 'derived'
    with pytest.raises(ValueError, match='cycle'):
        m.validate_lineage(review, rows, locations, tmp_path)
    node['parents'][0]['id'] = 'data'
    node['parents'][0]['input_sha_pointer'] = '/inputs/code'
    with pytest.raises(ValueError, match='upstream input'):
        m.validate_lineage(review, rows, locations, tmp_path)


def test_actual_roster_requires_all_files_real_hashes_and_new_proof_supplements(tmp_path):
    m = module()
    bundle = tmp_path / 'bundle'
    bundle.mkdir()
    asset = file(bundle, 'model.py', b'# unit fixture')
    row = {'path': 'model.py', 'role': 'source', 'size_bytes': asset['size_bytes'], 'sha256': asset['sha256']}
    manifest = file(bundle, 'stage5_bundle_manifest.json', {'format': m.FORMAT,
        'release_stage': 'development_rehearsal', 'torch_provider': 'system_cuda', 'files': [row]})
    _, rows, _ = m.verify_roster(bundle, manifest['sha256'], [])
    assert list(rows) == ['model.py']
    extra = file(bundle, 'unlisted.bin', b'unknown actual data')
    with pytest.raises(ValueError, match='Unlisted'):
        m.verify_roster(bundle, manifest['sha256'], [])
    Path(extra['path']).unlink()
    Path(asset['path']).write_bytes(b'changed!')
    with pytest.raises(ValueError, match='size differs|SHA differs'):
        m.verify_roster(bundle, manifest['sha256'], [])


def test_planned_or_incomplete_production_inputs_never_create_success_receipt(tmp_path):
    m = module()
    review = file(tmp_path, 'review.json', {'format': m.REVIEW_FORMAT,
        'reviewer': 'unit_fixture_only', 'reviewed_at_utc': '2000-01-01T00:00:00Z'})
    args = SimpleNamespace(review=Path(review['path']), review_sha256=review['sha256'],
        bundle=tmp_path/'not_yet_built', manifest_sha256='0'*64, output=tmp_path/'must_not_exist.json')
    with pytest.raises(ValueError, match='absent'):
        m.run_audit(args)
    assert not args.output.exists()


def test_author_weights_fail_closed_for_arbitrary_sha(tmp_path):
    m, review, rows, locations = fixture(tmp_path)
    node = review['nodes'][2]
    node.update(kind='official_forward_weight', model_component='glacier', parents=[])
    with pytest.raises(ValueError, match='Unapproved author checkpoint'):
        m.validate_lineage(review, rows, locations, tmp_path)


def test_reviewed_role_and_inventory_bytes_cannot_drift(tmp_path):
    m, review, rows, locations = fixture(tmp_path)
    review['assets'][1]['role'] = 'source'
    with pytest.raises(ValueError, match='role/size/SHA'):
        m.validate_lineage(review, rows, locations, tmp_path)
    review['assets'][1]['role'] = 'catalog'
    Path(review['nodes'][1]['inventory']['path']).write_bytes(b'changed inventory')
    with pytest.raises(ValueError, match='size differs|SHA differs'):
        m.validate_lineage(review, rows, locations, tmp_path)


def test_parent_data_cannot_be_relabelled_as_producer_code(tmp_path):
    m, review, rows, locations = fixture(tmp_path)
    node = review['nodes'][2]
    node['parents'] = [{'id': 'data', 'category': 'code', 'input_sha_pointer': '/inputs/data'}]
    with pytest.raises(ValueError, match='actual authored source'):
        m.validate_lineage(review, rows, locations, tmp_path)


def test_split_original_receipts_require_real_canonical_join(tmp_path):
    m, review, rows, locations = fixture(tmp_path)
    node = review['nodes'][2]
    secondary_doc = {'code': review['nodes'][1]['sha256']}
    secondary = file(tmp_path, 'secondary.json', secondary_doc)
    original = {'output': node['sha256'], 'inputs': {'data': review['nodes'][0]['sha256']},
                'binding': m.canonical_hash(secondary_doc)}
    node['receipt'] = file(tmp_path, 'joined-output.json', original)
    node['receipt_links'] = [{'artifact': secondary, 'link_pointer': '/binding', 'digest_kind': 'canonical_json_sha256'}]
    node['parents'][1].update(input_sha_pointer='/code', input_receipt_sha256=secondary['sha256'])
    assert m.validate_lineage(review, rows, locations, tmp_path)['node_count'] == 3
    node['receipt_links'][0]['digest_kind'] = 'raw_sha256'
    with pytest.raises(ValueError, match='not actually bound'):
        m.validate_lineage(review, rows, locations, tmp_path)


def test_legacy_catalogue_discloses_gap_and_cannot_approve_new_models(tmp_path, monkeypatch):
    m, review, rows, locations = fixture(tmp_path)
    node = review['nodes'][2]
    old = {'files': {'derived.bin': {'sha256': node['sha256']}},
           'sources': [{'sha256': review['nodes'][0]['sha256']}]}
    receipt = file(tmp_path, 'unit-only-legacy.json', old)
    monkeypatch.setattr(m, 'LEGACY_CATALOGUE', receipt['sha256'])
    node.update(kind='legacy_catalogue_derivation', receipt=receipt, output_sha_pointer='/files/derived.bin/sha256',
                parents=node['parents'][:1], original_execution_code_sha_recorded=False,
                preserved_reproduction_code=['code'])
    node['parents'][0]['input_sha_pointer'] = '/sources/0/sha256'
    assert m.validate_lineage(review, rows, locations, tmp_path)['legacy_catalogue_original_execution_code_sha_recorded'] is False
    rows['derived.bin']['role'] = review['assets'][1]['role'] = 'model'
    with pytest.raises(ValueError, match='cannot approve new'):
        m.validate_lineage(review, rows, locations, tmp_path)
    rows['derived.bin']['role'] = review['assets'][1]['role'] = 'catalog'
    node['original_execution_code_sha_recorded'] = True
    with pytest.raises(ValueError, match='code-field gap'):
        m.validate_lineage(review, rows, locations, tmp_path)


def test_reverse_recorded_receipt_join_binds_actual_output_manifest(tmp_path):
    m, review, rows, locations = fixture(tmp_path)
    node = review['nodes'][2]
    handoff = file(tmp_path, 'actual-handoff.json', {'actual_output_manifest_sha256': node['receipt']['sha256'],
        'code': review['nodes'][1]['sha256']})
    node['receipt_links'] = [{'artifact': handoff, 'link_pointer': '/actual_output_manifest_sha256',
                             'digest_kind': 'raw_sha256', 'direction': 'secondary_binds_primary'}]
    node['parents'][1].update(input_sha_pointer='/code', input_receipt_sha256=handoff['sha256'])
    assert m.validate_lineage(review, rows, locations, tmp_path)['node_count'] == 3
    node['receipt_links'][0]['direction'] = 'primary_binds_secondary'
    with pytest.raises(KeyError):
        m.validate_lineage(review, rows, locations, tmp_path)


def test_json_producer_metadata_self_identity_does_not_approve_model_or_array_bytes(tmp_path):
    m, review, rows, locations = fixture(tmp_path)
    producer = file(tmp_path, 'observed-producer-metadata.json',
        {'raw': review['nodes'][0]['sha256'], 'implementation': review['nodes'][1]['sha256']})
    node = {'id': 'metadata', 'sha256': producer['sha256'], 'kind': 'producer_metadata', 'receipt': producer,
            'parents': [{'id': 'data', 'category': 'data', 'input_sha_pointer': '/raw'},
                        {'id': 'code', 'category': 'code', 'input_sha_pointer': '/implementation'}]}
    review['nodes'].append(node)
    row = {'path': 'producer.json', 'role': 'proof', 'sha256': producer['sha256'], 'size_bytes': producer['size_bytes']}
    rows['producer.json'] = row
    locations['producer.json'] = Path(producer['path'])
    review['assets'].append({**row, 'node': 'metadata'})
    assert m.validate_lineage(review, rows, locations, tmp_path)['node_count'] == 4
    for role in ['model', 'embedding']:
        row['role'] = review['assets'][-1]['role'] = role
        with pytest.raises(ValueError, match='cannot approve checkpoint or numeric-array'):
            m.validate_lineage(review, rows, locations, tmp_path)


def test_historical_paths_do_not_admit_unknown_checkpoints_or_property_arrays(tmp_path):
    m, review, rows, locations = fixture(tmp_path)
    node = review['nodes'][2]
    node.update(kind='historical_own_stage3_training', historical_review={'sha256':m.HISTORICAL_TEN_REVIEW})
    with pytest.raises(ValueError, match='ten exact'):
        m.validate_lineage(review, rows, locations, tmp_path)
    node.update(kind='historical_catalogue_physical_properties')
    with pytest.raises(ValueError, match='exact recorded own catalogue overlay'):
        m.validate_lineage(review, rows, locations, tmp_path)


def test_mixed_massbank_archive_requires_record_filter_qualifier(tmp_path):
    m, review, rows, locations = fixture(tmp_path)
    entry = review['source_registry']['pubchem']
    entry.update(family='massbank_filtered_records', sha256=m.MASSBANK_ARCHIVE,
        primary_url='https://api.github.com/repos/MassBank/MassBank-data/tarball/'+m.MASSBANK_COMMIT)
    entry['receipt'] = file(tmp_path, 'massbank-acquisition.json', {'payload':m.MASSBANK_ARCHIVE})
    with pytest.raises(ValueError, match='wholly permissive'):
        m.validate_registry(review['source_registry'], tmp_path)
    entry.update(permission_basis='per_record_filter_required',whole_archive_permissive_license_claimed=False)
    m.validate_registry(review['source_registry'], tmp_path)
