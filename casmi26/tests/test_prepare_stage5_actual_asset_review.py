import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


def load():
    p = ROOT / 'scripts/prepare_stage5_actual_asset_review.py'
    s = importlib.util.spec_from_file_location('actual_review_preparer_test', p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def artifact(tmp, name, data):
    p = tmp / name
    p.write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode())
    return {'path': str(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'size_bytes': p.stat().st_size}


def setup(tmp):
    m = load()
    bundle = tmp / 'bundle'
    bundle.mkdir()
    code = artifact(bundle, 'source.py', b'# only a unit fixture')
    data = artifact(bundle, 'array.bin', b'only a small test data fixture')
    raw = 'a' * 64
    license_ = artifact(tmp, 'license.txt', b'unit-only permission fixture')
    acquisition = artifact(tmp, 'acquisition.json', {'sha256': raw})
    inventory = artifact(tmp, 'inventory.json', {'source.py': {'sha256': code['sha256'], 'bytes': code['size_bytes']}})
    producer = artifact(tmp, 'producer.json', {'files': {'array.bin': {'sha256': data['sha256']}},
        'raw': raw, 'implementation': code['sha256']})
    rows = [{'path': n, 'role': role, 'sha256': a['sha256'], 'size_bytes': a['size_bytes']}
            for n, role, a in [('source.py', 'source', code), ('array.bin', 'catalog', data)]]
    manifest = artifact(bundle, 'stage5_bundle_manifest.json', {'format': 'casmi26-stage5-loose-offline-v1',
        'release_stage': 'development_rehearsal', 'torch_provider': 'system_cuda', 'files': rows})
    context = {'format': 'stage5-actual-asset-review-context-v1', 'reviewer': 'unit fixture, not production approval',
        'reviewed_at_utc': '2000-01-01T00:00:00Z',
        'source_registry': {'raw': {'family': 'pubchem_pmid_counts', 'primary_url': 'https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-PMID.gz',
            'sha256': raw, 'receipt': acquisition, 'receipt_payload_sha_pointer': '/sha256',
            'permission_basis': 'permissive_source_license', 'license_evidence': [license_]}},
        'inventories': [{'artifact': inventory, 'author': 'project_authored', 'member_sha_pattern': '/*/sha256', 'path_from_mapping_key': True}],
        'producers': [{'receipt': producer, 'output_sha_patterns': ['/files/*/sha256'], 'inputs': [
            {'sha_pattern': '/raw', 'category': 'data'}, {'sha_pattern': '/implementation', 'category': 'code'}]}],
        'author_source_root': 'unit-only-no-author-release-claimed', 'audit_document': 'no-final-compliance-produced',
        'massbank': {}, 'scientific_disclosures': {}}
    context_file = artifact(tmp, 'context.json', context)
    gate = ROOT / 'scripts/audit_stage5_asset_roster.py'
    args = SimpleNamespace(bundle=bundle, manifest_sha256=manifest['sha256'],
        context=Path(context_file['path']), context_sha256=context_file['sha256'],
        gate_script=gate, gate_script_sha256=hashlib.sha256(gate.read_bytes()).hexdigest(), output=tmp/'output')
    return m, args, context, rows


def rewrite_context(args, context):
    args.context.write_text(json.dumps(context))
    args.context_sha256 = hashlib.sha256(args.context.read_bytes()).hexdigest()


def test_expands_all_actual_output_leaves_and_preserves_no_final_approval(tmp_path):
    m, args, _, rows = setup(tmp_path)
    result, code = m.prepare(args)
    assert code == 0
    assert result['status'] == 'ACTUAL_ASSET_REVIEW_PREPARED_REQUIRES_INDEPENDENT_GATE'
    assert result['compliance_success_claimed'] is False
    review = json.loads(Path(result['review']['path']).read_text())
    assert len(review['assets']) == 2
    assert {n['kind'] for n in review['nodes']} == {'self_produced', 'reviewed_primary', 'authored_inventory_member'}
    assert all(n['inventory']['path'].startswith(str(args.output.resolve())) for n in review['nodes'] if 'inventory' in n)
    assert not list(args.output.glob('*compliance*'))


def test_unknown_origin_blocks_instead_of_assigning_project_ownership(tmp_path):
    m, args, context, _ = setup(tmp_path)
    context['producers'] = []
    rewrite_context(args, context)
    result, code = m.prepare(args)
    assert code == 78 and result['unresolved_assets'][0]['path'] == 'array.bin'
    assert not (args.output / 'asset_review_actual.json').exists()


def test_missing_actual_dev_never_prepares_review(tmp_path):
    m, args, _, _ = setup(tmp_path)
    args.bundle = tmp_path / 'planned-only'
    with pytest.raises(ValueError, match='absent'):
        m.prepare(args)
    assert not args.output.exists()


def test_producer_parent_mismatch_is_not_repaired_from_current_code(tmp_path):
    m, args, context, _ = setup(tmp_path)
    original = context['producers'][0]['receipt']
    doc = json.loads(Path(original['path']).read_text())
    doc['implementation'] = 'b' * 64
    context['producers'][0]['receipt'] = artifact(tmp_path, 'different-original-receipt.json', doc)
    rewrite_context(args, context)
    result, code = m.prepare(args)
    assert code == 78
    assert any('bbbb' in row['reason'] for row in result['unresolved_assets'])


def test_wildcard_pointer_escape_preserves_paths_without_guessing(tmp_path):
    m = load()
    assert m.matches({'files': {'src/a~b.py': {'sha256': 'd'}}}, '/files/*/sha256') == [('/files/src~1a~0b.py/sha256', 'd')]


def test_context_or_gate_identity_drift_is_rejected(tmp_path):
    m, args, _, _ = setup(tmp_path)
    args.context_sha256 = '0' * 64
    with pytest.raises(ValueError, match='SHA differs'):
        m.prepare(args)
    args.gate_script_sha256 = '0' * 64
    with pytest.raises(ValueError, match='gate source SHA'):
        m.prepare(args)


def test_identical_code_bytes_have_recorded_aliases_not_ambiguous_origins(tmp_path):
    m, args, context, rows = setup(tmp_path)
    inventory = context['inventories'][0]['artifact']
    doc = json.loads(Path(inventory['path']).read_text())
    doc['another.py'] = doc['source.py']
    context['inventories'][0]['artifact'] = artifact(tmp_path, 'inventory-two-aliases.json', doc)
    rewrite_context(args, context)
    result, code = m.prepare(args)
    assert code == 0
    review = json.loads(Path(result['review']['path']).read_text())
    node = next(n for n in review['nodes'] if n['kind'] == 'authored_inventory_member')
    assert node['byte_identical_reviewed_member_aliases'] == ['another.py', 'source.py']


def test_identical_outputs_in_one_actual_producer_keep_explicit_alias_pointers(tmp_path):
    m, args, context, _ = setup(tmp_path)
    original = context['producers'][0]['receipt']
    doc = json.loads(Path(original['path']).read_text())
    doc['files']['same-audit.json'] = dict(doc['files']['array.bin'])
    context['producers'][0]['receipt'] = artifact(tmp_path, 'original-two-output-aliases.json', doc)
    rewrite_context(args, context)
    result, code = m.prepare(args)
    assert code == 0
    review = json.loads(Path(result['review']['path']).read_text())
    node = next(n for n in review['nodes'] if n['kind'] == 'self_produced')
    assert node['byte_identical_same_producer_output_aliases'] == ['/files/array.bin/sha256', '/files/same-audit.json/sha256']
