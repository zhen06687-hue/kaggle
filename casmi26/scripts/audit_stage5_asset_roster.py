#!/usr/bin/env python3
"""Audit an existing inference roster and explicit, reviewed source/producer DAG.

This is an evidence-closure check, not an automatic license opinion. The review
is an accountable, SHA-pinned input; unknown roots are rejected, not guessed.
No success receipt is created for absent/planned assets or on any exception.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
from urllib.parse import urlsplit

FORMAT = 'casmi26-stage5-loose-offline-v1'
REVIEW_FORMAT = 'stage5-reviewed-asset-lineage-v1'
WEIGHTS = {
    '2752e31fb7acbc51ce7c7b4de089fd57dbb66ce93349a4fb8521108ffc933109': 'iceberg_generator',
    'b0d87deabc470dfa8379287f443067cfc2bec4999f17ef0f507702b3e4640b5b': 'iceberg_intensity',
    '59c8d1d7f8838fda53282bed99af3988d070f1c9928a4d78d8a96b4d7265dd2a': 'glacier',
}
AUTHOR_LICENSE = '611892e1b74471385c70d627fbc8466ba143ff6e92a17e32e9d937da67c62d0c'
AUTHOR_ARCHIVE = 'd67752e5b8b6314d665921afa03e3e22023161cb2fb7e1accc9e2fc442d4ebf5'
AUTHOR_COMMIT = 'e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6'
AUTHOR_TREE = '9e03117d6e375948d2dddd36ac86a61327b63c40bc544028b2a138c39d24dbe7'
HOST_RECEIPTS = {
    '742991': '71273646d924e8b3314a750e6ea8bf3fde65b193eeddeed5755d95400e8f7aac',
    '744338': '189ab954fc4cd1f8bbbd156daff762f08516f2a320e4caac9d54099a09f6d28c',
    '748882': '40c0bbcdbb512fba51101e5549918a5d84bdde3a1371360bbc0aaad643722651',
    '761105': 'a39b22807442c676b62d58d1c448711bb5dd0fa05ddc4c8ca91c324733416574',
    '764288': 'e2c6411e5335fd6886a360d02ede6572d66768a8ca11da0f88178948c9f761d7',
}
MASSBANK_HANDOFF = 'd25dfbaa0cdbf7e6615530b1eeea4f9b40c2af2320c4a54b0fc2643abba0f6c3'
MASSBANK_ARCHIVE = 'ba5937bc83018a229e486657bdfd9cb21a6b2ab8c50542fd9b18d540613f2a1d'
MASSBANK_COMMIT = '72980b3af504cfd1e89ac54d7698d3da45d85a58'
SOURCE_HOSTS = {
    'official_competition': {'www.kaggle.com', 'kaggle.com'},
    'coconut': {'coconut.naturalproducts.net', 'coconut.s3.uni-jena.de', 'zenodo.org'},
    'lotus': {'lotus.naturalproducts.net', 'zenodo.org', 'github.com'},
    'npatlas': {'www.npatlas.org', 'npatlas.org', 'zenodo.org'},
    'chebi': {'ftp.ebi.ac.uk', 'www.ebi.ac.uk', 'ebi.ac.uk'},
    'massspecgym': {'huggingface.co', 'github.com'},
    'pubchem_google_patents': {'eutils.ncbi.nlm.nih.gov', 'pubchem.ncbi.nlm.nih.gov', 'ftp.ncbi.nlm.nih.gov'},
    'pubchem_pmid_counts': {'ftp.ncbi.nlm.nih.gov'},
    'massbank_filtered_records': {'api.github.com', 'github.com'},
}
ROOT_KINDS = {'reviewed_primary', 'authored_inventory_member', 'package_release', 'official_forward_weight'}
PRODUCED_KINDS = {'self_produced', 'producer_metadata', 'audit_evidence', 'legacy_catalogue_derivation'}
LEGACY_CATALOGUE = '03273644131dfb445f81ca710c26e37139e78a3154af69c167f2391e581ca92e'
LEGACY_OFFICIAL_STRUCTURE_INPUT = '3876884c9749924dfbde18be2d0bd9a85c770eb9c74a5e2bceea05e3bfe4fa7a'
OFFICIAL_RAW_TRAIN = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
LEGACY_CLEAN_META = 'd8f6fc105a7159f4bd956e9852d2ad4d6d8cd495dfa13543e5d785d37fd46c40'
LEGACY_STAGE2_INDEX = 'e1d201f3952eafe29ed9f61e19d8eb90ad4dfb2149669e320373a01d61bef49c'
HISTORICAL_TEN_REVIEW = '16dd3cdbf1df0da0f77dc16e8668eded2c7b6137d3d434c2e3dec8c9815ef14f'
HISTORICAL_CODE_SCOPE = 'preserved reproduction sources; original per-checkpoint execution digest absent'
HISTORICAL_TEN = {
    '4f2d1b1529267600eb086ab92e5ea1a22603e5d0acc6efebb02bd5953ebb5f61': 'fold_0_retriever',
    '105c7928e2f637ad43cd2c7802a090383190a60e3482df0d162fb572a4f5fb11': 'fold_1_retriever',
    '64b4892caf136a736cf7763287c476e2ee268fa02a7130be560e367217eb5ebf': 'fold_2_retriever',
    '6c8bfe86e334f3c59087cbd7168e4429d1ce22fdb30e52b33075cfc325ae6006': 'fold_3_retriever',
    'b960de9a87cce8d9e3016a665c77dbe30af1c5ad2f4524dc4c5798b8d6e68b85': 'fold_4_retriever',
    '77d9b47f9df8896ce9c59bb94b1d3b66fc2729006fa6ec3082e8516af90e3e61': 'fold_0_formula',
    '66c311877b94b229862c84650f02632573290dbabde0bc21d810017608fa9db2': 'fold_1_formula',
    '9d8e0942f180be76dc39aae453d2c39c074462d2e8c8ac76067bb4819b0e65d2': 'fold_2_formula',
    '3e175079c53fe5e1de60fda3a679b1e8b395a6432f1fe02fc8f494ff3e8dff4d': 'fold_3_formula',
    'a92729fefccdcf01054ff98a15123ca702219576dbac1085b38905ad63bea903': 'fold_4_formula',
}
HISTORICAL_KINDS = {'historical_own_stage3_training', 'historical_catalogue_physical_properties'}
HISTORICAL_PROPERTIES = '5210a9968f9d0f66916dee8a26951f94b3c0d5bc229c805ddc0a07bc22710406'
HISTORICAL_PROPERTIES_SUMMARY = '93e232ef0c70617b6a8b8a80d7f5718761da6c023afb0cfe2d51957c413809ee'
DATA_ROLES = {'catalog', 'embedding', 'spectral_library', 'bulk', 'training_membership'}
SHA = re.compile(r'[a-f0-9]{64}')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def relative(value):
    require(isinstance(value, str) and bool(value), 'Empty/non-string asset path')
    p = PurePosixPath(value)
    require(not p.is_absolute() and p.as_posix() == value and '\\' not in value
            and all(x not in {'.', '..'} for x in p.parts), 'Unsafe relative asset path')
    return value


def actual_file(path, expected, size=None):
    p = Path(path)
    require(p.is_file() and not p.is_symlink(), 'Required actual regular file is absent or symlinked')
    require(SHA.fullmatch(expected or '') is not None, 'Actual SHA-256 is required')
    before = p.stat()
    require(size is None or before.st_size == size, 'Actual file size differs')
    require(sha(p) == expected, 'Actual file SHA differs')
    after = p.stat()
    require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) ==
            (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns), 'File changed during the audit')
    return p


def pointer(document, path):
    require(isinstance(path, str) and (path == '' or path.startswith('/')), 'JSON pointer must be explicit')
    value = document
    for part in path.split('/')[1:] if path else []:
        key = part.replace('~1', '/').replace('~0', '~')
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def artifact(spec, base):
    require(set(spec) >= {'path', 'sha256'}, 'Evidence artifact needs actual path/SHA')
    path = Path(spec['path'])
    if not path.is_absolute():
        path = base / path
    return actual_file(path, spec['sha256'], spec.get('size_bytes'))


def verify_roster(bundle, expected_sha, supplements):
    """Hash real bytes once and reject unlisted files/directories with symlinks."""
    root = Path(bundle).resolve()
    manifest_path = actual_file(root / 'stage5_bundle_manifest.json', expected_sha)
    manifest = read(manifest_path)
    require(manifest.get('format') == FORMAT and manifest.get('release_stage') == 'development_rehearsal',
            'An actual development rehearsal manifest is required')
    require(manifest.get('torch_provider') == 'system_cuda', 'The system CUDA Torch must be preserved')
    rows = {}
    locations = {}
    for item in manifest.get('files', []):
        name = relative(item['path'])
        require(name not in rows, 'Duplicate manifest asset')
        require(isinstance(item.get('role'), str) and type(item.get('size_bytes')) is int and item['size_bytes'] >= 0,
                'Manifest asset role/size is incomplete')
        row = {k: item[k] for k in ('path', 'role', 'size_bytes', 'sha256')}
        p = actual_file(root / name, row['sha256'], row['size_bytes'])
        require(p.resolve().is_relative_to(root), 'Asset escapes actual bundle')
        rows[name] = row
        locations[name] = p
    require(bool(rows), 'The actual roster cannot be empty')
    all_files = set()
    for p in root.rglob('*'):
        require(not p.is_symlink(), 'Symlinked bundle entries are forbidden')
        if p.is_file():
            all_files.add(p.relative_to(root).as_posix())
    require(all_files == set(rows) | {'stage5_bundle_manifest.json'}, 'Unlisted or absent actual bundle files')
    for item in supplements:
        row = {k: item[k] for k in ('path', 'role', 'size_bytes', 'sha256')}
        name = relative(row['path'])
        require(name not in rows and row['role'] in {'proof', 'license', 'license_and_provenance'},
                'Supplemental files must be new actual proof/license assets')
        locations[name] = actual_file(item['source_path'], row['sha256'], row['size_bytes'])
        rows[name] = row
    return manifest, rows, locations


def validate_registry(registry, base):
    """Inspect the pinned human source review and its actual primary evidence."""
    require(isinstance(registry, dict) and registry, 'Explicit reviewed source registry is required')
    for source_id, entry in registry.items():
        require(source_id and entry.get('family') in SOURCE_HOSTS, 'Unknown/restricted primary-source family')
        url = urlsplit(entry.get('primary_url', ''))
        require(url.scheme == 'https' and url.hostname in SOURCE_HOSTS[entry['family']] and not url.username
                and not url.password, 'Primary source origin is outside its reviewed host registry')
        if entry['family'] == 'official_competition':
            competition = 'enveda-CASMI26-molecule-id-mass-spectra'
            require(url.path == '/competitions/' + competition or url.path.startswith('/competitions/' + competition + '/')
                    or url.path.startswith('/api/v1/competitions/data/') and competition.lower() in url.path.lower(),
                    'A participant Kaggle dataset is not official competition data')
        if entry['family'] == 'massspecgym':
            require(url.hostname == 'huggingface.co' and url.path.startswith('/datasets/roman-bushuiev/MassSpecGym/')
                    or url.hostname == 'github.com' and url.path.startswith('/coleygroup/ms-pred/'),
                    'MassSpecGym source is outside the reviewed original-author locations')
        require(SHA.fullmatch(entry.get('sha256', '')) is not None, 'Primary source payload SHA is required')
        require(entry.get('permission_basis') in {'official_competition_rules', 'permissive_source_license', 'host_msg_exception', 'per_record_filter_required'},
                'An explicit reviewed permission basis is required')
        require(bool(entry.get('license_evidence')), 'Actual primary license/permission evidence is required')
        for evidence in entry['license_evidence']:
            artifact(evidence, base)
        receipt_path = artifact(entry['receipt'], base)
        receipt = read(receipt_path)
        require(pointer(receipt, entry['receipt_payload_sha_pointer']) == entry['sha256'],
                'Primary source receipt does not bind its actual payload SHA')
        if entry['family'] == 'massbank_filtered_records':
            require(entry['sha256'] == MASSBANK_ARCHIVE and MASSBANK_COMMIT in entry['primary_url'],
                    'MassBank source must be the acquired pinned original-text archive')
            require(entry.get('permission_basis') == 'per_record_filter_required'
                    and entry.get('whole_archive_permissive_license_claimed') is False,
                    'A mixed-license MassBank archive cannot be declared wholly permissive')
        if entry.get('permission_basis') == 'per_record_filter_required':
            require(entry['family'] == 'massbank_filtered_records', 'Record-filter qualifier is not a blanket source exemption')
        if entry['permission_basis'] == 'host_msg_exception':
            require(entry['family'] == 'massspecgym', 'MSG host exception cannot relicense another raw source')


def validate_lineage(review, rows, locations, base):
    registry = review['source_registry']
    validate_registry(registry, base)
    nodes_list = review.get('nodes', [])
    nodes = {node['id']: node for node in nodes_list}
    require(nodes and len(nodes) == len(nodes_list), 'Unique actual provenance nodes are required')
    visited = set()
    active = set()

    def visit(identifier):
        require(identifier in nodes, 'Unresolved provenance parent')
        if identifier in visited:
            return
        require(identifier not in active, 'Provenance cycle')
        active.add(identifier)
        node = nodes[identifier]
        digest = node.get('sha256', '')
        require(SHA.fullmatch(digest) is not None, 'Provenance node needs an actual output SHA')
        kind = node.get('kind')
        require(kind in ROOT_KINDS | PRODUCED_KINDS | HISTORICAL_KINDS, 'Unknown provenance origin kind')
        if kind == 'historical_catalogue_physical_properties':
            require(digest == HISTORICAL_PROPERTIES and node['receipt']['sha256'] == HISTORICAL_PROPERTIES
                    and node['audit_summary']['sha256'] == HISTORICAL_PROPERTIES_SUMMARY,
                    'Historical physical-property review is restricted to the exact recorded own catalogue overlay')
            properties = read(artifact(node['receipt'], base));summary = read(artifact(node['audit_summary'], base))
            require(properties['base_catalog_manifest_sha256'] == summary['base_catalogue_manifest_sha256'] == LEGACY_CATALOGUE
                    and properties['audit_summary_sha256'] == HISTORICAL_PROPERTIES_SUMMARY
                    and properties['correction_count'] == summary['correction_rows'] == 102
                    and summary['status'] == 'AUDIT_COMPLETE' and summary['base_modified'] is False
                    and node.get('original_execution_code_sha_recorded') is False,
                    'Known property correction record/source/scope differs')
            require(len(node.get('parents', [])) == 1, 'Property overlay requires its actual source catalogue')
            parent = node['parents'][0];visit(parent['id'])
            require(parent['category'] == 'data' and nodes[parent['id']]['sha256'] == LEGACY_CATALOGUE
                    and parent['input_sha_pointer'] == '/base_catalog_manifest_sha256', 'Known property overlay source differs')
            require(bool(node.get('preserved_reproduction_code')), 'Physical-property reproduction code is missing')
            for reproduction_id in node['preserved_reproduction_code']:
                visit(reproduction_id)
                require(nodes[reproduction_id]['kind'] == 'authored_inventory_member'
                        and PurePosixPath(nodes[reproduction_id]['member_path']).suffix == '.py',
                        'Physical-property reproduction code is not an actual reviewed member')
        elif kind == 'historical_own_stage3_training':
            require(digest in HISTORICAL_TEN and node['historical_review']['sha256'] == HISTORICAL_TEN_REVIEW,
                    'Historical self-training review admits only the ten exact recorded own checkpoints')
            historical = read(artifact(node['historical_review'], base))
            require(historical.get('status') == 'KNOWN_TEN_OWN_STAGE3_HISTORICAL_TRAINING_SOURCE_RECORDS_REVIEWED'
                    and historical.get('original_per_checkpoint_execution_code_digest_available') is False
                    and historical.get('checkpoint_bytes_rehashed_by_this_review') is False
                    and historical.get('code_evidence_scope') == HISTORICAL_CODE_SCOPE,
                    'Historical evidence scope was strengthened beyond its actual record')
            record = historical['checkpoints'][HISTORICAL_TEN[digest]]
            wrapper = read(artifact(node['receipt'], base))
            require(node['receipt']['sha256'] == record['wrapper_report_sha256']
                    and wrapper['checkpoint']['sha256'] == wrapper['training']['checkpoint_sha256'] == digest
                    and wrapper['training']['training_provenance']['raw_train_sha256'] == record['raw_train_sha256'] == OFFICIAL_RAW_TRAIN
                    and wrapper['training']['optimizer_steps'] == record['actual_optimizer_steps'] > 0
                    and len(wrapper['training']['history']) == record['history_entries'] > 0,
                    'Known historical weight/report/raw-data/training history differs')
            require(node.get('code_evidence_scope') == HISTORICAL_CODE_SCOPE
                    and node.get('original_per_checkpoint_execution_code_digest_available') is False,
                    'Missing historical per-checkpoint code field must remain disclosed')
            evidence = node.get('archive_evidence', {})
            require(set(evidence) == set(historical['archived_public_evidence']), 'Historical source/archive/queue evidence is incomplete')
            for name, spec in evidence.items():
                require(spec['sha256'] == historical['archived_public_evidence'][name]['sha256'], 'Original historical archive evidence differs')
                artifact(spec, base)
            actual_parents = set()
            for parent in node.get('parents', []):
                visit(parent['id'])
                require(parent['category'] in {'data', 'model'}
                        and pointer(wrapper, parent['input_sha_pointer']) == nodes[parent['id']]['sha256'],
                        'Historical own training inputs do not match the original archived record')
                actual_parents.add(nodes[parent['id']]['sha256'])
            expected_parents = {OFFICIAL_RAW_TRAIN}
            if record['kind'] == 'formula':
                expected_parents.add(record['spectrum_initialization_checkpoint_sha256'])
            require(actual_parents == expected_parents, 'Historical own training raw-data/initialization closure is incomplete')
            require(bool(node.get('preserved_reproduction_code')), 'Historical own training still needs preserved reproduction code')
            require(node['reproduction_inventory']['sha256'] == historical['preserved_reproduction_source_inventory']['sha256'],
                    'Historical preserved-source inventory differs from its actual review')
            reproduction_inventory = read(artifact(node['reproduction_inventory'], base))
            require({nodes[identifier]['sha256'] for identifier in node['preserved_reproduction_code']} ==
                    {member['sha256'] for member in reproduction_inventory['members']},
                    'Historical preserved-source members are incomplete')
            for reproduction_id in node['preserved_reproduction_code']:
                visit(reproduction_id)
                require(nodes[reproduction_id]['kind'] == 'authored_inventory_member'
                        and PurePosixPath(nodes[reproduction_id]['member_path']).suffix == '.py',
                        'Historical reproduction source is not an actual reviewed code member')
        elif kind in PRODUCED_KINDS:
            parents = node.get('parents', [])
            require(bool(parents), 'Produced assets need upstream source/code closure')
            receipt_path = artifact(node['receipt'], base)
            receipt = read(receipt_path)
            if kind == 'producer_metadata' or kind == 'legacy_catalogue_derivation' and node.get('output_is_receipt_bytes') is True:
                require(sha(receipt_path) == digest, 'Producer metadata output differs from its actual JSON bytes')
            else:
                require(pointer(receipt, node['output_sha_pointer']) == digest, 'Producer receipt does not bind output SHA')
            linked_receipts = {}
            for link in node.get('receipt_links', []):
                linked = read(artifact(link['artifact'], base))
                require(link.get('digest_kind') in {'raw_sha256', 'canonical_json_sha256', 'shared_recorded_sha256'}, 'Unknown receipt-link digest representation')
                direction = link.get('direction', 'primary_binds_secondary')
                require(direction in {'primary_binds_secondary', 'secondary_binds_primary'}, 'Unknown receipt-link direction')
                if link['digest_kind'] == 'shared_recorded_sha256':
                    require(kind == 'legacy_catalogue_derivation'
                            and node.get('legacy_scope') == 'official_clean_structure_projection'
                            and link['artifact']['sha256'] == LEGACY_STAGE2_INDEX
                            and link['primary_pointer'] == '/sources/5/snapshot_metadata/clean_meta_sha256'
                            and link['link_pointer'] == '/inputs/clean_meta/sha256',
                            'Shared-intermediate join is restricted to the known legacy clean-structure input')
                    observed = pointer(receipt, link['primary_pointer'])
                    recorded = pointer(linked, link['link_pointer'])
                    require(observed == LEGACY_CLEAN_META, 'The shared intermediate must be the known original clean metadata')
                elif direction == 'primary_binds_secondary':
                    observed = link['artifact']['sha256'] if link['digest_kind'] == 'raw_sha256' else canonical_hash(linked)
                    recorded = pointer(receipt, link['link_pointer'])
                else:
                    observed = node['receipt']['sha256'] if link['digest_kind'] == 'raw_sha256' else canonical_hash(receipt)
                    recorded = pointer(linked, link['link_pointer'])
                require(recorded == observed, 'Secondary producer receipt is not actually bound to its output receipt')
                require(link['artifact']['sha256'] not in linked_receipts, 'Duplicate secondary producer receipt')
                linked_receipts[link['artifact']['sha256']] = linked
            categories = set()
            parent_ids = set()
            for parent in parents:
                require(parent.get('category') in {'data', 'code', 'model', 'evidence'}, 'Unknown parent category')
                require(parent['id'] not in parent_ids, 'Duplicate provenance parent')
                parent_ids.add(parent['id'])
                visit(parent['id'])
                parent_kind = nodes[parent['id']]['kind']
                if parent['category'] == 'code':
                    require(parent_kind == 'authored_inventory_member'
                            and PurePosixPath(nodes[parent['id']]['member_path']).suffix in {'.py', '.pyx', '.sh'},
                            'Producer code must resolve to an actual authored source member')
                if parent['category'] == 'data':
                    require(parent_kind in {'reviewed_primary', 'self_produced', 'producer_metadata', 'legacy_catalogue_derivation', 'historical_catalogue_physical_properties'}, 'Data input cannot be relabelled from code/package/evidence')
                if parent['category'] == 'model':
                    require(parent_kind in {'self_produced', 'official_forward_weight', 'historical_own_stage3_training'}, 'Parent model has no approved training/author lineage')
                input_receipt = receipt
                if parent.get('input_receipt_sha256') is not None:
                    require(parent['input_receipt_sha256'] in linked_receipts, 'Producer input uses an unbound secondary receipt')
                    input_receipt = linked_receipts[parent['input_receipt_sha256']]
                require(pointer(input_receipt, parent['input_sha_pointer']) == nodes[parent['id']]['sha256'],
                        'Producer receipt does not bind actual upstream input SHA')
                categories.add(parent['category'])
            if kind in {'self_produced', 'producer_metadata'}:
                require({'data', 'code'} <= categories, 'Self-produced data/models require actual data and producer-code bindings')
            if kind == 'legacy_catalogue_derivation':
                require(node['receipt']['sha256'] == LEGACY_CATALOGUE
                        and node.get('original_execution_code_sha_recorded') is False,
                        'Legacy exception is restricted to the known inherited catalogue with the code-field gap disclosed')
                scope = node.get('legacy_scope', 'catalogue_files')
                require(scope in {'catalogue_files', 'official_clean_structure_projection'}, 'Unknown legacy catalogue scope')
                require(categories == {'data'}, 'Legacy catalogue has source inputs; never invent original code-input bindings')
                if scope == 'catalogue_files':
                    require(node.get('output_is_receipt_bytes') is True or re.fullmatch(r'/files/[^/]+/sha256', node['output_sha_pointer']),
                            'Legacy catalogue output must be the original manifest or a recorded output file')
                    require(not node.get('receipt_links') and {nodes[p['id']]['sha256'] for p in parents} == {source['sha256'] for source in receipt['sources']},
                            'Every original catalogue source input must have actual source closure')
                else:
                    require(digest == LEGACY_OFFICIAL_STRUCTURE_INPUT and node.get('output_sha_pointer') == '/sources/5/sha256'
                            and {nodes[p['id']]['sha256'] for p in parents} == {OFFICIAL_RAW_TRAIN}
                            and len(node.get('receipt_links', [])) == 1
                            and node['receipt_links'][0]['digest_kind'] == 'shared_recorded_sha256',
                            'Legacy input projection must be the known official training structure input and actual raw-data source')
                reproduction = node.get('preserved_reproduction_code', [])
                require(bool(reproduction), 'Legacy catalogue still requires preserved, auditable reproduction code')
                for reproduction_id in reproduction:
                    visit(reproduction_id)
                    require(nodes[reproduction_id]['kind'] == 'authored_inventory_member'
                            and PurePosixPath(nodes[reproduction_id]['member_path']).suffix == '.py',
                            'Legacy reproduction code is not an actual inventoried Python implementation')
        else:
            require(not node.get('parents'), 'Root provenance cannot hide unverified parents')
            if kind == 'reviewed_primary':
                require(node.get('source_id') in registry, 'Primary origin lacks explicit source review')
                require(registry[node['source_id']]['sha256'] == digest, 'Primary node/source payload differs')
            elif kind == 'official_forward_weight':
                require(digest in WEIGHTS and node.get('model_component') == WEIGHTS[digest], 'Unapproved author checkpoint')
                evidence = read(artifact(node['receipt'], base))
                require(pointer(evidence, node['output_sha_pointer']) == digest, 'Official weight acquisition proof differs')
                require(node.get('author_commit') == AUTHOR_COMMIT, 'Forward author source revision differs')
            elif kind == 'authored_inventory_member':
                require(node.get('author') in {'project_authored', 'coleygroup_pinned_author'}, 'Unknown code author origin')
                inventory = read(artifact(node['inventory'], base))
                require(pointer(inventory, node['member_sha_pointer']) == digest, 'Authored source inventory member differs')
                require(isinstance(node.get('member_path'), str) and node['member_path'], 'Explicit inventoried source member needed')
                require(pointer(inventory, node['member_path_pointer']) == node['member_path'], 'Inventoried member path differs')
                if node['author'] == 'coleygroup_pinned_author':
                    require(pointer(inventory, node['archive_sha_pointer']) == AUTHOR_ARCHIVE, 'Author inventory is not rooted in acquired source archive')
                    require(node.get('author_commit') == AUTHOR_COMMIT, 'Author code revision differs')
            elif kind == 'package_release':
                metadata = read(artifact(node['receipt'], base))
                require(pointer(metadata, node['output_sha_pointer']) == digest, 'Package source receipt does not bind wheel SHA')
                url = urlsplit(node.get('primary_url', ''))
                require(url.scheme == 'https' and url.hostname in {'files.pythonhosted.org', 'pypi.org'}, 'Unknown package origin')
                require(bool(node.get('license_evidence')), 'Package license evidence is missing')
                for evidence in node['license_evidence']:
                    artifact(evidence, base)
        active.remove(identifier)
        visited.add(identifier)

    asset_nodes = review.get('assets', [])
    mapped = {}
    for item in asset_nodes:
        name = relative(item['path'])
        require(name in rows and name not in mapped, 'Reviewed asset is unknown or repeated')
        row = rows[name]
        require(all(item.get(key) == row[key] for key in ('role', 'size_bytes', 'sha256')),
                'Reviewed asset role/size/SHA differs from actual bytes')
        visit(item['node'])
        node = nodes[item['node']]
        require(node['sha256'] == row['sha256'], 'Actual asset does not match its provenance node')
        kind = node['kind']
        if kind == 'reviewed_primary' and registry[node['source_id']]['family'] == 'massbank_filtered_records':
            require(False, 'The mixed-license raw MassBank archive is upstream evidence, not a publishable inference asset')
        if row['role'] in DATA_ROLES | {'model', 'ranker'}:
            require(kind in {'self_produced', 'producer_metadata', 'reviewed_primary', 'official_forward_weight', 'legacy_catalogue_derivation', 'historical_own_stage3_training', 'historical_catalogue_physical_properties'},
                    'Data/model assets cannot be relabelled as code or evidence')
        if kind == 'legacy_catalogue_derivation':
            require(row['role'] in {'catalog', 'config', 'proof'}, 'Legacy catalogue exception cannot approve new weights/learned vectors/membership')
        if kind == 'producer_metadata':
            require(PurePosixPath(name).suffix == '.json' and row['role'] in {'config', 'proof', 'training_membership', 'license', 'license_and_provenance', 'catalog', 'spectral_library', 'bulk'},
                    'Producer metadata cannot approve checkpoint or numeric-array bytes')
        if kind == 'historical_catalogue_physical_properties':
            require(row['role'] in {'config', 'proof'}, 'Historical physical properties cannot approve weights/learned arrays')
        if row['role'] in {'model', 'ranker'}:
            require(kind in {'self_produced', 'official_forward_weight', 'historical_own_stage3_training'}, 'Model lacks self-training or approved author provenance')
        if kind == 'official_forward_weight':
            require(row['role'] == 'model', 'Checkpoint has an incorrect actual role')
        if kind == 'authored_inventory_member':
            require(row['role'] in {'source', 'config', 'proof', 'license', 'license_and_provenance'}, 'Source inventory cannot approve data/weights')
        if row['role'] == 'wheel':
            require(kind == 'package_release' and not re.match(r'(?:torch|torchvision|torchaudio|nvidia)[-_]', locations[name].name, re.I),
                    'Unknown wheel origin or Torch/CUDA overwrite wheel')
        mapped[name] = item['node']
    require(set(mapped) == set(rows), 'Every actual asset must receive explicit source closure')
    require(visited == set(nodes), 'Unreachable review nodes may hide unaudited origins; remove them')
    return {'node_count': len(visited), 'primary_source_families': sorted({entry['family'] for entry in registry.values()}),
            'source_registry_sha256': canonical_hash(registry), 'legacy_catalogue_original_execution_code_sha_recorded':
            False if any(n['kind'] == 'legacy_catalogue_derivation' for n in nodes.values()) else None,
            'historical_own_training_nodes': sum(n['kind'] == 'historical_own_stage3_training' for n in nodes.values()),
            'historical_own_training_code_evidence_scope': HISTORICAL_CODE_SCOPE
                if any(n['kind'] == 'historical_own_stage3_training' for n in nodes.values()) else None}


def verify_massbank(review, rows, locations):
    names = review.get('massbank', {})
    require(set(names) == {'ledger', 'notice', 'receipt', 'handoff'}, 'All four actual MassBank credit files are required')
    for name in names.values():
        require(name in rows and rows[name]['role'] in {'license', 'license_and_provenance', 'proof'}, 'MassBank credits have an incorrect/missing role')
    handoff = read(locations[names['handoff']])
    receipt = read(locations[names['receipt']])
    require(rows[names['handoff']]['sha256'] == MASSBANK_HANDOFF, 'Actual MassBank closing handoff SHA differs')
    require(handoff.get('status') == 'ACTUAL_MASSBANK_ACCEPTED_POOL_ATTRIBUTION_COMPLETE'
            and handoff.get('actual_exporter_exit_code') == 0 and handoff.get('recordwise_actual_authors_licenses_rechecked') is True,
            'Actual MassBank attribution completion is unverified')
    require(receipt.get('status') == 'MASSBANK_ACCEPTED_POOL_ATTRIBUTION_EXPORTED'
            and receipt.get('count_scope') == 'accepted_pool_credits_superset_not_all_usable_indexed_rows'
            and receipt.get('indexed_rows_claimed') is False and receipt.get('smiles_peaks_or_private_queries_exported') is False,
            'MassBank credit scope is incorrect')
    binding = handoff['input_binding']
    verified = handoff['verified_artifacts']
    require(binding['accepted_pool_count'] == 7013 and handoff['indexed_spectra_separate_count'] == 6706
            and receipt['counts']['accepted_pool_credits'] == 7013, 'MassBank credits/index denominators differ from actual run')
    require(receipt['source_archive_sha256'] == binding['source_archive_sha256'] == MASSBANK_ARCHIVE
            and receipt['source_ref'] == binding['source_commit'] == MASSBANK_COMMIT, 'MassBank source bytes/revision differ')
    for field in ('accepted_records_sha256', 'filter_receipt_sha256'):
        require(receipt[field] == binding[field], 'MassBank original producer binding differs')
    require(verified['attribution_receipt_sha256'] == rows[names['receipt']]['sha256'], 'Attribution producer receipt not bound to closing proof')
    for label in ('ledger', 'notice'):
        require(receipt[label]['sha256'] == verified[label]['sha256'] == rows[names[label]]['sha256'], 'MassBank credit bytes differ')
    require(receipt['ledger']['bytes'] == rows[names['ledger']]['size_bytes'], 'MassBank ledger size differs')
    count = 0
    digest = hashlib.sha256()
    allowed_fields = {'accession', 'authors', 'license_original', 'license_id', 'license_url', 'source_member',
                      'source_url', 'source_ref', 'source_archive_sha256', 'source_record_canonical_json_sha256',
                      'modifications', 'record_may_not_be_indexed'}
    with gzip.open(locations[names['ledger']], 'rb') as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            require(set(row) == allowed_fields and row['authors'] and row['accession']
                    and row['license_id'] in {'CC-BY-4.0', 'CC-BY-3.0', 'CC0-1.0'}
                    and row['source_archive_sha256'] == MASSBANK_ARCHIVE and row['source_ref'] == MASSBANK_COMMIT
                    and row['source_url'].startswith('https://github.com/MassBank/MassBank-data/blob/' + MASSBANK_COMMIT + '/')
                    and row['record_may_not_be_indexed'] is True, 'MassBank record credits lack eligible attribution or include extra payload')
            count += 1
    require(count == 7013 and digest.hexdigest() == receipt['ledger']['uncompressed_jsonl_sha256'], 'MassBank full ledger count/content differs')
    return {'accepted_pool_credits': count, 'indexed_spectra_separate_count': 6706,
            'count_scope': receipt['count_scope'], 'files': {k: rows[v] for k, v in names.items()}}


def verify_author_source(review, rows):
    """Verify the complete 118-file author tree, independently of member claims."""
    prefix = relative(review['author_source_root'])
    selected = []
    for name, row in rows.items():
        if name.startswith(prefix + '/src/ms_pred/') and PurePosixPath(name).suffix in {'.py', '.pyx'}:
            selected.append((name[len(prefix) + 1:], row['sha256']))
    digest = hashlib.sha256()
    for name, member_sha in sorted(selected):
        digest.update(name.encode() + b'\0')
        digest.update(bytes.fromhex(member_sha))
    require(len(selected) == 118 and digest.hexdigest() == AUTHOR_TREE, 'Complete pinned author source tree differs')
    require(prefix + '/LICENSE' in rows and rows[prefix + '/LICENSE']['sha256'] == AUTHOR_LICENSE,
            'Author license must accompany its actual source tree')
    return {'source_commit': AUTHOR_COMMIT, 'source_tree_sha256': AUTHOR_TREE, 'source_files': len(selected)}


def run_audit(args):
    review_path = actual_file(args.review, args.review_sha256)
    review = read(review_path)
    require(review.get('format') == REVIEW_FORMAT and review.get('reviewer') and review.get('reviewed_at_utc'),
            'Explicit dated reviewer/source review is required')
    manifest, rows, locations = verify_roster(args.bundle, args.manifest_sha256, review.get('supplemental_assets', []))
    lineage = validate_lineage(review, rows, locations, review_path.parent)
    digests = {row['sha256'] for row in rows.values()}
    require(set(WEIGHTS) <= digests, 'The three actual reviewed author checkpoints must be present')
    require(AUTHOR_LICENSE in digests, 'The original author MIT license must be shipped')
    require(set(HOST_RECEIPTS.values()) <= digests, 'Original primary host ruling receipts must be shipped')
    actual_nodes = {n['id']: n for n in review['nodes']}
    for item in review['assets']:
        if item['sha256'] in WEIGHTS:
            require(actual_nodes[item['node']]['kind'] == 'official_forward_weight', 'Author weights require their exact acquisition lineage')
    author_source = verify_author_source(review, rows)
    audit_asset = review.get('audit_document')
    require(audit_asset in rows and rows[audit_asset]['role'] in {'proof', 'license_and_provenance'}, 'The actual scientific/compliance disclosure must be shipped')
    require(review.get('scientific_disclosures') == {'historical_ce_label_nist_influence_not_excluded': True,
            'external_forward_pretraining_cv_identity_exclusion_not_proven': True,
            'reference_membership_overlap_is_not_exact_historical_training_overlap': True},
            'Required historical-data and CV identity limitations are undisclosed')
    massbank = verify_massbank(review, rows, locations)
    audited = sorted(rows.values(), key=lambda row: row['path'])
    output = {'status': 'STAGE5_COMPLIANCE_AUDITED', 'format': 'stage5-actual-asset-source-closure-v1',
        'no_direct_proprietary_nist_assets': True, 'host_allowed_msg_exception_verified': True,
        'indirect_ce_label_nist_history_disclosed': True, 'absolute_zero_indirect_nist_claim': False,
        'approved_forward_models': ['iceberg', 'glacier'], 'subject_dev_manifest_sha256': args.manifest_sha256,
        'actual_asset_roster_sha256': canonical_hash(audited), 'audited_assets': audited,
        'asset_review_sha256': args.review_sha256, 'reviewer': review['reviewer'],
        'reviewed_at_utc': review['reviewed_at_utc'], 'completed_at_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'actual asset-source closure; not independent legal certification',
        'all_actual_bytes_sha256_checked_once': True, 'runtime_full_large_asset_audit_required': False,
        'primary_host_receipt_sha256': HOST_RECEIPTS, 'official_forward_checkpoint_sha256': WEIGHTS,
        'massbank': massbank, 'lineage': lineage, 'author_source': author_source,
        'scientific_disclosures': review['scientific_disclosures'],
        'cv_offline400_kaggle_or_platform_billing_completion_claimed': False,
        'audit_script_sha256': sha(__file__)}
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('x') as stream:
        os.fchmod(stream.fileno(), 0o600)
        json.dump(output, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--review', required=True, type=Path)
    parser.add_argument('--review-sha256', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    try:
        result = run_audit(args)
    except (ValueError, KeyError, OSError, json.JSONDecodeError) as exc:
        print(json.dumps({'status': 'BLOCKED_INCOMPLETE_ACTUAL_ASSET_SOURCE_CLOSURE', 'reason': str(exc),
                          'success_receipt_created': False}, sort_keys=True))
        return 78
    print(json.dumps({'status': result['status'], 'actual_assets': len(result['audited_assets']),
                      'receipt_sha256': sha(args.output)}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
