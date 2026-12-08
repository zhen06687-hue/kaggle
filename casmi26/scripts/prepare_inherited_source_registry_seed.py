#!/usr/bin/env python3
"""Verify inherited source snapshots and write a local registry seed, not approval.

Only raw source byte hashes, source-license sidecars and an existing historical
catalogue manifest are inspected. The competition ZIP is never unpacked; no
query/ground-truth rows are loaded. All paths remain controller paths until an
independent Root-controlled transfer creates and verifies remote equivalents.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import zipfile

ACQUISITION_SHA = '29bb152a2c0dca86c61133d6cf98f19f26208da2c65a87f2ed9796e925fefe3b'
CATALOGUE_SHA = '03273644131dfb445f81ca710c26e37139e78a3154af69c167f2391e581ca92e'
COCONUT_MEMBER = 'coconut_csv_lite-12-2026.csv'
COCONUT_MEMBER_BYTES = 576924886
COCONUT_MEMBER_SHA = '74864b7aecaf8f36271291164d914a11c21efb2702d9c183f67cc29f282b109b'
EXPECTED = {
    'coconut': (1, 'coconut_csv_lite-12-2026.zip', 'CC0-1.0'),
    'lotus': (2, 'lotus_v7.tsv.gz', 'CC-BY-4.0'),
    'npatlas': (3, 'np_atlas_2024_03.tsv', 'CC-BY-4.0'),
    'chebi': (4, 'chebi_lite.sdf.gz', 'CC-BY-4.0'),
    'massspecgym': (5, 'MassSpecGym_retrieval_molecules_4M.tsv', 'MIT'),
}
HOST_RECEIPTS = {
    '742991': '71273646d924e8b3314a750e6ea8bf3fde65b193eeddeed5755d95400e8f7aac',
    '744338': '189ab954fc4cd1f8bbbd156daff762f08516f2a320e4caac9d54099a09f6d28c',
    '748882': '40c0bbcdbb512fba51101e5549918a5d84bdde3a1371360bbc0aaad643722651',
    '761105': 'a39b22807442c676b62d58d1c448711bb5dd0fa05ddc4c8ca91c324733416574',
    '764288': 'e2c6411e5335fd6886a360d02ede6572d66768a8ca11da0f88178948c9f761d7',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def actual(path, expected_sha, expected_bytes=None):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'Required actual regular source/evidence file is absent')
    before = path.stat()
    require(expected_bytes is None or before.st_size == expected_bytes, 'Source/evidence actual size differs')
    require(sha(path) == expected_sha, 'Source/evidence actual SHA differs')
    after = path.stat()
    require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) ==
            (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns), 'Source/evidence changed during hashing')
    return {'path': str(path.resolve()), 'sha256': expected_sha, 'size_bytes': before.st_size}


def write_new(path, document):
    with Path(path).open('x') as stream:
        os.fchmod(stream.fileno(), 0o600)
        json.dump(document, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def verify_coconut_member(path):
    """Hash original uncompressed bytes without parsing chemistry or extracting."""
    digest = hashlib.sha256()
    with zipfile.ZipFile(path) as archive:
        members = [member for member in archive.infolist()
                   if not member.is_dir() and member.filename.lower().endswith('.csv')]
        require(len(members) == 1 and members[0].filename == COCONUT_MEMBER,
                'COCONUT archive does not contain exactly the pinned single CSV member')
        member = members[0]
        require(member.file_size == COCONUT_MEMBER_BYTES and 0 < member.file_size <= 2_000_000_000,
                'COCONUT member size differs from actual inherited CSV')
        count = 0
        with archive.open(member) as stream:
            while block := stream.read(4 * 1024 * 1024):
                count += len(block)
                require(count <= member.file_size, 'COCONUT member exceeds declared bytes')
                digest.update(block)
    require(count == COCONUT_MEMBER_BYTES and digest.hexdigest() == COCONUT_MEMBER_SHA,
            'COCONUT member actual bytes differ from inherited source identity')
    return {'member': COCONUT_MEMBER, 'size_bytes': count, 'sha256': digest.hexdigest()}


def source_metadata(name, evidence):
    """Read only public license metadata; filenames do not establish versions."""
    metadata = {'coconut': {'snapshot': 'December 2026', 'license': 'CC0-1.0'},
                'massspecgym': {'revision': '018a9542378725cf5620423f930608730c36dd8c',
                               'selected_pool': 'MassSpecGym_retrieval_molecules_4M.tsv',
                               'license': 'MIT declared in dataset card'}}.get(name, {})
    if name in {'lotus', 'npatlas'}:
        data = json.loads(Path(evidence[0]['path']).read_text())['metadata']
        require(data.get('license', {}).get('id') == 'cc-by-4.0', 'Actual Zenodo metadata license differs')
        metadata = {key: data.get(key) for key in ('title', 'version', 'doi', 'publication_date', 'creators')}
        metadata['license'] = 'CC-BY-4.0'
        if name == 'npatlas':
            require(data.get('version') == 'v2024_03', 'Only the pinned old NPAtlas release is permitted')
    elif name == 'chebi':
        text = Path(evidence[1]['path']).read_text()
        require('257' in text and '2026-11-05' in text and 'Attribution 4.0' in text,
                'Actual ChEBI README release/license differs')
        metadata = {'release': '257', 'last_update': '2026-11-05', 'license': 'CC-BY-4.0'}
    return metadata


def prepare(args):
    acquisition_path = Path(args.acquisition)
    receipt = actual(acquisition_path, ACQUISITION_SHA)
    acquired = json.loads(acquisition_path.read_text())
    require(acquired.get('all_sources_completed') is True and acquired.get('errors') == []
            and len(acquired.get('sources', [])) == 6, 'Historical acquisition receipt is incomplete')
    cache = Path(args.cache_root)
    registry = {}
    payloads = {}
    license_count = 0
    for name, (index, filename, license_id) in EXPECTED.items():
        item = acquired['sources'][index]
        require(item.get('source') == name and item.get('status') == 'complete'
                and item.get('license_id') == license_id and Path(item['path']).name == filename,
                'Source record differs from the pinned acquisition receipt')
        payload = actual(cache / filename, item['sha256'], item['size_bytes'])
        evidence = []
        for sidecar in item.get('license_sidecars', []):
            path = cache / 'provenance' / name / Path(sidecar['path']).name
            require(sidecar['license_id'] == license_id, 'Acquired license sidecar label differs')
            evidence.append(actual(path, sidecar['sha256'], sidecar['size_bytes']))
        require(len(evidence) == (2 if name == 'chebi' else 1), 'The complete actual license sidecar set is required')
        license_count += len(evidence)
        registry[name] = {'family': name, 'primary_url': item['provenance_url'], 'sha256': item['sha256'],
            'receipt': receipt, 'receipt_payload_sha_pointer': f'/sources/{index}/sha256',
            'permission_basis': 'permissive_source_license', 'license_evidence': evidence,
            'actual_payload': payload, 'acquisition_record_pointer': f'/sources/{index}',
            'provider_checksum_verified_at_acquisition': item['provider_checksum_verified'],
            'source_metadata': source_metadata(name, evidence)}
        payloads[name] = payload
    require(license_count == 6, 'All six inherited license sidecars must be verified')
    member = verify_coconut_member(payloads['coconut']['path'])
    catalogue = actual(args.catalogue_manifest, CATALOGUE_SHA)
    catalogue_doc = json.loads(Path(catalogue['path']).read_text())
    require(catalogue_doc.get('rows') == 4230315 and catalogue_doc['sources'][0]['name'] == 'coconut'
            and catalogue_doc['sources'][0]['sha256'] == member['sha256']
            and catalogue_doc['sources'][0]['snapshot_metadata']['acquired_sha256'] == payloads['coconut']['sha256'],
            'Actual inherited catalogue does not bind the acquired archive/member identities')
    host_evidence = []
    missing_host_evidence = []
    for topic, expected in HOST_RECEIPTS.items():
        path = Path(args.host_root) / f'topic-{topic}.json'
        if path.exists():
            host_evidence.append(actual(path, expected))
        else:
            missing_host_evidence.append(topic)
    official_path = cache / 'official.zip'
    official_reason = 'actual_official_zip_absent'
    if official_path.exists():
        source = acquired['sources'][0]
        require(source.get('source') == 'official' and source.get('status') == 'complete'
                and source.get('license_id') == 'competition-private', 'Official acquisition scope differs')
        official = actual(official_path, source['sha256'], source['size_bytes'])
        if not missing_host_evidence:
            registry['official_competition'] = {'family': 'official_competition', 'primary_url': source['provenance_url'],
                'sha256': source['sha256'], 'receipt': receipt, 'receipt_payload_sha_pointer': '/sources/0/sha256',
                'permission_basis': 'official_competition_rules', 'license_evidence': [receipt, *host_evidence],
                'actual_payload': official, 'redistribution_scope': 'private_competition',
                'rules_body_available': False,
                'permission_evidence_scope': 'competition-private acquisition origin plus actual organizer source-use rulings; not a captured full competition rules body'}
            official_reason = None
        else:
            official_reason = 'original_host_evidence_incomplete'
    verifier = actual(__file__, sha(__file__))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    inventory_path = output / 'current_verifier_source_inventory.json'
    inventory = {'status': 'CURRENT_READ_ONLY_SOURCE_VERIFIER_INVENTORIED',
        'members': [{'path': verifier['path'], 'sha256': verifier['sha256'], 'size_bytes': verifier['size_bytes']}],
        'original_legacy_pipeline_execution_code_attested': False, 'remote_mapping_executed': False}
    write_new(inventory_path, inventory)
    bridge_path = output / 'coconut_archive_member_readonly_identity_bridge.json'
    bridge = {'status': 'ACTUAL_READ_ONLY_COCONUT_ARCHIVE_MEMBER_IDENTITY_VERIFIED',
        'inputs': {'acquired_archive_sha256': payloads['coconut']['sha256'],
                   'current_verifier_source_sha256': verifier['sha256'],
                   'legacy_catalogue_manifest_sha256': catalogue['sha256']},
        'actual_member': member, 'acquired_archive': payloads['coconut'],
        'legacy_catalogue': catalogue, 'legacy_source_member_sha_pointer': '/sources/0/sha256',
        'member_bytes_match_legacy_source': True, 'archive_extracted_or_source_rows_parsed': False,
        'legacy_pipeline_reexecuted': False, 'historical_execution_code_sha_claimed': False,
        'scope': 'current read-only byte identity verification; not a newly claimed historical pipeline execution receipt',
        'current_verifier': verifier, 'current_verifier_inventory': actual(inventory_path, sha(inventory_path))}
    write_new(bridge_path, bridge)
    seed = {'status': 'INHERITED_PRIMARY_SOURCE_REGISTRY_SEED_ACTUAL_BYTES_VERIFIED',
        'format': 'stage5-inherited-primary-source-registry-seed-v1',
        'source_registry': registry, 'acquisition_manifest': receipt,
        'legacy_catalogue_manifest': catalogue,
        'coconut_readonly_member_identity_bridge': actual(bridge_path, sha(bridge_path)),
        'current_verifier_source_inventory': actual(inventory_path, sha(inventory_path)),
        'meta': {'actual_inherited_public_payloads_hashed': 5,
                 'actual_inherited_license_sidecars_hashed': license_count,
                 'actual_archive_member_stream_hashed': 1,
                 'official_competition_zip_included_as_source_root': 'official_competition' in registry,
                 'official_source_omission_reason': official_reason,
                 'missing_original_host_receipts': missing_host_evidence,
                 'original_host_receipts_verified': len(host_evidence),
                 'no_official_zip_extraction_or_query_gt_parsing': True,
                 'remote_mapping_executed': False, 'actual_dev_bundle_considered': False,
                 'final_compliance_or_legal_certification': False,
                 'legacy_execution_code_binding_available_in_catalogue_manifest': False,
                 'created_at_utc': datetime.now(timezone.utc).isoformat()}}
    target = output / 'inherited_source_registry_seed.json'
    write_new(target, seed)
    return {'status': seed['status'], 'seed': actual(target, sha(target)),
            'public_sources': 5, 'license_sidecars': license_count,
            'official_source_included': 'official_competition' in registry,
            'remote_mapping_executed': False, 'formal_compliance_receipt_created': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--acquisition', type=Path, default=Path('/workspace/kaggle/casmi26/reports/stage3-20261204-preparation/acquisition_manifest.json'))
    parser.add_argument('--cache-root', type=Path, default=Path('/workspace/stage3-downloads'))
    parser.add_argument('--catalogue-manifest', type=Path, default=Path('/workspace/private-autodl/returned-stage4-v10/private_copies/stage4/release/bundle-v9/catalog/manifest.json'))
    parser.add_argument('--host-root', type=Path, default=Path('/workspace/private-autodl/stage5-forward-research'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        result = prepare(args)
    except (ValueError, KeyError, OSError, json.JSONDecodeError, zipfile.BadZipFile) as exc:
        print(json.dumps({'status': 'BLOCKED_INHERITED_SOURCE_REGISTRY_SEED', 'reason': str(exc),
                          'formal_compliance_receipt_created': False}, sort_keys=True))
        return 78
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
