#!/usr/bin/env python3
"""Verify cached original-author source/weight bytes without loading a model.

This is a present-time cache verification, not a new acquisition, inference run,
legal certification, or approval for a yet nonexistent production bundle.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tarfile
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
import zipfile

COMMIT = 'e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6'
ARCHIVE_SHA = 'd67752e5b8b6314d665921afa03e3e22023161cb2fb7e1accc9e2fc442d4ebf5'
ARCHIVE_BYTES = 20603506
TREE_SHA = '9e03117d6e375948d2dddd36ac86a61327b63c40bc544028b2a138c39d24dbe7'
TREE_COUNT = 118
LICENSE_SHA = '611892e1b74471385c70d627fbc8466ba143ff6e92a17e32e9d937da67c62d0c'
README_SHA = '7c971d39e935f46125db2a6859d2f6130996794abeaab4375740bb44ce88529e'
RELEASES = {
    'iceberg_msg_all': {
        'archive': 'iceberg_msg_all.zip', 'bytes': 82167075,
        'sha256': 'aef7d540072f77e8a2ff698874e25868581ec2322dd5dceaac4d7acec3295ea1',
        'source_url': 'https://www.dropbox.com/scl/fo/kwm35ih8tlfnshfrcq8ot/AOeS4M0_v9MhqeEZys9sCRQ?rlkey=f1n6pbzx94g1k2el2wcbmee61&dl=1',
        'checkpoints': {
            'iceberg_generator': {'member': 'gen/best.ckpt', 'path': 'iceberg_msg_all/gen/best.ckpt', 'bytes': 41561570,
                'sha256': '2752e31fb7acbc51ce7c7b4de089fd57dbb66ce93349a4fb8521108ffc933109'},
            'iceberg_intensity': {'member': 'inten_contr/best.ckpt', 'path': 'iceberg_msg_all/inten_contr/best.ckpt', 'bytes': 40603693,
                'sha256': 'b0d87deabc470dfa8379287f443067cfc2bec4999f17ef0f507702b3e4640b5b'}}},
    'glacier_msg': {
        'archive': 'glacier_msg.zip', 'bytes': 181594930,
        'sha256': '85de2ebcaa1d7b65d08b2c0d7945874275ed6129c24bfe70876bc42305eebc77',
        'source_url': 'https://www.dropbox.com/scl/fo/r82eluc6qhm48h9b4xgze/AK_SVKXUOcJlGk8TnC6na9I?rlkey=c4upk39c21h6go4rbzxfmd9jo&dl=1',
        'checkpoints': {
            'glacier': {'member': 'best.ckpt', 'path': 'glacier_msg/best.ckpt', 'bytes': 181594684,
                'sha256': '59c8d1d7f8838fda53282bed99af3988d070f1c9928a4d78d8a96b4d7265dd2a'}}},
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def actual(path, expected, size=None):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'Actual cached regular artifact is absent')
    before = path.stat()
    require(size is None or before.st_size == size, 'Actual cached artifact size differs')
    require(sha(path) == expected, 'Actual cached artifact SHA differs')
    after = path.stat()
    require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) ==
            (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns), 'Cached artifact changed during verification')
    return {'path': str(path.resolve()), 'sha256': expected, 'bytes': before.st_size}


def write_new(path, document):
    with Path(path).open('x') as stream:
        os.fchmod(stream.fileno(), 0o600)
        json.dump(document, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def canonical_download_url(value):
    parsed = urlsplit(value)
    require(parsed.scheme == 'https' and parsed.hostname == 'www.dropbox.com'
            and parsed.path.startswith('/scl/fo/') and not parsed.username and not parsed.password,
            'Weight source is not an original-author public Dropbox folder link')
    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    require(set(query) <= {'rlkey', 'st', 'dl'} and query.get('rlkey'), 'Unexpected author link query schema')
    # The README's st value is a UI/share hint; dl=1 requests the same folder ZIP.
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, urlencode({'rlkey': query['rlkey'], 'dl': '1'}), ''))


def verify_cached_release(name, root, readme_text):
    require(name in RELEASES, 'Unknown/unreviewed forward weight release')
    spec = RELEASES[name]
    urls = re.findall(r'https://www\.dropbox\.com/[^\s)<>]+', readme_text)
    matching = sorted({url for url in urls if canonical_download_url(url) == spec['source_url']})
    require(matching, 'Exact source folder/rlkey is not linked by the pinned original-author README')
    archive = actual(Path(root)/spec['archive'], spec['sha256'], spec['bytes'])
    checkpoints = {}
    with zipfile.ZipFile(archive['path']) as zipped:
        names = [member.filename for member in zipped.infolist() if not member.is_dir()]
        expected_ckpt_members = {entry['member'] for entry in spec['checkpoints'].values()}
        require({name for name in names if name.endswith('.ckpt')} == expected_ckpt_members,
                'Unknown checkpoint member in the reviewed source ZIP')
        require(all(names.count(member) == 1 for member in expected_ckpt_members), 'Duplicate source checkpoint member')
        for component, entry in spec['checkpoints'].items():
            checkpoint = actual(Path(root)/entry['path'], entry['sha256'], entry['bytes'])
            info = zipped.getinfo(entry['member'])
            require(info.file_size == entry['bytes'], 'ZIP checkpoint size differs from cached artifact')
            with zipped.open(info) as stream:
                member_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
            require(member_sha == entry['sha256'], 'ZIP checkpoint bytes differ from the verified cached file')
            checkpoints[component] = {**checkpoint, 'source_url': spec['source_url'],
                'author_readme_source_urls': matching, 'archive_sha256': archive['sha256'],
                'archive_member': entry['member'], 'zip_member_sha256': member_sha,
                'author_commit': COMMIT, 'model_loaded_or_executed': False}
        license_files = [name for name in names if Path(name).name.lower().startswith(('license', 'copying'))]
    return checkpoints, {**archive, 'source_url': spec['source_url'], 'author_readme_source_urls': matching,
        'readme_link_normalization': 'same folder and rlkey; omit UI st query; set dl=1 for folder ZIP',
        'separate_weight_license_files': license_files,
        'license_note': 'No separate weight LICENSE is invented; original-author repository MIT, README open-source declaration and specific host MSG allowance are distinct evidence.'}


def verify_author_source(root, archive_path):
    root = Path(root)
    archive = actual(archive_path, ARCHIVE_SHA, ARCHIVE_BYTES)
    license_ = actual(root/'LICENSE', LICENSE_SHA)
    readme = actual(root/'README.md', README_SHA)
    code = sorted(p for p in (root/'src/ms_pred').rglob('*') if p.is_file() and p.suffix in {'.py', '.pyx'})
    require(len(code) == TREE_COUNT, 'Pinned author source file count differs')
    tree = hashlib.sha256()
    for file in code:
        require(not file.is_symlink(), 'Symlinked author source is forbidden')
        tree.update(file.relative_to(root).as_posix().encode() + b'\0')
        tree.update(bytes.fromhex(sha(file)))
    require(tree.hexdigest() == TREE_SHA, 'Pinned complete author source tree differs')
    prefix = 'ms-pred-' + COMMIT + '/'
    members = []
    with tarfile.open(archive['path'], 'r:gz') as source:
        all_members = source.getmembers()
        chosen = [m for m in all_members if m.isfile() and m.name.startswith(prefix)
                  and (m.name[len(prefix):].startswith('src/ms_pred/') or m.name[len(prefix):] in {'LICENSE', 'README.md'})]
        require(len({m.name for m in chosen}) == len(chosen), 'Duplicate original-author archive member')
        for member in sorted(chosen, key=lambda x: x.name):
            relative = member.name[len(prefix):]
            path = root/relative
            require(path.is_file() and not path.is_symlink(), 'Cached source member missing or symlinked')
            with source.extractfile(member) as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            actual(path, digest, member.size)
            members.append({'path': relative, 'sha256': digest, 'bytes': member.size})
    require({p.relative_to(root).as_posix() for p in code} <= {m['path'] for m in members},
            'A runtime source member lacks original archive membership')
    return archive, license_, readme, members


def prepare(args):
    root = Path(args.research_root)
    source_root = root/'source'/('ms-pred-' + COMMIT)
    archive, license_, readme, members = verify_author_source(source_root, root/'ms-pred-e2fc3a9.tar.gz')
    text = (source_root/'README.md').read_text()
    checkpoints = {}
    archives = {}
    for release in RELEASES:
        verified, zip_proof = verify_cached_release(release, root, text)
        checkpoints.update(verified)
        archives[release] = zip_proof
    require(set(checkpoints) == {'iceberg_generator', 'iceberg_intensity', 'glacier'}, 'Exactly the three reviewed production checkpoints are required')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    inventory = {'status': 'CACHED_ORIGINAL_AUTHOR_SOURCE_MEMBERS_BYTE_VERIFIED',
        'format': 'stage5-original-author-source-inventory-v1', 'author_archive_sha256': archive['sha256'],
        'author_commit': COMMIT, 'author_source_root': str(source_root.resolve()),
        'runtime_source_tree_sha256': TREE_SHA, 'runtime_source_files': TREE_COUNT,
        'members': members, 'author_license': license_, 'author_readme': readme,
        'remote_mapping_executed': False, 'model_loaded_or_executed': False,
        'cached_bytes_verified_now_not_redownloaded': True}
    inventory_path = output/'author_inventory.json'
    write_new(inventory_path, inventory)
    acquisition = {'status': 'CACHED_OFFICIAL_AUTHOR_FORWARD_SOURCE_AND_WEIGHTS_BYTE_VERIFIED',
        'format': 'stage5-cached-author-forward-acquisition-verification-v1',
        'author_archive_sha256': archive['sha256'], 'author_commit': COMMIT,
        'author_archive': {**archive, 'source_url': 'https://codeload.github.com/coleygroup/ms-pred/tar.gz/' + COMMIT},
        'author_license': license_, 'author_readme': readme,
        'author_repository_url': 'https://github.com/coleygroup/ms-pred/tree/' + COMMIT,
        'author_inventory': actual(inventory_path, sha(inventory_path)),
        'runtime_source_tree_sha256': TREE_SHA, 'runtime_source_files': TREE_COUNT,
        'checkpoints': checkpoints, 'archives': archives,
        'network_or_remote_api_used': False, 'model_loaded_or_executed': False,
        'cached_bytes_verified_now_not_redownloaded': True, 'remote_mapping_executed': False,
        'independent_weight_specific_license_document_claimed': False,
        'formal_compliance_receipt_created': False,
        'verification_helper_sha256': sha(__file__),
        'created_at_utc': datetime.now(timezone.utc).isoformat()}
    target = output/'official_forward_acquisition_verified.json'
    write_new(target, acquisition)
    return {'status': acquisition['status'], 'author_inventory': actual(inventory_path, sha(inventory_path)),
        'official_forward_acquisition': actual(target, sha(target)), 'runtime_source_files': TREE_COUNT,
        'verified_production_checkpoints': len(checkpoints), 'verified_weight_archives': len(archives),
        'remote_mapping_executed': False, 'formal_compliance_receipt_created': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--research-root', type=Path, default=Path('/workspace/private-autodl/stage5-forward-research'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        result = prepare(args)
    except (ValueError, KeyError, OSError, tarfile.TarError, zipfile.BadZipFile) as exc:
        print(json.dumps({'status': 'BLOCKED_ORIGINAL_AUTHOR_SOURCE_SEED', 'reason': str(exc),
                          'formal_compliance_receipt_created': False}, sort_keys=True))
        return 78
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
