#!/usr/bin/env python3
"""Hash the official training ZIP member as binary bytes, without parsing rows.

No extraction, Parquet reader, model, query lookup or semantic data processing is
performed. This is a current read-only identity bridge, not a historical run.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import zipfile

ACQUISITION_SHA = '29bb152a2c0dca86c61133d6cf98f19f26208da2c65a87f2ed9796e925fefe3b'
ZIP_SHA = '5f5c9bfd730090e5ab78313a2643a4492e8e2d9c9c03f0b2c734e934b51e7b45'
ZIP_BYTES = 3032290079
TRAIN_SHA = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
TRAIN_BYTES = 3033286496


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def actual(path, digest, size=None):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'Actual regular official source/evidence is absent')
    before = path.stat()
    require(size is None or before.st_size == size, 'Actual official source size differs')
    require(sha(path) == digest, 'Actual official source SHA differs')
    after = path.stat()
    require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) ==
            (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns), 'Official source changed during hashing')
    return {'path': str(path.resolve()), 'sha256': digest, 'size_bytes': before.st_size}


def write(path, doc):
    with Path(path).open('x') as stream:
        os.fchmod(stream.fileno(), 0o600)
        json.dump(doc, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def prepare(args):
    acquisition = actual(args.acquisition, ACQUISITION_SHA)
    source = json.loads(Path(args.acquisition).read_text())
    declared = source['sources'][0]
    require(declared['source'] == 'official' and declared['status'] == 'complete'
            and declared['sha256'] == ZIP_SHA and declared['size_bytes'] == ZIP_BYTES,
            'Historical receipt does not bind the actual official ZIP')
    train_rows = [(i, row) for i, row in enumerate(source['official_raw_files'])
                  if Path(row['path']).name == 'train.parquet']
    require(len(train_rows) == 1 and train_rows[0][1]['sha256'] == TRAIN_SHA
            and train_rows[0][1]['size_bytes'] == TRAIN_BYTES,
            'Historical receipt does not uniquely bind the training member')
    archive = actual(args.archive, ZIP_SHA, ZIP_BYTES)
    count = 0
    digest = hashlib.sha256()
    with zipfile.ZipFile(args.archive) as zipped:
        members = [member for member in zipped.infolist() if member.filename == 'train.parquet' and not member.is_dir()]
        require(len(members) == 1 and members[0].file_size == TRAIN_BYTES, 'ZIP does not uniquely contain the expected training member')
        with zipped.open(members[0]) as stream:
            while block := stream.read(4 * 1024 * 1024):
                count += len(block)
                require(count <= TRAIN_BYTES, 'Official training member exceeds expected bytes')
                digest.update(block)
    require(count == TRAIN_BYTES and digest.hexdigest() == TRAIN_SHA, 'Official training member byte SHA differs')
    verifier = actual(__file__, sha(__file__))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    inventory = {'status': 'CURRENT_READ_ONLY_BINARY_VERIFIER_INVENTORIED',
        'members': [{'path': verifier['path'], 'sha256': verifier['sha256'], 'bytes': verifier['size_bytes']}],
        'historical_pipeline_execution_code_attested': False}
    inventory_path = output/'current_verifier_source_inventory.json'
    write(inventory_path, inventory)
    bridge = {'status': 'ACTUAL_READ_ONLY_OFFICIAL_ZIP_TRAIN_MEMBER_IDENTITY_VERIFIED',
        'format': 'stage5-readonly-official-training-byte-bridge-v1',
        'inputs': {'primary_zip_sha256': ZIP_SHA, 'current_verifier_source_sha256': verifier['sha256'],
                   'acquisition_manifest_sha256': acquisition['sha256']},
        'actual_member': {'path': 'train.parquet', 'sha256': TRAIN_SHA, 'size_bytes': count},
        'original_acquisition_record_sha_pointer': f'/official_raw_files/{train_rows[0][0]}/sha256',
        'actual_acquisition_manifest': acquisition, 'actual_primary_zip': archive,
        'current_verifier': verifier, 'current_verifier_inventory': actual(inventory_path, sha(inventory_path)),
        'archive_extracted': False, 'parquet_or_query_gt_rows_parsed': False,
        'query_identifiers_or_smiles_or_labels_exported': False, 'model_loaded_or_executed': False,
        'network_or_remote_api_used': False, 'remote_mapping_executed': False,
        'legacy_pipeline_reexecuted': False, 'historical_execution_code_sha_claimed': False,
        'scope': 'current read-only binary identity verification; not a historical execution or competition-rules approval',
        'created_at_utc': datetime.now(timezone.utc).isoformat()}
    path = output/'official_zip_train_member_readonly_identity_bridge.json'
    write(path, bridge)
    return {'status': bridge['status'], 'bridge': actual(path, sha(path)),
        'raw_rows_parsed': False, 'remote_mapping_executed': False, 'formal_compliance_receipt_created': False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--acquisition', type=Path, default=Path('/workspace/kaggle/casmi26/reports/stage3-20261204-preparation/acquisition_manifest.json'))
    p.add_argument('--archive', type=Path, default=Path('/workspace/stage3-downloads/official.zip'))
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    try:
        result = prepare(a)
    except (ValueError, KeyError, OSError, zipfile.BadZipFile) as exc:
        print(json.dumps({'status': 'BLOCKED_OFFICIAL_TRAIN_MEMBER_BYTE_BRIDGE', 'reason': str(exc)}, sort_keys=True))
        return 78
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
