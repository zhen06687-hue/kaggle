#!/usr/bin/env python3
"""Join the ten exact own Stage3 historical training records, without models.

This is a current review of already archived evidence. It does not manufacture
an original per-checkpoint execution-code digest or admit unknown checkpoints.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tarfile

RUN_ID = 'stage3-20261205-recovery1'
RAW_SHA = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
PAYLOAD_SHA = 'dc3a728ed61afefb096578d05b5aa06710707a45a632926b02413a3dcf158d28'
INVENTORY_SHA = '25e15e57870af0aa13cb3b29aef3c044dab5a40d0a9026d94f13fc5660ced93c'
ARCHIVE_MANIFEST_SHA = '060cbf1c6fad688bf0810af3298707abc4d815e1fde7b38aa73301675a642b42'
QUEUE_SHA = '223012c6af9278592553aa54d176d5da915a8a2bd9a239f53d650110bab7c7aa'
ARCHIVE_SHA = 'f42d6a4e4a460d866176eccd5f1e6a375c582079cab8545a91dc8d81170137df'
CODE_SCOPE = 'preserved reproduction sources; original per-checkpoint execution digest absent'
ALLOWLIST = {
    'fold_0_retriever': '4f2d1b1529267600eb086ab92e5ea1a22603e5d0acc6efebb02bd5953ebb5f61',
    'fold_1_retriever': '105c7928e2f637ad43cd2c7802a090383190a60e3482df0d162fb572a4f5fb11',
    'fold_2_retriever': '64b4892caf136a736cf7763287c476e2ee268fa02a7130be560e367217eb5ebf',
    'fold_3_retriever': '6c8bfe86e334f3c59087cbd7168e4429d1ce22fdb30e52b33075cfc325ae6006',
    'fold_4_retriever': 'b960de9a87cce8d9e3016a665c77dbe30af1c5ad2f4524dc4c5798b8d6e68b85',
    'fold_0_formula': '77d9b47f9df8896ce9c59bb94b1d3b66fc2729006fa6ec3082e8516af90e3e61',
    'fold_1_formula': '66c311877b94b229862c84650f02632573290dbabde0bc21d810017608fa9db2',
    'fold_2_formula': '9d8e0942f180be76dc39aae453d2c39c074462d2e8c8ac76067bb4819b0e65d2',
    'fold_3_formula': '3e175079c53fe5e1de60fda3a679b1e8b395a6432f1fe02fc8f494ff3e8dff4d',
    'fold_4_formula': 'a92729fefccdcf01054ff98a15123ca702219576dbac1085b38905ad63bea903',
}
REPRODUCTION_SOURCES = (
    'src/pipeline/stage3.py', 'src/pipeline/stage3_formula.py',
    'src/models/jestr_mist_retriever.py', 'src/models/formula_net.py',
    'src/models/formula_features.py', 'src/models/formula_enum_accel.py',
    'src/chemistry/official_identity.py', 'src/data/spectra.py',
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def actual(path, digest=None, size=None):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'Required actual regular historical evidence is absent')
    before = path.stat()
    require(size is None or before.st_size == size, 'Historical evidence actual size differs')
    observed = sha(path)
    require(digest is None or observed == digest, 'Historical evidence actual SHA differs')
    after = path.stat()
    require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) ==
            (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns), 'Historical evidence changed during review')
    return {'path': str(path.resolve()), 'sha256': observed, 'bytes': before.st_size}


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path, document):
    with Path(path).open('x') as stream:
        os.fchmod(stream.fileno(), 0o600)
        json.dump(document, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def unique(items, predicate, label):
    matches = [(index, item) for index, item in enumerate(items) if predicate(item)]
    require(len(matches) == 1, 'Missing/ambiguous historical ' + label)
    return matches[0]


def leaf_binding(files, name, artifact):
    index, item = unique(files, lambda row: row.get('path') == name, 'public archive leaf')
    require(item['sha256'] == artifact['sha256'] and item['bytes'] == artifact['bytes'],
            'Historical public archive leaf does not bind the actual bytes')
    return index


def review_record(name, wrapper, artifact, inventory, payload, archive):
    require(name in ALLOWLIST, 'Unknown checkpoint is outside the exact ten-entry allowlist')
    fold, kind = int(name.split('_')[1]), name.split('_')[2]
    expected = ALLOWLIST[name]
    training = wrapper['training']
    checkpoint = wrapper['checkpoint']
    provenance = training['training_provenance']
    require(wrapper.get('context') == f'fold_{fold}' and wrapper.get('kind') == kind
            and wrapper.get('used_for_deployment') is True and wrapper.get('production_all_clean') is False,
            'Historical wrapper fold/kind/deployment role differs')
    require(checkpoint.get('sha256') == training.get('checkpoint_sha256') == expected,
            'Checkpoint/wrapper/training SHA mismatch or unknown weight')
    checkpoint_index, inventory_checkpoint = unique(inventory['checkpoints'],
        lambda row: row.get('path') == checkpoint['path'], 'checkpoint inventory row')
    require(inventory_checkpoint == checkpoint and checkpoint.get('role') == 'deployment_checkpoint_hash_only',
            'Historical checkpoint inventory/wrapper binding differs')
    raw = provenance.get('raw_train_sha256')
    require(raw == RAW_SHA and provenance.get('excluded_training_folds') == [fold]
            and wrapper['audit'].get('excluded_training_folds') == [fold],
            'Historical raw source or excluded-fold boundary differs')
    require(provenance.get('training_audit_sha256') == wrapper.get('audit_sha256'), 'Training audit SHA differs')
    evidence_index, report = unique(inventory['evidence_sources'],
        lambda row: row.get('sha256') == wrapper['report_sha256'] and row.get('role') == 'training_report_projected',
        'original report SHA reference')
    require(report['path'].startswith(f'stage3/models/fold_{fold}/{kind}/'), 'Historical report points to another fold/kind')
    _, audit = unique(inventory['evidence_sources'],
        lambda row: row.get('sha256') == wrapper['audit_sha256'] and row.get('role') == 'training_audit_projected',
        'original audit SHA reference')
    require(audit['path'].startswith(f'stage3/models/fold_{fold}/{kind}/'), 'Historical audit points to another fold/kind')
    steps = training.get('optimizer_steps')
    history = training.get('history')
    require(type(steps) is int and steps > 0 and isinstance(history, list) and history,
            'Positive actual recorded optimizer steps/history are required')
    require(all(isinstance(row, dict) and type(row.get('step')) is int and row['step'] >= 0
                and isinstance(row.get('loss'), (int, float)) and math.isfinite(row['loss']) for row in history),
            'Historical training history lacks finite numeric loss/steps')
    if kind == 'retriever':
        require(steps == training['config']['pretrain_steps'] + training['config']['finetune_steps']
                and max(row.get('optimizer_steps', -1) for row in history) == steps,
                'Retriever optimizer total is not bound to recorded training phases')
    else:
        require(steps == training['config']['steps'] and training.get('excluded_training_folds') == [fold]
                and 0 < max(row['step'] for row in history) < steps,
                'Formula optimizer total/history is inconsistent')
        parent = ALLOWLIST[f'fold_{fold}_retriever']
        initialization = provenance['spectrum_initialization']
        require(training.get('init_spectrum_checkpoint_sha256') == initialization.get('checkpoint_sha256') == parent
                and initialization.get('raw_train_sha256') == RAW_SHA
                and initialization.get('excluded_training_folds') == [fold],
                'Formula initialization is not bound to the exact same-fold known own retriever')
    public_name = 'training/' + name + '.json'
    payload_index = leaf_binding(payload['files'], public_name, artifact)
    archive_index = leaf_binding(archive['files'], public_name, artifact)
    return {'checkpoint_sha256': expected, 'wrapper_report_sha256': artifact['sha256'],
        'original_report_sha256': wrapper['report_sha256'], 'kind': kind, 'fold': fold,
        'raw_train_sha256': raw, 'actual_optimizer_steps': steps, 'history_entries': len(history),
        'excluded_training_folds': [fold], 'audit_sha256': wrapper['audit_sha256'],
        'checkpoint_bytes': checkpoint['bytes'], 'code_evidence_scope': CODE_SCOPE,
        'source_checkpoint_path_recorded': checkpoint['path'],
        'wrapper_report': artifact, 'original_report_sha_is_archived_reference_not_rehashed_file': True,
        'checkpoint_bytes_rehashed_by_this_review': False,
        'original_report_bytes_rehashed_by_this_review': False,
        'evidence_pointers': {'inventory_checkpoint': f'/checkpoints/{checkpoint_index}',
            'inventory_original_report': f'/evidence_sources/{evidence_index}',
            'payload_wrapper': f'/files/{payload_index}', 'archive_wrapper': f'/files/{archive_index}'},
        'spectrum_initialization_checkpoint_sha256': ALLOWLIST[f'fold_{fold}_retriever'] if kind == 'formula' else None}


def prepare(args):
    root = Path(args.public_root)
    paths = {'payload_manifest': root/'payload_manifest.json', 'run_inventory': root/'run_inventory.json',
             'archive_manifest': Path(args.archive_manifest), 'queue': Path(args.queue), 'public_archive': Path(args.archive)}
    pins = {'payload_manifest': PAYLOAD_SHA, 'run_inventory': INVENTORY_SHA,
            'archive_manifest': ARCHIVE_MANIFEST_SHA, 'queue': QUEUE_SHA, 'public_archive': ARCHIVE_SHA}
    evidence = {name: actual(path, pins[name]) for name, path in paths.items()}
    payload, inventory, archive, queue = (read(paths[name]) for name in ('payload_manifest', 'run_inventory', 'archive_manifest', 'queue'))
    require(all(doc.get('run_id') == RUN_ID for doc in (payload, inventory, archive, queue)), 'Historical run IDs differ')
    require(archive.get('status') == 'STAGE3_ARCHIVE_COMPLETED' and archive.get('checkpoint_bytes_returned') is False,
            'Actual archive scope does not match the known public hash-only return')
    require(queue['verified_archive_receipt']['archive_sha256'] == archive['archive']['sha256'] == ARCHIVE_SHA
            and queue['verified_archive_receipt']['archive_bytes'] == archive['archive']['bytes'] == evidence['public_archive']['bytes'],
            'Queue/archive return binding differs')
    leaf_binding(archive['files'], 'payload_manifest.json', evidence['payload_manifest'])
    leaf_binding(archive['files'], 'run_inventory.json', evidence['run_inventory'])
    leaf_binding(payload['files'], 'run_inventory.json', evidence['run_inventory'])
    deployed = [row for row in inventory['checkpoints'] if row.get('used_for_deployment') is True]
    require(len(deployed) == 10 and {row['sha256'] for row in deployed} == set(ALLOWLIST.values()),
            'Historical deployment roster differs from the exact ten known checkpoints')
    records = {}
    critical = {'payload_manifest.json': evidence['payload_manifest'], 'run_inventory.json': evidence['run_inventory']}
    for name in sorted(ALLOWLIST):
        path = root/'training'/(name+'.json')
        wrapper_evidence = actual(path)
        wrapper = read(path)
        records[name] = review_record(name, wrapper, wrapper_evidence, inventory, payload, archive)
        critical['training/'+name+'.json'] = wrapper_evidence
    with tarfile.open(args.archive, 'r:gz') as archive_stream:
        members = archive_stream.getmembers()
        for name, artifact in critical.items():
            matches = [row for row in members if row.name == name and row.isfile()]
            require(len(matches) == 1 and matches[0].size == artifact['bytes'], 'Public return archive lacks the unique critical evidence leaf')
            with archive_stream.extractfile(matches[0]) as stream:
                require(hashlib.file_digest(stream, 'sha256').hexdigest() == artifact['sha256'],
                        'Actual public return archive member differs from the current evidence leaf')
    source_root = Path(args.reproduction_source_root)
    members = [{**actual(source_root/name), 'path': name} for name in REPRODUCTION_SOURCES]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    source_inventory = {'status': 'PRESERVED_STAGE3_REPRODUCTION_SOURCES_CURRENTLY_INVENTORIED',
        'source_root': str(source_root.resolve()), 'members': members, 'code_evidence_scope': CODE_SCOPE,
        'original_per_checkpoint_execution_code_digest_available': False,
        'current_source_digest_inserted_into_original_report': False, 'remote_mapping_executed': False}
    source_path = output/'preserved_stage3_reproduction_sources_inventory.json'
    write_new(source_path, source_inventory)
    receipt = {'status': 'KNOWN_TEN_OWN_STAGE3_HISTORICAL_TRAINING_SOURCE_RECORDS_REVIEWED',
        'format': 'stage5-known-stage3-historical-training-review-v1',
        'checkpoints': records, 'exact_known_checkpoint_sha256_allowlist': ALLOWLIST,
        'actual_checkpoint_records': len(records), 'archived_public_evidence': evidence,
        'preserved_reproduction_source_inventory': actual(source_path),
        'code_evidence_scope': CODE_SCOPE,
        'original_per_checkpoint_execution_code_digest_available': False,
        'checkpoint_bytes_rehashed_by_this_review': False, 'raw_training_rows_parsed': False,
        'models_loaded_or_executed': False, 'network_or_remote_api_used': False,
        'unknown_checkpoints_admitted_by_path_prefix': False,
        'remote_mapping_executed': False, 'formal_compliance_receipt_created': False,
        'scope': 'current bounded evidence join of archived own-training records; not an original execution receipt or independent historical byte re-training',
        'review_helper_sha256': sha(__file__), 'created_at_utc': datetime.now(timezone.utc).isoformat()}
    target = output/'known_stage3_training_source_review.json'
    write_new(target, receipt)
    return {'status': receipt['status'], 'receipt': actual(target), 'exact_checkpoint_records': len(records),
        'formal_compliance_receipt_created': False, 'original_execution_digest_available': False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--public-root', type=Path, default=Path('/workspace/kaggle/casmi26/reports/stage3-20261205-recovery1/verified_archive'))
    p.add_argument('--queue', type=Path, default=Path('/workspace/private-autodl/queue_recovery1.json'))
    p.add_argument('--archive-manifest', type=Path, default=Path('/workspace/private-autodl/returned-recovery1/stage3-20261205-recovery1-archive_manifest.json'))
    p.add_argument('--archive', type=Path, default=Path('/workspace/private-autodl/returned-recovery1/stage3-20261205-recovery1-f42d6a4e4a460d86.tar.gz'))
    p.add_argument('--reproduction-source-root', type=Path, default=Path('/workspace/private-autodl/frozen-stage4-source12/casmi26'))
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    try:
        result = prepare(args)
    except (ValueError, KeyError, OSError, tarfile.TarError) as exc:
        print(json.dumps({'status': 'BLOCKED_KNOWN_STAGE3_SOURCE_REVIEW', 'reason': str(exc),
                          'formal_compliance_receipt_created': False}, sort_keys=True))
        return 78
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
