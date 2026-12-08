#!/usr/bin/env python3
"""Install one Git-pinned missing LICENSE as an explicit nonnumeric supplement.

Root-only local filesystem operation. No remote/API/Git/queue/GPU action. The
original 347-member R8 inventory/archive and every declared source byte remain
unchanged; this script never calls the supplement a sealed 348th source member.
An interrupted install needs Root reconciliation and is never automatically
resumed, retried or rolled back.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import stat

ROOT = Path('/root/autodl-tmp/casmi26/stage5')
SOURCE = ROOT / 'source/repo-r8/casmi26'
INVENTORY = ROOT / 'source/stage5-source-r8.inventory.json'
ARCHIVE = ROOT / 'source/stage5-source-r8.tar.gz'
RECEIPT_ROOT = ROOT / 'provenance/r8-license-supplement-v1'
INVENTORY_SHA = '99ec141b7f5a88eeca12fb70a5d29e8fc33237fe39e5c29cbcc40f1e1d163935'
ARCHIVE_SHA = 'd78ca8d4a871d1a7378acd41a717831bd28bc397b23a9e16076c6b72dfce8636'
LICENSE_SHA = 'b5f001e7a565f35d6f531f17748a31aed35f144b91439d9c17bc48140b94251f'
LICENSE_BLOB_SHA1 = 'd501454ce33cb6bca92169218e62777435b0e7cf'
LICENSE_SIZE = 1085
GIT_COMMIT_SHA1 = 'aaab373e0954f1ce80e5a987ef20f0e2db67dc8d'
GIT_PROVENANCE_SHA = '20310c2410d1f33606d7507678acc20b992b8f8a74403d5491542a26dc39b5a7'
APPROVED_UID = 0
PHASE = 'stage5-r8-license-supplement-v1'
SHA = re.compile(r'[a-f0-9]{64}')
COMMIT = re.compile(r'[a-f0-9]{40}')


def need(value, reason):
    if not value: raise ValueError(reason)


def now(): return datetime.now(timezone.utc).isoformat()


def stat_record(path):
    s = Path(path).lstat()
    return {'device': s.st_dev, 'inode': s.st_ino, 'size_bytes': s.st_size,
        'mtime_ns': s.st_mtime_ns, 'ctime_ns': s.st_ctime_ns, 'uid': s.st_uid,
        'mode': stat.S_IMODE(s.st_mode), 'nlink': s.st_nlink}


def no_symlink_path(path, *, allow_missing_leaf=False):
    path = Path(path)
    need(path.is_absolute(), 'absolute_physical_path_required')
    for p in [*reversed(path.parents), path]:
        if not p.exists() and not p.is_symlink():
            need(allow_missing_leaf and p == path, 'missing_approved_physical_path')
            continue
        need(not p.is_symlink(), 'symlink_in_approved_physical_path')


def actual(path, expected=None, *, size=None):
    path = Path(path); no_symlink_path(path)
    s = path.lstat()
    need(stat.S_ISREG(s.st_mode) and s.st_uid == APPROVED_UID, 'approved_owner_regular_input_required')
    before = stat_record(path)
    with path.open('rb') as f: digest = hashlib.file_digest(f, 'sha256').hexdigest()
    need(before == stat_record(path), 'input_changed_during_full_SHA')
    need(expected is None or digest == expected, 'actual_input_SHA_mismatch')
    need(size is None or s.st_size == size, 'actual_input_size_mismatch')
    return {'path': str(path), 'sha256': digest, 'size_bytes': s.st_size, 'stat': before}


def pairs(items):
    result = {}
    for key, value in items:
        need(key not in result, 'duplicate_JSON_key'); result[key] = value
    return result


def read(path):
    return json.loads(Path(path).read_bytes(), object_pairs_hook=pairs,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite_JSON')))


def fsync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try: os.fsync(fd)
    finally: os.close(fd)


def bytes_json(doc):
    return (json.dumps(doc, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()


def durable_new(path, body, mode=0o600):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    with os.fdopen(fd, 'wb') as f:
        os.fchmod(f.fileno(), mode)
        f.write(body); f.flush(); os.fsync(f.fileno())
    fsync_directory(Path(path).parent)


def snapshot():
    inv = actual(INVENTORY, INVENTORY_SHA)
    archive = actual(ARCHIVE, ARCHIVE_SHA)
    rows = read(INVENTORY)
    need(isinstance(rows, dict) and len(rows) == 347 and 'casmi26/LICENSE' not in rows,
        'original_exact_347_inventory_without_LICENSE_required')
    no_symlink_path(SOURCE)
    need(SOURCE.is_dir() and SOURCE.stat().st_uid == APPROVED_UID, 'approved_R8_source_directory_required')
    files = {}
    for name, r in rows.items():
        need(isinstance(name, str) and name.startswith('casmi26/') and '\\' not in name,
            'invalid_original_inventory_member')
        relative = name[len('casmi26/'):]
        need(relative and not relative.startswith('/') and all(x not in {'', '.', '..'} for x in relative.split('/')),
            'unsafe_original_inventory_member')
        need(isinstance(r, dict) and SHA.fullmatch(str(r.get('sha256'))), 'original_inventory_SHA_required')
        size = r.get('size_bytes', r.get('bytes'))
        need(type(size) is int and size >= 0, 'original_inventory_size_required')
        files[name] = actual(SOURCE / relative, r['sha256'], size=size)
    return {'inventory': inv, 'archive': archive, 'files': files}


def validate_git_input(staged, provenance_path, provenance_sha):
    need(provenance_sha == GIT_PROVENANCE_SHA, 'pinned_actual_Git_provenance_SHA_required')
    license_record = actual(staged, LICENSE_SHA, size=LICENSE_SIZE)
    need(not Path(staged).is_relative_to(SOURCE), 'staged_supplement_must_be_outside_original_source')
    need(license_record['stat']['nlink'] == 1, 'EXCL_staged_supplement_single_link_required')
    blob_sha = hashlib.sha1(b'blob '+str(LICENSE_SIZE).encode()+b'\0'+Path(staged).read_bytes()).hexdigest()
    need(blob_sha == LICENSE_BLOB_SHA1, 'Git_blob_bytes_mismatch')
    provenance_record = actual(provenance_path, provenance_sha)
    need(provenance_record['size_bytes'] <= 65536, 'bounded_Git_provenance_required')
    provenance = read(provenance_path)
    need(provenance.get('format') == 'stage5-git-tracked-license-source-v1'
        and provenance.get('git_commit_sha1') == GIT_COMMIT_SHA1
        and provenance.get('git_blob_sha1') == LICENSE_BLOB_SHA1
        and provenance.get('tracked_path') == 'casmi26/LICENSE'
        and provenance.get('file_sha256') == LICENSE_SHA
        and provenance.get('size_bytes') == LICENSE_SIZE
        and provenance.get('tracked_regular_file') is True
        and provenance.get('commit_blob_binding_verified') is True,
        'actual_Root_Git_commit_blob_file_binding_required')
    return license_record, provenance_record, provenance


def preflight(args):
    target = SOURCE / 'LICENSE'
    no_symlink_path(target, allow_missing_leaf=True)
    need(not target.exists() and not target.is_symlink(), 'LICENSE_must_be_absent_no_overwrite')
    need(not RECEIPT_ROOT.exists() and not RECEIPT_ROOT.is_symlink(), 'one_shot_receipt_scope_already_exists')
    no_symlink_path(RECEIPT_ROOT.parent)
    license_record, git_receipt, git_doc = validate_git_input(args.staged_license,
        args.git_provenance_receipt, args.git_provenance_sha256)
    before = snapshot()
    return {'status': 'READ_ONLY_LICENSE_SUPPLEMENT_PREFLIGHT_VERIFIED', 'phase_id': PHASE,
        'checked_at_utc': now(), 'original_R8_sealed_member_count': 347,
        'supplement_installed': False, 'source': str(SOURCE),
        'staged_license': license_record, 'git_provenance_receipt': git_receipt,
        'git_commit_sha1': git_doc['git_commit_sha1'], 'git_blob_sha1': LICENSE_BLOB_SHA1,
        'original_snapshot': before, 'installer_source': actual(Path(__file__))}


def install(args):
    checked = preflight(args)
    # Exclusive creation of the entire independent receipt scope is the lock.
    # No old phase is reused, and even an early failure requires reconciliation.
    RECEIPT_ROOT.mkdir(mode=0o700, exist_ok=False)
    fsync_directory(RECEIPT_ROOT.parent)
    durable_new(RECEIPT_ROOT/'intent.json', bytes_json(checked))
    target = SOURCE/'LICENSE'
    installed = False
    try:
        # Revalidate all declared source bytes/stat and staged Git source after
        # acquiring the exclusive phase, before changing the single target.
        need(snapshot() == checked['original_snapshot'], 'original_source_changed_after_preflight')
        lic, git, _ = validate_git_input(args.staged_license, args.git_provenance_receipt,
            args.git_provenance_sha256)
        need(lic == checked['staged_license'] and git == checked['git_provenance_receipt'],
            'staged_Git_inputs_changed_after_preflight')
        durable_new(target, Path(args.staged_license).read_bytes(), mode=0o644)
        installed = True
        target_record = actual(target, LICENSE_SHA, size=LICENSE_SIZE)
        need(target_record['stat']['nlink'] == 1, 'new_LICENSE_must_be_its_own_regular_leaf')
        after = snapshot()
        need(after == checked['original_snapshot'], 'original_347_source_or_manifest_or_archive_changed')
        result = {'format': 'stage5-r8-license-supplement-installation-actual-v1',
            'status': 'ACTUAL_GIT_PINNED_LICENSE_SUPPLEMENT_INSTALLED', 'phase_id': PHASE,
            'completed_at_utc': now(), 'original_R8_sealed_member_count': 347,
            'separate_nonnumeric_legal_supplement_count': 1,
            'original_inventory_rewritten': False, 'original_archive_rewritten': False,
            'all_347_original_source_files_full_SHA_and_stat_unchanged': True,
            'models_policy_tensor_runtime_CV_or_score_data_changed': False,
            'sealed_original_claimed_as_348_members': False,
            'license': target_record, 'git_commit_sha1': checked['git_commit_sha1'],
            'git_blob_sha1': LICENSE_BLOB_SHA1, 'git_provenance_receipt': checked['git_provenance_receipt'],
            'original_inventory': after['inventory'], 'original_archive': after['archive'],
            'original_347_snapshot_before_and_after_sha256': hashlib.sha256(bytes_json(after)).hexdigest(),
            'installer_source': checked['installer_source'], 'intent': actual(RECEIPT_ROOT/'intent.json'),
            'scope': 'Restore one previously Git-tracked extensionless MIT LICENSE omitted by the source freezer. Original sealed 347 members remain exact. No numerical/scientific execution success is inferred.',
            'full_CV_native400_Kaggle_or_compliance_success_claimed': False,
            'success_acceptance_requires_actual_exit_zero_and_no_failure_receipt': True,
            'failure_actual_receipt_has_precedence_over_this_file': True}
        durable_new(RECEIPT_ROOT/'installation_actual.json', bytes_json(result))
        return result
    except Exception as exc:
        # Retain any installed/partially-written LICENSE and all evidence. Never
        # delete, retry, claim rollback, or mark this failed one-shot successful.
        failure = {'status': 'FAILED_ROOT_RECONCILIATION_REQUIRED', 'phase_id': PHASE,
            'failed_at_utc': now(), 'error_class': type(exc).__name__, 'reason': str(exc),
            'target_created_or_present': target.exists() or target.is_symlink(),
            'completed_file_and_directory_fsync': installed, 'success_claimed': False,
            'automatic_retry_or_rollback_performed': False}
        try: durable_new(RECEIPT_ROOT/'failure_actual.json', bytes_json(failure))
        except Exception: pass
        raise


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('preflight','install'))
    p.add_argument('--staged-license', type=Path, required=True)
    p.add_argument('--git-provenance-receipt', type=Path, required=True)
    p.add_argument('--git-provenance-sha256', required=True)
    a=p.parse_args(argv);os.umask(0o077)
    try:
        result=preflight(a) if a.mode=='preflight' else install(a)
        print(json.dumps({k: result[k] for k in ('status','phase_id')}, sort_keys=True))
        return 0
    except Exception as exc:
        print(json.dumps({'status':'LICENSE_SUPPLEMENT_BLOCKED_OR_FAILED', 'error_class':type(exc).__name__,
            'reason':str(exc), 'scientific_success_claimed':False},sort_keys=True));return 78


if __name__=='__main__': raise SystemExit(main())
