#!/usr/bin/env python3
"""Relocate ten gzip ancestry witnesses without decoding or changing bytes.

The data producer remains the original ancestry producer. This helper creates a
new delivery layout and a separate serializer/relocation receipt. It performs
no training, model loading, network/API/Git, or mutation of existing outputs.
An actual zero process exit and absence of relocation_failed.json are required
in addition to the final receipt; a candidate JSON alone is not job success.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat

FORMAT='casmi26-stage5-historical-membership-ancestry-v1'
ORIGINAL_MANIFEST_SHA256='e707ca58222936b1498c7e7ecb5dcd3de693551546bcc485b46f8656d8b0830c'
HEX=re.compile('[0-9a-f]{64}')

def need(value,reason):
    if not value:raise ValueError(reason)

def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def safe(name):
    need(isinstance(name,str) and bool(name),'nonempty_relative_asset_path_required')
    p=PurePosixPath(name)
    need(not p.is_absolute() and p.as_posix()==name and '..' not in p.parts
        and '.' not in p.parts and '\\' not in name,'normalized_relative_asset_path_required')
    return name

def pool_paths():
    return {f'fold_{fold}/{kind}_pool.json.gz' for fold in range(5) for kind in ('parent','child')}

def expected_paths():
    return pool_paths() | {f'fold_{fold}/{kind}_{role}.json' for fold in range(5)
        for kind in ('parent','child') for role in ('report','audit')} | {'reference_official_keys.npy'}

def transform(document):
    """Return (new document, exact old->new ten-path map), changing paths only."""
    need(isinstance(document,dict) and document.get('format')==FORMAT,'exact_ancestry_manifest_format_required')
    files=document.get('files');folds=document.get('folds')
    need(isinstance(files,dict) and set(files)==expected_paths(),'exact_thirty_one_original_ancestry_paths_required')
    for name,row in files.items():
        safe(name);need(isinstance(row,dict) and HEX.fullmatch(row.get('sha256',''))
            and type(row.get('size_bytes')) is int and row['size_bytes']>=0,'actual_asset_SHA_and_size_required')
    need(isinstance(folds,list) and len(folds)==5
        and all(isinstance(row,dict) and type(row.get('fold')) is int for row in folds)
        and {row['fold'] for row in folds}==set(range(5)),'exact_five_original_fold_records_required')
    need(document.get('reference_official_keys')=='reference_official_keys.npy','original_reference_path_required')
    mapping={name:name+'.bin' for name in sorted(pool_paths())}
    new=copy.deepcopy(document)
    new['files']={mapping.get(name,name):copy.deepcopy(row) for name,row in files.items()}
    for row in new['folds']:
        fold=row['fold']
        for kind in ('parent','child'):
            key=kind+'_pool';old=f'fold_{fold}/{kind}_pool.json.gz'
            need(row.get(key)==old,'original_fold_pool_path_not_exact')
            row[key]=mapping[old]
    # Reversing the delivery path mapping must recreate every original field.
    reverse={new_name:old for old,new_name in mapping.items()};restored=copy.deepcopy(new)
    restored['files']={reverse.get(name,name):row for name,row in restored['files'].items()}
    for row in restored['folds']:
        for kind in ('parent','child'):row[kind+'_pool']=reverse[row[kind+'_pool']]
    need(restored==document,'scientific_manifest_field_changed_during_delivery_relocation')
    return new,mapping

def unique_object(pairs):
    result={}
    for key,value in pairs:
        need(key not in result,'duplicate_JSON_field_rejected');result[key]=value
    return result

def read(path):
    value=json.loads(Path(path).read_bytes(),object_pairs_hook=unique_object)
    need(isinstance(value,dict),'actual_JSON_object_required');return value

def fsync_directory(path):
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)

def write_new(path,value):
    p=Path(path);need(not p.exists() and not p.is_symlink(),'preserve_existing_delivery_file')
    raw=(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'wb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
    fsync_directory(p.parent)
    return {'path':str(p),'sha256':sha(p),'size_bytes':p.stat().st_size}

def checked_file(root,name,row):
    safe(name);path=root/name
    for component in (path,*path.parents):
        if component==root:break
        need(not component.is_symlink(),'source_member_symlink_rejected')
    before=path.stat();need(stat.S_ISREG(before.st_mode),'actual_regular_source_asset_required')
    need(before.st_size==row['size_bytes'] and sha(path)==row['sha256'],'actual_source_asset_SHA_or_size_mismatch')
    after=path.stat();fingerprint=(before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)
    need(fingerprint==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns),'source_asset_changed_during_read')
    return path,fingerprint

def same_source(path,fingerprint):
    s=path.stat();need(not path.is_symlink() and (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)==fingerprint,
        'original_source_identity_or_bytes_changed_during_delivery')

def relocate(*,source_root,manifest,expected_manifest_sha256,output,mode='hardlink'):
    """Create a fresh local delivery directory after real full-byte verification."""
    need(HEX.fullmatch(expected_manifest_sha256 or ''),'explicit_input_manifest_SHA_required')
    need(mode in ('hardlink','copy'),'explicit_hardlink_or_copy_mode_required')
    source_root=Path(source_root);manifest=Path(manifest);output=Path(output)
    need(source_root.is_absolute() and source_root.is_dir() and not source_root.is_symlink(),
        'absolute_regular_source_root_required')
    source_root=source_root.resolve()
    need(manifest.is_absolute() and manifest.is_file() and not manifest.is_symlink()
        and manifest.resolve()==source_root/'manifest.json','exact_source_root_manifest_required')
    manifest=manifest.resolve();manifest_before=manifest.stat()
    need(sha(manifest)==expected_manifest_sha256,'actual_original_manifest_SHA_mismatch')
    document=read(manifest);new,mapping=transform(document)
    need(output.is_absolute() and not output.exists() and not output.is_symlink()
        and '..' not in output.parts,'fresh_absolute_delivery_output_required')
    need(not output.resolve().is_relative_to(source_root),'delivery_output_cannot_be_inside_original_source')
    checks={}
    for name,row in sorted(document['files'].items()):
        path,fingerprint=checked_file(source_root,name,row);checks[name]=(path,fingerprint)
        if name in mapping:
            with path.open('rb') as stream:need(stream.read(2)==b'\x1f\x8b','original_pool_is_not_gzip_bytes')
    need(sha(manifest)==expected_manifest_sha256 and manifest.stat().st_mtime_ns==manifest_before.st_mtime_ns,
        'original_manifest_changed_during_source_verification')
    output.mkdir(mode=0o700,parents=True)
    try:
        delivered=[]
        for old,row in sorted(document['files'].items()):
            src,fingerprint=checks[old];same_source(src,fingerprint)
            new_name=mapping.get(old,old);target=output/new_name;target.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
            need(not target.exists() and not target.is_symlink(),'fresh_delivery_member_required')
            if mode=='hardlink':
                os.link(src,target)
                need(os.path.samestat(src.stat(),target.stat()),'hardlink_did_not_preserve_original_inode')
            else:
                fd=os.open(target,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
                with os.fdopen(fd,'wb') as sink,src.open('rb') as source:
                    shutil.copyfileobj(source,sink,1024*1024);sink.flush();os.fsync(sink.fileno())
            fsync_directory(target.parent)
            need(target.stat().st_size==row['size_bytes'] and sha(target)==row['sha256'],
                'actual_delivery_asset_SHA_or_size_mismatch')
            same_source(src,fingerprint)
            delivered.append({'original_path':old,'delivery_path':new_name,'sha256':row['sha256'],
                'size_bytes':row['size_bytes'],'path_changed':old in mapping,'mode':mode})
        need(sha(manifest)==expected_manifest_sha256,'original_manifest_bytes_changed')
        derived=write_new(output/'manifest.json',new)
        fsync_directory(output)
        original={'path':str(manifest),'sha256':expected_manifest_sha256,'size_bytes':manifest.stat().st_size}
        serializer=Path(__file__).resolve()
        receipt={'format':'casmi26-stage5-opaque-ancestry-delivery-relocation-v1',
            'status':'ACTUAL_OPAQUE_ANCESTRY_LAYOUT_BYTES_VERIFIED',
            'original_manifest':original,'derived_manifest':derived,
            'serializer_source_sha256':sha(serializer),'serializer_source_path':str(serializer),
            'original_data_producer_source_sha256_preserved':document.get('producer_source_sha256'),
            'source_root':str(source_root),'delivery_root':str(output),'mode':mode,
            'renamed_pool_files':10,'unchanged_named_files':21,'all_declared_files':31,
            'source_full_SHA_and_size_verified_files':31,'delivery_full_SHA_and_size_verified_files':31,
            'renamed_pool_bytes':sum(document['files'][name]['size_bytes'] for name in mapping),
            'renames':mapping,'files':delivered,'only_manifest_file_keys_and_fold_pool_paths_changed':True,
            'original_manifest_bytes_unchanged':True,'original_source_bytes_changed':False,
            'hardlink_count_metadata_may_change':mode=='hardlink','compressed_pool_bytes_changed':False,
            'pool_payloads_decoded':False,'pool_semantic_digests_recomputed':False,
            'original_reports_audits_reference_and_scientific_fields_preserved':True,
            'training_models_CV_or_runtime_execution_performed':False,
            'Kaggle_auto_extraction_or_new_deployment_tested_here':False,
            'requires_actual_exit0_and_no_failure_marker':True}
        receipt_file=write_new(output/'opaque_ancestry_relocation_receipt.json',receipt)
        return {'status':receipt['status'],'derived_manifest':derived,'relocation_receipt':receipt_file,
            'actual_files_verified':31,'actual_renamed_pools':10,'scientific_execution_performed':False}
    except BaseException as error:
        # Preserve every created file. A final candidate receipt is insufficient
        # if a later fsync fails; callers must also bind actual process exit0.
        marker=output/'relocation_failed.json'
        try:
            if not marker.exists():write_new(marker,{'status':'OPAQUE_ANCESTRY_RELOCATION_FAILED',
                'error_class':type(error).__name__,'partial_output_preserved':True,
                'successful_process_completion_claimed':False})
        except BaseException:pass
        raise

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--expected-manifest-sha256',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mode',choices=('hardlink','copy'),default='hardlink');p.add_argument('--execute',action='store_true')
    a=p.parse_args(argv);os.umask(0o077)
    try:
        need(a.execute,'explicit_execute_required')
        result=relocate(source_root=a.source_root,manifest=a.manifest,
            expected_manifest_sha256=a.expected_manifest_sha256,output=a.output,mode=a.mode)
        print(json.dumps(result,sort_keys=True));return 0
    except BaseException as error:
        print(json.dumps({'status':'OPAQUE_ANCESTRY_RELOCATION_REJECTED_OR_FAILED',
            'error_class':type(error).__name__,'scientific_or_success_completion_claimed':False},sort_keys=True));return 1

if __name__=='__main__':raise SystemExit(main())
