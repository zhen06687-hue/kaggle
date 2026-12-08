#!/usr/bin/env python3
"""Verify deployed packet bytes and map context artifact refs, preserving originals."""
import argparse
import hashlib
import json
import os
from pathlib import Path,PurePosixPath


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def safe(root,relative):
    p=PurePosixPath(relative)
    if p.is_absolute() or p.as_posix()!=relative or '..' in p.parts or '\\' in relative:raise ValueError('Unsafe packet path')
    target=Path(root).joinpath(*p.parts)
    if not target.is_file() or target.is_symlink() or not target.resolve().is_relative_to(Path(root).resolve()):raise ValueError('Actual packet member absent/unsafe')
    return target


def remap(value,mapping):
    if isinstance(value,list):return [remap(v,mapping) for v in value]
    if not isinstance(value,dict):return value
    result={k:remap(v,mapping) for k,v in value.items()}
    if {'path','sha256'}<=set(result) and 'role' not in result:
        original=str(Path(result['path']).resolve())
        if original not in mapping:raise ValueError('Context artifact lacks an explicitly verified mapped member')
        expected,target=mapping[original]
        if result['sha256']!=expected:raise ValueError('Original artifact identity differs during path mapping')
        result['path']=str(target.resolve())
    return result


def run(a):
    root=Path(a.packet_root).resolve();manifest=safe(root,'source_context_packet_manifest.json')
    if sha(manifest)!=a.packet_manifest_sha256:raise ValueError('Actual packet manifest SHA differs')
    m=json.loads(manifest.read_text())
    if m.get('format')!='stage5-source-context-metadata-packet-v1' or m.get('query_gt_rows_arrays_model_or_wheel_payloads_included') is not False:
        raise ValueError('Not the bounded source metadata packet')
    context=safe(root,m['context_file'])
    if sha(context)!=m['controller_context_sha256']:raise ValueError('Actual controller context bytes differ')
    mapping={}
    for row in m['evidence']:
        p=safe(root,row['path'])
        if p.stat().st_size!=row['size_bytes'] or sha(p)!=row['sha256']:raise ValueError('Actual delivered evidence bytes differ')
        original=row['source_controller_path']
        if original in mapping:raise ValueError('Duplicate original path mapping')
        mapping[original]=(row['sha256'],p)
    for row in m['methods']:
        p=safe(root,row['path'])
        if p.stat().st_size!=row['size_bytes'] or sha(p)!=row['sha256']:raise ValueError('Delivered method source differs')
    final=remap(json.loads(context.read_text()),mapping)
    final.update(controller_source_context_sha256=m['controller_context_sha256'],
        deployed_metadata_packet_manifest_sha256=a.packet_manifest_sha256,remote_mapping_executed=True,
        formal_compliance_created=False)
    target=Path(a.output)
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('x') as f:os.fchmod(f.fileno(),0o600);json.dump(final,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
    return {'status':'ACTUAL_SOURCE_METADATA_PACKET_VERIFIED_AND_MAPPED','context_path':str(target.resolve()),
        'context_sha256':sha(target),'actual_evidence_files_verified':len(mapping),
        'formal_compliance_receipt_created':False,'actual_dev_bundle_verified':False}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--packet-root',required=True);p.add_argument('--packet-manifest-sha256',required=True);p.add_argument('--output',required=True)
    try:print(json.dumps(run(p.parse_args()),sort_keys=True));return 0
    except (ValueError,KeyError,OSError) as e:print(json.dumps({'status':'BLOCKED_SOURCE_CONTEXT_PACKET_MAPPING','reason':str(e)}));return 78


if __name__=='__main__':raise SystemExit(main())
