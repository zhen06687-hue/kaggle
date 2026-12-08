#!/usr/bin/env python3
"""Build a bounded metadata/code-only source-context packet; no payload tables."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):return json.loads(Path(p).read_text())


def write(p,v):
    with Path(p).open('x') as f:os.fchmod(f.fileno(),0o600);json.dump(v,f,sort_keys=True,indent=2);f.write('\n')


def artifact_refs(value):
    if isinstance(value,list):
        for v in value:yield from artifact_refs(v)
    elif isinstance(value,dict):
        if {'path','sha256'}<=set(value) and 'role' not in value:yield value
        for v in value.values():yield from artifact_refs(v)


def run(a):
    source=Path(a.context).resolve();context=read(source);target=Path(a.output).resolve();target.mkdir(parents=True,exist_ok=False)
    # Raw source payloads were really verified when the seed was built, but the
    # release gate reads their original acquisition receipts, not another copy
    # of multi-GB raw public libraries. Keep that evidence/location explicit
    # without registering an unused payload as a required packet artifact.
    for entry in context.get('source_registry',{}).values():
        payload=entry.pop('actual_payload',None)
        if payload is not None:
            entry['original_verified_payload_location']={
                'controller_path':payload['path'],'sha256':payload['sha256'],
                'size_bytes':payload.get('size_bytes',payload.get('bytes')),
                'not_copied_in_metadata_packet':True}
    refs={str(Path(r['path']).resolve()):r['sha256'] for r in artifact_refs(context)}
    total=0;rows=[]
    for name,expected in sorted(refs.items()):
        p=Path(name)
        if not p.is_file() or p.is_symlink() or sha(p)!=expected:raise ValueError('Actual context evidence identity differs')
        size=p.stat().st_size
        # Old own public archive is ~1.5MB. Wheels, Parquet, arrays/checkpoints,
        # raw train or public structure libraries must never enter this packet.
        if size>24*1024*1024 or p.suffix.lower() in {'.whl','.parquet','.npy','.npz','.pt','.ckpt','.safetensors'}:
            raise ValueError('Large payload/model/table was selected as source-context evidence')
        relative='evidence/'+expected+'/'+p.name;dest=target/relative;dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            if sha(dest)!=expected:raise ValueError('Evidence filename collision')
        else:shutil.copyfile(p,dest);os.chmod(dest,0o600)
        rows.append({'source_controller_path':name,'path':relative,'sha256':expected,'size_bytes':size});total+=size
    if total>128*1024*1024:raise ValueError('Source metadata packet exceeded the explicit bounded budget')
    write(target/'controller_source_context.json',context)
    scripts=[]
    (target/'methods').mkdir()
    for raw in a.code:
        p=Path(raw).resolve()
        if not p.is_file() or p.is_symlink() or p.suffix not in {'.py','.md'}:raise ValueError('Only explicit actual method code/docs may enter code packet')
        relative='methods/'+p.name;dest=target/relative
        if dest.exists():raise ValueError('Method name collision')
        shutil.copyfile(p,dest);os.chmod(dest,0o600)
        scripts.append({'path':relative,'sha256':sha(p),'size_bytes':p.stat().st_size})
    manifest={'format':'stage5-source-context-metadata-packet-v1','controller_context_sha256':sha(target/'controller_source_context.json'),
        'original_prepacket_context_sha256':sha(source),
        'context_file':'controller_source_context.json','evidence':rows,'methods':scripts,
        'metadata_evidence_files':len(rows),'metadata_evidence_bytes':total,
        'query_gt_rows_arrays_model_or_wheel_payloads_included':False,
        'formal_compliance_receipt_created':False,'remote_mapping_executed':False}
    write(target/'source_context_packet_manifest.json',manifest)
    archive=target.with_suffix('.tar.gz')
    with archive.open('xb') as raw:
        with tarfile.open(fileobj=raw,mode='w:gz') as output:
            for p in sorted(target.rglob('*')):
                if not p.is_file():continue
                info=output.gettarinfo(str(p),p.relative_to(target).as_posix());info.uid=info.gid=0;info.uname=info.gname='';info.mode=0o600
                with p.open('rb') as data:output.addfile(info,data)
    return {'status':'SOURCE_CONTEXT_METADATA_PACKET_CREATED_NOT_DEPLOYED','packet_root':str(target),
        'packet_manifest_sha256':sha(target/'source_context_packet_manifest.json'),'archive':str(archive),
        'archive_sha256':sha(archive),'archive_bytes':archive.stat().st_size,'evidence_files':len(rows),
        'formal_compliance_receipt_created':False}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--context',required=True);p.add_argument('--output',required=True);p.add_argument('--code',action='append',default=[])
    try:print(json.dumps(run(p.parse_args()),sort_keys=True));return 0
    except (ValueError,KeyError,OSError) as e:print(json.dumps({'status':'BLOCKED_SOURCE_CONTEXT_PACKET','reason':str(e)}));return 78


if __name__=='__main__':raise SystemExit(main())
