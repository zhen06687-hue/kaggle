#!/usr/bin/env python3
"""Root-invoked opaque delivery derivative of the actual measured R8 dev spec.

Only delivery basenames and the ancestry manifest serializer change. This helper
runs the unchanged generic builder, never training, embedding, CV, inference,
network/API, power or Git. Original full400, a new actual30 deployment bridge and the stock audit remain mandatory.
"""
from __future__ import annotations
import argparse
import ast
import copy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

sys.dont_write_bytecode=True
OLD_SPEC_SHA='3e1022361fbdc203afb3e474183500b978d03703124d69acd647bb5cfd7eca79'
OLD_ANCESTRY_SHA='e707ca58222936b1498c7e7ecb5dcd3de693551546bcc485b46f8656d8b0830c'
ANCESTRY_HELPER_SHA='d703c994d23026e5e0dd54c45604191104c3cb88b19e50ca79c69dcd46d5fe66'
BUILDER_SHA='a50532974a0a5f5d4cdfabd027de575a361bb982a8d6ac172fd484e9a0623a48'
CORE_SHA='37813303194480ca0033064a7fd16ca8c18884583859133280ab89a6a6ecffdf'
OLD_LEDGER='provenance/massbank-attributions/massbank_attribution_accepted_pool.jsonl.gz'
OWN_METADATA=('feature_contract.json','forward_config.json','model_provenance.json','runtime_config.json','proofs/smoke24_actual_adapter.json')
HEX=re.compile('[0-9a-f]{64}')
BRIDGE_SHA='9c756bbba9303bbd31cb89769b601065ea3adbafc4db593ddb51ec4b1e038ed6'

def need(v,reason):
    if not v:raise ValueError(reason)

def sha(path):
    p=Path(path);need(p.is_file() and not p.is_symlink(),'actual_regular_file_required')
    before=p.stat()
    with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
    after=p.stat();need((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns),'file_changed_during_SHA')
    return h

def read(path):
    p=Path(path);need(p.is_file() and not p.is_symlink(),'actual_regular_JSON_required');d=json.loads(p.read_bytes());need(isinstance(d,dict),'JSON_object_required');return d

def evidence(path):
    p=Path(path);return {'path':str(p.resolve()),'sha256':sha(p),'size_bytes':p.stat().st_size}

def safe(name):
    p=PurePosixPath(name);need(isinstance(name,str) and p.as_posix()==name and not p.is_absolute() and '..' not in p.parts and '\\' not in name,'normalized_relative_asset_required');return name

def write_new(path,raw):
    p=Path(path);need(not p.exists() and not p.is_symlink(),'fresh_output_required');p.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    with p.open('xb') as f:os.chmod(p,0o600);f.write(raw);f.flush();os.fsync(f.fileno())
    fd=os.open(p.parent,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)

def write_json(path,d):write_new(path,(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n').encode())

def row(d):return {k:d[k] for k in ('path','role','size_bytes','sha256')}

def validate_old(d):
    need(d.get('release_stage')=='development_rehearsal' and d.get('model_scope')=='5fold_ensemble' and d.get('candidate_count')==4236694 and d.get('include_project_source') is True,'actual_R8_full_dev_spec_required')
    assets=d.get('assets');need(isinstance(assets,list) and len(assets)==313 and len({x['path'] for x in assets})==313,'exact_313_explicit_assets_required')
    names={x['path'] for x in assets};expected={f'membership_ancestry/fold_{f}/{kind}_pool.json.gz' for f in range(5) for kind in ('parent','child')}|{OLD_LEDGER}
    need({n for n in names if n.endswith('.gz')}==expected,'exact_eleven_gzip_assets_required')
    need(d.get('layout',{}).get('training_membership_ancestry')=={'root':'membership_ancestry','manifest_sha256':OLD_ANCESTRY_SHA},'original_ancestry_layout_required')
    for x in assets:
        safe(x['path']);need(Path(x['source']).is_absolute() and HEX.fullmatch(x['sha256']) and type(x['size_bytes']) is int,'actual_explicit_asset_metadata_required')
    return {x['path']:x for x in assets}

def derive_development(old,derived,*,ancestry_root,metadata_root):
    oldrows=validate_old(old);mapping={f'fold_{f}/{kind}_pool.json.gz':f'fold_{f}/{kind}_pool.json.gz.bin' for f in range(5) for kind in ('parent','child')}
    need(derived.get('original_manifest',{}).get('sha256')==OLD_ANCESTRY_SHA and derived.get('status')=='ACTUAL_OPAQUE_ANCESTRY_LAYOUT_BYTES_VERIFIED' and derived.get('renames')==mapping,'actual_exact_ten_pool_relocation_required')
    need(derived.get('serializer_source_sha256')==ANCESTRY_HELPER_SHA and derived.get('all_declared_files')==31 and derived.get('source_full_SHA_and_size_verified_files')==31 and derived.get('delivery_full_SHA_and_size_verified_files')==31 and derived.get('compressed_pool_bytes_changed') is False,'actual_pinned_serializer_full_byte_checks_required')
    new=copy.deepcopy(old);newrows={x['path']:x for x in new['assets']};changes=[]
    for name,x in list(newrows.items()):
        if name.startswith('membership_ancestry/'):
            rel=name.removeprefix('membership_ancestry/');dest=mapping.get(rel,rel)
            x['source']=str(Path(ancestry_root)/dest)
            if rel=='manifest.json':
                x['sha256']=derived['derived_manifest']['sha256'];x['size_bytes']=derived['derived_manifest']['size_bytes']
            x['path']='membership_ancestry/'+dest
        elif name==OLD_LEDGER:x['path']=name+'.bin'
        if name in OWN_METADATA:x['source']=str(Path(metadata_root)/Path(name).name)
        if x!=oldrows[name]:changes.append({'original':copy.deepcopy(oldrows[name]),'derived':copy.deepcopy(x)})
    new['assets']=sorted(new['assets'],key=lambda x:x['path'])
    new['layout']['training_membership_ancestry']['manifest_sha256']=derived['derived_manifest']['sha256']
    need(len(new['assets'])==313 and len({x['path'] for x in new['assets']})==313,'derivative_asset_count_or_unique_path_changed')
    # The derivative may not silently change any scientific asset bytes/roles.
    bynew={x['path']:x for x in new['assets']}
    for name,oldrow in oldrows.items():
        target=name+'.bin' if name.endswith('.gz') else name;x=bynew[target]
        if name!='membership_ancestry/manifest.json':need({k:x[k] for k in ('role','size_bytes','sha256')}=={k:oldrow[k] for k in ('role','size_bytes','sha256')},'scientific_payload_or_role_changed')
    return new,changes

def automatic_source_rows(source):
    sys.path.insert(0,str(source))
    from src.inference.stage4_bundle import _source_allowlist
    tree=ast.parse((source/'src/inference/stage5_bundle.py').read_text())
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='build_stage5_bundle')
    calls=[n for n in ast.walk(function) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=='names' and n.func.attr=='update']
    need(len(calls)==1 and len(calls[0].args)==1,'review_actual_builder_source_closure')
    names=set(_source_allowlist(source))|set(ast.literal_eval(calls[0].args[0]));need(len(names)==72,'original_72_source_closure_required')
    return [{'path':n,'role':'source','sha256':sha(source/n),'size_bytes':(source/n).stat().st_size} for n in sorted(names)]

def formal_spec(devspec,devmanifest,*,source,development_bundle,offline400_root,native400_proof,compliance,delivery30_bridge,delivery30_bridge_sha256):
    need(devspec.get('release_stage')=='development_rehearsal' and len(devspec.get('assets',[]))==313,'actual_opaque_development_spec_required')
    need(devmanifest.get('release_stage')=='development_rehearsal' and len(devmanifest.get('files',[]))==385,'actual_385_development_manifest_required')
    manifest=Path(development_bundle)/'stage5_bundle_manifest.json';report=Path(offline400_root)/'stage5_offline_inference_report.json';replay=Path(offline400_root)/'probe_receipt.json'
    n=read(native400_proof);r=read(report);g=read(compliance)
    need(sha(delivery30_bridge)==delivery30_bridge_sha256,'actual_delivery30_bridge_SHA_required')
    bridge=read(delivery30_bridge)
    need(bridge.get('status')=='EXACT_OPAQUE_DELIVERY_DELTA_AND_ACTUAL_DEPLOYMENT30_VERIFIED'
        and bridge.get('bridge_source_sha256')==BRIDGE_SHA
        and bridge.get('new_dev_manifest',{}).get('sha256')==sha(manifest)
        and bridge.get('old400_subject_changed_or_relabelled') is False and bridge.get('new400_completion_claimed') is False
        and bridge.get('new_deployment30',{}).get('actual_inference_molecules')==30
        and bridge.get('new_deployment30',{}).get('subject_dev_manifest_sha256')==sha(manifest),
        'separate_actual30_new_subject_and_historical400_bridge_required')
    historical=bridge['historical_full400']
    need(historical.get('subject_dev_manifest_sha256')=='e7cd77c570b379fd0ae00ec03049d9069a243daacf75a6fd886575b36663d59e'
        and historical.get('actual_inference_molecules')==400 and historical.get('relabeled_as_new_bundle_inference') is False
        and historical.get('proof')==evidence(native400_proof) and historical.get('report')==evidence(report)
        and historical.get('probe')==evidence(replay),'exact_original_historical400_proof_bytes_required')

    need(n.get('status')=='STAGE5_ACTUAL_400_NATIVE_OFFLINE_INFERENCE_VERIFIED' and n.get('actual_400_assertions_passed') is True and n.get('child_exit_code')==0 and n.get('inference_report_sha256')==sha(report) and n.get('bundle_manifest_sha256')==historical['subject_dev_manifest_sha256'],'actual_original_subject_native400_required')
    need(r.get('bundle_verification',{}).get('manifest_sha256')==historical['subject_dev_manifest_sha256'] and r.get('actual_inference_molecules')==400 and r.get('fallback_molecules')==0,'actual_historical_subject_400_report_required')
    need(g.get('subject_dev_manifest_sha256')==sha(manifest),'actual_stock_gate_new_subject_required')
    actual={x['path']:row(x) for x in devspec['assets']}
    for x in automatic_source_rows(source):need(x['path'] not in actual,'duplicate_automatic_source_asset');actual[x['path']]=row(x)
    measured={x['path']:row(x) for x in devmanifest['files']};need(len(measured)==385 and actual==measured,'dev_spec_no_longer_matches_measured_roster')
    new=copy.deepcopy(devspec);new['release_stage']='formal';new['evidence']=copy.deepcopy(devspec['evidence'])
    extras=[('offline400',replay,'proofs/offline400_probe_receipt.json'),('offline400_report',report,'proofs/stage5_offline_inference_report.json'),('compliance',Path(compliance),'provenance/stage5_compliance_actual.json'),(None,Path(native400_proof),'proofs/native400_actual_proof.json')]
    for key,p,dest in extras:
        need(dest not in actual,'formal_proof_destination_already_present');x={'source':str(p.resolve()),'path':dest,'role':'proof','sha256':sha(p),'size_bytes':p.stat().st_size};new['assets'].append(x);actual[dest]=row(x)
        if key:new['evidence'][key]=dest
    reviewed=g.get('audited_assets');need(isinstance(reviewed,list) and len(reviewed)==388,'actual_complete_388_asset_gate_required')
    roster=sorted((row(x) for x in reviewed),key=lambda x:x['path']);digest=hashlib.sha256(json.dumps(roster,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    need(g.get('actual_asset_roster_sha256')==digest and {x['path']:x for x in roster}=={k:v for k,v in actual.items() if k!='provenance/stage5_compliance_actual.json'},'formal_roster_differs_from_stock_audited_388_assets')
    new['assets']=sorted(new['assets'],key=lambda x:x['path']);return new

def prepare(a):
    source=a.source.resolve();need(sha(source/'scripts/build_stage5_bundle.py')==BUILDER_SHA and sha(source/'src/inference/stage5_bundle.py')==CORE_SHA,'unchanged_generic_builder_source_required')
    need(HEX.fullmatch(a.previous_dev_spec_sha256 or '') and sha(a.previous_dev_spec)==a.previous_dev_spec_sha256,'actual_input_spec_SHA_mismatch')
    old=read(a.previous_dev_spec);need(not a.output.exists() and not a.output.with_suffix(a.output.suffix+'.actual_receipt.json').exists(),'fresh_spec_and_receipt_required')
    extra={}
    if a.release_stage=='development_rehearsal':
        need(a.previous_dev_spec_sha256==OLD_SPEC_SHA,'only_actual_runtime3_dev_spec_is_opaque_derivation_input')
        validate_old(old);need(all(v is not None for v in (a.ancestry_helper,a.ancestry_source_root,a.ancestry_root)),'explicit_ancestry_serializer_inputs_required')
        need(sha(a.ancestry_helper)==ANCESTRY_HELPER_SHA,'reviewed_ancestry_serializer_required')
        command=[a.python,str(a.ancestry_helper),'--execute','--source-root',str(a.ancestry_source_root),'--manifest',str(a.ancestry_source_root/'manifest.json'),'--expected-manifest-sha256',OLD_ANCESTRY_SHA,'--output',str(a.ancestry_root)]
        completed=subprocess.run(command,cwd=source,check=False,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
        need(completed.returncode==0,'actual_ancestry_serializer_exit_nonzero_'+str(completed.returncode))
        need(not (a.ancestry_root/'relocation_failed.json').exists(),'ancestry_serializer_failure_marker_present')
        rp=a.ancestry_root/'opaque_ancestry_relocation_receipt.json';relocation=read(rp)
        need(relocation.get('delivery_root')==str(a.ancestry_root) and relocation.get('derived_manifest',{}).get('sha256')==sha(a.ancestry_root/'manifest.json'),'actual_derived_ancestry_subject_mismatch')
        metadata=a.output.parent/(a.output.stem+'-metadata');need(not metadata.exists(),'fresh_canonical_metadata_directory_required');metadata.mkdir(parents=True,mode=0o700)
        oldrows={x['path']:x for x in old['assets']}
        for name in OWN_METADATA:
            x=oldrows[name];p=Path(x['source']);need(sha(p)==x['sha256'] and p.stat().st_size==x['size_bytes'],'historical_typed_metadata_bytes_changed');write_new(metadata/Path(name).name,p.read_bytes())
        value,changes=derive_development(old,relocation,ancestry_root=a.ancestry_root,metadata_root=metadata)
        extra={'ancestry_serializer_execution':{'command':command,'actual_exit_code':completed.returncode,'serializer':evidence(a.ancestry_helper),'receipt':evidence(rp)},'delivery_changes':changes,'renamed_compressed_files':11,'canonical_metadata_copies':5,'original_data_producer_receipts_mutated':False,'compressed_payload_bytes_changed':False}
    else:
        need(all(v is not None for v in (a.development_bundle,a.offline400_root,a.native400_proof,a.compliance,a.delivery30_bridge,a.delivery30_bridge_sha256)),'formal_requires_actual_newdev_native400_and_stock_gate')
        value=formal_spec(old,read(a.development_bundle/'stage5_bundle_manifest.json'),source=source,development_bundle=a.development_bundle,offline400_root=a.offline400_root,native400_proof=a.native400_proof,compliance=a.compliance,delivery30_bridge=a.delivery30_bridge,delivery30_bridge_sha256=a.delivery30_bridge_sha256)
    if a.release_stage=='formal':extra['historical400_and_new_deployment30_bridge']=evidence(a.delivery30_bridge)
    write_json(a.output,value)
    receipt={'status':'ACTUAL_STAGE5_RELEASE_SPEC_PREPARED','release_stage':a.release_stage,'spec':evidence(a.output),'actual_candidate_count':value['candidate_count'],'explicit_assets':len(value['assets']),'original_actual_dev_spec':evidence(a.previous_dev_spec),'wrapper_sha256':sha(__file__),'source_root':str(source),'actual_release_build_executed':False,'native400_or_cv_executed_by_this_helper':False,'training_or_embedding_or_CV_repeated':False,**extra}
    write_json(a.output.with_suffix(a.output.suffix+'.actual_receipt.json'),receipt)
    return receipt

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--previous-dev-spec',type=Path,required=True);p.add_argument('--previous-dev-spec-sha256',required=True)
    p.add_argument('--ancestry-helper',type=Path);p.add_argument('--ancestry-source-root',type=Path);p.add_argument('--ancestry-root',type=Path);p.add_argument('--release-stage',choices=('development_rehearsal','formal'),default='development_rehearsal')
    p.add_argument('--development-bundle',type=Path);p.add_argument('--offline400-root',type=Path);p.add_argument('--native400-proof',type=Path);p.add_argument('--compliance',type=Path);p.add_argument('--delivery30-bridge',type=Path);p.add_argument('--delivery30-bridge-sha256');p.add_argument('--output',type=Path,required=True);p.add_argument('--build-output',type=Path);p.add_argument('--notebook',type=Path);p.add_argument('--python',default=sys.executable)
    a=p.parse_args(argv);os.umask(0o077)
    try:
        result=prepare(a)
        if a.build_output is not None:
            need(not a.build_output.exists(),'fresh_bundle_directory_required');command=[a.python,str(a.source/'scripts/build_stage5_bundle.py'),'--spec',str(a.output),'--output',str(a.build_output)]
            if a.notebook:command+=['--notebook',str(a.notebook)]
            completed=subprocess.run(command,cwd=a.source,check=False,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'});need(completed.returncode==0,'actual_generic_builder_failed_exit_'+str(completed.returncode))
            mf=a.build_output/'stage5_bundle_manifest.json';m=read(mf);need(m.get('release_stage')==a.release_stage and len(m.get('files',[]))==(385 if a.release_stage=='development_rehearsal' else 389),'actual_bundle_stage_or_complete_roster_mismatch')
            result={'status':'ACTUAL_STAGE5_RELEASE_BUNDLE_BUILT','manifest':evidence(mf),'release_stage':a.release_stage,'actual_candidate_count':m['candidate_count'],'actual_builder_exit_code':completed.returncode,'spec':evidence(a.output),'formal_release_evidence_verified':m.get('formal_release_evidence_verified'),'wrapper_sha256':sha(__file__),'generic_builder_source':evidence(a.source/'scripts/build_stage5_bundle.py'),'actual_generic_builder_execution':{'command':command,'actual_exit_code':completed.returncode},'preparation_receipt':evidence(a.output.with_suffix(a.output.suffix+'.actual_receipt.json'))}
            write_json(a.output.with_suffix(a.output.suffix+'.build_actual_receipt.json'),result)
        print(json.dumps({'status':result['status'],'release_stage':a.release_stage,'actual_candidate_count':result['actual_candidate_count']},sort_keys=True));return 0
    except Exception as e:
        print(json.dumps({'status':'OPAQUE_RELEASE_PREPARATION_FAILED','reason':str(e),'error_class':type(e).__name__,'success_claimed':False},sort_keys=True));return 1

if __name__=='__main__':raise SystemExit(main())
