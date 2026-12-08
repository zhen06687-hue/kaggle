#!/usr/bin/env python3
"""Return immutable full400 science and separate authorized deployment30 facts.

The historical archive is produced and independently verified by the original
byte-exact v5 collector. It stays Dataset-pending and keeps its old subject.
The outer closure adds the new 30-query layout, real formal audit and Dataset2.
No API, training, inference, power or Git operation is performed here.
"""
from __future__ import annotations
import argparse
import gzip
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tarfile
import tempfile
import zlib

sys.dont_write_bytecode=True
FORMAT='casmi26-stage5-deployment30-small-return-v1'
HISTORY_SHA='0d228f110b9c5c7364ceb6213ab4ac42f1820aee706207887db19370ac5d2b28'
METRICS_SHA='90725d66e1375bcbfbceda31612e3de6678cfbda5472d08fc39622e63a7d8b36'
OLD_FORMAL_SHA='c72e74ad190766b944e9dcac2e230e011a1c5f9fcb99f78c57672790f27cd213'
FORMAL_PHASE='stage5-r8-formal-close-v7-30'
DEPLOYMENT_PHASE='stage5-r8-opaque-deployment30-v1'
DEPLOYMENT_OPERATOR_SHA='2410cf1c4be6359578683158cfc314545f1c3e39ee4f0b948250df164719a9ae'
FORMAL_OPERATOR_SHA='dba76bea172bedd46922cbbe2d57191086ff5fb8cef40d53090133a28ba7c0f9'
BRIDGE_SHA='9c756bbba9303bbd31cb89769b601065ea3adbafc4db593ddb51ec4b1e038ed6'
STOCK_GATE_SHA='573d4fa45d56dbe42ee10d239ce2cb211723b77bfa398af64c278d6a63c7df10'
RUNTIME_PHASE='stage5-r8-release-runtime-v4'
REF='zgs6666/casmi26-stage5-clean-gpu-assets'
HEX=re.compile('[0-9a-f]{64}')
MAX_FILE=128*1024**2
MAX_ARCHIVE=160*1024**2
MAX_TOTAL=192*1024**2
MAX_MEMBERS=160

class Blocked(ValueError):pass
def need(value,reason):
    if not value:raise Blocked(reason)
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(path):
    p=Path(path);need(p.is_file() and not p.is_symlink(),'regular_file_required')
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):
    p=Path(path);need(p.stat().st_size<=32*1024**2,'small_JSON_required');value=json.loads(p.read_bytes())
    need(isinstance(value,dict),'JSON_object_required');return value
def descriptor(path):
    p=Path(path);return {'path':str(p),'sha256':sha(p),'size_bytes':p.stat().st_size}
def rel(value):
    p=PurePosixPath(value);need(isinstance(value,str) and str(p)==value and not p.is_absolute()
        and value not in ('','.') and '..' not in p.parts and '\\' not in value,'safe_relative_archive_name_required')
    return value
def source_path(root,path):
    p=Path(path);root=Path(root)
    need(p.is_absolute() and '..' not in p.parts and p.is_relative_to(root)
        and not any(q.is_symlink() for q in (p,*p.parents)),'evidence_outside_owned_compute_root')
    return p
def write_new(path,raw):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'wb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
def module(path,expected,name):
    need(HEX.fullmatch(expected or '') and sha(path)==expected,'pinned_actual_source_required')
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m
def history_module(path):return module(path,HISTORY_SHA,'_stage5_deployment30_original_history')

def validate_dataset(ready,inventory,manifest,manifest_sha,manifest_bytes):
    need(ready.get('format')=='casmi26-stage5-private-dataset-ready-receipt-v2'
        and ready.get('status')=='DATASET_READY_INVENTORY_VERIFIED'
        and ready.get('dataset_ref')==inventory.get('dataset_ref')==REF
        and ready.get('dataset_version')==2 and ready.get('expected_base_version')==1
        and ready.get('private') is True and inventory.get('public') is False
        and ready.get('delete_old_versions') is False and ready.get('server_sha256_verified') is False
        and ready.get('server_file_sizes_verified') is True
        and ready.get('source_local_full_sha256_verified_for_all_leaves') is True
        and ready.get('independent_gcs_size_md5_verified_for_all_leaves') is True
        and ready.get('original_v1_failure_and_journal_preserved') is True,
        'actual_private_Dataset2_exact_READY_proof_required')
    need(manifest.get('format')=='casmi26-stage5-loose-offline-v1' and manifest.get('release_stage')=='formal'
        and manifest.get('formal_release_evidence_verified') is True and manifest.get('candidate_count')==4236694
        and manifest.get('model_scope')=='5fold_ensemble','actual_formal_five_fold_full_library_required')
    need(ready.get('bundle_manifest_sha256')==inventory.get('bundle_manifest_sha256')==manifest_sha
        and ready.get('inventory_binding_sha256')==hashlib.sha256(canonical(inventory)).hexdigest(),
        'Dataset2_inventory_and_formal_subject_binding_required')
    expected={r['path']:{k:r[k] for k in ('path','size_bytes','sha256')} for r in manifest['files']}
    need(len(expected)==len(manifest['files'])==389,'actual_389_asset_formal_roster_required')
    expected['stage5_bundle_manifest.json']={'path':'stage5_bundle_manifest.json','size_bytes':manifest_bytes,'sha256':manifest_sha}
    need(len(inventory.get('assets',[]))==390 and {r['path']:r for r in inventory['assets']}==expected
        and ready.get('files')==390 and ready.get('total_bytes')==sum(r['size_bytes'] for r in expected.values()),
        'Dataset2_complete_exact_paths_and_sizes_required')
    return {'dataset_ref':REF,'dataset_version':2,'expected_base_version':1,'private':True,
        'files':390,'total_bytes':ready['total_bytes'],'formal_manifest_sha256':manifest_sha,
        'server_file_sizes_verified':True,'server_leaf_SHA_claimed':False,
        'original_v1_inventory_failure_preserved':True,'delete_old_versions':False}

def validate_deployment30(receipt,report,proof,*,manifest_sha,report_sha,proof_sha):
    need(receipt.get('format')=='casmi26-stage5-deployment30-receipt-v1'
        and receipt.get('status')=='STAGE5_DEPLOYMENT30_REPLAY_COMPLETED'
        and receipt.get('actual_molecules')==30 and receipt.get('actual_child_exit_code')==0
        and receipt.get('actual_new400_inference_executed') is False,
        'actual_30_query_deployment_receipt_required')
    need(report.get('status')=='STAGE5_FULL_INFERENCE_COMPLETED' and report.get('test_molecules')==30
        and report.get('actual_inference_molecules')==30 and report.get('fallback_molecules')==0
        and report.get('actual_cuda_scoring_verified') is True
        and report.get('public_commit_shortcut_used') is False
        and report.get('all_current_test_molecules_inferred') is True
        and report.get('submission_validation',{}).get('all_passed') is True
        and report.get('submission_validation',{}).get('assertions_count')==10
        and len(report.get('submission_validation',{}).get('assertions',{}))==10
        and all(x is True for x in report['submission_validation']['assertions'].values())
        and report.get('execution_environment',{}).get('python_target_executed')=='3.13'
        and report.get('execution_environment',{}).get('system_cuda_torch_preserved') is True,
        'fresh_30_CUDA_Python313_ten_assertions_required')
    need(proof.get('format')=='casmi26-stage5-native-deployment30-proof-v1'
        and proof.get('status')=='STAGE5_ACTUAL_30_NATIVE_DEPLOYMENT_VERIFIED'
        and proof.get('actual_molecules')==30 and proof.get('actual_30_assertions_passed') is True
        and proof.get('actual_400_assertions_passed') is False
        and proof.get('native_network_isolation_verified') is True
        and proof.get('bundle_manifest_sha256')==manifest_sha
        and proof.get('inference_report_sha256')==report_sha,
        'new_layout_subject_30_native_network_proof_required')
    # Receipt descriptors are the actual operator's literal execution outputs.
    need(receipt.get('native_proof',{}).get('sha256')==proof_sha
        and receipt.get('report',{}).get('sha256')==report_sha
        and receipt.get('manifest',{}).get('sha256')==manifest_sha,
        'deployment30_receipt_exact_artifact_bindings_required')
    need(proof.get('submission_sha256')==report.get('submission_sha256'),
        'deployment30_CSV_digest_binding_required')
    need(proof.get('actual_formula_queries')==30 and proof.get('formula_failure_queries')==0
        and proof.get('formula_ensemble_successful_models_distribution')=={'5':30}
        and proof.get('formula_ensemble_status_counts_by_fold')=={str(i):{'ok':30} for i in range(5)}
        and proof.get('fresh_learned_scores_executed_on_actual_cuda') is True,
        'all_five_formula_models_must_actually_succeed_for_all30')
    wall=receipt.get('whole_fresh_process_wall_seconds')
    need(type(wall) in (int,float) and math.isfinite(wall) and wall>0,'actual_finite_positive_deployment30_wall_required')
    return {'actual_molecules':30,'fallback_molecules':0,'actual_new400_inference_executed':False,
        'actual_cuda_scoring_verified':True,'native_network_isolation_verified':True,
        'ten_assertions_passed':True,'python_target':'3.13','system_cuda_torch_preserved':True,
        'bundle_manifest_sha256':manifest_sha,'report_sha256':report_sha,'native_proof_sha256':proof_sha,
        'whole_wall_seconds':wall,
        'historical_full400_is_separate_old_layout_evidence':True}

def check_job(spec,terminal,running):
    name=spec.get('job_id');need(isinstance(name,str) and re.fullmatch('[A-Za-z0-9_.-]{1,100}',name),'safe_actual_job_ID_required')
    expected=hashlib.sha256(canonical([spec['command'],str(Path(spec['cwd']).resolve()),spec['smoke_only'],spec.get('deps',[])])).hexdigest()
    need(terminal.get('job_id')==name and terminal.get('status')=='SUCCEEDED'
        and terminal.get('exit_code')==0 and terminal.get('child_returncode')==0
        and terminal.get('command_sha256')==expected and running.get('command_sha256')==expected
        and running.get('running') is False and running.get('status')=='SUCCEEDED',
        'actual_command_bound_exit0_required')
    return {'job_id':name,'command_sha256':expected,'actual_exit_code':0}

class SmallInventory:
    def __init__(self,root):self.root=Path(root);self.data={};self.rows={};self.total=0
    def add(self,path,category='delivery_evidence',name=None):
        p=source_path(self.root,path);name=rel(name or 'delivery/'+p.relative_to(self.root).as_posix())
        need(name not in self.data and p.stat().st_size<=MAX_FILE,'unique_bounded_delivery_leaf_required')
        before=p.stat();raw=p.read_bytes();after=p.stat()
        need((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)==
             (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns),'delivery_evidence_changed_during_read')
        self.total+=len(raw);need(self.total<=MAX_TOTAL and len(self.data)<MAX_MEMBERS,'outer_small_evidence_bound_exceeded')
        self.data[name]=raw;self.rows[name]={'path':name,'category':category,'size_bytes':len(raw),
            'sha256':hashlib.sha256(raw).hexdigest(),'source':str(p)};return name
    def json(self,name,value):
        raw=canonical(value)+b'\n';need(name not in self.data,'unique_derived_leaf_required')
        self.total+=len(raw);self.data[name]=raw;self.rows[name]={'path':name,'category':'delivery_derived',
            'size_bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()};return name

def _paths(args):
    root=Path(args.root).absolute();s=root/'stage5';return root,s,s/'release'/DEPLOYMENT_PHASE

def pack(args):
    root,s,dw=_paths(args);out=source_path(root,Path(args.output).absolute())
    need(not out.exists(),'fresh_outer_return_output_required');out.mkdir(parents=True,mode=0o700)
    base=history_module(args.historical_collector)
    historical=base.pack(root,args.eval_plan,args.historical_runtime_plan,args.historical_formal_plan,out/'historical')
    need(historical['status']=='SCIENCE_EVIDENCE_PACKED_DATASET_PENDING'
        and historical['return_closure_complete'] is False,'historical_Dataset_pending_scope_must_stay_true')
    inv=SmallInventory(root)
    for name in ('stage5-small-private-evidence.tar.gz','return_manifest.json','pack_receipt.json'):
        inv.add(out/'historical'/name,'immutable_historical_science',name='historical/'+name)
    formal_path=source_path(root,args.formal_plan);need(sha(formal_path)==args.formal_plan_sha256,'actual_formal_plan_SHA_required')
    fp=read(formal_path);need(fp.get('phase_id')==FORMAL_PHASE
        and fp.get('wrapper',{}).get('sha256')==FORMAL_OPERATOR_SHA
        and fp.get('delivery30_bridge_source',{}).get('sha256')==BRIDGE_SHA
        and fp.get('gate',{}).get('sha256')==STOCK_GATE_SHA,'exact_frozen_new_formal30_and_stock_gate_required')
    fw=source_path(root,fp['work']);need(fw==s/'release'/FORMAL_PHASE,'exact_new_formal_work_required')
    wrapper=module(fp['wrapper']['path'],fp['wrapper']['sha256'],'_stage5_return_delivery30_formal')
    fp=wrapper.load_plan(formal_path,args.formal_plan_sha256)
    # The full source/license stock gate and exact-byte formal checks still run.
    result=wrapper.verify_formal(fp,wrapper.paths(fp,'formal-bundle'))
    need(result.get('formal_release_evidence_verified') is True,'actual_new_formal_verifier_required')
    bundle=fw/'formal-bundle';mf=bundle/'stage5_bundle_manifest.json';manifest=read(mf);mh=sha(mf)
    ready=read(args.dataset_ready);inventory=read(args.dataset_inventory)
    need(ready.get('inventory_raw_sha256')==sha(args.dataset_inventory),'actual_raw_Dataset2_inventory_SHA_required')
    dataset=validate_dataset(ready,inventory,manifest,mh,mf.stat().st_size)
    dp=module(args.deployment30_operator,args.deployment30_operator_sha256,'_stage5_return_actual_deployment30')
    need(args.deployment30_operator_sha256==DEPLOYMENT_OPERATOR_SHA,'exact_frozen_deployment30_source_required')
    need(dp.JOB==DEPLOYMENT_PHASE,'exact_deployment30_operator_phase_required')
    report_path=dw/'stage5_offline_inference_report.json';proof_path=dw/'deployment30_native_proof.json'
    receipt_path=dw/'deployment30_actual_receipt.json'
    report,proof,receipt=read(report_path),read(proof_path),read(receipt_path)
    deployment=validate_deployment30(receipt,report,proof,manifest_sha=sha(s/'release'/RUNTIME_PHASE/'dev-bundle/stage5_bundle_manifest.json'),
        report_sha=sha(report_path),proof_sha=sha(proof_path))
    # The operator's own validator additionally checks the chemistry/formula
    # and spawned guard details without re-running a single molecule.
    dp.validate_report(report,manifest_sha=deployment['bundle_manifest_sha256'],
        subset_sha=sha(dw/'observed_deployment30.parquet'),csv_sha=sha(dw/'submission.csv'))
    semantic_files={}
    for label,path in [('formal_plan',formal_path),('formal_manifest',mf),
        ('development_manifest',s/'release'/RUNTIME_PHASE/'dev-bundle/stage5_bundle_manifest.json'),
        ('deployment30_receipt',receipt_path),('deployment30_report',report_path),('deployment30_proof',proof_path),
        ('deployment30_subset_receipt',dw/'observed_subset_receipt.json'),
        ('compliance',fw/'stage5_compliance_actual.json'),
        ('bridge',fw/'actual-context/delivery30_bridge_receipt.json'),
        ('context_completion',fw/'actual-context/completion_receipt.json'),
        ('actual_context',fw/'actual-context/actual_source_context.json'),
        ('asset_review',fw/'actual-review/asset_review_actual.json'),
        ('review_preparation',fw/'actual-review/preparation_receipt.json')]:
        semantic_files[label]=inv.add(path)
    for role in ('model_provenance','runtime_config','forward_config'):
        semantic_files[role]=inv.add(bundle/manifest['layout'][role])
    bridge=read(fw/'actual-context/delivery30_bridge_receipt.json')
    for label,field in [('old_development_manifest','old_dev_manifest'),('old_ancestry_manifest','old_ancestry_manifest'),
        ('new_ancestry_manifest','new_ancestry_manifest')]:
        row=bridge[field];need(sha(row['path'])==row['sha256'],'actual_bridge_input_SHA_required')
        semantic_files[label]=inv.add(row['path'])
    retired=bridge['new_deployment30']['retired_duplicate400_exit']
    need(sha(retired['path'])==retired['sha256'],'actual_intentional_retirement_exit_SHA_required')
    semantic_files['retired_duplicate400_exit']=inv.add(retired['path'])
    bs=fp['delivery30_bridge_source'];need(sha(bs['path'])==bs['sha256'],'actual_bridge_source_SHA_required')
    semantic_files['bridge_operator']=inv.add(bs['path'],category='pinned_operator_source')
    semantic_files['dataset_ready']=inv.add(args.dataset_ready,name='dataset/ready_safe_projection.json')
    semantic_files['dataset_inventory']=inv.add(args.dataset_inventory,name='dataset/inventory.json')
    transformation=ready.get('original_v1_transformation_actual_safe',{})
    need(sha(transformation['path'])==transformation['sha256'],'actual_v1_gzip_failure_safe_projection_required')
    semantic_files['v1_failure']=inv.add(transformation['path'],name='dataset/original_v1_transformation_actual_safe.json')
    jobs=s/'runtime/jobs';names=[DEPLOYMENT_PHASE,*[FORMAL_PHASE+'-'+step for step in fp['steps']],
        RUNTIME_PHASE+'-build-dev',RUNTIME_PHASE+'-bundle-smoke24']
    job_bindings=[]
    for name in names:
        spec,ex,running=read(jobs/(name+'.json')),read(jobs/(name+'.exit.json')),read(jobs/(name+'.running.json'))
        binding=check_job(spec,ex,running)
        binding['files']=[inv.add(jobs/(name+suffix),category='actual_delivery_job') for suffix in ('.json','.exit.json','.running.json')]
        job_bindings.append(binding)
    for role,path,pin in [('historical_collector',args.historical_collector,HISTORY_SHA),
        ('deployment30_operator',args.deployment30_operator,args.deployment30_operator_sha256),
        ('formal_operator',fp['wrapper']['path'],fp['wrapper']['sha256'])]:
        need(sha(path)==pin,'actual_delivery_operator_source_changed')
        semantic_files[role]=inv.add(path,category='pinned_operator_source')
    closure={'format':FORMAT+'-closure','historical_science_collector_sha256':HISTORY_SHA,
        'historical_formal_manifest_sha256':OLD_FORMAL_SHA,'historical_full400_is_unchanged_prior_evidence':True,
        'new_deployment30':deployment,'dataset':dataset,'formal_manifest_sha256':mh,
        'semantic_files':semantic_files,'actual_delivery_job_success':job_bindings,
        'old_v1_inventory_failure_preserved':True,'new400_run_claimed':False}
    inv.json('delivery_closure.json',closure)
    historical_manifest=read(out/'historical/return_manifest.json')
    manifest={'format':FORMAT,'status':'STAGE5_RETURN_CLOSURE_COMPLETE','science_completion_verified':True,
        'return_closure_complete':True,'collector_source_sha256':sha(__file__),
        'historical_science':{'format':base.FORMAT,'collector_source_sha256':HISTORY_SHA,'Dataset_status':'PENDING_DATASET_READY',
            'formal_manifest_sha256':OLD_FORMAL_SHA,'actual_native_molecules':400,
            'total_unpacked_payload_bytes':historical_manifest['total_unpacked_payload_bytes']},
        'dataset':dataset,'deployment30':deployment,'files':[inv.rows[n] for n in sorted(inv.rows)],
        'total_unpacked_payload_bytes':inv.total,'private_archive_not_for_repository':True,
        'new400_execution_claimed':False,'ordinary_Kaggle_submission_or_power_action_performed':False}
    raw=canonical(manifest)+b'\n';archive=out/'stage5-small-private-evidence.tar.gz'
    with archive.open('xb') as stream:
        os.chmod(archive,0o600)
        with gzip.GzipFile(filename='',fileobj=stream,mode='wb',mtime=0,compresslevel=6) as gz:
            with tarfile.open(fileobj=gz,mode='w|',format=tarfile.GNU_FORMAT) as tar:
                for name,data in [('return_manifest.json',raw),*[(n,inv.data[n]) for n in sorted(inv.data)]]:
                    item=tarfile.TarInfo(name);item.size=len(data);item.mode=0o600;item.mtime=0
                    tar.addfile(item,io.BytesIO(data))
        stream.flush();os.fsync(stream.fileno())
    need(archive.stat().st_size<=MAX_ARCHIVE,'outer_archive_size_limit')
    write_new(out/'return_manifest.json',raw)
    receipt={'format':FORMAT+'-pack-receipt','status':'STAGE5_RETURN_CLOSURE_COMPLETE',
        'archive':descriptor(archive),'manifest':{'path':str(out/'return_manifest.json'),'sha256':hashlib.sha256(raw).hexdigest(),'size_bytes':len(raw)},
        'private':True,'science_completion_verified':True,'return_closure_complete':True,
        'actual_new_deployment_molecules':30,'historical_native_molecules':400,
        'outer_unpacked_payload_bytes':inv.total,
        'historical_unpacked_payload_bytes':historical_manifest['total_unpacked_payload_bytes'],
        'no_shutdown_or_API_performed':True}
    write_new(out/'pack_receipt.json',canonical(receipt)+b'\n');return receipt

def extract_outer(archive,manifest_path,receipt_path,target):
    archive=Path(archive);manifest_path=Path(manifest_path);receipt=read(receipt_path);m=read(manifest_path)
    need(m.get('format')==FORMAT and receipt.get('format')==FORMAT+'-pack-receipt'
        and m.get('collector_source_sha256')==sha(__file__)
        and receipt['archive']['sha256']==sha(archive) and receipt['archive']['size_bytes']==archive.stat().st_size
        and receipt['manifest']['sha256']==sha(manifest_path),'exact_outer_source_archive_manifest_receipt_required')
    need(archive.stat().st_size<=MAX_ARCHIVE,'bounded_outer_archive_required')
    rows={rel(r['path']):r for r in m['files']}
    need(len(rows)==len(m['files'])<=MAX_MEMBERS and sum(r['size_bytes'] for r in rows.values())<=MAX_TOTAL,
        'bounded_unique_outer_inventory_required')
    dec=zlib.decompressobj(16+zlib.MAX_WBITS);expanded=dec.decompress(archive.read_bytes(),MAX_TOTAL+MAX_MEMBERS*2048+1)
    need(dec.eof and not dec.unused_data and not dec.unconsumed_tail,'single_bounded_gzip_required')
    contents={}
    with tarfile.open(fileobj=io.BytesIO(expanded),mode='r:') as tar:
        for item in tar:
            need(item.isfile() and item.name not in contents and item.name in set(rows)|{'return_manifest.json'}
                and not item.pax_headers and item.size<=MAX_FILE,'exact_regular_outer_member_required')
            raw=tar.extractfile(item).read(item.size+1);need(len(raw)==item.size,'outer_member_length_mismatch')
            if item.name=='return_manifest.json':need(raw==manifest_path.read_bytes(),'inner_outer_manifest_match_required')
            else:need(rows[item.name]['size_bytes']==len(raw) and rows[item.name]['sha256']==hashlib.sha256(raw).hexdigest(),
                'independent_outer_leaf_SHA_required')
            contents[item.name]=raw
    need(set(contents)==set(rows)|{'return_manifest.json'},'complete_outer_inventory_required')
    need(not target.exists(),'fresh_verified_output_required')
    need(shutil.disk_usage(target.parent).free>=sum(r['size_bytes'] for r in rows.values())+36*1024**2,
        'actual_outer_extract_disk_reserve_required')
    stage=Path(tempfile.mkdtemp(prefix='.'+target.name+'.',dir=target.parent));stage.chmod(0o700)
    for name,raw in contents.items():write_new(stage/name,raw)
    return stage,m

def verify(args):
    target=Path(args.output).absolute();stage,m=extract_outer(args.archive,args.manifest,args.receipt,target)
    closure=read(stage/'delivery_closure.json');paths=closure['semantic_files']
    get=lambda name:stage/rel(paths[name])
    fm=read(get('formal_manifest'));mfsha=sha(get('formal_manifest'))
    dataset=validate_dataset(read(get('dataset_ready')),read(get('dataset_inventory')),fm,mfsha,get('formal_manifest').stat().st_size)
    need(read(get('dataset_ready'))['inventory_raw_sha256']==sha(get('dataset_inventory')),'returned_Dataset2_raw_inventory_SHA_required')
    deployment=validate_deployment30(read(get('deployment30_receipt')),read(get('deployment30_report')),read(get('deployment30_proof')),
        manifest_sha=sha(get('development_manifest')),report_sha=sha(get('deployment30_report')),proof_sha=sha(get('deployment30_proof')))
    observed=read(get('deployment30_subset_receipt'));dr=read(get('deployment30_receipt'));nr=read(get('deployment30_proof'))
    need(observed.get('source_molecules')==400 and observed.get('selected_molecules')==30
        and observed.get('labels_or_predictions_used') is False
        and observed.get('source',{}).get('sha256')=='2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0'
        and dr.get('observed_subset_receipt',{}).get('sha256')==sha(get('deployment30_subset_receipt'))
        and dr.get('operator',{}).get('sha256')==DEPLOYMENT_OPERATOR_SHA
        and nr.get('pid')==dr.get('observed_child_pid')
        and nr.get('operator_source_sha256')==DEPLOYMENT_OPERATOR_SHA
        and nr.get('submission_sha256')==dr.get('submission',{}).get('sha256'),
        'actual_observed_first30_and_executed_native_child_binding_required')
    dm=module(get('deployment30_operator'),DEPLOYMENT_OPERATOR_SHA,'_stage5_return_original_deployment30_pure_report')
    dm.validate_report(read(get('deployment30_report')),manifest_sha=sha(get('development_manifest')),
        subset_sha=observed['subset']['sha256'],csv_sha=dr['submission']['sha256'])
    need(dataset==closure['dataset']==m['dataset'] and deployment==closure['new_deployment30']==m['deployment30']
        and closure.get('new400_run_claimed') is False and m.get('new400_execution_claimed') is False,
        'new30_and_old400_scopes_must_stay_distinct')
    fp=read(get('formal_plan'));need(fp.get('phase_id')==FORMAL_PHASE
        and fp.get('wrapper',{}).get('sha256')==FORMAL_OPERATOR_SHA
        and fp.get('delivery30_bridge_source',{}).get('sha256')==BRIDGE_SHA
        and fp.get('gate',{}).get('sha256')==STOCK_GATE_SHA,'returned_frozen_formal30_phase_and_stock_gate_required')
    need(sha(get('formal_operator'))==fp['wrapper']['sha256']
        and sha(get('deployment30_operator'))==fp['deployment30_operator']['sha256']==DEPLOYMENT_OPERATOR_SHA
        and sha(get('deployment30_receipt'))==fp['deployment30_receipt']['sha256']
        and sha(get('bridge_operator'))==fp['delivery30_bridge_source']['sha256'],
        'returned_frozen_delivery_operator_sources_and_receipt_required')
    fwmod=module(get('formal_operator'),FORMAL_OPERATOR_SHA,'_stage5_return_formal30_plan_parser')
    fwmod.load_plan(get('formal_plan'),sha(get('formal_plan')))
    bridge=read(get('bridge'));bm=module(get('bridge_operator'),fp['delivery30_bridge_source']['sha256'],'_stage5_return_bridge_pure_compare')
    need(bridge.get('format')=='casmi26-stage5-historical400-deployment30-bridge-v1'
        and bridge.get('status')=='EXACT_OPAQUE_DELIVERY_DELTA_AND_ACTUAL_DEPLOYMENT30_VERIFIED'
        and bridge.get('old400_subject_changed_or_relabelled') is False and bridge.get('new400_completion_claimed') is False
        and bridge.get('scientific_training_or_embedding_or_CV_repeated') is False
        and bridge.get('exact_metadata_only_delta')==bm.compare_manifests(read(get('old_development_manifest')),read(get('development_manifest'))),
        'independent_exact_metadata_only_bridge_required')
    bm.compare_ancestry(read(get('old_ancestry_manifest')),read(get('new_ancestry_manifest')))
    for field,label in [('old_dev_manifest','old_development_manifest'),('new_dev_manifest','development_manifest'),
        ('old_ancestry_manifest','old_ancestry_manifest'),('new_ancestry_manifest','new_ancestry_manifest')]:
        need(bridge[field]['sha256']==sha(get(label)),'returned_bridge_exact_input_subject_required')
    retired=read(get('retired_duplicate400_exit'))
    need(retired.get('status')=='CANCELLED' and retired.get('exit_code')==143
        and sha(get('retired_duplicate400_exit'))==bridge['new_deployment30']['retired_duplicate400_exit']['sha256'],
        'intentional_duplicate400_retirement_must_not_be_relabelled_success')
    completion=read(get('context_completion'))
    need(completion.get('status')=='ACTUAL_DEV_SOURCE_CONTEXT_COMPLETED'
        and completion.get('delivery30_bridge',{}).get('sha256')==sha(get('bridge'))
        and completion.get('context',{}).get('sha256')==sha(get('actual_context'))
        and completion.get('subject_dev_manifest_sha256')==sha(get('development_manifest'))
        and completion.get('runtime_evidence_scope')=='historical400_original_subject_plus_actual30_new_opaque_subject',
        'context_completion_must_bind_actual_separate400_and30_bridge')
    required_jobs={DEPLOYMENT_PHASE,FORMAL_PHASE+'-machine-gate',FORMAL_PHASE+'-formal-bundle',
        RUNTIME_PHASE+'-build-dev',RUNTIME_PHASE+'-bundle-smoke24'}
    need({r['job_id'] for r in closure['actual_delivery_job_success']}==required_jobs
        and len(closure['actual_delivery_job_success'])==len(required_jobs),'all_five_unique_real_delivery_jobs_required')
    for binding in closure['actual_delivery_job_success']:
        spec,terminal,running=[read(stage/rel(n)) for n in binding['files']]
        need(check_job(spec,terminal,running)=={k:v for k,v in binding.items() if k!='files'},'returned_actual_job_success_binding_required')
        need(spec.get('gpu_lock')==str(Path(fp['root'])/'stage5/runtime/gpu.lock')
            and all(dep.get('required_code')==0 and Path(dep['exit_path']).name!='stage5-r8-release-runtime-v4-native400.exit.json'
                for dep in spec.get('deps',[])),'actual_shared_lock_and_no_retired400_success_dependency_required')
        if binding['job_id'].startswith(FORMAL_PHASE):
            need(fp['wrapper']['path'] in spec['command'] and sha(get('formal_plan')) in spec['command'],
                'actual_formal_job_must_execute_the_exact_returned_plan')
        if binding['job_id']==DEPLOYMENT_PHASE:
            need(dr['operator']['path'] in spec['command'] and sha(get('development_manifest')) in spec['command'],
                'actual_30_job_must_execute_the_exact_bundle_and_operator')
    gate=read(get('compliance'))
    need(gate.get('status')=='STAGE5_COMPLIANCE_AUDITED'
        and gate.get('subject_dev_manifest_sha256')==sha(get('development_manifest'))
        and gate.get('all_actual_bytes_sha256_checked_once') is True
        and gate.get('audit_script_sha256')==STOCK_GATE_SHA
        and gate.get('asset_review_sha256')==sha(get('asset_review'))
        and gate.get('no_direct_proprietary_nist_assets') is True
        and gate.get('host_allowed_msg_exception_verified') is True
        and gate.get('indirect_ce_label_nist_history_disclosed') is True
        and gate.get('absolute_zero_indirect_nist_claim') is False,
        'actual_new_source_license_gate_subject_required')
    current={r['path']:{k:r[k] for k in ('path','role','size_bytes','sha256')} for r in fm['files']}
    audited={r['path']:{k:r[k] for k in ('path','role','size_bytes','sha256')} for r in gate['audited_assets']}
    need(len(audited)==388 and {k:v for k,v in current.items() if k!='provenance/stage5_compliance_actual.json'}==audited
        and current['provenance/stage5_compliance_actual.json']['sha256']==sha(get('compliance')),
        'returned_formal_roster_must_equal_actual_stock388_audit_plus_compliance')
    need(gate.get('actual_asset_roster_sha256')==hashlib.sha256(canonical(sorted(gate['audited_assets'],key=lambda r:r['path']))).hexdigest(),
        'returned_actual_stock_audit_roster_digest_required')
    # Original historical validator recomputes OOF and cohorts exactly once.
    base=history_module(args.historical_collector)
    reference_args={name:getattr(args,name) for name in ('reference_audit','msg_tsv','author_labels','project_root')}
    need(all(reference_args.values()),'all_four_actual_reference_cohort_inputs_required')
    historical=base.verify_archive(stage/'historical/stage5-small-private-evidence.tar.gz',stage/'historical/return_manifest.json',
        stage/'historical/pack_receipt.json',stage/'historical_verified',metrics_source=args.metrics_source,reference_args=reference_args)
    need(historical.get('status')=='VERIFIED_SCIENCE_RETURN_DATASET_PENDING'
        and historical.get('scientific_metrics_independently_recomputed') is True
        and historical.get('actual_reference_cohorts_recomputed') is True,'original_historical_science_and_cohorts_verified_required')
    old_native=stage/'historical_verified/private/stage5/release/stage5-r8-release-runtime-v3/native400'
    old_report=read(old_native/'stage5_offline_inference_report.json')
    pub=stage/'public_payload';pub.mkdir(mode=0o700)
    public_files={}
    for row in read(stage/'historical_verified/public_payload/payload_manifest.json')['files']:
        name=rel(row['path']);raw=(stage/'historical_verified/public_payload'/name).read_bytes()
        need(hashlib.sha256(raw).hexdigest()==row['sha256'] and len(raw)==row['size_bytes'],'immutable_historical_public_projection_required')
        public_files[name]=raw
    disclosure={'format':FORMAT+'-public-delivery','status':'ACTUAL_DATASET2_AND_DEPLOYMENT30_VERIFIED',
        'dataset':dataset,'new_deployment30':deployment,'historical_full400':{'actual_molecules':400,
            'formal_manifest_sha256':OLD_FORMAL_SHA,'collector_sha256':HISTORY_SHA,'new_layout_execution_claimed':False,
            'report_sha256':sha(old_native/'stage5_offline_inference_report.json'),
            'native_proof_sha256':sha(old_native/'native400_actual_proof.json'),
            'elapsed_seconds':old_report.get('elapsed_seconds')},
        'formal_plan_sha256':sha(get('formal_plan')),'formal_manifest_sha256':mfsha,
        'bridge_receipt_sha256':sha(get('bridge')),'compliance_sha256':sha(get('compliance')),
        'archive_sha256':sha(args.archive),'original_v1_auto_extraction_failure_preserved':True,
        'model_or_inference_source_retraining_or_change_claimed':False,'new400_execution_claimed':False,
        'Kaggle_or_poweroff_success_claimed':False}
    public_files['reports/stage5_delivery30_actual.json']=canonical(disclosure)+b'\n'
    commitments=json.loads(public_files['source_commitments.json']);need(commitments['formal_manifest_sha256']==OLD_FORMAL_SHA,
        'original_historical_public_formal_subject_preserved')
    commitments['deployment30_delivery']=disclosure;public_files['source_commitments.json']=canonical(commitments)+b'\n'
    for name,raw in public_files.items():write_new(pub/name,raw)
    pm={'format':'casmi26-stage5-public-projection-v1','files':[{'path':name,'size_bytes':len(raw),
        'sha256':hashlib.sha256(raw).hexdigest()} for name,raw in sorted(public_files.items())],
        'contains_only_aggregate_metrics_and_anonymous_OOF':True}
    write_new(pub/'payload_manifest.json',canonical(pm)+b'\n')
    final={'format':FORMAT+'-verified-receipt','status':'VERIFIED_STAGE5_RETURN_READY_FOR_ROOT',
        'return_closure_complete':True,'dataset_return_closure_complete':True,
        'actual_reference_cohorts_recomputed':True,'scientific_metrics_independently_recomputed':True,
        'historical_science_validator_sha256':HISTORY_SHA,'metrics_validator_sha256':METRICS_SHA,
        'actual_new_deployment_molecules':30,'historical_native400_molecules':400,
        'new400_execution_claimed':False,'dataset_version':2,'formal_manifest_sha256':mfsha,
        'formal_manifest_archive_path':paths['formal_manifest'],'dataset':dataset,
        'public_files':pm['files'],'archive_sha256':sha(args.archive),'manifest_sha256':sha(args.manifest),
        'private_bridge_published':False,'Kaggle_or_shutdown_success_claimed':False}
    write_new(stage/'verified_return_receipt.json',canonical(final)+b'\n');os.rename(stage,target);return final

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('plan','pack','verify'))
    p.add_argument('--execute',action='store_true');p.add_argument('--root',default='/root/autodl-tmp/casmi26',type=Path)
    for name in ('output','historical-collector','eval-plan','historical-runtime-plan','historical-formal-plan',
        'formal-plan','deployment30-operator','dataset-ready','dataset-inventory','archive','manifest','receipt',
        'metrics-source','reference-audit','msg-tsv','author-labels','project-root'):
        p.add_argument('--'+name,type=Path)
    for name in ('formal-plan-sha256','deployment30-operator-sha256'):p.add_argument('--'+name)
    a=p.parse_args(argv);os.umask(0o077)
    if a.action=='plan':return {'status':'PREPARED_ONLY','format':FORMAT,'new_deployment_molecules':30,
        'historical_actual_native_molecules':400,'Dataset_version':2,'API_or_power_performed':False}
    need(a.execute and a.output is not None and a.historical_collector is not None,'explicit_execute_and_inputs_required')
    return pack(a) if a.action=='pack' else verify(a)

if __name__=='__main__':
    try:print(json.dumps(main(),sort_keys=True));raise SystemExit(0)
    except (Blocked,OSError,ValueError,KeyError,TypeError) as exc:
        print(json.dumps({'status':'BLOCKED','reason':str(exc),'completion_claimed':False}));raise SystemExit(78)
