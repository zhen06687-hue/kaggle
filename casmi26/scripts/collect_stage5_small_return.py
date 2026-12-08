#!/usr/bin/env python3
"""Explicit small Stage5 evidence pack/verify; no API/power/job operations.

Plans are declarations, never completion. Pack requires real successful exits,
phase receipts and artifact bindings. Only an explicit allowlist is archived;
large arrays/models/features, original HMAC key and API state are forbidden.
The private HMAC bridge is derived on the compute host and never made public.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime,timezone
import gzip
import hashlib
import hmac
import importlib.util
import io
import json
import os
from pathlib import Path,PurePosixPath
import re
import shutil
import sys
import tarfile
import tempfile
import zlib

sys.dont_write_bytecode=True
FORMAT='casmi26-stage5-small-return-v1'
DEFAULT_ROOT='/root/autodl-tmp/casmi26'
EVAL='stage5-r6-eval-v2'; RUNTIME='stage5-r7-release-runtime-v1'; FORMAL='stage5-r7-formal-close-v1'
COHORT_SHA='378727c934bf64d7323e6f45e8a586f2f5dff66eaa3a36145eafe6db7ba0a9d9'
HEX=re.compile('[0-9a-f]{64}')
MAX_FILE=32*1024**2; MAX_LOG=32*1024**2; MAX_TOTAL=256*1024**2; MAX_ARCHIVE=128*1024**2; MAX_MEMBERS=600
FORBIDDEN_SUFFIXES={'.pt','.pth','.npy','.npz','.parquet','.sqlite','.sqlite3','.whl','.zip'}
FORBIDDEN_NAMES={'oof_hmac_key','environment.json','session.json','kaggle.json','publisher.json','raw_ranks.json',
    'training_state.pt','retriever_training_state.pt','formula_training_state.pt','ground_truth.parquet'}
METHODS=('stage2_only','cosine_only','fingerprint_only','forward_only','pubchem_prior_only','fixed_prior','fixed_prior_lib_guard',
    'lgbm_without_guard','lgbm_lib_guard','catboost_without_guard','catboost_lib_guard','lgbm_catboost_mean_lib_guard','lgbm_without_forward','lgbm_without_pubchem')


class Blocked(ValueError):pass

def need(value,reason):
    if not value:raise Blocked(reason)

def utc():return datetime.now(timezone.utc).isoformat()

def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def digest(value):return hashlib.sha256(canonical(value)).hexdigest()

def regular(path,limit=MAX_FILE):
    p=Path(path)
    need(p.is_file() and not p.is_symlink() and not any(x.is_symlink() for x in p.parents),'regular_nonsymlink_evidence_required')
    need(p.stat().st_size<=limit,'explicit_small_evidence_size_limit')
    return p

def sha(path,limit=MAX_FILE):
    p=regular(path,limit);a=p.stat()
    with p.open('rb') as f:value=hashlib.file_digest(f,'sha256').hexdigest()
    b=p.stat();need((a.st_dev,a.st_ino,a.st_size,a.st_mtime_ns,a.st_ctime_ns)==
        (b.st_dev,b.st_ino,b.st_size,b.st_mtime_ns,b.st_ctime_ns),'evidence_changed_during_sha')
    return value

def read(path):
    def bad(v):raise Blocked('nonfinite_evidence_JSON')
    value=json.loads(regular(path).read_text(),parse_constant=bad)
    need(isinstance(value,dict),'evidence_JSON_object_required');return value

def relative(value):
    need(isinstance(value,str) and value and '\\' not in value,'safe_archive_relative_path_required')
    p=PurePosixPath(value)
    need(p.as_posix()==value and not p.is_absolute() and all(x not in ('.','..') for x in p.parts),'safe_archive_relative_path_required')
    need(p.suffix.lower() not in FORBIDDEN_SUFFIXES and p.name not in FORBIDDEN_NAMES
        and not re.fullmatch(r'outer_[0-4]\.json',p.name),'forbidden_large_or_private_state_asset')
    return value

def owned(path):
    p=Path(path).absolute();need(not p.is_symlink() and not any(x.is_symlink() for x in p.parents),'private_output_symlink_refused')
    p.mkdir(parents=True,exist_ok=True,mode=0o700);os.chmod(p,0o700);return p

def write_new(path,data):
    path=Path(path);owned(path.parent);raw=data if isinstance(data,bytes) else canonical(data)+b'\n'
    if path.exists():need(regular(path,max(MAX_FILE,len(raw))).read_bytes()==raw,'preserve_different_existing_return');return
    fd,temp=tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:os.fchmod(f.fileno(),0o600);f.write(raw);f.flush();os.fsync(f.fileno())
        try:os.link(temp,path)
        except FileExistsError:need(path.read_bytes()==raw,'concurrent_return_collision')
        d=os.open(path.parent,os.O_DIRECTORY)
        try:os.fsync(d)
        finally:os.close(d)
    finally:Path(temp).unlink(missing_ok=True)

def evidence(path):
    p=regular(path);return {'path':str(p),'sha256':sha(p),'size_bytes':p.stat().st_size}

def module(path,pin,name):
    need(sha(path)==pin,'actual_reviewed_helper_SHA_required')
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m


class Inventory:
    def __init__(self,root):self.root=Path(root).resolve();self.rows={};self.data={};self.total=0
    def add(self,path,category='private_science_json',name=None):
        p=regular(path,MAX_LOG if category=='private_log' else MAX_FILE)
        need(p.resolve().is_relative_to(self.root),'archive_source_outside_explicit_compute_root')
        name=relative(name or 'private/'+p.relative_to(self.root).as_posix())
        raw=p.read_bytes();source=evidence(p)
        need(len(raw)==source['size_bytes'] and hashlib.sha256(raw).hexdigest()==source['sha256'],
             'actual_source_bytes_changed_during_inventory_read')
        return self.virtual(name,raw,category,source=source)
    def virtual(self,name,raw,category='private_derived',source=None):
        name=relative(name);need(name not in self.rows,'duplicate_archive_leaf')
        need(isinstance(raw,bytes) and len(raw)<=MAX_FILE,'small_generated_evidence_required')
        self.total+=len(raw);need(self.total<=MAX_TOTAL and len(self.rows)<MAX_MEMBERS,'bounded_small_archive_required')
        row={'path':name,'category':category,'size_bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
        if source:row['source']=source
        self.rows[name]=row;self.data[name]=raw;return row
    def json(self,name,value,category='private_derived'):return self.virtual(name,canonical(value)+b'\n',category)


def load_plans(root,eval_plan,runtime_plan,formal_plan,pins=None):
    paths=[Path(eval_plan),Path(runtime_plan),Path(formal_plan)];plans=[read(p) for p in paths]
    for value,phase in zip(plans,(EVAL,RUNTIME,FORMAL)):
        need(value.get('phase_id')==phase and Path(value.get('root','')).resolve()==Path(root).resolve(),'exact_existing_three_DAG_plans_required')
    need(plans[1]['evaluation_work']==plans[2]['evaluation_work']==plans[0]['work'] and plans[2]['runtime_work']==plans[1]['work'],
        'actual_phase_roots_must_join_original_DAG')
    if pins:
        for path,pin in zip(paths,pins):need(sha(path)==pin,'actual_plan_pin_mismatch')
    for value in plans:
        item=value['wrapper'];need(sha(item['path'])==item['sha256'],'executing_reviewed_DAG_source_required')
    return paths,plans


def command_digest(spec):return digest([spec['command'],str(Path(spec['cwd']).resolve()),spec['smoke_only'],spec.get('deps',[])])

def job_closure(root,plans,inv):
    stage=Path(root)/'stage5';jobs=stage/'runtime/jobs';pending=[]
    for plan in plans:pending += [plan['phase_id']+'-'+step for step in plan['steps']]
    visited={};script_pins={}
    while pending:
        job=pending.pop()
        if job in visited:continue
        need(re.fullmatch('[A-Za-z0-9_.-]{1,100}',job),'safe_scientific_job_ID_required')
        sp=jobs/(job+'.json');spec=read(sp)
        need(spec.get('job_id')==job and spec.get('exit')==str(jobs/(job+'.exit.json')),'explicit_science_job_spec_binding_required')
        terminal=read(spec['exit']);expected=command_digest(spec)
        need(terminal.get('job_id')==job and terminal.get('status')=='SUCCEEDED' and terminal.get('exit_code')==0
            and terminal.get('child_returncode')==0 and terminal.get('command_sha256')==expected,'all_real_science_jobs_must_succeed')
        running=read(spec['running']);need(running.get('running') is False and running.get('status')=='SUCCEEDED'
            and running.get('command_sha256')==expected,'final_actual_running_state_required')
        for path,category in ((sp,'private_job_spec'),(Path(spec['exit']),'private_job_exit'),(Path(spec['running']),'private_job_running'),
            (Path(spec['log']),'private_log')):inv.add(path,category)
        sup=jobs/(job+'.supervisor.log')
        if sup.is_file():inv.add(sup,'private_log')
        # Commit actual code bytes, never execute a job or read a checkpoint.
        for token in spec['command']:
            if isinstance(token,str) and token.endswith('.py') and token.startswith(str(stage)+'/'):
                source=Path(token);actual=sha(source)
                if HEX.fullmatch(source.stem):need(source.stem==actual,'hash_named_science_operator_changed')
                script_pins[str(source)]=actual
        visited[job]={'spec_sha256':sha(sp),'exit_sha256':sha(spec['exit']),'command_sha256':expected,
            'resolved_cwd':str(Path(spec['cwd']).resolve()),'smoke_only':spec['smoke_only']}
        for dep in spec.get('deps',[]):
            path=Path(dep['exit_path']);need(dep.get('required_code')==0 and path.parent.resolve()==jobs.resolve()
                and path.name.endswith('.exit.json'),'only_existing_science_DAG_dependencies_permitted')
            pending.append(path.name[:-10])
    need(all(f'stage5-r1-nn-formal-fold{f}' in visited for f in range(5))
        and 'stage5-r6-gpu-embed-v1' in visited and 'stage5-numeric-graphs-r2' in visited,'five_formal_NN_and_actual_full_embeddings_dependency_closure_required')
    return visited,script_pins


def phase_receipts(plans,plan_paths,inv):
    proofs=[]
    for plan,pp in zip(plans,plan_paths):
        expected_plan=sha(pp)
        inv.add(pp,'private_plan')
        for step in plan['steps']:
            path=Path(plan['work'])/'phase-receipts'/(step+'.actual.json');value=read(path)
            need(value.get('phase')==step and value.get('phase_completed_by_actual_execution') is True
                and value.get('plan_sha256')==expected_plan and value.get('wrapper_sha256')==plan['wrapper']['sha256'],
                'all_actual_scientific_phase_receipts_required')
            need(value.get('status') in ('ACTUAL_PHASE_COMPLETED','ACTUAL_POST_CV_RELEASE_RUNTIME_PHASE_COMPLETED','ACTUAL_FORMAL_CLOSE_PHASE_COMPLETED'),
                'actual_scientific_phase_success_required')
            bound=value.get('result',{}).get('bound_artifacts',[])
            for item in bound:
                p=Path(item['path'])
                # Bound artifacts here are manifest/config/reports/CSV, never
                # large arrays/models; CSV is verified in place but not returned.
                need(sha(p)==item['sha256'],'phase_bound_small_artifact_changed')
            inv.add(path,'private_phase_receipt');proofs.append({'phase':step,'receipt':evidence(path)})
    return proofs


def verify_formal(plans,inv):
    runtime,formal=plans[1:];w=Path(formal['work']);old=Path(runtime['work']);dev=old/'dev-bundle';bundle=w/'formal-bundle'
    wrapper=module(formal['wrapper']['path'],formal['wrapper']['sha256'],'_stage5_return_formal_validator')
    result=wrapper.verify_formal(formal,wrapper.paths(formal,'formal-bundle'))
    mf=bundle/'stage5_bundle_manifest.json';m=read(mf)
    need(result.get('formal_release_evidence_verified') is True and m.get('candidate_count')==4236694,'actual_formal_library_4236694_required')
    inv.add(mf,'formal_manifest');inv.add(dev/'stage5_bundle_manifest.json','development_manifest')
    # Exact three JSONs required by control-plane Notebook preparation.
    rows={r['path']:r for r in m['files']}
    for role in ('model_provenance','runtime_config','forward_config'):
        name=m['layout'][role];p=bundle/name;row=rows[name]
        need(p.stat().st_size==row['size_bytes'] and sha(p)==row['sha256'],'actual_formal_small_layout_JSON_required')
        inv.add(p,'formal_layout_json')
    for p in (w/'formal-release-spec.json',w/'formal-release-spec.json.build_actual_receipt.json',w/'stage5-formal-notebook.ipynb',
        w/'stage5_compliance_actual.json',w/'actual-context/actual_source_context.json',w/'actual-context/completion_receipt.json',
        w/'actual-review/asset_review_actual.json',w/'actual-review/preparation_receipt.json',
        old/'dev-release-spec.json',old/'dev-release-spec.json.build_actual_receipt.json',old/'development-notebook.ipynb'):
        inv.add(p)
    runtime_wrapper=module(runtime['wrapper']['path'],runtime['wrapper']['sha256'],'_stage5_return_runtime_validator')
    for count,native,name in ((24,False,'bundle-smoke24'),(400,True,'native400')):
        proof=runtime_wrapper.validate_runtime(runtime,runtime_wrapper.paths(runtime,name),count=count,native=native)
        folder=old/name
        for leaf in ('stage5_offline_inference_report.json','probe_receipt.json'):
            inv.add(folder/leaf)
        if native:inv.add(folder/'native400_actual_proof.json')
        inv.json('derived/'+name+'-submission-commitment.json',{
            'submission_csv':evidence(folder/'submission.csv'),'submission_content_returned':False,
            'source_validation':proof,'native_test_or_smiles_returned':False})
    return {'formal_manifest_sha256':sha(mf),'formal_manifest_archive_path':'private/'+mf.relative_to(inv.root).as_posix(),
        'development_manifest_sha256':sha(dev/'stage5_bundle_manifest.json'),'candidate_count':m['candidate_count'],
        'actual_formal_verifier_source_sha256':formal['wrapper']['sha256']}


def evaluation_evidence(plan,inv):
    work=Path(plan['work']);cv=work/'cv';input_path=work/'full-contexts/cv_input.json';input_=read(input_path)
    need(input_.get('expected_molecules')==1250 and input_.get('expected_np')==250 and len(input_.get('contexts',[]))==5,
        'all_five_original_full_contexts_required')
    summaries=[]
    for item in input_['contexts']:
        rp=work/'full-contexts'/item['execution_receipt'];r=read(rp)
        need(sha(rp)==item['execution_receipt_sha256'] and r.get('actual_cuda') is True and r.get('query_views')==2000
            and r.get('records_sha256')==item['sha256'],'actual_full_context_cuda_receipt_required')
        summaries.append({'fold':item['fold'],'original_receipt':evidence(rp),'records_sha256':item['sha256'],
            'large_records_bytes_rehashed_or_returned':False,'actual_cuda':True,'query_views':2000,
            'stage5_profiles':r.get('stage5_profiles',[]),'execution_profiles':r.get('execution_profiles',[]),
            'pool_summary':{k:r.get('parallel_execution',{}).get('chemistry_pool',{}).get(k) for k in
                ('requested_workers','actual_initialized_worker_count','tasks_submitted','tasks_completed','failures','task_result_cache_hits')}})
    inv.add(input_path);inv.add(work/'full-contexts/collection_report.json');inv.add(work/'full-contexts/collection_progress.json')
    inv.add(work/'retrieval-smoke24/retrieval_smoke24_health_actual.json')
    for leaf in ('stage5_cv_report.json','anonymous_oof.csv','stage5_clean_report.md'):
        inv.add(cv/leaf,'anonymous_oof' if leaf.endswith('.csv') else 'private_cv_report')
    for fold in range(5):inv.add(cv/'importance'/f'fold_{fold}_top30_gain_split.json','private_importance')
    for kind in ('lgbm','catboost'):
        for leaf in ('manifest.json','metadata.json'):inv.add(cv/'production_rankers'/kind/leaf,'private_tree_metadata')
    inv.json('derived/outer_context_safe_summaries.json',{'status':'ACTUAL_CONTEXT_PRODUCER_RECEIPTS_PROJECTED',
        'original_receipts_not_returned_because_observation_keys_contain_query_ids':True,'contexts':summaries})
    return input_path,cv


def hmac_bridge(plan,input_path,cv,inv):
    own=Path(plan['work'])/'private-ownfold-cohort-index.json'
    declared=plan['cohort_module'];need(declared['sha256']==COHORT_SHA,'original_audited_cohort_module_required')
    helper=module(declared['path'],COHORT_SHA,'_stage5_return_original_cohort_audit')
    records,proof=helper.load_ownfold_queries(input_path,ownfold_index=own,ownfold_index_sha256=sha(own))
    _,verified=helper.load_verified_oof(cv/'anonymous_oof.csv',cv/'stage5_cv_report.json',cv/'private/oof_hmac_key',records)
    need(verified['verified_rows']==28000 and verified['verified_query_views']==2000,'actual_remote_full_OOF_HMAC_alignment_required')
    key=(cv/'private/oof_hmac_key').read_bytes();need(len(key)==32,'original_HMAC_key_length_required')
    joined={}
    for (query,view),row in records.items():
        hashed=hmac.new(key,query.encode(),hashlib.sha256).hexdigest()
        item={'query_id_hash':hashed,'truth_key':row['key'],'fold':row['fold']}
        need(hashed not in joined or joined[hashed]==item,'private_literal_bridge_conflict');joined[hashed]=item
    need(len(joined)==1250,'exact_1250_molecule_minimal_bridge_required')
    bridge={'format':'casmi26-stage5-private-hash-truth-bridge-v1','purpose':'post_evaluation_only_never_training_or_production_input',
        'anonymous_oof_sha256':sha(cv/'anonymous_oof.csv'),'cv_report_sha256':sha(cv/'stage5_cv_report.json'),
        'rows':[joined[h] for h in sorted(joined)]}
    bridge_row=inv.json('derived/private_hash_truth_bridge.json',bridge,'private_bridge')
    alignment={'format':'casmi26-stage5-hmac-bridge-alignment-receipt-v1','status':'ACTUAL_OOF_HMAC_ALIGNMENT_VERIFIED',
        'anonymous_oof_sha256':bridge['anonymous_oof_sha256'],'cv_report_sha256':bridge['cv_report_sha256'],
        'private_hash_join_sha256':bridge_row['sha256'],'cv_input_sha256':sha(input_path),'ownfold_index_sha256':sha(own),
        'verified_molecules':1250,'verified_query_views':2000,'verified_rows':28000,'methods':list(METHODS),
        'original_query_ids_returned':False,'hmac_key_material_returned':False,'audited_original_hmac_alignment':True,
        'alignment_module_sha256':COHORT_SHA,'original_private_ownfold_index_returned':False,
        'control_side_HMAC_independently_recomputed':False,'actual_producer_ownfold_literal_proof':proof}
    # proof contains counts/SHAs and original paths, never the private records.
    inv.json('derived/hmac_alignment_actual.json',alignment)
    del key
    return alignment


def production_tree_evidence(cv,formal,inv):
    mf=inv.root/Path(formal['formal_manifest_archive_path']).relative_to('private');m=read(mf)
    rows={r['path']:r for r in m['files']};config=read(mf.parent/m['layout']['runtime_config'])
    expected=config['model_score_binding'];keys=('retriever_checkpoints_sha256','formula_checkpoints_sha256',
        'embedding_manifests_sha256','forward_checkpoints_sha256');proofs={}
    for kind,filename in (('lgbm','model.txt'),('catboost','model.cbm')):
        root=Path(cv)/'production_rankers'/kind;manifest=read(root/'manifest.json');meta=read(root/'metadata.json');model=root/filename
        need(manifest.get('model')==filename and sha(root/'metadata.json')==manifest.get('metadata_sha256')
            and sha(model)==manifest.get('model_sha256')==meta.get('model_sha256')
            and meta.get('kind')==kind and meta.get('reporting_fold') is None
            and meta.get('evaluation_mode')=='production_own_fold_oof_fit_no_validation_metric'
            and meta.get('strict_nested') is False and meta.get('unbiased_estimate_claimed') is False
            and HEX.fullmatch(meta.get('training',{}).get('training_data_sha256',''))
            and meta.get('training',{}).get('truth_candidate_injection') is False
            and meta.get('expected_production_asset_sha256')=={key:expected[key] for key in keys},
            'actual_production_tree_model_metadata_and_expected_assets_required')
        rel=m['layout']['rankers'][kind]
        need(rows[rel+'/'+filename]['role']=='model' and rows[rel+'/'+filename]['sha256']==sha(model)
            and rows[rel+'/metadata.json']['sha256']==sha(root/'metadata.json')
            and rows[rel+'/manifest.json']['sha256']==sha(root/'manifest.json'),
            'formal_bundle_must_contain_exact_evaluated_production_tree_bytes')
        proofs[kind]={'actual_small_model_bytes_sha256_rechecked':True,'model_sha256':sha(model),
            'model_size_bytes':model.stat().st_size,'metadata_sha256':sha(root/'metadata.json'),
            'manifest_sha256':sha(root/'manifest.json'),'formal_model_path':rel+'/'+filename,
            'expected_production_asset_sha256':meta['expected_production_asset_sha256'],
            'training_data_sha256':meta['training']['training_data_sha256'],'tree_model_bytes_returned':False,
            'tree_model_loaded_or_fit_here':False}
    inv.json('derived/production_tree_bytes_actual.json',{'status':'ACTUAL_PRODUCTION_TREE_BYTES_RECONCILED',
        'trees':proofs,'formal_manifest_sha256':sha(mf),'large_NN_checkpoint_bytes_read':False})
    return proofs


def inputs_and_training(root,plans,inv):
    stage=Path(root)/'stage5';handoff=read(stage/'preflight/catalogue_embeddings_actual_handoff.json')
    need(handoff.get('complete') is True and handoff.get('status')=='STAGE5_CATALOGUE_AND_EMBEDDINGS_ACTUAL_COMPLETE'
        and handoff.get('rows')==4236694 and handoff.get('all_five_folds_verified') is True and handoff.get('actual_cuda') is True,
        'actual_all_five_new_embeddings_handoff_required')
    for p in (stage/'preflight/catalogue_embeddings_actual_handoff.json',stage/'preflight/embedding_r6_models_actual.json',
        stage/'preflight/catalogue_actual_handoff.json',stage/'candidate_db/manifest.json',stage/'fold_embeddings/fold_embeddings_manifest.json',
        stage/'mechanical_fingerprints/mechanical_fingerprints_manifest.json',stage/'numeric_graph_cache/numeric_graph_cache_manifest.json',
        stage/'external/integration-r2/external_assets_actual_handoff.json'):
        inv.add(p)
    need(sha(stage/'candidate_db/manifest.json')==handoff['catalogue_manifest_sha256'] and
        sha(stage/'fold_embeddings/fold_embeddings_manifest.json')==handoff['embedding_manifest_sha256'],'original_bound_catalogue_embedding_manifests_required')
    sources={}
    for row in handoff['folds']:
        f=row['fold'];folder=stage/f'models/fold_{f}/retriever';report=read(folder/'training_report.json')
        need(sha(folder/'training_report.json')==row['training_report_sha256'] and sha(folder/'fold_training_audit.json')==row['training_audit_sha256']
            and report.get('formal_training_completed') is True and report.get('actual_cuda') is True
            and report.get('config',{}).get('epochs')==3 and report.get('checkpoint_sha256')==row['checkpoint_sha256'],
            'actual_three_epoch_samefold_NN_reports_required')
        inv.add(folder/'training_report.json');inv.add(folder/'fold_training_audit.json')
        for name,pin in report['implementation_binding'].items():
            need(sha(Path(plans[1]['source'])/name)==pin,'actual_unchanged_training_implementation_required')
            sources[name]=pin
    for plan in plans:
        if isinstance(plan.get('source_inventory'),dict):p=Path(plan['source_inventory']['path']);pin=plan['source_inventory']['sha256']
        else:p=Path(plan['source_inventory']);pin=plan['source_inventory_sha256']
        need(sha(p)==pin,'actual_frozen_source_inventory_required')
        if 'private/'+p.relative_to(inv.root).as_posix() not in inv.rows:inv.add(p,'private_source_inventory')
    return {'formal_NN_reports':5,'actual_epochs_each':3,'no_checkpoint_or_optimizer_returned':True,
        'actual_training_source_hashes':sources,'catalogue_manifest_sha256':handoff['catalogue_manifest_sha256'],
        'embedding_manifest_sha256':handoff['embedding_manifest_sha256']}


def dataset_evidence(ready,inventory,formal,inv):
    if ready is None and inventory is None:return {'status':'PENDING_DATASET_READY','complete':False,'actual_ready_claimed':False}
    need(ready is not None and inventory is not None,'both_actual_READY_and_inventory_required')
    r=read(ready);i=read(inventory)
    need(r.get('format')=='casmi26-stage5-private-dataset-ready-receipt-v1' and r.get('status')=='DATASET_READY_INVENTORY_VERIFIED'
        and r.get('dataset_ref')==i.get('dataset_ref')=='zgs6666/casmi26-stage5-clean-gpu-assets'
        and r.get('dataset_version')==1 and r.get('private') is True and r.get('server_file_sizes_verified') is True
        and r.get('server_sha256_verified') is False and r.get('inventory_raw_sha256')==sha(inventory)
        and r.get('inventory_binding_sha256')==digest(i) and r.get('bundle_manifest_sha256')==i.get('bundle_manifest_sha256')==formal['formal_manifest_sha256']
        and r.get('source_local_full_sha256_verified_for_all_leaves') is True
        and r.get('independent_gcs_size_md5_verified_for_all_leaves') is True,'actual_new_v1_READY_and_direct_upload_closure_required')
    manifest=read(inv.root/Path(formal['formal_manifest_archive_path']).relative_to('private'))
    expected={x['path']:{k:x[k] for k in ('path','size_bytes','sha256')} for x in manifest['files']}
    mfpath=inv.root/Path(formal['formal_manifest_archive_path']).relative_to('private')
    expected['stage5_bundle_manifest.json']={'path':'stage5_bundle_manifest.json','size_bytes':mfpath.stat().st_size,'sha256':sha(mfpath)}
    need(len(i.get('assets',[]))==len(expected) and {x['path']:x for x in i['assets']}==expected
        and r.get('files')==len(expected) and r.get('total_bytes')==sum(v['size_bytes'] for v in expected.values()),'READY_exact_formal_inventory_required')
    inv.add(ready,'dataset_ready',name='dataset/ready_safe_projection.json');inv.add(inventory,'dataset_inventory',name='dataset/inventory.json')
    return {'status':'ACTUAL_DATASET_READY_V1_INCLUDED','complete':True,'dataset_version':1,'ref':r['dataset_ref'],
        'ready_projection_sha256':sha(ready),'inventory_sha256':sha(inventory),'server_leaf_SHA_claimed':False}


def pack(root,eval_plan,runtime_plan,formal_plan,output,*,dataset_ready=None,dataset_inventory=None):
    root=Path(root).absolute();paths,plans=load_plans(root,eval_plan,runtime_plan,formal_plan)
    inv=Inventory(root);jobs,scripts=job_closure(root,plans,inv);phases=phase_receipts(plans,paths,inv)
    formal=verify_formal(plans,inv);input_path,cv=evaluation_evidence(plans[0],inv)
    trees=production_tree_evidence(cv,formal,inv)
    alignment=hmac_bridge(plans[0],input_path,cv,inv);training=inputs_and_training(root,plans,inv)
    dataset=dataset_evidence(dataset_ready,dataset_inventory,formal,inv)
    bindings={'plans':{p['phase_id']:{'sha256':sha(path),'wrapper_sha256':p['wrapper']['sha256']} for path,p in zip(paths,plans)},
        'actual_job_success_closure':jobs,'actual_current_science_script_SHAs':scripts,'actual_phase_receipts':phases,
        'training_and_indices':training,'production_tree_bytes':trees,'formal_bundle':formal,'anonymous_alignment':{k:alignment[k] for k in
            ('anonymous_oof_sha256','cv_report_sha256','verified_rows','verified_molecules','alignment_module_sha256')},'dataset':dataset}
    inv.json('derived/source_commitments.json',bindings)
    manifest={'format':FORMAT,'created_at_utc':utc(),'collector_source_sha256':sha(__file__),
        'status':'STAGE5_RETURN_CLOSURE_COMPLETE' if dataset['complete'] else 'SCIENCE_EVIDENCE_PACKED_DATASET_PENDING',
        'science_completion_verified':True,'return_closure_complete':dataset['complete'],'dataset':dataset,
        'formal_bundle':formal,'files':[inv.rows[name] for name in sorted(inv.rows)],'total_unpacked_payload_bytes':inv.total,
        'actual_large_asset_bytes_read_or_returned':0,'large_context_bytes_rehashed_or_returned':False,
        'original_HMAC_key_or_query_IDs_in_bridge':False,'ordinary_Kaggle_submission_or_power_action_performed':False,
        'Kaggle_notebook_or_score_completion_claimed':False,'private_archive_not_for_repository':True}
    raw=canonical(manifest)+b'\n';destination=owned(output)
    need(not any(destination.iterdir()),'fresh_return_output_required')
    archive=destination/'stage5-small-private-evidence.tar.gz'
    with archive.open('xb') as f:
        os.chmod(archive,0o600)
        with gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0,compresslevel=6) as gz:
            with tarfile.open(fileobj=gz,mode='w|',format=tarfile.GNU_FORMAT) as tar:
                for name,data in [('return_manifest.json',raw)]+[(name,inv.data[name]) for name in sorted(inv.rows)]:
                    ti=tarfile.TarInfo(name);ti.size=len(data);ti.mode=0o600;ti.uid=ti.gid=0;ti.mtime=0;ti.uname=ti.gname=''
                    tar.addfile(ti,io.BytesIO(data))
        f.flush();os.fsync(f.fileno())
    need(archive.stat().st_size<=MAX_ARCHIVE,'small_return_archive_size_limit')
    write_new(destination/'return_manifest.json',raw)
    receipt={'status':manifest['status'],'format':FORMAT+'-pack-receipt','archive':evidence(archive),
        'manifest':evidence(destination/'return_manifest.json'),'files':len(inv.rows),'private':True,
        'return_closure_complete':dataset['complete'],'science_completion_verified':True,'no_shutdown_or_API_performed':True}
    write_new(destination/'pack_receipt.json',receipt);return receipt


def validate_return_semantics(stage,m):
    """Reconcile returned small bytes; never reload a large scientific asset."""
    stage=Path(stage);commit=read(stage/'derived/source_commitments.json')
    need(m.get('collector_source_sha256')==sha(__file__) and m.get('science_completion_verified') is True
        and m.get('private_archive_not_for_repository') is True,'exact_collector_scientific_closure_required')
    plans={}
    for row in m['files']:
        if row['category']=='private_plan':
            p=read(stage/row['path']);plans[p['phase_id']]=p
            need(commit['plans'][p['phase_id']]['sha256']==sha(stage/row['path'])
                and commit['plans'][p['phase_id']]['wrapper_sha256']==p['wrapper']['sha256'],'returned_plan_commitment_mismatch')
    need(set(plans)=={EVAL,RUNTIME,FORMAL},'returned_three_original_DAG_plans_required')
    for phase,plan in plans.items():
        base=stage/'private/stage5'/('evaluation' if phase==EVAL else 'release')/phase
        for step in plan['steps']:
            r=read(base/'phase-receipts'/(step+'.actual.json'))
            need(r.get('phase_completed_by_actual_execution') is True and r.get('phase')==step
                and r.get('plan_sha256')==commit['plans'][phase]['sha256']
                and r.get('wrapper_sha256')==plan['wrapper']['sha256'],'returned_actual_phase_proof_mismatch')
    jobs=commit['actual_job_success_closure'];jobroot=stage/'private/stage5/runtime/jobs'
    need(all(f'stage5-r1-nn-formal-fold{f}' in jobs for f in range(5))
        and 'stage5-r6-gpu-embed-v1' in jobs and 'stage5-numeric-graphs-r2' in jobs
        and all(phase+'-'+step in jobs for phase,plan in plans.items() for step in plan['steps']),
        'returned_actual_NN_embedding_and_all_phase_jobs_required')
    for name,binding in jobs.items():
        sp=jobroot/(name+'.json');spec=read(sp);ex=jobroot/(name+'.exit.json');terminal=read(ex);running=read(jobroot/(name+'.running.json'))
        expected=digest([spec['command'],binding['resolved_cwd'],spec['smoke_only'],spec.get('deps',[])])
        need(sha(sp)==binding['spec_sha256'] and sha(ex)==binding['exit_sha256'] and expected==binding['command_sha256']
            and terminal.get('job_id')==name and terminal.get('command_sha256')==expected
            and terminal.get('status')=='SUCCEEDED' and terminal.get('exit_code')==0 and terminal.get('child_returncode')==0
            and running.get('running') is False and running.get('status')=='SUCCEEDED','returned_job_actual_exit_and_command_mismatch')
    handoff=read(stage/'private/stage5/preflight/catalogue_embeddings_actual_handoff.json')
    need(handoff.get('complete') is True and handoff.get('rows')==4236694 and handoff.get('actual_cuda') is True
        and handoff.get('all_five_folds_verified') is True and len(handoff.get('folds',[]))==5,
        'returned_five_new_embedding_models_handoff_required')
    for row in handoff['folds']:
        folder=stage/'private/stage5/models'/f"fold_{row['fold']}"/'retriever';rp=folder/'training_report.json';report=read(rp)
        need(sha(rp)==row['training_report_sha256'] and sha(folder/'fold_training_audit.json')==row['training_audit_sha256']
            and report.get('formal_training_completed') is True and report.get('actual_cuda') is True
            and report.get('config',{}).get('epochs')==3 and report.get('checkpoint_sha256')==row['checkpoint_sha256'],
            'returned_actual_three_epoch_training_reports_mismatch')
    fm=stage/m['formal_bundle']['formal_manifest_archive_path'];formal=read(fm)
    need(sha(fm)==m['formal_bundle']['formal_manifest_sha256'] and formal.get('release_stage')=='formal'
        and formal.get('formal_release_evidence_verified') is True and formal.get('candidate_count')==4236694,
        'returned_formal_manifest_binding_required')
    rows={r['path']:r for r in formal['files']}
    for role in ('model_provenance','runtime_config','forward_config'):
        name=formal['layout'][role];p=fm.parent/name
        need(p.stat().st_size==rows[name]['size_bytes'] and sha(p)==rows[name]['sha256'],'returned_three_small_layout_SHA_required')
    tp=read(stage/'derived/production_tree_bytes_actual.json');config=read(fm.parent/formal['layout']['runtime_config'])
    need(tp.get('status')=='ACTUAL_PRODUCTION_TREE_BYTES_RECONCILED' and tp.get('formal_manifest_sha256')==sha(fm)
        and set(tp.get('trees',{}))=={'lgbm','catboost'},'returned_actual_two_tree_byte_proofs_required')
    asset_keys=('retriever_checkpoints_sha256','formula_checkpoints_sha256','embedding_manifests_sha256','forward_checkpoints_sha256')
    for kind,filename in (('lgbm','model.txt'),('catboost','model.cbm')):
        base=stage/'private/stage5/evaluation'/EVAL/'cv/production_rankers'/kind
        tree=read(base/'manifest.json');meta=read(base/'metadata.json');p=tp['trees'][kind]
        need(tree.get('model')==filename and sha(base/'metadata.json')==tree.get('metadata_sha256')
            and sha(base/'manifest.json')==p.get('manifest_sha256') and meta.get('model_sha256')==tree.get('model_sha256')==p.get('model_sha256')
            and p.get('actual_small_model_bytes_sha256_rechecked') is True and p.get('tree_model_bytes_returned') is False
            and meta.get('reporting_fold') is None and meta.get('kind')==kind
            and meta.get('expected_production_asset_sha256')=={key:config['model_score_binding'][key] for key in asset_keys}
            and rows[formal['layout']['rankers'][kind]+'/'+filename]['sha256']==p['model_sha256'],
            'returned_tree_metadata_proof_and_production_asset_binding_mismatch')
    dev=read(stage/'private/stage5/release'/RUNTIME/'dev-bundle/stage5_bundle_manifest.json')
    need(all({k:rows.get(r['path'],{}).get(k) for k in ('path','role','size_bytes','sha256')}==
        {k:r[k] for k in ('path','role','size_bytes','sha256')} for r in dev['files']),
        'returned_formal_changed_measured_development_science')
    native=stage/'private/stage5/release'/RUNTIME/'native400'
    report=read(native/'stage5_offline_inference_report.json');proof=read(native/'native400_actual_proof.json');probe=read(native/'probe_receipt.json')
    csv_commit=read(stage/'derived/native400-submission-commitment.json')
    need(report.get('status')=='STAGE5_FULL_INFERENCE_COMPLETED' and report.get('test_molecules')==400
        and report.get('actual_inference_molecules')==400 and report.get('all_current_test_molecules_inferred') is True
        and report.get('public_commit_shortcut_used') is False
        and report.get('fallback_molecules')==0 and report.get('actual_cuda_scoring_verified') is True
        and report.get('submission_validation',{}).get('all_passed') is True
        and report.get('submission_validation',{}).get('assertions_count')==10
        and len(report['submission_validation'].get('assertions',{}))==10 and all(v is True for v in report['submission_validation']['assertions'].values())
        and report.get('execution_environment',{}).get('python_target_executed')=='3.13'
        and report.get('execution_environment',{}).get('system_cuda_torch_preserved') is True
        and report.get('submission_sha256')==csv_commit.get('submission_csv',{}).get('sha256')
        and proof.get('status')=='STAGE5_ACTUAL_400_NATIVE_OFFLINE_INFERENCE_VERIFIED'
        and proof.get('actual_400_assertions_passed') is True and proof.get('child_exit_code')==0
        and proof.get('inference_report_sha256')==sha(native/'stage5_offline_inference_report.json')
        and proof.get('native_network_isolation_verified') is True and proof.get('fresh_learned_scores_executed_on_actual_cuda') is True
        and probe.get('status')=='STAGE5_FULL400_REPLAY_COMPLETED' and probe.get('actual_molecules')==400
        and probe.get('actual_native_ip_isolation_verified') is True and probe.get('actual_spawn_inheritance_verified') is True
        and probe.get('native_guard_proof_sha256')==sha(native/'native400_actual_proof.json'),'returned_native400_actual_proof_required')
    if m.get('return_closure_complete'):
        ready=read(stage/'dataset/ready_safe_projection.json');inventory=read(stage/'dataset/inventory.json')
        need(m['dataset'].get('complete') is True and m.get('status')=='STAGE5_RETURN_CLOSURE_COMPLETE'
            and ready.get('status')=='DATASET_READY_INVENTORY_VERIFIED' and ready.get('dataset_version')==1
            and ready.get('private') is True and ready.get('server_sha256_verified') is False
            and ready.get('inventory_raw_sha256')==sha(stage/'dataset/inventory.json')
            and ready.get('inventory_binding_sha256')==digest(inventory)
            and ready.get('bundle_manifest_sha256')==inventory.get('bundle_manifest_sha256')==sha(fm),
            'returned_complete_closure_needs_actual_READY')
        expected={x['path']:{k:x[k] for k in ('path','size_bytes','sha256')} for x in formal['files']}
        expected['stage5_bundle_manifest.json']={'path':'stage5_bundle_manifest.json','size_bytes':fm.stat().st_size,'sha256':sha(fm)}
        need(len(inventory['assets'])==len(expected) and {x['path']:x for x in inventory['assets']}==expected,
            'returned_READY_full_formal_inventory_mismatch')
    else:
        need(m.get('status')=='SCIENCE_EVIDENCE_PACKED_DATASET_PENDING' and m['dataset'].get('complete') is False
            and not (stage/'dataset').exists(),'pending_dataset_cannot_claim_complete')
    return {'actual_small_science_closure_reconciled':True,'large_asset_SHA_rechecked_here':False,
        'native_submission_CSV_content_returned_or_revalidated_here':False,'native400_format_proof_is_original_actual_producer_evidence':True}


def public_projection(value,kind):
    common=('format','status','validated','population','weights_origin','source_definition_pins')
    allowed=common+((
        'methods','quality_targets','measured_channel_coverage','comparison_scope','scientific_limitations',
        'all_missing_truth_and_empty_pool_rows_retained_as_zero','anonymous_csv_contains_no_original_query_id_smiles_or_ground_truth_columns',
        'top30_validation','paired_feature_removal_ablations','per_method_view_coverage','tree_model_bytes_loaded_or_fit_here',
        'kaggle_score_or_hidden_inference_claimed') if kind=='metrics' else (
        'anonymous_oof_sha256','cv_report_sha256','cohorts','overlap_counts','small_sample_np_unseen_counts','literal_identity_join',
        'reference_membership_is_exact_historical_checkpoint_exposure','query_or_structure_identifiers_published',
        'cohort_flags_added_to_features_or_fit','model_fit_or_inference_executed','np_weights','small_sample_threshold','caveats'))
    result={k:value[k] for k in allowed if k in value}
    if kind=='metrics':
        result['anonymous_oof_sha256']=value['anonymous_oof']['sha256'];result['actual_cv_report_sha256']=value['cv_report']['sha256']
    result['local_HMAC_recomputation_claimed']=False
    return result


def privacy_check(public,bridge):
    forbidden={'query_id','query_ids','smiles','truth_key','truth_keys','private_records','hmac_key','oof_hmac_key'}
    def walk(value):
        if isinstance(value,dict):
            need(not forbidden.intersection(value),'original_query_or_structure_fields_in_public_projection')
            for x in value.values():walk(x)
        elif isinstance(value,list):
            for x in value:walk(x)
    for name,raw in public.items():
        if name.endswith('.json'):walk(json.loads(raw))
        for row in bridge['rows']:
            need(row['truth_key'].encode() not in raw,'literal_private_structure_identity_in_public_projection')


def verify_archive(archive,manifest_path,receipt_path,output,*,metrics_source=None,reference_args=None):
    archive=regular(archive,MAX_ARCHIVE);manifest_path=regular(manifest_path);receipt=read(receipt_path);m=read(manifest_path)
    need(receipt.get('format')==FORMAT+'-pack-receipt' and m.get('format')==FORMAT
        and receipt['archive']['sha256']==sha(archive,MAX_ARCHIVE) and receipt['archive']['size_bytes']==archive.stat().st_size
        and receipt['manifest']['sha256']==sha(manifest_path),'actual_archive_manifest_receipt_SHA_required')
    expected={relative(row['path']):row for row in m['files']}
    need(len(expected)==len(m['files'])<=MAX_MEMBERS and sum(x['size_bytes'] for x in expected.values())<=MAX_TOTAL,
        'bounded_unique_archive_inventory_required')
    decompressor=zlib.decompressobj(16+zlib.MAX_WBITS);expanded=decompressor.decompress(archive.read_bytes(),MAX_TOTAL+MAX_MEMBERS*2048+1)
    need(decompressor.eof and not decompressor.unused_data and not decompressor.unconsumed_tail,'single_bounded_gzip_stream_required')
    contents={}
    with tarfile.open(fileobj=io.BytesIO(expanded),mode='r:') as tar:
        for ti in tar:
            need(ti.isfile() and not ti.issym() and not ti.islnk() and ti.name not in contents
                and ti.name in set(expected)|{'return_manifest.json'},'regular_exact_allowlisted_archive_members_required')
            need(ti.size<=MAX_FILE and not ti.pax_headers,'bounded_non_PAX_archive_member_required')
            raw=tar.extractfile(ti).read(ti.size+1);need(len(raw)==ti.size,'archive_member_size_mismatch')
            if ti.name=='return_manifest.json':need(raw==manifest_path.read_bytes(),'inner_outer_manifest_bytes_required')
            else:
                row=expected[ti.name];need(ti.size==row['size_bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256'],'independent_archive_member_SHA_size_mismatch')
            contents[ti.name]=raw
    need(set(contents)==set(expected)|{'return_manifest.json'},'complete_archive_inventory_required')
    target=Path(output).absolute();need(not target.exists(),'fresh_private_verified_output_required');owned(target.parent)
    needed=sum(row['size_bytes'] for row in expected.values())+32*1024**2
    need(shutil.disk_usage(target.parent).free>=needed,'actual_small_return_extract_and_public_projection_disk_reserve_required')
    stage=Path(tempfile.mkdtemp(prefix='.'+target.name+'.',dir=target.parent));os.chmod(stage,0o700)
    for name,raw in contents.items():write_new(stage/name,raw)
    semantic=validate_return_semantics(stage,m)
    metrics_source=Path(metrics_source or Path(__file__).with_name('stage5_return_metrics.py'))
    metrics=module(metrics_source,sha(metrics_source),'_stage5_small_return_metrics')
    evalroot=stage/'private/stage5/evaluation'/EVAL;cv=evalroot/'cv'
    validated=metrics.validate_oof(cv/'anonymous_oof.csv',cv/'stage5_cv_report.json',
        cohort_alignment_receipt=stage/'derived/hmac_alignment_actual.json',private_hash_join=stage/'derived/private_hash_truth_bridge.json')
    need(validated.get('validated') is True,'independent_anonymous_OOF_arithmetic_validation_required')
    public={'reports/stage5_metrics_actual.json':canonical(public_projection(validated,'metrics'))+b'\n','anonymous_oof.csv':(cv/'anonymous_oof.csv').read_bytes()}
    cohorts_verified=False
    if reference_args:
        cohort=metrics.derive_reference_cohorts(stage/'derived/private_hash_truth_bridge.json',metrics.parse_oof(cv/'anonymous_oof.csv'),
            **reference_args,cohort_alignment_receipt=stage/'derived/hmac_alignment_actual.json')
        need(cohort.get('validated') is True and cohort.get('status')=='ACTUAL_REFERENCE_COHORTS_DERIVED','actual_literal_reference_cohort_aggregate_required')
        cohorts_verified=True
        public['reports/stage5_reference_cohorts_actual.json']=canonical(public_projection(cohort,'cohorts'))+b'\n'
    commitments={'formal_manifest_sha256':m['formal_bundle']['formal_manifest_sha256'],'private_archive_sha256':sha(archive,MAX_ARCHIVE),
        'private_manifest_sha256':sha(manifest_path),'collector_source_sha256':m['collector_source_sha256'],
        'metrics_validator_source_sha256':sha(metrics_source),'actual_rows_verified':28000,'private_bridge_or_original_key_published':False,
        'original_query_IDs_or_SMILES_published':False,'local_HMAC_recomputation_claimed':False,
        'dataset_READY_in_return':m['dataset']['complete'],'return_closure_complete':m['return_closure_complete'],
        'Kaggle_score_or_poweroff_claimed':False}
    public['source_commitments.json']=canonical(commitments)+b'\n'
    privacy_check(public,read(stage/'derived/private_hash_truth_bridge.json'))
    for name,raw in public.items():
        # Structured aggregate + anonymous table only. Never promote private
        # source reports/logs/bridge/context wholesale into the repository.
        write_new(stage/'public_payload'/name,raw)
    pubmanifest={'format':'casmi26-stage5-public-projection-v1','files':[{'path':name,'sha256':hashlib.sha256(raw).hexdigest(),
        'size_bytes':len(raw)} for name,raw in sorted(public.items())],'contains_only_aggregate_metrics_and_anonymous_OOF':True}
    write_new(stage/'public_payload/payload_manifest.json',pubmanifest)
    complete=m['return_closure_complete'] and cohorts_verified
    final={'status':'VERIFIED_STAGE5_RETURN_READY_FOR_ROOT' if complete else
            'VERIFIED_SCIENCE_RETURN_DATASET_PENDING' if not m['return_closure_complete'] else 'VERIFIED_SCIENCE_RETURN_REFERENCE_COHORTS_PENDING',
        'archive_sha256':sha(archive,MAX_ARCHIVE),'manifest_sha256':sha(manifest_path),'actual_files_verified':len(expected),
        'public_files':pubmanifest['files'],'private_bridge_published':False,'original_HMAC_key_returned':False,
        'local_HMAC_recomputation_claimed':False,'return_closure_complete':complete,'dataset_return_closure_complete':m['return_closure_complete'],
        'actual_reference_cohorts_recomputed':cohorts_verified,
        'scientific_metrics_independently_recomputed':True,'Kaggle_or_shutdown_success_claimed':False,**semantic}
    write_new(stage/'verified_return_receipt.json',final);os.rename(stage,target);return final


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('plan','pack','verify'))
    p.add_argument('--execute',action='store_true');p.add_argument('--root',type=Path,default=Path(DEFAULT_ROOT))
    for name in ('eval-plan','runtime-plan','formal-plan','output','dataset-ready','dataset-inventory','archive','manifest','receipt','metrics-source',
        'reference-audit','msg-tsv','author-labels','project-root'):p.add_argument('--'+name,type=Path)
    a=p.parse_args(argv)
    if a.action=='plan':
        print(json.dumps({'status':'OFFLINE_STAGE5_SMALL_RETURN_PLAN','science_must_really_complete':True,
            'required_evaluation_phase':EVAL,'required_runtime_phase':RUNTIME,'required_formal_phase':FORMAL,
            'only_explicit_small_artifacts_logs_and_anonymous_OOF':True,'key_weights_arrays_features_auth_APIjournals_excluded':True,
            'dataset_READY_optional_until_final_closure':True,'no_network_or_scientific_task_executed':True}));return 0
    need(a.execute,'explicit_execute_for_local_pack_or_verify_required')
    if a.action=='pack':
        need(all((a.eval_plan,a.runtime_plan,a.formal_plan,a.output)),'actual_three_plans_and_fresh_output_required')
        result=pack(a.root,a.eval_plan,a.runtime_plan,a.formal_plan,a.output,dataset_ready=a.dataset_ready,dataset_inventory=a.dataset_inventory)
    else:
        need(all((a.archive,a.manifest,a.receipt,a.output)),'actual_tar_manifest_pack_receipt_and_fresh_output_required')
        refs=None
        if any((a.reference_audit,a.msg_tsv,a.author_labels,a.project_root)):
            need(all((a.reference_audit,a.msg_tsv,a.author_labels,a.project_root)),'all_actual_reference_inputs_required')
            refs={'reference_audit':a.reference_audit,'msg_tsv':a.msg_tsv,'author_labels':a.author_labels,'project_root':a.project_root}
        result=verify_archive(a.archive,a.manifest,a.receipt,a.output,metrics_source=a.metrics_source,reference_args=refs)
    print(json.dumps(result,sort_keys=True));return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except Blocked as e:print(json.dumps({'status':'BLOCKED','reason':str(e),'completion_claimed':False}));raise SystemExit(78)
    except (OSError,ValueError,KeyError) as e:
        print(json.dumps({'status':'BLOCKED','reason':'actual_evidence_validation_failed_'+type(e).__name__,'completion_claimed':False}));raise SystemExit(78)
