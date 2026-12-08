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
FORMAT='casmi26-stage5-small-return-v3'
DEFAULT_ROOT='/root/autodl-tmp/casmi26'
EVAL='stage5-r8-eval-v3'; RUNTIME='stage5-r8-release-runtime-v3'; FORMAL='stage5-r8-formal-close-v3'
COHORT_SHA='378727c934bf64d7323e6f45e8a586f2f5dff66eaa3a36145eafe6db7ba0a9d9'
METRICS_SHA='90725d66e1375bcbfbceda31612e3de6678cfbda5472d08fc39622e63a7d8b36'
HISTORICAL_EVAL='stage5-r6-eval-v2'
HISTORICAL_FAILED_JOB=HISTORICAL_EVAL+'-full-contexts'
HISTORICAL_PLAN_SHA='a951a0f5ea7ad6ebe3fba6f96d5ba51ae9b430ffe54a7b755d3975f8f03cf95f'
HISTORICAL_WRAPPER_SHA='a80d359866637bb4889226e907debdf9cc9f1b996282d856a8402579c2c1b20a'
R8_EVAL_WRAPPER_SHA='a644846c24a062667342bbfac723125bb7990b067a89f84e1d820f8f6686b184'
R7_INVENTORY_SHA='926007d95323e743154e6d65ea55b08d9f5f947e5630f57ea10ddcb8a6a63265'
R8_INVENTORY_SHA='99ec141b7f5a88eeca12fb70a5d29e8fc33237fe39e5c29cbcc40f1e1d163935'
OLD_FORWARD_SHA='c3881ed8bc8fda9882e2822a6763a3084fe43b49c2ecbfaa9875b36aeda96037'
NEW_FORWARD_SHA='79680a4dade1aaa963c59ab472c06dc7ec16d0aa57ab3d8b24539ca38b6414c1'
PROBE_SOURCE_SHA='bfbb5ff16ec9db744eee9a544d98c1e7096d745d19cda7a7ea46b5907dccd8d0'
ORIGINAL_SPEC_SHA='490acd6f4efdeb0bf42839e70d74ff9b1666e8e7d025d331b7ead38231fcd7fe'
OLD_RELEASE_HELPER_SHA='b31beeeafa6973e5a012b4c74f41d9c0fa805ae3b6e02e0a34b4ea951a26367b'
FAILED_RUNTIME='stage5-r8-release-runtime-v2'
FAILED_RUNTIME_JOB=FAILED_RUNTIME+'-build-dev'
FAILED_RUNTIME_PLAN_SHA='a5a3c436db00330dcb4c75045cc9e37a19be738ba92682afbdecaec08af75528'
FAILED_RUNTIME_WRAPPER_SHA='27e21438be733ca569341ad020ca666e0712572f46f57f8b6c5a53a0f7733225'
FAILED_RUNTIME_EXIT_SHA='e9e69c486f96b1b1de31e4876616bc556a038db916df42e5b025a9733c0512ab'
FAILED_RUNTIME_PHASE_SHA='3ccc2be453d8ab54c23f6406cf7f99f952b50b0bb18e420c85335cfa130c65c5'
PROJECT_LICENSE_SHA='b5f001e7a565f35d6f531f17748a31aed35f144b91439d9c17bc48140b94251f'
PROJECT_LICENSE_BYTES=1085
PROJECT_LICENSE_BLOB='d501454ce33cb6bca92169218e62777435b0e7cf'
PROJECT_LICENSE_COMMIT='aaab373e0954f1ce80e5a987ef20f0e2db67dc8d'
LICENSE_GIT_RECEIPT_SHA='20310c2410d1f33606d7507678acc20b992b8f8a74403d5491542a26dc39b5a7'
LICENSE_INSTALLER_SHA='c45374cd4d5e64abbe2f23bc87229d1703552b8a4cab9b473af277939bc43ffd'
LICENSE_PARENT_SHA='f21bd0b814f7012bc761abacf305da6cadd7fcdb9ced26926ef4fd30b3647a3a'
R8_SOURCE_ARCHIVE_SHA='d78ca8d4a871d1a7378acd41a717831bd28bc397b23a9e16076c6b72dfce8636'
ACTUAL_PLAN_SHAS={EVAL:'08af1d294320f39ccbc1ae1b74d8197ec825702ca316d718c91d27367df26f5f',
    RUNTIME:'29c2790d5d32ae8fea1f9e59da2cefa1c6e085090a71137825d23aaaf3b47f7f',
    FORMAL:'7f2d124be5300e227c40ec423ffba67939112eae5424e5e76af8620200a1d75a'}
R8_ADDITIONS={'casmi26/docs/source_snapshots/stage5_forward_sim_wrapper_before_root_guard.py':OLD_FORWARD_SHA,
    'casmi26/scripts/probe_stage5_root_guard_gpu_v1.py':PROBE_SOURCE_SHA}
PROBE_CORE=('src/models/stage5_iceberg_tensor.py','src/models/stage5_glacier_tensor.py',
    'src/pipeline/stage5_evaluation.py','src/inference/stage5_runtime.py',
    'src/pipeline/stage5_features.py','src/reranker/stage5_ranker.py')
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
        need(value.get('source')==str(Path(root)/'stage5/source/repo-r8/casmi26'),
            'all_three_recovery_plans_must_use_exact_sealed_R8_source')
    need(all(sha(path)==ACTUAL_PLAN_SHAS[value['phase_id']] for path,value in zip(paths,plans)),
        'exact_actual_prepared_eval3_runtime3_formal3_plan_bytes_required')
    need(plans[1]['evaluation_work']==plans[2]['evaluation_work']==plans[0]['work'] and plans[2]['runtime_work']==plans[1]['work'],
        'actual_phase_roots_must_join_original_DAG')
    if pins:
        for path,pin in zip(paths,pins):need(sha(path)==pin,'actual_plan_pin_mismatch')
    for value in plans:
        item=value['wrapper'];need(sha(item['path'])==item['sha256'],'executing_reviewed_DAG_source_required')
    need(plans[0]['wrapper']['sha256']==R8_EVAL_WRAPPER_SHA,'actual_reviewed_R8_eval_operator_required')
    for value in plans[1:]:
        helper=value.get('release_helper',{});h=helper.get('sha256','')
        need(HEX.fullmatch(h) and h!=OLD_RELEASE_HELPER_SHA and sha(helper['path'])==h
            and Path(helper['path'])==Path(root)/'stage5/runtime/operator_scripts'/(h+'.py'),
            'actual_new_portable_release_helper_required')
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


def recovery_inputs(plan,resolve,forward_identity):
    """Validate bounded R8 evidence without opening any large context or key.

    ``resolve`` maps original absolute compute paths to the actual local file or
    its returned private member. Historical array/record descriptors are only
    reconciled with original producer commitments; they are never rehashed here.
    """
    root=Path(plan['root']);stage=root/'stage5';work=Path(plan['work'])
    need(plan.get('phase_id')==EVAL and work==stage/'evaluation'/EVAL
        and plan.get('source')==str(stage/'source/repo-r8/casmi26')
        and plan.get('wrapper',{}).get('sha256')==R8_EVAL_WRAPPER_SHA,
        'exact_R8_recovery_evaluation_scope_required')
    recovery=plan.get('recovery',{})
    need(recovery.get('format')=='stage5-r8-exact-context-adoption-v1'
        and recovery.get('old_work')==str(stage/'evaluation'/HISTORICAL_EVAL)
        and recovery.get('historical_folds')==[0,1,2,3] and recovery.get('recompute_folds')==[4]
        and set(recovery.get('allowed_r8_source_additions',[]))==set(R8_ADDITIONS),
        'exact_historical_four_plus_actual_new_fold4_required')
    selected={}
    def file(path,category):
        path=Path(path);need(path.is_absolute() and '..' not in path.parts
            and path.is_relative_to(stage),'recovery_small_input_outside_explicit_stage5_root')
        actual=resolve(path);regular(actual)
        selected[str(path)]={'path':path,'actual':actual,'category':category}
        return actual
    def pinned(row,category,expected=None):
        need(isinstance(row,dict) and HEX.fullmatch(row.get('sha256','')),'actual_recovery_descriptor_required')
        p=file(row.get('path',''),category)
        need(sha(p)==row['sha256'] and (expected is None or row['sha256']==expected),
            'actual_recovery_descriptor_SHA_mismatch')
        return p
    oldplan=pinned(recovery.get('historical_plan'),'historical_producer_plan',HISTORICAL_PLAN_SHA)
    need(read(oldplan).get('phase_id')==HISTORICAL_EVAL
        and read(oldplan).get('wrapper',{}).get('sha256')==HISTORICAL_WRAPPER_SHA,
        'historical_plan_must_disclose_original_producer')
    need(recovery.get('historical_wrapper',{}).get('sha256')==HISTORICAL_WRAPPER_SHA,
        'original_historical_operator_pin_required')
    oldinv=pinned(recovery.get('r7_inventory'),'private_source_inventory',R7_INVENTORY_SHA)
    inventory=plan.get('source_inventory')
    if isinstance(inventory,str):inventory={'path':inventory,'sha256':plan.get('source_inventory_sha256')}
    newinv=pinned(inventory,'private_source_inventory',R8_INVENTORY_SHA)
    old,new=read(oldinv),read(newinv);wrapper='casmi26/src/models/forward_sim_wrapper.py'
    need(len(old)==345 and len(new)==347 and set(new)-set(old)==set(R8_ADDITIONS)
        and set(old)<=set(new),'actual_exact_345_to_347_inventory_topology_required')
    need(old.get(wrapper,{}).get('sha256')==OLD_FORWARD_SHA
        and new.get(wrapper,{}).get('sha256')==NEW_FORWARD_SHA
        and all(new[n]==item for n,item in old.items() if n!=wrapper)
        and all(new[n].get('sha256')==h for n,h in R8_ADDITIONS.items()),
        'only_reviewed_forward_guard_may_change_original_source')
    compat_path=pinned(recovery.get('compatibility'),'private_recovery_compatibility');compat=read(compat_path)
    need(compat.get('format')=='stage5-r8-wrapper-compatibility-actual-v1'
        and compat.get('old_wrapper_sha256')==OLD_FORWARD_SHA and compat.get('new_wrapper_sha256')==NEW_FORWARD_SHA
        and compat.get('source_r7_inventory_sha256')==R7_INVENTORY_SHA
        and compat.get('source_r8_inventory_sha256')==R8_INVENTORY_SHA
        and all(compat.get(k) is True for k in ('actual_probe_completed','supported_numeric_path_unchanged',
            'empty_author_root_is_unavailable','genuine_backend_errors_propagate','binding_omits_wrapper_sha256_disclosed'))
        and compat.get('old_contexts_executed_under_new_wrapper') is False,
        'bounded_actual_compatibility_and_historical_execution_disclosure_required')
    scope=compat.get('scope',{})
    need(isinstance(scope,dict) and all(isinstance(scope.get(k),str) and bool(scope[k].strip()) for k in
        ('supported_numeric_claim','error_boundary','unavailable_case','old_contexts'))
        and scope.get('training_or_indices_rebuilt') is False
        and scope.get('full_CV_or_native400_or_Kaggle_success_claimed') is False
        and 'not universal bitwise replay' in scope['supported_numeric_claim']
        and 'not identification of the actual CASMI failing request' in scope['unavailable_case'],
        'actual_structured_finite_probe_scope_and_no_extra_completion_claim_required')
    probe_path=pinned(compat.get('actual_probe'),'private_recovery_actual_probe');probe=read(probe_path)
    probe_job='stage5-r8-root-guard-gpu-probe-v1'
    probe_exit_path=pinned(compat.get('actual_probe_job_exit'),'private_recovery_probe_exit')
    need(Path(compat['actual_probe_job_exit']['path'])==stage/'runtime/jobs'/(probe_job+'.exit.json'),
        'actual_probe_job_exit_scope_mismatch')
    probe_spec_path=file(stage/'runtime/jobs'/(probe_job+'.json'),'private_recovery_probe_spec')
    probe_spec,probe_exit=read(probe_spec_path),read(probe_exit_path)
    probe_command=digest([probe_spec['command'],str(Path(probe_spec['cwd']).absolute()),probe_spec['smoke_only'],probe_spec.get('deps',[])])
    need(probe_spec.get('job_id')==probe_exit.get('job_id')==probe_job
        and probe_exit.get('status')=='SUCCEEDED' and probe_exit.get('exit_code')==0
        and probe_exit.get('child_returncode')==0 and probe_exit.get('command_sha256')==probe_command,
        'actual_probe_separate_job_must_have_real_command_bound_SUCCEEDED0_child0_exit')
    need(probe.get('format')=='casmi26-stage5-forward-root-admissibility-probe-v1'
        and probe.get('status')=='ACTUAL_CUDA_FORWARD_ROOT_GUARD_COMPATIBILITY_VERIFIED'
        and probe.get('actual_cuda') is True and probe.get('torch_snapshot_preserved') is True
        and probe.get('source_delta_scope_validated') is True
        and set(probe.get('real_forward_channels',[]))=={'iceberg','glacier'}
        and probe.get('old_wrapper_sha256')==OLD_FORWARD_SHA and probe.get('new_wrapper_sha256')==NEW_FORWARD_SHA
        and probe.get('probe_source_sha256')==PROBE_SOURCE_SHA and probe.get('rdkit_version')=='2026.03.3'
        and probe.get('old_contexts_recomputed_or_relabelled_here') is False
        and probe.get('full_CV_or_400_or_Kaggle_completed') is False,
        'actual_CUDA_guard_probe_cannot_claim_other_scientific_completion')
    need(all(probe.get('unchanged_source_files',{}).get(n)==new['casmi26/'+n]['sha256'] for n in PROBE_CORE)
        and probe.get('source_commit')=='e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6'
        and probe.get('source_tree_sha256')=='9e03117d6e375948d2dddd36ac86a61327b63c40bc544028b2a138c39d24dbe7'
        and probe.get('source_license_sha256')=='611892e1b74471385c70d627fbc8466ba143ff6e92a17e32e9d937da67c62d0c',
        'unchanged_actual_tensor_driver_and_author_source_required')
    weights=probe.get('checkpoint_sha256',{});expected_weights={
        '2752e31fb7acbc51ce7c7b4de089fd57dbb66ce93349a4fb8521108ffc933109',
        'b0d87deabc470dfa8379287f443067cfc2bec4999f17ef0f507702b3e4640b5b',
        '59c8d1d7f8838fda53282bed99af3988d070f1c9928a4d78d8a96b4d7265dd2a'}
    need(len(weights)==3 and set(weights.values())==expected_weights
        and set(forward_identity)=={'iceberg','glacier'}
        and probe.get('model_fingerprints',{}).get('old')==probe.get('model_fingerprints',{}).get('new')==forward_identity,
        'actual_probe_weights_and_formal_forward_fingerprints_must_match')
    numeric=probe.get('valid_cuda_comparison',{});boundary=probe.get('backend_error_boundary',{});bad=probe.get('unsupported_root',{})
    need(numeric.get('channel')=='iceberg' and numeric.get('requests')==6 and numeric.get('all_close') is True
        and numeric.get('raw_smiles_unchanged') is True and numeric.get('numeric_cache_used') is False
        and probe.get('new_glacier_real_valid_requests')==6
        and all(boundary.get(k) is True for k in ('explicitly_injected_after_numerical_probe',
            'valid_request_error_propagated_unchanged','injected_error_is_a_boundary_test_not_a_model_failure'))
        and boundary.get('numeric_inference_error_suppressed') is False
        and bad.get('source')=='public_MSG4M_not_CASMI' and bad.get('raw_atoms')==16 and bad.get('author_root_atoms')==0
        and bad.get('old_backend_failed_as_expected') is True and bad.get('new_iceberg_available') is False
        and bad.get('new_reason')=='iceberg_empty_author_root' and bad.get('new_glacier_available') is True
        and bad.get('public_source_sha256')=='1f8ca23530d594836a29f7b07daff3698b558135604d957d3c5d82b58ff95e5f'
        and bad.get('public_source_line')==46779,
        'real_six_request_finite_probe_and_explicit_backend_error_boundary_required')
    adoption_path=file(work/'context-adoption.actual.json','private_recovery_adoption');adoption=read(adoption_path)
    need(adoption.get('format')=='stage5-r8-exact-context-adoption-v1'
        and adoption.get('status')=='ORIGINAL_F0_F3_EXACT_BYTES_ADOPTED_PENDING_NEW_COLLECTOR_BINDING_CHECK'
        and adoption.get('new_wrapper_sha256')==NEW_FORWARD_SHA
        and adoption.get('original_context_producer_not_rewritten') is True
        and adoption.get('original_binding_omits_wrapper_sha256_disclosed') is True
        and adoption.get('new_collector_exact_binding_verified') is False
        and adoption.get('full_contexts_or_cv_completed') is False,
        'immutable_prepare_time_pending_adoption_must_not_be_relabelled_complete')
    need(adoption.get('compatibility',{}).get('sha256')==sha(compat_path)
        and Path(adoption['compatibility']['path'])==Path(recovery['compatibility']['path']),
        'adoption_must_pin_actual_compatibility_bytes')
    oldwork=Path(recovery['old_work']);oldprepare=file(oldwork/'phase-receipts/prepare.actual.json','historical_prepare_receipt')
    prepared=read(oldprepare)
    need(prepared.get('phase')=='prepare' and prepared.get('status')=='ACTUAL_PHASE_COMPLETED'
        and prepared.get('phase_completed_by_actual_execution') is True
        and prepared.get('plan_sha256')==HISTORICAL_PLAN_SHA and prepared.get('wrapper_sha256')==HISTORICAL_WRAPPER_SHA
        and prepared.get('result',{}).get('prepared_spec',{}).get('sha256')==ORIGINAL_SPEC_SHA,
        'original_successful_preparation_is_historical_not_new_execution')
    original_spec=pinned(adoption.get('original_spec',{}).get('historical'),'historical_prepared_spec',ORIGINAL_SPEC_SHA)
    adopted_spec=pinned(adoption.get('original_spec',{}).get('adopted'),'private_adopted_prepared_spec',ORIGINAL_SPEC_SHA)
    need(Path(adoption['original_spec']['historical']['path'])==oldwork/'evaluation-spec.json'
        and Path(adoption['original_spec']['adopted']['path'])==work/'evaluation-spec.json',
        'exact_original_prepared_spec_paths_required')
    prep_pair=adoption.get('original_preparation_receipt',{})
    original_preparation=pinned(prep_pair.get('historical'),'historical_prepared_receipt')
    adopted_preparation=pinned(prep_pair.get('adopted'),'private_adopted_prepared_receipt')
    need(Path(prep_pair['historical']['path'])==oldwork/'evaluation-spec.json.actual_receipt.json'
        and Path(prep_pair['adopted']['path'])==work/'evaluation-spec.json.actual_receipt.json'
        and original_preparation.read_bytes()==adopted_preparation.read_bytes()
        and read(original_preparation).get('status')=='ACTUAL_EVALUATION_SPEC_PREPARED'
        and read(original_preparation).get('manifest',{}).get('sha256')==ORIGINAL_SPEC_SHA,
        'actual_original_prepared_receipt_bytes_required')
    failed_spec_path=file(stage/'runtime/jobs'/(HISTORICAL_FAILED_JOB+'.json'),'historical_failure_job_spec')
    failed_exit_path=file(stage/'runtime/jobs'/(HISTORICAL_FAILED_JOB+'.exit.json'),'historical_failure_exit')
    failed_spec,failed_exit=read(failed_spec_path),read(failed_exit_path)
    failed_command=digest([failed_spec['command'],str(Path(failed_spec['cwd']).absolute()),failed_spec['smoke_only'],failed_spec.get('deps',[])])
    need(failed_spec.get('job_id')==failed_exit.get('job_id')==HISTORICAL_FAILED_JOB
        and failed_exit.get('status')=='FAILED' and failed_exit.get('exit_code')==1 and failed_exit.get('child_returncode')==1
        and failed_exit.get('command_sha256')==failed_command
        and adoption.get('historical_failed_exit_preserved',{}).get('sha256')==sha(failed_exit_path),
        'actual_unchanged_FAILED1_child1_history_must_remain_outside_success_closure')
    input_path=file(work/'full-contexts/cv_input.json','private_science_json');inputs=read(input_path)
    context_rows=inputs.get('contexts',[]);contexts={r['fold']:r for r in context_rows}
    historical=adoption.get('historical_contexts',[])
    need(len(historical)==4 and [r.get('fold') for r in historical]==[0,1,2,3]
        and len(context_rows)==5 and set(contexts)==set(range(5))
        and inputs.get('expected_molecules')==1250 and inputs.get('expected_np')==250,
        'all_historical_contexts_and_new_context4_required')
    for item in historical:
        fold=item['fold'];bound=contexts[fold]
        need(item.get('executed_under_new_wrapper') is False
            and item.get('historical_forward_wrapper_sha256')==OLD_FORWARD_SHA,
            'historical_context_must_retain_actual_old_producer')
        for name,suffix,pin in (('record','.json',bound['sha256']),('receipt','.receipt.json',bound['execution_receipt_sha256'])):
            pair=item[name];a,b=pair['historical'],pair['adopted']
            need(pair.get('same_device_inode') is True and pair.get('historical_producer_receipt_not_modified') is True
                and Path(a['path'])==oldwork/'full-contexts/features'/('outer_'+str(fold)+suffix)
                and Path(b['path'])==work/'full-contexts/features'/('outer_'+str(fold)+suffix)
                and a['sha256']==b['sha256']==pin and a['bytes']==b['bytes'],
                'unchanged_historical_context_or_receipt_commitment_required')
    full=file(work/'phase-receipts/full-contexts.actual.json','private_phase_receipt');full_receipt=read(full);result=full_receipt.get('result',{})
    current_prepare=file(work/'phase-receipts/prepare.actual.json','private_phase_receipt');prepare_receipt=read(current_prepare);newprep=prepare_receipt.get('result',{})
    for phase,receipt in (('prepare',prepare_receipt),('full-contexts',full_receipt)):
        need(receipt.get('phase')==phase and receipt.get('status')=='ACTUAL_PHASE_COMPLETED'
            and receipt.get('phase_completed_by_actual_execution') is True
            and receipt.get('wrapper_sha256')==R8_EVAL_WRAPPER_SHA,
            'actual_R8_recovery_prepare_and_full_collection_receipts_required')
    need(result.get('exact_historical_folds_binding_checked_by_unchanged_driver')==[0,1,2,3]
        and result.get('actually_restored_fold')==4 and result.get('historical_contexts_executed_under_new_wrapper') is False
        and result.get('old_failed_job_changed_or_relabelled') is False
        and result.get('historical_context_adoption',{}).get('sha256')==sha(adoption_path)
        and newprep.get('original_preparation_adopted_not_rerun') is True
        and newprep.get('historical_contexts_executed_under_new_wrapper') is False
        and newprep.get('historical_context_adoption',{}).get('sha256')==sha(adoption_path),
        'actual_new_collector_binding_check_cannot_be_replaced_by_prepare_claim')
    need(result.get('new_fold4_record',{}).get('sha256')==contexts[4]['sha256']
        and result.get('new_fold4_receipt',{}).get('sha256')==contexts[4]['execution_receipt_sha256'],
        'actual_new_fold4_producer_commitment_required')
    return selected,{'status':'ACTUAL_R8_RECOVERY_HISTORY_AND_NEW_COMPLETION_RECONCILED',
        'adoption_sha256':sha(adoption_path),'compatibility_sha256':sha(compat_path),'actual_probe_sha256':sha(probe_path),
        'source_r7_inventory_sha256':sha(oldinv),'source_r8_inventory_sha256':sha(newinv),
        'actual_probe_job_spec_sha256':sha(probe_spec_path),'actual_probe_job_exit_sha256':sha(probe_exit_path),
        'historical_failed_job':HISTORICAL_FAILED_JOB,'historical_failed_spec_sha256':sha(failed_spec_path),
        'historical_failed_exit_sha256':sha(failed_exit_path),'historical_failure_is_success_dependency':False,
        'historical_context_folds':[0,1,2,3],'historical_contexts_relabelled_as_R8_execution':False,
        'actually_restored_fold':4,'large_records_or_original_observation_receipts_returned':False,
        'large_context_fullSHA_independently_recomputed_here':False,'probe_numeric_scope':'six_ICEBERG_old_new_pairs_plus_six_new_GLACIER_controls_not_universal_parity'}


def recovery_evidence(plan,formal,inv,jobs):
    need(HISTORICAL_FAILED_JOB not in jobs,'historical_FAILED_job_cannot_enter_success_closure')
    mf=inv.root/Path(formal['formal_manifest_archive_path']).relative_to('private');manifest=read(mf)
    config=read(mf.parent/manifest['layout']['runtime_config'])
    wrapper=module(plan['wrapper']['path'],R8_EVAL_WRAPPER_SHA,'_stage5_return_R8_source_validator')
    wrapper.validate_operator_files(plan)  # Actual small frozen source files, never learned arrays.
    selected,result=recovery_inputs(plan,lambda p:p,config['model_score_binding']['forward_checkpoints_sha256'])
    for value in selected.values():
        name='private/'+value['path'].relative_to(inv.root).as_posix()
        if name not in inv.rows:inv.add(value['actual'],value['category'])
    inv.json('derived/R8_recovery_actual.json',result)
    return result


def recovery_formal_context(plans,result,resolve):
    runtime,formal=plans[1:];work=Path(formal['work']);context=read(resolve(work/'actual-context/actual_source_context.json'))
    receipt=read(resolve(work/'actual-context/completion_receipt.json'));d=context.get('stage5_r8_recovery',{})
    bound=receipt.get('R8_recovery_binding',{})
    for key,pin in (('source_r7_inventory',R7_INVENTORY_SHA),('source_inventory',R8_INVENTORY_SHA),
        ('compatibility_receipt',result['compatibility_sha256']),('actual_probe',result['actual_probe_sha256']),
        ('old_wrapper_snapshot',OLD_FORWARD_SHA)):
        need(d.get(key,{}).get('sha256')==pin,'formal_actual_context_recovery_descriptor_mismatch')
    need(set(d.get('allowed_r8_source_additions',[]))==set(R8_ADDITIONS)
        and bound.get('R8_inventory_sha256')==R8_INVENTORY_SHA
        and bound.get('compatibility_receipt',{}).get('sha256')==result['compatibility_sha256']
        and bound.get('actual_probe',{}).get('sha256')==result['actual_probe_sha256']
        and bound.get('old_wrapper_snapshot',{}).get('sha256')==OLD_FORWARD_SHA
        and bound.get('historical_contexts_relabelled_as_new_execution') is False
        and receipt.get('status')=='ACTUAL_DEV_SOURCE_CONTEXT_COMPLETED'
        and receipt.get('context',{}).get('sha256')==sha(resolve(work/'actual-context/actual_source_context.json'))
        and receipt.get('finalizer_source_sha256')==formal.get('finalizer',{}).get('sha256'),
        'actual_finalizer_must_close_R8_probe_compatibility_and_historical_producer_scope')
    h=runtime.get('release_helper',{}).get('sha256','')
    need(HEX.fullmatch(h) and h!=OLD_RELEASE_HELPER_SHA and h==formal.get('release_helper',{}).get('sha256'),
        'runtime_and_formal_must_share_actual_new_portable_release_helper')
    for plan,leaf in ((runtime,'dev-release-spec.json.build_actual_receipt.json'),
        (formal,'formal-release-spec.json.build_actual_receipt.json')):
        br=read(resolve(Path(plan['work'])/leaf))
        need(br.get('wrapper_sha256')==h and br.get('status')=='ACTUAL_STAGE5_RELEASE_BUNDLE_BUILT'
            and br.get('actual_builder_exit_code')==0,'actual_dev_and_formal_builders_must_bind_new_portable_helper')


def deployment_recovery_inputs(plans,resolve,formal_manifest,*,live=False):
    """One legal notice supplement and a preserved deployment failure.

    The installed receipt is only a candidate until a distinct parent observed
    actual installer exit zero and absence of its failure receipt. Control-side
    verification reconciles those returned producer bytes; it cannot inspect a
    remote file that was deliberately not returned.
    """
    root=Path(plans[0]['root']);stage=root/'stage5';runtime,formal=plans[1:]
    need(runtime.get('phase_id')==RUNTIME and formal.get('phase_id')==FORMAL,
        'new_runtime3_and_formal3_are_required_after_preserved_runtime2_failure')
    selected={}
    def file(path,category):
        p=Path(path);need(p.is_absolute() and '..' not in p.parts and p.is_relative_to(stage),
            'deployment_small_input_outside_explicit_stage5_root')
        actual=resolve(p);regular(actual);selected[str(p)]={'path':p,'actual':actual,'category':category};return actual
    def pinned(row,category,pin=None):
        need(isinstance(row,dict) and HEX.fullmatch(row.get('sha256','')),'actual_deployment_descriptor_required')
        p=file(row.get('path',''),category)
        need(sha(p)==row['sha256'] and (pin is None or row['sha256']==pin),'actual_deployment_small_input_SHA_mismatch')
        if 'size_bytes' in row:need(p.stat().st_size==row['size_bytes'],'actual_deployment_small_input_size_mismatch')
        return p
    for key in ('license_supplement_receipt','license_supplement_execution'):
        need(runtime.get(key)==formal.get(key) and isinstance(runtime.get(key),dict),
            'both_new_plans_must_pin_same_actual_license_receipt_and_parent_execution')
    receipt_path=pinned(runtime['license_supplement_receipt'],'private_license_installation_receipt')
    need(Path(runtime['license_supplement_receipt']['path'])==stage/'provenance/r8-license-supplement-v1/installation_actual.json',
        'exact_independent_license_supplement_scope_required')
    receipt=read(receipt_path);notice=receipt.get('license',{})
    need(receipt.get('format')=='stage5-r8-license-supplement-installation-actual-v1'
        and receipt.get('status')=='ACTUAL_GIT_PINNED_LICENSE_SUPPLEMENT_INSTALLED'
        and receipt.get('phase_id')=='stage5-r8-license-supplement-v1'
        and receipt.get('original_R8_sealed_member_count')==347
        and receipt.get('separate_nonnumeric_legal_supplement_count')==1
        and receipt.get('all_347_original_source_files_full_SHA_and_stat_unchanged') is True
        and all(receipt.get(k) is False for k in ('original_inventory_rewritten','original_archive_rewritten',
            'models_policy_tensor_runtime_CV_or_score_data_changed','sealed_original_claimed_as_348_members',
            'full_CV_native400_Kaggle_or_compliance_success_claimed'))
        and receipt.get('success_acceptance_requires_actual_exit_zero_and_no_failure_receipt') is True
        and receipt.get('failure_actual_receipt_has_precedence_over_this_file') is True,
        'actual_notice_installation_must_preserve_original_347_and_cannot_self_claim_successful_exit')
    need(receipt.get('original_inventory',{}).get('sha256')==R8_INVENTORY_SHA
        and receipt.get('original_archive',{}).get('sha256')==R8_SOURCE_ARCHIVE_SHA
        and receipt.get('installer_source',{}).get('sha256')==LICENSE_INSTALLER_SHA
        and HEX.fullmatch(receipt.get('original_347_snapshot_before_and_after_sha256','')),
        'actual_original_R8_inventory_archive_and_installer_binding_required')
    need(Path(notice.get('path',''))==stage/'source/repo-r8/casmi26/LICENSE'
        and notice.get('sha256')==PROJECT_LICENSE_SHA and notice.get('size_bytes')==PROJECT_LICENSE_BYTES,
        'only_exact_extensionless_Git_pinned_project_LICENSE_is_allowed')
    notice_path=pinned(notice,'private_git_pinned_license_notice',PROJECT_LICENSE_SHA)
    need(notice_path.stat().st_size==PROJECT_LICENSE_BYTES
        and hashlib.sha1(b'blob '+str(PROJECT_LICENSE_BYTES).encode()+b'\0'+notice_path.read_bytes()).hexdigest()==PROJECT_LICENSE_BLOB,
        'returned_actual_license_bytes_must_match_exact_Git_blob')
    git_path=pinned(receipt.get('git_provenance_receipt'),'private_license_Git_provenance',LICENSE_GIT_RECEIPT_SHA);git=read(git_path)
    need(receipt.get('git_commit_sha1')==git.get('git_commit_sha1')==PROJECT_LICENSE_COMMIT
        and receipt.get('git_blob_sha1')==git.get('git_blob_sha1')==PROJECT_LICENSE_BLOB
        and git.get('format')=='stage5-git-tracked-license-source-v1' and git.get('tracked_path')=='casmi26/LICENSE'
        and git.get('file_sha256')==PROJECT_LICENSE_SHA and git.get('size_bytes')==PROJECT_LICENSE_BYTES
        and git.get('tracked_regular_file') is True and git.get('commit_blob_binding_verified') is True,
        'actual_original_Git_commit_blob_notice_provenance_required')
    execution_path=pinned(runtime['license_supplement_execution'],'private_license_parent_execution');execution=read(execution_path)
    need(Path(runtime['license_supplement_execution']['path'])==stage/'provenance/r8-license-supplement-parent-v1/execution_acceptance_actual.json',
        'exact_independent_parent_acceptance_scope_required')
    need(execution.get('format')=='stage5-r8-license-supplement-execution-acceptance-v1'
        and execution.get('status')=='ACTUAL_LICENSE_SUPPLEMENT_EXECUTION_ACCEPTED'
        and execution.get('actual_child_returncode')==0 and execution.get('installer_source_sha256')==LICENSE_INSTALLER_SHA
        and execution.get('failure_receipt_absent') is True
        and execution.get('acceptance_producer_source_sha256')==LICENSE_PARENT_SHA
        and execution.get('installation_receipt',{}).get('sha256')==sha(receipt_path)
        and Path(execution['installation_receipt'].get('path',''))==Path(runtime['license_supplement_receipt']['path'])
        and execution['installation_receipt'].get('size_bytes')==receipt_path.stat().st_size
        and execution.get('final_license',{}).get('sha256')==PROJECT_LICENSE_SHA
        and execution.get('final_license',{}).get('size_bytes')==PROJECT_LICENSE_BYTES
        and Path(execution['final_license'].get('path',''))==Path(notice['path'])
        and execution.get('original_inventory',{}).get('sha256')==R8_INVENTORY_SHA
        and execution.get('original_archive',{}).get('sha256')==R8_SOURCE_ARCHIVE_SHA,
        'actual_parent_exit0_and_no_failure_acceptance_is_mandatory_for_notice_candidate')
    need(execution.get('original_347_postexit_full_sha_and_stat_match_installation') is True
        and execution.get('models_policy_tensor_runtime_CV_or_score_data_changed') is False,
        'actual_parent_must_independently_recheck_original_347_after_installer_exit')
    pinned(receipt.get('installer_source'),'private_license_installer_source',LICENSE_INSTALLER_SHA)
    parent_source=pinned(execution.get('acceptance_producer_source'),'private_license_parent_source',LICENSE_PARENT_SHA)
    child_exit_path=pinned(execution.get('actual_child_exit_evidence'),'private_license_actual_child_exit')
    parent_intent_path=pinned(execution.get('parent_intent'),'private_license_parent_intent')
    parent_scope=stage/'provenance/r8-license-supplement-parent-v1'
    need(Path(execution['actual_child_exit_evidence']['path'])==parent_scope/'actual_child_exit.json'
        and Path(execution['parent_intent']['path'])==parent_scope/'intent.json'
        and Path(receipt['installer_source']['path'])==stage/'runtime/operator_scripts'/(LICENSE_INSTALLER_SHA+'.py'),
        'original_parent_exit_intent_and_installer_source_paths_required')
    child_exit,parent_intent=read(child_exit_path),read(parent_intent_path)
    command=parent_intent.get('command',[])
    command_pin=hashlib.sha256((json.dumps(command,sort_keys=True,indent=2)+'\n').encode()).hexdigest()
    need(parent_intent.get('format')=='stage5-license-parent-once-intent-v1'
        and child_exit.get('format')=='stage5-license-parent-observed-child-exit-v1'
        and child_exit.get('actual_child_returncode')==0
        and child_exit.get('command_sha256')==parent_intent.get('command_sha256')==command_pin
        and child_exit.get('installer_source_sha256')==parent_intent.get('installer',{}).get('sha256')==LICENSE_INSTALLER_SHA
        and child_exit.get('parent_source',{}).get('sha256')==parent_intent.get('parent_source',{}).get('sha256')==sha(parent_source)
        and len(command)>=4 and command[1]=='-B' and command[3]=='install'
        and Path(command[2])==stage/'runtime/operator_scripts'/(LICENSE_INSTALLER_SHA+'.py'),
        'actual_parent_intent_and_observed_installer_child_exit_must_share_exact_command')
    failure=stage/'provenance/r8-license-supplement-v1/failure_actual.json'
    if live:need(not failure.exists() and not failure.is_symlink(),'license_failure_receipt_has_precedence_over_success_candidate')
    failed_spec_path=file(stage/'runtime/jobs'/(FAILED_RUNTIME_JOB+'.json'),'historical_runtime_failure_spec')
    failed_exit_path=file(stage/'runtime/jobs'/(FAILED_RUNTIME_JOB+'.exit.json'),'historical_runtime_failure_exit')
    failed_phase_path=file(stage/'release'/FAILED_RUNTIME/'phase-receipts/build-dev.failed.json','historical_runtime_failed_phase')
    failed_plan_path=file(stage/'runtime/release-plans'/(FAILED_RUNTIME+'.json'),'historical_runtime_plan')
    failed_spec,failed_exit,failed_phase=read(failed_spec_path),read(failed_exit_path),read(failed_phase_path)
    failed_plan=read(failed_plan_path)
    expected=digest([failed_spec['command'],str(Path(failed_spec['cwd']).absolute()),failed_spec['smoke_only'],failed_spec.get('deps',[])])
    need(sha(failed_exit_path)==FAILED_RUNTIME_EXIT_SHA and sha(failed_phase_path)==FAILED_RUNTIME_PHASE_SHA
        and sha(failed_plan_path)==FAILED_RUNTIME_PLAN_SHA and failed_plan.get('phase_id')==FAILED_RUNTIME
        and failed_plan.get('wrapper',{}).get('sha256')==FAILED_RUNTIME_WRAPPER_SHA
        and failed_spec.get('job_id')==failed_exit.get('job_id')==FAILED_RUNTIME_JOB
        and failed_exit.get('status')=='FAILED' and failed_exit.get('exit_code')==1 and failed_exit.get('child_returncode')==1
        and failed_exit.get('command_sha256')==expected
        and failed_phase.get('status')=='POST_CV_RELEASE_RUNTIME_PHASE_FAILED' and failed_phase.get('phase')=='build-dev'
        and failed_phase.get('plan_sha256')==FAILED_RUNTIME_PLAN_SHA and failed_phase.get('wrapper_sha256')==FAILED_RUNTIME_WRAPPER_SHA
        and failed_phase.get('scientific_completion_claimed') is False,
        'actual_runtime2_FAILED1_history_must_be_preserved_outside_new_success_closure')
    rows={r['path']:r for r in formal_manifest['files']};license_row=rows.get('LICENSE',{})
    need(license_row.get('sha256')==PROJECT_LICENSE_SHA and license_row.get('size_bytes')==PROJECT_LICENSE_BYTES
        and license_row.get('role')=='source','actual_formal_bundle_must_include_exact_project_LICENSE_notice')
    result={'status':'ACTUAL_RUNTIME3_NOTICE_RECOVERY_RECONCILED','historical_failed_runtime_job':FAILED_RUNTIME_JOB,
        'historical_failed_spec_sha256':sha(failed_spec_path),'historical_failed_exit_sha256':sha(failed_exit_path),
        'historical_failed_plan_sha256':sha(failed_plan_path),
        'historical_failed_phase_sha256':sha(failed_phase_path),'historical_runtime_failure_is_success_dependency':False,
        'license_installation_receipt_sha256':sha(receipt_path),'license_parent_execution_sha256':sha(execution_path),
        'actual_Git_provenance_sha256':sha(git_path),'actual_parent_installer_exit_code':0,
        'failure_absence_is_actual_parent_and_pack_producer_evidence_not_control_remote_inspection':True,
        'original_R8_inventory_sha256':R8_INVENTORY_SHA,'original_347_source_inventory_unchanged':True,
        'numeric_or_model_bytes_changed':False,'license_sha256':PROJECT_LICENSE_SHA,'license_size_bytes':PROJECT_LICENSE_BYTES}
    return selected,result


def deployment_recovery_evidence(plans,formal,inv,jobs):
    need(FAILED_RUNTIME_JOB not in jobs,'failed_runtime2_cannot_enter_main_scientific_success_closure')
    mf=inv.root/Path(formal['formal_manifest_archive_path']).relative_to('private')
    selected,result=deployment_recovery_inputs(plans,lambda p:p,read(mf),live=True)
    for value in selected.values():
        name='private/'+value['path'].relative_to(inv.root).as_posix()
        if name not in inv.rows:inv.add(value['actual'],value['category'])
    inv.json('derived/deployment_recovery_actual.json',result)
    return result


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
    recovery=recovery_evidence(plans[0],formal,inv,jobs);recovery_formal_context(plans,recovery,lambda p:p)
    deployment=deployment_recovery_evidence(plans,formal,inv,jobs)
    trees=production_tree_evidence(cv,formal,inv)
    alignment=hmac_bridge(plans[0],input_path,cv,inv);training=inputs_and_training(root,plans,inv)
    dataset=dataset_evidence(dataset_ready,dataset_inventory,formal,inv)
    bindings={'plans':{p['phase_id']:{'sha256':sha(path),'wrapper_sha256':p['wrapper']['sha256']} for path,p in zip(paths,plans)},
        'actual_job_success_closure':jobs,'actual_current_science_script_SHAs':scripts,'actual_phase_receipts':phases,
        'training_and_indices':training,'production_tree_bytes':trees,'formal_bundle':formal,'R8_recovery':recovery,
        'deployment_recovery':deployment,'anonymous_alignment':{k:alignment[k] for k in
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
    need(all(commit['plans'][name]['sha256']==ACTUAL_PLAN_SHAS[name] for name in plans),
        'returned_plans_must_match_actual_eval3_runtime3_formal3_preparations')
    for phase,plan in plans.items():
        need(plan.get('source')==str(Path(plan['root'])/'stage5/source/repo-r8/casmi26'),
            'returned_three_plans_require_exact_sealed_R8_source')
        base=stage/'private/stage5'/('evaluation' if phase==EVAL else 'release')/phase
        for step in plan['steps']:
            r=read(base/'phase-receipts'/(step+'.actual.json'))
            need(r.get('phase_completed_by_actual_execution') is True and r.get('phase')==step
                and r.get('plan_sha256')==commit['plans'][phase]['sha256']
                and r.get('wrapper_sha256')==plan['wrapper']['sha256']
                and r.get('status') in ('ACTUAL_PHASE_COMPLETED','ACTUAL_POST_CV_RELEASE_RUNTIME_PHASE_COMPLETED','ACTUAL_FORMAL_CLOSE_PHASE_COMPLETED'),
                'returned_actual_phase_proof_mismatch')
    jobs=commit['actual_job_success_closure'];jobroot=stage/'private/stage5/runtime/jobs'
    need(HISTORICAL_FAILED_JOB not in jobs and FAILED_RUNTIME_JOB not in jobs,
        'historical_FAILED_job_cannot_enter_returned_success_closure')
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
        need(all(Path(dep['exit_path']).name not in {HISTORICAL_FAILED_JOB+'.exit.json',FAILED_RUNTIME_JOB+'.exit.json'} for dep in spec.get('deps',[])),
            'historical_FAILED_exit_cannot_be_a_success_dependency')
    for step in plans[EVAL]['steps']:
        r=read(stage/'private/stage5/evaluation'/EVAL/'phase-receipts'/(step+'.actual.json'))
        supervision=r.get('actual_supervision',{});name=EVAL+'-'+step
        need(supervision.get('job_id')==name and supervision.get('command_sha256')==jobs[name]['command_sha256']
            and supervision.get('actual_unchanged_supervisor_child_verified') is True
            and supervision.get('inherited_shared_GPU_lock_verified') is True,
            'actual_R8_eval_supervision_and_shared_GPU_lock_proof_required')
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
    evalplan=plans[EVAL];root=Path(evalplan['root'])
    def returned(path):
        path=Path(path);need(path.is_absolute() and '..' not in path.parts and path.is_relative_to(root),
            'returned_recovery_original_path_outside_compute_root')
        return stage/'private'/path.relative_to(root)
    _,recovery=recovery_inputs(evalplan,returned,config['model_score_binding']['forward_checkpoints_sha256'])
    need(recovery==read(stage/'derived/R8_recovery_actual.json')==commit.get('R8_recovery'),
        'returned_R8_recovery_source_commitment_mismatch')
    recovery_formal_context([plans[EVAL],plans[RUNTIME],plans[FORMAL]],recovery,returned)
    _,deployment=deployment_recovery_inputs([plans[EVAL],plans[RUNTIME],plans[FORMAL]],returned,formal)
    need(deployment==read(stage/'derived/deployment_recovery_actual.json')==commit.get('deployment_recovery'),
        'returned_notice_installation_and_preserved_runtime_failure_commitment_mismatch')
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
    return {'actual_small_science_closure_reconciled':True,'R8_historical_failure_and_actual_recovery_reconciled':True,
        'deployment_license_recovery_reconciled':True,
        'historical_contexts_relabelled_as_R8_execution':False,'large_asset_SHA_rechecked_here':False,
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
    metrics=module(metrics_source,METRICS_SHA,'_stage5_small_return_metrics')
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
        'Kaggle_score_or_poweroff_claimed':False,
        'recovery_disclosure':{'historical_context_folds':[0,1,2,3],'actually_restored_fold':4,
            'historical_contexts_relabelled_as_R8_execution':False,
            'historical_failed_job_is_success_dependency':False,
            'historical_forward_wrapper_sha256':OLD_FORWARD_SHA,'new_forward_wrapper_sha256':NEW_FORWARD_SHA,
            'original_score_binding_omits_wrapper_sha256':True,
            'compatibility_probe_scope':'six_ICEBERG_old_new_pairs_plus_six_new_GLACIER_controls_not_universal_parity'},
        'deployment_recovery_disclosure':{'historical_failed_runtime_job':FAILED_RUNTIME_JOB,
            'historical_runtime_failure_status':'FAILED','historical_runtime_failure_exit_code':1,
            'historical_runtime_failure_child_returncode':1,'historical_runtime_failure_is_success_dependency':False,
            'original_347_source_inventory_unchanged':True,'numeric_or_model_bytes_changed':False,
            'supplemental_notice_added':True,'license_supplement':{'relative_notice':'LICENSE',
                'size_bytes':PROJECT_LICENSE_BYTES,'sha256':PROJECT_LICENSE_SHA,
                'actual_installation_receipt_sha256':read(stage/'derived/deployment_recovery_actual.json')['license_installation_receipt_sha256']}}}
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
            'required_source_inventory_sha256':R8_INVENTORY_SHA,
            'historical_failed_job_outside_success_closure':HISTORICAL_FAILED_JOB,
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
