#!/usr/bin/env python3
"""Actual 30-query deployment check of the existing opaque bundle.

The prior real400 proof is historical evidence only. This wrapper executes 30
observed test molecules on CUDA with native IP denial, all10 CSV checks and
fresh learned-score caches. Scientific source/model bytes are never changed.
No API, upload, submission, resource power operation or old-job signalling.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import runpy
import signal
import subprocess
import sys
import time

ROOT=Path('/root/autodl-tmp/casmi26')
S=ROOT/'stage5'
RUNTIME=S/'release/stage5-r8-release-runtime-v4'
BUNDLE=RUNTIME/'dev-bundle'
WORK=S/'release/stage5-r8-opaque-deployment30-v1'
JOB='stage5-r8-opaque-deployment30-v1'
OLD_JOB='stage5-r8-release-runtime-v4-native400'
SOURCE=S/'source/repo-r8/casmi26'
PY312=ROOT/'venv/bin/python'
PY313=ROOT/'release/python313/gpu-venv/bin/python3.13'
DEPS=S/'release/dependencies'
TEST=ROOT/'raw/test.parquet'
TEST_SHA='2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0'
GUARD_SHA='c0797a240769fc109a38bfaf76e0f45a4e68741fd81abd643484b003bbfee44d'
HELPER_SHA='fb76dcec183af607804a8944001eccb26bab596d3e9c14b1c87e8d9b1840d140'
SUPERVISOR_SHA='c91b699ba822835393ae6ba0a25df8ebd8fa394445b076668b42ff30744b2886'
COUNT=30
NEW_MANIFEST_SHA='5eacf808f4b67037660147ee43ed9832b8d3d8c592ed49741b3ac7e32df72bc5'
RETIRED_EXIT_SHA='312b3318874e878e783318b5b4b8203b19108ddd21835360f13cf3b46dd4a86b'
ORPHAN_RETIREMENT_SHA='134d13fdd71bb14f173786aef16534a67a97b6c0de1a6fde6e376a93180ce286'
RETIREMENT_ROOT=S/'runtime/intentional-retirements/runtime4-native400-user-deployment30-v1'
FORMAT='casmi26-stage5-native-deployment30-proof-v1'

def need(value,reason):
    if not value:raise ValueError(reason)

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(path):
    p=Path(path);need(p.is_file() and not p.is_symlink(),'actual_regular_JSON_required')
    d=json.loads(p.read_bytes());need(isinstance(d,dict),'actual_JSON_object_required');return d

def desc(path):
    p=Path(path);return {'path':str(p),'sha256':sha(p),'size_bytes':p.stat().st_size}

def utc():return datetime.now(timezone.utc).isoformat()

def write_new(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    with p.open('xb') as f:
        os.chmod(p,0o600);f.write((json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n').encode());f.flush();os.fsync(f.fileno())

def command_digest(spec):
    return hashlib.sha256(json.dumps([spec['command'],str(Path(spec['cwd']).resolve()),spec['smoke_only'],spec.get('deps',[])],sort_keys=True,separators=(',',':')).encode()).hexdigest()

def load_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def validate_manifest(manifest,expected_sha):
    need(expected_sha==NEW_MANIFEST_SHA and sha(BUNDLE/'stage5_bundle_manifest.json')==expected_sha,'actual_new_dev_manifest_SHA_required')
    need(manifest.get('format')=='casmi26-stage5-loose-offline-v1' and manifest.get('release_stage')=='development_rehearsal'
        and manifest.get('model_scope')=='5fold_ensemble' and manifest.get('candidate_count')==4236694,'actual_fivefold_full_catalogue_bundle_required')
    rows={x['path']:x for x in manifest['files']};need(len(rows)==385,'unchanged_385_actual_assets_required')
    for relative,expected in [('scripts/run_stage5_offline_guard.py',GUARD_SHA),('src/utils/offline_guard.py',HELPER_SHA)]:
        row=rows.get(relative,{});need(row.get('sha256')==expected and sha(BUNDLE/relative)==expected,'original_frozen_security_source_required')
    return rows

def validate_report(report,*,manifest_sha,subset_sha,csv_sha):
    checks=report.get('submission_validation',{});env=report.get('execution_environment',{})
    need(report.get('status')=='STAGE5_FULL_INFERENCE_COMPLETED' and report.get('test_molecules')==COUNT
        and report.get('actual_inference_molecules')==COUNT and report.get('fallback_molecules')==0
        and report.get('all_current_test_molecules_inferred') is True and report.get('public_commit_shortcut_used') is False
        and report.get('model_scope')=='5fold_ensemble' and report.get('actual_cuda_scoring_verified') is True
        and checks.get('molecules')==COUNT and checks.get('assertions_count')==10 and checks.get('all_passed') is True
        and len(checks.get('assertions',{}))==10 and all(v is True for v in checks['assertions'].values())
        and env.get('python_target_executed')=='3.13' and env.get('system_cuda_torch_preserved') is True
        and env.get('torch_provider')=='system_cuda' and env.get('cuda_available') is True
        and report.get('bundle_verification',{}).get('manifest_sha256')==manifest_sha
        and report.get('actual_test_sha256')==subset_sha and report.get('submission_sha256')==csv_sha
        and report.get('production_loading',{}).get('native_wrapper_fresh_learned_cache') is True
        and any(p.get('actual_cuda') is True and p.get('actual_model_inference_this_call') is True
            and p.get('folds')==list(range(5)) and p.get('queries')==COUNT for p in report.get('runtime_profiles',[])),
        'actual_30_scope_fivefold_CUDA_ten_assertions_required')
    return True


def formula_summary(results):
    need(isinstance(results,dict) and len(results)==COUNT,'actual30_formula_results_required')
    failures=0;successes={};byfold={str(i):{} for i in range(5)}
    for result in results.values():
        statuses=result.get('diagnostics',{}).get('model_statuses',[])
        need(isinstance(statuses,list) and len(statuses)==5,'allfive_actual_CF_model_statuses_required')
        failures+=result.get('status')!='ok'
        count=sum(status=='ok' for status in statuses);successes[str(count)]=successes.get(str(count),0)+1
        for i,status in enumerate(statuses):byfold[str(i)][status]=byfold[str(i)].get(status,0)+1
    need(failures==0 and successes=={'5':COUNT} and all(v=={'ok':COUNT} for v in byfold.values()),'actual30_allfive_CF_success_and_zero_failure_required')
    return {'actual_formula_queries':COUNT,'formula_failure_queries':failures,
        'formula_ensemble_successful_models_distribution':successes,'formula_ensemble_status_counts_by_fold':byfold,
        'source_of_evidence':'unchanged_live_engine_formula_results_by_query_after_actual_inference',
        'formula_probabilities_or_private_query_identifiers_returned':False}

def check_historical_and_parent_exits():
    proofs=[]
    for job in ('stage5-r8-release-runtime-v4-build-dev','stage5-r8-release-runtime-v4-bundle-smoke24'):
        p=S/'runtime/jobs'/(job+'.exit.json');d=read(p);spec=read(S/'runtime/jobs'/(job+'.json'))
        need(d.get('job_id')==job and d.get('command_sha256')==command_digest(spec)
            and d.get('status')=='SUCCEEDED' and d.get('exit_code')==0 and d.get('child_returncode')==0,'actual_existing_new_bundle_and_smoke24_required')
        proofs.append(desc(p))
    old=S/'runtime/jobs'/(OLD_JOB+'.exit.json');need(sha(old)==RETIRED_EXIT_SHA,'exact_actual_user_retirement_exit_required');d=read(old);spec=read(S/'runtime/jobs'/(OLD_JOB+'.json'))
    need(d.get('job_id')==OLD_JOB and d.get('command_sha256')==command_digest(spec)
        and d.get('status')=='CANCELLED' and d.get('exit_code')==143,'actual_intentional_new400_retirement143_required')
    proofs.append(desc(old))
    orphan=RETIREMENT_ROOT/'isolated_child_retirement_receipt.json';need(sha(orphan)==ORPHAN_RETIREMENT_SHA,'actual_orphan_retirement_receipt_required')
    d=read(orphan);need(d.get('status')=='EXACT_REPEATED_NATIVE400_ISOLATED_GROUPS_STOPPED'
        and d.get('historical_runtime3_full400_unchanged') is True and d.get('remaining_live_processes_by_group')
        and all(v==[] for v in d['remaining_live_processes_by_group'].values()),'all_old_repeated400_process_groups_stopped_required')
    groups={int(k) for k in d['remaining_live_processes_by_group']}
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:
            fields=(proc/'stat').read_text().rsplit(')',1)[1].split()
            need(not (fields[0]!='Z' and int(fields[2]) in groups),'old_repeated400_process_group_still_live')
        except (FileNotFoundError,ProcessLookupError):pass
    proofs.append(desc(orphan));return proofs

def environment():
    return {**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONNOUSERSITE':'1','NUMBA_CACHE_DIR':str(WORK/'numba-cache'),
        'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','POLARS_MAX_THREADS':'2'}

def make_spec(manifest_sha):
    jobs=S/'runtime/jobs';return {'job_id':JOB,'command':[str(PY312),str(Path(__file__).resolve()),'--run','--bundle-manifest-sha256',manifest_sha],
        'cwd':str(SOURCE),'smoke_only':True,'deps':[{'exit_path':str(jobs/(x+'.exit.json')),'required_code':0}
            for x in ('stage5-r8-release-runtime-v4-build-dev','stage5-r8-release-runtime-v4-bundle-smoke24')],
        'gpu_lock':str(S/'runtime/gpu.lock'),'poll_seconds':1,'log':str(jobs/(JOB+'.log')),
        'running':str(jobs/(JOB+'.running.json')),'exit':str(jobs/(JOB+'.exit.json'))}

def launch(manifest_sha):
    validate_manifest(read(BUNDLE/'stage5_bundle_manifest.json'),manifest_sha);parents=check_historical_and_parent_exits()
    supervisor=SOURCE/'scripts/supervise_stage4_job.py';need(sha(supervisor)==SUPERVISOR_SHA,'unchanged_actual_supervisor_required')
    need(not WORK.exists() and not WORK.is_symlink(),'fresh_30_deployment_work_required')
    spec=make_spec(manifest_sha);sp=S/'runtime/jobs'/(JOB+'.json')
    with (S/'runtime/launch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(not sp.exists() and not Path(spec['exit']).exists(),'preserve_prior30_intent_no_second_launch')
        WORK.mkdir(parents=True,mode=0o700)
        write_new(WORK/'launch_intent.json',{'format':'casmi26-stage5-deployment30-launch-intent-v1','created_at_utc':utc(),
            'expected_molecules':COUNT,'manifest':desc(BUNDLE/'stage5_bundle_manifest.json'),'operator':desc(__file__),
            'actual_previous_exits':parents,'prior400_completion_relabelled':False,'scientific_source_or_models_changed':False})
        write_new(sp,spec)
        with (S/'runtime/jobs'/(JOB+'.supervisor.log')).open('xb') as log:
            os.chmod(log.name,0o600);p=subprocess.Popen([str(PY312),str(supervisor),'--spec',str(sp)],stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=environment())
    return {'status':'ACTUAL_30_DEPLOYMENT_SUPERVISOR_LAUNCHED_NOT_COMPLETION','job_id':JOB,'supervisor_pid':p.pid,
        'manifest_sha256':manifest_sha,'actual_molecules_claimed_completed':0,'new400_execution_requested':False}

def supervised_run(manifest_sha):
    validate_manifest(read(BUNDLE/'stage5_bundle_manifest.json'),manifest_sha);check_historical_and_parent_exits()
    spec=make_spec(manifest_sha);actual=read(S/'runtime/jobs'/(JOB+'.json'));need(actual==spec,'exact_supervised_30_command_required')
    heartbeat=None
    for _ in range(20):
        heartbeat=read(Path(spec['running']))
        if heartbeat.get('child_pid')==os.getpid() and heartbeat.get('status')=='RUNNING':break
        time.sleep(.1)
    need(heartbeat.get('child_pid')==os.getpid() and heartbeat.get('supervisor_pid')==os.getppid()
        and heartbeat.get('command_sha256')==command_digest(spec),'real_bound_supervisor_child_and_main_GPU_lock_required')
    need(sha(TEST)==TEST_SHA,'exact_original_public_test_required')
    import polars as pl
    frame=pl.read_parquet(TEST);ids=frame['molecule_id'].unique(maintain_order=True).to_list()
    need(len(ids)==400 and len(frame)==1213,'exact_original400_observed_test_required')
    subset=frame.filter(pl.col('molecule_id').is_in(ids[:COUNT]));need(subset['molecule_id'].n_unique()==COUNT,'exact30_observed_subset_required')
    test=WORK/'observed_deployment30.parquet';need(not test.exists(),'fresh_observed_subset_required');subset.write_parquet(test)
    write_new(WORK/'observed_subset_receipt.json',{'format':'casmi26-stage5-observed-deployment30-subset-v1','source':desc(TEST),'subset':desc(test),
        'source_molecules':400,'selected_molecules':COUNT,'selection':'first30_molecule_id_in_original_observed_order','labels_or_predictions_used':False})
    started=time.monotonic();cmd=[str(PY313),'-I','-B',str(Path(__file__).resolve()),'--native-child','--bundle-manifest-sha256',manifest_sha]
    with (WORK/'native30.log').open('xb') as log:
        os.chmod(log.name,0o600);p=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=environment(),start_new_session=True)
        try:code=p.wait(timeout=1200)
        except BaseException:
            try:os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=10)
            except ProcessLookupError:pass
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=10)
            raise
    proofpath=WORK/'deployment30_native_proof.json';proof=read(proofpath)
    need(code==0 and proof.get('status')=='STAGE5_ACTUAL_30_NATIVE_DEPLOYMENT_VERIFIED' and proof.get('pid')==p.pid
        and proof.get('actual_molecules')==COUNT and proof.get('actual_400_assertions_passed') is False,'actual_native30_child_exit0_and_scope_required')
    elapsed=time.monotonic()-started
    result={'format':'casmi26-stage5-deployment30-receipt-v1','status':'STAGE5_DEPLOYMENT30_REPLAY_COMPLETED',
        'completed_at_utc':utc(),'actual_molecules':COUNT,'fallback_molecules':0,'actual_child_exit_code':code,
        'observed_child_pid':p.pid,'native_network_isolation_verified':True,'actual_30_assertions_passed':True,
        'actual_new400_inference_executed':False,'old400_proof_is_historical_only':True,'manifest':desc(BUNDLE/'stage5_bundle_manifest.json'),
        'native_proof':desc(proofpath),'report':desc(WORK/'stage5_offline_inference_report.json'),'submission':desc(WORK/'submission.csv'),
        'observed_subset_receipt':desc(WORK/'observed_subset_receipt.json'),'operator':desc(__file__),
        'whole_fresh_process_wall_seconds':elapsed,'small_sample_is_not_full400_or_Kaggle_T4_timing_proof':True,
        'prior_weights_optimizers_scores_or_scientific_source_deleted':False,'kaggle_uploaded_or_submitted':False}
    write_new(WORK/'deployment30_actual_receipt.json',result);return result

def native_child(manifest_sha):
    need(sys.version_info[:2]==(3,13),'actual_native_Python313_required')
    need(not any(name=='src' or name.startswith('src.') for name in sys.modules),'native_guard_before_science_imports_required')
    need(sha(BUNDLE/'scripts/run_stage5_offline_guard.py')==GUARD_SHA,'frozen_original_guard_checked_before_module_execution')
    original=load_module(BUNDLE/'scripts/run_stage5_offline_guard.py','_original_stage5_400_guard_security_helpers')
    need(sha(original.__file__)==GUARD_SHA,'exact_packaged_historical_guard_helper_code_required')
    proof={'format':FORMAT,'status':'STAGE5_DEPLOYMENT30_GUARD_INITIALIZING','pid':os.getpid(),'created_at_utc':utc(),
        'actual_molecules':0,'actual_30_assertions_passed':False,'actual_400_assertions_passed':False,'actual_new400_inference_executed':False}
    proofpath=WORK/'deployment30_native_proof.json'
    h=original.helper(BUNDLE/'src/utils/offline_guard.py')
    try:
        signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError('deployment30_deadline')));signal.setitimer(signal.ITIMER_REAL,1150)
        proof.update(h.install_process_network_guard(library_path=None));proof['native_network_isolation_verified']=True
        args=argparse.Namespace(bundle_root=BUNDLE,dependency_root=DEPS,test_path=WORK/'observed_deployment30.parquet',
            output_path=WORK/'submission.csv',bundle_manifest_sha256=manifest_sha,helper_path=BUNDLE/'src/utils/offline_guard.py',chemistry_workers=20)
        manifest,initial=original.initial_bindings(args,h)
        sys.path[:0]=[str(DEPS),str(BUNDLE)];native=original.activate_native_module(BUNDLE)
        need(sha(native.__file__)==initial['native_worker_module_sha256'],'unchanged_bound_native_worker_module_required')
        proof['spawn_setup']=native.install_worker_checks(helper_path=args.helper_path,parent_guard=proof,proof_directory=WORK/('spawn-native30-'+str(os.getpid())))
        api=runpy.run_path(str(BUNDLE/'src/inference/stage5_bundle.py'));run=api['run_full_inference'];namespace=run.__globals__;old=namespace['load_production_engine']
        fresh=original.fresh_loader(old,WORK/'fresh-learned');captured={}
        def observed_loader(*args,**kwargs):
            result=fresh(*args,**kwargs);captured['engine']=result[0];return result
        namespace['load_production_engine']=observed_loader
        try:run(BUNDLE,args.test_path,args.output_path,dependency_root=DEPS,expected_manifest_sha256=manifest_sha,
            expected_molecules=COUNT,require_t4x2=False,chemistry_workers=20,chemistry_cache_root=RUNTIME/'pure-mechanical-cache')
        finally:namespace['load_production_engine']=old
        formula=formula_summary(captured['engine'].formula_results_by_query)
        report_path=WORK/'stage5_offline_inference_report.json';report=read(report_path)
        validate_report(report,manifest_sha=manifest_sha,subset_sha=sha(args.test_path),csv_sha=sha(args.output_path))
        from src.inference.stage4_bundle import validate_chemistry_execution_report
        chemistry=validate_chemistry_execution_report(report['parallel_execution'],expected_workers=20,
            expected_source_sha256=initial['chemistry_core_source_sha256'],bundle_root=BUNDLE)
        workers=native.verify_worker_receipts(report['parallel_execution'],module_sha256=initial['native_worker_module_sha256'])
        import polars as pl
        from src.inference.submission import validate_submission
        ids=pl.read_parquet(args.test_path,columns=['molecule_id'])['molecule_id'];need(ids.null_count()==0 and ids.n_unique()==COUNT
            and report.get('test_spectra')==len(ids) and sha(args.test_path)==initial['actual_test_sha256'],'actual30_input_ID_spectra_and_postrun_SHA_required')
        independent=validate_submission(args.output_path,ids.unique().to_list(),csv_path=args.output_path)
        need(independent['all_passed'] is True and independent['assertions_count']==10 and independent['molecules']==COUNT,'independent30_CSV_allten_assertions_required')
        proof.update(h.verify_guard_still_active(proof));proof.update(initial);proof.update(formula)
        proof.update(status='STAGE5_ACTUAL_30_NATIVE_DEPLOYMENT_VERIFIED',actual_molecules=COUNT,actual_30_assertions_passed=True,
            actual_400_assertions_passed=False,actual_new400_inference_executed=False,independent_submission_validation=independent,
            native_spawn_worker_validation=workers,chemistry_execution_validation=chemistry,native_network_isolation_verified=True,
            inference_report_sha256=sha(report_path),submission_sha256=sha(args.output_path),operator_source_sha256=sha(__file__),
            fresh_learned_scores_executed_on_actual_cuda=True,small_sample_is_not_full400_or_Kaggle_T4_timing_proof=True)
        write_new(proofpath,proof);return 0
    except BaseException as exc:
        proof.update(status='STAGE5_DEPLOYMENT30_NATIVE_GUARD_OR_INFERENCE_FAILED',error_class=type(exc).__name__,
            actual_30_assertions_passed=False,actual_400_assertions_passed=False)
        if not proofpath.exists():write_new(proofpath,proof)
        raise

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--launch',action='store_true');mode.add_argument('--run',action='store_true');mode.add_argument('--native-child',action='store_true')
    p.add_argument('--bundle-manifest-sha256',required=True);a=p.parse_args(argv);os.umask(0o077)
    need(re.fullmatch('[0-9a-f]{64}',a.bundle_manifest_sha256),'literal_actual_bundle_SHA_required')
    try:
        if a.launch:result=launch(a.bundle_manifest_sha256)
        elif a.run:result=supervised_run(a.bundle_manifest_sha256)
        else:return native_child(a.bundle_manifest_sha256)
        print(json.dumps(result,sort_keys=True));return 0
    except BaseException as exc:
        print(json.dumps({'status':'STAGE5_DEPLOYMENT30_REJECTED_OR_FAILED','error_class':type(exc).__name__,
            'reason':str(exc),'actual_new400_claimed':False}));return 1

if __name__=='__main__':raise SystemExit(main())
