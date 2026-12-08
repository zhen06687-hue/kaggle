#!/usr/bin/env python3
"""Root-invoked opaque delivery Stage5 dev/24/native400 DAG. No API/power/Git.

Local make-plan does not execute science or launch. Explicit --launch runs the
unchanged supervisor; real receipts follow actual subprocess+artifact checks.
Failed/ambiguous prior intents are preserved, never automatically retried.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

sys.dont_write_bytecode = True
FORMAT = 'stage5-r8-opaque-release-runtime-dag-plan-v1'
PHASE = 'stage5-r8-release-runtime-v4'
STEPS = ('build-dev', 'bundle-smoke24', 'native400')
EXTERNAL = ('stage5-r8-eval-v3-evaluate', 'stage5-r8-eval-v3-smoke24',
    'stage5-r7-membership-v1', 'stage5-py313-dependencies-abi-v1')
SUPERVISOR_SHA = 'c91b699ba822835393ae6ba0a25df8ebd8fa394445b076668b42ff30744b2886'
PREVIOUS_DEV_SPEC_SHA = '3e1022361fbdc203afb3e474183500b978d03703124d69acd647bb5cfd7eca79'
ANCESTRY_HELPER_SHA = 'd703c994d23026e5e0dd54c45604191104c3cb88b19e50ca79c69dcd46d5fe66'
RELEASE_HELPER_SHA = '37ef423e3a362410c3c0e44305b0b221358e87d06a1ca6b80ee5eea70431ba4f'
R7_INVENTORY_SHA = '99ec141b7f5a88eeca12fb70a5d29e8fc33237fe39e5c29cbcc40f1e1d163935'
TEST_SHA = '2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0'
COMPLIANCE_FRAGMENT_SHA = 'f712010f9b021e6b569e0770f92d686b401033a379c6f4bffc23f9d82408d070'
SOURCE_PINS = {
 'src/models/forward_sim_wrapper.py': '79680a4dade1aaa963c59ab472c06dc7ec16d0aa57ab3d8b24539ca38b6414c1',
 'src/models/stage5_iceberg_tensor.py': '7cc84bd8711a696aa224c62a56f149af56616334545fb8908be88bd32c7c1353',
 'src/models/stage5_glacier_tensor.py': 'f03f771403816719ce30aff22ece440c6cbd54964e1e55153e90124f3f3cc716',
 'scripts/supervise_stage4_job.py': SUPERVISOR_SHA,
 'scripts/probe_stage5_runtime.py': 'e0a3b9c4945e035ba52f837a1f63a20c5c9f22e813b183d145c3b6190b1f54b0',
 'scripts/run_stage5_offline_guard.py': 'c0797a240769fc109a38bfaf76e0f45a4e68741fd81abd643484b003bbfee44d',
 'src/inference/stage5_bundle.py': '37813303194480ca0033064a7fd16ca8c18884583859133280ab89a6a6ecffdf',
 'src/inference/stage5_native_offline.py': '8aa4b7fb40f5240b2fb7f4ea14acff02f3fa67fe02086d1e7425dca02115f78f',
 'src/utils/offline_guard.py': 'fb76dcec183af607804a8944001eccb26bab596d3e9c14b1c87e8d9b1840d140',
}
HEX = re.compile('[0-9a-f]{64}')

class Blocked(ValueError):pass

def need(value, reason):
 if not value: raise ValueError(reason)

def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(path):
 p=Path(path);need(p.is_file() and not p.is_symlink(),'regular_actual_JSON_required');d=json.loads(p.read_bytes());need(isinstance(d,dict),'actual_JSON_object_required');return d

def evidence(path):
 p=Path(path);return {'path':str(p),'sha256':sha(p),'size_bytes':p.stat().st_size}

def utc():return datetime.now(timezone.utc).isoformat()

def atomic_same(path, value):
 p=Path(path);raw=(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
 if p.exists():need(not p.is_symlink() and p.read_bytes()==raw,'preserve_different_existing_plan_or_proof');return
 p.parent.mkdir(parents=True,exist_ok=True,mode=0o700);pending=p.with_name(p.name+'.pending-'+str(os.getpid()))
 with pending.open('xb') as f:os.chmod(pending,0o600);f.write(raw);f.flush();os.fsync(f.fileno())
 try:os.link(pending,p)
 finally:pending.unlink(missing_ok=True)
 fd=os.open(p.parent,os.O_DIRECTORY)
 try:os.fsync(fd)
 finally:os.close(fd)

def command_digest(spec):
 return hashlib.sha256(json.dumps([spec['command'],str(Path(spec['cwd']).resolve()),spec['smoke_only'],spec.get('deps',[])],sort_keys=True,separators=(',',':')).encode()).hexdigest()

def make_plan(config, output):
 d=dict(config);root=Path(d['root']);s=root/'stage5';phase=d['phase_id']
 d.update(format=FORMAT,steps=list(STEPS),planned_only=True,scientific_completion_claimed=False,
  chemistry_workers=20,candidate_count=4236694,test_sha256=TEST_SHA,gpu_lock=str(s/'runtime/gpu.lock'))
 d.setdefault('python',str(root/'venv/bin/python'))
 d.setdefault('python313',str(root/'release/python313/gpu-venv/bin/python3.13'))
 d.setdefault('source',str(s/'source/repo-r8/casmi26'))
 d.setdefault('source_inventory',str(s/'source/stage5-source-r8.inventory.json'))
 d.setdefault('source_inventory_sha256',R7_INVENTORY_SHA)
 d.setdefault('jobs',str(s/'runtime/jobs'));d.setdefault('work',str(s/'release'/phase))
 d.setdefault('evaluation_work',str(s/'evaluation/stage5-r8-eval-v3'))
 d.setdefault('membership_root',str(s/'provenance/membership-ancestry'))
 d.setdefault('membership_handoff',str(s/'runtime/membership-jobs/stage5-r7-membership-v1/membership_ancestry_actual_handoff.json'))
 d.setdefault('abi_receipt',str(s/'preflight/python313-dependencies-abi/stage5-py313-dependencies-abi-v1/native_python313_dependencies_abi_receipt.json'))
 d.setdefault('dependency_root',str(s/'release/dependencies'));d.setdefault('test_path',str(root/'raw/test.parquet'))
 d.setdefault('compliance_assets_fragment',str(s/'runtime/compliance_evidence_assets_r8_actual.json'))
 d.setdefault('compliance_assets_fragment_sha256',COMPLIANCE_FRAGMENT_SHA)
 d.setdefault('previous_dev_spec',{'path':str(s/'release/stage5-r8-release-runtime-v3/dev-release-spec.json'),'sha256':PREVIOUS_DEV_SPEC_SHA})
 d.setdefault('ancestry_helper',{'path':str(s/'runtime/operator_scripts'/(ANCESTRY_HELPER_SHA+'.py')),'sha256':ANCESTRY_HELPER_SHA})
 d.setdefault('release_helper',{'path':str(s/'runtime/operator_scripts'/(RELEASE_HELPER_SHA+'.py')),'sha256':RELEASE_HELPER_SHA})
 d.setdefault('opaque_ancestry_root',str(Path(d['work'])/'opaque-ancestry'))
 atomic_same(output,d);load_plan(output)
 return {'status':'POST_CV_RELEASE_RUNTIME_PLAN_PREPARED_ONLY','plan':evidence(output),'jobs_launched':False,'science_executed':False}

def load_plan(path, expected=None):
 if expected:need(sha(path)==expected,'exact_plan_SHA_required')
 d=read(path);root=Path(d['root']);s=root/'stage5'
 need(d.get('format')==FORMAT and d.get('steps')==list(STEPS),'exact_three_phase_protocol_required')
 need(d.get('phase_id')==PHASE,'exact_opaque_runtime_v4_phase_required')
 need(d.get('gpu_lock')==str(s/'runtime/gpu.lock') and d.get('jobs')==str(s/'runtime/jobs'),'original_shared_GPU_lock_and_jobs_required')
 need(d.get('source')==str(s/'source/repo-r8/casmi26') and d.get('source_inventory_sha256')==R7_INVENTORY_SHA,'exact_new_R7_source_required')
 need(d.get('source_inventory')==str(s/'source/stage5-source-r8.inventory.json'),'exact_R7_inventory_path_required')
 need(d.get('chemistry_workers')==20 and d.get('candidate_count')==4236694 and d.get('test_sha256')==TEST_SHA,'actual_full_library_20workers_official_test_required')
 need(d.get('planned_only') is True and d.get('scientific_completion_claimed') is False,'plans_cannot_claim_completion')
 need(Path(d['work']).resolve()==s/'release'/d['phase_id'],'dedicated_fresh_release_work_required')
 need(d.get('compliance_assets_fragment_sha256')==COMPLIANCE_FRAGMENT_SHA,'actual_recovery26_compliance_fragment_SHA_required')
 need(HEX.fullmatch(d.get('wrapper',{}).get('sha256','')),'reviewed_operator_hashes_required')
 for key in ['release_helper','ancestry_helper','previous_dev_spec']:
  descriptor=d.get(key,{})
  need(isinstance(descriptor,dict) and HEX.fullmatch(descriptor.get('sha256','')) and descriptor['sha256']!='0'*64,'actual_reviewed_descriptor_required:'+key)
  need(Path(descriptor.get('path','')).is_absolute() and '..' not in Path(descriptor['path']).parts,'absolute_reviewed_descriptor_path_required:'+key)
 need(d['previous_dev_spec']=={'path':str(s/'release/stage5-r8-release-runtime-v3/dev-release-spec.json'),'sha256':PREVIOUS_DEV_SPEC_SHA},'exact_actual_runtime3_dev_spec_required')
 need(d['ancestry_helper']['sha256']==ANCESTRY_HELPER_SHA,'exact_opaque_ancestry_serializer_required')
 need(d['release_helper']['sha256']==RELEASE_HELPER_SHA,'exact_opaque_release_helper_required')
 need(Path(d['opaque_ancestry_root']).is_absolute() and '..' not in Path(d['opaque_ancestry_root']).parts and Path(d['opaque_ancestry_root']).resolve()==Path(d['work'])/'opaque-ancestry','fresh_dedicated_opaque_ancestry_root_required')
 for key in ['python','python313','dependency_root','test_path','evaluation_work','membership_root','membership_handoff','abi_receipt','compliance_assets_fragment']:
  need(Path(d[key]).is_absolute() and '..' not in Path(d[key]).parts,'absolute_normalized_compute_paths_required')
 return d

def paths(plan, step):
 need(step in STEPS,'unknown_phase');w=Path(plan['work'])
 return {'work':w,'bundle':w/'dev-bundle','spec':w/'dev-release-spec.json','notebook':w/'development-notebook.ipynb',
  'smoke':w/'bundle-smoke24','native':w/'native400','native_proof':w/'native400/native400_actual_proof.json',
  'cache':w/'pure-mechanical-cache','numba_cache':w/'numba-cache','receipt':w/'phase-receipts'/(step+'.actual.json'),'failure':w/'phase-receipts'/(step+'.failed.json')}

def external_binding(plan):
 jobs=Path(plan['jobs']);out=[]
 for job in EXTERNAL:
  p=jobs/(job+'.json');spec=read(p)
  need(spec.get('job_id')==job and spec.get('exit')==str(jobs/(job+'.exit.json')),'fixed_actual_external_dependency_required')
  need(spec.get('smoke_only') is (job.endswith('-smoke24') or job=='stage5-py313-dependencies-abi-v1'),'external_dependency_scope_changed')
  if job.startswith('stage5-r8-eval-v3-'):need(spec.get('gpu_lock')==plan['gpu_lock'],'external_GPU_dependency_uses_different_lock')
  elif job=='stage5-py313-dependencies-abi-v1':need(spec.get('gpu_lock')==str(Path(plan['root'])/'stage5/runtime/gpu-small-probe.lock'),'actual_native_ABI_small_probe_lock_required')
  out.append({'job_id':job,'spec':evidence(p),'command_sha256':command_digest(spec),'exit_path':spec['exit']})
 return out

def job_spec(plan, step, plan_path, plan_sha, binding_path, binding_sha):
 j=Path(plan['jobs']);name=plan['phase_id']+'-'+step
 deps=[{'exit_path':str(j/(name+'.exit.json')),'required_code':0} for name in EXTERNAL] if step==STEPS[0] else [
  {'exit_path':str(j/(plan['phase_id']+'-'+STEPS[STEPS.index(step)-1]+'.exit.json')),'required_code':0}]
 return {'job_id':name,'command':[plan['python'],plan['wrapper']['path'],'--run-phase',step,'--plan',str(plan_path),'--plan-sha256',plan_sha,
  '--launch-binding',str(binding_path),'--launch-binding-sha256',binding_sha],'cwd':plan['source'],'smoke_only':step=='bundle-smoke24',
  'deps':deps,'log':str(j/(name+'.log')),'running':str(j/(name+'.running.json')),'exit':str(j/(name+'.exit.json')),
  'gpu_lock':plan['gpu_lock'],'poll_seconds':2}

def validate_files(plan):
 if not Path(plan['compliance_assets_fragment']).is_file():raise Blocked('actual_new_compliance_26_asset_fragment_missing')
 need(sha(plan['compliance_assets_fragment'])==plan['compliance_assets_fragment_sha256'] and len(read(plan['compliance_assets_fragment']).get('assets',[]))==26,'actual_byte_bound_recovery26_compliance_fragment_required')
 need(sha(__file__)==plan['wrapper']['sha256'] and sha(plan['wrapper']['path'])==sha(__file__),'executing_reviewed_wrapper_required')
 for key in ['release_helper','ancestry_helper','previous_dev_spec']:
  descriptor=plan[key];target=Path(descriptor['path'])
  need(target.is_file() and not target.is_symlink() and sha(target)==descriptor['sha256'],'reviewed_actual_file_changed:'+key)
 need(sha(plan['source_inventory'])==R7_INVENTORY_SHA,'R7_inventory_changed')
 inventory=read(plan['source_inventory'])
 for name,h in SOURCE_PINS.items():
  row=inventory.get('casmi26/'+name,inventory.get(name,{}));p=Path(plan['source'])/name
  need(row.get('sha256')==h and p.is_file() and not p.is_symlink() and sha(p)==h,'frozen_R7_phase_source_changed:'+name)
 need(Path(plan['python']).is_file() and Path(plan['python313']).is_file() and Path(plan['dependency_root']).is_dir(),'actual_interpreters_and_dependencies_required')
 need(sha(plan['test_path'])==TEST_SHA,'official_public_input_changed')
 return dict(SOURCE_PINS)

def alive_for_spec(path):
 matches=[]
 for process in Path('/proc').iterdir():
  if process.name.isdigit():
   try:
    if str(path).encode() in (process/'cmdline').read_bytes().split(b'\0'):matches.append(int(process.name))
   except OSError:pass
 return matches

def launch(plan_path, expected):
 plan=load_plan(plan_path,expected);source_hashes=validate_files(plan)
 binding={'format':'stage5-r8-release-runtime-launch-binding-v1','plan_sha256':expected,'wrapper_sha256':sha(__file__),
  'source_files':source_hashes,'compliance_assets_fragment':evidence(plan['compliance_assets_fragment']),'external_dependencies':external_binding(plan)}
 bp=Path(plan['work'])/'launch-binding.json';atomic_same(bp,binding);bh=sha(bp);jobs=Path(plan['jobs']);jobs.mkdir(parents=True,exist_ok=True,mode=0o700);records=[]
 with (Path(plan['root'])/'stage5/runtime/launch.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for step in STEPS:
   spec=job_spec(plan,step,plan_path,expected,bp,bh);sp=jobs/(spec['job_id']+'.json');atomic_same(sp,spec);ex=Path(spec['exit'])
   if ex.exists():
    verify_exit(ex,job_id=spec['job_id'],expected_command=command_digest(spec));records.append({'job_id':spec['job_id'],'reused_actual_succeeded':True});continue
   intent=jobs/(spec['job_id']+'.intent.json')
   if intent.exists():
    need(read(intent).get('command_sha256')==command_digest(spec),'different_prior_launch_intent');live=alive_for_spec(sp)
    need(len(live)==1,'ambiguous_intent_needs_readonly_reconciliation_no_retry');records.append({'job_id':spec['job_id'],'supervisor_pid':live[0],'reused_live':True});continue
   atomic_same(intent,{'state':'LAUNCH_INTENT','job_id':spec['job_id'],'command_sha256':command_digest(spec)})
   with (jobs/(spec['job_id']+'.supervisor.log')).open('ab') as stream:
    proc=subprocess.Popen([plan['python'],str(Path(plan['source'])/'scripts/supervise_stage4_job.py'),'--spec',str(sp)],cwd=plan['source'],
     stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True,env=phase_environment(plan))
   records.append({'job_id':spec['job_id'],'supervisor_pid':proc.pid,'launched':True,'scientific_completion_claimed':False})
 receipt={'status':'POST_CV_RELEASE_RUNTIME_SUPERVISORS_LAUNCHED_OR_RECONCILED','observed_at_utc':utc(),'binding':evidence(bp),
  'jobs':records,'no_old_jobs_signalled':True,'no_submission_or_power_operation':True,'scientific_completion_claimed':False}
 atomic_same(Path(plan['work'])/('launch-observation-'+str(os.getpid())+'.json'),receipt);return receipt

def verify_exit(path,*,job_id,expected_command):
 d=read(path);need(d.get('job_id')==job_id and d.get('command_sha256')==expected_command and d.get('status')=='SUCCEEDED'
  and d.get('exit_code')==0 and d.get('child_returncode')==0,'matching_actual_SUCCEEDED_exit0_child0_required');return evidence(path)

def verify_dependencies(plan,step,pp,ph,bp,bh):
 need(sha(bp)==bh,'launch_binding_SHA_changed');b=read(bp)
 need(b.get('plan_sha256')==ph and b.get('wrapper_sha256')==sha(__file__),'exact_launch_binding_required');proofs=[]
 if step=='build-dev':
  need([d['job_id'] for d in b.get('external_dependencies',[])]==list(EXTERNAL),'all_fixed_external_dependencies_required')
  for d in b['external_dependencies']:
   need(sha(d['spec']['path'])==d['spec']['sha256'],'external_dependency_spec_changed')
   proofs.append(verify_exit(d['exit_path'],job_id=d['job_id'],expected_command=d['command_sha256']))
  evalroot=Path(plan['evaluation_work']);phase=read(evalroot/'phase-receipts/evaluate.actual.json')
  need(phase.get('phase')=='evaluate' and phase.get('phase_completed_by_actual_execution') is True,'actual_CV_phase_artifacts_required')
  cv=read(evalroot/'cv/stage5_cv_report.json')
  need(cv.get('status')=='STAGE5_OUTER_FOLD_RANKERS_EVALUATED' and cv.get('full_five_fold_scored') is True
   and cv.get('validation_molecules')==1250 and cv.get('natural_product_molecules')==250 and cv.get('production_rankers_fitted') is True,'actual_complete_CV_and_production_trees_required')
  health=read(evalroot/'retrieval-smoke24/retrieval_smoke24_health_actual.json')
  need(health.get('status')=='STAGE5_RETRIEVAL_SMOKE24_ACTUAL_HEALTH_VERIFIED' and health.get('unique_observed_molecules')==24
   and health.get('all_five_outer_models_used') is True,'actual_retrieval24_health_required')
  member=read(plan['membership_handoff']);need(member.get('status')=='STAGE5_HISTORICAL_MEMBERSHIP_ANCESTRY_ACTUAL_COMPLETE'
   and member.get('actual_producer_exit_code')==0 and member.get('actual_parent_child_pools_materialized_and_sha_verified') is True,'actual_membership_ancestry_required')
  abi=read(plan['abi_receipt']);need(abi.get('status')=='NATIVE_PY313_DEPENDENCIES_ABI_AND_BOTH_SIX_CUDA_FORWARDS_PASSED','actual_native313_ABI_required')
  for p in [evalroot/'cv/stage5_cv_report.json',evalroot/'retrieval-smoke24/retrieval_smoke24_health_actual.json',Path(plan['membership_handoff']),Path(plan['abi_receipt'])]:proofs.append(evidence(p))
 else:
  parent=STEPS[STEPS.index(step)-1];spec=job_spec(plan,parent,pp,ph,bp,bh)
  proofs.append(verify_exit(spec['exit'],job_id=spec['job_id'],expected_command=command_digest(spec)))
  receipt=read(paths(plan,parent)['receipt']);need(receipt.get('phase')==parent and receipt.get('plan_sha256')==ph
   and receipt.get('phase_completed_by_actual_execution') is True,'actual_parent_phase_artifacts_required')
  for item in receipt['result']['bound_artifacts']:
   need(sha(item['path'])==item['sha256'],'actual_parent_phase_artifact_changed')
 return proofs

def phase_environment(plan):
 # This fresh deployment has its own mechanical and JIT caches. No old run is claimed.
 cache=Path(plan['work'])/'numba-cache';bundle=Path(plan['work'])/'dev-bundle'
 need(not cache.is_symlink() and not cache.resolve().is_relative_to(bundle.resolve()),'NUMBA_cache_must_be_outside_actual_bundle')
 return {**os.environ,'PYTHONDONTWRITEBYTECODE':'1','NUMBA_CACHE_DIR':str(cache),
  'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','POLARS_MAX_THREADS':'2'}

def run(command,*,cwd,plan):
 x=subprocess.run(command,cwd=cwd,stdin=subprocess.DEVNULL,env=phase_environment(plan))
 need(x.returncode==0,'actual_phase_subprocess_failed_exit_'+str(x.returncode));return {'command':command,'actual_exit_code':x.returncode}

def dev_manifest(plan,p):
 f=p['bundle']/'stage5_bundle_manifest.json';m=read(f)
 need(m.get('format')=='casmi26-stage5-loose-offline-v1' and m.get('release_stage')=='development_rehearsal'
  and m.get('model_scope')=='5fold_ensemble' and m.get('candidate_count')==plan['candidate_count'],'actual_matching_development_bundle_required')
 return f,m

def phase_command(plan,step,p,manifest_sha=None):
 source=Path(plan['source']);e=Path(plan['evaluation_work'])
 if step=='build-dev':return [plan['python'],plan['release_helper']['path'],'--source',plan['source'],
  '--previous-dev-spec',plan['previous_dev_spec']['path'],'--previous-dev-spec-sha256',plan['previous_dev_spec']['sha256'],
  '--ancestry-helper',plan['ancestry_helper']['path'],'--ancestry-source-root',plan['membership_root'],'--ancestry-root',plan['opaque_ancestry_root'],
  '--output',str(p['spec']),'--build-output',str(p['bundle']),'--notebook',str(p['notebook']),'--python',plan['python']]
 need(HEX.fullmatch(manifest_sha or ''),'actual_bundle_manifest_SHA_required')
 if step=='bundle-smoke24':return [plan['python'],str(source/'scripts/probe_stage5_runtime.py'),'--bundle-root',str(p['bundle']),
  '--dependency-root',plan['dependency_root'],'--test-path',plan['test_path'],'--output-root',str(p['smoke']),'--cache-root',str(p['cache']),
  '--bundle-manifest-sha256',manifest_sha,'--python',plan['python313'],'--smoke24','--chemistry-workers','20']
 return [plan['python313'],'-I','-B',str(p['bundle']/'scripts/run_stage5_offline_guard.py'),'--proof',str(p['native_proof']),
  '--bundle-root',str(p['bundle']),'--dependency-root',plan['dependency_root'],'--test-path',plan['test_path'],'--output-path',str(p['native']/'submission.csv'),
  '--bundle-manifest-sha256',manifest_sha,'--chemistry-cache-root',str(p['cache']),'--fresh-learned-cache-root',str(p['native']/'fresh-learned'),
  '--chemistry-workers','20','--helper-path',str(p['bundle']/'src/utils/offline_guard.py')]

def validate_runtime(plan,p,*,count,native=False):
 folder=p['native'] if native else p['smoke'];report=read(folder/'stage5_offline_inference_report.json');receipt=read(folder/'probe_receipt.json')
 mf,_=dev_manifest(plan,p);checks=report.get('submission_validation',{});env=report.get('execution_environment',{})
 need(report.get('status')=='STAGE5_FULL_INFERENCE_COMPLETED' and report.get('test_molecules')==count
  and report.get('actual_inference_molecules')==count and report.get('fallback_molecules')==0
  and report.get('all_current_test_molecules_inferred') is True and report.get('actual_cuda_scoring_verified') is True
  and report.get('model_scope')=='5fold_ensemble' and report.get('public_commit_shortcut_used') is False
  and checks.get('molecules')==count and checks.get('assertions_count')==10 and checks.get('all_passed') is True
  and len(checks.get('assertions',{}))==10 and all(v is True for v in checks['assertions'].values())
  and env.get('python_target_executed')=='3.13' and env.get('system_cuda_torch_preserved') is True
  and report.get('bundle_verification',{}).get('manifest_sha256')==sha(mf)
  and report.get('submission_sha256')==sha(folder/'submission.csv'),'actual_full_scope_CUDA_runtime_and_ten_assertions_required')
 need(receipt.get('status')==('STAGE5_FULL400_REPLAY_COMPLETED' if native else 'STAGE5_SMOKE24_COMPLETED') and receipt.get('actual_molecules')==count
  and receipt.get('report_sha256')==sha(folder/'stage5_offline_inference_report.json'),'actual_runtime_receipt_report_binding_required')
 artifacts=[mf,folder/'stage5_offline_inference_report.json',folder/'probe_receipt.json',folder/'submission.csv']
 if native:
  n=read(p['native_proof']);need(n.get('status')=='STAGE5_ACTUAL_400_NATIVE_OFFLINE_INFERENCE_VERIFIED' and n.get('actual_400_assertions_passed') is True
   and n.get('child_exit_code')==0 and n.get('native_network_isolation_verified') is True
   and n.get('inference_report_sha256')==sha(folder/'stage5_offline_inference_report.json') and n.get('bundle_manifest_sha256')==sha(mf)
   and n.get('fresh_learned_scores_executed_on_actual_cuda') is True and report.get('actual_test_sha256')==TEST_SHA,
   'actual_native_IP_spawn_fresh_learned_full400_proof_required')
  need(receipt.get('native_guard_proof_sha256')==sha(p['native_proof']) and receipt.get('actual_native_ip_isolation_verified') is True
   and receipt.get('actual_spawn_inheritance_verified') is True,'actual_native400_replay_proof_binding_required');artifacts.append(p['native_proof'])
 return {'actual_molecules':count,'actual_cuda':True,'fallback_molecules':0,'ten_assertions_passed':True,
  'actual_native_offline':native,'t4_latency_proven':False,'bound_artifacts':[evidence(f) for f in artifacts],
  'timing':report.get('timing',{}),'wall_seconds':receipt.get('elapsed_control_wall_seconds')}

def verify_opaque_derivation(plan,p,build_receipt):
 prep=p['spec'].with_suffix(p['spec'].suffix+'.actual_receipt.json')
 need(build_receipt.get('preparation_receipt')==evidence(prep),'actual_build_preparation_receipt_binding_required')
 d=read(prep);need(d.get('status')=='ACTUAL_STAGE5_RELEASE_SPEC_PREPARED' and d.get('wrapper_sha256')==plan['release_helper']['sha256']
  and d.get('spec')==evidence(p['spec']) and d.get('original_actual_dev_spec')==evidence(plan['previous_dev_spec']['path']),
  'actual_opaque_derivation_of_original_development_spec_required')
 execution=d.get('ancestry_serializer_execution',{});root=Path(plan['opaque_ancestry_root']);rp=root/'opaque_ancestry_relocation_receipt.json';mp=root/'manifest.json'
 need(execution.get('actual_exit_code')==0 and execution.get('serializer')==evidence(plan['ancestry_helper']['path'])
  and execution.get('receipt')==evidence(rp) and not (root/'relocation_failed.json').exists(),'actual_ancestry_serializer_exit0_and_absent_failure_required')
 r=read(rp);need(r.get('status')=='ACTUAL_OPAQUE_ANCESTRY_LAYOUT_BYTES_VERIFIED' and r.get('delivery_root')==str(root)
  and r.get('source_root')==plan['membership_root'] and r.get('serializer_source_sha256')==ANCESTRY_HELPER_SHA
  and r.get('derived_manifest')==evidence(mp) and r.get('renamed_pool_files')==10 and r.get('all_declared_files')==31
  and r.get('compressed_pool_bytes_changed') is False and r.get('original_source_bytes_changed') is False,
  'actual_opaque_ancestry_receipt_and_manifest_required')
 need(d.get('renamed_compressed_files')==11 and d.get('compressed_payload_bytes_changed') is False
  and d.get('training_or_embedding_or_CV_repeated') is False,'delivery_only_11_compressed_asset_derivation_required')
 return [prep,rp,mp]

def wait_running_heartbeat(path,*,child_pid,supervisor_pid,expected_command,timeout=10):
 deadline=time.monotonic()+timeout
 while True:
  heartbeat=read(path) if Path(path).is_file() else {}
  if heartbeat.get('child_pid')==child_pid and heartbeat.get('supervisor_pid')==supervisor_pid:break
  need(time.monotonic()<deadline,'supervisor_heartbeat_must_bind_actual_child');time.sleep(.05)
 need(heartbeat.get('status')=='RUNNING' and heartbeat.get('command_sha256')==expected_command,'actual_running_command_binding_required')
 return heartbeat

def verify_supervision(plan,step,pp,ph,bp,bh):
 spec=job_spec(plan,step,pp,ph,bp,bh);sp=Path(plan['jobs'])/(spec['job_id']+'.json')
 need(read(sp)==spec and not Path(spec['exit']).exists(),'actual_unique_unfinished_supervisor_spec_required')
 supervisor=Path(plan['source'])/'scripts/supervise_stage4_job.py'
 parent=Path('/proc',str(os.getppid()),'cmdline').read_bytes().split(b'\0')
 need(str(supervisor).encode() in parent and str(sp).encode() in parent,'actual_unchanged_supervisor_child_required')
 lock=Path(plan['gpu_lock']);need(lock.is_file() and not lock.is_symlink(),'shared_GPU_lock_regular_file_required')
 held=False
 for item in Path('/proc/self/fd').iterdir():
  try:
   fd=int(item.name)
   if os.path.samestat(os.fstat(fd),lock.stat()):fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);held=True;break
  except (OSError,ValueError):pass
 need(held,'actual_inherited_held_shared_GPU_lock_required')
 wait_running_heartbeat(spec['running'],child_pid=os.getpid(),supervisor_pid=os.getppid(),expected_command=command_digest(spec))
 return {'actual_unchanged_supervisor_child_verified':True,'inherited_shared_GPU_lock_verified':True,
  'job_id':spec['job_id'],'command_sha256':command_digest(spec)}

def run_phase(step,pp,ph,bp,bh):
 plan=load_plan(pp,ph);validate_files(plan);p=paths(plan,step)
 need(not p['receipt'].exists() and not p['failure'].exists(),'preserve_previous_phase_evidence_choose_new_phase_after_failure')
 started=time.monotonic()
 try:
  supervision=verify_supervision(plan,step,pp,ph,bp,bh)
  dependencies=verify_dependencies(plan,step,pp,ph,bp,bh)
  if step=='build-dev':
   need(not p['bundle'].exists() and not p['spec'].exists(),'fresh_dev_bundle_and_spec_required')
   if not Path(plan['compliance_assets_fragment']).is_file():raise Blocked('actual_new_compliance_26_asset_fragment_missing')
   cf=read(plan['compliance_assets_fragment']);need(len(cf.get('assets',[]))==26,'recovery_26_asset_source_credit_fragment_required')
   command=phase_command(plan,step,p);execution=run(command,cwd=plan['source'],plan=plan);mf,m=dev_manifest(plan,p)
   build_receipt=p['spec'].with_suffix(p['spec'].suffix+'.build_actual_receipt.json');br=read(build_receipt)
   need(br.get('status')=='ACTUAL_STAGE5_RELEASE_BUNDLE_BUILT' and br.get('actual_builder_exit_code')==0
    and br.get('manifest',{}).get('sha256')==sha(mf) and br.get('wrapper_sha256')==plan['release_helper']['sha256'],'actual_dev_builder_receipt_required')
   opaque_artifacts=verify_opaque_derivation(plan,p,br)
   result={'manifest':evidence(mf),'actual_candidate_count':m['candidate_count'],'actual_full_library_bytes':sum(r['size_bytes'] for r in m['files']),
    'bound_artifacts':[evidence(f) for f in [mf,p['spec'],build_receipt]+opaque_artifacts],'actual_inference_executed_by_builder':False}
  else:
   mf,_=dev_manifest(plan,p);target=p['smoke'] if step=='bundle-smoke24' else p['native']
   need(not target.exists(),'fresh_runtime_output_directory_required')
   command=phase_command(plan,step,p,sha(mf));execution=run(command,cwd=plan['source'],plan=plan)
   result=validate_runtime(plan,p,count=24 if step=='bundle-smoke24' else 400,native=step=='native400')
  receipt={'status':'ACTUAL_POST_CV_RELEASE_RUNTIME_PHASE_COMPLETED','phase':step,'phase_completed_by_actual_execution':True,
   'completed_at_utc':utc(),'elapsed_seconds':time.monotonic()-started,'plan_sha256':ph,'wrapper_sha256':sha(__file__),
   'actual_supervision':supervision,'actual_dependency_exits_and_artifacts':dependencies,'execution':execution,'result':result,'no_old_jobs_signalled':True,'no_submission_or_power_operation':True}
  atomic_same(p['receipt'],receipt);return receipt
 except Exception as exc:
  atomic_same(p['failure'],{'status':'POST_CV_RELEASE_RUNTIME_PHASE_FAILED','phase':step,'error_class':type(exc).__name__,
   'reason':str(exc),'elapsed_seconds':time.monotonic()-started,'plan_sha256':ph,'wrapper_sha256':sha(__file__),
   'scientific_completion_claimed':False,'no_old_jobs_signalled':True,'no_submission_or_power_operation':True});raise

def main(argv=None):
 a=argparse.ArgumentParser(description=__doc__);mode=a.add_mutually_exclusive_group(required=True)
 mode.add_argument('--make-plan',type=Path);mode.add_argument('--launch',action='store_true');mode.add_argument('--run-phase',choices=STEPS)
 a.add_argument('--output',type=Path);a.add_argument('--plan',type=Path);a.add_argument('--plan-sha256');a.add_argument('--launch-binding',type=Path);a.add_argument('--launch-binding-sha256');args=a.parse_args(argv);os.umask(0o077)
 try:
  if args.make_plan:need(args.output is not None,'explicit_plan_output_required');value=make_plan(read(args.make_plan),args.output)
  else:
   need(args.plan is not None and HEX.fullmatch(args.plan_sha256 or ''),'explicit_exact_plan_required')
   if args.launch:value=launch(args.plan,args.plan_sha256)
   else:
    need(args.launch_binding is not None and HEX.fullmatch(args.launch_binding_sha256 or ''),'exact_launch_binding_required')
    value=run_phase(args.run_phase,args.plan,args.plan_sha256,args.launch_binding,args.launch_binding_sha256)
  print(json.dumps(value,sort_keys=True));return 0
 except Exception as exc:
  print(json.dumps({'status':'BLOCKED_MISSING_ACTUAL_RELEASE_INPUT' if isinstance(exc,Blocked) else 'POST_CV_RELEASE_RUNTIME_DAG_REJECTED_OR_FAILED','error_class':type(exc).__name__,'reason':str(exc),'scientific_completion_claimed':False}));return 78 if isinstance(exc,Blocked) else 1

if __name__=='__main__':raise SystemExit(main())
