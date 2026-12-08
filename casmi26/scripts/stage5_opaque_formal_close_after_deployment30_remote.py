#!/usr/bin/env python3
"""Root-invoked actual machine-compliance -> exact-byte formal release DAG.

Preparation imports no science, API or credentials. Launch is explicit and
uses the unchanged existing supervisor. Unknown/missing actual evidence blocks;
failures require a new scope, never an automatic retry or invented approval.
"""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from datetime import datetime,timezone

sys.dont_write_bytecode=True
FORMAT='stage5-r8-formal-close-dag-plan-v1'
STEPS=('machine-gate','formal-bundle')
EXTERNAL=('stage5-r8-opaque-deployment30-v1','stage5-r8-eval-v3-evaluate','stage5-r8-eval-v3-cohort-export')
BASE_SHA='0168f3c5f7b31576fbf03e1cd55882de574ded6809ebff3d6409f8024e9dd919'
RUNTIME_PLAN_SHA='ff1184f4744ea934a6f8507dd8a193d68c3d69f9e24617e5f2d3ec730983d386'
RELEASE_HELPER_SHA='9241aa0400371d179750766bad9d9c85d6949b71c9be200fd5c81f548d8a0b33'
BRIDGE_SHA='9c756bbba9303bbd31cb89769b601065ea3adbafc4db593ddb51ec4b1e038ed6'
FINALIZER_SHA='cdc187aa052f38049b2d476ad52f908603510212eda037c8df5bde27b3a41e37'
R7_INVENTORY_SHA='99ec141b7f5a88eeca12fb70a5d29e8fc33237fe39e5c29cbcc40f1e1d163935'
COMPLIANCE_FRAGMENT_SHA='f712010f9b021e6b569e0770f92d686b401033a379c6f4bffc23f9d82408d070'
SUPERVISOR_SHA='c91b699ba822835393ae6ba0a25df8ebd8fa394445b076668b42ff30744b2886'
HEX=re.compile('[0-9a-f]{64}')

class Blocked(ValueError):pass

def need(value,reason):
 if not value:raise ValueError(reason)

def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(path):
 p=Path(path)
 if not p.is_file():raise Blocked('actual_required_input_missing:'+str(p))
 need(not p.is_symlink(),'regular_actual_input_required');d=json.loads(p.read_bytes());need(isinstance(d,dict),'actual_JSON_object_required');return d

def evidence(path):
 p=Path(path);return {'path':str(p),'sha256':sha(p),'size_bytes':p.stat().st_size}

def utc():return datetime.now(timezone.utc).isoformat()

def module(path,expected,name):
 p=Path(path);need(p.is_file() and not p.is_symlink() and sha(p)==expected,'reviewed_operator_module_SHA_required')
 spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def base(plan):return module(plan['base_operator']['path'],BASE_SHA,'stage5_pinned_runtime_pure_helpers')

def atomic_same(path,value):
 p=Path(path);raw=(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
 if p.exists():need(not p.is_symlink() and p.read_bytes()==raw,'preserve_different_prior_close_plan');return
 p.parent.mkdir(parents=True,exist_ok=True,mode=0o700);pending=p.with_name(p.name+'.pending-'+str(os.getpid()))
 with pending.open('xb') as f:os.chmod(pending,0o600);f.write(raw);f.flush();os.fsync(f.fileno())
 try:os.link(pending,p)
 finally:pending.unlink(missing_ok=True)
 fd=os.open(p.parent,os.O_DIRECTORY)
 try:os.fsync(fd)
 finally:os.close(fd)

def make_plan(config,output):
 d=dict(config);r=Path(d['root']);s=r/'stage5';phase=d['phase_id']
 d.update(format=FORMAT,steps=list(STEPS),planned_only=True,scientific_completion_claimed=False,candidate_count=4236694,
  jobs=str(s/'runtime/jobs'),gpu_lock=str(s/'runtime/gpu.lock'),source=str(s/'source/repo-r8/casmi26'))
 d.setdefault('work',str(s/'release'/phase));d.setdefault('runtime_work',str(s/'release/stage5-r8-release-runtime-v4'))
 d.setdefault('runtime_plan',{'path':str(s/'runtime/release-plans/stage5-r8-release-runtime-v4.json'),'sha256':RUNTIME_PLAN_SHA})
 d.setdefault('python',str(r/'venv/bin/python'));d.setdefault('evaluation_work',str(s/'evaluation/stage5-r8-eval-v3'))
 d.setdefault('source_inventory',{'path':str(s/'source/stage5-source-r8.inventory.json'),'sha256':R7_INVENTORY_SHA})
 d.setdefault('base_operator',{'path':str(s/'runtime/operator_scripts'/(BASE_SHA+'.py')),'sha256':BASE_SHA})
 d.setdefault('release_helper',{'path':str(s/'runtime/operator_scripts'/(RELEASE_HELPER_SHA+'.py')),'sha256':RELEASE_HELPER_SHA})
 d.setdefault('delivery30_bridge_source',{'path':str(s/'runtime/operator_scripts'/(BRIDGE_SHA+'.py')),'sha256':BRIDGE_SHA})
 d.setdefault('compliance_assets_fragment',{'path':str(s/'runtime/compliance_evidence_assets_r8_actual.json'),'sha256':COMPLIANCE_FRAGMENT_SHA})
 # Root must supply final exact gate/review/finalizer/context pins. Never insert
 # all-zero placeholders, inferred approvals or a planned source context.
 for name in ('wrapper','finalizer','review_builder','gate','source_context','deployment30_receipt','deployment30_operator','delivery30_bridge_source'):
  need(isinstance(d.get(name),dict) and Path(d[name].get('path','')).is_absolute() and HEX.fullmatch(d[name].get('sha256','')),'final_actual_operator_context_pin_required:'+name)
 atomic_same(output,d);load_plan(output)
 return {'status':'FORMAL_CLOSE_PLAN_PREPARED_ONLY','plan':evidence(output),'remote_executed':False,'jobs_launched':False,'compliance_approved':False}

def load_plan(path,expected=None):
 if expected:need(sha(path)==expected,'exact_plan_SHA_required')
 d=read(path);r=Path(d['root']);s=r/'stage5'
 need(d.get('format')==FORMAT and d.get('steps')==list(STEPS),'exact_two_phase_close_protocol_required')
 need(d.get('phase_id')=='stage5-r8-formal-close-v7-30','exact_fresh_opaque_formal_v6_phase_required')
 need(d.get('jobs')==str(s/'runtime/jobs') and d.get('gpu_lock')==str(s/'runtime/gpu.lock'),'original_main_GPU_lock_and_jobs_required')
 need(d.get('source')==str(s/'source/repo-r8/casmi26') and Path(d['work']).resolve()==s/'release'/d['phase_id'],'separate_new_R7_close_work_required')
 need(d.get('runtime_work')==str(s/'release/stage5-r8-release-runtime-v4') and d.get('runtime_plan',{}).get('sha256')==RUNTIME_PLAN_SHA,'actual_prior_runtime_scope_required')
 need(d.get('delivery30_bridge_source',{}).get('sha256')==BRIDGE_SHA and d.get('finalizer',{}).get('sha256')==FINALIZER_SHA,'frozen_actual_delivery30_bridge_and_finalizer_required')
 need(d.get('candidate_count')==4236694 and d.get('planned_only') is True and d.get('scientific_completion_claimed') is False,'real_scope_without_planned_success_required')
 pins={'base_operator':BASE_SHA,'release_helper':RELEASE_HELPER_SHA,'source_inventory':R7_INVENTORY_SHA,'compliance_assets_fragment':COMPLIANCE_FRAGMENT_SHA}
 for name,h in pins.items():need(d.get(name,{}).get('sha256')==h,'known_fixed_pin_changed:'+name)
 for name in ('wrapper','finalizer','review_builder','gate','source_context',*pins,'runtime_plan','deployment30_receipt','deployment30_operator','delivery30_bridge_source'):
  row=d.get(name,{});need(Path(row.get('path','')).is_absolute() and '..' not in Path(row['path']).parts and HEX.fullmatch(row.get('sha256','')),'final_exact_descriptor_required:'+name)
 return d

def paths(plan,step):
 need(step in STEPS,'unknown_close_phase');w=Path(plan['work']);old=Path(plan['runtime_work'])
 return {'work':w,'dev':old/'dev-bundle','dev_spec':old/'dev-release-spec.json','native':Path(plan['root'])/'stage5/release/stage5-r8-release-runtime-v3/native400','native_proof':Path(plan['root'])/'stage5/release/stage5-r8-release-runtime-v3/native400/native400_actual_proof.json',
  'context_work':w/'actual-context','review_work':w/'actual-review','compliance':w/'stage5_compliance_actual.json',
  'formal_spec':w/'formal-release-spec.json','formal_bundle':w/'formal-bundle','formal_notebook':w/'stage5-formal-notebook.ipynb',
  'receipt':w/'phase-receipts'/(step+'.actual.json'),'failure':w/'phase-receipts'/(step+'.failed.json')}

def validate_files(plan):
 for name in ('wrapper','finalizer','review_builder','gate','source_context','base_operator','release_helper','source_inventory','compliance_assets_fragment','runtime_plan','deployment30_receipt','deployment30_operator','delivery30_bridge_source'):
  row=plan[name];p=Path(row['path'])
  if not p.is_file():raise Blocked('actual_required_pin_not_delivered:'+name)
  need(not p.is_symlink() and sha(p)==row['sha256'],'actual_pinned_input_changed:'+name)
 need(sha(__file__)==plan['wrapper']['sha256'],'executing_reviewed_close_wrapper_required')
 inv=read(plan['source_inventory']['path']);src=Path(plan['source'])
 for name in ('scripts/supervise_stage4_job.py','src/inference/stage5_bundle.py','src/inference/stage5_membership_ancestry.py'):
  row=inv['casmi26/'+name];need(sha(src/name)==row['sha256'],'unchanged_R7_release_source_required:'+name)
 need(sha(src/'scripts/supervise_stage4_job.py')==SUPERVISOR_SHA,'unchanged_existing_supervisor_required')
 need(len(read(plan['compliance_assets_fragment']['path']).get('assets',[]))==26,'actual_recovery26credits_required')
 return {name:plan[name]['sha256'] for name in ('finalizer','review_builder','gate','source_context','compliance_assets_fragment')}

def job_spec(plan,step,pp,ph,bp,bh):
 j=Path(plan['jobs']);name=plan['phase_id']+'-'+step
 deps=[{'exit_path':str(j/(x+'.exit.json')),'required_code':0} for x in EXTERNAL] if step=='machine-gate' else [
  {'exit_path':str(j/(plan['phase_id']+'-machine-gate.exit.json')),'required_code':0}]
 return {'job_id':name,'command':[plan['python'],plan['wrapper']['path'],'--run-phase',step,'--plan',str(pp),'--plan-sha256',ph,
  '--launch-binding',str(bp),'--launch-binding-sha256',bh],'cwd':plan['source'],'smoke_only':False,'deps':deps,'log':str(j/(name+'.log')),
  'running':str(j/(name+'.running.json')),'exit':str(j/(name+'.exit.json')),'gpu_lock':plan['gpu_lock'],'poll_seconds':2}

def external_binding(plan):
 b=base(plan);j=Path(plan['jobs']);out=[]
 for name in EXTERNAL:
  p=j/(name+'.json');d=read(p);need(d.get('job_id')==name and d.get('exit')==str(j/(name+'.exit.json'))
   and d.get('smoke_only') is (name=='stage5-r8-opaque-deployment30-v1') and d.get('gpu_lock')==plan['gpu_lock'],'actual_fixed_native_CV_cohort_dependencies_required')
  out.append({'job_id':name,'spec':evidence(p),'exit_path':d['exit'],'command_sha256':b.command_digest(d)})
 return out

def launch(pp,ph):
 plan=load_plan(pp,ph);pins=validate_files(plan);b=base(plan)
 binding={'format':'stage5-formal-close-launch-binding-v1','plan_sha256':ph,'wrapper_sha256':sha(__file__),
  'reviewed_science_and_source_context_pins':pins,'external_dependencies':external_binding(plan)}
 bp=Path(plan['work'])/'launch-binding.json';b.atomic_same(bp,binding);bh=sha(bp);j=Path(plan['jobs']);records=[]
 with (Path(plan['root'])/'stage5/runtime/launch.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for step in STEPS:
   spec=job_spec(plan,step,pp,ph,bp,bh);sp=j/(spec['job_id']+'.json');b.atomic_same(sp,spec)
   if Path(spec['exit']).exists():b.verify_exit(spec['exit'],job_id=spec['job_id'],expected_command=b.command_digest(spec));records.append({'job_id':spec['job_id'],'reused_actual_succeeded':True});continue
   intent=j/(spec['job_id']+'.intent.json')
   if intent.exists():
    need(read(intent).get('command_sha256')==b.command_digest(spec),'different_prior_close_intent');live=b.alive_for_spec(sp)
    need(len(live)==1,'ambiguous_prior_intent_requires_readonly_reconciliation_no_retry');records.append({'job_id':spec['job_id'],'supervisor_pid':live[0],'reused_live':True});continue
   b.atomic_same(intent,{'state':'LAUNCH_INTENT','job_id':spec['job_id'],'command_sha256':b.command_digest(spec)})
   with (j/(spec['job_id']+'.supervisor.log')).open('ab') as stream:
    proc=subprocess.Popen([plan['python'],str(Path(plan['source'])/'scripts/supervise_stage4_job.py'),'--spec',str(sp)],cwd=plan['source'],
     stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1',
      'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','POLARS_MAX_THREADS':'2'})
   records.append({'job_id':spec['job_id'],'supervisor_pid':proc.pid,'launched':True,'compliance_or_formal_success_claimed':False})
 receipt={'status':'FORMAL_CLOSE_SUPERVISORS_LAUNCHED_OR_RECONCILED','observed_at_utc':utc(),'binding':evidence(bp),'jobs':records,
  'compliance_or_formal_success_claimed':False,'no_old_jobs_signalled':True,'no_API_power_or_Git_performed':True}
 b.atomic_same(Path(plan['work'])/('launch-observation-'+str(os.getpid())+'.json'),receipt);return receipt

def supervision(plan,step,pp,ph,bp,bh):
 b=base(plan);d=job_spec(plan,step,pp,ph,bp,bh);sp=Path(plan['jobs'])/(d['job_id']+'.json');need(read(sp)==d and not Path(d['exit']).exists(),'unique_unfinished_actual_close_spec_required')
 parent=Path('/proc',str(os.getppid()),'cmdline').read_bytes().split(b'\0');need(str(Path(plan['source'])/'scripts/supervise_stage4_job.py').encode() in parent and str(sp).encode() in parent,'unchanged_supervisor_actual_child_required')
 lock=Path(plan['gpu_lock']);need(lock.is_file() and not lock.is_symlink(),'actual_regular_main_GPU_lock_required');held=False
 for item in Path('/proc/self/fd').iterdir():
  try:
   fd=int(item.name)
   if os.path.samestat(os.fstat(fd),lock.stat()):fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);held=True;break
  except (OSError,ValueError):pass
 need(held,'actual_inherited_held_main_GPU_lock_required');b.wait_running_heartbeat(d['running'],child_pid=os.getpid(),supervisor_pid=os.getppid(),expected_command=b.command_digest(d))
 return {'job_id':d['job_id'],'command_sha256':b.command_digest(d),'actual_supervisor_child_and_inherited_lock_verified':True}

def dependencies(plan,step,pp,ph,bp,bh):
 b=base(plan);need(sha(bp)==bh,'launch_binding_SHA_changed');binding=read(bp);need(binding.get('plan_sha256')==ph and binding.get('wrapper_sha256')==sha(__file__),'actual_close_launch_binding_required');proof=[]
 if step=='machine-gate':
  need([x['job_id'] for x in binding.get('external_dependencies',[])]==list(EXTERNAL),'all_actual_close_dependencies_required')
  for x in binding['external_dependencies']:
   need(sha(x['spec']['path'])==x['spec']['sha256'],'actual_dependency_spec_changed');proof.append(b.verify_exit(x['exit_path'],job_id=x['job_id'],expected_command=x['command_sha256']))
  rp=Path(plan['deployment30_receipt']['path']);runtime=read(rp)
  need(sha(rp)==plan['deployment30_receipt']['sha256'] and runtime.get('status')=='STAGE5_DEPLOYMENT30_REPLAY_COMPLETED'
   and runtime.get('actual_molecules')==30 and runtime.get('actual_child_exit_code')==0
   and runtime.get('actual_new400_inference_executed') is False
   and runtime.get('operator',{}).get('sha256')==plan['deployment30_operator']['sha256'],
   'actual_separate_new30_deployment_receipt_and_operator_required')
  for key in ('native_proof','report','submission','observed_subset_receipt','operator','manifest'):
   row=runtime[key];need(sha(row['path'])==row['sha256'],'actual_deployment30_bound_artifact_changed')
  for step_name in ('evaluate','cohort-export'):
   f=Path(plan['evaluation_work'])/'phase-receipts'/(step_name+'.actual.json');v=read(f);need(v.get('phase')==step_name and v.get('phase_completed_by_actual_execution') is True,'actual_CV_and_cohort_phase_artifacts_required');proof.append(evidence(f))
  proof.append(evidence(rp))
 else:
  d=job_spec(plan,'machine-gate',pp,ph,bp,bh);proof.append(b.verify_exit(d['exit'],job_id=d['job_id'],expected_command=b.command_digest(d)))
  v=read(paths(plan,'machine-gate')['receipt']);need(v.get('phase')=='machine-gate' and v.get('plan_sha256')==ph and v.get('phase_completed_by_actual_execution') is True,'actual_machine_gate_phase_required')
  for row in v['result']['bound_artifacts']:need(sha(row['path'])==row['sha256'],'actual_machine_gate_artifact_changed')
 return proof

def run(command,cwd):
 proc=subprocess.run(command,cwd=cwd,stdin=subprocess.DEVNULL,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1',
  'MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','POLARS_MAX_THREADS':'2'})
 if proc.returncode==78:raise Blocked('actual_phase_subprocess_BLOCKED78')
 need(proc.returncode==0,'actual_phase_subprocess_failed_exit_'+str(proc.returncode));return {'command':command,'actual_exit_code':proc.returncode}

def machine_commands(plan,p,manifest_sha):
 e=Path(plan['evaluation_work'])
 yield [plan['python'],plan['finalizer']['path'],'--source-context',plan['source_context']['path'],
  '--source-context-sha256',plan['source_context']['sha256'],'--dev-bundle',str(p['dev']),'--dev-manifest-sha256',manifest_sha,
  '--dev-spec',str(p['dev_spec']),'--source-project',plan['source'],'--cv-root',str(e/'cv'),
  '--evaluation-spec',str(e/'evaluation-spec.json'),'--native400-root',str(p['native']),'--native400-proof',str(p['native_proof']),
  '--gate-script',plan['gate']['path'],'--gate-script-sha256',plan['gate']['sha256'],
  '--review-builder',plan['review_builder']['path'],'--review-builder-sha256',plan['review_builder']['sha256'],
  '--delivery30-bridge-source',plan['delivery30_bridge_source']['path'],'--deployment30-receipt',plan['deployment30_receipt']['path'],
  '--deployment30-operator-sha256',plan['deployment30_operator']['sha256'],'--output',str(p['context_work'])]
 receipt=read(p['context_work']/'completion_receipt.json');context=p['context_work']/'actual_source_context.json'
 need(receipt.get('status')=='ACTUAL_DEV_SOURCE_CONTEXT_COMPLETED' and receipt.get('subject_dev_manifest_sha256')==manifest_sha
  and receipt.get('context',{}).get('sha256')==sha(context) and receipt.get('finalizer_source_sha256')==plan['finalizer']['sha256']
  and receipt.get('compliance_approved') is False and receipt.get('independent_gate_still_required') is True,
  'actual_source_context_completion_is_not_independent_approval')
 yield [plan['python'],plan['review_builder']['path'],'--bundle',str(p['dev']),'--manifest-sha256',manifest_sha,
  '--context',str(context),'--context-sha256',sha(context),'--gate-script',plan['gate']['path'],
  '--gate-script-sha256',plan['gate']['sha256'],'--output',str(p['review_work'])]
 prepared=read(p['review_work']/'preparation_receipt.json');review=p['review_work']/'asset_review_actual.json'
 need(prepared.get('status')=='ACTUAL_ASSET_REVIEW_PREPARED_REQUIRES_INDEPENDENT_GATE'
  and prepared.get('subject_dev_manifest_sha256')==manifest_sha and prepared.get('context_sha256')==sha(context)
  and prepared.get('review',{}).get('sha256')==sha(review) and prepared.get('preparer_sha256')==plan['review_builder']['sha256']
  and prepared.get('compliance_success_claimed') is False,'actual_review_metadata_does_not_approve_compliance')
 yield [plan['python'],plan['gate']['path'],'--bundle',str(p['dev']),'--manifest-sha256',manifest_sha,
  '--review',str(review),'--review-sha256',sha(review),'--output',str(p['compliance'])]

def formal_command(plan,p):
 return [plan['python'],plan['release_helper']['path'],'--source',plan['source'],'--release-stage','formal',
  '--previous-dev-spec',str(p['dev_spec']),'--previous-dev-spec-sha256',sha(p['dev_spec']),
  '--development-bundle',str(p['dev']),'--offline400-root',str(p['native']),
  '--native400-proof',str(p['native_proof']),'--compliance',str(p['compliance']),
  '--delivery30-bridge',str(p['context_work']/'delivery30_bridge_receipt.json'),'--delivery30-bridge-sha256',sha(p['context_work']/'delivery30_bridge_receipt.json'),
  '--output',str(p['formal_spec']),'--build-output',str(p['formal_bundle']),
  '--notebook',str(p['formal_notebook']),'--python',plan['python']]

def verify_machine(plan,p,manifest_sha):
 g=read(p['compliance']);need(g.get('status')=='STAGE5_COMPLIANCE_AUDITED' and g.get('subject_dev_manifest_sha256')==manifest_sha
  and g.get('no_direct_proprietary_nist_assets') is True and g.get('host_allowed_msg_exception_verified') is True
  and g.get('indirect_ce_label_nist_history_disclosed') is True and g.get('absolute_zero_indirect_nist_claim') is False
  and set(g.get('approved_forward_models',[]))=={'iceberg','glacier'} and g.get('all_actual_bytes_sha256_checked_once') is True
  and g.get('audit_script_sha256')==plan['gate']['sha256']
  and g.get('asset_review_sha256')==sha(p['review_work']/'asset_review_actual.json'),'actual_independent_machine_gate_approval_required')
 rows=g.get('audited_assets');need(isinstance(rows,list) and len({x['path'] for x in rows})==len(rows),'complete_unique_actual_audited_roster_required')
 canon=hashlib.sha256(json.dumps(sorted(rows,key=lambda x:x['path']),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
 need(canon==g.get('actual_asset_roster_sha256'),'actual_machine_roster_digest_changed')
 dev=read(p['dev']/'stage5_bundle_manifest.json');expected={x['path']:{k:x[k] for k in ('path','role','size_bytes','sha256')} for x in dev['files']}
 for name,file in [('proofs/offline400_probe_receipt.json',p['native']/'probe_receipt.json'),
  ('proofs/stage5_offline_inference_report.json',p['native']/'stage5_offline_inference_report.json'),
  ('proofs/native400_actual_proof.json',p['native_proof'])]:
  need(name not in expected,'supplemental_proof_collides_with_measured_dev')
  expected[name]={'path':name,'role':'proof','size_bytes':file.stat().st_size,'sha256':sha(file)}
 need({x['path']:x for x in rows}==expected,'machine_audited_roster_must_be_exact_dev_plus_three_actual_native_proofs')
 return g

def verify_formal(plan,p):
 mf=p['formal_bundle']/'stage5_bundle_manifest.json';m=read(mf);dev=read(p['dev']/'stage5_bundle_manifest.json');gate=verify_machine(plan,p,sha(p['dev']/'stage5_bundle_manifest.json'))
 need(m.get('format')=='casmi26-stage5-loose-offline-v1' and m.get('release_stage')=='formal' and m.get('formal_release_evidence_verified') is True
  and m.get('model_scope')=='5fold_ensemble' and m.get('candidate_count')==4236694,'actual_formal_bundle_evidence_verified_required')
 current={x['path']:{k:x[k] for k in ('path','role','size_bytes','sha256')} for x in m['files']};old={x['path']:{k:x[k] for k in ('path','role','size_bytes','sha256')} for x in dev['files']}
 need(len(current)==len(m['files']) and all(current.get(k)==v for k,v in old.items()),'formal_changed_or_removed_measured_dev_science_bytes')
 additions=set(current)-set(old);need(all(current[x]['role']=='proof' for x in additions),'formal_added_unmeasured_nonproof_asset')
 gatepath='provenance/stage5_compliance_actual.json';expected={x['path']:{k:x[k] for k in ('path','role','size_bytes','sha256')} for x in gate['audited_assets']}
 need({k:v for k,v in current.items() if k!=gatepath}==expected and current.get(gatepath,{}).get('sha256')==sha(p['compliance']),'formal_roster_differs_from_actual_machine_audit')
 build=p['formal_spec'].with_suffix(p['formal_spec'].suffix+'.build_actual_receipt.json');r=read(build)
 need(r.get('status')=='ACTUAL_STAGE5_RELEASE_BUNDLE_BUILT' and r.get('actual_builder_exit_code')==0 and r.get('manifest',{}).get('sha256')==sha(mf),'actual_formal_builder_success_receipt_required')
 return {'formal_manifest':evidence(mf),'actual_candidate_count':m['candidate_count'],'actual_total_payload_bytes':sum(x['size_bytes'] for x in m['files']),
  'measured_dev_science_bytes_unchanged':True,'only_actual_proof_assets_added':True,'formal_release_evidence_verified':True,
  'bound_artifacts':[evidence(x) for x in (mf,p['formal_spec'],build,p['compliance'],p['formal_notebook'])],'Kaggle_uploaded_or_submitted':False}

def run_phase(step,pp,ph,bp,bh):
 plan=load_plan(pp,ph);validate_files(plan);b=base(plan);p=paths(plan,step);need(not p['receipt'].exists() and not p['failure'].exists(),'preserve_prior_close_phase_choose_new_scope_after_failure');started=time.monotonic()
 try:
  scope=supervision(plan,step,pp,ph,bp,bh);deps=dependencies(plan,step,pp,ph,bp,bh);commands=[]
  if step=='machine-gate':
   need(not p['context_work'].exists() and not p['review_work'].exists() and not p['compliance'].exists(),'fresh_context_review_and_gate_outputs_required')
   mf=p['dev']/'stage5_bundle_manifest.json';need(read(mf).get('release_stage')=='development_rehearsal','actual_measured_dev_bundle_required')
   for command in machine_commands(plan,p,sha(mf)):commands.append(run(command,plan['source']))
   verify_machine(plan,p,sha(mf));result={'compliance_receipt':evidence(p['compliance']),
    'bound_artifacts':[evidence(x) for x in (mf,p['compliance'],p['context_work']/'actual_source_context.json',
     p['context_work']/'completion_receipt.json',p['context_work']/'delivery30_bridge_receipt.json',p['review_work']/'asset_review_actual.json',p['review_work']/'preparation_receipt.json')],
    'actual_compliance_audit_executed':True,'formal_bundle_built':False}
  else:
   need(not p['formal_bundle'].exists() and not p['formal_spec'].exists(),'fresh_formal_bundle_and_spec_required')
   commands.append(run(formal_command(plan,p),plan['source']));result=verify_formal(plan,p)
  receipt={'status':'ACTUAL_FORMAL_CLOSE_PHASE_COMPLETED','phase':step,'phase_completed_by_actual_execution':True,'completed_at_utc':utc(),
   'elapsed_seconds':time.monotonic()-started,'plan_sha256':ph,'wrapper_sha256':sha(__file__),'actual_supervision':scope,
   'actual_dependency_exits_and_artifacts':deps,'commands':commands,'result':result,'no_old_jobs_signalled':True,'no_API_power_or_Git_performed':True}
  b.atomic_same(p['receipt'],receipt);return receipt
 except Exception as exc:
  b.atomic_same(p['failure'],{'status':'FORMAL_CLOSE_PHASE_BLOCKED' if isinstance(exc,Blocked) else 'FORMAL_CLOSE_PHASE_FAILED',
   'phase':step,'error_class':type(exc).__name__,'reason':str(exc),'elapsed_seconds':time.monotonic()-started,'plan_sha256':ph,
   'compliance_or_formal_success_claimed':False,'no_old_jobs_signalled':True,'no_API_power_or_Git_performed':True});raise

def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__);mode=p.add_mutually_exclusive_group(required=True);mode.add_argument('--make-plan',type=Path);mode.add_argument('--launch',action='store_true');mode.add_argument('--run-phase',choices=STEPS)
 p.add_argument('--output',type=Path);p.add_argument('--plan',type=Path);p.add_argument('--plan-sha256');p.add_argument('--launch-binding',type=Path);p.add_argument('--launch-binding-sha256');a=p.parse_args(argv);os.umask(0o077)
 try:
  if a.make_plan:need(a.output is not None,'explicit_new_plan_output_required');v=make_plan(read(a.make_plan),a.output)
  else:
   need(a.plan is not None and HEX.fullmatch(a.plan_sha256 or ''),'exact_close_plan_required')
   if a.launch:v=launch(a.plan,a.plan_sha256)
   else:need(a.launch_binding is not None and HEX.fullmatch(a.launch_binding_sha256 or ''),'exact_launch_binding_required');v=run_phase(a.run_phase,a.plan,a.plan_sha256,a.launch_binding,a.launch_binding_sha256)
  print(json.dumps(v,sort_keys=True));return 0
 except Exception as exc:
  print(json.dumps({'status':'FORMAL_CLOSE_BLOCKED' if isinstance(exc,Blocked) else 'FORMAL_CLOSE_REJECTED_OR_FAILED','error_class':type(exc).__name__,'reason':str(exc),'compliance_or_formal_success_claimed':False}));return 78 if isinstance(exc,Blocked) else 1

if __name__=='__main__':raise SystemExit(main())
