"""One-shot parent observes the real installer exit and verifies its final state."""
import hashlib,importlib.util,json,os,subprocess,sys
from pathlib import Path
sys.dont_write_bytecode=True
S=Path('/root/autodl-tmp/casmi26/stage5');PIN='c45374cd4d5e64abbe2f23bc87229d1703552b8a4cab9b473af277939bc43ffd';I=S/'runtime/operator_scripts'/(PIN+'.py');W=S/'provenance/r8-license-supplement-parent-v1';PH=S/'provenance/r8-license-supplement-v1'
def need(v,s):
 if not v:raise RuntimeError(s)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def evidence(p):return {'path':str(p),'sha256':sha(p),'size_bytes':Path(p).stat().st_size}
def raw(doc):return (json.dumps(doc,sort_keys=True,indent=2)+'\n').encode()
def write(p,doc):
 fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
 with os.fdopen(fd,'wb') as f:f.write(raw(doc));f.flush();os.fsync(f.fileno())
 fd=os.open(p.parent,os.O_RDONLY|os.O_DIRECTORY)
 try:os.fsync(fd)
 finally:os.close(fd)
need(sha(I)==PIN,'actual_pinned_installer_required');need(not W.exists() and not W.is_symlink(),'one_shot_parent_intent_exists_reconcile_no_retry');need(not PH.exists(),'installer_scope_exists_do_not_reinstall')
spec=importlib.util.spec_from_file_location('_actual_license_installer_parent_validation',I);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
command=[sys.executable,'-B',str(I),'install','--staged-license',str(S/'source/supplements/license-git-aaab373e-v1/LICENSE'),'--git-provenance-receipt',str(S/'source/supplements/license-git-aaab373e-v1/git_source_actual.json'),'--git-provenance-sha256','20310c2410d1f33606d7507678acc20b992b8f8a74403d5491542a26dc39b5a7']
W.mkdir(mode=0o700);m.fsync_directory(W.parent);self_source=evidence(Path(__file__));write(W/'intent.json',{'format':'stage5-license-parent-once-intent-v1','command':command,'command_sha256':hashlib.sha256(raw(command)).hexdigest(),'installer':evidence(I),'parent_source':self_source,'created_at_utc':m.now()})
p=subprocess.run(command,cwd=m.SOURCE,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
child_exit={'format':'stage5-license-parent-observed-child-exit-v1','actual_child_returncode':p.returncode,'command_sha256':hashlib.sha256(raw(command)).hexdigest(),'installer_source_sha256':PIN,'parent_source':self_source,'stdout_sha256':hashlib.sha256(p.stdout).hexdigest(),'stderr_sha256':hashlib.sha256(p.stderr).hexdigest(),'observed_at_utc':m.now()};write(W/'actual_child_exit.json',child_exit)
need(p.returncode==0,'actual_installer_child_failed_no_acceptance');need(not (PH/'failure_actual.json').exists() and not (PH/'failure_actual.json').is_symlink(),'installer_failure_receipt_has_precedence')
installation=PH/'installation_actual.json';d=json.loads(installation.read_text());need(d['status']=='ACTUAL_GIT_PINNED_LICENSE_SUPPLEMENT_INSTALLED' and d['installer_source']['sha256']==PIN,'actual_installation_required')
snapshot=m.snapshot();need(hashlib.sha256(m.bytes_json(snapshot)).hexdigest()==d['original_347_snapshot_before_and_after_sha256'],'postexit_original347_inventory_archive_changed')
license_path=m.SOURCE/'LICENSE';m.actual(license_path,m.LICENSE_SHA,size=m.LICENSE_SIZE);need(d['license']['sha256']==m.LICENSE_SHA and d['license']['size_bytes']==m.LICENSE_SIZE,'installed_original_LICENSE_required')
need(not (PH/'failure_actual.json').exists() and not (PH/'failure_actual.json').is_symlink(),'final_installer_failure_precedence')
acceptance={'format':'stage5-r8-license-supplement-execution-acceptance-v1','status':'ACTUAL_LICENSE_SUPPLEMENT_EXECUTION_ACCEPTED','actual_child_returncode':p.returncode,'installer_source_sha256':PIN,'installation_receipt':evidence(installation),'failure_receipt_absent':True,'final_license':evidence(license_path),'original_inventory':evidence(m.INVENTORY),'original_archive':evidence(m.ARCHIVE),'acceptance_producer_source_sha256':self_source['sha256'],'acceptance_producer_source':self_source,'actual_child_exit_evidence':evidence(W/'actual_child_exit.json'),'parent_intent':evidence(W/'intent.json'),'original_347_postexit_full_sha_and_stat_match_installation':True,'models_policy_tensor_runtime_CV_or_score_data_changed':False,'verified_at_utc':m.now()}
write(W/'execution_acceptance_actual.json',acceptance);print(json.dumps({'status':acceptance['status'],'installation_receipt':acceptance['installation_receipt'],'execution_acceptance':evidence(W/'execution_acceptance_actual.json'),'actual_child_returncode':p.returncode,'failure_receipt_absent':True}))
