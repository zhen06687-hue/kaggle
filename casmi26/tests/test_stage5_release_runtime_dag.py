"""Local boundary tests. No remote, API, model inference, power or Git operation."""
import importlib.util
import json
from pathlib import Path
import pytest

P=Path(__file__).resolve().parents[1]/'scripts/stage5_release_runtime_dag_remote.py'
spec=importlib.util.spec_from_file_location('private_stage5_release_runtime_dag',P)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def plan(tmp_path):
 f=tmp_path/'plan.json';m.make_plan({'root':str(tmp_path/'compute'),'phase_id':'stage5-r7-release-runtime-test-v1',
  'wrapper':{'path':str(P),'sha256':m.sha(P)}},f);return f,m.load_plan(f)

def test_plan_only_does_not_touch_future_compute_or_claim_success(tmp_path):
 f,d=plan(tmp_path)
 assert not (tmp_path/'compute').exists() and d['planned_only'] and not d['scientific_completion_claimed']
 assert d['candidate_count']==4236694 and d['chemistry_workers']==20 and d['test_sha256']==m.TEST_SHA
 assert d['compliance_assets_fragment'].endswith('/runtime/compliance_evidence_assets_r4_actual.json')

@pytest.mark.parametrize('field,value',[('candidate_count',4230315),('chemistry_workers',1),('gpu_lock','/tmp/other.lock'),
 ('source','/tmp/stale-r6'),('scientific_completion_claimed',True),('source_inventory_sha256','0'*64)])
def test_changed_frozen_protocol_is_rejected(tmp_path,field,value):
 f,d=plan(tmp_path);d[field]=value;f.write_text(json.dumps(d))
 with pytest.raises(ValueError):m.load_plan(f)

def test_three_jobs_are_distinct_with_real_exit_dependencies_same_gpu_lock(tmp_path):
 f,d=plan(tmp_path);prior=None
 for step in m.STEPS:
  s=m.job_spec(d,step,f,m.sha(f),tmp_path/'binding.json','1'*64)
  assert s['smoke_only'] is (step=='bundle-smoke24') and s['gpu_lock']==d['gpu_lock']
  assert s['job_id']==d['phase_id']+'-'+step
  assert s['deps']==([{'exit_path':str(Path(d['jobs'])/(x+'.exit.json')),'required_code':0} for x in m.EXTERNAL]
   if prior is None else [{'exit_path':prior['exit'],'required_code':0}]);prior=s

def test_existing_different_plan_preserved(tmp_path):
 f,d=plan(tmp_path);before=f.read_bytes();d['phase_id']='stage5-r7-release-runtime-other'
 with pytest.raises(ValueError,match='preserve'):m.make_plan(d,f)
 assert f.read_bytes()==before

def test_phase_commands_bind_actual_dev_and_native313_separate_fresh_cache(tmp_path):
 f,d=plan(tmp_path);p=m.paths(d,'build-dev');dev=m.phase_command(d,'build-dev',p)
 assert dev[dev.index('--compliance-assets-fragment')+1]==d['compliance_assets_fragment']
 assert dev[dev.index('--membership-ancestry')+1]==d['membership_root']
 smoke=m.phase_command(d,'bundle-smoke24',p,'a'*64)
 assert '--smoke24' in smoke and smoke[smoke.index('--python')+1]==d['python313']
 native=m.phase_command(d,'native400',p,'b'*64)
 assert native[:3]==[d['python313'],'-I','-B'] and '--smoke24' not in native and '--smoke-test' not in native
 assert native[native.index('--fresh-learned-cache-root')+1]==str(p['native']/'fresh-learned')
 assert native[native.index('--bundle-manifest-sha256')+1]=='b'*64
 assert '--require-t4x2' not in native and '--timeout-seconds' not in native

@pytest.mark.parametrize('changes',[{'status':'FAILED'},{'child_returncode':None},{'exit_code':143},{'command_sha256':'b'*64},{'job_id':'other'}])
def test_code_zero_or_stale_metadata_cannot_supply_actual_dependency_success(tmp_path,changes):
 p=tmp_path/'exit.json';d={'job_id':'expected','command_sha256':'a'*64,'status':'SUCCEEDED','exit_code':0,'child_returncode':0};d.update(changes);p.write_text(json.dumps(d))
 with pytest.raises(ValueError,match='actual_SUCCEEDED'):m.verify_exit(p,job_id='expected',expected_command='a'*64)

def test_real_external_dependency_scope_distinguishes_native_small_probe_lock(tmp_path):
 f,d=plan(tmp_path);j=Path(d['jobs']);j.mkdir(parents=True)
 for name in m.EXTERNAL:
  native=name.endswith('abi-v1');s={'job_id':name,'command':['python',name+'.py'],'cwd':str(tmp_path),'exit':str(j/(name+'.exit.json')),
   'smoke_only':name.endswith('-smoke24') or native,'gpu_lock':str(Path(d['root'])/'stage5/runtime/gpu-small-probe.lock') if native else d['gpu_lock']}
  (j/(name+'.json')).write_text(json.dumps(s))
 actual=m.external_binding(d);assert len(actual)==4
 x=j/(m.EXTERNAL[-1]+'.json');v=json.loads(x.read_text());v['smoke_only']=False;x.write_text(json.dumps(v))
 with pytest.raises(ValueError,match='scope'):m.external_binding(d)

def test_missing_new_21_asset_fragment_blocks_before_builder_or_inference(tmp_path,monkeypatch):
 f,d=plan(tmp_path);bp=tmp_path/'binding.json';bp.write_text('{}')
 monkeypatch.setattr(m,'validate_files',lambda plan:None)
 monkeypatch.setattr(m,'verify_supervision',lambda *a: {'test_fixture_only':True})
 monkeypatch.setattr(m,'verify_dependencies',lambda *a:[])
 monkeypatch.setattr(m,'run',lambda *a,**kw:pytest.fail('No science subprocess allowed before actual21fragment'))
 with pytest.raises(m.Blocked,match='21_asset'):m.run_phase('build-dev',f,m.sha(f),bp,m.sha(bp))
 out=m.paths(d,'build-dev');assert not out['bundle'].exists();failure=json.loads(out['failure'].read_text())
 assert failure['scientific_completion_claimed'] is False and not out['receipt'].exists()

def test_real_frozen_r7_source_inventory_matches_reviewed_operator_pins():
 import os
 value=os.getenv('CASMI26_STAGE5_FROZEN_SOURCE_INVENTORY')
 if not value:pytest.skip('optional external frozen R7 inventory fixture not configured')
 inv=Path(value)
 assert m.sha(inv)==m.R7_INVENTORY_SHA;d=json.loads(inv.read_text())
 for name,h in m.SOURCE_PINS.items():assert d['casmi26/'+name]['sha256']==h

def test_missing_first_heartbeat_waits_until_real_file_appears(tmp_path,monkeypatch):
 p=tmp_path/'running.json';value={'child_pid':11,'supervisor_pid':10,'status':'RUNNING','command_sha256':'a'*64}
 def materialize(_):p.write_text(json.dumps(value))
 monkeypatch.setattr(m.time,'sleep',materialize)
 assert m.wait_running_heartbeat(p,child_pid=11,supervisor_pid=10,expected_command='a'*64)==value

def test_malformed_present_heartbeat_is_not_silently_treated_as_not_yet_written(tmp_path):
 p=tmp_path/'running.json';p.write_text('{invalid')
 with pytest.raises(json.JSONDecodeError):m.wait_running_heartbeat(p,child_pid=11,supervisor_pid=10,expected_command='a'*64)
