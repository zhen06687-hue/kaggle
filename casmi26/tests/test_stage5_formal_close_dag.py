"""Pure close-DAG boundary fixtures; no gate approval/model/remote/API execution."""
import importlib.util
import json
from pathlib import Path
import pytest

P=Path(__file__).resolve().parents[1]/'scripts/stage5_formal_close_dag_remote.py';s=importlib.util.spec_from_file_location('private_stage5_formal_close',P);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

def make(tmp_path):
 config={'root':str(tmp_path/'compute'),'phase_id':'stage5-r7-formal-close-test-v1',
  **{key:{'path':str(tmp_path/(key+'.py' if key!='source_context' else key+'.json')),'sha256':'1'*64}
   for key in ('wrapper','finalizer','review_builder','gate','source_context')}}
 f=tmp_path/'close-plan.json';m.make_plan(config,f);return f,m.load_plan(f)

def test_preparation_never_requires_remote_files_or_approves_compliance(tmp_path):
 f,p=make(tmp_path);assert not (tmp_path/'compute').exists();assert p['planned_only'] and not p['scientific_completion_claimed']
 assert p['base_operator']['sha256']==m.BASE_SHA and p['runtime_plan']['sha256']==m.RUNTIME_PLAN_SHA

@pytest.mark.parametrize('key,value',[('candidate_count',1),('source','/tmp/old-r6'),('work','/tmp/prior'),('gpu_lock','/tmp/new.lock'),('scientific_completion_claimed',True)])
def test_changed_closed_science_scope_rejected(tmp_path,key,value):
 f,p=make(tmp_path);p[key]=value;f.write_text(json.dumps(p))
 with pytest.raises(ValueError):m.load_plan(f)

def test_gate_and_formal_are_serialized_after_actual_native_cv_and_cohort_exits(tmp_path):
 f,p=make(tmp_path);a=m.job_spec(p,'machine-gate',f,m.sha(f),tmp_path/'binding.json','a'*64);b=m.job_spec(p,'formal-bundle',f,m.sha(f),tmp_path/'binding.json','a'*64)
 assert a['deps']==[{'exit_path':str(Path(p['jobs'])/(x+'.exit.json')),'required_code':0} for x in m.EXTERNAL]
 assert b['deps']==[{'exit_path':a['exit'],'required_code':0}]
 assert a['smoke_only'] is False and b['smoke_only'] is False and a['gpu_lock']==b['gpu_lock']==p['gpu_lock']

def test_formal_command_uses_unchanged_r7_helper_realdev_realnative_and_new21fragment(tmp_path):
 f,p=make(tmp_path);paths=m.paths(p,'formal-bundle');c=m.formal_command(p,paths)
 for key,value in {'--development-bundle':str(paths['dev']),'--native400-proof':str(paths['native_proof']),
  '--offline400-root':str(paths['native']),'--compliance':str(paths['compliance']),
  '--compliance-assets-fragment':p['compliance_assets_fragment']['path'],'--release-stage':'formal','--source':p['source']}.items():assert c[c.index(key)+1]==value
 assert c[1]==p['release_helper']['path'] and '--notebook' in c

@pytest.mark.parametrize('key',['finalizer','gate','review_builder','source_context'])
def test_missing_exact_final_operator_pin_cannot_prepare_launchable_plan(tmp_path,key):
 f,p=make(tmp_path);config=dict(p);del config[key]
 with pytest.raises(ValueError,match='final_actual_operator_context_pin'):m.make_plan(config,tmp_path/'other.json')

def test_earlier_different_plan_is_preserved(tmp_path):
 f,p=make(tmp_path);raw=f.read_bytes();p['phase_id']='stage5-r7-formal-close-other'
 with pytest.raises(ValueError,match='preserve'):m.make_plan(p,f)
 assert f.read_bytes()==raw

def test_machine_adapter_first_calls_finalizer_then_requires_real_completed_context(tmp_path):
 f,p=make(tmp_path);paths=m.paths(p,'machine-gate');g=m.machine_commands(p,paths,'a'*64);first=next(g)
 assert first[1]==p['finalizer']['path'] and first[first.index('--dev-bundle')+1]==str(paths['dev'])
 assert first[first.index('--native400-proof')+1]==str(paths['native_proof'])
 assert first[first.index('--gate-script-sha256')+1]==p['gate']['sha256']
 with pytest.raises(m.Blocked,match='actual_required_input_missing'):next(g)


def test_machine_adapter_never_confuses_source_or_review_preparation_with_approval(tmp_path):
 f,p=make(tmp_path);paths=m.paths(p,'machine-gate');paths['context_work'].mkdir(parents=True)
 context=paths['context_work']/'actual_source_context.json';context.write_text('{}')
 completion={'status':'ACTUAL_DEV_SOURCE_CONTEXT_COMPLETED','subject_dev_manifest_sha256':'a'*64,'context':{'sha256':m.sha(context)},
  'finalizer_source_sha256':p['finalizer']['sha256'],'compliance_approved':False,'independent_gate_still_required':True}
 (paths['context_work']/'completion_receipt.json').write_text(json.dumps(completion))
 g=m.machine_commands(p,paths,'a'*64);next(g);second=next(g)
 assert second[1]==p['review_builder']['path'] and second[second.index('--context-sha256')+1]==m.sha(context)
 paths['review_work'].mkdir();review=paths['review_work']/'asset_review_actual.json';review.write_text('{}')
 prepared={'status':'ACTUAL_ASSET_REVIEW_PREPARED_REQUIRES_INDEPENDENT_GATE','subject_dev_manifest_sha256':'a'*64,
  'context_sha256':m.sha(context),'review':{'sha256':m.sha(review)},'preparer_sha256':p['review_builder']['sha256'],'compliance_success_claimed':True}
 (paths['review_work']/'preparation_receipt.json').write_text(json.dumps(prepared))
 with pytest.raises(ValueError,match='does_not_approve'):next(g)
 prepared['compliance_success_claimed']=False;(paths['review_work']/'preparation_receipt.json').write_text(json.dumps(prepared))
 g=m.machine_commands(p,paths,'a'*64);next(g);next(g);third=next(g)
 assert third[1]==p['gate']['path'] and third[third.index('--review-sha256')+1]==m.sha(review)
 with pytest.raises(StopIteration):next(g)


def test_fixed_operator_source_inputs_are_actual_known_pins(tmp_path):
 f,p=make(tmp_path);p['compliance_assets_fragment']['sha256']='0'*64;f.write_text(json.dumps(p))
 with pytest.raises(ValueError,match='fixed_pin'):m.load_plan(f)
