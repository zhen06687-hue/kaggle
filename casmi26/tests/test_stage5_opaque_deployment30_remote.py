import copy
import hashlib
import importlib.util
from pathlib import Path
import pytest

P=Path(__file__).with_name('stage5_opaque_deployment30_remote.py')
if not P.exists():P=Path(__file__).resolve().parents[1]/'scripts/stage5_opaque_deployment30_remote.py'
spec=importlib.util.spec_from_file_location('deployment30_candidate',P);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def report():
 return {'status':'STAGE5_FULL_INFERENCE_COMPLETED','test_molecules':30,'actual_inference_molecules':30,'fallback_molecules':0,
  'all_current_test_molecules_inferred':True,'public_commit_shortcut_used':False,'model_scope':'5fold_ensemble','actual_cuda_scoring_verified':True,
  'submission_validation':{'molecules':30,'assertions_count':10,'all_passed':True,'assertions':{str(i):True for i in range(10)}},
  'execution_environment':{'python_target_executed':'3.13','system_cuda_torch_preserved':True,'torch_provider':'system_cuda','cuda_available':True},
  'bundle_verification':{'manifest_sha256':'a'*64},'actual_test_sha256':'b'*64,'submission_sha256':'c'*64,
  'production_loading':{'native_wrapper_fresh_learned_cache':True},
  'runtime_profiles':[{'actual_cuda':True,'actual_model_inference_this_call':True,'folds':list(range(5)),'queries':30}]}

def verify(d):return m.validate_report(d,manifest_sha='a'*64,subset_sha='b'*64,csv_sha='c'*64)

def test_actual30_fixture_scope_passes():assert verify(report()) is True

@pytest.mark.parametrize('key,value',[('actual_inference_molecules',400),('actual_inference_molecules',3),('test_molecules',400),
 ('fallback_molecules',1),('actual_cuda_scoring_verified',False),('all_current_test_molecules_inferred',False),
 ('public_commit_shortcut_used',True),('model_scope','production_single')])
def test_wrong_scope_rejected(key,value):
 d=report();d[key]=value
 with pytest.raises(ValueError):verify(d)

@pytest.mark.parametrize('key,value',[('molecules',400),('assertions_count',9),('all_passed',False)])
def test_unverified_format_rejected(key,value):
 d=report();d['submission_validation'][key]=value
 with pytest.raises(ValueError):verify(d)

def test_failed_individual_assertion_rejected():
 d=report();d['submission_validation']['assertions']['7']=False
 with pytest.raises(ValueError):verify(d)

@pytest.mark.parametrize('key,value',[('python_target_executed','3.12'),('torch_provider','cpu'),('cuda_available',False),('system_cuda_torch_preserved',False)])
def test_environment_evidence_required(key,value):
 d=report();d['execution_environment'][key]=value
 with pytest.raises(ValueError):verify(d)

@pytest.mark.parametrize('key,value',[('actual_cuda',False),('actual_model_inference_this_call',False),('folds',[0]),('queries',400)])
def test_real_allfive_fresh_cuda_profile_required(key,value):
 d=report();d['runtime_profiles'][0][key]=value
 with pytest.raises(ValueError):verify(d)

@pytest.mark.parametrize('change',['manifest','input','csv'])
def test_actual_byte_bindings_required(change):
 d=report()
 if change=='manifest':d['bundle_verification']['manifest_sha256']='d'*64
 elif change=='input':d['actual_test_sha256']='d'*64
 else:d['submission_sha256']='d'*64
 with pytest.raises(ValueError):verify(d)

def test_job_depends_on_newbuild_and_smoke_not_cancelled400():
 d=m.make_spec(m.NEW_MANIFEST_SHA)
 assert d['job_id']=='stage5-r8-opaque-deployment30-v1' and d['smoke_only'] is True
 assert [Path(x['exit_path']).name for x in d['deps']]==['stage5-r8-release-runtime-v4-build-dev.exit.json','stage5-r8-release-runtime-v4-bundle-smoke24.exit.json']
 assert d['gpu_lock']==str(m.S/'runtime/gpu.lock')
 assert '--run' in d['command'] and '--native-child' not in d['command']

def test_newproof_source_never_uses_original_hard400_validator():
 source=P.read_text()
 assert 'original.validate_result' not in source and 'expected_molecules=COUNT' in source
 assert source.index("need(sha(BUNDLE/'scripts/run_stage5_offline_guard.py')==GUARD_SHA")<source.index("original=load_module")
 assert "actual_400_assertions_passed=False" in source and "actual_new400_inference_executed=False" in source

def test_preserve_different_actual_evidence(tmp_path):
 p=tmp_path/'receipt.json';m.write_new(p,{'scope':30})
 with pytest.raises(FileExistsError):m.write_new(p,{'scope':400})
 assert m.read(p)=={'scope':30}

def test_supplied_retirement_exit_is_not_success():
 assert m.RETIRED_EXIT_SHA=='312b3318874e878e783318b5b4b8203b19108ddd21835360f13cf3b46dd4a86b'
 assert "d.get('status')=='CANCELLED' and d.get('exit_code')==143" in P.read_text()

def formula_results():return {str(i):{'status':'ok','diagnostics':{'model_statuses':['ok']*5}} for i in range(30)}

def test_allfive_real_formula_status_scope():
 result=m.formula_summary(formula_results())
 assert result['formula_failure_queries']==0 and result['formula_ensemble_successful_models_distribution']=={'5':30}
 assert result['formula_ensemble_status_counts_by_fold']=={str(i):{'ok':30} for i in range(5)}

@pytest.mark.parametrize('kind',['few','fail','one_cf_fail','missing_statuses'])
def test_missing_or_failed_formula_model_rejected(kind):
 d=formula_results()
 if kind=='few':d.pop('0')
 elif kind=='fail':d['0']['status']='failed'
 elif kind=='one_cf_fail':d['0']['diagnostics']['model_statuses'][4]='failed'
 else:d['0']['diagnostics'].pop('model_statuses')
 with pytest.raises(ValueError):m.formula_summary(d)

def test_original_science_numerics_and_original_security_files_untouched():
 root=Path('/workspace/private-autodl/stage5-operator/sealed-r8-control/casmi26')
 if not root.is_dir():pytest.skip('Private frozen source is not published with tests')
 assert hashlib.sha256((root/'scripts/run_stage5_offline_guard.py').read_bytes()).hexdigest()==m.GUARD_SHA
 assert hashlib.sha256((root/'src/utils/offline_guard.py').read_bytes()).hexdigest()==m.HELPER_SHA
