"""Small deployment-metadata fixtures, never CUDA/CV completion evidence."""
import importlib.util
import json
from pathlib import Path
import pytest

P=Path(__file__).resolve().parents[1]/'scripts/prepare_stage5_release_r8_remote.py'
s=importlib.util.spec_from_file_location('r8_release',P);h=importlib.util.module_from_spec(s);s.loader.exec_module(h)

def write(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,sort_keys=True)+'\n');return p

@pytest.fixture
def sample(tmp_path,monkeypatch):
 source=tmp_path/'source';source.mkdir()
 wrapper=source/'src/models/forward_sim_wrapper.py';wrapper.parent.mkdir(parents=True)
 wrapper.write_text('ICEBERG_ROOT_POLICY = "'+h.R8_POLICY+'"\n')
 monkeypatch.setattr(h,'R8_NEW_WRAPPER',h.sha(wrapper))
 originals=[{'path':'original/'+str(i)+'.json','fixture':i} for i in range(21)]
 original=write(tmp_path/'original_fragment.json',{'assets':originals})
 monkeypatch.setattr(h,'R8_ORIGINAL_FRAGMENT_SHA',h.sha(original))
 old=tmp_path/'old.py';old.write_text('historical wrapper')
 code=tmp_path/'probe.py';code.write_text('actual probe source fixture')
 gen=tmp_path/'generator.py';gen.write_text('actual compatibility generator fixture')
 monkeypatch.setattr(h,'R8_OLD_WRAPPER',h.sha(old));monkeypatch.setattr(h,'R8_PROBE_CODE_SHA',h.sha(code));monkeypatch.setattr(h,'R8_COMPAT_CODE_SHA',h.sha(gen))
 r7=write(tmp_path/'r7.json',{'source':'r7'});r8=write(tmp_path/'r8.json',{'source':'r8'})
 monkeypatch.setattr(h,'R8_R7_INVENTORY_SHA',h.sha(r7));monkeypatch.setattr(h,'R8_INVENTORY_SHA',h.sha(r8))
 exitpath=write(tmp_path/'exit.json',{'status':'SUCCEEDED','exit_code':0,'child_returncode':0})
 fp={'iceberg':'i'*64,'glacier':'g'*64}
 probe={'format':'casmi26-stage5-forward-root-admissibility-probe-v1','status':'ACTUAL_CUDA_FORWARD_ROOT_GUARD_COMPATIBILITY_VERIFIED',
  'actual_cuda':True,'torch_snapshot_preserved':True,'source_delta_scope_validated':True,'probe_source_sha256':h.R8_PROBE_CODE_SHA,
  'old_wrapper_sha256':h.R8_OLD_WRAPPER,'new_wrapper_sha256':h.R8_NEW_WRAPPER,'full_CV_or_400_or_Kaggle_completed':False,
  'old_contexts_recomputed_or_relabelled_here':False,'valid_cuda_comparison':{'requests':6,'all_close':True,'raw_smiles_unchanged':True,'numeric_cache_used':False},
  'model_fingerprints':{'old':fp,'new':fp},'unchanged_source_files':{},'checkpoint_sha256':{},
  'unsupported_root':{'source':'public_MSG4M_not_CASMI','new_iceberg_available':False,'new_reason':'iceberg_empty_author_root','new_glacier_available':True},
  'backend_error_boundary':{'explicitly_injected_after_numerical_probe':True,'valid_request_error_propagated_unchanged':True,'numeric_inference_error_suppressed':False}}
 pp=write(tmp_path/'probe.json',probe);monkeypatch.setattr(h,'R8_PROBE_SHA',h.sha(pp))
 compat={'format':'stage5-r8-wrapper-compatibility-actual-v1','scope':{'full_CV_or_native400_or_Kaggle_success_claimed':False,'training_or_indices_rebuilt':False,'boundary':'injected test'},
  **{k:True for k in ('actual_probe_completed','supported_numeric_path_unchanged','empty_author_root_is_unavailable','genuine_backend_errors_propagate','binding_omits_wrapper_sha256_disclosed')},
  'old_contexts_executed_under_new_wrapper':False,'old_wrapper_sha256':h.R8_OLD_WRAPPER,'new_wrapper_sha256':h.R8_NEW_WRAPPER,
  'source_r7_inventory_sha256':h.R8_R7_INVENTORY_SHA,'source_r8_inventory_sha256':h.R8_INVENTORY_SHA,
  'actual_probe':{'sha256':h.R8_PROBE_SHA},'compatibility_generator':{'sha256':h.R8_COMPAT_CODE_SHA},
  'actual_probe_job_exit':{'path':str(exitpath),'sha256':h.sha(exitpath)},'unchanged_source_files':{},'checkpoint_sha256':{}}
 cp=write(tmp_path/'compat.json',compat);monkeypatch.setattr(h,'R8_COMPAT_SHA',h.sha(cp))
 recovery={'original_evidence_fragment':h.evidence(original),'source_r7_inventory':h.evidence(r7),'source_inventory':h.evidence(r8)}
 rows=list(originals)
 for name,path in [('compatibility_receipt',cp),('actual_probe',pp),('old_wrapper_snapshot',old),('actual_probe_code',code),('compatibility_generator',gen)]:
  desc={**h.evidence(path),'bundle_path':'proofs/'+path.name};recovery[name]=desc
  rows.append({'source':str(path),'path':desc['bundle_path'],'role':'proof','sha256':desc['sha256'],'size_bytes':desc['size_bytes']})
 fragment=write(tmp_path/'fragment.json',{'assets':rows,'stage5_r8_recovery':recovery})
 forward=write(tmp_path/'forward.json',{'models':{},'fixture_historical':True})
 prepared={'forward':{'fingerprints':fp,'prepared_configuration':{'sha256':h.sha(forward)}}}
 preparedpath=write(tmp_path/'prepared.json',prepared)
 return dict(source=source,forward_path=forward,prepared_path=preparedpath,fragment_path=fragment,prepared=prepared,
  recovery=recovery,original=original,probe=pp,compat=cp,exitpath=exitpath)

def call(sample):return h.r8_portable_metadata(**{k:sample[k] for k in ('source','forward_path','prepared_path','fragment_path','prepared')})

def test_adds_truthful_actual_metadata_without_mutating_historical_bytes(sample):
 before={k:sample[k].read_bytes() for k in ('forward_path','prepared_path','original','probe','compat')}
 out=call(sample)
 assert out['input_admissibility']['wrapper_sha256']==h.R8_NEW_WRAPPER
 assert out['input_admissibility']['valid_request_smiles_or_numeric_model_changed'] is False
 assert out['deployment_wrapper_provenance']['numeric_fingerprint_omits_wrapper_sha256'] is True
 assert out['deployment_wrapper_provenance']['compatibility_scope']==json.loads(sample['compat'].read_text())['scope']
 assert all(sample[k].read_bytes()==b for k,b in before.items())

@pytest.mark.parametrize('kind',['missing_proof','changed_original_prefix','duplicate_proof','wrong_wrapper','changed_descriptor','wrong_fingerprint','exit_failed','missing_actual_proof'])
def test_blocks_bad_measured_or_actual_evidence(sample,kind):
 path=sample['fragment_path'];doc=json.loads(path.read_text())
 if kind=='missing_proof':doc['assets']=doc['assets'][:-1];write(path,doc)
 elif kind=='changed_original_prefix':doc['assets'][0]={'fixture':'changed'};write(path,doc)
 elif kind=='duplicate_proof':doc['assets'].append(doc['assets'][-1]);write(path,doc)
 elif kind=='wrong_wrapper':(sample['source']/'src/models/forward_sim_wrapper.py').write_text('different')
 elif kind=='changed_descriptor':sample['forward_path'].write_text('{}')
 elif kind=='wrong_fingerprint':sample['prepared']['forward']['fingerprints']={'iceberg':'different'}
 elif kind=='exit_failed':write(sample['exitpath'],{'status':'FAILED','exit_code':1,'child_returncode':1})
 elif kind=='missing_actual_proof':sample['probe'].unlink()
 with pytest.raises((ValueError,h.Blocked)):call(sample)

def test_real_control_side_proof_bytes_are_exact_and_scope_is_structured():
 import os
 actual_root=os.getenv('CASMI26_R8_ACTUAL_SMALL_RETURN_ROOT')
 if not actual_root:pytest.skip('opt-in actual small receipts were not provided')
 root=Path(actual_root)
 cp=root/'r8_compat_adoption_prepare_actual_return_r1/stage5/provenance/r8-wrapper-recovery/compatibility_actual.json'
 pp=root/'r8_gpu_probe_actual_return_r1/stage5/preflight/forward-root-guard-probe-v1/actual.json'
 if not cp.exists() or not pp.exists():pytest.skip('actual proof return unavailable')
 assert h.sha(cp)==h.R8_COMPAT_SHA and h.sha(pp)==h.R8_PROBE_SHA
 d=h.read(cp);assert isinstance(d['scope'],dict)
 assert d['scope']['full_CV_or_native400_or_Kaggle_success_claimed'] is False
 assert h.sha(root/'write_r8_compatibility_actual_v1.py')==h.R8_COMPAT_CODE_SHA
 assert h.sha(root/'probe_stage5_root_guard_gpu_v1.py')==h.R8_PROBE_CODE_SHA
 assert h.sha(root/'prepare_stage5_release_remote.py')=='b31beeeafa6973e5a012b4c74f41d9c0fa805ae3b6e02e0a34b4ea951a26367b'

@pytest.mark.parametrize('kind',['scope_type','old_context_relabel','full_run_claim','swallowed_backend','fake_cuda','numeric_cache','new_fingerprint'])
def test_structural_semantic_claims_fail_closed(sample,monkeypatch,kind):
 target=sample['compat'] if kind in {'scope_type','old_context_relabel','full_run_claim'} else sample['probe']
 d=h.read(target)
 if kind=='scope_type':d['scope']='flattened scope is forbidden'
 elif kind=='old_context_relabel':d['old_contexts_executed_under_new_wrapper']=True
 elif kind=='full_run_claim':d['scope']['full_CV_or_native400_or_Kaggle_success_claimed']=True
 elif kind=='swallowed_backend':d['backend_error_boundary']['numeric_inference_error_suppressed']=True
 elif kind=='fake_cuda':d['actual_cuda']=False
 elif kind=='numeric_cache':d['valid_cuda_comparison']['numeric_cache_used']=True
 elif kind=='new_fingerprint':d['model_fingerprints']['new']={'different':'fingerprint'}
 write(target,d)
 # Rebind fixture bytes so the failing check concerns actual semantic claims,
 # rather than being masked by the independent immutable-byte check.
 fragment=h.read(sample['fragment_path']);rec=fragment['stage5_r8_recovery']
 if target==sample['probe']:
  digest=h.sha(target);monkeypatch.setattr(h,'R8_PROBE_SHA',digest)
  cd=h.read(sample['compat']);cd['actual_probe']['sha256']=digest;write(sample['compat'],cd)
  desc=rec['actual_probe'];desc.update(sha256=digest,size_bytes=target.stat().st_size)
  for row in fragment['assets']:
   if row['path']==desc['bundle_path']:row.update(sha256=digest,size_bytes=target.stat().st_size)
 digest=h.sha(sample['compat']);monkeypatch.setattr(h,'R8_COMPAT_SHA',digest)
 desc=rec['compatibility_receipt'];desc.update(sha256=digest,size_bytes=sample['compat'].stat().st_size)
 for row in fragment['assets']:
  if row['path']==desc['bundle_path']:row.update(sha256=digest,size_bytes=sample['compat'].stat().st_size)
 write(sample['fragment_path'],fragment)
 with pytest.raises(ValueError):call(sample)

def test_expanded_generator_output_is_accepted_by_new_portable_helper(tmp_path,monkeypatch):
 # Reuse the independent 347-member fixture producer. The fixture wrapper must
 # declare the real policy literal; all fixture inventories/receipts bind its
 # actual bytes dynamically. This is an interface check, never real CUDA data.
 from unittest.mock import patch
 ts=importlib.util.spec_from_file_location('r8_evidence_contract_fixture',Path(__file__).with_name('test_prepare_stage5_r8_expanded_evidence.py'))
 tm=importlib.util.module_from_spec(ts);ts.loader.exec_module(tm)
 case=tm.EvidenceTests('test_actual_input_fixture_preserves_original_prefix_and_26_rows')
 original_write=Path.write_text
 def fixture_write(path,body,*args,**kwargs):
  if body=='# new guarded wrapper fixture\n':body+='ICEBERG_ROOT_POLICY = "'+h.R8_POLICY+'"\n'
  return original_write(path,body,*args,**kwargs)
 try:
  with patch.object(Path,'write_text',fixture_write):case.setUp()
  fragment,context,inventory,receipt=tm.m.prepare(case.args)
  case.args.output_fragment.write_bytes(tm.m.json_bytes(fragment))
  for key,oldkey in {'R8_OLD_WRAPPER':'old_wrapper','R8_NEW_WRAPPER':'new_wrapper',
   'R8_COMPAT_SHA':'compatibility','R8_PROBE_SHA':'probe','R8_PROBE_CODE_SHA':'probe_code',
   'R8_COMPAT_CODE_SHA':'compat_generator','R8_R7_INVENTORY_SHA':'r7_inventory',
   'R8_INVENTORY_SHA':'r8_inventory','R8_ORIGINAL_FRAGMENT_SHA':'original_fragment'}.items():
   monkeypatch.setattr(h,key,case.pins[oldkey])
  forward=write(case.root/'forward.json',{'original_prepared_descriptor_unchanged':True})
  prepared={'forward':{'prepared_configuration':{'sha256':h.sha(forward)},
   'fingerprints':case.probe_doc['model_fingerprints']['old']}}
  preparedpath=write(case.root/'prepared.json',prepared)
  out=h.r8_portable_metadata(case.project,forward,preparedpath,case.args.output_fragment,prepared)
  assert out['deployment_wrapper_provenance']['compatibility_scope']==case.compat_doc['scope']
  assert len(fragment['assets'])==26
  assert context['stage5_r8_recovery']==fragment['stage5_r8_recovery']
  assert len(out['deployment_wrapper_provenance']['proofs'])==5
 finally:case.doCleanups()
