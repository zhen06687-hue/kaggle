"""Synthetic byte-bound report fixtures; no actual science or API claims."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
FILE=HERE/'render_stage5_deployment30_report_v1.py'
if not FILE.exists():FILE=HERE.parent/'scripts/render_stage5_deployment30_report_v1.py'
spec=importlib.util.spec_from_file_location('deployment30_renderer_tested',FILE);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
s=importlib.util.spec_from_file_location('deployment30_historical_science_fixture',HERE/'test_render_stage5_actual_report_v4.py');fixtures=importlib.util.module_from_spec(s);s.loader.exec_module(fixtures)
BASE=FILE.with_name('render_stage5_actual_report_v4.py')

def put(root,name,value):
 p=root/name;p.parent.mkdir(parents=True,exist_ok=True)
 p.write_bytes(value if isinstance(value,bytes) else (json.dumps(value,sort_keys=True,allow_nan=False)+'\n').encode())
 return {'path':name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'size_bytes':p.stat().st_size}

def get(p):return json.loads(p.read_bytes())

class Tests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(prefix='stage5-report-deployment30-synthetic-');self.root=Path(self.tmp.name).resolve();r=self.root;h=r/'historical_verified'
  fixtures.fixture(h)
  hs=get(h/'public_payload/source_commitments.json');hs.update(formal_manifest_sha256=m.OLD_FORMAL_SHA,collector_source_sha256=m.HISTORY_SHA,dataset_READY_in_return=False,return_closure_complete=False)
  put(h/'public_payload','source_commitments.json',hs)
  hr=get(h/'verified_return_receipt.json');hr.update(status='VERIFIED_SCIENCE_RETURN_DATASET_PENDING',return_closure_complete=False,dataset_return_closure_complete=False);put(h,'verified_return_receipt.json',hr)
  self.collector=r/'synthetic_collector.py';self.collector.write_text('# Synthetic inert collector bytes for SHA fixture only\n');self.cs=m.sha(self.collector)
  self.rows=[];self.paths={}
  def add(label,name,value):
   self.paths[label]=name;row=put(r,name,value);self.rows.append(row);return row
  report={'fixture':'synthetic 30 report only'}
  rr=add('deployment30_report','delivery/new30/report.json',report)
  proof={'actual_30_assertions_passed':True,'actual_400_assertions_passed':False,'actual_formula_queries':30,'formula_failure_queries':0,
   'formula_ensemble_successful_models_distribution':{'5':30},'formula_ensemble_status_counts_by_fold':{str(f):{'ok':30} for f in range(5)}}
  pr=add('deployment30_proof','delivery/new30/proof.json',proof)
  devr=add('development_manifest','delivery/dev-manifest.json',{'fixture':'synthetic new dev manifest only'})
  fm=add('formal_manifest','delivery/formal-manifest.json',{'release_stage':'formal','formal_release_evidence_verified':True,'candidate_count':4236694,'files':[{'path':f'synthetic_{i}'} for i in range(389)]})
  fp=add('formal_plan','delivery/formal-plan.json',{'phase_id':'stage5-r8-formal-close-v7-30'})
  cg=add('compliance','delivery/compliance.json',{'status':'STAGE5_COMPLIANCE_AUDITED',
   'subject_dev_manifest_sha256':devr['sha256'],'audit_script_sha256':fixtures.m.STOCK_GATE_SHA,
   'all_actual_bytes_sha256_checked_once':True,'no_direct_proprietary_nist_assets':True,
   'host_allowed_msg_exception_verified':True,'indirect_ce_label_nist_history_disclosed':True,
   'absolute_zero_indirect_nist_claim':False,'approved_forward_models':['iceberg','glacier'],
   'audited_assets':[{'path':f'synthetic_{i}'} for i in range(388)]})
  bridge={'status':'EXACT_OPAQUE_DELIVERY_DELTA_AND_ACTUAL_DEPLOYMENT30_VERIFIED','old400_subject_changed_or_relabelled':False,
   'new400_completion_claimed':False,'scientific_training_or_embedding_or_CV_repeated':False,
   'old_dev_manifest':{'sha256':m.OLD_DEV_SHA},'new_dev_manifest':{'sha256':devr['sha256']},
   'exact_metadata_only_delta':{'development_assets':385,'renamed_compressed_files':11,'changed_payload_files':1,
    'only_changed_payload':'membership_ancestry/manifest.json','numerical_runtime_source_model_and_catalogue_bytes_unchanged':True,
    'scientific_asset_bytes_roles_and_index_metadata_unchanged':True}}
  br=add('bridge','delivery/bridge.json',bridge)
  add('retired_duplicate400_exit','delivery/cancelled.json',{'job_id':'stage5-r8-release-runtime-v4-native400','status':'CANCELLED','exit_code':143})
  self.dataset={'dataset_ref':m.DATASET,'dataset_version':2,'expected_base_version':1,'private':True,'files':390,'total_bytes':20000000000,
   'formal_manifest_sha256':fm['sha256'],'server_file_sizes_verified':True,'server_leaf_SHA_claimed':False,'original_v1_inventory_failure_preserved':True,'delete_old_versions':False}
  self.new={'actual_molecules':30,'fallback_molecules':0,'actual_cuda_scoring_verified':True,'native_network_isolation_verified':True,
   'ten_assertions_passed':True,'system_cuda_torch_preserved':True,'historical_full400_is_separate_old_layout_evidence':True,
   'actual_new400_inference_executed':False,'python_target':'3.13','whole_wall_seconds':121.5,'bundle_manifest_sha256':devr['sha256'],
   'report_sha256':rr['sha256'],'native_proof_sha256':pr['sha256']}
  self.disclosure={'format':m.FORMAT+'-public-delivery','status':'ACTUAL_DATASET2_AND_DEPLOYMENT30_VERIFIED','archive_sha256':'a'*64,
   'formal_manifest_sha256':fm['sha256'],'formal_plan_sha256':fp['sha256'],'bridge_receipt_sha256':br['sha256'],'compliance_sha256':cg['sha256'],
   'original_v1_auto_extraction_failure_preserved':True,'model_or_inference_source_retraining_or_change_claimed':False,
   'new400_execution_claimed':False,'Kaggle_or_poweroff_success_claimed':False,'dataset':self.dataset,'new_deployment30':self.new,
   'historical_full400':{'actual_molecules':400,'formal_manifest_sha256':m.OLD_FORMAL_SHA,'collector_sha256':m.HISTORY_SHA,'new_layout_execution_claimed':False,'elapsed_seconds':3000.}}
  self.closure={'semantic_files':self.paths,'dataset':self.dataset,'new_deployment30':self.new}
  for name in m.PUBLIC-{'source_commitments.json','reports/stage5_delivery30_actual.json'}:put(r/'public_payload',name,(h/'public_payload'/name).read_bytes())
  self.sources=hs;self.sources['deployment30_delivery']=self.disclosure
  self.receipt={'format':m.FORMAT+'-verified-receipt','status':'VERIFIED_STAGE5_RETURN_READY_FOR_ROOT',
   **dict.fromkeys(('return_closure_complete','dataset_return_closure_complete','actual_reference_cohorts_recomputed','scientific_metrics_independently_recomputed'),True),
   'actual_new_deployment_molecules':30,'historical_native400_molecules':400,'new400_execution_claimed':False,'dataset_version':2,
   'historical_science_validator_sha256':m.HISTORY_SHA,'metrics_validator_sha256':m.METRICS_SHA,'private_bridge_published':False,
   'Kaggle_or_shutdown_success_claimed':False,'archive_sha256':'a'*64,'formal_manifest_sha256':fm['sha256'],'dataset':self.dataset}
  self.seal()
 def tearDown(self):self.tmp.cleanup()
 def seal(self):
  r=self.root;put(r,'delivery_closure.json',self.closure)
  rows=[{**x,'size_bytes':(r/x['path']).stat().st_size,'sha256':m.sha(r/x['path'])} for x in self.rows]
  rows.append({'path':'delivery_closure.json','size_bytes':(r/'delivery_closure.json').stat().st_size,'sha256':m.sha(r/'delivery_closure.json')})
  put(r,'return_manifest.json',{'format':m.FORMAT,'collector_source_sha256':self.cs,'files':rows,'dataset':self.dataset,'deployment30':self.new,
   'status':'STAGE5_RETURN_CLOSURE_COMPLETE','science_completion_verified':True,'return_closure_complete':True,'new400_execution_claimed':False})
  prows=[]
  self.sources['deployment30_delivery']=self.disclosure
  for name,v in [('source_commitments.json',self.sources),('reports/stage5_delivery30_actual.json',self.disclosure)]:put(r/'public_payload',name,v)
  for name in sorted(m.PUBLIC):prows.append({'path':name,'sha256':m.sha(r/'public_payload'/name),'size_bytes':(r/'public_payload'/name).stat().st_size})
  put(r/'public_payload','payload_manifest.json',{'format':'casmi26-stage5-public-projection-v1','contains_only_aggregate_metrics_and_anonymous_OOF':True,'files':prows})
  self.receipt.update(manifest_sha256=m.sha(r/'return_manifest.json'),public_files=prows)
  put(r,'verified_return_receipt.json',self.receipt)
 def load(self):return m.load_verified(self.root,collector_source=self.collector,collector_sha256=self.cs,base_source=BASE)
 def k(self):return {'dataset_ref':m.DATASET,'dataset_version':2,'dataset_base_version':1,'candidate_count':4236694,
  'formal_manifest_sha256':self.disclosure['formal_manifest_sha256'],'private':True,'enable_gpu':True,'enable_internet':False,
  'hidden_full_pipeline_required':True,'hidden400_execution_claimed':False,'ordinary_csv_upload_performed':False,'kernel_ref':m.KERNEL,'kernel_version':1,
  'kernel_status':'COMPLETE','actual_inference_molecules':3,'fallback_molecules':397,'assertions_count':10,'submission_ref':60000001,
  'submission_status':'COMPLETE','public_score':'0.25','whole_notebook_elapsed_seconds':330.,'projected_400_seconds':4000.}
 def render(self,k=None,p=None):return m.render(self.load(),as_of='2026-12-07T23:30:00Z',kaggle=k,power=p)
 def test_exact_fixture_and_distinct_30_400(self):
  v=self.render();self.assertEqual(len(v['leaderboard_rows']),14);self.assertIn('30／30',v['report']);self.assertIn('400／400',v['report']);self.assertIn('CANCELLED／143',v['report']);self.assertIn('v2（base v1）',v['report']);self.assertFalse(v['kaggle_actual_score_included'])
 def test_real_score_and_dataset2_ledger(self):
  x=self.render(self.k());self.assertEqual(len(x['leaderboard_rows']),15);self.assertEqual(x['leaderboard_rows'][-1]['lb_score'],.25);self.assertIn('Dataset_version=2',x['leaderboard_rows'][-1]['notes']);self.assertNotIn('Dataset_version=1',x['leaderboard_rows'][-1]['notes'])
 def test_public3_is_never_reported_full400(self):
  t=self.render(self.k())['report'];self.assertIn('仅 3 题真实 GPU 推理',t);self.assertIn('不是新的完整 400 题评测',t);self.assertIn('全部真实测试 ID',t)
 def test_pending_ref_without_invented_score(self):
  k=self.k();k.update(submission_status='PENDING',public_score=None);x=self.render(k);self.assertFalse(x['kaggle_actual_score_included']);self.assertEqual(len(x['leaderboard_rows']),14);self.assertIn('60000001',x['report'])
 def test_pending_submission_must_have_actual_positive_new_identity(self):
  k=self.k();k.update(submission_status='PENDING',public_score=None,submission_ref='synthetic untrusted text')
  with self.assertRaises(m.Rejected):self.render(k)
 def test_current_summary_does_not_promote_arbitrary_input_fields(self):
  k=self.k();k['sensitive_unrecognized_field']='synthetic sensitive marker only';x=self.render(k)
  self.assertNotIn('sensitive_unrecognized_field',x['current']['kaggle']);self.assertNotIn('synthetic sensitive marker',x['report'])
 def test_pending_score_and_old_submission_rejected(self):
  for delta in ({'submission_status':'PENDING'},{'submission_ref':59483535},{'dataset_version':1},{'dataset_base_version':2},{'hidden400_execution_claimed':True},{'actual_inference_molecules':400},{'formal_manifest_sha256':m.OLD_FORMAL_SHA},{'public_score':'NaN'}):
   with self.subTest(delta=delta):
    k=self.k();k.update(delta)
    with self.assertRaises(m.Rejected):self.render(k)
 def test_naive_date_rejected(self):
  with self.assertRaises(m.Rejected):m.render(self.load(),as_of='2026-12-08T08:00:00')
 def test_Shanghai_date_from_explicit_time(self):self.assertEqual(self.render()['leaderboard_rows'][0]['timestamp'],'2026-12-08')
 def test_new400_claim_rejected(self):
  self.receipt['new400_execution_claimed']=True;self.seal()
  with self.assertRaises(m.Rejected):self.load()
 def test_historical400_cannot_be_relabelled(self):
  self.disclosure['historical_full400']['new_layout_execution_claimed']=True;self.seal()
  with self.assertRaises(m.Rejected):self.load()
 def test_Dataset1_ready_is_not_newversion2(self):
  self.dataset['dataset_version']=1;self.seal()
  with self.assertRaises(m.Rejected):self.load()
 def test_server_SHA_not_claimed(self):
  self.dataset['server_leaf_SHA_claimed']=True;self.seal()
  with self.assertRaises(m.Rejected):self.load()
 def test_30_timing_must_be_actual_positive(self):
  for val in (None,0,-1,True):
   with self.subTest(value=val):
    self.new['whole_wall_seconds']=val;self.seal()
    with self.assertRaises(m.Rejected):self.load()
 def test_same_metrics_and_cohorts_not_replaced(self):
  p=self.root/'public_payload/reports/stage5_metrics_actual.json';d=get(p);d['methods']['fixed_prior']['expanded']['recall_at_1']=.77;put(self.root/'public_payload','reports/stage5_metrics_actual.json',d);self.seal()
  with self.assertRaises(m.Rejected):self.load()
 def test_payload_tamper_fails_before_render(self):
  (self.root/'public_payload/anonymous_oof.csv').write_text('changed fixture')
  with self.assertRaises(ValueError):self.load()
 def test_bridge_model_change_rejected(self):
  p=self.root/self.paths['bridge'];d=get(p);d['exact_metadata_only_delta']['numerical_runtime_source_model_and_catalogue_bytes_unchanged']=False;put(self.root,self.paths['bridge'],d);self.disclosure['bridge_receipt_sha256']=m.sha(p);self.seal()
  with self.assertRaises(m.Rejected):self.load()
 def test_cancel143_not_relabelled_success(self):
  put(self.root,self.paths['retired_duplicate400_exit'],{'job_id':'stage5-r8-release-runtime-v4-native400','status':'SUCCEEDED','exit_code':0});self.seal()
  with self.assertRaises(m.Rejected):self.load()
 def test_stock_gate_must_preserve_source_license_disclosures(self):
  p=self.root/self.paths['compliance'];d=get(p);d['absolute_zero_indirect_nist_claim']=True;put(self.root,self.paths['compliance'],d);self.disclosure['compliance_sha256']=m.sha(p);self.seal()
  with self.assertRaises(m.Rejected):self.load()
 def test_formula_missing_fold_rejected(self):
  p=self.root/self.paths['deployment30_proof'];d=get(p);d['formula_ensemble_status_counts_by_fold']['4']={'ok':29,'error':1};put(self.root,self.paths['deployment30_proof'],d);self.new['native_proof_sha256']=m.sha(p);self.seal()
  with self.assertRaises(m.Rejected):self.load()
 def test_wrong_collector_bytes_rejected(self):
  self.collector.write_text('different source')
  with self.assertRaises(m.Rejected):self.load()
 def test_historical_Dataset_pending_is_preserved(self):
  self.sources['dataset_READY_in_return']=True;self.seal()
  with self.assertRaises(m.Rejected):self.load()
 def test_power_attempt_is_not_billing_proof(self):
  p={'status':'AUTODL_SHUTDOWN_COMMAND_ATTEMPT_RECORDED','command':'/usr/bin/shutdown -h now','shutdown_command_attempted':True,
   'shutdown_acknowledged':False,'guest_connection_unreachable':True,'platform_power_state_verified':False,'billing_stopped_verified':False}
  t=self.render(p=p)['report'];self.assertIn('无独立证明',t);self.assertIn('网关 404 不视为停费证据',t)
  p['billing_stopped_verified']=True
  with self.assertRaises(m.Rejected):self.render(p=p)

if __name__=='__main__':unittest.main()
