"""Small synthetic schema fixtures; these tests never claim actual science."""
import copy
from pathlib import Path
import hashlib
import importlib.util
import json
import tempfile
import unittest

FILE=Path(__file__).resolve().parents[1]/'scripts/render_stage5_actual_report_v4.py'
spec=importlib.util.spec_from_file_location('stage5_renderer_under_test',FILE);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def put(root,name,d):
 p=root/name;p.parent.mkdir(parents=True,exist_ok=True)
 p.write_bytes(d if isinstance(d,bytes) else (json.dumps(d,sort_keys=True)+'\n').encode())
 return {'path':name,'size_bytes':p.stat().st_size,'sha256':m.sha(p)}

def fixture(root):
 vals={name:(.1,.11,.12)[i%3] for i,name in enumerate(m.METHODS)}
 methods={}
 for name,v in vals.items():
  met={'mrr_at_25':v,'recall_at_1':.05,'recall_at_25':.2}
  methods[name]={'expanded':{'molecules':1250,**met},'np':{'molecules':250,'scored_query_views':750,
    'weights':dict(zip(m.VIEWS,(.17,.5,.33))),'weights_origin':'user_hypothesis_not_verified_hidden_distribution',
    'views':{view:{'molecules':250,**met} for view in m.VIEWS},'realistic_np_mrr_at_25':v}}
 classes={view:{'beats_all_single_channels':vals['lgbm_lib_guard']>max(vals[c] for c in m.METHODS[:5])} for view in m.VIEWS}
 mx={'format':'casmi26-stage5-returned-metrics-validation-v1','status':'ACTUAL_PUBLIC_OOF_AGGREGATES_VERIFIED','validated':True,
  'population':{'molecules':1250,'natural_product_molecules':250,'query_views':2000,'rows':28000,'methods':list(m.METHODS)},
  'methods':methods,'all_missing_truth_and_empty_pool_rows_retained_as_zero':True,
  'anonymous_csv_contains_no_original_query_id_smiles_or_ground_truth_columns':True,
  'scientific_limitations':dict.fromkeys(('strict_nested','unbiased_estimate_claimed','five_fold_ensemble_used_in_cv',
   'validation_labels_used_for_ranker_fit','guard_thresholds_validation_tuned','feature_receipts_verified_here'),False),
  'quality_targets':{'np2_cosine_over_020':False,'np2_fingerprint_over_012':False,'per_np_class':classes,
   'all_three_np_classes_beat_all_single_channels':False},
  'top30_validation':{'per_fold_top30_shape_and_order_verified':True,'global_top30_gain_bounds_verified':True,
   'global_top30':[{'feature':m.FEATURES[i],'gain':float(100-i),'split':50-i} for i in range(30)]},
  'paired_feature_removal_ablations':{name:{'views':{view:{'molecules':1250 if view=='EXPANDED' else 250,
   'mean_paired_rr_delta_full_minus_removed':-.01,'improved':0,'declined':1250 if view=='EXPANDED' else 250,'tied':0}
    for view in ('EXPANDED',*m.VIEWS)}} for name in ('lgbm_without_forward','lgbm_without_pubchem')},
  'actual_cv_report_sha256':'c'*64}
 cohorts={}
 for name in m.COHORTS:
  cohorts[name]={'NP':{}}
  for part,n in (('seen_reference',236),('unseen_reference',14)):
   cohorts[name]['NP'][part]={'molecules':n,'small_sample':0<n<50,'empty_cohort':n==0,
    'methods':{method:{'user_weighted_np_mrr_at_25':.1 if n else None} for method in (m.PRIMARY,'lgbm_lib_guard','lgbm_without_forward')}}
 cx={'status':'ACTUAL_REFERENCE_COHORTS_DERIVED','validated':True,'population':{'NP':250},'cohorts':cohorts,
  'reference_membership_is_exact_historical_checkpoint_exposure':False,'query_or_structure_identifiers_published':False,
  'cohort_flags_added_to_features_or_fit':False,'cv_report_sha256':'c'*64}
 pub=root/'public_payload';r=put(pub,'anonymous_oof.csv',b'synthetic anonymous OOF fixture only\n');mx['anonymous_oof_sha256']=r['sha256'];cx['anonymous_oof_sha256']=r['sha256']
 native={'status':'STAGE5_FULL_INFERENCE_COMPLETED','test_molecules':400,'actual_inference_molecules':400,'fallback_molecules':0,
  'all_current_test_molecules_inferred':True,'public_commit_shortcut_used':False,'actual_cuda_scoring_verified':True,
  'elapsed_seconds':3000.,'submission_validation':{'all_passed':True,'assertions_count':10,'assertions':dict.fromkeys(map(str,range(10)),True)},
  'execution_environment':{'python_target_executed':'3.13','system_cuda_torch_preserved':True}}
 rows=[put(root,m.NATIVE+'stage5_offline_inference_report.json',native)]
 proof={'status':'STAGE5_ACTUAL_400_NATIVE_OFFLINE_INFERENCE_VERIFIED','actual_400_assertions_passed':True,'child_exit_code':0,
  'native_network_isolation_verified':True,'fresh_learned_scores_executed_on_actual_cuda':True,'inference_report_sha256':rows[0]['sha256'],'chemistry_execution_validation':{'validated':True,
  'requested_workers':20,'actual_initialized_worker_count':20,'start_method':'spawn','tasks_submitted':800,
  'tasks_completed':800,'failures':0,'all_worker_mmaps_readonly':True}}
 rows.append(put(root,m.NATIVE+'native400_actual_proof.json',proof))
 probe={'status':'STAGE5_FULL400_REPLAY_COMPLETED','actual_molecules':400,'actual_native_ip_isolation_verified':True,
  'actual_spawn_inheritance_verified':True,'native_guard_proof_sha256':rows[-1]['sha256']}
 rows.append(put(root,m.NATIVE+'probe_receipt.json',probe))
 frow=put(root,'private/stage5/release/formal/stage5_bundle_manifest.json',{'release_stage':'formal','formal_release_evidence_verified':True,'candidate_count':4236694});rows.append(frow)
 license_receipt=put(root,'private/stage5/provenance/LICENSE-installation-actual.json',{'status':'synthetic_fixture_only','size_bytes':1085,'sha256':m.LICENSE_SHA})
 rows.append(license_receipt)
 rows.append(put(root,'derived/source_commitments.json',{'plans':{m.EVAL:{},m.RUNTIME:{},m.FORMAL:{'sha256':m.FORMAL_PLAN_SHA}},'actual_job_success_closure':{m.RUNTIME+'-'+step:{} for step in ('build-dev','bundle-smoke24','native400')}|{m.FORMAL+'-'+step:{} for step in ('machine-gate','formal-bundle')}}))
 rows.append(put(root,'derived/formal_metadata_recovery_actual.json',{'status':'synthetic_fixture_only'}))
 rows.append(put(root,'derived/cf_guarded_reference_typing_actual.json',{'status':'synthetic_fixture_only'}))
 rows.append(put(root,'derived/final_lineage_preflight_actual.json',{'status':'synthetic_fixture_only'}))
 preflight_receipt=put(root,'private/synthetic/preflight_actual_receipt.json',{'fixture':'synthetic_preflight_receipt_only'})
 preflight_exit=put(root,'private/synthetic/preflight_exit.json',{'fixture':'synthetic_preflight_exit_only'})
 rows.extend((preflight_receipt,preflight_exit))
 # Test-only in-memory proof pins; no production source or actual evidence is changed.
 m.FULL_PREFLIGHT_RECEIPT_SHA=preflight_receipt['sha256'];m.FULL_PREFLIGHT_EXIT_SHA=preflight_exit['sha256']
 original={'format':'casmi26-stage5-small-return-v5','files':rows,'formal_bundle':{'formal_manifest_archive_path':frow['path'],'formal_manifest_sha256':frow['sha256']}}
 put(root,'return_manifest.json',original)
 sources={'private_archive_sha256':'a'*64,'private_manifest_sha256':m.sha(root/'return_manifest.json'),
  'metrics_validator_source_sha256':m.METRICS_SHA,'actual_rows_verified':28000,'dataset_READY_in_return':True,
  'return_closure_complete':True,'private_bridge_or_original_key_published':False,'original_query_IDs_or_SMILES_published':False,
  'formal_manifest_sha256':frow['sha256'],
  'formal_recovery_disclosure':{'historical_failed_formal_job':m.HISTORICAL_FORMAL_FAILURE,
   'historical_formal_failure_status':'FAILED','historical_formal_failure_exit_code':78,
   'historical_formal_failure_child_returncode':78,'historical_formal_failure_is_success_dependency':False,
   'metadata_lineage_registration_only':True,'original_measured_development_asset_count':385,
   'measured_development_assets_unchanged':True,'numeric_model_runtime_CV_or_native400_rerun':False,
   'additional_lineage_registration_count':3,'historical_failed_formal_jobs':list(m.HISTORICAL_FORMAL_FAILURES),
   'historical_formal_failure_exit_codes':[78,78],'historical_formal_failure_child_codes':[78,78],
   'all_historical_formal_failures_outside_success_closure':True},
  'cf_guarded_reference_typing_disclosure':{'corrected_folds':5,'original_guard_count_per_fold':155,
   'code_guards_preserved_per_fold':137,'exact_auxiliary_guarded_reference_evidence_per_fold':18,
   'role_scope':'original_CF_producer_guard_roles_not_claim_notebooks_nonexecutable',
   'original_data_and_model_parents_preserved':True,'all_guard_SHA_preserved':True,
   'training_CV_or_native400_rerun':False,'preparation_is_full_gate_proof':False},
  'full_lineage_preflight_disclosure':{'actual_checked_assets':388,'actual_child_exit_codes':[0,0,0],
   'actual_all_asset_bytes_checked':True,'stock_gate_sha256':m.STOCK_GATE_SHA,
   'preflight_receipt_sha256':m.FULL_PREFLIGHT_RECEIPT_SHA,'preflight_exit_sha256':m.FULL_PREFLIGHT_EXIT_SHA,
   'unlisted_numba_cache_files_preserved':12,'unlisted_numba_cache_bytes_preserved':534849,
   'listed_385_assets_unchanged':True,'files_deleted':False,'model_or_scientific_results_changed':False},
  'deployment_recovery_disclosure':{'historical_failed_runtime_job':m.HISTORICAL_RUNTIME_FAILURE,
   'historical_runtime_failure_status':'FAILED','historical_runtime_failure_exit_code':1,
   'historical_runtime_failure_child_returncode':1,'historical_runtime_failure_is_success_dependency':False,
   'original_347_source_inventory_unchanged':True,'numeric_or_model_bytes_changed':False,
   'supplemental_notice_added':True,'license_supplement':{'relative_notice':'LICENSE','size_bytes':1085,
   'sha256':m.LICENSE_SHA,'actual_installation_receipt_sha256':license_receipt['sha256']}},
  'recovery_disclosure':{'historical_context_folds':[0,1,2,3],'actually_restored_fold':4,
   'historical_contexts_relabelled_as_R8_execution':False,'historical_failed_job_is_success_dependency':False,
   'original_score_binding_omits_wrapper_sha256':True,
   'historical_forward_wrapper_sha256':'c3881ed8bc8fda9882e2822a6763a3084fe43b49c2ecbfaa9875b36aeda96037',
   'new_forward_wrapper_sha256':'79680a4dade1aaa963c59ab472c06dc7ec16d0aa57ab3d8b24539ca38b6414c1'}}
 prows=[r,put(pub,'reports/stage5_metrics_actual.json',mx),put(pub,'reports/stage5_reference_cohorts_actual.json',cx),put(pub,'source_commitments.json',sources)]
 put(pub,'payload_manifest.json',{'format':'casmi26-stage5-public-projection-v1','files':prows,'contains_only_aggregate_metrics_and_anonymous_OOF':True})
 receipt={'status':'VERIFIED_STAGE5_RETURN_READY_FOR_ROOT','manifest_sha256':m.sha(root/'return_manifest.json'),'archive_sha256':'a'*64,
  'public_files':prows,**dict.fromkeys(('return_closure_complete','dataset_return_closure_complete','actual_reference_cohorts_recomputed',
   'scientific_metrics_independently_recomputed','actual_small_science_closure_reconciled','R8_historical_failure_and_actual_recovery_reconciled','deployment_license_recovery_reconciled','formal_metadata_recovery_reconciled','cf_guarded_reference_typing_reconciled','full_lineage_preflight_reconciled'),True)}
 put(root,'verified_return_receipt.json',receipt)
 return mx,cx

class Tests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(prefix='stage5-report-render-synthetic-');self.root=Path(self.tmp.name)
  self.proof_pins=(m.FULL_PREFLIGHT_RECEIPT_SHA,m.FULL_PREFLIGHT_EXIT_SHA)
  self.mx,self.cx=fixture(self.root)
 def tearDown(self):
  self.tmp.cleanup();m.FULL_PREFLIGHT_RECEIPT_SHA,m.FULL_PREFLIGHT_EXIT_SHA=self.proof_pins
 def verified(self):return m.load_verified(self.root)
 def rendered(self,k=None):return m.render(self.verified(),as_of='2026-12-07T22:10:00Z',kaggle=k)
 def kaggle(self):return {'dataset_ref':m.DATASET,'dataset_version':1,'candidate_count':4236694,
  'formal_manifest_sha256':self.verified()['commitments']['formal_manifest_sha256'],'private':True,'enable_gpu':True,
  'enable_internet':False,'hidden_full_pipeline_required':True,'hidden400_execution_claimed':False,
  'ordinary_csv_upload_performed':False,'kernel_ref':m.KERNEL,'kernel_version':1,'kernel_status':'COMPLETE',
  'actual_inference_molecules':3,'fallback_molecules':397,'assertions_count':10,'submission_ref':60000001,
  'submission_status':'COMPLETE','public_score':'0.21','whole_notebook_elapsed_seconds':330.,'projected_400_seconds':4000.}
 def test_complete_science_pending_Kaggle(self):
  x=self.rendered();self.assertEqual(len(x['leaderboard_rows']),14);self.assertFalse(x['kaggle_actual_score_included'])
  self.assertIn('尚无已核验',x['report']);self.assertIn('负差值如实保留',x['report']);self.assertIn('未达标',x['report'])
 def test_three_class_columns_are_empty(self):
  for row in self.rendered()['leaderboard_rows']:
   self.assertTrue(all(row[k] is None for k in ('val_mrr25_class1','val_mrr25_class2','val_mrr25_class3','lb_score')))
 def test_timezone_from_explicit_input(self):self.assertEqual(self.rendered()['leaderboard_rows'][0]['timestamp'],'2026-12-08')
 def test_naive_timestamp_rejected(self):
  with self.assertRaises(m.Rejected):m.render(self.verified(),as_of='2026-12-07T22:10:00')
 def test_real_new_Kaggle_score_only(self):
  x=self.rendered(self.kaggle());self.assertEqual(len(x['leaderboard_rows']),15);self.assertEqual(x['leaderboard_rows'][-1]['lb_score'],.21)
  self.assertIn('3 个真实 GPU 推理分子＋397',x['report']);self.assertIn('仅为外推',x['report'])
 def test_old_Stage4_submission_rejected(self):
  k=self.kaggle();k['submission_ref']=59483535
  with self.assertRaises(m.Rejected):self.rendered(k)
 def test_pending_score_not_claimed(self):
  k=self.kaggle();k.update(submission_status='PENDING',public_score=None)
  self.assertFalse(self.rendered(k)['kaggle_actual_score_included'])
 def test_pending_with_score_rejected(self):
  k=self.kaggle();k['submission_status']='PENDING'
  with self.assertRaises(m.Rejected):self.rendered(k)
 def test_error_with_score_rejected(self):
  k=self.kaggle();k['submission_status']='ERROR'
  with self.assertRaises(m.Rejected):self.rendered(k)
 def test_nonfinite_score_rejected(self):
  k=self.kaggle();k['public_score']='NaN'
  with self.assertRaises(m.Rejected):self.rendered(k)
 def test_wrong_formal_binding_rejected(self):
  k=self.kaggle();k['formal_manifest_sha256']='b'*64
  with self.assertRaises(m.Rejected):self.rendered(k)
 def test_incomplete_public3_rejected_for_score(self):
  k=self.kaggle();k['actual_inference_molecules']=2
  with self.assertRaises(m.Rejected):self.rendered(k)
 def test_hidden400_claim_rejected(self):
  k=self.kaggle();k['hidden400_execution_claimed']=True
  with self.assertRaises(m.Rejected):self.rendered(k)
 def test_missing_method_rejected(self):
  x=copy.deepcopy(self.mx);x['methods'].pop('cosine_only')
  with self.assertRaises(m.Rejected):m.metrics_contract(x)
 def test_missing_zero_row_retention_rejected(self):
  x=copy.deepcopy(self.mx);x.pop('all_missing_truth_and_empty_pool_rows_retained_as_zero')
  with self.assertRaises(m.Rejected):m.metrics_contract(x)
 def test_missing_Top30_not_filled(self):
  x=copy.deepcopy(self.mx);x['top30_validation']['global_top30']=[]
  with self.assertRaises(m.Rejected):m.metrics_contract(x)
 def test_bad_top_feature_rejected(self):
  x=copy.deepcopy(self.mx);x['top30_validation']['global_top30'][0]['feature']='source_count'
  with self.assertRaises(m.Rejected):m.metrics_contract(x)
 def test_quality_miss_preserved(self):self.assertFalse(m.metrics_contract(self.mx)['quality_targets']['np2_cosine_over_020'])
 def test_metric_SHA_cannot_render_arbitrary_text(self):
  x=copy.deepcopy(self.mx);x['actual_cv_report_sha256']='unsafe arbitrary text'
  with self.assertRaises(m.Rejected):m.metrics_contract(x)
 def test_fake_target_pass_rejected(self):
  x=copy.deepcopy(self.mx);x['quality_targets']['np2_cosine_over_020']=True
  with self.assertRaises(m.Rejected):m.metrics_contract(x)
 def test_strict_nested_claim_rejected(self):
  x=copy.deepcopy(self.mx);x['scientific_limitations']['strict_nested']=True
  with self.assertRaises(m.Rejected):m.metrics_contract(x)
 def test_cohort_is_not_historical_exposure(self):
  x=copy.deepcopy(self.cx);x['reference_membership_is_exact_historical_checkpoint_exposure']=True
  with self.assertRaises(m.Rejected):m.cohorts_contract(x)
 def test_empty_cohort_shows_dash_not_zero(self):
  v=self.verified();p=v['cohorts']['cohorts']['whole_msg15']['NP'];p['seen_reference']['molecules']=250;p['unseen_reference'].update(molecules=0,small_sample=False,empty_cohort=True)
  for z in p['unseen_reference']['methods'].values():z['user_weighted_np_mrr_at_25']=None
  m.cohorts_contract(v['cohorts']);out=m.render(v,as_of='2026-12-07T22:10:00Z')['report'];self.assertIn('| whole_msg15 | 250 | 0 | 否 | — |',out)
 def test_missing_dataset_closure_rejected(self):
  r=m.read(self.root/'verified_return_receipt.json');r['return_closure_complete']=False;put(self.root,'verified_return_receipt.json',r)
  with self.assertRaises(m.Rejected):self.verified()
 def test_public_payload_tamper_rejected(self):
  (self.root/'public_payload/anonymous_oof.csv').write_text('tampered')
  with self.assertRaises(m.Rejected):self.verified()
 def test_native_proof_tamper_rejected(self):
  p=self.root/(m.NATIVE+'native400_actual_proof.json');x=m.read(p);x['native_network_isolation_verified']=False;put(self.root,str(p.relative_to(self.root)),x)
  with self.assertRaises(m.Rejected):self.verified()
 def test_original_manifest_tamper_rejected(self):
  p=self.root/'return_manifest.json';x=m.read(p);x['test_extra']=1;put(self.root,'return_manifest.json',x)
  with self.assertRaises(m.Rejected):self.verified()
 def test_path_traversal_rejected(self):
  with self.assertRaises(m.Rejected):m.relative('../bad')
 def test_symlink_input_rejected(self):
  target=self.root/'aliased.json';target.symlink_to(self.root/'verified_return_receipt.json')
  with self.assertRaises(m.Rejected):m.read(target)
 def test_duplicate_json_rejected(self):
  p=self.root/'duplicate.json';p.write_text('{"a":1,"a":2}')
  with self.assertRaises(m.Rejected):m.read(p)
 def update_public(self,name,transform):
  pub=self.root/'public_payload';x=m.read(pub/name);transform(x);row=put(pub,name,x)
  pm=m.read(pub/'payload_manifest.json');pm['files']=[row if z['path']==name else z for z in pm['files']];put(pub,'payload_manifest.json',pm)
  receipt=m.read(self.root/'verified_return_receipt.json');receipt['public_files']=pm['files'];put(self.root,'verified_return_receipt.json',receipt)
 def update_private_binding(self,name,transform):
  x=m.read(self.root/name);transform(x);row=put(self.root,name,x)
  original=m.read(self.root/'return_manifest.json');original['files']=[row if r['path']==name else r for r in original['files']];put(self.root,'return_manifest.json',original)
  self.update_public('source_commitments.json',lambda x:x.update(private_manifest_sha256=m.sha(self.root/'return_manifest.json')))
  receipt=m.read(self.root/'verified_return_receipt.json');receipt['manifest_sha256']=m.sha(self.root/'return_manifest.json');put(self.root,'verified_return_receipt.json',receipt)
 def test_actual_failed_job_in_success_closure_rejected(self):
  self.update_private_binding('derived/source_commitments.json',lambda x:x['actual_job_success_closure'].update({m.HISTORICAL_RUNTIME_FAILURE:{}}))
  with self.assertRaisesRegex(m.Rejected,'exact_new_deployment_phases'):self.verified()
 def test_wrong_old_runtime_phase_binding_rejected(self):
  def change(x):x['plans'].pop(m.RUNTIME);x['plans']['stage5-r8-release-runtime-v2']={}
  self.update_private_binding('derived/source_commitments.json',change)
  with self.assertRaisesRegex(m.Rejected,'exact_new_deployment_phases'):self.verified()
 def test_new_runtime_phase_needs_real_closure_keys(self):
  self.update_private_binding('derived/source_commitments.json',lambda x:x['actual_job_success_closure'].pop(m.RUNTIME+'-native400'))
  with self.assertRaisesRegex(m.Rejected,'exact_new_deployment_phases'):self.verified()
 def test_v3_runtime_path_and_source_sealed(self):
  self.assertEqual(m.RUNTIME,'stage5-r8-release-runtime-v3');self.assertTrue(m.NATIVE.endswith(m.RUNTIME+'/native400/'))
  out=self.rendered()['report'];self.assertIn('runtime-v2',out);self.assertIn('FAILED／1／child1',out);self.assertIn('不重训，也不重复 CV',out)
 def test_missing_deployment_reconciliation_flag_rejected(self):
  x=m.read(self.root/'verified_return_receipt.json');x.pop('deployment_license_recovery_reconciled');put(self.root,'verified_return_receipt.json',x)
  with self.assertRaises(m.Rejected):self.verified()
 def test_deployment_history_not_relabelled(self):
  self.update_public('source_commitments.json',lambda x:x['deployment_recovery_disclosure'].update(historical_runtime_failure_status='SUCCEEDED'))
  with self.assertRaises(m.Rejected):self.verified()
 def test_failed_dependency_cannot_pass(self):
  self.update_public('source_commitments.json',lambda x:x['deployment_recovery_disclosure'].update(historical_runtime_failure_is_success_dependency=True))
  with self.assertRaises(m.Rejected):self.verified()
 def test_model_change_cannot_be_called_license_only(self):
  self.update_public('source_commitments.json',lambda x:x['deployment_recovery_disclosure'].update(numeric_or_model_bytes_changed=True))
  with self.assertRaises(m.Rejected):self.verified()
 def test_changed_347_inventory_rejected(self):
  self.update_public('source_commitments.json',lambda x:x['deployment_recovery_disclosure'].update(original_347_source_inventory_unchanged=False))
  with self.assertRaises(m.Rejected):self.verified()
 def test_license_wrong_size_rejected(self):
  self.update_public('source_commitments.json',lambda x:x['deployment_recovery_disclosure']['license_supplement'].update(size_bytes=1086))
  with self.assertRaises(m.Rejected):self.verified()
 def test_license_wrong_SHA_rejected(self):
  self.update_public('source_commitments.json',lambda x:x['deployment_recovery_disclosure']['license_supplement'].update(sha256='f'*64))
  with self.assertRaises(m.Rejected):self.verified()
 def test_installation_receipt_must_be_real_returned_leaf(self):
  self.update_public('source_commitments.json',lambda x:x['deployment_recovery_disclosure']['license_supplement'].update(actual_installation_receipt_sha256='f'*64))
  with self.assertRaises(m.Rejected):self.verified()
 def test_formal4_and_metadata_history_reported(self):
  self.assertEqual(m.FORMAL,'stage5-r8-formal-close-v5');x=self.rendered()['report']
  self.assertIn('FAILED／78／child78',x);self.assertIn('385 项资产',x);self.assertIn('20 个 CPU worker',x)
  self.assertIn('Kaggle 4 核 CPU／T4',x)
 def test_missing_formal_metadata_reconciliation_flag_rejected(self):
  r=m.read(self.root/'verified_return_receipt.json');r.pop('formal_metadata_recovery_reconciled');put(self.root,'verified_return_receipt.json',r)
  with self.assertRaises(m.Rejected):self.verified()
 def test_old_formal_failure_cannot_enter_actual_success_closure(self):
  self.update_private_binding('derived/source_commitments.json',lambda x:x['actual_job_success_closure'].update({m.HISTORICAL_FORMAL_FAILURE:{}}))
  with self.assertRaisesRegex(m.Rejected,'exact_new_deployment_phases'):self.verified()
 def test_formal_metadata_disclosure_is_exact(self):
  for key,value in (('historical_formal_failure_status','SUCCEEDED'),('historical_formal_failure_exit_code',0),
    ('historical_formal_failure_child_returncode',0),('historical_formal_failure_is_success_dependency',True),
    ('metadata_lineage_registration_only',False),('original_measured_development_asset_count',386),
    ('measured_development_assets_unchanged',False),('numeric_model_runtime_CV_or_native400_rerun',True),
    ('additional_lineage_registration_count',2)):
   with self.subTest(field=key):
    old=m.read(self.root/'public_payload/source_commitments.json')['formal_recovery_disclosure'][key]
    self.update_public('source_commitments.json',lambda x:x['formal_recovery_disclosure'].update({key:value}))
    with self.assertRaisesRegex(m.Rejected,'actual_formal_metadata_failure'):self.verified()
    self.update_public('source_commitments.json',lambda x:x['formal_recovery_disclosure'].update({key:old}))
 def test_AutoDL_20worker_result_cannot_be_relabelled_as_Kaggle4worker(self):
  self.update_private_binding(m.NATIVE+'native400_actual_proof.json',lambda x:x['chemistry_execution_validation'].update(requested_workers=4,actual_initialized_worker_count=4))
  new_sha=m.sha(self.root/(m.NATIVE+'native400_actual_proof.json'))
  self.update_private_binding(m.NATIVE+'probe_receipt.json',lambda x:x.update(native_guard_proof_sha256=new_sha))
  with self.assertRaisesRegex(m.Rejected,'actual_AutoDL_native400_20_worker_timing_scope'):self.verified()
 def test_formal_actual_private_proof_must_exist(self):
  (self.root/'derived/formal_metadata_recovery_actual.json').unlink()
  with self.assertRaises(m.Rejected):self.verified()
 def test_final_formal5_plan_and_real_preflight_header_pins(self):
  self.assertEqual(m.FORMAL_PLAN_SHA,'00adc2737b4b3e79d02df8e17d247f3fd379dd602cb21469a1956d353682108f')
  self.assertEqual(self.proof_pins,('81e3f23605cc70f99cb7d8a24362d71273161128e9e37bbb8866fd6227de7e8e','051e139839fdb94616db55a22776a631e39d25bc6b8492da21f7375a6af7645e'))
  out=self.rendered()['report'];self.assertIn('388 项资产全部字节',out);self.assertIn('534,849',out)
  self.assertIn('不声称 Notebook 文件本身不可执行',out)
 def test_second_actual_failed_formal4_cannot_enter_success_closure(self):
  self.update_private_binding('derived/source_commitments.json',lambda x:x['actual_job_success_closure'].update({m.HISTORICAL_FORMAL_FAILURES[1]:{}}))
  with self.assertRaisesRegex(m.Rejected,'exact_new_deployment_phases'):self.verified()
 def test_final_formal_plan_hash_is_exact(self):
  self.update_private_binding('derived/source_commitments.json',lambda x:x['plans'][m.FORMAL].update(sha256='f'*64))
  with self.assertRaisesRegex(m.Rejected,'exact_new_deployment_phases'):self.verified()
 def test_missing_final_reconciliation_flags(self):
  for key in ('cf_guarded_reference_typing_reconciled','full_lineage_preflight_reconciled'):
   r=m.read(self.root/'verified_return_receipt.json');r[key]=False;put(self.root,'verified_return_receipt.json',r)
   with self.assertRaises(m.Rejected):self.verified()
   r[key]=True;put(self.root,'verified_return_receipt.json',r)
 def test_CF_guard_role_cannot_drop_SHA_or_claim_preparation_gate_success(self):
  for key,value in (('corrected_folds',4),('original_guard_count_per_fold',154),('code_guards_preserved_per_fold',136),
    ('exact_auxiliary_guarded_reference_evidence_per_fold',17),('role_scope','all_notebooks_nonexecutable'),
    ('original_data_and_model_parents_preserved',False),('all_guard_SHA_preserved',False),
    ('training_CV_or_native400_rerun',True),('preparation_is_full_gate_proof',True)):
   with self.subTest(field=key):
    old=m.read(self.root/'public_payload/source_commitments.json')['cf_guarded_reference_typing_disclosure'][key]
    self.update_public('source_commitments.json',lambda x:x['cf_guarded_reference_typing_disclosure'].update({key:value}))
    with self.assertRaisesRegex(m.Rejected,'actual_CF_producer'):self.verified()
    self.update_public('source_commitments.json',lambda x:x['cf_guarded_reference_typing_disclosure'].update({key:old}))
 def test_full_preflight_must_be_true_all_bytes_388_and_exact_cache_preservation(self):
  for key,value in (('actual_checked_assets',387),('actual_child_exit_codes',[0,1,0]),('actual_child_exit_codes',[False,False,False]),
    ('actual_all_asset_bytes_checked',False),('stock_gate_sha256','f'*64),('preflight_receipt_sha256','f'*64),
    ('unlisted_numba_cache_files_preserved',11),('unlisted_numba_cache_bytes_preserved',534848),
    ('listed_385_assets_unchanged',False),('files_deleted',True),('model_or_scientific_results_changed',True)):
   with self.subTest(field=key):
    old=m.read(self.root/'public_payload/source_commitments.json')['full_lineage_preflight_disclosure'][key]
    self.update_public('source_commitments.json',lambda x:x['full_lineage_preflight_disclosure'].update({key:value}))
    with self.assertRaisesRegex(m.Rejected,'actual_full388'):self.verified()
    self.update_public('source_commitments.json',lambda x:x['full_lineage_preflight_disclosure'].update({key:old}))
 def test_actual_preflight_leaf_must_exist(self):
  (self.root/'private/synthetic/preflight_actual_receipt.json').unlink()
  with self.assertRaises(m.Rejected):self.verified()
 def test_fresh_output_only(self):
  out=self.root/'draft';m.main(['--verified-root',str(self.root),'--output-dir',str(out),'--as-of','2026-12-07T22:10:00Z'])
  with self.assertRaises(m.Rejected):m.main(['--verified-root',str(self.root),'--output-dir',str(out),'--as-of','2026-12-07T22:10:00Z'])
  self.assertEqual({x.name for x in out.iterdir()},{'stage5_clean_report.draft.md','leaderboard_rows.draft.json','render_receipt.json'})

if __name__=='__main__':unittest.main()
