#!/usr/bin/env python3
"""Verify a metadata-only deployment change without relabelling historical 400.

The original full400 report remains bound to the original development bundle.
The new deployment30 proof is separate and must bind the opaque bundle. This
bridge does not replace the stock full-byte source/license asset audit.
"""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path

OLD_DEV_SHA='e7cd77c570b379fd0ae00ec03049d9069a243daacf75a6fd886575b36663d59e'
OLD_ANCESTRY_SHA='e707ca58222936b1498c7e7ecb5dcd3de693551546bcc485b46f8656d8b0830c'
OLD_RUNTIME_WRAPPER='27e21438be733ca569341ad020ca666e0712572f46f57f8b6c5a53a0f7733225'
OLD_RUNTIME_PLAN='29c2790d5d32ae8fea1f9e59da2cefa1c6e085090a71137825d23aaaf3b47f7f'

def need(v,reason):
    if not v:raise ValueError(reason)

def sha(path):
    p=Path(path);need(p.is_file() and not p.is_symlink(),'actual_regular_bridge_input_required')
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(path):
    p=Path(path);need(p.is_file() and not p.is_symlink(),'actual_regular_JSON_bridge_input_required')
    d=json.loads(p.read_bytes());need(isinstance(d,dict),'JSON_object_bridge_input_required');return d

def evidence(path):
    p=Path(path);return {'path':str(p.resolve()),'sha256':sha(p),'size_bytes':p.stat().st_size}

def rename_map():
    m={f'membership_ancestry/fold_{f}/{kind}_pool.json.gz':f'membership_ancestry/fold_{f}/{kind}_pool.json.gz.bin'
       for f in range(5) for kind in ('parent','child')}
    p='provenance/massbank-attributions/massbank_attribution_accepted_pool.jsonl.gz';m[p]=p+'.bin';return m

def compare_manifests(old,new):
    """Pure exact-delta check. Neither an asset count nor a model role is enough."""
    mapping=rename_map();orows={x['path']:x for x in old['files']};nrows={x['path']:x for x in new['files']}
    need(len(orows)==len(old['files'])==len(nrows)==len(new['files'])==385,'exact_385_unique_development_rosters_required')
    need({x for x in orows if x.endswith('.gz')}==set(mapping),'exact_original_eleven_compressed_files_required')
    need(set(nrows)=={mapping.get(x,x) for x in orows},'only_exact_eleven_delivery_paths_may_change')
    for name,row in orows.items():
        predicted=copy.deepcopy(row);predicted['path']=mapping.get(name,name)
        observed=nrows[predicted['path']]
        if name=='membership_ancestry/manifest.json':
            need(observed.get('role')==row.get('role') and set(observed)==set(row),'ancestry_manifest_role_or_schema_changed')
            predicted['sha256']=observed['sha256'];predicted['size_bytes']=observed['size_bytes']
            need(predicted['sha256']!=OLD_ANCESTRY_SHA,'derived_ancestry_manifest_must_be_new_serialized_bytes')
        need(predicted==observed,'asset_bytes_role_or_index_metadata_changed:'+name)
    predicted=copy.deepcopy(old);predicted['created_at_utc']=new.get('created_at_utc')
    predicted['files']=copy.deepcopy(new['files'])
    need(predicted['layout']['training_membership_ancestry']=={'root':'membership_ancestry','manifest_sha256':OLD_ANCESTRY_SHA},'original_ancestry_layout_required')
    predicted['layout']['training_membership_ancestry']['manifest_sha256']=nrows['membership_ancestry/manifest.json']['sha256']
    need(predicted==new,'manifest_metadata_changed_beyond_creation_time_and_exact_ancestry_path_binding')
    need(new['candidate_count']==4236694 and new['model_scope']=='5fold_ensemble' and new['release_stage']=='development_rehearsal','same_real_fivefold_catalogue_required')
    return {'development_assets':385,'renamed_compressed_files':11,'changed_payload_files':1,
        'only_changed_payload':'membership_ancestry/manifest.json','scientific_asset_bytes_roles_and_index_metadata_unchanged':True,
        'numerical_runtime_source_model_and_catalogue_bytes_unchanged':True,'renames':mapping}

def compare_ancestry(old,new):
    need(old.get('producer_source_sha256')==new.get('producer_source_sha256'),'historical_data_producer_must_be_preserved')
    m={k.removeprefix('membership_ancestry/'):v.removeprefix('membership_ancestry/') for k,v in rename_map().items() if k.startswith('membership_ancestry/')}
    predicted=copy.deepcopy(old);predicted['files']={m.get(k,k):v for k,v in old['files'].items()}
    for fold in predicted['folds']:
        for kind in ('parent','child'):fold[kind+'_pool']=m[fold[kind+'_pool']]
    need(predicted==new,'ancestry_semantic_content_changed_beyond_exact_ten_pool_names')
    return True

def verify_historical400(root):
    root=Path(root);need(root.parent.name=='stage5-r8-release-runtime-v3' and root.name=='native400','immutable_original_runtime3_native400_scope_required')
    p=root/'native400_actual_proof.json';r=root/'stage5_offline_inference_report.json';q=root/'probe_receipt.json'
    n,report,probe=read(p),read(r),read(q)
    need(n.get('status')=='STAGE5_ACTUAL_400_NATIVE_OFFLINE_INFERENCE_VERIFIED' and n.get('actual_400_assertions_passed') is True
        and n.get('child_exit_code')==0 and n.get('bundle_manifest_sha256')==OLD_DEV_SHA
        and n.get('native_network_isolation_verified') is True and n.get('fresh_learned_scores_executed_on_actual_cuda') is True
        and n.get('inference_report_sha256')==sha(r),'actual_historical400_old_subject_native_proof_required')
    need(report.get('status')=='STAGE5_FULL_INFERENCE_COMPLETED' and report.get('actual_inference_molecules')==400
        and report.get('fallback_molecules')==0 and report.get('bundle_verification',{}).get('manifest_sha256')==OLD_DEV_SHA
        and report.get('actual_cuda_scoring_verified') is True and report.get('all_current_test_molecules_inferred') is True
        and report.get('submission_validation',{}).get('assertions_count')==10 and report.get('submission_validation',{}).get('all_passed') is True
        and report.get('execution_environment',{}).get('python_target_executed')=='3.13','actual_historical400_report_required')
    need(probe.get('status')=='STAGE5_FULL400_REPLAY_COMPLETED' and probe.get('actual_molecules')==400
        and probe.get('report_sha256')==sha(r) and probe.get('native_guard_proof_sha256')==sha(p),'actual_historical400_probe_required')
    phase=root.parent/'phase-receipts/native400.actual.json';v=read(phase)
    need(v.get('phase')=='native400' and v.get('phase_completed_by_actual_execution') is True
        and v.get('wrapper_sha256')==OLD_RUNTIME_WRAPPER and v.get('plan_sha256')==OLD_RUNTIME_PLAN,'original_full400_actual_execution_phase_required')
    jobs=root.parents[2]/'runtime/jobs';job='stage5-r8-release-runtime-v3-native400';spec=read(jobs/(job+'.json'));exit_=read(jobs/(job+'.exit.json'))
    digest=hashlib.sha256(json.dumps([spec['command'],str(Path(spec['cwd']).resolve()),spec['smoke_only'],spec.get('deps',[])],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    need(exit_.get('job_id')==job and exit_.get('status')=='SUCCEEDED' and exit_.get('exit_code')==0
        and exit_.get('child_returncode')==0 and exit_.get('command_sha256')==digest,'original_historical400_actual_supervisor_exit0_required')
    for x in v['result']['bound_artifacts']:need(sha(x['path'])==x['sha256'],'historical400_phase_bound_artifact_changed')
    return {'scope':'historical_original_bundle_full400','actual_inference_molecules':400,'subject_dev_manifest_sha256':OLD_DEV_SHA,
        'proof':evidence(p),'report':evidence(r),'probe':evidence(q),'phase':evidence(phase),'supervisor_exit':evidence(jobs/(job+'.exit.json')),
        'relabeled_as_new_bundle_inference':False}

def checked_descriptor(d):
    need(isinstance(d,dict) and set(d)>={'path','sha256','size_bytes'},'complete_actual_descriptor_required')
    actual=evidence(d['path']);need(actual=={k:d[k] for k in actual},'actual_descriptor_file_changed');return actual

def verify_deployment30(receipt_path,operator_sha,new_manifest_sha):
    p=Path(receipt_path);need(p.parent.name=='stage5-r8-opaque-deployment30-v1' and p.name=='deployment30_actual_receipt.json','exact_fresh_deployment30_scope_required')
    d=read(p);need(d.get('format')=='casmi26-stage5-deployment30-receipt-v1'
        and d.get('status')=='STAGE5_DEPLOYMENT30_REPLAY_COMPLETED' and d.get('actual_molecules')==30
        and d.get('fallback_molecules')==0 and d.get('actual_child_exit_code')==0
        and d.get('actual_30_assertions_passed') is True and d.get('actual_new400_inference_executed') is False
        and d.get('old400_proof_is_historical_only') is True and d.get('native_network_isolation_verified') is True,
        'actual30_scope_and_separate_historical400_required')
    bound={key:checked_descriptor(d[key]) for key in ('manifest','native_proof','report','submission','observed_subset_receipt','operator')}
    need(bound['operator']['sha256']==operator_sha and bound['manifest']['sha256']==new_manifest_sha,'exact_executed30_operator_and_new_bundle_required')
    for key,name in [('native_proof','deployment30_native_proof.json'),('report','stage5_offline_inference_report.json'),
        ('submission','submission.csv'),('observed_subset_receipt','observed_subset_receipt.json')]:
        need(Path(bound[key]['path'])==p.parent/name,'exact_deployment30_artifact_scope_required')
    proof,report,subset=(read(bound[x]['path']) for x in ('native_proof','report','observed_subset_receipt'))
    need(proof.get('status')=='STAGE5_ACTUAL_30_NATIVE_DEPLOYMENT_VERIFIED' and proof.get('actual_molecules')==30
        and proof.get('actual_30_assertions_passed') is True and proof.get('actual_400_assertions_passed') is False
        and proof.get('actual_new400_inference_executed') is False and proof.get('native_network_isolation_verified') is True
        and proof.get('fresh_learned_scores_executed_on_actual_cuda') is True and proof.get('operator_source_sha256')==operator_sha
        and proof.get('bundle_manifest_sha256')==new_manifest_sha and proof.get('pid')==d.get('observed_child_pid')
        and proof.get('inference_report_sha256')==bound['report']['sha256']
        and proof.get('submission_sha256')==bound['submission']['sha256'],'actual_new_subject30_native_guard_proof_required')
    need(proof.get('actual_formula_queries')==30 and proof.get('formula_failure_queries')==0
        and proof.get('formula_ensemble_successful_models_distribution')=={'5':30}
        and proof.get('formula_ensemble_status_counts_by_fold')=={str(f):{'ok':30} for f in range(5)},
        'all_five_actual_CF_models_must_succeed_for_all30_queries')
    checks=report.get('submission_validation',{});environment=report.get('execution_environment',{})
    need(report.get('status')=='STAGE5_FULL_INFERENCE_COMPLETED' and report.get('actual_inference_molecules')==30
        and report.get('test_molecules')==30 and report.get('fallback_molecules')==0
        and report.get('model_scope')=='5fold_ensemble' and report.get('actual_cuda_scoring_verified') is True
        and report.get('all_current_test_molecules_inferred') is True and report.get('public_commit_shortcut_used') is False
        and report.get('bundle_verification',{}).get('manifest_sha256')==new_manifest_sha
        and checks.get('molecules')==30 and checks.get('assertions_count')==10 and checks.get('all_passed') is True
        and environment.get('python_target_executed')=='3.13' and environment.get('system_cuda_torch_preserved') is True
        and environment.get('cuda_available') is True and environment.get('torch_provider')=='system_cuda',
        'actual30_full_fivefold_CUDA_native313_and_ten_assertions_required')
    need(subset.get('source_molecules')==400 and subset.get('selected_molecules')==30
        and subset.get('labels_or_predictions_used') is False
        and subset.get('source',{}).get('sha256')=='2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0'
        and subset.get('subset',{}).get('sha256')==report.get('actual_test_sha256'),'only_observed_first30_official_test_subset_required')
    job=p.parent.name;jobs=p.parents[2]/'runtime/jobs';spec=read(jobs/(job+'.json'));exit_path=jobs/(job+'.exit.json');exit_=read(exit_path)
    digest=hashlib.sha256(json.dumps([spec['command'],str(Path(spec['cwd']).resolve()),spec['smoke_only'],spec.get('deps',[])],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    need(spec.get('job_id')==job and spec.get('smoke_only') is True and sha(spec['command'][1])==operator_sha
        and exit_.get('job_id')==job and exit_.get('status')=='SUCCEEDED' and exit_.get('exit_code')==0
        and exit_.get('child_returncode')==0 and exit_.get('command_sha256')==digest,'actual_new30_supervisor_command_exit0_required')
    retired=jobs/'stage5-r8-release-runtime-v4-native400.exit.json';retirement=read(retired)
    need(retirement.get('status')=='CANCELLED' and retirement.get('exit_code')==143,'actual_intentionally_retired_new400143_preserved_required')
    return {'scope':'new_opaque_bundle_deployment30_only','actual_inference_molecules':30,
        'subject_dev_manifest_sha256':new_manifest_sha,'receipt':evidence(p),'bound_artifacts':bound,
        'supervisor_exit':evidence(exit_path),'retired_duplicate400_exit':evidence(retired),
        'actual_new400_inference_executed':False,'full400_or_Kaggle_T4_timing_claimed':False}

def build_bridge(*,old_dev,new_dev,historical400_root,deployment30_receipt,deployment30_operator_sha):
    old_dev,new_dev=Path(old_dev),Path(new_dev);oldpath=old_dev/'stage5_bundle_manifest.json';newpath=new_dev/'stage5_bundle_manifest.json'
    need(sha(oldpath)==OLD_DEV_SHA,'exact_original_full400_development_manifest_required')
    old,new=read(oldpath),read(newpath);delta=compare_manifests(old,new)
    oldanc,newanc=old_dev/'membership_ancestry/manifest.json',new_dev/'membership_ancestry/manifest.json'
    need(sha(oldanc)==OLD_ANCESTRY_SHA and sha(newanc)==new['layout']['training_membership_ancestry']['manifest_sha256'],'actual_old_and_derived_ancestry_bindings_required')
    compare_ancestry(read(oldanc),read(newanc))
    historical=verify_historical400(historical400_root)
    deployment=verify_deployment30(deployment30_receipt,deployment30_operator_sha,sha(newpath))
    return {'format':'casmi26-stage5-historical400-deployment30-bridge-v1',
        'status':'EXACT_OPAQUE_DELIVERY_DELTA_AND_ACTUAL_DEPLOYMENT30_VERIFIED',
        'old_dev_manifest':evidence(oldpath),'new_dev_manifest':evidence(newpath),
        'old_ancestry_manifest':evidence(oldanc),'new_ancestry_manifest':evidence(newanc),
        'exact_metadata_only_delta':delta,'historical_full400':historical,'new_deployment30':deployment,
        'old400_subject_changed_or_relabelled':False,'new400_completion_claimed':False,
        'scientific_training_or_embedding_or_CV_repeated':False,'stock_full_source_license_and_asset_gate_still_required':True,
        'bridge_source_sha256':sha(__file__)}
