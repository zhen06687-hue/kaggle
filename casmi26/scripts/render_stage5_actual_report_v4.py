#!/usr/bin/env python3
"""Additive v4: render final v5 lineage closure from verified Stage5 return.

No networking, inference, model fitting, power actions, Git writes or promotion
of private reports occurs here. This checks the verifier's byte commitments; it
is not another execution of CV, native400 or Kaggle hidden inference.
"""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
from zoneinfo import ZoneInfo

METHODS = ('stage2_only','cosine_only','fingerprint_only','forward_only','pubchem_prior_only',
    'fixed_prior','fixed_prior_lib_guard','lgbm_without_guard','lgbm_lib_guard','catboost_without_guard',
    'catboost_lib_guard','lgbm_catboost_mean_lib_guard','lgbm_without_forward','lgbm_without_pubchem')
FEATURES = ('stage2_best_entropy_sim', 'stage2_nl_entropy_sim', 'stage2_best_sqrt_cosine', 'stage2_raw_score', 'stage2_top1_margin', 'stage2_candidate_gap_from_top1', 'stage2_max_query_score', 'stage2_mean_query_score', 'stage2_top3_query_score', 'stage2_instrument_match', 'stage2_adduct_match', 'stage2_energy_match', 'stage2_matched_peaks', 'stage2_matched_peaks_available', 'stage2_same_mode_best_entropy', 'stage2_cross_mode_best_entropy', 'stage2_mode_evidence_available', 'stage2_evidence_present', 'stage2_parent_similarity', 'cosine', 'cosine_z', 'cosine_gap_from_best', 'fp_logodds', 'fp_loglikelihood', 'fp_soft_tanimoto', 'fp_soft_cosine', 'fp_channels_available', 'formula_probability', 'formula_rank', 'formula_rank_available', 'formula_log_probability', 'np_likeness', 'in_coconut', 'in_lotus', 'in_npatlas', 'in_hmdb', 'in_chebi', 'in_pubchem', 'in_natural_product_source', 'virtual_np_candidate', 'virtual_route_prior', 'analog_candidate', 'metfrag_weighted_explained_intensity', 'metfrag_top15_explained_fraction', 'metfrag_neutral_loss_score', 'metfrag_precursor_ppm_log_likelihood', 'metfrag_precursor_ppm_mean', 'metfrag_fragment_count', 'metfrag_truncated', 'metfrag_supported_spectra', 'metfrag_ppm_available', 'metfrag_features_available', 'metfrag_fragmentation_supported', 'precursor_signed_ppm', 'precursor_abs_ppm', 'precursor_ppm_gaussian_loglikelihood', 'precursor_ppm_features_available', 'test_network_score', 'test_network_features_available', 'query_spectrum_count', 'query_tims_fraction', 'query_positive_fraction', 'query_negative_fraction', 'candidate_exact_mass', 'mass_abs_error_ppm', 'candidate_in_catalog', 'external_source_count', 'pubchem_pmid_log1p', 'pubchem_pmid_available', 'iceberg_entropy', 'iceberg_cosine', 'iceberg_available', 'glacier_entropy', 'glacier_cosine', 'glacier_available', 'z_iceberg', 'z_glacier', 'z_forward_mean', 'forward_any_available')
VIEWS = ('NP_CLASS_1','NP_CLASS_2','NP_CLASS_3')
COHORTS = ('whole_msg15','msg15_source_train','msg15_source_val','msg15_source_test','msg15_source_train_or_val',
    'msg15_known_ce_source_train','msg15_simulation_known_ce_whole','msg15_simulation_known_ce_source_train',
    'msg15_simulation_known_ce_source_train_or_val','msg15_train_declared_iceberg_conditions',
    'author_bundled_msg_labels_whole')
PAYLOAD_FILES = {'anonymous_oof.csv','source_commitments.json','reports/stage5_metrics_actual.json',
    'reports/stage5_reference_cohorts_actual.json'}
LEDGER_FIELDS = ('timestamp','stage','exp_name','val_mrr25_all','val_mrr25_class1','val_mrr25_class2',
    'val_mrr25_class3','val_recall1','val_recall25','lb_score','notes')
HEX = re.compile(r'[a-f0-9]{64}')
METRICS_SHA = '90725d66e1375bcbfbceda31612e3de6678cfbda5472d08fc39622e63a7d8b36'
RUNTIME = 'stage5-r8-release-runtime-v3'
EVAL = 'stage5-r8-eval-v3'
FORMAL = 'stage5-r8-formal-close-v5'
FORMAL_PLAN_SHA = '00adc2737b4b3e79d02df8e17d247f3fd379dd602cb21469a1956d353682108f'
HISTORICAL_FORMAL_FAILURES = ('stage5-r8-formal-close-v3-machine-gate','stage5-r8-formal-close-v4-machine-gate')
STOCK_GATE_SHA = '573d4fa45d56dbe42ee10d239ce2cb211723b77bfa398af64c278d6a63c7df10'
FULL_PREFLIGHT_RECEIPT_SHA = '81e3f23605cc70f99cb7d8a24362d71273161128e9e37bbb8866fd6227de7e8e'
FULL_PREFLIGHT_EXIT_SHA = '051e139839fdb94616db55a22776a631e39d25bc6b8492da21f7375a6af7645e'
HISTORICAL_FORMAL_FAILURE = 'stage5-r8-formal-close-v3-machine-gate'
HISTORICAL_RUNTIME_FAILURE = 'stage5-r8-release-runtime-v2-build-dev'
LICENSE_SHA = 'b5f001e7a565f35d6f531f17748a31aed35f144b91439d9c17bc48140b94251f'
NATIVE = 'private/stage5/release/' + RUNTIME + '/native400/'
KERNEL = 'zgs6666/casmi26-stage5-clean-gpu-ensemble'
DATASET = 'zgs6666/casmi26-stage5-clean-gpu-assets'
PRIMARY = 'lgbm_catboost_mean_lib_guard'

class Rejected(ValueError): pass

def need(value, reason):
    if not value: raise Rejected(reason)

def number(x, low=0., high=1.):
    return type(x) in (int,float) and math.isfinite(x) and low <= x <= high

def regular(path, limit=32*1024**2):
    p=Path(path)
    need(p.is_file() and not p.is_symlink() and not any(x.is_symlink() for x in p.parents)
        and p.stat().st_size<=limit,'bounded_regular_evidence_required')
    return p

def raw(path): return regular(path).read_bytes()
def sha(path): return hashlib.sha256(raw(path)).hexdigest()

def read(path):
    def pairs(items):
        out={}
        for k,v in items:
            need(k not in out,'duplicate_JSON_field');out[k]=v
        return out
    def constant(_): raise Rejected('nonfinite_JSON_token')
    return json.loads(raw(path),object_pairs_hook=pairs,parse_constant=constant)

def relative(name):
    need(isinstance(name,str),'relative_path_string_required')
    p=PurePosixPath(name)
    need(p.parts and not p.is_absolute() and '..' not in p.parts and str(p)==name,'safe_relative_evidence_path_required')
    return name

def committed(root, rows, name):
    name=relative(name);need(name in rows,'evidence_not_in_original_return_inventory')
    p=regular(root/name);r=rows[name]
    need(type(r.get('size_bytes')) is int and p.stat().st_size==r['size_bytes']
        and HEX.fullmatch(r.get('sha256','')) and sha(p)==r['sha256'],'committed_evidence_bytes_changed')
    return p

def metrics_contract(m):
    need(m.get('format')=='casmi26-stage5-returned-metrics-validation-v1'
        and m.get('status')=='ACTUAL_PUBLIC_OOF_AGGREGATES_VERIFIED' and m.get('validated') is True,
        'actual_verified_metrics_required')
    need(all(isinstance(m.get(k),str) and HEX.fullmatch(m[k]) for k in ('anonymous_oof_sha256','actual_cv_report_sha256')),
        'measured_metric_SHA_commitments_required')
    p=m.get('population',{})
    need((p.get('molecules'),p.get('natural_product_molecules'),p.get('query_views'),p.get('rows'))==(1250,250,2000,28000)
        and p.get('methods')==list(METHODS) and set(m.get('methods',{}))==set(METHODS),'full_actual_population_required')
    for name in ('all_missing_truth_and_empty_pool_rows_retained_as_zero',
        'anonymous_csv_contains_no_original_query_id_smiles_or_ground_truth_columns'):
        need(m.get(name) is True,'actual_missing_row_and_privacy_proof_required')
    limits=m.get('scientific_limitations',{})
    need(all(limits.get(k) is False for k in ('strict_nested','unbiased_estimate_claimed','five_fold_ensemble_used_in_cv',
        'validation_labels_used_for_ranker_fit','guard_thresholds_validation_tuned','feature_receipts_verified_here')),
        'scientific_limitations_required')
    for method in METHODS:
        value=m['methods'][method];expanded=value.get('expanded',{});np=value.get('np',{})
        need(expanded.get('molecules')==1250 and np.get('molecules')==250 and np.get('scored_query_views')==750
            and np.get('weights')==dict(zip(VIEWS,(.17,.50,.33)))
            and np.get('weights_origin')=='user_hypothesis_not_verified_hidden_distribution'
            and set(np.get('views',{}))==set(VIEWS),'actual_method_denominators_required')
        for part in (expanded,*(np['views'][v] for v in VIEWS)):
            need(all(number(part.get(k)) for k in ('mrr_at_25','recall_at_1','recall_at_25')),'finite_actual_metrics_required')
        need(all(np['views'][v].get('molecules')==250 for v in VIEWS)
            and number(np.get('realistic_np_mrr_at_25'))
            and math.isclose(np['realistic_np_mrr_at_25'],sum(w*np['views'][v]['mrr_at_25']
                for v,w in zip(VIEWS,(.17,.50,.33))),rel_tol=1e-12,abs_tol=1e-14),'weighted_NP_metrics_inconsistent')
    q=m.get('quality_targets',{});classes=q.get('per_np_class',{})
    need(q.get('np2_cosine_over_020') is (m['methods']['cosine_only']['np']['views'][VIEWS[1]]['mrr_at_25']>.2)
        and q.get('np2_fingerprint_over_012') is (m['methods']['fingerprint_only']['np']['views'][VIEWS[1]]['mrr_at_25']>.12),
        'quality_target_flags_disagree')
    for v in VIEWS:
        fused=m['methods']['lgbm_lib_guard']['np']['views'][v]['mrr_at_25']
        best=max(m['methods'][c]['np']['views'][v]['mrr_at_25'] for c in METHODS[:5])
        need(classes.get(v,{}).get('beats_all_single_channels') is (fused>best),'per_view_target_flags_disagree')
    need(q.get('all_three_np_classes_beat_all_single_channels') is all(classes[v]['beats_all_single_channels'] for v in VIEWS),
        'all_three_target_flag_disagrees')
    top=m.get('top30_validation',{});rows=top.get('global_top30')
    need(top.get('per_fold_top30_shape_and_order_verified') is True and top.get('global_top30_gain_bounds_verified') is True
        and isinstance(rows,list) and len(rows)==30,'measured_Top30_required')
    names=[]
    for row in rows:
        name=row.get('feature','')
        need(isinstance(name,str) and re.fullmatch('[a-z][a-z0-9_]{0,79}',name)
            and name in FEATURES
            and number(row.get('gain'),high=float('inf')) and type(row.get('split')) is int and row['split']>=0,
            'safe_measured_feature_row_required');names.append(name)
    need(len(set(names))==30 and rows==sorted(rows,key=lambda r:(-r['gain'],-r['split'],r['feature'])),
        'Top30_unique_sorted_rows_required')
    ab=m.get('paired_feature_removal_ablations',{})
    for removed in ('lgbm_without_forward','lgbm_without_pubchem'):
        need(set(ab.get(removed,{}).get('views',{}))=={'EXPANDED',*VIEWS},'complete_paired_ablation_required')
        for view in ('EXPANDED',*VIEWS):
            x=ab[removed]['views'][view];n=1250 if view=='EXPANDED' else 250
            need(x.get('molecules')==n and number(x.get('mean_paired_rr_delta_full_minus_removed'),-1,1)
                and all(type(x.get(k)) is int and x[k]>=0 for k in ('improved','declined','tied'))
                and sum(x[k] for k in ('improved','declined','tied'))==n,'paired_ablation_counts_inconsistent')
    return m

def cohorts_contract(c):
    need(c.get('status')=='ACTUAL_REFERENCE_COHORTS_DERIVED' and c.get('validated') is True
        and c.get('population',{}).get('NP')==250 and set(c.get('cohorts',{}))==set(COHORTS)
        and c.get('reference_membership_is_exact_historical_checkpoint_exposure') is False
        and c.get('query_or_structure_identifiers_published') is False
        and c.get('cohort_flags_added_to_features_or_fit') is False,'actual_descriptive_cohorts_required')
    for name in COHORTS:
        parts=c['cohorts'][name].get('NP',{})
        need(set(parts)=={'seen_reference','unseen_reference'},'cohort_two_partitions_required')
        for x in parts.values():
            n=x.get('molecules');need(type(n) is int and 0<=n<=250 and x.get('small_sample') is (0<n<50)
                and x.get('empty_cohort') is (n==0),'cohort_denominators_inconsistent')
            for method in (PRIMARY,'lgbm_lib_guard','lgbm_without_forward'):
                z=x.get('methods',{}).get(method,{}).get('user_weighted_np_mrr_at_25')
                need((z is None if n==0 else number(z)),'empty_cohort_is_not_zero_performance')
        need(sum(x['molecules'] for x in parts.values())==250,'cohort_lost_NP_denominator')
    return c

def load_verified(root):
    root=Path(root).absolute();receipt=read(root/'verified_return_receipt.json')
    need(receipt.get('status')=='VERIFIED_STAGE5_RETURN_READY_FOR_ROOT' and all(receipt.get(k) is True for k in
        ('return_closure_complete','dataset_return_closure_complete','actual_reference_cohorts_recomputed',
        'scientific_metrics_independently_recomputed','actual_small_science_closure_reconciled',
        'R8_historical_failure_and_actual_recovery_reconciled','deployment_license_recovery_reconciled','formal_metadata_recovery_reconciled',
        'cf_guarded_reference_typing_reconciled','full_lineage_preflight_reconciled')),'actual_complete_verified_return_required')
    original=read(root/'return_manifest.json');need(original.get('format')=='casmi26-stage5-small-return-v5'
        and sha(root/'return_manifest.json')==receipt.get('manifest_sha256'),
        'original_return_manifest_binding_changed')
    rows={r['path']:r for r in original['files']};need(len(rows)==len(original['files']),'duplicate_original_inventory_path')
    pub=root/'public_payload';pm=read(pub/'payload_manifest.json');public_rows={r['path']:r for r in pm['files']}
    need(pm.get('format')=='casmi26-stage5-public-projection-v1' and pm.get('contains_only_aggregate_metrics_and_anonymous_OOF') is True
        and set(public_rows)==PAYLOAD_FILES and len(pm['files'])==len(PAYLOAD_FILES)
        and receipt.get('public_files')==pm['files'],'actual_public_projection_inventory_required')
    for name in PAYLOAD_FILES:committed(pub,public_rows,name)
    m=metrics_contract(read(pub/'reports/stage5_metrics_actual.json'));c=cohorts_contract(read(pub/'reports/stage5_reference_cohorts_actual.json'))
    need(sha(pub/'anonymous_oof.csv')==m.get('anonymous_oof_sha256')==c.get('anonymous_oof_sha256')
        and c.get('cv_report_sha256')==m.get('actual_cv_report_sha256'),'metrics_cohorts_OOF_byte_bindings_required')
    s=read(pub/'source_commitments.json')
    need(all(isinstance(s.get(k),str) and HEX.fullmatch(s[k]) for k in ('private_archive_sha256','private_manifest_sha256',
        'formal_manifest_sha256','metrics_validator_source_sha256')),'safe_hex_source_commitments_required')
    need(s.get('private_archive_sha256')==receipt.get('archive_sha256') and s.get('private_manifest_sha256')==receipt.get('manifest_sha256')
        and s.get('metrics_validator_source_sha256')==METRICS_SHA and s.get('actual_rows_verified')==28000
        and all(s.get(k) is True for k in ('dataset_READY_in_return','return_closure_complete'))
        and s.get('private_bridge_or_original_key_published') is False
        and s.get('original_query_IDs_or_SMILES_published') is False,'actual_safe_source_commitments_required')
    deployment=s.get('deployment_recovery_disclosure',{})
    need(deployment.get('historical_failed_runtime_job')==HISTORICAL_RUNTIME_FAILURE
        and deployment.get('historical_runtime_failure_status')=='FAILED'
        and type(deployment.get('historical_runtime_failure_exit_code')) is int
        and deployment['historical_runtime_failure_exit_code']==1
        and type(deployment.get('historical_runtime_failure_child_returncode')) is int
        and deployment['historical_runtime_failure_child_returncode']==1
        and deployment.get('historical_runtime_failure_is_success_dependency') is False
        and deployment.get('original_347_source_inventory_unchanged') is True
        and deployment.get('numeric_or_model_bytes_changed') is False
        and deployment.get('supplemental_notice_added') is True,
        'actual_deployment_license_recovery_disclosure_required')
    notice=deployment.get('license_supplement',{})
    need(notice.get('relative_notice')=='LICENSE' and type(notice.get('size_bytes')) is int
        and notice['size_bytes']==1085 and notice.get('sha256')==LICENSE_SHA
        and isinstance(notice.get('actual_installation_receipt_sha256'),str)
        and HEX.fullmatch(notice['actual_installation_receipt_sha256']),
        'exact_Git_pinned_LICENSE_supplement_required')
    notices=[name for name,row in rows.items() if row.get('sha256')==notice['actual_installation_receipt_sha256']]
    need(notices,'actual_LICENSE_installation_receipt_missing_from_return')
    for name in notices:committed(root,rows,name)
    bindings=read(committed(root,rows,'derived/source_commitments.json'))
    jobs=bindings.get('actual_job_success_closure')
    need(set(bindings.get('plans',{}))=={EVAL,RUNTIME,FORMAL}
        and bindings['plans'][FORMAL].get('sha256')==FORMAL_PLAN_SHA
        and isinstance(jobs,dict) and HISTORICAL_RUNTIME_FAILURE not in jobs
        and all(old not in jobs for old in HISTORICAL_FORMAL_FAILURES)
        and all(RUNTIME+'-'+step in jobs for step in ('build-dev','bundle-smoke24','native400'))
        and all(FORMAL+'-'+step in jobs for step in ('machine-gate','formal-bundle')),
        'exact_new_deployment_phases_and_failed_history_outside_success_required')
    formal_recovery=s.get('formal_recovery_disclosure',{})
    need(formal_recovery.get('historical_failed_formal_job')==HISTORICAL_FORMAL_FAILURE
        and formal_recovery.get('historical_formal_failure_status')=='FAILED'
        and type(formal_recovery.get('historical_formal_failure_exit_code')) is int
        and formal_recovery['historical_formal_failure_exit_code']==78
        and type(formal_recovery.get('historical_formal_failure_child_returncode')) is int
        and formal_recovery['historical_formal_failure_child_returncode']==78
        and formal_recovery.get('historical_formal_failure_is_success_dependency') is False
        and formal_recovery.get('metadata_lineage_registration_only') is True
        and type(formal_recovery.get('original_measured_development_asset_count')) is int
        and formal_recovery['original_measured_development_asset_count']==385
        and formal_recovery.get('measured_development_assets_unchanged') is True
        and formal_recovery.get('numeric_model_runtime_CV_or_native400_rerun') is False
        and type(formal_recovery.get('additional_lineage_registration_count')) is int
        and formal_recovery['additional_lineage_registration_count']==3,
        'actual_formal_metadata_failure_recovery_disclosure_required')
    need(formal_recovery.get('historical_failed_formal_jobs')==list(HISTORICAL_FORMAL_FAILURES)
        and formal_recovery.get('historical_formal_failure_exit_codes')==[78,78]
        and formal_recovery.get('historical_formal_failure_child_codes')==[78,78]
        and formal_recovery.get('all_historical_formal_failures_outside_success_closure') is True,
        'both_actual_formal_FAILED78_histories_required')
    cf=s.get('cf_guarded_reference_typing_disclosure',{})
    need(cf.get('corrected_folds')==5 and cf.get('original_guard_count_per_fold')==155
        and cf.get('code_guards_preserved_per_fold')==137
        and cf.get('exact_auxiliary_guarded_reference_evidence_per_fold')==18
        and cf.get('role_scope')=='original_CF_producer_guard_roles_not_claim_notebooks_nonexecutable'
        and cf.get('original_data_and_model_parents_preserved') is True
        and cf.get('all_guard_SHA_preserved') is True and cf.get('training_CV_or_native400_rerun') is False
        and cf.get('preparation_is_full_gate_proof') is False,
        'actual_CF_producer_guarded_reference_typing_required')
    preflight=s.get('full_lineage_preflight_disclosure',{})
    need(preflight.get('actual_checked_assets')==388 and preflight.get('actual_child_exit_codes')==[0,0,0]
        and all(type(code) is int for code in preflight['actual_child_exit_codes'])
        and preflight.get('actual_all_asset_bytes_checked') is True
        and preflight.get('stock_gate_sha256')==STOCK_GATE_SHA
        and preflight.get('preflight_receipt_sha256')==FULL_PREFLIGHT_RECEIPT_SHA
        and preflight.get('preflight_exit_sha256')==FULL_PREFLIGHT_EXIT_SHA
        and preflight.get('unlisted_numba_cache_files_preserved')==12
        and preflight.get('unlisted_numba_cache_bytes_preserved')==534849
        and preflight.get('listed_385_assets_unchanged') is True and preflight.get('files_deleted') is False
        and preflight.get('model_or_scientific_results_changed') is False,
        'actual_full388_preflight_and_exact_cache_preservation_required')
    for expected in (FULL_PREFLIGHT_RECEIPT_SHA,FULL_PREFLIGHT_EXIT_SHA):
        leaves=[name for name,row in rows.items() if row.get('sha256')==expected]
        need(leaves,'actual_full388_preflight_proof_leaf_missing')
        for name in leaves:committed(root,rows,name)
    committed(root,rows,'derived/formal_metadata_recovery_actual.json')
    committed(root,rows,'derived/cf_guarded_reference_typing_actual.json')
    committed(root,rows,'derived/final_lineage_preflight_actual.json')
    recovery=s.get('recovery_disclosure',{})
    need(recovery.get('historical_context_folds')==[0,1,2,3] and recovery.get('actually_restored_fold')==4
        and recovery.get('historical_contexts_relabelled_as_R8_execution') is False
        and recovery.get('historical_failed_job_is_success_dependency') is False
        and recovery.get('original_score_binding_omits_wrapper_sha256') is True
        and recovery.get('historical_forward_wrapper_sha256')=='c3881ed8bc8fda9882e2822a6763a3084fe43b49c2ecbfaa9875b36aeda96037'
        and recovery.get('new_forward_wrapper_sha256')=='79680a4dade1aaa963c59ab472c06dc7ec16d0aa57ab3d8b24539ca38b6414c1',
        'actual_historical_recovery_disclosure_required')
    fm=committed(root,rows,original['formal_bundle']['formal_manifest_archive_path']);formal=read(fm)
    need(sha(fm)==s.get('formal_manifest_sha256')==original['formal_bundle']['formal_manifest_sha256']
        and formal.get('release_stage')=='formal' and formal.get('formal_release_evidence_verified') is True
        and formal.get('candidate_count')==4236694,'actual_formal_catalogue_required')
    native={n:read(committed(root,rows,NATIVE+n)) for n in
        ('stage5_offline_inference_report.json','native400_actual_proof.json','probe_receipt.json')}
    n=native['stage5_offline_inference_report.json'];proof=native['native400_actual_proof.json'];probe=native['probe_receipt.json']
    val=n.get('submission_validation',{});assertions=val.get('assertions',{})
    need(n.get('status')=='STAGE5_FULL_INFERENCE_COMPLETED' and n.get('test_molecules')==400
        and n.get('actual_inference_molecules')==400 and n.get('fallback_molecules')==0
        and n.get('all_current_test_molecules_inferred') is True and n.get('public_commit_shortcut_used') is False
        and n.get('actual_cuda_scoring_verified') is True and number(n.get('elapsed_seconds'),high=float('inf')) and n['elapsed_seconds']>0
        and val.get('all_passed') is True and val.get('assertions_count')==10 and len(assertions)==10
        and all(v is True for v in assertions.values()) and n.get('execution_environment',{}).get('python_target_executed')=='3.13'
        and n.get('execution_environment',{}).get('system_cuda_torch_preserved') is True,
        'actual_native400_full_CUDA_10_assertions_required')
    need(proof.get('status')=='STAGE5_ACTUAL_400_NATIVE_OFFLINE_INFERENCE_VERIFIED' and proof.get('actual_400_assertions_passed') is True
        and proof.get('child_exit_code')==0 and proof.get('native_network_isolation_verified') is True
        and proof.get('fresh_learned_scores_executed_on_actual_cuda') is True
        and proof.get('inference_report_sha256')==sha(root/(NATIVE+'stage5_offline_inference_report.json'))
        and probe.get('status')=='STAGE5_FULL400_REPLAY_COMPLETED' and probe.get('actual_molecules')==400
        and probe.get('actual_native_ip_isolation_verified') is True and probe.get('actual_spawn_inheritance_verified') is True
        and probe.get('native_guard_proof_sha256')==sha(root/(NATIVE+'native400_actual_proof.json')),
        'actual_native_guard_and_spawn_proof_required')
    chemistry=proof.get('chemistry_execution_validation',{})
    need(chemistry.get('validated') is True and chemistry.get('requested_workers')==20
        and chemistry.get('actual_initialized_worker_count')==20 and chemistry.get('start_method')=='spawn'
        and chemistry.get('tasks_submitted')==800 and chemistry.get('tasks_completed')==800
        and chemistry.get('failures')==0 and chemistry.get('all_worker_mmaps_readonly') is True,
        'actual_AutoDL_native400_20_worker_timing_scope_required')
    return {'receipt':receipt,'metrics':m,'cohorts':c,'commitments':s,'native':n,'native_proof':proof,
        'manifest_sha256':sha(root/'return_manifest.json'),'public_manifest_sha256':sha(pub/'payload_manifest.json'),
        'deployment_recovery':deployment,'formal_recovery':formal_recovery,
        'cf_typing':cf,'full_lineage_preflight':preflight}

def kaggle_contract(k,formal_sha):
    if k is None:return None
    need(k.get('dataset_ref')==DATASET and k.get('dataset_version')==1 and k.get('candidate_count')==4236694
        and k.get('formal_manifest_sha256')==formal_sha and k.get('private') is True and k.get('enable_gpu') is True
        and k.get('enable_internet') is False and k.get('hidden_full_pipeline_required') is True
        and k.get('hidden400_execution_claimed') is False and k.get('ordinary_csv_upload_performed') is False,
        'actual_Stage5_code_controller_public_summary_required')
    if 'kernel_ref' in k:need(k['kernel_ref']==KERNEL,'wrong_kernel_identity')
    if 'kernel_version' in k:need(type(k['kernel_version']) is int and k['kernel_version']>0,'actual_kernel_version_required')
    status=k.get('submission_status');need(status in (None,'PENDING','COMPLETE','ERROR'),'actual_submission_status_required')
    if status=='COMPLETE' and k.get('public_score') not in (None,''):
        score=k['public_score']
        try:value=float(score)
        except (TypeError,ValueError,OverflowError):raise Rejected('finite_official_LB_required') from None
        need(type(score) in (str,int,float) and number(value) and k.get('kernel_status')=='COMPLETE'
            and type(k.get('submission_ref')) is int and k['submission_ref']>0 and k['submission_ref']!=59483535
            and k.get('actual_inference_molecules')==3 and k.get('fallback_molecules')==397
            and k.get('assertions_count')==10,'complete_actual_new_submission_and_Public3_required')
        need(k.get('kernel_ref')==KERNEL and type(k.get('kernel_version')) is int,'actual_code_version_identity_required')
    else:need(k.get('public_score') in (None,''),'pending_or_error_is_not_actual_score')
    return k

def fmt(x):return '—' if x is None else f'{x:.6f}'
def passed(x):return '达标' if x else '未达标'

def render(verified, *, as_of, kaggle=None):
    when=datetime.fromisoformat(as_of.replace('Z','+00:00'));need(when.tzinfo is not None,'explicit_timezone_required')
    stamp=when.astimezone(ZoneInfo('Asia/Shanghai'));date=stamp.date().isoformat()
    m,c,s,n=(verified[k] for k in ('metrics','cohorts','commitments','native'))
    k=kaggle_contract(kaggle,s['formal_manifest_sha256']);scored=k is not None and k.get('submission_status')=='COMPLETE' and k.get('public_score') not in (None,'')
    primary=m['methods'][PRIMARY];q=m['quality_targets'];top=m['top30_validation']
    lines=['# Stage 5 实际评测与交付报告','',f'更新时间：{stamp.isoformat(timespec="seconds")}（Asia/Shanghai）。',
        '',f'完整五折验证已核验：1,250 个唯一分子、其中 250 个 NP、2,000 个查询视图、28,000 行匿名 OOF；缺失真值候选和空池均计零。五折神经模型各续训 3 epochs；正式库为 4,236,694 个混合来源结构（原 4,230,315 个保留，新增 6,379 个 PubChem 身份）。',
        '',f'最终采用的 LightGBM／CatBoost 50/50 融合（带 lib_guard）在 EXPANDED 的 MRR@25 为 **{fmt(primary["expanded"]["mrr_at_25"])}**，NP 假设加权 MRR@25 为 **{fmt(primary["np"]["realistic_np_mrr_at_25"])}**。']
    if scored:lines+=['',f'本轮 Stage 5 正式提交 **{k["submission_ref"]}** 已由控制器取得平台 COMPLETE，实际公开 LB 为 **{float(k["public_score"]):.6g}**。']
    else:lines+=['','本快照尚无已核验的 Stage 5 正式线上分数；历史 Stage 4 提交 59483535 的 LB 0.215 仅作历史对照。']
    lines+=['','## 五折与 NP 三视图','',
        '三个 NP 视图对同一组 250 个分子作不同反事实掩码，并非互斥的比赛 Class 成员。0.17／0.50／0.33 为用户提出的权重假设，不是已验证的隐藏分布。EXPANDED 的分母为 1,250，每个 NP 视图的分母均为 250。',
        '','| 方法 | EXPANDED MRR@25 | Recall@1 | Recall@25 | NP1 MRR | NP2 MRR | NP3 MRR | 假设加权 NP MRR |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    ledger=[]
    for method in METHODS:
        z=m['methods'][method];ex=z['expanded'];np=z['np'];vals=[ex['mrr_at_25'],ex['recall_at_1'],ex['recall_at_25'],*(np['views'][v]['mrr_at_25'] for v in VIEWS),np['realistic_np_mrr_at_25']]
        lines.append('| '+method+' | '+' | '.join(fmt(x) for x in vals)+' |')
        notes=('Actual independently verified anonymous OOF aggregates; unique_molecules=1250; NP_molecules=250; query_views=2000; '
            'five reporting folds; NP views are three counterfactual masks over the same250, not disjoint class membership; '
            'class-membership columns intentionally empty; NP_weights=0.17/0.50/0.33 user hypothesis; '
            'not strict nested or unbiased; outer-training base features may be in-sample; single-fold OOF to five-fold ensemble production shift; '
            +'; '.join(v+'_MRR25='+repr(np['views'][v]['mrr_at_25']) for v in VIEWS)
            +'; anonymous_oof_sha256='+m['anonymous_oof_sha256']+'; actual_cv_report_sha256='+m['actual_cv_report_sha256'])
        row=dict.fromkeys(LEDGER_FIELDS,None);row.update(timestamp=date,stage=5,exp_name='stage5-20261207/r8-recovery/'+method,
            val_mrr25_all=ex['mrr_at_25'],val_recall1=ex['recall_at_1'],val_recall25=ex['recall_at_25'],notes=notes);ledger.append(row)
    lines+=['','CV 每次只用该持出折的基模型；树的训练分子可能已参与对应基模型训练，存在 in-sample／held-out 特征分布偏差。生产使用五折神经集成，另有 OOF 到生产的分布变化。本评测不称 strict nested 或无偏估计。',
        '','## 质量目标与消融','',
        '| 目标 | 实测 | 结果 |','| --- | ---: | --- |',
        f'| NP2 cosine_only >0.20 | {fmt(m["methods"]["cosine_only"]["np"]["views"][VIEWS[1]]["mrr_at_25"])} | {passed(q["np2_cosine_over_020"])} |',
        f'| NP2 fingerprint_only >0.12 | {fmt(m["methods"]["fingerprint_only"]["np"]["views"][VIEWS[1]]["mrr_at_25"])} | {passed(q["np2_fingerprint_over_012"])} |',
        f'| 带门控 LightGBM 在三个 NP 视图均胜过本批全部单通道 | 三视图严格逐一比较 | {passed(q["all_three_np_classes_beat_all_single_channels"])} |',
        '','| 移除通道后重拟合 | 视图 | Full−Removed 配对 MRR 差 | 改善／下降／相同 |','| --- | --- | ---: | ---: |']
    for removed in ('lgbm_without_forward','lgbm_without_pubchem'):
        for view in ('EXPANDED',*VIEWS):
            a=m['paired_feature_removal_ablations'][removed]['views'][view]
            lines.append(f'| {removed} | {view} | {a["mean_paired_rr_delta_full_minus_removed"]:+.6f} | {a["improved"]}／{a["declined"]}／{a["tied"]} |')
    lines+=['','消融复用相同已生成 Top-K 候选池，再移除特征重拟合；没有独立重建“不用该模块”的候选池，不作因果归因。负差值如实保留。',
        '','## LightGBM 实测 Top-30','',
        '| 排名 | 特征 | Gain | Split |','| ---: | --- | ---: | ---: |']
    for i,r in enumerate(top['global_top30'],1):lines.append(f'| {i} | {r["feature"]} | {r["gain"]:.6f} | {r["split"]} |')
    lines+=['','以上为实际树模型报告的全局 Top-30；控制端核验每折 Top-30 的形状、顺序和全局 gain 上下界。每折截断表不一定覆盖全部 79 个特征，不能一概声称控制端重算了全部 79 项重要性总和。',
        '','## 外部预训练参考队列','',
        '| 公开参考集合 | NP seen | NP unseen | unseen <50 | unseen 融合加权 MRR |','| --- | ---: | ---: | --- | ---: |']
    for name in COHORTS:
        p=c['cohorts'][name]['NP'];u=p['unseen_reference']
        lines.append(f'| {name} | {p["seen_reference"]["molecules"]} | {u["molecules"]} | {"是" if u["small_sample"] else "否"} | {fmt(u["methods"][PRIMARY]["user_weighted_np_mrr_at_25"])} |')
    lines+=['','seen／unseen 只表示公开参考快照中的身份成员关系，11 组集合互有重叠，并非真实历史 checkpoint 训练／选模暴露清单。小样本不能支持稳定泛化或因果结论；空组显示“—”，不冒充零分。这些标签只用于评后分层，没有进入训练或生产特征。',
        '','## 原生 400 题与 Kaggle','',
        f'AutoDL 原生 Python 3.13、20 个 CPU worker 配置下真实完整推理 400／400，CUDA 学习分数实际执行，保底 0；OS 层 AF_INET／AF_INET6 拒绝及 spawn 继承证明通过，十项格式断言全部通过。推理报告内计时为 **{n["elapsed_seconds"]:.3f} 秒（{n["elapsed_seconds"]/60:.2f} 分钟）**，此为 AutoDL 的 20-worker 实测，不等于 Kaggle 4 核 CPU／T4 全量计时，也不表示持续占满 20 核；控制端核的是原始生产者证据及其 SHA，没有重新执行 400 题或返回含测试 ID 的提交表。']
    if k is None:lines+=['','Kaggle Public3／正式提交尚待执行；不能据此声称 T4 全 400 题 <=45 分钟。']
    else:
        if k.get('kernel_status')=='COMPLETE' and k.get('actual_inference_molecules')==3 and k.get('fallback_molecules')==397:
            lines+=['',f'Kaggle Notebook v{k.get("kernel_version")} 已 COMPLETE：3 个真实 GPU 推理分子＋397 个公开占位格式保底；这不是 400 题模型评测。正式代码重跑策略要求全部真实测试 ID 走完整管线，不把保底表作普通 CSV 提交。']
            if number(k.get('whole_notebook_elapsed_seconds'),high=float('inf')):lines.append(f'Public3 Notebook 实测总计时 {k["whole_notebook_elapsed_seconds"]:.3f} 秒。')
            if number(k.get('projected_400_seconds'),high=float('inf')):lines.append(f'3 题线性外推 400 题为 {k["projected_400_seconds"]/60:.2f} 分钟，仅为外推；隐藏全量耗时仍未经控制端独立核验，不能判定 <=45 分钟目标达标。')
        else:lines+=['','Kaggle 尚无已核验 Public3 COMPLETE 结果；正式评分未完成。']
        if scored:
            row=dict.fromkeys(LEDGER_FIELDS,None);row.update(timestamp=date,stage=5,exp_name='stage5-20261207/kaggle-public3-hidden-full',lb_score=float(k['public_score']),
                notes=f'Actual Stage5 CodeCompetitionSubmit; submission_id={k["submission_ref"]}; kernel_ref={KERNEL}; kernel_version={k["kernel_version"]}; Dataset_version=1; status=COMPLETE; real_GPU_queries=3; public_placeholder_format_fallback=397; ten format assertions; ordinary_csv_upload=false; hidden400 execution/time not independently verified; formal_manifest_sha256={s["formal_manifest_sha256"]}; date_timezone=Asia/Shanghai');ledger.append(row)
    deployment=verified['deployment_recovery'];notice=deployment['license_supplement']
    lines+=['','## 部署补件与失败历史','',
        '原 runtime-v2 的 build-dev 因冻结源码包漏收扩展名为空的 LICENSE 通知文件而实际 FAILED／1／child1；失败记录原样保留，未纳入成功依赖闭包。这不是模型训练或五折 CV 失败。新 runtime-v3／formal-v5 使用独立、Git 来源固定的 LICENSE 补件；原 347 文件源码 inventory 与数值代码／模型字节不变，不重训，也不重复 CV。',
        '',f'补件为 LICENSE，1,085 字节，SHA-256 `{LICENSE_SHA}`；实际安装回执 SHA-256 `{notice["actual_installation_receipt_sha256"]}`。完整回传验证器已闭合原失败、补件安装与新部署阶段；不能把旧 FAILED 改写为成功。']
    lines+=['','## 正式资产审计的来源登记恢复','',
        '原 formal-v3 的 machine-gate 因 3 项已测开发包资产缺少来源登记而实际 FAILED／78／child78；原始失败回执保留，未进入新成功依赖闭包。补齐登记的是两份作者配置／requirements 源文件及真实参考身份键生成证明，不是新增或改写模型／运行时资产。',
        '', '该轮只追加这 3 项来源登记；原已测开发包仍为 385 项资产，字节不变，已完成的五折 CV 与原生 400 题未重跑。完整回传验证器已核对旧失败历史、补全后的来源上下文与同一实测开发资产表；不能以登记修复把旧 FAILED 改写成成功。']
    lines+=['','## 最终完整来源预检与辅助引用登记','',
        '随后 formal-v4 的 machine-gate 也实际 FAILED／78／child78，原始失败同样保留在成功闭包之外。最终 formal-v5 对接了补全的来源登记：每折原 155 项 CF producer guard 全部保留 SHA，其中 137 项 code guard、18 项按原 producer 契约登记为 guarded-reference 辅助 evidence。辅助 evidence 包含 Notebook；这是本次来源审计角色，不声称 Notebook 文件本身不可执行。原数据与模型祖先不改写，也不重训或重跑 CV／原生 400 题。',
        '', f'最终完整来源预检实际覆盖 **388 项资产全部字节**，三阶段 child exit codes 均为 0；使用未修改的 stock gate `{STOCK_GATE_SHA}`。准备或类型登记本身不算完整预检成功，结论来自独立实际回执 `{FULL_PREFLIGHT_RECEIPT_SHA}` 及退出证明 `{FULL_PREFLIGHT_EXIT_SHA}`。',
        '', '预检前发现的 12 个未列入资产表的 Numba 编译缓存（共 534,849 字节）已按原 inode 与全部字节精确保全至包外，未销毁缓存数据；原列明的 385 项资产及模型／科学结果不变。该缓存保全不等于更改或重算已测模型、候选库、全库嵌入或评分。最终回传验证器闭合了所有失败历史、原登记到 CF 辅助引用登记的来源链和实际预检证明。']
    lines+=['','## 来源与恢复边界','',
        'HMDB 新增 0、未获逐条白名单的新外部 GNPS 新增 0；官方训练输入原有 GNPS 不改写。MassBank 接受池 7,013 条，实际可用索引谱 6,706 张；不将两者混用。库是混合来源结构库，新增 PubChem 身份为 6,379，不能表述为纯天然产物或千万库。',
        '', '使用主办允许的 MSG ICEBERG／GLACIER 权重，不使用 NIST23 权重；其历史 CE 标签含已披露的间接 NIST 背景，且历史训练身份清单未知，因此不能声称任何历史间接 NIST 影响为零。',
        '', '原 ICEBERG 空根结构失败记录保留。R8 使用原字节 F0–3 上下文及回执，并由未改动收集器校验完整绑定；F4 在新 wrapper 下实际补算。旧绑定未含 wrapper SHA 的限制明确披露。6 个有效 ICEBERG 旧／新 GPU 对照和 6 个 GLACIER 控制仅支持有限样本的兼容结论；旧四折没有重标为 R8 执行。',
        '', '归档、Dataset READY 与科学证据已由完整小回传验证；本报告不提供 AutoDL 平台停机／停费证明或 Git 推送证明。关机命令回执、连接不可达、平台电源状态必须分别记录，网关 404 不等于停费。',
        '','## 字节承诺','', '| 证据 | SHA-256 |','| --- | --- |',
        f'| 正式 bundle manifest | `{s["formal_manifest_sha256"]}` |',
        f'| 私有小回传 archive | `{s["private_archive_sha256"]}` |',
        f'| 私有小回传 manifest | `{s["private_manifest_sha256"]}` |',
        f'| 原始完整 CV 报告 | `{m["actual_cv_report_sha256"]}` |',
        f'| 公开匿名 OOF | `{m["anonymous_oof_sha256"]}` |',
        f'| 公开 payload manifest | `{verified["public_manifest_sha256"]}` |',
        '', '渲染器只读取已验证证据并生成草案，不执行训练、推理、API 提交、关机或 Git。']
    return {'report':'\n'.join(lines)+'\n','leaderboard_rows':ledger,'as_of_Asia_Shanghai':stamp.isoformat(),
        'kaggle_actual_score_included':scored}

def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--verified-root',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--as-of',required=True,help='Explicit timezone-aware actual observation timestamp')
    p.add_argument('--kaggle-public-summary',type=Path);a=p.parse_args(argv)
    value=render(load_verified(a.verified_root),as_of=a.as_of,kaggle=read(a.kaggle_public_summary) if a.kaggle_public_summary else None)
    need(not a.output_dir.exists(),'fresh_draft_output_directory_required');a.output_dir.mkdir(mode=0o700,parents=True)
    outputs={'stage5_clean_report.draft.md':value['report'].encode(),
        'leaderboard_rows.draft.json':(json.dumps({'fields':LEDGER_FIELDS,'rows':value['leaderboard_rows']},indent=2,allow_nan=False)+'\n').encode()}
    for name,data in outputs.items():
        q=a.output_dir/name
        with q.open('xb') as f:f.write(data)
        q.chmod(0o600)
    receipt={'status':'ACTUAL_VERIFIED_EVIDENCE_RENDERED_AS_DRAFT_ONLY','as_of_Asia_Shanghai':value['as_of_Asia_Shanghai'],
        'input_verified_return_receipt_sha256':sha(a.verified_root/'verified_return_receipt.json'),
        'renderer_source_sha256':sha(__file__),'kaggle_actual_score_included':value['kaggle_actual_score_included'],
        'actual_CV_or_inference_or_API_or_power_or_Git_executed':False,
        'files':[{'path':name,'size_bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()} for name,data in sorted(outputs.items())]}
    q=a.output_dir/'render_receipt.json';q.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n');q.chmod(0o600)
    print(json.dumps({'status':receipt['status'],'drafts':len(outputs),'LB_included':value['kaggle_actual_score_included']}));return 0

if __name__=='__main__':raise SystemExit(main())
