"""Private fixed-prior experiment runtime; no action occurs on import.

All source modules, model bundles and actual diagnostic evidence are injected.
The original complete pipeline runs once on the shared quality view; Stage5 then
scores its cached candidates and pure 6P/STRAT/C2 replay produces the experiment.
There is no CV dataset, target label, API, or submission operation here.
"""
from __future__ import annotations

import csv
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time

MANIFEST_SHA256='6c48fc79ba12144c9b078ff8b26a4a46ac9cab95138d80ace38045a12e4ffea1'
OBSERVED_COLUMNS=frozenset(('molecule_id','spectrum_id','ms2_mzs','ms2_normalized_intensities',
    'base_peak_intensity','adduct','ionization_mode','instrument_type','precursor_mz',
    'collision_energy_ev','collision_energy_orig','collision_energy_orig_units'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read_lists(path):
    with Path(path).open(newline='') as stream:
        reader=csv.DictReader(stream)
        if reader.fieldnames!=['molecule_id','smiles']:
            raise ValueError('Two exact competition output columns are required')
        rows=list(reader)
    ids=[row['molecule_id'] for row in rows]
    if len(ids)!=len(set(ids)):
        raise ValueError('Repeated prediction IDs')
    return {row['molecule_id']:[s for s in row['smiles'].split(';') if s] for row in rows}


def create_shared_view(official_dir, output_dir, *, quality_module, expected_queries=400):
    """Actually prune only reliable outlier rows, retaining every current test ID."""
    import pyarrow.parquet as pq
    official_dir,output_dir=map(Path,(official_dir,output_dir))
    paths={name:official_dir/name for name in ('train.parquet','test.parquet','sample_submission.csv')}
    if any(not path.is_file() for path in paths.values()) or output_dir.exists():
        raise ValueError('Current official inputs and a fresh shared test view are required')
    original=pq.read_table(paths['test.parquet'])
    original_ids=set(map(str,original.column('molecule_id').to_pylist()))
    if len(original_ids)!=expected_queries:
        raise ValueError('The complete current test cohort must be processed')
    filtered,quality=quality_module.prune_arrow_table(original)
    remaining=set(map(str,filtered.column('molecule_id').to_pylist()))
    if remaining!=original_ids:
        raise ValueError('Quality pruning removed a current molecule')
    output_dir.mkdir(parents=True,exist_ok=False)
    pq.write_table(filtered,output_dir/'test.parquet',compression='zstd')
    for name in ('train.parquet','sample_submission.csv'):
        (output_dir/name).symlink_to(paths[name].resolve())
    if not (output_dir/'train.parquet').samefile(paths['train.parquet']):
        raise ValueError('Production must retain the original full training reference file')
    report={'format':'stage6b-production-shared-input-view-v1','test_molecules':len(original_ids),
        'original_test_spectra':original.num_rows,'effective_test_spectra':filtered.num_rows,
        'actual_removed_spectra':original.num_rows-filtered.num_rows,
        'application':'actual_row_pruning_not_0.1_aggregation',
        'all_current_molecule_ids_preserved':True,'train_reference_samefile':True,
        'production_reference_identities_removed':False,
        'source_test_sha256':sha(paths['test.parquet']),
        'effective_test_sha256':sha(output_dir/'test.parquet'),
        'source_train_sha256':sha(paths['train.parquet']),
        'source_sample_sha256':sha(paths['sample_submission.csv']),
        'quality_report':quality,'new_250_np_validation_run':False}
    (output_dir/'shared_input_report.json').write_text(json.dumps(report,sort_keys=True,allow_nan=False)+'\n')
    return report


def gpu_probe():
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count()!=2:
        raise RuntimeError('Two actual Kaggle CUDA devices are required')
    result=[]
    for index in range(2):
        name=torch.cuda.get_device_name(index)
        if 'T4' not in name:
            raise RuntimeError('The fixed-prior runtime is budgeted for two actual T4s')
        with torch.cuda.device(index),torch.inference_mode():
            value=torch.arange(64,device=f'cuda:{index}',dtype=torch.float32).reshape(8,8)
            checksum=float((value@value.T).sum().item())
            if not math.isfinite(checksum) or checksum<=0:
                raise RuntimeError('Actual device matmul failed')
            del value
        result.append({'device':f'cuda:{index}','name':name,'actual_matmul_completed':True,
                       'probe_checksum':checksum,'capability':list(torch.cuda.get_device_capability(index))})
    return result


def requests_from_cache(cache, test_path, *, expected_queries=400):
    import pyarrow.parquet as pq
    ids=cache['query_order']
    if len(ids)!=expected_queries or len(set(ids))!=expected_queries:
        raise ValueError('The actual baseline cache does not cover every current molecule')
    source=pq.ParquetFile(test_path)
    columns=[name for name in source.schema_arrow.names if name in OBSERVED_COLUMNS]
    groups={mid:[] for mid in ids}
    for batch in source.iter_batches(columns=columns,batch_size=256):
        for row in batch.to_pylist():
            mid=str(row['molecule_id'])
            if mid not in groups:
                raise ValueError('The baseline and actual test view have different molecule IDs')
            groups[mid].append(row)
    requests=[]
    for mid in ids:
        if mid not in cache['scored_candidates']:
            continue
        candidates=[]
        for field in ('scored_candidates','fc_candidates','pre_e160_lists'):
            source_candidates=cache[field].get(mid,[])
            if len(source_candidates)>40:
                raise ValueError('Actual cached candidate pool exceeds the fixed Top-40 budget')
            for smiles in source_candidates:
                if not isinstance(smiles,str) or not smiles:
                    raise ValueError('The cached candidate has no serialized SMILES')
                if smiles not in candidates:
                    candidates.append(smiles)
        if not 1<=len(candidates)<=40 or not 1<=len(groups[mid])<=16:
            raise ValueError('Every molecule needs its actual 1..40 candidates and 1..16 observed spectra')
        requests.append({'molecule_id':mid,'spectra':groups[mid],
            'candidates':[{'candidate_id':str(i),'smiles':smiles} for i,smiles in enumerate(candidates)]})
    return requests


def score_five_fold_ensemble(requests, *, adapter_class, bundle_root, expected_manifest_sha256=MANIFEST_SHA256):
    import torch
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    adapter=adapter_class.from_bundle(bundle_root,expected_manifest_sha256=expected_manifest_sha256,
        device='cuda:1',query_batch_size=4)
    original_loader=adapter.fold_loader
    loaded=[]
    def measured_loader(fold,device):
        nn,cf=original_loader(fold,device)
        for component,model,provenance in (('spectrum',nn.spectrum,nn.provenance),
                ('molecular',nn.molecular,nn.provenance),('formula',cf.model,cf.provenance)):
            row={'fold':fold,'component':component,'parameter_count':sum(p.numel() for p in model.parameters()),
                'floating_parameter_dtypes':sorted({str(p.dtype) for p in model.parameters() if p.is_floating_point()}),
                'tensor_devices':sorted({str(p.device) for p in [*model.parameters(),*model.buffers()]}),
                'checkpoint_sha256':provenance['checkpoint_sha256'],'forward_calls':0,
                'forward_calls_in_inference_mode':0,'forward_calls_without_cuda_autocast':0}
            def check_forward(_model,_args,row=row):
                row['forward_calls']+=1
                row['forward_calls_in_inference_mode']+=int(torch.is_inference_mode_enabled())
                row['forward_calls_without_cuda_autocast']+=int(not torch.is_autocast_enabled())
                if not torch.is_inference_mode_enabled() or torch.is_autocast_enabled():
                    raise RuntimeError('The fixed-prior experiment requires actual FP32 inference-mode execution')
            model.register_forward_pre_hook(check_forward)
            loaded.append(row)
        return nn,cf
    adapter.fold_loader=measured_loader
    started=time.monotonic()
    try:
        rows=adapter.score_requests(requests)
        torch.cuda.synchronize(1)
        report=dict(adapter.last_report)
    finally:
        del adapter
        gc.collect()
    if report.get('folds')!=list(range(5)) or report.get('molecules')!=len(requests) or report.get('cuda_used')is not True:
        raise RuntimeError('The entire cohort must complete all five GPU model pairs')
    if len(loaded)!=15 or any(row['forward_calls']<1 or row['forward_calls_in_inference_mode']!=row['forward_calls']
            or row['tensor_devices']!=['cuda:1'] or row['floating_parameter_dtypes']!=['torch.float32'] for row in loaded):
        raise RuntimeError('The actual five-fold CUDA forward audit is incomplete')
    by_id={row['molecule_id']:row for row in rows}
    if len(by_id)!=len(requests):
        raise RuntimeError('Model scoring omitted or repeated a current molecule')
    lookup={}
    constant_formula=0
    for request in requests:
        mid=request['molecule_id'];result=by_id[mid]
        if (result['candidate_ids']!=[r['candidate_id']for r in request['candidates']] or
                result['smiles']!=[r['smiles']for r in request['candidates']]):
            raise RuntimeError('The actual model output lost candidate identity or row order')
        values={};formula_values=[]
        for i,item in enumerate(request['candidates']):
            weighted=denominator=0.
            for field,flag in (('z_ours_spec','spec_available'),('z_ours_formula','formula_available')):
                if result[flag][i]:
                    value=float(result[field][i])
                    if not math.isfinite(value):
                        raise RuntimeError('An available neural/formula score is nonfinite')
                    weighted+=.5*value;denominator+=.5
                    if field=='z_ours_formula':formula_values.append(value)
            if denominator:values[item['smiles']]=weighted/denominator
        if formula_values and max(formula_values)-min(formula_values)<=1e-9:
            constant_formula+=1
        lookup[mid]=values
    return {'ours_scores':lookup,'raw_outputs':rows,'adapter_report':report,
        'actual_gpu_forward_audit':loaded,'scoring_elapsed_seconds':time.monotonic()-started,
        'formula_querywise_constant_queries':constant_formula,
        'neural_scored_queries':sum(any(row['spec_available']) for row in rows),
        'unsupported_query_ids':[row['molecule_id']for row in rows if not any(row['spec_available'])],
        'runtime_environment':{'python_version':sys.version,'torch_version':torch.__version__,
            'torch_file':str(Path(torch.__file__).resolve()),'torch_cuda_version':torch.version.cuda,
            'actual_cuda_available':torch.cuda.is_available(),'actual_cuda_device_count':torch.cuda.device_count(),
            'predictor_device':'cuda:1','torch_matmul_precision':torch.get_float32_matmul_precision()},
        'CF_within_same_formula_isomer_information_claimed':False,
        'combination':'fixed availability-normalized 0.5*spec_z + 0.5*formula_z; separate fold scores averaged by adapter'}


def run_fusion(scope, *, modules, bundle_root, diagnostic, adapter_source_sha256,
               input_report, original_test_path, effective_test_path, output_dir='/kaggle/working',
               diagnostic_provider='kaggle_t4x2', diagnostic_qualification=None):
    """Produce predictions and raw evidence; the separate validator gates release."""
    output_dir=Path(output_dir)
    hooks,counterfactual,adapter_module=(modules[name] for name in ('fusion_hooks.py','counterfactual.py','ours_adapter.py'))
    if diagnostic_provider=='kaggle_t4x2':
        if diagnostic_qualification is not None:raise ValueError('Unexpected T4 diagnostic qualification')
        activation=hooks.require_fixed_prior_diagnostic(diagnostic,
            expected_adapter_sha256=adapter_source_sha256,expected_manifest_sha256=MANIFEST_SHA256)
    elif diagnostic_provider=='autodl_rtx_pro_6000':
        activation=hooks.require_fixed_prior_autodl_diagnostic(diagnostic,diagnostic_qualification,
            expected_adapter_sha256=adapter_source_sha256,expected_manifest_sha256=MANIFEST_SHA256)
    else:raise ValueError('Unrecognized diagnostic provider')
    policy=hooks.FusionPolicy(enabled=True,validation_mode='fixed_prior_online_experiment',
        negative_weight=.15,positive_weight=.08,c2_veto_margin=1.,c2_priority_weight=0.)
    cache=scope.get('_S6B_REPLAY_CACHE');native=scope.get('_S6B_RERANK_MULTI')
    if not isinstance(cache,dict) or not callable(native):
        raise RuntimeError('The complete same-run baseline cache is missing')
    run_id=scope.get('_S6B_RUN_ID')
    if (not isinstance(run_id,str) or not run_id or cache.get('run_id')!=run_id or
            cache.get('source_test_sha256')!=sha(original_test_path) or
            cache.get('effective_test_sha256')!=sha(effective_test_path)):
        raise RuntimeError('Cached model scores are not bound to this actual run and current input files')
    baseline_path=output_dir/'baseline_same_run.csv'
    shutil.copyfile(output_dir/'submission.csv',baseline_path)
    actual_baseline=read_lists(baseline_path)
    main_receipt_path=output_dir/'execution_receipt.json'
    main_receipt=json.loads(main_receipt_path.read_text())
    if main_receipt.get('processed_molecules')!=400 or main_receipt.get('is_full_run')is not True:
        raise RuntimeError('The original main pipeline did not actually process all current 400 molecules')
    fallback_path=output_dir/'stage6b_production/baseline_fallback_actual.json'
    fallback=json.loads(fallback_path.read_text())
    fallback_ids=fallback.get('fallback_molecule_ids')
    if (fallback.get('format')!='stage6b-baseline-fallback-events-v1' or
            fallback.get('actual_fill_operations_observed')is not True or
            fallback.get('fresh_current_run_counters')is not True or not isinstance(fallback_ids,list) or
            len(fallback_ids)!=len(set(fallback_ids)) or not set(fallback_ids)<=set(cache['query_order']) or
            fallback.get('count')!=len(fallback_ids)):
        raise RuntimeError('The actual original fallback-fill events were not measured')
    snapshots={name:read_lists(output_dir/name) for name in ('submission_before_vt.csv',
        'submission_pre_apex_extlib.csv','submission_pre_uniq.csv','submission_pre_overlay.csv')}
    formula_fn,key_fn=scope['_c2_chem']()
    kwargs={'rerank_multi':native,'formula_fn':formula_fn,'key_fn':key_fn,'policy':policy,
        'mix_channels':hooks.add_orthogonal_channel,'heterogeneous_guard':hooks.c2_heterogeneous_guard,
        'orthogonal_reranker':hooks.rerank_with_orthogonal,'actual_baseline':actual_baseline}
    # Establish exact replay before spending any additional GPU inference time.
    counterfactual.replay_experiment(cache,{},snapshots,**kwargs)
    requests=requests_from_cache(cache,effective_test_path)
    if not requests:
        raise RuntimeError('No original eligible Top-K queries exist; a nonzero fixed-prior experiment is impossible')
    scored=score_five_fold_ensemble(requests,adapter_class=adapter_module.Stage5TopKAdapter,bundle_root=bundle_root)
    experiment=counterfactual.replay_experiment(cache,scored['ours_scores'],snapshots,**kwargs)
    predictions=experiment['fusion_with_veto']
    tmp=output_dir/'submission.stage6b-tmp.csv'
    with tmp.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['molecule_id','smiles']);writer.writeheader()
        for mid in cache['query_order']:
            writer.writerow({'molecule_id':mid,'smiles':';'.join(predictions[mid])})
    tmp.replace(output_dir/'submission.csv')
    raw_path=output_dir/'stage6b_stage5_ensemble_scores.json'
    raw_path.write_text(json.dumps(scored,sort_keys=True,allow_nan=False)+'\n')
    counter_path=output_dir/'stage6b_counterfactual_same_run.json'
    counter_path.write_text(json.dumps(experiment,sort_keys=True,allow_nan=False)+'\n')
    evidence={'format':'stage6b-production-fixed-prior-evidence-v1','run_id':run_id,
        'source_test_sha256':sha(original_test_path),'effective_test_sha256':sha(effective_test_path),
        'baseline_csv_sha256':sha(baseline_path),'prediction_csv_sha256':sha(output_dir/'submission.csv'),
        'baseline_cache':cache,'baseline_cache_path':str(output_dir/'stage6b_production/e160_cache.json'),
        'pure_baseline_replay_matched':experiment['audit']['actual_baseline_reproduced'],
        'adapter_report':scored['adapter_report'],'processed_query_ids':cache['query_order'],
        'runtime_environment':scored['runtime_environment'],
        'actual_gpu_forward_audit':scored['actual_gpu_forward_audit'],'gpus':scope['_S6B_GPU_PROBE'],
        'counterfactual':experiment,'counterfactual_path':str(counter_path),'counterfactual_sha256':sha(counter_path),
        'raw_ensemble_scores_sha256':sha(raw_path),'ensemble_scores_path':str(raw_path),'activation':activation,
        'shared_input_report':input_report,'new_250_np_validation_run':False,
        'fixed_policy':{'ICE_present_weight':policy.positive_weight,'ICE_absent_weight':policy.negative_weight,
            'C2_veto_margin':policy.c2_veto_margin,'C2_priority_weight':policy.c2_priority_weight},
        'public_commit_shortcut_used':False,'actual_inference_molecules':main_receipt['processed_molecules'],
        'fallback_molecules':len(fallback_ids),'baseline_fallback_actual_path':str(fallback_path),
        'baseline_fallback_actual':fallback,'baseline_fallback_actual_sha256':sha(fallback_path),
        'final_singleton_small_structure_rows':sum(len(row)==1 and row[0]in {'C','CC','CCC','CCO'} for row in predictions.values()),
        'singleton_small_structure_rows_are_not_used_as_fallback_proof':True,
        'stage5_actual_scored_molecules':len(requests),
        'actual_stage5_neural_scored_queries':scored['neural_scored_queries'],
        'actual_stage5_unsupported_query_count':len(scored['unsupported_query_ids']),
        'main_execution_receipt':main_receipt,'main_execution_receipt_path':str(main_receipt_path),
        'baseline_main_execution_receipt_sha256':sha(main_receipt_path),
        'baseline_model_coverage':{'queries':len(cache['query_order']),
            'original_top25_eligible':len(cache['scored_candidates']),
            'short_candidate_queries':cache.get('baseline_short_candidate_queries'),
            'library_confident_queries':cache.get('baseline_library_confident_queries'),
            'library_confidence_is_not_a_6p_tail_exclusion':True,
            'original_neural_query_counts':cache.get('baseline_neural_query_counts'),
            'original_finite_candidate_counts':cache.get('baseline_neural_finite_candidate_counts')},
        'new_250_np_validation_waived_by_user':True,'validation_or_leaderboard_gain_claimed':False,
        'upstream_training_exposure':{'known_in_sample_models':['X1Full'],
            'unverified_models':['V10','V9','V7','V11','public rankers and pretrained forward models']},
        'weight_coverage':'ICEBERG actual availability; GL-only five-model branch retains original proportions +0.15ours',
        'baseline_reference':'same current complete pipeline on the same actually pruned query view',
        'historical_0_531_full_hidden_csv_equivalence_claimed':False,
        'submission_created_not_yet_release_validated':True}
    return evidence
