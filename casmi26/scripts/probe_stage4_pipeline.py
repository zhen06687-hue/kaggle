#!/usr/bin/env python3
"""Execution-only Stage4 feature probe using five existing Stage3 NN/CF pairs.

This never runs Stage4 training/CV, never fits/substitutes a learned ranker,
never submits a competition file, and does not control a remote machine or GPU
queue. Run under the caller's exclusive GPU lock. Every selected query receives
all its mass-window catalogue rows and the actual bounded generation modules.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager, ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
BASELINE_PURPOSE = 'existing_stage3_weights_execution_only'


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle-root',type=Path,required=True)
    p.add_argument('--test-path',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--baseline-purpose',choices=(BASELINE_PURPOSE,),required=True)
    p.add_argument('--queries',type=int,default=3)
    p.add_argument('--query-batch-size',type=int,default=32)
    p.add_argument('--candidate-batch-size',type=int,default=4096)
    p.add_argument('--formula-batch-size',type=int,default=16)
    p.add_argument('--formula-workers',type=int,default=4)
    p.add_argument('--target-seconds',type=float,default=180.)
    p.add_argument('--fingerprint-pos-weight',type=float,default=1.,
        help='Stage3 old BCE heads use1; this is an execution baseline, not Stage4 weighted-head quality')
    p.add_argument('--feature-manifest',type=Path,
        help='Optional new evaluation manifest: reuse its options and fixed_stage2_config')
    p.add_argument('--training-membership',type=Path,
        help='Verified current public training-membership asset directory; raw catalogue flags are insufficient')
    return p


def validate_args(args):
    if args.baseline_purpose!=BASELINE_PURPOSE or not 1<=args.queries<=16:
        raise ValueError('Explicit old-weights baseline purpose and1..16 diagnostic queries required')
    for name in ('query_batch_size','candidate_batch_size','formula_batch_size','formula_workers'):
        if type(getattr(args,name)) is not int or getattr(args,name)<1:
            raise ValueError('Positive probe batch/worker limits required')
    if not math.isfinite(args.target_seconds) or args.target_seconds<=0 or not math.isfinite(args.fingerprint_pos_weight) or args.fingerprint_pos_weight<=0:
        raise ValueError('Finite positive target and fingerprint definition required')
    return args


def _write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.pending')
    tmp.write_text(json.dumps(value,sort_keys=True,allow_nan=False)+'\n');tmp.chmod(0o600);tmp.replace(path)


class Timings:
    """Inclusive wall timings; overlapping nested phases must never be summed."""
    def __init__(self,synchronize=lambda:None):
        self.synchronize=synchronize;self.phases={}
    @contextmanager
    def phase(self,name):
        visible=name not in {'catalog_mass_search','known_catalog_materialization','dynamic_structure_validation',
            'metfrag_cached_fragment_preparation','feature_assembly_and_shortlist'}
        self.synchronize();started=time.perf_counter();completed=False
        if visible:print(json.dumps({'event':'stage4_pipeline_probe_phase','phase':name,'state':'start'}),flush=True)
        try:
            yield
            completed=True
        finally:
            self.synchronize();row=self.phases.setdefault(name,{'calls':0,'seconds':0.,'maximum_call_seconds':0.,'failed_calls':0})
            elapsed=time.perf_counter()-started;row['calls']+=1;row['seconds']+=elapsed;row['maximum_call_seconds']=max(row['maximum_call_seconds'],elapsed)
            row['failed_calls']+=not completed
            if visible:print(json.dumps({'event':'stage4_pipeline_probe_phase','phase':name,
                'state':'complete'if completed else'failed','seconds':elapsed}),flush=True)
    @contextmanager
    def wrap(self,obj,name,phase,observer=None):
        original=getattr(obj,name)
        def wrapped(*args,**kwargs):
            with self.phase(phase):
                result=original(*args,**kwargs)
                if observer is not None:observer(args,kwargs,result)
                return result
        setattr(obj,name,wrapped)
        try:yield
        finally:setattr(obj,name,original)


def timing_estimate(*,cold_start_seconds,feature_seconds,final_seconds,molecules,target_seconds):
    values=(cold_start_seconds,feature_seconds,final_seconds,target_seconds)
    if type(molecules) is not int or not 1<=molecules<=16 or any(not math.isfinite(x) or x<0 for x in values) or target_seconds<=0:
        raise ValueError('Measured nonnegative phase times and bounded actual sample required')
    end_to_end=cold_start_seconds+feature_seconds+final_seconds
    return {'measured_probe_queries':molecules,'measured_end_to_end_seconds':end_to_end,
        'measured_feature_seconds':feature_seconds,'target_seconds':target_seconds,
        'measured_probe_within_target':end_to_end<=target_seconds,
        'feature_mean_seconds_per_query':feature_seconds/molecules,
        'linear_400_estimate_seconds':cold_start_seconds+(feature_seconds+final_seconds)*400/molecules,
        'estimate_only_not_actual_400_pass':True,
        'estimate_limitations':['first small public sample may not represent hidden candidate/formula complexity',
            'network pair counts and bounded generation vary with the complete cohort',
            'Stage4 retrained weights/LightGBM postscore are absent; native offline400/Python3.13 not tested']}


def _safe_asset(root,relative):
    path=Path(relative)
    if path.is_absolute() or any(part in ('.','..') for part in path.parts):raise ValueError('Unsafe baseline asset path')
    target=root/path
    if any((root/Path(*path.parts[:i])).is_symlink() for i in range(1,len(path.parts)+1)) or not target.is_file():
        raise ValueError('Baseline asset must be an existing regular nonsymlink file')
    return target


def _verify_stage2(verifier,root):
    manifest,digest=verifier.manifest(root/'manifest.json')
    entries=manifest['files']
    if isinstance(entries,dict):entries=[{'name':name,**value}for name,value in entries.items()]
    names=set()
    for row in entries:
        name=row.get('name',row.get('path'))
        if name in names:raise ValueError('Duplicate Stage2 mechanical asset')
        names.add(name)
        verifier.verify(_safe_asset(root,name),row['sha256'],expected_bytes=row.get('size_bytes',row.get('bytes')))
    return digest


def load_probe_membership(args,folds,library,verifier):
    """An execution probe still needs actual source context for feature v2."""
    if args.training_membership is None:
        raise ValueError('Explicit --training-membership verified asset is required; no raw-source fallback')
    metadata={row[kind].get('metadata_sha256') for row in folds for kind in ('retriever','formula')}
    if (len(metadata)!=1 or any(not isinstance(value,str) or len(value)!=64
            or any(c not in '0123456789abcdef' for c in value) for value in metadata)):
        raise ValueError('All actual baseline models must bind the same clean metadata source')
    from src.pipeline.stage4_evaluation import load_public_training_membership
    return load_public_training_membership(args.training_membership,
        reference_rows=library.metadata.height,expected_metadata_sha256=next(iter(metadata)),verifier=verifier)


def run(args):
    validate_args(args);started=time.perf_counter();sys.path.insert(0,str(PROJECT))
    import numpy as np
    import polars as pl
    import pyarrow.parquet as pq
    import torch
    from src.retrieval.stage4_catalog import Stage4Catalog,OnceSHA256Verifier
    from src.inference.stage4_runtime import BatchedStage4Retriever
    from src.inference.stage3_ensemble import EnsembleFormula
    from src.retrieval.spectral_library import SpectrumLibrary
    from src.pipeline import stage3_evaluation,stage3_formula
    import src.pipeline.stage4_evaluation as pipeline
    import src.denovo.test_network_overlay as network_module
    from src.denovo.virtual_np_expansion import NaturalProductSeedIndex,VirtualNPExpander
    from src.reranker.metfrag_shield import MetFragShield
    from src.evaluation.stage4_np_views import NaturalProductMask
    from src.pipeline.stage2 import OBSERVED_COLUMNS
    from src.inference.submission import write_submission
    imports_done=time.perf_counter()
    if not torch.cuda.is_available():raise RuntimeError('Pipeline execution probe requires real CUDA; no CPU fallback')
    torch.set_num_threads(1);timings=Timings(torch.cuda.synchronize)
    root=args.bundle_root.resolve();verifier=OnceSHA256Verifier()
    with timings.phase('catalog_integrity_and_mmap'):
        provenance,provenance_sha=verifier.manifest(root/'model_provenance.json')
        folds=provenance.get('folds',[])
        if sorted(row.get('fold')for row in folds)!=list(range(5)):raise ValueError('Actual old five NN/CF provenance records required')
        nnsha={row['fold']:row['retriever']['checkpoint_sha256']for row in folds}
        cfsha={row['fold']:row['formula']['checkpoint_sha256']for row in folds}
        catalog=Stage4Catalog(root/'catalog',root/'fold_embeddings',nnsha,verifier=verifier,usage='test_deployment_only')
    with timings.phase('load_actual_old_ten_models'):
        paths={str(_safe_asset(root,f'models/fold_{row["fold"]}/{kind}.pt').resolve()):row[kind]['checkpoint_sha256']for row in folds for kind in ('retriever','formula')}
        def checked_sha(path):
            path=Path(path).resolve()
            if str(path)not in paths:raise ValueError('Loader requested an unbound checkpoint')
            return verifier.verify(path,paths[str(path)])['sha256']
        old_nn,old_cf=stage3_evaluation.sha256_file,stage3_formula.sha256_file
        stage3_evaluation.sha256_file=stage3_formula.sha256_file=checked_sha
        try:
            predictors={row['fold']:stage3_evaluation.RetrieverPredictor.from_checkpoint(root/f'models/fold_{row["fold"]}/retriever.pt',
                provenance=row['retriever'],device='cuda',allow_production=False)for row in folds}
            formulas=[stage3_formula.FormulaPredictor.from_checkpoint(root/f'models/fold_{row["fold"]}/formula.pt',
                provenance=row['formula'],device='cuda',allow_production=False)for row in folds]
        finally:stage3_evaluation.sha256_file,stage3_formula.sha256_file=old_nn,old_cf
    with timings.phase('stage2_integrity_and_library_load'):
        index_sha=_verify_stage2(verifier,root/'stage2_index')
        library=SpectrumLibrary(root/'stage2_index')
    options={'enable_virtual_np':True,'enable_network':True,'enable_metfrag':True,'enable_analog':True,
        'query_batch_size':args.query_batch_size,'candidate_batch_size':args.candidate_batch_size,
        'formula_batch_size':args.formula_batch_size,'formula_workers':args.formula_workers}
    stage2_config=None
    if args.feature_manifest:
        specification=json.loads(args.feature_manifest.read_text());options.update(specification.get('options',{}))
        stage2_config=specification.get('fixed_stage2_config')
    if any(options.get(name,True)is not True for name in ('enable_virtual_np','enable_network','enable_metfrag','enable_analog')):
        raise ValueError('An end-to-end probe cannot disable a requested feature module')
    with timings.phase('np_seed_index_and_feature_engine'):
        membership=load_probe_membership(args,folds,library,verifier)
        runtime=BatchedStage4Retriever(catalog,predictors,device='cuda',query_batch_size=int(options['query_batch_size']),
            candidate_batch_size=int(options['candidate_batch_size']),pos_weight=args.fingerprint_pos_weight,temperature=1.)
        formula=EnsembleFormula(formulas,batch_size=int(options['formula_batch_size']),workers=int(options['formula_workers']))
        adapter=pipeline._SeedCatalogueAdapter(catalog);seeds=NaturalProductSeedIndex.from_catalog(adapter)
        virtual=VirtualNPExpander(seeds,adapter,include_composed=bool(options.get('virtual_include_composed',False)))
        shield=MetFragShield()
        engine=pipeline.Stage4FeatureEngine(catalog=catalog,retriever=runtime,formula=formula,library=library,
            reference_mask=np.ones(library.metadata.height,dtype=bool),fold=None,virtual_expander=virtual,shield=shield,
            ppm_model=None,stage2_config=stage2_config,options=options,training_membership_context=membership,
            base_model_provenance={'retriever':{'model_scope':'old_stage3_execution_baseline','folds':[r['retriever']for r in folds]},
                'formula':{'model_scope':'old_stage3_execution_baseline','folds':[r['formula']for r in folds]}})
    with timings.phase('current_public_test_read'):
        columns=[name for name in OBSERVED_COLUMNS if name in pq.read_schema(args.test_path).names]
        frame=pl.read_parquet(args.test_path,columns=columns)
        if frame.is_empty()or frame.schema.get('molecule_id')!=pl.String or frame['molecule_id'].null_count():
            raise ValueError('Nonempty observed string molecule IDs required')
        selected=frame.partition_by('molecule_id',maintain_order=True)[:args.queries]
        if len(selected)!=args.queries:raise ValueError('Actual public test has fewer molecules than requested')
        groups={group['molecule_id'][0]:group.to_dicts()for group in selected}
        input_sha=hashlib.sha256(args.test_path.read_bytes()).hexdigest()
    cold_start=time.perf_counter()-started
    stats={'catalog_mass_query_counts':[],'catalog_candidate_rows_per_materialization':[],
        'neural_calls':[],'fragment_candidates_per_query':[],'virtual_audits':[],
        'known_graph_preparation_calls':0,'dynamic_graph_preparations':0,'known_catalog_rdkit_calls':0,
        'metfrag_known_row_prepare_calls':0,'metfrag_known_row_parse_cache_misses':0,
        'metfrag_dynamic_prepare_calls':0,'metfrag_dynamic_parse_cache_misses':0,
        'total_profiled_chemical_calls':{},'known_row_count_scope':'catalog candidate materialization and known-row runtime graph bypass'}
    context={'catalog_depth':0,'known_strings':set(),'query_id':None,'requested_rows':{},'verified_queries':set()}
    def collect_observer(a,kw,result):
        context['query_id']=a[0][0]['molecule_id']
    def mass_observer(a,kw,result):
        stats['catalog_mass_query_counts'].append(len(result))
        context['requested_rows'].setdefault(context['query_id'],set()).update(map(int,result))
    original_graphs=runtime.graph_builder
    def graph_builder(strings):
        known=sum(text in context['known_strings']for text in strings)
        stats['known_graph_preparation_calls']+=known;stats['dynamic_graph_preparations']+=len(strings)
        if known:raise RuntimeError('Known catalogue string attempted dynamic runtime graph preparation')
        return original_graphs(strings)
    runtime.graph_builder=graph_builder
    original_records=catalog.candidate_records
    def candidate_records(*a,**kw):
        context['catalog_depth']+=1
        try:
            rows=original_records(*a,**kw);stats['catalog_candidate_rows_per_materialization'].append(len(rows));return rows
        finally:context['catalog_depth']-=1
    def neural_observer(a,kw,result):
        pools=a[1]
        for group,pool in zip(a[0],pools):
            query=group[0]['molecule_id']
            if query not in context['verified_queries']:
                requested=context['requested_rows'].get(query,set())
                actual={row['catalog_row_id']for row in pool if row.get('catalog_row_id')is not None}
                if actual!=requested:raise RuntimeError('First neural call did not cover every requested catalogue mass row')
                context['verified_queries'].add(query)
        stats['neural_calls'].append({'queries':len(pools),'candidates_per_query':[len(pool)for pool in pools],
            'known_per_query':[sum(row.get('catalog_row_id')is not None for row in pool)for pool in pools],
            'profile':dict(runtime.last_profile)})
    original_score=runtime.score_many
    original_fragment_prepare=shield.library.prepare
    def fragment_prepare(*a,**kw):
        kind='known_row'if kw.get('catalog_row_id')is not None else'dynamic'
        stats['metfrag_'+kind+'_prepare_calls']+=1;before=shield.library.misses
        with timings.phase('metfrag_cached_fragment_preparation'):
            result=original_fragment_prepare(*a,**kw)
        stats['metfrag_'+kind+'_parse_cache_misses']+=shield.library.misses-before
        return result
    def score_many(*a,**kw):
        context['known_strings']={row['smiles']for pool in a[1]for row in pool if row.get('catalog_row_id')is not None}
        try:
            with timings.phase('neural_all_candidate_gpu_scoring'):
                result=original_score(*a,**kw);neural_observer(a,kw,result);return result
        finally:context['known_strings']=set()
    chemical_names={'canonicalize_smiles_to_ik14','candidate_from_smiles','molecular_graph_batch','_immutable_molecular_features','MolFromSmiles','Canonicalize'}
    prior_profile=sys.getprofile()
    def chemical_profile(frame,event,arg):
        name=frame.f_code.co_name if event=='call'else getattr(arg,'__name__','')if event=='c_call'else ''
        if name in chemical_names:
            stats['total_profiled_chemical_calls'][name]=stats['total_profiled_chemical_calls'].get(name,0)+1
            if context['catalog_depth']:
                stats['known_catalog_rdkit_calls']+=1
                raise RuntimeError('Known catalogue materialization performed chemical re-preparation')
    try:
        with ExitStack()as stack:
            stack.enter_context(timings.wrap(pipeline,'collect_continuous_stage2_evidence','stage2_continuous_and_analog',collect_observer))
            stack.enter_context(timings.wrap(catalog,'search_mass','catalog_mass_search',mass_observer))
            catalog.candidate_records=candidate_records
            stack.callback(setattr,catalog,'candidate_records',original_records)
            stack.enter_context(timings.wrap(catalog,'candidate_records','known_catalog_materialization'))
            stack.enter_context(timings.wrap(virtual,'expand','virtual_np_expansion',lambda a,k,r:stats['virtual_audits'].append(r['audit'])))
            stack.enter_context(timings.wrap(formula,'predict_many','five_formula_models_and_cpu_universes'))
            runtime.score_many=score_many;stack.callback(setattr,runtime,'score_many',original_score)
            stack.enter_context(timings.wrap(network_module,'build_test_network','test_network_build'))
            stack.enter_context(timings.wrap(network_module,'propagate_network_candidates','test_network_propagation'))
            stack.enter_context(timings.wrap(shield,'score_candidates','metfrag_first80',lambda a,k,r:stats['fragment_candidates_per_query'].append(len(a[0]))))
            shield.library.prepare=fragment_prepare;stack.callback(setattr,shield.library,'prepare',original_fragment_prepare)
            stack.enter_context(timings.wrap(engine.chemistry,'candidate','dynamic_structure_validation'))
            stack.enter_context(timings.wrap(pipeline,'build_query_features','feature_assembly_and_shortlist'))
            sys.setprofile(chemical_profile)
            with timings.phase('full_selected_query_feature_pipeline'):
                features=engine.build_features(groups,mask=NaturalProductMask('PUBLIC_PROBE',frozenset(),frozenset(),frozenset()),context_name='PUBLIC_PROBE')
    finally:sys.setprofile(prior_profile)
    if set(features)!=set(groups)or context['verified_queries']!=set(groups)or not engine.runtime_cuda_verified:
        raise RuntimeError('Actual query/mass-row coverage or CUDA scoring evidence missing')
    if stats['known_catalog_rdkit_calls']or stats['known_graph_preparation_calls']:raise RuntimeError('Known-row chemistry bypass failed')
    # A diagnostic CSV uses only this observed subset; never call it a competition-ready400 result.
    with timings.phase('fixed_prior_sort_and_partial_format_validation'):
        predictions=[]
        for query in groups:
            ranked=pipeline._rank(features[query],'fixed_untrained_prior')
            if not ranked:raise RuntimeError('An actual diagnostic query has no candidates; no fallback is injected')
            predictions.append({'molecule_id':query,'smiles':';'.join(row['smiles']for row in ranked)})
        partial_csv=args.output.with_name(args.output.stem+'.diagnostic_subset.csv')
        validation=write_submission(pl.DataFrame(predictions),list(groups),partial_csv)
        partial_csv.chmod(0o600)
    feature_seconds=timings.phases['full_selected_query_feature_pipeline']['seconds']
    final_seconds=timings.phases['fixed_prior_sort_and_partial_format_validation']['seconds']
    counts=[record['diagnostic_full_pool']['full_pool_candidates']for record in features.values()]
    result={'status':'old_stage3_weights_stage4_pipeline_diagnostic_completed','baseline_purpose':BASELINE_PURPOSE,
        'probe_passed':True,'actual_cuda':True,'gpu_name':torch.cuda.get_device_name(),
        'python_version':sys.version.split()[0],'torch_version':torch.__version__,
        'stage4_formal_training_completed':False,'full_five_fold_cv_completed':False,'cv_or_quality_score_computed':False,
        'actual_400_inference_completed':False,'native_offline_guard_tested':False,
        'ranker_scope':'fixed_untrained_prior_diagnostic_only','trained_lightgbm_used':False,
        'stage4_epoch_gate_bypassed_for_execution_baseline_only':True,'old_checkpoint_formal_and_provenance_checks_preserved':True,
        'model_provenance_sha256':provenance_sha,'nn_checkpoint_sha256_by_fold':nnsha,'formula_checkpoint_sha256_by_fold':cfsha,
        'catalog':catalog.report(),'stage2_index_manifest_sha256':index_sha,'input_sha256':input_sha,
        'probe_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'inference_source_sha256':pipeline.inference_implementation_binding(),
        'feature_algorithm_config':engine.feature_algorithm_config(),'queries':len(groups),'query_spectra':[len(g)for g in groups.values()],
        'all_mass_window_candidates_scored':True,'catalog_candidate_cap':None,'full_augmented_candidates_per_query':counts,
        'unique_catalog_mass_rows_per_query':[len(context['requested_rows'].get(query,set()))for query in groups],
        'maximum_augmented_candidates':max(counts,default=0),'bounded_generation_limits_not_removed':True,
        'full_feature_pipeline_inclusive_seconds':feature_seconds,'phase_timings_inclusive':timings.phases,
        'phase_timings_are_nested_do_not_sum':True,'scientific_import_seconds':imports_done-started,
        'instrumentation_scope':'inclusive synchronized GPU/CPU phase timers and Python chemical-call observer are included in measured runtime',
        'cold_start_seconds':cold_start,'timing':timing_estimate(cold_start_seconds=cold_start,feature_seconds=feature_seconds,
            final_seconds=final_seconds,molecules=len(groups),target_seconds=args.target_seconds),
        'chemistry_and_candidate_audit':stats,'dynamic_unique_chemical_strings_validated':engine.chemistry.calls,
        'known_rdkit_scope_note':'Known catalogue materialization/neural graph bypass must be zero; MetFrag intentionally parses first80 cached structures, counted separately, without tautomer Canonicalize',
        'formula_status_counts':{},'formula_successful_model_count_distribution':{},
        'test_network_execution_audit':next(iter(features.values()))['execution_audit'].get('network'),
        'diagnostic_partial_csv_rows':len(predictions),'diagnostic_partial_format_validation':validation,
        'competition_submission_ready':False,'kaggle_submitted':False,'partial_csv_sha256':hashlib.sha256(partial_csv.read_bytes()).hexdigest(),
        'excluded_from_estimate':['trained LightGBM postscore','formal Stage4 epoch weights','freshPython3.13/native network sandbox/full400assertions'],
        'report_contains_raw_query_ids_or_structures':False,'total_probe_seconds':time.perf_counter()-started}
    for value in engine.formula_results_by_query.values():
        status=value.get('status','missing');result['formula_status_counts'][status]=result['formula_status_counts'].get(status,0)+1
        n=str(value.get('diagnostics',{}).get('successful_models',0));result['formula_successful_model_count_distribution'][n]=result['formula_successful_model_count_distribution'].get(n,0)+1
    _write(args.output,result)
    return result


def main(argv=None):
    args=parser().parse_args(argv)
    os.umask(0o077)
    try:
        result=run(args)
        print(json.dumps({key:result[key]for key in ('status','probe_passed','actual_cuda','queries','full_feature_pipeline_inclusive_seconds','competition_submission_ready')},sort_keys=True))
        return 0
    except Exception as error:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        secret=args.output.with_name('.'+args.output.name+'.private_error.txt')
        fd=os.open(secret,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600)
        with os.fdopen(fd,'w')as stream:stream.write(str(error))
        result={'status':'old_stage3_weights_stage4_pipeline_diagnostic_failed','probe_passed':False,
            'error_class':type(error).__name__,'freeform_error_redacted':True,'stage4_formal_training_completed':False,
            'cv_or_quality_score_computed':False,'actual_400_inference_completed':False,'competition_submission_ready':False}
        _write(args.output,result);print(json.dumps(result,sort_keys=True));return 1


if __name__=='__main__':raise SystemExit(main())
