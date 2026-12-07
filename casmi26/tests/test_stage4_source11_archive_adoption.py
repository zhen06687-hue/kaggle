"""Isolated old/current source artifacts exercise the real adoption gates.

Only the SHA trust anchors are replaced with explicit synthetic source bytes;
no source reader, worker validator, context validator or mass-window gate is
mocked. These records are unit evidence, never actual GPU/CV claims.
"""
import copy
import json
from pathlib import Path

import pytest

from scripts import archive_stage4_run as A
from src.inference.stage4_bundle import validate_chemistry_execution_report
from src.pipeline import stage4_evaluation as E
from src.pipeline.stage3_formula import _observed_formula_digest


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(A.json_bytes(value) if isinstance(value,(dict,list)) else value)
    return path


def pool(source_sha,root):
    return {'requested_workers':20,'max_workers':20,'start_method':'spawn',
        'tasks_submitted':2,'tasks_completed':2,'failures':0,'actual_initialized_worker_count':1,
        'worker_initializations':[{'pid':123,'readonly_mmap':True,'cuda_initialized':False,
            'python_ip_audit_guard_installed':True,'module_source_sha256':source_sha,
            'module_origin':str(root/'src/pipeline/stage4_parallel.py')}]}


def execution(value):
    return {'chemistry_pool':value,'cached_chemistry_execution_reports':[],
        'cached_producer_proofs_are_current_process_execution':False}


@pytest.fixture
def adopted(tmp_path,monkeypatch):
    old=tmp_path/'old-source';current=tmp_path/'current-source';contexts=tmp_path/'old-contexts'
    sources={};now={}
    repair=set(E.SOURCE11_REPAIR_PINS)|{'inference/stage4_runtime.py',
        'inference/stage4_mechanical_cache.py','denovo/virtual_np_expansion.py'}
    for name in E.inference_implementation_binding():
        path=write(old/'src'/name,('synthetic Source11 '+name+'\n').encode())
        sources[name]=A.file_hash(path)
        destination=write(current/'src'/name,path.read_bytes()+(b'current repair\n' if name in repair else b''))
        now[name]=A.file_hash(destination)
    # Trust-anchor substitution creates an isolated counterpart of the exact
    # immutable 21-file release, while all byte/hash validation remains real.
    anchor=A.semantic_hash(sources)
    monkeypatch.setattr(A,'SOURCE11_BINDING_SHA256',anchor)
    monkeypatch.setattr(A,'SOURCE11_WORKER_SHA256',sources['pipeline/stage4_parallel.py'])
    monkeypatch.setattr(A,'SOURCE11_RUNTIME_SHA256',sources['inference/stage4_runtime.py'])
    monkeypatch.setattr(E,'SOURCE11_IMPLEMENTATIONS_SHA256',anchor)
    monkeypatch.setattr(E,'SOURCE11_REPAIR_PINS',{name:sources[name] for name in E.SOURCE11_REPAIR_PINS})
    remote=Path('/synthetic/remote/source11')
    original_execution=execution(pool(sources['pipeline/stage4_parallel.py'],remote))
    origin={'format':'casmi26-stage4-cached-chemistry-producer-v1',
        'source_binding':sources,'chemistry_pool':original_execution['chemistry_pool']}
    origin['producer_id']=A.semantic_hash(origin)
    observed={'q':[{'molecule_id':'q','precursor_mz':301.007276466621,
        'adduct':'[M+H]+','ionization_mode':'positive','base_peak_intensity':1.}]}
    feature_binding={'raw_train_sha256':'1'*64,'metadata_sha256':'2'*64,
        'feature_specification':{'mass_overlay_sha256':'3'*64}}
    mask={name:[] for name in ('denied_reference_keys','denied_catalog_keys','denied_seed_keys')}
    algorithm={'stage2_config':{'mass_ppm':15.},'engine_options':{'max_mass_hypotheses':3},
        'virtual_np':{'enabled':False,'rulebank_sha256':A.semantic_hash([])},
        'catalogue_mass_overlay_sha256':'3'*64,
        'catalogue_mass_overlay_policy':E.MASS_OVERLAY_POLICY}
    body={'input_binding':feature_binding,'fold':0,'view':'EXPANDED','queries':['q'],
        'observations':{'q':_observed_formula_digest(observed['q'])},'model_provenance':{},
        'feature_algorithm_config':algorithm,'mask':mask,'feature_contract':{'unit_schema':True},
        'implementations':now}
    previous=copy.deepcopy(body);previous['implementations']=sources
    previous['input_binding']=E._without_mass_overlay_binding(previous['input_binding'])
    for name in ('catalogue_mass_overlay_sha256','catalogue_mass_overlay_policy'):
        previous['feature_algorithm_config'].pop(name)
    features={'q':{'unit_feature_only':1.}}
    original={'binding':A.semantic_hash(previous),'query_ids':['q'],'features':features,
        'features_sha256':A.semantic_hash(features),'actual_cuda_evidence':True,
        'complete_network_context':True,'parallel_execution':original_execution,
        'parallel_execution_sha256':A.semantic_hash(original_execution),
        'parallel_execution_source_binding':sources}
    relative='fold_0/EXPANDED/context.json';old_context=write(contexts/relative,original)
    mapping={'COCONUT':1,'LOTUS':2,'NPAtlas':4}
    rows=[{'catalog_row_id':0,'key':'AAAAAAAAAAAAAA','old_mass':550.,'new_mass':551.,'source_flags':1}]
    overlay={'sha256':'3'*64,'base_catalog_manifest_sha256':'4'*64,'rows':rows,
        'source_flags':mapping,'source_flags_asset_sha256':'5'*64,'source_flags_by_row':{'0':1},
        'embedding_manifest_sha256':'6'*64}
    inputs={'format':'casmi26-stage4-properties-overlay-impact-inputs-v1',
        'observed_mass_rows':E._mass_observation_projection(observed),
        'full_observation_digests':body['observations'],'mask':mask,
        'overlay':{k:overlay[k] for k in ('sha256','base_catalog_manifest_sha256','rows')},
        'source_flags':mapping,'source_flags_asset_sha256':'5'*64,
        'virtual_enabled':False,'virtual_specs':[],'virtual_parent_ppm':12.,
        'mass_config':{'ppm':15.,'max_mass_hypotheses':3}}
    proof={'format':'casmi26-stage4-origin-preserving-context-adoption-v1',
        'original_context_sha256':A.file_hash(old_context),'original_context_binding':original['binding'],
        'original_relative_path':relative,'original_source_binding':sources,
        'original_features_sha256':original['features_sha256'],'overlay_impact':E._recompute_overlay_impact(inputs),
        'overlay_impact_inputs':inputs,'original_bytes_modified':False,'new_inference_claimed':False,
        'adopted':True,'current_features_sha256':original['features_sha256'],
        'current_context_binding':A.semantic_hash(body),'current_source_binding':now,
        'current_context_input':body,'current_relative_path':relative}
    manifest={'format':A.SOURCE11_COMPATIBILITY_FORMAT,'source_binding':sources,
        'source_root':str(remote),'context_root':'/synthetic/remote/source11-contexts',
        'catalog_manifest_sha256':'4'*64,'embedding_manifest_sha256':'6'*64,
        'mass_overlay_sha256':'3'*64,'contexts':{relative:A.file_hash(old_context)}}
    path=write(tmp_path/'compatibility.json',manifest);pin=A.file_hash(path)
    proof['compatibility_manifest_sha256']=pin
    current_execution=execution(pool(now['pipeline/stage4_parallel.py'],current))
    legacy=execution({'backend':'serial_development_fixture','requested_workers':0})
    legacy.update(cached_chemistry_execution_reports=[origin],origin_preserving_cache_adoptions=[proof],
        cache_compatibility_manifest_sha256=pin)
    summary={'execution':[{'fold':f,'parallel_execution':copy.deepcopy(legacy if f==0 else current_execution),
        'catalog':{'catalog_manifest_sha256':'4'*64,'embedding_manifest_sha256':'6'*64}} for f in range(5)],
        'input_binding':{'feature_binding':feature_binding},'feature_algorithm_config':algorithm,
        'feature_contract':body['feature_contract']}
    reader=A.load_source11_compatibility(path,pin,expected_implementation_binding=now,
        source_root_override=old,context_root_override=contexts)
    options={'validator':validate_chemistry_execution_report,'expected_source_sha256':now['pipeline/stage4_parallel.py'],
        'expected_source_root':current,'expected_implementation_binding':now,
        'source11_compatibility':reader,'expected_overlay_report':overlay}
    return {'summary':summary,'options':options,'proof':summary['execution'][0]['parallel_execution']['origin_preserving_cache_adoptions'][0],
        'old_source':old,'old_context':old_context,'manifest':manifest,'manifest_path':path,
        'overlay':overlay,'observed':observed,'mask':mask,'original':original,'remote':remote}


def test_exact_old_source_and_context_bytes_use_reader_overrides_without_relabelling(adopted):
    result=A.validate_parallel_cv(adopted['summary'],**adopted['options'])
    assert result[0]['current_process'] is None
    assert result[0]['verified_cached_producers']==1
    assert result[0]['cached_producers_are_current_process'] is False
    assert A.validate_parallel_cv(adopted['summary'],**adopted['options'],actual_contexts={
        'fold_0/EXPANDED/context.json':{'observations':adopted['observed'],'mask':adopted['mask']}})==result


@pytest.mark.parametrize('mutation',['source_file','context_file','old_source_map','new_source_map',
    'new_body','old_features_sha','new_features_sha','window_flag','drop_correction','flags',
    'rulebank','mass_config','incomplete_population','relabel_current','missing_compatibility'])
def test_source_context_window_and_current_claim_tampering_fail_closed(adopted,mutation):
    summary,options,proof=adopted['summary'],adopted['options'],adopted['proof']
    if mutation=='source_file':(adopted['old_source']/'src/pipeline/stage2.py').write_text('tampered old source')
    elif mutation=='context_file':adopted['old_context'].write_text('{}')
    elif mutation=='old_source_map':
        origin=summary['execution'][0]['parallel_execution']['cached_chemistry_execution_reports'][0]
        origin['source_binding']={**origin['source_binding'],'inference/stage4_runtime.py':'0'*64}
        origin['producer_id']=A.semantic_hash({k:v for k,v in origin.items() if k!='producer_id'})
    elif mutation=='new_source_map':proof['current_source_binding']={}
    elif mutation=='new_body':proof['current_context_input']['queries'].append('unobserved-query')
    elif mutation=='old_features_sha':proof['original_features_sha256']='0'*64
    elif mutation=='new_features_sha':proof['current_features_sha256']='0'*64
    elif mutation=='window_flag':proof['overlay_impact']['catalogue_windows_affected']=True
    elif mutation=='drop_correction':proof['overlay_impact_inputs']['overlay']['rows']=[]
    elif mutation=='flags':proof['overlay_impact_inputs']['overlay']['rows'][0]['source_flags']=0
    elif mutation=='rulebank':proof['overlay_impact_inputs']['virtual_specs']=[{'delta_mass':1.}]
    elif mutation=='mass_config':proof['overlay_impact_inputs']['mass_config']['ppm']=1.
    elif mutation=='incomplete_population':proof['overlay_impact_inputs']['observed_mass_rows']={}
    elif mutation=='relabel_current':summary['execution'][0]['parallel_execution']['cached_producer_proofs_are_current_process_execution']=True
    elif mutation=='missing_compatibility':options['source11_compatibility']=None
    with pytest.raises(A.ArchiveRejected):A.validate_parallel_cv(summary,**options)


def test_affected_context_and_false_current_projection_cannot_authorize_old_producer(adopted):
    contexts={'fold_0/EXPANDED/context.json':{'observations':copy.deepcopy(adopted['observed']),'mask':adopted['mask']}}
    contexts['fold_0/EXPANDED/context.json']['observations']['q'][0]['precursor_mz']+=1
    with pytest.raises(A.ArchiveRejected,match='window_proof'):
        A.validate_parallel_cv(adopted['summary'],**adopted['options'],actual_contexts=contexts)
    proof=adopted['proof'];proof['overlay_impact_inputs']['overlay']['rows'][0]['new_mass']=300.
    adopted['overlay']['rows'][0]['new_mass']=300.
    proof['overlay_impact']=E._recompute_overlay_impact(proof['overlay_impact_inputs'])
    proof['adopted']=False;proof['current_features_sha256']=None
    with pytest.raises(A.ArchiveRejected,match='not_from_actual_adopted'):
        A.validate_parallel_cv(adopted['summary'],**adopted['options'])


def test_native_fresh_inference_does_not_inherit_the_cv_compatibility_exception(adopted):
    report=copy.deepcopy(adopted['summary']['execution'][1]['parallel_execution'])
    options=adopted['options']
    actual=validate_chemistry_execution_report(report,expected_workers=20,
        expected_source_sha256=options['expected_source_sha256'],bundle_root=options['expected_source_root'])
    application={'parallel_execution':report,'chemistry_execution_validation':actual,
        'learned_score_cache_scope':'fresh_per_process_for_all_current_queries'}
    kwargs={'validator':validate_chemistry_execution_report,'expected_source_sha256':options['expected_source_sha256'],
        'expected_bundle_root':options['expected_source_root'],'whole_wall_seconds':100.}
    assert A.validate_parallel_application(application,**kwargs)==actual
    report['cached_chemistry_execution_reports']=adopted['summary']['execution'][0]['parallel_execution']['cached_chemistry_execution_reports']
    with pytest.raises(A.ArchiveRejected,match='cannot_adopt'):A.validate_parallel_application(application,**kwargs)


@pytest.fixture
def properties(tmp_path,monkeypatch):
    import numpy as np
    import stage4_properties_fixture as fixture
    from test_stage4_properties_deployment import row
    from src.inference import stage4_bundle as helper
    bundle=tmp_path/'bundle';flags=bundle/'catalog/source_flags.npy'
    flags.parent.mkdir(parents=True)
    np.save(flags,np.asarray([0,1,4,2,0],dtype='<u4'))
    base={'rows':5,'source_flags':{'COCONUT':1,'LOTUS':2,'NPAtlas':4},
        'files':{'source_flags.npy':{'sha256':A.file_hash(flags),'size_bytes':flags.stat().st_size}}}
    base_path=write(bundle/'catalog/manifest.json',base)
    monkeypatch.setattr(fixture,'BASE_SHA',A.file_hash(base_path))
    manifest={'files':[],'layout':{'catalog':'catalog'}}
    binding=fixture.attach_properties_overlay(bundle,manifest,candidate_count=5,rows=[row()])
    evidence=A.catalogue_properties_evidence(bundle,manifest,helper)
    common={'sha256':binding['sha256'],'properties_sha256':binding['properties_sha256'],
        'policy':binding['policy'],'corrected_rows':1,'fingerprint_policy':binding['fingerprint_policy']}
    summary={'feature_algorithm_config':{'catalogue_mass_overlay_sha256':binding['sha256'],
        'catalogue_mass_overlay_policy':binding['policy']},
        'execution':[{'fold':f,'catalog':{'mass_overlay':copy.deepcopy(common)}} for f in range(5)]}
    app={'catalogue_mass_overlay_sha256':binding['sha256'],
        'catalogue_properties_overlay_sha256':binding['properties_sha256'],
        'catalogue_mass_overlay_policy':binding['policy'],
        'catalogue_fingerprint_policy':binding['fingerprint_policy'],
        'catalogue':{'mass_overlay':copy.deepcopy(common)}}
    app['bundle_verification']={k:v for k,v in app.items() if k.startswith('catalogue_')}
    spec={'mass_overlay_sha256':binding['sha256']}
    return bundle,manifest,helper,evidence,summary,app,spec,flags,base_path


def test_properties_three_leaf_closure_uses_independent_hashed_flags_reader(properties,tmp_path):
    bundle,manifest,helper,evidence,summary,app,spec,flags,base=properties
    assert evidence['source_flags_by_row']=={'2':4}
    copied=write(tmp_path/'returned-flags.npy',flags.read_bytes())
    copied_base=write(tmp_path/'returned-base.json',base.read_bytes())
    assert A.catalogue_properties_evidence(bundle,manifest,helper,source_flags_reader=copied,
        base_manifest_reader=copied_base)==evidence
    A.validate_catalogue_properties_reports(summary,app,spec,manifest,evidence)
    copied.write_bytes(copied.read_bytes()+b'tampered')
    with pytest.raises(A.ArchiveRejected,match='source_flags_changed'):
        A.catalogue_properties_evidence(bundle,manifest,helper,source_flags_reader=copied,base_manifest_reader=copied_base)


@pytest.mark.parametrize('mutation',['global_config','fold_wrapper','native_properties','native_bundle','native_fingerprint','build_spec'])
def test_properties_wrapper_must_match_every_actual_cv_and_native_report(properties,mutation):
    _,manifest,_,evidence,summary,app,spec,_,_=properties
    if mutation=='global_config':summary['feature_algorithm_config']['catalogue_mass_overlay_sha256']='0'*64
    elif mutation=='fold_wrapper':summary['execution'][2]['catalog']['mass_overlay']['sha256']='0'*64
    elif mutation=='native_properties':app['catalogue_properties_overlay_sha256']='0'*64
    elif mutation=='native_bundle':app['bundle_verification']['catalogue_mass_overlay_sha256']='0'*64
    elif mutation=='native_fingerprint':app['catalogue_fingerprint_policy']='different policy'
    else:spec['mass_overlay_sha256']='0'*64
    with pytest.raises(A.ArchiveRejected):A.validate_catalogue_properties_reports(summary,app,spec,manifest,evidence)
