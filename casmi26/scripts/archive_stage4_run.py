#!/usr/bin/env python3
"""Verify completed Stage4 artifacts and export compact anonymous evidence.

No scheduling, network, power, Git or Kaggle operation is implemented. Models,
truths, feature caches, raw logs and the HMAC key remain private. File existence
and process exit codes never substitute for actual full-coverage evidence.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import gzip
import hashlib
import hmac
import io
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import tarfile
import tempfile
import zlib

FORMAT='casmi26-stage4-public-evidence-v1'
VIEWS=('EXPANDED','NP_CLASS_1','NP_CLASS_2','NP_CLASS_3')
METHODS=('stage2_continuous','cosine_only','fingerprint_only','fp_logodds_only','formula_only','metfrag_only',
    'fixed_untrained_prior','fingerprint_only_full_pool','cosine_only_full_pool',
    'fingerprint_only_catalog_mass_pool','cosine_only_catalog_mass_pool','lgbm_exploratory')
WEIGHTS={'NP_CLASS_1':.17,'NP_CLASS_2':.50,'NP_CLASS_3':.33}
COLUMNS=('query_id_hash','fold','view','method','novelty_class','is_natural_product_example','rank','rr')
CHECKS=frozenset(('pinned_rdkit_version','exact_two_column_schema','nonempty_submission','nonempty_string_values',
    'unique_molecule_ids','exact_query_id_coverage','one_to_twenty_five_nonempty_candidates',
    'all_candidates_have_valid_identity','unique_canonical_candidates_per_molecule','csv_roundtrip_integrity'))
SHA=re.compile(r'[0-9a-f]{64}')
MAX_PUBLIC=32*1024*1024
PUBLIC_TEST_SHA='2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0'
_HASH_CACHE={}
SOURCE11_BINDING_SHA256='a102cac4f93c01f47521c1048503e7aa8841144b061dd108a4c801475d26186b'
SOURCE11_WORKER_SHA256='dbb709622ce929f914b472aca7039fcb97de8675ce7c389340921a3e7e5ec886'
SOURCE11_RUNTIME_SHA256='a21749608d5c41800dca8170371aa7411564aa3f996c2aa5c333527dd4a33c99'
SOURCE11_COMPATIBILITY_FORMAT='casmi26-stage4-source11-mass-overlay-cache-compatibility-v1'
CONTEXT_PATH=re.compile(r'fold_([0-4])/(EXPANDED|NP_CLASS_[123])/context\.json')


class ArchiveRejected(RuntimeError):pass


def require(condition,category):
    if not condition:raise ArchiveRejected(category)


def regular(path):
    path=Path(path)
    require(path.is_absolute() and '..' not in path.parts,'absolute_regular_path_required')
    cursor=Path(path.anchor)
    for part in path.parts[1:]:
        cursor/=part;require(not cursor.is_symlink(),'symlink_artifact_rejected')
    require(path.is_file(),'mandatory_artifact_missing')
    return path


def file_hash(path):
    path=regular(path);s=path.stat();h=hashlib.sha256()
    identity=(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
    if identity in _HASH_CACHE:return _HASH_CACHE[identity]
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    t=path.stat()
    require((s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)==
        (t.st_dev,t.st_ino,t.st_size,t.st_mtime_ns,t.st_ctime_ns),'artifact_changed_during_hash')
    _HASH_CACHE[identity]=h.hexdigest();return h.hexdigest()


def read_json(path):
    path=regular(path);require(path.stat().st_size<=128*1024*1024,'json_size_limit')
    return json.loads(path.read_text())


def json_bytes(value):return (json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
def semantic_hash(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def inputs_path(root,value):
    path=Path(value);path=path if path.is_absolute() else root/path
    regular(path);require(path.resolve().is_relative_to(root),'artifact_outside_selected_run_root')
    return path


def ten_checks(value):
    return (isinstance(value,dict) and value.get('all_passed') is True and value.get('assertions_count')==10
        and value.get('molecules')==400 and set(value.get('assertions',{}))==CHECKS
        and all(x is True for x in value['assertions'].values()))


def metric(rows):
    n=len(rows);require(n>0,'empty_metric_stratum')
    return {'molecules':n,'mrr_at_25':sum(r['rr'] for r in rows)/n,
        'recall_at_1':sum(r['rank']==1 for r in rows)/n,'recall_at_25':sum(r['rank'] is not None for r in rows)/n}


def match_metric(actual,declared):
    require(isinstance(declared,dict) and type(declared.get('molecules')) is int
        and declared['molecules']==actual['molecules'],'declared_metric_population_mismatch')
    for name in ('mrr_at_25','recall_at_1','recall_at_25'):
        value=declared.get(name)
        require(type(value) in (int,float) and math.isfinite(value)
            and math.isclose(value,actual[name],rel_tol=0,abs_tol=1e-12),'declared_metric_does_not_recompute')


def validate_evaluation(summary,rows,*,feature_contract):
    require(summary.get('status')=='STAGE4_OUTER_OOF_EVALUATED' and summary.get('full_five_fold_cv_completed') is True
        and summary.get('strict_base_model_fold_exclusions_required') is True
        and summary.get('strict_nested_fusion_completed') is False and summary.get('level2_crossfit_unbiased') is False
        and summary.get('lgbm_evaluation_mode')=='exploratory_level2_crossfit'
        and summary.get('truth_candidate_injection') is False and summary.get('validation_molecules')==1250
        and summary.get('natural_product_molecules')==250 and summary.get('ranker_production_fitted') is True
        and summary.get('full_pool_diagnostics_available') is True and summary.get('feature_contract')==feature_contract,
        'actual_complete_v2_fivefold_summary_required')
    require(set(summary.get('expanded',{}))==set(METHODS) and set(summary.get('np_views',{}))==set(METHODS),
        'complete_twelve_method_comparison_required')
    execution=summary.get('execution',[])
    require(len(execution)==5 and {x.get('fold') for x in execution}==set(range(5))
        and all(x.get('actual_cuda') is True for x in execution),'actual_fivefold_cuda_evidence_required')
    algorithm=summary.get('feature_algorithm_config')
    require(isinstance(algorithm,dict) and summary.get('feature_algorithm_config_sha256')==semantic_hash(algorithm),
        'feature_algorithm_binding_invalid')
    groups={};annotations={};seen=set()
    require(isinstance(rows,list) and len(rows)==len(METHODS)*2000,'complete_1250_plus_np750_rows_required')
    for r in rows:
        require(isinstance(r,dict) and set(r)=={'query_id','fold','view','method','novelty_class','is_natural_product_example','rank','rr'},
            'unexpected_private_ranking_schema')
        query,fold,view,method,rank=r['query_id'],r['fold'],r['view'],r['method'],r['rank']
        require(isinstance(query,str) and query and type(fold) is int and fold in range(5)
            and view in VIEWS and method in METHODS and type(r['novelty_class']) is int and r['novelty_class'] in (1,2,3)
            and type(r['is_natural_product_example']) is bool
            and (rank is None or type(rank) is int and 1<=rank<=25)
            and type(r['rr']) in (int,float) and math.isfinite(r['rr'])
            and math.isclose(r['rr'],0 if rank is None else 1/rank,rel_tol=0,abs_tol=1e-12),'invalid_ranking_row')
        identity=(fold,query);entry=(method,view,identity)
        require(entry not in seen,'duplicate_ranking_row');seen.add(entry)
        annotation=(r['novelty_class'],r['is_natural_product_example'])
        require(identity not in annotations or annotations[identity]==annotation,'inconsistent_query_annotation')
        annotations[identity]=annotation;groups.setdefault((method,view),[]).append(r)
    reference=None;recomputed={}
    for method in METHODS:
        expanded=groups.get((method,'EXPANDED'),[])
        identities={(r['fold'],r['query_id']) for r in expanded}
        require(len(expanded)==1250 and len(identities)==1250
            and len({r['query_id'] for r in expanded})==1250
            and all(sum(r['fold']==f for r in expanded)==250 for f in range(5))
            and sum(r['is_natural_product_example'] for r in expanded)==250,'expanded_population_incomplete')
        if reference is None:reference=identities
        require(identities==reference,'method_query_populations_differ')
        np_ids={(r['fold'],r['query_id']) for r in expanded if r['is_natural_product_example']}
        overall=metric(expanded);declared=summary['expanded'][method];match_metric(overall,declared)
        by_fold={str(f):metric([r for r in expanded if r['fold']==f]) for f in range(5)}
        require(set(declared.get('by_fold',{}))==set(by_fold),'expanded_fold_summary_incomplete')
        for f,m in by_fold.items():match_metric(m,declared['by_fold'][f])
        by_class={}
        for c in (1,2,3):
            values=[r for r in expanded if r['novelty_class']==c]
            if values:by_class[str(c)]=metric(values);match_metric(by_class[str(c)],declared.get('by_class',{}).get(str(c)))
        require(set(declared.get('by_class',{}))==set(by_class),'expanded_class_summary_incomplete')
        np_summary=summary['np_views'][method]
        require(np_summary.get('molecules')==250 and np_summary.get('scored_query_views')==750
            and np_summary.get('weights')==WEIGHTS
            and np_summary.get('weights_origin')=='user_hypothesis_not_verified_hidden_distribution'
            and np_summary.get('truth_candidate_injection') is False
            and np_summary.get('original_molecular_folds_preserved') is True,'np_counterfactual_protocol_mismatch')
        views={}
        for view in VIEWS[1:]:
            values=groups.get((method,view),[])
            require(len(values)==250 and {(r['fold'],r['query_id']) for r in values}==np_ids
                and all(r['is_natural_product_example'] for r in values)
                and {r['fold'] for r in values}==set(range(5)),'np_view_population_incomplete')
            views[view]=metric(values);declared_view=np_summary.get('views',{}).get(view)
            match_metric(views[view],declared_view)
            folds={str(f):metric([r for r in values if r['fold']==f]) for f in range(5) if any(r['fold']==f for r in values)}
            require(set(declared_view.get('by_fold',{}))==set(folds),'np_fold_summary_incomplete')
            for f,m in folds.items():match_metric(m,declared_view['by_fold'][f])
            views[view]['by_fold']=folds
        weighted={name:sum(WEIGHTS[v]*views[v][name] for v in WEIGHTS) for name in ('mrr_at_25','recall_at_1','recall_at_25')}
        for name,value in weighted.items():
            require(type(np_summary.get('realistic_np_'+name)) in (int,float)
                and math.isclose(np_summary['realistic_np_'+name],value,abs_tol=1e-12,rel_tol=0),'np_weighted_metric_inconsistent')
        recomputed[method]={'expanded':{**overall,'by_fold':by_fold,'by_class':by_class},'np_views':views,
            'weighted_np_user_hypothesis':weighted}
    return recomputed


def anonymous_csv(rows,key):
    require(isinstance(key,bytes) and len(key)==32,'private_hmac_key_required')
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=COLUMNS,lineterminator='\n');writer.writeheader()
    converted=[]
    for r in rows:
        digest=hmac.new(key,('casmi26-stage4-oof\0'+str(r['fold'])+'\0'+r['query_id']).encode(),hashlib.sha256).hexdigest()
        converted.append({'query_id_hash':digest,**{n:r[n] for n in COLUMNS if n not in ('query_id_hash','rr')},
            'rr':0. if r['rank'] is None else 1./r['rank']})
    writer.writerows(sorted(converted,key=lambda r:(r['query_id_hash'],r['method'],r['view'])))
    return stream.getvalue().encode()


def _reader_directory(path):
    path=Path(path)
    require(path.is_absolute() and '..' not in path.parts and path.is_dir(),
        'source11_reader_directory_invalid')
    require(not any(p.is_symlink() for p in (path,*path.parents)),
        'source11_reader_symlink_rejected')
    return path


def _pinned_private_json(path,expected,category):
    path=regular(path);before=path.stat()
    require(before.st_size<=128*1024*1024,'json_size_limit')
    raw=path.read_bytes();after=path.stat()
    entity=lambda value:(value.st_dev,value.st_ino,value.st_size,value.st_mtime_ns,value.st_ctime_ns)
    require(entity(before)==entity(after) and hashlib.sha256(raw).hexdigest()==expected,category)
    return json.loads(raw)


class Source11Compatibility:
    """Pinned private readers; overrides never alter the remote producer origin."""
    def __init__(self,path,expected_sha256,*,source_root_override=None,context_root_override=None):
        self.path=Path(path);self.expected_sha256=expected_sha256
        self.source_root_override=source_root_override;self.context_root_override=context_root_override

    def verify(self,current_binding):
        require(isinstance(self.expected_sha256,str) and SHA.fullmatch(self.expected_sha256),
            'source11_compatibility_manifest_pin_invalid')
        value=_pinned_private_json(self.path,self.expected_sha256,'source11_compatibility_manifest_pin_invalid')
        sources=value.get('source_binding')
        require(value.get('format')==SOURCE11_COMPATIBILITY_FORMAT and isinstance(sources,dict)
            and semantic_hash(sources)==SOURCE11_BINDING_SHA256 and len(sources)==21
            and sources.get('pipeline/stage4_parallel.py')==SOURCE11_WORKER_SHA256
            and sources.get('inference/stage4_runtime.py')==SOURCE11_RUNTIME_SHA256
            and set(sources)==set(current_binding),'source11_exact_frozen_source_map_required')
        # This also checks unchanged transitive CF dependencies and limits the
        # admitted differences to this particular serialized-properties repair.
        from src.pipeline.stage4_evaluation import _validate_source11_binding
        try:_validate_source11_binding(sources,current_binding)
        except Exception:raise ArchiveRejected('source11_scientific_dependency_changed') from None
        for key in ('catalog_manifest_sha256','embedding_manifest_sha256','mass_overlay_sha256'):
            require(isinstance(value.get(key),str) and SHA.fullmatch(value[key]),
                'source11_asset_binding_missing')
        roots={}
        for key in ('source_root','context_root'):
            original=value.get(key)
            require(isinstance(original,str) and Path(original).is_absolute() and '..' not in Path(original).parts,
                'source11_original_root_invalid')
            roots[key]=Path(original)
        self.source_reader=_reader_directory(self.source_root_override or roots['source_root'])
        self.context_reader=_reader_directory(self.context_root_override or roots['context_root'])
        for relative,wanted in sources.items():
            name=Path(relative)
            require(not name.is_absolute() and '..' not in name.parts and isinstance(wanted,str)
                and SHA.fullmatch(wanted) and file_hash(self.source_reader/'src'/name)==wanted,
                'source11_actual_frozen_source_bytes_changed')
        contexts=value.get('contexts')
        require(isinstance(contexts,dict) and contexts and len(contexts)<=20
            and all(isinstance(name,str) and CONTEXT_PATH.fullmatch(name)
                and isinstance(pin,str) and SHA.fullmatch(pin) for name,pin in contexts.items()),
            'source11_context_inventory_invalid')
        self.value=value;self.sources=sources;self.original_source_root=roots['source_root']
        return value

    def context(self,relative):
        require(relative in self.value['contexts'],'source11_context_not_in_pinned_inventory')
        path=self.context_reader/relative
        return _pinned_private_json(path,self.value['contexts'][relative],'source11_actual_context_bytes_changed')


def load_source11_compatibility(path,expected_sha256,*,expected_implementation_binding,
        source_root_override=None,context_root_override=None):
    value=Source11Compatibility(path,expected_sha256,source_root_override=source_root_override,
        context_root_override=context_root_override)
    value.verify(expected_implementation_binding);return value


def _source11_adopted_producers(summary,row,report,compatibility,current_binding,overlay_report,
        *,adoption_validator=None,actual_contexts=None):
    """Authenticate old bytes and independently recompute every adoption window.

    Only a complete unaffected context can authorize its original CPU producer.
    A rejected/affected adoption remains evidence of required current work.
    """
    require(isinstance(compatibility,Source11Compatibility),
        'source11_explicit_pinned_compatibility_required')
    value=compatibility.verify(current_binding)
    require(isinstance(overlay_report,dict) and overlay_report.get('sha256')==value['mass_overlay_sha256']
        and overlay_report.get('base_catalog_manifest_sha256')==value['catalog_manifest_sha256']
        and overlay_report.get('embedding_manifest_sha256')==value['embedding_manifest_sha256']
        and row.get('catalog',{}).get('catalog_manifest_sha256')==value['catalog_manifest_sha256']
        and row.get('catalog',{}).get('embedding_manifest_sha256')==value['embedding_manifest_sha256'],
        'source11_current_properties_overlay_binding_missing')
    require(report.get('cache_compatibility_manifest_sha256')==compatibility.expected_sha256,
        'source11_execution_compatibility_pin_mismatch')
    proofs=report.get('origin_preserving_cache_adoptions')
    require(isinstance(proofs,list),'source11_context_adoption_receipts_required')
    if adoption_validator is None:
        from src.pipeline.stage4_evaluation import validate_context_adoption_closure
        adoption_validator=validate_context_adoption_closure
    allowed={};seen=set()
    for proof in proofs:
        if not isinstance(proof,dict) or proof.get('format')!='casmi26-stage4-origin-preserving-context-adoption-v1':
            continue  # Query/graph reuse receipts cannot authorize CPU producers.
        relative=proof.get('original_relative_path');match=CONTEXT_PATH.fullmatch(relative or '')
        require(match is not None and int(match[1])==row['fold'] and relative not in seen,
            'source11_adoption_fold_or_view_invalid')
        seen.add(relative);saved=compatibility.context(relative)
        body=proof.get('current_context_input');sources=compatibility.sources
        require(isinstance(body,dict) and body.get('implementations')==current_binding
            and proof.get('current_source_binding')==current_binding
            and proof.get('current_context_binding')==semantic_hash(body)
            and proof.get('current_relative_path')==relative
            and body.get('fold')==row['fold'] and body.get('view')==match[2]
            and body.get('queries')==saved.get('query_ids') and bool(body.get('queries'))
            and body.get('input_binding')==summary.get('input_binding',{}).get('feature_binding')
            and body.get('feature_algorithm_config')==summary.get('feature_algorithm_config')
            and body.get('feature_contract')==summary.get('feature_contract'),
            'source11_current_context_binding_invalid')
        from src.pipeline.stage4_evaluation import _without_mass_overlay_binding
        previous=json.loads(json.dumps(body))
        previous['input_binding']=_without_mass_overlay_binding(previous['input_binding'])
        previous['implementations']=sources
        for key in ('catalogue_mass_overlay_sha256','catalogue_mass_overlay_policy'):
            previous['feature_algorithm_config'].pop(key,None)
        require(proof.get('compatibility_manifest_sha256')==compatibility.expected_sha256
            and proof.get('original_context_sha256')==value['contexts'][relative]
            and proof.get('original_context_binding')==saved.get('binding')==semantic_hash(previous)
            and proof.get('original_source_binding')==saved.get('parallel_execution_source_binding')==sources
            and proof.get('original_features_sha256')==saved.get('features_sha256')==semantic_hash(saved.get('features'))
            and saved.get('complete_network_context') is True and saved.get('actual_cuda_evidence') is True
            and proof.get('original_bytes_modified') is False and proof.get('new_inference_claimed') is False
            and type(proof.get('adopted')) is bool,'source11_original_context_binding_invalid')
        actual=(actual_contexts or {}).get(relative)
        if actual_contexts is not None:require(actual is not None,'source11_actual_query_context_missing')
        try:
            impact=adoption_validator(proof,proof['current_context_binding'],overlay_report,
                actual_observations=None if actual is None else actual['observations'],
                actual_mask=None if actual is None else actual['mask'])
        except Exception:raise ArchiveRejected('source11_complete_overlay_window_proof_invalid') from None
        require(isinstance(impact,dict) and impact==proof.get('overlay_impact')
            and impact.get('complete_context_unaffected') is proof['adopted'],
            'source11_adoption_window_result_mismatch')
        if not proof['adopted']:continue
        require(proof.get('current_features_sha256')==saved['features_sha256'],
            'source11_adopted_feature_sha_changed')
        original=saved.get('parallel_execution')
        require(isinstance(original,dict) and saved.get('parallel_execution_sha256')==semantic_hash(original)
            and original.get('cached_producer_proofs_are_current_process_execution') is False,
            'source11_original_cpu_report_changed')
        candidates=list(original.get('cached_chemistry_execution_reports',[]))
        pool=original.get('chemistry_pool',{})
        if pool.get('backend')!='serial_development_fixture' and pool.get('tasks_submitted',0)>0:
            origin={'format':'casmi26-stage4-cached-chemistry-producer-v1','source_binding':sources,'chemistry_pool':pool}
            candidates.append({**origin,'producer_id':semantic_hash(origin)})
        for origin in candidates:
            require(isinstance(origin,dict) and set(origin)=={'format','producer_id','source_binding','chemistry_pool'}
                and origin.get('format')=='casmi26-stage4-cached-chemistry-producer-v1'
                and origin.get('source_binding')==sources
                and origin.get('producer_id')==semantic_hash({k:v for k,v in origin.items() if k!='producer_id'}),
                'source11_original_cpu_producer_invalid')
            allowed[origin['producer_id']]=origin
    return allowed


def validate_parallel_cv(summary, *, validator, expected_source_sha256,
        expected_source_root, expected_implementation_binding,source11_compatibility=None,
        expected_overlay_report=None,adoption_validator=None,actual_contexts=None):
    """Verify actual current or immutable cached CPU producers for every fold.

    A restored context may legitimately perform no new chemistry. Its original
    producer is checked separately, never relabelled as current-process work.
    """
    require(isinstance(expected_implementation_binding,dict)
        and expected_implementation_binding.get('pipeline/stage4_parallel.py')==expected_source_sha256,
        'parallel_expected_source_binding_invalid')
    execution=summary.get('execution',[])
    require(len(execution)==5 and {x.get('fold') for x in execution}==set(range(5)),
        'parallel_fivefold_execution_required')
    validated=[]
    for row in execution:
        report=row.get('parallel_execution')
        require(isinstance(report,dict) and isinstance(report.get('chemistry_pool'),dict),
            'parallel_cv_worker_report_missing')
        require(report.get('cached_producer_proofs_are_current_process_execution') is False,
            'cached_cpu_producer_mislabelled_as_current_execution')
        def check(value,category):
            try:
                return validator(value,expected_workers=20,
                    expected_source_sha256=expected_source_sha256,bundle_root=expected_source_root)
            except Exception:
                raise ArchiveRejected(category) from None
        pool=report['chemistry_pool'];current=None
        if pool.get('backend')=='serial_development_fixture':
            require(pool.get('requested_workers')==0,'invalid_empty_current_pool_report')
        elif pool.get('tasks_submitted')==0:
            require(all(type(pool.get(k)) is int for k in ('tasks_submitted','tasks_completed','failures'))
                and pool.get('tasks_completed')==0 and pool.get('failures')==0
                and pool.get('requested_workers')==pool.get('max_workers')==20
                and pool.get('start_method')=='spawn',
                'unfinished_current_cpu_work_cannot_use_cached_proof')
        else:
            current=check(report,'parallel_cv_current_worker_proof_invalid')
        origins=report.get('cached_chemistry_execution_reports',[])
        require(isinstance(origins,list),'cached_cpu_producer_list_invalid')
        seen=set();legacy_allowed=None
        if any(isinstance(p,dict) and p.get('format')=='casmi26-stage4-origin-preserving-context-adoption-v1'
                for p in report.get('origin_preserving_cache_adoptions',[])):
            legacy_allowed=_source11_adopted_producers(summary,row,report,source11_compatibility,
                expected_implementation_binding,expected_overlay_report,
                adoption_validator=adoption_validator,actual_contexts=actual_contexts)
        for origin in origins:
            require(isinstance(origin,dict) and set(origin)=={'format','producer_id','source_binding','chemistry_pool'},
                'cached_cpu_producer_schema_invalid')
            body={k:v for k,v in origin.items() if k!='producer_id'}
            require(origin['format']=='casmi26-stage4-cached-chemistry-producer-v1'
                and origin['producer_id']==semantic_hash(body) and origin['producer_id'] not in seen,
                'cached_cpu_producer_source_or_hash_invalid')
            seen.add(origin['producer_id'])
            if origin['source_binding']==expected_implementation_binding:
                check({'chemistry_pool':origin['chemistry_pool']},'parallel_cv_cached_worker_proof_invalid')
            else:
                require(isinstance(origin['source_binding'],dict)
                    and semantic_hash(origin['source_binding'])==SOURCE11_BINDING_SHA256
                    and origin['source_binding'].get('pipeline/stage4_parallel.py')==SOURCE11_WORKER_SHA256
                    and origin['source_binding'].get('inference/stage4_runtime.py')==SOURCE11_RUNTIME_SHA256,
                    'cached_cpu_producer_source_or_hash_invalid')
                if legacy_allowed is None:
                    legacy_allowed=_source11_adopted_producers(summary,row,report,source11_compatibility,
                        expected_implementation_binding,expected_overlay_report,
                        adoption_validator=adoption_validator,actual_contexts=actual_contexts)
                require(origin['producer_id'] in legacy_allowed and legacy_allowed[origin['producer_id']]==origin,
                    'source11_cpu_producer_not_from_actual_adopted_context')
                try:validator({'chemistry_pool':origin['chemistry_pool']},expected_workers=20,
                    expected_source_sha256=SOURCE11_WORKER_SHA256,
                    bundle_root=source11_compatibility.original_source_root)
                except Exception:raise ArchiveRejected('parallel_cv_source11_worker_proof_invalid') from None
        require(current is not None or bool(seen),'actual_cpu_chemistry_producer_required')
        validated.append({'fold':row['fold'],'current_process':current,
            'verified_cached_producers':len(seen),'cached_producers_are_current_process':False})
    return validated


def validate_parallel_application(application, *, validator, expected_source_sha256,
        expected_bundle_root, whole_wall_seconds, expected_workers=20,
        performance_limit_seconds=1800):
    """The full current-input rehearsal must execute a fresh learned pipeline."""
    try:
        actual=validator(application.get('parallel_execution'),expected_workers=expected_workers,
            expected_source_sha256=expected_source_sha256,bundle_root=expected_bundle_root)
    except Exception:
        raise ArchiveRejected('parallel_full400_current_worker_proof_invalid') from None
    require(application.get('chemistry_execution_validation')==actual
        and application.get('learned_score_cache_scope')=='fresh_per_process_for_all_current_queries',
        'parallel_full400_fresh_worker_validation_invalid')
    report=application.get('parallel_execution',{})
    require(not report.get('cached_chemistry_execution_reports')
        and not report.get('origin_preserving_cache_adoptions'),
        'parallel_full400_cannot_adopt_cv_or_learned_producers')
    require(type(whole_wall_seconds) in (int,float) and math.isfinite(whole_wall_seconds)
        and 0<whole_wall_seconds<performance_limit_seconds,'parallel_full400_performance_goal_unmet')
    return actual


def catalogue_properties_evidence(bundle,manifest,helper,*,source_flags_reader=None,base_manifest_reader=None):
    """Verify the published three-leaf correction plus independent base NP flags.

    CONTROL may supply the original SHA-returned 17MB flags array and base
    manifest. Reader overrides cannot change a single expected artifact digest.
    """
    bundle=Path(bundle);binding=helper.verify_catalogue_properties_overlay(bundle,manifest)
    wrapper_path=helper._asset(bundle,binding['path']);wrapper=read_json(wrapper_path)
    property_path=helper._asset(wrapper_path.parent,wrapper['properties']['path'])
    require(file_hash(wrapper_path)==binding['sha256']
        and file_hash(property_path)==binding['properties_sha256'],'actual_properties_closure_changed')
    properties=read_json(property_path)
    base_path=Path(base_manifest_reader) if base_manifest_reader is not None else helper._asset(
        bundle,manifest['layout']['catalog']+'/manifest.json')
    require(file_hash(base_path)==manifest['catalog_manifest_sha256'],'actual_base_catalogue_manifest_changed')
    base=read_json(base_path);description=base.get('files',{}).get('source_flags.npy',{})
    expected=description.get('sha256')
    flags_path=Path(source_flags_reader) if source_flags_reader is not None else base_path.parent/'source_flags.npy'
    require(isinstance(expected,str) and SHA.fullmatch(expected) and file_hash(flags_path)==expected,
        'actual_base_source_flags_changed')
    size=description.get('size_bytes',description.get('bytes'))
    require(type(size) is int and flags_path.stat().st_size==size,'actual_base_source_flags_size_changed')
    import numpy as np
    flags=np.load(flags_path,mmap_mode='r',allow_pickle=False)
    require(flags.dtype==np.dtype('<u4') and flags.shape==(manifest['candidate_rows'],),
        'actual_base_source_flags_array_invalid')
    rows=properties.get('rows',[])
    require(len(rows)==binding['corrected_rows'] and properties.get('base_catalog_manifest_sha256')==manifest['catalog_manifest_sha256'],
        'actual_properties_rows_not_bound_catalogue')
    result={'sha256':binding['sha256'],'properties_sha256':binding['properties_sha256'],
        'base_catalog_manifest_sha256':manifest['catalog_manifest_sha256'],'rows':rows,
        'embedding_manifest_sha256':manifest['embedding_manifest_sha256'],
        'source_flags':base['source_flags'],'source_flags_asset_sha256':expected,
        'source_flags_by_row':{str(row['catalog_row_id']):int(flags[row['catalog_row_id']]) for row in rows},
        'producer_proof_sha256':binding['producer_proof']['sha256'],'policy':binding['policy'],
        'fingerprint_policy':binding['fingerprint_policy']}
    return result


def validate_catalogue_properties_reports(summary,application,spec,manifest,evidence):
    sha=evidence['sha256'];properties=evidence['properties_sha256'];policy=evidence['policy']
    config=summary.get('feature_algorithm_config',{})
    require(config.get('catalogue_mass_overlay_sha256')==sha
        and config.get('catalogue_mass_overlay_policy')==policy,'cv_properties_algorithm_binding_invalid')
    nested=spec.get('candidate_catalog',{})
    require(isinstance(nested,dict),'build_spec_properties_catalogue_invalid')
    configured=[row.get('mass_overlay_sha256') for row in (spec,nested) if row.get('mass_overlay_sha256') is not None]
    require(configured and all(value==sha for value in configured),'build_spec_properties_wrapper_binding_invalid')
    for row in summary.get('execution',[]):
        proof=row.get('catalog',{}).get('mass_overlay',{})
        require(proof.get('sha256')==sha and proof.get('properties_sha256')==properties
            and proof.get('policy')==policy and proof.get('corrected_rows')==len(evidence['rows'])
            and proof.get('fingerprint_policy')==evidence['fingerprint_policy'],
            'cv_fold_properties_wrapper_binding_invalid')
    if application is None:return
    require(all(application.get(key)==expected for key,expected in (
        ('catalogue_mass_overlay_sha256',sha),('catalogue_properties_overlay_sha256',properties),
        ('catalogue_mass_overlay_policy',policy),('catalogue_fingerprint_policy',evidence['fingerprint_policy']))),
        'native_properties_wrapper_binding_invalid')
    proof=application.get('catalogue',{}).get('mass_overlay',{})
    require(proof.get('sha256')==sha and proof.get('properties_sha256')==properties and proof.get('policy')==policy
        and proof.get('fingerprint_policy')==evidence['fingerprint_policy'],
        'native_catalogue_properties_wrapper_binding_invalid')
    verification=application.get('bundle_verification',{})
    require(verification.get('catalogue_mass_overlay_sha256')==sha
        and verification.get('catalogue_properties_overlay_sha256')==properties
        and verification.get('catalogue_mass_overlay_policy')==policy
        and verification.get('catalogue_fingerprint_policy')==evidence['fingerprint_policy'],
        'native_bundle_properties_wrapper_binding_invalid')


def actual_adoption_contexts(evaluation_spec,summary,*,root,output):
    """Project actual CV observations/masks without creating a model or CUDA."""
    from src.pipeline.stage4_evaluation import ManifestEvaluationRunner
    from src.evaluation.stage4_np_views import NaturalProductQuery,NaturalProductMask,build_np_masks
    specification=read_json(evaluation_spec)
    require(semantic_hash(specification)==summary.get('input_binding',{}).get('manifest'),
        'actual_evaluation_spec_not_cv_input')
    runner=ManifestEvaluationRunner(specification,root,output=output,device='cpu')
    require(runner.raw_sha==summary['input_binding']['raw_train_sha256']
        and runner.metadata_sha==summary['input_binding']['metadata_sha256'],
        'actual_adoption_observation_sources_changed')
    cases=runner.queries();natural=[NaturalProductQuery(c.query_id,c.fold,c.truth_key,c.alias_keys)
        for c in cases if c.natural_product]
    result={}
    for row in summary.get('execution',[]):
        fold=row['fold'];base=runner.base_masks[fold]
        masks=build_np_masks(natural,expected_molecules=250,existing_catalog_denials=base)
        masks['EXPANDED']=NaturalProductMask('EXPANDED',frozenset(),frozenset(base),frozenset(base))
        for proof in row.get('parallel_execution',{}).get('origin_preserving_cache_adoptions',[]):
            if not isinstance(proof,dict) or proof.get('format')!='casmi26-stage4-origin-preserving-context-adoption-v1':continue
            relative=proof.get('original_relative_path');match=CONTEXT_PATH.fullmatch(relative or '')
            require(match is not None and int(match[1])==fold,'actual_adoption_context_path_invalid')
            selected=[c for c in cases if c.fold==fold and (match[2]=='EXPANDED' or c.natural_product)]
            result[relative]={'observations':{c.query_id:list(c.spectra) for c in selected},'mask':masks[match[2]]}
    return result


def validate_offline(application,guard,*,application_sha,submission_sha,test_sha,bundle_sha,entry_sha,helper_sha,wrapper_sha):
    require(test_sha==PUBLIC_TEST_SHA,'official_current_public_test_sha_required')
    env=application.get('execution_environment',{});verification=application.get('bundle_verification',{})
    require(application.get('status')=='STAGE4_FULL_INFERENCE_COMPLETED' and application.get('test_molecules')==400
        and application.get('actual_inference_molecules')==400 and application.get('fallback_molecules')==0
        and type(application.get('fallback_molecules')) is int and application.get('all_current_test_molecules_inferred') is True
        and application.get('public_commit_shortcut_used') is False and application.get('actual_cuda_scoring_verified') is True
        and application.get('model_scope')=='5fold_ensemble' and application.get('production_cv_blacklist_loaded') is False
        and application.get('kaggle_submitted') is False and ten_checks(application.get('submission_validation'))
        and application.get('actual_test_sha256')==test_sha and application.get('submission_sha256')==submission_sha
        and verification.get('verified') is True and verification.get('manifest_sha256')==bundle_sha
        and all(env.get(k) is True for k in ('fresh_python_process','cuda_available','system_cuda_torch_preserved','native_cuda_probe_passed'))
        and env.get('python_target_executed')=='3.13' and env.get('torch_provider')=='system_cuda'
        and env.get('cpu_only_torch') is False and env.get('inference_device')=='cuda','real_python313_cuda400_application_required')
    required={'numpy','polars','pyarrow','rdkit','numba','llvmlite','PIL','torch','scipy','lightgbm'}
    require(all(env.get('module_origins_verified',{}).get(n) is True for n in required),'offline_module_origins_unverified')
    flags=('external_guard_verified','same_process_filter_reverified','native_probes_bypass_python_audit_hooks',
        'thread_synchronized_filter_load','inherited_socket_audit_verified','actual_test_inference_executed',
        'actual_400_assertions_passed','native_network_isolation_verified','system_cuda_torch_preserved',
        'external_guard_proof_is_separate_from_application_report','whole_fresh_process_within_competition_budget')
    require(guard.get('format')=='casmi26-stage4-native-offline-proof-v1'
        and guard.get('status')=='ACTUAL_400_OS_OFFLINE_INFERENCE_VERIFIED'
        and all(guard.get(k) is True for k in flags) and guard.get('threads_before_filter')==1
        and guard.get('scientific_modules_loaded_before_filter')==[] and guard.get('inherited_socket_descriptors')==[]
        and type(guard.get('child_exit_code')) is int and guard['child_exit_code']==0
        and type(guard.get('pid')) is int and guard['pid']>0 and guard['pid']==guard.get('observed_child_pid')
        and guard.get('actual_test_molecules')==400 and guard.get('actual_test_spectra')==application.get('test_spectra')
        and type(application.get('test_spectra')) is int and application['test_spectra']>=400
        and guard.get('model_scope')=='5fold_ensemble' and guard.get('inference_device')=='cuda'
        and guard.get('kaggle_submitted') is False and ten_checks(guard.get('independent_submission_validation'))
        and guard.get('inference_report_sha256')==application_sha and guard.get('submission_sha256')==submission_sha
        and guard.get('actual_test_sha256')==test_sha and guard.get('bundle_manifest_sha256')==bundle_sha
        and guard.get('entrypoint_sha256')==entry_sha and guard.get('helper_source_sha256')==helper_sha
        and guard.get('wrapper_source_sha256')==wrapper_sha,'real_native_guard400_bound_artifacts_required')
    wall=guard.get('whole_fresh_process_wall_seconds');elapsed=application.get('elapsed_seconds')
    require(type(wall) in (int,float) and math.isfinite(wall) and 0<wall<32400
        and type(elapsed) in (int,float) and math.isfinite(elapsed) and 0<=elapsed<=wall,'actual_offline_runtime_invalid')
    return {'actual_inference_molecules':400,'fallback_molecules':0,'model_scope':'5fold_ensemble','fresh_python313_cuda':True,
        'native_network_isolation_verified':True,'platform_internet_off_verified_by_this_archive':False,
        'worker_elapsed_seconds':elapsed,'whole_fresh_process_wall_seconds':wall,
        'actual_400_under_25_minutes_including_external_guard':wall<1500,'assertions_count':10,
        'independent_assertions_count':10,'application_report_sha256':application_sha,'submission_sha256':submission_sha,
        'actual_test_sha256':test_sha,'bundle_manifest_sha256':bundle_sha}


def model_indices(root,row,kind,audit,nn_indices=None):
    value=row.get(kind+'_train_indices',row.get('train_indices'))
    if value is None:value=audit.get('training_indices_path')
    if value is None and kind=='formula':value=nn_indices
    require(value is not None,'actual_model_indices_path_required')
    return inputs_path(root,value)


def collect_models(root,spec,bundle,helper):
    models=spec.get('models',[]);require(len(models)==5 and {r.get('fold') for r in models}==set(range(5)),'five_completed_model_pairs_required')
    metadata=inputs_path(root,spec['metadata']);metadata_sha=file_hash(metadata)
    pairs=[];public=[];paths=[(metadata,'actual_training_metadata')]
    provenance=read_json(bundle/'model_provenance.json')
    require(provenance.get('model_scope')=='5fold_ensemble' and len(provenance.get('folds',[]))==5,'bundle_model_provenance_missing')
    by_fold={p['fold']:p for p in provenance['folds']}
    for row in sorted(models,key=lambda x:x['fold']):
        fold=row['fold'];pair={'fold':fold};result={'fold':fold};nn_indices=None
        for kind in ('retriever','formula'):
            weight=inputs_path(root,row[kind]);report_path=inputs_path(root,row[kind+'_report'])
            default='fold_training_audit.json' if kind=='retriever' else 'formula_training_audit.json'
            audit_path=inputs_path(root,row.get(kind+'_audit',weight.parent/default));report=read_json(report_path);audit=read_json(audit_path)
            digest=file_hash(weight);audit_sha=file_hash(audit_path)
            fn=helper.validate_retriever_report if kind=='retriever' else helper.validate_formula_report
            proof=fn(report,fold=fold,checkpoint_sha256=digest,audit_sha256=audit_sha)
            proof['source_report_sha256']=file_hash(report_path)
            helper._validate_checkpoint(weight,report,kind,proof)
            require(audit.get('excluded_training_folds')==[fold]
                and all(audit.get(k)==0 for k in ('official_identity_overlap','legacy_identity_overlap','exact_spectrum_overlap'))
                and all(audit.get(k)==proof['training_provenance'][k] for k in ('metadata_sha256','train_indices_sha256')),
                'model_training_audit_boundary_invalid')
            indices=model_indices(root,row,kind,audit,nn_indices)
            if kind=='retriever':nn_indices=indices
            require(file_hash(indices)==proof['training_provenance']['train_indices_sha256']
                and proof['training_provenance']['metadata_sha256']==metadata_sha,'actual_model_training_inputs_changed')
            if kind=='retriever':
                require(all(file_hash(helper._asset(bundle,name))==digest for name,digest in proof['implementation_binding'].items()),
                    'actual_nn_training_implementation_changed')
            require(by_fold[fold][kind].get('checkpoint_sha256')==digest
                and by_fold[fold][kind].get('training_provenance')==proof['training_provenance']
                and by_fold[fold][kind].get('source_report_sha256')==file_hash(report_path)
                and file_hash(bundle/f'models/fold_{fold}/{kind}.pt')==digest,'release_model_not_actual_completed_training')
            pair[kind]=proof
            result[kind]={'checkpoint_sha256':digest,'training_audit_sha256':audit_sha,
                'training_report_sha256':file_hash(report_path),'optimizer_steps':report['optimizer_steps'],
                'epochs':proof['complete_molecule_epochs'] if kind=='retriever' else proof['completed_molecular_epochs'],
                'excluded_training_folds':[fold]}
            paths.extend([(weight,f'{kind}_fold_{fold}_checkpoint'),(report_path,f'{kind}_fold_{fold}_training_report'),(audit_path,f'{kind}_fold_{fold}_training_audit')])
            paths.append((indices,f'{kind}_fold_{fold}_training_indices'))
        require(all(pair['retriever']['training_provenance'][k]==pair['formula']['training_provenance'][k]
            for k in ('metadata_sha256','train_indices_sha256','raw_train_sha256','observed_cache_manifest_sha256')),'nn_cf_actual_training_pool_mismatch')
        pairs.append(pair);public.append(result)
    return pairs,public,paths


def validate_new_index(root,bundle,manifest,pairs,helper):
    import numpy as np
    catalog_root=bundle/manifest['layout']['catalog'];embedded_root=bundle/manifest['layout']['fold_embeddings']
    catalog=read_json(catalog_root/'manifest.json');embedded=read_json(embedded_root/'fold_embeddings_manifest.json')
    producer_path=regular(embedded_root/'producer_manifest.json')
    require(file_hash(catalog_root/'manifest.json')==manifest['catalog_manifest_sha256']
        and file_hash(embedded_root/'fold_embeddings_manifest.json')==manifest['embedding_manifest_sha256']
        and catalog['rows']==manifest['candidate_rows'], 'actual_index_manifest_binding_mismatch')
    proofs={p['fold']:p for p in pairs}
    entries=helper.validate_embedding_manifest(embedded,catalog,proofs)
    helper.validate_embedding_producer(read_json(producer_path),embedded,proofs,project_root=bundle)
    require(embedded.get('complete') is True and embedded.get('actual_cuda') is True
        and embedded.get('new_weights_encoded') is True and embedded.get('old_learned_vectors_reused') is False
        and embedded.get('dtype')=='float16' and type(catalog.get('rows')) is int and catalog['rows']>0,
        'completed_new_float16_cuda_indices_required')
    for row in entries:
        path=helper._asset(embedded_root,row['path'])
        require(file_hash(path)==row.get('sha256') and path.stat().st_size==row.get('size_bytes'),'actual_fold_index_bytes_mismatch')
        array=np.load(path,mmap_mode='r',allow_pickle=False)
        require(array.shape==(catalog['rows'],256) and array.dtype==np.float16,'actual_fold_index_header_mismatch')
    return {'candidate_rows':catalog['rows'],'folds':5,'dimension':256,'dtype':'float16',
        'new_weights_encoded':True,'old_learned_vectors_reused':False,'actual_cuda_producer_verified':True,
        'catalog_manifest_sha256':manifest['catalog_manifest_sha256'],'embedding_manifest_sha256':manifest['embedding_manifest_sha256'],
        'producer_manifest_sha256':file_hash(producer_path)}


def _write(path,data,*,private=False):
    path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    with path.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    path.chmod(0o600 if private else 0o644)


def _public_safe(value):
    if isinstance(value,dict):
        require(not set(value)&{'query_id','molecule_id','smiles','truth_key','ground_truth','private_features','token','create_url'},'private_fields_in_public_payload')
        for child in value.values():_public_safe(child)
    elif isinstance(value,list):
        for child in value:_public_safe(child)
    elif isinstance(value,str):require(not re.search(r'https?://|Bearer\s|token=|password=',value,re.I),'sensitive_text_in_public_payload')


def archive_run(*,root,output,run_id,receipt_nonce,evaluation_dir,bundle_root,build_spec,application_report,
                guard_proof,submission,test_path,private_logs=(),expected_test_sha256=None,
                cache_compatibility_manifest=None,cache_compatibility_sha256=None,evaluation_spec=None,
                source11_source_root_reader=None,source11_context_root_reader=None,
                catalogue_source_flags_reader=None,catalogue_base_manifest_reader=None):
    require(expected_test_sha256 is None or expected_test_sha256==PUBLIC_TEST_SHA,'expected_test_pin_not_canonical')
    root=Path(root).resolve();output=Path(output)
    require(root.is_dir() and output.is_absolute() and output!=root and output.resolve().is_relative_to(root)
        and not output.exists(),'new_separate_archive_output_required')
    require(re.fullmatch(r'[A-Za-z0-9_-]{1,100}',run_id) and re.fullmatch(r'[0-9a-f]{32,64}',receipt_nonce),'safe_run_id_and_nonce_required')
    evaluation=Path(evaluation_dir);bundle=Path(bundle_root)
    require(not output.resolve().is_relative_to(evaluation.resolve()) and not output.resolve().is_relative_to(bundle.resolve()),
        'archive_output_must_not_modify_input_directories')
    observed={}
    def checked(p):
        path=inputs_path(root,p)
        if path not in observed:observed[path]={'sha256':file_hash(path),'bytes':path.stat().st_size}
        return path
    summary_path=checked(evaluation/'evaluation_summary.json');rankings_path=checked(evaluation/'private_features/rankings.json')
    release_path=checked(evaluation/'release_evidence.json');bundle_manifest=checked(bundle/'stage4_bundle_manifest.json')
    spec_path=checked(build_spec);app_path=checked(application_report);guard_path=checked(guard_proof)
    csv_path=checked(submission);test_path=checked(test_path)
    import sys
    project=Path(__file__).resolve().parents[1]
    if str(project) not in sys.path:sys.path.insert(0,str(project))
    from src.inference import stage4_bundle as helper
    from src.pipeline.stage4_features import dataset_feature_contract
    from src.retrieval.stage4_catalog import OnceSHA256Verifier
    contract=dataset_feature_contract();manifest=read_json(bundle_manifest)
    require(contract['schema_version']=='casmi26-stage4-continuous-ranker-v2'
        and manifest.get('manifest_version')==2 and manifest.get('feature_schema_version')==contract['schema_version']
        and manifest.get('feature_schema_sha256')==contract['schema_sha256']
        and manifest.get('source_membership_policy_sha256')==contract['source_membership_policy_sha256'],
        'formal_contextual_v2_bundle_required')
    bundle_sha=file_hash(bundle_manifest)
    for row in manifest['files']:checked(helper._asset(bundle,row['path']))
    spec=read_json(spec_path)
    if spec.get('metadata'):checked(spec['metadata'])
    for row in spec.get('models',[]):
        nn_indices=None
        for kind in ('retriever','formula'):
            weight=checked(row[kind]);checked(row[kind+'_report'])
            audit_path=checked(row.get(kind+'_audit',weight.parent/('fold_training_audit.json' if kind=='retriever' else 'formula_training_audit.json')))
            audit=read_json(audit_path)
            indices=checked(model_indices(root,row,kind,audit,nn_indices))
            if kind=='retriever':nn_indices=indices
    helper.verify_bundle(bundle,expected_manifest_sha256=bundle_sha,verifier=OnceSHA256Verifier())
    summary=read_json(summary_path);rows=read_json(rankings_path);metrics=validate_evaluation(summary,rows,feature_contract=contract)
    from src.pipeline.stage4_evaluation import inference_implementation_binding
    parallel_source_sha=file_hash(project/'src/pipeline/stage4_parallel.py')
    implementations=inference_implementation_binding();properties=None;compatibility=None;contexts=None;extra_sources=[]
    if manifest.get('catalogue_mass_overlay_sha256') is not None or manifest.get('layout',{}).get('mass_overlay') is not None:
        properties=catalogue_properties_evidence(bundle,manifest,helper,
            source_flags_reader=catalogue_source_flags_reader,base_manifest_reader=catalogue_base_manifest_reader)
        validate_catalogue_properties_reports(summary,None,spec,manifest,properties)
    if cache_compatibility_manifest is not None or cache_compatibility_sha256 is not None:
        require(cache_compatibility_manifest is not None and cache_compatibility_sha256 is not None
            and evaluation_spec is not None,'source11_explicit_manifest_pin_and_actual_eval_spec_required')
        compatibility_path=checked(cache_compatibility_manifest);evaluation_spec_path=checked(evaluation_spec)
        compatibility=load_source11_compatibility(compatibility_path,cache_compatibility_sha256,
            expected_implementation_binding=implementations,source_root_override=source11_source_root_reader,
            context_root_override=source11_context_root_reader)
        evaluation_configuration=read_json(evaluation_spec_path)
        execution=evaluation_configuration.get('execution_options',{})
        declared=execution.get('cache_compatibility_manifest')
        require(isinstance(declared,str)
            and execution.get('cache_compatibility_manifest_sha256')==cache_compatibility_sha256
            and file_hash(inputs_path(root,declared))==cache_compatibility_sha256,
            'actual_evaluation_compatibility_config_mismatch')
        from src.pipeline.stage4_evaluation import _mass_overlay_spec
        require(properties is not None
            and _mass_overlay_spec(evaluation_configuration)['mass_overlay_sha256']==properties['sha256'],
            'actual_evaluation_properties_config_mismatch')
        contexts=actual_adoption_contexts(evaluation_spec_path,summary,root=root,output=evaluation)
        extra_sources=[(compatibility_path,'private_source11_cache_compatibility'),
            (evaluation_spec_path,'private_evaluation_specification')]
        for relative in sorted(contexts):
            original=checked(compatibility.context_reader/relative)
            extra_sources.append((original,'source11_original_context_'+relative.removesuffix('/context.json').replace('/','_')))
    validate_parallel_cv(summary,validator=helper.validate_chemistry_execution_report,
        expected_source_sha256=parallel_source_sha,expected_source_root=project,
        expected_implementation_binding=implementations,source11_compatibility=compatibility,
        expected_overlay_report=properties,actual_contexts=contexts)
    pairs,training,model_paths=collect_models(root,spec,bundle,helper)
    for pair in pairs:
        for kind in ('retriever','formula'):
            require(all(pair[kind]['training_provenance'][name]==summary.get('input_binding',{}).get(name)
                for name in ('metadata_sha256','raw_train_sha256')),'cv_training_data_binding_mismatch')
    index_proof=validate_new_index(root,bundle,manifest,pairs,helper)
    ranker_root=bundle/manifest['layout']['ranker'];ranker=helper._validate_ranker(ranker_root)
    require(file_hash(checked(evaluation/'production_ranker/manifest.json'))==file_hash(ranker_root/'manifest.json'),'evaluated_production_ranker_changed')
    evidence=read_json(release_path)
    helper.validate_release_evidence(evidence,model_proofs=pairs,catalog_sha256=manifest['catalog_manifest_sha256'],
        embedding_sha256=manifest['embedding_manifest_sha256'],ranker_manifest=ranker,
        mass_overlay_sha256=manifest.get('catalogue_mass_overlay_sha256'))
    require(evidence['source_evaluation_summary_sha256']==file_hash(summary_path)
        and evidence['feature_algorithm_config']==summary['feature_algorithm_config'],'release_evidence_not_actual_evaluation')
    match_metric(metrics['lgbm_exploratory']['expanded'],evidence['expanded_cv']['overall'])
    require(file_hash(bundle/manifest['layout']['release_evidence'])==file_hash(release_path),'bundle_release_evidence_changed')
    app=read_json(app_path);guard=read_json(guard_path)
    offline=validate_offline(app,guard,application_sha=file_hash(app_path),submission_sha=file_hash(csv_path),test_sha=file_hash(test_path),
        bundle_sha=bundle_sha,entry_sha=file_hash(bundle/'src/inference/stage4_bundle.py'),
        helper_sha=file_hash(bundle/'src/utils/offline_guard.py'),wrapper_sha=file_hash(bundle/'scripts/run_stage4_offline_guard.py'))
    require(file_hash(bundle/'src/pipeline/stage4_parallel.py')==parallel_source_sha,
        'cv_and_production_cpu_implementation_differ')
    validate_parallel_application(app,validator=helper.validate_chemistry_execution_report,
        expected_source_sha256=parallel_source_sha,expected_bundle_root=bundle,
        whole_wall_seconds=offline['whole_fresh_process_wall_seconds'])
    if properties is not None:validate_catalogue_properties_reports(summary,app,spec,manifest,properties)
    require(app.get('feature_contract')==contract,'offline_inference_feature_policy_mismatch')
    with csv_path.open(newline='') as f:
        reader=csv.DictReader(f);require(reader.fieldnames==['molecule_id','smiles'],'submission_csv_schema_invalid');csv_rows=list(reader)
    require(len(csv_rows)==400 and len({r['molecule_id'] for r in csv_rows})==400
        and all(set(r)=={'molecule_id','smiles'} and all(isinstance(v,str) and v and v.strip()==v for v in r.values())
            and 1<=len(r['smiles'].split(';'))<=25 and all(s and s.strip()==s for s in r['smiles'].split(';')) for r in csv_rows),
        'submission_csv_population_invalid')
    sources=[(summary_path,'full_evaluation_summary'),(rankings_path,'private_full_ranking_rows'),(release_path,'release_evidence'),
        (bundle_manifest,'loose_bundle_manifest'),(spec_path,'private_build_spec'),(app_path,'actual400_application_report'),
        (guard_path,'actual400_native_guard'),(csv_path,'private_submission_csv'),(test_path,'private_test_input'),*model_paths,*extra_sources]
    for index,row in enumerate(manifest['files']):sources.append((checked(bundle/row['path']),f'bundle_asset_{index:04d}'))
    source_inventory=[]
    for path,role in sources:
        path=checked(path);source_inventory.append({'path':path.relative_to(root).as_posix(),'role':role,**observed[path]})
    log_inventory=[]
    for value in private_logs:
        path=checked(value);log_inventory.append({'path':path.relative_to(root).as_posix(),**observed[path]})
    require(1<=len(log_inventory)<=512 and len({r['path'] for r in log_inventory})==len(log_inventory),
        'explicit_nonempty_unique_private_logs_required')
    return _emit_archive(output,run_id,receipt_nonce,rows,contract,metrics,training,index_proof,offline,source_inventory,log_inventory,observed)


def _fsync_directory(path):
    descriptor=os.open(path,os.O_RDONLY)
    try:os.fsync(descriptor)
    finally:os.close(descriptor)


def _emit_archive(final_output,run_id,receipt_nonce,rows,contract,metrics,training,index_proof,offline,source_inventory,log_inventory,observed):
    final_output.parent.mkdir(parents=True,exist_ok=True)
    output=Path(tempfile.mkdtemp(prefix='.stage4-archive-',dir=final_output.parent));output.chmod(0o700)
    try:
        # All validation precedes exposing output. Public payloads are constructed,
        # never copied from arbitrary reports, source logs or directory trees.
        private=output/'private';private.mkdir(mode=0o700)
        salt=secrets.token_bytes(32);_write(private/'oof_hmac_key',salt,private=True)
        _write(private/'source_inventory.json',json_bytes({'source_artifacts':source_inventory}),private=True)
        private_log_bytes=json_bytes({'format':'casmi26-stage4-private-log-manifest-v1',
            'raw_log_files_copied_into_public_archive':False,'files':log_inventory})
        log_commitment=hashlib.sha256(private_log_bytes).hexdigest()
        _write(private/'private_log_manifest.json',private_log_bytes,private=True)
        public={'reports/recomputed_metrics.json':{'methods':metrics,'strict_nested':False,'level2_crossfit_unbiased':False,
            'evaluation_mode':'exploratory_level2_crossfit','np_weights':WEIGHTS,'weights_origin':'user_hypothesis_not_verified_hidden_distribution'},
            'reports/training_summary.json':{'folds':training,'model_scope':'5fold_ensemble','fold_catalogue':index_proof},
            'reports/offline400_summary.json':offline,'reports/feature_contract.json':contract,
            'source_commitments.json':{'artifacts':[{k:r[k] for k in ('role','sha256','bytes')} for r in source_inventory],
                'private_raw_log_files':len(log_inventory),'private_log_manifest_sha256':log_commitment}}
        payload={}
        for name,value in public.items():_public_safe(value);payload[name]=json_bytes(value)
        payload['anonymous_oof.csv']=anonymous_csv(rows,salt)
        inner={'format':FORMAT,'run_id':run_id,'receipt_nonce':receipt_nonce,'validation_molecules':1250,'np_molecules':250,
            'query_views_per_method':2000,'methods':list(METHODS),'feature_schema_sha256':contract['schema_sha256'],
            'files':[{'path':name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()} for name,data in sorted(payload.items())],
            'archiver_source_sha256':file_hash(Path(__file__)),
            'raw_structures_included':False,'weights_included':False,'raw_logs_included':False,'power_action_performed':False}
        payload['payload_manifest.json']=json_bytes(inner)
        require(sum(map(len,payload.values()))<=MAX_PUBLIC,'public_payload_size_limit')
        archive=output/'stage4-public-evidence.tar.gz'
        with archive.open('xb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as compressed,tarfile.open(fileobj=compressed,mode='w') as tar:
            for name,data in sorted(payload.items()):
                info=tarfile.TarInfo(name);info.size=len(data);info.mode=0o644;info.uid=info.gid=0;info.mtime=0;tar.addfile(info,io.BytesIO(data))
        archive.chmod(0o600)
        returned={**inner,'files':[{'path':name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()} for name,data in sorted(payload.items())],
            'archive':{'path':archive.name,'bytes':archive.stat().st_size,'sha256':file_hash(archive)}}
        _write(output/'archive_manifest.json',json_bytes(returned),private=True)
        validate_returned_archive(archive,returned,expected_run_id=run_id,expected_nonce=receipt_nonce)
        result={'status':'STAGE4_PUBLIC_EVIDENCE_VERIFIED','run_id':run_id,'receipt_nonce':receipt_nonce,
            'archive_bytes':archive.stat().st_size,'archive_sha256':file_hash(archive),'public_files':len(payload),
            'private_log_manifest_sha256':log_commitment,
            'actual_cv_molecules':1250,'np_views_scored':750,'actual400_offline_verified':True,'power_action_performed':False}
        for path,initial in observed.items():
            require(file_hash(path)==initial['sha256'] and path.stat().st_size==initial['bytes'],'validated_input_snapshot_changed')
        for file in output.rglob('*'):
            if file.is_file():
                with file.open('rb') as handle:os.fsync(handle.fileno())
        for folder in sorted((p for p in output.rglob('*') if p.is_dir()),key=lambda p:len(p.parts),reverse=True):_fsync_directory(folder)
        _fsync_directory(output)
        libc=ctypes.CDLL(None,use_errno=True)
        require(hasattr(libc,'renameat2'),'atomic_noreplace_directory_publication_unavailable')
        libc.renameat2.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint]
        libc.renameat2.restype=ctypes.c_int
        require(libc.renameat2(-100,os.fsencode(output),-100,os.fsencode(final_output),1)==0,'archive_output_publication_collision_or_failure')
        _fsync_directory(final_output.parent)
        return result
    finally:
        if output.exists():shutil.rmtree(output)


def verify_anonymous_metrics(rows,declared):
    """Recompute transported metrics from HMAC identities, not private inputs."""
    require(set(declared)==set(METHODS),'returned_method_inventory_mismatch')
    reference=None;annotations={}
    for method in METHODS:
        expanded=[r for r in rows if r['method']==method and r['view']=='EXPANDED']
        identities={(r['fold'],r['query_id_hash']) for r in expanded}
        require(len(expanded)==1250 and len(identities)==1250
            and len({r['query_id_hash'] for r in expanded})==1250
            and all(sum(r['fold']==f for r in expanded)==250 for f in range(5)), 'returned_expanded_population_invalid')
        if reference is None:reference=identities
        require(identities==reference,'returned_methods_differ_in_query_population')
        for r in expanded:
            identity=(r['fold'],r['query_id_hash']);annotation=(r['novelty_class'],r['is_natural_product_example'])
            require(identity not in annotations or annotations[identity]==annotation,'returned_query_annotation_mismatch')
            annotations[identity]=annotation
        item=declared[method];require(set(item)=={'expanded','np_views','weighted_np_user_hypothesis'},'returned_metric_fields_invalid')
        summary=item['expanded'];require(set(summary)=={'molecules','mrr_at_25','recall_at_1','recall_at_25','by_fold','by_class'},'returned_metric_fields_invalid')
        match_metric(metric(expanded),summary)
        require(set(summary['by_fold'])==set(map(str,range(5))),'returned_fold_summary_incomplete')
        for fold in range(5):
            require(set(summary['by_fold'][str(fold)])=={'molecules','mrr_at_25','recall_at_1','recall_at_25'},'returned_metric_fields_invalid')
            match_metric(metric([r for r in expanded if r['fold']==fold]),summary['by_fold'][str(fold)])
        classes={str(c) for c in (1,2,3) if any(r['novelty_class']==c for r in expanded)}
        require(set(summary['by_class'])==classes,'returned_class_summary_incomplete')
        for category in classes:
            require(set(summary['by_class'][category])=={'molecules','mrr_at_25','recall_at_1','recall_at_25'},'returned_metric_fields_invalid')
            match_metric(metric([r for r in expanded if r['novelty_class']==int(category)]),summary['by_class'][category])
        np_ids={(r['fold'],r['query_id_hash']) for r in expanded if r['is_natural_product_example']}
        require(len(np_ids)==250 and set(item['np_views'])==set(VIEWS[1:]),'returned_np_population_invalid')
        for view in VIEWS[1:]:
            values=[r for r in rows if r['method']==method and r['view']==view]
            require(len(values)==250 and {(r['fold'],r['query_id_hash']) for r in values}==np_ids
                and all(r['is_natural_product_example'] and annotations[(r['fold'],r['query_id_hash'])]==(r['novelty_class'],True) for r in values),
                'returned_np_view_population_invalid')
            view_summary=item['np_views'][view]
            require(set(view_summary)=={'molecules','mrr_at_25','recall_at_1','recall_at_25','by_fold'},'returned_metric_fields_invalid')
            match_metric(metric(values),view_summary)
            folds={str(f) for f in range(5) if any(r['fold']==f for r in values)}
            require(folds==set(map(str,range(5))) and set(view_summary['by_fold'])==folds,'returned_np_fold_population_invalid')
            for fold in folds:
                require(set(view_summary['by_fold'][fold])=={'molecules','mrr_at_25','recall_at_1','recall_at_25'},'returned_metric_fields_invalid')
                match_metric(metric([r for r in values if r['fold']==int(fold)]),view_summary['by_fold'][fold])
        require(set(item['weighted_np_user_hypothesis'])=={'mrr_at_25','recall_at_1','recall_at_25'},'returned_metric_fields_invalid')
        for name in ('mrr_at_25','recall_at_1','recall_at_25'):
            value=sum(WEIGHTS[v]*item['np_views'][v][name] for v in WEIGHTS)
            require(math.isclose(value,item['weighted_np_user_hypothesis'][name],rel_tol=0,abs_tol=1e-12),'returned_weighted_np_metric_invalid')


def validate_public_summaries(actual):
    training=json.loads(actual['reports/training_summary.json'])
    require(set(training)=={'folds','model_scope','fold_catalogue'} and training['model_scope']=='5fold_ensemble'
        and len(training['folds'])==5 and {r.get('fold') for r in training['folds']}==set(range(5)),'returned_training_schema_invalid')
    for pair in training['folds']:
        require(set(pair)=={'fold','retriever','formula'} and type(pair['fold']) is int,'returned_training_schema_invalid')
        for kind in ('retriever','formula'):
            row=pair[kind]
            require(set(row)=={'checkpoint_sha256','training_audit_sha256','training_report_sha256','optimizer_steps','epochs','excluded_training_folds'}
                and all(isinstance(row[k],str) and SHA.fullmatch(row[k]) for k in ('checkpoint_sha256','training_audit_sha256','training_report_sha256'))
                and type(row['optimizer_steps']) is int and row['optimizer_steps']>0 and row['excluded_training_folds']==[pair['fold']],
                'returned_training_schema_invalid')
            epochs=row['epochs']
            require((isinstance(epochs,dict) and set(epochs)=={'pretrain','domain_finetune'}
                and type(epochs['pretrain']) is int and 6<=epochs['pretrain']<=8
                and type(epochs['domain_finetune']) is int and epochs['domain_finetune']==3)
                if kind=='retriever' else type(epochs) is int and epochs>=5,'returned_training_epoch_coverage_invalid')
    index=training['fold_catalogue']
    require(set(index)=={'candidate_rows','folds','dimension','dtype','new_weights_encoded','old_learned_vectors_reused',
        'actual_cuda_producer_verified','catalog_manifest_sha256','embedding_manifest_sha256','producer_manifest_sha256'}
        and type(index['candidate_rows']) is int and index['candidate_rows']>0
        and index['folds']==5 and index['dimension']==256 and index['dtype']=='float16'
        and index['new_weights_encoded'] is True and index['old_learned_vectors_reused'] is False
        and index['actual_cuda_producer_verified'] is True
        and all(isinstance(index[k],str) and SHA.fullmatch(index[k]) for k in
            ('catalog_manifest_sha256','embedding_manifest_sha256','producer_manifest_sha256')),'returned_new_index_schema_invalid')
    offline=json.loads(actual['reports/offline400_summary.json'])
    require(set(offline)=={'actual_inference_molecules','fallback_molecules','model_scope','fresh_python313_cuda',
        'native_network_isolation_verified','platform_internet_off_verified_by_this_archive','worker_elapsed_seconds',
        'whole_fresh_process_wall_seconds','actual_400_under_25_minutes_including_external_guard','assertions_count',
        'independent_assertions_count','application_report_sha256','submission_sha256','actual_test_sha256','bundle_manifest_sha256'},
        'returned_offline_schema_invalid')
    require(offline['actual_inference_molecules']==400 and offline['fallback_molecules']==0
        and offline['assertions_count']==offline['independent_assertions_count']==10 and offline['model_scope']=='5fold_ensemble'
        and offline['fresh_python313_cuda'] is True and offline['native_network_isolation_verified'] is True
        and offline['platform_internet_off_verified_by_this_archive'] is False
        and all(isinstance(offline[k],str) and SHA.fullmatch(offline[k]) for k in
            ('application_report_sha256','submission_sha256','actual_test_sha256','bundle_manifest_sha256'))
        and offline['actual_test_sha256']==PUBLIC_TEST_SHA,'returned_offline_evidence_invalid')
    wall,worker=offline['whole_fresh_process_wall_seconds'],offline['worker_elapsed_seconds']
    require(type(wall) in (int,float) and type(worker) in (int,float) and math.isfinite(wall) and math.isfinite(worker)
        and 0<=worker<=wall<32400 and offline['actual_400_under_25_minutes_including_external_guard'] is (wall<1500),
        'returned_offline_runtime_invalid')
    commitments=json.loads(actual['source_commitments.json'])
    require(set(commitments)=={'artifacts','private_raw_log_files','private_log_manifest_sha256'}
        and isinstance(commitments['artifacts'],list) and type(commitments['private_raw_log_files']) is int
        and 0<=commitments['private_raw_log_files']<=512 and isinstance(commitments['private_log_manifest_sha256'],str)
        and SHA.fullmatch(commitments['private_log_manifest_sha256']),'returned_commitment_schema_invalid')
    roles=set()
    by_role={}
    for row in commitments['artifacts']:
        require(set(row)=={'role','sha256','bytes'} and isinstance(row['sha256'],str) and SHA.fullmatch(row['sha256'])
            and type(row['bytes']) is int and row['bytes']>=0 and row['role'] not in roles
            and re.fullmatch(r'(?:full_evaluation_summary|private_full_ranking_rows|release_evidence|loose_bundle_manifest|private_build_spec|actual400_application_report|actual400_native_guard|private_submission_csv|private_test_input|actual_training_metadata|(?:retriever|formula)_fold_[0-4]_(?:checkpoint|training_report|training_audit|training_indices)|bundle_asset_[0-9]{4})',row['role']),
            'returned_commitment_schema_invalid')
        roles.add(row['role'])
        by_role[row['role']]=row
    mandatory={'full_evaluation_summary','private_full_ranking_rows','release_evidence','loose_bundle_manifest','private_build_spec',
        'actual400_application_report','actual400_native_guard','private_submission_csv','private_test_input','actual_training_metadata'}
    mandatory|={f'{kind}_fold_{f}_{suffix}' for f in range(5) for kind in ('retriever','formula')
        for suffix in ('checkpoint','training_report','training_audit','training_indices')}
    require(mandatory<=roles,'returned_source_commitments_incomplete')
    for pair in training['folds']:
        for kind in ('retriever','formula'):
            for field,suffix in (('checkpoint_sha256','checkpoint'),('training_audit_sha256','training_audit'),('training_report_sha256','training_report')):
                require(pair[kind][field]==by_role[f'{kind}_fold_{pair["fold"]}_{suffix}']['sha256'],'returned_model_source_commitment_mismatch')


def validate_returned_archive(path,manifest,*,expected_run_id,expected_nonce):
    allowed_manifest={'format','run_id','receipt_nonce','validation_molecules','np_molecules','query_views_per_method','methods',
        'feature_schema_sha256','files','archiver_source_sha256','raw_structures_included','weights_included','raw_logs_included',
        'power_action_performed','archive'}
    require(set(manifest)==allowed_manifest,'returned_manifest_schema_invalid')
    require(manifest.get('format')==FORMAT and manifest.get('run_id')==expected_run_id and manifest.get('receipt_nonce')==expected_nonce
        and manifest.get('validation_molecules')==1250 and manifest.get('np_molecules')==250
        and manifest.get('query_views_per_method')==2000 and manifest.get('methods')==list(METHODS)
        and isinstance(manifest.get('feature_schema_sha256'),str) and SHA.fullmatch(manifest['feature_schema_sha256'])
        and isinstance(manifest.get('archiver_source_sha256'),str) and SHA.fullmatch(manifest['archiver_source_sha256'])
        and all(manifest.get(k) is False for k in ('raw_structures_included','weights_included','raw_logs_included','power_action_performed')),
        'returned_manifest_identity_invalid')
    require(regular(path).stat().st_size<=MAX_PUBLIC,'compressed_archive_size_limit')
    require(set(manifest['archive'])=={'path','bytes','sha256'} and manifest['archive']['path']=='stage4-public-evidence.tar.gz'
        and type(manifest['archive']['bytes']) is int and isinstance(manifest['archive']['sha256'],str)
        and SHA.fullmatch(manifest['archive']['sha256']),'returned_archive_descriptor_invalid')
    require(file_hash(path)==manifest['archive']['sha256'] and regular(path).stat().st_size==manifest['archive']['bytes'],
        'returned_archive_sha256_mismatch')
    require(isinstance(manifest['files'],list) and len(manifest['files'])==7
        and all(isinstance(r,dict) and set(r)=={'path','bytes','sha256'} and isinstance(r['path'],str)
            and type(r['bytes']) is int and 0<=r['bytes']<=MAX_PUBLIC
            and isinstance(r['sha256'],str) and SHA.fullmatch(r['sha256']) for r in manifest['files']),
        'returned_file_descriptor_invalid')
    expected={r['path']:r for r in manifest['files']};require(len(expected)==len(manifest['files']),'duplicate_returned_path')
    expected_names={'payload_manifest.json','anonymous_oof.csv','reports/recomputed_metrics.json','reports/training_summary.json',
        'reports/offline400_summary.json','reports/feature_contract.json','source_commitments.json'}
    require(set(expected)==expected_names,'public_inventory_incomplete_or_unexpected')
    with regular(path).open('rb') as f:header=f.read(10)
    require(header[:4]==b'\x1f\x8b\x08\x00' and header[4:8]==b'\0'*4,'unexpected_gzip_metadata')
    decoder=zlib.decompressobj(31)
    expanded=decoder.decompress(regular(path).read_bytes(),MAX_PUBLIC+1024*1024+1)
    require(len(expanded)<=MAX_PUBLIC+1024*1024 and not decoder.unconsumed_tail,'whole_decompressed_archive_size_limit')
    require(decoder.eof and not decoder.unused_data,'single_complete_gzip_stream_required')
    actual={};total=0;offset=0
    with tarfile.open(fileobj=io.BytesIO(expanded),mode='r:') as tar:
        for member in tar:
            require(member.isfile() and member.name in expected and member.name not in actual and member.size<=MAX_PUBLIC
                and member.offset==offset and member.offset_data==offset+512 and not member.pax_headers
                and member.uid==member.gid==0 and member.uname==member.gname=='' and member.mtime==0,
                'unsafe_or_unexpected_tar_member')
            canonical=tarfile.TarInfo(member.name);canonical.size=member.size;canonical.mode=0o644;canonical.uid=canonical.gid=canonical.mtime=0
            require(expanded[offset:offset+512]==canonical.tobuf(format=tarfile.PAX_FORMAT),'noncanonical_tar_header')
            total+=member.size;require(total<=MAX_PUBLIC,'expanded_archive_size_limit')
            data=tar.extractfile(member).read();row=expected[member.name]
            require(len(data)==row['bytes'] and hashlib.sha256(data).hexdigest()==row['sha256'],'returned_member_sha256_mismatch')
            actual[member.name]=data
            offset=member.offset_data+((member.size+511)//512)*512
            require(not any(expanded[member.offset_data+member.size:offset]),'nonzero_tar_member_padding')
            if member.name.endswith('.json'):
                parsed=json.loads(data);require(json_bytes(parsed)==data,'noncanonical_or_duplicate_key_public_json');_public_safe(parsed)
    require(len(expanded)-offset>=1024 and not any(expanded[offset:]),'unexpected_tar_trailing_payload')
    require(set(actual)==set(expected),'returned_archive_missing_member')
    inner=json.loads(actual['payload_manifest.json'])
    require(set(inner)==allowed_manifest-{'archive'} and all(inner[k]==manifest[k] for k in inner if k!='files'), 'inner_identity_mismatch')
    require({r['path']:r for r in inner['files']}=={k:v for k,v in expected.items() if k!='payload_manifest.json'},'inner_inventory_mismatch')
    reader=csv.DictReader(io.StringIO(actual['anonymous_oof.csv'].decode()));anon=list(reader)
    require(reader.fieldnames==list(COLUMNS) and len(anon)==len(METHODS)*2000,'returned_anonymous_oof_incomplete')
    seen=set()
    for row in anon:
        require(set(row)==set(COLUMNS) and all(isinstance(v,str) for v in row.values())
            and SHA.fullmatch(row['query_id_hash']) is not None and row['method'] in METHODS and row['view'] in VIEWS
            and row['fold'] in tuple(map(str,range(5))) and row['novelty_class'] in ('1','2','3')
            and row['is_natural_product_example'] in ('True','False'),'returned_anonymous_row_invalid')
        identity=(row['query_id_hash'],row['method'],row['view']);require(identity not in seen,'returned_oof_duplicate');seen.add(identity)
        rank=None if row['rank']=='' else int(row['rank']);rr=float(row['rr'])
        require((rank is None or 1<=rank<=25) and math.isfinite(rr) and math.isclose(rr,0 if rank is None else 1/rank,abs_tol=1e-12),
            'returned_oof_rank_inconsistent')
        require(row['rank']==('' if rank is None else str(rank)) and row['rr']==str(0. if rank is None else 1./rank),
            'returned_oof_numeric_text_noncanonical')
        row.update(fold=int(row['fold']),novelty_class=int(row['novelty_class']),
            is_natural_product_example=row['is_natural_product_example']=='True',rank=rank,rr=rr)
    require(anon==sorted(anon,key=lambda r:(r['query_id_hash'],r['method'],r['view'])),'returned_oof_not_key_sorted')
    metrics=json.loads(actual['reports/recomputed_metrics.json'])
    require(set(metrics)=={'methods','strict_nested','level2_crossfit_unbiased','evaluation_mode','np_weights','weights_origin'}
        and metrics.get('strict_nested') is False and metrics.get('level2_crossfit_unbiased') is False
        and metrics.get('evaluation_mode')=='exploratory_level2_crossfit' and metrics.get('np_weights')==WEIGHTS
        and metrics.get('weights_origin')=='user_hypothesis_not_verified_hidden_distribution','returned_cv_scope_misrepresented')
    verify_anonymous_metrics(anon,metrics['methods'])
    from src.pipeline.stage4_features import dataset_feature_contract
    contract=json.loads(actual['reports/feature_contract.json']);policy=contract.get('source_membership_policy',{})
    require(contract==dataset_feature_contract() and contract.get('schema_version')=='casmi26-stage4-continuous-ranker-v2' and len(contract.get('feature_names',[]))==73
        and policy.get('sha256')==semantic_hash({k:v for k,v in policy.items() if k!='sha256'})
        and contract.get('source_membership_policy_sha256')==policy.get('sha256')
        and contract.get('schema_sha256')==semantic_hash({'schema_version':contract['schema_version'],
            'feature_names':contract['feature_names'],'source_membership_policy_sha256':policy['sha256']})
        and inner.get('feature_schema_sha256')==contract['schema_sha256'],'returned_feature_contract_binding_invalid')
    validate_public_summaries(actual)
    return {'verified':True,'files':len(actual),'anonymous_rows':len(anon),'archive_sha256':manifest['archive']['sha256']}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','output','evaluation-dir','bundle-root','build-spec','application-report','guard-proof','submission','test-path'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--run-id',required=True);p.add_argument('--receipt-nonce',required=True)
    p.add_argument('--expected-test-sha256',required=True)
    p.add_argument('--private-log',type=Path,action='append',default=[])
    p.add_argument('--cache-compatibility-manifest',type=Path)
    p.add_argument('--cache-compatibility-sha256')
    p.add_argument('--evaluation-spec',type=Path)
    for name in ('source11-source-root-reader','source11-context-root-reader',
            'catalogue-source-flags-reader','catalogue-base-manifest-reader'):
        p.add_argument('--'+name,type=Path)
    args=p.parse_args(argv)
    try:
        result=archive_run(root=args.root,output=args.output,run_id=args.run_id,receipt_nonce=args.receipt_nonce,
            evaluation_dir=args.evaluation_dir,bundle_root=args.bundle_root,build_spec=args.build_spec,
            application_report=args.application_report,guard_proof=args.guard_proof,submission=args.submission,
            test_path=args.test_path,private_logs=args.private_log,expected_test_sha256=args.expected_test_sha256,
            cache_compatibility_manifest=args.cache_compatibility_manifest,
            cache_compatibility_sha256=args.cache_compatibility_sha256,evaluation_spec=args.evaluation_spec,
            source11_source_root_reader=args.source11_source_root_reader,
            source11_context_root_reader=args.source11_context_root_reader,
            catalogue_source_flags_reader=args.catalogue_source_flags_reader,
            catalogue_base_manifest_reader=args.catalogue_base_manifest_reader)
        print(json.dumps(result,sort_keys=True));return 0
    except Exception as error:
        # JSON/OS/native-library diagnostics may embed private source paths.
        value={'status':'STAGE4_ARCHIVE_REJECTED','error_class':type(error).__name__}
        if isinstance(error,ArchiveRejected):value['error_category']=str(error)
        print(json.dumps(value,sort_keys=True));return 1


if __name__=='__main__':raise SystemExit(main())
