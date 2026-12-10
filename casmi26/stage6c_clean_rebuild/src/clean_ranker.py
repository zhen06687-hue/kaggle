"""Two fresh, original LightGBM ranking trees with explicit feature OOF checks.

Only tables recomputed by clean_pipeline are admitted. Query identities (not
ordinary negative-candidate structures) must be absent from each active upstream
model's TRAINING QUERY identities. Tree cross-fitting additionally groups by
canonical query IK14. This is ordinary query cross-fitting, not evidence about
unseen molecular scaffolds or leaderboard performance. Generated tables are private.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import time
import numpy as np

OFFICIAL_SHA256='9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
FEATURE_COLUMNS=('library_max','library_mean','library_support','abs_mass_error_ppm',
 'physical_score','physical_explained','physical_m1','physical_missing',
 'analog_max','analog_mean12','analog_similarity','vt_support','vt_analog_consensus',
 'stage5_cosine','stage5_fp_soft_tanimoto','stage5_fp_logitdot','negphys',
 'logp','tpsa','hbd','hba','rings','rotatable_bonds','fraction_csp3','n_spectra','negative_fraction')
ANALOG_COLUMNS=('analog_max','analog_mean12','analog_similarity','vt_support','vt_analog_consensus',
 'physical_score','physical_explained','physical_m1','physical_missing','abs_mass_error_ppm','rings','fraction_csp3')
METADATA_COLUMNS={'query_key','candidate_key','label'}
KEY_PATTERN=re.compile(r'^[A-Z]{14}$')


def digest_file(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''): digest.update(block)
    return digest.hexdigest()

def json_write(path,value):
    Path(path).write_text(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def pool_digest(keys):
    return hashlib.sha256('\n'.join(sorted(keys)).encode()).hexdigest()

def read_keys(path):
    document=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if isinstance(document,dict):
        fields=[name for name in ('keys','identities','training_identities','training_query_identities') if name in document]
        if len(fields)!=1: raise ValueError('identity file needs exactly one explicit key-list field')
        document=document[fields[0]]
    if not isinstance(document,list) or any(not isinstance(key,str) or not KEY_PATTERN.fullmatch(key) for key in document):
        raise ValueError('identity proof is not a canonical IK14 list')
    if len(document)!=len(set(document)): raise ValueError('identity proof contains duplicates')
    return set(document)

def _receipt_path(base,record):
    path=Path(record['path'])
    path=path if path.is_absolute() else Path(base)/path
    if digest_file(path)!=record['sha256']: raise ValueError('identity/holdout proof file SHA mismatch')
    return path

def validate_feature_rows(rows,*,allow_empty=False):
    if not rows and not allow_empty: raise ValueError('empty feature table')
    by_query={}
    allowed=METADATA_COLUMNS|set(FEATURE_COLUMNS)
    for row in rows:
        if set(row)!=allowed: raise ValueError('unexpected/missing feature columns; source_count/is_pool and arbitrary old columns forbidden')
        query,candidate=row['query_key'],row['candidate_key']
        if not isinstance(query,str) or not KEY_PATTERN.fullmatch(query) or not isinstance(candidate,str) or not KEY_PATTERN.fullmatch(candidate):
            raise ValueError('query/candidate must use canonical IK14')
        if row['label'] not in (0,1): raise ValueError('ranking labels must be binary')
        if row['label']!=int(query==candidate): raise ValueError('label must equal canonical query/candidate identity match')
        if not np.isfinite(np.asarray([row[name] for name in FEATURE_COLUMNS],dtype=np.float64)).all(): raise ValueError('nonfinite feature value')
        by_query.setdefault(query,[]).append(row)
    for query,group in by_query.items():
        if len({row['candidate_key'] for row in group})!=len(group): raise ValueError('duplicate candidate identity in query')
        if sum(row['label'] for row in group)>1: raise ValueError('more than one true identity per query')
    return by_query

def verify_feature_proof(rows,manifest,base,*,fit=False):
    by_query=validate_feature_rows(rows,allow_empty=True)
    empty=manifest.get('empty_queries',[])
    if len(empty)!=len(set(empty)) or any(not isinstance(key,str) or not KEY_PATTERN.fullmatch(key) for key in empty) or set(empty)&set(by_query): raise ValueError('invalid empty-query ledger')
    queries=set(by_query)|set(empty)
    if not queries: raise ValueError('feature dataset contains no declared queries')
    if manifest.get('kind')!='stage6c_own_recomputed_features' or manifest.get('schema_version')!=1: raise ValueError('unknown/legacy feature producer')
    if manifest.get('source_train_sha256')!=OFFICIAL_SHA256: raise ValueError('features not bound to official train')
    producer=Path(__file__).with_name('clean_pipeline.py')
    if manifest.get('producer_sha256')!=digest_file(producer): raise ValueError('feature producer source SHA mismatch')
    if manifest.get('candidate_generation')!='fixed_universe_mass_retrieval_no_truth_injection': raise ValueError('candidate pool policy not verified')
    if manifest.get('feature_columns')!=list(FEATURE_COLUMNS): raise ValueError('feature schema mismatch')
    if set(manifest.get('query_keys',[]))!=queries: raise ValueError('query manifest/table mismatch')
    expected_pools={query:pool_digest([row['candidate_key'] for row in group]) for query,group in by_query.items()}
    expected_pools.update({query:pool_digest([]) for query in empty})
    if manifest.get('candidate_pool_hashes')!=expected_pools:
        raise ValueError('candidate pool altered after feature extraction')
    exclusions=read_keys(_receipt_path(base,manifest['library_exclusions']))
    if not queries<=exclusions or manifest.get('library_exclusion_scope')!='all_reference_sources_by_canonical_ik14':
        raise ValueError('library references do not exclude every feature query identity')
    active=set(manifest.get('active_learned_channels',[]))
    covered={channel:set() for channel in active}
    for proof in manifest.get('model_exclusion_proofs',[]):
        channel=proof['channel']
        if channel not in active or proof.get('identity_scope')!='training_query_identities': raise ValueError('unknown/mis-scoped upstream model proof')
        if not isinstance(proof.get('model_sha256'),str) or len(proof['model_sha256'])!=64: raise ValueError('missing upstream model SHA')
        selected=set(proof['query_keys'])
        if not selected<=queries or selected&covered[channel]: raise ValueError('duplicate/unassigned upstream query proof')
        training=read_keys(_receipt_path(base,proof['training_identities']))
        if selected&training: raise ValueError('query identity was exposed to upstream feature-model training')
        covered[channel]|=selected
    if any(value!=queries for value in covered.values()): raise ValueError('active feature channel lacks per-query exclusion proof')
    role=manifest.get('partition')
    if role not in {'ranker_fit','tuning','assessment'}: raise ValueError('unknown feature partition')
    holdout_path=_receipt_path(base,manifest['holdout_manifest'])
    holdout=json.loads(holdout_path.read_text(encoding='utf-8-sig'))
    tuning,assessment=set(holdout['tuning']),set(holdout['assessment'])
    if tuning&assessment: raise ValueError('tuning/assessment overlap')
    if fit and (role!='ranker_fit' or queries&(tuning|assessment)): raise ValueError('tree fitting may not use tuning or assessment identities')
    if role=='tuning' and not queries<=tuning: raise ValueError('tuning rows outside frozen tuning set')
    if role=='assessment' and not queries<=assessment: raise ValueError('assessment rows outside frozen assessment set')
    return by_query

def write_feature_dataset(rows,path,manifest_path,provenance):
    import pyarrow as pa
    import pyarrow.parquet as pq
    path,manifest_path=Path(path),Path(manifest_path)
    if path.exists() or manifest_path.exists(): raise FileExistsError('feature output must be NEW')
    rows=sorted(rows,key=lambda row:(row['query_key'],row['candidate_key']))
    groups=validate_feature_rows(rows,allow_empty=True)
    empty=list(provenance.get('empty_queries',[]))
    queries=set(groups)|set(empty)
    manifest=dict(provenance)
    manifest.update(schema_version=1,kind='stage6c_own_recomputed_features',source_train_sha256=OFFICIAL_SHA256,
        producer_sha256=digest_file(Path(__file__).with_name('clean_pipeline.py')),feature_columns=list(FEATURE_COLUMNS),
        candidate_generation='fixed_universe_mass_retrieval_no_truth_injection',query_keys=sorted(queries),empty_queries=sorted(empty),
        candidate_pool_hashes={query:pool_digest([row['candidate_key'] for row in groups.get(query,[])]) for query in queries})
    verify_feature_proof(rows,manifest,manifest_path.parent,fit=False)
    schema=None if rows else pa.schema([('query_key',pa.string()),('candidate_key',pa.string()),('label',pa.int8()),*[(name,pa.float32()) for name in FEATURE_COLUMNS]])
    pq.write_table(pa.Table.from_pylist(rows,schema=schema),path,compression='zstd')
    manifest['features_sha256']=digest_file(path); manifest['feature_rows']=len(rows)
    json_write(manifest_path,manifest)
    return manifest

def load_feature_dataset(path,manifest_path,*,fit=False):
    import pyarrow.parquet as pq
    manifest_path=Path(manifest_path)
    manifest=json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    if digest_file(path)!=manifest.get('features_sha256'): raise ValueError('feature table SHA mismatch')
    rows=pq.read_table(path).to_pylist()
    verify_feature_proof(rows,manifest,manifest_path.parent,fit=fit)
    return rows,manifest

def rank_metrics(rows,scores,expected_queries=None):
    groups={} if expected_queries is None else {key:[] for key in expected_queries}
    scores=np.asarray(scores,dtype=np.float64)
    if scores.shape!=(len(rows),): raise ValueError('rank scores must align with every feature row')
    for row,score in zip(rows,scores):
        if not math_isfinite(score): raise ValueError('nonfinite rank score')
        groups.setdefault(row['query_key'],[]).append((float(score),row['candidate_key'],row['label']))
    rr=[]; top=[]; covered=[]
    for group in groups.values():
        ordered=sorted(group,key=lambda value:(-value[0],value[1]))
        rank=next((index+1 for index,item in enumerate(ordered) if item[2]==1),None)
        rr.append(1/rank if rank is not None and rank<=25 else 0.)
        top.append(float(rank==1)); covered.append(float(rank is not None))
    return {'queries':len(groups),'mrr_at_25':float(np.mean(rr)),'top1':float(np.mean(top)),'candidate_coverage':float(np.mean(covered))}

def math_isfinite(value): return bool(np.isfinite(value))

def _matrix(rows,columns): return np.asarray([[row[name] for name in columns] for row in rows],dtype=np.float32)

def _fit_tree(rows,columns,seed,estimators,min_leaf):
    import lightgbm as lgb
    ordered=sorted(rows,key=lambda row:(row['query_key'],row['candidate_key']))
    groups={}
    for row in ordered: groups.setdefault(row['query_key'],[]).append(row)
    informative=[row for group in groups.values() if any(item['label'] for item in group) and len(group)>1 for row in group]
    if not informative: raise ValueError('no informative covered query groups to train ranking tree')
    sizes=[]
    for key in sorted({row['query_key'] for row in informative}): sizes.append(sum(row['query_key']==key for row in informative))
    model=lgb.LGBMRanker(objective='lambdarank',n_estimators=estimators,num_leaves=15,max_depth=5,
        learning_rate=.05,min_child_samples=min_leaf,reg_lambda=1.,random_state=seed,n_jobs=4,
        verbosity=-1,deterministic=True,force_col_wise=True,label_gain=[0,1],lambdarank_truncation_level=25)
    model.fit(_matrix(informative,columns),np.asarray([row['label'] for row in informative]),group=sizes,feature_name=list(columns))
    return model.booster_

def fit_rankers(features,feature_manifest,output_dir,*,seed=614,n_splits=3,n_estimators=128,min_leaf=10):
    """Fresh grouped OOF models, then two fresh final trees; no warm start."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    output=Path(output_dir)
    if output.exists(): raise FileExistsError('ranker output must be NEW')
    rows,proof=load_feature_dataset(features,feature_manifest,fit=True)
    queries=sorted(proof['query_keys'],key=lambda key:hashlib.sha256(f'{seed}|{key}'.encode()).hexdigest())
    if not 2<=n_splits<=len(queries) or not 1<=n_estimators<=512 or min_leaf<1: raise ValueError('invalid grouped tree-fit settings')
    folds={key:index%n_splits for index,key in enumerate(queries)}
    scores={name:np.zeros(len(rows),dtype=np.float64) for name in ('main','analog')}
    started=time.monotonic()
    for fold in range(n_splits):
        train=[row for row in rows if folds[row['query_key']]!=fold]
        indices=[index for index,row in enumerate(rows) if folds[row['query_key']]==fold]
        validation=[rows[index] for index in indices]
        if {row['query_key'] for row in train}&{row['query_key'] for row in validation}: raise AssertionError('query crossfit leakage')
        for name,columns,offset in (('main',FEATURE_COLUMNS,0),('analog',ANALOG_COLUMNS,31)):
            tree=_fit_tree(train,columns,seed+offset+fold,n_estimators,min_leaf)
            scores[name][indices]=tree.predict(_matrix(validation,columns))
        print(json.dumps({'event':'tree_oof_fold','fold':fold,'train_queries':len({row['query_key'] for row in train}),'validation_queries':len({row['query_key'] for row in validation})}),flush=True)
    output.mkdir(parents=False,exist_ok=False)
    for name,columns,offset in (('main',FEATURE_COLUMNS,0),('analog',ANALOG_COLUMNS,31)):
        _fit_tree(rows,columns,seed+offset,n_estimators,min_leaf).save_model(str(output/(name+'.txt')))
    json_write(output/'training_query_keys.json',sorted(queries))
    oof=[dict(row,main_oof=float(scores['main'][index]),analog_oof=float(scores['analog'][index]),fold=folds[row['query_key']]) for index,row in enumerate(rows)]
    pq.write_table(pa.Table.from_pylist(oof),output/'oof_predictions.parquet',compression='zstd')
    files={path.name:{'sha256':digest_file(path),'bytes':path.stat().st_size} for path in sorted(output.iterdir()) if path.is_file()}
    manifest={'schema_version':1,'status':'READY','trainer_sha256':digest_file(__file__),
        'feature_manifest_sha256':digest_file(feature_manifest),'features_sha256':digest_file(features),
        'main_columns':list(FEATURE_COLUMNS),'analog_columns':list(ANALOG_COLUMNS),
        'seed':seed,'n_splits':n_splits,'n_estimators':n_estimators,'min_leaf':min_leaf,
        'training_queries':len(queries),'files':files,'fresh_models_no_warm_start':True,
        'oof_metrics':{name:rank_metrics(rows,value,proof['query_keys']) for name,value in scores.items()},
        'empty_candidate_queries':len(proof.get('empty_queries',[])),
        'crossfit_scope':'canonical query identity groups; upstream exclusion proofs verified separately; not scaffold or leaderboard CV',
        'elapsed_seconds':time.monotonic()-started}
    json_write(output/'ranker_manifest.json',manifest)
    return manifest

class CleanRankers:
    def __init__(self,model_dir):
        import lightgbm as lgb
        root=Path(model_dir)
        self.root=root
        self.manifest=json.loads((root/'ranker_manifest.json').read_text(encoding='utf-8-sig'))
        m=self.manifest
        if m.get('status')!='READY' or m.get('schema_version')!=1 or m.get('fresh_models_no_warm_start') is not True:
            raise ValueError('unknown/unready ranking model')
        if m.get('trainer_sha256')!=digest_file(__file__) or m.get('main_columns')!=list(FEATURE_COLUMNS) or m.get('analog_columns')!=list(ANALOG_COLUMNS):
            raise ValueError('ranking source/schema differs from trained models')
        for name,receipt in m['files'].items():
            if Path(name).name!=name or digest_file(root/name)!=receipt['sha256']: raise ValueError('ranking asset SHA mismatch')
        self.models={name:lgb.Booster(model_file=str(root/(name+'.txt'))) for name in ('main','analog')}
        self.training_query_keys=read_keys(root/'training_query_keys.json')
    def score(self,rows):
        if not rows: return {'main':np.zeros(0),'analog':np.zeros(0)}
        for row in rows:
            if not np.isfinite([row[name] for name in FEATURE_COLUMNS]).all(): raise ValueError('nonfinite runtime ranker features')
        return {name:model.predict(_matrix(rows,FEATURE_COLUMNS if name=='main' else ANALOG_COLUMNS)) for name,model in self.models.items()}

def evaluate_rankers(model_dir,features,feature_manifest,output_path,*,partition):
    if partition not in ('tuning','assessment'): raise ValueError('explicit tuning/assessment partition required')
    output=Path(output_path)
    if output.exists(): raise FileExistsError('evaluation output already exists')
    rows,proof=load_feature_dataset(features,feature_manifest,fit=False)
    if proof['partition']!=partition: raise ValueError('requested evaluation partition mismatches feature proof')
    model=CleanRankers(model_dir)
    if set(proof['query_keys'])&model.training_query_keys: raise ValueError('evaluation identities overlap tree fitting')
    if partition=='assessment':
        marker=Path(model_dir)/'assessment_audit_once.json'
        with marker.open('x',encoding='utf-8') as stream:
            json.dump({'status':'started','feature_manifest_sha256':digest_file(feature_manifest)},stream)
    scores=model.score(rows)
    result={'partition':partition,'metrics':{name:rank_metrics(rows,value,proof['query_keys']) for name,value in scores.items()},
        'empty_candidate_queries':len(proof.get('empty_queries',[])),
        'feature_manifest_sha256':digest_file(feature_manifest),'model_manifest_sha256':digest_file(Path(model_dir)/'ranker_manifest.json')}
    json_write(output,result)
    return result

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--fit',action='store_true'); modes.add_argument('--evaluate',action='store_true')
    parser.add_argument('--features',required=True,type=Path); parser.add_argument('--manifest',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path); parser.add_argument('--models',type=Path)
    parser.add_argument('--partition',choices=('tuning','assessment')); parser.add_argument('--seed',type=int,default=614)
    parser.add_argument('--n-splits',type=int,default=3); parser.add_argument('--n-estimators',type=int,default=128); parser.add_argument('--min-leaf',type=int,default=10)
    args=parser.parse_args(argv)
    if args.fit: fit_rankers(args.features,args.manifest,args.output,seed=args.seed,n_splits=args.n_splits,n_estimators=args.n_estimators,min_leaf=args.min_leaf)
    else:
        if args.models is None or args.partition is None: parser.error('--evaluate needs --models and --partition')
        evaluate_rankers(args.models,args.features,args.manifest,args.output,partition=args.partition)
    return 0

if __name__=='__main__': raise SystemExit(main())