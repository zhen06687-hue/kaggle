"""Driver-level real LightGBM fits and explicit synthetic inference boundaries."""
from types import SimpleNamespace
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src.chemistry.official_identity import canonicalize_smiles_to_ik14
from src.pipeline.stage4_evaluation import (EvaluationQuery, Stage4FeatureEngine, evaluate_cases,
    predict_stage4, EXPANDED, TrainingMembershipContext)
from src.pipeline.stage4_features import build_query_features

SMILES = ['CCO','CCN','CCC','CCF','CCCl','CCCC','CCCO','CCCN','CCCF','CCCCl']


def cases():
    return [EvaluationQuery(f'private-query-{i}', i % 5,
        ({'precursor_mz': 100.+i, 'adduct':'[M+H]+','ms2_mzs':[20.,30.,40.],
          'ms2_normalized_intensities':[1.,.5,.2]},),
        canonicalize_smiles_to_ik14(text), 1+i%3, i<5) for i,text in enumerate(SMILES)]


class CatalogReport:
    usage='cv'
    def __init__(self, fold): self.query_fold=fold
    def report(self):
        return {'catalog_manifest_sha256':'a'*64,'embedding_manifest_sha256':'b'*64,'usage':'cv','query_fold':self.query_fold}


class FixtureEngine:
    """Synthetic base evidence; this fixture never claims actual CUDA."""
    def __init__(self, fold, all_cases, calls, empty=()):
        self.fold,self.lookup,self.calls,self.empty=fold,{c.query_id:(c,text) for c,text in zip(all_cases,SMILES)},calls,set(empty)
        self.catalog=CatalogReport(fold);self.runtime_cuda_verified=False;self.profiles=[]
        self.provenance={name:{'excluded_training_folds':[fold],'checkpoint_sha256':str(fold+1)*64}
                         for name in ('retriever','formula')}
        self.base_catalog_denials=set()
    def build_features(self, query_groups, *, mask, context_name):
        self.calls.append((self.fold,context_name,tuple(query_groups)))
        output={}
        for query,observed in query_groups.items():
            assert not any({'truth_key','truth_smiles','normalized_smiles','novelty_class'}.intersection(r) for r in observed)
            case,text=self.lookup[query]
            pool=[] if query in self.empty else [{'key':case.truth_key,'smiles':text,'catalog_row_id':0,'source_flags':2}]
            if case.truth_key in mask.denied_catalog_keys: pool=[]
            if query not in self.empty:
                pool.append({'key':canonicalize_smiles_to_ik14('c1ccccc1'),'smiles':'c1ccccc1','catalog_row_id':1})
            channels={c['key']:{'cosine':.9 if c['key']==case.truth_key else .1,
                'fp_soft_tanimoto':.8 if c['key']==case.truth_key else .1,
                'fp_soft_cosine':.8 if c['key']==case.truth_key else .1,
                'fp_logodds':10. if c['key']==case.truth_key else -10., 'fp_loglikelihood':-.1,
                'formula_probability':.9 if c['key']==case.truth_key else .01} for c in pool}
            output[query]=build_query_features(pool,aligned_channels=channels,query_context=observed,provenance=self.provenance,training_membership_keys=frozenset())
        return output


def run(tmp_path, *, empty=(), features_only=False):
    data=cases();calls=[]
    report=evaluate_cases(data,lambda fold:FixtureEngine(fold,data,calls,empty),tmp_path,
        expected_molecules=10,expected_np=5,development=True,features_only=features_only,
        ranker_params={'num_threads':1,'min_data_in_leaf':1,'num_leaves':4},num_boost_round=3,batch_size=1,
        binding={'synthetic_fixture':True})
    return report,calls


def test_real_ranker_fit_uses_other_folds_and_np_three_views_keep_misses(tmp_path):
    report,calls=run(tmp_path)
    assert report['status']=='STAGE4_DEVELOPMENT_OR_FEATURES_ONLY_EVALUATION'
    assert not report['full_five_fold_cv_completed'] and not report['strict_nested_fusion_completed']
    assert report['level2_crossfit_unbiased'] is False and report['lgbm_evaluation_mode']=='exploratory_level2_crossfit'
    assert report['validation_molecules']==10 and report['natural_product_molecules']==5
    assert report['expanded']['cosine_only']['mrr_at_25']==1
    np_report=report['np_views']['cosine_only']
    assert np_report['views']['NP_CLASS_3']['mrr_at_25']==0
    assert np_report['realistic_np_mrr_at_25']==pytest.approx(.67)
    assert np_report['weights_origin']=='user_hypothesis_not_verified_hidden_distribution'
    for fold in range(5):
        meta=json.loads((tmp_path/f'private_features/rankers/fold_{fold}/metadata.json').read_text())
        assert fold not in meta['training']['training_folds']
        assert meta['target_fold_labels_used_for_fit']==0 and meta['strict_nested'] is False
    assert (tmp_path/'production_ranker/model.txt').is_file()
    assert not (tmp_path/'release_evidence.json').exists()
    # GPU microbatch=1 does not break the transductive context into singletons.
    assert all(len(ids)==2 for _,view,ids in calls if view==EXPANDED)
    anonymous=(tmp_path/'anonymous_oof.csv').read_text()
    assert 'private-query' not in anonymous and 'CCO' not in anonymous
    assert (tmp_path/'private_features/oof_hmac_key').stat().st_mode & 0o777 == 0o600


def test_complete_context_feature_cache_is_reused_and_tampering_fails(tmp_path):
    _,first=run(tmp_path,features_only=True);assert first
    _,second=run(tmp_path,features_only=True);assert second==[]
    path=tmp_path/'private_features/fold_0/EXPANDED/context.json';saved=json.loads(path.read_text())
    saved['features']['private-query-0']['candidates'][0]['features']['cosine']=0.
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError,match='cache was changed'):
        run(tmp_path,features_only=True)


def test_empty_pool_is_an_actual_scoring_miss_not_truth_injection(tmp_path):
    report,_=run(tmp_path,empty={'private-query-0'})
    assert report['expanded']['cosine_only']['molecules']==10
    assert report['expanded']['cosine_only']['mrr_at_25']==pytest.approx(.9)
    values=json.loads((tmp_path/'private_features/fold_0/EXPANDED/context.json').read_text())
    assert values['features']['private-query-0']['candidates']==[]


def test_partial_experiment_requires_explicit_development(tmp_path):
    data=cases()
    with pytest.raises(ValueError,match='development'):
        evaluate_cases(data,lambda fold:None,tmp_path,expected_molecules=10,expected_np=5)


def test_feature_engine_rejects_deployment_models_and_mixed_fold_proofs():
    catalog=CatalogReport(0)
    with pytest.raises(ValueError,match='ensemble'):
        Stage4FeatureEngine(catalog=catalog,retriever=SimpleNamespace(predictors={0:None,1:None}),
            formula=None,library=None,reference_mask=[],fold=0,
            base_model_provenance={'retriever':{'excluded_training_folds':[0]}})
    with pytest.raises(ValueError,match='reporting-fold'):
        Stage4FeatureEngine(catalog=catalog,retriever=SimpleNamespace(predictors={0:None}),
            formula=None,library=None,reference_mask=[],fold=0,
            base_model_provenance={'retriever':{'excluded_training_folds':[1]}})


def test_retriever_missing_candidate_or_channel_is_not_silently_zero_filled():
    predictor=SimpleNamespace(predictors={0:None},last_profile={'folds':[0],'actual_cuda':False},
        score_many=lambda *a,**kw:[np.zeros((1,4))])
    engine=Stage4FeatureEngine(catalog=CatalogReport(0),retriever=predictor,formula=None,library=None,
        reference_mask=[],fold=0,base_model_provenance={'retriever':{'excluded_training_folds':[0]}})
    with pytest.raises(ValueError,match='exactly once'):
        engine._scores([[{}]],[[{'key':'A'*14}]],SimpleNamespace(denied_catalog_keys=()))


class ProductionFixture:
    fold=None;runtime_cuda_verified=False;profiles=[]
    retriever=SimpleNamespace(predictors={f:None for f in range(5)})
    catalog=SimpleNamespace(report=lambda:{'synthetic_fixture':True})
    def build_features(self,groups,*,mask,context_name):
        assert not mask.denied_catalog_keys
        self.seen=list(groups)
        return {query:{'candidates':[{'smiles':'C','key':canonicalize_smiles_to_ik14('C')}]} for query in groups}


def test_full_inference_runs_every_current_id_without_fixed400_or_fallback(tmp_path):
    test=tmp_path/'actual_test.parquet'
    pl.DataFrame({'molecule_id':['x','y','x','z','w','q','r','s'],'precursor_mz':[20.]*8,
        'adduct':['[M+H]+']*8,'ms2_mzs':[[10.]]*8,'ms2_normalized_intensities':[[1.]]*8}).write_parquet(test)
    engine=ProductionFixture();ranker=SimpleNamespace(rank=lambda record,top_k:record['candidates'])
    result=predict_stage4(test,tmp_path/'submission.csv',engine=engine,ranker=ranker,expected_molecules=7,require_cuda=False)
    assert result['actual_inference_molecules']==7 and result['fallback_molecules']==0
    assert result['submission_validation']['assertions_count']==10
    assert result['status']=='STAGE4_DEVELOPMENT_INFERENCE' and result['all_current_test_molecules_inferred']
    assert engine.seen==['x','y','z','w','q','r','s']
    with pytest.raises(ValueError,match='CUDA'):
        predict_stage4(test,tmp_path/'unverified.csv',engine=engine,ranker=ranker,require_cuda=True)


def test_actual_feature_engine_joins_dynamic_masked_product_without_catalog_recovery(monkeypatch):
    """Real chemical transformation and 73-feature join; NN/CF are explicit fixtures."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    import src.pipeline.stage4_evaluation as driver
    from src.denovo.virtual_np_expansion import NaturalProductSeedIndex, VirtualNPExpander
    from src.evaluation.stage4_np_views import NaturalProductMask
    from src.retrieval.candidate_db import SOURCE_FLAGS
    from src.reranker.metfrag_shield import MetFragShield
    from src.pipeline.stage4_features import feature_matrix

    texts = ['CCO','COC','CCOC']
    data = sorted([(text,float(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(text)))) for text in texts], key=lambda x:x[1])
    rows = [{'key':canonicalize_smiles_to_ik14(text),'smiles':text,'catalog_row_id':i,
             'exact_mass':mass,'formula':rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(text)),
             'source_flags':3,'np_likeness':0.,'origin':'catalog'} for i,(text,mass) in enumerate(data)]
    class TinyCatalog:
        usage='cv';query_fold=0;manifest_sha256='a'*64
        manifest={'source_flags':SOURCE_FLAGS,'rows':len(rows)}
        masses=np.asarray([r['exact_mass']for r in rows]);source_flags=np.asarray([2]*len(rows))
        keys=np.asarray([r['key']for r in rows],dtype='S14');np_likeness=np.zeros(len(rows))
        def __len__(self):return len(rows)
        def smiles(self,row):return rows[row]['smiles']
        def search_mass(self,mass,ppm,*,denied_catalog_keys):
            return [r['catalog_row_id'] for r in rows if r['key'] not in denied_catalog_keys and abs(r['exact_mass']-mass)/mass*1e6<=ppm]
        def candidate_records(self,ids,**kwargs):return [dict(rows[i])for i in ids]
    target=canonicalize_smiles_to_ik14('CCO');parent=canonicalize_smiles_to_ik14('CCOC')
    catalog=TinyCatalog()
    virtual=VirtualNPExpander(NaturalProductSeedIndex.from_catalog(catalog),catalog,transforms=['o_methyl_remove'])
    targetmass=next(r['exact_mass']for r in rows if r['key']==target)
    refcalls=[]
    def collect(observed,library,allowed,**kwargs):
        refcalls.append((allowed.copy(),set(kwargs['denied_reference_keys'])))
        return {'multi':[],'generated':[],'fallback':[],
                'mass':{'mass_hypotheses':[{'neutral_mass':targetmass}]}}
    monkeypatch.setattr(driver,'collect_continuous_stage2_evidence',collect)
    class NNFixture:
        predictors={0:None};last_profile={};calls=[]
        def score_many(self,groups,pools,**kwargs):
            self.calls.append(pools)
            for pool in pools:
                dynamic=next(r for r in pool if r['key']==target)
                if dynamic['catalog_row_id'] is None:
                    assert dynamic['parent_key']==parent
                    assert dynamic['formula']=='C2H6O' and dynamic['source_flags']==0
                    assert dynamic['transform_steps']==['o_methyl_remove']
            self.last_profile={'folds':[0],'actual_cuda':False,'synthetic_fixture':True}
            return [np.tile([.7,4.,-.2,.6,.7],(len(pool),1))for pool in pools]
    class CF:
        def __init__(self):self.calls=0
        def predict_many(self,groups):
            self.calls+=1
            return [{'status':'ok','probabilities':{'C2H6O':.9}}for group in groups]
    # Stored legacy key differs from official identity: masks must catch both.
    cf=CF();nn=NNFixture();library=SimpleNamespace(metadata=pl.DataFrame({'tautomer_inchikey14':['L'*14,parent]}))
    engine=Stage4FeatureEngine(catalog=catalog,retriever=nn,formula=cf,library=library,
        reference_mask=[True,True],fold=0,base_model_provenance={k:{'excluded_training_folds':[0]}for k in ('retriever','formula')},
        virtual_expander=virtual,shield=MetFragShield(),options={'enable_network':True},
        training_membership_context=TrainingMembershipContext({parent},np.asarray([target,parent],dtype='S14'),provenance={'scope':'cv_fold','fold':0}))
    mask=NaturalProductMask('NP_CLASS_3',frozenset([target]),frozenset([target]),frozenset([target]))
    observed=[{'molecule_id':'q','precursor_mz':targetmass+1.007276466621,'adduct':'[M+H]+',
               'ms2_mzs':[15.,29.,31.],'ms2_normalized_intensities':[1.,.5,.3]}]
    record=engine.build_features({'q':observed},mask=mask,context_name='NP_CLASS_3')['q']
    assert feature_matrix(record).shape==(2,73)
    row=next(r for r in record['candidates']if r['key']==target)
    assert row['catalog_row_id'] is None and row['features']['virtual_np_candidate']==1
    assert row['features']['formula_probability']==.9 and row['features']['candidate_in_catalog']==0
    assert row['features']['in_natural_product_source']==0 and row['features']['virtual_route_prior']==1
    assert row['features']['in_train']==0 and row['features']['source_count']==0
    assert row['features']['metfrag_features_available']==1 and record['query_labels_used'] is False
    assert refcalls[0][0].tolist()==[False,True] and refcalls[0][1]=={target}
    assert not engine.runtime_cuda_verified and cf.calls==1
    engine.build_features({'q':observed},mask=mask,context_name='same-observation')
    assert cf.calls==1 and engine.chemistry.calls==1
    changed=[dict(observed[0],precursor_mz=observed[0]['precursor_mz']+.00001)]
    engine.build_features({'q':changed},mask=mask,context_name='changed-observation')
    assert cf.calls==2
    with pytest.raises(ValueError,match='observed'):
        engine.build_features({'q':[dict(observed[0],truth_formula='C2H6O')]},mask=mask)
    # The same candidate has train membership only while a legal reference is present.
    c1=engine.build_features({'q':observed},mask=NaturalProductMask('NP_CLASS_1',frozenset(),frozenset(),frozenset()))['q']
    actual=next(row for row in c1['candidates']if row['key']==target)
    assert actual['features']['in_train']==1 and actual['features']['source_count']==2
    c2=engine.build_features({'q':observed},mask=NaturalProductMask('NP_CLASS_2',frozenset([target]),frozenset(),frozenset()))['q']
    actual=next(row for row in c2['candidates']if row['key']==target)
    assert actual['features']['in_train']==0 and actual['features']['source_count']==1
    assert actual['source_flags_audit']['raw_source_flags']==3


def test_production_engine_requires_both_fivefold_model_families():
    with pytest.raises(ValueError,match='NN and CF'):
        Stage4FeatureEngine(catalog=None,retriever=SimpleNamespace(predictors=dict.fromkeys(range(5))),
            formula=SimpleNamespace(predictors=[None]*4),library=None,reference_mask=[],base_model_provenance={})


def test_algorithm_config_binds_actual_defaults_rulebank_and_fragment_limits():
    from src.pipeline.stage2 import DEFAULT_CONFIG
    from src.reranker.metfrag_shield import MetFragShield
    nn=SimpleNamespace(predictors={0:None},pos_weight=20.,temperature=1.)
    engine=Stage4FeatureEngine(catalog=CatalogReport(0),retriever=nn,formula=None,library=None,
        reference_mask=[],fold=0,base_model_provenance={'retriever':{'excluded_training_folds':[0]}},
        shield=MetFragShield(),options={'enable_network':True})
    bound=engine.feature_algorithm_config()
    assert bound['stage2_config']==DEFAULT_CONFIG and bound['engine_options']=={'enable_network':True}
    assert bound['metfrag']['config']['max_broken_bonds']==2
    assert bound['fingerprint_calibration']=={'pos_weight':20.,'temperature':1.}
    assert bound['virtual_np']['enabled'] is False and len(bound['virtual_np']['rulebank_sha256'])==64
    engine.options['enable_network']=False
    assert engine.feature_algorithm_config()!=bound


def test_cv_refuses_algorithm_option_drift_between_reporting_folds(tmp_path):
    data=cases();calls=[]
    def factory(fold):
        engine=FixtureEngine(fold,data,calls)
        engine.feature_algorithm_config=lambda:{'candidate_cap':150 if fold==0 else 80}
        return engine
    with pytest.raises(ValueError,match='different feature algorithm'):
        evaluate_cases(data,factory,tmp_path,expected_molecules=10,expected_np=5,
            development=True,features_only=True)


def test_full_pool_fp_diagnostic_preserves_candidate_dropped_by_multichannel_top150():
    from src.pipeline.stage4_evaluation import _full_pool_diagnostics, _rank
    # Explicit synthetic channel matrices: FP-best is outside the fused shortlist.
    pool=[{'key':f'K{i:013d}','smiles':f'fixture-{i}','catalog_row_id':i}for i in range(151)]
    channels={row['key']:{'cosine':1. if i<150 else -1.,'fp_soft_tanimoto':.1 if i<150 else .95,
        'fp_soft_cosine':.1,'fp_logodds':0.,'fp_loglikelihood':0.}for i,row in enumerate(pool)}
    record=build_query_features(pool,aligned_channels=channels,top_k=150,training_membership_keys=frozenset())
    dropped=pool[-1]['key']
    assert dropped not in {row['key']for row in record['candidates']}
    diagnostic=_full_pool_diagnostics(pool,channels);record['diagnostic_full_pool']=diagnostic
    assert _rank(record,'fingerprint_only_full_pool')[0]['key']==dropped
    assert _rank(record,'fingerprint_only_catalog_mass_pool')[0]['key']==dropped
    assert _rank(record,'fingerprint_only')[0]['key']!=dropped
    assert diagnostic['full_pool_candidates']==151 and diagnostic['neural_or_fingerprint_reencoding'] is False
    assert 'truth_key' not in json.dumps(diagnostic)
    # Generated-only candidates are part of augmented diagnostics, not catalog-only.
    generated={'key':'Z'*14,'smiles':'C','catalog_row_id':None}
    channels[generated['key']]={'cosine':.8,'fp_soft_tanimoto':1.}
    diagnostic=_full_pool_diagnostics(pool+[generated],channels)
    assert diagnostic['rankings']['fingerprint_only_full_pool'][0]['key']==generated['key']
    assert generated['key'] not in {r['key']for r in diagnostic['rankings']['fingerprint_only_catalog_mass_pool']}


def test_evaluation_labels_are_rejected_before_observed_feature_context():
    from src.evaluation.stage4_np_views import NaturalProductMask
    engine=Stage4FeatureEngine(catalog=CatalogReport(0),retriever=SimpleNamespace(predictors={0:None}),
        formula=None,library=None,reference_mask=[],fold=0,base_model_provenance={'retriever':{'excluded_training_folds':[0]}})
    mask=NaturalProductMask('view',frozenset(),frozenset(),frozenset())
    for label in ('np_view','NP_view','view','is_np','is_natural_product_example','novelty_class'):
        with pytest.raises(ValueError,match='observed'):
            engine.build_features({'q':[{'precursor_mz':100.,label:1}]},mask=mask)


def test_full_pool_diagnostics_score_every_query_and_each_np_masked_view(tmp_path):
    from src.pipeline.stage4_evaluation import _full_pool_diagnostics
    data=cases();calls=[]
    class DiagnosticFixture(FixtureEngine):
        def build_features(self,*args,**kwargs):
            records=super().build_features(*args,**kwargs)
            for record in records.values():
                # Synthetic fixture reuses its already scored channels; generation masks are unchanged.
                record['diagnostic_full_pool']=_full_pool_diagnostics(record['candidates'],
                    {row['key']:row['features']for row in record['candidates']})
            return records
    report=evaluate_cases(data,lambda f:DiagnosticFixture(f,data,calls),tmp_path,
        expected_molecules=10,expected_np=5,development=True,features_only=True)
    assert report['full_pool_diagnostics_available']
    assert report['expanded']['fingerprint_only_full_pool']['molecules']==10
    assert report['expanded']['cosine_only_catalog_mass_pool']['molecules']==10
    np_report=report['np_views']['fingerprint_only_catalog_mass_pool']
    assert np_report['scored_query_views']==15
    assert np_report['views']['NP_CLASS_3']['mrr_at_25']==0
    assert report['ablation_pool_scope']['fingerprint_only']=='shared multichannel top150 shortlist'
    assert report['ablation_pool_scope']['fingerprint_only_catalog_mass_pool']=='full catalogue mass pool before top150'


def test_membership_context_uses_actual_reference_mask_and_never_removes_real_nn_keys():
    a,b,c=('A'*14,'B'*14,'C'*14)
    context=TrainingMembershipContext({b},np.asarray([a,b,a,c],dtype='S14'),provenance={'scope':'cv_fold','fold':0})
    allowed=np.asarray([True,True,True,False])
    keys,audit=context.available_keys(allowed)
    assert keys=={a,b}and audit['allowed_reference_rows']==3 and audit['allowed_reference_molecules']==2
    masked=context.apply_reference_denials(allowed,{a})
    assert masked.tolist()==[False,True,False,False]
    keys,audit=context.available_keys(masked)
    assert keys=={b}and audit['query_truth_or_novelty_used']is False
    assert context.available_keys(masked)[0]=={b}and context.cache_hits==1
    # A denied catalogue/seed key actually learned by another reporting-fold model
    # remains genuine NN membership; only reference availability is counterfactual.
    trained=TrainingMembershipContext({a},np.asarray([a],dtype='S14'),provenance={'scope':'cv_fold','fold':0})
    assert trained.available_keys(trained.apply_reference_denials(np.asarray([True]),{a}))[0]=={a}
    with pytest.raises(ValueError,match='actual current'):
        context.available_keys(np.asarray([True]))


def membership_fixture(tmp_path):
    """Real cache identities, independent frozen pool digest; no real GPU training."""
    import hashlib
    from src.data.stage3_identity_cache import _mechanical_identity, _source_bindings, CACHE_VERSION
    from src.pipeline.stage3 import TrainingMolecule
    from src.pipeline.stage4_training import molecule_pool_sha256
    from src.pipeline.stage4_evaluation import sha256
    meta=tmp_path/'metadata.parquet';cache=tmp_path/'cache';cache.mkdir()
    texts=['CCO','CCN','OCC','CCO','CCC','CCCC','CCF']
    libs=['enveda-np-examples','gnps','riken','enveda-180','gnps','other','other']
    instruments=['timsTOF','qtof','orbitrap','TIMS-TOF','qtof','qtof','qtof']
    pl.DataFrame({'row_id':list(range(7)),'is_clean':[True]*7,'normalized_smiles':texts,
        'ingest_lib':libs,'instrument_type':instruments}).write_parquet(meta)
    attrs={text:_mechanical_identity(text)for text in set(texts)}
    pl.DataFrame(list(attrs.values())).write_parquet(cache/'identities.parquet')
    cache_manifest={'version':CACHE_VERSION,**_source_bindings(),'metadata_sha256':sha256(meta),
        'rows':len(attrs),'identities_sha256':sha256(cache/'identities.parquet'),
        'identities_size_bytes':(cache/'identities.parquet').stat().st_size}
    (cache/'manifest.json').write_text(json.dumps(cache_manifest))
    training_sets=[[0,1,2,3],[1,4],[4],[5],[1]];sources=[]
    for fold,ids in enumerate(training_sets):
        directory=tmp_path/f'fold_{fold}';directory.mkdir()
        indices=directory/'train.parquet';pl.DataFrame({'row_id':list(reversed(ids))}).write_parquet(indices)
        audit={'training_indices_path':str(indices),'train_indices_sha256':sha256(indices),
            'metadata_sha256':sha256(meta),'excluded_training_folds':[fold],
            'official_identity_overlap':0,'legacy_identity_overlap':0,'exact_spectrum_overlap':0}
        audit_path=directory/'audit.json';audit_path.write_text(json.dumps(audit))
        molecules={}
        # Independent original TrainingMolecule assembly in metadata file order.
        for rid,text in enumerate(texts):
            if rid not in ids:continue
            record=attrs[text];key=record['official_key']
            if key not in molecules:molecules[key]=TrainingMolecule(key,text,[],[],[],record['exact_mass'],record['formula'])
            m=molecules[key];m.row_ids.append(rid)
            if libs[rid].startswith('enveda')and 'tims' in instruments[rid].lower():m.domain_row_ids.append(rid)
            if libs[rid]in {'riken','gnps'}:m.natural_row_ids.append(rid)
        report={'synthetic_fixture':True,'formal_training_completed':True,'checkpoint_sha256':str(fold+1)*64,
            'training_molecules':len(molecules),'molecule_pool_sha256':molecule_pool_sha256(sorted(molecules.values(),key=lambda m:m.key)),
            'training_pool_verification':{'formal_full_pool_verified':True,'audited_spectra':len(ids),'provided_spectra':len(ids)},
            'training_provenance':{'metadata_sha256':sha256(meta),'excluded_training_folds':[fold],
                'train_indices_sha256':sha256(indices),'training_audit_sha256':sha256(audit_path)}}
        report_path=directory/'report.json';report_path.write_text(json.dumps(report))
        sources.append({'fold':fold,'report':report_path,'audit':audit_path,'checkpoint_sha256':report['checkpoint_sha256']})
    index=tmp_path/'index';index.mkdir()
    pl.DataFrame({'row_id':[1,4],'normalized_smiles':['CCN','CCC']}).write_parquet(index/'metadata.parquet')
    index_manifest={'inputs':{'clean_meta':{'sha256':sha256(meta)}},'files':[{'name':'metadata.parquet',
        'sha256':sha256(index/'metadata.parquet'),'size_bytes':(index/'metadata.parquet').stat().st_size}]}
    (index/'manifest.json').write_text(json.dumps(index_manifest))
    return meta,cache,index,sources,attrs


def test_actual_training_pool_digest_alias_rows_and_public_union_excludes_unseen_clean_keys(tmp_path):
    from src.pipeline.stage4_evaluation import export_public_training_membership,load_public_training_membership,sha256
    meta,cache,index,sources,attrs=membership_fixture(tmp_path)
    out=tmp_path/'public'
    manifest=export_public_training_membership(meta,cache,out,nn_training_sources=sources,stage2_index=index,
        expected_identity_cache_manifest_sha256=sha256(cache/'manifest.json'))
    assert manifest['nn_training_union_molecules']==4 and manifest['allowed_reference_molecules']==2
    assert manifest['key_count']==4 and manifest['clean_molecules']==5 and manifest['clean_keys_outside_actual_union']==1
    assert manifest['clean_keys_equals_actual_union']is False
    assert len(manifest['nn_training_sources'])==5 and all(row['actual_pool_digest_recomputed']for row in manifest['nn_training_sources'])
    context=load_public_training_membership(out,reference_rows=2,expected_metadata_sha256=sha256(meta))
    keys,audit=context.available_keys(np.asarray([True,True]))
    assert attrs['CCF']['official_key']not in keys and audit['allowed_reference_molecules']==2
    assert audit['audited_nn_training_molecules']==4
    with pytest.raises(ValueError,match='cannot substitute'):
        context.available_keys(np.asarray([False,True]))
    assert export_public_training_membership(meta,cache,out,nn_training_sources=sources,stage2_index=index)==manifest
    # Changing a source report cannot reuse an earlier membership receipt.
    report=json.loads(sources[0]['report'].read_text());report['molecule_pool_sha256']='f'*64
    sources[0]['report'].write_text(json.dumps(report))
    with pytest.raises(ValueError,match='another actual model'):
        export_public_training_membership(meta,cache,out,nn_training_sources=sources,stage2_index=index)


def test_public_union_rejects_wrong_pool_digest_reference_alias_and_identity_manifest(tmp_path):
    from src.pipeline.stage4_evaluation import export_public_training_membership,sha256
    meta,cache,index,sources,attrs=membership_fixture(tmp_path)
    with pytest.raises(ValueError,match='manifest pin'):
        export_public_training_membership(meta,cache,tmp_path/'pin',nn_training_sources=sources,stage2_index=index,
            expected_identity_cache_manifest_sha256='f'*64)
    report=json.loads(sources[0]['report'].read_text());original=report['molecule_pool_sha256'];report['molecule_pool_sha256']='f'*64
    sources[0]['report'].write_text(json.dumps(report))
    with pytest.raises(ValueError,match='pool digest'):
        export_public_training_membership(meta,cache,tmp_path/'bad',nn_training_sources=sources,stage2_index=index)
    report['molecule_pool_sha256']=original;sources[0]['report'].write_text(json.dumps(report))
    # Same official identity under a DIFFERENT literal input still violates row provenance.
    pl.DataFrame({'row_id':[1,4],'normalized_smiles':['NCC','CCC']}).write_parquet(index/'metadata.parquet')
    m=json.loads((index/'manifest.json').read_text());m['files'][0].update(sha256=sha256(index/'metadata.parquet'),size_bytes=(index/'metadata.parquet').stat().st_size)
    (index/'manifest.json').write_text(json.dumps(m))
    with pytest.raises(ValueError,match='serialized|serialized|identities do not match'):
        export_public_training_membership(meta,cache,tmp_path/'badref',nn_training_sources=sources,stage2_index=index)


def test_existing_class3_reference_denials_cover_both_namespaces_without_touching_nn_pool():
    a,b,c=('A'*14,'B'*14,'C'*14)
    # Row0 matches the denial only in its official identity; row1 only in legacy.
    context=TrainingMembershipContext({c},np.asarray([a,b,c],dtype='S14'),provenance={'scope':'cv_fold','fold':0})
    mask=context.masked_reference_rows(np.asarray([True,True,True]),np.asarray(['L'*14,a,c]),{a})
    assert mask.tolist()==[False,False,True]
    membership,audit=context.available_keys(mask)
    assert membership=={c}and context.training_keys=={c}and audit['allowed_reference_rows']==1


def test_runner_requires_real_identity_manifest_pin_before_any_large_data_hash(tmp_path):
    from src.pipeline.stage4_evaluation import ManifestEvaluationRunner
    with pytest.raises(ValueError,match='identity_cache and its actual manifest'):
        ManifestEvaluationRunner({},tmp_path,output=tmp_path/'out')
