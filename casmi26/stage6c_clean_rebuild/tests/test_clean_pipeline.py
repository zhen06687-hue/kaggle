"""Original runtime integration with real RDKit and newly fitted LightGBM trees."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).parents[1]/'src'))
import clean_pipeline as p
import clean_ranker as r
try:
    from rdkit import rdBase
    HAVE_CHEM=rdBase.rdkitVersion=='2026.03.3'
except ImportError: HAVE_CHEM=False

def disabled_config(**overrides):
    values={'stage5_enabled':False,'negphys_enabled':False,'forward_enabled':False,'virtual_enabled':False,
        'disabled_reasons':{'stage5':'unit fixture has no approved checkpoint','negphys':'unit fixture has no trained checkpoint',
            'forward':'unit fixture has no audited MSG assets','virtual':'unit fixture uses fixed structural candidates'}}
    values.update(overrides); return p.PipelineConfig(**values)

def spectrum(adduct='[M+H]+',polarity=1):
    from library_core import adduct_definition
    _,definition=adduct_definition(adduct,polarity)
    mass=46.041864812
    return {'mzs':[15.023,31.018,47.04914],'intensities':[.2,1.,.4],
        'precursor_mz':(mass*definition.multiplier+definition.shift)/abs(definition.charge),
        'adduct':adduct,'polarity':polarity,'instrument_type':'timsTOF','collision_energy_ev':[20.]}

class GuardTests(unittest.TestCase):
    def test_fuse_genfix_strat_and_global_swap_cap15(self):
        cfg=p.PipelineConfig(); candidates=[{'candidate_id':'A'*14,'generated':False},{'candidate_id':'B'*14,'generated':True}]
        baseline=[row['candidate_id'] for row in candidates]
        common={'physical_evidence':True,'forward_available':False,'negative':True,'config':cfg}
        order,reasons,swapped=p.apply_guards(candidates,[.1,.9],baseline,[.9,.1],{'negphys':[0,1],'stage5_cosine':[0,1]},swap_state={'count':0},**common)
        self.assertEqual(order[0],0); self.assertFalse(swapped); self.assertIn('FUSE_KEEP1:library_threshold',reasons)
        order,reasons,_=p.apply_guards(candidates,[.1,.9],baseline,[.1,.1],{},swap_state={'count':0},**common)
        self.assertEqual(order[0],0); self.assertTrue(any('genfix' in reason for reason in reasons))
        candidates[1]['generated']=False; state={'count':0}
        outcomes=[]
        for _ in range(20):
            order,_,swapped=p.apply_guards(candidates,[.9,.1],baseline,[.1,.1],{'negphys':[0,1],'stage5_cosine':[0,1]},swap_state=state,**common)
            outcomes.append(swapped)
        self.assertEqual(state['count'],15); self.assertEqual(sum(outcomes),15)
        order,reasons,_=p.apply_guards(candidates,[.1,.9],baseline,[0,0],{},physical_evidence=False,
            forward_available=False,negative=False,config=cfg,swap_state={'count':0})
        self.assertEqual(order[0],0); self.assertTrue(any('STRAT' in reason for reason in reasons))
    def test_missing_required_asset_and_unexplained_disable_fail(self):
        with self.assertRaises(ValueError): p.Pipeline(None,None)
        with self.assertRaises(ValueError): p.PipelineConfig(stage5_enabled=False).validate()
    def test_mass_options_default_raw_and_soft_window_retains_broad_policy(self):
        views=[p.standard_spectrum(spectrum()),p.standard_spectrum(spectrum('[M-H]-',-1))]
        raw=p.query_mass_policy(views,p.PipelineConfig())
        self.assertEqual(raw['center_ppm'],0); self.assertEqual(raw['neutral_band_ppm'],0)
        config=p.PipelineConfig(tims_mass_prior_enabled=True,paired_mass_tightening_enabled=True)
        prior=p.query_mass_policy(views,config)
        self.assertTrue(prior['paired_window_active']); self.assertEqual(prior['neutral_band_ppm'],3)
        self.assertEqual(prior['center_ppm'],-1.5); self.assertIn('broad',prior['policy'])
        observed=100.
        self.assertEqual(p.mass_error_cost(observed*(1-1.5e-6),observed,prior),0)
        self.assertGreater(p.mass_error_cost(observed*(1+8e-6),observed,prior),0)
    def test_measured_subgroups_baseline_final_and_empty_denominators(self):
        queries=['A'*14,'B'*14,'C'*14]; decoy='D'*14; bundles=[]
        for index,query in enumerate(queries):
            candidates=[{'candidate_id':query},{'candidate_id':decoy}] if index<2 else []
            baseline=[decoy,query] if index==0 else [query,decoy] if index==1 else []
            final=[query,decoy] if index==0 else [decoy,query] if index==1 else []
            modes=[1] if index==0 else [-1] if index==1 else [1,-1]
            bundles.append({'query_key':query,'spectra':[{'polarity':mode} for mode in modes],
                'baseline_keys':baseline,'all_candidates':candidates,'candidates':candidates,
                'prediction':[{'candidate_id':key} for key in final]})
        report=p.baseline_final_comparison(bundles,{query:query for query in queries})
        self.assertEqual(report['overall']['final']['queries'],3)
        self.assertAlmostEqual(report['overall']['final']['mrr_at_25'],.5)
        self.assertEqual(report['subgroups']['positive_only']['delta']['mrr_at_25'],.5)
        self.assertEqual(report['subgroups']['negative_only']['delta']['mrr_at_25'],-.5)
        mixed=report['subgroups']['mixed']['final']
        self.assertEqual(mixed['candidate_coverage'],0); self.assertEqual(mixed['empty_candidate_queries'],1)
        empty=p.baseline_final_comparison(bundles[:1],{queries[0]:queries[0]})
        self.assertIsNone(empty['subgroups']['negative_only']['final']['mrr_at_25'])
    def test_forward_filters_non_H_before_backend(self):
        class Backend:
            calls=0
            def score(self,spectra,candidates,molecule_id):
                self.calls+=1
                if any(row['adduct']!='[M+H]+' for row in spectra): raise AssertionError('Na passed to backend')
                return {row['candidate_id']:{'iceberg_available':1,'iceberg_cosine':.8,'glacier_available':1,'glacier_cosine':.6} for row in candidates},{'one_view':True}
        backend=Backend(); adapter=p.OfficialForwardAdapter(backend); candidates=[{'candidate_id':'A'*14,'smiles':'CCO'}]
        values,mask,report=adapter.score('q',[spectrum('[M+Na]+')],candidates)
        self.assertEqual(backend.calls,0); self.assertFalse(mask.any())
        values,mask,report=adapter.score('q',[spectrum('[M+Na]+'),spectrum()],candidates)
        self.assertEqual(backend.calls,1); self.assertAlmostEqual(values[0],.7); self.assertTrue(mask.all())

@unittest.skipUnless(HAVE_CHEM,'requires real pinned RDKit2026.03.3')
class PipelineIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory(); cls.root=Path(cls.temp.name)
        normalize=p.Canonicalizer(); cls.structures=[normalize(smiles) for smiles in ('CCO','COC','CCCO','CC(C)O','CCCCO','CC(C)CO')]
        keys=[row.candidate_id for row in cls.structures]
        cls.candidates=[{'candidate_id':row.candidate_id,'smiles':row.smiles,'exact_mass':row.exact_mass,'generated':False,'parent_keys':[]} for row in cls.structures[:2]]
        cls.ethanol=cls.candidates[0]; cls.ether=cls.candidates[1]
        excluded=cls.root/'exclude.json'; r.json_write(excluded,keys)
        holdout=cls.root/'holdout.json'; r.json_write(holdout,{'tuning':[],'assessment':[]})
        rows=[]
        for index,query in enumerate(keys):
            for candidate in (query,keys[(index+1)%len(keys)]):
                label=int(candidate==query)
                values={name:(float(label) if name in ('library_max','analog_max','physical_score') else .1) for name in r.FEATURE_COLUMNS}
                rows.append(dict(values,query_key=query,candidate_key=candidate,label=label))
        provenance={'partition':'ranker_fit','holdout_manifest':{'path':str(holdout),'sha256':r.digest_file(holdout)},
            'library_exclusions':{'path':str(excluded),'sha256':r.digest_file(excluded)},'library_exclusion_scope':'all_reference_sources_by_canonical_ik14',
            'active_learned_channels':[],'model_exclusion_proofs':[]}
        r.write_feature_dataset(rows,cls.root/'features.parquet',cls.root/'proof.json',provenance)
        cls.model_dir=cls.root/'trees'; r.fit_rankers(cls.root/'features.parquet',cls.root/'proof.json',cls.model_dir,n_splits=3,n_estimators=8,min_leaf=1)
        cls.rankers=r.CleanRankers(cls.model_dir)
    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()
    def engine(self,*,library_score=.9,transient=False):
        owner=self
        class Library:
            failed=False
            def search(self,*args,**kwargs):
                if transient and not self.failed: self.failed=True; raise RuntimeError('intentional recoverable unit failure')
                if owner.ethanol['candidate_id'] in kwargs.get('exclude_keys',set()): return []
                return [{'key':owner.ethanol['candidate_id'],'smiles':owner.ethanol['smiles'],'library_max':library_score}]
        class Candidates:
            virtual=None
            def retrieve(self,*args,**kwargs): return copy.deepcopy(owner.candidates)
        return p.Pipeline(Library(),Candidates(),config=disabled_config(),rankers=self.rankers)
    def test_validation_keeps_query_with_one_unsupported_adduct_view(self):
        engine=self.engine()
        key=self.ethanol['candidate_id']
        unknown=dict(spectrum('[M-H]-',-1),adduct='[2M+C2H4O2-H]-')
        result=engine.extract_features(key,[unknown,spectrum()],{key},query_key=key)
        self.assertEqual(result['reports']['unsupported_validation_views'],{'[2M+C2H4O2-H]-':1})
        self.assertEqual(len(result['spectra']),1)
        self.assertEqual(p.unsupported_validation_views([result]),{'[2M+C2H4O2-H]-':1})
        with self.assertRaises(p.UnsupportedAdduct):
            engine.extract_features('public',[unknown,spectrum()],set())
        mismatch=dict(spectrum(),polarity=-1)
        with self.assertRaisesRegex(p.UnsupportedAdduct,'adduct_polarity_mismatch'):
            engine.extract_features(key,[mismatch,spectrum()],{key},query_key=key)

    def test_physics_uses_linear_intensity_two_cut_and_exact_mass_hypotheses(self):
        physics=p.PhysicsFeatures(); graph=physics.candidate('CCO')['graph']
        self.assertLessEqual(int(graph['fragment_cut_count'].max()),2)
        index=int(np.flatnonzero(graph['fragment_cut_count']==1)[0]); matched=float(graph['fragment_mz'][index])
        high=spectrum(); high.update(mzs=[matched,38.765],intensities=[.8,.2])
        low=spectrum(); low.update(mzs=[matched,38.765],intensities=[.2,.8])
        first,_=physics.score(self.ethanol,high); second,_=physics.score(self.ethanol,low)
        self.assertGreater(first['physical_explained'],second['physical_explained'])
        self.assertTrue(0<=first['physical_missing']<=1)
    def test_real_trees_pipeline_submission_and_explicit_retry(self):
        engine=self.engine(transient=True)
        output=self.root/'run_retry'
        groups={'m_test':[spectrum()], 'placeholder':[{'mzs':[],'intensities':[]}]}
        report=engine.run(groups,output)
        self.assertEqual(report['real_molecules_processed'],1)
        self.assertEqual(report['placeholder_rows_filtered'],1)
        self.assertEqual(len(report['assertions']),10); self.assertTrue(all(report['assertions'].values()))
        self.assertIn('peak_process_rss_bytes',report['resources']); self.assertIn('cuda_devices',report['resources'])
        self.assertEqual(report['rank1_swaps'],0)
        events=[json.loads(line) for line in (output/'events.jsonl').read_text().splitlines()]
        self.assertEqual(sum(event['event']=='block_failure' for event in events),1)
        self.assertIn('FUSE_KEEP1:library_threshold',report['guard_reasons'])
        self.assertTrue((output/'submission.csv').is_file()); self.assertNotEqual(report['final_sha256'],'')
    def test_default_cap30_and_no_implicit_full_run(self):
        engine=self.engine()
        groups={f'm_{index:02}':[spectrum()] for index in range(31)}
        report=engine.run(groups,self.root/'cap30')
        self.assertEqual(report['real_molecules_processed'],30); self.assertEqual(report['real_molecules_available'],31)
        with self.assertRaises(ValueError): engine.run(groups,self.root/'forbidden',max_molecules=None)
    def test_outlier_views_downweighted_without_metadata_guessing(self):
        views=[p.standard_spectrum(spectrum()) for _ in range(4)]
        views[-1]['precursor_mz']=95.; views[-1]['mzs']=np.array([70.,90.]); views[-1]['intensities']=np.array([1.,1.])
        weights,_,reasons=p.spectrum_weights(views)
        self.assertLess(weights[-1],weights[0]); self.assertTrue(reasons)
    def test_no_target_injection_and_submission_identity_dedup(self):
        engine=self.engine(library_score=0)
        extraction=engine.extract_features('q',[spectrum()],set(),query_key=None)
        self.assertEqual({row['candidate_id'] for row in extraction['candidates']},{row['candidate_id'] for row in self.candidates})
        self.assertTrue(all(set(row)==set(r.FEATURE_COLUMNS) for row in extraction['rows']))
        with self.assertRaises(AssertionError): p.assert_submission([{'molecule_id':'q','smiles':'CCO;OCC'}],['q'])
        with self.assertRaises(AssertionError): p.assert_submission([{'molecule_id':'q','smiles':';'.join(['CCO']*26)}],['q'])
    def test_feature_export_freezes_pool_before_labels_and_has_exclusion_proof(self):
        engine=self.engine()
        keys=[row['candidate_id'] for row in self.candidates]
        groups={key:[spectrum()] for key in keys}
        holdout=self.root/'feature_holdout.json'; r.json_write(holdout,{'tuning':[],'assessment':[]})
        output=self.root/'runtime_features'
        proof=p.feature_dataset(engine,groups,{key:key for key in keys},output,
            {'partition':'ranker_fit','holdout_manifest':{'path':str(holdout),'sha256':r.digest_file(holdout)}},exclude_keys=set(keys))
        rows,manifest=r.load_feature_dataset(output/'features.parquet',output/'feature_manifest.json',fit=True)
        self.assertEqual(len(rows),4); self.assertEqual(sum(row['label'] for row in rows),2)
        self.assertEqual(manifest['active_learned_channels'],[])
        self.assertEqual(set(manifest['query_keys']),set(keys))
    def test_tuning_only_fusion_receipt_and_current_model_binding(self):
        engine=self.engine(library_score=0); engine.rankers=None
        engine.config.rankers_enabled=False; engine.config.disabled_reasons['rankers']='unit calibration fixture without fitted trees'
        keys=[row['candidate_id'] for row in self.candidates]
        bundles=[engine.predict(key,[spectrum()],exclude_keys=set(keys),query_key=key) for key in keys]
        holdout=self.root/'calibration_holdout.json'; r.json_write(holdout,{'tuning':keys,'assessment':[]})
        receipt={'path':str(holdout),'sha256':r.digest_file(holdout)}
        report=p.calibrate_fusion(engine,bundles,{key:key for key in keys},receipt,self.root/'fusion.json',[dict(engine.config.weights)])
        self.assertEqual(report['status'],'tuning_frozen'); self.assertEqual(report['tuning_queries'],2)
        self.assertEqual(report['selected']['candidate_coverage'],1)
        self.assertEqual(report['subgroups']['positive_only']['final']['queries'],2)
        self.assertIsNone(report['subgroups']['negative_only']['final']['mrr_at_25'])
        p.validate_frozen_fusion(engine)
        engine.config.swap_min_margin=.5
        with self.assertRaises(ValueError): p.validate_frozen_fusion(engine)
        engine.config.swap_min_margin=.02
        bad_holdout=self.root/'bad_calibration_holdout.json'; r.json_write(bad_holdout,{'tuning':keys[:1],'assessment':keys[1:]})
        with self.assertRaises(ValueError): p.calibrate_fusion(engine,bundles,{key:key for key in keys},
            {'path':str(bad_holdout),'sha256':r.digest_file(bad_holdout)},self.root/'bad_fusion.json',[dict(engine.config.weights)])
    def test_empty_validation_pool_is_zero_in_denominator_and_production_fails(self):
        engine=self.engine()
        class EmptyLibrary:
            def search(self,*args,**kwargs): return []
        class EmptyPool:
            virtual=None
            def retrieve(self,*args,**kwargs): return []
        engine.library=EmptyLibrary(); engine.candidates=EmptyPool()
        keys=[row['candidate_id'] for row in self.candidates]
        groups={key:[spectrum()] for key in keys}
        holdout=self.root/'empty_holdout.json'; r.json_write(holdout,{'tuning':keys,'assessment':[]})
        output=self.root/'empty_validation'
        p.feature_dataset(engine,groups,{key:key for key in keys},output,
            {'partition':'tuning','holdout_manifest':{'path':str(holdout),'sha256':r.digest_file(holdout)}},exclude_keys=set(keys))
        rows,manifest=r.load_feature_dataset(output/'features.parquet',output/'feature_manifest.json')
        self.assertEqual(rows,[]); self.assertEqual(set(manifest['empty_queries']),set(keys))
        metrics=r.rank_metrics(rows,[],manifest['query_keys'])
        self.assertEqual(metrics['queries'],2); self.assertEqual(metrics['mrr_at_25'],0); self.assertEqual(metrics['candidate_coverage'],0)
        bundle=engine.predict(keys[0],[spectrum()],set(keys),query_key=keys[0])
        self.assertEqual(bundle['prediction'],[])
        with self.assertRaisesRegex(ValueError,'production query'): engine.predict('anonymous',[spectrum()])
    def test_positive_W_TF_requires_bound_holdout_and_strict_tuning_gain(self):
        engine=self.engine(library_score=0); engine.rankers=None
        engine.config.rankers_enabled=False; engine.config.disabled_reasons['rankers']='unit route calibration'
        self.candidates=copy.deepcopy(type(self).candidates)
        target=max(row['candidate_id'] for row in self.candidates)
        for row in self.candidates: row['vt_probability']=float(row['candidate_id']==target)
        holdout=self.root/'route_holdout.json'; r.json_write(holdout,{'tuning':[target],'assessment':[]})
        receipt={'path':str(holdout),'sha256':r.digest_file(holdout)}
        engine.candidates.route_rules={'own_unit_rule':(0,1.)}; engine.candidates.route_holdout_sha256=receipt['sha256']
        bundle=engine.predict(target,[spectrum()],exclude_keys={self.ethanol['candidate_id']},query_key=target)
        zero={name:0. for name in engine.config.weights}; zero['main']=1.
        positive=dict(zero,vt_tf=.2)
        report=p.calibrate_fusion(engine,[bundle],{target:target},receipt,self.root/'route_fusion.json',[zero,positive])
        self.assertEqual(report['W_TF'],.2)
        self.assertGreater(report['selected']['mrr_at_25'],report['zero_W_TF_baseline_mrr'])
        with self.assertRaises(ValueError): p.calibrate_fusion(engine,[bundle],{target:target},receipt,self.root/'no_zero_baseline.json',[positive])
    def test_forward_subset_independent_of_tunable_fusion_weights(self):
        engine=self.engine(library_score=0)
        class Trees:
            def score(self,rows): return {'main':np.array([0.,1.]),'analog':np.array([1.,0.])}
        class Forward:
            orders=[]
            def score(self,query,spectra,candidates):
                self.orders.append([row['candidate_id'] for row in candidates])
                return np.zeros(len(candidates)),np.ones(len(candidates),dtype=bool),{'unit':True}
        engine.rankers=Trees(); forward=Forward(); engine.forward=forward; engine.config.forward_enabled=True
        first={name:0. for name in engine.config.weights}; first['main']=1.
        engine.config.weights=first; engine.predict('q',[spectrum()],{self.ethanol['candidate_id']})
        second=dict(first,main=0.,analog=1.); engine.config.weights=second
        engine.predict('q',[spectrum()],{self.ethanol['candidate_id']})
        self.assertEqual(forward.orders[0],forward.orders[1])
    def test_stage5_production_fivefold_scores_and_cv_only_excluded_fold(self):
        class Scorer:
            proofs={fold:{'child_checkpoint_sha256':str(fold)*64} for fold in range(5)}
            def __init__(self): self.calls=[]
            def graph_exclusion_reason(self,smiles):
                return 'nonneutral graph' if smiles == 'C[NH3+]' else None
            def score_fold(self,fold,requests,**kwargs):
                self.calls.append(fold); rows=[]
                for request in requests:
                    values=np.arange(len(request['candidates']),dtype=np.float32)+fold
                    rows.append({'molecule_id':request['molecule_id'],'candidate_ids':[row['candidate_id'] for row in request['candidates']],
                        'scores':np.column_stack((values,values+100,values+200))})
                return rows,{'fold':fold,'latent_vectors_ensembled':False}
        directory=self.root/'stage5_fixture'; directory.mkdir()
        ablation=directory/'ablation.json'; r.json_write(ablation,{'unit_fixture':True})
        gain=directory/'gain.json'; r.json_write(gain,{'identity_disjoint':True,'channel_delta_mrr':{'cosine':.1,'fp_soft_tanimoto':0},
            'ablation_report':{'path':str(ablation),'sha256':r.digest_file(ablation)}})
        training=directory/'training.json'; r.json_write(training,[])
        receipts={str(fold):{'path':str(training),'sha256':r.digest_file(training),'checkpoint_sha256':str(fold)*64} for fold in range(5)}
        scorer=Scorer(); query=self.ethanol['candidate_id']
        adapter=p.OwnStage5Adapter(scorer,['cosine'],{'path':str(gain),'sha256':r.digest_file(gain)},
            {query:2},receipts,production_folds=[0,1,2,3,4])
        production=adapter.score('live',[p.standard_spectrum(spectrum())],self.candidates,np.array([1.]))
        self.assertEqual(scorer.calls,[0,1,2,3,4])
        np.testing.assert_allclose(production['channels']['stage5_cosine'],[2,3])
        self.assertEqual(set(production['channels']),{'stage5_cosine'})
        self.assertFalse(production['report']['latent_vectors_ensembled'])
        charged={'candidate_id':'Q'*14,'smiles':'C[NH3+]'}
        masked=adapter.score('live',[p.standard_spectrum(spectrum())],
                             [self.candidates[0],charged,self.candidates[1]],np.array([1.]))
        self.assertEqual(masked['available'].tolist(),[True,False,True])
        self.assertEqual(masked['report']['unsupported_candidate_graphs'],{'nonneutral graph':1})
        np.testing.assert_allclose(masked['channels']['stage5_cosine'],[2,0,3])
        scorer.calls=[]
        adapter.score(query,[p.standard_spectrum(spectrum())],self.candidates,np.array([1.]),query_key=query)
        self.assertEqual(scorer.calls,[2]); self.assertEqual(adapter.proof(query)['fold'],2)
        with self.assertRaises(ValueError): p.OwnStage5Adapter(scorer,['fp_soft_tanimoto'],
            {'path':str(gain),'sha256':r.digest_file(gain)},{query:2},receipts,production_folds=[0,1,2,3,4])

if __name__=='__main__': unittest.main()