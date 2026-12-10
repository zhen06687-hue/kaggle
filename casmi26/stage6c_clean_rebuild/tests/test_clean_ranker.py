"""True LightGBM fits plus query OOF/provenance/assessment-once guards."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).parents[1]/'src'))
import clean_ranker as r

def key(index): return 'Q'*12+chr(65+index//26)+chr(65+index%26)

def numeric_rows(queries):
    rows=[]
    for query in queries:
        for candidate,label in ((query,1),(key(20),0),(key(21),0)):
            row={name:float(label) if name in ('library_max','physical_score','analog_max','analog_mean12') else .1 for name in r.FEATURE_COLUMNS}
            rows.append(dict(row,query_key=query,candidate_key=candidate,label=label))
    return rows

class RankerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory(); cls.root=Path(cls.temp.name)
        cls.queries=[key(index) for index in range(6)]; cls.rows=numeric_rows(cls.queries)
        cls.holdout=cls.root/'holdout.json'; r.json_write(cls.holdout,{'tuning':[key(10)],'assessment':[key(11)]})
        cls.excluded=cls.root/'excluded.json'; r.json_write(cls.excluded,cls.queries+[key(10),key(11)])
        cls.training=cls.root/'upstream_training.json'; r.json_write(cls.training,[key(25)])
        cls.provenance={'partition':'ranker_fit','holdout_manifest':{'path':str(cls.holdout),'sha256':r.digest_file(cls.holdout)},
            'library_exclusions':{'path':str(cls.excluded),'sha256':r.digest_file(cls.excluded)},
            'library_exclusion_scope':'all_reference_sources_by_canonical_ik14','active_learned_channels':['negphys'],
            'model_exclusion_proofs':[{'channel':'negphys','identity_scope':'training_query_identities','model_sha256':'a'*64,
                'training_identities':{'path':str(cls.training),'sha256':r.digest_file(cls.training)},'query_keys':cls.queries}]}
        cls.features=cls.root/'features.parquet'; cls.manifest=cls.root/'features.json'
        r.write_feature_dataset(cls.rows,cls.features,cls.manifest,cls.provenance)
        cls.models=cls.root/'models'
        cls.report=r.fit_rankers(cls.features,cls.manifest,cls.models,n_splits=3,n_estimators=8,min_leaf=1)
    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()
    def proof(self): return json.loads(self.manifest.read_text())
    def test_two_real_fresh_trees_and_grouped_oof(self):
        import pyarrow.parquet as pq
        self.assertTrue((self.models/'main.txt').is_file()); self.assertTrue((self.models/'analog.txt').is_file())
        self.assertTrue(self.report['fresh_models_no_warm_start'])
        self.assertEqual(self.report['training_queries'],6)
        model=r.CleanRankers(self.models); scores=model.score(self.rows)
        self.assertEqual(scores['main'].shape,(18,)); self.assertTrue(np.isfinite(scores['analog']).all())
        oof=pq.read_table(self.models/'oof_predictions.parquet').to_pylist()
        for query in self.queries: self.assertEqual(len({row['fold'] for row in oof if row['query_key']==query}),1)
        for name in ('main','analog'): self.assertTrue(0<=self.report['oof_metrics'][name]['mrr_at_25']<=1)
    def test_upstream_query_exposure_and_missing_proof_rejected(self):
        proof=self.proof(); proof['model_exclusion_proofs'][0]['training_identities']={'path':str(self.excluded),'sha256':r.digest_file(self.excluded)}
        with self.assertRaisesRegex(ValueError,'exposed'): r.verify_feature_proof(self.rows,proof,self.root,fit=True)
        proof=self.proof(); proof['model_exclusion_proofs']=[]
        with self.assertRaisesRegex(ValueError,'lacks'): r.verify_feature_proof(self.rows,proof,self.root,fit=True)
    def test_query_exclusions_pool_tampering_and_forbidden_feature_rejected(self):
        proof=self.proof(); proof['candidate_pool_hashes'][self.queries[0]]='0'*64
        with self.assertRaisesRegex(ValueError,'pool altered'): r.verify_feature_proof(self.rows,proof,self.root,fit=True)
        bad=copy.deepcopy(self.rows); bad[0]['source_count']=0
        with self.assertRaises(ValueError): r.validate_feature_rows(bad)
        bad=copy.deepcopy(self.rows); bad[0]['label']=0
        with self.assertRaises(ValueError): r.validate_feature_rows(bad)
    def evaluation_table(self,partition,index):
        rows=numeric_rows([key(index)]); proof=copy.deepcopy(self.provenance); proof['partition']=partition
        proof['model_exclusion_proofs'][0]['query_keys']=[key(index)]
        features=self.root/(partition+'.parquet'); manifest=self.root/(partition+'.json')
        r.write_feature_dataset(rows,features,manifest,proof)
        return features,manifest
    def test_tuning_cannot_fit_and_assessment_is_once_only(self):
        features,manifest=self.evaluation_table('tuning',10)
        with self.assertRaisesRegex(ValueError,'fitting'): r.load_feature_dataset(features,manifest,fit=True)
        result=r.evaluate_rankers(self.models,features,manifest,self.root/'tuning_result.json',partition='tuning')
        self.assertEqual(result['partition'],'tuning')
        features,manifest=self.evaluation_table('assessment',11)
        r.evaluate_rankers(self.models,features,manifest,self.root/'assessment_result.json',partition='assessment')
        with self.assertRaises(FileExistsError): r.evaluate_rankers(self.models,features,manifest,self.root/'assessment_again.json',partition='assessment')
    def test_uncovered_truth_stays_uncovered_not_injected(self):
        missing=numeric_rows([key(12)])[1:]
        groups=r.validate_feature_rows(missing)
        self.assertEqual(sum(row['label'] for row in groups[key(12)]),0)
        self.assertEqual(r.rank_metrics(missing,[.9,.2])['candidate_coverage'],0)
    def test_empty_query_retained_in_feature_manifest_and_metrics_denominator(self):
        excluded=self.root/'empty_extra_exclusions.json'; r.json_write(excluded,self.queries+[key(12),key(10),key(11)])
        proof=copy.deepcopy(self.provenance); proof['empty_queries']=[key(12)]
        proof['library_exclusions']={'path':str(excluded),'sha256':r.digest_file(excluded)}
        proof['model_exclusion_proofs'][0]['query_keys']=self.queries+[key(12)]
        path=self.root/'with_empty.parquet'; manifest=self.root/'with_empty.json'
        r.write_feature_dataset(self.rows,path,manifest,proof)
        rows,receipt=r.load_feature_dataset(path,manifest,fit=True)
        self.assertEqual(len(receipt['query_keys']),7); self.assertEqual(receipt['empty_queries'],[key(12)])
        result=r.rank_metrics(rows,np.arange(len(rows)),receipt['query_keys'])
        self.assertEqual(result['queries'],7); self.assertAlmostEqual(result['candidate_coverage'],6/7)
    def test_feature_file_tamper_fails_sha_before_parsing(self):
        target=self.root/'tampered.parquet'; target.write_bytes(self.features.read_bytes()+b'changed')
        with self.assertRaisesRegex(ValueError,'SHA'): r.load_feature_dataset(target,self.manifest,fit=True)

if __name__=='__main__': unittest.main()