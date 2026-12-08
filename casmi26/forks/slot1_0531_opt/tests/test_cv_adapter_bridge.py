import importlib.util
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location('stage6b_cv_adapter_bridge_tested', ROOT/'cv_adapter_bridge.py')
bridge = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = bridge
SPEC.loader.exec_module(bridge)


class SpyAdapter:
    calls=[]
    @classmethod
    def from_bundle(cls, root, **kwargs):
        instance=cls(); instance.fold=kwargs['reporting_fold']; cls.calls.append(kwargs)
        return instance
    def score_requests(self, requests):
        self.last_report={'folds':[self.fold], 'cuda_used':False, 'synthetic_test_fixture':True}
        return [{'molecule_id':q['molecule_id'], 'candidate_ids':[r['candidate_id'] for r in q['candidates']],
            'smiles':[r['smiles'] for r in q['candidates']], 'spec_available':[True]*len(q['candidates']),
            'formula_available':[True]*len(q['candidates']), 'z_ours_spec':[float(i) for i in range(len(q['candidates']))],
            'z_ours_formula':[0.]*len(q['candidates']), 'formula_logit_mean':[7.]*len(q['candidates'])}
            for q in requests]


def inputs():
    mids=[f'q{f}' for f in range(5)]
    cache={'query_order':mids,
        'scored_candidates':{mid:['a','b'] for mid in mids},
        'fc_candidates':{mid:['b','a'] for mid in mids},
        'pre_e160_lists':{mid:['a','b'] for mid in mids}}
    requests=[{'molecule_id':mid,'fold':f,'spectra':[{'adduct':'[M+H]+','precursor_mz':100.}]} for f,mid in enumerate(mids)]
    return cache, requests


def test_fold_grouping_loads_each_matching_pair_once_and_preserves_bindings():
    cache,requests=inputs(); SpyAdapter.calls=[]
    result=bridge.score_cache_by_heldout_fold(cache,requests,adapter_class=SpyAdapter,
        bundle_root='/unused',expected_manifest_sha256='unused',expected_query_count=5,
        formula_fn=lambda _: 'same')
    assert [c['reporting_fold'] for c in SpyAdapter.calls] == list(range(5))
    assert result['ours_scores']['q0'] == {'a':0.,'b':.5}
    assert result['audit']['formula_querywise_constant_queries'] == 5
    assert result['audit']['same_formula_groups_audited'] == 5
    assert result['audit']['formula_within_formula_informative_groups'] == 0
    assert not result['audit']['five_fold_ensemble_on_validation']


def test_truth_fields_or_missing_queries_cannot_enter_the_adapter():
    cache,requests=inputs()
    requests[0]['spectra'][0]['normalized_smiles']='truth'
    with pytest.raises(ValueError, match='Truth'):
        bridge.score_cache_by_heldout_fold(cache,requests,adapter_class=SpyAdapter,
            bundle_root='/unused',expected_manifest_sha256='unused',expected_query_count=5)
    cache,requests=inputs()
    with pytest.raises(ValueError, match='cover exactly'):
        bridge.score_cache_by_heldout_fold(cache,requests[:-1],adapter_class=SpyAdapter,
            bundle_root='/unused',expected_manifest_sha256='unused',expected_query_count=5)


def test_candidate_union_is_bounded_without_silent_truncation():
    cache,requests=inputs()
    cache['scored_candidates']['q0']=[str(i) for i in range(40)]
    with pytest.raises(ValueError, match='Top-40'):
        bridge.score_cache_by_heldout_fold(cache,requests,adapter_class=SpyAdapter,
            bundle_root='/unused',expected_manifest_sha256='unused',expected_query_count=5)
