import copy
import importlib.util
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).parents[1]


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


cf = load('stage6b_counterfactual_tested', 'counterfactual.py')
hooks = load('stage6b_counterfactual_hooks', 'fusion_hooks.py')


def cache_fixture():
    score = {'lead': 0., 'challenger': 3., 'tail': 1.}
    return {'format': 'casmi26-stage6b-e160-replay-cache-v1', 'baseline_e160_completed': True,
        'query_order': ['blind', 'covered', 'protected'],
        'fc_candidates': {m: ['lead','challenger','tail'] for m in ['blind','covered','protected']},
        'formula_by_mid': {m:['F','F','G'] for m in ['blind','covered','protected']},
        'ice_candidates': {m: ['lead','challenger'] for m in ['blind','covered','protected']},
        'library_max': {'protected': .9}, 'weak_library_max': {'protected':.9}, 'query_all_positive': {},
        'scores': {**{name: {m:dict(score) for m in ['blind','covered','protected']} for name in cf.CHANNELS},
                   '_ice_out': {'covered': dict(score)}, '_gl_out': {}}}


def identity(s):
    return s


def formula(s):
    return 'G' if s == 'tail' else 'F'


def unchanged_rerank(candidates, *_args, **_kwargs):
    return list(range(len(candidates)))


def test_c2_unanimity_respects_forward_coverage_library_guard_and_veto():
    cache = cache_fixture()
    predictions = copy.deepcopy(cache['fc_candidates'])
    baseline, audit = cf.c2_arm_a(predictions, cache, formula_fn=formula, key_fn=identity)
    assert baseline['blind'] == ['challenger','lead','tail']
    assert baseline['covered'] == baseline['protected'] == ['lead','challenger','tail']
    assert audit['changed_queries'] == 1
    policy = hooks.FusionPolicy(enabled=True, validation_mode='exploratory', c2_veto_margin=1)
    guarded, guarded_audit = cf.c2_arm_a(predictions, cache, formula_fn=formula, key_fn=identity,
        ours_scores={'blind': {'lead': 5., 'challenger': 0., 'tail': 1.}},
        policy=policy, heterogeneous_guard=hooks.c2_heterogeneous_guard)
    assert guarded == predictions
    assert guarded_audit['counts']['ours_vetoed_candidates'] == 1


def test_c2_requires_all_four_votes_and_a_new_metric_identity():
    cache = cache_fixture()
    cache['scores'][cf.CHANNELS[-1]]['blind']['challenger'] = -1
    result, _ = cf.c2_arm_a(cache['fc_candidates'], cache, formula_fn=formula, key_fn=identity)
    assert result == cache['fc_candidates']
    cache = cache_fixture()
    result, _ = cf.c2_arm_a(cache['fc_candidates'], cache, formula_fn=formula,
        key_fn=lambda s: 'same' if s in {'lead','challenger'} else s)
    assert result == cache['fc_candidates']


def test_c2_global_cap_uses_rounded_margins_and_stable_query_ties():
    cache = cache_fixture()
    cache['scores']['_ice_out'] = {}
    cache['library_max'] = {}
    result, audit = cf.c2_arm_a(cache['fc_candidates'], cache, formula_fn=formula, key_fn=identity, cap=1)
    assert [row['mid'] for row in audit['selected']] == ['blind']
    assert sum(result[m] != cache['fc_candidates'][m] for m in result) == 1


def test_6p_passes_the_original_coverage_weights_and_keeps_leader():
    calls = []
    def rerank(candidates, _a, rank_prior, formulas, channels, weights, **kwargs):
        calls.append((list(weights), list(candidates), list(formulas), kwargs))
        return list(reversed(range(len(candidates))))
    result, audit = cf.replay_6p(cache_fixture(), rerank_multi=rerank)
    assert calls[0][0] == [.48,.22,.16,.14]
    assert calls[1][0] == [.34,.26,.14,.14,.12]
    assert result['blind'] == ['lead','tail','challenger']
    assert audit['forward_covered'] == 1 and audit['forward_blind'] == 2
    with pytest.raises(ValueError, match='permutation'):
        cf.replay_6p(cache_fixture(), rerank_multi=lambda *_a,**_k:[0,0])


def test_glacier_only_branch_keeps_five_models_and_uses_ice_blind_prior():
    cache=cache_fixture()
    cache['scores']['_gl_out']=cache['scores']['_ice_out']
    cache['scores']['_ice_out']={}
    calls=[]
    def grouped(smis,keys,scores,formulas,channels,weights,**kwargs):
        calls.append((list(weights),kwargs['has_forward_model']))
        return list(range(len(smis)))
    policy=hooks.FusionPolicy(enabled=True,validation_mode='fixed_prior_online_experiment',
        negative_weight=.15,positive_weight=.08)
    _,audit=cf.replay_6p(cache,rerank_multi=unchanged_rerank,policy=policy,
        ours_scores={},orthogonal_reranker=grouped)
    assert calls[1]==([.34,.26,.14,.14,.12],False)
    assert audit['GLACIER_only']==1 and audit['native_5_channel_queries']==1
    assert audit['ICEBERG_covered']==0 and audit['ICEBERG_blind']==3


def test_strat_restores_only_the_original_weak_group_snapshot():
    cache = cache_fixture()
    cache['query_all_positive'] = {'blind': True, 'covered': False, 'protected': True}
    snapshots = {'submission_pre_overlay.csv': {'blind': ['tail','lead','challenger']}}
    result, audit = cf.apply_strat(cache['fc_candidates'], cache, snapshots)
    assert result['blind'] == ['tail','lead','challenger']
    assert result['covered'] == result['protected'] == ['lead','challenger','tail']
    assert audit['weak_queries'] == 1


def test_strat_uses_raw_evidence_but_c2_uses_merged_library_confidence():
    cache = cache_fixture()
    cache['weak_library_max']['blind'] = .7
    cache['library_max']['blind'] = .9
    cache['query_all_positive']['blind'] = True
    assert 'blind' in cf.weak_group(cache['fc_candidates'], cache, {})
    result, _ = cf.c2_arm_a(cache['fc_candidates'], cache, formula_fn=formula, key_fn=identity)
    assert result['blind'] == ['lead','challenger','tail']


def test_real_baseline_replay_parity_is_a_hard_gate_before_interpretation():
    cache = cache_fixture()
    snapshots = {'submission_pre_overlay.csv': {}}
    baseline, _ = cf.c2_arm_a(cache['fc_candidates'], cache, formula_fn=formula, key_fn=identity)
    policy = hooks.FusionPolicy(enabled=True, validation_mode='exploratory',
        negative_weight=.15, positive_weight=.08, c2_veto_margin=1)
    kwargs = dict(rerank_multi=unchanged_rerank, formula_fn=formula, key_fn=identity,
        policy=policy, mix_channels=hooks.add_orthogonal_channel,
        heterogeneous_guard=hooks.c2_heterogeneous_guard,
        orthogonal_reranker=hooks.rerank_with_orthogonal)
    result = cf.replay_experiment(cache, {'blind':{'lead':5.,'challenger':0.,'tail':1.}},
        snapshots, actual_baseline=baseline, **kwargs)
    assert result['audit']['actual_baseline_reproduced']
    assert not result['audit']['upstream_model_features_recomputed']
    assert result['baseline'] == result['fusion_only']
    assert result['fusion_with_veto']['blind'] == ['lead','challenger','tail']
    with pytest.raises(ValueError, match='reproduce'):
        cf.replay_experiment(cache, {}, snapshots, actual_baseline=cache['fc_candidates'], **kwargs)
