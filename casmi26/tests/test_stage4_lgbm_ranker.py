"""Real pinned-LightGBM fit, stable artifacts, and molecular leakage boundaries."""
from copy import deepcopy
import json

import numpy as np
import pytest

from src.pipeline.stage4_features import build_query_features
from src.reranker.lgbm_ranker import (crossfit_predict, fit_fold_ranker, fit_production_ranker,
    load_ranker, reciprocal_rank, training_query)


def records(*, queries_per_fold=5, nested_outer=None):
    result = []
    for fold in range(5):
        for q in range(queries_per_fold):
            # Alternate input order; a tree must learn continuous evidence,
            # rather than inherit the positive from candidate position.
            keys = [f'{fold}{q}positive', f'{fold}{q}negative']
            order = [0, 1] if q % 2 else [1, 0]
            candidates = [{'key': keys[i], 'smiles': ('CCO','CCN')[i], 'exact_mass': 100.,
                           'catalog_row_id': fold * 100 + q * 2 + i} for i in order]
            values = {'cosine': [(.85 if i == 0 else -.5) for i in order],
                'fp_soft_tanimoto': [(.8 if i == 0 else .1) for i in order]}
            features = build_query_features(candidates, aligned_channels=values,
                training_membership_keys=frozenset())
            excluded = sorted({fold} | ({nested_outer} if nested_outer is not None else set()))
            proofs = {name: {'excluded_training_folds': excluded, 'checkpoint_sha256': str(fold) * 64,
                'purpose': 'fold_held_out'} for name in ('retriever','formula')}
            result.append(training_query(features, truth_key=keys[0], query_id=f'q{fold}-{q}',
                molecule_key=f'mol{fold}-{q}', fold=fold, base_model_provenance=proofs))
    return result


PARAMS = {'num_threads': 1, 'num_leaves': 5, 'min_data_in_leaf': 1, 'learning_rate': .2}


def test_real_lambdarank_learns_heldout_order_and_saves_non_pickle_portable_model(tmp_path):
    import lightgbm
    assert lightgbm.__version__ == '4.6.0'
    data = records()
    model = fit_fold_ranker(data, 4, evaluation_mode='exploratory_level2_crossfit', params=PARAMS, num_boost_round=20)
    heldout = [r for r in data if r['fold'] == 4]
    assert all(reciprocal_rank(q,model.predict(q['features'])) == 1 for q in heldout)
    assert model.metadata['training']['training_folds'] == [0,1,2,3]
    assert model.metadata['target_fold_labels_used_for_fit'] == 0
    assert not model.metadata['strict_nested'] and not model.metadata['level2_crossfit_unbiased']
    assert model.metadata['lightgbm_version'] == '4.6.0'
    path = tmp_path / 'ranker';manifest = model.save(path)
    loaded = load_ranker(path)
    for q in heldout:assert np.array_equal(model.predict(q['features']), loaded.predict(q['features']))
    assert set(p.name for p in path.iterdir()) == {'model.txt','metadata.json','manifest.json'}
    assert model.save(path) == manifest
    (path/'model.txt').write_text((path/'model.txt').read_text()+'\ncorruption')
    with pytest.raises(ValueError,match='hash mismatch'):load_ranker(path)


def test_reporting_labels_never_enter_fit_or_affect_model_and_no_outer_early_stopping():
    data = records()
    first = fit_fold_ranker(data, 2, evaluation_mode='exploratory_level2_crossfit', params=PARAMS, num_boost_round=7)
    changed = deepcopy(data)
    for q in changed:
        if q['fold'] == 2:q['labels'] = ['deliberately unreadable held-out labels']
    second = fit_fold_ranker(changed, 2, evaluation_mode='exploratory_level2_crossfit', params=PARAMS, num_boost_round=7)
    assert first.metadata['training']['training_data_sha256'] == second.metadata['training']['training_data_sha256']
    assert first.booster.model_to_string() == second.booster.model_to_string()
    assert first.metadata['early_stopping_on_reporting_labels'] is False


def test_strict_nested_rejects_ordinary_outer_features_and_accepts_actual_double_exclusion_context():
    with pytest.raises(ValueError,match='Strict nested'):fit_fold_ranker(records(), 0, params=PARAMS, num_boost_round=2)
    model = fit_fold_ranker(records(nested_outer=0), 0, params=PARAMS, num_boost_round=2)
    assert model.metadata['strict_nested'] and model.metadata['reporting_fold'] == 0
    assert 0 in model.metadata['training']['shared_base_model_excluded_folds']


def test_every_contributing_model_exclusion_is_checked_including_extra_calibration_model():
    data = records()
    data[0]['base_model_provenance']['formula']['excluded_training_folds'] = []
    with pytest.raises(ValueError,match='all exclude'):fit_production_ranker(data,params=PARAMS,num_boost_round=2)
    data = records(nested_outer=0)
    for q in data:q['base_model_provenance']['ppm_calibrator']={'excluded_training_folds':[q['fold']]}
    with pytest.raises(ValueError,match='Strict nested'):fit_fold_ranker(data,0,params=PARAMS,num_boost_round=2)


def test_molecule_group_cannot_cross_folds_but_masked_views_may_share_the_same_fold():
    data=records();data[5]['molecule_key']=data[0]['molecule_key']
    with pytest.raises(ValueError,match='same molecule'):fit_production_ranker(data,params=PARAMS,num_boost_round=2)
    data=records();view=deepcopy(data[0]);view['query_id']+='-masked';data.append(view)
    model=fit_production_ranker(data,params=PARAMS,num_boost_round=2)
    assert model.metadata['training']['molecular_groups'] < model.metadata['training']['training_queries']


def test_training_labels_do_not_inject_missing_truth_into_the_shortlist():
    q=records()[0];out=training_query(q['features'],truth_key='unavailable',query_id='missing',molecule_key='missing',fold=0,
        base_model_provenance=q['base_model_provenance'])
    assert len(out['features']['candidates'])==len(q['features']['candidates']) and not any(out['labels'])
    with pytest.raises(ValueError,match='lack a positive'):fit_production_ranker([out],require_all_folds=False,params=PARAMS,num_boost_round=2)


def test_crossfit_produces_exact_five_query_groups_and_honest_scope():
    data=records(queries_per_fold=2)
    models,predictions,report=crossfit_predict(data,evaluation_mode='exploratory_level2_crossfit',params=PARAMS,num_boost_round=5)
    assert set(models)==set(range(5)) and len(predictions)==10 and report['molecules']==10
    assert report['mrr_at_25']==1 and not report['strict_nested'] and report['caveat']
    assert report['truth_candidate_injection'] is False


def test_production_model_requires_complete_own_fold_oof_provenance_and_unique_queries(tmp_path):
    data=records()
    with pytest.raises(ValueError,match='all five'):fit_production_ranker(data[:-5],params=PARAMS,num_boost_round=2)
    with pytest.raises(ValueError,match='Duplicate'):fit_production_ranker(data+[deepcopy(data[0])],params=PARAMS,num_boost_round=2)
    model=fit_production_ranker(data,params=PARAMS,num_boost_round=2);out=tmp_path/'artifact';model.save(out)
    with pytest.raises(FileExistsError):fit_production_ranker(data,params=PARAMS,num_boost_round=3).save(out)
    manifest=json.loads((out/'manifest.json').read_text());manifest['feature_schema_sha256']='0'*64
    (out/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='schema'):load_ranker(out)


def test_ppm_calibrator_native_excluded_folds_tuple_is_checked_and_conflicts_are_rejected():
    data=records(nested_outer=0)
    for q in data:q['base_model_provenance']['ppm_calibrator']={'excluded_folds':tuple(sorted({q['fold'],0})),'purpose':'cv'}
    model=fit_fold_ranker(data,0,params=PARAMS,num_boost_round=2)
    assert model.metadata['strict_nested']
    data[5]['base_model_provenance']['ppm_calibrator']['excluded_training_folds']=[1]
    with pytest.raises(ValueError,match='Conflicting'):fit_fold_ranker(data,0,params=PARAMS,num_boost_round=2)
