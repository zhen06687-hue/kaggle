"""Continuous evidence, literal provenance and candidate-aligned FP channels."""
import math

import numpy as np
import pytest

from src.pipeline.stage4_features import (
    DEFAULT_SOURCE_FLAGS, FEATURE_NAMES, build_query_features, dataset_feature_contract,
    feature_matrix, fingerprint_channels, source_features, stage2_continuous_features,
    source_membership_policy,
)


def features(candidates, **kwargs):
    """Unit fixtures explicitly have no available supervised/reference corpus."""
    kwargs.setdefault('training_membership_keys',frozenset())
    return build_query_features(candidates,**kwargs)


def candidates():
    return [dict(key='A' * 14, smiles='CCO', exact_mass=46.04186, catalog_row_id=17,
                 source_flags=DEFAULT_SOURCE_FLAGS['massspecgym']),
            dict(key='B' * 14, smiles='CCN', exact_mass=45.05785, catalog_row_id=20,
                 source_flags=DEFAULT_SOURCE_FLAGS['coconut'] | DEFAULT_SOURCE_FLAGS['train'])]


def evidence():
    return {'multi': [
        {'key': 'A' * 14, 'score': .08, 'components': {'entropy': .08, 'neutral_loss_entropy': .03},
         'query_components': [{'entropy': .08, 'neutral_loss_entropy': .03}, {'entropy': .02, 'neutral_loss_entropy': .07}]},
        {'key': 'B' * 14, 'score': .9, 'components': {'entropy': .9, 'max_score': .95},
         'query_components': [{'entropy': .9, 'neutral_loss_entropy': .7}]}]}


def test_rank_one_weak_match_does_not_receive_a_reciprocal_rank_bonus():
    # Input order is deliberately weak-first, analogous to a rank1 false hit.
    record = features(candidates(), stage2_evidence=evidence())
    by_key = {r['key']: r['features'] for r in record['candidates']}
    assert by_key['A' * 14]['stage2_raw_score'] == .08
    assert by_key['B' * 14]['stage2_raw_score'] == .9
    assert by_key['A' * 14]['stage2_best_entropy_sim'] == .08
    assert by_key['A' * 14]['stage2_nl_entropy_sim'] == .07
    assert by_key['A' * 14]['stage2_candidate_gap_from_top1'] == pytest.approx(.82)
    assert by_key['A' * 14]['stage2_top1_margin'] == pytest.approx(.82)
    assert by_key['A' * 14]['stage2_matched_peaks_available'] == 0
    assert not record['stage2_reciprocal_rank_used'] and len(FEATURE_NAMES) >= 30
    assert not any('reciprocal' in n or n == 'stage2_rank' for n in FEATURE_NAMES)


def test_generated_parent_similarity_does_not_impersonate_direct_child_similarity():
    result = stage2_continuous_features({'multi': [], 'generated': [
        {'key': 'A' * 14, 'parent_score': .8, 'components': {'entropy': .99},
         'neutral_loss_evidence': .4, 'np_heuristic_score': .5, 'known_structure_prior': 0}]})
    row = result['A' * 14]
    assert row['stage2_parent_similarity'] == .8 and row['stage2_best_entropy_sim'] == 0
    assert row['stage2_raw_score'] == pytest.approx(.7 * .8 + .03 * .4 + .01 * .5)


def test_available_mode_and_matched_peak_evidence_are_retained():
    e = evidence();e['multi'][0].update(same_mode_best_entropy=.08, cross_mode_best_entropy=.6, matched_peaks=7)
    r = stage2_continuous_features(e)['A' * 14]
    assert r['stage2_mode_evidence_available'] == r['stage2_matched_peaks_available'] == 1
    assert r['stage2_cross_mode_best_entropy'] == .6 and r['stage2_matched_peaks'] == 7


def test_mapping_uses_manifest_bits_and_never_labels_massspecgym_synthetic():
    row = source_features(64)
    assert row['in_massspecgym'] == 1 and row['in_natural_product_source'] == 0
    assert row['synthetic_annotation_available'] == row['is_enveda180_only_synthetic'] == 0
    custom = source_features(1, mapping={'lotus': 1, 'train': 2})
    assert custom['in_lotus'] == 1 and custom['in_train'] == 0
    assert custom['in_natural_product_source'] == 1
    assert source_features(512)['unknown_source_count'] == 1
    with pytest.raises(ValueError):source_features(1, mapping={'train': 1, 'lotus': 1})


def test_feature_construction_requires_explicit_actual_context_and_rejects_implicit_raw_train():
    for missing in (None,[],{},'candidate keys'):
        with pytest.raises(ValueError,match='training_membership_keys'):
            build_query_features(candidates(),training_membership_keys=missing)
    with pytest.raises(ValueError,match='train source bit'):
        build_query_features(candidates(),training_membership_keys=frozenset(),source_flag_mapping={'coconut':2})


def test_effective_train_bit_uses_actual_mapping_and_recomputes_all_source_counts():
    mapping={'train':8,'coconut':2,'massspecgym':64}
    raw=8|2|64|512
    absent=source_features(raw,mapping=mapping,effective_train_membership=False)
    present=source_features(2|64|512,mapping=mapping,effective_train_membership=True)
    assert absent['in_train']==0 and absent['source_count']==2 and absent['unknown_source_count']==1
    assert present['in_train']==1 and present['source_count']==3 and present['unknown_source_count']==1
    assert absent['in_coconut']==present['in_coconut']==1
    assert absent['in_massspecgym']==present['in_massspecgym']==1
    assert absent['in_natural_product_source']==present['in_natural_product_source']==1
    assert source_features(raw,mapping=mapping)['in_train']==1 # raw decoder is audit only
    for value in (0,1,np.bool_(True),'yes'):
        with pytest.raises(ValueError,match='explicit Boolean'):
            source_features(raw,mapping=mapping,effective_train_membership=value)


def test_raw_train_provenance_cannot_change_any_learned_feature_for_the_same_context():
    rows=candidates();rows[0].update(source_flags=1|64,np_likeness=-1.3);rows[1]['np_likeness']=2.1
    context=frozenset(('B'*14,))
    before=features(rows,training_membership_keys=context)
    changed=[{**r,'source_flags':r['source_flags']^1} for r in rows]
    after=features(changed,training_membership_keys=context)
    assert np.array_equal(feature_matrix(before),feature_matrix(after))
    assert [r['key'] for r in before['candidates']]==[r['key'] for r in after['candidates']]
    by_key={r['key']:r for r in before['candidates']}
    assert by_key['A'*14]['features']['in_train']==0
    assert by_key['A'*14]['features']['source_count']==1
    assert by_key['A'*14]['features']['np_likeness']==-1.3
    assert by_key['B'*14]['features']['in_train']==1 and by_key['B'*14]['features']['np_likeness']==2.1
    assert by_key['A'*14]['source_flags_audit']['raw_source_flags']==65
    assert not any('raw_source_flags' in r['features'] or 'source_flags' in r['features'] for r in before['candidates'])
    assert before['source_membership_audit']['raw_flags_are_audit_only'] is True


def test_view_membership_is_union_of_real_training_and_current_allowed_references_not_query_truth():
    rows=candidates();rows[0]['source_flags']|=1
    supervised=frozenset(('B'*14,));reference_view1=frozenset(('A'*14,));reference_view2=frozenset()
    known=features(rows,training_membership_keys=supervised|reference_view1)
    masked=features(rows,training_membership_keys=supervised|reference_view2)
    a={r['key']:r['features'] for r in known['candidates']};b={r['key']:r['features'] for r in masked['candidates']}
    assert a['A'*14]['in_train']==1 and b['A'*14]['in_train']==0
    assert a['B'*14]['in_train']==b['B'*14]['in_train']==1
    assert a['A'*14]['source_count']==b['A'*14]['source_count']+1
    for key in a:
        for name in FEATURE_NAMES:
            if name not in ('in_train','source_count'):assert a[key][name]==b[key][name]
    assert known['source_membership_audit']['actual_membership_key_count']==2
    assert masked['source_membership_audit']['actual_membership_key_count']==1


def test_duplicate_provenance_or_cannot_reintroduce_global_train_bit():
    row=candidates()[0];row['source_flags']|=1
    duplicate={**row,'source_flags':2|1,'catalog_row_id':None,'origin':'virtual_np','smiles':'OCC'}
    record=features([row,duplicate],aligned_channels={'cosine':[.1,.9],'preselection_score':[.1,.9]},
        training_membership_keys=frozenset())
    candidate=record['candidates'][0];values=candidate['features']
    assert values['in_train']==0 and values['source_count']==2
    assert values['in_coconut']==values['in_massspecgym']==1
    assert candidate['source_flags_audit']=={'raw_source_flags':67,'effective_train_membership':False}
    assert record['source_membership_audit']['raw_train_flag_candidates']==1
    assert record['source_membership_audit']['effective_train_candidates']==0


def test_v2_contract_binds_policy_semantics_and_rejects_old_or_missing_policy_cache():
    from copy import deepcopy
    record=features(candidates());contract=dataset_feature_contract();policy=source_membership_policy()
    assert contract['schema_version']=='casmi26-stage4-continuous-ranker-v2'
    assert len(FEATURE_NAMES)==73 and contract['schema_sha256']!='b6ccd3fb4ac3262b6066345b9300edc90abaf3d0782742a088c6379adf81dd78'
    assert contract['source_membership_policy_sha256']==policy['sha256']
    assert policy['query_truth_or_novelty_used'] is False and policy['raw_source_flags']=='audit_only_never_learned_features'
    for mutation in ('old_version','missing_policy','wrong_policy'):
        wrong=deepcopy(record)
        if mutation=='old_version':wrong['schema_version']='casmi26-stage4-continuous-ranker-v1'
        if mutation=='missing_policy':wrong.pop('source_membership_audit')
        if mutation=='wrong_policy':wrong['feature_contract']['source_membership_policy_sha256']='0'*64
        with pytest.raises(ValueError):feature_matrix(wrong)


def test_e180_synthetic_flag_requires_both_explicit_annotations():
    assert source_features(1, e180_evidence={'enveda180_only': True})['is_enveda180_only_synthetic'] == 0
    assert source_features(1, e180_evidence={'enveda180_only': True, 'explicitly_synthetic': False})['is_enveda180_only_synthetic'] == 0
    row = source_features(1, e180_evidence={'enveda180_only': True, 'explicitly_synthetic': True})
    assert row['synthetic_annotation_available'] == row['is_enveda180_only_synthetic'] == 1
    with pytest.raises(ValueError):source_features(1, e180_evidence={'enveda180_only': 1})


def test_fp_weight_shift_correction_and_probability_channels_match_analytic_values():
    p = np.array([.25, .75, .5]);raw = np.log(p / (1-p)) + math.log(20.)
    targets = np.array([[1, 0, 1], [0, 1, 0], [0, 0, 0]], dtype=np.uint8)
    values = fingerprint_channels(raw, targets)
    logits = np.log(p / (1-p));dot = targets @ p;positives = targets.sum(axis=1)
    assert np.allclose(values['fp_logodds'], targets @ logits)
    assert np.allclose(values['fp_loglikelihood'], (targets @ np.log(p) + (1-targets) @ np.log1p(-p)) / 3)
    assert np.allclose(values['fp_soft_tanimoto'], dot / (p.sum() + positives - dot))
    assert values['fp_soft_cosine'][2] == 0
    packed = np.packbits(targets, axis=1, bitorder='little')
    packed_values = fingerprint_channels(raw, packed, packed=True, bit_count=3)
    for name in values:assert np.allclose(values[name], packed_values[name])


@pytest.mark.parametrize('kwargs', [{'pos_weight': 0}, {'temperature': float('nan')}, {'temperature': -1}, {'bias': float('inf')}])
def test_bad_fp_calibration_is_rejected(kwargs):
    with pytest.raises(ValueError):fingerprint_channels(np.zeros(3), np.zeros((1, 3)), **kwargs)


def test_row_id_features_do_not_recanonicalize_existing_catalogue_candidates(monkeypatch):
    import src.chemistry.official_identity as identity
    def forbidden(*args, **kwargs):raise AssertionError('Known rows must not call RDKit identity')
    monkeypatch.setattr(identity, 'canonicalize_smiles_to_ik14', forbidden)
    result = features(candidates(), aligned_channels={'cosine': np.array([.2, .8])}, top_k=1)
    assert result['candidates'][0]['catalog_row_id'] == 20
    assert feature_matrix(result).shape == (1, len(FEATURE_NAMES))
    assert result['unique_pool_size'] == 2


def test_dedup_preserves_one_actual_neural_row_but_unions_provenance_and_known_row():
    rows = candidates()[:1]
    rows.append({**rows[0], 'catalog_row_id': None, 'source_flags': 2, 'origin': 'virtual_np', 'smiles': 'OCC'})
    result = features(rows, aligned_channels={'cosine': [.1, .9], 'preselection_score': [.1, .9]})
    assert len(result['candidates']) == 1
    row = result['candidates'][0]
    assert row['catalog_row_id'] == 17 and row['features']['candidate_in_catalog'] == 1
    assert row['features']['cosine'] == .9
    assert row['features']['in_coconut'] == row['features']['in_massspecgym'] == 1
    assert row['features']['source_count'] == 2
    rows[1]['catalog_row_id'] = 99
    with pytest.raises(ValueError, match='conflicting'):features(rows)


def test_group_zscore_is_computed_before_shortlist_and_no_labels_can_enter_features():
    out = features(candidates(), aligned_channels={'cosine': [.1, .9]}, top_k=1)
    assert out['candidates'][0]['features']['cosine_z'] == pytest.approx(1.)
    with pytest.raises(ValueError, match='forbidden'):features([{**candidates()[0], 'truth_key': 'A' * 14}])
    e = evidence();e['multi'][0]['query_components'][0]['label'] = 1
    with pytest.raises(ValueError, match='forbidden'):features(candidates(), stage2_evidence=e)
    with pytest.raises(ValueError):features(candidates(), aligned_channels={'cosine': [.1]})
    with pytest.raises(ValueError):features(candidates(), aligned_channels={'formula_probability': [1.2, 0.]})


def test_virtual_and_network_origins_are_not_literal_np_source_membership():
    row = {'key': 'C' * 14, 'smiles': 'CO', 'exact_mass': 32., 'candidate_source': 'test_network_virtual',
           'is_virtual_np': True, 'parent_source_flags': 2, 'virtual_route_prior': .5, 'test_network_score': .7}
    r = features([row])['candidates'][0]['features']
    assert r['virtual_np_candidate'] == 1 and r['virtual_route_prior'] == .5
    assert r['in_coconut'] == r['in_natural_product_source'] == 0
    assert r['test_network_score'] == .7 and r['test_network_features_available'] == 1


def test_actual_metfrag_field_names_are_not_dropped():
    channels = {k: [v, 0.] for k,v in {'metfrag_weighted_explained_intensity': .8,
        'metfrag_top15_explained_fraction': .6, 'metfrag_neutral_loss_score': .4,
        'metfrag_precursor_ppm_log_likelihood': -1.3, 'metfrag_precursor_ppm_mean': -2.,
        'metfrag_fragment_count': 14, 'metfrag_truncated': False, 'metfrag_supported_spectra': 3,
        'metfrag_ppm_available': True}.items()}
    out = features(candidates(), aligned_channels=channels)
    r = next(x['features'] for x in out['candidates'] if x['key']=='A'*14)
    assert r['metfrag_features_available'] == r['metfrag_fragmentation_supported'] == 1
    assert r['metfrag_weighted_explained_intensity'] == .8 and r['precursor_signed_ppm'] == -2
    assert dataset_feature_contract()['query_labels_used'] is False


@pytest.mark.parametrize('channels', [{'cosine': [2.,0.]}, {'fp_soft_tanimoto': [1.2,0.]}, {'fp_soft_cosine': [-.1,0.]}])
def test_normalized_channel_name_mixups_are_rejected(channels):
    with pytest.raises(ValueError,match='outside'):features(candidates(),aligned_channels=channels)


def test_observation_and_peak_counts_are_not_fabricated_outside_valid_ranges():
    with pytest.raises(ValueError):features(candidates(),query_context={'query_tims_fraction':2.})
    e=evidence();e['multi'][0]['matched_peaks']=-2
    with pytest.raises(ValueError):stage2_continuous_features(e)


def test_matched_count_is_direct_non_reusing_and_rejects_invalid_arrays():
    from src.pipeline.stage4_features import matched_peak_count
    assert matched_peak_count([30.,30.01],[30.005])==1
    assert matched_peak_count([30.,50.],[30.,50.])==2
    assert matched_peak_count([], [30.])==0
    with pytest.raises(ValueError):matched_peak_count([50.,30.],[30.])


def test_continuous_library_supplement_reads_true_cross_mode_evidence_and_respects_masks(tmp_path):
    from test_retrieval import build_tiny_index,query
    from src.pipeline.stage4_features import collect_continuous_stage2_evidence
    lib=build_tiny_index(tmp_path)
    out=collect_continuous_stage2_evidence([query()],lib,np.arange(5),enable_analog=False)
    rows=stage2_continuous_features(out)
    assert out['continuous_diagnostics']['complete']
    assert rows['A'*14]['stage2_matched_peaks']==2
    assert rows['A'*14]['stage2_same_mode_best_entropy']==pytest.approx(1.,abs=1e-6)
    assert rows['E'*14]['stage2_cross_mode_best_entropy']==pytest.approx(1.,abs=1e-6)
    assert rows['E'*14]['stage2_best_entropy_sim']==0
    assert rows['E'*14]['stage2_raw_score']==0
    masked=collect_continuous_stage2_evidence([query()],lib,np.arange(5),enable_analog=False,
        denied_reference_keys={'A'*14,'E'*14})
    masked_rows=stage2_continuous_features(masked)
    assert 'A'*14 not in masked_rows and 'E'*14 not in masked_rows
    restricted=collect_continuous_stage2_evidence([query()],lib,np.array([0,1,2]),enable_analog=False)
    assert 'E'*14 not in stage2_continuous_features(restricted)


def test_supplementary_budget_failure_returns_missing_not_partial_maxima(tmp_path):
    from test_retrieval import build_tiny_index,query
    from src.pipeline.stage4_features import collect_continuous_stage2_evidence
    lib=build_tiny_index(tmp_path)
    out=collect_continuous_stage2_evidence([query()],lib,np.arange(5),enable_analog=False,max_extra_reference_spectra=1)
    assert out['continuous_diagnostics']['status']=='SUPPLEMENTARY_BUDGET_EXCEEDED'
    assert not out['continuous_diagnostics']['complete']
    for row in stage2_continuous_features(out).values():
        assert row['stage2_matched_peaks_available']==0 and row['stage2_mode_evidence_available']==0
