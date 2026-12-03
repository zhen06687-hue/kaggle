import math

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.retrieval.index import prepare_library
from src.retrieval.spectral_library import (
    MASS_WINDOW_POLICY, SearchParams, SpectrumLibrary, entropy_similarity, modified_entropy_similarity,
    neutral_loss_entropy_similarity, rescore_candidate, shifted_cosine_similarity,
    sqrt_cosine_similarity, weighted_entropy_intensity,
)


def test_dynamic_entropy_power_and_nonnegative_validation():
    p = np.array([.9, .1])
    entropy = -np.dot(p, np.log(p))
    expected = p ** (.25 + .25*entropy)
    expected /= expected.sum()
    np.testing.assert_allclose(weighted_entropy_intensity(p), expected)
    uniform = np.ones(25)/25
    np.testing.assert_allclose(weighted_entropy_intensity(uniform), uniform)
    with pytest.raises(ValueError):
        weighted_entropy_intensity([1., -1.])


def test_similarity_identical_disjoint_and_scale_invariant():
    mz = [30., 50., 70.]
    intensity = [1., 2., 7.]
    assert entropy_similarity(mz, intensity, mz, np.asarray(intensity)*200) == pytest.approx(1.)
    assert sqrt_cosine_similarity(mz, intensity, mz, intensity) == pytest.approx(1.)
    assert entropy_similarity(mz, intensity, [110., 120.], [1., 1.]) == 0
    assert sqrt_cosine_similarity(mz, intensity, [110., 120.], [1., 1.]) == 0


def test_unweighted_entropy_matches_analytic_pair_contribution():
    # Only the 30 Da pair overlaps. Unmatched peaks add no similarity.
    p, q = .25, .5
    expected = ((p+q)*math.log(p+q)-p*math.log(p)-q*math.log(q))/math.log(4)
    assert entropy_similarity([30., 50.], [1., 3.], [30., 70.], [1., 1.], weighted=False) == pytest.approx(expected)


def test_peak_matches_never_reuse_reference_intensity():
    # Both query peaks lie within the same reference tolerance, but only one
    # can receive its evidence. A many-to-one implementation would exceed 1.
    score = entropy_similarity([30., 30.01], [1., 1.], [30.005], [1.], weighted=False)
    expected = ((1.5)*math.log(1.5)-.5*math.log(.5))/math.log(4)
    assert score == pytest.approx(expected)
    assert 0 < score < 1


def test_modified_matching_direct_priority_and_shifted_remainder():
    # 30 matches directly and 50+14 matches the second query fragment.
    assert shifted_cosine_similarity([30., 64.], [1., 1.], [30., 50.], [1., 1.], 14.) == pytest.approx(1.)
    assert modified_entropy_similarity([30., 64.], [1., 1.], [30., 50.], [1., 1.], 14.) == pytest.approx(1.)
    # A direct match cannot be reused by a shifted edge.
    score = shifted_cosine_similarity([30., 44.], [1., 1.], [30.], [1.], 14.)
    assert score == pytest.approx(1/math.sqrt(2))
    assert shifted_cosine_similarity([30.], [1.], [30.], [1.], 0.) == pytest.approx(1.)


def test_neutral_loss_identical_after_precursor_shift_and_empty_handling():
    assert neutral_loss_entropy_similarity([30., 50.], [1., 1.], 100., [44., 64.], [1., 1.], 114.) == pytest.approx(1.)
    assert neutral_loss_entropy_similarity([100.], [1.], 100., [100.], [1.], 100.) == 0
    assert entropy_similarity([], [], [30.], [1.]) == 0


def build_tiny_index(tmp_path):
    raw = tmp_path/'raw.parquet'
    meta = tmp_path/'meta.parquet'
    pq.write_table(pa.table({
        'ms2_mzs': [[30., 50.], [30., 50.], [70., 90.], [30., 50.], [30., 50.]],
        'ms2_normalized_intensities': [[1., 1.]]*5,
        'precursor_mz': [101.007276]*3+[115.007276, 101.007276],
    }), raw)
    pq.write_table(pa.table({
        'row_id': np.arange(5,dtype=np.int64), 'is_clean':[True]*5,
        'tautomer_inchikey14':['AAAAAAAAAAAAAA','BBBBBBBBBBBBBB','CCCCCCCCCCCCCC','DDDDDDDDDDDDDD','EEEEEEEEEEEEEE'],
        'normalized_smiles':['CCO','CCN','CCC','CCCC','COC'],
        'exact_neutral_mass':[100.,100.,100.,114.,100.],
        'ingest_lib':['enveda-180']*5,'instrument_type':['timsTOF']*5,
        'adduct':['[M+H]+']*5,'ionization_mode':['positive']*4+['negative'],
        'collision_energy_ev':[[20.]]*5,'base_peak_intensity':[10000.]*5,
        'precursor_mz':[101.007276]*3+[115.007276,101.007276],
    }), meta)
    output=tmp_path/'index'
    prepare_library(raw,meta,output)
    return SpectrumLibrary(output)


def query(mzs=None):
    return {'ms2_mzs':mzs or [30.,50.],'ms2_normalized_intensities':[1.,1.],
        'precursor_mz':101.007276,'adduct':'[M+H]+','ionization_mode':'positive',
        'instrument_type':'timsTOF','collision_energy_ev':[20.],'base_peak_intensity':10000.}


def test_fold_reference_and_candidate_masks_apply_before_scoring(tmp_path):
    library=build_tiny_index(tmp_path)
    allowed=np.array([1,2,3],dtype=np.int64)
    mask=library.prepare_reference_mask(allowed)
    result=library.search([query()],mask,mass_hypotheses=[{'neutral_mass':100.,'ppm_window':15}],top_k=None)
    assert {r['reference_row_id'] for r in result} == {1,2}
    assert result[0]['tautomer_inchikey14']=='BBBBBBBBBBBBBB'
    assert result[0]['components']['entropy']==pytest.approx(1.,abs=1e-6)
    all_results=library.search([query()],mass_hypotheses=[{'neutral_mass':100.}],top_k=None)
    assert 'EEEEEEEEEEEEEE' not in {r['tautomer_inchikey14'] for r in all_results}
    assert library.search([query()],np.zeros(5,dtype=bool),mass_hypotheses=[{'neutral_mass':100.}])==[]
    assert library.search([query()],[],mass_hypotheses=[{'neutral_mass':100.}])==[]
    restricted=library.search([query()],mask,candidate_keys={'CCCCCCCCCCCCCC'},mass_hypotheses=[{'neutral_mass':100.}])
    assert len(restricted)==1 and restricted[0]['reference_row_id']==2
    with pytest.raises(ValueError):
        library.search([query()],np.array([50]),mass_hypotheses=[{'neutral_mass':100.}])


def test_extra_query_truth_columns_do_not_affect_scores(tmp_path):
    library=build_tiny_index(tmp_path)
    base=query()
    polluted=dict(base,normalized_smiles='different',exact_neutral_mass=10000,
                  tautomer_inchikey14='FAKETRUTH',precursor_error_ppm=-1e9,molecular_formula='N1')
    params=SearchParams()
    kwargs={'allowed_reference_ids':np.array([0,1,2]),'mass_hypotheses':[{'neutral_mass':100.}]}
    assert library.search([base],**kwargs)==library.search([polluted],**kwargs)
    records=library.search([base,query([70.,90.])],**kwargs)
    for record in records:
        assert record['score']==pytest.approx(rescore_candidate(record,params))
        assert len(record['query_components'])==2
        assert 'max_score' in record['components'] and 'top3_score' in record['components']
    cosine=SearchParams(entropy_weight=0,neutral_loss_weight=0,cosine_weight=1,
                        instrument_boost=0,adduct_boost=0,energy_boost=0)
    assert rescore_candidate(records[0],cosine)>=0


def test_analog_parent_mass_window_shift_and_fallback_are_reference_restricted(tmp_path):
    library=build_tiny_index(tmp_path)
    q=query([30.,64.]); q['precursor_mz']=115.007276
    hypotheses=[{'neutral_mass':114.,'ppm_window':15}]
    parents=library.search_analog_parents([q],np.array([0,2]),[{'id':'methyl','delta_mass':14.}],mass_hypotheses=hypotheses)
    assert parents[0]['reference_row_id']==0
    assert parents[0]['components']['shifted_cosine']==pytest.approx(1.,abs=1e-6)
    assert parents[0]['transform_id']=='methyl'
    fallback=library.nearest_mass_candidates([q],np.array([2]),mass_hypotheses=hypotheses)
    assert len(fallback)==1 and fallback[0]['reference_row_id']==2
    assert fallback[0]['method']=='nearest_mass_fallback' and fallback[0]['normalized_smiles']=='CCC'


def test_mass_search_preserves_triangulated_rounding_window_and_masks(tmp_path):
    library = build_tiny_index(tmp_path)
    # A 30-ppm precursor rounding envelope includes the reference at 100 Da,
    # whereas incorrectly clipping it back to the 15-ppm base window loses it.
    hypothesis = {'neutral_mass': 100.002, 'ppm_window': 30.0}
    result = library.search([query()], np.array([0]), mass_hypotheses=[hypothesis])
    assert len(result) == 1 and result[0]['reference_row_id'] == 0
    assert result[0]['mass_window_policy'] == MASS_WINDOW_POLICY
    assert library.search([query()], [], mass_hypotheses=[hypothesis]) == []
    assert library.search([query()], np.array([0]), candidate_keys=set(), mass_hypotheses=[hypothesis]) == []
    # A deliberately narrower hypothesis does not eliminate the configured
    # baseline instrument tolerance either.
    assert library.search([query()], np.array([0]), mass_hypotheses=[{'neutral_mass':100.001, 'ppm_window':1.}])


def test_analog_parent_window_preserves_query_absolute_mass_uncertainty(tmp_path):
    library = build_tiny_index(tmp_path)
    # query=200.002 Da +/-15ppm implies a +/-0.00300003 Da envelope. After
    # subtracting exactly 100 Da, the parent window must remain that wide in Da.
    q = query(); q['precursor_mz'] = 201.009276
    parents = library.search_analog_parents(
        [q], np.array([0]), [{'id':'large_modification', 'delta_mass':100.}],
        mass_hypotheses=[{'neutral_mass':200.002, 'ppm_window':15.}],
    )
    assert len(parents) == 1 and parents[0]['reference_row_id'] == 0
    assert parents[0]['mass_window_policy'] == MASS_WINDOW_POLICY


def test_invalid_params_fail_before_retrieval():
    with pytest.raises(ValueError):
        SearchParams(mass_ppm=0)
    with pytest.raises(ValueError):
        SearchParams(entropy_weight=-1)
    with pytest.raises(ValueError):
        SearchParams(fragment_tolerance_da=float("nan"))
