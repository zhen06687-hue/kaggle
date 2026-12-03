import copy
import pytest

from src.pipeline.stage2 import observed_spectra, candidate_score, rank_feature_candidates, configuration


def test_query_projection_discards_all_label_derived_columns():
    source={"precursor_mz":181.0707,"adduct":"[M+H]+","ionization_mode":"positive",
            "normalized_smiles":"secret","tautomer_inchikey14":"secret","exact_neutral_mass":180.0634,
            "molecular_formula":"secret","precursor_error_ppm":.1}
    assert observed_spectra([source])==[{"precursor_mz":181.0707,"adduct":"[M+H]+","ionization_mode":"positive"}]


def test_pure_ablation_ignores_metadata_boosts():
    c={"components":{"entropy":.4,"sqrt_cosine":.7,"instrument_match":1,"adduct_match":1}}
    assert candidate_score(c,variant="cosine_single")==.7
    assert candidate_score(c,variant="entropy_single")==.4


def test_multispectrum_weighting_can_change_rank_without_rescoring():
    c={"query_components":[{"entropy":1.},{"entropy":0.}],"query_quality_weights":[.5,.5]}
    low={"entropy":1.,"max_aggregation_weight":0.,"top3_aggregation_weight":0.}
    high={**low,"max_aggregation_weight":.8}
    assert candidate_score(c,low)==.5
    assert candidate_score(c,high)==pytest.approx(.9)


def test_canonical_duplicates_are_removed_before_top25():
    c=lambda s,k,v:{"normalized_smiles":s,"tautomer_inchikey14":k,"components":{"entropy":v}}
    features={"single":[c("CC(=O)C","CSCPPACGZOOCGX",.9),c("C=C(O)C","CSCPPACGZOOCGX",.8),c("CCO","LFQSCWFLJHTTHZ",.7)],
              "multi":[],"generated":[],"fallback":[]}
    ranked=rank_feature_candidates(features,variant="entropy_single")
    assert [x["smiles"] for x in ranked]==["CC(=O)C","CCO"]


def test_generated_predictions_are_not_removed_by_truth_oracle():
    features={"single":[],"multi":[],"generated":[{"smiles":"CCO","key":"LFQSCWFLJHTTHZ","parent_score":.9}],"fallback":[]}
    ranked=rank_feature_candidates(features)
    assert ranked[0]["smiles"]=="CCO"
    # Neither ground truth nor fold forbidden keys is an inference argument.
    assert "truth_key" not in features


def test_nearest_mass_fallback_is_explicitly_labelled():
    features={"single":[],"multi":[],"generated":[],"fallback":[{"normalized_smiles":"CCO","key":"LFQSCWFLJHTTHZ"}]}
    assert rank_feature_candidates(features)[0]["candidate_origin"]=="nearest_mass_fallback_outside_window"


def test_configuration_does_not_mutate_shared_defaults():
    a=configuration(); a["weights"]["entropy"]=9
    assert configuration()["weights"]["entropy"]!=9
