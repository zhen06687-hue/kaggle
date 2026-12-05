"""Regression for the measured V2 secondary-reference near-tie rejection."""
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest
from scripts.evaluate_stage3 import validate_gpu_preflight
from src.pipeline.stage3_gpu_scoring import compare_neural_reference_ties, compare_neural_batches


def _secondary_near_tie_case():
    # Numeric/error shape from V2: the returned outputs match the original
    # oracle's ranks. A separate prepared-reference execution has one tiny tie.
    return {"fp32_within_1e_5": True,
        "max_abs_cosine_difference": 1.1920928955078125e-7,
        "rank_mismatch_queries": {"cosine_top25": 0, "fingerprint_top25": 0},
        "primary_returned_vs_original_oracle": {"passed": True},
        "primary_cosine_rank_contract": "numeric_near_tie_equivalent",
        "raw_batch_comparison": {"fp32_within_1e_5": True},
        "fixed_prior_rank_mismatch_queries": 0,
        "max_abs_formula_probability_difference": 4.172325134277344e-7,
        "formula_top10_rank_mismatch_queries": 0, "formula_status_mismatch_queries": 0,
        "prepared_reference_vs_original_oracle": {"passed": True,
            "rank_mismatch_queries": {"cosine_top25": 1, "fingerprint_top25": 0}}}


def test_secondary_explained_tie_is_accepted_without_erasing_exact_difference():
    proof = _secondary_near_tie_case()
    original = deepcopy(proof)
    validate_gpu_preflight(proof)
    assert proof == original
    assert proof["prepared_reference_vs_original_oracle"]["rank_mismatch_queries"]["cosine_top25"] == 1


@pytest.mark.parametrize("kind", ["fingerprint_rank", "fixed_prior", "formula_rank", "primary_outside_band", "secondary_outside_band", "raw_score_error"])
def test_secondary_allowance_never_weakens_the_returned_or_numeric_contract(kind):
    proof = _secondary_near_tie_case()
    if kind == "fingerprint_rank":
        proof["rank_mismatch_queries"]["fingerprint_top25"] = 1
    elif kind == "fixed_prior":
        proof["fixed_prior_rank_mismatch_queries"] = 1
    elif kind == "formula_rank":
        proof["formula_top10_rank_mismatch_queries"] = 1
    elif kind == "secondary_outside_band":
        proof["prepared_reference_vs_original_oracle"]["passed"] = False
    elif kind == "primary_outside_band":
        proof["primary_returned_vs_original_oracle"]["passed"] = False
    else:
        proof["raw_batch_comparison"]["fp32_within_1e_5"] = False
    with pytest.raises(ValueError):
        validate_gpu_preflight(proof)


def _primary_case(reference, returned):
    candidates = [[SimpleNamespace(key="AAAAAAAAAAAAAA", smiles="C"),
                   SimpleNamespace(key="BBBBBBBBBBBBBB", smiles="CC")]]
    proof = _secondary_near_tie_case()
    proof.update(compare_neural_batches([reference], [returned], candidates))
    proof["primary_returned_vs_original_oracle"] = compare_neural_reference_ties(
        [reference], [returned], candidates, score_atol=1e-5, rank_band=1e-5)
    return proof


def test_primary_exact_cosine_difference_is_retained_and_only_numeric_equivalence_claimed():
    reference = np.asarray([[.5, .2], [.500001, .3]], dtype=np.float64)
    returned = np.asarray([[.5000011, .2], [.5, .3]], dtype=np.float64)
    proof = _primary_case(reference, returned)
    original = deepcopy(proof)
    validate_gpu_preflight(proof)
    assert proof == original
    assert proof["rank_mismatch_queries"]["cosine_top25"] == 1
    assert proof["primary_returned_vs_original_oracle"]["all_candidate_inversions_checked"] is True
    assert proof["primary_cosine_rank_contract"] == "numeric_near_tie_equivalent"


def test_primary_outside_band_inversion_rejected_despite_small_pointwise_error():
    reference = np.asarray([[.5, .2], [.500015, .3]], dtype=np.float64)
    returned = np.asarray([[.500008, .2], [.500007, .3]], dtype=np.float64)
    proof = _primary_case(reference, returned)
    assert proof["fp32_within_1e_5"] is True
    assert proof["primary_returned_vs_original_oracle"]["inversion_band_passed"] is False
    with pytest.raises(ValueError):
        validate_gpu_preflight(proof)


def test_old_oracle_self_repeat_never_decides_or_changes_the_gate():
    proof = _secondary_near_tie_case()
    for diagnostic in ({"bit_exact": True}, {"fp32_within_1e_5": False,
            "rank_mismatch_queries": {"cosine_top25": 99, "fingerprint_top25": 99}}):
        proof["original_oracle_self_repeat"] = diagnostic
        validate_gpu_preflight(proof)
    proof["primary_returned_vs_original_oracle"]["passed"] = False
    proof["original_oracle_self_repeat"] = {"bit_exact": True}
    with pytest.raises(ValueError):
        validate_gpu_preflight(proof)
