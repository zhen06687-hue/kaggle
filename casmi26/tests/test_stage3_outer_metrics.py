"""Exploratory GPU fusion preserves original RR arithmetic and fold masks."""
from copy import deepcopy

import numpy as np
import pytest

from src.chemistry.official_identity import canonicalize_smiles_to_ik14
from src.pipeline.stage3_evaluation import FEATURE_NAMES, _rr
from src.pipeline.stage3_outer_metrics import fit_level2_crossfit, fusion_candidates, reciprocal_rank_table

STRUCTURES = ("CCO", "CCN", "CCC", "CCOC", "CCNC", "CCCl", "CCBr", "CC(=O)O", "c1ccccc1", "C1CCCCC1")


def _records():
    records = []
    # Source order is deliberately not fold sorted: scalar sum must preserve it.
    for fold in (3, 0, 4, 1, 2):
        for query in (1, 0):
            index = 2 * fold + query
            candidates = []
            for offset in (3, 1, 0, 2):
                smiles = STRUCTURES[(index + offset) % len(STRUCTURES)]
                values = {
                    "stage2": 0. if offset == 0 and query == 0 else 1. / (offset + 1),
                    "cosine": float((index * 7 + offset * 3) % 17) / 17,
                    "fingerprint": float((index * 3 + offset * 7) % 19) / 19,
                    "formula": 0. if query == 1 and offset == 0 else float((index + offset) % 5) / 5,
                    "np_prior": .5,
                }
                candidates.append({"smiles": smiles, "key": canonicalize_smiles_to_ik14(smiles), "features": values})
            records.append({"fold": fold, "molecule_id": f"f{fold}-q{query}", "truth_smiles": STRUCTURES[index],
                "features": {"active_features": list(FEATURE_NAMES), "candidates": candidates,
                             "checkpoint_provenance": {"excluded_training_folds": [fold]},
                             "formula_checkpoint_provenance": {"excluded_training_folds": [fold]}}})
    return records


def _manual_fit(records, trials, seed):
    selected, scores = {}, {}
    for fold in range(5):
        sources = [row for row in records if row["fold"] != fold]
        best, best_score = None, -1.
        for weights in fusion_candidates(list(FEATURE_NAMES), trials, seed + fold):
            score = sum(_rr(row, weights) for row in sources) / len(sources)
            if score > best_score:
                best, best_score = weights, score
        selected[fold], scores[fold] = best, best_score
    return selected, scores


def test_reciprocal_rank_table_exactly_matches_old_rr_for_all_weight_trials():
    records = _records()
    weights = fusion_candidates(list(FEATURE_NAMES), trials=19, seed=529)
    expected = np.array([[_rr(row, weight) for weight in weights] for row in records], dtype=np.float64)
    actual = reciprocal_rank_table(records, weights)
    assert np.array_equal(actual, expected)


def test_crossfit_weight_selection_and_source_order_sum_match_scalar_reference():
    records = _records()
    expected_weights, expected_scores = _manual_fit(records, trials=13, seed=619)
    weights, tuning, report = fit_level2_crossfit(records, trials=13, seed=619)
    assert weights == expected_weights and report["dtype"] == "float64"
    for fold in range(5):
        entry = tuning[str(fold)]
        assert entry["tuning_mrr_at_25"] == expected_scores[fold]
        assert entry["training_folds"] == sorted(set(range(5)) - {fold})
        assert entry["tuning_molecules"] == 8
        assert not entry["strict_nested"] and not entry["level2_crossfit_unbiased"]
        assert entry["target_fold_labels_used_for_its_fusion_fit"] == 0


def test_reporting_fold_truth_cannot_change_its_own_fit_and_exclusions_are_required():
    records = _records()
    baseline, tuning, _ = fit_level2_crossfit(records, trials=7, seed=913)
    modified = deepcopy(records)
    for row in modified:
        if row["fold"] == 2:
            row["truth_smiles"] = "C1CCCCC1" if row["truth_smiles"] != "C1CCCCC1" else "CCO"
    changed, changed_tuning, _ = fit_level2_crossfit(modified, trials=7, seed=913)
    assert changed[2] == baseline[2]
    assert changed_tuning["2"] == tuning["2"]
    modified[0]["features"]["checkpoint_provenance"]["excluded_training_folds"] = []
    with pytest.raises(ValueError, match="did not exclude"):
        fit_level2_crossfit(modified, trials=2)
    modified = deepcopy(records)
    modified[0]["features"]["formula_checkpoint_provenance"]["excluded_training_folds"] = []
    with pytest.raises(ValueError, match="formula model did not exclude"):
        fit_level2_crossfit(modified, trials=2)


def _two_candidates(values):
    return {"fold": 0, "molecule_id": "near-tie", "truth_smiles": "CCO", "features": {
        "active_features": list(FEATURE_NAMES), "candidates": [
            {"smiles": smiles, "key": canonicalize_smiles_to_ik14(smiles), "features": row}
            for smiles, row in zip(("CCO", "CCN"), values)]}}


def test_float64_addition_order_near_ties_and_exact_ties_match_old_rr():
    eps = 2. ** -53
    record = _two_candidates([
        {"stage2": 1., "cosine": eps, "fingerprint": eps, "formula": 0., "np_prior": 0.},
        {"stage2": 1., "cosine": 2 * eps, "fingerprint": 0., "formula": 0., "np_prior": 0.},
    ])
    weights = {name: 1. for name in FEATURE_NAMES}
    # Python3.12+ sum compensates the two half-ULPs. A plain GPU left-add
    # incorrectly ranks these two candidates differently instead of tying.
    expected = _rr(record, weights)
    assert expected == 1.
    assert reciprocal_rank_table([record], [weights])[0, 0] == expected
    record = _two_candidates([{name: .5 for name in FEATURE_NAMES}] * 2)
    assert _rr(record, weights) == 1.
    assert reciprocal_rank_table([record], [weights])[0, 0] == 1.


def test_single_evidence_ablations_do_not_pad_zero_evidence_candidates():
    record = _two_candidates([
        {name: 0. for name in FEATURE_NAMES},
        {name: .5 for name in FEATURE_NAMES},
    ])
    weights = [{"stage2": 1.}, {"formula": 1.}, {"cosine": 1.}]
    expected = np.array([[_rr(record, weight) for weight in weights]])
    assert expected.tolist() == [[0., 0., .5]]
    assert np.array_equal(reciprocal_rank_table([record], weights), expected)


def test_literal_ranked_union_rejects_spoofed_stored_candidate_keys():
    record = _two_candidates([{name: .5 for name in FEATURE_NAMES}] * 2)
    record["features"]["candidates"][1]["key"] = "AAAAAAAAAAAAAA"
    with pytest.raises(ValueError, match="final serialized official identity"):
        reciprocal_rank_table([record], [{"cosine": 1.}])


def test_gpu_float64_tables_and_weights_match_cpu_when_cuda_available():
    import torch
    if not torch.cuda.is_available():
        pytest.skip("Target GPU parity is executed on the authorized remote GPU")
    records = _records()
    weights = fusion_candidates(list(FEATURE_NAMES), trials=11, seed=214)
    assert np.array_equal(reciprocal_rank_table(records, weights, device="cuda"),
                          reciprocal_rank_table(records, weights, device="cpu"))
    cpu_weights, cpu_tuning, _ = fit_level2_crossfit(records, trials=11, seed=214, device="cpu")
    gpu_weights, gpu_tuning, _ = fit_level2_crossfit(records, trials=11, seed=214, device="cuda")
    assert cpu_weights == gpu_weights and cpu_tuning == gpu_tuning
