"""Small actual fits test complete denominators and report scope only."""
from copy import deepcopy
import json

import pytest

from src.evaluation.stage5_cv import METHODS, evaluate_contexts, score_query, summarize
from test_stage5_ranker import CAT_PARAMS, PARAMS, context


def test_actual_five_outer_contexts_export_models_oof_and_full_np_denominators(tmp_path):
    contexts = {fold: context(fold) for fold in range(5)}
    # Keep an actual held-out query with an empty shortlist. It must stay in
    # Expanded and all three NP denominators, rather than disappear.
    empty = [r for r in contexts[0] if r["fold"] == 0 and r["np_eligible"]]
    for row in empty:
        row["features"] = deepcopy(row["features"])
        row["features"]["candidates"] = []
        row["labels"] = []
    report = evaluate_contexts(contexts, tmp_path / "run", expected_molecules=10,
        expected_np=5, development=True, rounds=3, lgbm_params=PARAMS,
        catboost_params=CAT_PARAMS, fit_production=True)
    assert report["full_five_fold_scored"]
    assert report["validation_molecules"] == 10 and report["natural_product_molecules"] == 5
    assert report["strict_nested"] is False and report["unbiased_estimate_claimed"] is False
    assert report["feature_receipts_verified_here"] is False
    for method in METHODS:
        result = report["methods"][method]
        assert result["expanded"]["molecules"] == 10
        assert result["expanded"]["empty_candidate_queries"] == 1
        for view in ("NP_CLASS_1", "NP_CLASS_2", "NP_CLASS_3"):
            assert result["np"]["views"][view]["molecules"] == 5
            assert result["np"]["views"][view]["mrr_at_25"] <= .8
        assert result["np"]["weights_origin"] == "user_hypothesis_not_verified_hidden_distribution"
    output = tmp_path / "run"
    assert len(list((output / "rankers").glob("fold_*/*/manifest.json"))) == 20
    assert len(list((output / "production_rankers").glob("*/manifest.json"))) == 2
    assert (output / "stage5_clean_report.md").is_file()
    text = (output / "anonymous_oof.csv").read_text()
    assert "q-0-0" not in text and "mol-0-0" not in text
    assert "split" in (output / "importance/fold_0_top30_gain_split.json").read_text()
    stored = json.loads((output / "stage5_cv_report.json").read_text())
    assert stored["anonymous_oof_sha256"] == report["anonymous_oof_sha256"]


def test_wrong_formal_denominator_fails_before_training(tmp_path):
    with pytest.raises(ValueError, match="complete 1250/250"):
        evaluate_contexts({fold: context(fold) for fold in range(5)}, tmp_path,
            expected_molecules=10, expected_np=5)


def test_missing_truth_remains_zero_without_candidate_injection():
    row = context(0)[0]
    row["labels"] = [0, 0]
    result = score_query(row, {}, "cosine_only")
    assert result["rank"] is None and result["rr"] == 0
    assert result["candidate_count"] == 2 and not result["truth_in_shortlist"]
