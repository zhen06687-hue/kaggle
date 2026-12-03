import pytest

from src.evaluation.metrics import SubmissionValidationError, compute_mrr_at_25, deduplicate_candidates


def frame(smiles, ids=None, classes=None):
    ids = ids if ids is not None else [f"m{i}" for i in range(len(smiles))]
    rows = [{"molecule_id": i, "smiles": s} for i, s in zip(ids, smiles)]
    if classes:
        for row, c in zip(rows, classes):
            row["novelty_class"] = c
    return rows


def test_per_molecule_ranks_and_classes():
    truth = frame(["CCO", "c1ccccc1", "CCN"], classes=[1, 2, 3])
    predicted = frame(["CCO;CCN", "CCO;c1ccccc1", "CCO"])
    result = compute_mrr_at_25(predicted, truth)
    assert result["mrr_at_25"] == pytest.approx(0.5)
    assert result["recall_at_1"] == pytest.approx(1/3)
    assert result["recall_at_5"] == pytest.approx(2/3)
    assert result["by_class"]["class_2"]["mrr_at_25"] == 0.5
    assert result["by_class"]["class_3"]["mrr_at_25"] == 0


def test_scoring_keeps_duplicate_and_invalid_ranks():
    result = compute_mrr_at_25(frame(["CCN;CCN;bad;CCO"]), frame(["CCO"]))
    assert result["mrr_at_25"] == 0.25
    assert deduplicate_candidates(["CCN", "CCN", "bad", "CCO"]) == ["CCN", "CCO"]


def test_official_parser_ignores_empty_semicolon_fields():
    assert compute_mrr_at_25(frame([" ; ; CCO ; "]), frame(["CCO"]))["mrr_at_25"] == 1


def test_tautomer_and_stereo_candidate_deduplication():
    assert deduplicate_candidates(["C=C(O)C", "CC(=O)C", "C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O"]) == ["C=C(O)C", "C[C@H](N)C(=O)O"]


def test_deduplication_truncates_but_scoring_rejects_overlong_submission():
    inputs = ["C" * i for i in range(1, 31)]
    assert len(deduplicate_candidates(inputs)) == 25
    with pytest.raises(SubmissionValidationError, match="At most 25"):
        compute_mrr_at_25(frame([";".join(inputs)]), frame(["CCO"]))


@pytest.mark.parametrize("bad", [None, float("nan"), "", ";;;"])
def test_null_and_empty_submission_values(bad):
    with pytest.raises(SubmissionValidationError):
        compute_mrr_at_25(frame([bad]), frame(["CCO"]))


def test_duplicate_ids_and_strict_coverage():
    with pytest.raises(SubmissionValidationError, match="repeats"):
        compute_mrr_at_25(frame(["CCO", "CCN"], ["same", "same"]), frame(["CCO"]))
    with pytest.raises(SubmissionValidationError, match="coverage"):
        compute_mrr_at_25(frame(["CCO"], ["unknown"]), frame(["CCO"]))
    result = compute_mrr_at_25(frame(["CCO"], ["unknown"]), frame(["CCO"]), strict_ids=False)
    assert result["mrr_at_25"] == 0
    assert result["missing_ids"] == ["m0"]


def test_unparseable_ground_truth_is_error_not_lower_score():
    with pytest.raises(SubmissionValidationError, match="Unparseable"):
        compute_mrr_at_25(frame(["CCO"]), frame(["not a molecule"]))


def test_polars_input_and_comma_separated_accepted_answers():
    import polars as pl
    assert compute_mrr_at_25(pl.DataFrame(frame(["CCN"])), pl.DataFrame(frame(["CCO,CCN"])))["mrr_at_25"] == 1


def test_cv_ground_truth_normalized_smiles_alias():
    truth = [{"molecule_id": "m0", "normalized_smiles": "C=C(O)C", "novelty_class": 3}]
    assert compute_mrr_at_25(frame(["CC(=O)C"]), truth)["by_class"]["class_3"]["mrr_at_25"] == 1
