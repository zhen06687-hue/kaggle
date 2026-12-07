import pytest

from src.evaluation.stage4_np_views import (
    NaturalProductQuery, VIEWS, build_np_masks, summarize_np_views,
)


def queries():
    return [NaturalProductQuery(f"query-{i}", i, chr(65+i) * 14,
             (chr(75+i) * 14,)) for i in range(5)]


def records():
    ranks = (1, 2, None)
    return [{"view": view, "query_id": f"query-{i}", "fold": i, "rank": rank}
            for view, rank in zip(VIEWS, ranks) for i in range(5)]


def test_reference_catalog_and_seed_masks_are_distinct_and_include_aliases():
    q = queries(); masks = build_np_masks(q, expected_molecules=5)
    for item in q:
        for key in (item.truth_key, *item.alias_keys):
            assert masks[VIEWS[0]].permits_reference(key)
            assert masks[VIEWS[1]].permits_catalog(key)
            assert not masks[VIEWS[1]].permits_reference(key)
            assert not masks[VIEWS[2]].permits_catalog(key)
            assert not masks[VIEWS[2]].permits_seed(key)


def test_other_parent_derivation_can_naturally_recover_masked_truth_without_catalog_lookup():
    item = queries()[0]; mask = build_np_masks(queries(), expected_molecules=5)[VIEWS[2]]
    assert not mask.permits_catalog(item.truth_key)
    assert mask.permits_derived_product(product_key=item.truth_key, parent_key="Z"*14, reaction_steps=1)
    assert not mask.permits_derived_product(product_key=item.truth_key, parent_key=item.alias_keys[0], reaction_steps=1)
    assert not mask.permits_derived_product(product_key="Z"*14, parent_key="Z"*14, reaction_steps=1)
    assert not mask.permits_derived_product(product_key=item.truth_key, parent_key="Z"*14, reaction_steps=0)


def test_existing_class3_denials_survive_every_counterfactual_view():
    masks = build_np_masks(queries(), expected_molecules=5, existing_catalog_denials=["Z"*14])
    assert all(not m.permits_catalog("Z"*14) and not m.permits_seed("Z"*14) for m in masks.values())


def test_weighted_metrics_include_misses_and_do_not_claim_hidden_proportions():
    result = summarize_np_views(records(), expected_molecules=5,
        expected_queries=[f"query-{i}" for i in range(5)])
    assert result["realistic_np_mrr_at_25"] == pytest.approx(.17 + .50 / 2)
    assert result["realistic_np_recall_at_25"] == pytest.approx(.67)
    assert result["realistic_np_recall_at_1"] == pytest.approx(.17)
    assert result["scored_query_views"] == 15
    assert result["weights_origin"] == "user_hypothesis_not_verified_hidden_distribution"


@pytest.mark.parametrize("mutation", ["drop", "duplicate", "fold", "different_query", "bad_rank"])
def test_partial_or_misaligned_views_are_rejected(mutation):
    rows = records()
    if mutation == "drop": rows.pop()
    elif mutation == "duplicate": rows.append(dict(rows[0]))
    elif mutation == "fold": rows[-1]["fold"] = 0
    elif mutation == "different_query": rows[-1]["query_id"] = "unscored-other"
    else: rows[0]["rank"] = True
    with pytest.raises(ValueError): summarize_np_views(rows, expected_molecules=5)


@pytest.mark.parametrize("weights", [dict(zip(VIEWS, (.2,.5,.4))),
    dict(zip(VIEWS, (float('nan'), .5, .5))), dict(zip(VIEWS, (-.1,.6,.5)))])
def test_invalid_mixture_is_not_renormalized_silently(weights):
    with pytest.raises(ValueError): summarize_np_views(records(), expected_molecules=5, weights=weights)


def test_np_truth_is_scoring_only_and_masks_reject_unverified_identity_namespace():
    with pytest.raises(ValueError): NaturalProductQuery("q", 0, "not-an-official-key")
    with pytest.raises(ValueError): build_np_masks(queries()[:-1], expected_molecules=5)


def test_partial_development_summary_keeps_actual_folds_and_default_stays_strict():
    rows=[{**r,"fold":0} for r in records()]
    with pytest.raises(ValueError,match="All five folds"):
        summarize_np_views(rows,expected_molecules=5)
    result=summarize_np_views(rows,expected_molecules=5,require_all_folds=False)
    assert result["development_subset"] is True and result["reporting_folds"] == [0]
    assert result["all_five_reporting_folds_scored"] is False
    assert result["molecules"] == 5 and result["scored_query_views"] == 15
    assert "development" in result["protocol"]
    assert all(set(v["by_fold"]) == {"0"} for v in result["views"].values())
    with pytest.raises(ValueError,match="five reporting folds"):
        build_np_masks([NaturalProductQuery(q.query_id,0,q.truth_key,q.alias_keys) for q in queries()],expected_molecules=5)
