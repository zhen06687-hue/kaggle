"""Real small tree fits verify boundaries, not Stage5 scientific performance."""
from copy import deepcopy
import hashlib

import numpy as np
import pytest

from src.pipeline.stage5_features import build_query_features, make_score_binding
from src.reranker.stage5_ranker import (feature_subset, fit_outer_ranker, fit_production_ranker,
    flatten_training, lib_guard, load_ranker, ordered_indices, stage2_score_table_sha256,
    top_feature_importance, training_query)


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def context(outer, *, per_fold=2):
    nn, cf = sha(f"test-nn-{outer}"), sha(f"test-cf-{outer}")
    binding = make_score_binding(retriever_checkpoints_sha256={outer: nn},
        embedding_manifests_sha256={outer: sha(f"test-index-{outer}")},
        formula_checkpoints_sha256={outer: cf}, reporting_fold=outer)
    proof = {name: {"excluded_training_folds": [outer], "checkpoint_sha256": checkpoint,
        "model_fold": outer, "purpose": "fold_held_out", "full_initialization_chain_excludes_reporting_fold": True}
        for name, checkpoint in (("retriever", nn), ("formula", cf))}
    rows = []
    for fold in range(5):
        for q in range(per_fold):
            key = f"mol-{fold}-{q}"
            keys = [key, key + "-wrong"]
            order = [0, 1] if q % 2 else [1, 0]
            candidates = [{"key": keys[i], "smiles": ["CCO", "CCN"][i], "catalog_row_id": i,
                "source_flags": 2, "exact_mass": 100.} for i in order]
            features = build_query_features(candidates, aligned_channels={
                "cosine": [.9 if i == 0 else -.5 for i in order],
                "fp_soft_cosine": [.8 if i == 0 else .1 for i in order]}, model_binding=binding)
            is_np = q == 0
            for view in ("NP_CLASS_1", "NP_CLASS_2", "NP_CLASS_3", "EXPANDED") if is_np else ("EXPANDED",):
                rows.append(training_query(features, truth_key=key, query_id=f"q-{fold}-{q}",
                    molecule_key=key, fold=fold, outer_fold=outer, view=view,
                    base_model_provenance=proof, np_eligible=is_np,
                    np_eligibility_evidence="explicit unit-test NP annotation" if is_np else None,
                    source_domain="enveda-np-examples" if is_np else "enveda-180"))
    return rows


PARAMS = {"num_threads": 1, "num_leaves": 3, "min_data_in_leaf": 1, "learning_rate": .2}
CAT_PARAMS = {"thread_count": 1, "depth": 2, "learning_rate": .2}


def test_real_lgbm_and_catboost_learn_and_roundtrip(tmp_path):
    records = context(4)
    for kind, params in (("lgbm", PARAMS), ("catboost", CAT_PARAMS)):
        model = fit_outer_ranker(records, 4, kind=kind, rounds=12, params=params)
        held = [r for r in records if r["fold"] == 4]
        for query in held:
            scores = model.predict(query["features"])
            assert np.argmax(scores) == np.argmax(query["labels"])
        model.save(tmp_path / kind)
        restored = load_ranker(tmp_path / kind)
        assert np.array_equal(model.predict(held[0]["features"]), restored.predict(held[0]["features"]))
        assert model.metadata["training"]["training_folds"] == [0, 1, 2, 3]
        assert not model.metadata["unbiased_estimate_claimed"]
    importance = top_feature_importance(fit_outer_ranker(records, 4, params=PARAMS, rounds=5))
    assert set(importance[0]) == {"feature", "gain", "split"}
    assert importance[0]["gain"] > 0 and importance[0]["split"] > 0


def test_target_fold_labels_unreadable_do_not_change_fit():
    records = context(2)
    model = fit_outer_ranker(records, 2, params=PARAMS, rounds=5)
    changed = deepcopy(records)
    for row in changed:
        if row["fold"] == 2:
            row["labels"] = "not inspected by fit"
    second = fit_outer_ranker(changed, 2, params=PARAMS, rounds=5)
    assert model.estimator.model_to_string() == second.estimator.model_to_string()
    assert model.metadata["training"]["training_data_sha256"] == second.metadata["training"]["training_data_sha256"]


@pytest.mark.parametrize("mutation,match", [
    (lambda p: p.update(excluded_training_folds=[]), "exclude the reporting"),
    (lambda p: p.update(ensemble_folds=[0, 1, 2, 3, 4]), "no five-fold ensemble"),
    (lambda p: p.update(full_initialization_chain_excludes_reporting_fold=False), "initialization-chain"),
    (lambda p: p.update(model_fold=3), "corresponding held-out"),
])
def test_indirect_direct_and_warm_initialization_leakage_rejected(mutation, match):
    records = deepcopy(context(0))
    mutation(records[0]["base_model_provenance"]["retriever"])
    with pytest.raises(ValueError, match=match):
        fit_outer_ranker(records, 0, params=PARAMS, rounds=2)


def test_np_three_views_and_non_np_downweight():
    records = context(0)
    _, _, sizes, weights, _, report = flatten_training(records, 0)
    assert len(sizes) == 16
    assert set(weights) == {1./3., .05}
    assert report["np_query_views"] == 12
    assert report["non_np_query_views"] == 4
    assert not {"in_train", "source_count"} & set(feature_subset("full"))
    assert "external_source_count" not in feature_subset("without_pubchem")
    broken = [r for r in records if not (r["fold"] == 1 and r["view"] == "NP_CLASS_3")]
    with pytest.raises(ValueError, match="all three NP views"):
        flatten_training(broken, 0)


def test_production_tree_accepts_only_actual_own_fold_oof_features(tmp_path):
    own_oof = [row for fold in range(5) for row in context(fold) if row["fold"] == fold]
    model = fit_production_ranker(own_oof, params=PARAMS, rounds=5)
    assert model.metadata["reporting_fold"] is None
    assert isinstance(model.metadata["training"]["training_data_sha256"], str)
    assert len(model.metadata["training"]["training_data_sha256"]) == 64
    assert "five-fold" in model.metadata["production_feature_distribution_caveat"]
    model.save(tmp_path / "production")
    assert load_ranker(tmp_path / "production").metadata["training"]["molecules"] == 10
    broken = deepcopy(own_oof); broken[0]["outer_fold"] = 3
    with pytest.raises(ValueError, match="own-fold OOF"):
        fit_production_ranker(broken, params=PARAMS, rounds=2)


def test_outer_tree_rejects_other_fold_and_changed_index_scores():
    records = context(0)
    model = fit_outer_ranker(records, 0, params=PARAMS, rounds=2)
    with pytest.raises(ValueError, match="that fold"):
        model.predict(context(1)[0]["features"])
    changed = deepcopy(records[0]["features"])
    old = changed["model_score_binding"]
    new = make_score_binding(retriever_checkpoints_sha256=old["retriever_checkpoints_sha256"],
        formula_checkpoints_sha256=old["formula_checkpoints_sha256"],
        embedding_manifests_sha256={0: sha("different index")}, reporting_fold=0)
    changed["model_score_binding"] = new
    changed["checkpoint_provenance"]["stage5_score_binding"] = new
    with pytest.raises(ValueError, match="different weights/index"):
        model.predict(changed)


def guard_fixture():
    features = deepcopy(context(0)[0]["features"])
    # Use a third analog runner-up to test that exact hits aren't a privileged
    # margin denominator. No raw gold is used by lib_guard.
    first = deepcopy(features["candidates"][0]); first["key"] = "exact-a"
    second = deepcopy(first); second["key"] = "exact-b"
    analog = deepcopy(first); analog["key"] = "analog"
    for row, entropy, score in ((first, .95, .95), (second, .84, .72), (analog, 0., .50)):
        row["features"].update(stage2_best_entropy_sim=entropy, stage2_raw_score=score, stage2_evidence_present=1.)
    features["candidates"] = [first, second, analog]
    binding = {"view": "NP_CLASS_1", "reference_mask_sha256": sha("reference-mask"), "candidate_mask_sha256": sha("candidate-mask")}
    features["stage5_view_binding"] = binding
    guard = {**binding, "stage2_recomputed_for_mask": True, "reference_hits": [
        {"candidate_key": row["key"], "reference_key": row["key"], "reference_row_id": i,
            "match_kind": "exact", "entropy": row["features"]["stage2_best_entropy_sim"],
            "stage2_score": row["features"]["stage2_raw_score"]} for i, row in enumerate((first, second))]}
    guard["stage2_all_candidate_scores"] = {row["key"]: row["features"]["stage2_raw_score"] for row in features["candidates"]}
    rebind_guard_table(features, guard)
    return features, guard


def rebind_guard_table(features, guard):
    value = stage2_score_table_sha256(guard["stage2_all_candidate_scores"])
    guard["stage2_all_candidate_scores_sha256"] = value
    features["stage5_stage2_score_table_sha256"] = value


def test_guard_exact_threshold_and_reorders_rank1_without_changing_other_scores():
    features, guard = guard_fixture()
    audit = lib_guard(features, guard)
    assert audit["applied"] and audit["candidate_key"] == "exact-a"
    order, _ = ordered_indices(features, [0., 2., 1.], guard_context=guard, use_guard=True)
    assert order == [0, 1, 2]
    assert not lib_guard(features, None)["applied"]


def test_guard_does_not_reuse_blacklisted_reference_or_candidate_or_row():
    for field, value in (("denied_reference_keys", ["exact-a"]), ("denied_candidate_keys", ["exact-a"]),
            ("denied_reference_row_ids", [0])):
        features, guard = guard_fixture(); guard[field] = value
        audit = lib_guard(features, guard)
        assert audit["candidate_key"] != "exact-a"
    features, guard = guard_fixture()
    guard["reference_mask_sha256"] = sha("some-other-view")
    with pytest.raises(ValueError, match="same current view"):
        lib_guard(features, guard)


def test_guard_margin_accounts_for_strong_analog_and_never_uses_stale_feature_margin():
    features, guard = guard_fixture()
    features["candidates"][2]["features"]["stage2_raw_score"] = .94
    guard["stage2_all_candidate_scores"]["analog"] = .94
    rebind_guard_table(features, guard)
    for row in features["candidates"]:
        row["features"]["stage2_top1_margin"] = 1.  # stale copied scalar ignored
    audit = lib_guard(features, guard)
    assert not audit["applied"] and audit["top1_margin"] == pytest.approx(.01)


def test_guard_full_raw_runnerup_survives_neural_shortlist_truncation():
    features, guard = guard_fixture()
    guard["stage2_all_candidate_scores"]["analog"] = .94
    rebind_guard_table(features, guard)
    features["candidates"] = features["candidates"][:2]  # analog is outside neural Top150
    audit = lib_guard(features, guard)
    assert not audit["applied"] and audit["top1_margin"] == pytest.approx(.01)
    guard["stage2_all_candidate_scores"]["analog"] = .99  # full winner outside shortlist
    rebind_guard_table(features, guard)
    assert not lib_guard(features, guard)["applied"]


def test_guard_requires_complete_current_view_score_table_and_matching_digest():
    features, guard = guard_fixture()
    del guard["stage2_all_candidate_scores"]
    assert not lib_guard(features, guard)["applied"]
    features, guard = guard_fixture()
    guard["stage2_all_candidate_scores"]["analog"] = .94
    with pytest.raises(ValueError, match="score-table SHA"):
        lib_guard(features, guard)


def test_audit_only_legacy_projection_cannot_train_or_score():
    records = deepcopy(context(0))
    next(row for row in records if row["fold"] == 1)["features"]["score_use"] = "audit_only"
    with pytest.raises(ValueError, match="audit|Stage5"):
        fit_outer_ranker(records, 0, params=PARAMS, rounds=2)
