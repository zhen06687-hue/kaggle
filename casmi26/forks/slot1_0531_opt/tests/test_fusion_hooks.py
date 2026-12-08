import importlib.util
from pathlib import Path
import sys

import pytest

PATH = Path(__file__).parents[1] / "fusion_hooks.py"
SPEC = importlib.util.spec_from_file_location("stage6b_fusion_hooks_tested", PATH)
hooks = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = hooks
SPEC.loader.exec_module(hooks)


def test_default_preserves_all_baseline_channels_and_weights():
    scores = [{"a": 2, "b": 1}, {"a": 3, "b": 4}]
    result, weights, applied = hooks.add_orthogonal_channel(
        ["a", "b"], scores, [.6, .4], {"a": 1, "b": 8},
        has_forward_model=False, policy=hooks.FusionPolicy())
    assert result == scores and weights == [.6, .4] and not applied


def test_negative_and_positive_weights_preserve_relative_baseline_balance():
    policy = hooks.FusionPolicy(enabled=True, negative_weight=.15, positive_weight=.08)
    for forward, new_weight in [(False, .15), (True, .08)]:
        result, weights, applied = hooks.add_orthogonal_channel(
            ["a", "b"], [{"a": 1}, {"b": 2}], [.6, .4], {"a": 1, "b": 8},
            has_forward_model=forward, policy=policy)
        assert applied and len(result) == 3
        assert weights == pytest.approx([.6 * (1-new_weight), .4 * (1-new_weight), new_weight])
        assert sum(weights) == pytest.approx(1)


@pytest.mark.parametrize("ours", [{}, {"a": 3}, {"a": float("nan"), "b": 4}])
def test_missing_scores_never_create_an_extra_channel(ours):
    result, weights, applied = hooks.add_orthogonal_channel(
        ["a", "b"], [{"a": 1}], [1.], ours, has_forward_model=False,
        policy=hooks.FusionPolicy(enabled=True, negative_weight=.15))
    assert not applied and len(result) == 1 and weights == [1.]


def test_uninformative_constant_channel_does_not_dilute_original_weights():
    result, weights, applied = hooks.add_orthogonal_channel(
        ['a','b'], [{'a':1,'b':3}], [1.], {'a':7,'b':7}, has_forward_model=False,
        policy=hooks.FusionPolicy(enabled=True, negative_weight=.15))
    assert result == [{'a':1,'b':3}] and weights == [1.] and not applied


def test_c2_veto_prevents_disagreed_challenger_and_prioritizes_agreement():
    policy = hooks.FusionPolicy(enabled=True, c2_veto_margin=1, c2_priority_weight=.1)
    disagree = hooks.c2_heterogeneous_guard(["lead", "chal"], "lead", "chal",
        {"lead": 8, "chal": 1}, policy=policy)
    agree = hooks.c2_heterogeneous_guard(["lead", "chal"], "lead", "chal",
        {"lead": 1, "chal": 8}, policy=policy)
    assert disagree["veto"] and disagree["priority_bonus"] == 0
    assert not agree["veto"] and agree["priority_bonus"] == pytest.approx(.2)


def test_constant_scores_never_veto_or_prioritize():
    result = hooks.c2_heterogeneous_guard(["lead", "chal"], "lead", "chal",
        {"lead": 7, "chal": 7}, policy=hooks.FusionPolicy(enabled=True, c2_veto_margin=1, c2_priority_weight=1))
    assert not result["veto"] and result["priority_bonus"] == 0


def test_finite_z_handles_extreme_finite_scores_without_overflow():
    assert hooks.finite_zscores(['a', 'b'], {'a': -1e308, 'b': 1e308}) == {'a': -1., 'b': 1.}


def test_unknown_base_model_exposure_cannot_authorize_enabled_fusion():
    receipt = {key: True for key in ("actual_model_scores", "actual_truth_labels", "identity_disjoint",
        "ours_fold_exclusion_verified", "reference_and_candidate_masks_verified",
        "paired_baseline_comparison", "policy_selected_without_test_or_public_lb", "stable_positive_validation_gain")}
    receipt.update(base_checkpoint_exclusion_verified=False, public_placeholder=False,
                   synthetic=False, unique_validation_molecules=250)
    with pytest.raises(ValueError, match="held-out"):
        hooks.require_actual_validation(receipt, policy=hooks.FusionPolicy(enabled=True))
    hooks.require_actual_validation({}, policy=hooks.FusionPolicy())


def test_exploratory_mode_discloses_unknown_exposure_instead_of_faking_exclusion():
    receipt = {key: True for key in ("actual_model_scores", "actual_truth_labels", "identity_disjoint",
        "ours_fold_exclusion_verified", "reference_and_candidate_masks_verified",
        "paired_baseline_comparison", "policy_selected_without_test_or_public_lb")}
    receipt.update(base_checkpoint_exclusion_verified=False, public_placeholder=False,
        synthetic=False, unique_validation_molecules=250, interpretation='exploratory',
        upstream_checkpoint_training_exposure='unknown', no_destructive_regression=True,
        nonzero_reasonable_changes=True)
    hooks.require_actual_validation(receipt,
        policy=hooks.FusionPolicy(enabled=True, validation_mode='exploratory'))
    receipt['upstream_checkpoint_training_exposure'] = {
        'known_in_sample_models': ['X1Full'], 'unverified_models': ['V10','V9','CrossPhys','V11']}
    hooks.require_actual_validation(receipt,
        policy=hooks.FusionPolicy(enabled=True, validation_mode='exploratory'))
    with pytest.raises(ValueError, match='Strict'):
        hooks.require_actual_validation(receipt, policy=hooks.FusionPolicy(enabled=True))
    receipt['no_destructive_regression'] = False
    with pytest.raises(ValueError, match='Exploratory'):
        hooks.require_actual_validation(receipt,
            policy=hooks.FusionPolicy(enabled=True, validation_mode='exploratory'))


def test_mass_proposal_requires_unambiguous_strong_consensus():
    assert hooks.mass_consensus_weights([500, 500.001, 500.002, 510]) == [1, 1, 1, .1]
    assert hooks.mass_consensus_weights([500, 500.001, 510, 510.001]) == [1, 1, 1, 1]
    assert hooks.mass_consensus_weights([500, 500.001, 510]) == [1, 1, 1]
    assert hooks.mass_consensus_weights([500, 500.001, 500.002, float("nan")]) == [1, 1, 1, 1]


@pytest.mark.parametrize("kwargs", [dict(negative_weight=-1), dict(positive_weight=float("nan")),
    dict(c2_veto_margin=-1), dict(c2_priority_weight=float("inf"))])
def test_invalid_policy_rejected(kwargs):
    with pytest.raises(ValueError):
        hooks.FusionPolicy(**kwargs)
