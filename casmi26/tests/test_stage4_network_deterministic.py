"""Scheduling-independent v6 network work keeps the existing scientific caps."""
import math

import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from src.chemistry.adducts import neutral_mass_to_precursor_mz
from src.chemistry.official_identity import canonicalize_smiles_to_ik14
from src.denovo.test_network_overlay import (
    AnchorPrediction, build_test_network, propagate_network_candidates,
)


def observations():
    output = {}
    for name, smiles in (("a", "CCN"), ("b", "CCNC"), ("c", "CCN(C)C")):
        mass = rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(smiles))
        output[name] = [{"precursor_mz": neutral_mass_to_precursor_mz(mass, "[M+H]+"),
                         "adduct": "[M+H]+", "ms2_mzs": [10., 20., 30.],
                         "ms2_normalized_intensities": [1., 1., 1.]}]
    return output


class Clock:
    def __init__(self, step):
        self.value, self.step = 0., step

    def __call__(self):
        self.value += self.step
        return self.value


def test_network_edges_do_not_depend_on_cpu_scheduling_in_bounded_work_mode():
    fast = build_test_network(observations(), context_id="heldout-v6", context_kind="heldout",
                              max_seconds=None, clock=Clock(.001))
    slow = build_test_network(observations(), context_id="heldout-v6", context_kind="heldout",
                              max_seconds=None, clock=Clock(1000.))
    assert fast["edges"] and slow["edges"] == fast["edges"]
    assert slow["audit"]["pair_evaluations"] == fast["audit"]["pair_evaluations"]
    assert not slow["audit"]["deadline_reached"]
    assert slow["audit"]["cooperative_runtime_budget_seconds"] is None


def test_deterministic_network_still_enforces_pair_work_cap():
    network = build_test_network(observations(), context_id="production-v6",
                                 max_seconds=None, max_pair_evaluations=1,
                                 clock=Clock(1000.))
    assert network["audit"]["pair_evaluations"] == 1
    assert network["audit"]["pair_cap_reached"]


def test_deterministic_propagation_retains_masks_and_candidate_limits():
    network = build_test_network(observations(), context_id="production-v6", max_seconds=None)
    predictions = {"a": AnchorPrediction("CCN", .99, .3, "production-v6", "production_model")}
    options = dict(max_seconds=None, max_anchor_parents=1, max_candidates_per_query=1,
                   max_products_per_transform=1)
    fast = propagate_network_candidates(network, predictions, clock=Clock(.001), **options)
    slow = propagate_network_candidates(network, predictions, clock=Clock(1000.), **options)
    assert slow["candidates_by_query"] == fast["candidates_by_query"]
    assert slow["scores_by_query"] == fast["scores_by_query"]
    assert slow["candidates_by_query"]["b"]
    assert all(len(values) <= 1 for values in slow["candidates_by_query"].values())
    assert not slow["audit"]["deadline_reached"]
    parent = canonicalize_smiles_to_ik14("CCN")
    masked = propagate_network_candidates(network, predictions,
        excluded_seed_keys_by_query={"b": {parent}}, **options)
    assert not masked["candidates_by_query"].get("b")
    assert masked["audit"]["new_candidates_used_as_anchors"] == 0


@pytest.mark.parametrize("budget", [0., -1., math.nan, math.inf])
def test_invalid_wallclock_budgets_remain_rejected(budget):
    with pytest.raises(ValueError):
        build_test_network(observations(), context_id="production-v6", max_seconds=budget)
    network = build_test_network(observations(), context_id="production-v6", max_seconds=None)
    with pytest.raises(ValueError):
        propagate_network_candidates(network, {}, max_seconds=budget)
