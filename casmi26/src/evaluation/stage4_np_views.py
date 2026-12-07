"""Held-out natural-product counterfactual views, separate from model features.

The requested .17/.50/.33 mixture is an explicit user hypothesis, not a claim
about Kaggle's hidden class proportions. Truth is used only to construct masks
and score outputs; it is never supplied as a generated candidate or feature.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re

VIEWS = ("NP_CLASS_1", "NP_CLASS_2", "NP_CLASS_3")
DEFAULT_WEIGHTS = dict(zip(VIEWS, (.17, .50, .33)))


def _key(value):
    if not isinstance(value, str) or re.fullmatch(r"[A-Z]{14}", value) is None:
        raise ValueError("Masks require independently verified official InChIKey14 values")
    return value


@dataclass(frozen=True)
class NaturalProductQuery:
    query_id: str
    fold: int
    truth_key: str
    alias_keys: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.query_id, str) or not self.query_id.strip():
            raise ValueError("Natural-product scoring query ID must be nonempty")
        if type(self.fold) is not int or self.fold not in range(5):
            raise ValueError("Keep the existing five-fold molecular split")
        _key(self.truth_key)
        for value in self.alias_keys:
            _key(value)


@dataclass(frozen=True)
class NaturalProductMask:
    view: str
    denied_reference_keys: frozenset[str]
    denied_catalog_keys: frozenset[str]
    denied_seed_keys: frozenset[str]

    def permits_reference(self, key):
        return _key(key) not in self.denied_reference_keys

    def permits_catalog(self, key):
        return _key(key) not in self.denied_catalog_keys

    def permits_seed(self, key):
        return _key(key) not in self.denied_seed_keys

    def permits_derived_product(self, *, product_key, parent_key, reaction_steps):
        # A legal independent parent may naturally reconstruct a masked product.
        # Do not look up that product's denied catalogue row as a shortcut.
        return (_key(parent_key) not in self.denied_seed_keys
                and _key(product_key) != parent_key
                and type(reaction_steps) is int and 1 <= reaction_steps <= 2)


def build_np_masks(queries, *, expected_molecules=250, existing_catalog_denials=()):
    """Globally mask the same NP set in each view, including literal aliases.

    Global masks avoid letting another query's retained truth reference/seed
    accidentally restore a held-out NP. Existing Class-3 database denials are
    retained in every view. No original fold assignment is changed.
    """
    queries = list(queries)
    if (len(queries) != expected_molecules
            or len({q.query_id for q in queries}) != len(queries)
            or len({q.truth_key for q in queries}) != len(queries)):
        raise ValueError("NP views require the complete unique held-out molecular set")
    if expected_molecules >= 5 and {q.fold for q in queries} != set(range(5)):
        raise ValueError("Natural-product views must preserve all five reporting folds")
    truths = frozenset(k for q in queries for k in (q.truth_key, *q.alias_keys))
    base = frozenset(_key(k) for k in existing_catalog_denials)
    return {
        VIEWS[0]: NaturalProductMask(VIEWS[0], frozenset(), base, base),
        VIEWS[1]: NaturalProductMask(VIEWS[1], truths, base, base),
        VIEWS[2]: NaturalProductMask(VIEWS[2], truths, truths | base, truths | base),
    }


def summarize_np_views(records, *, expected_queries=None, expected_molecules=250, weights=None,
        require_all_folds=True):
    """Aggregate the same actual molecules in all three views, with misses kept.

    Each record has only query_id, fold, view and rank (None for a miss). Raw
    structural truth and query spectra do not enter this reporting function.
    ``require_all_folds=False`` is an explicitly labelled development summary;
    it preserves the actual folds and complete scored subset in all views.
    """
    if type(require_all_folds) is not bool:
        raise ValueError("Reporting-fold completeness must be an explicit boolean")
    weights = dict(DEFAULT_WEIGHTS if weights is None else weights)
    if (set(weights) != set(VIEWS)
            or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
                   for v in weights.values())
            or not math.isclose(sum(weights.values()), 1., abs_tol=1e-12)):
        raise ValueError("NP view weights must be finite nonnegative and sum to one")
    by_view = {name: {} for name in VIEWS}
    folds = {}
    for row in records:
        view, query, fold, rank = (row.get(k) for k in ("view", "query_id", "fold", "rank"))
        if view not in by_view or not isinstance(query, str) or not query.strip():
            raise ValueError("Unknown NP view or missing actual query identity")
        if type(fold) is not int or fold not in range(5):
            raise ValueError("Invalid reporting fold")
        if query in by_view[view] or (query in folds and folds[query] != fold):
            raise ValueError("Duplicate query/view or changed molecular fold")
        if rank is not None and (type(rank) is not int or rank < 1):
            raise ValueError("Ranks must be positive integers or explicit misses")
        folds[query] = fold
        by_view[view][query] = (fold, rank)
    keys = set(by_view[VIEWS[0]])
    if (len(keys) != expected_molecules
            or any(set(rows) != keys for rows in by_view.values())
            or (expected_queries is not None and keys != set(expected_queries))):
        raise ValueError("Every NP view must contain the same complete query set")
    if require_all_folds and expected_molecules >= 5 and set(folds.values()) != set(range(5)):
        raise ValueError("All five folds must be scored")

    def metrics(values):
        ranks = [rank for _, rank in values]
        n = len(ranks)
        return {"molecules": n,
            "mrr_at_25": sum(1 / r for r in ranks if r is not None and r <= 25) / n,
            "recall_at_1": sum(r == 1 for r in ranks) / n,
            "recall_at_25": sum(r is not None and r <= 25 for r in ranks) / n}

    views = {}
    for name, rows in by_view.items():
        values = list(rows.values())
        views[name] = {**metrics(values), "by_fold": {
            str(f): metrics([item for item in values if item[0] == f])
            for f in sorted(set(folds.values()))}}
    return {"protocol": "np250_global_three_counterfactual_masks_v1" if require_all_folds else "np_global_three_counterfactual_masks_development_v1",
        "molecules": expected_molecules, "scored_query_views": expected_molecules * 3,
        "development_subset":not require_all_folds,"reporting_folds":sorted(set(folds.values())),
        "all_five_reporting_folds_scored":set(folds.values()) == set(range(5)),
        "weights": weights, "weights_origin": "user_hypothesis_not_verified_hidden_distribution",
        "views": views,
        "realistic_np_mrr_at_25": sum(weights[v] * views[v]["mrr_at_25"] for v in VIEWS),
        "realistic_np_recall_at_1": sum(weights[v] * views[v]["recall_at_1"] for v in VIEWS),
        "realistic_np_recall_at_25": sum(weights[v] * views[v]["recall_at_25"] for v in VIEWS),
        "truth_candidate_injection": False, "original_molecular_folds_preserved": True}
