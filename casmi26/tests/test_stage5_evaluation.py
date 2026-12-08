"""Collector provenance/serialization tests, not fabricated GPU benchmarks."""
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json

import pytest

from src.pipeline.stage5_evaluation import (select_smoke_cases, verify_initialization_chain,
    write_feature_records)
from src.pipeline.stage5_features import FEATURE_NAMES, feature_matrix
from src.reranker.stage5_ranker import validate_query
from test_stage5_ranker import context, sha


def test_feature_records_json_roundtrip_keeps_actual_feature_column_order(tmp_path):
    rows = context(0)
    path = tmp_path / "outer_0.json"
    write_feature_records(path, rows)
    loaded = json.loads(path.read_text())
    for record in loaded:
        validate_query(record)
        assert list(record["features"]["candidates"][0]["features"]) == list(FEATURE_NAMES)
    assert hashlib.sha256(path.read_bytes()).hexdigest()


def test_each_bound_weight_ancestor_is_read_and_excludes_reporting_fold():
    parent, grandparent = sha("parent"), sha("grandparent")
    payload = {"initialization": {"parent_checkpoint_sha256": parent}}
    ancestors = {parent: {"initialization": {"checkpoint_sha256": grandparent}}, grandparent: {}}
    reads = []
    def load(declaration):
        reads.append(declaration)
        return ancestors[declaration]
    receipts = verify_initialization_chain(payload, fold=2, resolver=lambda expected: expected,
        validate=lambda expected: {"checkpoint_sha256": expected, "excluded_training_folds": [2]}, load=load)
    assert reads == [parent, grandparent]
    assert [r["checkpoint_sha256"] for r in receipts] == reads


def test_a_parent_boolean_cannot_replace_actual_ancestor_hash_or_fold_validation():
    expected = sha("parent")
    payload = {"initialization": {"parent_checkpoint_sha256": expected,
        "same_fold_and_data_verified": True, "frozen_parent_source_verified": True}}
    for proof in ({"checkpoint_sha256": sha("wrong bytes"), "excluded_training_folds": [0]},
            {"checkpoint_sha256": expected, "excluded_training_folds": [1]}):
        with pytest.raises(ValueError, match="bound SHA or reporting-fold"):
            verify_initialization_chain(payload, fold=0, resolver=lambda expected: expected,
                validate=lambda declaration: proof, load=lambda declaration: {})


def test_initialization_cycle_rejected():
    value = sha("same")
    payload = {"initialization": {"checkpoint_sha256": value}}
    with pytest.raises(ValueError, match="Cycle"):
        verify_initialization_chain(payload, fold=0, resolver=lambda expected: expected,
            validate=lambda expected: {"checkpoint_sha256": expected, "excluded_training_folds": [0]},
            load=lambda declaration: payload)


def test_shared_initialization_dag_ancestor_is_validated_once():
    first, second, common = sha("first"), sha("second"), sha("common")
    payload = {"initialization": {"parent_checkpoint_sha256": first, "checkpoint_sha256": second}}
    ancestors = {first: {"initialization": {"checkpoint_sha256": common}},
        second: {"initialization": {"checkpoint_sha256": common}}, common: {}}
    reads = []
    def load(expected):
        reads.append(expected)
        return ancestors[expected]
    receipts = verify_initialization_chain(payload, fold=0, resolver=lambda expected: expected,
        validate=lambda expected: {"checkpoint_sha256": expected, "excluded_training_folds": [0]}, load=load)
    assert set(reads) == {first, second, common} and len(reads) == 3
    assert len(receipts) == 3


@dataclass
class Case:
    query_id: str
    fold: int
    natural_product: bool


def test_24_real_query_selection_retains_folds_and_np_examples():
    population = [Case(f"{fold}:{q}", fold, q == 0) for fold in range(5) for q in range(10)]
    selected = select_smoke_cases(population, 24)
    assert len(selected) == len({c.query_id for c in selected}) == 24
    assert {c.fold for c in selected} == set(range(5))
    assert sum(c.natural_product for c in selected) == 5
    assert all(c in population for c in selected)
