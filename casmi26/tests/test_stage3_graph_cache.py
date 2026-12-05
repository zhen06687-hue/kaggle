"""Byte parity and integrity of mechanical graph storage across processes."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import subprocess
import sys

import polars as pl
import pytest
import torch

from src.data.stage3_graph_cache import DATABASE_NAME, GraphByteCache, build_graph_cache
from src.models import jestr_mist_retriever as graphs


@pytest.fixture(autouse=True)
def isolated_graph_cache():
    graphs.configure_molecular_graph_disk_cache(None)
    graphs.clear_molecular_graph_cache()
    yield
    graphs.configure_molecular_graph_disk_cache(None)
    graphs.clear_molecular_graph_cache()


def _bytes(smiles, single=False, unknown=True):
    return graphs._immutable_molecular_features.__wrapped__(
        smiles, single, unknown, graphs.GRAPH_FEATURE_SCHEMA_VERSION)


def _metadata(path):
    # Extra columns deliberately contain labels/fold roles; builder projects
    # normalized_smiles alone and cannot use them for mechanical features.
    values = ["CCO", "CCO", "c1ccccc1", "C[C@H](O)C(=O)O", "[Na+]"]
    pl.DataFrame({"normalized_smiles": values, "truth_smiles": ["hidden"] * len(values),
                  "fold": [0, 1, 2, 3, 4]}).write_parquet(path)
    return path


def test_build_streams_deduplicates_and_reuses_exact_helper_bytes(tmp_path):
    metadata = _metadata(tmp_path / "metadata.parquet")
    directory = tmp_path / "graph_cache"
    report = build_graph_cache(metadata, directory, workers=1, batch_size=2, input_batch_size=2)
    assert report["unique_inputs"] == 4
    assert report["counts"]["valid"] == 3
    assert report["counts"]["invalid"] == 1
    assert report["fold_roles_used"] is False and report["learned_features"] is False
    with GraphByteCache(directory, read_only=True) as cache:
        for text in ["CCO", "c1ccccc1", "C[C@H](O)C(=O)O"]:
            assert cache.get(text, False, True, graphs.GRAPH_FEATURE_SCHEMA_VERSION) == _bytes(text)
    second = build_graph_cache(metadata, directory, workers=1, batch_size=2, input_batch_size=2)
    assert second["counts"]["already_cached"] == 3
    assert second["counts"]["invalid"] == 1


def test_parallel_prebuild_uses_bounded_cpu_workers(tmp_path):
    metadata = _metadata(tmp_path / "metadata.parquet")
    report = build_graph_cache(metadata, tmp_path / "cache", workers=2, batch_size=1, input_batch_size=2)
    assert report["unique_inputs"] == 4
    assert report["counts"]["valid"] == 3
    assert report["counts"]["invalid"] == 1
    assert report["workers"] == 2


def test_disk_cached_tensor_batch_is_identical_and_caller_mutation_cannot_poison_it(tmp_path):
    texts = ["C[C@H](O)C(=O)O", "CC(=O)CC(=O)C", "[Na+].[Cl-]"]
    baseline = graphs.molecular_graph_batch(texts)
    with GraphByteCache(tmp_path / "cache") as cache:
        for text in texts:
            cache.put(text, False, True, graphs.GRAPH_FEATURE_SCHEMA_VERSION, _bytes(text))
    graphs.clear_molecular_graph_cache()
    graphs.configure_molecular_graph_disk_cache(tmp_path / "cache")
    cached = graphs.molecular_graph_batch(texts)
    assert graphs.molecular_graph_disk_cache_info()["hits"] == len(texts)
    assert graphs.molecular_graph_cache_info().misses == 0
    for name in baseline:
        assert torch.equal(baseline[name], cached[name])
    cached["node_features"].fill_(9999)
    cached["fingerprints"].fill_(0)
    repeat = graphs.molecular_graph_batch(texts)
    for name in baseline:
        assert torch.equal(baseline[name], repeat[name])


def test_exact_input_policy_and_schema_are_distinct_cache_keys(tmp_path):
    with GraphByteCache(tmp_path / "cache") as cache:
        cache.put("CCO", False, True, graphs.GRAPH_FEATURE_SCHEMA_VERSION, _bytes("CCO"))
        assert cache.get("CCO", False, True, graphs.GRAPH_FEATURE_SCHEMA_VERSION) is not None
        assert cache.get("OCC", False, True, graphs.GRAPH_FEATURE_SCHEMA_VERSION) is None
        assert cache.get("CCO", True, True, graphs.GRAPH_FEATURE_SCHEMA_VERSION) is None
        assert cache.get("CCO", False, False, graphs.GRAPH_FEATURE_SCHEMA_VERSION) is None
        with pytest.raises(ValueError, match="schema mismatch"):
            cache.get("CCO", False, True, "wrong-schema")


def test_cache_miss_falls_back_to_unchanged_helper_without_writing_read_only_cache(tmp_path):
    with GraphByteCache(tmp_path / "cache"):
        pass
    baseline = graphs.molecular_graph_batch(["CCO"])
    graphs.configure_molecular_graph_disk_cache(tmp_path / "cache", read_only=True)
    actual = graphs.molecular_graph_batch(["CCO"])
    assert all(torch.equal(actual[name], baseline[name]) for name in baseline)
    assert graphs.molecular_graph_disk_cache_info()["misses"] == 1
    with GraphByteCache(tmp_path / "cache", read_only=True) as cache:
        assert cache.get("CCO", False, True, graphs.GRAPH_FEATURE_SCHEMA_VERSION) is None


def test_missing_disk_cache_never_silently_creates_unbound_read_only_data(tmp_path):
    with pytest.raises(ValueError, match="build_stage3_graph_cache.py"):
        graphs.configure_molecular_graph_disk_cache(tmp_path / "missing")


def test_record_digest_corruption_is_rejected_without_recomputation(tmp_path):
    directory = tmp_path / "cache"
    with GraphByteCache(directory) as cache:
        cache.put("CCO", False, True, graphs.GRAPH_FEATURE_SCHEMA_VERSION, _bytes("CCO"))
        cache.connection.execute("UPDATE graphs SET sha256=?", ("0" * 64,))
    graphs.configure_molecular_graph_disk_cache(directory)
    with pytest.raises(ValueError, match="key/hash mismatch"):
        graphs.molecular_graph_batch(["CCO"])


def test_shape_corruption_with_a_matching_digest_is_rejected(tmp_path):
    with GraphByteCache(tmp_path / "cache") as cache:
        cache.put("CCO", False, True, graphs.GRAPH_FEATURE_SCHEMA_VERSION, _bytes("CCO"))
        payload = cache.connection.execute("SELECT payload FROM graphs").fetchone()[0][:-1]
        cache.connection.execute("UPDATE graphs SET payload=?,sha256=?", (payload, hashlib.sha256(payload).hexdigest()))
        with pytest.raises(ValueError, match="declared shape"):
            cache.get("CCO", False, True, graphs.GRAPH_FEATURE_SCHEMA_VERSION)


@pytest.mark.parametrize("binding", ["helper_source_sha256", "rdkit_version", "graph_feature_schema", "cache_implementation_sha256"])
def test_modified_source_binding_is_rejected_at_open(tmp_path, binding):
    directory = tmp_path / "cache"
    with GraphByteCache(directory) as cache:
        modified = dict(cache.bindings)
        modified[binding] = "foreign runtime or implementation"
        cache.connection.execute("UPDATE metadata SET value=? WHERE name='bindings'", (json.dumps(modified),))
    with pytest.raises(ValueError, match="source binding mismatch"):
        GraphByteCache(directory, read_only=True)


def test_existing_cache_records_are_immutable_and_failed_batch_rolls_back(tmp_path):
    with GraphByteCache(tmp_path / "cache") as cache:
        features = _bytes("CCO")
        assert cache.put("CCO", False, True, graphs.GRAPH_FEATURE_SCHEMA_VERSION, features) == 1
        assert cache.put("CCO", False, True, graphs.GRAPH_FEATURE_SCHEMA_VERSION, features) == 0
        changed = (*features[:-1], bytes([features[-1][0] ^ 1]) + features[-1][1:])
        with pytest.raises(ValueError, match="immutable graph cache"):
            cache.put_many([("CCC", False, True, graphs.GRAPH_FEATURE_SCHEMA_VERSION, _bytes("CCC")),
                            ("CCO", False, True, graphs.GRAPH_FEATURE_SCHEMA_VERSION, changed)])
        assert cache.get("CCC", False, True, graphs.GRAPH_FEATURE_SCHEMA_VERSION) is None
        assert cache.get("CCO", False, True, graphs.GRAPH_FEATURE_SCHEMA_VERSION) == features


def test_read_only_connection_observes_committed_wal_records(tmp_path):
    directory = tmp_path / "cache"
    with GraphByteCache(directory) as writer, GraphByteCache(directory, read_only=True) as reader:
        assert reader.get("CCO", False, True, graphs.GRAPH_FEATURE_SCHEMA_VERSION) is None
        writer.put("CCO", False, True, graphs.GRAPH_FEATURE_SCHEMA_VERSION, _bytes("CCO"))
        assert reader.get("CCO", False, True, graphs.GRAPH_FEATURE_SCHEMA_VERSION) == _bytes("CCO")
        with pytest.raises(ValueError, match="read-only"):
            reader.put("CCO", False, True, graphs.GRAPH_FEATURE_SCHEMA_VERSION, _bytes("CCO"))


def test_independent_python_process_reuses_cached_bytes(tmp_path):
    directory = tmp_path / "cache"
    with GraphByteCache(directory) as cache:
        features = _bytes("CCO")
        cache.put("CCO", False, True, graphs.GRAPH_FEATURE_SCHEMA_VERSION, features)
    command = """import hashlib,sys
from src.data.stage3_graph_cache import GraphByteCache
from src.models.jestr_mist_retriever import GRAPH_FEATURE_SCHEMA_VERSION
with GraphByteCache(sys.argv[1],read_only=True) as cache:
    features=cache.get('CCO',False,True,GRAPH_FEATURE_SCHEMA_VERSION)
    print(hashlib.sha256(features[1]+features[3]+features[4]+features[5]).hexdigest())
"""
    expected = hashlib.sha256(features[1] + features[3] + features[4] + features[5]).hexdigest()
    result = subprocess.run([sys.executable, "-c", command, str(directory)],
                            capture_output=True, text=True, check=True, timeout=30)
    assert result.stdout.strip() == expected


def test_only_mechanical_storage_path_is_ignored_by_exact_resume_recipe():
    from src.pipeline.stage3 import TrainingConfig, validate_training_resume
    cfg = TrainingConfig(pretrain_steps=5, finetune_steps=2, graph_disk_cache="/new/shared/cache")
    old_recipe = asdict(cfg)
    old_recipe.pop("graph_disk_cache")
    payload = {"format": "casmi26-retriever-training-state-v1", "config": old_recipe,
               "training_provenance": {"fold": 0}, "graph_feature_schema": graphs.GRAPH_FEATURE_SCHEMA_VERSION,
               "training_progress": {"phase_index": 0, "next_step": 1, "optimizer_steps": 1},
               "completed_phases": []}
    validate_training_resume(payload, cfg, {"fold": 0}, graphs.GRAPH_FEATURE_SCHEMA_VERSION)
    payload["config"]["graph_disk_cache"] = "/old/cache"
    validate_training_resume(payload, cfg, {"fold": 0}, graphs.GRAPH_FEATURE_SCHEMA_VERSION)
    payload["config"]["learning_rate"] *= 2
    with pytest.raises(ValueError, match="exact formal training recipe"):
        validate_training_resume(payload, cfg, {"fold": 0}, graphs.GRAPH_FEATURE_SCHEMA_VERSION)
