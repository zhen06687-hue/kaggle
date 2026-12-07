"""Real small chemistry/cache checks, never large-run performance claims."""
import hashlib
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sqlite3

import numpy as np
import pytest

from src.inference.stage4_mechanical_cache import (
    MechanicalGraphCache, QueryCandidateScoreCache, graph_source_binding)


def _prepare_in_child(arguments):
    root, smiles = arguments
    from src.inference.stage4_mechanical_cache import MechanicalGraphCache
    cache = MechanicalGraphCache(root)
    descriptors = cache.prepare_many(smiles)
    report = cache.report()
    cache.close()
    return descriptors, report


def test_exact_graph_bytes_and_tensor_output_match_original(tmp_path):
    import torch
    from src.models.jestr_mist_retriever import (
        _immutable_molecular_features, GRAPH_FEATURE_SCHEMA_VERSION, MolecularGraphEncoder)
    from src.retrieval.catalog_embeddings import assemble_graph_bytes
    smiles = ["CCO", "c1ccccc1", "CC(=O)C", "CCO"]
    cache = MechanicalGraphCache(tmp_path / "graphs")
    descriptors = cache.prepare_many(smiles)
    loaded = cache.get_many(smiles, descriptors)
    expected = [_immutable_molecular_features(text, False, True, GRAPH_FEATURE_SCHEMA_VERSION) for text in smiles]
    assert loaded == expected
    assert cache.report()["prepared"] == 3
    assert cache.report()["preparation_cache_hits"] == 1
    assert not any("smiles" in descriptor for descriptor in descriptors)
    first, second = assemble_graph_bytes(loaded), assemble_graph_bytes(expected)
    assert all(torch.equal(first[key], second[key]) for key in first)
    torch.manual_seed(19)
    model = MolecularGraphEncoder(hidden=8, layers=1).eval()
    with torch.inference_mode():
        assert torch.equal(model(**first), model(**second))
    released = cache.clear_builder_memory()
    assert released['graph_builder_lru_entries_before'] >= 3
    assert released['graph_builder_lru_entries_after'] == 0
    assert released['persistent_graph_records_changed'] is False
    assert cache.get_many(smiles, descriptors) == expected
    cache.close()
    reader = MechanicalGraphCache(tmp_path / "graphs", readonly=True)
    assert reader.get_many(smiles, descriptors) == expected
    with pytest.raises(ValueError, match="Read-only"):
        reader.prepare_many(["CCC"])
    with pytest.raises(KeyError, match="CPU-prepared"):
        reader.get_many(["CCC"])
    reader.close()


def test_graph_source_descriptor_and_payload_corruption_fail_closed(tmp_path):
    root = tmp_path / "graphs"
    cache = MechanicalGraphCache(root)
    descriptors = cache.prepare_many(["CCO"])
    bad = [{**descriptors[0], "payload_sha256": "a" * 64}]
    with pytest.raises(ValueError, match="descriptor"):
        cache.get_many(["CCO"], bad)
    wanted = graph_source_binding()
    with pytest.raises(ValueError, match="source binding"):
        MechanicalGraphCache(root, source_binding={**wanted, "format": "other"})
    cache.cache.connection.execute("UPDATE graphs SET payload=?", (b"corrupt",))
    with pytest.raises(ValueError, match="key/hash"):
        cache.get_many(["CCO"])
    cache.close()


def test_readonly_missing_and_symlink_never_create_or_follow(tmp_path):
    absent = tmp_path / "absent"
    with pytest.raises(ValueError, match="directory"):
        MechanicalGraphCache(absent, readonly=True)
    assert not absent.exists()
    real = tmp_path / "real"; real.mkdir()
    link = tmp_path / "link"; link.symlink_to(real, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        MechanicalGraphCache(link)


@pytest.mark.parametrize('suffix', ['', '-wal', '-shm', '-journal'])
def test_graph_database_or_journal_symlink_is_rejected(tmp_path, suffix):
    root = tmp_path / 'graphs'
    cache = MechanicalGraphCache(root); cache.close()
    outside = tmp_path / 'outside'; outside.write_bytes(b'untouched')
    target = root / ('graph_bytes.sqlite3' + suffix)
    target.unlink(missing_ok=True); target.symlink_to(outside)
    with pytest.raises(ValueError, match='symlink'):
        MechanicalGraphCache(root)
    assert outside.read_bytes() == b'untouched'


def test_per_key_lock_parent_symlink_is_rejected(tmp_path):
    root = tmp_path / 'graphs'; cache = MechanicalGraphCache(root)
    outside = tmp_path / 'outside'; outside.mkdir()
    (root / '.graph-locks').symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match='symlink'):
        cache.prepare_many(['CCO'])
    assert list(outside.iterdir()) == []
    cache.close()


def test_spawn_workers_singleflight_only_unique_chemistry(tmp_path):
    root = str(tmp_path / "graphs")
    # Two processes prepare overlapping requests.  This tests actual spawn and
    # SQLite/file-lock behavior, not a mock concurrency implementation.
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(_prepare_in_child, [(root, ["CCO", "CCC"]), (root, ["CCO", "CCC"])]))
    assert sum(report["prepared"] for _, report in results) == 2
    assert results[0][0] == results[1][0]
    reader = MechanicalGraphCache(root, readonly=True)
    assert len(reader.get_many(["CCC", "CCO"])) == 2
    reader.close()


def test_score_representation_and_namespace_invalidation(tmp_path):
    cache = QueryCandidateScoreCache(tmp_path / "scores", {"fold": 0, "checkpoint": "a" * 64})
    observed = hashlib.sha256(b"real observed inputs").hexdigest()
    catalog = {"representation": "catalog_row", "key": "A" * 14, "catalog_row_id": 3}
    dynamic = {"representation": "dynamic_graph", "key": "A" * 14, "catalog_row_id": None, "smiles": "CCO"}
    value = np.array([.2, 9., -.4, .1, .3], dtype=np.float32)
    assert cache.get(observed, catalog) is None
    cache.put_many([(observed, catalog, value)])
    assert np.array_equal(cache.get(observed, catalog), value)
    assert cache.get(observed, dynamic) is None
    assert cache.get(hashlib.sha256(b"same id changed peaks").hexdigest(), catalog) is None
    first = cache.namespace
    cache.bind({"fold": 1, "checkpoint": "b" * 64})
    assert cache.namespace != first and cache.get(observed, catalog) is None
    cache.bind({"fold": 0, "checkpoint": "a" * 64})
    assert np.array_equal(cache.get(observed, catalog), value)
    with pytest.raises(ValueError, match="overwrite"):
        cache.put_many([(observed, catalog, value + 1)])
    cache.connection.execute("UPDATE scores SET payload=?", (b"x" * 20,))
    with pytest.raises(ValueError, match="SHA"):
        cache.get(observed, catalog)
    cache.close()


@pytest.mark.parametrize("change", ["graph_source", "calibration", "catalogue", "models", "channels"])
def test_each_explicit_score_binding_change_is_a_miss(tmp_path, change):
    binding = {name: "same" for name in ("graph_source", "calibration", "catalogue", "models", "channels")}
    cache = QueryCandidateScoreCache(tmp_path / "scores", binding)
    digest = "a" * 64; candidate = {"representation": "dynamic_graph", "smiles": "CCO"}
    cache.put_many([(digest, candidate, np.arange(5, dtype=np.float32))])
    cache.bind({**binding, change: "different"})
    assert cache.get(digest, candidate) is None
    cache.close()


def test_cuda_origin_schema_binds_model_namespace_and_is_hashed(tmp_path):
    """Synthetic metadata only; this does not assert any CUDA execution."""
    binding = {"device_type": "cuda", "gpu_name": "synthetic-test-only",
               "fold_checkpoints": {"0": "a" * 64}}
    cache = QueryCandidateScoreCache(tmp_path / 'scores', binding)
    candidate = {"representation": "dynamic_graph", "smiles": "CCO"}
    origin = {"format": "casmi26-actual-cuda-score-origin-v1", "actual_cuda_scoring": True,
              "runtime_namespace_sha256": cache.namespace, "gpu_name": binding["gpu_name"],
              "fold_checkpoints": binding["fold_checkpoints"]}
    with pytest.raises(ValueError, match="exact bound"):
        cache.put_many([('a' * 64, candidate, np.arange(5, dtype=np.float32))],
                       origin={**origin, 'runtime_namespace_sha256': 'b' * 64})
    cache.put_many([('a' * 64, candidate, np.arange(5, dtype=np.float32))], origin=origin)
    value, verified = cache.get_with_origin('a' * 64, candidate)
    assert verified and np.array_equal(value, np.arange(5, dtype=np.float32))
    cache.connection.execute("UPDATE scores SET origin_json=?", ('{}',))
    with pytest.raises(ValueError, match="SHA"):
        cache.get_with_origin('a' * 64, candidate)
    cache.close()
