"""Real chemistry/numeric-graph parity fixtures, not formal learned-fold claims."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.retrieval import stage4_embeddings as E
from src.retrieval import stage5_numeric_graph_cache as C
from src.retrieval import stage5_training_embeddings as S

TEXTS = ["CC(=O)Oc1ccccc1C(=O)O", "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    "CC(O)=CC(=O)c1ccccc1", "OCC1OC(O)C(O)C(O)C1O"]


@pytest.fixture
def inputs(tmp_path):
    from src.chemistry.official_identity import canonicalize_smiles_to_ik14
    from src.models.jestr_mist_retriever import _immutable_molecular_features, GRAPH_FEATURE_SCHEMA_VERSION
    from src.data.stage3_graph_cache import source_bindings
    torch.set_num_threads(2)
    catalog = tmp_path / "catalog"
    catalog.mkdir()
    np.save(catalog / "keys.npy", np.array([canonicalize_smiles_to_ik14(t).encode() for t in TEXTS], dtype="S14"))
    np.save(catalog / "smiles_offsets.npy", np.cumsum([0] + [len(t.encode()) for t in TEXTS], dtype="<u8"))
    (catalog / "smiles.utf8").write_bytes(b"".join(t.encode() for t in TEXTS))
    manifest = {"format_version": 1, "rows": len(TEXTS), "files": {name: {
        "sha256": E._sha(catalog / name), "bytes": (catalog / name).stat().st_size}
        for name in ("keys.npy", "smiles_offsets.npy", "smiles.utf8")}}
    (catalog / "manifest.json").write_text(json.dumps(manifest))
    rows = E._Rows(catalog)
    mechanical = tmp_path / "mechanical"
    mechanical.mkdir()
    fingerprints = np.array([np.frombuffer(_immutable_molecular_features.__wrapped__(
        text, False, True, GRAPH_FEATURE_SCHEMA_VERSION)[-1], dtype=np.uint8) for text in TEXTS])
    fp = mechanical / "mechanical_fingerprints.npy"
    np.save(fp, fingerprints)
    proof = {"rows": len(rows), "row_keys_sha256": manifest["files"]["keys.npy"]["sha256"],
        "candidate_db_cv_manifest_sha256": rows.sha, "mechanical_graph": source_bindings(),
        "mechanical_fingerprints": {"path": fp.name, "sha256": E._sha(fp),
            "size_bytes": fp.stat().st_size, "shape": [len(rows), 533], "bits": 4263,
            "bitorder": "little", "dtype": "uint8"}}
    mechanical_manifest = mechanical / "mechanical_fingerprints_manifest.json"
    mechanical_manifest.write_text(json.dumps(proof))
    args = {"candidate_db": catalog, "mechanical_manifest": mechanical_manifest,
        "output": tmp_path / "numeric_cache", "workers": 1, "task_rows": 1,
        "shard_rows": 2, "max_pending": 2, "reserve_bytes": 0}
    return args, rows, fp


def reader(args):
    return C.NumericGraphCache(args["output"], candidate_db=args["candidate_db"],
        mechanical_manifest=args["mechanical_manifest"])


def test_real_spawn_cache_bytes_match_original_graph_task_for_every_row(inputs):
    args, rows, fp = inputs
    report = C.prepare_numeric_graph_cache(**args)
    assert report["complete"] is True and report["rows"] == len(TEXTS)
    assert report["learned_vectors"] is False
    E._worker_init(E._sha(E.__file__), str(fp), E._entity(fp), len(rows))
    originals = E._graph_task(rows.rows(0, len(rows)))
    cache = reader(args)
    assert cache.read_rows(rows.rows(0, len(rows))) == originals
    before = (args["output"] / C.MANIFEST).read_bytes()
    reused = C.prepare_numeric_graph_cache(**args, resume=True)
    assert reused["complete_manifest_reused"] is True and reused["new_rows_prepared_this_run"] == 0
    assert (args["output"] / C.MANIFEST).read_bytes() == before


def test_cached_and_uncached_five_real_full_gnn_f16_arrays_are_identical(inputs, monkeypatch, tmp_path):
    from src.models.jestr_mist_retriever import MolecularGraphEncoder
    args, rows, _ = inputs
    C.prepare_numeric_graph_cache(**args)
    models, proofs = {}, []
    for fold in range(5):
        torch.manual_seed(170 + fold)
        models[fold] = MolecularGraphEncoder().eval()
        proofs.append({"fold": fold, "checkpoint_sha256": hashlib.sha256(str(fold).encode()).hexdigest(),
            "training_provenance": {"excluded_training_folds": [fold]}, "authored_fixture_only": True})
    monkeypatch.setattr(S, "_formal_models", lambda *a, **k: (models, copy.deepcopy(proofs)))
    spec = tmp_path / "models.json"
    spec.write_text("{}")
    options = dict(candidate_db=args["candidate_db"], mechanical_manifest=args["mechanical_manifest"],
        fold_models=spec, cv_root=tmp_path / "cv", raw_train=tmp_path / "raw", metadata=tmp_path / "meta",
        observed_cache_manifest=tmp_path / "cache", workers=1, cpu_task_rows=1, batch_size=2,
        shard_rows=2, device="cpu", precision="fp32", reserve_bytes=0)
    original_output, cached_output = tmp_path / "fresh", tmp_path / "cached"
    fresh = S.embed_stage5_catalogue(**options, output=original_output)
    # If the cached branch accidentally invokes the old chemistry task, fail.
    monkeypatch.setattr(E, "_graph_task", lambda *a: (_ for _ in ()).throw(AssertionError("CPU chemistry repeated")))
    cached = S.embed_stage5_catalogue(**options, output=cached_output, numeric_graph_cache=args["output"])
    assert fresh["statistics_this_run"]["literal_canonicalization_calls"] == len(rows)
    assert cached["statistics_this_run"]["literal_canonicalization_calls"] == 0
    assert cached["statistics_this_run"]["numeric_graph_cache_rows_read"] == len(rows)
    assert cached["canonicalization_precomputed"] is True and cached["new_weights_encoded"] is True
    for fold in range(5):
        left = np.load(original_output / f"fold_{fold}/embeddings.npy")
        right = np.load(cached_output / f"fold_{fold}/embeddings.npy")
        assert left.dtype == right.dtype == np.float16
        np.testing.assert_array_equal(left, right)


def test_partial_within_shard_is_retained_and_resume_fills_only_missing_rows(inputs, monkeypatch):
    args, _, _ = inputs
    original = C._accept_records
    calls = 0
    def interrupted(*a, **k):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("authored interruption after first durable row")
        return original(*a, **k)
    monkeypatch.setattr(C, "_accept_records", interrupted)
    with pytest.raises(RuntimeError):
        C.prepare_numeric_graph_cache(**args)
    assert not (args["output"] / C.MANIFEST).exists()
    folder = next((args["output"] / "shards").iterdir())
    assert int(np.load(folder / "complete_bitmap.npy").sum()) == 1
    first_bytes = (folder / "graphs.bin").read_bytes()
    failure = json.loads((args["output"] / "failure.json").read_text())
    assert failure["status"] == "FAILED" and failure["partial_files_preserved"] is True
    monkeypatch.setattr(C, "_accept_records", original)
    report = C.prepare_numeric_graph_cache(**args, resume=True)
    assert report["rows_reused_this_run"] == 1
    assert report["new_rows_prepared_this_run"] == len(TEXTS) - 1
    assert (folder / "graphs.bin").read_bytes().startswith(first_bytes)


def test_budget_failure_does_not_publish_success_or_discard_partial_files(inputs):
    args, _, _ = inputs
    with pytest.raises(C.NumericCacheBudgetExceeded):
        C.prepare_numeric_graph_cache(**args, budget_bytes=1)
    assert not (args["output"] / C.MANIFEST).exists()
    assert (args["output"] / "producer_binding.json").is_file()
    assert json.loads((args["output"] / "failure.json").read_text())["exception_type"] == "NumericCacheBudgetExceeded"
    report = C.prepare_numeric_graph_cache(**args, resume=True)
    assert report["complete"] is True


def test_source_fingerprint_and_live_cache_mutation_are_rejected(inputs, monkeypatch):
    args, rows, fp = inputs
    C.prepare_numeric_graph_cache(**args)
    cache = reader(args)
    original = fp.read_bytes()
    fp.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(ValueError):
        cache.read_rows(rows.rows(0, 1))
    with pytest.raises(ValueError):
        reader(args)
    fp.write_bytes(original)
    actual = C.source_binding
    monkeypatch.setattr(C, "source_binding", lambda: {**actual(), "changed_helper": True})
    with pytest.raises(ValueError, match="source/completion binding"):
        reader(args)


def test_misordered_replayed_missing_rows_and_shards_are_rejected(inputs):
    args, rows, _ = inputs
    C.prepare_numeric_graph_cache(**args)
    cache = reader(args)
    sources = rows.rows(0, len(rows))
    with pytest.raises(ValueError, match="row order"):
        cache.read_rows(list(reversed(sources)))
    with pytest.raises(ValueError, match="row order"):
        cache.read_rows([sources[0], sources[0]])
    target = args["output"] / "shards" / "unknown_replayed_shard"
    target.mkdir()
    with pytest.raises(ValueError, match="unknown/replayed/missing"):
        reader(args)
    target.rmdir()
    (args["output"] / "shards" / next(iter((args["output"] / "shards").iterdir())).name / "sizes.npy").unlink()
    with pytest.raises(ValueError):
        reader(args)


def test_worker_result_missing_replayed_or_reordered_rows_are_rejected_before_commit(inputs):
    args, rows, fp = inputs
    _, _, _, binding, _ = C.verified_inputs(args["candidate_db"], args["mechanical_manifest"])
    C._worker_init(str(fp), E._entity(fp), len(rows), binding["source"])
    source = rows.rows(0, 2)
    records = C.encode_records(source)
    output = args["output"]
    output.mkdir()
    folder = output / "partial"
    arrays = C._open_partial(folder, start=0, stop=2, binding_sha="a" * 64, resume=False)
    for bad in (records[:1], [records[0], records[0]], list(reversed(records))):
        with pytest.raises(ValueError):
            C._accept_records(folder, arrays, source, bad, start=0, output=output,
                fingerprints=np.load(fp, mmap_mode="r"), budget_bytes=10**9, reserve_bytes=0)
    assert not arrays["complete_bitmap.npy"].any()
    assert (folder / "graphs.bin").stat().st_size == 0
