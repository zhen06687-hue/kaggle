"""Actual RDKit migration fixtures; no learned-vector or formal CV claim."""
from pathlib import Path
import json

import numpy as np
import pytest

from src.retrieval import stage5_mechanical_fingerprints as M
from src.retrieval.stage4_embeddings import _Rows, _sha, _mechanical_fp
from src.data.stage3_graph_cache import source_bindings
from src.models.jestr_mist_retriever import _immutable_molecular_features, GRAPH_FEATURE_SCHEMA_VERSION

TEXTS = ["CC(=O)Oc1ccccc1C(=O)O", "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    "OCC1OC(O)C(O)C(O)C1O", "O=C(O)c1ccc2ccccc2c1"]


def original(text):
    return _immutable_molecular_features.__wrapped__(text, False, True, GRAPH_FEATURE_SCHEMA_VERSION)[-1]


def catalogue(root, texts):
    from src.chemistry.official_identity import canonicalize_smiles_to_ik14
    root.mkdir()
    keys = [canonicalize_smiles_to_ik14(text).encode() for text in texts]
    offsets = np.cumsum([0] + [len(text.encode()) for text in texts], dtype="<u8")
    np.save(root / "keys.npy", np.asarray(keys, dtype="S14"))
    np.save(root / "smiles_offsets.npy", offsets)
    (root / "smiles.utf8").write_bytes(b"".join(text.encode() for text in texts))
    manifest = {"format_version": 1, "rows": len(texts), "files": {name: {
        "sha256": _sha(root / name), "bytes": (root / name).stat().st_size}
        for name in ("keys.npy", "smiles_offsets.npy", "smiles.utf8")}}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def old_fingerprints(root, catalog, texts):
    root.mkdir()
    target = root / "mechanical_fingerprints.npy"
    np.save(target, np.asarray([np.frombuffer(original(text), dtype=np.uint8) for text in texts]))
    rows = _Rows(catalog)
    manifest = {"rows": len(rows), "row_keys_sha256": rows.manifest["files"]["keys.npy"]["sha256"],
        "candidate_db_cv_manifest_sha256": rows.sha, "mechanical_graph": source_bindings(),
        "mechanical_fingerprints": {"path": target.name, "sha256": _sha(target),
            "size_bytes": target.stat().st_size, "shape": [len(rows), 533], "dtype": "uint8",
            "bits": 4263, "bitorder": "little"}}
    path = root / "fold_embeddings_manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def inputs(tmp_path, old_texts=None, new_texts=None):
    old_texts = old_texts or TEXTS[:2]
    new_texts = new_texts or [TEXTS[1], TEXTS[0], TEXTS[2], TEXTS[3]]
    old = catalogue(tmp_path / "old_catalog", old_texts)
    new = catalogue(tmp_path / "new_catalog", new_texts)
    source = old_fingerprints(tmp_path / "old_embeddings", old, old_texts)
    return dict(old_catalogue=old, old_mechanical_manifest=source, candidate_db=new,
        output=tmp_path / "new_mechanical", workers=1, task_rows=1, shard_rows=2,
        max_pending=2, reserve_bytes=0), new_texts


def test_exact_original_bytes_reordered_and_appended_with_old_consumer_abi(tmp_path):
    args, texts = inputs(tmp_path)
    old_bytes = (args["old_mechanical_manifest"].parent / "mechanical_fingerprints.npy").read_bytes()
    report = M.prepare_stage5_mechanical_fingerprints(**args)
    actual = np.load(args["output"] / "mechanical_fingerprints.npy")
    expected = np.asarray([np.frombuffer(original(text), dtype=np.uint8) for text in texts])
    assert np.array_equal(actual, expected)
    assert report["counts"] == {"exact_identity_and_text_reused": 2,
        "same_identity_changed_text_recomputed": 0, "new_identity": 2}
    assert report["complete"] is True and report["learned_vectors_used"] is False
    assert (args["old_mechanical_manifest"].parent / "mechanical_fingerprints.npy").read_bytes() == old_bytes
    consumer = tmp_path / "consumer"
    consumer.mkdir()
    _, details, _ = _mechanical_fp(args["output"] / "mechanical_fingerprints_manifest.json", _Rows(args["candidate_db"]), consumer)
    assert details["hardlink_verified"] is True
    assert (consumer / "mechanical_fingerprints.npy").samefile(args["output"] / "mechanical_fingerprints.npy")
    final_before = (args["output"] / "mechanical_fingerprints.npy").read_bytes()
    receipt_before = (args["output"] / "mechanical_fingerprints_manifest.json").read_bytes()
    reused = M.prepare_stage5_mechanical_fingerprints(**args, resume=True)
    assert reused["completion_reused_without_rewriting_bytes"] is True
    assert (args["output"] / "mechanical_fingerprints.npy").read_bytes() == final_before
    assert (args["output"] / "mechanical_fingerprints_manifest.json").read_bytes() == receipt_before


def test_same_ik14_different_serialization_recomputes_original_helper(tmp_path):
    alias = "O=C(O)c1ccccc1OC(C)=O"
    args, texts = inputs(tmp_path, [TEXTS[0]], [alias, TEXTS[2]])
    assert _Rows(args["old_catalogue"]).keys[0] == _Rows(args["candidate_db"]).keys[0]
    report = M.prepare_stage5_mechanical_fingerprints(**args)
    assert report["counts"]["same_identity_changed_text_recomputed"] == 1
    assert report["counts"]["exact_identity_and_text_reused"] == 0
    actual = np.load(args["output"] / "mechanical_fingerprints.npy")
    assert np.array_equal(actual, np.asarray([np.frombuffer(original(t), dtype=np.uint8) for t in texts]))


def test_failed_between_shards_preserves_committed_bytes_and_resumes_exactly(tmp_path, monkeypatch):
    args, _ = inputs(tmp_path)
    method = M._write_shard
    def fail_second(**kwargs):
        if kwargs["start"]:
            raise RuntimeError("intentional fixture interruption")
        return method(**kwargs)
    monkeypatch.setattr(M, "_write_shard", fail_second)
    with pytest.raises(RuntimeError):
        M.prepare_stage5_mechanical_fingerprints(**args)
    pending = args["output"] / "mechanical_fingerprints.pending.npy"
    before = np.load(pending, mmap_mode="r")[:2].copy()
    first_receipt = next((args["output"] / "shards").glob("*.json"))
    first_bytes = first_receipt.read_bytes()
    assert not (args["output"] / "mechanical_fingerprints_manifest.json").exists()
    assert json.loads((args["output"] / "failure.json").read_text())["committed_rows"] == 2
    monkeypatch.setattr(M, "_write_shard", method)
    report = M.prepare_stage5_mechanical_fingerprints(**args, resume=True)
    assert report["resumed_committed_rows"] == 2
    assert np.array_equal(np.load(args["output"] / "mechanical_fingerprints.npy")[:2], before)
    assert first_receipt.read_bytes() == first_bytes


def test_resume_rejects_changed_source_or_tampered_final_bytes(tmp_path):
    args, _ = inputs(tmp_path)
    M.prepare_stage5_mechanical_fingerprints(**args)
    final = args["output"] / "mechanical_fingerprints.npy"
    original_bytes = final.read_bytes()
    final.write_bytes(original_bytes[:-1] + bytes([original_bytes[-1] ^ 1]))
    with pytest.raises(ValueError, match="file changed"):
        M.prepare_stage5_mechanical_fingerprints(**args, resume=True)
    final.write_bytes(original_bytes)
    new_manifest = args["candidate_db"] / "manifest.json"
    changed = json.loads(new_manifest.read_text())
    changed["new_unrelated_source_annotation"] = "changed"
    new_manifest.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="binding differs"):
        M.prepare_stage5_mechanical_fingerprints(**args, resume=True)


def test_replayed_shard_and_missing_committed_bytes_are_rejected(tmp_path):
    args, _ = inputs(tmp_path)
    M.prepare_stage5_mechanical_fingerprints(**args)
    receipt = next((args["output"] / "shards").glob("*.json"))
    copied = args["output"] / "shards" / "unexpected_copy.json"
    copied.write_bytes(receipt.read_bytes())
    with pytest.raises(ValueError, match="Unknown/replayed"):
        M.prepare_stage5_mechanical_fingerprints(**args, resume=True)
    copied.unlink()
    receipt.unlink()
    with pytest.raises(ValueError, match="completion evidence"):
        M.prepare_stage5_mechanical_fingerprints(**args, resume=True)


def test_old_input_inside_output_and_symlink_output_are_rejected_before_writes(tmp_path):
    args, _ = inputs(tmp_path)
    with pytest.raises(ValueError, match="separate"):
        M.prepare_stage5_mechanical_fingerprints(**{**args, "output": args["candidate_db"] / "new"})
    linked = tmp_path / "linked"
    linked.symlink_to(args["candidate_db"], target_is_directory=True)
    with pytest.raises(ValueError, match="symlinks"):
        M.prepare_stage5_mechanical_fingerprints(**{**args, "output": linked})


def test_old_fp_array_tamper_is_not_treated_as_a_valid_migration_source(tmp_path):
    args, _ = inputs(tmp_path)
    path = args["old_mechanical_manifest"].parent / "mechanical_fingerprints.npy"
    contents = path.read_bytes()
    path.write_bytes(contents[:-1] + bytes([contents[-1] ^ 1]))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        M.prepare_stage5_mechanical_fingerprints(**args)


def test_complete_bitmap_tamper_is_rejected_without_silent_repair(tmp_path):
    args, _ = inputs(tmp_path)
    M.prepare_stage5_mechanical_fingerprints(**args)
    path = args["output"] / "complete_bitmap.npy"
    bitmap = np.load(path, mmap_mode="r+")
    bitmap[0] = False
    bitmap.flush()
    with pytest.raises(ValueError, match="completion evidence"):
        M.prepare_stage5_mechanical_fingerprints(**args, resume=True)
    assert np.load(path)[0] == False
