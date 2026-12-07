"""Authored small fixtures exercise corrections, not real catalogue audits."""
import hashlib
import json

import numpy as np
import pytest

from src.retrieval.stage4_catalog import CanonicalMassOverlay, Stage4Catalog
from test_stage4_runtime import assets  # Shared authored four-row base fixture.


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True))
    return path, sha(path)


def property_document(assets):
    root, embedded, _, values, _ = assets
    fingerprints = np.load(embedded / "mechanical_fingerprints.npy")
    packed = fingerprints[1].tobytes()
    return {"format": CanonicalMassOverlay.FORMAT,
        "base_catalog_manifest_sha256": sha(root / "manifest.json"),
        "candidate_count": 4, "rdkit_version": "2026.03.3",
        "audit_summary_sha256": "a" * 64, "correction_count": 1,
        "fingerprint_bytes_per_row": 533, "fingerprint_bitorder": "little",
        "rows": [{"catalog_row_id": 1, "key": "B" * 14,
            "old_mass": 160., "new_mass": 190.,
            "smiles_sha256": hashlib.sha256(b"CO").hexdigest(),
            "old_fingerprint_sha256": hashlib.sha256(packed).hexdigest(),
            "new_fingerprint_sha256": hashlib.sha256(packed).hexdigest(),
            "new_fingerprint_hex": packed.hex(), "fingerprint_bit_difference": 0,
            "old_np_likeness": float(values["np_likeness"][1]),
            "new_np_likeness": .5, "old_formula": "CH4O", "new_formula": "CH4O"}]}


def make_catalog(assets, path, digest, **kwargs):
    root, embedded, checkpoints, _, _ = assets
    return Stage4Catalog(root, embedded, checkpoints, mass_overlay=path,
        mass_overlay_sha256=digest, **kwargs)


def test_corrected_search_removes_old_location_and_restores_new_without_reordering_base(assets, tmp_path):
    document = property_document(assets)
    path, digest = write(tmp_path / "properties.json", document)
    root, embedded, _, _, _ = assets
    before = {p: sha(p) for p in list(root.iterdir()) + list(embedded.iterdir())}
    reader = make_catalog(assets, path, digest)
    assert reader.search_mass(160., 0).tolist() == []
    assert reader.search_mass(190., 0).tolist() == [1]
    assert reader.search_mass(180., 100000).tolist() == [2, 1]
    assert reader.search_mass(190., 0, denied_catalog_keys={"B" * 14}).tolist() == []
    assert reader.search_mass(190., 0, denied_row_ids={1}).tolist() == []
    rows = reader.rows([3, 1, 0, 1], include_smiles=True)
    assert rows["masses"].tolist() == [200., 190., 140., 190.]
    assert rows["np_likeness"].tolist() == [-1., .5, 1., .5]
    assert reader.formulas([1]) == ["CH4O"]
    assert all(sha(p) == digest for p, digest in before.items())


def test_mass_window_proof_includes_exact_searchsorted_float_boundaries(assets, tmp_path):
    document = property_document(assets)
    target = 123.456
    boundary = target + target * 15e-6
    document["rows"][0]["new_mass"] = boundary
    path, digest = write(tmp_path / "boundary.json", document)
    reader = make_catalog(assets, path, digest)
    assert 1 in reader.search_mass(target, 15.)
    assert reader.mass_overlay.affects_windows([{"neutral_mass": target}], 15.)
    assert not reader.mass_overlay.affects_windows([{"neutral_mass": target}], 15., denied_keys={"B" * 14})
    assert reader.search_mass(140., 0).tolist() == [0]


@pytest.mark.parametrize("change", ["mass", "key", "smiles", "duplicate", "fp", "np", "formula", "base"])
def test_unrelated_or_malformed_property_corrections_are_rejected(assets, tmp_path, change):
    document = property_document(assets)
    row = document["rows"][0]
    if change == "mass": row["old_mass"] = 159.
    elif change == "key": row["key"] = "Z" * 14
    elif change == "smiles": row["smiles_sha256"] = "f" * 64
    elif change == "duplicate": document["rows"].append(dict(row)); document["correction_count"] = 2
    elif change == "fp": row["new_fingerprint_hex"] = "00"
    elif change == "np": row["old_np_likeness"] = 3.
    elif change == "formula": row["new_formula"] = "CH6O"
    else: document["base_catalog_manifest_sha256"] = "f" * 64
    path, digest = write(tmp_path / "bad.json", document)
    with pytest.raises(ValueError): make_catalog(assets, path, digest)


def test_fingerprint_changes_require_actual_vector_corrections_or_native_input_proof(assets, tmp_path):
    document = property_document(assets)
    row = document["rows"][0]
    packed = bytes([0]) * 533
    row.update(new_fingerprint_hex=packed.hex(), new_fingerprint_sha256=hashlib.sha256(packed).hexdigest())
    path, digest = write(tmp_path / "changed.json", document)
    with pytest.raises(ValueError, match="vector corrections"):
        make_catalog(assets, path, digest)


def test_overlay_expected_hash_is_mandatory_and_checked(assets, tmp_path):
    path, digest = write(tmp_path / "properties.json", property_document(assets))
    with pytest.raises(ValueError): make_catalog(assets, path, None)
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="SHA-256"):
        make_catalog(assets, path, digest)


def native_wrapper(assets, tmp_path, *, mutate=None):
    root, embedded, _, _, _ = assets
    document = property_document(assets)
    native_fp_hash = document["rows"][0]["old_fingerprint_sha256"]
    # The base DB's plain-string property audit and the frozen model's
    # canonical feature protocol are deliberately different in this fixture.
    changed = bytes(533)
    document["rows"][0].update(new_fingerprint_hex=changed.hex(),
        new_fingerprint_sha256=hashlib.sha256(changed).hexdigest())
    prop_path, prop_sha = write(tmp_path / "audit.json", document)
    project = __import__("src.retrieval.stage4_catalog", fromlist=["x"]).__file__
    from pathlib import Path
    project = Path(project).resolve().parents[2]
    names = ["src/chemistry/official_identity.py", "src/models/jestr_mist_retriever.py",
        "src/pipeline/stage3.py", "src/pipeline/stage3_evaluation.py",
        "src/pipeline/stage3_gpu_scoring.py", "src/retrieval/catalog_embeddings.py",
        "src/retrieval/stage4_embeddings.py"]
    proof = {"format":"casmi26-canonical-model-native-mechanics-proof-v1",
        "fingerprint_policy":"frozen_model_mechanics_retained_v1",
        "base_catalog_manifest_sha256":sha(root / "manifest.json"),
        "base_embedding_manifest_sha256":sha(embedded / "fold_embeddings_manifest.json"),
        "property_audit_overlay_sha256":prop_sha,"producer_source_sha256":"a" * 64,
        "actual_checked_rows":1,"native_fingerprint_equal_index_rows":1,
        "graph_components_equal_original_producer_rows":1,
        "index_mechanical_fingerprints_sha256":sha(embedded / "mechanical_fingerprints.npy"),
        "index_mechanical_fingerprints_full_sha_verified_this_run":True,"all_base_vectors_retained":True,
        "all_base_index_files_unmodified":True,"trained_weights_unmodified":True,
        "molecular_forward_executed":False,"cuda_inference_executed":False,
        "vector_patch_required":False,"sources":{n:sha(project/n) for n in names},
        "row_checks":[{"catalog_row_id":1,"smiles_sha256":document["rows"][0]["smiles_sha256"],
            "index_fingerprint_sha256":native_fp_hash,"native_fingerprint_sha256":native_fp_hash,
            "native_graph_sha256":"b" * 64,"graph_components_equal_original_producer":True,
            "native_fp_equals_original_index":True}]}
    if mutate: mutate(proof)
    proof_path, proof_sha = write(tmp_path / "native_proof.json", proof)
    return write(tmp_path / "runtime.json", {"format":CanonicalMassOverlay.RUNTIME_FORMAT,
        "properties":{"path":prop_path.name,"sha256":prop_sha},
        "producer_proof":{"path":proof_path.name,"sha256":proof_sha},
        "fingerprint_policy":"frozen_model_mechanics_retained_v1","embedding_patches":{}})


def test_native_protocol_proof_retains_model_fp_and_vectors_while_fixing_properties(assets, tmp_path):
    path, digest = native_wrapper(assets, tmp_path)
    reader = make_catalog(assets, path, digest)
    _, embedded, _, _, _ = assets
    assert np.array_equal(reader.rows([1])["fingerprints"],
        np.load(embedded/"mechanical_fingerprints.npy")[[1]])
    assert np.array_equal(reader.vectors(0, [1]), np.load(embedded/"fold_0.npy")[[1]])
    assert reader.rows([1])["masses"].tolist() == [190.]
    assert reader.rows([1])["np_likeness"].tolist() == [.5]
    assert reader.mass_overlay.report()["corrected_fingerprint_rows"] == 0
    assert reader.mass_overlay.report()["audited_base_fingerprint_discrepancies"] == 1


@pytest.mark.parametrize("mutation", [
    lambda p:p.update(actual_checked_rows=0),
    lambda p:p.update(cuda_inference_executed=True),
    lambda p:p["row_checks"][0].update(index_fingerprint_sha256="f" * 64),
    lambda p:p.update(base_embedding_manifest_sha256="f" * 64),
    lambda p:p["sources"].update({"src/pipeline/stage3.py":"f" * 64}),
])
def test_native_retention_needs_real_row_release_and_source_bound_evidence(assets, tmp_path, mutation):
    path, digest = native_wrapper(assets, tmp_path, mutate=mutation)
    with pytest.raises(ValueError): make_catalog(assets, path, digest)
