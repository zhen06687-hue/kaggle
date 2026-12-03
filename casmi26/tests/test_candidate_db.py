"""Synthetic/public author-selected structures; no competition observations."""
from dataclasses import replace
import hashlib
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from rdkit import Chem, DataStructs
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

from src.chemistry.official_identity import canonicalize_smiles_to_ik14
from src.retrieval import candidate_db as db

CAFFEINE = "Cn1c(=O)c2c(ncn2C)n(C)c1=O"
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
GLUCOSE = "OCC1OC(O)C(O)C(O)C1O"


def source(tmp_path, name="coconut", values=None):
    data = tmp_path / (name + ".parquet")
    pq.write_table(pa.table({"normalized_smiles": values or [CAFFEINE, ASPIRIN]}), data)
    evidence = tmp_path / "synthetic_license_fixture.txt"
    evidence.write_text("Author-created unit test evidence fixture; not evidence of a real database license.\n")
    return db.CandidateSource(name=name, path=str(data), license_spdx="CC0-1.0",
                              license_url="https://example.org/unit-test-license",
                              license_evidence_path=str(evidence),
                              license_evidence_sha256=hashlib.sha256(evidence.read_bytes()).hexdigest(),
                              redistributable=True)


def build(tmp_path, sources=None):
    return db.build_candidate_database(sources or [source(tmp_path)], tmp_path / "index", compute_np_likeness=False)


def test_neutral_parent_and_exact_serialized_identity():
    sodium = "CC(=O)Oc1ccccc1C(=O)[O-].[Na+]"
    record = db.normalize_candidate(sodium)
    assert record is not None
    assert record[db.KEY] == canonicalize_smiles_to_ik14(record["smiles"])
    assert record[db.KEY] == db.normalize_candidate(ASPIRIN)[db.KEY]
    assert "." not in record["smiles"]
    assert record["formula"] == "C9H8O4"
    assert 180 < record["exact_neutral_mass"] < 181


@pytest.mark.parametrize("smiles", ["bad", "", None, "CCO", "[Na+]", "[Fe]CCCCCCCCCCCC",
                                    CAFFEINE + "." + CAFFEINE, "[13CH3]CCCCCCCCCCCC"])
def test_invalid_or_unsupported_candidates_rejected(smiles):
    assert db.normalize_candidate(smiles) is None


def test_source_license_gate_and_private_train(tmp_path):
    candidate_source = source(tmp_path)
    candidate_source.validate()
    for invalid in [replace(candidate_source, name="hmdb"),
                    replace(candidate_source, license_spdx="CC-BY-NC-4.0"),
                    replace(candidate_source, redistributable=False),
                    replace(candidate_source, license_evidence_sha256="0" * 64),
                    replace(candidate_source, license_url="http://example.org/license")]:
        with pytest.raises(ValueError):
            invalid.validate()
    train = replace(candidate_source, name="train", license_spdx="Competition-Rules", redistributable=False)
    manifest = build(tmp_path, [train])
    assert manifest["public_redistribution_eligible"] is False
    assert manifest["embeddings"]["status"] == "absent"
    assert manifest["np_likeness"].startswith("unavailable")


def test_disk_dedup_sorted_mmap_source_flags_and_no_fake_embeddings(tmp_path):
    a = source(tmp_path, values=[CAFFEINE, ASPIRIN, "bad"])
    b = source(tmp_path, name="lotus", values=[CAFFEINE, GLUCOSE])
    manifest = build(tmp_path, [a, b])
    assert manifest["candidate_count"] == 3
    assert manifest["counts"] == {"input_rows": 5, "new_identity_rows": 3, "rejected_rows": 1,
                                   "duplicate_identity_rows": 1}
    index = db.CandidateDatabase(tmp_path / "index")
    assert isinstance(index.arrays["fingerprints"], np.memmap)
    assert index.arrays["fingerprints"].shape == (3, 533)
    assert index.arrays["exact_neutral_mass"].dtype == np.float64
    assert index.arrays["np_likeness"].dtype == np.float16
    assert np.isnan(index.arrays["np_likeness"]).all()
    assert np.all(np.diff(index.arrays["exact_neutral_mass"]) >= 0)
    assert not (tmp_path / "index" / "embeddings.npy").exists()
    caffeine = db.normalize_candidate(CAFFEINE)
    found = index.for_production().search_mass(caffeine["exact_neutral_mass"], ppm=0)
    assert len(found) == 1
    i = found[0]
    assert int(index.arrays["source_flags"][i]) == db.SOURCE_FLAGS["coconut"] | db.SOURCE_FLAGS["lotus"]
    assert canonicalize_smiles_to_ik14(index.text("smiles", i)) == index.arrays["keys"][i].decode("ascii")
    assert index.text("formula", i) == caffeine["formula"]
    assert not (tmp_path / "index" / "dedup.sqlite3").exists()
    with pytest.raises(FileExistsError):
        build(tmp_path, [a])


def test_packed_fingerprints_roundtrip():
    stored = np.frombuffer(db.packed_fingerprints(CAFFEINE), dtype=np.uint8)
    bits = np.unpackbits(stored, bitorder="little")
    mol = Chem.MolFromSmiles(CAFFEINE)
    reference = np.zeros(4263, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096).GetFingerprint(mol), reference[:4096])
    DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), reference[4096:])
    assert np.array_equal(bits[:4263], reference)
    assert not bits[4263:].any()


def test_original_and_expanded_use_mandatory_same_class3_blocklist(tmp_path):
    build(tmp_path, [source(tmp_path, values=[CAFFEINE, ASPIRIN, GLUCOSE])])
    index = db.CandidateDatabase(tmp_path / "index")
    records = {s: db.normalize_candidate(s) for s in [CAFFEINE, ASPIRIN, GLUCOSE]}
    forbidden = tmp_path / "forbidden_candidate_keys.parquet"
    original = tmp_path / "candidate_structures.parquet"
    truth = tmp_path / "ground_truth.parquet"
    pq.write_table(pa.table({db.KEY: [records[CAFFEINE][db.KEY]]}), forbidden)
    pq.write_table(pa.table({db.KEY: [records[ASPIRIN][db.KEY]], "normalized_smiles": [records[ASPIRIN]["smiles"]]}), original)
    pq.write_table(pa.table({db.KEY: [records[CAFFEINE][db.KEY]], "novelty_class": [3],
                            "normalized_smiles": [CAFFEINE]}), truth)
    for pool in ("original", "expanded"):
        view = index.for_fold(forbidden, original, pool=pool, ground_truth=truth)
        assert view.search_mass(records[CAFFEINE]["exact_neutral_mass"]).size == 0
        selected = view.search_mass(records[ASPIRIN]["exact_neutral_mass"], ppm=500)
        keys = {index.arrays["keys"][i].decode("ascii") for i in selected}
        assert records[ASPIRIN][db.KEY] in keys
        assert (records[GLUCOSE][db.KEY] in keys) == (pool == "expanded")
    with pytest.raises(FileNotFoundError):
        index.for_fold(tmp_path / "absent", original, pool="expanded", ground_truth=truth)
    pq.write_table(pa.table({db.KEY: [records[CAFFEINE][db.KEY]]}), original)
    with pytest.raises(ValueError, match="forbidden"):
        index.for_fold(forbidden, original, pool="expanded", ground_truth=truth)


def test_auxiliary_key_aliases_cannot_leak_and_original_rekeys_exact_strings(tmp_path):
    build(tmp_path, [source(tmp_path, values=[CAFFEINE, ASPIRIN])])
    index = db.CandidateDatabase(tmp_path / "index")
    forbidden = tmp_path / "forbidden.parquet"
    truth = tmp_path / "truth.parquet"
    original = tmp_path / "original.parquet"
    # Model an old helper namespace that differs from literal metric identity.
    auxiliary_class3 = "AAAAAAAAAAAAAA"
    pq.write_table(pa.table({db.KEY: [auxiliary_class3]}), forbidden)
    pq.write_table(pa.table({db.KEY: [auxiliary_class3], "novelty_class": [3],
                            "normalized_smiles": [CAFFEINE]}), truth)
    pq.write_table(pa.table({db.KEY: ["BBBBBBBBBBBBBB"], "normalized_smiles": [ASPIRIN]}), original)
    for pool in ("original", "expanded"):
        view = index.for_fold(forbidden, original, pool=pool, ground_truth=truth)
        assert view.search_mass(db.normalize_candidate(CAFFEINE)["exact_neutral_mass"]).size == 0
        assert view.search_mass(db.normalize_candidate(ASPIRIN)["exact_neutral_mass"]).size == 1
    with pytest.raises(TypeError):
        index.for_fold(forbidden, original, pool="expanded")
    pq.write_table(pa.table({db.KEY: ["BBBBBBBBBBBBBB"], "normalized_smiles": [CAFFEINE]}), original)
    with pytest.raises(ValueError, match="official aliases"):
        index.for_fold(forbidden, original, pool="expanded", ground_truth=truth)


def test_formula_hash_collision_is_resolved_with_formula_string(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "_formula_hash", lambda _: 1)
    build(tmp_path, [source(tmp_path, values=[ASPIRIN, GLUCOSE])])
    index = db.CandidateDatabase(tmp_path / "index")
    aspirin = db.normalize_candidate(ASPIRIN)
    found = index.for_production().search_mass(aspirin["exact_neutral_mass"], ppm=500, formula=aspirin["formula"])
    assert len(found) == 1
    assert index.text("formula", found[0]) == aspirin["formula"]


def test_hash_validation_detects_modified_index(tmp_path):
    build(tmp_path)
    data = tmp_path / "index" / "smiles.bin"
    data.write_bytes(data.read_bytes() + b"x")
    with pytest.raises(ValueError, match="hash differs"):
        db.CandidateDatabase(tmp_path / "index")


def test_failed_build_is_not_published(tmp_path):
    with pytest.raises(ValueError, match="No valid"):
        build(tmp_path, [source(tmp_path, values=["bad", "CCO"])])
    assert not (tmp_path / "index").exists()
    assert not list(tmp_path.glob(".index-building-*"))


def test_np_likeness_is_computed_from_real_model(tmp_path):
    pytest.importorskip("rdkit.Contrib.NP_Score.npscorer")
    manifest = db.build_candidate_database([source(tmp_path)], tmp_path / "index")
    index = db.CandidateDatabase(tmp_path / "index")
    assert manifest["np_likeness"] == "RDKit NP_Score"
    assert np.isfinite(index.arrays["np_likeness"]).all()


def test_bounded_multiprocess_build_has_identical_array_payloads(tmp_path):
    candidate_source = source(tmp_path, values=[CAFFEINE, ASPIRIN, GLUCOSE, CAFFEINE, "bad"])
    serial = db.build_candidate_database([candidate_source], tmp_path / "serial", compute_np_likeness=False,
                                          batch_size=2)
    parallel = db.build_candidate_database([candidate_source], tmp_path / "parallel", compute_np_likeness=False,
                                            batch_size=2, workers=2)
    assert serial["candidate_count"] == parallel["candidate_count"] == 3
    assert serial["counts"] == parallel["counts"]
    assert serial["files"] == parallel["files"]
