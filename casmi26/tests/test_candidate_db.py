"""Real chemistry, compact-format round trips and mandatory fold leak guards."""
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from rdkit import Chem, DataStructs
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator, rdMolDescriptors

from src.chemistry.official_identity import canonicalize_smiles_to_ik14
from src.retrieval.candidate_db import (
    CandidateChemistry, CandidateDB, KEY, MORGAN_BITS, PACKED_BYTES, SOURCE_FLAGS,
    SourceSpec, attach_embeddings, build_candidate_db, formula_hash, iter_source_smiles,
    sha256_file,
)

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
CAFFEINE = "Cn1c(=O)c2c(ncn2C)n(C)c1=O"
GLUCOSE = "OCC1OC(O)C(O)C(O)C1O"


def _source(tmp_path, name, strings, **kwargs):
    path = tmp_path / f"{name}.smi"
    path.write_text("\n".join(strings) + "\n")
    values = dict(name=name, path=str(path), sha256=sha256_file(path),
                  provenance_url="https://example.org/authored-fixture",
                  license_id="CC0-1.0", license_url="https://creativecommons.org/publicdomain/zero/1.0/",
                  license_reviewed=True, training_allowed=True, redistribution_allowed=True,
                  review_date="2026-12-04")
    if name == "train":
        values.update(license_id="competition-private", redistribution_scope="private_competition")
    values.update(kwargs)
    return SourceSpec(**values)


@pytest.fixture
def catalogue(tmp_path):
    sources = [_source(tmp_path, "train", [ASPIRIN, CAFFEINE, GLUCOSE, "CCO", "bad", ASPIRIN]),
               _source(tmp_path, "coconut", [ASPIRIN, "[Na+].CC(=O)Oc1ccccc1C(=O)[O-]"])]
    path = tmp_path / "db"
    manifest = build_candidate_db(sources, path, batch_size=2)
    return path, manifest


def test_official_identity_neutral_parent_and_filters():
    chemistry = CandidateChemistry()
    parent = chemistry.canonicalize("[Na+].CC(=O)Oc1ccccc1C(=O)[O-]")
    assert parent[KEY] == canonicalize_smiles_to_ik14(ASPIRIN)
    assert parent[KEY] == canonicalize_smiles_to_ik14(parent["smiles"])
    assert "." not in parent["smiles"] and Chem.GetFormalCharge(parent["molecule"]) == 0
    assert chemistry.canonicalize("CCO") is None
    assert chemistry.canonicalize("C[Si](C)(C)CCCCCCCCCC") is None
    assert chemistry.canonicalize("CCCCCCCCCCCC[N+](C)(C)C") is None
    assert chemistry.canonicalize("bad") is None


@pytest.mark.parametrize("smiles", [
    "CCCCCCCCCC[18F]", "CC(=O)Oc1ccccc1[13C](=O)O",
    "[2H]CCCCCCCCCC",
])
def test_exported_properties_describe_serialized_structure_after_isotope_removal(smiles):
    chemistry = CandidateChemistry()
    record = chemistry.canonicalize(smiles)
    assert record is not None
    serialized = Chem.MolFromSmiles(record["smiles"])
    assert not any(atom.GetIsotope() for atom in serialized.GetAtoms())
    assert record["mass"] == pytest.approx(rdMolDescriptors.CalcExactMolWt(serialized), abs=1e-10)
    assert record["formula"] == rdMolDescriptors.CalcMolFormula(serialized)
    fingerprint, score = chemistry.features(record["molecule"])
    expected_fingerprint, expected_score = chemistry.features(serialized)
    assert fingerprint == expected_fingerprint
    assert score == expected_score


def test_compact_roundtrip_and_real_fingerprints(catalogue):
    path, manifest = catalogue
    database = CandidateDB(path)
    assert len(database) == manifest["rows"] == 3
    assert manifest["development_record_limit"] is None
    assert manifest["redistribution_scope"] == "private_competition"
    assert manifest["public_release_allowed"] is False
    assert not (path / "build.sqlite").exists()
    assert database.masses.dtype == np.dtype("<f8")
    assert database.np_likeness.dtype == np.dtype("<f2")
    assert np.isfinite(database.np_likeness).all()
    assert database.fingerprints.shape == (3, PACKED_BYTES)
    assert np.all(np.diff(database.masses) >= 0)
    for index in range(len(database)):
        smiles = database.smiles(index)
        assert database.keys[index].decode() == canonicalize_smiles_to_ik14(smiles)
        molecule = Chem.MolFromSmiles(smiles)
        observed = np.unpackbits(database.fingerprints[index], bitorder="little")[:4263]
        expected = np.zeros(4263, dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=MORGAN_BITS).GetFingerprint(molecule), expected[:4096])
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(molecule), expected[4096:])
        assert np.array_equal(observed, expected)
    aspirin_index = np.flatnonzero(database.keys == canonicalize_smiles_to_ik14(ASPIRIN).encode())[0]
    assert database.source_flags[aspirin_index] == SOURCE_FLAGS["train"] | SOURCE_FLAGS["coconut"]
    assert aspirin_index in database.search_mass(float(database.masses[aspirin_index]), 0)
    assert aspirin_index in database.search_mass(float(database.masses[aspirin_index]), 15,
                                                molecular_formula="C9H8O4")
    assert aspirin_index not in database.search_mass(float(database.masses[aspirin_index]), 15,
                                                    molecular_formula="C8H10N4O2")
    assert formula_hash("C9H8O4") == formula_hash("C9H8O4")
    for bad_mass, bad_ppm in [(0, 15), (float("nan"), 15), (180, -1)]:
        with pytest.raises(ValueError):
            database.search_mass(bad_mass, bad_ppm)


def _keys(path: Path, values):
    pq.write_table(pa.table({KEY: pa.array(values, type=pa.string())}), path)


def test_fold_blacklist_is_mandatory_in_both_contrasts(catalogue, tmp_path):
    path, _ = catalogue
    database = CandidateDB(path)
    forbidden, original, external = (canonicalize_smiles_to_ik14(s) for s in (ASPIRIN, CAFFEINE, GLUCOSE))
    fold = tmp_path / "fold_0"
    fold.mkdir()
    _keys(fold / "forbidden_candidate_keys.parquet", [forbidden])
    _keys(fold / "candidate_structures.parquet", [original])
    for expanded, expected in [(False, {original}), (True, {original, external})]:
        view = database.for_fold(fold, expanded=expanded)
        indices = view.search_mass(650, 1_000_000)
        assert {database.keys[index].decode() for index in indices} == expected
        assert view.audit["class3_leakage_count"] == 0
        assert view.audit["forbidden_artifact_sha256"] == sha256_file(fold / "forbidden_candidate_keys.parquet")
    (fold / "forbidden_candidate_keys.parquet").unlink()
    with pytest.raises(FileNotFoundError):
        database.for_fold(fold, expanded=True)
    _keys(fold / "forbidden_candidate_keys.parquet", [original])
    with pytest.raises(AssertionError, match="forbidden"):
        database.for_fold(fold, expanded=False)


def test_unreviewed_licenses_and_tampered_inputs_fail_before_build(tmp_path):
    for field in ('license_reviewed', 'training_allowed', 'redistribution_allowed'):
        for value in ('false', 'true', 1):
            malformed = _source(tmp_path, 'hmdb', [ASPIRIN], **{field: value})
            with pytest.raises(ValueError, match='reviewed'):
                malformed.validate()
    source = _source(tmp_path, "hmdb", [ASPIRIN], license_reviewed=False)
    with pytest.raises(ValueError, match="reviewed"):
        build_candidate_db([source], tmp_path / "unreviewed")
    assert not (tmp_path / "unreviewed").exists()
    with pytest.raises(ValueError, match="private_competition"):
        _source(tmp_path, "train", [ASPIRIN], redistribution_scope="public").validate()
    with pytest.raises(ValueError, match="scope"):
        _source(tmp_path, "coconut", [ASPIRIN], redistribution_scope="unrestricted").validate()
    source = _source(tmp_path, "train", [ASPIRIN])
    Path(source.path).write_text(CAFFEINE)
    with pytest.raises(ValueError, match="SHA-256"):
        build_candidate_db([source], tmp_path / "tampered")


def test_artifact_hashes_detect_corruption(catalogue):
    path, _ = catalogue
    with (path / "keys.npy").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="hash mismatch"):
        CandidateDB(path)


def test_attach_embeddings_checks_norms_and_provenance(catalogue, tmp_path):
    path, _ = catalogue
    embeddings = np.zeros((3, 256), dtype=np.float32)
    embeddings[:, 0] = 1
    source = tmp_path / "embeddings.npy"
    np.save(source, embeddings)
    details = attach_embeddings(path, source, row_keys_path=path / "keys.npy", checkpoint_sha256="a" * 64,
                                training_manifest_sha256="b" * 64)
    assert details["shape"] == [3, 256]
    database = CandidateDB(path)
    assert database.embeddings.dtype == np.dtype("float16")
    assert np.array_equal(database.embeddings, embeddings)
    np.save(source, np.zeros_like(embeddings))
    with pytest.raises(ValueError, match="L2-normalized"):
        attach_embeddings(path, source, row_keys_path=path / "keys.npy", checkpoint_sha256="a" * 64,
                          training_manifest_sha256="b" * 64)
    assert not (path / "embeddings.pending.npy").exists()
    np.save(source, embeddings)
    wrong_keys_path = tmp_path / "wrong_keys.npy"
    np.save(wrong_keys_path, np.load(path / "keys.npy")[::-1])
    with pytest.raises(ValueError, match="identity order"):
        attach_embeddings(path, source, row_keys_path=wrong_keys_path, checkpoint_sha256="a" * 64,
                          training_manifest_sha256="b" * 64)


def test_bounded_readers_and_explicit_development_limit(tmp_path):
    source = _source(tmp_path, "train", [ASPIRIN, CAFFEINE])
    path = tmp_path / "source.tsv"
    path.write_text(f"smiles\tid\n{ASPIRIN}\t1\n{CAFFEINE}\t2\n")
    source = SourceSpec(**{**source.__dict__, "path": str(path), "sha256": sha256_file(path),
                          "smiles_column": "smiles"})
    assert list(iter_source_smiles(source)) == [ASPIRIN, CAFFEINE]
    manifest = build_candidate_db([source], tmp_path / "limited", max_records=1)
    assert manifest["rows"] == manifest["development_record_limit"] == 1


def test_parallel_import_is_deterministic(tmp_path):
    source = _source(tmp_path, "train", [ASPIRIN, CAFFEINE, GLUCOSE, ASPIRIN])
    serial = build_candidate_db([source], tmp_path / "serial", workers=1, batch_size=1)
    parallel = build_candidate_db([source], tmp_path / "parallel", workers=2, batch_size=1)
    assert serial["counts"] == parallel["counts"]
    assert serial["files"] == parallel["files"]


def test_public_only_catalogue_retains_public_scope(tmp_path):
    source = _source(tmp_path, "coconut", [ASPIRIN])
    manifest = build_candidate_db([source], tmp_path / "public")
    assert manifest["redistribution_scope"] == "public"
    assert manifest["public_release_allowed"] is True
