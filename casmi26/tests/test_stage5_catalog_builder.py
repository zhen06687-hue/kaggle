"""Real small-chemistry checks, not evidence of a completed production merge."""
from copy import deepcopy
import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.chemistry.official_identity import canonicalize_smiles_to_ik14
from src.retrieval.candidate_db import (CandidateChemistry, CandidateDB, KEY, SOURCE_FLAGS,
    SourceSpec, _export, build_candidate_db, sha256_file)
from src.retrieval.stage4_catalog import CanonicalMassOverlay
from src.retrieval.stage5_catalog_builder import _load_prior, merge_catalogue
from src.data.stage3_graph_cache import source_bindings
from src.models.jestr_mist_retriever import _immutable_molecular_features, GRAPH_FEATURE_SCHEMA_VERSION

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
CAFFEINE = "Cn1c(=O)c2c(ncn2C)n(C)c1=O"
GLUCOSE = "OCC1OC(O)C(O)C(O)C1O"
NEW = "CCCCCCCCCCCCCO"


def _spec(path, name, **extra):
    return {"name": name, "path": str(path), "sha256": sha256_file(path),
        "provenance_url": "https://example.org/authored-chemistry-fixture", "license_id": "CC0-1.0",
        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/", "license_reviewed": True,
        "training_allowed": True, "redistribution_allowed": True, "review_date": "2026-12-07", **extra}


def _native_manifest(root, target):
    old = CandidateDB(root)
    target.mkdir()
    values = np.array([np.frombuffer(_immutable_molecular_features.__wrapped__(old.smiles(i),
        False, True, GRAPH_FEATURE_SCHEMA_VERSION)[-1], dtype=np.uint8) for i in range(len(old))])
    path = target / "mechanical_fingerprints.npy"
    np.save(path, values)
    document = {"format": "casmi26-stage4-fold-catalogue-v1", "purpose": "fold_bound_cv_and_deployment",
        "cv_use_allowed": True, "complete": True, "rows": len(old),
        "candidate_db_cv_manifest_sha256": sha256_file(root / "manifest.json"),
        "row_keys_sha256": old.manifest["files"]["keys.npy"]["sha256"], "mechanical_graph": source_bindings(),
        "mechanical_fingerprints": {"path": path.name, "shape": [len(old), 533], "bits": 4263,
            "bitorder": "little", "sha256": sha256_file(path), "size_bytes": path.stat().st_size}}
    manifest = target / "fold_embeddings_manifest.json"
    manifest.write_text(json.dumps(document))
    return manifest


@pytest.fixture
def inputs(tmp_path):
    source = tmp_path / "old.smi"
    source.write_text("\n".join((ASPIRIN, CAFFEINE, GLUCOSE)) + "\n")
    root = tmp_path / "old"
    manifest = build_candidate_db([SourceSpec(**_spec(source, "coconut"))], root)
    # Emulate the historical serialized-property mass bug in a sorted base
    # table. Its immutable overlay fixes this physical mass before merging.
    old = CandidateDB(root)
    key = canonicalize_smiles_to_ik14(CAFFEINE)
    index = int(np.flatnonzero(old.keys == key.encode())[0])
    actual_mass = float(old.masses[index])
    original_fp = old.fingerprints[index].tobytes()
    old_np = float(old.np_likeness[index])
    text = old.smiles(index)
    formula = pq.read_table(root / "structures.parquet")["molecular_formula"][index].as_py()
    del old
    masses = np.load(root / "masses.npy", mmap_mode="r+")
    masses[index] = actual_mass + 20
    masses.flush()
    del masses
    manifest["files"]["masses.npy"]["sha256"] = sha256_file(root / "masses.npy")
    (root / "manifest.json").write_text(json.dumps(manifest))
    native_manifest = _native_manifest(root, tmp_path / "old_native")
    overlay = {"format": "casmi26-canonical-catalogue-properties-overlay-v1",
        "base_catalog_manifest_sha256": sha256_file(root / "manifest.json"), "candidate_count": 3,
        "rdkit_version": "2026.03.3", "audit_summary_sha256": "a" * 64, "correction_count": 1,
        "fingerprint_bytes_per_row": 533, "fingerprint_bitorder": "little", "rows": [{
            "catalog_row_id": index, "key": key, "old_mass": actual_mass + 20, "new_mass": actual_mass,
            "smiles_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "old_fingerprint_sha256": hashlib.sha256(original_fp).hexdigest(),
            "new_fingerprint_sha256": hashlib.sha256(original_fp).hexdigest(),
            "new_fingerprint_hex": original_fp.hex(), "old_np_likeness": old_np,
            "new_np_likeness": .5, "old_formula": formula, "new_formula": formula}]}
    overlay_path = tmp_path / "properties.json"
    overlay_path.write_text(json.dumps(overlay))
    chemistry = CandidateChemistry()
    public_rows = []
    for cid, smiles in ((11, CAFFEINE), (22, CAFFEINE), (33, NEW)):
        record = chemistry.canonicalize(smiles)
        public_rows.append({"cid": cid, KEY: record[KEY], "normalized_smiles": record["smiles"],
            "exact_neutral_mass": record["mass"], "molecular_formula": record["formula"]})
    public_path = tmp_path / "pubchem_structures.parquet"
    pq.write_table(pa.Table.from_pylist(public_rows), public_path)
    spec_path = tmp_path / "pubchem_source.json"
    spec_path.write_text(json.dumps(_spec(public_path, "pubchem", smiles_column="normalized_smiles", format="parquet")))
    prior = tmp_path / "prior.tsv"
    prior.write_text("tautomer_inchikey14\tpubchem_pmid_count\tpubchem_log1p_pmid_count\n"
        + "\n".join(f"{r[KEY]}\t{count}\t{np.log1p(count):.16g}" for r, count in
            ((public_rows[0], 7), (public_rows[-1], 0))) + "\n")
    return dict(base_catalogue=root, base_manifest_sha256=sha256_file(root / "manifest.json"),
        base_mechanical_manifest=native_manifest, base_mechanical_manifest_sha256=sha256_file(native_manifest),
        properties_overlay=overlay_path, properties_overlay_sha256=sha256_file(overlay_path),
        pubchem_structures=public_path, pubchem_structures_sha256=sha256_file(public_path),
        pubchem_source_spec=spec_path, pmid_prior=prior, pmid_prior_sha256=sha256_file(prior),
        output=tmp_path / "new", workers=1, batch_size=2)


def test_corrected_merge_reuses_old_fps_sorts_all_rows_and_preserves_alias_counts(inputs):
    root = inputs["base_catalogue"]
    hashes = {p.name: sha256_file(p) for p in root.iterdir()}
    manifest = merge_catalogue(**inputs)
    assert {p.name: sha256_file(p) for p in root.iterdir()} == hashes
    new = CandidateDB(inputs["output"])
    old = CandidateDB(root)
    assert len(new) == manifest["rows"] == 4
    assert manifest["counts"]["candidate_raw_fingerprints_reused_old_rows"] == 3
    assert manifest["counts"]["candidate_raw_fingerprints_fresh_new_rows"] == 1
    assert manifest["embeddings"] is None
    assert np.all(np.diff(new.masses) >= 0)
    old_to_new = np.load(inputs["output"] / "old_to_new_row_ids.npy")
    new_to_old = np.load(inputs["output"] / "new_to_old_row_ids.npy")
    assert np.array_equal(new.keys[old_to_new], old.keys)
    assert np.array_equal(new.fingerprints[old_to_new], old.fingerprints)
    assert np.array_equal(new_to_old[old_to_new], np.arange(3))
    caffeine = int(np.flatnonzero(new.keys == canonicalize_smiles_to_ik14(CAFFEINE).encode())[0])
    fresh = int(np.flatnonzero(new.keys == canonicalize_smiles_to_ik14(NEW).encode())[0])
    assert new.masses[caffeine] < new.masses[fresh]
    assert float(new.np_likeness[caffeine]) == .5
    assert new.source_flags[caffeine] == SOURCE_FLAGS["coconut"] | SOURCE_FLAGS["pubchem"]
    assert new.source_flags[fresh] == SOURCE_FLAGS["pubchem"]
    assert not np.any(new.source_flags & SOURCE_FLAGS["hmdb"])
    aliases = pl.read_parquet(inputs["output"] / "pubchem_cid_aliases.parquet")
    assert len(aliases) == 3 and aliases.filter(pl.col("cid").is_in([11, 22]))["new_catalog_row_id"].n_unique() == 1
    counts = np.load(inputs["output"] / "pubchem_pmid_count.npy")
    available = np.load(inputs["output"] / "pubchem_pmid_available.npy")
    assert counts[caffeine] == 7 and available[caffeine] == 1
    assert counts[fresh] == 0 and available[fresh] == 1
    assert available.sum() == 2
    assert manifest["formula_mass_verification"]["formula_mass_rows_checked"] == 3


def test_missing_correction_cannot_silently_reintroduce_old_mass_bug(inputs):
    path = inputs["properties_overlay"]
    overlay = json.loads(path.read_text())
    overlay["rows"] = []
    overlay["correction_count"] = 0
    path.write_text(json.dumps(overlay))
    inputs["properties_overlay_sha256"] = sha256_file(path)
    with pytest.raises(ValueError, match="mass overlay"):
        merge_catalogue(**inputs)
    assert not inputs["output"].exists()


def test_unreviewed_source_refused_without_output_or_old_modification(inputs):
    path = inputs["pubchem_source_spec"]
    source = json.loads(path.read_text())
    source["license_reviewed"] = False
    path.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="reviewed"):
        merge_catalogue(**inputs)
    assert not inputs["output"].exists()


def test_existing_output_or_output_inside_old_catalogue_is_refused(inputs):
    inputs["output"] = inputs["base_catalogue"] / "nested"
    with pytest.raises(ValueError, match="inside an input"):
        merge_catalogue(**inputs)
    assert not inputs["output"].exists()


def test_duplicate_or_inconsistent_pmid_union_is_refused(inputs):
    path = inputs["pmid_prior"]
    lines = path.read_text().splitlines()
    path.write_text("\n".join([*lines, lines[-1]]) + "\n")
    with pytest.raises(ValueError, match="one complete"):
        _load_prior(path, sha256_file(path))
    path.write_text("\n".join([lines[0], lines[1].rsplit("\t", 1)[0] + "\t8"]) + "\n")
    with pytest.raises(ValueError, match="actual count"):
        _load_prior(path, sha256_file(path))


def test_parquet_prior_matches_tsv_and_existing_release_is_immutable(inputs):
    prior = _load_prior(inputs["pmid_prior"], inputs["pmid_prior_sha256"])
    target = inputs["pmid_prior"].with_suffix(".parquet")
    prior.write_parquet(target)
    assert _load_prior(target, sha256_file(target)).equals(prior)
    inputs["pmid_prior"] = target
    inputs["pmid_prior_sha256"] = sha256_file(target)
    merge_catalogue(**inputs)
    with pytest.raises(ValueError, match="existing releases"):
        merge_catalogue(**inputs)


def test_overlapping_only_release_has_no_fresh_chemistry(inputs, monkeypatch):
    path = inputs["pubchem_structures"]
    table = pl.read_parquet(path).filter(pl.col("cid") != 33)
    table.write_parquet(path)
    inputs["pubchem_structures_sha256"] = sha256_file(path)
    source_path = inputs["pubchem_source_spec"]
    source = json.loads(source_path.read_text())
    source["sha256"] = inputs["pubchem_structures_sha256"]
    source_path.write_text(json.dumps(source))
    prior_path = inputs["pmid_prior"]
    lines = prior_path.read_text().splitlines()
    prior_path.write_text("\n".join(lines[:2]) + "\n")
    inputs["pmid_prior_sha256"] = sha256_file(prior_path)
    def forbidden(*args, **kwargs):
        raise AssertionError("Shared old identities must never be re-encoded chemically")
    monkeypatch.setattr("src.retrieval.stage5_catalog_builder._new_rows", forbidden)
    manifest = merge_catalogue(**inputs)
    assert manifest["rows"] == 3
    assert manifest["counts"]["candidate_raw_fingerprints_fresh_new_rows"] == 0


def test_real_two_worker_new_chemistry_matches_serial_mechanics(inputs):
    first = merge_catalogue(**inputs)
    first_root = inputs["output"]
    inputs["output"] = first_root.with_name("parallel")
    inputs["workers"] = 2
    second = merge_catalogue(**inputs)
    for name in ("masses.npy", "fingerprints.npy", "keys.npy", "source_flags.npy", "np_likeness.npy",
            "pubchem_pmid_count.npy", "pubchem_pmid_available.npy", "old_to_new_row_ids.npy"):
        assert first["files"][name] == second["files"][name]


def _enol_native_case(inputs):
    """Actual RDKit enol bits differ before/after the model's Canonicalize.

    The tiny historical-style CandidateDB stores its literal enol and direct
    Morgan/MACCS bits. Its model-native matrix uses the *actual* frozen helper,
    not arbitrary bit flips or an assumption that both matrices coincide.
    """
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from src.data.stage3_graph_cache import _encode
    root = inputs["output"].parent
    text = "CC(O)=CC(=O)c1ccccc1"
    mol = Chem.MolFromSmiles(text)
    chemistry = CandidateChemistry()
    raw_fp, np_score = chemistry.features(mol)
    native_graph = _immutable_molecular_features.__wrapped__(text, False, True, GRAPH_FEATURE_SCHEMA_VERSION)
    assert raw_fp != native_graph[-1]
    source = root / "authored_enol.smi"
    source.write_text(text + "\n")
    source_spec = SourceSpec(**_spec(source, "coconut"))
    source_spec.validate()
    base = root / "enol_old"
    base.mkdir()
    key = canonicalize_smiles_to_ik14(text)
    formula = rdMolDescriptors.CalcMolFormula(mol)
    actual_mass = rdMolDescriptors.CalcExactMolWt(mol)
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE molecules(key TEXT PRIMARY KEY,smiles TEXT,mass REAL,formula TEXT,flags INTEGER,np_score REAL,fp BLOB)")
    con.execute("INSERT INTO molecules VALUES(?,?,?,?,?,?,?)", (key, text, actual_mass + 20, formula, 2, np_score, raw_fp))
    manifest = _export(con, base, [source_spec], Counter({"authored_old_rows": 1}))
    con.close()
    manifest["development_record_limit"] = None
    (base / "manifest.json").write_text(json.dumps(manifest))
    native_manifest = _native_manifest(base, root / "enol_native")
    native_doc = json.loads(native_manifest.read_text())
    props = {"format": CanonicalMassOverlay.FORMAT, "base_catalog_manifest_sha256": sha256_file(base / "manifest.json"),
        "candidate_count": 1, "rdkit_version": "2026.03.3", "audit_summary_sha256": "a" * 64,
        "correction_count": 1, "fingerprint_bytes_per_row": 533, "fingerprint_bitorder": "little", "rows": [{
            "catalog_row_id": 0, "key": key, "old_mass": actual_mass + 20, "new_mass": actual_mass,
            "smiles_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "old_fingerprint_sha256": hashlib.sha256(raw_fp).hexdigest(),
            "new_fingerprint_sha256": hashlib.sha256(raw_fp).hexdigest(), "new_fingerprint_hex": raw_fp.hex(),
            "old_np_likeness": float(np.float16(np_score)), "new_np_likeness": float(np.float16(np_score)),
            "old_formula": formula, "new_formula": formula}]}
    directory = root / "enol_overlay"
    directory.mkdir()
    properties = directory / "properties.json"
    properties.write_text(json.dumps(props))
    project = Path(__file__).resolve().parents[1]
    scientific_sources = ("src/chemistry/official_identity.py", "src/models/jestr_mist_retriever.py", "src/pipeline/stage3.py",
        "src/pipeline/stage3_evaluation.py", "src/pipeline/stage3_gpu_scoring.py",
        "src/retrieval/catalog_embeddings.py", "src/retrieval/stage4_embeddings.py")
    sources = {name: sha256_file(project / name) for name in scientific_sources}
    proof = {"format": "casmi26-canonical-model-native-mechanics-proof-v1",
        "fingerprint_policy": "frozen_model_mechanics_retained_v1",
        "base_catalog_manifest_sha256": props["base_catalog_manifest_sha256"],
        "base_embedding_manifest_sha256": sha256_file(native_manifest), "property_audit_overlay_sha256": sha256_file(properties),
        "index_mechanical_fingerprints_sha256": native_doc["mechanical_fingerprints"]["sha256"],
        "actual_checked_rows": 1, "native_fingerprint_equal_index_rows": 1, "graph_components_equal_original_producer_rows": 1,
        "index_mechanical_fingerprints_full_sha_verified_this_run": True, "all_base_vectors_retained": True,
        "all_base_index_files_unmodified": True, "trained_weights_unmodified": True,
        "molecular_forward_executed": False, "cuda_inference_executed": False, "vector_patch_required": False,
        "sources": sources, "producer_source_sha256": hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest(),
        "row_checks": [{"catalog_row_id": 0, "smiles_sha256": props["rows"][0]["smiles_sha256"],
            "native_fingerprint_sha256": hashlib.sha256(native_graph[-1]).hexdigest(),
            "index_fingerprint_sha256": hashlib.sha256(native_graph[-1]).hexdigest(),
            "native_graph_sha256": hashlib.sha256(_encode(native_graph)).hexdigest(),
            "native_fp_equals_original_index": True, "graph_components_equal_original_producer": True}]}
    producer = directory / "producer.json"
    producer.write_text(json.dumps(proof))
    wrapper = directory / "runtime_properties.json"
    wrapper.write_text(json.dumps({"format": CanonicalMassOverlay.RUNTIME_FORMAT,
        "fingerprint_policy": "frozen_model_mechanics_retained_v1", "embedding_patches": {},
        "properties": {"path": properties.name, "sha256": sha256_file(properties)},
        "producer_proof": {"path": producer.name, "sha256": sha256_file(producer)}}))
    return {**inputs, "base_catalogue": base, "base_manifest_sha256": props["base_catalog_manifest_sha256"],
        "base_mechanical_manifest": native_manifest, "base_mechanical_manifest_sha256": sha256_file(native_manifest),
        "properties_overlay": wrapper, "properties_overlay_sha256": sha256_file(wrapper)}, raw_fp, native_graph[-1]


def test_retained_native_overlay_validates_actual_native_not_distinct_raw_candidate_fingerprints(inputs):
    args, raw, native = _enol_native_case(inputs)
    base = CandidateDB(args["base_catalogue"])
    assert base.fingerprints[0].tobytes() == raw and raw != native
    # This is the actual failure seen remotely: raw CandidateDB bits cannot
    # satisfy a retained-*native* row proof.
    with pytest.raises(ValueError, match="another mechanical fingerprint row"):
        CanonicalMassOverlay(args["properties_overlay"], args["properties_overlay_sha256"],
            base_manifest_sha256=args["base_manifest_sha256"], masses=base.masses, keys=base.keys,
            smiles_reader=base.smiles, fingerprints=base.fingerprints, np_likeness=base.np_likeness)
    original = {p: sha256_file(p) for root in (args["base_catalogue"], args["base_mechanical_manifest"].parent,
        args["properties_overlay"].parent) for p in root.iterdir()}
    manifest = merge_catalogue(**args)
    new = CandidateDB(args["output"])
    old_to_new = np.load(args["output"] / "old_to_new_row_ids.npy")
    assert new.fingerprints[old_to_new[0]].tobytes() == raw
    assert new.fingerprints[old_to_new[0]].tobytes() != native
    assert manifest["stage5_base_native_mechanical_binding"]["fingerprints_sha256"] != manifest["stage5_base_native_mechanical_binding"]["raw_candidate_fingerprints_sha256"]
    assert manifest["candidate_fingerprint_role"] == "raw_candidate_structure_bits_not_relabelled_as_model_native"
    assert {p: sha256_file(p) for p in original} == original


@pytest.mark.parametrize("field", ["row_keys_sha256", "candidate_db_cv_manifest_sha256", "mechanical_graph", "shape", "native_bytes"])
def test_native_mechanical_producer_wrong_key_catalogue_source_shape_or_bytes_is_refused(inputs, field):
    path = inputs["base_mechanical_manifest"]
    doc = json.loads(path.read_text())
    if field == "mechanical_graph":
        doc[field]["helper_source_sha256"] = "0" * 64
    elif field == "shape":
        doc["mechanical_fingerprints"]["shape"] = [2, 533]
    elif field == "native_bytes":
        fp = path.parent / doc["mechanical_fingerprints"]["path"]
        values = np.load(fp, mmap_mode="r+")
        values[0, 0] ^= 1
        values.flush()
        del values
    else:
        doc[field] = "0" * 64
    path.write_text(json.dumps(doc))
    inputs["base_mechanical_manifest_sha256"] = sha256_file(path)
    with pytest.raises(ValueError):
        merge_catalogue(**inputs)
    assert not inputs["output"].exists()


def test_native_runtime_proof_must_bind_the_exact_supplied_producer_manifest(inputs):
    args, _, _ = _enol_native_case(inputs)
    path = args["base_mechanical_manifest"]
    data = json.loads(path.read_text())
    data["authored_revision_marker"] = "a different manifest even with identical fingerprint bytes"
    path.write_text(json.dumps(data))
    args["base_mechanical_manifest_sha256"] = sha256_file(path)
    with pytest.raises(ValueError, match="another actual mechanical producer"):
        merge_catalogue(**args)
    assert not args["output"].exists()

