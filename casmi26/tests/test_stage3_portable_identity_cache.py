"""Portable identity proof and literal-candidate parity without training assets."""
import json
from pathlib import Path
import shutil

import polars as pl
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from src.chemistry import official_identity
from src.data import stage3_identity_cache
from src.data.stage3_portable_identity_cache import (
    PortableIdentityCache, build_portable_identity_cache, load_portable_identity_cache,
)
from src.pipeline.stage3_evaluation import Candidate, FoldCandidatePolicy, OriginalCandidateCatalogue, candidate_from_smiles
from src.utils.artifacts import sha256_file

SMILES = ("CCO", "C=C(O)C", "CC(C)=O", "CCO.O", "C=C(O[2H])C", "C[C@H](O)C(=O)O")


def _mass(smiles):
    return float(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(smiles)))


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    root = tmp_path_factory.mktemp("portable_source")
    metadata, cache = root / "metadata.parquet", root / "identity_cache"
    pl.DataFrame({"normalized_smiles": list(SMILES), "training_label": ["never export"] * len(SMILES)}).write_parquet(metadata)
    stage3_identity_cache.build_identity_cache(metadata, cache, workers=1)
    return metadata, cache


@pytest.fixture
def portable_files(tmp_path, source):
    original, portable = tmp_path / "original.parquet", tmp_path / "portable"
    # The historical key column is intentionally wrong. Only exact strings in
    # the verified source map may supply the portable official identities.
    structures = [*SMILES, "CCO"]
    pl.DataFrame({"normalized_smiles": structures,
                  "exact_neutral_mass": [_mass(s) + (.002 if "@" in s else 0.) for s in structures],
                  "tautomer_inchikey14": ["WRONGNAMESPACE"] * len(structures)}).write_parquet(original)
    manifest = build_portable_identity_cache(original, source[1], source[0], portable)
    return original, portable, manifest


def test_portable_derives_only_verified_exact_keys_and_binds_full_assets(portable_files, source):
    original, directory, proof = portable_files
    frame = pl.read_parquet(directory / "identities.parquet")
    assert frame.columns == ["normalized_smiles", "official_key"] and frame.height == len(SMILES)
    assert set(frame["normalized_smiles"]) == set(SMILES)
    assert proof["original_candidates_sha256"] == sha256_file(original)
    assert proof["metadata_sha256"] == sha256_file(source[0])
    assert proof["source_cache_manifest_sha256"] == sha256_file(source[1] / "manifest.json")
    assert proof["source_cache_identities_sha256"] == sha256_file(source[1] / "identities.parquet")
    assert proof["identities_sha256"] == sha256_file(directory / "identities.parquet")
    assert proof["original_rows"] == 7 and proof["rows"] == 6 and proof["duplicate_exact_inputs"] == 1
    assert proof["unique_official_keys"] == len(set(frame["official_key"]))
    assert not proof["learned_features"] and not proof["fold_roles_used"]
    assert build_portable_identity_cache(original, source[1], source[0], directory) == proof
    serialized = (directory / "manifest.json").read_text()
    assert "training_label" not in serialized and "never export" not in serialized


def test_runtime_needs_only_original_and_portable_assets_with_exact_candidate_parity(portable_files, monkeypatch):
    original, directory, _ = portable_files
    baseline = OriginalCandidateCatalogue(original)
    def forbidden(*args, **kwargs):
        pytest.fail("Portable runtime must not read training metadata or canonicalize known strings")
    monkeypatch.setattr(stage3_identity_cache, "load_identity_cache", forbidden)
    cache = load_portable_identity_cache(directory, original)
    official_identity._canonicalize_cached.cache_clear()
    monkeypatch.setattr(official_identity, "canonicalize_smiles_to_ik14", forbidden)
    result = OriginalCandidateCatalogue(original, identity_cache=cache)
    assert result.candidates == baseline.candidates and result.keys == baseline.keys
    assert (result.masses == baseline.masses).all()
    isotope = next(c for c in result.candidates if "[2H]" in c.smiles)
    assert isotope.formula == "C3H6O" and isotope.exact_mass == _mass(isotope.smiles)
    assert next(c for c in result.candidates if "@" in c.smiles).exact_mass == _mass(SMILES[-1]) + .002
    assert official_identity._canonicalize_cached.cache_info().currsize == 0
    with pytest.raises(TypeError):
        cache._keys["CCO"] = "SPOOFEDKEYXXXX"
    report = cache.report()
    assert report["hits"] == 7 and report["misses"] == 0
    assert report["identity_cache_manifest_sha256"] == sha256_file(directory / "manifest.json")


def test_unknown_literal_fallback_and_key_spoof_rejection(portable_files, tmp_path, monkeypatch):
    original, directory, _ = portable_files
    cache = load_portable_identity_cache(directory, original)
    expected = candidate_from_smiles("CCN")
    literal, calls = official_identity.canonicalize_smiles_to_ik14, []
    def counted(smiles):
        calls.append(smiles)
        return literal(smiles)
    monkeypatch.setattr(official_identity, "canonicalize_smiles_to_ik14", counted)
    assert candidate_from_smiles("CCN", identity_cache=cache) == expected
    assert calls == ["CCN"] and cache.report()["misses"] == 1
    fold = tmp_path / "fold"
    fold.mkdir()
    ethanol = candidate_from_smiles("CCO", identity_cache=cache)
    pl.DataFrame({"tautomer_inchikey14": [ethanol.key]}).write_parquet(fold / "forbidden_candidate_keys.parquet")
    pl.DataFrame({"normalized_smiles": ["CCO"], "novelty_class": [3]}).write_parquet(fold / "ground_truth.parquet")
    policy = FoldCandidatePolicy(fold, identity_cache=cache)
    assert not policy.permits(ethanol)
    fake = Candidate("CCO", "SPOOFEDKEYXXXX", ethanol.exact_mass, ethanol.formula)
    with pytest.raises(ValueError, match="serialized official identity"):
        policy.permits(fake)
    with pytest.raises(TypeError, match="verified evaluation identity cache"):
        candidate_from_smiles("CCO", identity_cache={"CCO": ethanol.key})


def test_final_submission_still_calls_literal_official_boundary_without_lru_prefill(portable_files, monkeypatch):
    from src.inference import submission
    original, directory, _ = portable_files
    cache = load_portable_identity_cache(directory, original)
    official_identity._canonicalize_cached.cache_clear()
    candidate = candidate_from_smiles(SMILES[4], identity_cache=cache)
    assert official_identity._canonicalize_cached.cache_info().currsize == 0
    literal, calls = official_identity.canonicalize_smiles_to_ik14, []
    def counted(smiles):
        calls.append(smiles)
        return literal(smiles)
    monkeypatch.setattr(submission, "canonicalize_smiles_to_ik14", counted)
    result = submission.validate_submission([{"molecule_id": "actual-current-id", "smiles": candidate.smiles}],
                                            ["actual-current-id"])
    assert result["all_passed"] and result["assertions_count"] == 10
    assert calls == [candidate.smiles] and official_identity._canonicalize_cached.cache_info().currsize == 1


@pytest.mark.parametrize("field,value", [("identity_method", "legacy-Enum-PickCanonical"),
    ("rdkit_version", "wrong"), ("official_identity_source_sha256", "0" * 64),
    ("source_cache_implementation_sha256", "0" * 64), ("portable_cache_implementation_sha256", "0" * 64),
    ("catalogue_dedup_policy", "arbitrary"), ("source_cache_manifest_sha256", "invalid")])
def test_portable_rejects_wrong_namespace_sources_and_proof(portable_files, field, value):
    original, directory, proof = portable_files
    (directory / "manifest.json").write_text(json.dumps({**proof, field: value}))
    with pytest.raises(ValueError, match="binding changed|semantics|provenance hashes"):
        load_portable_identity_cache(directory, original)


def test_portable_rejects_output_corruption_and_changed_original(portable_files):
    original, directory, _ = portable_files
    original_bytes = original.read_bytes()
    with original.open("ab") as output:
        output.write(b"changed")
    with pytest.raises(ValueError, match="original candidate asset changed"):
        load_portable_identity_cache(directory, original)
    original.write_bytes(original_bytes)
    with (directory / "identities.parquet").open("ab") as output:
        output.write(b"changed")
    with pytest.raises(ValueError, match="output hash mismatch"):
        load_portable_identity_cache(directory, original)


def test_portable_rejects_runtime_rdkit_change_even_on_hits(portable_files, monkeypatch):
    original, directory, _ = portable_files
    cache = load_portable_identity_cache(directory, original)
    import rdkit
    monkeypatch.setattr(rdkit, "__version__", "changed")
    with pytest.raises(RuntimeError, match="required for official scoring"):
        cache.official_key("CCO")
    with pytest.raises(RuntimeError, match="required for official scoring"):
        PortableIdentityCache(directory, original)


def test_producer_requires_verified_source_coverage_and_unchanged_provenance(tmp_path, source):
    original = tmp_path / "original.parquet"
    pl.DataFrame({"normalized_smiles": ["CCN"], "exact_neutral_mass": [_mass("CCN")],
                  "tautomer_inchikey14": [official_identity.canonicalize_smiles_to_ik14("CCN")]}).write_parquet(original)
    with pytest.raises(ValueError, match="does not cover all exact original inputs"):
        build_portable_identity_cache(original, source[1], source[0], tmp_path / "missing")
    changed = tmp_path / "changed_source"
    shutil.copytree(source[1], changed)
    manifest_path = changed / "manifest.json"
    proof = json.loads(manifest_path.read_text())
    manifest_path.write_text(json.dumps({**proof, "identity_method": "legacy"}))
    with pytest.raises(ValueError, match="method/source/RDKit binding changed"):
        build_portable_identity_cache(original, changed, source[0], tmp_path / "bad_method")


def test_runtime_validates_exact_row_coverage_even_with_updated_table_digest(portable_files):
    import pyarrow.parquet as pq
    original, directory, proof = portable_files
    target = directory / "identities.parquet"
    table = pq.read_table(target).slice(1)
    pq.write_table(table, target, compression="zstd")
    proof.update(identities_sha256=sha256_file(target), identities_size_bytes=target.stat().st_size, rows=table.num_rows)
    (directory / "manifest.json").write_text(json.dumps(proof))
    with pytest.raises(ValueError, match="exact-input coverage/dedup changed"):
        load_portable_identity_cache(directory, original)


@pytest.mark.parametrize("asset", ["original", "identities"])
def test_runtime_rejects_asset_replacement_between_hash_and_decode(portable_files, monkeypatch, asset):
    import pyarrow as pa
    from src.data import stage3_portable_identity_cache as portable
    original, directory, _ = portable_files
    target = original if asset == "original" else directory / "identities.parquet"
    real_read = portable.pq.read_table
    table = real_read(target)
    rows = table.to_pylist()
    if asset == "original":
        rows[0]["exact_neutral_mass"] += 1.
    else:
        rows[0]["official_key"], rows[-1]["official_key"] = rows[-1]["official_key"], rows[0]["official_key"]
    replacement = pa.Table.from_pylist(rows, schema=table.schema)
    replaced = []
    def replace_after_initial_hash(path, *args, **kwargs):
        if Path(path) == target and not replaced:
            replaced.append(True)
            portable.pq.write_table(replacement, target, compression="zstd")
        return real_read(path, *args, **kwargs)
    monkeypatch.setattr(portable.pq, "read_table", replace_after_initial_hash)
    with pytest.raises(ValueError, match="assets changed while loading"):
        load_portable_identity_cache(directory, original)
    assert replaced
