"""Mechanical identity cache integrity and reuse, with no learned features."""
import json

import polars as pl
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from src.chemistry.official_identity import canonicalize_smiles_to_ik14
from src.data.stage3_identity_cache import build_identity_cache, load_identity_cache
from src.pipeline.stage3 import audit_fold_training
from src.utils.artifacts import sha256_file


def _metadata(path):
    smiles = ["CCO", "OCC", "c1ccccc1"]
    pl.DataFrame({"row_id": [0, 1, 2], "normalized_smiles": smiles,
        "tautomer_inchikey14": [canonicalize_smiles_to_ik14(s) for s in smiles],
        "is_clean": [True, True, True], "spectrum_fingerprint": ["p0", "p1", "p2"],
        "ingest_lib": ["enveda-180", "gnps", "gnps"],
        "instrument_type": ["timsTOF", "qtof", "qtof"]}).write_parquet(path)


def test_parallel_cache_matches_literal_official_identity_and_neutral_attributes(tmp_path):
    metadata, output = tmp_path / "meta.parquet", tmp_path / "cache"
    _metadata(metadata)
    report = build_identity_cache(metadata, output, workers=2, batch_size=1)
    assert report["rows"] == 3 and not report["learned_features"] and not report["fold_roles_used"]
    cache = load_identity_cache(output, metadata)
    for smile in ["CCO", "OCC", "c1ccccc1"]:
        assert cache[smile]["official_key"] == canonicalize_smiles_to_ik14(smile)
        assert cache[smile]["exact_mass"] == pytest.approx(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(smile)))
    assert cache["CCO"]["official_key"] == cache["OCC"]["official_key"]
    assert build_identity_cache(metadata, output, workers=1)["identities_sha256"] == report["identities_sha256"]


def test_cache_rejects_changed_metadata_method_or_output(tmp_path):
    metadata, output = tmp_path / "meta.parquet", tmp_path / "cache"
    _metadata(metadata)
    build_identity_cache(metadata, output, workers=1)
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest_path.write_text(json.dumps({**manifest, "identity_method": "other"}))
    with pytest.raises(ValueError, match="method/source/RDKit"):
        load_identity_cache(output, metadata)
    manifest_path.write_text(json.dumps(manifest))
    with (output / "identities.parquet").open("ab") as stream:
        stream.write(b"modified")
    with pytest.raises(ValueError, match="output hash"):
        load_identity_cache(output, metadata)
    pl.read_parquet(metadata).head(1).write_parquet(tmp_path / "changed.parquet")
    with pytest.raises(ValueError, match="metadata provenance"):
        load_identity_cache(output, tmp_path / "changed.parquet")


def test_fold_audit_reuses_cached_key_mass_formula_without_any_canonicalize(tmp_path, monkeypatch):
    metadata, output = tmp_path / "meta.parquet", tmp_path / "cache"
    _metadata(metadata)
    build_identity_cache(metadata, output, workers=1)
    fold = tmp_path / "fold_0"
    fold.mkdir()
    pl.DataFrame({"row_id": [2]}).write_parquet(fold / "train_indices.parquet")
    pl.DataFrame({"row_id": [0], "molecule_id": ["q"]}).write_parquet(fold / "query_indices.parquet")
    pl.DataFrame({"normalized_smiles": ["CCO"], "tautomer_inchikey14": [canonicalize_smiles_to_ik14("CCO")],
                  "novelty_class": [2], "molecule_id": ["q"]}).write_parquet(fold / "ground_truth.parquet")
    import src.pipeline.stage3 as stage3
    from rdkit.Chem.MolStandardize import rdMolStandardize
    def forbidden(*args, **kwargs):
        raise AssertionError("Mechanical identity was recomputed instead of using verified cache")
    monkeypatch.setattr(stage3, "canonicalize_smiles_to_ik14", forbidden)
    monkeypatch.setattr(rdMolStandardize, "TautomerEnumerator", forbidden)
    molecules, audit = audit_fold_training(metadata, fold, identity_cache_path=output)
    assert len(molecules) == 1 and molecules[0].formula == "C6H6"
    assert audit["identity_cache_manifest_sha256"] == sha256_file(output / "manifest.json")
