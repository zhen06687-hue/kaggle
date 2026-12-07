"""Real train-only precursor calibration fixtures; no remote or GPU calls."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from src.chemistry.adducts import neutral_mass_to_precursor_mz
from src.data.stage3_identity_cache import (_SCHEMA, _mechanical_identity,
    _source_bindings, CACHE_VERSION)
from src.reranker.metfrag_shield import AsymmetricPPMModel


SUCCESS = "STAGE4_TRAIN_ONLY_PPM_FITS_COMPLETED"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def ppm_script():
    path = Path(__file__).resolve().parents[1] / "scripts/fit_stage4_ppm.py"
    spec = importlib.util.spec_from_file_location("stage4_ppm_script_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def rebuild_identity_cache(fixture):
    """Author the genuine mechanical cache schema with actual RDKit results."""
    directory = fixture.cache
    directory.mkdir(exist_ok=True)
    records = [_mechanical_identity(text) for text in sorted({r["normalized_smiles"] for r in fixture.rows})]
    assert all(row["status"] == "ok" for row in records)
    target = directory / "identities.parquet"
    pq.write_table(pa.Table.from_pylist(records, schema=_SCHEMA), target)
    manifest = {"version": CACHE_VERSION, **_source_bindings(), "metadata_sha256": sha(fixture.metadata),
        "rows": len(records), "invalid_structures": 0, "workers": 1,
        "identities_sha256": sha(target), "identities_size_bytes": target.stat().st_size,
        "learned_features": False, "fold_roles_used": False}
    (directory / "manifest.json").write_text(json.dumps(manifest))


def write_sources(fixture, *, rebind_cache=True):
    pl.DataFrame(fixture.rows).write_parquet(fixture.metadata)
    raw = [{key: value for key, value in row.items() if key not in {
        "row_id", "tautomer_inchikey14", "exact_neutral_mass", "is_clean",
        "canonicalization_valid", "spectrum_fingerprint"}} for row in fixture.rows]
    pl.DataFrame(raw).write_parquet(fixture.raw)
    if rebind_cache:
        rebuild_identity_cache(fixture)


@pytest.fixture
def calibration_data(tmp_path):
    fixture = SimpleNamespace(root=tmp_path, raw=tmp_path / "raw.parquet",
        metadata=tmp_path / "metadata.parquet", cv=tmp_path / "cv", cache=tmp_path / "identities",
        output=tmp_path / "fits", rows=[], keys=[], errors={}, fold_for_key={})
    # Distinct literal neutral structures, with real official identities and masses.
    for index in range(50):
        text = "C" * (index + 2) + "O"
        identity = _mechanical_identity(text)
        key = identity["official_key"]
        assert key and key not in fixture.keys
        fixture.keys.append(key)
        fold, within = divmod(index, 10)
        fixture.fold_for_key[key] = fold
        positive, negative = fold - 2 + within / 10, -2 * (fold - 2) + within / 5
        fixture.errors[key] = {"positive": positive, "negative": negative}
        mass = float(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(text)))
        for polarity, adduct, error in (("positive", "[M+H]+", positive),
                                        ("negative", "[M-H]-", negative)):
            expected = neutral_mass_to_precursor_mz(mass, adduct)
            for repeat in range(2):
                rid = len(fixture.rows)
                fixture.rows.append({"row_id": rid, "normalized_smiles": text,
                    "inchikey14": key, "tautomer_inchikey14": key,
                    "ingest_lib": "enveda-np-examples", "instrument_type": "Bruker timsTOF Pro",
                    "adduct": adduct, "ionization_mode": polarity,
                    "precursor_mz": expected * (1 + error * 1e-6),
                    "precursor_error_ppm": 999999., "exact_neutral_mass": mass,
                    "is_clean": True, "canonicalization_valid": True,
                    "spectrum_fingerprint": f"actual-observation-{rid}",
                    "ms2_mzs": [20., 30.], "ms2_normalized_intensities": [.2, 1.]})
    # A non-NP training-only molecule has no held-out query fold, by design.
    text = "c1ccccc1"
    identity = _mechanical_identity(text)
    mass = float(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(text)))
    fixture.rows.append({**fixture.rows[-1], "row_id": len(fixture.rows),
        "normalized_smiles": text, "inchikey14": identity["official_key"],
        "tautomer_inchikey14": identity["official_key"], "exact_neutral_mass": mass,
        "ingest_lib": "gnps", "precursor_mz": neutral_mass_to_precursor_mz(mass, "[M-H]-"),
        "spectrum_fingerprint": "non-NP-independent-observation"})
    write_sources(fixture)
    for fold in range(5):
        folder = fixture.cv / f"fold_{fold}"
        folder.mkdir(parents=True)
        query = [row for row in fixture.rows if fixture.fold_for_key.get(row["tautomer_inchikey14"]) == fold]
        pl.DataFrame({"row_id": [r["row_id"] for r in query],
            "molecule_id": [f"cv{fold}-{r['tautomer_inchikey14']}" for r in query]}).write_parquet(folder / "query_indices.parquet")
        pl.DataFrame({"row_id": [r["row_id"] for r in fixture.rows if r not in query]}).write_parquet(folder / "train_indices.parquet")
        # Reading validation ground-truth structures is unnecessary and forbidden
        # by this fixture: identity/fold membership comes from query row joins.
        (folder / "ground_truth.parquet").write_bytes(b"not-a-parquet-label-file")
    return fixture


def fit(module, fixture, **kwargs):
    return module.fit_stage4_ppm(fixture.raw, fixture.metadata, fixture.cv, fixture.cache,
        fixture.output, **kwargs)


def read_model(fixture, fold=None):
    name = "production" if fold is None else f"fold_{fold}"
    return json.loads((fixture.output / name / "ppm_model.json").read_text())


def assert_closed(module, fixture):
    try:
        result = fit(module, fixture)
    except (ValueError, TypeError, KeyError):
        return
    assert result.get("status") != SUCCESS
    assert result.get("full_five_fold_and_production_fit_completed") is not True


def test_real_signed_positive_negative_fit_roundtrips_and_original_index_binding(ppm_script, calibration_data):
    data = calibration_data
    before = {str(p): sha(p) for p in data.cv.rglob("*.parquet")}
    result = fit(ppm_script, data)
    assert result["status"] == SUCCESS
    assert result["full_five_fold_and_production_fit_completed"] is True
    for fold in range(5):
        report = read_model(data, fold)
        expected_sha = sha(data.cv / f"fold_{fold}" / "train_indices.parquet")
        model = AsymmetricPPMModel.from_report(report, expected_training_manifest_sha256=expected_sha,
            required_excluded_folds=[fold])
        selected = [key for key in data.keys if data.fold_for_key[key] != fold]
        assert model.molecules == 40
        for polarity in ("positive", "negative"):
            assert model.by_polarity[polarity]["location_ppm"] == pytest.approx(
                np.mean([data.errors[key][polarity] for key in selected]), abs=1e-7)
        assert model.location_ppm == pytest.approx(np.mean([
            np.mean(list(data.errors[key].values())) for key in selected]), abs=1e-7)
        assert isinstance(report["diagnostics"]["fit_audit"], dict)
    production = read_model(data)
    expected = sha(data.output / "private/production_training_indices.parquet")
    model = AsymmetricPPMModel.from_report(production, expected_training_manifest_sha256=expected)
    assert model.purpose == "production_all_clean" and not model.excluded_folds
    assert model.molecules == 50
    assert model.location_ppm == pytest.approx(np.mean([
        np.mean(list(data.errors[key].values())) for key in data.keys]), abs=1e-7)
    assert before == {str(p): sha(p) for p in data.cv.rglob("*.parquet")}
    public = json.dumps({"summary": result, "models": [read_model(data, f) for f in range(5)] + [production]})
    assert all(key not in public for key in data.keys)
    assert all(row["normalized_smiles"] not in public for row in data.rows if len(row["normalized_smiles"]) > 8)
    assert "test.parquet" not in public


def test_held_out_observed_error_cannot_change_its_fold_fit(ppm_script, calibration_data):
    data = calibration_data
    fit(ppm_script, data)
    baseline = read_model(data, 0)
    original_production_location = read_model(data)["location_ppm"]
    data.output = data.root / "changed_fits"
    for row in data.rows:
        if data.fold_for_key.get(row["tautomer_inchikey14"]) == 0:
            row["precursor_mz"] *= 1 + 35e-6
    write_sources(data)
    fit(ppm_script, data)
    changed = read_model(data, 0)
    for field in ("location_ppm", "sigma_left_ppm", "sigma_right_ppm", "by_polarity", "molecules"):
        assert changed[field] == baseline[field]
    assert read_model(data)["location_ppm"] != original_production_location


def test_repeated_spectra_are_molecule_balanced_not_frequency_weighted(ppm_script, calibration_data):
    data = calibration_data
    repeated = copy.deepcopy(data.rows[0])
    for _ in range(30):
        row = {**repeated, "row_id": len(data.rows), "spectrum_fingerprint": f"replicate-{len(data.rows)}"}
        data.rows.append(row)
    write_sources(data)
    for fold in range(1, 5):
        path = data.cv / f"fold_{fold}" / "train_indices.parquet"
        old = pl.read_parquet(path)["row_id"].to_list()
        pl.DataFrame({"row_id": old + list(range(201, len(data.rows)))}).write_parquet(path)
    fit(ppm_script, data)
    production = read_model(data)
    assert production["location_ppm"] == pytest.approx(np.mean([
        np.mean(list(data.errors[key].values())) for key in data.keys]), abs=1e-7)
    assert production["molecules"] == 50


@pytest.mark.parametrize("kind", ["train_query_overlap", "unknown_query_row", "cross_fold_alias", "unclean_train_row", "exact_spectrum_alias"])
def test_actual_fold_membership_and_alias_audits_fail_closed(ppm_script, calibration_data, kind):
    data = calibration_data
    if kind == "train_query_overlap":
        path = data.cv / "fold_0/train_indices.parquet"
        pl.concat([pl.read_parquet(path), pl.DataFrame({"row_id": [0]})]).write_parquet(path)
    elif kind == "unknown_query_row":
        path = data.cv / "fold_0/query_indices.parquet"
        frame = pl.read_parquet(path)
        pl.concat([frame, pl.DataFrame({"row_id": [len(data.rows) + 10], "molecule_id": ["missing"]})]).write_parquet(path)
    elif kind == "cross_fold_alias":
        second = data.keys[10]
        for row in data.rows:
            if row["tautomer_inchikey14"] == second:
                row["inchikey14"] = data.keys[0]
        write_sources(data)
    elif kind == "unclean_train_row":
        data.rows[40]["is_clean"] = False
        write_sources(data)
    else:
        data.rows[40]["spectrum_fingerprint"] = data.rows[0]["spectrum_fingerprint"]
        write_sources(data)
    assert_closed(ppm_script, data)


def test_cache_bytes_and_metadata_binding_are_actually_verified(ppm_script, calibration_data):
    data = calibration_data
    path = data.cache / "identities.parquet"
    content = bytearray(path.read_bytes()); content[len(content) // 2] ^= 1; path.write_bytes(content)
    assert_closed(ppm_script, data)


def test_stale_identity_cache_metadata_hash_is_rejected(ppm_script, calibration_data):
    data = calibration_data
    data.rows[0]["precursor_error_ppm"] = -123456.
    write_sources(data, rebind_cache=False)
    assert_closed(ppm_script, data)


def test_original_literal_mass_not_cached_tautomer_mass_fits(ppm_script, calibration_data):
    data = calibration_data
    path = data.cache / "identities.parquet"
    frame = pl.read_parquet(path).with_columns((pl.col("exact_mass") + 5.).alias("exact_mass"))
    frame.write_parquet(path)
    manifest_path = data.cache / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.update(identities_sha256=sha(path), identities_size_bytes=path.stat().st_size)
    manifest_path.write_text(json.dumps(manifest))
    assert fit(ppm_script, data)["status"] == SUCCESS
    assert read_model(data)["molecules"] == 50


def test_false_metadata_mass_never_becomes_a_successful_fit(ppm_script, calibration_data):
    data = calibration_data
    for row in data.rows:
        if row["ingest_lib"] == "enveda-np-examples":
            row["exact_neutral_mass"] += 5.
    write_sources(data)
    assert_closed(ppm_script, data)
    assert not list(data.output.glob("*/ppm_model.json"))


@pytest.mark.parametrize("kind", ["no_np", "insufficient_distinct_molecules", "missing_mass", "missing_instrument"])
def test_no_default_or_fake_models_when_training_evidence_is_missing(ppm_script, calibration_data, kind):
    data = calibration_data
    if kind == "no_np":
        for row in data.rows: row["ingest_lib"] = "gnps"
    elif kind == "insufficient_distinct_molecules":
        for row in data.rows:
            if row["tautomer_inchikey14"] not in set(data.keys[:7]): row["ingest_lib"] = "gnps"
    write_sources(data)
    if kind in {"missing_mass", "missing_instrument"}:
        column = "exact_neutral_mass" if kind == "missing_mass" else "instrument_type"
        pl.read_parquet(data.metadata).drop(column).write_parquet(data.metadata)
        rebuild_identity_cache(data)
    assert_closed(ppm_script, data)
    assert not list(data.output.glob("*/ppm_model.json"))
