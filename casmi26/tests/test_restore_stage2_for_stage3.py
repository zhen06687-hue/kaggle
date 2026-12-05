"""Restored payloads/configuration are not evidence of a measured baseline."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts import restore_stage2_for_stage3 as restore
from src.chemistry.official_identity import canonicalize_smiles_to_ik14
from src.data.stage3_ready import EXPECTED_ARTIFACTS
from src.retrieval.index import prepare_library
from src.utils.artifacts import sha256_file

PROJECT = Path(__file__).resolve().parents[1]
REPORT = PROJECT / "reports/stage2-20261204-full/stage2_cv_results.json"
SUMMARY = PROJECT / "experiments/cv_protocol_summary.json"


@pytest.mark.parametrize("fold", range(5))
def test_restored_fold_config_equals_existing_stage2_tuning_constructor(fold, monkeypatch):
    from scripts import run_stage2
    source = json.loads(REPORT.read_text())
    class FrozenStudy:
        best_params = source["tuning"][str(fold)]["params"]
        best_value = 0.
        def optimize(self, objective, n_trials):
            pass
    monkeypatch.setattr(run_stage2.optuna, "create_study", lambda **kwargs: FrozenStudy())
    exact, _ = run_stage2.tune([{"fixture": True}], 1, 42)
    assert restore.frozen_fold_configs(source)[str(fold)] == exact


@pytest.mark.parametrize("mutation", ["smoke", "isolation", "parameters", "baseline"])
def test_frozen_configs_refuse_partial_or_weakened_experiment(mutation):
    source = json.loads(REPORT.read_text())
    if mutation == "smoke":
        source["smoke"] = True
    elif mutation == "isolation":
        source["tuning"]["0"]["all_outer_validation_molecules_absent_from_tuning_references"] = False
    elif mutation == "parameters":
        source["tuning"]["0"]["params"]["entropy"] = float("nan")
    else:
        source["ablations"]["entropy_multi_analog"]["overall"]["mrr_at_25"] = .9
    with pytest.raises(ValueError):
        restore.frozen_fold_configs(source)


def _frozen_file_fixture(tmp_path):
    root, original = tmp_path / "relocated", "/old/stage1"
    rows = []
    for key in sorted(EXPECTED_ARTIFACTS):
        path = root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(("fixture:" + key).encode())
        historical = "/old/repo/data/" + path.name if key.startswith("raw/") else original + "/" + key
        rows.append({"path": historical, "size_bytes": path.stat().st_size, "sha256": sha256_file(path)})
    manifest = tmp_path / "stage1.json"
    manifest.write_text(json.dumps({"dataset_kind": "official_download", "storage_root": original, "files": rows}))
    return root, manifest


def test_all_frozen_stage1_hashes_follow_relocation_and_detect_cv_drift(tmp_path):
    root, manifest = _frozen_file_fixture(tmp_path)
    kwargs = {"root": root, "raw_train": root / "raw/train.parquet",
              "metadata": root / "processed/clean_train_meta.parquet", "cv_root": root / "cv_splits"}
    report = restore.verify_frozen_inputs(manifest, SUMMARY, REPORT, **kwargs)
    assert report["verified_files"] == 35 and report["all_frozen_files_verified"]
    (root / "cv_splits/fold_3/reference_indices.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Frozen Stage1 artifact mismatch"):
        restore.verify_frozen_inputs(manifest, SUMMARY, REPORT, **kwargs)


def test_frozen_protocol_hash_cannot_be_replaced_by_same_count_summary(tmp_path):
    root, manifest = _frozen_file_fixture(tmp_path)
    summary = tmp_path / "summary.json"
    value = json.loads(SUMMARY.read_text())
    value["protocol"] += "changed"
    summary.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="differs from the Stage2"):
        restore.verify_frozen_inputs(manifest, summary, REPORT, root=root,
            raw_train=root / "raw/train.parquet", metadata=root / "processed/clean_train_meta.parquet", cv_root=root / "cv_splits")


def _small_index_inputs(tmp_path):
    raw, meta = tmp_path / "train.parquet", tmp_path / "metadata.parquet"
    pq.write_table(pa.table({"precursor_mz": [79., 95.], "ms2_mzs": [[20., 30.], [20.]],
                            "ms2_normalized_intensities": [[.3, 1.], [1.]]}), raw)
    pq.write_table(pa.table({"row_id": np.arange(2, dtype=np.int64), "is_clean": [True, True],
                            "tautomer_inchikey14": [canonicalize_smiles_to_ik14(s) for s in ["c1ccccc1", "Oc1ccccc1"]],
                            "normalized_smiles": ["c1ccccc1", "Oc1ccccc1"], "exact_neutral_mass": [78., 94.]}), meta)
    return raw, meta


def test_rebuilt_index_matches_payload_hashes_despite_different_manifest_timestamp(tmp_path):
    raw, meta = _small_index_inputs(tmp_path)
    original = prepare_library(raw, meta, tmp_path / "original", batch_size=1)
    rebuilt = restore.restore_reference_index(raw, meta, tmp_path / "restored", original, batch_size=2)
    assert rebuilt["counts"]["indexed_spectra"] == 2
    assert {row["name"]: row["sha256"] for row in rebuilt["files"]} == {
        row["name"]: row["sha256"] for row in original["files"]}
    assert sha256_file(tmp_path / "original/manifest.json") != sha256_file(tmp_path / "restored/manifest.json")
    corrupted = deepcopy(original)
    corrupted["files"][0]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="payload differs"):
        restore.restore_reference_index(raw, meta, tmp_path / "restored", corrupted)


def _baseline_fixture(tmp_path, monkeypatch, *, expected):
    raw, metadata, cv = tmp_path / "queries.parquet", tmp_path / "meta.parquet", tmp_path / "cv"
    key, smiles = canonicalize_smiles_to_ik14("c1ccccc1"), "c1ccccc1"
    rows = [{"precursor_mz": 79., "adduct": "[M+H]+", "ionization_mode": "positive",
             "ms2_mzs": [20.], "ms2_normalized_intensities": [1.],
             "normalized_smiles": "poisoned_label", "exact_neutral_mass": -999.} for _ in range(5)]
    pq.write_table(pa.Table.from_pylist(rows), raw)
    pl.DataFrame({"row_id": list(range(5)), "ingest_lib": ["enveda-np-examples"] * 5}).write_parquet(metadata)
    for fold in range(5):
        folder = cv / f"fold_{fold}"
        folder.mkdir(parents=True)
        pl.DataFrame({"row_id": [fold], "molecule_id": [f"q{fold}"]}).write_parquet(folder / "query_indices.parquet")
        pl.DataFrame({"row_id": [7]}).write_parquet(folder / "reference_indices.parquet")
        pl.DataFrame({"tautomer_inchikey14": []}, schema={"tautomer_inchikey14": pl.String}).write_parquet(folder / "candidate_structures.parquet")
        pl.DataFrame({"normalized_smiles": [smiles], "tautomer_inchikey14": [key],
                      "molecule_id": [f"q{fold}"], "novelty_class": [3]}).write_parquet(folder / "ground_truth.parquet")
        pl.DataFrame({"tautomer_inchikey14": [key]}).write_parquet(folder / "forbidden_candidate_keys.parquet")
    class Library:
        def __init__(self, path):
            pass
        def prepare_reference_mask(self, ids):
            assert ids.tolist() == [7]
            return np.asarray([True])
    from src.retrieval import spectral_library
    monkeypatch.setattr(spectral_library, "SpectrumLibrary", Library)
    def feature_generator(observed, library, allowed, *, candidate_keys, config, enable_analog):
        assert not candidate_keys and enable_analog and allowed.tolist() == [True]
        assert all("normalized_smiles" not in row and "exact_neutral_mass" not in row for row in observed)
        return {"single": [], "multi": [], "generated": [{"smiles": smiles, "tautomer_inchikey14": key,
                    "parent_score": .9, "candidate_origin": "generated_from_allowed_reference_parent"}], "fallback": []}
    monkeypatch.setattr(restore, "collect_molecule_features", feature_generator)
    monkeypatch.setattr(restore, "FROZEN_MOLECULES", 5)
    monkeypatch.setattr(restore, "FROZEN_QUERY_SPECTRA", 5)
    source = tmp_path / "historical_report.json"
    source.write_text(json.dumps({"ablations": {"entropy_multi_analog": {"overall": {"mrr_at_25": expected}}}}))
    index = tmp_path / "index"
    index.mkdir()
    (index / "manifest.json").write_text("{}")
    configs = {str(f): restore.configuration() for f in range(5)}
    return raw, metadata, cv, index, configs, source


def test_baseline_measurement_preserves_independent_class3_generated_predictions(tmp_path, monkeypatch):
    args = _baseline_fixture(tmp_path, monkeypatch, expected=1.)
    report = restore.verify_baseline(*args, tmp_path / "baseline.json")
    assert report["baseline_verified"] and report["measured_mrr_at_25"] == 1.
    assert not report["neural_checkpoint_used"]
    assert report["metrics"]["by_class"]["3"]["molecules"] == 5


def test_baseline_mismatch_records_actual_score_and_fails_instead_of_copying_historical(tmp_path, monkeypatch):
    args = _baseline_fixture(tmp_path, monkeypatch, expected=.5)
    output = tmp_path / "baseline.json"
    with pytest.raises(RuntimeError, match="Measured Stage2 MRR differs"):
        restore.verify_baseline(*args, output)
    report = json.loads(output.read_text())
    assert not report["baseline_verified"]
    assert report["measured_mrr_at_25"] == 1. and report["expected_mrr_at_25"] == .5
