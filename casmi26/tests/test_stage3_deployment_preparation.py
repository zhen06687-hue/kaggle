"""Real model-free deployment preparation and bounded owned-process cleanup."""
from copy import deepcopy
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil

import numpy as np
import polars as pl
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
import torch

from src.chemistry.official_identity import canonicalize_smiles_to_ik14
from src.data.stage3_identity_cache import build_identity_cache
from src.data.stage3_portable_identity_cache import build_portable_identity_cache
from src.inference.stage3_deployment_preparation import (
    deployment_worker_count, iter_deployment_prepared_queries,
)
from src.retrieval.candidate_db import SourceSpec, build_candidate_db
from src.retrieval.index import prepare_library
from src.utils.artifacts import sha256_file

MOLECULES = ("CC(=O)Oc1ccccc1C(=O)O", "Cn1c(=O)c2c(ncn2C)n(C)c1=O", "OCC1OC(O)C(O)C(O)C1O")


def _inventory(bundle):
    path = bundle / "stage3_bundle_manifest.json"
    value = {"model_scope": "5fold_ensemble", "original_identity_cache_included": True,
             "files": [{"path": str(item.relative_to(bundle)), "size_bytes": item.stat().st_size,
                        "sha256": sha256_file(item)} for item in sorted(bundle.rglob("*"))
                       if item.is_file() and item != path]}
    path.write_text(json.dumps(value))


@pytest.fixture
def deployment(tmp_path):
    inputs, bundle = tmp_path / "inputs", tmp_path / "bundle"
    inputs.mkdir()
    bundle.mkdir()
    raw, metadata = inputs / "raw.parquet", inputs / "metadata.parquet"
    masses = [float(rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(s))) for s in MOLECULES]
    keys = [canonicalize_smiles_to_ik14(s) for s in MOLECULES]
    observed = [{"precursor_mz": mass + 1.007276452, "adduct": "[M+H]+", "ionization_mode": "positive",
                 "instrument_type": "timsTOF", "collision_energy_ev": [20.], "base_peak_intensity": 10000.,
                 "ms2_mzs": [30., 50., 70.], "ms2_normalized_intensities": [1., .5, .25]}
                for mass in masses]
    pl.DataFrame(observed).write_parquet(raw)
    pl.DataFrame({"row_id": [0, 1, 2], "is_clean": [True] * 3,
                  "normalized_smiles": list(MOLECULES), "tautomer_inchikey14": keys,
                  "exact_neutral_mass": masses, "ingest_lib": ["enveda-180"] * 3,
                  "precursor_mz": [row["precursor_mz"] for row in observed],
                  "adduct": ["[M+H]+"] * 3, "ionization_mode": ["positive"] * 3,
                  "instrument_type": ["timsTOF"] * 3, "collision_energy_ev": [[20.]] * 3,
                  "base_peak_intensity": [10000.] * 3}).write_parquet(metadata)
    prepare_library(raw, metadata, bundle / "stage2_index")
    strings = inputs / "source.smi"
    strings.write_text("\n".join(MOLECULES) + "\n")
    source = SourceSpec(name="coconut", path=str(strings), sha256=sha256_file(strings),
        provenance_url="https://example.org/authored-fixture", license_id="CC0-1.0",
        license_url="https://creativecommons.org/publicdomain/zero/1.0/", license_reviewed=True,
        training_allowed=True, redistribution_allowed=True, review_date="2026-12-04", format="smi")
    build_candidate_db([source], bundle / "catalog", workers=1)
    original = bundle / "original_candidates.parquet"
    pl.DataFrame({"normalized_smiles": list(MOLECULES), "exact_neutral_mass": masses,
                  "tautomer_inchikey14": ["WRONGLEGACYKEY"] * 3}).write_parquet(original)
    build_identity_cache(metadata, inputs / "identities", workers=1)
    build_portable_identity_cache(original, inputs / "identities", metadata, bundle / "original_identity_cache")
    (bundle / "stage2_config.json").write_text(json.dumps({"max_analog_parents": 0}))
    _inventory(bundle)
    # Runtime has no raw training metadata, checkpoints, CV truths or fold masks.
    shutil.rmtree(inputs)
    queries = [(f"actual-id-{i}", [row]) for i, row in enumerate(observed)]
    return bundle, queries


def _run(deployment, tmp_path, workers, queries=None):
    bundle, original = deployment
    return list(iter_deployment_prepared_queries(bundle, original if queries is None else queries,
                workers=workers, output_directory=tmp_path / f"report_{workers}"))


def test_model_free_real_assets_serial_spawn_schema_and_order_are_bit_exact(deployment, tmp_path):
    bundle, queries = deployment
    before_visible, before_threads = os.environ.get("CUDA_VISIBLE_DEVICES"), torch.get_num_threads()
    serial = _run(deployment, tmp_path, 1)
    parallel = _run(deployment, tmp_path, 2)
    assert serial == parallel and [item[0] for item in parallel] == [row[0] for row in queries]
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == before_visible and torch.get_num_threads() == before_threads
    assert not (bundle / "models").exists() and not (bundle / "cv_splits").exists()
    for identifier, prepared in parallel:
        assert prepared.candidates and prepared.features["contrast"] == "expanded"
        assert prepared.features["checkpoint_provenance"] == {}
        assert prepared.features["policy_audit"] == {"production": True}
        assert all("normalized_smiles" not in row for row in prepared.spectra)
    report = json.loads((tmp_path / "report_2/stage3_deployment_preparation_report.json").read_text())
    assert report["status"] == "completed" and report["yielded_queries"] == len(queries)
    assert report["max_inflight"] <= 4 and report["max_ready"] <= 4
    assert not report["neural_weights_loaded_in_workers"] and not report["raw_training_metadata_loaded"]
    assert not report["cv_truth_or_fold_masks_loaded"] and not report["cuda_operations_in_preparation"]
    assert report["sum_worker_task_wall_seconds"] > 0


def test_labels_never_enter_worker_payload_or_change_actual_candidates(deployment, tmp_path):
    baseline = _run(deployment, tmp_path, 1)
    polluted = deepcopy(deployment[1])
    for _, rows in polluted:
        for row in rows:
            row.update(normalized_smiles="C", molecular_formula="N200", exact_neutral_mass=99999.,
                       tautomer_inchikey14="FALSETRUTHKEYX", novelty_class=3, precursor_error_ppm=-1e9)
    assert _run(deployment, tmp_path, 2, polluted) == baseline


def test_duplicate_group_ids_fail_and_reap_only_owned_workers(deployment, tmp_path):
    before = {process.pid for process in mp.active_children()}
    bad = deepcopy(deployment[1])
    bad[1] = (bad[0][0], bad[1][1])
    with pytest.raises(ValueError, match="distinct nonempty"):
        _run(deployment, tmp_path, 2, bad)
    assert not [process for process in mp.active_children() if process.pid not in before]
    report = json.loads((tmp_path / "report_2/stage3_deployment_preparation_report.json").read_text())
    assert report["status"] == "failed"


def test_real_worker_task_failure_reaps_its_pool_without_leaving_children(deployment, tmp_path):
    bundle, _ = deployment
    # Coherently re-hash a corrupted stored key. The literal serialized boundary
    # must still reject it inside the real spawned candidate preparation task.
    keys_path = bundle / "catalog/keys.npy"
    keys = np.load(keys_path, allow_pickle=False)
    keys[0] = b"AAAAAAAAAAAAAA"
    np.save(keys_path, keys)
    _inventory(bundle)
    before = {process.pid for process in mp.active_children()}
    with pytest.raises(ValueError, match="Expanded DB key"):
        _run(deployment, tmp_path, 2)
    assert not [process for process in mp.active_children() if process.pid not in before]
    assert json.loads((tmp_path / "report_2/stage3_deployment_preparation_report.json").read_text())["status"] == "failed"


def test_parent_cancellation_closes_owned_pool(deployment, tmp_path):
    bundle, queries = deployment
    queries = [(f"unique-{i}", deepcopy(queries[i % len(queries)][1])) for i in range(9)]
    before = {process.pid for process in mp.active_children()}
    iterator = iter_deployment_prepared_queries(bundle, queries, workers=2, output_directory=tmp_path)
    next(iterator)
    iterator.close()
    assert not [process for process in mp.active_children() if process.pid not in before]
    report = json.loads((tmp_path / "stage3_deployment_preparation_report.json").read_text())
    assert report["status"] == "cancelled_by_parent" and report["yielded_queries"] == 1
    assert report["max_inflight"] <= 4


def test_structural_hash_change_fails_before_spawning(deployment, tmp_path):
    bundle, _ = deployment
    with (bundle / "stage2_config.json").open("a") as stream:
        stream.write(" ")
    before = {process.pid for process in mp.active_children()}
    with pytest.raises(ValueError, match="checksum changed"):
        _run(deployment, tmp_path, 2)
    assert {process.pid for process in mp.active_children()} == before


def test_auto_worker_counts_respect_available_kaggle_cpus(monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 4)
    assert deployment_worker_count() == deployment_worker_count(0) == 4
    monkeypatch.setattr(os, "cpu_count", lambda: 22)
    assert deployment_worker_count() == 12 and deployment_worker_count(6) == 6
    for value in (-1, 13, True):
        with pytest.raises(ValueError, match="workers must be in"):
            deployment_worker_count(value)


def test_actual_ensemble_batch_wrapper_consumes_spawn_results_without_parent_chemistry(deployment, tmp_path):
    from src.inference.stage3_ensemble import _prepared_batches
    bundle, queries = deployment
    groups = [pl.DataFrame([{**row, "molecule_id": identifier} for row in observed])
              for identifier, observed in queries]
    def forbidden(*args, **kwargs):
        pytest.fail("The parent must not execute the old per-query Stage2 callback")
    # No model/provenance object exists here: the active preparation_root path
    # must use the deployment worker pipeline instead of the serial fallback.
    batches = list(_prepared_batches(groups, None, object(), expanded_database=None,
        stage2_predictor=forbidden, identity_cache=None, query_batch_size=2,
        preparation_root=bundle, preparation_workers=2, preparation_output_directory=tmp_path))
    assert [len(batch) for batch, _ in batches] == [2, 1]
    assert [group["molecule_id"][0] for batch, _ in batches for group in batch] == [row[0] for row in queries]
    assert all(prepared.candidates and prepared.features["contrast"] == "expanded"
               for _, prepared_batch in batches for prepared in prepared_batch)
    report = json.loads((tmp_path / "stage3_deployment_preparation_report.json").read_text())
    assert report["status"] == "completed" and report["yielded_queries"] == 3
