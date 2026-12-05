"""Real fold-restricted CPU preparation is identical in serial/spawn workers."""
from copy import deepcopy
import json
import os

import polars as pl
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
import torch

from src.chemistry.official_identity import canonicalize_smiles_to_ik14
from src.pipeline.stage3_cpu_preparation import iter_prepared_queries
from src.retrieval.candidate_db import SourceSpec, build_candidate_db
from src.retrieval.index import prepare_library
from src.utils.artifacts import sha256_file

MOLECULES = ("CC(=O)Oc1ccccc1C(=O)O", "Cn1c(=O)c2c(ncn2C)n(C)c1=O", "OCC1OC(O)C(O)C(O)C1O")


@pytest.fixture
def preparation_fixture(tmp_path):
    raw, metadata = tmp_path / "raw.parquet", tmp_path / "meta.parquet"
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
    index = tmp_path / "index"
    prepare_library(raw, metadata, index)
    strings = tmp_path / "source.smi"
    strings.write_text("\n".join(MOLECULES) + "\n")
    source = SourceSpec(name="coconut", path=str(strings), sha256=sha256_file(strings),
        provenance_url="https://example.org/authored-fixture", license_id="CC0-1.0",
        license_url="https://creativecommons.org/publicdomain/zero/1.0/", license_reviewed=True,
        training_allowed=True, redistribution_allowed=True, review_date="2026-12-04", format="smi")
    catalog = tmp_path / "catalog"
    build_candidate_db([source], catalog, workers=1)
    cv = tmp_path / "cv"
    fold = cv / "fold_0"
    fold.mkdir(parents=True)
    pl.DataFrame({"normalized_smiles": list(MOLECULES), "tautomer_inchikey14": keys,
                  "exact_neutral_mass": masses}).write_parquet(fold / "candidate_structures.parquet")
    pl.DataFrame({"tautomer_inchikey14": [keys[2]]}).write_parquet(fold / "forbidden_candidate_keys.parquet")
    pl.DataFrame({"molecule_id": ["q-first", "q-second", "q-blocked"], "normalized_smiles": list(MOLECULES),
                  "tautomer_inchikey14": keys, "novelty_class": [1, 2, 3]}).write_parquet(fold / "ground_truth.parquet")
    pl.DataFrame({"row_id": [0, 1]}).write_parquet(fold / "reference_indices.parquet")
    configuration = tmp_path / "configs.json"
    configuration.write_text(json.dumps({"0": {"max_analog_parents": 0}}))
    # Nonexistent checkpoint is deliberate: CPU preparation must never load it.
    specification = {"raw_train": str(raw), "metadata": str(metadata), "cv_root": str(cv),
                     "candidate_db": str(catalog), "stage2_index": str(index),
                     "stage2_fold_configs": str(configuration),
                     "folds": [{"fold": 0, "checkpoint": str(tmp_path / "DO_NOT_LOAD_WEIGHTS.pt")}], "nested": []}
    provenance = {"excluded_training_folds": [0], "checkpoint_sha256": "a" * 64}
    queries = [("q-first", [observed[0]]), ("q-second", [observed[1]]), ("q-blocked", [observed[2]])]
    return specification, provenance, queries, keys[2]


def _run(tmp_path, fixture, workers, queries=None):
    spec, provenance, original, _ = fixture
    return list(iter_prepared_queries(spec, tmp_path, tmp_path / f"output_{workers}", 0,
                                     provenance, queries if queries is not None else original, workers=workers))


def test_real_serial_and_spawn_preparation_are_bit_exact_ordered_and_model_free(tmp_path, preparation_fixture):
    before_visible, before_threads = os.environ.get("CUDA_VISIBLE_DEVICES"), torch.get_num_threads()
    serial = _run(tmp_path, preparation_fixture, 1)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == before_visible and torch.get_num_threads() == before_threads
    parallel = _run(tmp_path, preparation_fixture, 2)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == before_visible and torch.get_num_threads() == before_threads
    assert parallel == serial and len(serial) == 3
    blocked = preparation_fixture[3]
    for original, expanded in parallel:
        assert original.features["contrast"] == "original" and expanded.features["contrast"] == "expanded"
        for prepared in (original, expanded):
            assert prepared.features["checkpoint_provenance"] == preparation_fixture[1]
            assert all(row.key != blocked for row in prepared.candidates)
    assert serial[0][0].candidates and serial[1][0].candidates


def test_truth_labels_are_removed_before_cpu_tasks_and_do_not_change_preparation(tmp_path, preparation_fixture):
    baseline = _run(tmp_path, preparation_fixture, 1)
    polluted = deepcopy(preparation_fixture[2])
    for _, rows in polluted:
        for row in rows:
            row.update(normalized_smiles="C", molecular_formula="N100", exact_neutral_mass=99999.,
                       tautomer_inchikey14="FALSETRUTHKEYX", precursor_error_ppm=-1e9)
    actual = _run(tmp_path, preparation_fixture, 2, polluted)
    assert actual == baseline
    for pair in actual:
        for prepared in pair:
            assert all("normalized_smiles" not in row and "molecular_formula" not in row for row in prepared.spectra)


@pytest.mark.parametrize("workers", [0, 17, True])
def test_cpu_worker_resource_limit_rejects_invalid_counts(workers):
    with pytest.raises(ValueError, match="workers must be in"):
        list(iter_prepared_queries({}, ".", ".", 0, {}, [], workers=workers))
