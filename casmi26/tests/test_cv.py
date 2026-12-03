"""Synthetic metadata tests: these are not competition validation results."""

import json

import polars as pl
import pytest

from src.evaluation.cv import CVConfig, KEY, build_cv_splits, filter_candidate_structures


def metadata(n=25, queries=3, reference_mode="independent"):
    rows = []
    row_id = 0
    for i in range(n):
        key = f"molecule_{i:03d}"
        mass = 120.0 if i == 0 else 200.0 + i * 10
        source = "enveda-np-examples" if i < 5 else "enveda-180"
        for j in range(queries):
            rows.append({
                "row_id": row_id, KEY: key, "exact_neutral_mass": mass,
                "ingest_lib": source, "instrument_type": "Bruker timsTOF Pro",
                "is_clean": True, "normalized_smiles": f"synthetic_truth_{i}",
                "spectrum_fingerprint": f"{key}_query_{j}",
                "adduct": ["[M+H]+", "[M-H]-", "[M+Na]+"][j % 3],
                "ionization_mode": "negative" if j % 3 == 1 else "positive",
                "collision_energy_ev": [float(10 + j * 10)],
            })
            row_id += 1
        if reference_mode:
            rows.append({
                "row_id": row_id, KEY: key, "exact_neutral_mass": mass,
                "ingest_lib": "gnps", "instrument_type": "Orbitrap",
                "is_clean": True, "normalized_smiles": f"synthetic_truth_{i}",
                "spectrum_fingerprint": f"{key}_reference" if reference_mode == "independent" else f"{key}_query_0",
                "adduct": "[M+H]+", "ionization_mode": "positive", "collision_energy_ev": [30.0],
            })
            row_id += 1
    return pl.DataFrame(rows)


def config(**kwargs):
    values = {"enveda_sample_size": 15, "n_folds": 5, "seed": 93}
    values.update(kwargs)
    return CVConfig(**values)


def test_five_fold_protocol_has_all_required_leakage_assertions(tmp_path):
    frame = metadata()
    result = build_cv_splits(frame, tmp_path, tmp_path / "summary.json", config())
    assert result["all_required_checks_verified"]
    assert result["selection"]["natural_product_molecules_selected"] == 5
    assert result["selection"]["enveda_180_molecules_selected"] == 15
    assert result["validation_pool_molecules"] == 20
    assert len(result["folds"]) == 5
    seen = set()
    for fold in result["folds"]:
        truth = pl.read_parquet(fold["artifacts"]["ground_truth"])
        keys = set(truth[KEY])
        assert not (seen & keys)
        seen.update(keys)
        assert all(fold["checks"].values())
        assert fold["class_counts"]["class_1"] > 0
        assert fold["class_counts"]["class_2"] > 0
        assert fold["class_counts"]["class_3"] > 0
        query = pl.read_parquet(fold["artifacts"]["query_indices"])
        assert query.columns == ["row_id", "molecule_id"]
        assert query["molecule_id"].n_unique() == len(keys)
        train_ids = pl.read_parquet(fold["artifacts"]["train_indices"])["row_id"]
        ref_ids = pl.read_parquet(fold["artifacts"]["reference_indices"])["row_id"]
        train = frame.filter(pl.col("row_id").is_in(train_ids.implode()))
        reference = frame.filter(pl.col("row_id").is_in(ref_ids.implode()))
        class2 = set(truth.filter(pl.col("novelty_class") == 2)[KEY])
        class3 = set(truth.filter(pl.col("novelty_class") == 3)[KEY])
        assert not (keys & set(train[KEY]))
        assert not ((class2 | class3) & set(reference[KEY]))
        candidates = pl.read_parquet(fold["artifacts"]["candidate_structures"])
        assert class2 <= set(candidates[KEY])
        assert not (class3 & set(candidates[KEY]))
        assert "molecule_000" not in json.dumps(fold)
    assert "molecule_000" in seen  # All NP examples, including the 120-Da example.
    assert json.loads((tmp_path / "summary.json").read_text())["all_required_checks_verified"]


def test_query_fingerprint_duplicates_are_removed_globally(tmp_path):
    frame = metadata()
    # A differently labelled outside-pool spectrum has identical payload. It
    # must be blocked even though removing only validation keys would miss it.
    duplicate = frame.row(0, named=True)
    duplicate.update(row_id=100000, ingest_lib="massbank", instrument_type="Orbitrap", **{KEY: "outside_pool"})
    frame = pl.concat([frame, pl.DataFrame([duplicate], schema=frame.schema)])
    result = build_cv_splits(frame, tmp_path, config=config())
    relevant = next(f for f in result["folds"] if "molecule_000" in pl.read_parquet(f["artifacts"]["ground_truth"])[KEY])
    for kind in ("train_indices", "reference_indices"):
        assert 100000 not in pl.read_parquet(relevant["artifacts"][kind])["row_id"]
    assert relevant["excluded_query_duplicate_training_spectra"] == 1


def test_duplicate_only_cross_library_rows_do_not_make_class1(tmp_path):
    frame = metadata(reference_mode="duplicate")
    result = build_cv_splits(frame, tmp_path, config=config())
    for fold in result["folds"]:
        assert fold["class1_eligible_molecules"] == 0
        assert fold["class_counts"]["class_1"] == 0
        assert fold["class1_shortfall_reallocated_to_class2_and_class3"] > 0
        assert fold["class_counts"]["class_2"] + fold["class_counts"]["class_3"] == fold["validation_molecules"]


def test_no_references_and_small_source_do_not_manufacture_molecules(tmp_path):
    result = build_cv_splits(metadata(n=12, reference_mode=None), tmp_path, config=config(enveda_sample_size=1000))
    assert result["validation_pool_molecules"] == 12
    assert result["selection"]["enveda_180_molecules_selected"] == 7
    assert all(f["class_counts"]["class_1"] == 0 for f in result["folds"])
    assert result["all_required_checks_verified"]


def test_deterministic_under_metadata_row_reordering(tmp_path):
    frame = metadata()
    a = build_cv_splits(frame, tmp_path / "a", config=config())
    b = build_cv_splits(frame.reverse(), tmp_path / "b", config=config())
    assert a["validation_pool_sha256"] == b["validation_pool_sha256"]
    for fa, fb in zip(a["folds"], b["folds"]):
        assert fa["validation_keys_sha256"] == fb["validation_keys_sha256"]
        assert fa["query_row_ids_sha256"] == fb["query_row_ids_sha256"]
        assert fa["train_row_ids_sha256"] == fb["train_row_ids_sha256"]
        assert fa["reference_row_ids_sha256"] == fb["reference_row_ids_sha256"]


def test_query_cap_acquisition_diversity_and_no_query_labels(tmp_path):
    frame = metadata(queries=24)
    result = build_cv_splits(frame, tmp_path, config=config())
    for fold in result["folds"]:
        manifest = pl.read_parquet(fold["artifacts"]["query_indices"])
        assert manifest.group_by("molecule_id").len()["len"].max() == 16
        rows = manifest.join(frame, on="row_id")
        for group in rows.partition_by("molecule_id"):
            assert group["adduct"].n_unique() == 3
            assert group["ionization_mode"].n_unique() == 2
        assert KEY not in manifest.columns
        assert "normalized_smiles" not in manifest.columns
        assert "exact_neutral_mass" not in manifest.columns


def test_queries_exclude_other_library_tims_and_enveda_other_instruments(tmp_path):
    frame = metadata(queries=1)
    # All of these rows share validation molecule keys and would be eligible
    # under a key-only filter. Distinct acquisition settings and fingerprints
    # prevent deduplication from concealing an incorrect query source.
    extras = []
    for index, row in enumerate(frame.filter(pl.col("ingest_lib") != "gnps").iter_rows(named=True)):
        for offset, (source, instrument) in enumerate((
            ("gnps", "timsTOF"),
            ("mona", "Bruker timsTOF Pro"),
            ("enveda-other", "timsTOF"),
            (row["ingest_lib"], "Orbitrap"),
        )):
            extra = dict(row)
            extra.update(
                row_id=100000 + index * 4 + offset,
                ingest_lib=source,
                instrument_type=instrument,
                spectrum_fingerprint=f"other_acquisition_{index}_{offset}",
                collision_energy_ev=[99.0 + offset],
            )
            extras.append(extra)
    frame = pl.concat([frame, pl.DataFrame(extras, schema=frame.schema)])
    result = build_cv_splits(frame, tmp_path, config=config())
    assert result["all_required_checks_verified"]
    for fold in result["folds"]:
        manifest = pl.read_parquet(fold["artifacts"]["query_indices"])
        query = manifest.join(frame, on="row_id")
        assert set(query["ingest_lib"]) <= {"enveda-np-examples", "enveda-180"}
        assert query["instrument_type"].to_list() == ["Bruker timsTOF Pro"] * query.height
        assert query.group_by("molecule_id").len()["len"].to_list() == [1] * fold["validation_molecules"]
        assert fold["checks"]["all_queries_from_enveda_libraries"]


def test_other_library_tims_cannot_replace_missing_enveda_tims(tmp_path):
    frame = metadata(n=10, queries=1, reference_mode=None)
    np_rows = frame.filter(pl.col("ingest_lib") == "enveda-np-examples")
    public_tims = np_rows.with_columns(
        (pl.col("row_id") + 100000).alias("row_id"),
        pl.lit("gnps").alias("ingest_lib"),
        (pl.col("spectrum_fingerprint") + "_public").alias("spectrum_fingerprint"),
    )
    frame = frame.with_columns(
        pl.when(pl.col("ingest_lib") == "enveda-np-examples")
        .then(pl.lit("Orbitrap")).otherwise(pl.col("instrument_type")).alias("instrument_type")
    )
    frame = pl.concat([frame, public_tims])
    result = build_cv_splits(frame, tmp_path, config=config(enveda_sample_size=5))
    assert result["selection"]["natural_product_molecules_selected"] == 0
    assert result["validation_pool_molecules"] == 5
    for fold in result["folds"]:
        truth = pl.read_parquet(fold["artifacts"]["ground_truth"])
        assert set(truth[KEY]).isdisjoint(set(np_rows[KEY]))
        query = pl.read_parquet(fold["artifacts"]["query_indices"]).join(frame, on="row_id")
        assert query["ingest_lib"].to_list() == ["enveda-180"]


def test_class3_external_pool_filter_and_raw_key_rejected():
    candidates = pl.DataFrame({KEY: ["allowed", "blocked", None], "smiles": ["CCO", "CC", "O"]})
    filtered = filter_candidate_structures(candidates, ["blocked"])
    assert filtered[KEY].to_list() == ["allowed"]
    with pytest.raises(ValueError, match="canonicalized"):
        filter_candidate_structures(pl.DataFrame({"inchikey14": ["blocked"]}), ["blocked"])


def test_missing_fingerprints_fail_closed_or_mark_unverified():
    frame = metadata().drop("spectrum_fingerprint")
    with pytest.raises(ValueError, match="spectrum_fingerprint"):
        build_cv_splits(frame, config=config())
    result = build_cv_splits(frame, config=config(require_spectrum_fingerprints=False))
    assert result["fingerprint_checks_verified"] is False
    assert result["all_required_checks_verified"] is False
    assert result["folds"][0]["checks"]["query_fingerprints_absent_from_reference"] is None


def test_bad_identifiers_and_too_small_pool_rejected():
    frame = metadata()
    with pytest.raises(ValueError, match="globally unique"):
        build_cv_splits(pl.concat([frame, frame.head(1)]), config=config())
    with pytest.raises(ValueError, match="integer column"):
        build_cv_splits(frame.with_columns(pl.col("row_id").cast(pl.Float64)), config=config())
    with pytest.raises(ValueError, match="fewer than"):
        build_cv_splits(metadata(n=3), config=config())
    with pytest.raises(ValueError, match="Missing CV metadata"):
        build_cv_splits(frame.drop(KEY), config=config())


def test_invalid_config_and_impossible_only_class1_rejected():
    with pytest.raises(ValueError, match="at most 16"):
        CVConfig(max_query_spectra=17)
    with pytest.raises(ValueError, match="positive"):
        CVConfig(class_fractions=(0, 0, 0))
    with pytest.raises(ValueError, match="insufficient"):
        build_cv_splits(metadata(reference_mode=None), config=config(class_fractions=(1, 0, 0)))
