"""Real small observed caches prove compact views preserve legacy CF examples."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import zlib

import numpy as np
import pytest
import torch

from test_stage4_formula_training import prepared, config, bounded_torch_threads
from src.pipeline.stage3 import write_json
from src.pipeline.stage3_formula import (
    FORMULA_PIPELINE_VERSION, FormulaTrainingConfig, ObservedPrecursorTable,
    _FormulaUniverseCache, _model, _universe_cache_namespace,
    audit_formula_training, bind_formula_training_audit,
    prepare_formula_training_cache,
)
from src.pipeline.stage4_formula_training import (
    _check_training_rows, _initialize_from_formula, _plain_config, execute_formula_epochs,
)
from src.pipeline.stage4_shared_formula_cache import (
    LABEL_DATABASE, VIEW_MANIFEST, SHARED_FORMULA_VIEW_VERSION,
    open_verified_shared_formula_examples, prepare_shared_formula_views,
    legacy_shared_warmstart_manifest, selected_formula_rows, verify_shared_formula_entities,
)
from src.utils.artifacts import sha256_file


@pytest.fixture
def compact_source(prepared, tmp_path):
    old = tmp_path / "old-models/fold_0/formula"
    old.mkdir(parents=True)
    legacy_cfg = FormulaTrainingConfig(**_plain_config(prepared["config"]))
    universe = tmp_path / "shared-universes"
    prepare_formula_training_cache(prepared["molecules"], prepared["store"], ObservedPrecursorTable(prepared["raw"]),
        old / "examples", legacy_cfg, prepared["audit"], universe_cache_path=universe)
    original = sqlite3.connect(old / "examples/formula_examples.sqlite")
    rows = original.execute("SELECT * FROM examples ORDER BY key").fetchall()
    original.close()
    shutil.copyfile(tmp_path / "audit/formula_training_audit.json", old / "formula_training_audit.json")
    bound = {**prepared["provenance"], "training_audit_sha256": sha256_file(old / "formula_training_audit.json")}
    checkpoint = old / "formula_weights.pt"
    torch.save({"formula": _model(prepared["config"]).state_dict(), "version": FORMULA_PIPELINE_VERSION,
        "config": _plain_config(prepared["config"]), "training_provenance": bound,
        "excluded_training_folds": [0], "formal_training_completed": True, "optimizer_steps": 7,
        "formula_examples_manifest_sha256": sha256_file(old / "examples/formula_examples_manifest.json")}, checkpoint)
    manifest = json.loads((old / "examples/formula_examples_manifest.json").read_text())
    write_json(old / "examples/cleanup_receipt.json", {"status": "completed", "checkpoint_sha256": sha256_file(checkpoint),
        "examples_manifest_sha256": sha256_file(old / "examples/formula_examples_manifest.json"),
        "original_sqlite_sha256": manifest["sqlite_sha256"], "files": {"formula_examples.sqlite": (old / "examples/formula_examples.sqlite").stat().st_size}})
    (old / "examples/formula_examples.sqlite").unlink()
    p = {**prepared, "universe": universe, "old": old, "expected_rows": rows, "output": tmp_path / "compact"}
    return p


def build(p, **kwargs):
    return prepare_shared_formula_views(p["raw"], p["meta"], p["fold"].parent, p["store"].root, None,
        p["universe"], p["output"], p["config"], legacy_model_root=p["old"].parents[1], folds=[0], **kwargs)


def open_view(p):
    return open_verified_shared_formula_examples(p["output"] / "fold_0", p["molecules"], p["audit"], p["store"], p["config"])


def assert_same_examples(actual, expected):
    assert [row[:7] for row in actual] == [row[:7] for row in expected]
    # The original shared cache canonicalized diagnostic JSON; the deleted
    # example cache retained original insertion order. Values must match.
    assert [json.loads(row[7]) for row in actual] == [json.loads(row[7]) for row in expected]


def test_compact_view_matches_every_original_example_and_is_readonly(compact_source):
    p = compact_source
    old_database = p["universe"] / "formula_universes.sqlite"
    before = (sha256_file(old_database), old_database.stat().st_mtime_ns)
    report = build(p)
    assert report["status"] == "SHARED_FORMULA_VIEWS_FROZEN"
    connection, pool, cfg, binding = open_view(p)
    try:
        actual = connection.execute("SELECT * FROM examples ORDER BY key").fetchall()
        assert_same_examples(actual, p["expected_rows"])
        assert len(pool) == 5 and cfg == p["config"]
        assert binding["sqlite_sha256"] != json.loads((p["old"] / "examples/formula_examples_manifest.json").read_text())["sqlite_sha256"]
        assert binding["storage_format"] == SHARED_FORMULA_VIEW_VERSION
        assert binding["historical_examples_restored_byte_identically"] is False
        assert binding["cache_status_counts"] == {"ok": 5}
        with pytest.raises(sqlite3.OperationalError):
            connection.execute("DELETE FROM main.labels")
        with pytest.raises(sqlite3.OperationalError):
            connection.execute("DELETE FROM shared.universes")
        plans = list(connection.execute("EXPLAIN QUERY PLAN SELECT * FROM examples WHERE key=?", (pool[0],)))
        assert sum("SEARCH" in row[3] for row in plans) >= 4
        assert not any("SCAN u" in row[3] for row in plans)
        _check_training_rows(actual, {item.key: item for item in p["molecules"]})
        verify_shared_formula_entities(binding)
    finally:
        connection.close()
    assert before == (sha256_file(old_database), old_database.stat().st_mtime_ns)
    assert not (p["old"] / "examples/formula_examples.sqlite").exists()
    assert not (p["output"] / "fold_0/formula_examples.sqlite").exists()


def test_completed_preparation_is_idempotent_without_manifest_rewrites(compact_source):
    p = compact_source
    build(p)
    manifest = p["output"] / "fold_0" / VIEW_MANIFEST
    before = (manifest.read_bytes(), manifest.stat().st_mtime_ns)
    result = build(p)
    assert result["reused_completed_preparation"] is True
    assert before == (manifest.read_bytes(), manifest.stat().st_mtime_ns)


def test_cache_miss_is_never_silently_removed_from_eligible_audit(compact_source):
    p = compact_source
    db = p["universe"] / "formula_universes.sqlite"
    connection = sqlite3.connect(db)
    connection.execute("DELETE FROM universes WHERE observed_digest=(SELECT observed_digest FROM universes LIMIT 1)")
    connection.commit()
    connection.close()
    with pytest.raises(ValueError, match="no audited row may be dropped"):
        build(p)
    assert not (p["output"] / "aggregate.json").exists()
    assert not (p["output"] / "fold_0" / VIEW_MANIFEST).exists()


def test_missing_universe_goes_to_new_observed_only_overlay_and_preserves_targets(compact_source, monkeypatch):
    import src.pipeline.stage4_shared_formula_cache as shared
    p = compact_source
    db = p["universe"] / "formula_universes.sqlite"
    connection = sqlite3.connect(db)
    connection.execute("DELETE FROM universes WHERE observed_digest=(SELECT observed_digest FROM universes LIMIT 1)")
    connection.commit()
    connection.close()
    source_sha = sha256_file(db)
    original = shared.generate_formula_universe
    calls = []
    def observed_only(rows, cfg):
        assert rows and all("normalized_smiles" not in row and "molecular_formula" not in row for row in rows)
        calls.append(len(rows))
        return original(rows, cfg)
    monkeypatch.setattr(shared, "generate_formula_universe", observed_only)
    result = build(p, allow_missing_generation=True)
    assert len(calls) == 1
    assert result["folds"][0]["counts"]["mechanical_cache_misses_generated"] == 1
    connection, pool, _, binding = open_view(p)
    try:
        assert_same_examples(connection.execute("SELECT * FROM examples ORDER BY key").fetchall(), p["expected_rows"])
        assert len(pool) == 5 and binding["source_database_sha256"]["shared"] == source_sha
        assert connection.execute("SELECT count(*) FROM overlay.universes").fetchone()[0] == 1
    finally:
        connection.close()
    assert sha256_file(db) == source_sha


@pytest.mark.parametrize("change", ["namespace", "payload", "features"])
def test_original_universe_namespace_and_record_integrity_are_checked(compact_source, change):
    p = compact_source
    connection = sqlite3.connect(p["universe"] / "formula_universes.sqlite")
    if change == "namespace":
        connection.execute("UPDATE namespaces SET payload='wrong'")
    elif change == "payload":
        connection.execute("UPDATE universes SET payload_sha256='wrong'")
    else:
        row = connection.execute("SELECT namespace,observed_digest,status,candidates,features,diagnostics FROM universes LIMIT 1").fetchone()
        features = zlib.compress(b"too short")
        payload = _FormulaUniverseCache._digest(row[2], row[3], features, row[5])
        connection.execute("UPDATE universes SET features=?,payload_sha256=? WHERE namespace=? AND observed_digest=?", (features, payload, row[0], row[1]))
    connection.commit()
    connection.close()
    with pytest.raises(ValueError):
        build(p)


@pytest.mark.parametrize("change", ["labels", "shared", "overlay", "receipt", "manifest"])
def test_open_rejects_changed_frozen_artifacts(compact_source, change):
    p = compact_source
    build(p)
    files = {"labels": p["output"] / "fold_0" / LABEL_DATABASE,
        "shared": p["universe"] / "formula_universes.sqlite", "overlay": p["output"] / "formula_universe_overlay.sqlite",
        "receipt": p["old"] / "examples/cleanup_receipt.json", "manifest": p["old"] / "examples/formula_examples_manifest.json"}
    with files[change].open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError):
        open_view(p)


def test_exact_rows_and_fold_binding_are_enforced(compact_source):
    p = compact_source
    build(p)
    wrong = {**p["audit"], "excluded_training_folds": [1]}
    with pytest.raises(ValueError, match="different audited fold"):
        open_verified_shared_formula_examples(p["output"] / "fold_0", p["molecules"], wrong, p["store"], p["config"])
    with pytest.raises(ValueError, match="preparation differs"):
        open_verified_shared_formula_examples(p["output"] / "fold_0", p["molecules"], p["audit"], p["store"], replace(p["config"], max_spectra=1))


def test_new_view_can_warmstart_old_same_fold_with_explicit_distinct_provenance(compact_source):
    p = compact_source
    build(p)
    connection, _, cfg, cache = open_view(p)
    connection.close()
    old_checkpoint = p["old"] / "formula_weights.pt"
    old_sha = legacy_shared_warmstart_manifest(cache, old_checkpoint)
    assert old_sha == sha256_file(p["old"] / "examples/formula_examples_manifest.json")
    assert old_sha != cache["example_manifest_sha256"]
    info = _initialize_from_formula(_model(cfg), old_checkpoint, cfg, p["provenance"], old_sha)
    assert info["checkpoint_sha256"] == sha256_file(old_checkpoint)
    wrong = {**cache, "legacy_checkpoint_sha256": "0" * 64}
    with pytest.raises(ValueError, match="verified legacy cleanup"):
        legacy_shared_warmstart_manifest(wrong, old_checkpoint)


def test_view_real_cpu_epoch_and_optimizer_resume_match_without_feature_copies(compact_source, tmp_path):
    p = compact_source
    build(p)
    def run(output, stop=None):
        connection, pool, cfg, cache = open_view(p)
        torch.manual_seed(111)
        model = _model(cfg)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
        portable = {name: value for name, value in cache.items() if name not in ("sqlite_entity", "adopted_preparation_fields")}
        try:
            result = execute_formula_epochs(model, optimizer, connection, pool, p["molecules"], p["store"], cfg,
                output, {**p["provenance"], "stage4_formula_cache_binding": portable}, device="cpu", stop_after_steps=stop)
            return result, {name: value.detach().clone() for name, value in model.state_dict().items()}
        finally:
            connection.close()
    complete, weights = run(tmp_path / "whole")
    partial, _ = run(tmp_path / "resumed", stop=2)
    resumed, actual = run(tmp_path / "resumed")
    assert partial["complete_schedule"] is False and resumed["resumed_from_step"] == 2
    assert complete["completed_epochs"] == resumed["completed_epochs"]
    assert complete["progress"] == resumed["progress"]
    assert complete["formal_training_completed"] is False
    assert all(torch.equal(value, actual[name]) for name, value in weights.items())


def test_heavy_probe_uses_stored_counts_without_decompressing_all_candidates(compact_source):
    import importlib.util
    p = compact_source
    build(p)
    connection, _, _, _ = open_view(p)
    try:
        # The real probe requires64 keys.  A trace proves the compact metrics
        # projection needs no expensive candidates UDF even on this tiny pool.
        connection.create_function("formula_keys_from_candidates", 1, lambda blob: (_ for _ in ()).throw(AssertionError("must not decode")), deterministic=True)
        rows = connection.execute("SELECT key,candidate_count,spectrum_count FROM main.labels WHERE status='ok' AND target>=0").fetchall()
        assert len(rows) == 5 and all(row[1] > 0 and row[2] > 0 for row in rows)
    finally:
        connection.close()


def test_independent_universe_truth_miss_remains_visible_without_candidate_injection(compact_source, monkeypatch):
    import src.pipeline.stage4_shared_formula_cache as shared
    from src.models.formula_net import FormulaCandidate, exact_formula_mass, formula_counts
    from src.pipeline.stage3_formula import FormulaUniverse
    p = compact_source
    database = p["universe"] / "formula_universes.sqlite"
    connection = sqlite3.connect(database)
    connection.execute("DELETE FROM universes WHERE observed_digest=(SELECT observed_digest FROM universes LIMIT 1)")
    connection.commit()
    connection.close()
    counts = formula_counts("CH4")
    def independent_universe(observations, cfg):
        assert all("molecular_formula" not in row and "normalized_smiles" not in row for row in observations)
        return FormulaUniverse("ok", [FormulaCandidate("CH4", counts, exact_formula_mass(counts), 0.)],
            np.zeros((1, 16), dtype="<f4"), {"candidate_count": 1})
    monkeypatch.setattr(shared, "generate_formula_universe", independent_universe)
    result = build(p, allow_missing_generation=True)
    connection, pool, _, cache = open_view(p)
    try:
        assert connection.execute("SELECT count(*) FROM examples").fetchone()[0] == 5
        assert len(pool) == 4 and cache["cache_status_counts"]["training_truth_outside_universe"] == 1
        miss = connection.execute("SELECT formula_keys,target FROM examples WHERE status='training_truth_outside_universe'").fetchone()
        assert json.loads(miss[0]) == ["CH4"] and miss[1] == -1
        assert result["overlay_unique_universes"] == 1
    finally:
        connection.close()


@pytest.mark.parametrize("kind", ["source", "overlay", "labels"])
def test_source_and_new_cache_files_cannot_be_symlink_redirected(compact_source, kind, tmp_path):
    p = compact_source
    source = p["universe"] / "formula_universes.sqlite"
    before = source.read_bytes()
    if kind == "source":
        saved = source.with_name("original.sqlite")
        source.rename(saved)
        source.symlink_to(saved)
    elif kind == "overlay":
        p["output"].mkdir()
        (p["output"] / "formula_universe_overlay.sqlite").symlink_to(source)
    else:
        (p["output"] / "fold_0").mkdir(parents=True)
        (p["output"] / "fold_0" / LABEL_DATABASE).symlink_to(source)
    with pytest.raises((ValueError, FileNotFoundError)):
        build(p)
    assert source.read_bytes() == before


def test_two_fold_views_bind_one_final_frozen_overlay_with_full_audited_masks(compact_source, tmp_path):
    p = compact_source
    folder = tmp_path / "fold_1"
    shutil.copytree(p["fold"], folder)
    molecules, audit = audit_formula_training(p["meta"], folder)
    old = p["old"].parents[1] / "fold_1/formula"
    audit, bound = bind_formula_training_audit(molecules, audit, p["meta"], folder, old, store=p["store"])
    prepare_formula_training_cache(molecules, p["store"], ObservedPrecursorTable(p["raw"]), old / "examples",
        FormulaTrainingConfig(**_plain_config(p["config"])), audit, universe_cache_path=p["universe"])
    checkpoint = old / "formula_weights.pt"
    torch.save({"formula": _model(p["config"]).state_dict(), "version": FORMULA_PIPELINE_VERSION,
        "config": _plain_config(p["config"]), "training_provenance": bound, "excluded_training_folds": [1],
        "formal_training_completed": True, "optimizer_steps": 7,
        "formula_examples_manifest_sha256": sha256_file(old / "examples/formula_examples_manifest.json")}, checkpoint)
    legacy = json.loads((old / "examples/formula_examples_manifest.json").read_text())
    write_json(old / "examples/cleanup_receipt.json", {"status": "completed", "checkpoint_sha256": sha256_file(checkpoint),
        "examples_manifest_sha256": sha256_file(old / "examples/formula_examples_manifest.json"),
        "original_sqlite_sha256": legacy["sqlite_sha256"]})
    (old / "examples/formula_examples.sqlite").unlink()
    result = prepare_shared_formula_views(p["raw"], p["meta"], tmp_path, p["store"].root, None,
        p["universe"], p["output"], p["config"], legacy_model_root=p["old"].parents[1], folds=[0, 1])
    manifests = [json.loads((p["output"] / f"fold_{fold}" / VIEW_MANIFEST).read_text()) for fold in (0, 1)]
    assert len({item["overlay_database_sha256"] for item in manifests}) == 1
    assert result["overlay_unique_universes"] == 0
    connection, pool, _, cache = open_verified_shared_formula_examples(p["output"] / "fold_1", molecules, audit, p["store"], p["config"])
    connection.close()
    assert len(pool) == 5
    assert cache["legacy_example_manifest_sha256"] != sha256_file(p["old"] / "examples/formula_examples_manifest.json")
