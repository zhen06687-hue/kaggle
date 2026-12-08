"""Local semantic/fold/cursor tests; no claim of real CUDA training or CV."""
from dataclasses import asdict
from types import SimpleNamespace
import json

import numpy as np
import pytest

from src.pipeline.stage5_training import (FORMAT, Stage5RetrieverTrainingConfig,
    _digest, _epoch_evidence, balanced_epoch_batches, build_stage5_pool,
    cosine_learning_rate, load_np_membership, validate_resume,
    validate_stage5_checkpoint)


def molecule(key, rows, natural=(), domain=()):
    return SimpleNamespace(key=key, smiles="CCO", row_ids=list(rows),
        natural_row_ids=list(natural), domain_row_ids=list(domain), exact_mass=46., formula="C2H6O")


def metadata(rows):
    return [{"row_id": rid, "ingest_lib": source, "is_clean": True,
        "instrument_type": "timsTOF"} for rid, source in enumerate(rows)]


def test_source_selection_is_fold_contained_and_pluskal_requires_external_membership():
    sources = ["riken", "gnps", "mona", "massbank", "enveda-np-examples",
        "pluskal_ms2", "enveda-180", "unreviewed", "pluskal_ms2"]
    original = [molecule("allowed", range(8)), molecule("not_np", [8])]
    selected, audit = build_stage5_pool(original, metadata(sources),
        np_membership_keys={"allowed"}, excluded_keys={"heldout"})
    assert len(selected) == 1
    assert selected[0].natural_row_ids == list(range(6))
    assert selected[0].domain_row_ids == [6]
    assert selected[0].row_ids == list(range(7))
    assert audit["excluded_source_spectrum_counts"] == {"pluskal-ms2": 1, "unreviewed": 1}
    assert audit["public_sources_are_not_all_proven_natural_products"] is True
    with pytest.raises(ValueError, match="outer validation"):
        build_stage5_pool(original, metadata(sources), np_membership_keys=set(), excluded_keys={"allowed"})


def test_np_examples_not_mixed_into_enveda180_domain_and_other_instruments_excluded():
    rows = metadata(["enveda-np-examples", "enveda-180", "enveda-180"])
    rows[2]["instrument_type"] = "Orbitrap"
    pool, _ = build_stage5_pool([molecule("x", [0, 1, 2])], rows, np_membership_keys=set())
    assert pool[0].natural_row_ids == [0]
    assert pool[0].domain_row_ids == [1]
    assert 2 not in pool[0].row_ids
    rows[0]["is_clean"] = False
    with pytest.raises(ValueError, match="Unclean"):
        build_stage5_pool([molecule("x", [0, 1, 2])], rows, np_membership_keys=set())


def test_balanced_epoch_covers_all_public_spectra_and_reports_repeated_domain_windows():
    cfg = Stage5RetrieverTrainingConfig(batch_size=5, max_spectra=2)
    molecules = [molecule("a", range(21), natural=range(20), domain=[20])]
    batches, target = balanced_epoch_batches(molecules, cfg, 0)
    natural = [w for batch in batches for w, kind in batch if kind == "public_np"]
    domain = [w for batch in batches for w, kind in batch if kind == "enveda180"]
    assert sorted(r for w in natural for r in w.row_ids) == list(range(20))
    assert len(natural) == 10 and len(domain) == 3
    assert target["domain_sampling_repeated_windows"] == 2
    assert target["natural_fraction_actual"] == 10 / 13
    assert all(len(batch) <= cfg.batch_size for batch in batches)
    assert batches == balanced_epoch_batches(molecules, cfg, 0)[0]
    assert batches != balanced_epoch_batches(molecules, cfg, 1)[0]


def test_full_batches_have_exact_80_20_ratio_and_partial_batch_is_honest():
    cfg = Stage5RetrieverTrainingConfig(batch_size=10, max_spectra=1)
    molecules = [molecule("x", range(29), natural=range(17), domain=range(17, 29))]
    batches, target = balanced_epoch_batches(molecules, cfg, 0)
    for batch in batches:
        if len(batch) == 10:
            assert sum(kind == "public_np" for _, kind in batch) == 8
    assert target["natural_windows"] == 17
    assert target["domain_window_presentations"] == 5
    assert target["domain_windows_not_presented"] == 7
    assert target["all_domain_rows_covered"] is False


def test_cosine_reaches_both_small_lr_endpoints():
    assert cosine_learning_rate(0, 101) == 5e-5
    assert cosine_learning_rate(100, 101) == 5e-6
    assert all(cosine_learning_rate(i + 1, 101) <= cosine_learning_rate(i, 101) for i in range(100))


@pytest.mark.parametrize("updates", [dict(epochs=1), dict(epochs=4), dict(batch_size=256),
    dict(natural_fraction=.2), dict(learning_rate=2e-4), dict(fingerprint_pos_weight=0)])
def test_formal_recipe_rejects_unrequested_or_invalid_changes(updates):
    with pytest.raises(ValueError):
        Stage5RetrieverTrainingConfig(**updates).validate()


def test_resumable_cursor_bound_to_parent_fold_pool_and_exact_consumed_prefix():
    cfg = Stage5RetrieverTrainingConfig(batch_size=5, max_spectra=1)
    pool = [molecule("x", range(11), natural=range(8), domain=range(8, 11))]
    schedules = [balanced_epoch_batches(pool, cfg, epoch)[0] for epoch in range(3)]
    parent, binding, provenance = {"parent_checkpoint_sha256": "a" * 64}, {"code": "b" * 64}, {"excluded_training_folds": [0]}
    state = {"format": FORMAT, "config": asdict(cfg), "training_provenance": provenance,
        "initialization": parent, "pool_sha256": "c" * 64, "implementation_binding": binding,
        "training_progress": {"epoch_index": 1, "next_batch": 1, "optimizer_steps": 3},
        "epoch_coverage": [_epoch_evidence(schedules[0], 0)]}
    kwargs = dict(config=cfg, provenance=provenance, parent=parent,
        pool_sha256="c" * 64, binding=binding, schedules=schedules)
    assert validate_resume(state, **kwargs)["optimizer_steps"] == 3
    for field, value in [("pool_sha256", "d" * 64), ("initialization", {}),
        ("training_provenance", {"excluded_training_folds": [1]}), ("epoch_coverage", [])]:
        with pytest.raises(ValueError):
            validate_resume({**state, field: value}, **kwargs)
    with pytest.raises(ValueError, match="cursor"):
        validate_resume({**state, "training_progress": {"epoch_index": 1, "next_batch": 0, "optimizer_steps": 3}}, **kwargs)


def completed_fixture():
    cfg = Stage5RetrieverTrainingConfig(batch_size=5)
    initialization = {"same_fold_and_data_verified": True, "frozen_parent_source_verified": True,
        "parent_checkpoint_sha256": "a" * 64}
    coverage = [{"epoch": i + 1, "all_scheduled_batches_completed": True, "batches_completed": 2,
        "natural_windows_presented": 8, "domain_windows_presented": 2} for i in range(3)]
    targets = [{"batches": 2, "natural_windows": 8, "domain_window_presentations": 2,
        "window_presentations": 10, "natural_fraction_actual": .8,
        "public_np_all_rows_covered": True} for i in range(3)]
    selection = {"official_fold_audit_sha256": "b" * 64}
    payload = {"stage5_format": FORMAT, "config": asdict(cfg), "formal_training_completed": True,
        "training_provenance": {"excluded_training_folds": [0]}, "stage5_epoch_coverage": coverage,
        "stage5_epoch_targets": targets,
        "initialization": initialization, "implementation_binding": {"code": "c" * 64},
        "pool_selection_audit_sha256": _digest(selection)}
    report = {"config": asdict(cfg), "formal_training_completed": True,
        "training_provenance": payload["training_provenance"], "epoch_coverage": coverage,
        "epoch_targets": targets,
        "initialization": initialization, "implementation_binding": payload["implementation_binding"],
        "optimizer_steps": 6, "checkpoint_sha256": "d" * 64,
        "pool_selection_audit_sha256": _digest(selection), "pool_selection_audit": selection,
        "training_progress": {"epoch_index": 3, "next_batch": 0, "optimizer_steps": 6}}
    return payload, report


def test_completion_requires_real_epoch_evidence_fold_and_preserved_parent_code():
    payload, report = completed_fixture()
    validate_stage5_checkpoint(payload, report, checkpoint_sha256="d" * 64, fold=0)
    for modified in [dict(payload, formal_training_completed=False),
        dict(payload, stage5_epoch_coverage=[]), dict(payload, initialization={}),
        dict(payload, config={**payload["config"], "smoke_steps": 1})]:
        with pytest.raises(ValueError):
            validate_stage5_checkpoint(modified, report, checkpoint_sha256="d" * 64, fold=0)
    with pytest.raises(ValueError):
        validate_stage5_checkpoint(payload, report, checkpoint_sha256="d" * 64, fold=1)
    with pytest.raises(ValueError):
        validate_stage5_checkpoint(payload, report, checkpoint_sha256="e" * 64, fold=0)


def test_np_membership_uses_public_flags_and_accepts_candidate_db_bytes_schema(tmp_path):
    from src.retrieval.candidate_db import SOURCE_FLAGS
    from src.utils.artifacts import sha256_file
    np.save(tmp_path / "keys.npy", np.array([b"NPKEY", b"TRAINKEY", b"PUBLICKEY"], dtype="S14"))
    np.save(tmp_path / "source_flags.npy", np.array([SOURCE_FLAGS["coconut"], SOURCE_FLAGS["train"], SOURCE_FLAGS["hmdb"]], dtype="<u4"))
    manifest = {"files": {name: {"sha256": sha256_file(tmp_path / name),
        "bytes": (tmp_path / name).stat().st_size} for name in ("keys.npy", "source_flags.npy")}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    selected, proof = load_np_membership(tmp_path, ["NPKEY", "TRAINKEY", "PUBLICKEY"])
    assert selected == {"NPKEY", "PUBLICKEY"}
    assert proof["train_bit_used"] is False


def test_stage5_embed_cli_defaults_are_twenty_workers_and_batch8192():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "scripts/embed_stage5_catalog.py"
    spec = importlib.util.spec_from_file_location("stage5_embedding_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args = module.parser().parse_args(sum((["--" + key, "fixture"] for key in
        ("candidate-db", "fold-models", "mechanical-manifest", "cv-root", "raw-train", "metadata", "observed-cache-manifest", "output")), []))
    assert args.batch_size == 8192 and args.workers == 20 and args.precision == "bf16"
