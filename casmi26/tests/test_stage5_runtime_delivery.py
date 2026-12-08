"""CPU fixture contracts only; these tests never claim actual GPU performance."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from src.inference import stage5_runtime as R
from src.inference import stage5_bundle as B
from src.inference import stage5_smoke_notebook as N
from src.inference.submission import write_submission, validate_submission


@pytest.mark.parametrize("flag", [None, "", "0", "false", "False", "1", "True", " ", "\n"])
@pytest.mark.parametrize("matches", [True, False])
def test_public3_double_lock_any_nonempty_rerun_always_full(monkeypatch, flag, matches):
    if flag is None:
        monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    else:
        monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", flag)
    actual = R.PUBLIC_TEST_SHA256 if matches else "f" * 64
    smoke = R.is_public_commit_smoke(actual)
    assert smoke == (not bool(flag) and matches)
    ids = [f"fixture-{i}" for i in range(400)]
    assert R.select_inference_ids(ids, smoke) == (ids[:3] if smoke else ids)


def test_real_ten_assertions_on_three_fixture_predictions_and_397_fallbacks(tmp_path):
    ids = [f"fixture-{i}" for i in range(400)]
    real = [{"molecule_id": ids[i], "smiles": "CCO;CCC"} for i in range(3)]
    rows = R.compose_public_smoke_rows(ids, real, "CCN")
    assert len(rows) == 400 and all(row["smiles"] == "CCN" for row in rows[3:])
    output = tmp_path / "submission.csv"
    checks = write_submission(rows, ids, output)
    assert checks["all_passed"] and checks["assertions_count"] == 10
    assert validate_submission(output, ids, csv_path=output)["all_passed"]
    with pytest.raises(ValueError):
        R.compose_public_smoke_rows(ids, real[:2], "CCN")


def test_projection_over_two_hours_is_logged_without_fake_full400_success():
    report = R.performance_report(actual_molecules=3, total_seconds=300, loop_seconds=290)
    assert report["projected_400_seconds"] > 7200
    assert report["projection_exceeds_target"] and not report["projection_causes_error"]
    assert not report["actual_full400_within_45_minutes"]
    assert R.performance_report(actual_molecules=400, total_seconds=2700, loop_seconds=2600)["actual_full400_within_45_minutes"]
    assert not R.performance_report(actual_molecules=400, total_seconds=2701, loop_seconds=2600)["actual_full400_within_45_minutes"]
    with pytest.raises(ValueError):
        R.performance_report(actual_molecules=3, total_seconds=3, loop_seconds=4)


def test_observed_energy_lists_and_known_instrument_category_are_preserved():
    row = {"precursor_mz": 400., "instrument_type": "Bruker timsTOF", "collision_energy_ev": [20., 40., 20.],
        "ms2_mzs": [100., 200.], "ms2_normalized_intensities": [.4, .6], "adduct": "[M+H]+"}
    observations = R.forward_observation_rows([row])
    assert [r["collision_energy_ev"] for r in observations] == [20., 40.]
    assert all(r["instrument"] == "QTOF" for r in observations)
    unknown = R.forward_observation_rows([{**row, "collision_energy_ev": [], "instrument_type": "unknown"}])[0]
    assert unknown["collision_energy_ev"] is None and unknown["instrument"] == "unknown"
    assert R.instrument_family("Orbitrap CID") == "IT-FT"
    assert R.instrument_family("LTQ Orbitrap CID") == "IT-FT"
    assert R.instrument_family("Orbitrap HCD") == "Orbitrap"
    assert R.instrument_family("IT-FT") == "IT-FT"


def _tiered_fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "MAX_SMALL_BYTES", 2048)
    monkeypatch.setattr(B, "EDGE_BYTES", 128)
    data = tmp_path / "index.npy"
    np.save(data, np.zeros((1024, 8), dtype=np.float16), allow_pickle=False)
    small = tmp_path / "model.txt"; small.write_text("actual small model bytes")
    rows = [{"path": "index.npy", "role": "embedding", "size_bytes": data.stat().st_size,
        "sha256": B.file_sha256(data), "edge_digest": B._edge_digest(data), "npy_header": B._npy_header(data)},
        {"path": "model.txt", "role": "model", "size_bytes": small.stat().st_size, "sha256": B.file_sha256(small)}]
    manifest = tmp_path / B.MANIFEST_NAME
    manifest.write_text(json.dumps({"format": B.FORMAT, "integrity_policy": B.RUNTIME_POLICY, "files": rows}))
    return B.TieredAssetVerifier(root=tmp_path, expected_manifest_sha256=B.file_sha256(manifest)), rows, data, small


def test_tiered_verifier_hashes_small_assets_and_honestly_reports_partial_bulk_scope(tmp_path, monkeypatch):
    verifier, rows, data, small = _tiered_fixture(tmp_path, monkeypatch)
    proof = verifier.verify(data, rows[0]["sha256"], expected_bytes=rows[0]["size_bytes"])
    assert proof["verified"] and not proof["full_runtime_sha256_verified"] and not proof["hash_read_this_call"]
    assert verifier.verify(small, rows[1]["sha256"])["full_runtime_sha256_verified"]
    report = verifier.report()
    assert report["large_asset_edge_checks"] == 1 and not report["runtime_full_large_asset_sha256_performed"]
    assert report["actual_runtime_full_sha_bytes"] == small.stat().st_size
    # Explicitly demonstrate the limit: unchanged header/size/edges does not
    # recheck middle bytes. The report must NEVER call this a full runtime SHA.
    with data.open("r+b") as stream:
        stream.seek(4000); stream.write(b"\x01")
    assert B.file_sha256(data) != rows[0]["sha256"]
    assert not verifier.verify(data, rows[0]["sha256"])["full_runtime_sha256_verified"]


def test_tiered_verifier_rejects_header_edge_size_model_and_unknown_large_changes(tmp_path, monkeypatch):
    verifier, rows, data, small = _tiered_fixture(tmp_path, monkeypatch)
    with data.open("r+b") as stream:
        stream.seek(data.stat().st_size - 1); stream.write(b"\x01")
    with pytest.raises(ValueError, match="edge"):
        verifier.verify(data, rows[0]["sha256"])
    small.write_text("changed model")
    with pytest.raises(ValueError):
        verifier.verify(small, rows[1]["sha256"])
    unknown = tmp_path / "unknown.bin"; unknown.write_bytes(b"x" * 3000)
    with pytest.raises(ValueError, match="Unknown large"):
        verifier.verify(unknown, B.file_sha256(unknown))


def test_notebook_and_embedded_worker_compile_and_preserve_cuda_provider():
    notebook = N.stage5_smoke_notebook("a" * 64)
    assert notebook["metadata"]["gpu"] is True
    code = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    for cell in code:
        compile(cell, "fixture-notebook", "exec")
    ns = {}; exec(code[0], ns)
    worker = ns["PUBLIC3_WORKER_SOURCE"]
    assert hashlib.sha256(worker.encode()).hexdigest() == ns["EXPECTED_PUBLIC3_WORKER_SHA256"]
    compile(worker, "fixture-worker", "exec")
    assert "--no-index" in code[1] and "--no-deps" in code[1]
    assert "Never override system CUDA Torch" in code[1]
    assert not ns["RUN_FULL400_BENCHMARK"]
    bench = N.stage5_smoke_notebook("a" * 64, full400_benchmark=True)
    ns2 = {}; exec("".join(bench["cells"][1]["source"]), ns2)
    assert ns2["RUN_FULL400_BENCHMARK"] is True


def _run_worker_fixture(tmp_path, monkeypatch, flag, matches):
    if flag is None: monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    else: monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", flag)
    source = N.smoke_worker_source()
    ns = {"__name__": "fixture", "__file__": str(tmp_path / "worker.py")}; exec(source, ns)
    ids = [f"fixture-{i}" for i in range(400)]
    test = tmp_path / "test.parquet"
    pl.DataFrame({"molecule_id": ids}).write_parquet(test)
    original_sha = ns["sha"]
    ns["sha"] = lambda path: (R.PUBLIC_TEST_SHA256 if matches else "f" * 64) if Path(path) == test else original_sha(path)
    calls = []
    def full(root, test_path, output, **kwargs):
        current = pl.read_parquet(test_path)["molecule_id"].unique(maintain_order=True).to_list()
        calls.append((Path(test_path), current, kwargs))
        checks = write_submission([{"molecule_id": q, "smiles": "CCC"} for q in current], current, output)
        report = {"status": R.FULL_STATUS, "actual_inference_molecules": len(current), "test_molecules": len(current),
            "fallback_molecules": 0, "actual_cuda_scoring_verified": True, "catalogue": {"rows": 4230315},
            "inference_loop_elapsed_seconds": 0., "submission_validation": checks}
        Path(output).with_name(R.REPORT_NAME).write_text(json.dumps(report))
        return report
    ns["checked_api"] = lambda *args: ({"run_full_inference": full, "verify_bundle": lambda *a, **k: None}, {"candidate_count": 4230315})
    from src.inference import stage4_bundle
    monkeypatch.setattr(stage4_bundle, "_system_cuda_snapshot", lambda *a: None)
    fake = SimpleNamespace(version=SimpleNamespace(cuda="fixture"), cuda=SimpleNamespace(
        is_available=lambda: True, device_count=lambda: 2, get_device_name=lambda i: "Tesla T4"))
    monkeypatch.setitem(__import__("sys").modules, "torch", fake)
    monkeypatch.setattr(ns["signal"], "signal", lambda *a: None)
    monkeypatch.setattr(ns["signal"], "setitimer", lambda *a: None)
    output = tmp_path / "submission.csv"
    result = ns["main"](["--bundle-root", str(tmp_path / "bundle"), "--dependency-root", str(tmp_path / "deps"),
        "--test-path", str(test), "--output-path", str(output), "--cache-root", str(tmp_path / "cache"),
        "--bundle-manifest-sha256", "a" * 64, "--timeout-seconds", "120"])
    return result, calls, output


def test_worker_public3_runs_three_real_and_checks_all_400_format_rows(tmp_path, monkeypatch):
    result, calls, output = _run_worker_fixture(tmp_path, monkeypatch, "", True)
    assert result == 0 and len(calls) == 1 and len(calls[0][1]) == 3
    assert calls[0][2]["expected_molecules"] == 3 and calls[0][2]["require_t4x2"] is True
    report = json.loads(output.with_name(R.REPORT_NAME).read_text())
    assert report["status"] == R.SMOKE_STATUS and report["fallback_molecules"] == 397
    assert report["submission_validation"]["assertions_count"] == 10
    assert not report["actual_full400_runtime_measured"]


@pytest.mark.parametrize("flag,matches", [("0", True), ("false", True), (" ", True), ("", False), (None, False)])
def test_worker_hidden_or_any_nonempty_rerun_dispatches_original_full_test(tmp_path, monkeypatch, flag, matches):
    result, calls, output = _run_worker_fixture(tmp_path, monkeypatch, flag, matches)
    assert result == 0 and len(calls) == 1 and len(calls[0][1]) == 400
    assert calls[0][0] == tmp_path / "test.parquet" and "expected_molecules" not in calls[0][2]
    assert not (tmp_path / "stage5_public3").exists()


def test_real_spawn_workers_keep_external_peak_mmaps_and_respect_global_view_mask(tmp_path):
    """Tiny real RDKit/library/process check; not a performance measurement."""
    from dataclasses import replace
    import shutil
    from test_stage4_parallel import _sources, sha
    from src.pipeline import stage4_parallel as P
    descriptor, task, keys, _ = _sources(tmp_path)
    external = tmp_path / "external"
    shutil.copytree(Path(descriptor.library_root), external)
    manifest = json.loads((external / "manifest.json").read_text())
    manifest.update(status="complete", stage5_external_source={"record_filtering_verified": True})
    (external / "manifest.json").write_text(json.dumps(manifest))
    descriptor = replace(descriptor, options={**descriptor.options, "stage5_external_libraries": [
        {"root": str(external), "manifest_sha256": sha(external / "manifest.json")}]})
    mask = tmp_path / "only_external.npy"; np.save(mask, np.asarray([False, True]))
    task = {**task, "reference_mask_path": str(mask), "reference_mask_sha256": sha(mask)}
    with R.Stage5ParallelChemistry(descriptor, max_workers=2, tiered_audit={}) as pool:
        values = pool.prepare_queries([{**task, "query_id": "external-fixture-" + str(i)} for i in range(4)])
        loaded = [P.load_prepared_result(value) for value in values]
        assert all(row["raw"]["multi"] for row in loaded)
        # The only admitted reference is external global raw row 1, not the
        # forbidden official row 0 or an accidental external-local row 0.
        assert all(row["raw"]["multi"][0]["reference_row_id"] == 1 for row in loaded)
    report = pool.report()
    assert report["max_workers"] == 2 and report["tasks_completed"] == report["tasks_submitted"] == 4
    assert report["failures"] == 0 and report["actual_initialized_worker_count"] == 2
    for profile in report["worker_initializations"]:
        assert profile["readonly_mmap"] and not profile["cuda_initialized"]
        assert profile["spectral_source_count"] == 2
        assert profile["spectral_readonly_mmap_by_source"] == [True, True]
        assert profile["small_global_routing_arrays_readonly"]
        assert profile["global_concatenated_peak_array_created"] is False


def test_clean_engine_records_bind_complete_raw_stage2_scores_beyond_shortlist():
    from src.pipeline.stage5_features import make_score_binding, feature_matrix
    from src.evaluation.stage4_np_views import NaturalProductMask
    engine = R.Stage5FeatureEngine.__new__(R.Stage5FeatureEngine)
    engine.stage5_model_binding = make_score_binding(retriever_checkpoints_sha256={2: "a" * 64},
        embedding_manifests_sha256={2: "b" * 64}, formula_checkpoints_sha256={2: "c" * 64},
        reporting_fold=2, calibration={"pos_weight": 30., "temperature": 1.})
    engine.provenance = {}
    engine.catalog = SimpleNamespace(manifest={"source_flags": {"train": 1, "coconut": 2}})
    engine.extra_channels = None; engine.stage2_config = None
    engine.guard_contexts = {}; engine._stage5_view_states = {}
    candidate = {"key": "A" * 14, "smiles": "CCO", "catalog_row_id": 0, "exact_mass": 46.04186, "source_flags": 1}
    raw = {"multi": [{"key": "A" * 14, "score": .95, "components": {"entropy": .95}},
        {"key": "B" * 14, "score": .90, "components": {"entropy": .9}}]}
    mask = NaturalProductMask("NP_CLASS_2", frozenset(), frozenset(), frozenset())
    state = {"ids": ["fixture"], "pools": [[candidate]], "channels": [{candidate["key"]: {"cosine": .1}}],
        "evidence": [raw], "groups": [[]], "hypotheses": [[{"neutral_mass": 46.04186}]],
        "formula": {"fixture": {"status": "ok", "probabilities": {"C2H6O": 1.}}},
        "membership_keys": frozenset(), "mask": mask, "allowed": np.asarray([True])}
    record = engine._records(state)[0]
    assert feature_matrix(record, require_inference=True).shape[0] == 1
    guard = engine.guard_contexts[("NP_CLASS_2", "fixture")]
    assert len(guard["stage2_all_candidate_scores"]) == 2
    assert guard["stage2_all_candidate_scores"]["B" * 14] == .9
    assert record["stage5_stage2_score_table_sha256"] == guard["stage2_all_candidate_scores_sha256"]


def test_formal_release_refuses_missing_actual_evidence(tmp_path):
    with pytest.raises(ValueError, match="actual evidence: cv"):
        B.validate_release_evidence(tmp_path, {"files": [], "evidence": {}})


def test_pubchem_prior_is_row_aligned_and_symmetric_for_masked_dynamic_candidates(tmp_path):
    from src.retrieval.stage4_catalog import OnceSHA256Verifier
    counts = np.asarray([0, 17, 0], dtype="<u8")
    available = np.asarray([1, 1, 0], dtype="u1")
    names = ("pubchem_pmid_count.npy", "pubchem_pmid_available.npy")
    for name, array in zip(names, (counts, available)):
        np.save(tmp_path / name, array, allow_pickle=False)
    files = {name: {"sha256": B.file_sha256(tmp_path / name), "size_bytes": (tmp_path / name).stat().st_size} for name in names}
    catalog = SimpleNamespace(root=tmp_path, count=3, manifest={"files": files}, manifest_sha256="d" * 64,
        arrays={"keys": np.asarray(["A" * 14, "B" * 14, "C" * 14], dtype="S14")}, verifier=OnceSHA256Verifier())
    prior = R.catalogue_pubchem_prior(catalog)
    rows = [{"key": "A" * 14, "catalog_row_id": 0}, {"key": "B" * 14, "catalog_row_id": 1},
        {"key": "C" * 14, "catalog_row_id": 2}]
    value = prior(rows)
    assert value["A" * 14] == {"pubchem_pmid_count": 0, "pubchem_pmid_available": 1}
    assert value["B" * 14]["pubchem_pmid_count"] == 17 and "C" * 14 not in value
    # Same identity is now a permitted independent graph in a masked view. The
    # provider must not recover its denied global row by a bibliographic key.
    assert prior([{"key": "B" * 14, "catalog_row_id": None}]) == {}
    with pytest.raises(ValueError, match="identity/row mismatch"):
        prior([{"key": "B" * 14, "catalog_row_id": 0}])
