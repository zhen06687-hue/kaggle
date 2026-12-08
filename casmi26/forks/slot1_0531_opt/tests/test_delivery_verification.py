"""Synthetic artifact fixtures test acceptance, never a real GPU experiment.

All GPU/resource records below are simulated. Positive-path returns stay in
memory under pytest; no actual operator success receipt is created or promoted.
CSV identity checks use the installed real pinned RDKit.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


m = load("_stage6b_delivery_test", ROOT / "delivery_verification.py")
fixtures = load("_stage6b_delivery_synthetic_fixture_support", ROOT / "tests/test_production_validation.py")
pv = fixtures.m


def write_json(path, value, *, indent=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=indent, allow_nan=False) + "\n")
    return path


def refresh_receipt(root, receipt):
    values = [{"file": name, "size_bytes": (root / name).stat().st_size, "sha256": pv.sha_file(root / name)}
        for name in m.REQUIRED_DOWNLOADS]
    document = {"format": "stage6b-actual-production-download-v1", "kernel_ref": "test/fixture-not-an-actual-experiment",
        "kernel_id": 1, "version": 1, "native_status": "COMPLETE", "read_only": True,
        "save_calls": 0, "submit_calls": 0, "download_completed": True,
        "all_nine_required_files_downloaded": True, "missing_required_files": [],
        "files": values, "total_downloaded_file_bytes": sum(row["size_bytes"] for row in values)}
    write_json(receipt, document, indent=2)


def fixture(tmp_path, *, elapsed_seconds=10., final_seconds=None):
    seed = tmp_path / "synthetic-seed"; seed.mkdir()
    args, kwargs = fixtures.production_fixture(seed)
    public_test, proposed_csv, baseline_csv, evidence = args
    root = tmp_path / "downloaded"; root.mkdir()
    for name, source in (("submission.csv", proposed_csv), ("baseline_same_run.csv", baseline_csv),
            ("stage6b_production/input/test.parquet", public_test)):
        target = root / name; target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source, target)
    cache_path = write_json(seed / "original-cache-not-downloaded.json", evidence["baseline_cache"])
    evidence["baseline_cache_path"] = str(cache_path)
    main_path = write_json(root / "execution_receipt.json", evidence["main_execution_receipt"])
    counter_path = write_json(root / "stage6b_counterfactual_same_run.json", evidence["counterfactual"])
    environment = {"python_version": "3.13.0 (synthetic test fixture)", "torch_version": "2.8.0+cu128",
        "torch_cuda_version": "12.8", "torch_file": "/usr/local/lib/python3.13/site-packages/torch/__init__.py",
        "actual_cuda_available": True, "actual_cuda_device_count": 2, "predictor_device": "cuda:1"}
    score_rows, lookup = [], {}
    for mid in evidence["processed_query_ids"]:
        candidates = evidence["baseline_cache"]["scored_candidates"][mid]
        score_rows.append({"molecule_id": mid, "smiles": candidates, "candidate_ids": ["0", "1", "2"],
            "spec_available": [True] * 3, "formula_available": [True] * 3,
            "cosine_mean": [.2, .3, .4], "formula_logit_mean": [2., 2., 2.],
            "z_ours_spec": [-1., 0., 1.], "z_ours_formula": [0., 0., 0.]})
        lookup[mid] = dict(zip(candidates, [-.5, 0., .5]))
    ensemble = {"raw_outputs": score_rows, "ours_scores": lookup,
        "adapter_report": deepcopy(evidence["adapter_report"]),
        "actual_gpu_forward_audit": deepcopy(evidence["actual_gpu_forward_audit"]), "runtime_environment": environment}
    ensemble_path = write_json(root / "stage6b_stage5_ensemble_scores.json", ensemble)
    fallback = {"format": "stage6b-baseline-fallback-events-v1", "actual_fill_operations_observed": True,
        "fresh_current_run_counters": True, "fallback_molecule_ids": [], "count": 0}
    fallback_path = write_json(root / "stage6b_production/baseline_fallback_actual.json", fallback)
    evidence.update(main_execution_receipt_path=str(main_path), counterfactual_path=str(counter_path),
        ensemble_scores_path=str(ensemble_path), runtime_environment=environment,
        actual_stage5_neural_scored_queries=400, actual_stage5_unsupported_query_count=0,
        baseline_fallback_actual=fallback, baseline_fallback_actual_path=str(fallback_path),
        baseline_fallback_actual_sha256=pv.sha_file(fallback_path),
        baseline_main_execution_receipt_sha256=pv.sha_file(main_path), counterfactual_sha256=pv.sha_file(counter_path),
        raw_ensemble_scores_sha256=pv.sha_file(ensemble_path))
    evidence["runtime_metrics"].update(elapsed_run_seconds=elapsed_seconds,
        sampling_finished_monotonic=evidence["runtime_metrics"]["run_started_monotonic"] + elapsed_seconds)
    validation = pv.validate_production_run(public_test, root / "submission.csv", root / "baseline_same_run.csv", evidence,
        **kwargs, effective_test_path=root / "stage6b_production/input/test.parquet")
    assert validation["submission_ready"], validation["blocked_reasons"]
    sources = {name: pv.sha_file(ROOT / name) for name in m.EMBEDDED_SOURCES}
    runtime = deepcopy(evidence)
    for name, relative in m.REPORTED_PATHS.items():
        runtime[name] = "/kaggle/working/" + relative
    runtime.update(format="stage6b-production-fixed-prior-evidence-v1", source_commitments=sources,
        validation=validation, whole_notebook_elapsed_seconds_at_final_evidence=(
            elapsed_seconds + .5 if final_seconds is None else final_seconds),
        new_250_np_validation_run=False, new_250_np_validation_waived_by_user=True,
        validation_or_leaderboard_gain_claimed=False)
    write_json(root / "stage6b_production_runtime_report.json", runtime)
    write_json(root / "stage6b_production_validation.json", validation, indent=2)
    receipt = tmp_path / "synthetic-download-receipt.json"
    refresh_receipt(root, receipt)
    return {"root": root, "receipt": receipt, "public_test": public_test,
        "manifest": kwargs["bundle_manifest_path"], "manifest_sha": kwargs["expected_manifest_sha256"], "sources": sources}


def verify(data):
    return m.verify_delivery(data["root"], data["receipt"], data["public_test"], data["manifest"], data["sources"],
        expected_public_test_sha256=pv.sha_file(data["public_test"]), expected_manifest_sha256=data["manifest_sha"])


def update_json(data, name, mutation):
    path = data["root"] / name
    value = json.loads(path.read_text()); mutation(value); write_json(path, value)
    refresh_receipt(data["root"], data["receipt"])


def test_simulated_complete_artifacts_exercise_acceptance_without_writing_real_receipt(tmp_path, capsys):
    data = fixture(tmp_path)
    before = {name: pv.sha_file(data["root"] / name) for name in m.REQUIRED_DOWNLOADS}
    frozen_before = {name: pv.sha_file(ROOT / name) for name in m.EMBEDDED_SOURCES}
    result = verify(data)
    assert result["status"] == "ACTUAL_GPU_PRODUCTION_DELIVERY_VERIFIED", result["blocked_reasons"]
    assert result["actual_current_molecules"] == 400 and result["actual_full_inference_verified"]
    assert result["actual_t4x2_verified"] and result["all_five_nn_and_five_formula_models_executed"]
    assert result["ten_format_assertions_verified"] and result["actual_runtime_seconds"] == 10.5
    assert result["meaningful_nonzero_same_run_difference_verified"]
    assert result["causal_candidate_formula_rank1_guards_verified"] and result["submission_ready"]
    assert result["source_code_and_manifest_bound"] and not result["np250_cv_success_claimed"]
    assert not result["inline_cache_downloaded"] and not result["reported_execution_paths_rewritten"]
    assert result["reported_paths"]["ensemble_scores_path"] == "/kaggle/working/stage6b_stage5_ensemble_scores.json"
    assert result["local_verification_relative_paths"]["ensemble_scores_path"] == "stage6b_stage5_ensemble_scores.json"
    assert {name: pv.sha_file(data["root"] / name) for name in m.REQUIRED_DOWNLOADS} == before
    assert {name: pv.sha_file(ROOT / name) for name in m.EMBEDDED_SOURCES} == frozen_before
    assert capsys.readouterr().out == ""
    assert "query_0000" not in json.dumps(result) and "CCCCO" not in json.dumps(result)


def test_post_download_file_tamper_is_not_accepted_even_when_report_booleans_true(tmp_path):
    data = fixture(tmp_path)
    with (data["root"] / "submission.csv").open("ab") as stream: stream.write(b"\n")
    result = verify(data)
    assert not result["submission_ready"] and "download_size_mismatch" in result["blocked_reasons"]


def test_missing_or_wrong_native_status_blocks_actual_delivery(tmp_path):
    data = fixture(tmp_path)
    value = json.loads(data["receipt"].read_text()); value["native_status"] = "ERROR"; write_json(data["receipt"], value)
    result = verify(data)
    assert result["status"] == "BLOCKED_PRODUCTION_DELIVERY_VERIFICATION"
    assert "native_production_not_COMPLETE" in result["blocked_reasons"]


def test_rehashed_receipt_does_not_authorize_changed_score_file(tmp_path):
    data = fixture(tmp_path)
    update_json(data, "stage6b_stage5_ensemble_scores.json", lambda value: value["raw_outputs"][0]["candidate_ids"].reverse())
    result = verify(data)
    assert not result["submission_ready"]
    assert "actual_downloaded_score_or_receipt_SHA_differs_from_runtime" in result["blocked_reasons"]


def test_reported_paths_are_checked_and_not_used_as_local_filesystem_authority(tmp_path):
    data = fixture(tmp_path)
    update_json(data, "stage6b_production_runtime_report.json", lambda value: value.update(ensemble_scores_path="/tmp/unapproved-file.json"))
    result = verify(data)
    assert not result["submission_ready"] and "reported_execution_path_differs_from_frozen_producer" in result["blocked_reasons"]


def test_wrong_frozen_source_commitment_is_not_fixed_by_copying_report_values(tmp_path):
    data = fixture(tmp_path)
    data["sources"]["ours_adapter.py"] = "e" * 64
    result = verify(data)
    assert not result["submission_ready"] and "frozen_control_source_changed" in result["blocked_reasons"]


def test_actual_resource_unknown_cannot_be_overridden_by_ready_booleans(tmp_path):
    data = fixture(tmp_path)
    update_json(data, "stage6b_production_runtime_report.json", lambda value: value["runtime_metrics"]["memory"].update(
        cgroup_peak_available=False, cgroup_peak_bytes=None))
    result = verify(data)
    assert not result["submission_ready"]
    assert not result["checks"]["independent_submission_readiness_verified"]


def test_actual_final_evidence_wall_limit_is_independent_of_earlier_format_pass(tmp_path):
    data = fixture(tmp_path)
    update_json(data, "stage6b_production_runtime_report.json", lambda value: value.update(whole_notebook_elapsed_seconds_at_final_evidence=31500.001))
    result = verify(data)
    assert not result["submission_ready"]
    assert not result["checks"]["actual_whole_run_and_final_output_wall_within_31500_seconds"]


@pytest.mark.parametrize("seconds", [70 * 60., 90 * 60., 31500.])
def test_authorized_delivery_wall_time_allows_70_90_and_525_minutes(tmp_path, seconds):
    result = verify(fixture(tmp_path, elapsed_seconds=seconds, final_seconds=seconds))
    assert result["submission_ready"], result["blocked_reasons"]
    assert result["actual_runtime_seconds"] == seconds
    assert m.PRODUCTION_MAX_RUNTIME_SECONDS == 31500


def test_inline_cache_mutation_is_caught_without_downloading_it(tmp_path):
    data = fixture(tmp_path)
    update_json(data, "stage6b_production_runtime_report.json", lambda value: value["baseline_cache"].update(run_id="wrong-run"))
    result = verify(data)
    assert not result["submission_ready"]
    assert "actual_inline_cache_frozen_writer_SHA_mismatch" in result["blocked_reasons"]


def test_score_combination_is_independently_recomputed_not_trusted_as_boolean(tmp_path):
    data = fixture(tmp_path)
    root = data["root"]
    score_path = root / "stage6b_stage5_ensemble_scores.json"
    value = json.loads(score_path.read_text())
    first = next(iter(value["ours_scores"]))
    candidate = next(iter(value["ours_scores"][first]))
    value["ours_scores"][first][candidate] += .2
    write_json(score_path, value)
    runtime_path = root / "stage6b_production_runtime_report.json"
    runtime = json.loads(runtime_path.read_text()); runtime["raw_ensemble_scores_sha256"] = pv.sha_file(score_path)
    write_json(runtime_path, runtime); refresh_receipt(root, data["receipt"])
    result = verify(data)
    assert not result["submission_ready"]
    assert "actual_combined_scores_do_not_match_raw_model_arrays" in result["blocked_reasons"]


def test_missing_queued_artifacts_never_create_success_receipt(tmp_path):
    receipt = write_json(tmp_path / "queue.json", {"format": "stage6b-actual-production-download-v1", "native_status": "QUEUED"})
    result = m.verify_delivery(tmp_path, receipt, tmp_path / "missing.parquet", tmp_path / "missing_manifest.json", {})
    assert result["status"] == "BLOCKED_PRODUCTION_DELIVERY_VERIFICATION"
    assert not result["submission_ready"]


def test_download_receipt_cannot_escape_root_or_smuggle_large_models(tmp_path):
    data = fixture(tmp_path)
    value = json.loads(data["receipt"].read_text())
    value["files"][0]["file"] = "../private.json"; write_json(data["receipt"], value)
    assert not verify(data)["submission_ready"]
    value["files"][0]["file"] = "models/weights.pt"; write_json(data["receipt"], value)
    assert not verify(data)["submission_ready"]
