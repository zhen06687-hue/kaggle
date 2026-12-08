"""Synthetic acceptance fixtures, never actual AutoDL or GPU success evidence."""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("_autodl_diagnostic_fixture_validator", HERE / "autodl_diagnostic_verification.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def dump(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
    return path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(tmp_path, n=8):
    bindings, files = {}, []
    for fold in range(5):
        bindings[str(fold)] = {}
        for role, filename in (("retriever", "retriever.pt"), ("formula", "formula.pt")):
            digest = hashlib.sha256(f"synthetic-{fold}-{role}".encode()).hexdigest()
            bindings[str(fold)][role] = digest
            files.append({"path": f"models/fold_{fold}/{filename}", "role": "model", "sha256": digest})
    manifest = dump(tmp_path / "synthetic-manifest.json", {"files": files})
    source_map = {key: hashlib.sha256(key.encode()).hexdigest() for key in (
        "adapter_source_sha256", "public_test_sha256", "baseline_submission_sha256",
        "runtime_source_sha256", "request_payload_sha256")}
    source_map["bundle_manifest_sha256"] = sha(manifest)
    requests, scores = [], []
    for index in range(n):
        mid = f"synthetic-query-{index}"
        candidates = [{"candidate_id": str(i), "smiles": "C" * (i + 1)} for i in range(25)]
        requests.append({"molecule_id": mid, "candidates": candidates})
        scores.append({"molecule_id": mid, "candidate_ids": [c["candidate_id"] for c in candidates],
            "smiles": [c["smiles"] for c in candidates], "spec_available": [True] * 25,
            "formula_available": [True] * 24 + [False], "cosine_mean": [.25] * 25,
            "formula_logit_mean": [.5] * 24 + [None], "z_ours_spec": [0.] * 25,
            "z_ours_formula": [0.] * 25})
    score_path = dump(tmp_path / "synthetic-scores.json", scores)
    audit = []
    for fold in range(5):
        for component in ("spectrum", "molecular", "formula"):
            audit.append({"fold": fold, "component": component, "parameter_count": 100,
                "checkpoint_sha256": bindings[str(fold)]["formula" if component == "formula" else "retriever"],
                "floating_parameter_dtypes": ["torch.float32"], "tensor_devices": ["cuda:0"],
                "forward_calls": 2, "forward_calls_in_inference_mode": 2,
                "forward_calls_without_cuda_autocast": 2})
    report = {"format": m.FORMAT, "status": "ACTUAL_AUTODL_GPU_DIAGNOSTIC_COMPLETED", "platform": "autodl",
        **source_map, "source_commitments": deepcopy(source_map), "scores_sha256": sha(score_path),
        "expected_checkpoint_sha256_by_fold": bindings, "molecules": n, "candidates_per_molecule": 25,
        "actual_neural_candidate_scores": n * 25, "actual_formula_candidate_scores": n * 24,
        "gpus": [{"device": "cuda:0", "name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            "actual_matmul_completed": True, "probe_checksum": 64., "total_memory_bytes": 96 * m.GIB}],
        "predictor_device": "cuda:0", "actual_cuda_available": True, "actual_cuda_device_count": 1,
        "adapter_report": {"folds": list(range(5)), "molecules": n, "proposed_candidates": n * 25,
            "valid_neural_candidates": n * 25, "cuda_used": True, "device": "cuda:0",
            "catalogue_or_embedding_index_opened": False},
        "actual_gpu_forward_audit": audit, "whole_notebook_elapsed_seconds": 15., "scoring_elapsed_seconds": 10.,
        "peak_cuda_allocated_bytes_device0": m.GIB, "peak_cuda_reserved_bytes_device0": 2 * m.GIB,
        "process_peak_rss_bytes": 3 * m.GIB, "physical_memory_total_bytes": 110 * m.GIB,
        "effective_memory_limit_bytes": 100 * m.GIB,
        "system_torch_path": "/opt/conda/lib/python3.13/site-packages/torch/__init__.py", "cuda_version": "12.8",
        "python_version": "3.13 synthetic-fixture", "baseline_rankings_modified": False,
        "submission_csv_created": False, "CV_or_leaderboard_gain_claimed": False,
        "truth_columns_read_into_query_features": False, "np250_validation_performed": False,
        "full400_runtime_measured": False, "kaggle_t4_runtime_measured": False, "t4x2_verified": False}
    report_path = dump(tmp_path / "synthetic-report.json", report)
    expected = {"expected_adapter_source_sha256": source_map["adapter_source_sha256"],
        "expected_manifest_sha256": source_map["bundle_manifest_sha256"],
        "expected_public_test_sha256": source_map["public_test_sha256"],
        "expected_baseline_submission_sha256": source_map["baseline_submission_sha256"],
        "expected_runtime_source_sha256": source_map["runtime_source_sha256"],
        "actual_runtime_source_sha256": source_map["runtime_source_sha256"],
        "expected_request_payload_sha256": source_map["request_payload_sha256"],
        "candidate_requests": requests, "bundle_manifest_path": str(manifest),
        "expected_checkpoint_sha256_by_fold": bindings}
    return report_path, score_path, expected


def mutate_report(args, change):
    report = json.loads(args[0].read_text()); change(report); dump(args[0], report)


def test_synthetic_single_RTX_receipt_is_platform_scoped_and_never_written(tmp_path, capsys):
    args = fixture(tmp_path)
    before = set(tmp_path.iterdir())
    result = m.verify_autodl_diagnostic(*args)
    assert result["status"] == "ACTUAL_AUTODL_GPU_DIAGNOSTIC_VERIFIED", result["blocked_reasons"]
    assert result["molecules"] == 8 and result["actual_candidate_scores"] == 200
    assert result["actual_rtx_pro_6000_verified"] and result["single_gpu_cuda0_verified"]
    assert result["all_five_nn_and_five_formula_models_executed"] and result["source_code_and_manifest_bound"]
    assert not result["actual_t4x2_verified"] and not result["kaggle_t4_runtime_measured"]
    assert not result["full400_runtime_measured"] and not result["np250_cv_success_claimed"]
    expected_canonical = hashlib.sha256(json.dumps(json.loads(args[0].read_text()), sort_keys=True,
        separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    assert result["report_canonical_sha256"] == expected_canonical
    assert set(tmp_path.iterdir()) == before and capsys.readouterr().out == ""
    assert "synthetic-query" not in json.dumps(result)


@pytest.mark.parametrize("n", [8, 12, 30])
def test_only_supported_real_small_cohort_sizes_qualify(tmp_path, n):
    result = m.verify_autodl_diagnostic(*fixture(tmp_path, n))
    assert result["status"] == "ACTUAL_AUTODL_GPU_DIAGNOSTIC_VERIFIED"


@pytest.mark.parametrize("change,reason", [
    (lambda r: r["gpus"][0].update(name="Tesla T4"), "actual_single_RTX_PRO6000_cuda0_matmul"),
    (lambda r: r.update(predictor_device="cuda:1"), "actual_single_RTX_PRO6000_cuda0_matmul"),
    (lambda r: r["actual_gpu_forward_audit"][0].update(forward_calls=0), "actual_fifteen_bound_FP32_inference_mode_components"),
    (lambda r: r["actual_gpu_forward_audit"][0].update(floating_parameter_dtypes=["torch.float16"]), "actual_fifteen_bound_FP32_inference_mode_components"),
    (lambda r: r["actual_gpu_forward_audit"][0].update(checkpoint_sha256="e" * 64), "actual_fifteen_bound_FP32_inference_mode_components"),
    (lambda r: r.update(full400_runtime_measured=True), "diagnostic_scope_without_false_T4_full400_or_scientific_claim"),
    (lambda r: r.update(effective_memory_limit_bytes=2 * m.GIB), "actual_autodl_process_memory_and_timing_recorded"),
    (lambda r: r.update(whole_notebook_elapsed_seconds=3601.), "actual_autodl_process_memory_and_timing_recorded"),
    (lambda r: r.update(request_payload_sha256="e" * 64), "independent_source_manifest_and_input_commitments"),
])
def test_actual_model_platform_source_and_resource_failures_are_not_qualified(tmp_path, change, reason):
    args = fixture(tmp_path); mutate_report(args, change)
    result = m.verify_autodl_diagnostic(*args)
    assert result["status"] == "BLOCKED_AUTODL_DIAGNOSTIC_VERIFICATION"
    assert reason in result["blocked_reasons"]


def test_array_order_and_nonfinite_values_are_checked_independently(tmp_path):
    args = fixture(tmp_path)
    rows = json.loads(args[1].read_text()); rows[0]["candidate_ids"].reverse(); dump(args[1], rows)
    mutate_report(args, lambda r: r.update(scores_sha256=sha(args[1])))
    result = m.verify_autodl_diagnostic(*args)
    assert not result["finite_aligned_scores_verified"]
    args[1].write_text('[NaN]')
    assert m.verify_autodl_diagnostic(*args)["status"] == "BLOCKED_AUTODL_DIAGNOSTIC_VERIFICATION"


def test_remote_executed_runtime_must_be_independently_read_back(tmp_path):
    args = fixture(tmp_path); args[2]["actual_runtime_source_sha256"] = "e" * 64
    result = m.verify_autodl_diagnostic(*args)
    assert "executed_runtime_source_independently_read_back" in result["blocked_reasons"]
    assert not result["source_code_and_manifest_bound"]


def test_missing_or_malformed_real_artifacts_return_block_without_success(tmp_path):
    args = fixture(tmp_path)
    args[0].write_text('[]')
    assert m.verify_autodl_diagnostic(*args)["status"] == "BLOCKED_AUTODL_DIAGNOSTIC_VERIFICATION"
    args[0].unlink()
    assert m.verify_autodl_diagnostic(*args)["status"] == "BLOCKED_AUTODL_DIAGNOSTIC_VERIFICATION"
