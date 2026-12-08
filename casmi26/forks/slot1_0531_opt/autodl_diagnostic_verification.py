"""Read-only acceptance of a real, single-RTX AutoDL Top-25 diagnostic.

This is a diagnostic qualification for the exact fixed-prior source and model
bundle. It is neither a Kaggle T4 benchmark nor full-400 or NP250 validation.
The caller independently binds uploaded/downloaded runtime bytes and supplies
the exact candidate requests. This helper never starts inference or writes a
success receipt. Synthetic test artifacts must never be promoted as evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re


HEX = re.compile(r"[0-9a-f]{64}\Z")
GIB = 1024 ** 3
MAX_ARTIFACT_BYTES = 32 * 1024 ** 2
FORMAT = "stage6b-stage5-topk-autodl-diagnostic-v1"


def _finite(value, minimum=None):
    return type(value) in (int, float) and math.isfinite(value) and (minimum is None or value >= minimum)


def _sha_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json(raw):
    def pairs(rows):
        result = {}
        for key, value in rows:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result
    def constant(_value):
        raise ValueError("nonfinite JSON value")
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def _artifact(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= MAX_ARTIFACT_BYTES:
        raise ValueError("actual regular bounded artifact required")
    raw = path.read_bytes()
    return _json(raw), hashlib.sha256(raw).hexdigest()


def _model_bindings(path, expected_sha):
    if not isinstance(expected_sha, str) or not HEX.fullmatch(expected_sha) or _sha_file(path) != expected_sha:
        raise ValueError("formal manifest SHA mismatch")
    manifest = _json(Path(path).read_bytes())
    files = {row["path"]: row for row in manifest["files"]}
    result = {}
    for fold in range(5):
        result[str(fold)] = {}
        for role, filename in (("retriever", "retriever.pt"), ("formula", "formula.pt")):
            record = files.get(f"models/fold_{fold}/{filename}", {})
            if record.get("role") != "model" or not HEX.fullmatch(record.get("sha256", "")):
                raise ValueError("ten formal model commitments required")
            result[str(fold)][role] = record["sha256"]
    return result


def verify_autodl_diagnostic(reportPath, scoresPath, sourcecommitments):
    """Verify actual downloaded files; return qualification without writing it.

    ``sourcecommitments`` supplies bundle_manifest_path, candidate_requests,
    expected_{adapter_source,manifest,public_test,baseline_submission,
    runtime_source,request_payload}_sha256, and actual_runtime_source_sha256.
    Root obtains the latter by independently reading the executed runtime file.
    """
    checks, reasons, actual, metrics = {}, [], {}, {}
    report_sha = scores_sha = report_canonical_sha = None
    n = neural = formula = None
    safe_sources = {}
    def check(name, condition):
        checks[name] = bool(condition)
        if not condition:
            reasons.append(name)
    try:
        actual, report_sha = _artifact(reportPath)
        rows, scores_sha = _artifact(scoresPath)
        if isinstance(sourcecommitments, (str, Path)):
            sourcecommitments = _json(Path(sourcecommitments).read_bytes())
        if not isinstance(actual, dict) or not isinstance(sourcecommitments, dict):
            raise ValueError("report and independent commitments must be mappings")
        report_canonical_sha = hashlib.sha256(json.dumps(actual, sort_keys=True,
            separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()).hexdigest()
        expected = sourcecommitments
        n = actual.get("molecules")
        check("actual_autodl_top25_diagnostic_completed", actual.get("format") == FORMAT
            and actual.get("platform") == "autodl"
            and actual.get("status") == "ACTUAL_AUTODL_GPU_DIAGNOSTIC_COMPLETED"
            and type(n) is int and 8 <= n <= 30 and actual.get("candidates_per_molecule") == 25)
        check("actual_score_file_bytes_bound", actual.get("scores_sha256") == scores_sha)
        binding_fields = {
            "adapter_source_sha256": "expected_adapter_source_sha256",
            "bundle_manifest_sha256": "expected_manifest_sha256",
            "public_test_sha256": "expected_public_test_sha256",
            "baseline_submission_sha256": "expected_baseline_submission_sha256",
            "runtime_source_sha256": "expected_runtime_source_sha256",
            "request_payload_sha256": "expected_request_payload_sha256",
        }
        bound = True
        for field, expected_field in binding_fields.items():
            digest = expected.get(expected_field)
            bound &= isinstance(digest, str) and bool(HEX.fullmatch(digest)) and actual.get(field) == digest
            safe_sources[field] = digest if isinstance(digest, str) and HEX.fullmatch(digest) else None
        check("independent_source_manifest_and_input_commitments", bound)
        check("executed_runtime_source_independently_read_back", isinstance(expected.get("actual_runtime_source_sha256"), str)
            and HEX.fullmatch(expected["actual_runtime_source_sha256"])
            and expected.get("actual_runtime_source_sha256") == expected.get("expected_runtime_source_sha256"))
        report_sources = actual.get("source_commitments", {})
        check("reported_source_commitments_consistent", report_sources == safe_sources)
        bindings = _model_bindings(expected["bundle_manifest_path"], expected["expected_manifest_sha256"])
        check("actual_formal_manifest_and_reported_checkpoint_map_bound",
            actual.get("expected_checkpoint_sha256_by_fold") == bindings
            and expected.get("expected_checkpoint_sha256_by_fold", bindings) == bindings)

        requests = expected.get("candidate_requests")
        request_map = {row["molecule_id"]: row for row in requests} if isinstance(requests, list) else {}
        aligned = (isinstance(rows, list) and isinstance(requests, list)
            and type(n) is int and len(rows) == len(requests) == len(request_map) == n)
        seen = set(); neural = formula = 0
        for row in rows if isinstance(rows, list) else []:
            mid = row.get("molecule_id")
            candidates = request_map.get(mid, {}).get("candidates", [])
            aligned &= mid not in seen and len(candidates) == 25
            seen.add(mid)
            aligned &= (row.get("candidate_ids") == [c["candidate_id"] for c in candidates]
                and row.get("smiles") == [c["smiles"] for c in candidates]
                and len({c["candidate_id"] for c in candidates}) == 25)
            fields = ("spec_available", "formula_available", "cosine_mean", "formula_logit_mean", "z_ours_spec", "z_ours_formula")
            if any(not isinstance(row.get(name), list) or len(row[name]) != 25 for name in fields):
                aligned = False; continue
            aligned &= all(type(value) is bool for name in ("spec_available", "formula_available") for value in row[name])
            aligned &= all(_finite(value) for name in ("z_ours_spec", "z_ours_formula") for value in row[name])
            aligned &= all(row["spec_available"])
            for position in range(25):
                for available, field, kind in (("spec_available", "cosine_mean", "neural"),
                                                ("formula_available", "formula_logit_mean", "formula")):
                    if row[available][position]:
                        if kind == "neural": neural += 1
                        else: formula += 1
                        aligned &= _finite(row[field][position])
        check("actual_finite_aligned_top25_candidate_arrays", aligned and seen == set(request_map)
            and type(n) is int and neural == n * 25 == actual.get("actual_neural_candidate_scores")
            and formula > 0 and formula == actual.get("actual_formula_candidate_scores"))

        gpus = actual.get("gpus")
        one_rtx = isinstance(gpus, list) and len(gpus) == 1
        gpu = gpus[0] if one_rtx else {}
        name = re.sub(r"[^A-Z0-9]", "", str(gpu.get("name", "")).upper())
        one_rtx &= (gpu.get("device") == "cuda:0" and "RTXPRO6000" in name
            and gpu.get("actual_matmul_completed") is True
            and _finite(gpu.get("probe_checksum", gpu.get("checksum")), minimum=1e-100)
            and actual.get("actual_cuda_device_count") == 1 and actual.get("actual_cuda_available") is True
            and actual.get("predictor_device") == "cuda:0")
        check("actual_single_RTX_PRO6000_cuda0_matmul", one_rtx)
        adapter = actual.get("adapter_report", {})
        check("actual_all_five_fold_adapter_population", adapter.get("folds") == list(range(5))
            and adapter.get("molecules") == n and adapter.get("proposed_candidates") == n * 25
            and adapter.get("valid_neural_candidates") == neural and adapter.get("cuda_used") is True
            and adapter.get("device") == "cuda:0")
        components = actual.get("actual_gpu_forward_audit")
        by_component = {(row["fold"], row["component"]): row for row in components} if isinstance(components, list) else {}
        identities = {(fold, role) for fold in range(5) for role in ("spectrum", "molecular", "formula")}
        components_ok = isinstance(components, list) and len(components) == len(by_component) == 15 and set(by_component) == identities
        for fold, role in identities:
            row = by_component.get((fold, role), {})
            calls = row.get("forward_calls")
            components_ok &= (row.get("checkpoint_sha256") == bindings[str(fold)]["formula" if role == "formula" else "retriever"]
                and type(row.get("parameter_count")) is int and row["parameter_count"] > 0
                and row.get("floating_parameter_dtypes") == ["torch.float32"] and row.get("tensor_devices") == ["cuda:0"]
                and type(calls) is int and calls > 0 and row.get("forward_calls_in_inference_mode") == calls
                and row.get("forward_calls_without_cuda_autocast") == calls)
        check("actual_fifteen_bound_FP32_inference_mode_components", components_ok)

        elapsed, scoring = actual.get("whole_notebook_elapsed_seconds"), actual.get("scoring_elapsed_seconds")
        allocated = actual.get("peak_cuda_allocated_bytes_device0")
        reserved = actual.get("peak_cuda_reserved_bytes_device0")
        gpu_total = gpu.get("total_memory_bytes")
        rss, ram_total = actual.get("process_peak_rss_bytes"), actual.get("physical_memory_total_bytes")
        ram_limit = actual.get("effective_memory_limit_bytes")
        resource_ok = (_finite(scoring, minimum=1e-100) and _finite(elapsed, minimum=1e-100)
            and 0 < scoring <= elapsed <= 3600
            and all(type(value) is int and value > 0 for value in (allocated, reserved, gpu_total, rss, ram_total, ram_limit))
            and allocated <= reserved <= gpu_total and rss < ram_limit <= ram_total)
        check("actual_autodl_process_memory_and_timing_recorded", resource_ok)
        metrics = {"scoring_elapsed_seconds": scoring, "whole_diagnostic_elapsed_seconds": elapsed,
            "cuda0_process_peak_allocated_bytes": allocated, "cuda0_process_peak_reserved_bytes": reserved,
            "actual_cuda0_total_memory_bytes": gpu_total, "actual_process_peak_rss_bytes": rss,
            "actual_host_physical_memory_bytes": ram_total,
            "actual_effective_memory_limit_bytes": ram_limit,
            "memory_scope": "diagnostic process Torch allocator peak and process RSS; not whole-device sampled peak",
            "timing_scope": "AutoDL diagnostic only; no Kaggle or full-400 runtime extrapolation verified"}
        torch_path = actual.get("system_torch_path")
        check("actual_existing_system_CUDA_torch_reported", bool(actual.get("cuda_version"))
            and isinstance(torch_path, str) and torch_path.startswith("/") and bool(actual.get("python_version"))
            and not torch_path.startswith(("/kaggle/temp/", "/kaggle/working/")))
        check("diagnostic_scope_without_false_T4_full400_or_scientific_claim", actual.get("baseline_rankings_modified") is False
            and actual.get("submission_csv_created") is False and actual.get("CV_or_leaderboard_gain_claimed") is False
            and actual.get("truth_columns_read_into_query_features") is False
            and actual.get("np250_validation_performed") is False and actual.get("full400_runtime_measured") is False
            and actual.get("kaggle_t4_runtime_measured") is False and actual.get("t4x2_verified") is False
            and adapter.get("catalogue_or_embedding_index_opened") is False)
    except (KeyError, TypeError, ValueError, OSError, AttributeError) as error:
        check("complete_actual_autodl_diagnostic_artifacts", False)
        reasons.append("evidence_error_" + type(error).__name__)
        if not isinstance(actual, dict):
            actual = {}
    passed = bool(checks) and all(checks.values())
    return {"format": "stage6b-autodl-diagnostic-qualification-v1", "platform": "autodl",
        "status": "ACTUAL_AUTODL_GPU_DIAGNOSTIC_VERIFIED" if passed else "BLOCKED_AUTODL_DIAGNOSTIC_VERIFICATION",
        "molecules": n, "actual_candidate_scores": neural, "actual_neural_candidate_scores": neural,
        "actual_formula_candidate_scores": formula,
        "actual_rtx_pro_6000_verified": bool(passed), "single_gpu_cuda0_verified": bool(passed),
        "all_five_nn_and_five_formula_models_executed": bool(passed),
        "finite_aligned_scores_verified": checks.get("actual_finite_aligned_top25_candidate_arrays", False),
        "actual_memory_and_timing_checks_passed": checks.get("actual_autodl_process_memory_and_timing_recorded", False),
        "source_code_and_manifest_bound": bool(checks.get("independent_source_manifest_and_input_commitments")
            and checks.get("executed_runtime_source_independently_read_back")
            and checks.get("actual_formal_manifest_and_reported_checkpoint_map_bound")),
        "adapter_source_sha256": actual.get("adapter_source_sha256"),
        "bundle_manifest_sha256": actual.get("bundle_manifest_sha256"),
        "runtime_source_sha256": actual.get("runtime_source_sha256"),
        "report_file_sha256": report_sha, "scores_file_sha256": scores_sha,
        "report_canonical_sha256": report_canonical_sha,
        "source_commitments": safe_sources, "actual_timing_and_memory": metrics,
        "actual_t4x2_verified": False, "t4x2_verified": False, "kaggle_t4_runtime_measured": False,
        "full400_runtime_measured": False, "np250_cv_success_claimed": False,
        "query_or_structure_identifiers_published": False,
        "checks": checks, "blocked_reasons": reasons,
        "API_remote_or_inference_actions_performed_by_verifier": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--source-commitments", type=Path, required=True)
    args = parser.parse_args(argv)
    result = verify_autodl_diagnostic(args.report, args.scores, args.source_commitments)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    return 0 if result["status"] == "ACTUAL_AUTODL_GPU_DIAGNOSTIC_VERIFIED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
