"""Read-only independent acceptance of downloaded fixed-prior production files.

This control-side helper does not alter frozen production code, start model
inference, contact Kaggle, submit, write a success receipt, or start a resource
monitor. It imports only the SHA-checked local production validator for checks.
Reported /kaggle paths remain reported paths. Only a copied verification view
uses locally downloaded files whose bytes match the actual download receipt.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys


HERE = Path(__file__).resolve().parent
PUBLIC_TEST_SHA256 = "2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0"
MANIFEST_SHA256 = "6c48fc79ba12144c9b078ff8b26a4a46ac9cab95138d80ace38045a12e4ffea1"
HEX = re.compile(r"[0-9a-f]{64}\Z")
MAX_FILE_BYTES = 64 * 1024 ** 2
MAX_TOTAL_BYTES = 256 * 1024 ** 2
PRODUCTION_MAX_RUNTIME_SECONDS = 31500
REQUIRED_DOWNLOADS = (
    "stage6b_production_runtime_report.json",
    "stage6b_production_validation.json",
    "submission.csv",
    "baseline_same_run.csv",
    "stage6b_counterfactual_same_run.json",
    "stage6b_stage5_ensemble_scores.json",
    "stage6b_production/input/test.parquet",
    "execution_receipt.json",
    "stage6b_production/baseline_fallback_actual.json",
)
OPTIONAL_DOWNLOADS = ("stage6b_production/e160_cache.json",)
EMBEDDED_SOURCES = (
    "resource_probe.py", "fusion_hooks.py", "counterfactual.py", "ours_adapter.py",
    "spectrum_quality.py", "production_runtime.py", "production_validation.py",
)
REPORTED_PATHS = {
    "baseline_cache_path": "stage6b_production/e160_cache.json",
    "counterfactual_path": "stage6b_counterfactual_same_run.json",
    "ensemble_scores_path": "stage6b_stage5_ensemble_scores.json",
    "main_execution_receipt_path": "execution_receipt.json",
    "baseline_fallback_actual_path": "stage6b_production/baseline_fallback_actual.json",
}


class DeliveryBlocked(ValueError):
    pass


def _need(condition, reason):
    if not condition:
        raise DeliveryBlocked(reason)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _sha_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json(raw):
    def pairs(values):
        result = {}
        for name, value in values:
            _need(name not in result, "duplicate_JSON_key")
            result[name] = value
        return result
    def constant(_value):
        raise DeliveryBlocked("nonfinite_JSON_constant")
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def _safe_file(root, name):
    _need(isinstance(name, str) and bool(name) and "\\" not in name, "unsafe_download_relative_name")
    relative = PurePosixPath(name)
    _need(not relative.is_absolute() and relative.as_posix() == name
        and all(part not in {".", ".."} for part in relative.parts), "unsafe_download_relative_name")
    current = Path(root)
    for part in relative.parts:
        current /= part
        _need(not current.is_symlink(), "download_symlink_refused")
    _need(current.is_file() and current.resolve().is_relative_to(Path(root).resolve()), "download_file_missing_or_escaped")
    return current


def _checked_downloads(root, receipt_path):
    raw = Path(receipt_path).read_bytes()
    receipt = _json(raw)
    _need(receipt.get("format") == "stage6b-actual-production-download-v1", "actual_production_download_receipt_required")
    _need(receipt.get("read_only") is True and receipt.get("save_calls") == 0
        and receipt.get("submit_calls") == 0, "receipt_is_not_readonly_download")
    _need(receipt.get("native_status") == "COMPLETE", "native_production_not_COMPLETE")
    _need(receipt.get("download_completed") is True and receipt.get("all_nine_required_files_downloaded") is True
        and receipt.get("missing_required_files") == [], "actual_nine_file_download_not_completed")
    rows = receipt.get("files")
    _need(isinstance(rows, list), "actual_download_file_roster_missing")
    files, blobs, total = {}, {}, 0
    allowed = set(REQUIRED_DOWNLOADS) | set(OPTIONAL_DOWNLOADS)
    for row in rows:
        _need(isinstance(row, dict), "download_record_not_mapping")
        name = row.get("file")
        _need(name in allowed and name not in files, "unexpected_or_duplicate_download_file")
        _need(type(row.get("size_bytes")) is int and 0 < row["size_bytes"] <= MAX_FILE_BYTES
            and isinstance(row.get("sha256"), str) and HEX.fullmatch(row["sha256"]), "download_size_or_SHA_missing")
        path = _safe_file(root, name)
        before = path.stat()
        _need(before.st_size == row["size_bytes"], "download_size_mismatch")
        body = path.read_bytes()
        after = path.stat()
        _need((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) ==
            (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns), "download_changed_during_verification")
        _need(_sha(body) == row["sha256"], "download_receipt_SHA_mismatch")
        total += len(body)
        _need(total <= MAX_TOTAL_BYTES, "download_total_exceeds_bound")
        files[name] = path; blobs[name] = body
    _need(set(REQUIRED_DOWNLOADS) <= set(files), "required_download_missing")
    _need(receipt.get("total_downloaded_file_bytes") == total, "download_total_byte_count_mismatch")
    return files, blobs, _sha(raw)


def _source_contract(value, source_root):
    if isinstance(value, (str, Path)):
        value = _json(Path(value).read_bytes())
    _need(isinstance(value, dict), "expected_source_commitments_missing")
    expected = value.get("source_commitments", value)
    _need(isinstance(expected, dict) and set(EMBEDDED_SOURCES) <= set(expected), "frozen_embedded_source_roster_incomplete")
    for name, digest in expected.items():
        _need(isinstance(name, str) and name.endswith(".py") and "/" not in name and "\\" not in name
            and isinstance(digest, str) and HEX.fullmatch(digest), "invalid_expected_source_commitment")
        path = _safe_file(source_root, name)
        _need(_sha_file(path) == digest, "frozen_control_source_changed")
    return {name: expected[name] for name in EMBEDDED_SOURCES}


def _load_frozen_validator(source_root, expected):
    path = _safe_file(source_root, "production_validation.py")
    _need(_sha_file(path) == expected["production_validation.py"], "frozen_validator_SHA_mismatch")
    name = "_stage6b_independent_delivery_frozen_validator"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _score_proof(cache, ensemble, runtime):
    """Recheck actual aligned finite candidate arrays and their combined values."""
    rows = ensemble.get("raw_outputs")
    _need(isinstance(rows, list), "actual_score_rows_missing")
    expected_ids = set(cache["scored_candidates"])
    by_id = {row.get("molecule_id"): row for row in rows if isinstance(row, dict)}
    _need(len(by_id) == len(rows) == len(expected_ids) and set(by_id) == expected_ids,
          "actual_score_row_population_mismatch")
    _need(ensemble.get("adapter_report") == runtime.get("adapter_report")
        and ensemble.get("actual_gpu_forward_audit") == runtime.get("actual_gpu_forward_audit"),
        "actual_score_file_and_runtime_GPU_audits_differ")
    actual_lookup = ensemble.get("ours_scores")
    _need(isinstance(actual_lookup, dict) and set(actual_lookup) == expected_ids, "actual_combined_score_population_mismatch")
    neural_count = formula_count = unsupported = 0
    for mid, row in by_id.items():
        candidates = []
        for field in ("scored_candidates", "fc_candidates", "pre_e160_lists"):
            for smiles in cache[field].get(mid, []):
                if smiles not in candidates:
                    candidates.append(smiles)
        _need(1 <= len(candidates) <= 40 and row.get("smiles") == candidates
            and row.get("candidate_ids") == [str(i) for i in range(len(candidates))], "actual_score_candidate_row_alignment_changed")
        fields = ("spec_available", "formula_available", "cosine_mean", "formula_logit_mean", "z_ours_spec", "z_ours_formula")
        _need(all(isinstance(row.get(name), list) and len(row[name]) == len(candidates) for name in fields),
              "actual_score_array_shape_mismatch")
        expected_lookup = {}
        for i, smiles in enumerate(candidates):
            weighted = denominator = 0.
            for flag, z_name, raw_name in (("spec_available", "z_ours_spec", "cosine_mean"),
                                           ("formula_available", "z_ours_formula", "formula_logit_mean")):
                _need(type(row[flag][i]) is bool, "score_availability_not_boolean")
                value = row[z_name][i]
                _need(type(value) in (int, float) and math.isfinite(value), "actual_aligned_z_score_nonfinite")
                if row[flag][i]:
                    raw = row[raw_name][i]
                    _need(type(raw) in (int, float) and math.isfinite(raw), "available_raw_model_score_nonfinite")
                    weighted += .5 * value; denominator += .5
                    if flag == "spec_available": neural_count += 1
                    else: formula_count += 1
            if denominator:
                expected_lookup[smiles] = weighted / denominator
        supplied = actual_lookup[mid]
        _need(isinstance(supplied, dict) and set(supplied) == set(expected_lookup)
            and all(type(supplied[s]) in (int, float) and math.isfinite(supplied[s])
                and math.isclose(supplied[s], v, rel_tol=1e-10, abs_tol=1e-10)
                for s, v in expected_lookup.items()), "actual_combined_scores_do_not_match_raw_model_arrays")
        unsupported += not any(row["spec_available"])
    _need(runtime.get("actual_stage5_neural_scored_queries") == len(rows) - unsupported
        and runtime.get("actual_stage5_unsupported_query_count") == unsupported, "actual_supported_query_counts_changed")
    _need(ensemble.get("runtime_environment") == runtime.get("runtime_environment"), "score_and_runtime_environment_differ")
    environment = runtime.get("runtime_environment", {})
    _need(str(environment.get("python_version", "")).startswith("3.13.")
        and environment.get("actual_cuda_available") is True and environment.get("actual_cuda_device_count") == 2
        and bool(environment.get("torch_cuda_version")) and environment.get("predictor_device") == "cuda:1"
        and isinstance(environment.get("torch_file"), str)
        and not environment["torch_file"].startswith(("/kaggle/temp/", "/kaggle/working/")),
        "actual_Python313_system_CUDA_environment_not_proved")
    return {"verified": True, "actual_eligible_queries": len(rows), "actual_neural_candidate_scores": neural_count,
        "actual_formula_candidate_scores": formula_count, "unsupported_queries": unsupported,
        "candidate_order_ids_and_available_scores_rechecked": True,
        "availability_normalized_combination_recomputed": True}


def verify_delivery(download_root, download_receipt_path, current_public_test_path,
        bundle_manifest_path, expected_source_commitments, *, source_root=HERE,
        expected_public_test_sha256=PUBLIC_TEST_SHA256, expected_manifest_sha256=MANIFEST_SHA256):
    """Return a proof only from actual supplied artifacts; never write one itself."""
    checks, blocked, facts = {}, [], {}
    receipt_sha = None
    reported_paths, local_paths = {}, {}
    artifact_sha, recomputed, reported_validation = {}, None, None
    def check(name, passed):
        checks[name] = bool(passed)
        if not passed: blocked.append(name)
    try:
        files, blobs, receipt_sha = _checked_downloads(download_root, download_receipt_path)
        check("actual_COMPLETE_download_receipt_and_all_selected_bytes_verified", True)
        artifact_sha = {name: _sha(body) for name, body in blobs.items()}
        expected = _source_contract(expected_source_commitments, source_root)
        pv = _load_frozen_validator(source_root, expected)
        _need(_sha_file(current_public_test_path) == expected_public_test_sha256, "local_official_public_test_SHA_mismatch")
        models = pv.model_bindings(bundle_manifest_path, expected_manifest_sha256)
        check("actual_local_public_test_and_formal_manifest_verified", True)
        runtime = _json(blobs["stage6b_production_runtime_report.json"])
        reported_validation = _json(blobs["stage6b_production_validation.json"])
        _need(runtime.get("format") == "stage6b-production-fixed-prior-evidence-v1", "actual_runtime_report_format_mismatch")
        _need(runtime.get("source_commitments") == expected, "reported_runtime_source_commitments_mismatch")
        check("frozen_code_and_reported_source_commitments_match", True)
        _need(runtime.get("validation") == reported_validation, "runtime_embedded_and_standalone_validation_differ")
        check("reported_technical_and_submission_gates_are_success", reported_validation.get("technical_execution_passed") is True
            and reported_validation.get("submission_ready") is True and reported_validation.get("all_passed") is True
            and reported_validation.get("status") == "PRODUCTION_RUN_VALIDATED"
            and reported_validation.get("submission_status") == "READY_FOR_AUTHORIZED_SUBMISSION")
        for name, relative in REPORTED_PATHS.items():
            value = runtime.get(name)
            _need(value == "/kaggle/working/" + relative, "reported_execution_path_differs_from_frozen_producer")
            reported_paths[name] = value
            if relative in files: local_paths[name] = relative
        counterfactual = _json(blobs["stage6b_counterfactual_same_run.json"])
        ensemble = _json(blobs["stage6b_stage5_ensemble_scores.json"])
        main_receipt = _json(blobs["execution_receipt.json"])
        fallback = _json(blobs["stage6b_production/baseline_fallback_actual.json"])
        _need(runtime.get("counterfactual") == counterfactual and runtime.get("main_execution_receipt") == main_receipt
            and runtime.get("baseline_fallback_actual") == fallback, "downloaded_and_runtime_embedded_actual_artifacts_differ")
        _need(runtime.get("counterfactual_sha256") == artifact_sha["stage6b_counterfactual_same_run.json"]
            and runtime.get("raw_ensemble_scores_sha256") == artifact_sha["stage6b_stage5_ensemble_scores.json"]
            and runtime.get("baseline_main_execution_receipt_sha256") == artifact_sha["execution_receipt.json"]
            and runtime.get("baseline_fallback_actual_sha256") == artifact_sha["stage6b_production/baseline_fallback_actual.json"],
            "actual_downloaded_score_or_receipt_SHA_differs_from_runtime")
        _need(fallback.get("format") == "stage6b-baseline-fallback-events-v1"
            and fallback.get("actual_fill_operations_observed") is True
            and fallback.get("fresh_current_run_counters") is True
            and fallback.get("fallback_molecule_ids") == [] and fallback.get("count") == runtime.get("fallback_molecules") == 0,
            "actual_baseline_fallback_events_not_zero_or_not_observed")
        cache = runtime.get("baseline_cache")
        _need(isinstance(cache, dict), "actual_inline_baseline_cache_missing")
        commitments = reported_validation.get("artifact_commitments", {})
        cache_relative = OPTIONAL_DOWNLOADS[0]
        if cache_relative in files:
            _need(_json(blobs[cache_relative]) == cache, "actual_cache_file_and_inline_cache_differ")
            cache_sha = artifact_sha[cache_relative]
        else:
            # Exact frozen producer serialization, held in memory only. This is
            # explicitly not a newly downloaded or remotely executed file.
            cache_sha = _sha((json.dumps(cache, sort_keys=True, allow_nan=False) + "\n").encode())
        _need(commitments.get("baseline_cache_hash_is_actual_file_bytes") is True
            and commitments.get("baseline_cache_sha256") == cache_sha, "actual_inline_cache_frozen_writer_SHA_mismatch")
        check("actual_inline_cache_and_downloaded_score_commitments_verified", True)
        score_proof = _score_proof(cache, ensemble, runtime)
        facts["actual_score_proof"] = score_proof
        projection = deepcopy(runtime)
        # Verification-only mapping. Preserve runtime and reported_paths intact.
        projection.pop("baseline_cache_path", None)
        if cache_relative in files: projection["baseline_cache_path"] = str(files[cache_relative])
        for key in ("counterfactual_path", "ensemble_scores_path", "main_execution_receipt_path", "baseline_fallback_actual_path"):
            projection[key] = str(files[REPORTED_PATHS[key]])
        recomputed = pv.validate_production_run(current_public_test_path, files["submission.csv"], files["baseline_same_run.csv"], projection,
            bundle_manifest_path=bundle_manifest_path, expected_manifest_sha256=expected_manifest_sha256,
            effective_test_path=files["stage6b_production/input/test.parquet"], require_full400=True)
        check("independent_frozen_validator_technical_execution_verified", recomputed.get("technical_execution_passed") is True)
        check("independent_submission_readiness_verified", recomputed.get("submission_ready") is True and recomputed.get("all_passed") is True)
        fields = ("checks", "submission_validation", "matched_baseline_format_validation", "same_run_differences", "actual_gpu_validation",
            "resource_validation", "actual_current_molecules", "actual_stage5_scored_molecules", "actual_current_spectra", "effective_spectra",
            "method", "technical_execution_passed", "computation_status", "submission_ready", "submission_status", "all_passed")
        check("reported_metrics_and_independently_recomputed_checks_match", all(recomputed.get(name) == reported_validation.get(name) for name in fields))
        final_seconds = runtime.get("whole_notebook_elapsed_seconds_at_final_evidence")
        resource_seconds = recomputed.get("resource_validation", {}).get("whole_run_elapsed_seconds")
        check("actual_whole_run_and_final_output_wall_within_31500_seconds", type(final_seconds) in (int, float)
            and math.isfinite(final_seconds) and type(resource_seconds) in (int, float) and math.isfinite(resource_seconds)
            and 0 < resource_seconds <= final_seconds <= PRODUCTION_MAX_RUNTIME_SECONDS)
        check("actual_fixedprior_scope_does_not_claim_skipped_NP250", runtime.get("new_250_np_validation_run") is False
            and runtime.get("new_250_np_validation_waived_by_user") is True and runtime.get("validation_or_leaderboard_gain_claimed") is False
            and recomputed.get("method", {}).get("current_round_np250_tuning_or_validation_executed") is False
            and recomputed.get("method", {}).get("unbiased_or_strict_nested_validation_claimed") is False)
        facts.update(actual_runtime_seconds=final_seconds, inline_cache_sha256=cache_sha,
            inline_cache_downloaded=cache_relative in files,
            actual_gpu=pv.verify_gpu_execution(runtime.get("gpus"), runtime.get("actual_gpu_forward_audit"), runtime.get("adapter_report", {}),
                expected_models=models, expected_molecules=score_proof["actual_eligible_queries"]))
    except (DeliveryBlocked, KeyError, TypeError, ValueError, OSError, AttributeError) as error:
        check("complete_actual_delivery_evidence", False)
        blocked.append(str(error) if isinstance(error, DeliveryBlocked) else "delivery_evidence_error_" + type(error).__name__)
    passed = bool(checks) and all(checks.values())
    difference = (recomputed or {}).get("same_run_differences") or {}
    submission = (recomputed or {}).get("submission_validation") or {}
    gpu_valid = (facts.get("actual_gpu") or {}).get("verified") is True
    return {"format": "stage6b-independent-production-delivery-v1",
        "status": "ACTUAL_GPU_PRODUCTION_DELIVERY_VERIFIED" if passed else "BLOCKED_PRODUCTION_DELIVERY_VERIFICATION",
        "actual_current_molecules": (recomputed or {}).get("actual_current_molecules"),
        "actual_full_inference_verified": bool(passed and (recomputed or {}).get("actual_full400_current_input_run")),
        "actual_t4x2_verified": bool(passed and gpu_valid),
        "all_five_nn_and_five_formula_models_executed": bool(passed and gpu_valid),
        "model_coverage_scope": "full400 through baseline; five-fold Stage5 models on actual native eligible Top-K queries",
        "actual_stage5_scored_molecules": (recomputed or {}).get("actual_stage5_scored_molecules"),
        "ten_format_assertions_verified": bool(passed and submission.get("all_passed") and submission.get("assertions_count") == 10),
        "actual_runtime_seconds": facts.get("actual_runtime_seconds"),
        "meaningful_nonzero_same_run_difference_verified": bool(passed and difference.get("checks", {}).get("nonzero_effective_ranking_change")),
        "causal_candidate_formula_rank1_guards_verified": bool(passed and difference.get("invariants_verified")),
        "source_code_and_manifest_bound": bool(passed and checks.get("frozen_code_and_reported_source_commitments_match")
            and checks.get("actual_local_public_test_and_formal_manifest_verified")),
        "submission_ready": passed, "np250_cv_success_claimed": False,
        "checks": checks, "blocked_reasons": blocked,
        "actual_same_run_differences": difference or None,
        "actual_resource_validation": (recomputed or {}).get("resource_validation"),
        "actual_score_proof": facts.get("actual_score_proof"),
        "download_receipt_sha256": receipt_sha, "verified_download_file_sha256": artifact_sha,
        "reported_paths": reported_paths, "local_verification_relative_paths": local_paths,
        "reported_execution_paths_rewritten": False, "inline_cache_downloaded": facts.get("inline_cache_downloaded"),
        "inline_cache_frozen_writer_sha256": facts.get("inline_cache_sha256"),
        "inline_reconstruction_written_or_claimed_as_downloaded_file": False,
        "source_binding_scope": "frozen helper commitments and actual supplied manifest; Root separately checks native kernel source/version/private GPU settings",
        "native_API_kernel_identity_verified_by_this_helper": False,
        "API_or_remote_execution_or_submission_performed": False,
        "query_or_structure_identifiers_published": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-root", type=Path, required=True)
    parser.add_argument("--download-receipt", type=Path, required=True)
    parser.add_argument("--public-test", type=Path, required=True)
    parser.add_argument("--bundle-manifest", type=Path, required=True)
    parser.add_argument("--source-commitments", type=Path, required=True)
    args = parser.parse_args(argv)
    result = verify_delivery(args.download_root, args.download_receipt, args.public_test,
        args.bundle_manifest, args.source_commitments)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    return 0 if result["submission_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
