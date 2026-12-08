"""Offline synthetic evidence fixtures; these are never experiment receipts."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[1]
HERE = PROJECT / "scripts"
sys.path.insert(0, str(PROJECT))
spec = importlib.util.spec_from_file_location("private_stage5_validator", HERE / "stage5_kaggle_public3_validate.py")
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)


def h(value):
    return hashlib.sha256(value.encode()).hexdigest()


def ten(n):
    return {"all_passed": True, "assertions": dict.fromkeys(V.ASSERTIONS, True), "assertions_count": 10,
        "molecules": n, "candidates": n, "candidate_count_min": 1, "candidate_count_max": 1,
        "expected_ids_source": "current test input molecule_id values; no hardcoded example IDs"}


def timing(total, loop):
    return {"measured_molecules": 3, "measured_total_seconds": total, "measured_loop_seconds": loop,
        "measured_fixed_seconds": total - loop, "mean_loop_seconds_per_molecule": loop / 3,
        "projected_400_seconds": total - loop + 400 * loop / 3, "projection_is_unverified": True,
        "target_seconds": 2700, "actual_full400_within_45_minutes": False,
        "projection_exceeds_target": total - loop + 400 * loop / 3 > 2700, "projection_causes_error": False}


def fixture():
    source_rows = [{"path": name, "sha256": h(name), "size_bytes": 1, "role": "source"}
        for name in ("src/pipeline/stage4_parallel.py", "src/inference/stage5_runtime.py")]
    manifest = {"files": source_rows, "catalog_manifest_sha256": h("catalog"), "embedding_manifest_sha256": h("embeddings")}
    manifest["files"].append({"path": "configs/production_ppm.json", "sha256": h("ppm-report"), "size_bytes": 1, "role": "config"})
    manifest["layout"] = {"ppm_model": {"path": "configs/production_ppm.json", "sha256": h("ppm-report"),
        "purpose": "production_all_clean", "molecules": 250, "training_manifest_sha256": h("ppm-population")}}
    ms = h("manifest")
    integrity = {"policy": V.POLICY, "manifest_sha256": ms,
        "runtime_full_large_asset_sha256_performed": False, "asset_bytes_copied": 0,
        "full_sha_of_bulk_middle_bytes_rechecked_at_runtime": False, "upload_manifest_claims_full_sha256": True,
        "actual_runtime_full_sha_reads": 13, "actual_runtime_full_sha_bytes": 1234,
        "large_asset_edge_checks": 4, "large_asset_edge_bytes_read": 1234}
    workers = [{"pid": 123, "readonly_mmap": True, "cuda_initialized": False,
        "python_ip_audit_guard_installed": True, "module_source_sha256": h("src/pipeline/stage4_parallel.py"),
        "stage5_initializer_source_sha256": h("src/inference/stage5_runtime.py"),
        "small_global_routing_arrays_readonly": True, "global_concatenated_peak_array_created": False,
        "module_origin": "/kaggle/input/formal/src/pipeline/stage4_parallel.py"}]
    sample = {"status": "STAGE5_FULL_INFERENCE_COMPLETED", "model_scope": "5fold_ensemble", "test_molecules": 3,
        "test_spectra": 9, "actual_inference_molecules": 3, "fallback_molecules": 0,
        "all_current_test_molecules_inferred": True, "public_commit_shortcut_used": False,
        "submission_validation": ten(3), "elapsed_seconds": 30., "inference_loop_elapsed_seconds": 15.,
        "actual_cuda_scoring_verified": True, "kaggle_submitted": False,
        "execution_environment": {"fresh_python_process": True, "cuda_available": True,
            "system_cuda_torch_preserved": True, "native_cuda_probe_passed": True,
            "python_target_executed": "3.13", "python_version": "3.13.5", "torch_provider": "system_cuda",
            "cpu_only_torch": False, "inference_device": "cuda", "gpu_names": ["Tesla T4", "Tesla T4"],
            "cuda_device_count": 2, "native_cuda_devices_probed": [0, 1],
            "two_devices_probed_is_not_a_claim_both_were_used_by_predictor": True,
            "module_origins_verified": dict.fromkeys(("numpy", "polars", "pyarrow", "rdkit", "PIL", "numba", "llvmlite", "scipy", "lightgbm", "torch"), True),
            "module_versions": {"rdkit": "2026.03.3", "lightgbm": "4.6.0"}},
        "network_guard": {"python_ip_network_blocked": True, "platform_internet_off_independently_required": True,
            "native_network_isolation_verified": False},
        "production_loading": {"catalogue_mmap": True, "catalogue_asset_bytes_copied": 0,
            "chemistry_workers": 4, "chemistry_parallel_backend": "spawn", "forward_models_loaded": ["glacier", "iceberg"],
            "fixed_tree_ensemble": {"lgbm": .5, "catboost": .5}, "distribution_shift_covered_by_outer_cv": False,
            "ppm_calibration": {"available": True, "purpose": "production_all_clean", "molecules": 250,
                "excluded_folds": [], "report_sha256": h("ppm-report"), "training_manifest_sha256": h("ppm-population")}},
        "catalogue": {"rows": V.CANDIDATES, "folds": list(range(5)), "query_fold": None,
            "usage": "test_deployment_only", "catalog_manifest_sha256": manifest["catalog_manifest_sha256"],
            "embedding_manifest_sha256": manifest["embedding_manifest_sha256"], "latent_vectors_averaged": False,
            "read_only_mmaps": True, "integrity": copy.deepcopy(integrity)},
        "bundle_verification": integrity, "runtime_full_large_asset_sha256_performed": False,
        "parallel_execution": {"chemistry_pool": {"requested_workers": 4, "max_workers": 4, "start_method": "spawn",
            "tasks_submitted": 6, "tasks_completed": 6, "failures": 0, "worker_initializations": workers,
            "actual_initialized_worker_count": 1}},
        "chemistry_execution_validation": {"validated": True, "requested_workers": 4,
            "actual_initialized_worker_count": 1, "tasks_submitted": 6, "tasks_completed": 6,
            "all_worker_mmaps_readonly": True, "all_worker_python_ip_guards_installed": True, "worker_cuda_initialized": False},
        "feature_contract": {"fixture": True}, "model_score_binding": {"fixture": True},
        "stage5_profiles": [], "runtime_profiles": [{"actual_cuda": True, "cuda_device_selected": True,
            "folds": list(range(5)), "queries": 3, "query_forward_batches": 5, "candidate_matrix_batches": 1,
            "successful_matrix_query_candidate_pairs": 15, "actual_unique_scored_pairs": 15,
            "paired_fp32_matmul": True, "latent_vectors_averaged": False}], "feature_algorithm_config": {"fixture": True},
        "timing": timing(30., 15.)}
    hashes = {name: h(name) for name in V.ARTIFACTS}
    sample["submission_sha256"] = hashes["stage5_public3/submission.csv"]
    sample["actual_test_sha256"] = hashes["stage5_public3/test_first3.parquet"]
    main = copy.deepcopy(sample)
    main.update(status="STAGE5_PUBLIC3_SMOKE_COMPLETED", test_molecules=400, test_spectra=1213,
        fallback_molecules=397, all_current_test_molecules_inferred=False, public_commit_shortcut_used=True,
        submission_validation=ten(400), elapsed_seconds=35., whole_worker_elapsed_seconds=35.,
        whole_notebook_elapsed_seconds=60., whole_notebook_budget_seconds=32400,
        actual_full400_within_45_minutes_including_bootstrap=False, actual_full400_runtime_measured=False,
        native_hidden_or_full400_success_claimed=False, actual_test_sha256=V.PUBLIC_SHA,
        submission_sha256=hashes["submission.csv"], timing=timing(35., 15.),
        smoke_policy={"format": "casmi26-stage5-public3-doublelock-v1", "public_test_sha256": V.PUBLIC_SHA,
            "public_hash_matched": True, "rerun_environment_empty": True, "hidden_full_inference_enforced": True,
            "actual_real_predictions": 3, "canonical_fallback_rows": 397})
    for key, name in (("sample_report", "stage5_public3/" + V.REPORT),
        ("sample_submission", "stage5_public3/submission.csv"), ("sample_test", "stage5_public3/test_first3.parquet")):
        main[key] = {"path": name, "sha256": hashes[name]}
    main["timing"]["projected_400_whole_notebook_seconds"] = main["timing"]["projected_400_seconds"] + 25.
    return main, sample, manifest, ms, hashes


class StructuralTests(unittest.TestCase):
    def validate(self, fixture_value):
        main, sample, manifest, ms, hashes = fixture_value
        return V.validate_report_pair(main, sample, manifest=manifest, manifest_sha256=ms, hashes=hashes)

    def test_three_only_and_four_worker_capacity_not_busy_cores(self):
        receipt = self.validate(fixture())
        self.assertEqual(receipt["actual_inference_molecules"], 3)
        self.assertFalse(receipt["hidden_inference_verified"])
        self.assertFalse(receipt["score_observed"])
        self.assertEqual(receipt["actual_initialized_chemistry_workers"], 1)

    def test_hidden_or_full400_claim_rejected(self):
        for key in ("actual_full400_runtime_measured", "native_hidden_or_full400_success_claimed"):
            value = fixture(); value[0][key] = True
            with self.subTest(key=key), self.assertRaises(V.ValidationRejected): self.validate(value)

    def test_nonempty_rerun_or_changed_sha_disallows_smoke(self):
        for key, replacement in (("rerun_environment_empty", False), ("public_test_sha256", h("changed"))):
            value = fixture(); value[0]["smoke_policy"][key] = replacement
            with self.subTest(key=key), self.assertRaises(V.ValidationRejected): self.validate(value)

    def test_actual_cuda_and_t4x2_are_mandatory(self):
        for key, replacement in (("cuda_available", False), ("gpu_names", ["CPU"]), ("cpu_only_torch", True)):
            value = fixture()
            for report in value[:2]: report["execution_environment"][key] = replacement
            with self.subTest(key=key), self.assertRaises(V.ValidationRejected): self.validate(value)

    def test_original_4230315_candidate_count_rejected(self):
        value = fixture()
        for report in value[:2]: report["catalogue"]["rows"] = 4_230_315
        with self.assertRaises(V.ValidationRejected): self.validate(value)

    def test_one_missing_or_false_assertion_rejected(self):
        for replace in (False, None):
            value = fixture()
            if replace is None: del value[0]["submission_validation"]["assertions"][V.ASSERTIONS[2]]
            else: value[0]["submission_validation"]["assertions"][V.ASSERTIONS[2]] = replace
            with self.subTest(replace=replace), self.assertRaises(V.ValidationRejected): self.validate(value)

    def test_sample_hash_tamper_rejected(self):
        value = fixture(); value[0]["sample_report"]["sha256"] = h("tamper")
        with self.assertRaises(V.ValidationRejected): self.validate(value)

    def test_runtime_partial_hash_must_not_claim_full(self):
        value = fixture()
        for report in value[:2]: report["bundle_verification"]["runtime_full_large_asset_sha256_performed"] = True
        with self.assertRaises(V.ValidationRejected): self.validate(value)

    def test_source_worker_binding_rejected(self):
        value = fixture()
        for report in value[:2]:
            report["parallel_execution"]["chemistry_pool"]["worker_initializations"][0]["stage5_initializer_source_sha256"] = h("old")
        with self.assertRaises(V.ValidationRejected): self.validate(value)

    def test_reporting_fold_or_wrong_ppm_population_rejected(self):
        for field, replacement in (("purpose", "outer_fold_training"), ("molecules", 200),
                ("excluded_folds", [2]), ("training_manifest_sha256", h("other-population")),
                ("report_sha256", h("other-report"))):
            value = fixture()
            for report in value[:2]: report["production_loading"]["ppm_calibration"][field] = replacement
            with self.subTest(field=field), self.assertRaisesRegex(V.ValidationRejected, "production_ppm_binding"):
                self.validate(value)

    def test_ppm_layout_must_declare_current_all_clean_250(self):
        for field, replacement in (("purpose", "outer_fold_training"), ("molecules", 200),
                ("training_manifest_sha256", h("different")), ("sha256", h("different-report"))):
            value = fixture(); value[2]["layout"]["ppm_model"][field] = replacement
            with self.subTest(field=field), self.assertRaisesRegex(V.ValidationRejected, "production_ppm_binding"):
                self.validate(value)

    def test_cache_only_or_no_actual_neural_forward_rejected(self):
        value = fixture()
        for report in value[:2]:
            report["runtime_profiles"][0].update(actual_cuda=False, query_forward_batches=0,
                cached_cuda_scoring_origin_verified=True)
        with self.assertRaises(V.ValidationRejected): self.validate(value)

    def test_slow_projection_is_not_failure(self):
        value = fixture()
        for report in value[:2]:
            report["elapsed_seconds"] += 120.
            report["inference_loop_elapsed_seconds"] = 120.
            report["timing"] = timing(report["elapsed_seconds"], 120.)
        main = value[0]
        main["whole_worker_elapsed_seconds"] = main["elapsed_seconds"]
        main["whole_notebook_elapsed_seconds"] = main["elapsed_seconds"] + 25.
        main["timing"]["projected_400_whole_notebook_seconds"] = main["timing"]["projected_400_seconds"] + 25.
        receipt = self.validate(value)
        self.assertGreater(receipt["projected_400_whole_notebook_seconds"], 7200)
        self.assertTrue(receipt["projection_is_not_success_gate"])

    def test_symlink_component_and_nonfinite_json_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); (root / "real").mkdir(); (root / "real/data").write_text("NaN")
            (root / "alias").symlink_to(root / "real", target_is_directory=True)
            with self.assertRaises(V.ValidationRejected): V._safe(root, "alias/data")
            with self.assertRaises(V.ValidationRejected): V._json(root / "real/data")

    def test_actual_native_log_whole_json_list_nested_data(self):
        bootstrap = {"event": "stage5_bootstrap", "large_catalogue_sha_reads": 0}
        cuda = {"event": "stage5_public3_real_cuda", "cuda_available": True}
        final = {"status": "STAGE5_PUBLIC3_SMOKE_COMPLETED", "actual_inference_molecules": 3}
        # Observed native response.log representation is one pretty-printed
        # JSON list, not a JSONLines file of the nested actual event objects.
        data = [{"data": json.dumps(bootstrap) + "\n", "stream_name": "stdout", "time": 1.2},
            {"data": "2026-12-07T01:02:03 " + json.dumps(cuda) + "\n", "stream_name": "stdout", "time": 2.3},
            {"data": "ordinary progress\n" + json.dumps(final) + "\n", "stream_name": "stdout", "time": 3.4}]
        self.assertEqual(V._native_log_events(json.dumps(data, indent=2)), [bootstrap, cuda, final])
        self.assertEqual(V._native_log_events(json.dumps(data[0])), [bootstrap])
        self.assertEqual(V._native_log_events(json.dumps(bootstrap) + "\n[time] " + json.dumps(cuda)), [bootstrap, cuda])
        self.assertEqual(V._native_log_events(json.dumps({"event": "forged-wrapper", "data": "ordinary progress"})), [])




if __name__ == "__main__":
    unittest.main()
