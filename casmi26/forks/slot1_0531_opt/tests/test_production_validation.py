"""Synthetic GPU evidence tests validator boundaries; CSV chemistry is real.

No test runs a GPU or writes an actual diagnostic/production receipt. Positive
synthetic evidence fixtures exercise structural logic, never scientific claims.
"""
from __future__ import annotations

from copy import deepcopy
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("_stage6b_production_validation_test", ROOT / "production_validation.py")
m = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = m
SPEC.loader.exec_module(m)

CANDIDATES = ["CCCCO", "CCC(O)C", "CC(C)CO"]


def write_csv(path, rows, *, columns=("molecule_id", "smiles")):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader(); writer.writerows(rows)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    return Path(path)


def write_test(path, ids):
    import pyarrow as pa
    import pyarrow.parquet as pq
    pq.write_table(pa.Table.from_pylist([{"molecule_id": mid, "precursor_mz": 150.0} for mid in ids]), path)


def manifest_fixture(tmp_path):
    models = {fold: {"retriever": hashlib.sha256(f"fixture_nn_{fold}".encode()).hexdigest(),
        "formula": hashlib.sha256(f"fixture_cf_{fold}".encode()).hexdigest()} for fold in range(5)}
    manifest = {"files": [{"path": f"models/fold_{fold}/{role}.pt", "role": "model", "sha256": models[fold][role]}
        for fold in range(5) for role in ("retriever", "formula")]}
    path = write_json(tmp_path / "manifest.json", manifest)
    return path, m.sha_file(path), models


def gpu_fixture(models, molecules):
    gpus = [{"device": f"cuda:{i}", "name": "Tesla T4", "actual_matmul_completed": True,
        "probe_checksum": 10.0} for i in range(2)]
    components = [{"fold": fold, "component": role, "parameter_count": 100,
        "checkpoint_sha256": models[fold]["formula" if role == "formula" else "retriever"],
        "floating_parameter_dtypes": ["torch.float32"], "tensor_devices": ["cuda:1"],
        "forward_calls": 2, "forward_calls_in_inference_mode": 2,
        "forward_calls_without_cuda_autocast": 2}
        for fold in range(5) for role in ("spectrum", "molecular", "formula")]
    adapter = {"folds": list(range(5)), "molecules": molecules, "cuda_used": True, "device": "cuda:1"}
    return gpus, components, adapter


def resource_fixture():
    return {"run_started_monotonic": 100.0, "sampling_finished_monotonic": 110.0,
        "elapsed_run_seconds": 10.0, "interval_seconds": 2.0,
        "gpu_memory_scope": "whole_device_all_processes", "sampled_not_continuous_peak": True,
        "continuous_hard_device_peak_verified": False, "monitor_thread_stopped": True,
        "sample_count": 6, "successful_gpu_samples": 6, "failed_gpu_samples": 0,
        "first_sample_monotonic": 100.0, "coverage_start_gap_seconds": 0.0,
        "last_sample_to_finish_gap_seconds": 0.0, "maximum_observed_sample_gap_seconds": 2.0,
        "gpus": [{"index": i, "name": "Tesla T4", "sample_count": 6,
            "sampled_peak_used_bytes": 2 * m.GIB, "observation_resolution_bytes": 1} for i in range(2)],
        "memory": {"self_ru_maxrss_bytes": m.GIB, "cgroup_peak_bytes": 3 * m.GIB,
            "cgroup_source": "/sys/fs/cgroup/memory.peak", "cgroup_peak_available": True,
            "cgroup_peak_is_rss": False, "main_and_child_rss_added_as_total": False}}


def production_fixture(tmp_path, molecules=400):
    ids = [f"query_{i:04d}" for i in range(molecules)]
    test_path, baseline_path, proposed_path = (tmp_path / name for name in ("test.parquet", "baseline.csv", "submission.csv"))
    write_test(test_path, ids + ids[:2])
    baseline = {mid: list(CANDIDATES) for mid in ids}
    proposed = deepcopy(baseline)
    proposed[ids[0]] = [CANDIDATES[0], CANDIDATES[2], CANDIDATES[1]]
    write_csv(baseline_path, [{"molecule_id": mid, "smiles": ";".join(values)} for mid, values in baseline.items()])
    write_csv(proposed_path, [{"molecule_id": mid, "smiles": ";".join(values)} for mid, values in proposed.items()])
    manifest_path, manifest_sha, models = manifest_fixture(tmp_path)
    gpus, components, adapter = gpu_fixture(models, molecules)
    cache = {"run_id": "fixture-current-run", "source_test_sha256": m.sha_file(test_path),
        "effective_test_sha256": m.sha_file(test_path), "query_order": ids,
        "scored_candidates": deepcopy(baseline), "pre_e160_lists": deepcopy(baseline),
        "fc_candidates": deepcopy(baseline), "baseline_e160_completed": True}
    experiment = {"baseline": baseline, "fusion_with_veto": proposed,
        "audit": {"actual_baseline_reproduced": True, "baseline_c2": {"selected": []}, "guarded_c2": {"selected": []}}}
    evidence = {"run_id": "fixture-current-run", "source_test_sha256": m.sha_file(test_path),
        "effective_test_sha256": m.sha_file(test_path), "baseline_csv_sha256": m.sha_file(baseline_path),
        "prediction_csv_sha256": m.sha_file(proposed_path), "processed_query_ids": ids,
        "actual_inference_molecules": molecules, "public_commit_shortcut_used": False, "fallback_molecules": 0,
        "baseline_cache": cache, "counterfactual": experiment, "gpus": gpus,
        "actual_gpu_forward_audit": components, "adapter_report": adapter,
        "main_execution_receipt": {"is_full_run": True, "processed_molecules": molecules},
        "stage5_actual_scored_molecules": molecules,
        "ensemble_scores": {"raw_outputs": [{"molecule_id": mid, "smiles": list(CANDIDATES),
            "spec_available": [True] * 3} for mid in ids]},
        "runtime_metrics": resource_fixture(), "fixed_policy": {"ICE_present_weight": .08, "ICE_absent_weight": .15,
            "C2_veto_margin": 1.0, "C2_priority_weight": 0.0}}
    args = (test_path, proposed_path, baseline_path, evidence)
    kwargs = {"bundle_manifest_path": manifest_path, "expected_manifest_sha256": manifest_sha}
    return args, kwargs


def test_real_official_rdkit_ten_assertions_and_current_ids(tmp_path):
    test = tmp_path / "test.parquet"; output = tmp_path / "submission.csv"
    write_test(test, ["a", "a", "b"])
    write_csv(output, [{"molecule_id": "a", "smiles": ";".join(CANDIDATES)}, {"molecule_id": "b", "smiles": "CCO"}])
    report = m.validate_submission_csv(output, test)
    assert report["all_passed"] and report["assertions_count"] == 10
    assert report["molecules"] == 2 and report["test_spectra"] == 3
    assert m.official_identity("CC(O)=C") == m.official_identity("CC(=O)C")


def test_official_tautomer_identity_duplicates_are_not_accepted(tmp_path):
    test = tmp_path / "test.parquet"; output = tmp_path / "submission.csv"
    write_test(test, ["a"])
    write_csv(output, [{"molecule_id": "a", "smiles": "CC(O)=C;CC(=O)C"}])
    with pytest.raises(m.ProductionValidationError, match="unique_canonical_candidates"):
        m.validate_submission_csv(output, test)


@pytest.mark.parametrize("row,assertion", [
    ({"molecule_id": "wrong", "smiles": "CCO"}, "exact_query_id_coverage"),
    ({"molecule_id": "a", "smiles": "CCO;"}, "one_to_twenty_five_nonempty_candidates"),
    ({"molecule_id": "a", "smiles": "CCO; CCCC"}, "one_to_twenty_five_nonempty_candidates"),
    ({"molecule_id": "a", "smiles": "invalid.smiles{]"}, "all_candidates_have_valid_identity"),
])
def test_format_failures_are_not_hidden_by_legal_placeholder_strings(tmp_path, row, assertion):
    test = tmp_path / "test.parquet"; output = tmp_path / "submission.csv"
    write_test(test, ["a"]); write_csv(output, [row])
    with pytest.raises(m.ProductionValidationError, match=assertion):
        m.validate_submission_csv(output, test)


def test_full_fixture_run_checks_real_files_but_does_not_claim_cv_or_gain(tmp_path):
    args, kwargs = production_fixture(tmp_path)
    result = m.validate_production_run(*args, **kwargs)
    assert result["status"] == "PRODUCTION_RUN_VALIDATED", result["blocked_reasons"]
    assert result["actual_current_molecules"] == 400
    assert result["same_run_differences"]["any_order_change_fraction"] == 1 / 400
    assert result["same_run_differences"]["rank1_change_fraction"] == 0
    assert result["same_run_differences"]["candidate_set_change_fraction"] == 0
    assert not result["method"]["current_round_np250_tuning_or_validation_executed"]
    assert not result["method"]["accuracy_or_leaderboard_improvement_claimed_without_actual_score"]
    assert not result["resource_validation"]["continuous_device_peak_below_limit_proven"]
    encoded = json.dumps(result)
    assert "query_0000" not in encoded and "CCCCO" not in encoded


def test_high_tail_change_rate_is_warning_not_destructive_regression(tmp_path):
    args, kwargs = production_fixture(tmp_path)
    test, proposed_csv, baseline_csv, evidence = args
    baseline = evidence["counterfactual"]["baseline"]
    proposed = {mid: [values[0], values[2], values[1]] for mid, values in baseline.items()}
    evidence["counterfactual"]["fusion_with_veto"] = proposed
    write_csv(proposed_csv, [{"molecule_id": mid, "smiles": ";".join(values)} for mid, values in proposed.items()])
    evidence["prediction_csv_sha256"] = m.sha_file(proposed_csv)
    result = m.validate_production_run(*args, **kwargs)
    assert result["all_passed"]
    diff = result["same_run_differences"]
    assert diff["any_order_change_fraction"] == 1
    assert diff["high_tail_change_warning_only"]
    assert diff["rank1_change_fraction"] == diff["candidate_set_change_fraction"] == 0


def test_zero_change_is_blocked_instead_of_forcing_artificial_changes(tmp_path):
    args, kwargs = production_fixture(tmp_path)
    _, proposed_csv, baseline_csv, evidence = args
    proposed_csv.write_bytes(baseline_csv.read_bytes())
    evidence["counterfactual"]["fusion_with_veto"] = deepcopy(evidence["counterfactual"]["baseline"])
    evidence["prediction_csv_sha256"] = m.sha_file(proposed_csv)
    result = m.validate_production_run(*args, **kwargs)
    assert not result["all_passed"]
    assert result["technical_execution_passed"]
    assert result["computation_status"] == "COMPLETE"
    assert result["submission_status"] == "NO_OBSERVED_ORDER_DIFFERENCE"
    assert result["actual_full400_current_input_run"]
    assert "nonzero_effective_ranking_change" in result["same_run_differences"]["blocked_reasons"]


def test_rank1_change_requires_actual_C2_lead_challenger_trace(tmp_path):
    args, kwargs = production_fixture(tmp_path)
    _, proposed_csv, _, evidence = args
    mid = evidence["processed_query_ids"][0]
    proposed = evidence["counterfactual"]["fusion_with_veto"]
    proposed[mid] = [CANDIDATES[1], CANDIDATES[0], CANDIDATES[2]]
    write_csv(proposed_csv, [{"molecule_id": key, "smiles": ";".join(values)} for key, values in proposed.items()])
    evidence["prediction_csv_sha256"] = m.sha_file(proposed_csv)
    blocked = m.validate_production_run(*args, **kwargs)
    assert not blocked["all_passed"]
    evidence["counterfactual"]["audit"]["guarded_c2"]["selected"] = [{"mid": mid, "lead": CANDIDATES[0],
        "challenger": CANDIDATES[1], "metric": 1., "second": 1.}]
    approved = m.validate_production_run(*args, **kwargs)
    assert approved["all_passed"], approved["blocked_reasons"]
    assert approved["same_run_differences"]["rank1_changed_molecules"] == 1


def test_old_twelve_real_388_placeholder_snapshot_is_not_same_run_full_inference(tmp_path):
    args, kwargs = production_fixture(tmp_path)
    evidence = args[3]
    evidence["baseline_cache"]["scored_candidates"] = dict(list(evidence["baseline_cache"]["scored_candidates"].items())[:12])
    result = m.validate_production_run(*args, **kwargs)
    assert not result["all_passed"]
    assert "same_run_full_baseline_cache_not_twelve_query_placeholder" in result["blocked_reasons"]
    assert not result["comparison_uses_current_same_run_full_baseline"]


def test_real_full_main_run_may_have_native_short_candidate_non_neural_branches(tmp_path):
    args, kwargs = production_fixture(tmp_path)
    _, proposed_csv, baseline_csv, evidence = args
    ids = evidence["processed_query_ids"]
    for mid in ids[12:]:
        for name in ("pre_e160_lists", "fc_candidates"):
            evidence["baseline_cache"][name][mid] = [CANDIDATES[0]]
        for name in ("baseline", "fusion_with_veto"):
            evidence["counterfactual"][name][mid] = [CANDIDATES[0]]
        del evidence["baseline_cache"]["scored_candidates"][mid]
    evidence["stage5_actual_scored_molecules"] = evidence["adapter_report"]["molecules"] = 12
    evidence["ensemble_scores"]["raw_outputs"] = evidence["ensemble_scores"]["raw_outputs"][:12]
    for path, name in ((baseline_csv, "baseline"), (proposed_csv, "fusion_with_veto")):
        write_csv(path, [{"molecule_id": mid, "smiles": ";".join(values)}
            for mid, values in evidence["counterfactual"][name].items()])
    evidence.update(baseline_csv_sha256=m.sha_file(baseline_csv), prediction_csv_sha256=m.sha_file(proposed_csv))
    result = m.validate_production_run(*args, **kwargs)
    assert result["all_passed"], result["blocked_reasons"]
    assert result["actual_current_molecules"] == 400
    assert result["actual_stage5_scored_molecules"] == 12
    assert result["comparison_uses_current_same_run_full_baseline"]


def test_library_hit_is_audit_not_a_new_neural_skip_rule(tmp_path):
    args, kwargs = production_fixture(tmp_path)
    args[3]["baseline_cache"]["library_max"] = {mid: .99 for mid in args[3]["processed_query_ids"]}
    assert m.validate_production_run(*args, **kwargs)["all_passed"]


def test_two_cap15_C2_sets_may_explain_more_than_fifteen_pairwise_rank1_changes(tmp_path):
    args, kwargs = production_fixture(tmp_path)
    _, proposed_csv, baseline_csv, evidence = args
    ids = evidence["processed_query_ids"]
    old_selected, new_selected = ids[:15], ids[10:25]
    baseline = {mid: ([CANDIDATES[1], CANDIDATES[0], CANDIDATES[2]] if mid in old_selected else list(CANDIDATES)) for mid in ids}
    proposed = {mid: ([CANDIDATES[1], CANDIDATES[0], CANDIDATES[2]] if mid in new_selected else list(CANDIDATES)) for mid in ids}
    experiment = evidence["counterfactual"]
    experiment.update(baseline=baseline, fusion_with_veto=proposed)
    for kind, selected in (("baseline_c2", old_selected), ("guarded_c2", new_selected)):
        experiment["audit"][kind]["selected"] = [{"mid": mid, "lead": CANDIDATES[0], "challenger": CANDIDATES[1]} for mid in selected]
    for path, rows in ((baseline_csv, baseline), (proposed_csv, proposed)):
        write_csv(path, [{"molecule_id": mid, "smiles": ";".join(values)} for mid, values in rows.items()])
    evidence.update(baseline_csv_sha256=m.sha_file(baseline_csv), prediction_csv_sha256=m.sha_file(proposed_csv))
    result = m.validate_production_run(*args, **kwargs)
    assert result["all_passed"], result["blocked_reasons"]
    diff = result["same_run_differences"]
    assert diff["rank1_changed_molecules"] == 20
    assert diff["rank1_change_above_single_arm_cap_explained_by_two_selected_sets"]
    assert diff["baseline_C2_selected"] == diff["proposed_C2_selected"] == 15


def test_old_cache_with_identical_public_ids_and_hash_still_requires_current_run_id(tmp_path):
    args, kwargs = production_fixture(tmp_path)
    args[3]["baseline_cache"]["run_id"] = "old-unrelated-run"
    assert not m.validate_production_run(*args, **kwargs)["all_passed"]


def test_resource_stop_callable_runs_after_real_csv_validation(tmp_path):
    args, kwargs = production_fixture(tmp_path)
    calls = []
    args[3]["runtime_metrics"] = lambda: calls.append("stopped") or resource_fixture()
    assert m.validate_production_run(*args, **kwargs)["all_passed"]
    assert calls == ["stopped"]


@pytest.mark.parametrize("mutate", [
    lambda e: e["actual_gpu_forward_audit"][0].update(forward_calls=0),
    lambda e: e["actual_gpu_forward_audit"][0].update(tensor_devices=["cpu"]),
    lambda e: e["actual_gpu_forward_audit"][0].update(checkpoint_sha256="e" * 64),
    lambda e: e["gpus"].pop(),
    lambda e: e.update(actual_inference_molecules=3, public_commit_shortcut_used=True, fallback_molecules=397),
    lambda e: e["runtime_metrics"].update(elapsed_run_seconds=31500.001, sampling_finished_monotonic=31600.001),
    lambda e: e["runtime_metrics"]["gpus"][0].update(sampled_peak_used_bytes=14 * m.GIB),
    lambda e: e["runtime_metrics"].update(failed_gpu_samples=1),
    lambda e: e["runtime_metrics"]["memory"].update(cgroup_peak_available=False, cgroup_peak_bytes=None),
])
def test_missing_or_failing_actual_evidence_never_gets_production_pass(tmp_path, mutate):
    args, kwargs = production_fixture(tmp_path)
    mutate(args[3])
    result = m.validate_production_run(*args, **kwargs)
    assert not result["all_passed"] and result["blocked_reasons"]


@pytest.mark.parametrize("seconds,ready", [(70 * 60., True), (90 * 60., True),
    (31500., True), (31500.001, False)])
def test_authorized_production_wall_time_boundary_preserves_all_other_gates(tmp_path, seconds, ready):
    args, kwargs = production_fixture(tmp_path)
    metrics = args[3]["runtime_metrics"]
    metrics.update(elapsed_run_seconds=seconds,
        sampling_finished_monotonic=metrics["run_started_monotonic"] + seconds)
    result = m.validate_production_run(*args, **kwargs)
    assert result["technical_execution_passed"]
    assert result["submission_ready"] is ready
    assert m.PRODUCTION_MAX_RUNTIME_SECONDS == 31500
    assert result["resource_validation"]["checks"]["actual_whole_run_within_31500_seconds"] is ready
    if not ready:
        assert result["submission_status"] == "FULL400_TIME_LIMIT_EXCEEDED"


def test_same_formula_slot_changes_and_candidate_set_changes_are_both_blocked(tmp_path):
    args, kwargs = production_fixture(tmp_path)
    _, proposed_csv, _, evidence = args
    mid = evidence["processed_query_ids"][0]
    evidence["counterfactual"]["fusion_with_veto"][mid] = ["CCO", CANDIDATES[2], CANDIDATES[1]]
    write_csv(proposed_csv, [{"molecule_id": key, "smiles": ";".join(values)} for key, values in evidence["counterfactual"]["fusion_with_veto"].items()])
    evidence["prediction_csv_sha256"] = m.sha_file(proposed_csv)
    result = m.validate_production_run(*args, **kwargs)
    assert not result["all_passed"]
    assert not result["same_run_differences"]["checks"]["candidate_sets_preserved"]
    assert not result["same_run_differences"]["checks"]["same_formula_rank_slots_preserved"]


def diagnostic_fixture(tmp_path):
    manifest_path, manifest_sha, models = manifest_fixture(tmp_path)
    gpus, components, adapter = gpu_fixture(models, 8)
    requests = [{"molecule_id": f"diag_{i}", "candidates": [{"candidate_id": str(j), "smiles": f"source_string_{j}"}
        for j in range(25)]} for i in range(8)]
    scores = [{"molecule_id": row["molecule_id"], "candidate_ids": [c["candidate_id"] for c in row["candidates"]],
        "smiles": [c["smiles"] for c in row["candidates"]], "spec_available": [True] * 25,
        "formula_available": [True] * 25, "cosine_mean": [.25] * 25, "formula_logit_mean": [1.] * 25,
        "z_ours_spec": [float(j) for j in range(25)], "z_ours_formula": [0.] * 25} for row in requests]
    scores_path = write_json(tmp_path / "scores.json", scores)
    report = {"format": "stage6b-stage5-topk-gpu-diagnostic-v1", "status": "ACTUAL_GPU_DIAGNOSTIC_COMPLETED", "molecules": 8, "candidates_per_molecule": 25,
        "scores_sha256": m.sha_file(scores_path), "adapter_source_sha256": "a" * 64,
        "bundle_manifest_sha256": manifest_sha, "public_test_sha256": "b" * 64,
        "baseline_submission_sha256": "c" * 64, "actual_neural_candidate_scores": 200,
        "actual_formula_candidate_scores": 200, "gpus": gpus, "actual_gpu_forward_audit": components,
        "adapter_report": adapter, "scoring_elapsed_seconds": 20., "whole_notebook_elapsed_seconds": 30.,
        "peak_cuda_allocated_bytes_device1": m.GIB, "process_peak_rss_bytes": m.GIB,
        "cuda_version": "12.8", "system_torch_path": "/usr/local/lib/python3.13/site-packages/torch/__init__.py",
        "baseline_rankings_modified": False, "submission_csv_created": False, "CV_or_leaderboard_gain_claimed": False}
    report.update(truth_columns_read_into_query_features=False, full400_runtime_measured=False)
    report["adapter_report"]["catalogue_or_embedding_index_opened"] = False
    report_path = write_json(tmp_path / "report.json", report)
    expected = {"expected_adapter_source_sha256": "a" * 64, "expected_manifest_sha256": manifest_sha,
        "expected_public_test_sha256": "b" * 64, "expected_baseline_submission_sha256": "c" * 64,
        "expected_kernel_code_sha256": "d" * 64, "actual_kernel_code_sha256": "d" * 64,
        "bundle_manifest_path": manifest_path, "candidate_requests": requests}
    return report_path, scores_path, expected


def test_diagnostic_receipt_schema_only_after_bound_artifact_checks(tmp_path):
    args = diagnostic_fixture(tmp_path)
    result = m.verify_diagnostic(*args)
    assert result["status"] == "ACTUAL_GPU_DIAGNOSTIC_VERIFIED", result["blocked_reasons"]
    assert result["molecules"] == 8 and result["actual_candidate_scores"] == 200
    assert result["actual_t4x2_verified"] and result["all_five_nn_and_five_formula_models_executed"]
    assert result["finite_aligned_scores_verified"] and result["actual_memory_and_timing_checks_passed"]
    assert not result["np250_cv_success_claimed"]


def test_diagnostic_queued_or_missing_artifact_cannot_be_promoted_to_success(tmp_path):
    report, scores, expected = diagnostic_fixture(tmp_path)
    body = json.loads(report.read_text()); body["status"] = "QUEUED"; write_json(report, body)
    assert m.verify_diagnostic(report, scores, expected)["status"] == "BLOCKED_GPU_DIAGNOSTIC_VERIFICATION"
    assert m.verify_diagnostic(tmp_path / "missing.json", scores, expected)["status"] == "BLOCKED_GPU_DIAGNOSTIC_VERIFICATION"


def test_diagnostic_output_tamper_wrong_source_or_misalignment_blocks_receipt(tmp_path):
    report, scores, expected = diagnostic_fixture(tmp_path)
    expected["actual_kernel_code_sha256"] = "e" * 64
    assert m.verify_diagnostic(report, scores, expected)["status"] == "BLOCKED_GPU_DIAGNOSTIC_VERIFICATION"
    expected["actual_kernel_code_sha256"] = expected["expected_kernel_code_sha256"]
    rows = json.loads(scores.read_text()); rows[0]["candidate_ids"].reverse(); write_json(scores, rows)
    assert m.verify_diagnostic(report, scores, expected)["status"] == "BLOCKED_GPU_DIAGNOSTIC_VERIFICATION"


def test_resource_evidence_preserves_sampled_not_continuous_limit_scope():
    evidence = resource_fixture()
    result = m.assess_resource_metrics(evidence)
    assert result["verified"] and not result["continuous_device_peak_below_limit_proven"]
    evidence["gpus"][0]["observation_resolution_bytes"] = 1024 ** 2
    evidence["gpus"][0]["sampled_peak_used_bytes"] = 14 * m.GIB - 1024 ** 2
    sampled = m.assess_resource_metrics(evidence)
    assert sampled["verified"], "This verifies a reported sampled value, not an invented continuous margin"
    assert not sampled["continuous_device_peak_below_limit_proven"]


def test_cgroup_including_cache_above_goal_is_unknown_rss_not_fake_violation(tmp_path):
    args, kwargs = production_fixture(tmp_path)
    args[3]["runtime_metrics"]["memory"]["cgroup_peak_bytes"] = 30 * m.GIB
    result = m.validate_production_run(*args, **kwargs)
    assert result["technical_execution_passed"] and result["computation_status"] == "COMPLETE"
    assert not result["submission_ready"]
    assert result["submission_status"] == "RESOURCE_GOAL_UNKNOWN"
    assert result["resource_validation"]["cgroup_above_26_GiB_does_not_prove_RSS_violation"]


def test_actual_wall_time_over_hard_limit_blocks_submit_without_fake_model_error(tmp_path):
    args, kwargs = production_fixture(tmp_path)
    args[3]["runtime_metrics"].update(elapsed_run_seconds=31501., sampling_finished_monotonic=31601.)
    result = m.validate_production_run(*args, **kwargs)
    assert result["technical_execution_passed"] and not result["submission_ready"]
    assert result["submission_status"] == "FULL400_TIME_LIMIT_EXCEEDED"


def test_missing_resources_remain_unknown_but_actual_completed_models_are_not_erased(tmp_path):
    args, kwargs = production_fixture(tmp_path)
    args[3]["runtime_metrics"] = None
    result = m.validate_production_run(*args, **kwargs)
    assert result["technical_execution_passed"] and result["actual_gpu_validation"]["verified"]
    assert result["submission_status"] == "RESOURCE_GOAL_UNKNOWN"
    assert not result["submission_ready"]
