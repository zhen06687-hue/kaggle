"""Actual-artifact gates for the fixed-prior Stage6B production experiment.

No truth labels or CV score is used. Imports are inert: no API, GPU, filesystem
or remote action occurs until an explicit function call. A format-valid CSV is
not evidence that 400 molecules were inferred or that a score improved.
"""
from __future__ import annotations

from collections import Counter
import csv
from functools import lru_cache
import hashlib
import io
import json
import math
from pathlib import Path
import re


EXPECTED_RDKIT = "2026.03.3"
FORMAL_MANIFEST_SHA256 = "6c48fc79ba12144c9b078ff8b26a4a46ac9cab95138d80ace38045a12e4ffea1"
PUBLIC_TEST_SHA256 = "2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0"
HEX = re.compile(r"[0-9a-f]{64}\Z")
ASSERTIONS = ("pinned_rdkit_version", "exact_two_column_schema", "nonempty_submission",
    "nonempty_string_values", "unique_molecule_ids", "exact_query_id_coverage",
    "one_to_twenty_five_nonempty_candidates", "all_candidates_have_valid_identity",
    "unique_canonical_candidates_per_molecule", "csv_roundtrip_integrity")
GIB = 1024 ** 3
PRODUCTION_MAX_RUNTIME_SECONDS = 31500


class ProductionValidationError(ValueError):
    def __init__(self, assertion):
        self.assertion = assertion
        super().__init__(assertion)


def sha_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _artifact(value):
    if isinstance(value, (str, Path)):
        path = Path(value)
        raw = path.read_bytes()
        return json.loads(raw), hashlib.sha256(raw).hexdigest(), True
    if isinstance(value, dict) or isinstance(value, list):
        return value, digest_json(value), False
    raise ProductionValidationError("actual_json_artifact_or_object_required")


def _finite(value, *, minimum=0):
    return type(value) in (int, float) and math.isfinite(value) and value >= minimum


@lru_cache(maxsize=100_000)
def _metric_key_cached(smiles):
    from rdkit import Chem, rdBase
    from rdkit.Chem.MolStandardize import rdMolStandardize
    try:
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            Chem.RemoveStereochemistry(mol)
            return Chem.MolToInchiKey(rdMolStandardize.TautomerEnumerator().Canonicalize(mol))[:14] or None
    except (ValueError, RuntimeError, TypeError):
        return None


def official_identity(smiles):
    import rdkit
    if rdkit.__version__ != EXPECTED_RDKIT:
        raise ProductionValidationError("pinned_rdkit_version")
    return _metric_key_cached(smiles) if isinstance(smiles, str) else None


@lru_cache(maxsize=100_000)
def _literal_formula(smiles):
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdMolDescriptors
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
    return rdMolDescriptors.CalcMolFormula(molecule) if molecule is not None else None


def current_test_ids(path):
    import pyarrow.parquet as pq
    reader = pq.ParquetFile(path)
    if "molecule_id" not in reader.schema_arrow.names:
        raise ProductionValidationError("current_test_molecule_id_column_missing")
    ordered, seen, spectra = [], set(), 0
    for batch in reader.iter_batches(columns=["molecule_id"], batch_size=8192):
        for value in batch.column(0).to_pylist():
            if not isinstance(value, str) or not value.strip():
                raise ProductionValidationError("current_test_ids_must_be_nonempty_strings")
            if value not in seen:
                ordered.append(value); seen.add(value)
            spectra += 1
    if not ordered:
        raise ProductionValidationError("current_test_is_empty")
    return ordered, spectra


def _validated_csv(path, expected_ids):
    import rdkit
    checks = {}
    def require(name, value):
        checks[name] = bool(value)
        if not value:
            raise ProductionValidationError(name)
    require(ASSERTIONS[0], rdkit.__version__ == EXPECTED_RDKIT)
    raw = Path(path).read_bytes()
    stream = io.StringIO(raw.decode("utf8"))
    reader = csv.DictReader(stream)
    require(ASSERTIONS[1], reader.fieldnames == ["molecule_id", "smiles"])
    rows = list(reader)
    require(ASSERTIONS[2], bool(rows))
    require(ASSERTIONS[3], all(set(row) == {"molecule_id", "smiles"} and all(
        isinstance(row[key], str) and bool(row[key].strip()) for key in ("molecule_id", "smiles")) for row in rows))
    require(ASSERTIONS[4], len({row["molecule_id"] for row in rows}) == len(rows))
    require(ASSERTIONS[5], set(expected_ids) == {row["molecule_id"] for row in rows})
    predictions = {row["molecule_id"]: row["smiles"].split(";") for row in rows}
    require(ASSERTIONS[6], all(1 <= len(values) <= 25 and all(
        bool(s) and s == s.strip() for s in values) for values in predictions.values()))
    keys = {mid: [official_identity(s) for s in values] for mid, values in predictions.items()}
    require(ASSERTIONS[7], all(all(values) for values in keys.values()))
    require(ASSERTIONS[8], all(len(set(values)) == len(values) for values in keys.values()))
    roundtrip = io.StringIO()
    writer = csv.DictWriter(roundtrip, fieldnames=["molecule_id", "smiles"])
    writer.writeheader(); writer.writerows(rows)
    require(ASSERTIONS[9], list(csv.DictReader(io.StringIO(roundtrip.getvalue()))) == rows)
    counts = [len(values) for values in predictions.values()]
    return predictions, keys, {"all_passed": True, "assertions_count": 10, "assertions": checks,
        "molecules": len(rows), "candidate_count_min": min(counts), "candidate_count_max": max(counts),
        "candidates": sum(counts), "submission_sha256": hashlib.sha256(raw).hexdigest(),
        "expected_ids_source": "actual current test.parquet molecule_id column"}


def validate_submission_csv(prediction_csv, current_test_path):
    ids, spectra = current_test_ids(current_test_path)
    _, _, result = _validated_csv(prediction_csv, ids)
    return {**result, "current_test_sha256": sha_file(current_test_path), "test_spectra": spectra}


def model_bindings(bundle_manifest_path, expected_sha256=FORMAL_MANIFEST_SHA256):
    if not HEX.fullmatch(expected_sha256) or sha_file(bundle_manifest_path) != expected_sha256:
        raise ProductionValidationError("formal_bundle_manifest_sha_mismatch")
    manifest = json.loads(Path(bundle_manifest_path).read_text())
    files = {row["path"]: row for row in manifest["files"]}
    result = {}
    for fold in range(5):
        result[fold] = {}
        for role, filename in (("retriever", "retriever.pt"), ("formula", "formula.pt")):
            item = files.get(f"models/fold_{fold}/{filename}", {})
            if item.get("role") != "model" or not HEX.fullmatch(item.get("sha256", "")):
                raise ProductionValidationError("ten_formal_fold_models_missing_from_manifest")
            result[fold][role] = item["sha256"]
    return result


def verify_gpu_execution(gpus, components, adapter_report, *, expected_models, expected_molecules):
    adapter_report = adapter_report if isinstance(adapter_report, dict) else {}
    checks, reasons = {}, []
    def check(name, value):
        checks[name] = bool(value)
        if not value: reasons.append(name)
    check("two_actual_t4_matmul_probes", isinstance(gpus, list) and len(gpus) == 2 and
        {row.get("device") for row in gpus} == {"cuda:0", "cuda:1"} and all(
        "T4" in str(row.get("name", "")) and row.get("actual_matmul_completed") is True and
        _finite(row.get("probe_checksum", row.get("checksum")), minimum=1e-100) for row in gpus))
    check("all_five_actual_adapter_folds", isinstance(adapter_report, dict) and adapter_report.get("folds") == list(range(5))
        and adapter_report.get("molecules") == expected_molecules and adapter_report.get("cuda_used") is True
        and adapter_report.get("device") in {"cuda:0", "cuda:1"})
    valid_components = isinstance(components, list) and len(components) == 15
    by_identity = {}
    if isinstance(components, list):
        for row in components:
            key = (row.get("fold"), row.get("component"))
            if key in by_identity: valid_components = False
            by_identity[key] = row
    check("fifteen_unique_components", valid_components and set(by_identity) == {
        (fold, role) for fold in range(5) for role in ("spectrum", "molecular", "formula")})
    proofs = []
    for fold in range(5):
        for component in ("spectrum", "molecular", "formula"):
            row = by_identity.get((fold, component), {})
            kind = "formula" if component == "formula" else "retriever"
            calls = row.get("forward_calls")
            passed = (row.get("checkpoint_sha256") == expected_models[fold][kind]
                and type(row.get("parameter_count")) is int and row["parameter_count"] > 0
                and row.get("floating_parameter_dtypes") == ["torch.float32"]
                and row.get("tensor_devices") == [adapter_report.get("device")]
                and type(calls) is int and calls > 0
                and row.get("forward_calls_in_inference_mode") == calls
                and row.get("forward_calls_without_cuda_autocast") == calls)
            proofs.append(passed)
    check("ten_models_actual_bound_fp32_inference_forwards", all(proofs))
    return {"verified": all(checks.values()), "checks": checks, "blocked_reasons": reasons,
        "expected_nn_models": 5, "expected_formula_models": 5,
        "expected_components": 15, "predictor_device": adapter_report.get("device"),
        "probe_device_allocation_is_not_distributed_model_execution_claim": True}


def verify_diagnostic(report, scores, sourcecommitments):
    """Validate downloaded real eight-query artifacts; never create a fake proof.

    Pass artifact paths in actual use so the score-file byte SHA is checked.
    Source commitments come from the controller's independent native source read
    and its exact prepared eight-by-25 candidate list, not from this report.
    """
    checks, reasons = {}, []
    def check(name, value):
        checks[name] = bool(value)
        if not value: reasons.append(name)
    try:
        actual, report_sha, report_bytes = _artifact(report)
        rows, scores_sha, scores_bytes = _artifact(scores)
        check("actual_diagnostic_completed", actual.get("format") == "stage6b-stage5-topk-gpu-diagnostic-v1"
            and actual.get("status") == "ACTUAL_GPU_DIAGNOSTIC_COMPLETED"
            and actual.get("molecules") == 8 and actual.get("candidates_per_molecule") == 25)
        check("actual_output_artifact_byte_sha", report_bytes and scores_bytes and actual.get("scores_sha256") == scores_sha)
        expected = sourcecommitments
        bindings = (("adapter_source_sha256", "expected_adapter_source_sha256"),
            ("bundle_manifest_sha256", "expected_manifest_sha256"),
            ("public_test_sha256", "expected_public_test_sha256"),
            ("baseline_submission_sha256", "expected_baseline_submission_sha256"))
        check("expected_source_manifest_input_bindings", all(HEX.fullmatch(expected.get(target, ""))
            and actual.get(field) == expected[target] for field, target in bindings))
        check("native_kernel_source_independently_matched", HEX.fullmatch(expected.get("expected_kernel_code_sha256", ""))
            and expected.get("expected_kernel_code_sha256") == expected.get("actual_kernel_code_sha256"))
        requests = expected.get("candidate_requests", [])
        request_map = {row["molecule_id"]: row for row in requests} if isinstance(requests, list) else {}
        aligned = isinstance(rows, list) and len(rows) == 8 and len(request_map) == 8
        seen = set(); neural = formula = 0
        if isinstance(rows, list):
            for row in rows:
                mid = row.get("molecule_id"); original = request_map.get(mid, {})
                candidates = original.get("candidates", [])
                if mid in seen or len(candidates) != 25:
                    aligned = False
                seen.add(mid)
                if row.get("candidate_ids") != [c["candidate_id"] for c in candidates] or row.get("smiles") != [c["smiles"] for c in candidates]:
                    aligned = False
                fields = ("spec_available", "formula_available", "cosine_mean", "formula_logit_mean", "z_ours_spec", "z_ours_formula")
                if any(not isinstance(row.get(name), list) or len(row[name]) != 25 for name in fields):
                    aligned = False; continue
                if not all(row["spec_available"]) or not all(type(v) is bool for name in ("spec_available", "formula_available") for v in row[name]):
                    aligned = False
                if not all(_finite(abs(value)) for name in ("z_ours_spec", "z_ours_formula") for value in row[name]):
                    aligned = False
                for i in range(25):
                    if row["spec_available"][i]:
                        neural += 1
                        if not _finite(abs(row["cosine_mean"][i])): aligned = False
                    if row["formula_available"][i]:
                        formula += 1
                        if not _finite(abs(row["formula_logit_mean"][i])): aligned = False
        check("finite_aligned_actual_eight_by_twentyfive_scores", aligned and seen == set(request_map)
            and neural == actual.get("actual_neural_candidate_scores") == 200
            and formula == actual.get("actual_formula_candidate_scores"))
        models = model_bindings(expected["bundle_manifest_path"], expected["expected_manifest_sha256"])
        gpu = verify_gpu_execution(actual.get("gpus"), actual.get("actual_gpu_forward_audit"),
            actual.get("adapter_report", {}), expected_models=models, expected_molecules=8)
        check("actual_t4x2_and_ten_models", gpu["verified"])
        check("actual_diagnostic_memory_and_time", _finite(actual.get("scoring_elapsed_seconds"), minimum=1e-100)
            and _finite(actual.get("whole_notebook_elapsed_seconds"), minimum=1e-100)
            and actual["whole_notebook_elapsed_seconds"] <= 3600
            and type(actual.get("peak_cuda_allocated_bytes_device1")) is int
            and 0 < actual["peak_cuda_allocated_bytes_device1"] < 14 * GIB
            and type(actual.get("process_peak_rss_bytes")) is int and 0 < actual["process_peak_rss_bytes"] < 26 * GIB)
        check("system_cuda_torch_not_replaced", bool(actual.get("cuda_version"))
            and isinstance(actual.get("system_torch_path"), str)
            and not actual["system_torch_path"].startswith(("/kaggle/temp/", "/kaggle/working/")))
        check("diagnostic_did_not_create_or_modify_submission", actual.get("baseline_rankings_modified") is False
            and actual.get("submission_csv_created") is False and actual.get("CV_or_leaderboard_gain_claimed") is False
            and actual.get("truth_columns_read_into_query_features") is False
            and actual.get("full400_runtime_measured") is False
            and actual.get("adapter_report", {}).get("catalogue_or_embedding_index_opened") is False)
    except (KeyError, TypeError, ValueError, OSError, AttributeError) as error:
        check("complete_actual_diagnostic_evidence", False)
        report_sha = locals().get("report_sha"); scores_sha = locals().get("scores_sha")
        gpu = locals().get("gpu", {"verified": False})
        reasons.append("evidence_error_" + type(error).__name__)
    passed = bool(checks) and all(checks.values())
    return {"status": "ACTUAL_GPU_DIAGNOSTIC_VERIFIED" if passed else "BLOCKED_GPU_DIAGNOSTIC_VERIFICATION",
        "molecules": 8 if passed else None, "actual_candidate_scores": 200 if passed else None,
        "actual_t4x2_verified": bool(passed and gpu.get("verified")),
        "all_five_nn_and_five_formula_models_executed": bool(passed and gpu.get("verified")),
        "finite_aligned_scores_verified": checks.get("finite_aligned_actual_eight_by_twentyfive_scores", False),
        "actual_memory_and_timing_checks_passed": checks.get("actual_diagnostic_memory_and_time", False),
        "source_code_and_manifest_bound": checks.get("expected_source_manifest_input_bindings", False)
            and checks.get("native_kernel_source_independently_matched", False),
        "np250_cv_success_claimed": False, "checks": checks, "blocked_reasons": reasons,
        "actual_report_sha256": report_sha, "actual_scores_sha256": scores_sha,
        "adapter_source_sha256": locals().get("actual", {}).get("adapter_source_sha256"),
        "bundle_manifest_sha256": locals().get("actual", {}).get("bundle_manifest_sha256"),
        "actual_kernel_code_sha256": sourcecommitments.get("actual_kernel_code_sha256"),
        "full400_timing_or_gain_measured_by_diagnostic": False}


def _c2_records(audit):
    selected = audit.get("selected")
    if not isinstance(selected, list) or len(selected) > 15:
        raise ProductionValidationError("actual_C2_selected_list_or_cap15_missing")
    result = {}
    for row in selected:
        if not isinstance(row, dict) or not all(isinstance(row.get(k), str) and row[k] for k in ("mid", "lead", "challenger")):
            raise ProductionValidationError("actual_C2_selected_trace_missing")
        if row["mid"] in result or row["lead"] == row["challenger"]:
            raise ProductionValidationError("actual_C2_selected_trace_conflict")
        result[row["mid"]] = row
    return result


def same_run_differences(baseline, proposed, baseline_keys, proposed_keys, *, counterfactual):
    """Purely measured changes; no truth, accuracy claim, or target fraction."""
    ids = set(baseline)
    if not ids or set(proposed) != ids or set(counterfactual.get("baseline", {})) != ids:
        raise ProductionValidationError("same_run_counterfactual_population_mismatch")
    candidate = counterfactual.get("fusion_with_veto", {})
    if counterfactual["baseline"] != baseline or candidate != proposed:
        raise ProductionValidationError("same_run_counterfactual_CSV_lists_differ")
    audit = counterfactual.get("audit", {})
    if audit.get("actual_baseline_reproduced") is not True:
        raise ProductionValidationError("actual_same_run_pure_baseline_parity_missing")
    old_c2 = _c2_records(audit.get("baseline_c2", {}))
    new_c2 = _c2_records(audit.get("guarded_c2", {}))
    any_order = rank1 = changed_sets = raw_order = multiset_failures = formula_failures = trace_failures = 0
    changed_rank1_ids = set()
    for mid in ids:
        old, new = baseline[mid], proposed[mid]
        old_keys, new_keys = baseline_keys[mid], proposed_keys[mid]
        raw_order += old != new
        any_order += old_keys != new_keys
        changed_sets += set(old_keys) != set(new_keys)
        multiset_failures += Counter(old) != Counter(new)
        formula_failures += len(old) != len(new) or any(_literal_formula(a) != _literal_formula(b) for a, b in zip(old, new))
        if old_keys[0] != new_keys[0]:
            rank1 += 1; changed_rank1_ids.add(mid)
            a, b = old_c2.get(mid), new_c2.get(mid)
            lead = (a or b or {}).get("lead")
            old_expected = a["challenger"] if a else lead
            new_expected = b["challenger"] if b else lead
            if not lead or (a and b and a["lead"] != b["lead"]) or old[0] != old_expected or new[0] != new_expected:
                trace_failures += 1
    for row in [*old_c2.values(), *new_c2.values()]:
        mid, lead, challenger = row["mid"], row["lead"], row["challenger"]
        if (mid not in ids or lead not in baseline[mid] or challenger not in baseline[mid]
            or not official_identity(lead) or official_identity(lead) == official_identity(challenger)
            or _literal_formula(lead) != _literal_formula(challenger)):
            trace_failures += 1
    checks = {"matched_same_run_baseline_lists": True, "nonzero_effective_ranking_change": any_order > 0,
        "candidate_sets_preserved": changed_sets == 0, "per_query_raw_multisets_preserved": multiset_failures == 0,
        "same_formula_rank_slots_preserved": formula_failures == 0,
        "all_rank1_changes_have_actual_C2_trace": trace_failures == 0 and changed_rank1_ids <= set(old_c2) | set(new_c2),
        "baseline_and_proposed_C2_each_cap15": len(old_c2) <= 15 and len(new_c2) <= 15}
    n = len(ids)
    return {"verified": all(checks.values()),
        "invariants_verified": all(value for name, value in checks.items() if name != "nonzero_effective_ranking_change"), "checks": checks,
        "blocked_reasons": [name for name, value in checks.items() if not value], "molecules": n,
        "any_order_changed_molecules": any_order, "any_order_change_fraction": any_order / n,
        "raw_serialized_order_changed_molecules": raw_order,
        "rank1_changed_molecules": rank1, "rank1_change_fraction": rank1 / n,
        "candidate_set_changed_molecules": changed_sets, "candidate_set_change_fraction": changed_sets / n,
        "multiset_violation_molecules": multiset_failures, "same_formula_slot_violation_molecules": formula_failures,
        "unexplained_rank1_changes_or_C2_trace_violations": trace_failures,
        "baseline_C2_selected": len(old_c2), "proposed_C2_selected": len(new_c2),
        "C2_trace_union_molecules": len(set(old_c2) | set(new_c2)),
        "high_tail_change_warning_only": any_order / n > .12,
        "rank1_change_above_single_arm_cap_explained_by_two_selected_sets": rank1 > 15 and trace_failures == 0,
        "change_fraction_target_forced": False, "accuracy_or_improvement_claimed_without_truth": False,
        "comparison_reference": "actual complete same-run baseline and pure counterfactual replay; no old 12/388 snapshot"}


def assess_resource_metrics(metrics):
    """Assess measured bounds and disclose sampling; never invent a hard peak."""
    checks, reasons = {}, []
    def check(name, value):
        checks[name] = bool(value)
        if not value: reasons.append(name)
    elapsed = metrics.get("elapsed_run_seconds")
    interval = metrics.get("interval_seconds")
    check("actual_whole_run_within_31500_seconds", _finite(elapsed, minimum=1e-100)
        and elapsed <= PRODUCTION_MAX_RUNTIME_SECONDS)
    start, finish = metrics.get("run_started_monotonic"), metrics.get("sampling_finished_monotonic")
    check("wall_measurement_matches_actual_clock_window", _finite(start) and _finite(finish)
        and finish > start and _finite(elapsed) and abs((finish - start) - elapsed) < .25)
    check("whole_device_sample_scope_disclosed", metrics.get("gpu_memory_scope") == "whole_device_all_processes"
        and metrics.get("sampled_not_continuous_peak") is True
        and metrics.get("continuous_hard_device_peak_verified") is False)
    valid_interval = _finite(interval, minimum=.1) and interval <= 5
    max_gap = max(10., 3 * interval) if valid_interval else 0
    check("sampler_covered_entire_run_window", valid_interval
        and metrics.get("monitor_thread_stopped") is True
        and type(metrics.get("successful_gpu_samples")) is int and metrics["successful_gpu_samples"] >= 2
        and metrics.get("failed_gpu_samples") == 0
        and metrics.get("sample_count") == metrics["successful_gpu_samples"]
        and _finite(metrics.get("coverage_start_gap_seconds")) and metrics["coverage_start_gap_seconds"] <= max_gap
        and _finite(metrics.get("first_sample_monotonic")) and _finite(start)
        and 0 <= metrics["first_sample_monotonic"] - start <= max_gap
        and _finite(metrics.get("last_sample_to_finish_gap_seconds")) and metrics["last_sample_to_finish_gap_seconds"] <= max_gap
        and _finite(metrics.get("maximum_observed_sample_gap_seconds")) and metrics["maximum_observed_sample_gap_seconds"] <= max_gap)
    gpus = metrics.get("gpus", [])
    check("both_device_sampled_used_peaks_below_14_GiB", isinstance(gpus, list) and len(gpus) == 2
        and {row.get("index") for row in gpus} == {0, 1} and all(
        "T4" in str(row.get("name", "")) and type(row.get("sample_count")) is int and row["sample_count"] >= 2
        and row["sample_count"] == metrics.get("successful_gpu_samples")
        and type(row.get("sampled_peak_used_bytes")) is int and row["sampled_peak_used_bytes"] > 0
        and type(row.get("observation_resolution_bytes")) is int and row["observation_resolution_bytes"] >= 1
        and row["sampled_peak_used_bytes"] < 14 * GIB
        for row in gpus))
    memory = metrics.get("memory", {})
    check("actual_main_process_RSS_below_26_GiB", type(memory.get("self_ru_maxrss_bytes")) is int
        and 0 < memory["self_ru_maxrss_bytes"] < 26 * GIB)
    check("child_memory_coverage_has_real_cgroup_upper_bound", memory.get("cgroup_peak_available") is True
        and isinstance(memory.get("cgroup_source"), str) and bool(memory["cgroup_source"])
        and type(memory.get("cgroup_peak_bytes")) is int and 0 < memory["cgroup_peak_bytes"] < 26 * GIB
        and memory.get("cgroup_peak_is_rss") is False
        and memory.get("main_and_child_rss_added_as_total") is False)
    observed_violation = ((_finite(elapsed) and elapsed > PRODUCTION_MAX_RUNTIME_SECONDS)
        or (type(memory.get("self_ru_maxrss_bytes")) is int and memory["self_ru_maxrss_bytes"] >= 26 * GIB)
        or any(type(row.get("sampled_peak_used_bytes")) is int and row["sampled_peak_used_bytes"] >= 14 * GIB
            for row in gpus if isinstance(row, dict)))
    return {"verified": all(checks.values()), "checks": checks, "blocked_reasons": reasons,
        "goal_status": "OBSERVED_RESOURCE_GOAL_EXCEEDED" if observed_violation else
            "OBSERVED_RESOURCE_GOALS_MET" if all(checks.values()) else "RESOURCE_GOAL_UNKNOWN",
        "whole_run_elapsed_seconds": elapsed, "interval_seconds": interval,
        "sampler_successful_samples": metrics.get("successful_gpu_samples"),
        "sampler_failed_samples": metrics.get("failed_gpu_samples"),
        "device_sampled_peak_used_bytes": {str(row.get("index")): row.get("sampled_peak_used_bytes") for row in gpus if isinstance(row, dict)},
        "main_process_peak_rss_bytes": memory.get("self_ru_maxrss_bytes"),
        "cgroup_peak_bytes_including_page_cache": memory.get("cgroup_peak_bytes"),
        "memory_evidence_scope": "actual main RSS plus conservative cgroup whole-container memory upper bound including page cache",
        "vram_evidence_scope": "actual whole-device all-process samples, not a continuous mathematical hard maximum",
        "cgroup_above_26_GiB_does_not_prove_RSS_violation": True,
        "continuous_device_peak_below_limit_proven": False}


def validate_production_run(current_test_path, prediction_csv, baseline_csv, run_evidence, *,
        bundle_manifest_path, expected_manifest_sha256=FORMAL_MANIFEST_SHA256,
        effective_test_path=None, require_full400=True):
    """Return a PASS only for actual complete files, models, changes and bounds.

    Runtime resource evidence may be a final report or a callable such as
    ``monitor.stop``. The callable is invoked after all chemistry/CSV checks so
    the measurement includes output validation rather than stopping early.
    ``counterfactual`` and ``baseline_cache`` are actual saved JSON artifacts or
    their concrete in-process objects, not arbitrary success booleans.
    """
    checks, reasons, format_report, baseline_report, differences, gpu, resources = {}, [], None, None, None, None, None
    commitments = {}
    def check(name, value):
        checks[name] = bool(value)
        if not value: reasons.append(name)
    try:
        ids, spectra = current_test_ids(current_test_path)
        source_sha = sha_file(current_test_path)
        effective_test_path = current_test_path if effective_test_path is None else effective_test_path
        effective_ids, effective_spectra = current_test_ids(effective_test_path)
        effective_sha = sha_file(effective_test_path)
        proposed, proposed_keys, format_report = _validated_csv(prediction_csv, ids)
        baseline, baseline_keys, baseline_report = _validated_csv(baseline_csv, ids)
        check("all_ten_actual_submission_assertions", format_report["all_passed"] and format_report["assertions_count"] == 10)
        check("complete_current_input_scope", set(ids) == set(effective_ids))
        check("actual_400_molecule_benchmark", not require_full400 or len(ids) == 400)
        run_id = run_evidence.get("run_id")
        check("current_run_has_bound_identity", isinstance(run_id, str) and 8 <= len(run_id) <= 128)
        check("actual_method_matches_authorized_fixed_prior", run_evidence.get("fixed_policy") == {
            "ICE_present_weight": .08, "ICE_absent_weight": .15, "C2_veto_margin": 1.0, "C2_priority_weight": 0.0})
        check("source_and_effective_input_bytes_bound", run_evidence.get("source_test_sha256") == source_sha
            and run_evidence.get("effective_test_sha256") == effective_sha)
        check("actual_matched_baseline_and_submission_bytes_bound", run_evidence.get("baseline_csv_sha256") == baseline_report["submission_sha256"]
            and run_evidence.get("prediction_csv_sha256") == format_report["submission_sha256"])
        processed = run_evidence.get("processed_query_ids")
        check("all_actual_current_queries_processed", isinstance(processed, list) and len(processed) == len(ids)
            and len(set(processed)) == len(processed) and set(processed) == set(ids)
            and run_evidence.get("actual_inference_molecules") == len(ids)
            and run_evidence.get("public_commit_shortcut_used") is False
            and run_evidence.get("fallback_molecules") == 0)
        cache_value = run_evidence.get("baseline_cache_path", run_evidence.get("baseline_cache"))
        cache, cache_sha, cache_bytes = _artifact(cache_value)
        order = cache.get("query_order", [])
        pools = cache.get("scored_candidates", {})
        prelists, fc = cache.get("pre_e160_lists", {}), cache.get("fc_candidates", {})
        eligible = {mid for mid in ids if isinstance(prelists.get(mid), list) and len(prelists[mid]) >= 2}
        check("same_run_full_baseline_cache_not_twelve_query_placeholder", cache.get("run_id") == run_id
            and cache.get("source_test_sha256") == source_sha and cache.get("effective_test_sha256") == effective_sha
            and cache.get("baseline_e160_completed") is True and len(order) == len(ids) and len(set(order)) == len(order)
            and set(order) == set(ids) and isinstance(prelists, dict) and set(prelists) == set(ids)
            and isinstance(fc, dict) and set(fc) == set(ids)
            and all(isinstance(values, list) and bool(values) for values in [*prelists.values(), *fc.values()])
            and isinstance(pools, dict) and set(pools) == eligible
            and all(isinstance(values, list) and 1 <= len(values) <= 40 and all(isinstance(s, str) and s for s in values) for values in pools.values()))
        main_value = run_evidence.get("main_execution_receipt_path", run_evidence.get("main_execution_receipt"))
        main_receipt, main_sha, main_bytes = _artifact(main_value)
        check("actual_main_pipeline_processed_complete_current_input", main_receipt.get("is_full_run") is True
            and main_receipt.get("processed_molecules") == len(ids))
        if "processed_molecule_ids" in main_receipt:
            check("main_processed_IDs_match_current_input", isinstance(main_receipt["processed_molecule_ids"], list)
                and len(main_receipt["processed_molecule_ids"]) == len(ids)
                and set(main_receipt["processed_molecule_ids"]) == set(ids))
        experiment_value = run_evidence.get("counterfactual_path", run_evidence.get("counterfactual"))
        experiment, experiment_sha, experiment_bytes = _artifact(experiment_value)
        differences = same_run_differences(baseline, proposed, baseline_keys, proposed_keys, counterfactual=experiment)
        check("actual_same_run_invariant_preserving_changes", differences["invariants_verified"])
        check("nonzero_effective_ranking_change", differences["checks"]["nonzero_effective_ranking_change"])
        models = model_bindings(bundle_manifest_path, expected_manifest_sha256)
        gpu = verify_gpu_execution(run_evidence.get("gpus"), run_evidence.get("actual_gpu_forward_audit"),
            run_evidence.get("adapter_report", {}), expected_models=models, expected_molecules=len(eligible))
        check("actual_t4x2_five_nn_five_cf_execution", gpu["verified"])
        ensemble_value = run_evidence.get("ensemble_scores_path", run_evidence.get("ensemble_scores"))
        ensemble, ensemble_sha, ensemble_bytes = _artifact(ensemble_value)
        score_rows = ensemble.get("raw_outputs", [])
        score_ids = [row.get("molecule_id") for row in score_rows]
        check("actual_Stage5_score_rows_cover_exact_native_eligible_subset", bool(eligible)
            and len(score_ids) == len(set(score_ids)) == len(eligible) and set(score_ids) == eligible
            and run_evidence.get("stage5_actual_scored_molecules") == len(eligible)
            and all(isinstance(row.get("spec_available"), list) and any(row["spec_available"])
                and len(row["spec_available"]) == len(row.get("smiles", [])) for row in score_rows))
        runtime_value = run_evidence.get("runtime_metrics")
        try:
            runtime = runtime_value() if callable(runtime_value) else runtime_value
        except Exception as resource_error:
            runtime = {"measurement_error_class": type(resource_error).__name__}
        if not isinstance(runtime, dict): runtime = {}
        resources = assess_resource_metrics(runtime)
        check("actual_whole_run_time_and_observed_resource_bounds", resources["verified"])
        commitments = {"source_test_sha256": source_sha, "effective_test_sha256": effective_sha,
            "baseline_csv_sha256": baseline_report["submission_sha256"], "prediction_csv_sha256": format_report["submission_sha256"],
            "baseline_cache_sha256": cache_sha, "baseline_cache_hash_is_actual_file_bytes": cache_bytes,
            "counterfactual_sha256": experiment_sha, "counterfactual_hash_is_actual_file_bytes": experiment_bytes,
            "main_execution_receipt_sha256": main_sha, "main_execution_receipt_hash_is_actual_file_bytes": main_bytes,
            "actual_ensemble_scores_sha256": ensemble_sha, "ensemble_scores_hash_is_actual_file_bytes": ensemble_bytes,
            "formal_manifest_sha256": expected_manifest_sha256,
            "run_id_commitment": hashlib.sha256(run_id.encode()).hexdigest() if isinstance(run_id, str) else None}
    except (ProductionValidationError, KeyError, TypeError, ValueError, OSError, AttributeError) as error:
        check("complete_actual_production_evidence", False)
        reasons.append(error.assertion if isinstance(error, ProductionValidationError) else "evidence_error_" + type(error).__name__)
    release_only = {"actual_400_molecule_benchmark", "nonzero_effective_ranking_change",
                    "actual_whole_run_time_and_observed_resource_bounds"}
    technical = bool(checks) and all(value for name, value in checks.items() if name not in release_only)
    passed = technical and all(checks.values())
    if not technical:
        submission_status = "TECHNICAL_EXECUTION_ERROR"
    elif not checks.get("nonzero_effective_ranking_change"):
        submission_status = "NO_OBSERVED_ORDER_DIFFERENCE"
    elif not checks.get("actual_400_molecule_benchmark"):
        submission_status = "ACTUAL_CURRENT_INPUT_COUNT_IS_NOT_400"
    elif resources and _finite(resources.get("whole_run_elapsed_seconds")) and resources["whole_run_elapsed_seconds"] > PRODUCTION_MAX_RUNTIME_SECONDS:
        submission_status = "FULL400_TIME_LIMIT_EXCEEDED"
    elif not checks.get("actual_whole_run_time_and_observed_resource_bounds"):
        submission_status = resources.get("goal_status", "RESOURCE_GOAL_UNKNOWN") if resources else "RESOURCE_GOAL_UNKNOWN"
    else:
        submission_status = "READY_FOR_AUTHORIZED_SUBMISSION"
    return {"format": "casmi26-stage6b-fixedprior-production-validation-v1",
        "status": "PRODUCTION_RUN_VALIDATED" if passed else "PRODUCTION_COMPUTATION_COMPLETE_SUBMISSION_NOT_READY"
            if technical else "BLOCKED_PRODUCTION_RUN_VALIDATION",
        "technical_execution_passed": technical, "computation_status": "COMPLETE" if technical else "ERROR",
        "submission_ready": passed, "submission_status": submission_status,
        "all_passed": passed, "checks": checks, "blocked_reasons": reasons,
        "technical_blocked_reasons": [name for name, value in checks.items() if not value and name not in release_only],
        "submission_policy_blocked_reasons": [name for name, value in checks.items() if not value and name in release_only],
        "submission_validation": format_report, "matched_baseline_format_validation": baseline_report,
        "same_run_differences": differences, "actual_gpu_validation": gpu, "resource_validation": resources,
        "actual_current_molecules": len(ids) if "ids" in locals() else None,
        "actual_stage5_scored_molecules": len(eligible) if "eligible" in locals() else None,
        "actual_current_spectra": spectra if "spectra" in locals() else None,
        "effective_spectra": effective_spectra if "effective_spectra" in locals() else None,
        "actual_full400_current_input_run": bool(technical and len(ids) == 400),
        "current_input_is_public_placeholder": (source_sha == PUBLIC_TEST_SHA256 if "source_sha" in locals() else None),
        "method": {"name": "fixed-prior candidate-only Stage5 five-fold NN/CF heterogeneous fusion and C2 veto",
            "current_round_np250_tuning_or_validation_executed": False,
            "scope": "full current input through baseline; five-fold Stage5 late scoring on the actual native E160 eligible subset",
            "authorized_fixed_policy": {"ICE_present_weight": .08, "ICE_absent_weight": .15,
                "C2_veto_margin": 1.0, "C2_priority_weight": 0.0},
            "actual_runtime_fixed_policy": {key: run_evidence.get("fixed_policy", {}).get(key)
                for key in ("ICE_present_weight", "ICE_absent_weight", "C2_veto_margin", "C2_priority_weight")}
                if isinstance(run_evidence, dict) and isinstance(run_evidence.get("fixed_policy"), dict) else None,
            "GL_only_branch_has_ICE_absent_weight": True,
            "upstream_checkpoint_exposure": "known X1Full all-competition-train exposure plus unknown exposure of other checkpoints/rankers",
            "unbiased_or_strict_nested_validation_claimed": False,
            "accuracy_or_leaderboard_improvement_claimed_without_actual_score": False},
        "artifact_commitments": commitments, "query_or_structure_identifiers_published": False,
        "comparison_uses_current_same_run_full_baseline": bool(checks.get("same_run_full_baseline_cache_not_twelve_query_placeholder")
            and differences is not None and differences["checks"].get("matched_same_run_baseline_lists")),
        "competition_submission_performed_by_validator": False}
