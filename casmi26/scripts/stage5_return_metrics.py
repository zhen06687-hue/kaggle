"""Read-only control-side checks of returned Stage5 metrics and anonymous OOF.

No credentials, HMAC key, source imports, model loading, fitting, networking or
remote operations occur on import. Reference-cohort derivation explicitly loads
one SHA-pinned, standard-library-only audit module when requested.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re

METHODS = ("stage2_only", "cosine_only", "fingerprint_only", "forward_only", "pubchem_prior_only",
    "fixed_prior", "fixed_prior_lib_guard", "lgbm_without_guard", "lgbm_lib_guard",
    "catboost_without_guard", "catboost_lib_guard", "lgbm_catboost_mean_lib_guard",
    "lgbm_without_forward", "lgbm_without_pubchem")
CHANNELS = METHODS[:5]
VIEWS = ("NP_CLASS_1", "NP_CLASS_2", "NP_CLASS_3")
ALL_VIEWS = ("EXPANDED", *VIEWS)
WEIGHTS = dict(zip(VIEWS, (.17, .50, .33)))
FIELDS = ("query_id_hash", "fold", "view", "method", "rank", "rr", "np_eligible",
    "candidate_count", "truth_in_shortlist", "guard_applied", "forward_candidates", "pmid_candidates")
BRIDGE_FIELDS = {"query_id_hash", "truth_key", "fold"}
HEX = re.compile(r"[a-f0-9]{64}")
IK14 = re.compile(r"[A-Z]{14}")
CAVEAT = ("For each reporting fold, ranker-training features use only that fold's frozen "
    "base models and outer-training molecules. Those molecules may have trained "
    "the base models; the resulting in-sample/held-out feature distribution shift "
    "is not removed. This is not nested stacking or a verified unbiased estimate.")
SHIFT = "single-fold OOF tree training versus five-fold NN ensemble production"
COMPARISON = "same generated top-K shortlist; module-removal refits do not regenerate candidate pools"
ORIGIN = "user_hypothesis_not_verified_hidden_distribution"
SOURCE_SHA256 = {
    "src/evaluation/stage5_cv.py": "bde418bbfabb995b8dc3ebe6c73c4edef76d27f726687e25cffa9083afdd65c3",
    "src/evaluation/stage5_reference_cohort_audit.py": "378727c934bf64d7323e6f45e8a586f2f5dff66eaa3a36145eafe6db7ba0a9d9",
    "src/evaluation/stage4_np_views.py": "1b6c2cf30d3ca0e9a31025782ad2052b5a5747342a4af86cce3de725b38ff9da",
    "src/reranker/stage5_ranker.py": "8d0153300d291873f0cb956b21198b90e98603163c5306c494d3fb1224bc0ee0",
    "src/pipeline/stage5_features.py": "41ec1fa96c37f3075c5731e330ae0eccfde52f6bf000506e005e4dc936e12183"}
FEATURES = ("stage2_best_entropy_sim", "stage2_nl_entropy_sim", "stage2_best_sqrt_cosine", "stage2_raw_score",
    "stage2_top1_margin", "stage2_candidate_gap_from_top1", "stage2_max_query_score", "stage2_mean_query_score",
    "stage2_top3_query_score", "stage2_instrument_match", "stage2_adduct_match", "stage2_energy_match",
    "stage2_matched_peaks", "stage2_matched_peaks_available", "stage2_same_mode_best_entropy", "stage2_cross_mode_best_entropy",
    "stage2_mode_evidence_available", "stage2_evidence_present", "stage2_parent_similarity", "cosine", "cosine_z",
    "cosine_gap_from_best", "fp_logodds", "fp_loglikelihood", "fp_soft_tanimoto", "fp_soft_cosine", "fp_channels_available",
    "formula_probability", "formula_rank", "formula_rank_available", "formula_log_probability", "np_likeness",
    "in_coconut", "in_lotus", "in_npatlas", "in_hmdb", "in_chebi", "in_pubchem", "in_natural_product_source",
    "virtual_np_candidate", "virtual_route_prior", "analog_candidate", "metfrag_weighted_explained_intensity",
    "metfrag_top15_explained_fraction", "metfrag_neutral_loss_score", "metfrag_precursor_ppm_log_likelihood",
    "metfrag_precursor_ppm_mean", "metfrag_fragment_count", "metfrag_truncated", "metfrag_supported_spectra",
    "metfrag_ppm_available", "metfrag_features_available", "metfrag_fragmentation_supported", "precursor_signed_ppm",
    "precursor_abs_ppm", "precursor_ppm_gaussian_loglikelihood", "precursor_ppm_features_available", "test_network_score",
    "test_network_features_available", "query_spectrum_count", "query_tims_fraction", "query_positive_fraction",
    "query_negative_fraction", "candidate_exact_mass", "mass_abs_error_ppm", "candidate_in_catalog", "external_source_count",
    "pubchem_pmid_log1p", "pubchem_pmid_available", "iceberg_entropy", "iceberg_cosine", "iceberg_available",
    "glacier_entropy", "glacier_cosine", "glacier_available", "z_iceberg", "z_glacier", "z_forward_mean", "forward_any_available")


class Rejected(ValueError):
    pass


def need(value, reason):
    if not value:
        raise Rejected(reason)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def regular(path, limit=32 * 1024 * 1024):
    path = Path(path)
    need(path.is_file() and not path.is_symlink() and not any(p.is_symlink() for p in path.parents)
        and path.stat().st_size <= limit, "bounded_regular_local_input_required")
    return path


def document(value):
    if isinstance(value, dict):
        return value
    def pairs(items):
        result = {}
        for key, item in items:
            need(key not in result, "duplicate_json_key")
            result[key] = item
        return result
    def constant(value):
        raise Rejected("nonfinite_json_token")
    return json.loads(regular(value).read_text(), object_pairs_hook=pairs, parse_constant=constant)


def evidence(path):
    path = regular(path)
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": sha(path)}


def integer(value, name):
    need(isinstance(value, str) and re.fullmatch(r"0|[1-9][0-9]*", value) is not None,
        "invalid_csv_integer_" + name)
    return int(value)


def boolean(value, name):
    need(value in ("True", "False"), "invalid_csv_boolean_" + name)
    return value == "True"


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


class ParsedOOF(tuple):
    """Typed public rows plus immutable-input receipt; no literal truth keys."""
    def __new__(cls, rows, path, input_sha, population):
        result = tuple.__new__(cls, rows)
        result.path = str(path)
        result.sha256 = input_sha
        result.population = population
        return result


def _population(rows):
    queries, shared, identities, methods = {}, {}, set(), {}
    aligned_fields = ("fold", "np_eligible", "candidate_count", "truth_in_shortlist", "forward_candidates", "pmid_candidates")
    for row in rows:
        need(set(row) == set(FIELDS), "parsed_oof_fields_must_be_exact")
        key, fold, view, method = (row[k] for k in ("query_id_hash", "fold", "view", "method"))
        need(isinstance(key, str) and HEX.fullmatch(key) and type(fold) is int and fold in range(5)
            and view in ALL_VIEWS and method in METHODS, "invalid_hash_fold_view_method")
        need(type(row["np_eligible"]) is bool and type(row["truth_in_shortlist"]) is bool
            and type(row["guard_applied"]) is bool, "typed_oof_flags_required")
        need(view == "EXPANDED" or row["np_eligible"], "non_np_counterfactual_row")
        count = row["candidate_count"]
        need(type(count) is int and count >= 0 and (count > 0 or not row["truth_in_shortlist"])
            and all(type(row[k]) is int and 0 <= row[k] <= count for k in ("forward_candidates", "pmid_candidates")),
            "candidate_coverage_inconsistent")
        rank, rr = row["rank"], row["rr"]
        need(rank is None or type(rank) is int and 1 <= rank <= 25, "rank_must_be_1_to_25_or_miss")
        need(finite(rr) and rr == (0. if rank is None else 1. / rank), "rr_must_exactly_match_rank_or_zero")
        need(rank is None or row["truth_in_shortlist"] and rank <= count, "missing_truth_or_empty_pool_cannot_hit")
        need(not row["guard_applied"] or count > 0 and ("lib_guard" in method
            or method in {"lgbm_without_forward", "lgbm_without_pubchem"}), "unguarded_method_guard_flag")
        need(not (method == "forward_only" and row["forward_candidates"] == 0 and rank is not None)
            and not (method == "pubchem_prior_only" and row["pmid_candidates"] == 0 and rank is not None),
            "unavailable_channel_cannot_hit")
        identity = (key, view, method)
        need(identity not in identities, "duplicate_hash_view_method")
        identities.add(identity)
        invariant = (fold, row["np_eligible"])
        need(key not in queries or queries[key] == invariant, "hash_fold_or_np_annotation_changed")
        queries[key] = invariant
        shared_identity = (key, view)
        aligned = tuple(row[k] for k in aligned_fields)
        need(shared_identity not in shared or shared[shared_identity] == aligned,
            "coverage_or_fold_changed_between_methods")
        shared[shared_identity] = aligned
        methods.setdefault(shared_identity, set()).add(method)
    need(len(rows) == 28000 and len(queries) == 1250 and len(shared) == 2000,
        "complete_28000_rows_1250_molecules_2000_query_views_required")
    np_ids = {key for key, (_, flag) in queries.items() if flag}
    need(len(np_ids) == 250 and all(values == set(METHODS) for values in methods.values()),
        "all_fourteen_methods_and_np250_required")
    need({key for key, view in shared if view == "EXPANDED"} == set(queries)
        and all({key for key, v in shared if v == view} == np_ids for view in VIEWS),
        "same_full_query_sets_required_in_all_views")
    for fold in range(5):
        need(sum(f == fold for f, _ in queries.values()) == 250
            and sum(queries[key][0] == fold for key in np_ids) == 50, "original_fivefold_250_50_denominators_required")
    return {"molecules": 1250, "natural_product_molecules": 250, "query_views": 2000,
        "rows": 28000, "methods": list(METHODS), "fold_molecules": dict.fromkeys(map(str, range(5)), 250),
        "fold_np_molecules": dict.fromkeys(map(str, range(5)), 50), "public_fields": list(FIELDS)}


def parse_oof(oof_path):
    path = regular(oof_path)
    before = sha(path)
    rows = []
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        need(reader.fieldnames == list(FIELDS), "anonymous_oof_exact_12_columns_required")
        for raw in reader:
            need(set(raw) == set(FIELDS) and all(isinstance(v, str) for v in raw.values()), "malformed_csv_row")
            row = dict(raw)
            for name in ("fold", "candidate_count", "forward_candidates", "pmid_candidates"):
                row[name] = integer(raw[name], name)
            for name in ("np_eligible", "truth_in_shortlist", "guard_applied"):
                row[name] = boolean(raw[name], name)
            row["rank"] = None if raw["rank"] == "" else integer(raw["rank"], "rank")
            try:
                row["rr"] = float(raw["rr"])
            except (ValueError, OverflowError):
                raise Rejected("invalid_reciprocal_rank") from None
            rows.append(row)
            need(len(rows) <= 28000, "unexpected_extra_oof_rows")
    population = _population(rows)
    need(sha(path) == before, "oof_changed_during_parse")
    return ParsedOOF(rows, path, before, population)


def _metrics(rows, expanded=False):
    rows = list(rows); n = len(rows)
    need(n > 0, "empty_denominator_is_not_zero_performance")
    result = {"molecules": n, "mrr_at_25": sum(r["rr"] for r in rows) / n,
        "recall_at_1": sum(r["rank"] == 1 for r in rows) / n,
        "recall_at_25": sum(r["rank"] is not None for r in rows) / n}
    if expanded:
        result.update(truth_in_shortlist=sum(r["truth_in_shortlist"] for r in rows) / n,
            empty_candidate_queries=sum(r["candidate_count"] == 0 for r in rows),
            guard_queries=sum(r["guard_applied"] for r in rows))
    return result


def aggregate(rows):
    """Frozen public metric definitions, with every missing-truth zero retained."""
    result = {}
    for method in METHODS:
        chosen = [r for r in rows if r["method"] == method]
        views = {}
        for view in VIEWS:
            selected = [r for r in chosen if r["view"] == view]
            views[view] = {**_metrics(selected), "by_fold": {str(f): _metrics(r for r in selected if r["fold"] == f)
                for f in range(5)}}
        np = {"protocol": "np250_global_three_counterfactual_masks_v1", "molecules": 250, "scored_query_views": 750,
            "development_subset": False, "reporting_folds": list(range(5)), "all_five_reporting_folds_scored": True,
            "weights": dict(WEIGHTS), "weights_origin": ORIGIN, "views": views,
            "truth_candidate_injection": False, "original_molecular_folds_preserved": True}
        for metric in ("mrr_at_25", "recall_at_1", "recall_at_25"):
            np["realistic_np_" + metric] = sum(WEIGHTS[v] * views[v][metric] for v in VIEWS)
        result[method] = {"expanded": _metrics((r for r in chosen if r["view"] == "EXPANDED"), True), "np": np}
    classes = {}
    for view in VIEWS:
        singles = {m: result[m]["np"]["views"][view]["mrr_at_25"] for m in CHANNELS}
        fused = result["lgbm_lib_guard"]["np"]["views"][view]["mrr_at_25"]
        classes[view] = {"lgbm_lib_guard_mrr": fused, "best_single_channel_mrr": max(singles.values()),
            "beats_all_single_channels": fused > max(singles.values()), "single_channels": singles}
    coverage_rows = [r for r in rows if r["method"] == "cosine_only"]
    return {"methods": result, "quality_targets": {"per_np_class": classes,
        "all_three_np_classes_beat_all_single_channels": all(c["beats_all_single_channels"] for c in classes.values()),
        "np2_cosine_over_020": result["cosine_only"]["np"]["views"]["NP_CLASS_2"]["mrr_at_25"] > .20,
        "np2_fingerprint_over_012": result["fingerprint_only"]["np"]["views"]["NP_CLASS_2"]["mrr_at_25"] > .12,
        "targets_are_not_guaranteed": True}, "weights_origin": ORIGIN,
        "measured_channel_coverage": {"query_views": len(coverage_rows),
            "query_views_with_any_forward_prediction": sum(r["forward_candidates"] > 0 for r in coverage_rows),
            "query_views_with_any_observed_pubchem_pmid": sum(r["pmid_candidates"] > 0 for r in coverage_rows)},
        "comparison_scope": COMPARISON}


def _equal(actual, expected, path="report"):
    if isinstance(expected, dict):
        need(isinstance(actual, dict) and set(actual) == set(expected), "report_schema_disagrees_" + path)
        for key in expected:
            _equal(actual[key], expected[key], path + "." + key)
    elif isinstance(expected, list):
        need(actual == expected, "report_list_disagrees_" + path)
    elif type(expected) is float:
        need(finite(actual) and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-14),
            "report_metric_disagrees_" + path)
    else:
        need(type(actual) is type(expected) and actual == expected, "report_value_disagrees_" + path)


def _top30(report):
    def checked(value):
        need(isinstance(value, list) and len(value) == 30, "actual_top30_feature_rows_required")
        names = []
        for row in value:
            need(isinstance(row, dict) and set(row) == {"feature", "gain", "split"}
                and row["feature"] in FEATURES and finite(row["gain"]) and row["gain"] >= 0
                and type(row["split"]) is int and row["split"] >= 0, "invalid_real_feature_gain_split")
            names.append(row["feature"])
        need(len(set(names)) == 30 and value == sorted(value, key=lambda r: (-r["gain"], -r["split"], r["feature"])),
            "top30_must_be_unique_sorted_gain_split")
        return {r["feature"]: r for r in value}
    global_rows = checked(report.get("top30_gain_split"))
    fold_rows = [checked(f["top30_gain_split"]) for f in report["folds"]]
    exact = True
    for name, row in global_rows.items():
        lower = sum(f[name]["gain"] for f in fold_rows if name in f)
        upper = lower + sum(min(item["gain"] for item in f.values()) for f in fold_rows if name not in f)
        need(lower <= row["gain"] + 1e-10 * max(1., abs(row["gain"]))
            and row["gain"] <= upper + 1e-10 * max(1., abs(upper)), "global_top30_gain_outside_fold_top30_bounds")
        need(row["split"] >= sum(f[name]["split"] for f in fold_rows if name in f), "global_top30_split_below_known_fold_contributions")
        if all(name in f for f in fold_rows):
            need(math.isclose(row["gain"], lower, rel_tol=1e-12, abs_tol=1e-10)
                and row["split"] == sum(f[name]["split"] for f in fold_rows), "fully_observed_top30_sum_disagrees")
        else:
            exact = False
    return {"per_fold_top30_shape_and_order_verified": True, "global_top30_gain_bounds_verified": True,
        "all_global_top30_features_present_in_every_fold_top30": exact,
        "full79_importance_rows_returned": False,
        "global_top30_full79_totals_independently_recomputed": exact,
        "limitation": "The report returns each fold's Top30, while global totals use all79. Missing per-fold feature contributions cannot be reconstructed or claimed verified from truncated lists.",
        "global_top30": report["top30_gain_split"]}


def _limits_and_folds(report):
    need(report.get("status") == "STAGE5_OUTER_FOLD_RANKERS_EVALUATED" and report.get("development") is False
        and report.get("full_five_fold_scored") is True and type(report.get("validation_molecules")) is int
        and report["validation_molecules"] == 1250 and type(report.get("natural_product_molecules")) is int
        and report["natural_product_molecules"] == 250 and report.get("production_rankers_fitted") is True,
        "actual_completed_formal_fivefold_report_required")
    for name in ("strict_nested", "unbiased_estimate_claimed", "five_fold_ensemble_used_in_cv", "truth_candidate_injection",
        "validation_labels_used_for_ranker_fit", "guard_thresholds_validation_tuned", "feature_receipts_verified_here"):
        need(report.get(name) is False, "scientific_limit_or_exclusion_flag_missing_" + name)
    need(report.get("caveat") == CAVEAT and report.get("production_rankers_feature_shift") == SHIFT
        and isinstance(report.get("external_pretrained_forward_identity_overlap"), str)
        and "do not establish exclusion" in report["external_pretrained_forward_identity_overlap"],
        "base_insample_production_shift_and_external_exposure_limits_required")
    folds = report.get("folds", [])
    need(len(folds) == 5 and {f.get("fold") for f in folds} == set(range(5)), "five_actual_fold_detail_reports_required")
    for item in folds:
        f, training = item["fold"], item.get("training", {})
        need(type(f) is int and item.get("validation_query_views") == 400
            and training.get("reporting_fold_labels_used") == 0
            and training.get("training_folds") == [i for i in range(5) if i != f]
            and training.get("truth_candidate_injection") is False
            and training.get("in_sample_base_features_possible") is True and training.get("caveat") == CAVEAT
            and isinstance(training.get("training_data_sha256"), str) and HEX.fullmatch(training["training_data_sha256"]),
            "outer_fold_training_scope_or_caveat_disagrees")
        need(type(training.get("training_queries")) is int and 0 < training["training_queries"] <= 1400
            and type(training.get("np_query_views")) is int and 0 <= training["np_query_views"] <= 600
            and type(training.get("non_np_query_views")) is int and 0 <= training["non_np_query_views"] <= 800
            and training["training_queries"] == training["np_query_views"] + training["non_np_query_views"]
            and training.get("np_view_group_weight") == 1. / 3.
            and finite(training.get("non_np_molecule_weight")) and 0 < training["non_np_molecule_weight"] <= .1,
            "outer_training_population_weights_inconsistent")
    return {name: report[name] for name in ("strict_nested", "unbiased_estimate_claimed", "caveat",
        "five_fold_ensemble_used_in_cv", "production_rankers_feature_shift", "external_pretrained_forward_identity_overlap",
        "validation_labels_used_for_ranker_fit", "guard_thresholds_validation_tuned", "feature_receipts_verified_here")}


def _bridge(value, parsed, report_sha=None):
    before = None if isinstance(value, dict) else sha(regular(value))
    bridge = document(value)
    required = {"format", "purpose", "anonymous_oof_sha256", "cv_report_sha256", "rows"}
    optional = {"cv_input_sha256", "ownfold_index_sha256", "created_at_utc", "source_module_sha256"}
    need(required <= set(bridge) <= required | optional
        and bridge.get("format") == "casmi26-stage5-private-hash-truth-bridge-v1"
        and bridge.get("purpose") == "post_evaluation_only_never_training_or_production_input"
        and bridge.get("anonymous_oof_sha256") == parsed.sha256
        and isinstance(bridge.get("cv_report_sha256"), str) and HEX.fullmatch(bridge["cv_report_sha256"])
        and (report_sha is None or bridge["cv_report_sha256"] == report_sha), "private_minimal_bridge_binding_required")
    values = bridge.get("rows", [])
    need(isinstance(values, list) and len(values) == 1250, "private_bridge_must_have_exactly1250_molecular_rows")
    mapping, keys = {}, set()
    public = {r["query_id_hash"]: r["fold"] for r in parsed}
    for row in values:
        need(isinstance(row, dict) and set(row) == BRIDGE_FIELDS
            and isinstance(row["query_id_hash"], str) and HEX.fullmatch(row["query_id_hash"])
            and isinstance(row["truth_key"], str) and IK14.fullmatch(row["truth_key"])
            and type(row["fold"]) is int and row["fold"] in range(5), "bridge_rows_must_be_minimal_hash_literal_truth_fold_only")
        hashed, key = row["query_id_hash"], row["truth_key"]
        need(hashed not in mapping and key not in keys and public.get(hashed) == row["fold"],
            "private_bridge_duplicate_or_fold_misalignment")
        mapping[hashed] = row; keys.add(key)
    need(set(mapping) == set(public), "private_bridge_and_oof_hash_population_must_match_exactly")
    need(before is None or sha(value) == before, "private_bridge_changed_during_validation")
    return bridge, mapping


def _alignment(value, *, bridge_path, parsed, report_sha):
    need(not isinstance(bridge_path, dict), "alignment_receipt_requires_actual_bridge_file_sha")
    before = None if isinstance(value, dict) else sha(regular(value))
    receipt = document(value)
    need(receipt.get("format") == "casmi26-stage5-hmac-bridge-alignment-receipt-v1"
        and receipt.get("status") == "ACTUAL_OOF_HMAC_ALIGNMENT_VERIFIED"
        and receipt.get("anonymous_oof_sha256") == parsed.sha256
        and receipt.get("cv_report_sha256") == report_sha
        and receipt.get("private_hash_join_sha256") == sha(regular(bridge_path))
        and type(receipt.get("verified_query_views")) is int and receipt["verified_query_views"] == 2000
        and type(receipt.get("verified_rows")) is int and receipt["verified_rows"] == 28000
        and type(receipt.get("verified_molecules")) is int and receipt["verified_molecules"] == 1250
        and receipt.get("methods") == list(METHODS)
        and receipt.get("original_query_ids_returned") is False and receipt.get("hmac_key_material_returned") is False
        and receipt.get("audited_original_hmac_alignment") is True
        and receipt.get("alignment_module_sha256") == SOURCE_SHA256["src/evaluation/stage5_reference_cohort_audit.py"]
        and all(isinstance(receipt.get(k), str) and HEX.fullmatch(receipt[k]) for k in ("cv_input_sha256", "ownfold_index_sha256")),
        "actual_remote_hmac_alignment_receipt_required")
    need(before is None or sha(value) == before, "alignment_receipt_changed_during_validation")
    return {"receipt": evidence(value) if not isinstance(value, dict) else {"document_sha256": hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()},
        "remote_hmac_alignment_receipt_bindings_verified": True, "hmac_recomputed_locally": False,
        "original_hmac_key_returned_or_read": False}


def _ablations(rows):
    indexed = {(r["query_id_hash"], r["view"], r["method"]): r for r in rows}
    result = {}
    for removed in ("lgbm_without_forward", "lgbm_without_pubchem"):
        by_view = {}
        for view in ALL_VIEWS:
            ids = sorted({r["query_id_hash"] for r in rows if r["view"] == view})
            differences = [indexed[(q, view, "lgbm_lib_guard")]["rr"] - indexed[(q, view, removed)]["rr"] for q in ids]
            by_view[view] = {"molecules": len(ids), "mean_paired_rr_delta_full_minus_removed": sum(differences) / len(ids),
                "improved": sum(v > 1e-14 for v in differences), "declined": sum(v < -1e-14 for v in differences),
                "tied": sum(abs(v) <= 1e-14 for v in differences)}
        result[removed] = {"views": by_view, "comparison_scope": COMPARISON,
            "user_weighted_np_mean_paired_rr_delta": sum(WEIGHTS[v] * by_view[v]["mean_paired_rr_delta_full_minus_removed"] for v in VIEWS),
            "weights_origin": ORIGIN}
    return result


def _coverage(rows):
    result = {}
    for method in METHODS:
        views = {}
        for view in ALL_VIEWS:
            chosen = [r for r in rows if r["method"] == method and r["view"] == view]
            n = len(chosen)
            views[view] = {"molecules": n,
                "truth_in_shortlist_molecules": sum(r["truth_in_shortlist"] for r in chosen),
                "missing_truth_molecules": sum(not r["truth_in_shortlist"] for r in chosen),
                "empty_candidate_molecules": sum(r["candidate_count"] == 0 for r in chosen),
                "forward_available_molecules": sum(r["forward_candidates"] > 0 for r in chosen),
                "pmid_available_molecules": sum(r["pmid_candidates"] > 0 for r in chosen),
                "guard_applied_molecules": sum(r["guard_applied"] for r in chosen),
                "candidate_count_total": sum(r["candidate_count"] for r in chosen)}
        result[method] = views
    return result


def validate_oof(oof_path, cv_report_path, cohort_alignment_receipt=None, private_hash_join=None):
    parsed = parse_oof(oof_path)
    report_path = regular(cv_report_path); report_sha = sha(report_path); report = document(report_path)
    need(report.get("anonymous_oof_sha256") == parsed.sha256, "oof_bytes_must_match_completed_report_sha")
    limitations = _limits_and_folds(report)
    measured = aggregate(parsed)
    for name, value in measured.items():
        _equal(report.get(name), value, name)
    importance = _top30(report)
    alignment = {"remote_hmac_alignment_receipt_bindings_verified": False, "hmac_recomputed_locally": False,
        "original_hmac_key_returned_or_read": False}
    bridge_sha = None if private_hash_join is None or isinstance(private_hash_join, dict) else sha(regular(private_hash_join))
    if private_hash_join is not None:
        _bridge(private_hash_join, parsed, report_sha)
    need(cohort_alignment_receipt is None or private_hash_join is not None,
        "alignment_receipt_needs_actual_minimal_bridge")
    if cohort_alignment_receipt is not None:
        alignment = _alignment(cohort_alignment_receipt, bridge_path=private_hash_join, parsed=parsed, report_sha=report_sha)
    need(sha(report_path) == report_sha and sha(oof_path) == parsed.sha256
        and (bridge_sha is None or sha(private_hash_join) == bridge_sha), "returned_metric_inputs_changed_during_validation")
    return {"format": "casmi26-stage5-returned-metrics-validation-v1", "status": "ACTUAL_PUBLIC_OOF_AGGREGATES_VERIFIED",
        "validated": True, "anonymous_oof": evidence(oof_path), "cv_report": evidence(cv_report_path),
        "population": parsed.population, **measured, "scientific_limitations": limitations,
        "all_missing_truth_and_empty_pool_rows_retained_as_zero": True,
        "anonymous_csv_contains_no_original_query_id_smiles_or_ground_truth_columns": True,
        "cohort_alignment": alignment, "top30_validation": importance, "paired_feature_removal_ablations": _ablations(parsed),
        "per_method_view_coverage": _coverage(parsed),
        "np_view_coverage_counts_recomputed_from_oof_not_in_original_cv_summary": True,
        "tree_model_bytes_loaded_or_fit_here": False, "source_definition_pins": dict(SOURCE_SHA256),
        "kaggle_score_or_hidden_inference_claimed": False}


def derive_reference_cohorts(join, parsedOOF, reference_audit, msg_tsv, author_labels, *,
                             project_root, include_expanded=False, cohort_alignment_receipt=None):
    need(isinstance(parsedOOF, ParsedOOF) and type(include_expanded) is bool, "actual_parsed_oof_and_explicit_population_required")
    fresh = parse_oof(parsedOOF.path)
    need(fresh.sha256 == parsedOOF.sha256 and fresh == parsedOOF, "actual_parsed_oof_file_or_typed_rows_changed")
    parsedOOF = fresh
    bridge_sha = None if isinstance(join, dict) else sha(regular(join))
    bridge, mapping = _bridge(join, parsedOOF)
    alignment = {"remote_hmac_alignment_receipt_bindings_verified": False, "hmac_recomputed_locally": False,
        "original_hmac_key_returned_or_read": False}
    if cohort_alignment_receipt is not None:
        alignment = _alignment(cohort_alignment_receipt, bridge_path=join, parsed=parsedOOF, report_sha=bridge["cv_report_sha256"])
    root = Path(project_root)
    need(root.is_dir() and not root.is_symlink() and not any(p.is_symlink() for p in root.parents), "explicit_regular_project_source_required")
    for relative, expected in SOURCE_SHA256.items():
        need(sha(regular(root / relative)) == expected, "frozen_audit_definition_sha_mismatch_" + relative)
    path = root / "src/evaluation/stage5_reference_cohort_audit.py"
    spec = importlib.util.spec_from_file_location("stage5_return_reference_audit_pinned", path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    reference_sets, reference_proof = module.load_reference_bundle(reference_audit, msg_tsv=msg_tsv, author_labels=author_labels)
    records, scored = {}, {}
    for row in parsedOOF:
        hashed, view, method = row["query_id_hash"], row["view"], row["method"]
        records[(hashed, view)] = {"query_id": hashed, "key": mapping[hashed]["truth_key"], "fold": row["fold"], "view": view,
            **{k: row[k] for k in ("np_eligible", "candidate_count", "truth_in_shortlist", "forward_candidates", "pmid_candidates")}}
        scored[(hashed, view, method)] = {"query_id": hashed, **{k: v for k, v in row.items() if k != "query_id_hash"}}
    cohorts, _, overlaps = module.summarize_cohorts(records, scored, reference_sets, include_expanded=include_expanded)
    need(sha(path) == SOURCE_SHA256["src/evaluation/stage5_reference_cohort_audit.py"]
        and sha(parsedOOF.path) == parsedOOF.sha256
        and (bridge_sha is None or sha(join) == bridge_sha), "cohort_inputs_or_pinned_source_changed")
    return {"format": "casmi26-stage5-control-returned-reference-cohorts-v1",
        "status": "ACTUAL_REFERENCE_COHORTS_DERIVED" if cohort_alignment_receipt is not None else "COHORTS_DERIVED_ALIGNMENT_UNVERIFIED",
        "validated": cohort_alignment_receipt is not None, "population": {"NP": 250, "EXPANDED": 1250 if include_expanded else None},
        "anonymous_oof_sha256": parsedOOF.sha256, "cv_report_sha256": bridge["cv_report_sha256"],
        "private_bridge": evidence(join) if not isinstance(join, dict) else {"unfiled_document": True},
        "cohort_alignment": alignment, "source_references": reference_proof, "cohorts": cohorts, "overlap_counts": overlaps,
        "small_sample_np_unseen_counts": {name: 250 - overlaps[name]["np"] for name in ("whole_msg15", "author_bundled_msg_labels_whole")},
        "literal_identity_join": "verified official IK14 string equality; hash substitutes only the private query ID",
        "reference_membership_is_exact_historical_checkpoint_exposure": False,
        "query_or_structure_identifiers_published": False, "cohort_flags_added_to_features_or_fit": False,
        "model_fit_or_inference_executed": False, "np_weights": dict(WEIGHTS), "weights_origin": ORIGIN,
        "small_sample_threshold": 50, "caveats": list(module.CAVEATS), "source_definition_pins": dict(SOURCE_SHA256)}
