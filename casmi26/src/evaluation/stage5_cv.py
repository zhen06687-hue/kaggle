"""Evaluate actual Stage5 candidate records without changing neural training.

Input contexts include outer-training and outer-validation molecules, all
scored by the same held-out-fold model. Full candidate-generation/module
ablation would require regenerating pools; the comparisons here explicitly
share the generated shortlist. Missing truth and empty pools remain zeros.
"""
from __future__ import annotations

import csv
import hashlib
import hmac
import json
from pathlib import Path
import secrets
import time

import numpy as np

from src.evaluation.stage4_np_views import VIEWS, summarize_np_views
from src.reranker.stage5_ranker import (IN_SAMPLE_CAVEAT, atomic_json, fit_outer_ranker,
    fit_production_ranker, ordered_indices, top_feature_importance, validate_context, validate_query)

METHODS = ("stage2_only", "cosine_only", "fingerprint_only", "forward_only", "pubchem_prior_only",
    "fixed_prior", "fixed_prior_lib_guard", "lgbm_without_guard", "lgbm_lib_guard",
    "catboost_without_guard", "catboost_lib_guard", "lgbm_catboost_mean_lib_guard",
    "lgbm_without_forward", "lgbm_without_pubchem")
CHANNEL_METHODS = ("stage2_only", "cosine_only", "fingerprint_only", "forward_only", "pubchem_prior_only")


def _column(record, name):
    return np.asarray([c["features"][name] for c in record["candidates"]], dtype=np.float64)


def _z(values):
    return (values - values.mean()) / values.std() if len(values) and values.std() > 0 else np.zeros(len(values))


def baseline_scores(record, method):
    if method == "stage2_only":
        return _column(record, "stage2_raw_score")
    if method == "cosine_only":
        return _column(record, "cosine")
    if method == "fingerprint_only":
        return _column(record, "fp_soft_tanimoto")
    if method == "forward_only":
        return _column(record, "z_forward_mean")
    if method == "pubchem_prior_only":
        return _column(record, "pubchem_pmid_log1p")
    if method in {"fixed_prior", "fixed_prior_lib_guard"}:
        # Predeclared observed/model prior, never selected against outer truth.
        return (.30 * _column(record, "stage2_best_entropy_sim")
            + .30 * (_column(record, "cosine") + 1.) / 2.
            + .20 * _column(record, "fp_soft_tanimoto")
            + .15 * _column(record, "formula_probability")
            + .05 * _column(record, "in_natural_product_source"))
    raise ValueError("Unknown baseline scoring method")


def score_query(query, models, method):
    """Return a rank with a fixed tie-break; empty/missing pools score zero."""
    _, labels = validate_query(query)
    features = query["features"]
    if method.startswith("lgbm_catboost_mean"):
        scores = .5 * _z(models["lgbm_full"].predict(features)) + .5 * _z(models["catboost_full"].predict(features))
    elif method.startswith("lgbm_without_forward"):
        scores = models["lgbm_without_forward"].predict(features)
    elif method.startswith("lgbm_without_pubchem"):
        scores = models["lgbm_without_pubchem"].predict(features)
    elif method.startswith("lgbm_"):
        scores = models["lgbm_full"].predict(features)
    elif method.startswith("catboost_"):
        scores = models["catboost_full"].predict(features)
    else:
        scores = baseline_scores(features, method)
    use_guard = "lib_guard" in method or method in {"lgbm_without_forward", "lgbm_without_pubchem"}
    order, audit = ordered_indices(features, scores, guard_context=query.get("guard_context"), use_guard=use_guard)
    # A channel with no real observation is an explicit miss, never a
    # lexicographic tie accidentally reported as a successful simulator hit.
    availability = {"stage2_only": "stage2_evidence_present", "forward_only": "forward_any_available",
        "pubchem_prior_only": "pubchem_pmid_available"}.get(method)
    if availability:
        valid = _column(features, availability)
        order = [i for i in order if valid[i] > 0]
    rank = next((rank for rank, index in enumerate(order[:25], 1) if labels[index]), None)
    return {"query_id": query["query_id"], "fold": query["fold"], "view": query["view"],
        "np_eligible": query["np_eligible"], "method": method, "rank": rank,
        "rr": 1./rank if rank else 0., "guard_applied": bool(audit["applied"]),
        "candidate_count": len(labels), "truth_in_shortlist": bool(labels.any()),
        "forward_candidates": int(_column(features, "forward_any_available").sum()),
        "pmid_candidates": int(_column(features, "pubchem_pmid_available").sum())}


def _metrics(rows):
    n = len(rows)
    if not n:
        raise ValueError("An empty scored denominator is not a zero performance result")
    return {"molecules": n, "mrr_at_25": sum(r["rr"] for r in rows) / n,
        "recall_at_1": sum(r["rank"] == 1 for r in rows) / n,
        "recall_at_25": sum(r["rank"] is not None for r in rows) / n,
        "truth_in_shortlist": sum(r["truth_in_shortlist"] for r in rows) / n,
        "empty_candidate_queries": sum(r["candidate_count"] == 0 for r in rows),
        "guard_queries": sum(r["guard_applied"] for r in rows)}


def summarize(rows, *, expected_np, expected_molecules, development=False):
    result = {}
    for method in METHODS:
        selected = [r for r in rows if r["method"] == method]
        expanded = [r for r in selected if r["view"] == "EXPANDED"]
        if len(expanded) != expected_molecules:
            raise ValueError("Full validation denominator must retain every expected molecule")
        np_rows = [r for r in selected if r["view"] in VIEWS]
        result[method] = {"expanded": _metrics(expanded),
            "np": summarize_np_views(np_rows, expected_molecules=expected_np, require_all_folds=not development)}
    class_targets = {}
    for view in VIEWS:
        singles = {name: result[name]["np"]["views"][view]["mrr_at_25"] for name in CHANNEL_METHODS}
        best = max(singles.values())
        fused = result["lgbm_lib_guard"]["np"]["views"][view]["mrr_at_25"]
        class_targets[view] = {"lgbm_lib_guard_mrr": fused, "best_single_channel_mrr": best,
            "beats_all_single_channels": fused > best, "single_channels": singles}
    return {"methods": result, "quality_targets": {"per_np_class": class_targets,
        "all_three_np_classes_beat_all_single_channels": all(r["beats_all_single_channels"] for r in class_targets.values()),
        "np2_cosine_over_020": result["cosine_only"]["np"]["views"]["NP_CLASS_2"]["mrr_at_25"] > .20,
        "np2_fingerprint_over_012": result["fingerprint_only"]["np"]["views"]["NP_CLASS_2"]["mrr_at_25"] > .12,
        "targets_are_not_guaranteed": True}, "weights_origin": "user_hypothesis_not_verified_hidden_distribution",
        "measured_channel_coverage": {"query_views": len([r for r in rows if r["method"] == "cosine_only"]),
            "query_views_with_any_forward_prediction": sum(r["forward_candidates"] > 0 for r in rows if r["method"] == "cosine_only"),
            "query_views_with_any_observed_pubchem_pmid": sum(r["pmid_candidates"] > 0 for r in rows if r["method"] == "cosine_only")},
        "comparison_scope": "same generated top-K shortlist; module-removal refits do not regenerate candidate pools"}


def _anonymize(rows, output):
    private = output / "private"; private.mkdir(mode=0o700, exist_ok=True)
    key_path = private / "oof_hmac_key"
    if not key_path.exists():
        key_path.write_bytes(secrets.token_bytes(32)); key_path.chmod(0o600)
    key = key_path.read_bytes()
    columns = ["query_id_hash", "fold", "view", "method", "rank", "rr", "np_eligible",
        "candidate_count", "truth_in_shortlist", "guard_applied", "forward_candidates", "pmid_candidates"]
    path = output / "anonymous_oof.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader()
        for row in rows:
            writer.writerow({"query_id_hash": hmac.new(key, row["query_id"].encode(), hashlib.sha256).hexdigest(),
                **{name: row[name] for name in columns if name != "query_id_hash"}})
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate_contexts(contexts, output, *, expected_molecules=1250, expected_np=250,
        development=False, rounds=300, lgbm_params=None, catboost_params=None, fit_production=True):
    """Fit four cheap trees per outer fold; no neural retraining/nested loops.

    This function cannot certify provenance declarations against remote asset
    bytes. Producers verify and archive those receipts before calling it.
    """
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    if set(contexts) != set(range(5)):
        raise ValueError("Exactly five existing outer-fold contexts required")
    if not development and (expected_molecules != 1250 or expected_np != 250):
        raise ValueError("Formal CV must retain the complete 1250/250 validation sets")
    started = time.monotonic()
    rows, details, oof, all_queries, molecular_folds, importance_all = [], [], [], set(), {}, []
    for fold in range(5):
        records = contexts[fold]
        proof = validate_context(records, fold)
        models = {}
        for name, kind, ablation in (("lgbm_full", "lgbm", "full"), ("catboost_full", "catboost", "full"),
                ("lgbm_without_forward", "lgbm", "without_forward"), ("lgbm_without_pubchem", "lgbm", "without_pubchem")):
            model = fit_outer_ranker(records, fold, kind=kind, rounds=rounds,
                params=lgbm_params if kind == "lgbm" else catboost_params, ablation=ablation)
            model.save(output / "rankers" / f"fold_{fold}" / name); models[name] = model
        selected = [r for r in records if r["fold"] == fold]
        if not development and (sum(r["view"] == "EXPANDED" for r in selected) != 250
                or any(sum(r["view"] == view for r in selected) != 50 for view in VIEWS)):
            raise ValueError("Formal CV preserves 250 validation and 50 NP molecules in each existing fold")
        for query in selected:
            identity = (query["query_id"], query["view"])
            if identity in all_queries:
                raise ValueError("An outer validation query/view was scored twice")
            all_queries.add(identity)
            mol = query["molecule_key"]
            if mol in molecular_folds and molecular_folds[mol] != fold:
                raise ValueError("Validation molecule crosses folds")
            molecular_folds[mol] = fold
            rows.extend(score_query(query, models, method) for method in METHODS)
        oof.extend(selected)
        importance = top_feature_importance(models["lgbm_full"])
        importance_all.append(top_feature_importance(models["lgbm_full"], limit=len(models["lgbm_full"].metadata["feature_names"])))
        atomic_json(output / "importance" / f"fold_{fold}_top30_gain_split.json", importance)
        details.append({"fold": fold, "frozen_base_models_sha256": proof,
            "training": models["lgbm_full"].metadata["training"], "validation_query_views": len(selected),
            "top30_gain_split": importance})
    summary = summarize(rows, expected_np=expected_np, expected_molecules=expected_molecules, development=development)
    if fit_production:
        for kind in ("lgbm", "catboost"):
            fit_production_ranker(oof, kind=kind, rounds=rounds,
                params=lgbm_params if kind == "lgbm" else catboost_params).save(output / "production_rankers" / kind)
    importance = {}
    for full_importance in importance_all:
        for row in full_importance:
            total = importance.setdefault(row["feature"], {"feature": row["feature"], "gain": 0., "split": 0})
            total["gain"] += row["gain"]; total["split"] += row["split"]
    top30 = sorted(importance.values(), key=lambda r: (-r["gain"], -r["split"], r["feature"]))[:30]
    report = {"status": "STAGE5_OUTER_FOLD_RANKERS_EVALUATED", "development": development,
        "full_five_fold_scored": True, "validation_molecules": expected_molecules, "natural_product_molecules": expected_np,
        "strict_nested": False, "unbiased_estimate_claimed": False, "caveat": IN_SAMPLE_CAVEAT,
        "five_fold_ensemble_used_in_cv": False, "truth_candidate_injection": False,
        "validation_labels_used_for_ranker_fit": False, "guard_thresholds_validation_tuned": False,
        "feature_receipts_verified_here": False, "production_rankers_fitted": fit_production,
        "external_pretrained_forward_identity_overlap": "Requires a separate training-identity audit; local outer-fold exclusion proofs do not establish exclusion from a public pretrained simulator's original training corpus",
        "production_rankers_feature_shift": "single-fold OOF tree training versus five-fold NN ensemble production",
        "channel_definitions": {"fingerprint_only": "fp_soft_tanimoto, matching the Stage4 named baseline",
            "stage2_only": "current-view stage2_raw_score among candidates with observed Stage2 evidence",
            "forward_only": "z_forward_mean among actually simulated candidates; unavailable queries are misses",
            "pubchem_prior_only": "observed pubchem_pmid_log1p; unavailable queries are misses",
            "fixed_prior": "Stage4 fixed prior coefficients, no validation tuning"},
        "folds": details, "top30_gain_split": top30, **summary,
        "anonymous_oof_sha256": _anonymize(rows, output), "elapsed_seconds": time.monotonic() - started}
    atomic_json(output / "stage5_cv_report.json", report)
    atomic_json(output / "private" / "raw_ranks.json", rows)
    _markdown(report, output / "stage5_clean_report.md")
    return report


def _markdown(report, path):
    lines = ["# Stage5 measured clean-feature CV", "", report["caveat"], "",
        "NP weights 0.17/0.50/0.33 are a user hypothesis, not verified hidden-set proportions.",
        "All methods share an actual generated shortlist. Empty pools/missing truth are zeros in the full denominator.",
        "", "| Method | Expanded MRR@25 | NP1 | NP2 | NP3 | User-weighted NP |",
        "|---|---:|---:|---:|---:|---:|"]
    for method, data in report["methods"].items():
        values = [data["expanded"]["mrr_at_25"], *[data["np"]["views"][view]["mrr_at_25"] for view in VIEWS],
            data["np"]["realistic_np_mrr_at_25"]]
        lines.append("| " + method + " | " + " | ".join(f"{v:.8f}" for v in values) + " |")
    lines += ["", "| LightGBM feature (outer-fold totals) | Gain | Split |", "|---|---:|---:|"]
    for row in report["top30_gain_split"]:
        lines.append(f"| {row['feature']} | {row['gain']:.8g} | {row['split']} |")
    lines += ["", "The three-NP-class improvement goal was " + ("met" if report["quality_targets"]["all_three_np_classes_beat_all_single_channels"] else "not met") + ".",
        "CV is not a Kaggle leaderboard score. Asset-byte verification, 400-query offline validation and Kaggle submission are separate receipts.", ""]
    path.write_text("\n".join(lines))
