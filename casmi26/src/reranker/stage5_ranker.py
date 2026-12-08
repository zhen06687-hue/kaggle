"""Stage5 NP-oriented rankers with reporting-fold isolation and a fixed guard.

Every outer context is generated with *one* corresponding held-out neural
model. The other folds' training molecules may be in-sample for that model;
that distribution bias is explicitly recorded. This is not nested stacking or
an estimate of Kaggle's hidden population. Candidate labels are joined only
after a label-free candidate pool has been frozen.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

from src.pipeline.stage5_features import (FEATURE_NAMES, dataset_feature_contract, feature_matrix,
    validate_score_binding)

FORMAT = "casmi26-stage5-np-rankers-v1"
NP_VIEWS = ("NP_CLASS_1", "NP_CLASS_2", "NP_CLASS_3")
IN_SAMPLE_CAVEAT = (
    "For each reporting fold, ranker-training features use only that fold's frozen "
    "base models and outer-training molecules. Those molecules may have trained "
    "the base models; the resulting in-sample/held-out feature distribution shift "
    "is not removed. This is not nested stacking or a verified unbiased estimate."
)
GUARD_ENTROPY = .82
GUARD_MARGIN = .10
SHA = re.compile(r"[a-f0-9]{64}")


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def digest(value):
    return hashlib.sha256(json_bytes(value)).hexdigest()


def stage2_score_table_sha256(value):
    """Cross-module canonical digest (no trailing newline) of full Stage2 scores."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(json_bytes(value))
    temporary.replace(path)


def _fold(value):
    if type(value) is not int or value not in range(5):
        raise ValueError("Keep the existing integer molecular folds 0..4")
    return value


def _finite(value, name):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Nonfinite " + name)
    return value


def validate_provenance(record, reporting_fold):
    """Check all learned channels, including initialization-chain exclusions.

    The producer must include learned calibrators in required_base_models. A
    frozen public simulator is documented separately and is not a locally
    trained base model; its training-overlap audit belongs in compliance audit.
    """
    _fold(reporting_fold)
    if record.get("outer_fold") != reporting_fold:
        raise ValueError("A feature record belongs to a different outer context")
    proofs = record.get("base_model_provenance")
    required = record.get("required_base_models", ["retriever", "formula"])
    if not isinstance(proofs, dict) or not required or not set(required) <= set(proofs):
        raise ValueError("Missing active learned-model provenance")
    for name, proof in proofs.items():
        if not isinstance(proof, dict):
            raise ValueError("Invalid learned-model provenance")
        excluded = proof.get("excluded_training_folds")
        if (not isinstance(excluded, list) or len(set(excluded)) != len(excluded)
                or any(type(f) is not int or f not in range(5) for f in excluded)
                or reporting_fold not in excluded):
            raise ValueError("Every learned base model must exclude the reporting fold")
        # This refers to the full warm-start chain, not only the last epoch.
        if proof.get("full_initialization_chain_excludes_reporting_fold") is not True:
            raise ValueError("Warm-start initialization-chain exclusion proof is required")
        if not isinstance(proof.get("checkpoint_sha256"), str) or not SHA.fullmatch(proof["checkpoint_sha256"]):
            raise ValueError("Each learned-model checkpoint needs a real SHA-256 binding")
        if proof.get("model_fold") != reporting_fold or proof.get("ensemble_folds", [reporting_fold]) != [reporting_fold]:
            raise ValueError("CV must use only the corresponding held-out fold model; no five-fold ensemble")
        if proof.get("purpose") in {"production_all_clean", "production_ensemble"}:
            raise ValueError("Production models cannot generate outer validation features")
    return digest(proofs)


def training_query(feature_record, *, truth_key, query_id, molecule_key, fold,
        outer_fold, view, base_model_provenance, np_eligible=False,
        np_eligibility_evidence=None, source_domain="unknown", guard_context=None,
        required_base_models=("retriever", "formula")):
    """Join a verified identity label after candidate selection; never inject it."""
    feature_matrix(feature_record, require_inference=True)
    if not isinstance(truth_key, str) or not truth_key:
        raise ValueError("Verified nonempty ranking truth identity required")
    row = {"features": feature_record, "query_id": query_id, "molecule_key": molecule_key,
        "fold": _fold(fold), "outer_fold": _fold(outer_fold), "view": view,
        "base_model_provenance": base_model_provenance, "required_base_models": list(required_base_models),
        "np_eligible": np_eligible, "np_eligibility_evidence": np_eligibility_evidence,
        "source_domain": source_domain, "guard_context": guard_context,
        "labels": [int(c["key"] == truth_key) for c in feature_record["candidates"]]}
    validate_query(row, labels=True)
    return row


def validate_query(record, *, labels=True):
    for field in ("query_id", "molecule_key", "source_domain"):
        if not isinstance(record.get(field), str) or not record[field]:
            raise ValueError("Query identity/domain metadata must be explicit")
    _fold(record.get("fold")); validate_provenance(record, _fold(record.get("outer_fold")))
    if record.get("view") not in (*NP_VIEWS, "EXPANDED"):
        raise ValueError("Unknown Stage5 evaluation view")
    if type(record.get("np_eligible")) is not bool:
        raise ValueError("NP eligibility is an audited metadata boolean, not an inferred domain name")
    if record["np_eligible"] and not record.get("np_eligibility_evidence"):
        raise ValueError("NP training eligibility requires documented source/subset evidence")
    if record["view"] in NP_VIEWS and not record["np_eligible"]:
        raise ValueError("Counterfactual NP views need an actually NP-eligible molecule")
    matrix = feature_matrix(record["features"], require_inference=True)
    binding = record["features"]["model_score_binding"]
    outer = record["outer_fold"]
    if (binding["reporting_fold"] != outer
            or binding["retriever_checkpoints_sha256"][str(outer)] != record["base_model_provenance"]["retriever"]["checkpoint_sha256"]
            or binding["formula_checkpoints_sha256"][str(outer)] != record["base_model_provenance"]["formula"]["checkpoint_sha256"]):
        raise ValueError("Fresh feature-score binding differs from the outer-fold checkpoint provenance")
    candidates = record["features"]["candidates"]
    keys = [c["key"] for c in candidates]
    if any(not isinstance(k, str) or not k for k in keys) or len(set(keys)) != len(keys):
        raise ValueError("Candidate identities must be unique before label attachment")
    relevance = None
    if labels:
        relevance = np.asarray(record.get("labels"))
        if (relevance.shape != (len(matrix),) or not np.isin(relevance, [0, 1]).all()
                or relevance.sum() > 1):
            raise ValueError("Candidate-aligned binary relevance with at most one truth required")
        relevance = relevance.astype(np.int32)
    return matrix, relevance


def validate_context(records, reporting_fold):
    """Validate identity/provenance without inspecting held-out labels."""
    reporting_fold = _fold(reporting_fold)
    if not records:
        raise ValueError("Empty outer-fold feature context")
    groups, molecules, proofs, score_bindings, queries, molecule_queries = set(), {}, set(), set(), {}, {}
    for row in records:
        key = (row.get("query_id"), row.get("view"))
        if key in groups:
            raise ValueError("Duplicate query/view in an outer-fold context")
        groups.add(key)
        molecule, fold = row.get("molecule_key"), _fold(row.get("fold"))
        identity = (molecule, fold, row.get("np_eligible"))
        query = row.get("query_id")
        if query in queries and queries[query] != identity:
            raise ValueError("Query views changed molecular identity, fold or NP eligibility")
        queries[query] = identity
        if molecule in molecule_queries and molecule_queries[molecule] != query:
            raise ValueError("Distinct validation query IDs cannot duplicate a molecular group")
        molecule_queries[molecule] = query
        if molecule in molecules and molecules[molecule] != fold:
            raise ValueError("One molecule cannot cross molecular folds")
        molecules[molecule] = fold
        proofs.add(validate_provenance(row, reporting_fold))
        binding = validate_score_binding(row.get("features", {}).get("model_score_binding"))
        if binding["reporting_fold"] != reporting_fold:
            raise ValueError("Outer context score binding uses a different fold or production ensemble")
        score_bindings.add(binding["sha256"])
    if len(proofs) != 1:
        raise ValueError("All training/validation rows in an outer context must use identical frozen base models")
    if len(score_bindings) != 1:
        raise ValueError("Outer context mixed score-producing weights/index/calibration bindings")
    return proofs.pop()


def lib_guard(feature_record, guard_context):
    """Select a rank-1 library hit using only *current-view* permitted evidence.

    Never trust a copied margin or best-hit scalar: recompute after excluding
    blacklisted candidates and references. No audit means no guard. Reference
    row IDs and canonical keys are both checked; an analog hit cannot lock an
    exact-match rank. The producer binds current masks to the feature record.
    """
    context = guard_context or {}
    result = {"applied": False, "candidate_key": None, "entropy": None,
        "top1_margin": None, "entropy_threshold": GUARD_ENTROPY,
        "margin_threshold": GUARD_MARGIN, "threshold_selection": "fixed_user_prior_not_validation_tuned"}
    if not context:
        return {**result, "reason": "no_current_view_reference_audit"}
    feature_matrix(feature_record, require_inference=True)
    mask = context.get("reference_mask_sha256")
    candidate_mask = context.get("candidate_mask_sha256")
    if (not isinstance(mask, str) or not SHA.fullmatch(mask)
            or not isinstance(candidate_mask, str) or not SHA.fullmatch(candidate_mask)
            or context.get("stage2_recomputed_for_mask") is not True):
        raise ValueError("Guard requires current reference/candidate mask bindings and recomputed Stage2 evidence")
    binding = feature_record.get("stage5_view_binding", {})
    if (binding.get("view") != context.get("view")
            or binding.get("reference_mask_sha256") != mask
            or binding.get("candidate_mask_sha256") != candidate_mask):
        raise ValueError("Guard and feature record must bind the same current view/masks")
    denied_candidates = set(context.get("denied_candidate_keys", []))
    denied_references = set(context.get("denied_reference_keys", []))
    denied_rows = set(context.get("denied_reference_row_ids", []))
    present = {c["key"] for c in feature_record["candidates"]}
    best = {}
    for hit in context.get("reference_hits", []):
        key, ref = hit.get("candidate_key"), hit.get("reference_key")
        if (key not in present or key in denied_candidates or ref in denied_references
                or hit.get("reference_row_id") in denied_rows or hit.get("match_kind") != "exact"
                or ref != key):
            continue
        if type(hit.get("reference_row_id")) is not int or hit["reference_row_id"] < 0:
            raise ValueError("A guard hit must identify its real reference row")
        entropy = _finite(hit.get("entropy"), "reference entropy")
        score = _finite(hit.get("stage2_score"), "Stage2 score")
        if not 0 <= entropy <= 1:
            raise ValueError("Reference entropy similarity outside [0,1]")
        value = (score, entropy)
        if key not in best or value > best[key]:
            best[key] = value
    # Crucially this is BEFORE neural Top150 truncation. A strong analog just
    # outside that shortlist still belongs in the runner-up denominator.
    table = context.get("stage2_all_candidate_scores")
    if not isinstance(table, dict):
        return {**result, "reason": "no_complete_current_stage2_score_audit"}
    expected = stage2_score_table_sha256(table)
    if (context.get("stage2_all_candidate_scores_sha256") != expected
            or feature_record.get("stage5_stage2_score_table_sha256") != expected):
        raise ValueError("Guard complete Stage2 score-table SHA differs from current-view feature binding")
    if any(not isinstance(key, str) or not key for key in table):
        raise ValueError("Full Stage2 score table must contain verified candidate identities")
    # Do not remove a raw runner-up merely because its catalogue row is denied:
    # an independently generated product may legally have the same key. A
    # disallowed/absent raw winner conservatively disables the guard instead.
    current_scores = {key: _finite(score, "complete current-view Stage2 score") for key, score in table.items()}
    ranked = sorted(current_scores, key=lambda key: (-current_scores[key], key))
    if not ranked or ranked[0] not in best or ranked[0] not in present or ranked[0] in denied_candidates:
        return {**result, "reason": "no_allowed_exact_library_hit"}
    key = ranked[0]
    _, entropy = best[key]
    score = current_scores[key]
    margin = score - (current_scores[ranked[1]] if len(ranked) > 1 else 0.)
    applied = entropy >= GUARD_ENTROPY and margin >= GUARD_MARGIN
    return {**result, "candidate_key": key if applied else None, "applied": applied,
        "entropy": entropy, "top1_margin": margin,
        "reason": "high_confidence_current_view_exact_hit" if applied else "below_fixed_thresholds"}


def ordered_indices(feature_record, scores, *, guard_context=None, use_guard=False):
    scores = np.asarray(scores, dtype=np.float64)
    candidates = feature_record["candidates"]
    if scores.shape != (len(candidates),) or not np.isfinite(scores).all():
        raise ValueError("Finite candidate-aligned ranking scores required")
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], candidates[i]["key"], candidates[i]["smiles"]))
    audit = lib_guard(feature_record, guard_context) if use_guard else {"applied": False, "reason": "guard_disabled"}
    if audit["applied"]:
        guarded = next(i for i in order if candidates[i]["key"] == audit["candidate_key"])
        order.remove(guarded); order.insert(0, guarded)
    return order, audit


def feature_subset(ablation):
    """Module ablations refit trees; they do not zero fields only at inference."""
    if ablation == "full":
        return tuple(FEATURE_NAMES)
    if ablation == "without_forward":
        return tuple(n for n in FEATURE_NAMES if not any(x in n for x in ("iceberg", "glacier", "forward")))
    if ablation == "without_pubchem":
        # external_source_count must also go: it includes PubChem's bit.
        return tuple(n for n in FEATURE_NAMES if "pubchem" not in n and n != "external_source_count")
    raise ValueError("Unknown feature ablation")


@dataclass
class RankerModel:
    estimator: object
    metadata: dict

    def predict(self, feature_record, *, num_threads=4):
        if type(num_threads) is not int or not 1 <= num_threads <= 20:
            raise ValueError("Ranker inference threads must be in 1..20")
        matrix = feature_matrix(feature_record, require_inference=True)
        binding = feature_record["model_score_binding"]
        if binding["reporting_fold"] != self.metadata["reporting_fold"]:
            raise ValueError("Outer-fold trees need that fold's base features; production trees need five-fold ensemble features")
        if self.metadata["reporting_fold"] is not None and binding != self.metadata["training_score_binding"]:
            raise ValueError("Outer ranker received scores from different weights/index/calibration")
        if self.metadata["reporting_fold"] is None and any(binding.get(name) != values
                for name, values in self.metadata["expected_production_asset_sha256"].items()):
            raise ValueError("Production ranker received scores from different neural/index/forward assets")
        if not len(matrix):
            return np.empty(0, dtype=np.float64)
        columns = [FEATURE_NAMES.index(name) for name in self.metadata["feature_names"]]
        options = {"num_threads": num_threads} if self.metadata["kind"] == "lgbm" else {"thread_count": num_threads}
        scores = np.asarray(self.estimator.predict(matrix[:, columns], **options), dtype=np.float64)
        if scores.shape != (len(matrix),) or not np.isfinite(scores).all():
            raise ValueError("Ranker returned invalid candidate-aligned predictions")
        return scores

    def rank(self, feature_record, *, top_k=25, guard_context=None, use_guard=True):
        order, _ = ordered_indices(feature_record, self.predict(feature_record), guard_context=guard_context, use_guard=use_guard)
        return [feature_record["candidates"][i] for i in order[:top_k]]

    def save(self, directory):
        directory = Path(directory)
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError("Never overwrite an existing ranker export")
        directory.mkdir(parents=True, exist_ok=True)
        kind = self.metadata["kind"]
        model_path = directory / ("model.txt" if kind == "lgbm" else "model.cbm")
        if kind == "lgbm":
            self.estimator.save_model(str(model_path))
        else:
            self.estimator.save_model(str(model_path), format="cbm")
        metadata = {**self.metadata, "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest()}
        atomic_json(directory / "metadata.json", metadata)
        manifest = {"format": FORMAT, "model": model_path.name, "model_sha256": metadata["model_sha256"],
            "metadata_sha256": hashlib.sha256((directory / "metadata.json").read_bytes()).hexdigest(),
            "feature_schema_sha256": dataset_feature_contract()["schema_sha256"]}
        atomic_json(directory / "manifest.json", manifest)
        return manifest


LGBM_PARAMS = {"objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [25], "label_gain": [0, 1],
    "lambdarank_truncation_level": 25, "learning_rate": .04, "num_leaves": 15,
    "min_data_in_leaf": 20, "feature_pre_filter": False, "verbosity": -1, "seed": 42,
    "deterministic": True, "force_col_wise": True, "num_threads": 4}
CAT_PARAMS = {"loss_function": "YetiRank", "learning_rate": .04, "depth": 5, "random_seed": 42,
    "thread_count": 4, "task_type": "CPU", "allow_writing_files": False, "verbose": False}


def flatten_training(records, reporting_fold, *, non_np_weight=.05, ablation="full"):
    validate_context(records, reporting_fold)
    if not 0 < non_np_weight <= .1:
        raise ValueError("Non-NP training weight must be positive and at most .1 per molecule")
    columns = feature_subset(ablation)
    indices = [FEATURE_NAMES.index(name) for name in columns]
    matrices, labels, sizes, weights, selected = [], [], [], [], []
    seen_np_views, np_groups = set(), {}
    for row in records:
        # No access to reporting-fold labels, features or guard data for fit.
        if row["fold"] == reporting_fold:
            continue
        is_np = row.get("np_eligible") is True
        if is_np and row.get("view") not in NP_VIEWS:
            continue
        if not is_np and row.get("view") != "EXPANDED":
            continue
        matrix, y = validate_query(row)
        if is_np:
            seen_np_views.add(row["view"])
            np_groups.setdefault(row["molecule_key"], set()).add(row["view"])
        if not len(matrix):
            continue  # Empty groups remain in validation denominators.
        weight = 1. / len(NP_VIEWS) if is_np else non_np_weight
        matrices.append(matrix[:, indices]); labels.append(y); sizes.append(len(y)); weights.append(weight); selected.append(row)
    if seen_np_views != set(NP_VIEWS):
        raise ValueError("Each outer ranker must train on all three NP counterfactual views")
    if any(views != set(NP_VIEWS) for views in np_groups.values()):
        raise ValueError("Every eligible training molecule needs all three NP views")
    if not matrices or not any(y.any() for y in labels):
        raise ValueError("No meaningful candidate-positive ranker training groups")
    x, y = np.concatenate(matrices), np.concatenate(labels)
    binding = hashlib.sha256()
    for row, matrix, label in zip(selected, matrices, labels):
        binding.update(json_bytes({k: row[k] for k in ("query_id", "molecule_key", "fold", "view")}))
        binding.update(np.asarray(matrix, dtype="<f8").tobytes()); binding.update(np.asarray(label, dtype="<i4").tobytes())
    binding.update(np.asarray(weights, dtype="<f8").tobytes())
    report = {"training_queries": len(selected), "training_candidates": len(x), "training_molecules": len({r["molecule_key"] for r in selected}),
        "reporting_fold_labels_used": 0, "training_folds": sorted({r["fold"] for r in selected}),
        "np_query_views": sum(r["np_eligible"] for r in selected), "non_np_query_views": sum(not r["np_eligible"] for r in selected),
        "np_view_group_weight": 1./3., "non_np_molecule_weight": non_np_weight,
        "effective_np_group_weight_mass": float(sum(w for w, r in zip(weights, selected) if r["np_eligible"])),
        "effective_non_np_group_weight_mass": float(sum(w for w, r in zip(weights, selected) if not r["np_eligible"])),
        "training_data_sha256": binding.hexdigest(), "truth_candidate_injection": False,
        "zero_positive_training_groups": sum(not label.any() for label in labels),
        "in_sample_base_features_possible": True, "caveat": IN_SAMPLE_CAVEAT}
    return x, y, sizes, np.asarray(weights), columns, report


def fit_outer_ranker(records, reporting_fold, *, kind="lgbm", rounds=300,
        params=None, non_np_weight=.05, ablation="full"):
    """Use only outer-train labels, no validation early stop or guard tuning."""
    records = list(records)
    if type(rounds) is not int or rounds < 1:
        raise ValueError("Positive fixed boosting rounds required")
    x, y, sizes, group_weights, columns, report = flatten_training(records, reporting_fold,
        non_np_weight=non_np_weight, ablation=ablation)
    estimator, settings, version = _fit_estimator(x, y, sizes, group_weights, columns, kind, rounds, params)
    metadata = {"format": FORMAT, "kind": kind, "library_version": version, "reporting_fold": reporting_fold,
        "evaluation_mode": "outer_fold_isolated_in_sample_base_training_features", "strict_nested": False,
        "unbiased_estimate_claimed": False, "five_fold_ensemble_used_in_cv": False,
        "early_stopping_on_reporting_labels": False, "feature_contract": dataset_feature_contract(),
        "feature_names": list(columns), "ablation": ablation, "params": settings, "rounds_requested": rounds,
        "frozen_base_models_sha256": validate_context(records, reporting_fold), "training": report,
        "training_score_binding": next(r["features"]["model_score_binding"] for r in records if r["fold"] != reporting_fold),
        "guard_thresholds": {"entropy": GUARD_ENTROPY, "margin": GUARD_MARGIN, "validation_tuned": False}}
    return RankerModel(estimator, metadata)


def _fit_estimator(x, y, sizes, group_weights, columns, kind, rounds, params):
    if kind == "lgbm":
        import lightgbm as lgb
        settings = {**LGBM_PARAMS, **(params or {})}
        if settings.get("objective") != "lambdarank" or settings.get("label_gain") != [0, 1]:
            raise ValueError("Stage5 LightGBM requires binary LambdaRank")
        data = lgb.Dataset(x, label=y, group=sizes, weight=np.repeat(group_weights, sizes), feature_name=list(columns))
        estimator = lgb.train(settings, data, num_boost_round=rounds)
        version = lgb.__version__
    elif kind == "catboost":
        import catboost as cat
        settings = {**CAT_PARAMS, **(params or {})}
        if settings.get("loss_function") != "YetiRank" or settings.get("task_type") != "CPU":
            raise ValueError("Stage5 CatBoost requires deterministic CPU YetiRank")
        group_ids = np.repeat(np.arange(len(sizes)), sizes)
        data = cat.Pool(x, y, group_id=group_ids, group_weight=np.repeat(group_weights, sizes), feature_names=list(columns))
        estimator = cat.CatBoostRanker(iterations=rounds, **settings)
        estimator.fit(data)
        version = cat.__version__
    else:
        raise ValueError("Unknown Stage5 ranker kind")
    return estimator, settings, version


def fit_production_ranker(oof_records, *, kind="lgbm", rounds=300, params=None,
        non_np_weight=.05, ablation="full"):
    """Fit a cheap production tree on actual own-fold OOF features.

    Neural models are never retrained here. The eventual five-fold ensemble
    features differ from single-fold OOF training features; that production
    distribution shift is disclosed and is not tested by outer CV metrics.
    """
    records = list(oof_records)
    if type(rounds) is not int or rounds < 1 or not 0 < non_np_weight <= .1:
        raise ValueError("Positive fixed rounds and a non-NP weight in (0,.1] required")
    if {r.get("fold") for r in records} != set(range(5)):
        raise ValueError("Production ranker requires all five actual OOF folds")
    columns = feature_subset(ablation)
    indices = [FEATURE_NAMES.index(n) for n in columns]
    x_rows, labels, sizes, weights, selected, identities, molecular_folds, np_views = [], [], [], [], [], set(), {}, {}
    for row in records:
        if row.get("outer_fold") != row.get("fold"):
            raise ValueError("Production tree training must use own-fold OOF base features")
        validate_provenance(row, _fold(row["fold"]))
        identity = (row["query_id"], row["view"])
        if identity in identities:
            raise ValueError("Duplicate production training query/view")
        identities.add(identity)
        mol, fold = row["molecule_key"], row["fold"]
        if mol in molecular_folds and molecular_folds[mol] != fold:
            raise ValueError("One molecule cannot cross folds")
        molecular_folds[mol] = fold
        is_np = row.get("np_eligible") is True
        if (is_np and row["view"] not in NP_VIEWS) or (not is_np and row["view"] != "EXPANDED"):
            continue
        matrix, relevance = validate_query(row)
        if is_np:
            np_views.setdefault(mol, set()).add(row["view"])
        if not len(matrix):
            continue
        x_rows.append(matrix[:, indices]); labels.append(relevance); sizes.append(len(matrix))
        weights.append(1./3. if is_np else non_np_weight); selected.append(row)
    if not np_views or any(v != set(NP_VIEWS) for v in np_views.values()):
        raise ValueError("All eligible production training molecules need three NP views")
    if not x_rows or not any(y.any() for y in labels):
        raise ValueError("No meaningful production training groups")
    x, y = np.concatenate(x_rows), np.concatenate(labels)
    estimator, settings, version = _fit_estimator(x, y, sizes, np.asarray(weights), columns, kind, rounds, params)
    training_hasher = hashlib.sha256(x.astype("<f8").tobytes() + y.astype("<i4").tobytes())
    training_hasher.update(np.asarray(sizes, dtype="<i8").tobytes())
    training_hasher.update(np.asarray(weights, dtype="<f8").tobytes())
    training_hasher.update(json_bytes([{k: row[k] for k in ("query_id", "molecule_key", "fold", "view")} for row in selected]))
    training_data_digest = training_hasher.hexdigest()
    oof_bindings = {}
    for row in records:
        score_binding = row["features"]["model_score_binding"]
        fold = row["fold"]
        if fold in oof_bindings and oof_bindings[fold] != score_binding:
            raise ValueError("OOF rows of a single fold use different score-producing assets")
        oof_bindings[fold] = score_binding
    asset_maps = {name: {str(f): oof_bindings[f][name][str(f)] for f in range(5)}
        for name in ("retriever_checkpoints_sha256", "embedding_manifests_sha256", "formula_checkpoints_sha256")}
    forwards = [b["forward_checkpoints_sha256"] for b in oof_bindings.values()]
    if any(f != forwards[0] for f in forwards):
        raise ValueError("OOF forward simulator checkpoint assets differ across folds")
    asset_maps["forward_checkpoints_sha256"] = forwards[0]
    return RankerModel(estimator, {"format": FORMAT, "kind": kind, "library_version": version,
        "reporting_fold": None, "evaluation_mode": "production_own_fold_oof_fit_no_validation_metric",
        "strict_nested": False, "unbiased_estimate_claimed": False, "feature_contract": dataset_feature_contract(),
        "feature_names": list(columns), "ablation": ablation, "params": settings, "rounds_requested": rounds,
        "expected_production_asset_sha256": asset_maps,
        "training": {"queries": len(selected), "molecules": len({r["molecule_key"] for r in selected}),
            "np_query_views": sum(r["np_eligible"] for r in selected), "non_np_molecule_weight": non_np_weight,
            "training_data_sha256": training_data_digest, "truth_candidate_injection": False},
        "production_feature_distribution_caveat": "Tree trained on single-fold OOF base features; production uses five-fold neural ensemble features. CV does not measure this production shift.",
        "guard_thresholds": {"entropy": GUARD_ENTROPY, "margin": GUARD_MARGIN, "validation_tuned": False}})


def load_ranker(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    metadata_bytes = (directory / "metadata.json").read_bytes()
    if manifest.get("format") != FORMAT or manifest.get("model") not in {"model.txt", "model.cbm"}:
        raise ValueError("Unsupported Stage5 ranker artifact")
    model_path = directory / manifest["model"]
    if (hashlib.sha256(model_path.read_bytes()).hexdigest() != manifest.get("model_sha256")
            or hashlib.sha256(metadata_bytes).hexdigest() != manifest.get("metadata_sha256")):
        raise ValueError("Ranker artifact SHA-256 mismatch")
    metadata = json.loads(metadata_bytes)
    if (metadata.get("format") != FORMAT or metadata.get("feature_contract") != dataset_feature_contract()
            or manifest.get("feature_schema_sha256") != dataset_feature_contract()["schema_sha256"]
            or tuple(metadata.get("feature_names", [])) != feature_subset(metadata.get("ablation"))
            or metadata.get("model_sha256") != manifest["model_sha256"]):
        raise ValueError("Ranker feature schema mismatch")
    if metadata["kind"] == "lgbm" and manifest["model"] == "model.txt":
        import lightgbm as lgb
        estimator = lgb.Booster(model_file=str(model_path))
        names = estimator.feature_name()
    elif metadata["kind"] == "catboost" and manifest["model"] == "model.cbm":
        from catboost import CatBoostRanker
        estimator = CatBoostRanker(); estimator.load_model(str(model_path)); names = estimator.feature_names_
    else:
        raise ValueError("Ranker kind/model binding mismatch")
    if list(names) != metadata["feature_names"]:
        raise ValueError("Actual model feature names mismatch")
    return RankerModel(estimator, metadata)


def top_feature_importance(model, *, limit=30):
    if model.metadata["kind"] != "lgbm":
        raise ValueError("Gain/split export is a LightGBM-specific report")
    gain, split = (model.estimator.feature_importance(importance_type=name) for name in ("gain", "split"))
    rows = [{"feature": name, "gain": float(g), "split": int(s)}
        for name, g, s in zip(model.metadata["feature_names"], gain, split)]
    return sorted(rows, key=lambda r: (-r["gain"], -r["split"], r["feature"]))[:limit]
