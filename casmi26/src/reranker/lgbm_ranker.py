"""Group-safe LambdaRank training with explicit base-model exclusion proofs.

Ordinary five-outer-fold stacking is labelled exploratory: the other outer
models used for its training features may have seen the reporting fold. Strict
nested mode is accepted only when every contributing learned base model also
excluded that reporting fold. Labels never participate in pool construction.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

from src.pipeline.stage4_features import (FEATURE_NAMES, SCHEMA_VERSION, dataset_feature_contract,
                                         feature_matrix)

FORMAT = "casmi26-stage4-lambdarank-v1"
CROSSFIT_CAVEAT = ("Exploratory level-2 crossfit excludes this fold's labels from its ranker fit, but other "
    "outer base models may have trained on its molecules. It is not unbiased strict nested CV.")


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)


def _fold(value):
    if type(value) is not int or value not in range(5):
        raise ValueError("A Stage4 molecular fold must be an integer in 0..4")
    return value


def _exclusions(record):
    proofs = record.get("base_model_provenance")
    if not isinstance(proofs, dict) or not proofs:
        raise ValueError("Every OOF query needs per-base-model provenance")
    required = set(record.get("required_base_models", ("retriever", "formula")))
    if not required or not required <= set(proofs):
        raise ValueError("Missing provenance for an active learned base model")
    common = set(range(5))
    for name in sorted(proofs):
        proof = proofs[name]
        excluded = proof.get("excluded_training_folds", proof.get("excluded_folds")) if isinstance(proof, dict) else None
        if (not isinstance(excluded, (list, tuple)) or any(type(f) is not int or f not in range(5) for f in excluded)
                or len(set(excluded)) != len(excluded)):
            raise ValueError("Invalid learned base-model fold exclusion proof")
        if "excluded_training_folds" in proof and "excluded_folds" in proof:
            alias = proof["excluded_folds"]
            if (not isinstance(alias, (list, tuple)) or any(type(f) is not int or f not in range(5) for f in alias)
                    or len(set(alias)) != len(alias) or set(excluded) != set(alias)):
                raise ValueError("Conflicting learned-model exclusion proof aliases")
        if proof.get("purpose") == "production_all_clean":
            raise ValueError("Production all-clean models cannot produce OOF ranker training features")
        common &= set(excluded)
    if _fold(record.get("fold")) not in common:
        raise ValueError("Base models did not all exclude this query's molecular fold")
    return common


def training_query(feature_record, *, truth_key, query_id, molecule_key, fold, base_model_provenance,
                   required_base_models=("retriever", "formula")):
    """Join labels only AFTER the observed/model-only shortlist was constructed.

    A missing truth stays an all-zero group. It is never injected or padded into
    a top150 pool to inflate candidate recall or reranker validation.
    """
    feature_matrix(feature_record)
    if not isinstance(truth_key, str) or not truth_key:
        raise ValueError("Ranking truth must be an official nonempty candidate identity")
    result = {"query_id": query_id, "molecule_key": molecule_key, "fold": _fold(fold),
        "features": feature_record, "labels": [int(row["key"] == truth_key) for row in feature_record["candidates"]],
        "base_model_provenance": dict(base_model_provenance), "required_base_models": list(required_base_models)}
    _validate_query(result)
    return result


def _validate_query(record):
    for name in ("query_id", "molecule_key"):
        if not isinstance(record.get(name), str) or not record[name]:
            raise ValueError("Ranking queries need nonempty query and molecular group identities")
    _fold(record.get("fold"))
    features = record["features"]
    matrix = feature_matrix(features)
    labels = np.asarray(record.get("labels"))
    if (not len(matrix) or labels.shape != (len(matrix),) or not np.isin(labels, (0, 1)).all()
            or int(labels.sum()) > 1):
        raise ValueError("Each nonempty candidate group needs aligned binary labels and at most one positive")
    keys = [row["key"] for row in features["candidates"]]
    if any(not isinstance(key, str) or not key for key in keys) or len(set(keys)) != len(keys):
        raise ValueError("Ranker candidates must have unique official identities")
    _exclusions(record)
    return matrix, labels.astype(np.int32)


def _validate_group_identity(records):
    queries, molecules = set(), {}
    for row in records:
        query = row.get("query_id")
        if query in queries:
            raise ValueError("Duplicate ranking query group")
        queries.add(query)
        molecule, fold = row.get("molecule_key"), _fold(row.get("fold"))
        if molecule in molecules and molecules[molecule] != fold:
            raise ValueError("The same molecule occurs in different folds")
        molecules[molecule] = fold


def _flatten(records, *, reporting_fold=None, evaluation_mode="production_oof"):
    records = list(records)
    if not records:
        raise ValueError("No ranking training queries")
    _validate_group_identity(records)
    matrices, labels, groups = [], [], []
    excluded_common = set(range(5))
    for row in records:
        matrix, relevance = _validate_query(row)
        common = _exclusions(row)
        if reporting_fold is not None:
            if row["fold"] == reporting_fold:
                raise ValueError("Reporting-fold labels cannot enter ranker training")
            if evaluation_mode == "strict_nested" and reporting_fold not in common:
                raise ValueError("Strict nested ranker needs reporting-fold exclusions in every base model")
        matrices.append(matrix); labels.append(relevance); groups.append(len(matrix)); excluded_common &= common
    if not any(label.any() for label in labels):
        raise ValueError("All training groups lack a positive candidate; meaningful LambdaRank training is impossible")
    x, y = np.concatenate(matrices), np.concatenate(labels)
    # Includes feature bytes and training labels, never reporting-fold labels.
    digest = hashlib.sha256()
    for row, matrix, relevance in zip(records, matrices, labels):
        digest.update(_json_bytes({"query_id": row["query_id"], "molecule_key": row["molecule_key"],
                                  "fold": row["fold"], "candidate_keys": [c["key"] for c in row["features"]["candidates"]]}))
        digest.update(np.asarray(matrix, dtype="<f8").tobytes()); digest.update(np.asarray(relevance, dtype="<i4").tobytes())
    report = {"training_queries": len(records), "training_candidates": len(x),
        "positive_training_queries": int(sum(label.any() for label in labels)),
        "queries_without_truth_in_shortlist": int(sum(not label.any() for label in labels)),
        "training_folds": sorted({row["fold"] for row in records}),
        "molecular_groups": len({row["molecule_key"] for row in records}),
        "training_data_sha256": digest.hexdigest(), "shared_base_model_excluded_folds": sorted(excluded_common),
        "feature_contract": dataset_feature_contract(), "truth_candidate_injection": False}
    return x, y, groups, report


DEFAULT_PARAMS = {"objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [25],
    "lambdarank_truncation_level": 25, "label_gain": [0, 1], "learning_rate": .04,
    "num_leaves": 15, "min_data_in_leaf": 20, "feature_pre_filter": False,
    "verbosity": -1, "seed": 42, "deterministic": True, "force_col_wise": True, "num_threads": 4}


@dataclass
class LambdaRankModel:
    booster: object
    metadata: dict

    def predict(self, feature_record):
        matrix = feature_matrix(feature_record)
        if not len(matrix):
            return np.empty(0, dtype=np.float64)
        scores = np.asarray(self.booster.predict(matrix, num_threads=self.metadata["params"]["num_threads"]), dtype=np.float64)
        if scores.shape != (len(matrix),) or not np.isfinite(scores).all():
            raise ValueError("LightGBM returned invalid candidate-aligned ranking scores")
        return scores

    def rank(self, feature_record, *, top_k=25):
        if type(top_k) is not int or top_k < 1:
            raise ValueError("Positive ranking cutoff required")
        scores = self.predict(feature_record)
        candidates = feature_record["candidates"]
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], candidates[i]["key"], candidates[i]["smiles"]))
        return [{**candidates[i], "lgbm_score": float(scores[i])} for i in order[:top_k]]

    def save(self, directory):
        directory = Path(directory)
        model_bytes = self.booster.model_to_string().encode("utf-8")
        metadata = {**self.metadata, "model_sha256": _sha(model_bytes)}
        metadata_bytes = _json_bytes(metadata)
        manifest = {"format": FORMAT, "model": "model.txt", "metadata": "metadata.json",
            "model_sha256": _sha(model_bytes), "metadata_sha256": _sha(metadata_bytes),
            "feature_schema_sha256": dataset_feature_contract()["schema_sha256"]}
        payloads = {"model.txt": model_bytes, "metadata.json": metadata_bytes, "manifest.json": _json_bytes(manifest)}
        if directory.exists() and any(directory.iterdir()):
            if all((directory / name).is_file() and (directory / name).read_bytes() == data for name, data in payloads.items()):
                return manifest
            raise FileExistsError("Ranker export already contains different or partial model artifacts")
        directory.mkdir(parents=True, exist_ok=True)
        for name in ("model.txt", "metadata.json", "manifest.json"):
            _atomic(directory / name, payloads[name])
        return manifest


def _fit(records, *, reporting_fold, evaluation_mode, params=None, num_boost_round=300):
    if type(num_boost_round) is not int or num_boost_round < 1:
        raise ValueError("Positive LightGBM boosting rounds required")
    if evaluation_mode not in {"strict_nested", "exploratory_level2_crossfit", "production_oof"}:
        raise ValueError("Explicit supported ranker evaluation mode required")
    parameters = {**DEFAULT_PARAMS, **(params or {})}
    if parameters["objective"] != "lambdarank" or parameters["metric"] != "ndcg":
        raise ValueError("Stage4 ranker objective/metric must remain lambdarank/ndcg")
    if type(parameters.get("num_threads")) is not int or parameters["num_threads"] < 1:
        raise ValueError("Positive LightGBM thread limit required")
    if list(parameters.get("label_gain", [])) != [0, 1]:
        raise ValueError("Binary candidate relevance requires label_gain=[0,1]")
    x, y, groups, report = _flatten(records, reporting_fold=reporting_fold, evaluation_mode=evaluation_mode)
    import lightgbm as lgb
    dataset = lgb.Dataset(x, label=y, group=groups, feature_name=list(FEATURE_NAMES), free_raw_data=True)
    booster = lgb.train(parameters, dataset, num_boost_round=num_boost_round)
    metadata = {"format": FORMAT, "schema_version": SCHEMA_VERSION, "feature_names": list(FEATURE_NAMES),
        "lightgbm_version": lgb.__version__, "params": parameters, "boosting_rounds_requested": num_boost_round,
        "boosting_rounds_completed": booster.current_iteration(), "reporting_fold": reporting_fold,
        "evaluation_mode": evaluation_mode, "strict_nested": evaluation_mode == "strict_nested",
        "level2_crossfit_unbiased": evaluation_mode == "strict_nested",
        "target_fold_labels_used_for_fit": 0 if reporting_fold is not None else None,
        "early_stopping_on_reporting_labels": False, "training": report,
        "caveat": CROSSFIT_CAVEAT if evaluation_mode == "exploratory_level2_crossfit" else None,
        "metric_scope": "Model fit only; no held-out metric is implied by this training report"}
    return LambdaRankModel(booster, metadata)


def fit_fold_ranker(queries, reporting_fold, *, evaluation_mode="strict_nested", params=None, num_boost_round=300):
    """Fit four folds only; reporting labels are not read by the training path."""
    reporting_fold = _fold(reporting_fold)
    if evaluation_mode not in {"strict_nested", "exploratory_level2_crossfit"}:
        raise ValueError("Fold fitting needs strict nested or explicitly exploratory level2 mode")
    queries = list(queries)
    # Checking only group/fold metadata does not inspect target-fold labels.
    _validate_group_identity(queries)
    training = [row for row in queries if _fold(row["fold"]) != reporting_fold]
    return _fit(training, reporting_fold=reporting_fold, evaluation_mode=evaluation_mode,
                params=params, num_boost_round=num_boost_round)


def fit_production_ranker(queries, *, params=None, num_boost_round=300, require_all_folds=True):
    queries = list(queries)
    if require_all_folds and {row.get("fold") for row in queries} != set(range(5)):
        raise ValueError("Production ranker training requires OOF queries from all five folds")
    return _fit(queries, reporting_fold=None, evaluation_mode="production_oof", params=params,
                num_boost_round=num_boost_round)


def load_ranker(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("format") != FORMAT or manifest.get("model") != "model.txt" or manifest.get("metadata") != "metadata.json":
        raise ValueError("Unsupported ranker manifest")
    model_bytes, metadata_bytes = (directory / "model.txt").read_bytes(), (directory / "metadata.json").read_bytes()
    if _sha(model_bytes) != manifest["model_sha256"] or _sha(metadata_bytes) != manifest["metadata_sha256"]:
        raise ValueError("Ranker model or metadata artifact hash mismatch")
    metadata = json.loads(metadata_bytes)
    if (metadata.get("format") != FORMAT or metadata.get("schema_version") != SCHEMA_VERSION
            or metadata.get("feature_names") != list(FEATURE_NAMES)
            or manifest.get("feature_schema_sha256") != dataset_feature_contract()["schema_sha256"]
            or metadata.get("model_sha256") != manifest["model_sha256"]):
        raise ValueError("Ranker feature schema or model binding mismatch")
    import lightgbm as lgb
    booster = lgb.Booster(model_str=model_bytes.decode("utf-8"))
    if booster.feature_name() != list(FEATURE_NAMES):
        raise ValueError("LightGBM model's actual feature names differ from its contract")
    return LambdaRankModel(booster, metadata)


def reciprocal_rank(query, scores, *, top_k=25):
    matrix, labels = _validate_query(query)
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (len(matrix),) or not np.isfinite(scores).all():
        raise ValueError("Ranking metric needs finite candidate-aligned scores")
    candidates = query["features"]["candidates"]
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], candidates[i]["key"], candidates[i]["smiles"]))
    return next((1. / rank for rank, index in enumerate(order[:top_k], 1) if labels[index]), 0.)


def crossfit_predict(queries, *, evaluation_mode="strict_nested", params=None, num_boost_round=300):
    """Five ranker fits; return genuine held-out predictions with honest scope."""
    queries = list(queries)
    if {row.get("fold") for row in queries} != set(range(5)):
        raise ValueError("Crossfit ranking needs all five reporting folds")
    models, predictions, details = {}, {}, []
    for fold in range(5):
        model = fit_fold_ranker(queries, fold, evaluation_mode=evaluation_mode, params=params, num_boost_round=num_boost_round)
        models[fold] = model
        for query in queries:
            if query["fold"] != fold:
                continue
            _validate_query(query)
            scores = model.predict(query["features"])
            predictions[query["query_id"]] = scores
            details.append({"query_id": query["query_id"], "fold": fold, "rr": reciprocal_rank(query, scores)})
    return models, predictions, {"status": "STAGE4_LGBM_CROSSFIT_EVALUATED", "molecules": len(details),
        "mrr_at_25": sum(row["rr"] for row in details) / len(details), "details": details,
        "evaluation_mode": evaluation_mode, "strict_nested": evaluation_mode == "strict_nested",
        "level2_crossfit_unbiased": evaluation_mode == "strict_nested", "truth_candidate_injection": False,
        "caveat": CROSSFIT_CAVEAT if evaluation_mode == "exploratory_level2_crossfit" else None}
