"""Five outer-fold deployment with score averaging and batched GPU inference.

These are the five actual OOF checkpoints, not all-clean production models.
Level-2 crossfit scores remain exploratory because the base training contexts
are ordinary outer folds rather than strict nested exclusions.
"""
from __future__ import annotations
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time

MODEL_SCOPE = "5fold_ensemble"
OUTER_STATUS = "STAGE3_OUTER_OOF_LEVEL2_CROSSFIT_EVALUATED"
FEATURES = ("stage2", "cosine", "fingerprint", "formula", "np_prior")


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""): h.update(block)
    return h.hexdigest()


def _metric(value):
    if (value.get("overall", {}).get("molecules") != 1250
            or value.get("natural_products", {}).get("molecules") != 250
            or set(value.get("by_fold", {})) != set(map(str, range(5)))
            or any(value["by_fold"][str(i)].get("molecules") != 250 for i in range(5))
            or set(value.get("by_class", {})) != {"1", "2", "3"}
            or sum(item.get("molecules", 0) for item in value.get("by_class", {}).values()) != 1250):
        raise ValueError("Five-fold deployment needs complete 1250/250 actual outer OOF metrics")
    for item in [value["overall"], value["natural_products"], *value.get("by_class", {}).values(), *value["by_fold"].values()]:
        if not isinstance(item.get("mrr_at_25"), (int, float)) or not math.isfinite(item["mrr_at_25"]) or not 0 <= item["mrr_at_25"] <= 1:
            raise ValueError("Invalid actual outer OOF metric")
    return {key: value[key] for key in ("overall", "natural_products", "by_class", "by_fold", "coverage") if key in value}


def validate_ensemble_evaluation_reports(cv_path, formula_path):
    cv, formula = json.loads(Path(cv_path).read_text()), json.loads(Path(formula_path).read_text())
    if (cv.get("status") != OUTER_STATUS or cv.get("full_five_fold_cv_completed") is not True
            or cv.get("nested_fusion_completed") is not False
            or cv.get("strict_nested_fusion_completed") is not False
            or cv.get("fusion_method") != "level2_crossfit_other_four_outer_folds"
            or cv.get("synthetic") is True):
        raise ValueError("Deployment requires the honest actual five-outer-fold evaluation report")
    protocol = cv.get("validation_protocol", {})
    if (protocol.get("name") != "five_outer_folds_level2_crossfit" or protocol.get("strict_nested") is not False
            or protocol.get("level2_crossfit_unbiased") is not False
            or protocol.get("target_fold_labels_used_for_its_fusion_fit") != 0):
        raise ValueError("Exploratory level-2 evaluation must retain its actual validation limitations")
    hashes = ("raw_train_sha256", "metadata_sha256", "candidate_db_manifest_sha256", "stage2_index_manifest_sha256")
    for key in hashes:
        value = cv.get(key, "")
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("Outer OOF report lacks input hash: " + key)
    contexts = cv.get("checkpoints", [])
    if len(contexts) != 5 or {(entry.get("outer_fold"), entry.get("query_fold")) for entry in contexts} != {(None, i) for i in range(5)}:
        raise ValueError("Deployment requires exactly five actual outer NN/CF contexts")
    context_proofs, formulas = [], {}
    for entry in contexts:
        fold = entry["query_fold"]
        row = {"outer_fold": None, "query_fold": fold}
        for kind in ("retriever", "formula"):
            proof = entry.get(kind, {})
            if (proof.get("excluded_training_folds") != [fold]
                    or any(proof.get(key) != cv[key] for key in ("metadata_sha256", "raw_train_sha256"))
                    or len(proof.get("checkpoint_sha256", "")) != 64
                    or proof.get("purpose") == "production_all_clean"):
                raise ValueError("Outer deployment checkpoint/data/fold binding mismatch")
            if kind == "formula" and (proof.get("formal_training_completed") is not True or proof.get("optimizer_steps", 0) < 1):
                raise ValueError("Outer deployment FormulaNet was not formally trained")
            row[kind + "_checkpoint_sha256"] = proof["checkpoint_sha256"]
        formulas[str(fold)] = entry["formula"]
        context_proofs.append(row)
    contrasts = {}
    for name in ("original", "expanded"):
        source = cv.get("candidate_contrasts", {}).get(name, {})
        level2 = _metric(source.get("ablations", {}).get("level2_crossfit", {}))
        fixed = _metric(source.get("ablations", {}).get("fixed_prior", {}))
        contrasts[name] = {**level2, "level2_crossfit": level2, "fixed_prior": fixed}
    bindings = formula.get("checkpoint_provenance_by_fold", {})
    if (formula.get("full_five_fold_formula_cv_completed") is not True
            or formula.get("truth_candidate_injection") is not False
            or formula.get("enumeration_failures_counted_as_misses") is not True
            or formula.get("metrics", {}).get("molecules") != 1250
            or set(bindings) != set(map(str, range(5)))
            or set(formula.get("per_fold", {})) != set(map(str, range(5)))):
        raise ValueError("Deployment requires actual complete five-fold FormulaNet recall")
    for fold, binding in bindings.items():
        if (binding.get("checkpoint_sha256") != formulas[fold]["checkpoint_sha256"]
                or binding.get("excluded_training_folds") != [int(fold)]
                or any(binding.get(key) != cv[key] for key in ("metadata_sha256", "raw_train_sha256"))
                or binding.get("formal_training_completed") is not True or binding.get("optimizer_steps", 0) < 1
                or formula["per_fold"][fold].get("molecules") != 250):
            raise ValueError("Formula recall belongs to different outer checkpoints")
    for key in ("top_1", "top_5", "top_10"):
        if not isinstance(formula["metrics"].get(key), (int, float)) or not 0 <= formula["metrics"][key] <= 1:
            raise ValueError("Invalid actual outer formula recall")
    return {"status": OUTER_STATUS, "model_scope": MODEL_SCOPE,
        "evaluation_model_scope": "single_held_out_pair_per_outer_fold", "deployment_model_scope": MODEL_SCOPE,
        "strict_nested_fusion_completed": False,
        "validation_protocol": cv.get("validation_protocol", {}), "level2_crossfit_unbiased": False,
        "cv_selection_report_sha256": _sha(cv_path), "formula_cv_report_sha256": _sha(formula_path),
        "raw_train_sha256": cv["raw_train_sha256"], "metadata_sha256": cv["metadata_sha256"],
        "candidate_db_manifest_sha256_at_cv": cv["candidate_db_manifest_sha256"],
        "stage2_index_manifest_sha256": cv["stage2_index_manifest_sha256"],
        "candidate_contrasts": contrasts, "formula_recall": formula["metrics"],
        "formula_checkpoint_provenance_by_fold": bindings,
        "checkpoint_contexts": context_proofs, "per_query_data_distributed": False}


def ensemble_fusion_config(cv_path):
    cv = json.loads(Path(cv_path).read_text())
    weights = cv.get("candidate_contrasts", {}).get("expanded", {}).get("fusion_weights", {})
    if set(weights) != set(map(str, range(5))):
        raise ValueError("Five-fold deployment needs five recorded level-2 fusion vectors")
    averaged = dict.fromkeys(FEATURES, 0.)
    for fold in map(str, range(5)):
        values = weights[fold]
        if set(values) != set(FEATURES) or any(not math.isfinite(float(x)) or x < 0 for x in values.values()) or sum(values.values()) <= 0:
            raise ValueError("Invalid level-2 deployment fusion weights")
        for key in FEATURES: averaged[key] += float(values[key]) / sum(values.values()) / 5
    return {"selection_method": "mean_of_five_outer_level2_crossfit_weights", "weights": averaged,
        "model_scope": MODEL_SCOPE, "cv_selection_report_sha256": _sha(cv_path),
        "strict_nested_fusion_completed": False, "level2_crossfit_unbiased": False}


class EnsembleRetriever:
    def __init__(self, predictors, providers, *, query_batch_size=16, candidate_batch_size=512):
        if len(predictors) != 5 or len(providers) != 5:
            raise ValueError("Deployment requires all five actual retrieval towers and indices")
        self.predictors, self.providers = predictors, providers
        self.query_batch_size, self.candidate_batch_size = query_batch_size, candidate_batch_size
        self.runtime = {"oom_retries": 0, "minimum_query_batch_limit": query_batch_size,
                        "minimum_candidate_batch_limit": candidate_batch_size}
        self.provenance = {"model_scope": MODEL_SCOPE, "folds": [p.provenance for p in predictors],
                           "fusion": "mean_candidate_scores", "denominator": 5}
    def score_many(self, groups, candidates, *, prepared_graphs=None):
        return self._score_many(groups, candidates, self.query_batch_size, self.candidate_batch_size, prepared_graphs)
    def _score_many(self, groups, candidates, query_batch_size, candidate_batch_size, prepared_graphs=None):
        import numpy as np
        import torch
        from src.pipeline.stage3_gpu_scoring import score_retriever_many
        total = [np.zeros((len(rows), 2), dtype=np.float64) for rows in candidates]
        failed = False
        try:
            for predictor, provider in zip(self.predictors, self.providers):
                current = score_retriever_many(predictor, groups, candidates,
                    query_batch_size=query_batch_size, candidate_batch_size=candidate_batch_size,
                    molecular_provider=provider, prepared_graphs=prepared_graphs)
                for i, scores in enumerate(current):
                    if scores.shape != total[i].shape: raise ValueError("Five-fold retrieval candidate rows changed")
                    total[i] += scores / 5
        except torch.cuda.OutOfMemoryError:
            failed = True
        if failed:
            # Leave the exception scope before retrying so failed GPU frames
            # are released. Every subbatch still scores every model/candidate.
            self.runtime["oom_retries"] += 1
            torch.cuda.empty_cache()
            if len(groups) > 1:
                middle = len(groups) // 2
                reduced = min(query_batch_size, max(1, middle))
                self.query_batch_size = min(self.query_batch_size, reduced)
                self.runtime["minimum_query_batch_limit"] = min(self.runtime["minimum_query_batch_limit"], reduced)
                left = prepared_graphs[:middle] if prepared_graphs is not None else None
                right = prepared_graphs[middle:] if prepared_graphs is not None else None
                return (self._score_many(groups[:middle], candidates[:middle], reduced, candidate_batch_size, left)
                        + self._score_many(groups[middle:], candidates[middle:], reduced, candidate_batch_size, right))
            if candidate_batch_size > 1:
                reduced = max(1, candidate_batch_size // 2)
                self.candidate_batch_size = min(self.candidate_batch_size, reduced)
                self.runtime["minimum_candidate_batch_limit"] = min(self.runtime["minimum_candidate_batch_limit"], reduced)
                return self._score_many(groups, candidates, 1, reduced, prepared_graphs)
            raise RuntimeError("GPU memory cannot hold one query/candidate for the fixed five-model ensemble")
        return total
    def score(self, group, candidates):
        return self.score_many([group], [candidates])[0]


class EnsembleFormula:
    def __init__(self, predictors, *, batch_size=16, workers=1):
        if len(predictors) != 5: raise ValueError("Deployment requires five actual FormulaNet models")
        self.predictors, self.batch_size, self.workers = predictors, batch_size, workers
        self.runtime = {"oom_retries": 0, "minimum_batch_limit": batch_size}
        self.provenance = {"model_scope": MODEL_SCOPE, "folds": [p.provenance for p in predictors],
                           "fusion": "mean_probabilities_with_failed_models_zero", "denominator": 5}
    def predict_many(self, groups):
        from src.pipeline.stage3_batched_formula import prepare_formula_many, predict_formula_many
        prepared = prepare_formula_many(self.predictors[0].config, groups, workers=self.workers)
        import torch
        while True:
            failed = False
            try:
                results = [predict_formula_many(p, groups, batch_size=self.batch_size, workers=self.workers, prepared=prepared)
                           for p in self.predictors]
            except torch.cuda.OutOfMemoryError:
                failed = True
            if not failed: break
            self.runtime["oom_retries"] += 1
            torch.cuda.empty_cache()
            if self.batch_size <= 1:
                raise RuntimeError("GPU memory cannot hold one query for the fixed five-formula-model ensemble")
            self.batch_size = max(1, self.batch_size // 2)
            self.runtime["minimum_batch_limit"] = min(self.runtime["minimum_batch_limit"], self.batch_size)
        merged = []
        for index in range(len(groups)):
            probabilities, statuses = {}, []
            for rows in results:
                prediction = rows[index]; statuses.append(prediction["status"])
                if prediction["status"] == "ok":
                    for key, value in prediction["probabilities"].items():
                        probabilities[key] = probabilities.get(key, 0.) + float(value) / 5
            merged.append({"status": "ok" if any(status == "ok" for status in statuses) else "all_ensemble_models_failed",
                "probabilities": probabilities, "diagnostics": {"ensemble_denominator": 5,
                "model_statuses": statuses, "successful_models": sum(status == "ok" for status in statuses)}})
        return merged
    def predict(self, group):
        return self.predict_many([group])[0]


def _prepared_batches(groups, originals, retriever, *, expanded_database, stage2_predictor,
                      identity_cache, query_batch_size, preparation_root=None, preparation_workers=0,
                      preparation_output_directory=None):
    if preparation_root is None:
        from src.pipeline.stage3_gpu_scoring import prepare_query_features
        for start in range(0, len(groups), query_batch_size):
            batch = groups[start:start + query_batch_size]
            yield batch, [prepare_query_features(group.drop("molecule_id").to_dicts(), originals, None,
                retriever_provenance=retriever.provenance, expanded_database=expanded_database,
                stage2_predictor=stage2_predictor, identity_cache=identity_cache) for group in batch]
        return
    from itertools import islice
    from src.inference.stage3_deployment_preparation import iter_deployment_prepared_queries
    queries = [(group["molecule_id"][0], group.drop("molecule_id").to_dicts()) for group in groups]
    prepared = iter_deployment_prepared_queries(preparation_root, queries, workers=preparation_workers,
                                                output_directory=preparation_output_directory)
    try:
        for start in range(0, len(groups), query_batch_size):
            batch = groups[start:start + query_batch_size]
            rows = list(islice(prepared, len(batch)))
            if [row[0] for row in rows] != [group["molecule_id"][0] for group in batch]:
                raise ValueError("Deployment CPU workers changed actual query IDs or ordering")
            yield batch, [row[1] for row in rows]
        sentinel = object()
        if next(prepared, sentinel) is not sentinel:
            raise ValueError("Deployment CPU workers returned additional queries")
    finally:
        prepared.close()


def run_ensemble_offline_inference(test_path, output_path, originals, retriever, formula, *, weights,
        expanded_database, stage2_predictor, identity_cache=None, query_batch_size=16,
        max_runtime_seconds=30600., expected_molecules=None, preparation_root=None, preparation_workers=0,
        preparation_output_directory=None):
    import polars as pl
    import pyarrow.parquet as pq
    import torch
    from src.pipeline.stage2 import OBSERVED_COLUMNS
    from src.pipeline.stage3 import FORBIDDEN_QUERY_FIELDS
    from src.pipeline.stage3_evaluation import rank_feature_rows
    from src.pipeline.stage3_gpu_scoring import finalize_query_features
    from src.inference.submission import write_submission
    if type(query_batch_size) is not int or query_batch_size < 1 or not 0 < max_runtime_seconds < 32400:
        raise ValueError("GPU ensemble needs positive batch size and a runtime budget below nine hours")
    if not torch.cuda.is_available(): raise RuntimeError("Five-fold deployment requires actual CUDA inference")
    started = time.monotonic()
    columns = [name for name in OBSERVED_COLUMNS if name in pq.read_schema(test_path).names]
    if (not {"molecule_id", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "adduct"} <= set(columns)
            or FORBIDDEN_QUERY_FIELDS.intersection(columns)):
        raise ValueError("Invalid observed-only actual test projection")
    queries = pl.read_parquet(test_path, columns=columns)
    if queries.is_empty() or queries.schema["molecule_id"] != pl.String or queries["molecule_id"].null_count():
        raise ValueError("Actual test IDs must be nonempty strings")
    groups = queries.partition_by("molecule_id", maintain_order=True)
    expected_ids = [group["molecule_id"][0] for group in groups]
    if expected_molecules is not None and len(groups) != expected_molecules:
        raise ValueError("Actual test molecule count differs from the requested rehearsal")
    predictions, failures, batches = [], 0, 0
    model_statuses, success_counts = [Counter() for _ in range(5)], Counter()
    prepared_batches = _prepared_batches(groups, originals, retriever, expanded_database=expanded_database,
        stage2_predictor=stage2_predictor, identity_cache=identity_cache, query_batch_size=query_batch_size,
        preparation_root=preparation_root, preparation_workers=preparation_workers,
        preparation_output_directory=preparation_output_directory)
    try:
        for batch, prepared in prepared_batches:
            if time.monotonic() - started >= max_runtime_seconds: raise TimeoutError("GPU ensemble inference budget exceeded")
            spectra = [item.spectra for item in prepared]
            graph_payloads = [getattr(item, "graph_features", None) for item in prepared]
            if any(payload is not None for payload in graph_payloads):
                if any(payload is None for payload in graph_payloads):
                    raise ValueError("CPU preparation returned partial mechanical graph coverage")
                neural = retriever.score_many(spectra, [item.candidates for item in prepared], prepared_graphs=graph_payloads)
            else:
                neural = retriever.score_many(spectra, [item.candidates for item in prepared])
            formulas = formula.predict_many(spectra)
            if len(neural) != len(batch) or len(formulas) != len(batch):
                raise ValueError("Batched ensemble outputs changed actual query alignment")
            for group, item, scores, result in zip(batch, prepared, neural, formulas):
                features = finalize_query_features(item, scores, formula_prediction=result,
                    formula_provenance=formula.provenance, retriever_provenance=retriever.provenance)
                guesses = rank_feature_rows(features, weights)
                if not guesses: raise ValueError("GPU ensemble produced no valid candidates")
                predictions.append({"molecule_id": group["molecule_id"][0], "smiles": ";".join(guesses)})
                failures += result["status"] != "ok"
                statuses = result.get("diagnostics", {}).get("model_statuses", [])
                if len(statuses) == 5:
                    for counter, status in zip(model_statuses, statuses): counter[status] += 1
                    success_counts[str(sum(status == "ok" for status in statuses))] += 1
            batches += 1
            print(json.dumps({"event": "gpu_ensemble_inference", "completed_molecules": len(predictions),
                "test_molecules": len(groups), "query_batches": batches, "elapsed_seconds": time.monotonic() - started}), flush=True)
    finally:
        prepared_batches.close()
    validation = write_submission(pl.DataFrame(predictions), expected_ids, output_path)
    elapsed = time.monotonic() - started
    if elapsed >= max_runtime_seconds: raise TimeoutError("GPU ensemble inference and validation budget exceeded")
    return {"status": "STAGE3_OFFLINE_INFERENCE_COMPLETED", "model_scope": MODEL_SCOPE,
        "test_spectra": queries.height, "test_molecules": len(groups), "elapsed_seconds": elapsed,
        "runtime_budget_seconds": max_runtime_seconds, "submission_validation": validation,
        "formula_failure_queries": failures, "query_batches": batches, "query_batch_size": query_batch_size,
        "formula_ensemble_status_counts_by_fold": {str(i): dict(count) for i, count in enumerate(model_statuses)},
        "formula_ensemble_successful_models_distribution": dict(success_counts),
        "inference_device": "cuda", "gpu_name": torch.cuda.get_device_name(),
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(), "network_isolation_verified": False,
        "production_cv_blacklist_loaded": False, "kaggle_submitted": False}
