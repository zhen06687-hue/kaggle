#!/usr/bin/env python3
"""Five outer-fold GPU evaluation with fixed-prior and exploratory level-2 fusion.

Input is a JSON manifest, documented by --example. All large feature caches stay
under --output (the AutoDL persistent data disk). No Kaggle submission is made.
Legacy complete contexts require verified adoption; incomplete contexts restart.
No nested-CV or production-training completion is claimed by this protocol.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from collections import defaultdict
import csv
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

EXECUTION_STARTED = time.monotonic()
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import polars as pl
from src.pipeline.stage3 import write_json
from src.pipeline.stage3_evaluation import (
    FoldCandidatePolicy, OriginalCandidateCatalogue, RetrieverPredictor, VerifiedEvaluationIdentityCache,
    collect_query_features, load_query_groups, query_np_flags, summarize_oof,
    tune_nested_fusion, validate_checkpoint_provenance,
)
from src.chemistry.official_identity import canonicalize_smiles_to_ik14
from src.utils.artifacts import sha256_file

EXAMPLE = {
    "raw_train": "/root/autodl-tmp/casmi26/raw/train.parquet",
    "metadata": "/root/autodl-tmp/casmi26/processed/clean_train_meta.parquet",
    "identity_cache": "/root/autodl-tmp/casmi26/identity_cache",
    "cv_root": "/root/autodl-tmp/casmi26/cv_splits",
    "candidate_db": "/root/autodl-tmp/casmi26/candidate_db",
    "stage2_index": "/root/autodl-tmp/casmi26/stage2/index",
    "stage2_fold_configs": "/root/autodl-tmp/casmi26/stage2/fold_configs.json",
    "folds": [{"fold": 0, "checkpoint": "models/fold_0/retriever_weights.pt",
               "training_audit": "models/fold_0/fold_training_audit.json",
               "formula_checkpoint": None}],
    "note": "Supply all 5 outer folds plus --feature-snapshot. Old nested entries may remain as historical inventory but are never scheduled by the revised protocol. Relative paths resolve against this manifest's directory."
}


class EvaluationRunner:
    def __init__(self, specification, manifest_directory, *, output, device="cpu"):
        self.spec = specification
        self.base, self.output, self.device = Path(manifest_directory), Path(output), device
        self._mechanical_cache_config = None
        self.configure_mechanical_graph_cache()
        self.raw = self.path(specification["raw_train"])
        self.metadata = self.path(specification["metadata"])
        self.cv = self.path(specification["cv_root"])
        self.raw_sha256, self.metadata_sha256 = sha256_file(self.raw), sha256_file(self.metadata)
        self.configure_identity_cache()
        self.checkpoint_provenance = []
        from src.retrieval.candidate_db import CandidateDB
        self.database = CandidateDB(self.path(specification["candidate_db"]), verify_hashes=True)
        if self.database.manifest.get("development_record_limit") is not None:
            raise ValueError("Development-limited candidate catalog cannot be a full Stage3 evaluation")
        from src.retrieval.spectral_library import SpectrumLibrary
        self.stage2_index_path = self.path(specification["stage2_index"])
        self.stage2_library = SpectrumLibrary(self.stage2_index_path)
        self.stage2_configs = json.loads(self.path(specification["stage2_fold_configs"]).read_text())
        self._originals, self._groups, self._truth, self._np = {}, {}, {}, {}
        self._stage2_predictions = {}
        self._stage2_contexts, self._validation_keys = {}, {}
        self._reference_masks, self._legacy_candidate_keys = {}, {}
        self.output.mkdir(parents=True, exist_ok=True)

    def path(self, value):
        path = Path(value)
        return path if path.is_absolute() else self.base / path

    def configure_identity_cache(self):
        directory = self.spec.get("identity_cache")
        self.identity_cache = (VerifiedEvaluationIdentityCache(self.path(directory), self.metadata)
                               if directory else None)

    def identity_cache_report(self):
        cache = getattr(self, "identity_cache", None)
        return cache.report() if cache is not None else None

    def configure_mechanical_graph_cache(self):
        """Opt in once to immutable CPU features; fold weights remain separate."""
        directory = self.spec.get("mechanical_graph_cache")
        if directory is None and "graph_cache_size" not in self.spec:
            return
        from src.models.jestr_mist_retriever import (
            configure_molecular_graph_cache, configure_molecular_graph_disk_cache,
            molecular_graph_cache_info, molecular_graph_disk_cache_info,
        )
        capacity = self.spec.get("graph_cache_size", 300000)
        configure_molecular_graph_cache(maxsize=capacity, preserve_existing=True)
        self._mechanical_cache_config = {"graph_cache_size": capacity,
            "initial_lru": molecular_graph_cache_info()._asdict()}
        if directory is not None:
            path = self.path(directory).resolve()
            # GraphByteCache verifies exact helper/schema/RDKit bindings and
            # every returned row digest; no learned tensors are cached.
            configure_molecular_graph_disk_cache(path, read_only=True)
            self._mechanical_cache_config.update(directory=str(path), read_only=True,
                initial_disk=molecular_graph_disk_cache_info())
            manifest = path / "prebuild_manifest.json"
            if manifest.is_file():
                self._mechanical_cache_config["prebuild_manifest_sha256"] = sha256_file(manifest)

    def mechanical_cache_report(self):
        if self._mechanical_cache_config is None:
            return None
        from src.models.jestr_mist_retriever import molecular_graph_cache_info, molecular_graph_disk_cache_info
        report = dict(self._mechanical_cache_config)
        report["final_lru"] = molecular_graph_cache_info()._asdict()
        report["lru_delta"] = {name: report["final_lru"][name] - report["initial_lru"][name]
                               for name in ("hits", "misses")}
        if "initial_disk" in report:
            report["final_disk"] = molecular_graph_disk_cache_info()
            report["disk_delta"] = {name: report["final_disk"][name] - report["initial_disk"][name]
                                    for name in ("hits", "misses", "writes")}
        report.update(learned_features_cached=False, fold_roles_used=False)
        return report

    def originals(self, fold):
        if fold not in self._originals:
            self._originals[fold] = OriginalCandidateCatalogue(
                self.cv / f"fold_{fold}" / "candidate_structures.parquet",
                identity_cache=getattr(self, "identity_cache", None))
        return self._originals[fold]

    def queries(self, fold):
        if not self._groups:
            # Read the 3GB raw file once for all requested folds. Prefix temporary
            # group IDs to avoid joining coincident IDs across fold manifests.
            targets = {int(e["fold"]) for e in self.spec.get("folds", [])}
            targets |= {int(e["query_fold"]) for e in self.spec.get("nested", [])}
            manifests, names = [], {}
            for selected_fold in sorted(targets):
                frame = pl.read_parquet(self.cv / f"fold_{selected_fold}" / "query_indices.parquet")
                ids = frame["molecule_id"].unique().to_list()
                mapping = {mid: f"{selected_fold}:{mid}" for mid in ids}
                names[selected_fold] = mapping
                manifests.append(frame.with_columns(pl.col("molecule_id").replace_strict(mapping).alias("molecule_id")))
            combined = pl.concat(manifests, how="vertical_relaxed")
            groups = load_query_groups(self.raw, combined)
            natural = query_np_flags(self.metadata, combined)
            for selected_fold, mapping in names.items():
                self._groups[selected_fold] = {mid: groups[token] for mid, token in mapping.items()}
                self._np[selected_fold] = {mid: natural[token] for mid, token in mapping.items()}
                self._truth[selected_fold] = pl.read_parquet(self.cv / f"fold_{selected_fold}" / "ground_truth.parquet").to_dicts()
                if set(self._groups[selected_fold]) != {row["molecule_id"] for row in self._truth[selected_fold]}:
                    raise ValueError("Query and ground-truth molecule IDs differ")
        return self._groups[fold], self._truth[fold], self._np[fold]

    def validation_keys(self, fold):
        if fold not in self._validation_keys:
            truth = pl.read_parquet(self.cv / f"fold_{fold}" / "ground_truth.parquet")
            legacy = set(truth["tautomer_inchikey14"].to_list())
            aliases = pl.read_parquet(self.metadata, columns=["tautomer_inchikey14", "normalized_smiles"])
            smiles = aliases.filter(pl.col("tautomer_inchikey14").is_in(list(legacy)))["normalized_smiles"].unique().to_list()
            cache = getattr(self, "identity_cache", None)
            identity = canonicalize_smiles_to_ik14 if cache is None else cache.official_key
            official = {identity(s) for s in smiles + truth["normalized_smiles"].to_list()}
            if None in official or "" in official:
                raise ValueError("Invalid outer validation identity alias")
            self._validation_keys[fold] = legacy, official
        return self._validation_keys[fold]

    def reference_mask(self, fold):
        if fold not in self._reference_masks:
            ids = pl.read_parquet(self.cv / f"fold_{fold}" / "reference_indices.parquet")["row_id"].to_numpy()
            self._reference_masks[fold] = self.stage2_library.prepare_reference_mask(ids)
        return self._reference_masks[fold]

    def legacy_candidate_keys(self, fold):
        if fold not in self._legacy_candidate_keys:
            frame = pl.read_parquet(self.cv / f"fold_{fold}" / "candidate_structures.parquet", columns=["tautomer_inchikey14"])
            self._legacy_candidate_keys[fold] = set(frame["tautomer_inchikey14"].to_list())
        return self._legacy_candidate_keys[fold]

    def stage2_predictor(self, query_fold, outer_fold, molecule_id):
        from src.pipeline.stage2 import collect_molecule_features, rank_feature_candidates, configuration
        context = (outer_fold, query_fold)
        if context not in self._stage2_contexts:
            allowed = self.reference_mask(query_fold)
            candidate_keys = self.legacy_candidate_keys(query_fold)
            if outer_fold is not None:
                allowed = allowed & self.reference_mask(outer_fold)
                outer_keys, _ = self.validation_keys(outer_fold)
                allowed &= ~self.stage2_library.metadata["tautomer_inchikey14"].is_in(list(outer_keys)).to_numpy()
                candidate_keys = (candidate_keys & self.legacy_candidate_keys(outer_fold)) - outer_keys
                # The reporting fold's Stage2 fit excluded all reporting-fold
                # labels. Reuse it for its inner feature contexts; an inner
                # fold's own config may have been tuned with reporting labels.
                config = configuration(self.stage2_configs[str(outer_fold)])
            else:
                config = self.stage2_configs[str(query_fold)]
            self._stage2_contexts[context] = allowed, candidate_keys, {**config, "top_k": 2**31 - 1}
        allowed, candidate_keys, config = self._stage2_contexts[context]
        marker = (outer_fold, query_fold, molecule_id)
        def predict(observed):
            if marker not in self._stage2_predictions:
                features = collect_molecule_features(observed, self.stage2_library, allowed,
                    candidate_keys=candidate_keys, config=config, enable_analog=True)
                ranked = rank_feature_candidates(features, config=config, variant="entropy_multi_analog")
                for row in ranked:
                    if row.get("parent_score") is not None:
                        row["candidate_origin"] = "generated_from_allowed_reference_parent"
                self._stage2_predictions[marker] = ranked
            return self._stage2_predictions[marker]
        return predict

    def collect(self, entry, *, outer_fold=None):
        fold = int(entry["fold"] if outer_fold is None else entry["query_fold"])
        excluded = [fold] if outer_fold is None else sorted([fold, int(outer_fold)])
        checkpoint = self.path(entry["checkpoint"])
        audit = self.path(entry["training_audit"])
        train_indices = self.path(entry["train_indices"]) if entry.get("train_indices") else None
        cache_value = entry.get("observed_cache_manifest", self.spec.get("observed_cache_manifest"))
        cache_manifest = self.path(cache_value) if cache_value else None
        provenance = validate_checkpoint_provenance(checkpoint, audit, cv_root=self.cv,
            excluded_folds=excluded, metadata_path=self.metadata, train_indices_path=train_indices,
            raw_train_path=self.raw, observed_cache_manifest_path=cache_manifest,
            known_metadata_sha256=self.metadata_sha256, known_raw_sha256=self.raw_sha256)
        retriever = RetrieverPredictor.from_checkpoint(checkpoint, provenance=provenance, device=self.device)
        formula = None
        if entry.get("formula_checkpoint"):
            from src.pipeline.stage3_formula import FormulaPredictor
            formula_checkpoint = self.path(entry["formula_checkpoint"])
            formula_audit = self.path(entry.get("formula_training_audit", entry["training_audit"]))
            formula_indices = self.path(entry["formula_train_indices"]) if entry.get("formula_train_indices") else train_indices
            formula_cache_value = entry.get("formula_observed_cache_manifest", cache_value)
            formula_cache_manifest = self.path(formula_cache_value) if formula_cache_value else None
            formula_provenance = validate_checkpoint_provenance(formula_checkpoint, formula_audit, cv_root=self.cv,
                excluded_folds=excluded, metadata_path=self.metadata, train_indices_path=formula_indices,
                raw_train_path=self.raw, observed_cache_manifest_path=formula_cache_manifest,
                known_metadata_sha256=self.metadata_sha256, known_raw_sha256=self.raw_sha256)
            formula = FormulaPredictor.from_checkpoint(formula_checkpoint, device=self.device, provenance=formula_provenance)
            trained_exclusions = set(formula.provenance.get("excluded_training_folds", []))
            if not set(excluded) <= trained_exclusions:
                raise ValueError("Formula checkpoint does not exclude reporting/inner query folds")
        self.checkpoint_provenance.append({"query_fold": fold, "outer_fold": outer_fold,
            "retriever": provenance, "formula": formula.provenance if formula is not None else None})
        extra, intersect = set(), None
        if outer_fold is not None:
            _, extra = self.validation_keys(outer_fold)
            intersect = self.originals(outer_fold).keys
        policy = FoldCandidatePolicy(self.cv / f"fold_{fold}", metadata_path=self.metadata,
                                     extra_forbidden_keys=extra, original_key_intersection=intersect,
                                     identity_cache=self.identity_cache)
        groups, truth, natural = self.queries(fold)
        result = {"original": [], "expanded": []}
        for ordinal, row in enumerate(truth, 1):
            molecule_id = row["molecule_id"]
            stage2 = self.stage2_predictor(fold, outer_fold, molecule_id)
            # Identical Stage2 generator and formula predictions in both candidate
            # coverage contrasts. Candidate catalogue changes are the sole switch.
            formula_cache = None
            if formula is not None:
                prediction = formula.predict(groups[molecule_id])
                class FrozenFormula:
                    provenance = formula.provenance
                    def predict(self, observed):
                        return prediction
                formula_cache = FrozenFormula()
            for contrast in ("original", "expanded"):
                features = collect_query_features(groups[molecule_id], self.originals(fold), policy, retriever,
                    expanded_database=self.database if contrast == "expanded" else None,
                    stage2_predictor=stage2, formula_predictor=formula_cache,
                    identity_cache=self.identity_cache)
                result[contrast].append({"fold": fold, "molecule_id": molecule_id,
                    "novelty_class": int(row["novelty_class"]), "truth_smiles": row["normalized_smiles"],
                    "is_natural_product_example": natural[molecule_id], "features": features})
            if ordinal % 25 == 0 or ordinal == len(truth):
                scope = f"outer{outer_fold}/inner{fold}" if outer_fold is not None else f"fold{fold}"
                print(f"Stage3 features: {scope} {ordinal}/{len(truth)}", flush=True)
        scope = f"outer_{outer_fold}_inner_{fold}" if outer_fold is not None else f"fold_{fold}"
        for contrast, records in result.items():
            write_json(self.output / "private_features" / f"{scope}_{contrast}.json", records)
        return result


def run(args):
    specification = json.loads(args.manifest.read_text())
    folds = specification.get("folds", [])
    if len({int(entry["fold"]) for entry in folds}) != len(folds):
        raise ValueError("Duplicate reporting checkpoint fold")
    if not args.features_only and {int(entry["fold"]) for entry in folds} != set(range(5)):
        raise ValueError("Full evaluation requires all five fold checkpoints")
    nested = specification.get("nested", [])
    pairs = {(int(e["outer_fold"]), int(e["query_fold"])) for e in nested}
    required_pairs = {(outer, inner) for outer in range(5) for inner in range(5) if inner != outer}
    if not args.features_only and not args.no_fusion and (pairs != required_pairs or len(nested) != 20):
        raise ValueError("Nested fusion requires all 20 independently excluded outer/inner checkpoints")
    runner = EvaluationRunner(specification, args.manifest.parent, output=args.output, device=args.device)
    outer_records = {"original": [], "expanded": []}
    for entry in folds:
        collected = runner.collect(entry)
        for contrast in outer_records:
            outer_records[contrast].extend(collected[contrast])
    if args.features_only:
        return {"status": "STAGE3_FEATURES_CACHED", "full_five_fold_cv_completed": False,
                "scoring_folds": sorted(int(e["fold"]) for e in folds),
                "mechanical_identity_cache": runner.identity_cache_report()}
    nested_records = {contrast: defaultdict(list) for contrast in outer_records}
    if not args.no_fusion:
        for entry in nested:
            collected = runner.collect(entry, outer_fold=int(entry["outer_fold"]))
            for contrast in outer_records:
                nested_records[contrast][int(entry["outer_fold"])].extend(collected[contrast])
    report = {"status": "STAGE3_RETRIEVAL_ABLATIONS_EVALUATED" if args.no_fusion else "STAGE3_NESTED_OOF_EVALUATED",
              "manifest_sha256": sha256_file(args.manifest), "raw_train_sha256": runner.raw_sha256,
              "metadata_sha256": runner.metadata_sha256, "full_five_fold_cv_completed": True,
              "candidate_db_manifest_sha256": sha256_file(runner.database.directory / "manifest.json"),
              "candidate_db_rows": len(runner.database),
              "stage2_index_manifest_sha256": sha256_file(runner.stage2_index_path / "manifest.json"),
              "checkpoints": runner.checkpoint_provenance,
              "formula_model_included": all(e.get("formula_checkpoint") for e in folds),
              "nested_fusion_completed": not args.no_fusion, "candidate_contrasts": {},
              "blacklist_scope": "Database candidates use exact final serialized official keys; independent fixed-rule Stage2 products are predictions and are not filtered by the truth blacklist.",
              "checkpoint_scope": "Every candidate molecular embedding is freshly encoded with that query's verified fold-specific tower; global embeddings are not reused across folds.",
              "kaggle_submitted": False}
    cache_report = runner.mechanical_cache_report()
    if cache_report is not None:
        report["mechanical_graph_cache"] = cache_report
    identity_report = runner.identity_cache_report()
    if identity_report is not None:
        report["mechanical_identity_cache"] = identity_report
    for contrast, records in outer_records.items():
        active_sets = {tuple(row["features"]["active_features"]) for row in records}
        if len(active_sets) != 1:
            raise ValueError("Scoring folds disagree on formula availability")
        ablations = {"stage2_only": {"stage2": 1.}, "cosine_only": {"cosine": 1.},
                     "fingerprint_only": {"fingerprint": 1.}, "stage3_retrieval": {"cosine": .5, "fingerprint": .4, "np_prior": .1}}
        if report["formula_model_included"]:
            ablations["formula_only"] = {"formula": 1.}
        result = {"ablations": {}, "tuning": {}}
        for name, weights in ablations.items():
            result["ablations"][name] = summarize_oof(records, {fold: weights for fold in range(5)})
        if not args.no_fusion:
            weights = {}
            for fold in range(5):
                weights[fold], result["tuning"][str(fold)] = tune_nested_fusion(
                    nested_records[contrast][fold], fold, trials=args.trials, seed=42 + fold)
            result["fusion_weights"] = weights
            result["ablations"]["nested_fusion"] = summarize_oof(records, weights)
        report["candidate_contrasts"][contrast] = result
        for ablation, metrics in result["ablations"].items():
            path = args.output / f"oof_{contrast}_{ablation}.csv"
            rows = metrics["details"]
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    write_json(args.output / "stage3_oof_results.json", report)
    return report


def execution_sources():
    """New numerical wrappers are explicit; legacy source remains independently bound."""
    names = ("scripts/evaluate_stage3.py", "src/pipeline/stage3_feature_artifacts.py",
             "src/pipeline/stage3_gpu_scoring.py", "src/pipeline/stage3_batched_formula.py",
             "src/pipeline/stage3_outer_metrics.py", "src/pipeline/stage3_cpu_preparation.py",
             "src/data/stage3_prepared_graphs.py")
    return {name: sha256_file(PROJECT / name) for name in names}


def outer_context_tasks(specification):
    from src.pipeline.stage3_feature_artifacts import ordered_contexts
    tasks = ordered_contexts({"folds": specification.get("folds", []), "nested": []})
    if {task["query_fold"] for task in tasks} != set(range(5)) or len(tasks) != 5:
        raise ValueError("Five actual outer checkpoints are required")
    return tasks


def collect_outer_batched(runner, task, provenance, args):
    owned = {}
    try:
        return _collect_outer_batched_impl(runner, task, provenance, args, owned)
    finally:
        if "preparations" in owned:
            owned["preparations"].close()


def validate_gpu_preflight(preflight):
    """Cosine equivalence is numerical; FP/fused/formula output ranks stay exact."""
    if (not preflight["fp32_within_1e_5"]
            or not preflight["raw_batch_comparison"]["fp32_within_1e_5"]
            or not preflight["primary_returned_vs_original_oracle"]["passed"]
            or preflight["primary_cosine_rank_contract"] != "numeric_near_tie_equivalent"
            or preflight["rank_mismatch_queries"]["fingerprint_top25"]
            or preflight["fixed_prior_rank_mismatch_queries"]
            or preflight["max_abs_formula_probability_difference"] >= 1e-5
            or preflight["formula_top10_rank_mismatch_queries"]
            or preflight["formula_status_mismatch_queries"]
            or not preflight["prepared_reference_vs_original_oracle"]["passed"]):
        raise ValueError("Actual checkpoint batched GPU preflight differs beyond score/rank contract")


def _collect_outer_batched_impl(runner, task, provenance, args, owned):
    from src.pipeline.stage3_gpu_scoring import (finalize_query_features,
        score_retriever_many, compare_neural_batches, score_reference_prepared, refine_near_tie_scores,
        compare_neural_reference_ties)
    from src.pipeline.stage3_batched_formula import predict_formula_many
    from src.pipeline.stage3_evaluation import rank_feature_rows
    from src.pipeline.stage3_formula import FormulaPredictor
    from src.pipeline.stage3_cpu_preparation import iter_prepared_queries
    from src.pipeline.stage3_feature_artifacts import save_partial_batch
    import numpy as np
    entry, fold = task["entry"], task["query_fold"]
    retriever = RetrieverPredictor.from_checkpoint(runner.path(entry["checkpoint"]),
        provenance=provenance["retriever"], device=args.device)
    formula = (FormulaPredictor.from_checkpoint(runner.path(entry["formula_checkpoint"]),
        provenance=provenance["formula"], device=args.device) if entry.get("formula_checkpoint") else None)
    groups, truth, natural = runner.queries(fold)
    result = getattr(args, "partial_records", {"original": [], "expanded": []})
    prefix = len(result["original"])
    partial = getattr(args, "partial_proof", None)
    preflight = None
    annotated_truth = [{**row, "is_natural_product_example": natural[row["molecule_id"]]} for row in truth]
    preparation_started = time.monotonic()
    preparation_seconds = 0.
    preparations = iter_prepared_queries(runner.spec, runner.base,
        args.output / "cpu_preparation" / task["scope"], fold, provenance["retriever"],
        [(row["molecule_id"], groups[row["molecule_id"]]) for row in truth[prefix:]], workers=args.preparation_workers)
    owned["preparations"] = preparations
    for start in range(prefix, len(truth), args.query_batch_size):
        rows = truth[start:start + args.query_batch_size]
        observations, prepared = [], []
        preparation_wait = time.monotonic()
        for row in rows:
            observed = groups[row["molecule_id"]]
            observations.append(observed)
            prepared.extend(next(preparations))
        preparation_seconds += time.monotonic() - preparation_wait
        retrieval_started = time.monotonic()
        graph_payloads = [item.graph_features for item in prepared]
        raw_scores = score_retriever_many(retriever, [item.spectra for item in prepared],
            [item.candidates for item in prepared], query_batch_size=args.query_batch_size,
            candidate_batch_size=args.candidate_batch_size, prepared_graphs=graph_payloads)
        retrieval_seconds = time.monotonic() - retrieval_started
        formula_started = time.monotonic()
        formulas = (predict_formula_many(formula, observations, batch_size=args.formula_batch_size,
                    workers=args.formula_workers) if formula is not None else [None] * len(rows))
        formula_seconds = time.monotonic() - formula_started
        raw_features, fixed_ranking = [], []
        for index, item in enumerate(prepared):
            features = finalize_query_features(item, raw_scores[index], formula_prediction=formulas[index // 2],
                formula_provenance=provenance["formula"], retriever_provenance=provenance["retriever"])
            names = features["active_features"]
            fixed = {name: 1. / len(names) for name in names}
            fixed_ranking.append(np.asarray([sum(float(fixed.get(name, 0.)) * float(value)
                for name, value in candidate["features"].items()) for candidate in features["candidates"]], dtype=np.float64))
            raw_features.append(features)
        scores, refinement = refine_near_tie_scores(retriever, [item.spectra for item in prepared],
            [item.candidates for item in prepared], raw_scores, prepared_graphs=graph_payloads,
            ranking_scores={"fixed_prior": fixed_ranking}, band=2e-5)
        if preflight is None:
            count = min(args.parity_queries * 2, len(prepared))
            reference = [score_reference_prepared(retriever, item.spectra, item.candidates, item.graph_features)
                         for item in prepared[:count]]
            # The only independent old-oracle path intentionally retains its
            # original CPU graph work. Normal scoring/refinement use bytes only.
            oracle = [retriever.score(item.spectra, item.candidates) for item in prepared[:count]]
            candidates = [item.candidates for item in prepared[:count]]
            # Final returned scores/ranks are judged directly against the first
            # independent original oracle, never indirectly through a second
            # reference execution or by selecting a convenient repeat.
            preflight = compare_neural_batches(oracle, scores[:count], candidates)
            preflight["primary_returned_vs_original_oracle"] = compare_neural_reference_ties(
                oracle, scores[:count], candidates, score_atol=1e-5, rank_band=1e-5)
            preflight["primary_cosine_rank_contract"] = "numeric_near_tie_equivalent"
            preflight["primary_fingerprint_rank_contract"] = "exact_top25"
            preflight["fixed_prior_rank_contract"] = "exact_top25"
            preflight["raw_batch_comparison"] = compare_neural_batches(oracle, raw_scores[:count], candidates)
            preflight["prepared_reference_exact_comparison"] = compare_neural_batches(oracle, reference, candidates)
            preflight["prepared_reference_to_returned"] = compare_neural_batches(reference, scores[:count], candidates)
            oracle_proof = compare_neural_reference_ties(oracle, reference, candidates,
                                                        score_atol=1e-5, rank_band=1e-5)
            preflight["prepared_reference_vs_original_oracle"] = oracle_proof
            preflight["secondary_reference_tolerance_policy"] = {"score_atol": 1e-5, "rank_band": 1e-5,
                "scope": "Secondary numerical comparison; primary cosine has its own complete-inversion proof. Fingerprint, fixed-prior and FormulaNet output ranks remain exact."}
            repeat_started = time.monotonic()
            repeated_oracle = [retriever.score(item.spectra, item.candidates) for item in prepared[:count]]
            preflight["original_oracle_self_repeat"] = compare_neural_batches(oracle, repeated_oracle, candidates)
            preflight["original_oracle_self_repeat_seconds"] = time.monotonic() - repeat_started
            preflight["oracle_repeat_scope"] = "Observed same-input repeat only; diagnostic, no cause attribution, not used to choose the gate oracle."
            preflight["near_tie_refinement"] = refinement
            formula_reference = ([formula.predict(observed) for observed in observations[:min(args.parity_queries, len(rows))]]
                                 if formula is not None else [None] * min(args.parity_queries, len(rows)))
            formula_difference, formula_rank_mismatches, formula_status_mismatches = 0., 0, 0
            if formula is not None:
                for before, after in zip(formula_reference, formulas):
                    formula_status_mismatches += before["status"] != after["status"]
                    if list(before["probabilities"]) != list(after["probabilities"]):
                        raise ValueError("Actual batched formula candidates or ordering differ")
                    formula_difference = max(formula_difference, max((abs(before["probabilities"][key] - after["probabilities"][key])
                                             for key in before["probabilities"]), default=0.))
                    ranking = lambda result: sorted(result["probabilities"], key=lambda key: -result["probabilities"][key])[:10]
                    formula_rank_mismatches += ranking(before) != ranking(after)
            preflight.update(formula_queries=len(formula_reference) if formula is not None else 0,
                unique_query_molecules=len(formula_reference), contrast_groups=count,
                max_abs_formula_probability_difference=formula_difference,
                formula_top10_rank_mismatch_queries=formula_rank_mismatches,
                formula_status_mismatch_queries=formula_status_mismatches,
                preparation_workers=args.preparation_workers, cpu_preparation_wait_seconds=preparation_seconds,
                first_batch_end_to_end_seconds=time.monotonic() - getattr(args, "execution_started", preparation_started),
                first_batch_preparation_and_gpu_seconds=time.monotonic() - preparation_started,
                retrieval_batch_wall_seconds=retrieval_seconds, formula_batch_wall_seconds=formula_seconds)
            mismatches, raw_mismatches = 0, 0
            for index in range(count):
                prediction = formulas[index // 2]
                before = finalize_query_features(prepared[index], oracle[index], formula_prediction=formula_reference[index // 2],
                    formula_provenance=provenance["formula"], retriever_provenance=provenance["retriever"])
                after = finalize_query_features(prepared[index], scores[index], formula_prediction=prediction,
                    formula_provenance=provenance["formula"], retriever_provenance=provenance["retriever"])
                names = before["active_features"]
                fixed = {name: 1. / len(names) for name in names}
                mismatches += rank_feature_rows(before, fixed) != rank_feature_rows(after, fixed)
                raw_mismatches += rank_feature_rows(before, fixed) != rank_feature_rows(raw_features[index], fixed)
            preflight["fixed_prior_rank_mismatch_queries"] = mismatches
            preflight["raw_fixed_prior_rank_mismatch_queries"] = raw_mismatches
            preflight["normal_scoring_parent_rdkit"] = False
            preflight["verified_graph_payloads"] = [prepared[2 * i].graph_features.report() for i in range(len(rows))]
            write_json(args.output / "private_features" / f"{task['scope']}.preflight.json", preflight)
            validate_gpu_preflight(preflight)
        batch_records = {"original": [], "expanded": []}
        for index, row in enumerate(rows):
            for offset, contrast in enumerate(result):
                features = finalize_query_features(prepared[2 * index + offset], scores[2 * index + offset],
                    formula_prediction=formulas[index], formula_provenance=provenance["formula"],
                    retriever_provenance=provenance["retriever"])
                record = {"fold": fold, "molecule_id": row["molecule_id"],
                    "novelty_class": int(row["novelty_class"]), "truth_smiles": row["normalized_smiles"],
                    "is_natural_product_example": natural[row["molecule_id"]], "features": features}
                result[contrast].append(record)
                batch_records[contrast].append(record)
        partial = save_partial_batch(args.output, task, args.verified_snapshot, provenance, annotated_truth,
            args.verified_execution_sources, start=start, batch_records=batch_records, previous=partial,
            execution_recipe={"query_batch_size": args.query_batch_size, "candidate_batch_size": args.candidate_batch_size,
                "formula_batch_size": args.formula_batch_size, "preparation_workers": args.preparation_workers,
                "formula_workers": args.formula_workers, "device": args.device, "dtype": "float32",
                "near_tie_reference_batch_size": 128, "near_tie_band": 2e-5},
            batch_report={"near_tie_refinement": refinement, "retrieval_wall_seconds": retrieval_seconds,
                          "formula_wall_seconds": formula_seconds,
                          "gpu_preflight": preflight if start == prefix else None,
                          "verified_graph_payloads": [prepared[2 * i].graph_features.report() for i in range(len(rows))]})
        args.partial_proof = partial
        print(f"Stage3 features: fold{fold} {min(start + len(rows), len(truth))}/{len(truth)}", flush=True)
        if args.preflight_only:
            preflight["persisted_prefix_molecules"] = partial["completed_prefix_molecules"]
            write_json(args.output / "private_features" / f"{task['scope']}.preflight.json", preflight)
            return preflight
    try:
        next(preparations)
    except StopIteration:
        pass
    else:
        raise ValueError("CPU preparation produced unexpected extra query results")
    if preflight is None:
        preflight = {"resumed_completed_prefix": prefix, "additional_gpu_queries": 0}
    preflight.update(total_context_preparation_wait_seconds=preparation_seconds,
                     total_context_batch_seconds=time.monotonic() - preparation_started)
    for contrast, records in result.items():
        write_json(args.output / "private_features" / f"{task['scope']}_{contrast}.json", records)
    preparations.close()
    return preflight


def stop_owned_workers(active, *, grace_seconds=5, kill_group=os.killpg):
    """Only Popen(start_new_session=True) groups recorded by this scheduler."""
    for process, stream in active.values():
        if process.poll() is None:
            try:
                kill_group(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + grace_seconds
    while any(process.poll() is None for process, _ in active.values()) and time.monotonic() < deadline:
        time.sleep(.1)
    for process, stream in active.values():
        if process.poll() is None:
            try:
                kill_group(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        stream.close()


def run_context_workers(tasks, command_builder, log_directory, *, max_workers=4, popen=subprocess.Popen,
                        heartbeat_seconds=30):
    if type(max_workers) is not int or not 1 <= max_workers <= 4:
        raise ValueError("Context concurrency must be in1..4")
    directory = Path(log_directory)
    directory.mkdir(parents=True, exist_ok=True)
    pending, active, completed = list(tasks), {}, []
    last = time.monotonic()
    try:
        while pending or active:
            while pending and len(active) < max_workers:
                task = pending.pop(0)
                stream = (directory / f"{task['scope']}.log").open("ab")
                try:
                    process = popen(command_builder(task), stdout=stream, stderr=subprocess.STDOUT,
                                    start_new_session=True)
                except BaseException:
                    stream.close()
                    raise
                active[task["scope"]] = (process, stream)
                print(json.dumps({"event": "context_started", "scope": task["scope"], "pid": process.pid}), flush=True)
            for scope, (process, stream) in list(active.items()):
                status = process.poll()
                if status is None:
                    continue
                stream.close()
                del active[scope]
                if status:
                    raise RuntimeError(f"Context worker failed: {scope}, exit={status}; private worker log retained")
                completed.append(scope)
                print(json.dumps({"event": "context_finished", "scope": scope}), flush=True)
            if time.monotonic() - last >= heartbeat_seconds:
                print(json.dumps({"event": "context_heartbeat", "active": sorted(active),
                                  "pending": len(pending), "completed": len(completed)}), flush=True)
                last = time.monotonic()
            if active:
                time.sleep(.5)
    except BaseException:
        stop_owned_workers(active)
        raise
    return completed


@contextmanager
def evaluation_driver_lock(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "outer_evaluation.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another outer evaluation driver owns this output") from None
        yield


def run_outer(args):
    from src.pipeline.stage3_feature_artifacts import (validate_evaluation_snapshot, context_provenance,
        truth_records, artifact_paths, context_lock, write_context_receipt, load_context_artifact,
        load_partial_context)
    from src.pipeline.stage3_outer_metrics import fit_level2_crossfit, CROSSFIT_CAVEAT
    specification = json.loads(args.manifest.read_text())
    tasks = outer_context_tasks(specification)
    snapshot = json.loads(args.feature_snapshot.read_text())
    validate_evaluation_snapshot(snapshot, args.manifest, PROJECT)
    sources = execution_sources()
    args.verified_snapshot, args.verified_execution_sources = snapshot, sources
    if args.context_worker:
        matches = [task for task in tasks if task["scope"] == args.context_worker]
        if len(matches) != 1:
            raise ValueError("Worker requires one valid outer context")
        task = matches[0]
        with context_lock(args.output, task):
            provenance = context_provenance(specification, args.manifest.parent, task, snapshot)
            truth = truth_records(specification, args.manifest.parent, task)
            receipt = args.output / "private_features" / f"{task['scope']}.receipt.json"
            if receipt.exists():
                load_context_artifact(args.output, task, snapshot, provenance, truth, execution_sources=sources)
                return {"status": "STAGE3_OUTER_CONTEXT_REUSED", "full_five_fold_cv_completed": False}
            partial_records, prefix, partial_proof = load_partial_context(args.output, task, snapshot, provenance, truth, sources)
            args.partial_records, args.partial_proof = partial_records, partial_proof
            if prefix:
                print(json.dumps({"event": "verified_partial_prefix_reused", "scope": task["scope"],
                                  "molecules": prefix, "complete_context": False}), flush=True)
            if not prefix and any(path.exists() for path in artifact_paths(args.output, task).values()):
                raise ValueError("Unreceipted context files require explicit legacy adoption")
            runner = EvaluationRunner(specification, args.manifest.parent, output=args.output, device=args.device)
            preflight = collect_outer_batched(runner, task, provenance, args)
            if args.preflight_only:
                return {"status": "STAGE3_ACTUAL_GPU_BATCH_PREFLIGHT_PASSED", "full_five_fold_cv_completed": False,
                        "preflight": preflight}
            write_context_receipt(args.output, task, snapshot, provenance, truth,
                cache_report={"graph": runner.mechanical_cache_report(), "identity": runner.identity_cache_report()},
                execution_sources=sources, execution_report={"neural_batch_preflight": preflight,
                    "query_batch_size": args.query_batch_size, "candidate_batch_size": args.candidate_batch_size,
                    "formula_batch_size": args.formula_batch_size, "preparation_workers": args.preparation_workers,
                    "dtype": "float32", "device": args.device,
                    "partial_batches": len((args.partial_proof or {}).get("batches", [])),
                    "partial_preflight_history": [batch["report"]["gpu_preflight"]
                        for batch in (args.partial_proof or {}).get("batches", [])
                        if (batch.get("report") or {}).get("gpu_preflight") is not None]})
        return {"status": "STAGE3_OUTER_CONTEXT_COMPLETED", "full_five_fold_cv_completed": False}
    with evaluation_driver_lock(args.output):
        names = {task["scope"] for task in tasks}
        if set(args.adopt_legacy_contexts) - names:
            raise ValueError("Legacy adoption may name only outer contexts")
        active_names = [name for name in ("stage2", "cosine", "fingerprint", "formula", "np_prior")
                        if name != "formula" or all(task["entry"].get("formula_checkpoint") for task in tasks)]
        fixed = {name: 1. / len(active_names) for name in active_names}
        protocol_path = args.output / "outer_protocol.json"
        protocol = {"protocol": "five_outer_folds_level2_crossfit", "strict_nested": False,
                    "fixed_prior_weights": fixed, "fixed_prior_declared_at_utc": datetime.now(timezone.utc).isoformat(),
                    "source_fingerprint_sha256": snapshot["fingerprint_sha256"], "execution_sources": sources}
        if protocol_path.exists():
            previous = json.loads(protocol_path.read_text())
            if any(previous.get(key) != protocol[key] for key in protocol if key != "fixed_prior_declared_at_utc"):
                raise ValueError("Existing outer protocol differs from requested execution")
            protocol = previous
        else:
            write_json(protocol_path, protocol)
        pending, proofs, truths = [], {}, {}
        for task in tasks:
            scope = task["scope"]
            provenance = context_provenance(specification, args.manifest.parent, task, snapshot)
            truth = truth_records(specification, args.manifest.parent, task)
            proofs[scope], truths[scope] = provenance, truth
            receipt = args.output / "private_features" / f"{scope}.receipt.json"
            if not receipt.exists() and scope in args.adopt_legacy_contexts:
                with context_lock(args.output, task):
                    write_context_receipt(args.output, task, snapshot, provenance, truth, legacy_adoption=True)
            if receipt.exists():
                load_context_artifact(args.output, task, snapshot, provenance, truth, execution_sources=sources)
                print(json.dumps({"event": "verified_context_reused", "scope": scope}), flush=True)
            else:
                _, prefix, _ = load_partial_context(args.output, task, snapshot, provenance, truth, sources)
                if not prefix and any(path.exists() for path in artifact_paths(args.output, task).values()):
                    raise ValueError("Unreceipted partial context cannot be silently overwritten")
                pending.append(task)
        command = lambda task: [sys.executable, str(Path(__file__).resolve()), "--manifest", str(args.manifest.resolve()),
            "--output", str(args.output.resolve()), "--device", args.device, "--feature-snapshot", str(args.feature_snapshot.resolve()),
            "--context-worker", task["scope"], "--query-batch-size", str(args.query_batch_size),
            "--candidate-batch-size", str(args.candidate_batch_size), "--formula-batch-size", str(args.formula_batch_size),
            "--formula-workers", str(args.formula_workers), "--preparation-workers", str(args.preparation_workers),
            "--parity-queries", str(args.parity_queries)]
        run_context_workers(pending, command, args.output / "worker_logs", max_workers=args.context_workers)
        records = {"original": [], "expanded": []}
        checkpoint_proofs, receipts = [], []
        for task in tasks:  # Original manifest/context/query/dict order, never completion order.
            scope = task["scope"]
            collected = load_context_artifact(args.output, task, snapshot, proofs[scope], truths[scope], execution_sources=sources)
            for contrast in records:
                records[contrast].extend(collected[contrast])
            checkpoint_proofs.append({"query_fold": task["query_fold"], "outer_fold": None, **proofs[scope]})
            receipts.append(json.loads((args.output / "private_features" / f"{scope}.receipt.json").read_text()))
        validate_evaluation_snapshot(snapshot, args.manifest, PROJECT)
        if args.features_only:
            return {"status": "STAGE3_OUTER_FEATURES_CACHED", "full_five_fold_cv_completed": False}
        resolve = lambda value: Path(value) if Path(value).is_absolute() else args.manifest.parent / value
        database_manifest = resolve(specification["candidate_db"]) / "manifest.json"
        catalog = json.loads(database_manifest.read_text())
        report = {"status": "STAGE3_OUTER_OOF_LEVEL2_CROSSFIT_EVALUATED", "full_five_fold_cv_completed": True,
            "nested_fusion_completed": False, "strict_nested_fusion_completed": False,
            "fusion_method": "level2_crossfit_other_four_outer_folds",
            "validation_protocol": {"name": "five_outer_folds_level2_crossfit", "strict_nested": False,
                "level2_crossfit_unbiased": False, "target_fold_labels_used_for_its_fusion_fit": 0, "caveat": CROSSFIT_CAVEAT},
            "manifest_sha256": sha256_file(args.manifest), "source_snapshot_fingerprint_sha256": snapshot["fingerprint_sha256"],
            "raw_train_sha256": snapshot["input_files"][str(resolve(specification["raw_train"]).resolve())]["sha256"],
            "metadata_sha256": snapshot["input_files"][str(resolve(specification["metadata"]).resolve())]["sha256"],
            "candidate_db_manifest_sha256": sha256_file(database_manifest), "candidate_db_rows": catalog["rows"],
            "candidate_catalogue_scope": "Measured 4,230,315-row catalog accepted by revised user scope; no ten-million claim.",
            "stage2_index_manifest_sha256": sha256_file(resolve(specification["stage2_index"]) / "manifest.json"),
            "checkpoints": checkpoint_proofs, "formula_model_included": "formula" in active_names,
            "fixed_prior_weights": fixed, "fixed_prior_declared_at_utc": protocol["fixed_prior_declared_at_utc"],
            "candidate_contrasts": {}, "context_artifacts": receipts, "execution_sources": sources,
            "unused_nested_models_retrained": False, "production_models_trained": False, "kaggle_submitted": False,
            "blacklist_scope": "Exact serialized official database keys; independent Stage2 products are not truth-screened.",
            "checkpoint_scope": "Each query uses its own verified outer-fold model; no learned cross-fold embeddings."}
        for contrast, rows in records.items():
            ablations = {"stage2_only": {"stage2": 1.}, "cosine_only": {"cosine": 1.},
                         "fingerprint_only": {"fingerprint": 1.},
                         "stage3_retrieval": {"cosine": .5, "fingerprint": .4, "np_prior": .1}, "fixed_prior": fixed}
            if "formula" in active_names:
                ablations["formula_only"] = {"formula": 1.}
            weights, tuning, performance = fit_level2_crossfit(rows, trials=args.trials, seed=42, device=args.device)
            result = {"ablations": {name: summarize_oof(rows, {fold: weight for fold in range(5)})
                                    for name, weight in ablations.items()}, "fixed_prior_weights": fixed,
                      "fusion_weights": weights, "tuning": tuning, "fusion_table_execution": performance}
            result["ablations"]["level2_crossfit"] = summarize_oof(rows, weights)
            report["candidate_contrasts"][contrast] = result
            for name, metrics in result["ablations"].items():
                with (args.output / f"oof_{contrast}_{name}.csv").open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(metrics["details"][0]))
                    writer.writeheader()
                    writer.writerows(metrics["details"])
        write_json(args.output / "stage3_oof_results.json", report)
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", action="store_true", help="Print input-manifest schema")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--features-only", action="store_true")
    parser.add_argument("--no-fusion", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--trials", type=int, default=128)
    parser.add_argument("--feature-snapshot", type=Path)
    parser.add_argument("--context-workers", type=int, default=4)
    parser.add_argument("--context-worker", help=argparse.SUPPRESS)
    parser.add_argument("--adopt-legacy-contexts", nargs="*", default=[])
    parser.add_argument("--query-batch-size", type=int, default=32)
    parser.add_argument("--candidate-batch-size", type=int, default=512)
    parser.add_argument("--formula-batch-size", type=int, default=16)
    parser.add_argument("--formula-workers", type=int, default=1)
    parser.add_argument("--preparation-workers", type=int, default=4)
    parser.add_argument("--parity-queries", type=int, default=3)
    parser.add_argument("--preflight-only", action="store_true", help="One worker's first real GPU batch; no feature cache/receipt")
    args = parser.parse_args(argv)
    args.execution_started = EXECUTION_STARTED
    if args.example:
        print(json.dumps(EXAMPLE, indent=2))
        return
    if args.manifest is None or args.output is None:
        parser.error("--manifest and --output are required")
    if args.feature_snapshot is None:
        parser.error("The revised five-outer-fold GPU evaluation requires --feature-snapshot")
    if args.no_fusion:
        parser.error("The revised protocol explicitly reports fixed-prior and level-2 crossfit")
    if min(args.query_batch_size, args.candidate_batch_size, args.formula_batch_size, args.formula_workers,
           args.preparation_workers, args.parity_queries) < 1:
        parser.error("Batch sizes, workers and parity queries must be positive")
    if args.preflight_only and not args.context_worker:
        parser.error("--preflight-only requires an explicit --context-worker fold_N")
    os.umask(0o077)
    result = run_outer(args)
    print(json.dumps({"status": result["status"], "full_five_fold_cv_completed": result["full_five_fold_cv_completed"]}))


if __name__ == "__main__":
    main()
