#!/usr/bin/env python3
"""Evaluate real fold-specific retrieval and strictly nested Stage2/3 fusion.

Input is a JSON manifest, documented by --example. All large feature caches stay
under --output (the AutoDL persistent data disk). No Kaggle submission is made.
A missing checkpoint, inner model or provenance audit stops full evaluation.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import polars as pl
from src.pipeline.stage3 import write_json
from src.pipeline.stage3_evaluation import (
    FoldCandidatePolicy, OriginalCandidateCatalogue, RetrieverPredictor,
    collect_query_features, load_query_groups, query_np_flags, summarize_oof,
    tune_nested_fusion, validate_checkpoint_provenance,
)
from src.chemistry.official_identity import canonicalize_smiles_to_ik14
from src.utils.artifacts import sha256_file

EXAMPLE = {
    "raw_train": "/root/autodl-tmp/casmi26/raw/train.parquet",
    "metadata": "/root/autodl-tmp/casmi26/processed/clean_train_meta.parquet",
    "cv_root": "/root/autodl-tmp/casmi26/cv_splits",
    "candidate_db": "/root/autodl-tmp/casmi26/candidate_db",
    "stage2_index": "/root/autodl-tmp/casmi26/stage2/index",
    "stage2_fold_configs": "/root/autodl-tmp/casmi26/stage2/fold_configs.json",
    "folds": [{"fold": 0, "checkpoint": "models/fold_0/retriever_weights.pt",
               "training_audit": "models/fold_0/fold_training_audit.json",
               "formula_checkpoint": None}],
    "nested": [{"outer_fold": 0, "query_fold": 1, "checkpoint": "models/outer_0_inner_1/retriever_weights.pt",
                "training_audit": "models/outer_0_inner_1/fold_training_audit.json",
                "train_indices": "models/outer_0_inner_1/train_indices.parquet",
                "formula_checkpoint": None}],
    "note": "Supply all 5 scoring folds and all 20 outer/inner models for full nested fusion. Formula checkpoints are optional and excluded explicitly when absent. Relative paths resolve against this manifest's directory."
}


class EvaluationRunner:
    def __init__(self, specification, manifest_directory, *, output, device="cpu"):
        self.spec = specification
        self.base, self.output, self.device = Path(manifest_directory), Path(output), device
        self.raw = self.path(specification["raw_train"])
        self.metadata = self.path(specification["metadata"])
        self.cv = self.path(specification["cv_root"])
        self.raw_sha256, self.metadata_sha256 = sha256_file(self.raw), sha256_file(self.metadata)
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

    def originals(self, fold):
        if fold not in self._originals:
            self._originals[fold] = OriginalCandidateCatalogue(self.cv / f"fold_{fold}" / "candidate_structures.parquet")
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
            official = {canonicalize_smiles_to_ik14(s) for s in smiles + truth["normalized_smiles"].to_list()}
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
                config = configuration()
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
                                     extra_forbidden_keys=extra, original_key_intersection=intersect)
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
                    stage2_predictor=stage2, formula_predictor=formula_cache)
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
                "scoring_folds": sorted(int(e["fold"]) for e in folds)}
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", action="store_true", help="Print input-manifest schema")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--features-only", action="store_true")
    parser.add_argument("--no-fusion", action="store_true", help="Explicitly exclude unexecuted nested-fusion ablation")
    parser.add_argument("--trials", type=int, default=128)
    args = parser.parse_args(argv)
    if args.example:
        print(json.dumps(EXAMPLE, indent=2))
        return
    if args.manifest is None or args.output is None:
        parser.error("--manifest and --output are required")
    result = run(args)
    print(json.dumps({"status": result["status"], "full_five_fold_cv_completed": result["full_five_fold_cv_completed"]}))


if __name__ == "__main__":
    main()
