"""Actual file-backed Stage5 outer-context collection.

Only chemistry/mechanical observations may be reused. Every new learned score
is bound to the actual Stage5 checkpoint and embedding manifest. Reporting-fold
models score outer-training and outer-validation molecules in the same context;
this avoids other-fold model target exposure, but retains in-sample feature
distribution bias for ranker training.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from src.evaluation.stage4_np_views import NaturalProductMask, NaturalProductQuery, VIEWS, build_np_masks
from src.pipeline.stage4_evaluation import (ManifestEvaluationRunner, TrainingMembershipContext,
    _SeedCatalogueAdapter, _audited_training_keys, _clean_official_metadata, _mass_overlay_spec, sha256)
from src.reranker.stage5_ranker import IN_SAMPLE_CAVEAT, atomic_json, digest, training_query


def write_feature_records(path, records):
    """Preserve the schema's candidate-feature column order through JSON.

    Report/manifest JSON may sort dictionary keys. Feature records cannot:
    feature_matrix explicitly rejects misordered feature columns on reload.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(records, sort_keys=False, separators=(",", ":"), allow_nan=False) + "\n")
    temporary.replace(path)


def _direct_ancestors(payload):
    """Only known checkpoint initialization fields; never arbitrary hash keys."""
    result = set()
    initialization = payload.get("initialization") or {}
    for name in ("parent_checkpoint_sha256", "checkpoint_sha256"):
        if initialization.get(name):
            result.add(initialization[name])
    bound = payload.get("training_provenance", {})
    for name in ("formula_initialization", "spectrum_initialization"):
        item = bound.get(name, {})
        if item.get("checkpoint_sha256"):
            result.add(item["checkpoint_sha256"])
    return result


def verify_initialization_chain(payload, *, fold, resolver, validate, load, seen=None):
    """Actually read every weight ancestor; a Boolean receipt alone is insufficient.

    ``resolver`` maps an ancestor's bound SHA to declared actual checkpoint/audit
    paths. Callback separation permits local boundary tests without pretending
    to execute real neural inference. Production supplies actual torch/byte
    validators below.
    """
    active = set() if seen is None else set(seen)
    verified, receipts = {}, []
    def visit(current):
        for expected in sorted(_direct_ancestors(current)):
            if expected in active:
                raise ValueError("Cycle in checkpoint initialization ancestry")
            if expected in verified:
                continue  # A lawful DAG may share a genuinely verified ancestor.
            active.add(expected)
            declaration = resolver(expected)
            proof = validate(declaration)
            if proof.get("checkpoint_sha256") != expected or proof.get("excluded_training_folds") != [fold]:
                raise ValueError("An actual warm-start ancestor differs from its bound SHA or reporting-fold exclusion")
            child = load(declaration)
            receipts.append(proof)
            visit(child)
            verified[expected] = proof
            active.remove(expected)
    visit(payload)
    return receipts


class Stage5ManifestEvaluationRunner(ManifestEvaluationRunner):
    """Preserve the official base-index metadata binding; append audited sources."""
    def __init__(self, specification, base_directory, **kwargs):
        super().__init__(specification, base_directory, **kwargs)
        self._parent_reports, self._proof_cache = {}, {}
        if set(self.fold_rows) != set(range(5)):
            raise ValueError("Stage5 collection requires all five original folds")
        self._ancestor_declarations = {}
        declarations = list(self.spec.get("initialization_checkpoints", []))
        for row in self.fold_rows.values():
            if row.get("retriever_parent_checkpoint"):
                declarations.append({"checkpoint": row["retriever_parent_checkpoint"],
                    "audit": row["retriever_parent_audit"], "report": row["retriever_parent_report"]})
            declarations.extend(row.get("initialization_checkpoints", []))
        for declaration in declarations:
            path = self.path(declaration["checkpoint"])
            actual = sha256(path)
            if declaration.get("sha256", actual) != actual:
                raise ValueError("Declared initialization ancestor SHA differs from actual bytes")
            if actual in self._ancestor_declarations and self._ancestor_declarations[actual] != declaration:
                raise ValueError("Conflicting initialization ancestor declarations")
            self._ancestor_declarations[actual] = declaration

    def _checkpoint_proof(self, checkpoint, audit, fold):
        from src.pipeline.stage3_evaluation import validate_checkpoint_provenance
        cache = self.spec.get("observed_cache_manifest")
        return validate_checkpoint_provenance(self.path(checkpoint), self.path(audit), cv_root=self.cv,
            excluded_folds=[fold], metadata_path=self.metadata, raw_train_path=self.raw,
            known_metadata_sha256=self.metadata_sha, known_raw_sha256=self.raw_sha,
            observed_cache_manifest_path=self.path(cache) if cache else None)

    def _ancestors(self, payload, fold):
        import torch
        def resolve(expected):
            if expected not in self._ancestor_declarations:
                raise ValueError("Missing actual checkpoint/audit declaration for a bound warm-start ancestor")
            return self._ancestor_declarations[expected]
        return verify_initialization_chain(payload, fold=fold, resolver=resolve,
            validate=lambda d: self._checkpoint_proof(d["checkpoint"], d["audit"], fold),
            load=lambda d: torch.load(self.path(d["checkpoint"]), map_location="cpu", weights_only=True))

    def _model_proof(self, fold, kind):
        if (fold, kind) in self._proof_cache:
            return self._proof_cache[(fold, kind)]
        import torch
        row = self.fold_rows[fold]
        if kind == "formula":
            checkpoint, proof = super()._model_proof(fold, kind)
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            ancestors = self._ancestors(payload, fold)
        elif kind == "retriever":
            from src.pipeline.stage5_training import (implementation_binding, validate_stage5_checkpoint,
                validate_stage5_parent)
            checkpoint = self.path(row["retriever_checkpoint"])
            report = json.loads(self.path(row["retriever_report"]).read_text())
            proof = self._checkpoint_proof(checkpoint, row["retriever_audit"], fold)
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            evidence = validate_stage5_checkpoint(payload, report, checkpoint_sha256=proof["checkpoint_sha256"], fold=fold)
            if payload.get("implementation_binding") != implementation_binding():
                raise ValueError("The Stage5 checkpoint producer source differs from the frozen active implementation")
            if not row.get("retriever_parent_source_root"):
                raise ValueError("Stage5 parent validation requires its frozen original source directory")
            parent_path = self.path(row["retriever_parent_checkpoint"])
            parent = torch.load(parent_path, map_location="cpu", weights_only=True)
            parent_report = json.loads(self.path(row["retriever_parent_report"]).read_text())
            parent_evidence = validate_stage5_parent(parent, parent_report,
                json.loads(self.path(row["retriever_parent_audit"]).read_text()),
                parent_sha256=sha256(parent_path), fold=fold, provenance=payload["training_provenance"],
                source_root=self.path(row["retriever_parent_source_root"]))
            if any(payload.get("initialization", {}).get(k) != v for k, v in parent_evidence.items()):
                raise ValueError("Stage5 actual parent evidence differs from its checkpoint initialization")
            ancestors = self._ancestors(payload, fold)
            proof = {**payload["training_provenance"], **proof, "stage5_formal_evidence": evidence}
            self._model_reports[(fold, kind)], self._parent_reports[fold] = report, parent_report
        else:
            raise ValueError("Unsupported learned base-model kind")
        proof = {**proof, "model_fold": fold, "ensemble_folds": [fold], "purpose": "fold_held_out",
            "full_initialization_chain_excludes_reporting_fold": True,
            "initialization_ancestor_receipts": ancestors}
        self._proof_cache[(fold, kind)] = checkpoint, proof
        return checkpoint, proof

    def training_membership_context(self, fold, nn_proof):
        """The warm parent trained the complete audited pool; Stage5 is a subset.

        The feature schema does not learn this membership. It remains an exact
        historical supervision/reference audit for shared Stage4 mechanics.
        """
        import polars as pl
        if self._membership_frame is None:
            self._membership_frame = _clean_official_metadata(self.metadata, self.identity_cache,
                identity_cache_dir=self.path(self.spec["identity_cache"]))
            references = self.library.metadata.select("row_id", "normalized_smiles").with_row_index("_order")
            joined = references.join(self._membership_frame.select("row_id", "normalized_smiles", "official_key"),
                on="row_id", how="left", maintain_order="left", suffix="_source", validate="1:1").sort("_order")
            if joined["official_key"].null_count() or joined.filter(pl.col("normalized_smiles") != pl.col("normalized_smiles_source")).height:
                raise ValueError("Official base references differ from the independently verified source rows")
            self._reference_official_keys = np.asarray(joined["official_key"].to_list(), dtype="S14")
        path = self.cv / f"fold_{fold}/train_indices.parquet"
        keys, pool = _audited_training_keys(self._membership_frame, path, self._parent_reports[fold], expected_fold=fold)
        return TrainingMembershipContext(keys, self._reference_official_keys,
            provenance={"scope": "cv_fold", "fold": fold, "metadata_sha256": self.metadata_sha,
                "identity_cache_manifest_sha256": self.spec["identity_cache_manifest_sha256"],
                "nn_checkpoint_sha256": nn_proof["checkpoint_sha256"],
                "training_audit_sha256": nn_proof["training_audit_sha256"], **pool,
                "membership_includes_verified_stage4_parent_supervision": True,
                "stage5_pool_is_subset_of_identical_audited_parent_rowset": True,
                "training_membership_used_by_ranker": False})

    def engine(self, fold):
        from src.pipeline.stage3_evaluation import RetrieverPredictor
        from src.pipeline.stage3_formula import FormulaPredictor
        from src.retrieval.stage4_catalog import Stage4Catalog
        from src.inference.stage4_runtime import BatchedStage4Retriever
        from src.inference.stage5_runtime import Stage5FeatureEngine
        from src.denovo.virtual_np_expansion import VirtualNPExpander
        from src.pipeline.stage4_parallel import DeterministicVirtualNPExpander
        from src.reranker.metfrag_shield import MetFragShield, AsymmetricPPMModel
        if self._cases is None:
            self.queries()
        checkpoint, nn = self._model_proof(fold, "retriever")
        formula_path, cf = self._model_proof(fold, "formula")
        overlay = _mass_overlay_spec(self.spec)
        catalog = Stage4Catalog(self.path(self.spec["catalog_root"]), self.path(self.spec["embedding_root"]),
            {fold: nn["checkpoint_sha256"]}, usage="cv", query_fold=fold, verifier=self.verifier,
            denied_catalog_keys=self.base_masks[fold],
            mass_overlay=self.path(overlay["mass_overlay"]) if overlay["mass_overlay"] else None,
            mass_overlay_sha256=overlay["mass_overlay_sha256"])
        predictor = RetrieverPredictor.from_checkpoint(checkpoint, provenance=nn, device=self.device)
        formula = FormulaPredictor.from_checkpoint(formula_path, provenance=cf, device=self.device, require_formal=True)
        options = dict(self.spec.get("options", {}))
        retriever = BatchedStage4Retriever(catalog, {fold: predictor}, device=self.device,
            query_batch_size=int(options.get("query_batch_size", 32)),
            candidate_batch_size=int(options.get("candidate_batch_size", 8192)),
            pos_weight=float(options.get("fingerprint_pos_weight", 30.)),
            temperature=float(options.get("fingerprint_temperature", 1.)))
        adapter = _SeedCatalogueAdapter(catalog)
        virtual = DeterministicVirtualNPExpander(VirtualNPExpander(adapter.seed_index(), adapter,
            include_composed=bool(options.get("virtual_include_composed", False)))) if options.get("enable_virtual_np", True) else None
        reference_ids = __import__("polars").read_parquet(self.cv / f"fold_{fold}/reference_indices.parquet")["row_id"].to_numpy()
        membership = self.training_membership_context(fold, nn)
        from src.retrieval.stage5_spectral_library import from_descriptors
        descriptors = self.spec.get("external_libraries", [])
        descriptors = [{**d, "root": str(self.path(d["root"]).resolve())} for d in descriptors]
        # The no-external case still uses the Stage5 cross-polarity implementation,
        # matching worker and production behavior exactly.
        library = from_descriptors(self.library, descriptors, verifier=self.verifier)
        if descriptors:
            external = library.metadata.slice(self.library.metadata.height)["tautomer_inchikey14"].to_numpy().astype("S14")
            membership = TrainingMembershipContext(membership.training_keys,
                np.concatenate((membership.reference_keys_by_row, external)),
                provenance={**membership.provenance, "external_reference_descriptors": descriptors,
                    "external_rows_not_supervised_training": True})
            options["stage5_external_libraries"] = descriptors
        actual_mask = membership.masked_reference_rows(library.prepare_reference_mask(reference_ids),
            library.metadata["tautomer_inchikey14"].to_numpy(), self.base_masks[fold])
        proofs = {"retriever": nn, "formula": cf}
        ppm = None
        if self.fold_rows[fold].get("ppm_model"):
            ppm_path = self.path(self.fold_rows[fold]["ppm_model"])
            ppm = AsymmetricPPMModel.from_report(json.loads(ppm_path.read_text()),
                expected_training_manifest_sha256=nn["train_indices_sha256"], required_excluded_folds=[fold])
            proofs["ppm_calibrator"] = {**ppm.report(), "checkpoint_sha256": sha256(ppm_path),
                "excluded_training_folds": list(ppm.excluded_folds), "model_fold": fold,
                "ensemble_folds": [fold], "full_initialization_chain_excludes_reporting_fold": True,
                "purpose": "fold_held_out_no_weight_initialization"}
        forward = {}
        if self.spec.get("forward_config"):
            from src.models.forward_sim_wrapper import from_deployment_config
            forward_path = self.path(self.spec["forward_config"])
            forward = from_deployment_config(json.loads(forward_path.read_text()), forward_path.parent)
        if not self.development and set(forward) != {"iceberg", "glacier"}:
            raise ValueError("Formal requested Stage5 requires both actually loaded approved simulators")
        if self.spec.get("pubchem_prior"):
            raise ValueError("Materialize PMID priors in the new row-aligned catalogue; key-only JSON lookup can restore denied NP3 metadata")
        from src.inference.stage5_runtime import catalogue_pubchem_prior
        extra = catalogue_pubchem_prior(catalog, verifier=self.verifier)
        execution = dict(self.spec.get("execution_options", {"chemistry_workers": 20, "chemistry_parallel_backend": "spawn"}))
        cache = self.path(execution["cache_directory"]) if execution.get("cache_directory") else self.output / "mechanical_cache"
        learned = self.path(execution["score_cache_directory"]) if execution.get("score_cache_directory") else self.output / "learned_cache"
        if not 1 <= int(execution.get("chemistry_workers", 20)) <= 20:
            raise ValueError("Stage5 chemistry worker budget is 1..20")
        engine = Stage5FeatureEngine(catalog=catalog, retriever=retriever, formula=formula,
            library=library, reference_mask=actual_mask, base_model_provenance=proofs,
            fold=fold, virtual_expander=virtual, shield=MetFragShield() if options.get("enable_metfrag", True) else None,
            ppm_model=ppm, stage2_config=self.spec.get("fixed_stage2_config"), options=options,
            training_membership_context=membership, execution_options=execution,
            cache_directory=cache, score_cache_directory=learned / f"fold_{fold}",
            forward_simulators=forward, extra_channels=extra,
            tiered_audit=self.spec.get("tiered_audit"),
            model_binding=self.spec.get("score_bindings", {}).get(str(fold)))
        engine.base_catalog_denials = self.base_masks[fold]
        return engine


def select_smoke_cases(cases, count):
    """Small balanced real-query subset; global masks still use all NP truths."""
    if type(count) is not int or count < 10 or count > len(cases):
        raise ValueError("Smoke subset must include at least 10 real molecules")
    buckets = {}
    for fold in range(5):
        np_rows = sorted((c for c in cases if c.fold == fold and c.natural_product), key=lambda c: c.query_id)
        other_rows = sorted((c for c in cases if c.fold == fold and not c.natural_product), key=lambda c: c.query_id)
        bucket = []
        for index in range(max(len(np_rows), len(other_rows))):
            if index < len(np_rows):
                bucket.append(np_rows[index])
            if index < len(other_rows):
                bucket.append(other_rows[index])
        buckets[fold] = bucket
    chosen = []
    for offset in range(max(map(len, buckets.values()))):
        for fold in range(5):
            if offset < len(buckets[fold]):
                chosen.append(buckets[fold][offset])
                if len(chosen) == count:
                    return chosen
    raise ValueError("Smoke selection lacks requested actual molecules")


def collect_outer_contexts(runner, *, smoke_molecules=None):
    """Save complete contexts atomically; restart reuses only exact bound bytes."""
    all_cases = runner.queries()
    if (len(all_cases) != 1250 or sum(c.natural_product for c in all_cases) != 250
            or len({c.truth_key for c in all_cases}) != 1250):
        raise ValueError("The original complete 1250/250 molecular split must remain available")
    if smoke_molecules is not None and not runner.development:
        raise ValueError("A partial collection requires explicit development mode")
    cases = select_smoke_cases(all_cases, smoke_molecules) if smoke_molecules else all_cases
    output = runner.output; output.mkdir(mode=0o700, parents=True, exist_ok=True)
    started = time.monotonic()
    np_queries = [NaturalProductQuery(c.query_id, c.fold, c.truth_key, c.alias_keys)
        for c in all_cases if c.natural_product]
    context_files, execution = [], []
    for fold in range(5):
        progress = {"event": "stage5_outer_context_start", "outer_fold": fold,
            "completed_contexts": len(context_files), "total_contexts": 5,
            "query_molecules": len(cases), "elapsed_seconds": time.monotonic() - started}
        atomic_json(output / "collection_progress.json", progress)
        print(json.dumps(progress, sort_keys=True), flush=True)
        engine = runner.engine(fold)
        try:
            base = set(engine.base_catalog_denials)
            masks = build_np_masks(np_queries, expected_molecules=250, existing_catalog_denials=base)
            masks["EXPANDED"] = NaturalProductMask("EXPANDED", frozenset(), frozenset(base), frozenset(base))
            contexts = {view: {"query_groups": {c.query_id: list(c.spectra) for c in cases
                if view == "EXPANDED" or c.natural_product}, "mask": mask} for view, mask in masks.items()}
            # All molecules share this outer model; complete query context is
            # preserved for current-view network features. Batch processing is
            # inside Stage5FeatureEngine, not a per-molecule Python inference.
            from src.pipeline.stage3_formula import _observed_formula_digest
            binding = {"format": "casmi26-stage5-outer-context-producer-v1", "outer_fold": fold,
                "input_manifest_sha256": digest(runner.spec), "model_provenance": engine.provenance,
                "model_score_binding": engine.stage5_model_binding,
                "observations": {c.query_id: _observed_formula_digest(c.spectra) for c in cases},
                "global_np_masks_sha256": digest([asdict(q) for q in np_queries]),
                "feature_algorithm": engine.feature_algorithm_config(),
                "driver_sha256": sha256(__file__)}
            binding_sha = digest(binding)
            path = output / "features" / f"outer_{fold}.json"
            receipt_path = path.with_suffix(".receipt.json")
            if path.exists() or receipt_path.exists():
                reused = True
                if not path.is_file() or not receipt_path.is_file():
                    raise FileExistsError("Preserve partial feature context; no implicit overwrite")
                receipt = json.loads(receipt_path.read_text())
                if receipt.get("binding_sha256") != binding_sha or receipt.get("records_sha256") != sha256(path):
                    raise ValueError("Existing Stage5 context has stale model/mask/input bytes")
            else:
                reused = False
                actual = engine.build_feature_views(contexts)
                records = []
                for case in cases:
                    for view in ["EXPANDED"] + (list(VIEWS) if case.natural_product else []):
                        features = actual[view][case.query_id]
                        records.append(training_query(features, truth_key=case.truth_key, query_id=case.query_id,
                            molecule_key=case.truth_key, fold=case.fold, outer_fold=fold, view=view,
                            base_model_provenance=engine.provenance, required_base_models=tuple(engine.provenance),
                            np_eligible=case.natural_product,
                            np_eligibility_evidence="official enveda-np-examples acquisition source" if case.natural_product else None,
                            source_domain="enveda-np-examples" if case.natural_product else "official_non_np_validation_population",
                            guard_context=features.get("guard_context")))
                write_feature_records(path, records)
                receipt = {"binding_sha256": binding_sha, "records_sha256": sha256(path),
                    "actual_cuda": engine.runtime_cuda_verified, "execution_profiles": engine.profiles,
                    "stage5_profiles": engine.stage5_profiles, "query_views": len(records),
                    "parallel_execution": engine.execution_report() if hasattr(engine, "execution_report") else None,
                    "producer": binding}
                atomic_json(receipt_path, receipt)
            if not runner.development and receipt.get("actual_cuda") is not True:
                raise RuntimeError("Formal collection lacks actual CUDA score-computation evidence")
            context_files.append({"fold": fold, "records": str(path.relative_to(output)), "sha256": sha256(path),
                "execution_receipt": str(receipt_path.relative_to(output)), "execution_receipt_sha256": sha256(receipt_path)})
            execution.append({"fold": fold, "actual_cuda": receipt.get("actual_cuda"), "query_views": receipt["query_views"]})
            progress = {"event": "stage5_outer_context_persisted", "outer_fold": fold,
                "completed_contexts": len(context_files), "total_contexts": 5,
                "query_views": receipt["query_views"], "exact_context_reused": reused,
                "actual_cuda_in_bound_producer_receipt": receipt.get("actual_cuda"),
                "elapsed_seconds": time.monotonic() - started}
            atomic_json(output / "collection_progress.json", progress)
            print(json.dumps(progress, sort_keys=True), flush=True)
        finally:
            engine.close()
    manifest = {"format": "casmi26-stage5-outer-context-input-v1", "contexts": context_files,
        "expected_molecules": len(cases), "expected_np": sum(c.natural_product for c in cases),
        "ranker_rounds": int(runner.spec.get("ranker_rounds", 300)),
        "lgbm_params": runner.spec.get("lgbm_params", {"num_threads": 20}),
        "catboost_params": runner.spec.get("catboost_params", {"thread_count": 20}), "fit_production": not runner.development}
    atomic_json(output / "cv_input.json", manifest)
    report = {"status": "STAGE5_OUTER_CONTEXTS_COLLECTED", "development": runner.development,
        "full_five_fold_contexts_collected": not runner.development and smoke_molecules is None,
        "query_molecules": len(cases), "natural_product_molecules": sum(c.natural_product for c in cases),
        "contexts": execution, "elapsed_seconds": time.monotonic() - started, "caveat": IN_SAMPLE_CAVEAT,
        "input_manifest_sha256": sha256(output / "cv_input.json"), "old_stage4_scores_adopted": False,
        "chemistry_cache_reuse_allowed": True, "rankers_fitted": False}
    atomic_json(output / "collection_report.json", report)
    return report
