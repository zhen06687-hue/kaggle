"""Stage5 clean-schema inference, reusing audited Stage4 mechanics.

The catalogue stays mmap-backed and each fold keeps its independent latent
space. Reporting-fold inference uses only that fold; production uses all five
NN/CF pairs. Chemistry is reusable, but learned caches include actual weight and
index SHA bindings. Performance targets are measurements, never success flags.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from src.pipeline.stage4_evaluation import Stage4FeatureEngine

REPORT_NAME = "stage5_offline_inference_report.json"
FULL_STATUS = "STAGE5_FULL_INFERENCE_COMPLETED"
SMOKE_STATUS = "STAGE5_PUBLIC3_SMOKE_COMPLETED"
PUBLIC_TEST_SHA256 = "2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0"
PUBLIC_MOLECULES = 400
SMOKE_MOLECULES = 3


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def is_public_commit_smoke(test_sha256, *, rerun_value=None):
    """Only an empty/unset rerun environment AND exact public bytes permit 3.

    Do not parse strings as booleans: '0', 'false' and whitespace all mean full
    hidden inference. ``None`` means read the actual environment.
    """
    value = os.getenv("KAGGLE_IS_COMPETITION_RERUN") if rerun_value is None else rerun_value
    return not bool(value) and test_sha256 == PUBLIC_TEST_SHA256


def select_inference_ids(molecule_ids, smoke_mode):
    ids = list(dict.fromkeys(molecule_ids))
    if not ids or any(not isinstance(value, str) or not value.strip() for value in ids):
        raise ValueError("Actual test IDs must be nonempty strings")
    if smoke_mode:
        if len(ids) != PUBLIC_MOLECULES:
            raise ValueError("The exact public placeholder must contain 400 unique IDs")
        return ids[:SMOKE_MOLECULES]
    return ids


def compose_public_smoke_rows(molecule_ids, real_predictions, canonical_fallback):
    selected = select_inference_ids(molecule_ids, True)
    ids = list(dict.fromkeys(molecule_ids))
    rows = list(real_predictions)
    actual = {row["molecule_id"]: row["smiles"] for row in rows}
    if len(rows) != 3 or len(actual) != 3 or set(actual) != set(selected):
        raise ValueError("Exactly the first three actual IDs require real predictions")
    if not isinstance(canonical_fallback, str) or not canonical_fallback:
        raise ValueError("A separately RDKit-validated canonical fallback is required")
    return [{"molecule_id": query, "smiles": actual.get(query, canonical_fallback)} for query in ids]


def performance_report(*, actual_molecules, total_seconds, loop_seconds, projected_to=400):
    if type(actual_molecules) is not int or actual_molecules < 1:
        raise ValueError("Actual measured molecule count must be positive")
    if any(not math.isfinite(v) or v < 0 for v in (total_seconds, loop_seconds)) or loop_seconds > total_seconds:
        raise ValueError("Measured elapsed components must be finite and consistent")
    fixed = total_seconds - loop_seconds
    projection = fixed + projected_to * loop_seconds / actual_molecules
    return {"measured_molecules": actual_molecules, "measured_total_seconds": total_seconds,
        "measured_loop_seconds": loop_seconds, "measured_fixed_seconds": fixed,
        "mean_loop_seconds_per_molecule": loop_seconds / actual_molecules,
        "projected_400_seconds": projection, "projection_is_unverified": actual_molecules != 400,
        "target_seconds": 45 * 60, "actual_full400_within_45_minutes": actual_molecules == 400 and total_seconds <= 45 * 60,
        "projection_exceeds_target": projection > 45 * 60,
        "projection_causes_error": False}


def _fold_proofs(engine):
    nn = dict(engine.catalog.checkpoint_sha256_by_fold)
    expected = {engine.fold} if engine.fold is not None else set(range(5))
    if set(nn) != expected or set(engine.retriever.predictors) != expected:
        raise ValueError("Reporting folds cannot use an ensemble or another fold")
    cf = {}
    predictors = getattr(engine.formula, "predictors", None)
    if predictors is None:
        predictors = [engine.formula]
    for predictor in predictors:
        proof = getattr(predictor, "provenance", {})
        fold = proof.get("fold")
        excluded = proof.get("excluded_training_folds", proof.get("excluded_folds", []))
        if fold is None and len(excluded) == 1:
            fold = excluded[0]
        if fold not in expected or fold in cf:
            raise ValueError("Formula checkpoints must declare distinct actual fold identities")
        cf[fold] = proof.get("checkpoint_sha256")
    if set(cf) != expected:
        raise ValueError("Formula models differ from the reporting/production fold scope")
    return nn, cf


class Stage5FeatureEngine(Stage4FeatureEngine):
    """One current-view feature algorithm shared by CV and production.

    Inherited pool construction reruns reference/network evidence under each
    actual mask. It unions pure neural channels and fragmentation chemistry;
    source membership is removed from learned features by the new builder.
    Forward spectra are generated only for each completed view's initial Top40.
    """
    def __init__(self, *, model_binding=None, forward_simulators=None, forward_score_function=None,
            extra_channels=None, tiered_audit=None, **kwargs):
        super().__init__(**kwargs)
        from src.pipeline.stage5_features import make_score_binding, validate_score_binding
        nn, cf = _fold_proofs(self)
        self.forward_simulators = dict(forward_simulators or {})
        forward_bindings = {name: simulator.fingerprint for name, simulator in self.forward_simulators.items()}
        if model_binding is None:
            model_binding = make_score_binding(retriever_checkpoints_sha256=nn,
                embedding_manifests_sha256={f: self.catalog.embedding_manifest_sha256 for f in nn},
                formula_checkpoints_sha256=cf, reporting_fold=self.fold,
                calibration={"pos_weight": self.retriever.pos_weight, "temperature": self.retriever.temperature},
                forward_checkpoints_sha256=forward_bindings)
        self.stage5_model_binding = validate_score_binding(model_binding)
        if (self.stage5_model_binding["reporting_fold"] != self.fold
                or self.stage5_model_binding["retriever_checkpoints_sha256"] != {str(k): v for k, v in nn.items()}
                or self.stage5_model_binding["formula_checkpoints_sha256"] != {str(k): v for k, v in cf.items()}
                or self.stage5_model_binding["forward_checkpoints_sha256"] != forward_bindings
                or self.stage5_model_binding["calibration"].get("pos_weight") != self.retriever.pos_weight
                or self.stage5_model_binding["calibration"].get("temperature") != self.retriever.temperature
                or any(v != self.catalog.embedding_manifest_sha256 for v in self.stage5_model_binding["embedding_manifests_sha256"].values())):
            raise ValueError("Stage5 feature declaration differs from the actual loaded weights/index")
        self.forward_score_function = forward_score_function
        self.extra_channels = extra_channels
        self.tiered_audit = dict(tiered_audit or {})
        self.stage5_profiles = []
        self.guard_contexts = {}
        self._stage5_view_states = {}

    def _implementation_sources(self):
        result = dict(super()._implementation_sources())
        root = Path(__file__).resolve().parents[1]
        for name in ("inference/stage5_runtime.py", "pipeline/stage5_features.py", "retrieval/stage5_spectral_library.py"):
            result[name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
        return result

    def feature_algorithm_config(self):
        from src.pipeline.stage5_features import dataset_feature_contract, source_membership_policy
        result = super().feature_algorithm_config()
        result.update(format="casmi26-stage5-feature-algorithm-config-v1",
            source_membership_policy=source_membership_policy(), clean_feature_contract=dataset_feature_contract(),
            forward={"selection": "each_actual_view_initial_top40", "top_k": 40,
                "unsupported_policy": "explicit_unavailable_zero_plus_mask_no_fabricated_spectrum",
                "score_cache_scope": "actual_weight_sha_query_observation_adduct_energy_structure"})
        return result

    def _parallel(self):
        pool = super()._parallel()
        if pool is not None and pool.__class__.__name__ != "Stage5ParallelChemistry":
            if pool.executor is not None:
                raise RuntimeError("Cannot replace a chemistry pool after it started")
            self.chemistry_pool = Stage5ParallelChemistry(pool.descriptor, max_workers=pool.max_workers,
                start_method=pool.start_method, tiered_audit=self.tiered_audit)
        return self.chemistry_pool

    def _prepare_serial(self, rows, mask, allowed):
        # The formal path uses spawn workers. This bounded fixture oracle uses
        # exactly the same Stage5 cross-polarity collector without editing the
        # frozen Stage4 source on disk.
        from src.pipeline import stage4_evaluation as base
        from src.retrieval.stage5_spectral_library import collect_continuous_stage2_evidence
        original = base.collect_continuous_stage2_evidence
        base.collect_continuous_stage2_evidence = collect_continuous_stage2_evidence
        try:
            return super()._prepare_serial(rows, mask, allowed)
        finally:
            base.collect_continuous_stage2_evidence = original

    def _records(self, state):
        from src.pipeline.stage5_features import build_query_features
        output = []
        for query, pool, channel, raw, rows, hypotheses in zip(state["ids"], state["pools"], state["channels"],
                state["evidence"], state["groups"], state["hypotheses"]):
            formula = state["formula"][query]
            probabilities = formula.get("probabilities", {}) if formula.get("status") == "ok" else {}
            ranks = {name: i + 1 for i, name in enumerate(sorted(probabilities, key=lambda f: (-probabilities[f], f)))}
            for candidate in pool:
                values = channel.setdefault(candidate["key"], {})
                values["formula_probability"] = float(probabilities.get(candidate.get("formula"), 0))
                if candidate.get("formula") in ranks:
                    values["formula_rank"] = ranks[candidate["formula"]]
            extra = self.extra_channels(pool) if callable(self.extra_channels) else {}
            provenance = {**self.provenance, "stage5_score_binding": self.stage5_model_binding}
            record = build_query_features(pool, stage2_evidence=raw, aligned_channels=channel,
                aligned_stage5_channels=extra, model_binding=self.stage5_model_binding,
                query_context=rows, provenance=provenance, source_flag_mapping=self.catalog.manifest["source_flags"],
                top_k=150, query_neutral_mass=hypotheses[0]["neutral_mass"] if hypotheses else None,
                stage2_config=self.stage2_config, training_membership_keys=state["membership_keys"])
            mask = state["mask"]
            binding = {"view": mask.view,
                "reference_mask_sha256": digest({"allowed_row_mask": hashlib.sha256(state["allowed"].tobytes()).hexdigest(),
                    "denied_reference_keys": sorted(mask.denied_reference_keys)}),
                "candidate_mask_sha256": digest({"denied_catalog_keys": sorted(mask.denied_catalog_keys),
                    "denied_seed_keys": sorted(mask.denied_seed_keys)})}
            record["stage5_view_binding"] = binding
            from src.pipeline.stage4_features import stage2_continuous_features
            full_stage2_scores = {key: values["stage2_raw_score"] for key, values in
                stage2_continuous_features(raw, config=self.stage2_config).items()}
            full_stage2_sha = digest(full_stage2_scores)
            record["stage5_stage2_score_table_sha256"] = full_stage2_sha
            # No stale or ambiguous representative-row evidence can lock Rank1.
            # A fresh exact-reference proof may be installed by an audited helper.
            self.guard_contexts[(binding["view"], query)] = {**binding,
                "stage2_recomputed_for_mask": True, "denied_candidate_keys": sorted(mask.denied_catalog_keys),
                "denied_reference_keys": sorted(mask.denied_reference_keys), "denied_reference_row_ids": [],
                "stage2_all_candidate_scores": full_stage2_scores,
                "stage2_all_candidate_scores_sha256": full_stage2_sha,
                "reference_hits": [], "guard_unavailable_reason": "fresh_exact_reference_proof_not_yet_attached"}
            self._stage5_view_states[(binding["view"], query)] = {
                "allowed": state["allowed"], "raw": raw, "rows": rows, "mask": mask}
            output.append(record)
        return output

    def _current_reference_guard(self, query, record):
        """Recompute exact entropy for the current raw Stage2 winner only.

        The ranker's margin uses all current-view Stage2 evidence, including
        analog runner-up candidates. A representative row that cannot prove the
        candidate's actual official identity never authorizes a guard.
        """
        from src.pipeline.stage2 import configuration
        from src.retrieval.spectral_library import _params, _queries
        from src.chemistry.official_identity import canonicalize_smiles_to_ik14
        view = record["stage5_view_binding"]["view"]
        context = self.guard_contexts[(view, query)]
        state = self._stage5_view_states[(view, query)]
        eligible = {r["key"]: r for r in record["candidates"] if r["features"].get("stage2_evidence_present", 0) > 0}
        complete = context["stage2_all_candidate_scores"]
        if not eligible or not complete:
            return
        winning_key = min(complete, key=lambda key: (-complete[key], key))
        if winning_key not in eligible:
            context["guard_unavailable_reason"] = "complete_stage2_winner_not_in_current_shortlist"
            return
        winner = eligible[winning_key]
        if winner["features"].get("stage2_best_entropy_sim", 0) < .82:
            context["guard_unavailable_reason"] = "current_view_entropy_below_fixed_threshold"
            return
        key = winner["key"]
        prepared = _queries(state["rows"], _params(configuration(self.stage2_config)))
        params = _params(configuration(self.stage2_config))
        hits = []
        for raw in state["raw"].get("multi", []):
            if raw.get("key", raw.get("tautomer_inchikey14")) != key:
                continue
            row_id = raw.get("reference_row_id")
            if isinstance(row_id, (bool, np.bool_)) or not isinstance(row_id, (int, np.integer)):
                continue
            if not 0 <= row_id < len(self.library.row_id_to_index):
                continue
            index = int(self.library.row_id_to_index[row_id])
            if index < 0 or not state["allowed"][index]:
                continue
            _, _, _, reference = self.library._reference(index)
            reference_key = canonicalize_smiles_to_ik14(reference["normalized_smiles"])
            if (reference_key != key or reference_key in state["mask"].denied_reference_keys
                    or reference.get("tautomer_inchikey14") in state["mask"].denied_reference_keys):
                continue
            scores = [score for q in prepared if (score := self.library._score(q, index, params)) is not None]
            if not scores:
                continue
            hits.append({"candidate_key": key, "reference_key": reference_key, "reference_row_id": int(row_id),
                "match_kind": "exact", "entropy": max(float(s["entropy"]) for s in scores),
                "stage2_score": winner["features"]["stage2_raw_score"]})
        context.update(reference_hits=hits, guard_unavailable_reason=None if hits else "no_current_allowed_exact_reference_proof")

    def build_feature_views(self, contexts):
        from src.pipeline.stage5_features import FORWARD_FEATURE_NAMES, _forward_features, feature_matrix
        started = time.monotonic()
        output = super().build_feature_views(contexts)
        feature_seconds = time.monotonic() - started
        forward_started = time.monotonic()
        scorer = self.forward_score_function
        use_many = scorer is None and bool(self.forward_simulators)
        groups, observations = {}, {}
        for view, records in output.items():
            for query, record in records.items():
                token = (view, query)
                groups[token] = record["candidates"][:40]
                observations[token] = forward_observation_rows(contexts[view]["query_groups"][query])
        if use_many:
            from src.models.forward_sim_wrapper import score_candidates_many
            # One backend batch spans all actual queries/views. Per-model cache
            # keys preserve structure, CE, adduct and exact weight SHA.
            all_scores = score_candidates_many(groups, observations, self.forward_simulators, top_k=40)
        else:
            all_scores = {}
        scored, available = 0, 0
        for view, records in output.items():
            for query, record in records.items():
                selected = record["candidates"][:40]
                # Ranker labels, truth, and view names are never simulator inputs.
                if scorer is not None or use_many:
                    result = all_scores[(view, query)] if use_many else scorer(
                        selected, observations[(view, query)], self.forward_simulators, top_k=40)
                    if isinstance(result, tuple):
                        values, provenance = result
                    elif isinstance(result, Mapping) and "features" in result:
                        values, provenance = result["features"], result.get("provenance", {})
                    else:
                        values, provenance = result, {}
                    if isinstance(values, Mapping):
                        values = [values[row["key"]] for row in selected]
                    if len(values) != len(selected):
                        raise ValueError("Forward simulation changed selected current-view coverage")
                    for candidate, channel in zip(selected, values):
                        clean = _forward_features(channel)
                        candidate["features"].update({k: clean[k] for k in FORWARD_FEATURE_NAMES})
                        available += bool(clean["forward_any_available"])
                    scored += len(selected)
                    record["forward_provenance"] = provenance
                record["forward_selection"] = {"scope": "current_view_initial_top40", "selected_candidates": len(selected),
                    "simulators_loaded": len(self.forward_simulators), "fallback_simulations_generated": False}
                self._current_reference_guard(query, record)
                record["guard_context"] = deepcopy(self.guard_contexts[(record["stage5_view_binding"]["view"], query)])
                feature_matrix(record, require_inference=True)
        self.stage5_profiles.append({"event": "stage5_feature_views", "views": len(output),
            "base_feature_seconds": feature_seconds, "forward_seconds": time.monotonic() - forward_started,
            "forward_selected_candidates_scored": scored, "forward_candidates_with_available_model": available,
            "instrument_family_policy": "known_timsTOF_to_QTOF_known_Orbitrap_CID_to_unsupported_IT_FT",
            "instrument_family_observations": instrument_family_inventory(contexts),
            "timsTOF_specific_calibration_claimed": False})
        return output


def forward_observation_rows(rows):
    """Project observed eV conditions; missing/unknown CE is never guessed.

    Official collision energies may be a list. Predict each actually listed
    eV, rather than silently discarding a singleton list or inventing a mean.
    Known timsTOF instruments map to the release's physical QTOF category; the
    model's lack of tims-specific calibration remains a domain limitation.
    """
    result = []
    for row in rows:
        raw_energy = row.get("collision_energy_ev")
        energies = raw_energy if isinstance(raw_energy, (list, tuple, np.ndarray)) else [raw_energy]
        clean_energies = []
        for energy in energies:
            try:
                energy = float(energy)
            except (ValueError, TypeError):
                continue
            if math.isfinite(energy) and energy >= 0 and energy not in clean_energies:
                clean_energies.append(energy)
        if not clean_energies:
            clean_energies = [None]
        instrument = str(row.get("instrument_type") or "unknown")
        instrument = instrument_family(instrument)
        for energy in clean_energies:
            result.append({"mz": row.get("ms2_mzs", row.get("mz", [])),
                "intensity": row.get("ms2_normalized_intensities", row.get("intensity", [])),
                "adduct": str(row.get("adduct") or ""), "collision_energy_ev": energy,
                "precursor_mz": float(row["precursor_mz"]), "instrument": instrument})
    return result


def instrument_family(raw):
    """Use the author's instrument classes without conflating HCD and CID."""
    instrument = str(raw or "unknown")
    normalized = instrument.lower().replace("-", "").replace(" ", "")
    if "timstof" in normalized or "qtof" in normalized:
        return "QTOF"
    if "itft" in normalized or ("orbitrap" in normalized and "cid" in normalized and "hcd" not in normalized):
        return "IT-FT"
    if "orbitrap" in normalized:
        return "Orbitrap"
    return instrument


def instrument_family_inventory(contexts):
    inventory = {}
    for context in contexts.values():
        for rows in context["query_groups"].values():
            for row in rows:
                raw = str(row.get("instrument_type") or "unknown")
                token = (raw, instrument_family(raw))
                inventory[token] = inventory.get(token, 0) + 1
    return [{"actual_raw_instrument": raw, "mapped_family": family, "observed_spectrum_views": count}
        for (raw, family), count in sorted(inventory.items())]


def catalogue_pubchem_prior(catalog, *, verifier=None):
    """One symmetric CV/production provider from actual NEW catalogue rows.

    Missing counts remain unavailable. In particular, an independent masked
    dynamic graph cannot recover a forbidden catalogue row through a key join.
    """
    root = Path(catalog.root)
    names = ("pubchem_pmid_count.npy", "pubchem_pmid_available.npy")
    if not all((root / name).is_file() for name in names):
        def unavailable(pool):
            return {}
        unavailable.provenance = {"available": False, "reason": "row_aligned_pubchem_prior_not_materialized"}
        return unavailable
    verifier = verifier or catalog.verifier
    files = catalog.manifest.get("files", {})
    for name in names:
        details = files.get(name)
        if not isinstance(details, Mapping):
            raise ValueError("PMID arrays must be part of the actual NEW catalogue manifest")
        verifier.verify(root / name, details["sha256"], expected_bytes=details.get("size_bytes", details.get("bytes")))
    counts, available = [np.load(root / name, mmap_mode="r", allow_pickle=False) for name in names]
    if (counts.shape != (catalog.count,) or available.shape != (catalog.count,)
            or counts.dtype != np.dtype("<u8") or available.dtype != np.dtype("u1")
            or np.any(available > 1)):
        raise ValueError("PMID counts/availability differ from actual NEW catalogue rows")
    def provider(pool):
        output = {}
        for row in pool:
            index = row.get("catalog_row_id")
            if index is None:
                continue
            if type(index) is not int or not 0 <= index < catalog.count:
                raise ValueError("Actual current-view catalogue row required for bibliographic prior")
            stored = catalog.arrays["keys"][index].decode("ascii")
            if stored != row["key"]:
                raise ValueError("PMID catalogue identity/row mismatch")
            if available[index]:
                output[row["key"]] = {"pubchem_pmid_count": int(counts[index]), "pubchem_pmid_available": 1}
        return output
    provider.provenance = {"available": True, "count_sha256": files[names[0]]["sha256"],
        "availability_sha256": files[names[1]]["sha256"], "catalogue_manifest_sha256": catalog.manifest_sha256,
        "dynamic_or_denied_row_key_lookup_performed": False}
    return provider


def _stage5_worker_initialize(descriptor, implementation, worker_session_root, tiered_audit):
    """Install an explicitly partial runtime verifier in this CPU-only child.

    Stage4 scientific code is unchanged. The replacement is confined to a fresh
    spawn child and reports its weaker SHA scope honestly. Mutable new masks and
    small assets still receive full actual SHA checks.
    """
    from src.inference.stage5_bundle import TieredAssetVerifier
    from src.retrieval import stage4_catalog
    from src.pipeline import stage4_parallel
    original = stage4_catalog.OnceSHA256Verifier
    def factory():
        return TieredAssetVerifier(**tiered_audit) if tiered_audit else original()
    stage4_catalog.OnceSHA256Verifier = factory
    try:
        stage4_parallel._worker_initialize(descriptor, implementation, worker_session_root)
    finally:
        stage4_catalog.OnceSHA256Verifier = original
    from src.retrieval.stage5_spectral_library import from_descriptors
    from src.retrieval.stage5_spectral_library import collect_continuous_stage2_evidence
    worker = stage4_parallel._WORKER
    worker["library"] = from_descriptors(worker["library"],
        descriptor["options"].get("stage5_external_libraries", []), verifier=factory())
    # prepare_task performs this import inside each call; replacing an unrelated
    # attribute on stage4_parallel would silently leave the old collector live.
    from src.pipeline import stage4_features as legacy_features
    legacy_features.collect_continuous_stage2_evidence = collect_continuous_stage2_evidence
    worker["stage5_integrity_policy"] = factory().report()["policy"]
    for name in ("mass_order", "sorted_masses", "row_id_to_index", "index_offsets", "raw_offsets"):
        value = getattr(worker["library"], name, None)
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    stage4_parallel._worker_profile = _stage5_worker_profile
    if worker_session_root is not None:
        directory = Path(worker_session_root)
        profile = _stage5_worker_profile()
        body = {"session": directory.name, "profile": profile, "profile_sha256": digest(profile)}
        target = directory / (str(os.getpid()) + ".json")
        pending = target.with_suffix(".pending")
        pending.write_bytes(stage4_parallel._encoded(body) + b"\n")
        pending.chmod(0o600)
        pending.replace(target)


from src.pipeline.stage4_parallel import ParallelChemistry, _worker_profile as _base_worker_profile


def _stage5_worker_profile():
    """Audit every actual source mmap and the separate small routing arrays.

    There is deliberately no fake global concatenated peak mmap. Metadata and
    small route arrays are materialized; all large peak payloads remain in their
    individual readonly source mappings.
    """
    from src.pipeline import stage4_parallel as base
    worker = base._WORKER
    library = worker["library"]
    sources = getattr(library, "libraries", [library])
    original = worker["library"]
    worker["library"] = sources[0]
    try:
        profile = _base_worker_profile()
    finally:
        worker["library"] = original
    names = ("mz", "p", "w", "offsets", "mass_order", "sorted_masses", "row_id_to_index")
    readonly = [all(isinstance(getattr(source, name), np.memmap) and not getattr(source, name).flags.writeable
        for name in names) for source in sources]
    routes = ("mass_order", "sorted_masses", "row_id_to_index", "index_offsets", "raw_offsets")
    routing_readonly = all(not getattr(library, name).flags.writeable for name in routes if hasattr(library, name))
    profile.update(spectral_arrays_readonly_mmap=all(readonly), spectral_source_count=len(sources),
        spectral_readonly_mmap_by_source=readonly, small_global_routing_arrays_readonly=routing_readonly,
        global_concatenated_peak_array_created=False, readonly_mmap=profile["catalogue"]["read_only_mmaps"] and all(readonly),
        stage5_initializer_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        stage5_integrity_policy=worker.get("stage5_integrity_policy"))
    return profile


class Stage5ParallelChemistry(ParallelChemistry):
    """Spawn pool with one read-only mmap initialization per actual worker."""
    def __init__(self, descriptor, *, max_workers=20, start_method="spawn", tiered_audit):
        super().__init__(descriptor, max_workers=max_workers, start_method=start_method)
        self.tiered_audit = dict(tiered_audit)

    def __enter__(self):
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        import uuid
        from src.pipeline import stage4_parallel as base
        if self.executor is not None:
            return self
        if base._ENV_OWNER is not None:
            raise RuntimeError("Concurrent CPU pools cannot race spawn environment ownership")
        base._ENV_OWNER = self
        cache = base._safe_directory(self.descriptor.cache_root)
        self.worker_session_root = base._safe_directory(cache / "worker_sessions" / (str(os.getpid()) + "-" + uuid.uuid4().hex))
        if self.descriptor.graph_cache_root:
            from src.inference.stage4_mechanical_cache import MechanicalGraphCache
            graph = MechanicalGraphCache(self.descriptor.graph_cache_root)
            graph.close()
        updates = {name: "1" for name in base.THREAD_ENV}
        updates["NUMBA_CACHE_DIR"] = str(base._safe_directory(cache / "numba"))
        for name, value in updates.items():
            self._old_environment[name] = os.environ.get(name)
            os.environ[name] = value
        from dataclasses import asdict
        try:
            self.executor = ProcessPoolExecutor(max_workers=self.max_workers,
                mp_context=multiprocessing.get_context(self.start_method), initializer=_stage5_worker_initialize,
                initargs=(asdict(self.descriptor), self.implementation, str(self.worker_session_root), self.tiered_audit))
        except BaseException:
            self.close()
            raise
        return self

    def report(self):
        result = super().report()
        result.update(stage5_initializer_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            integrity_policy=("upload_full_sha256_then_runtime_manifest_sizes_headers_and_small_model_sha256"
                if self.tiered_audit else "full_sha256_once_per_unchanged_file_entity_in_each_worker_process"),
            runtime_full_large_asset_sha256_performed=not bool(self.tiered_audit), catalogue_bytes_copied=0)
        return result


def predict_stage5(test_path, output_path, *, engine, ranker, expected_molecules=None, require_cuda=True):
    """All actual current test IDs run once; no fallback logic in this callable."""
    import polars as pl
    import pyarrow.parquet as pq
    from src.evaluation.stage4_np_views import NaturalProductMask
    from src.pipeline.stage2 import OBSERVED_COLUMNS
    from src.pipeline.stage5_features import dataset_feature_contract
    from src.inference.submission import write_submission
    if engine.fold is not None or set(engine.retriever.predictors) != set(range(5)):
        raise ValueError("Production requires exactly five independent fold models")
    started = time.monotonic()
    columns = [name for name in OBSERVED_COLUMNS if name in pq.read_schema(test_path).names]
    frame = pl.read_parquet(test_path, columns=columns)
    if frame.is_empty() or frame.schema.get("molecule_id") != pl.String or frame["molecule_id"].null_count():
        raise ValueError("Current test requires nonempty string molecule IDs")
    groups = {key[0]: value.to_dicts() for key, value in frame.partition_by("molecule_id", as_dict=True, maintain_order=True).items()}
    if expected_molecules is not None and len(groups) != expected_molecules:
        raise ValueError("Actual current test size differs from the requested replay")
    records = engine.build_features(groups, mask=NaturalProductMask("TEST", frozenset(), frozenset(), frozenset()), context_name="TEST")
    feature_seconds = time.monotonic() - started
    predictions = []
    for query in groups:
        guard = engine.guard_contexts.get(("TEST", query))
        ranked = ranker.rank(records[query], top_k=25, guard_context=guard, use_guard=True)
        if not ranked:
            raise ValueError("Full inference produced no legal candidate; no fallback is substituted")
        predictions.append({"molecule_id": query, "smiles": ";".join(row["smiles"] for row in ranked)})
    validation = write_submission(pl.DataFrame(predictions), list(groups), output_path)
    if require_cuda and not engine.runtime_cuda_verified:
        raise ValueError("No actual CUDA neural scoring proof was produced")
    result = {"status": FULL_STATUS if require_cuda else "STAGE5_DEVELOPMENT_INFERENCE",
        "model_scope": "5fold_ensemble", "test_molecules": len(groups), "test_spectra": frame.height,
        "actual_inference_molecules": len(groups), "fallback_molecules": 0,
        "all_current_test_molecules_inferred": True, "public_commit_shortcut_used": False,
        "submission_validation": validation, "elapsed_seconds": time.monotonic() - started,
        "feature_seconds": feature_seconds, "actual_cuda_scoring_verified": engine.runtime_cuda_verified,
        "feature_contract": dataset_feature_contract(), "model_score_binding": engine.stage5_model_binding,
        "stage5_profiles": engine.stage5_profiles, "runtime_profiles": engine.profiles,
        "parallel_execution": engine.execution_report(), "feature_algorithm_config": engine.feature_algorithm_config(),
        "catalogue": engine.catalog.report(), "kaggle_submitted": False}
    Path(output_path).with_name(REPORT_NAME).write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return result
