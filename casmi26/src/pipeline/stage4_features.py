"""Observed-only Stage4 candidate features, without reciprocal Stage2 ranks.

Known catalogue rows enter with their stored identity/metadata. No RDKit work is
performed here; generated candidates must be canonicalized by their generator.
Missing observations have explicit availability flags rather than invented peak
counts or assumed synthetic provenance.
"""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
import json
import math
from collections.abc import Mapping

import numpy as np

SCHEMA_VERSION = "casmi26-stage4-continuous-ranker-v2"
SOURCE_MEMBERSHIP_POLICY_VERSION = "actual_training_union_masked_references_v1"
SOURCE_NAMES = ("train", "coconut", "lotus", "npatlas", "hmdb", "chebi", "massspecgym", "pubchem")
DEFAULT_SOURCE_FLAGS = {name: 1 << i for i, name in enumerate(SOURCE_NAMES)}
FORBIDDEN_FIELDS = frozenset({"truth_smiles", "truth_key", "truth_formula", "true_formula", "label",
    "relevance", "is_true", "novelty_class", "is_natural_product_example"})
FEATURE_NAMES = (
    "stage2_best_entropy_sim", "stage2_nl_entropy_sim", "stage2_best_sqrt_cosine", "stage2_raw_score",
    "stage2_top1_margin", "stage2_candidate_gap_from_top1", "stage2_max_query_score",
    "stage2_mean_query_score", "stage2_top3_query_score", "stage2_instrument_match",
    "stage2_adduct_match", "stage2_energy_match", "stage2_matched_peaks", "stage2_matched_peaks_available",
    "stage2_same_mode_best_entropy", "stage2_cross_mode_best_entropy", "stage2_mode_evidence_available",
    "stage2_evidence_present", "stage2_parent_similarity", "cosine", "cosine_z", "cosine_gap_from_best",
    "fp_logodds", "fp_loglikelihood", "fp_soft_tanimoto", "fp_soft_cosine", "fp_channels_available",
    "formula_probability", "formula_rank", "formula_rank_available", "formula_log_probability",
    "np_likeness", *["in_" + name for name in SOURCE_NAMES], "in_natural_product_source", "source_count",
    "unknown_source_count", "enveda180_only", "synthetic_annotation_available", "is_enveda180_only_synthetic",
    "virtual_np_candidate", "virtual_route_prior", "analog_candidate", "metfrag_weighted_explained_intensity",
    "metfrag_top15_explained_fraction", "metfrag_neutral_loss_score", "metfrag_precursor_ppm_log_likelihood",
    "metfrag_precursor_ppm_mean", "metfrag_fragment_count", "metfrag_truncated", "metfrag_supported_spectra",
    "metfrag_ppm_available", "metfrag_features_available", "metfrag_fragmentation_supported", "precursor_signed_ppm",
    "precursor_abs_ppm", "precursor_ppm_gaussian_loglikelihood", "precursor_ppm_features_available",
    "test_network_score", "test_network_features_available", "query_spectrum_count", "query_tims_fraction",
    "query_positive_fraction", "query_negative_fraction", "candidate_exact_mass", "mass_abs_error_ppm",
    "candidate_in_catalog",
)


def source_membership_policy():
    """The train feature means available context, never global source history."""
    policy = {"version": SOURCE_MEMBERSHIP_POLICY_VERSION,
        "effective_training_membership": "actual_allowed_nn_training_keys_union_current_masked_allowed_reference_keys",
        "candidate_identity_namespace": "verified_official_identity_keys",
        "training_membership_keys_required": True, "query_truth_or_novelty_used": False,
        "non_train_external_source_bits_preserved": True,
        "source_count_uses_effective_train_bit": True, "duplicate_merge_reapplies_effective_train_bit": True,
        "raw_source_flags": "audit_only_never_learned_features",
        "production_membership": "actual_all_public_training_corpus_and_allowed_reference_keys",
        "np_likeness": "unchanged_structure_only_rdkit_public_np_score_not_source_flags"}
    return {**policy, "sha256": hashlib.sha256(json.dumps(policy,sort_keys=True,separators=(",", ":")).encode()).hexdigest()}


def dataset_feature_contract():
    names = list(FEATURE_NAMES)
    policy = source_membership_policy()
    schema_binding = {"schema_version": SCHEMA_VERSION, "feature_names": names,
        "source_membership_policy_sha256": policy["sha256"]}
    return {"schema_version": SCHEMA_VERSION, "feature_names": names,
        "schema_sha256": hashlib.sha256(json.dumps(schema_binding,sort_keys=True,separators=(",", ":")).encode()).hexdigest(),
        "source_membership_policy": policy, "source_membership_policy_sha256": policy["sha256"],
        "stage2_reciprocal_rank_used": False, "query_labels_used": False,
        "unknown_measurements": "zero plus named availability flags",
        "natural_product_sources": ["coconut", "lotus", "npatlas"],
        "massspecgym_implies_synthetic": False,
        "enveda180_synthetic_requires_explicit_annotation": True,
        "fingerprint_calibration": "(raw_logit-log(pos_weight))/temperature; not a measured calibration guarantee"}


def _number(value, name, default=0.):
    if value is None:
        return float(default)
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Nonfinite candidate feature: " + name)
    return result


def _no_labels(value, name):
    if FORBIDDEN_FIELDS.intersection(value):
        raise ValueError(name + " contains a forbidden truth/label field")


def _mapping(candidate):
    if is_dataclass(candidate):
        candidate = asdict(candidate)
    elif not isinstance(candidate, Mapping):
        candidate = vars(candidate)
    result = dict(candidate)
    _no_labels(result, "Candidate")
    key = result.get("key", result.get("tautomer_inchikey14"))
    smiles = result.get("smiles", result.get("normalized_smiles", result.get("canonical_smiles")))
    if not isinstance(key, str) or not key or not isinstance(smiles, str) or not smiles:
        raise ValueError("Every candidate needs an already verified key and serialized SMILES")
    result.update(key=key, smiles=smiles)
    result["catalog_row_id"] = result.get("catalog_row_id", result.get("row_id"))
    row = result["catalog_row_id"]
    if row is not None and (isinstance(row, (bool, np.bool_)) or not isinstance(row, (int, np.integer)) or row < 0):
        raise ValueError("Catalogue row ID must be a nonnegative integer or None")
    result["catalog_row_id"] = int(row) if row is not None else None
    return result


def source_features(flags, *, mapping=None, e180_evidence=None, effective_train_membership=None):
    """Decode provenance, replacing the train bit for a supplied real context.

    With no override this is a raw-provenance audit decoder. Formal feature
    construction always supplies an explicit candidate membership boolean.
    """
    if isinstance(flags, (bool, np.bool_)) or not isinstance(flags, (int, np.integer)) or flags < 0:
        raise ValueError("Source flags must be a nonnegative integer")
    mapping = dict(DEFAULT_SOURCE_FLAGS if mapping is None else mapping)
    values = list(mapping.values())
    if (any(type(value) is not int or value < 1 or value & (value - 1) for value in values)
            or len(set(values)) != len(values)):
        raise ValueError("Source mapping requires distinct positive power-of-two bits")
    if effective_train_membership is not None:
        if type(effective_train_membership) is not bool or "train" not in mapping:
            raise ValueError("Effective train membership needs an explicit Boolean and mapped train bit")
        flags = (int(flags) & ~mapping["train"]) | (mapping["train"] if effective_train_membership else 0)
    known_mask = 0
    for value in values:
        known_mask |= value
    result = {"in_" + name: float(bool(int(flags) & mapping.get(name, 0))) for name in SOURCE_NAMES}
    result.update(in_natural_product_source=float(any(result["in_" + name] for name in ("coconut", "lotus", "npatlas"))),
        source_count=float((int(flags) & known_mask).bit_count()),
        unknown_source_count=float((int(flags) & ~known_mask).bit_count()))
    evidence = {} if e180_evidence is None else dict(e180_evidence)
    if any(type(evidence.get(name)) is not bool for name in evidence if name in {"enveda180_only", "explicitly_synthetic"}):
        raise ValueError("E180 evidence must use explicit boolean annotations")
    annotated = "enveda180_only" in evidence and "explicitly_synthetic" in evidence
    result.update(enveda180_only=float(evidence.get("enveda180_only", False)),
        synthetic_annotation_available=float(annotated),
        is_enveda180_only_synthetic=float(annotated and evidence["enveda180_only"] and evidence["explicitly_synthetic"]))
    return result


def fingerprint_channels(raw_logits, candidate_fingerprints, *, pos_weight=20., temperature=1., bias=0.,
                         packed=False, bit_count=None):
    """Numpy oracle for the identically defined GPU fingerprint channels.

    Subtracting log(pos_weight) reverses the ideal weighted-BCE logit shift. It
    does not substitute for measured held-out temperature calibration.
    """
    logits = np.asarray(raw_logits, dtype=np.float64)
    targets = np.asarray(candidate_fingerprints)
    if logits.ndim != 1 or not logits.size or not np.isfinite(logits).all():
        raise ValueError("Fingerprint logits must be one finite query vector")
    if not math.isfinite(float(pos_weight)) or pos_weight <= 0 or not math.isfinite(float(temperature)) or temperature <= 0:
        raise ValueError("Fingerprint calibration needs positive finite weight and temperature")
    if not math.isfinite(float(bias)):
        raise ValueError("Nonfinite fingerprint calibration bias")
    if packed:
        if targets.ndim != 2 or targets.dtype != np.uint8:
            raise ValueError("Packed fingerprints require a uint8 candidate-by-byte matrix")
        count = logits.size if bit_count is None else bit_count
        if count != logits.size or targets.shape[1] * 8 < count:
            raise ValueError("Packed fingerprint width differs from predicted bits")
        targets = np.unpackbits(targets, axis=1, bitorder="little", count=count)
    targets = np.asarray(targets, dtype=np.float64)
    if targets.ndim != 2 or targets.shape[1] != logits.size or not np.isin(targets, (0., 1.)).all():
        raise ValueError("Fingerprints must be binary and aligned with all predicted bits")
    calibrated = (logits - math.log(float(pos_weight))) / float(temperature) + float(bias)
    probability = np.exp(-np.logaddexp(0., -calibrated))
    dot = targets @ probability
    nbits = targets.sum(axis=1)
    union = probability.sum() + nbits - dot
    cosine_den = np.linalg.norm(probability) * np.sqrt(nbits)
    logodds = targets @ calibrated
    loglike = (logodds - np.logaddexp(0., calibrated).sum()) / logits.size
    return {"fp_logodds": logodds, "fp_loglikelihood": loglike,
        "fp_soft_tanimoto": np.divide(dot, union, out=np.zeros_like(dot), where=union > 0),
        "fp_soft_cosine": np.divide(dot, cosine_den, out=np.zeros_like(dot), where=cosine_den > 0)}


def _stage2_rows(evidence):
    if evidence is None:
        return []
    if isinstance(evidence, Mapping):
        if "multi" in evidence:
            rows = [(row, False) for row in evidence.get("multi", [])]
            rows += [(row, True) for row in evidence.get("generated", [])]
            return rows
        if "key" in evidence or "tautomer_inchikey14" in evidence:
            return [(evidence, False)]
        # Key-indexed actual Stage2 rows.
        return [(dict(value, key=key), False) for key, value in evidence.items()]
    return [(row, row.get("candidate_origin") == "generated_from_allowed_reference_parent") for row in evidence]


def stage2_continuous_features(evidence, *, config=None):
    """Retain direct continuous evidence and actual parent evidence separately."""
    from src.pipeline.stage2 import candidate_score, configuration
    settings = configuration(config)
    found = {}
    for raw, generated in _stage2_rows(evidence):
        row = dict(raw)
        _no_labels(row, "Stage2 evidence")
        key = row.get("key", row.get("tautomer_inchikey14"))
        if not isinstance(key, str) or not key:
            raise ValueError("Stage2 evidence lacks its official candidate key")
        component = dict(row.get("components", {}))
        _no_labels(component, "Stage2 components")
        queries = row.get("query_components") or [component]
        if any(not isinstance(q, Mapping) for q in queries):
            raise ValueError("Stage2 query components must be mappings")
        for query in queries:
            _no_labels(query, "Stage2 query components")
        if generated:
            score = row.get("fused_score")
            if score is None:
                score = settings["analog_weight"] * _number(row.get("parent_score"), "parent_score")
                score += .03 * _number(row.get("neutral_loss_evidence"), "neutral_loss_evidence")
                score += .01 * max(-1., min(1., _number(row.get("np_heuristic_score"), "np_heuristic_score")))
                score += .01 * _number(row.get("known_structure_prior"), "known_structure_prior")
        else:
            score = row.get("fused_score", row.get("score"))
            if score is None:
                score = candidate_score(row, settings["weights"], "entropy_multi")
        data = {"stage2_raw_score": _number(score, "stage2_raw_score"), "stage2_evidence_present": 1.,
            "stage2_parent_similarity": _number(row.get("parent_score"), "stage2_parent_similarity") if generated else 0.}
        names = {"stage2_best_entropy_sim": "entropy", "stage2_nl_entropy_sim": "neutral_loss_entropy",
            "stage2_best_sqrt_cosine": "sqrt_cosine", "stage2_instrument_match": "instrument_match",
            "stage2_adduct_match": "adduct_match", "stage2_energy_match": "energy_match"}
        for out, source in names.items():
            data[out] = max((_number(q.get(source), source) for q in queries), default=0.) if not generated else 0.
        data.update(stage2_max_query_score=_number(component.get("max_score"), "max_score"),
            stage2_mean_query_score=_number(component.get("mean_score"), "mean_score"),
            stage2_top3_query_score=_number(component.get("top3_score"), "top3_score"))
        matched = component.get("matched_peaks", row.get("matched_peaks"))
        if matched is not None and (_number(matched, "matched_peaks") < 0 or not float(matched).is_integer()):
            raise ValueError("Matched peak count must be a nonnegative integer")
        data.update(stage2_matched_peaks=_number(matched, "matched_peaks"), stage2_matched_peaks_available=float(matched is not None))
        same = row.get("same_mode_best_entropy", component.get("same_mode_best_entropy"))
        cross = row.get("cross_mode_best_entropy", component.get("cross_mode_best_entropy"))
        data.update(stage2_same_mode_best_entropy=_number(same, "same_mode_best_entropy"),
            stage2_cross_mode_best_entropy=_number(cross, "cross_mode_best_entropy"),
            stage2_mode_evidence_available=float(same is not None and cross is not None))
        if key not in found:
            found[key] = data
        else:
            found[key] = {name: max(found[key].get(name, 0.), value) for name, value in data.items()}
    ranked = sorted((value["stage2_raw_score"] for value in found.values()), reverse=True)
    best = ranked[0] if ranked else 0.
    margin = best - ranked[1] if len(ranked) > 1 else best
    for value in found.values():
        value.update(stage2_top1_margin=margin, stage2_candidate_gap_from_top1=best - value["stage2_raw_score"])
    return found


def _aligned(candidates, channels):
    if channels is None:
        return [{} for _ in candidates]
    if not isinstance(channels, Mapping):
        raise ValueError("Aligned channels must be key-indexed mappings or named candidate-aligned columns")
    keys = {c["key"] for c in candidates}
    if all(key in keys and isinstance(value, Mapping) for key, value in channels.items()):
        output = [dict(channels.get(c["key"], {})) for c in candidates]
    else:
        output = [{} for _ in candidates]
        for name, values in channels.items():
            array = np.asarray(values)
            if array.shape != (len(candidates),):
                raise ValueError("Channel column does not align with the candidate pool: " + str(name))
            for index, value in enumerate(array):
                output[index][name] = value
    for value in output:
        _no_labels(value, "Aligned channel")
    return output


def _query_features(context):
    context = {} if context is None else context
    if isinstance(context, Mapping):
        _no_labels(context, "Observed query context")
        result = {name: _number(context.get(name), name) for name in
            ("query_spectrum_count", "query_tims_fraction", "query_positive_fraction", "query_negative_fraction")}
        if result["query_spectrum_count"] < 0 or any(not 0 <= result[name] <= 1 for name in
                ("query_tims_fraction", "query_positive_fraction", "query_negative_fraction")):
            raise ValueError("Observed query counts/fractions outside their supported range")
        return result
    rows = list(context)
    for row in rows:
        _no_labels(row, "Observed query spectrum")
    n = len(rows)
    return {"query_spectrum_count": float(n),
        "query_tims_fraction": sum("timstof" in str(r.get("instrument_type", "")).lower().replace(" ", "").replace("-", "") for r in rows) / max(1, n),
        "query_positive_fraction": sum(str(r.get("ionization_mode", "")).lower() in ("positive", "+", "pos") for r in rows) / max(1, n),
        "query_negative_fraction": sum(str(r.get("ionization_mode", "")).lower() in ("negative", "-", "neg") for r in rows) / max(1, n)}


def build_query_features(candidates, *, stage2_evidence=None, aligned_channels=None, query_context=None,
                         provenance=None, source_flag_mapping=None, e180_annotations=None, top_k=150,
                         stage2_config=None, query_neutral_mass=None, training_membership_keys=None):
    """Build deterministic top-K unique, label-free feature records.

    Candidate identity must already be checked at the source boundary. The pool
    is selected using observed/model evidence, before ranking labels are joined.
    ``aligned_channels`` accepts key->channel dictionaries or named N-vectors.
    ``training_membership_keys`` must be the context's actual allowed supervised
    NN identities union CURRENT masked reference identities, provided by the
    audited context builder. It is not constructed from this query's truth.
    """
    if type(top_k) is not int or top_k < 1:
        raise ValueError("Positive candidate shortlist limit required")
    if (not isinstance(training_membership_keys, (set,frozenset))
            or any(not isinstance(key,str) or not key for key in training_membership_keys)):
        raise ValueError("Explicit actual training_membership_keys set is required")
    membership = frozenset(training_membership_keys)
    mapping = dict(DEFAULT_SOURCE_FLAGS if source_flag_mapping is None else source_flag_mapping)
    if "train" not in mapping:
        raise ValueError("Contextual provenance requires an explicit train source bit")
    raw = [_mapping(value) for value in candidates]
    aligned = _aligned(raw, aligned_channels)
    spectral = stage2_continuous_features(stage2_evidence, config=stage2_config)
    context = _query_features(query_context)
    rows = {}
    fp_names = ("fp_logodds", "fp_loglikelihood", "fp_soft_tanimoto", "fp_soft_cosine")
    frag_names = ("metfrag_weighted_explained_intensity", "metfrag_top15_explained_fraction", "metfrag_neutral_loss_score",
        "metfrag_precursor_ppm_log_likelihood", "metfrag_precursor_ppm_mean", "metfrag_fragment_count",
        "metfrag_truncated", "metfrag_supported_spectra", "metfrag_ppm_available")
    for candidate, channel in zip(raw, aligned):
        key = candidate["key"]
        feature = dict.fromkeys(FEATURE_NAMES, 0.)
        feature.update(context)
        feature.update(spectral.get(key, {}))
        feature.update(source_features(candidate.get("source_flags", 0), mapping=source_flag_mapping,
            e180_evidence=(e180_annotations or {}).get(key), effective_train_membership=key in membership))
        feature["cosine"] = _number(channel.get("cosine"), "cosine")
        for name in fp_names + frag_names + ("virtual_route_prior", "test_network_score", "precursor_signed_ppm",
                "precursor_ppm_gaussian_loglikelihood"):
            feature[name] = _number(channel.get(name, candidate.get(name)), name)
        if not -1.00001 <= feature["cosine"] <= 1.00001:
            raise ValueError("Retriever cosine outside [-1,1]")
        if any(not 0 <= feature[name] <= 1.00001 for name in ("fp_soft_tanimoto", "fp_soft_cosine")):
            raise ValueError("Soft fingerprint similarity outside [0,1]")
        feature["fp_channels_available"] = float(all(name in channel for name in fp_names))
        feature["metfrag_features_available"] = float(all(name in channel for name in frag_names))
        feature["metfrag_fragmentation_supported"] = float(feature["metfrag_fragment_count"] > 0 and feature["metfrag_supported_spectra"] > 0)
        feature["test_network_features_available"] = float("test_network_score" in channel or "test_network_score" in candidate)
        feature["precursor_ppm_features_available"] = float("precursor_signed_ppm" in channel and "precursor_ppm_gaussian_loglikelihood" in channel)
        if "precursor_signed_ppm" not in channel and "metfrag_precursor_ppm_mean" in channel:
            feature["precursor_signed_ppm"] = feature["metfrag_precursor_ppm_mean"]
        if "precursor_ppm_gaussian_loglikelihood" not in channel and "metfrag_precursor_ppm_log_likelihood" in channel:
            feature["precursor_ppm_gaussian_loglikelihood"] = feature["metfrag_precursor_ppm_log_likelihood"]
        if "metfrag_ppm_available" in channel:
            feature["precursor_ppm_features_available"] = float(bool(channel["metfrag_ppm_available"]))
        feature["precursor_abs_ppm"] = abs(feature["precursor_signed_ppm"])
        probability = _number(channel.get("formula_probability"), "formula_probability")
        if not 0 <= probability <= 1:
            raise ValueError("Formula probability outside [0,1]")
        feature["formula_probability"] = probability
        feature["formula_log_probability"] = math.log(max(probability, 1e-12))
        rank = channel.get("formula_rank")
        if rank is not None and (isinstance(rank, (bool, np.bool_)) or not float(rank).is_integer() or rank < 1):
            raise ValueError("Formula rank must be a positive integer when available")
        feature["formula_rank"] = _number(rank, "formula_rank")
        feature["formula_rank_available"] = float(rank is not None)
        feature["np_likeness"] = _number(candidate.get("np_likeness"), "np_likeness")
        origin = str(candidate.get("origin", candidate.get("candidate_origin", candidate.get("candidate_source", ""))))
        feature["virtual_np_candidate"] = float("virtual" in origin or candidate.get("is_virtual_np") is True)
        feature["analog_candidate"] = float("analog" in origin or "generated_from_allowed_reference_parent" in origin)
        feature["candidate_exact_mass"] = _number(candidate.get("exact_mass", candidate.get("exact_neutral_mass")), "candidate_exact_mass")
        feature["candidate_in_catalog"] = float(candidate["catalog_row_id"] is not None)
        if query_neutral_mass is not None:
            mass = _number(query_neutral_mass, "query_neutral_mass")
            if mass <= 0:
                raise ValueError("Query neutral mass must be positive")
            feature["mass_abs_error_ppm"] = abs(feature["candidate_exact_mass"] - mass) / mass * 1e6
        priority = _number(channel.get("preselection_score"), "preselection_score", default=(
            .45 * (feature["cosine"] + 1.) / 2. + .2 * feature["fp_soft_tanimoto"]
            + .2 * feature["stage2_best_entropy_sim"] + .1 * probability + .05 * feature["in_natural_product_source"]))
        row = {"key": key, "smiles": candidate["smiles"], "catalog_row_id": candidate["catalog_row_id"],
            "features": feature, "preselection_score": priority,
            "source_flags_audit": {"raw_source_flags": int(candidate.get("source_flags",0)),
                "effective_train_membership": key in membership}}
        if key in rows:
            old = rows[key]
            if old["catalog_row_id"] is not None and row["catalog_row_id"] is not None and old["catalog_row_id"] != row["catalog_row_id"]:
                raise ValueError("A deduplicated candidate key maps to conflicting catalogue rows")
            winner = min((old, row), key=lambda r: (-r["preselection_score"], r["catalog_row_id"] is None, r["smiles"]))
            # Do not fabricate mixed neural scores; retain one complete evidence row.
            merged_flags = int(candidate.get("source_flags", 0)) | int(old.get("_source_flags", 0))
            winner["features"].update(source_features(merged_flags, mapping=source_flag_mapping,
                e180_evidence=(e180_annotations or {}).get(key), effective_train_membership=key in membership))
            winner["_source_flags"] = merged_flags
            winner["source_flags_audit"] = {"raw_source_flags": merged_flags, "effective_train_membership": key in membership}
            known_row = old["catalog_row_id"] if old["catalog_row_id"] is not None else row["catalog_row_id"]
            winner["catalog_row_id"] = known_row
            winner["features"]["candidate_in_catalog"] = float(known_row is not None)
            rows[key] = winner
        else:
            row["_source_flags"] = int(candidate.get("source_flags", 0))
            rows[key] = row
    unique = list(rows.values())
    cosines = np.asarray([row["features"]["cosine"] for row in unique], dtype=np.float64)
    if len(cosines):
        mean, std, best = cosines.mean(), cosines.std(), cosines.max()
        for row in unique:
            row["features"]["cosine_z"] = float((row["features"]["cosine"] - mean) / std) if std > 0 else 0.
            row["features"]["cosine_gap_from_best"] = float(best - row["features"]["cosine"])
    unique.sort(key=lambda row: (-row["preselection_score"], row["key"], row["smiles"]))
    selected = unique[:top_k]
    for row in selected:
        row.pop("_source_flags", None)
        if list(row["features"]) != list(FEATURE_NAMES) or not np.isfinite(list(row["features"].values())).all():
            raise ValueError("Feature schema or finite-value contract changed")
    return {"schema_version": SCHEMA_VERSION, "feature_names": list(FEATURE_NAMES),
        "feature_contract": dataset_feature_contract(), "candidates": selected,
        "source_membership_audit": {"policy_sha256": source_membership_policy()["sha256"],
            "actual_membership_key_count": len(membership), "raw_flags_are_audit_only": True,
            "raw_train_flag_candidates": sum(bool(row["source_flags_audit"]["raw_source_flags"] & mapping["train"]) for row in selected),
            "effective_train_candidates": sum(row["features"]["in_train"] == 1. for row in selected)},
        "unique_pool_size": len(unique), "shortlist_limit": top_k,
        "checkpoint_provenance": dict(provenance or {}), "query_labels_used": False,
        "stage2_reciprocal_rank_used": False}


def feature_matrix(record):
    if record.get("schema_version") != SCHEMA_VERSION or record.get("feature_names") != list(FEATURE_NAMES):
        raise ValueError("Feature schema differs from the Stage4 ranking contract")
    if (record.get("feature_contract") != dataset_feature_contract()
            or record.get("source_membership_audit",{}).get("policy_sha256") != source_membership_policy()["sha256"]):
        raise ValueError("Feature source-membership policy differs from the Stage4 ranking contract")
    values = []
    for row in record.get("candidates", []):
        if list(row["features"]) != list(FEATURE_NAMES):
            raise ValueError("Candidate feature ordering differs from declared schema")
        values.append([_number(row["features"][name], name) for name in FEATURE_NAMES])
    return np.asarray(values, dtype=np.float64).reshape((-1, len(FEATURE_NAMES)))


def _greedy_peak_count(qmz, rmz, tolerance_da, tolerance_ppm):
    count, i, j = 0, 0, 0
    while i < len(qmz) and j < len(rmz):
        delta = qmz[i] - rmz[j]
        tolerance = max(tolerance_da, max(qmz[i], rmz[j]) * tolerance_ppm * 1e-6)
        if abs(delta) <= tolerance:
            count += 1; i += 1; j += 1
        elif delta < 0:
            i += 1
        else:
            j += 1
    return count


_PEAK_COUNT_KERNEL = None
_PEAK_COUNT_BACKEND = None


def matched_peak_count(query_mz, reference_mz, *, tolerance_da=.02, tolerance_ppm=10.):
    """Direct, non-reusing count under exactly the Stage2 pair tolerance."""
    global _PEAK_COUNT_KERNEL, _PEAK_COUNT_BACKEND
    query, reference = np.asarray(query_mz, dtype=np.float64), np.asarray(reference_mz, dtype=np.float64)
    if (query.ndim != 1 or reference.ndim != 1 or not np.isfinite(query).all()
            or not np.isfinite(reference).all() or np.any(query <= 0) or np.any(reference <= 0)
            or np.any(np.diff(query) < 0) or np.any(np.diff(reference) < 0)
            or not math.isfinite(tolerance_da) or not math.isfinite(tolerance_ppm)
            or tolerance_da < 0 or tolerance_ppm < 0):
        raise ValueError("Matched peak counting needs finite sorted positive m/z and nonnegative tolerances")
    if _PEAK_COUNT_KERNEL is None:
        try:
            import numba
            _PEAK_COUNT_KERNEL = numba.njit(cache=True)(_greedy_peak_count)
            _PEAK_COUNT_BACKEND = "numba"
        except ImportError:
            _PEAK_COUNT_KERNEL, _PEAK_COUNT_BACKEND = _greedy_peak_count, "python"
    return int(_PEAK_COUNT_KERNEL(query, reference, float(tolerance_da), float(tolerance_ppm)))


def collect_continuous_stage2_evidence(spectra, library, allowed_reference_ids, *, candidate_keys=None,
        config=None, enable_analog=True, denied_reference_keys=(), max_extra_reference_spectra=10000,
        max_extra_reference_pairs=100000):
    """Preserve Stage2 generation and add genuine peak-count/cross-mode evidence.

    Supplemental scans use the SAME allowed-reference mask and physical mass
    envelope. The optional denied keys are a caller's evaluation/library policy,
    never an input to the model feature vector. If the explicit extra-work budget
    would be exceeded, no partial maxima are presented as complete observations.
    Cross-only matches receive their dedicated channel and zero direct Stage2
    score, rather than pretending to be a high-confidence same-mode library hit.
    """
    from dataclasses import replace
    import time
    from src.pipeline.stage2 import collect_molecule_features, configuration, observed_spectra
    from src.retrieval.spectral_library import _params, _queries
    settings = configuration(config)
    if (type(max_extra_reference_spectra) is not int or max_extra_reference_spectra < 1
            or type(max_extra_reference_pairs) is not int or max_extra_reference_pairs < 1):
        raise ValueError("Positive explicit supplementary retrieval budgets required")
    mask = library.prepare_reference_mask(allowed_reference_ids).copy()
    denied = set(denied_reference_keys)
    if denied:
        mask &= ~library.metadata['tautomer_inchikey14'].is_in(sorted(denied)).to_numpy()
    started = time.monotonic()
    result = collect_molecule_features(spectra, library, mask, candidate_keys=candidate_keys,
        config=settings, enable_analog=enable_analog)
    base_seconds = time.monotonic() - started
    extra_started = time.monotonic()
    params = _params(settings)
    observed = observed_spectra(spectra)
    prepared = _queries(observed, params)
    selected = set()
    for hypothesis in result['mass']['mass_hypotheses'][:settings['max_mass_hypotheses']]:
        mass = float(hypothesis['neutral_mass'])
        ppm = max(params.mass_ppm, float(hypothesis.get('ppm_window', params.mass_ppm)))
        selected.update(int(i) for i in library._window(mass, ppm, mask))
    diagnostics = {"base_retrieval_seconds": base_seconds, "extra_references_in_allowed_mass_windows": len(selected),
        "extra_query_reference_pairs": len(selected) * len(prepared), "source_reference_mask_reused": True,
        "denied_reference_keys": len(denied), "partial_maxima_returned_as_complete": False,
        "matched_peaks_definition": "maximum direct non-reusing peak count over allowed query/reference pairs",
        "same_cross_mode_definition": "maximum direct entropy over known same/opposite polarity reference pairs"}
    if len(selected) > max_extra_reference_spectra or len(selected) * len(prepared) > max_extra_reference_pairs:
        diagnostics.update(status="SUPPLEMENTARY_BUDGET_EXCEEDED", complete=False,
            extra_retrieval_seconds=time.monotonic()-extra_started)
        result['continuous_diagnostics'] = diagnostics
        return result
    allowed_keys = None if candidate_keys is None else set(candidate_keys)
    extra, representatives = {}, {}
    all_modes = replace(params, same_mode_only=False)
    for index in sorted(selected):
        reference_mz, _, _, reference = library._reference(index)
        key = reference['tautomer_inchikey14']
        if key in denied or (allowed_keys is not None and key not in allowed_keys):
            continue
        row = extra.setdefault(key, {"matched_peaks": 0, "same_mode_best_entropy": 0.,
            "cross_mode_best_entropy": 0., "mode_pairs_complete": True})
        representatives.setdefault(key, reference)
        for query in prepared:
            score = library._score(query, index, all_modes)
            if score is None:
                raise RuntimeError("All-mode supplemental scorer unexpectedly dropped a permitted pair")
            row['matched_peaks'] = max(row['matched_peaks'], matched_peak_count(query['mz'], reference_mz,
                tolerance_da=params.fragment_tolerance_da, tolerance_ppm=params.fragment_tolerance_ppm))
            qmode, rmode = str(query.get('ionization_mode') or '').lower(), str(reference.get('ionization_mode') or '').lower()
            normalize = {"+": "positive", "pos": "positive", "-": "negative", "neg": "negative"}
            qmode, rmode = normalize.get(qmode, qmode), normalize.get(rmode, rmode)
            if qmode not in {'positive','negative'} or rmode not in {'positive','negative'}:
                row['mode_pairs_complete'] = False
                continue
            name = 'same_mode_best_entropy' if qmode == rmode else 'cross_mode_best_entropy'
            row[name] = max(row[name], float(score['entropy']))
    existing = {row['tautomer_inchikey14']: row for row in result['multi']}
    for key, measurements in extra.items():
        if key not in existing:
            reference = representatives[key]
            row = {'tautomer_inchikey14': key, 'normalized_smiles': reference['normalized_smiles'],
                'exact_neutral_mass': float(reference['exact_neutral_mass']),
                'reference_row_id': int(reference['row_id']), 'fused_score': 0., 'score': 0.,
                'components': {}, 'candidate_origin': 'cross_mode_spectral_evidence_only'}
            result['multi'].append(row); existing[key] = row
        row = existing[key]
        row['matched_peaks'] = measurements['matched_peaks']
        if measurements['mode_pairs_complete']:
            row.update({name: measurements[name] for name in ('same_mode_best_entropy','cross_mode_best_entropy')})
    diagnostics.update(status="CONTINUOUS_SPECTRAL_EVIDENCE_COMPLETED", complete=True,
        extra_candidate_keys=len(extra), peak_count_backend=_PEAK_COUNT_BACKEND,
        extra_retrieval_seconds=time.monotonic()-extra_started)
    result['continuous_diagnostics'] = diagnostics
    return result
