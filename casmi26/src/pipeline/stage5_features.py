"""Stage5 label-free ranking features with train-independent provenance.

Stage4 remains byte-for-byte reproducible.  This is a new schema and cannot be
loaded by its trained ranker.  A catalogue row's physical existence is distinct
from its membership in the six reviewed external structure channels.  In
particular, a train-only or MassSpecGym-only row has external_source_count=0 in
*both* CV and production.  A masked Class-3 product must still be independently
generated; this module never resolves a denied key back to its catalogue row.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import hashlib
import json
import math

import numpy as np

from src.pipeline import stage4_features as legacy

SCHEMA_VERSION = "casmi26-stage5-clean-continuous-ranker-v1"
SOURCE_POLICY_VERSION = "six_external_sources_independent_of_training_membership_v1"
SCORE_BINDING_VERSION = "casmi26-stage5-model-score-binding-v1"
EXTERNAL_SOURCE_NAMES = ("coconut", "lotus", "npatlas", "hmdb", "chebi", "pubchem")
DEFAULT_SOURCE_FLAGS = dict(legacy.DEFAULT_SOURCE_FLAGS)
# These may remain in a private audit, never in either learned ranker matrix.
REMOVED_FEATURE_NAMES = frozenset({"in_train", "source_count", "unknown_source_count",
    "in_massspecgym", "enveda180_only", "synthetic_annotation_available",
    "is_enveda180_only_synthetic"})
FORWARD_FEATURE_NAMES = ("iceberg_entropy", "iceberg_cosine", "iceberg_available",
    "glacier_entropy", "glacier_cosine", "glacier_available", "z_iceberg", "z_glacier",
    "z_forward_mean", "forward_any_available")
EXTRA_FEATURE_NAMES = ("external_source_count", "pubchem_pmid_log1p", "pubchem_pmid_available",
    *FORWARD_FEATURE_NAMES)
FEATURE_NAMES = tuple(name for name in legacy.FEATURE_NAMES if name not in REMOVED_FEATURE_NAMES) + EXTRA_FEATURE_NAMES
FORBIDDEN_FIELDS = legacy.FORBIDDEN_FIELDS | frozenset({"np_view", "NP_view", "view", "is_np",
    "is_natural_product", "natural_product", "class_label", "query_class", "gold_key", "gold_smiles"})


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def source_membership_policy():
    policy = {"version": SOURCE_POLICY_VERSION, "external_sources": list(EXTERNAL_SOURCE_NAMES),
        "train_bit_used": False, "training_membership_keys_used": False,
        "external_source_count": "sum_six_named_external_structure_bits_only",
        "unknown_bits_used": False, "massspecgym_bit_used": False,
        "candidate_in_catalog": "actual_nonnegative_catalogue_row_id_not_training_membership",
        "zero_external_sources_with_catalogue_row": "valid_in_both_cv_and_production",
        "query_truth_or_novelty_used": False, "raw_source_flags": "private_audit_only",
        "candidate_metadata": "actual_current_view_pool_only_no_denied_gold_row_lookup",
        "stage2_and_network_features": "recompute_from_current_view_permitted_references_and_anchors"}
    return {**policy, "sha256": _digest(policy)}


def dataset_feature_contract():
    policy = source_membership_policy()
    binding = {"schema_version": SCHEMA_VERSION, "feature_names": list(FEATURE_NAMES),
        "source_membership_policy_sha256": policy["sha256"]}
    return {**binding, "schema_sha256": _digest(binding), "source_membership_policy": policy,
        "removed_stage4_features": sorted(REMOVED_FEATURE_NAMES), "query_labels_used": False,
        "stage2_reciprocal_rank_used": False,
        "candidate_in_catalog_zero_external_count_is_valid": True,
        "forward_missingness": "zero_placeholders_plus_explicit_availability_not_observed_simulation",
        "pubchem_pmid": "log1p_actual_public_citation_count_plus_availability",
        "legacy_score_projection": "audit_only_never_proof_of_stage5_recomputed_scores"}


def _mapping(mapping):
    result = dict(DEFAULT_SOURCE_FLAGS if mapping is None else mapping)
    values = list(result.values())
    if (any(not isinstance(name, str) or not name for name in result)
            or any(type(v) is not int or v < 1 or v & (v - 1) for v in values)
            or len(set(values)) != len(values)):
        raise ValueError("Source mapping requires named distinct positive power-of-two bits")
    return result


def source_features(flags, *, mapping=None):
    """Only the six named external bits affect the returned learned features."""
    if isinstance(flags, (bool, np.bool_)) or not isinstance(flags, (int, np.integer)) or flags < 0:
        raise ValueError("Source flags must be a nonnegative integer")
    mapping = _mapping(mapping)
    output = {"in_" + name: float(bool(int(flags) & mapping.get(name, 0))) for name in EXTERNAL_SOURCE_NAMES}
    output["external_source_count"] = float(sum(output.values()))
    output["in_natural_product_source"] = float(any(output["in_" + name] for name in ("coconut", "lotus", "npatlas")))
    return output


def make_score_binding(*, retriever_checkpoints_sha256, embedding_manifests_sha256,
        formula_checkpoints_sha256, reporting_fold=None, calibration=None, forward_checkpoints_sha256=None):
    """Bind fresh Stage5 scores to actual immutable weights/index/calibration.

    SHA values must come from verified producer assets.  This declaration alone
    is not an asset verification receipt; the runtime checks their actual bytes.
    A reporting fold uses exactly its own NN/CF and embedding space. Production
    requires all five independently trained fold spaces.
    """
    if reporting_fold is not None and (type(reporting_fold) is not int or reporting_fold not in range(5)):
        raise ValueError("Reporting fold must be 0..4 or explicit production None")
    expected = {str(reporting_fold)} if reporting_fold is not None else {str(f) for f in range(5)}
    data = {"format": SCORE_BINDING_VERSION, "reporting_fold": reporting_fold,
        "feature_schema_sha256": dataset_feature_contract()["schema_sha256"]}
    for name, values in (("retriever_checkpoints_sha256", retriever_checkpoints_sha256),
            ("embedding_manifests_sha256", embedding_manifests_sha256),
            ("formula_checkpoints_sha256", formula_checkpoints_sha256)):
        if not isinstance(values, Mapping):
            raise ValueError("Actual per-fold SHA map required: " + name)
        table = {str(k): v for k, v in values.items()}
        if set(table) != expected or not all(_sha(v) for v in table.values()):
            raise ValueError("Score assets differ from the exact reporting-fold/deployment ensemble: " + name)
        data[name] = table
    data["forward_checkpoints_sha256"] = dict(forward_checkpoints_sha256 or {})
    if (not set(data["forward_checkpoints_sha256"]).issubset({"iceberg", "glacier"})
            or not all(_sha(v) for v in data["forward_checkpoints_sha256"].values())):
        raise ValueError("Forward models require their actual approved checkpoint hashes")
    data["calibration"] = dict(calibration or {})
    return {**data, "sha256": _digest(data)}


def validate_score_binding(value):
    if not isinstance(value, Mapping):
        raise ValueError("Fresh Stage5 scores require an explicit actual model binding")
    rebuilt = make_score_binding(retriever_checkpoints_sha256=value.get("retriever_checkpoints_sha256"),
        embedding_manifests_sha256=value.get("embedding_manifests_sha256"),
        formula_checkpoints_sha256=value.get("formula_checkpoints_sha256"),
        reporting_fold=value.get("reporting_fold"), calibration=value.get("calibration"),
        forward_checkpoints_sha256=value.get("forward_checkpoints_sha256"))
    if dict(value) != rebuilt:
        raise ValueError("Stage5 score binding or its digest changed")
    return rebuilt


def learned_score_cache_binding(model_binding, *, observed_spectra_sha256, candidate_representations_sha256):
    """A changed weight/index/schema/observation cannot hit an old score cache."""
    model = validate_score_binding(model_binding)
    if not _sha(observed_spectra_sha256) or not _sha(candidate_representations_sha256):
        raise ValueError("Scores require actual observation and candidate representation digests")
    data = {"format": "casmi26-stage5-learned-score-cache-v1", "model_binding_sha256": model["sha256"],
        "observed_spectra_sha256": observed_spectra_sha256,
        "candidate_representations_sha256": candidate_representations_sha256}
    return {**data, "sha256": _digest(data)}


def _pmid_features(channel):
    if "pubchem_pmid_count" in channel:
        count = channel["pubchem_pmid_count"]
        if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count < 0:
            raise ValueError("PubChem PMID count must be an observed nonnegative integer")
        observed = math.log1p(int(count))
        if "pubchem_pmid_log1p" in channel and not math.isclose(float(channel["pubchem_pmid_log1p"]), observed, abs_tol=1e-12):
            raise ValueError("PMID count and declared log1p disagree")
        if channel.get("pubchem_pmid_available", 1) not in (True, 1, 1.):
            raise ValueError("An observed PMID count cannot be marked unavailable")
        return {"pubchem_pmid_log1p": observed, "pubchem_pmid_available": 1.}
    available = channel.get("pubchem_pmid_available", 0)
    if available not in (False, True, 0, 1, 0., 1.):
        raise ValueError("PMID availability must be an explicit binary flag")
    value = legacy._number(channel.get("pubchem_pmid_log1p"), "pubchem_pmid_log1p")
    if value < 0 or (not available and value != 0) or (available and "pubchem_pmid_log1p" not in channel):
        raise ValueError("PMID missingness cannot fabricate a citation prior")
    return {"pubchem_pmid_log1p": value, "pubchem_pmid_available": float(available)}


def _forward_features(channel):
    values = {}
    for model in ("iceberg", "glacier"):
        name = model + "_available"
        available = channel.get(name, 0)
        if available not in (False, True, 0, 1, 0., 1.):
            raise ValueError("Forward availability must be binary")
        values[name] = float(available)
        for suffix in ("entropy", "cosine"):
            key = model + "_" + suffix
            value = legacy._number(channel.get(key), key)
            if not 0 <= value <= 1.00001 or (not available and value != 0) or (available and key not in channel):
                raise ValueError("Forward scores require actual supported simulation and availability")
            values[key] = value
        z = "z_" + model
        values[z] = legacy._number(channel.get(z), z)
        if not available and values[z] != 0:
            raise ValueError("Unavailable forward simulation cannot have a Z-score")
    actual_any = float(bool(values["iceberg_available"] or values["glacier_available"]))
    if "forward_any_available" in channel and channel["forward_any_available"] != actual_any:
        raise ValueError("Forward aggregate availability disagrees with its two models")
    values["forward_any_available"] = actual_any
    values["z_forward_mean"] = legacy._number(channel.get("z_forward_mean"), "z_forward_mean")
    if not actual_any and values["z_forward_mean"] != 0:
        raise ValueError("Unavailable forward simulation cannot have a mean Z-score")
    return values


def _no_labels(value):
    if FORBIDDEN_FIELDS.intersection(value):
        raise ValueError("Observed features contain truth, labels or scoring-view metadata")


def _no_nested_labels(value):
    if isinstance(value, Mapping):
        _no_labels(value)
        for item in value.values():
            _no_nested_labels(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _no_nested_labels(item)


def clean_stage4_record(record, *, source_flag_mapping=None, aligned_stage5_channels=None,
        model_binding=None, purpose="audit_only"):
    """Project current-view physical evidence; old neural scores are audit-only.

    ``purpose='stage5_inference'`` requires an exact verified runtime binding in
    checkpoint_provenance.stage5_score_binding. Merely supplying a new schema
    cannot turn retained Stage4 scores into freshly fine-tuned Stage5 evidence.
    """
    if purpose not in {"audit_only", "stage5_inference"}:
        raise ValueError("Explicit audit_only or stage5_inference purpose required")
    legacy.feature_matrix(record)
    binding = validate_score_binding(model_binding) if model_binding is not None else None
    if purpose == "stage5_inference" and (binding is None
            or record.get("checkpoint_provenance", {}).get("stage5_score_binding") != binding):
        raise ValueError("Legacy scores cannot be relabelled as newly computed Stage5 inference")
    rows = record.get("candidates", [])
    channels = legacy._aligned(rows, aligned_stage5_channels)
    output = deepcopy(record)
    output.update(schema_version=SCHEMA_VERSION, feature_names=list(FEATURE_NAMES),
        feature_contract=dataset_feature_contract(), score_use=purpose, model_score_binding=binding,
        source_flag_mapping=_mapping(source_flag_mapping))
    for old, row, extra in zip(rows, output["candidates"], channels):
        _no_labels(old)
        _no_labels(extra)
        audit = old.get("source_flags_audit", {})
        if "raw_source_flags" not in audit:
            raise ValueError("Source projection requires actual candidate raw provenance audit")
        external = source_features(audit["raw_source_flags"], mapping=source_flag_mapping)
        feature = {name: old["features"][name] for name in legacy.FEATURE_NAMES if name not in REMOVED_FEATURE_NAMES}
        feature.update(external)
        feature.update(_pmid_features(extra))
        feature.update(_forward_features(extra))
        # Preserve the physical current-view row; never look up a masked key.
        feature["candidate_in_catalog"] = float(row.get("catalog_row_id") is not None)
        row["features"] = {name: legacy._number(feature[name], name) for name in FEATURE_NAMES}
    output["legacy_source_membership_audit"] = output.pop("source_membership_audit", None)
    output["source_membership_audit"] = {"policy_sha256": source_membership_policy()["sha256"],
        "source_flag_mapping_sha256": _digest(output["source_flag_mapping"]),
        "training_membership_used_by_ranker": False, "raw_flags_are_audit_only": True}
    feature_matrix(output)
    return output


def build_query_features(candidates, *, aligned_stage5_channels=None, model_binding=None, **kwargs):
    """Build clean features from one already-masked current-view candidate pool.

    The legacy collector is used for its physical continuous formulas only.
    The caller must provide masked Stage2 evidence and current-view network
    channels. Training membership annotations have no learned effect.
    """
    candidates = [legacy._mapping(candidate) for candidate in candidates]
    for candidate in candidates:
        _no_nested_labels(candidate)
    _no_nested_labels(kwargs.get("stage2_evidence"))
    _no_nested_labels(kwargs.get("aligned_channels"))
    query_context = kwargs.get("query_context")
    if isinstance(query_context, Mapping):
        _no_labels(query_context)
    elif query_context is not None:
        query_context = list(query_context)
        for row in query_context:
            _no_labels(row)
        kwargs["query_context"] = query_context
    # Keep audit correspondence without allowing membership to enter the new
    # matrix; no candidate membership is inferred from query truth or view.
    kwargs.pop("training_membership_keys", None)
    provenance = dict(kwargs.pop("provenance", {}) or {})
    binding = validate_score_binding(model_binding) if model_binding is not None else None
    if binding is not None:
        provenance["stage5_score_binding"] = binding
    mapping = kwargs.get("source_flag_mapping")
    # Arrays supplied against the full candidate pool must not accidentally be
    # reinterpreted against the reordered/truncated shortlist.
    extras = legacy._aligned(candidates, aligned_stage5_channels)
    by_key = {}
    for candidate, extra in zip(candidates, extras):
        key = candidate["key"]
        if key in by_key and by_key[key] != extra:
            raise ValueError("Duplicate candidate identity has conflicting Stage5 side observations")
        by_key[key] = extra
    observed = legacy.build_query_features(candidates, training_membership_keys=frozenset(),
        provenance=provenance, **kwargs)
    return clean_stage4_record(observed, source_flag_mapping=mapping,
        aligned_stage5_channels={row["key"]: by_key[row["key"]] for row in observed["candidates"]}, model_binding=binding,
        purpose="stage5_inference" if binding is not None else "audit_only")


def feature_matrix(record, *, require_inference=False):
    if (record.get("schema_version") != SCHEMA_VERSION
            or record.get("feature_names") != list(FEATURE_NAMES)
            or record.get("feature_contract") != dataset_feature_contract()
            or record.get("source_membership_audit", {}).get("policy_sha256") != source_membership_policy()["sha256"]):
        raise ValueError("Feature cache differs from the Stage5 clean ranking contract")
    if record.get("score_use") not in {"audit_only", "stage5_inference"}:
        raise ValueError("Stage5 record lacks explicit score provenance/use")
    mapping = _mapping(record.get("source_flag_mapping"))
    if ("source_flag_mapping" not in record
            or record["source_membership_audit"].get("source_flag_mapping_sha256") != _digest(mapping)):
        raise ValueError("Feature record lost its actual source mapping binding")
    if require_inference:
        binding = validate_score_binding(record.get("model_score_binding"))
        if (record["score_use"] != "stage5_inference"
                or record.get("checkpoint_provenance", {}).get("stage5_score_binding") != binding):
            raise ValueError("Fresh Stage5 inference required, not old-score audit projection")
    values = []
    for row in record.get("candidates", []):
        _no_labels(row)
        features = row["features"]
        if list(features) != list(FEATURE_NAMES) or REMOVED_FEATURE_NAMES.intersection(features):
            raise ValueError("Dirty or misordered candidate ranking feature schema")
        expected = source_features(row.get("source_flags_audit", {}).get("raw_source_flags"), mapping=mapping)
        if any(features[k] != v for k, v in expected.items()):
            raise ValueError("External provenance features differ from the actual source flags")
        if features["candidate_in_catalog"] != float(row.get("catalog_row_id") is not None):
            raise ValueError("Catalogue membership cannot depend on training membership or a scoring label")
        if features["external_source_count"] != sum(features["in_" + name] for name in EXTERNAL_SOURCE_NAMES):
            raise ValueError("External count must use exactly the six independent source flags")
        if any(features["in_" + name] not in (0., 1.) for name in EXTERNAL_SOURCE_NAMES):
            raise ValueError("External membership flags must be binary")
        _pmid_features(features)
        _forward_features(features)
        values.append([legacy._number(features[name], name) for name in FEATURE_NAMES])
    return np.asarray(values, dtype=np.float64).reshape((-1, len(FEATURE_NAMES)))
