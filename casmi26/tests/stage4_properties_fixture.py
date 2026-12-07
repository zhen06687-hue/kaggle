"""Portable authored metadata fixtures; never actual catalogue/GPU evidence."""
import hashlib
import json
from pathlib import Path

BASE_SHA = "c" * 64
FINGERPRINT_SHA = "d" * 64
POLICY = "serialized_structure_properties_overlay_v1"
NATIVE_POLICY = "frozen_model_mechanics_retained_v1"


def attach_properties_overlay(root, manifest, *, candidate_count=5, rows=()):
    root = Path(root)
    prefix = root / "catalog_properties_overlay"; prefix.mkdir(parents=True, exist_ok=True)
    def put(path, value, role):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return {"path": path.relative_to(root).as_posix(), "sha256": digest,
                "size_bytes": path.stat().st_size, "role": role}
    embedded = {"format": "casmi26-stage4-fold-catalogue-v1",
        "folds": [{"fold": fold, "checkpoint_sha256": "a" * 64} for fold in range(5)],
        "mechanical_fingerprints": {"sha256": FINGERPRINT_SHA}}
    embed_record = put(root / "fold_embeddings/fold_embeddings_manifest.json", embedded, "index")
    properties = {"format": "casmi26-canonical-catalogue-properties-overlay-v1",
        "base_catalog_manifest_sha256": BASE_SHA, "candidate_count": candidate_count,
        "rdkit_version": "2026.03.3", "audit_summary_sha256": "b" * 64,
        "correction_count": len(rows), "correction_scope": "synthetic schema fixture",
        "fingerprint_bytes_per_row": 533, "fingerprint_bitorder": "little", "rows": list(rows)}
    prop_record = put(prefix / "properties.json", properties, "config")
    checks = [{"catalog_row_id": row["catalog_row_id"], "smiles_sha256": row["smiles_sha256"],
        "native_fingerprint_sha256": "e" * 64, "index_fingerprint_sha256": "e" * 64,
        "native_graph_sha256": "f" * 64, "graph_components_equal_original_producer": True,
        "native_fp_equals_original_index": True, "audit_plain_string_fp_equal_native": False} for row in rows]
    producer = {"format": "casmi26-canonical-model-native-mechanics-proof-v1",
        "fingerprint_policy": NATIVE_POLICY, "base_catalog_manifest_sha256": BASE_SHA,
        "base_embedding_manifest_sha256": embed_record["sha256"],
        "property_audit_overlay_sha256": prop_record["sha256"],
        "actual_checked_rows": len(rows), "native_fingerprint_equal_index_rows": len(rows),
        "graph_components_equal_original_producer_rows": len(rows),
        "index_mechanical_fingerprints_sha256": FINGERPRINT_SHA,
        "index_mechanical_fingerprints_full_sha_verified_this_run": True,
        "all_base_vectors_retained": True, "all_base_index_files_unmodified": True,
        "trained_weights_unmodified": True, "molecular_forward_executed": False,
        "cuda_inference_executed": False, "vector_patch_required": False,
        "sources": {"synthetic_graph_helper": "a" * 64}, "producer_source_sha256": "b" * 64,
        "row_checks": checks}
    producer_record = put(prefix / "producer.json", producer, "proof")
    producer_ref = {"path": "producer.json", "sha256": producer_record["sha256"]}
    wrapper = {"format": "casmi26-canonical-catalogue-runtime-properties-v1",
        "properties": {"path": "properties.json", "sha256": prop_record["sha256"]},
        "fingerprint_policy": NATIVE_POLICY, "embedding_patches": {}, "producer_proof": producer_ref}
    wrap_record = put(prefix / "runtime_properties_overlay.json", wrapper, "config")
    description = {"format": wrapper["format"], "policy": POLICY, "path": wrap_record["path"],
        "sha256": wrap_record["sha256"], "properties_sha256": prop_record["sha256"],
        "base_catalog_manifest_sha256": BASE_SHA, "candidate_count": candidate_count,
        "corrected_rows": len(rows), "fingerprint_bytes_per_row": 533,
        "properties_audit_summary_sha256": "b" * 64, "fingerprint_policy": NATIVE_POLICY,
        "index_mechanical_fingerprints_sha256": FINGERPRINT_SHA,
        "base_embedding_manifest_sha256": embed_record["sha256"], "embedding_patches": {},
        "producer_proof": producer_ref}
    manifest.update(candidate_rows=candidate_count, catalog_manifest_sha256=BASE_SHA,
        embedding_manifest_sha256=embed_record["sha256"], catalogue_mass_overlay_policy=POLICY,
        catalogue_mass_overlay_sha256=wrap_record["sha256"],
        catalogue_properties_overlay_sha256=prop_record["sha256"])
    manifest.setdefault("layout", {}).update(fold_embeddings="fold_embeddings", mass_overlay=description)
    manifest.setdefault("files", []).extend([embed_record, prop_record, producer_record, wrap_record])
    return description
