#!/usr/bin/env python3
"""Root-executed private scientific input preparation; no remote/API/GPU/Git.

Only explicitly declared scientific assets are examined. No recursive cache
walk, optimizer/query-label collection, source rewrite or publication occurs.
Completion receipts describe actual executed checks and immutable input SHA.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import time
import uuid

sys.dont_write_bytecode = True
DEFAULT_ROOT = Path("/root/autodl-tmp/casmi26")
_ENTITIES = {}
_SMALL_SHA = {}
_FORBIDDEN = ("optimizer", "training_state", "resume_state", "ground_truth", "query_indices",
    "train_indices", "private_query", "query_score", "scores.sqlite", "graph_bytes.sqlite", "token", "credential")
CATALOG_FILES = frozenset({"masses.npy", "formula_hashes.npy", "source_flags.npy", "np_likeness.npy",
    "fingerprints.npy", "keys.npy", "smiles_offsets.npy", "smiles.utf8", "structures.parquet",
    "old_to_new_row_ids.npy", "new_to_old_row_ids.npy", "pubchem_cid_aliases.parquet",
    "pubchem_pmid_prior.parquet", "pubchem_pmid_count.npy", "pubchem_pmid_log1p.npy",
    "pubchem_pmid_available.npy", "merge_binding.json"})
REFERENCE_FORMAT = "casmi26-stage5-base-index-row-official-keys-v1"
INDEX_REQUIRED = frozenset({"metadata.parquet", "mz.npy", "intensity.npy", "entropy_intensity.npy",
    "offsets.npy", "mass_order.npy", "sorted_masses.npy", "row_id_to_index.npy"})


class InputError(ValueError):
    pass


class Blocked(InputError):
    pass


def require(condition, reason):
    if not condition:
        raise InputError(reason)


def utc():
    return datetime.now(timezone.utc).isoformat()


def entity(path):
    s = Path(path).stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def sha(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), "regular_nonsymlink_input_required")
    before = entity(path)
    key = (str(path.resolve()), tuple(before))
    if key not in _SMALL_SHA:
        with path.open("rb") as stream:
            _SMALL_SHA[key] = hashlib.file_digest(stream, "sha256").hexdigest()
    require(entity(path) == before, "input_changed_during_sha")
    _ENTITIES[str(path.resolve())] = before
    return _SMALL_SHA[key]


def header(path):
    path = Path(path)
    if not path.is_file():
        raise Blocked("required_actual_producer_manifest_missing")
    value = json.loads(path.read_bytes())
    require(isinstance(value, dict), "producer_manifest_must_be_object")
    return value, sha(path)


def atomic_same(path, value):
    path = Path(path)
    if path.exists():
        require(not path.is_symlink() and json.loads(path.read_text()) == value,
            "different_existing_private_configuration_or_receipt_refused")
        return
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    pending = path.with_name(path.name + ".pending-" + uuid.uuid4().hex)
    fd = os.open(pending, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
        try:
            os.link(pending, path)
        except FileExistsError:
            require(json.loads(path.read_text()) == value, "concurrent_different_receipt_refused")
    finally:
        pending.unlink(missing_ok=True)


def emit(value):
    print(json.dumps(value, sort_keys=True, allow_nan=False), flush=True)


def relative_asset(root, name):
    require(isinstance(name, str) and bool(name) and "\\" not in name, "relative_asset_name_required")
    value = PurePosixPath(name)
    require(not value.is_absolute() and value.as_posix() == name and not {"..", "."} & set(value.parts), "unsafe_producer_asset_path")
    path, cursor = Path(root) / name, Path(root)
    for part in value.parts:
        cursor /= part
        require(not cursor.is_symlink(), "symlinked_producer_asset_refused")
    require(path.is_file() and path.resolve().is_relative_to(Path(root).resolve()), "declared_producer_asset_missing_or_outside_root")
    return path


def entries(document):
    value = document.get("files")
    if isinstance(value, dict):
        return [(name, row) for name, row in value.items()]
    require(isinstance(value, list), "producer_file_declarations_missing")
    return [(row.get("name", row.get("path")), row) for row in value]


def size(row):
    result = row.get("size_bytes", row.get("bytes"))
    require(type(result) is int and result >= 0, "producer_asset_byte_size_required")
    return result


def absolute(value, base):
    value = Path(value)
    return value if value.is_absolute() else Path(base) / value


def old_inputs(args):
    path = args.old_spec or args.root / "stage4/configs/evaluation-manifest-v9.json"
    spec, spec_sha = header(path)
    require(all(name in spec for name in ("metadata", "identity_cache", "identity_cache_manifest_sha256", "stage2_index")), "old_scientific_input_spec_incomplete")
    return spec, Path(path).parent, spec_sha


class Assets:
    def __init__(self, root):
        self.root, self.rows = Path(root).resolve(), {}

    def add(self, path, role, expected_sha=None, expected_bytes=None):
        path = Path(path)
        require(path.is_file() and not path.is_symlink(), "declared_runtime_asset_missing")
        resolved = path.resolve()
        require(resolved.is_relative_to(self.root), "runtime_integrity_asset_outside_explicit_common_root")
        relative = resolved.relative_to(self.root).as_posix()
        require(not any(part in relative.lower() for part in _FORBIDDEN), "private_training_query_or_credential_asset_refused")
        _ENTITIES[str(resolved)] = entity(path)
        expected_sha = expected_sha or sha(path)
        require(isinstance(expected_sha, str) and re.fullmatch(r"[a-f0-9]{64}", expected_sha), "producer_sha256_required")
        expected_bytes = path.stat().st_size if expected_bytes is None else expected_bytes
        require(path.stat().st_size == expected_bytes, "producer_asset_actual_size_mismatch")
        row = {"source": str(resolved), "role": role, "sha256": expected_sha, "size_bytes": expected_bytes}
        if relative in self.rows:
            require(self.rows[relative] == row, "conflicting_duplicate_runtime_asset_declarations")
        self.rows[relative] = row

    def producer_files(self, root, document, role, *, allowed_names=None):
        for name, row in entries(document):
            if allowed_names is not None:
                require(name in allowed_names, "unreviewed_extra_catalogue_asset_not_automatically_included")
            self.add(relative_asset(root, name), role, row.get("sha256"), size(row))


def collect_integrity(args):
    from src.inference.stage5_bundle import _npy_header
    require(args.catalog_root is not None and args.embedding_root is not None, "explicit_actual_new_catalogue_and_embedding_roots_required")
    spec, base, spec_sha = old_inputs(args)
    assets, input_proofs = Assets(args.root), {"old_spec_sha256": spec_sha}
    catalog_path = Path(args.catalog_root) / "manifest.json"
    catalog, catalog_sha = header(catalog_path)
    require(catalog.get("stage5_merge_format") and catalog.get("counts", {}).get("actual_merged_identities") == catalog.get("rows"), "new_catalogue_not_actual_completed_merge")
    assets.add(catalog_path, "config", catalog_sha)
    assets.producer_files(args.catalog_root, catalog, "catalog", allowed_names=CATALOG_FILES)
    count = catalog["rows"]
    catalog_headers = {}
    for name, dtype, shape in (("masses.npy", "<f8", [count]), ("keys.npy", "|S14", [count]),
            ("source_flags.npy", "<u4", [count]), ("fingerprints.npy", "|u1", [count, 533]),
            ("np_likeness.npy", "<f2", [count]), ("formula_hashes.npy", "<u8", [count]),
            ("smiles_offsets.npy", "<u8", [count + 1])):
        h = _npy_header(Path(args.catalog_root) / name)
        require(h["shape"] == shape and h["dtype"] == dtype and not h["fortran_order"], "actual_new_catalogue_npy_schema_mismatch")
        catalog_headers[name] = h
    embed_path = Path(args.embedding_root) / "fold_embeddings_manifest.json"
    embedded, embedding_sha = header(embed_path)
    if not all(embedded.get(name) is True for name in ("complete", "actual_cuda", "formal_five_fold_models_verified", "stage5_fine_tuned_models", "new_weights_encoded")):
        raise Blocked("five_new_fold_embeddings_not_actually_complete")
    require(embedded.get("candidate_db_cv_manifest_sha256") == catalog_sha
        and embedded.get("row_keys_sha256") == catalog["files"]["keys.npy"]["sha256"]
        and embedded.get("rows") == catalog["rows"] and embedded.get("old_learned_vectors_reused") is False,
        "new_embedding_catalogue_row_or_source_binding_mismatch")
    folds = embedded.get("folds", [])
    require(len(folds) == 5 and {row.get("fold") for row in folds} == set(range(5)), "new_embedding_five_distinct_folds_required")
    assets.add(embed_path, "config", embedding_sha)
    for row in [*folds, embedded["mechanical_fingerprints"]]:
        path = relative_asset(args.embedding_root, row["path"])
        h = _npy_header(path)
        native = row is embedded["mechanical_fingerprints"]
        require(h["shape"] == [count, 533 if native else 256]
            and h["dtype"] == ("|u1" if native else "<f2") and not h["fortran_order"], "actual_new_fold_or_native_fingerprint_npy_schema_mismatch")
        if not native:
            require(row.get("row_keys_sha256") == embedded["row_keys_sha256"] and row.get("normalized") is True,
                "new_fold_index_row_keys_or_normalization_producer_binding_mismatch")
        assets.add(path, "embedding", row["sha256"], size(row))
    producer = Path(args.embedding_root) / "producer_manifest.json"
    if producer.is_file():
        document, producer_sha = header(producer)
        require(digest(document) == embedded["binding_sha256"], "embedding_producer_binding_differs_from_final_manifest")
        assets.add(producer, "config", producer_sha)
    base_index = absolute(spec["stage2_index"], base)
    base_manifest, base_sha = header(base_index / "manifest.json")
    require(base_manifest.get("inputs", {}).get("clean_meta", {}).get("sha256") is not None, "base_spectral_index_lacks_actual_metadata_binding")
    require(INDEX_REQUIRED.issubset(dict(entries(base_manifest))), "base_spectral_index_missing_required_declared_runtime_arrays")
    assets.add(base_index / "manifest.json", "config", base_sha)
    assets.producer_files(base_index, base_manifest, "spectral_library")
    handoff = args.external_handoff or args.root / "stage5/external/integration-r2/external_assets_actual_handoff.json"
    external, external_sha = header(handoff)
    require(external.get("status") == "ACTUAL_COMPLETE", "external_spectral_handoff_not_actually_complete")
    descriptors = external.get("stage5_external_libraries", [])
    require(isinstance(descriptors, list) and bool(descriptors), "actual_external_spectral_descriptors_missing")
    external_rows = []
    for descriptor in descriptors:
        index = absolute(descriptor["root"], Path(handoff).parent)
        document, actual = header(index / "manifest.json")
        require(actual == descriptor["manifest_sha256"] and document.get("status") == "complete"
            and document.get("stage5_external_source", {}).get("record_filtering_verified") is True,
            "external_reference_descriptor_or_record_review_changed")
        require(INDEX_REQUIRED.issubset(dict(entries(document))), "external_spectral_index_missing_required_declared_runtime_arrays")
        assets.add(index / "manifest.json", "config", actual)
        assets.producer_files(index, document, "spectral_library")
        external_rows.append({"manifest_sha256": actual, "files": len(entries(document))})
    input_proofs.update(catalogue_manifest_sha256=catalog_sha, embedding_manifest_sha256=embedding_sha,
        catalogue_npy_schema_sha256=digest(catalog_headers), actual_catalogue_rows=count,
        base_index_manifest_sha256=base_sha, external_handoff_sha256=external_sha,
        external_indices=external_rows)
    return [assets.rows[name] for name in sorted(assets.rows)], input_proofs


def integrity(args):
    started = time.monotonic()
    from src.inference.stage5_bundle import MANIFEST_NAME, FORMAT, RUNTIME_POLICY
    assets, producer_proofs = collect_integrity(args)
    config_dir = args.root / "stage5/configs"
    output = args.output_config or config_dir / "runtime_integrity_actual.json"
    require(output.resolve().is_relative_to(config_dir.resolve()), "integrity_output_config_must_remain_in_private_stage5_configs")
    asset_spec = config_dir / "runtime_integrity_assets_actual.json"
    receipt_path = output.with_suffix(".receipt.json")
    expected = [{"path": Path(a["source"]).relative_to(args.root.resolve()).as_posix(),
        "role": a["role"], "sha256": a["sha256"], "size_bytes": a["size_bytes"]} for a in assets]
    wanted_sha = digest(expected)
    target = args.root / MANIFEST_NAME
    reused = target.is_file()
    atomic_same(asset_spec, {"assets": assets, "directories": [], "source_producer_bindings": producer_proofs})
    build_script = args.source_root / "scripts/build_stage5_integrity.py"
    if reused:
        document, target_sha = header(target)
        actual = [{name: row[name] for name in ("path", "role", "sha256", "size_bytes")} for row in document.get("files", [])]
        require(document.get("format") == FORMAT and document.get("integrity_policy") == RUNTIME_POLICY
            and document.get("full_sha256_per_asset_performed_at_build") is True
            and actual == expected, "different_existing_common_root_integrity_manifest_refused")
        # Do not overwrite the immutable manifest. A fresh invocation verifies
        # its exact producer-bound assets once, with no second build/hash pass.
        for row in assets:
            require(sha(row["source"]) == row["sha256"], "existing_integrity_asset_actual_full_sha_changed")
        config = {"root": str(args.root.resolve()), "expected_manifest_sha256": target_sha}
    else:
        config_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        pending_config = config_dir / (".integrity-result-" + uuid.uuid4().hex + ".json")
        environment = dict(os.environ)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        completed = subprocess.run([sys.executable, str(build_script), "--root", str(args.root),
            "--asset-spec", str(asset_spec), "--output-config", str(pending_config)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=environment)
        require(completed.returncode == 0, "frozen_build_stage5_integrity_script_failed")
        config = json.loads(pending_config.read_text())
        require(config == {"root": str(args.root.resolve()), "expected_manifest_sha256": sha(target)}, "actual_build_integrity_result_binding_mismatch")
        pending_config.unlink()
    built, built_sha = header(target)
    require(built_sha == config["expected_manifest_sha256"]
        and [{k: row[k] for k in ("path", "role", "sha256", "size_bytes")} for row in built.get("files", [])] == expected
        and built.get("full_sha256_per_asset_performed_at_build") is True,
        "actual_built_integrity_manifest_differs_from_explicit_scientific_inventory")
    for path, before in _ENTITIES.items():
        require(entity(path) == before, "scientific_input_changed_during_integrity_build")
    atomic_same(output, config)
    if receipt_path.exists():
        prior = json.loads(receipt_path.read_text())
        require(prior.get("config") == config and prior.get("asset_list_sha256") == wanted_sha,
            "different_existing_integrity_completion_receipt_refused")
        emit({"status": "ACTUAL_RUNTIME_INTEGRITY_RECEIPT_REUSED", "files": len(assets), "expected_manifest_sha256": config["expected_manifest_sha256"]})
        return prior
    result = {"status": "ACTUAL_RUNTIME_INTEGRITY_INPUTS_AUDITED", "observed_at_utc": utc(), "config": config,
        "asset_list_sha256": wanted_sha, "asset_count": len(assets), "source_producer_bindings": producer_proofs,
        "actual_full_sha256_of_each_declared_asset_verified": True, "existing_manifest_reused_without_rewrite": reused,
        "frozen_build_script_invoked": not reused, "build_script_sha256": sha(build_script),
        "wrapper_sha256": sha(__file__), "recursively_walked_cache_or_training_directories": False,
        "runtime_fresh_full_bulk_sha_claimed": False, "asset_bytes_copied": 0,
        "gpu_or_model_inference_executed": False, "formal_cv_or_kaggle_submission_claimed": False,
        "elapsed_seconds": time.monotonic() - started}
    atomic_same(receipt_path, result)
    emit({"status": result["status"], "files": len(assets), "expected_manifest_sha256": config["expected_manifest_sha256"],
        "all_declared_asset_full_sha_verified_by_preparation": True, "no_cache_walk": True})
    return result


def reference_inventory(args):
    import numpy as np
    from src.inference.stage5_bundle import _npy_header
    spec, base, spec_sha = old_inputs(args)
    index = absolute(spec["stage2_index"], base)
    doc, index_sha = header(index / "manifest.json")
    metadata_entry = next(row for name, row in entries(doc) if name == "metadata.parquet")
    import pyarrow.parquet as pq
    rows = pq.ParquetFile(index / "metadata.parquet").metadata.num_rows
    candidates = [args.root / "stage5/configs/reference_official_keys.npy",
        args.root / "stage5/assets/reference_official_keys.npy",
        args.root / "stage4/release/bundle-v9/reference_official_keys.npy",
        args.root / "stage4/release/bundle-v9/public_train_membership/keys.npy"]
    bundle = args.root / "stage4/release/bundle-v9/stage4_bundle_manifest.json"
    if bundle.is_file():
        old_bundle, _ = header(bundle)
        if old_bundle.get("layout", {}).get("reference_official_keys"):
            candidates.append(relative_asset(bundle.parent, old_bundle["layout"]["reference_official_keys"]))
    candidates.extend(args.existing_reference_keys or [])
    found = []
    for path in dict.fromkeys(map(Path, candidates)):
        if not path.is_file():
            continue
        union = path.parent.name == "public_train_membership"
        h = _npy_header(path)
        found.append({"relative_path": str(path.resolve().relative_to(args.root.resolve())), "header": h,
            "is_known_sorted_unique_training_union_not_reference_row_array": union,
            "row_count_and_s14_header_compatible_only": h["shape"] == [rows] and h["dtype"] == "|S14" and not union,
            "row_alignment_certified_by_inventory": False})
    result = {"status": "ACTUAL_REFERENCE_KEY_INVENTORY_ONLY", "old_spec_sha256": spec_sha,
        "base_index_manifest_sha256": index_sha, "base_index_metadata_declared_sha256": metadata_entry["sha256"],
        "actual_base_indexed_reference_rows": rows, "candidates": found,
        "required_production_shape": [rows], "required_dtype": "S14",
        "sorted_unique_public_training_union_is_not_row_aligned_reference_keys": True,
        "exact_reference_key_producer_completed": False, "gpu_used": False}
    emit(result)
    return result


def reference_keys(args):
    import numpy as np
    import polars as pl
    from src.pipeline.stage3_evaluation import VerifiedEvaluationIdentityCache
    from src.pipeline.stage4_evaluation import _clean_official_metadata, TrainingMembershipContext
    from src.retrieval.spectral_library import SpectrumLibrary
    spec, base, spec_sha = old_inputs(args)
    metadata, cache_root, index_root = (absolute(spec[name], base) for name in ("metadata", "identity_cache", "stage2_index"))
    index, index_sha = header(index_root / "manifest.json")
    cache_manifest, cache_sha = header(cache_root / "manifest.json")
    require(cache_sha == spec["identity_cache_manifest_sha256"]
        and index["inputs"]["clean_meta"]["sha256"] == cache_manifest["metadata_sha256"],
        "official_index_and_identity_cache_actual_metadata_bindings_differ")
    declarations = dict(entries(index))
    for name in ("metadata.parquet", "row_id_to_index.npy"):
        path = relative_asset(index_root, name)
        require(path.stat().st_size == size(declarations[name]) and sha(path) == declarations[name]["sha256"],
            "base_index_row_identity_asset_actual_sha_mismatch")
    _ENTITIES[str(metadata.resolve())] = entity(metadata)
    _ENTITIES[str((cache_root / "identities.parquet").resolve())] = entity(cache_root / "identities.parquet")
    cache = VerifiedEvaluationIdentityCache(cache_root, metadata)
    frame = _clean_official_metadata(metadata, cache)
    proof = cache.report()
    require(proof["misses"] == 0 and proof["metadata_sha256"] == index["inputs"]["clean_meta"]["sha256"],
        "reference_key_export_must_use_verified_exact_input_cache_without_rdkit_fallback")
    library = SpectrumLibrary(index_root)
    import pyarrow.parquet as pq
    actual_schema = {field.name: str(field.type) for field in pq.read_schema(index_root / "metadata.parquet")}
    if index.get("metadata_columns") is not None:
        require(index["metadata_columns"] == actual_schema, "actual_base_reference_metadata_schema_differs_from_producer")
    references = library.metadata.select("row_id", "normalized_smiles").with_row_index("_reference_index")
    require(references["row_id"].dtype.is_integer() and references["row_id"].null_count() == 0
        and references["row_id"].n_unique() == references.height, "base_index_reference_raw_row_ids_not_unique_integers")
    raw_ids = references["row_id"].to_numpy()
    require(not len(raw_ids) or raw_ids.min() >= 0 and raw_ids.max() < len(library.row_id_to_index), "base_reference_raw_ids_outside_raw_to_index_map")
    require(np.array_equal(library.row_id_to_index[raw_ids], np.arange(len(raw_ids), dtype=np.int64)),
        "base_reference_metadata_order_differs_from_actual_raw_to_index_mapping")
    joined = references.join(frame.select("row_id", "normalized_smiles", "official_key"), on="row_id",
        how="left", maintain_order="left", suffix="_source", validate="1:1").sort("_reference_index")
    require(joined["official_key"].null_count() == 0
        and joined.filter(pl.col("normalized_smiles") != pl.col("normalized_smiles_source")).is_empty(),
        "reference_index_original_string_or_official_identity_join_mismatch")
    keys = np.asarray(joined["official_key"].to_list(), dtype="S14")
    require(keys.shape == (library.metadata.height,), "reference_keys_not_index_row_aligned")
    context = TrainingMembershipContext(frozenset(), keys,
        provenance={"scope": "public_actual_training_and_references", "reference_only_validation_no_nn_union_claim": True})
    context.available_keys(np.ones(len(keys), dtype=bool))
    reused = []
    for candidate in args.existing_reference_keys or []:
        path = Path(candidate)
        value = np.load(path, mmap_mode="r", allow_pickle=False)
        if value.dtype == np.dtype("S14") and value.shape == keys.shape and np.array_equal(value, keys):
            reused.append({"sha256": sha(path), "bytes": path.stat().st_size, "exact_all_row_bytes_equal_new_verified_join": True})
    output = args.reference_keys_output or args.root / "stage5/configs/reference_official_keys.npy"
    require(output.resolve().is_relative_to((args.root / "stage5/configs").resolve()), "reference_key_output_must_remain_in_private_stage5_configs")
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if output.exists():
        previous = np.load(output, mmap_mode="r", allow_pickle=False)
        require(previous.dtype == np.dtype("S14") and np.array_equal(previous, keys), "different_existing_reference_key_array_refused")
    else:
        pending = output.with_name(output.name + ".pending-" + uuid.uuid4().hex)
        with pending.open("xb") as stream:
            os.fchmod(stream.fileno(), 0o600); np.save(stream, keys, allow_pickle=False)
        try:
            os.link(pending, output)
        finally:
            pending.unlink(missing_ok=True)
    for path, before in _ENTITIES.items():
        require(entity(path) == before, "immutable_reference_source_changed_during_export")
    result = {"format": REFERENCE_FORMAT, "status": "ACTUAL_BASE_REFERENCE_OFFICIAL_KEYS_EXPORTED", "observed_at_utc": utc(),
        "file": str(output.resolve()), "sha256": sha(output), "bytes": output.stat().st_size,
        "shape": [len(keys)], "dtype": "S14", "row_order": "actual_official_base_spectral_metadata_index_row_order",
        "old_spec_sha256": spec_sha, "base_index_manifest_sha256": index_sha,
        "base_index_metadata_sha256": declarations["metadata.parquet"]["sha256"],
        "base_index_metadata_schema_sha256": digest(actual_schema), "base_index_metadata_schema": actual_schema,
        "base_raw_row_to_index_sha256": declarations["row_id_to_index.npy"]["sha256"],
        "processed_metadata_sha256": proof["metadata_sha256"], "identity_cache_manifest_sha256": cache_sha,
        "identity_cache_records_sha256": proof["identities_sha256"], "identity_cache_hits": proof["hits"], "identity_cache_misses": proof["misses"],
        "actual_reference_rows": library.metadata.height, "reference_distinct_official_keys": len(np.unique(keys)),
        "row_id_join_one_to_one_verified": True, "source_serialized_smiles_equal_for_every_index_row": True,
        "raw_row_to_index_alignment_verified": True, "exact_existing_candidates_equal": reused,
        "does_not_claim_supervised_training_union": True, "ground_truth_or_query_indices_read": False,
        "fresh_rdkit_canonicalization_loop_executed": False, "original_source_or_cache_modified": False,
        "wrapper_sha256": sha(__file__), "collector_source_sha256": sha(args.source_root / "src/pipeline/stage4_evaluation.py"),
        "official_identity_source_sha256": proof["official_identity_source_sha256"], "gpu_used": False}
    receipt = output.with_suffix(".actual_receipt.json")
    if receipt.exists():
        old = json.loads(receipt.read_text())
        require(all(old.get(k) == result[k] for k in ("sha256", "base_index_manifest_sha256", "base_index_metadata_sha256",
            "base_raw_row_to_index_sha256", "processed_metadata_sha256", "identity_cache_manifest_sha256", "identity_cache_records_sha256")),
            "different_existing_reference_producer_receipt_refused")
        result = old
    else:
        atomic_same(receipt, result)
    emit({k: result[k] for k in ("status", "sha256", "shape", "dtype", "base_index_manifest_sha256", "identity_cache_misses", "gpu_used")})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("integrity", "inventory-reference", "reference-keys"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--old-spec", type=Path)
    parser.add_argument("--catalog-root", type=Path)
    parser.add_argument("--embedding-root", type=Path)
    parser.add_argument("--external-handoff", type=Path)
    parser.add_argument("--output-config", type=Path)
    parser.add_argument("--reference-keys-output", type=Path)
    parser.add_argument("--existing-reference-keys", type=Path, action="append")
    args = parser.parse_args(argv)
    args.root = args.root.resolve()
    args.source_root = (args.source_root or args.root / "stage5/source/repo-r6/casmi26").resolve()
    try:
        sys.path.insert(0, str(args.source_root))
        import src.inference.stage5_bundle as api
        require(Path(api.__file__).resolve().is_relative_to(args.source_root), "imports_must_use_requested_frozen_source")
        _ENTITIES.clear(); _SMALL_SHA.clear()
        {"integrity": integrity, "inventory-reference": reference_inventory, "reference-keys": reference_keys}[args.command](args)
        return 0
    except Exception as error:
        emit({"status": "SCIENTIFIC_RUNTIME_INPUTS_BLOCKED" if isinstance(error, Blocked) else "SCIENTIFIC_RUNTIME_INPUTS_FAILED",
            "error_class": type(error).__name__, **({"category": str(error)} if isinstance(error, InputError) else {}),
            "actual_completion_claimed": False, "remote_api_or_gpu_operation_performed": False})
        return 78 if isinstance(error, Blocked) else 1


if __name__ == "__main__":
    raise SystemExit(main())
