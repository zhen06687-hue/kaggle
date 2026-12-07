"""Formal Stage4 loose-asset export and full-test, fresh-process CUDA inference.

Top-level imports are standard library only. The Notebook validates source and
wheel bytes before installing/importing them; the fresh worker hashes each large
asset once with the SAME live verifier subsequently supplied to Stage4Catalog.
No archive extraction, catalogue copy, public-test shortcut, or fallback CSV is
implemented here. A training epoch report is not a five-fold evaluation report.
"""
from __future__ import annotations

import ast
from datetime import datetime, timezone
from email.parser import BytesParser
import hashlib
import importlib
import importlib.metadata
import importlib.machinery
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import time
import zipfile

FORMAT = "casmi26-stage4-loose-offline-v1"
MANIFEST_NAME = "stage4_bundle_manifest.json"
REPORT_NAME = "stage4_offline_inference_report.json"
EXPECTED_RDKIT_VERSION = "2026.03.3"
PYTHON_TARGET = "3.13"
MODEL_SCOPE = "5fold_ensemble"
PREDICTOR_ENTRYPOINT = "src.pipeline.stage4_evaluation:predict_stage4"
CHEMISTRY_EXECUTION_FORMAT = "casmi26-stage4-parallel-chemistry-execution-v1"
DEFAULT_CHEMISTRY_WORKERS = 4
MAX_CHEMISTRY_WORKERS = 20
PROPERTIES_OVERLAY_FORMAT = "casmi26-canonical-catalogue-properties-overlay-v1"
RUNTIME_OVERLAY_FORMAT = "casmi26-canonical-catalogue-runtime-properties-v1"
PROPERTIES_OVERLAY_POLICY = "serialized_structure_properties_overlay_v1"
RETAINED_MODEL_MECHANICS_POLICY = "frozen_model_mechanics_retained_v1"
SMALL_OVERLAY_LIMIT = 16 * 1024 * 1024
REQUIRED_PINS = {"numpy": "2.5.5", "polars": "2.2.0", "polars-runtime-32": "2.2.0",
    "pyarrow": "26.0.1", "rdkit": "2026.3.3", "pillow": "13.0.0", "numba": "0.68.1",
    "llvmlite": "0.50.0", "scipy": "1.18.1", "lightgbm": "4.6.0"}
MODULES = {"numpy": "numpy", "polars": "polars", "pyarrow": "pyarrow", "rdkit": "rdkit",
    "pillow": "PIL", "numba": "numba", "llvmlite": "llvmlite", "scipy": "scipy", "lightgbm": "lightgbm"}
BINDING_KEYS = ("training_audit_sha256", "train_indices_sha256", "metadata_sha256",
                "raw_train_sha256", "observed_cache_manifest_sha256")
NN_IMPLEMENTATION_SOURCES = ("src/pipeline/stage4_training.py", "src/models/stage4_losses.py",
    "src/pipeline/stage3.py", "src/models/jestr_mist_retriever.py")
STAGE4_SOURCES = (
    "src/pipeline/stage4_training.py", "src/pipeline/stage4_formula_training.py",
    "src/models/stage4_losses.py", "src/pipeline/stage4_features.py", "src/pipeline/stage4_evaluation.py",
    "src/evaluation/stage4_np_views.py", "src/reranker/lgbm_ranker.py", "src/reranker/metfrag_shield.py",
    "src/denovo/virtual_np_expansion.py", "src/denovo/test_network_overlay.py",
    "src/inference/stage4_runtime.py", "src/retrieval/stage4_catalog.py", "src/inference/stage4_bundle.py",
    "src/pipeline/stage4_parallel.py", "src/inference/stage4_mechanical_cache.py",
    "src/retrieval/stage4_embeddings.py",
    "src/utils/offline_guard.py", "scripts/run_stage4_offline_guard.py",
)
PRIVATE_ASSETS = ("ground_truth", "train_indices", "query_indices", "forbidden_candidate_keys",
                  "optimizer", "resume_state", "formula_examples.sqlite", "rankings.json",
                  "private_query_cache", "query_score_cache", "query_chemistry_cache")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha_string(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _json(path):
    return json.loads(Path(path).read_text())


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _algorithm_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def chemistry_execution_options(value=None, *, workers=None):
    """Execution capacity is separate from the shared scientific algorithm.

    The shipped Notebook defaults to four CPU workers. The AutoDL rehearsal
    overrides only this capacity to twenty; candidates, masks and scores retain
    the exact evaluated algorithm configuration.
    """
    options = dict(value or {})
    _require(set(options) <= {"chemistry_workers", "chemistry_parallel_backend"},
             "Unsupported chemistry execution option")
    selected = options.get("chemistry_workers", DEFAULT_CHEMISTRY_WORKERS) if workers is None else workers
    _require(type(selected) is int and 1 <= selected <= MAX_CHEMISTRY_WORKERS,
             "Chemistry workers must be an integer from one through twenty")
    backend = options.get("chemistry_parallel_backend", "spawn")
    _require(backend == "spawn", "CPU chemistry workers require the CUDA-safe spawn backend")
    return {"chemistry_workers": selected, "chemistry_parallel_backend": backend}


def validate_chemistry_execution_report(report, *, expected_workers,
                                       expected_source_sha256=None, bundle_root=None):
    """Validate observed CPU work separately from requested parallel capacity.

    A four/twenty-worker configuration is not evidence that all cores were busy.
    The report retains the actual distinct workers observed completing tasks.
    """
    requested = chemistry_execution_options(workers=expected_workers)["chemistry_workers"]
    _require(isinstance(report, dict) and isinstance(report.get("chemistry_pool"), dict),
             "The actual inference must report its CPU chemistry process pool")
    pool = report["chemistry_pool"]
    _require(type(pool.get("requested_workers")) is int and type(pool.get("max_workers")) is int
             and pool.get("requested_workers") == requested and pool.get("max_workers") == requested
             and pool.get("start_method") == "spawn",
             "Observed CPU chemistry pool differs from the requested CUDA-safe capacity")
    submitted, completed, failures = (pool.get(k) for k in ("tasks_submitted", "tasks_completed", "failures"))
    _require(type(submitted) is int and submitted > 0 and type(completed) is int and completed == submitted
             and type(failures) is int and failures == 0,
             "CPU chemistry tasks did not all actually complete")
    profiles = pool.get("worker_initializations")
    _require(isinstance(profiles, list) and profiles, "Completed CPU tasks need observed worker initialization proofs")
    pids = []
    for worker in profiles:
        _require(isinstance(worker, dict) and type(worker.get("pid")) is int and worker["pid"] > 0
                 and worker.get("readonly_mmap") is True and worker.get("cuda_initialized") is False
                 and worker.get("python_ip_audit_guard_installed") is True,
                 "A CPU worker lacked read-only mmap, no-CUDA or local network-guard proof")
        if expected_source_sha256 is not None:
            _require(_sha_string(expected_source_sha256)
                     and worker.get("module_source_sha256") == expected_source_sha256,
                     "A CPU worker executed an unbound preparation source")
        if bundle_root is not None:
            origin = worker.get("module_origin")
            expected_origin = Path(bundle_root).resolve() / "src/pipeline/stage4_parallel.py"
            _require(isinstance(origin, str) and Path(origin).resolve() == expected_origin,
                     "A CPU worker imported preparation code outside the verified bundle")
        pids.append(worker["pid"])
    observed = len(set(pids))
    _require(observed == len(pids) and 1 <= observed <= requested
             and type(pool.get("actual_initialized_worker_count")) is int
             and pool.get("actual_initialized_worker_count") == observed,
             "Observed worker count must reflect distinct actual initialized processes")
    return {"format": CHEMISTRY_EXECUTION_FORMAT, "validated": True,
        "requested_workers": requested, "actual_initialized_worker_count": observed,
        "start_method": "spawn", "tasks_submitted": submitted, "tasks_completed": completed,
        "failures": 0, "all_worker_mmaps_readonly": True,
        "all_worker_python_ip_guards_installed": True, "worker_cuda_initialized": False,
        "worker_capacity_is_not_a_core_utilization_measurement": True}


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".pending")
    temporary.write_bytes(_json_bytes(value))
    temporary.replace(path)


def _regular(path):
    path = Path(path)
    _require(path.is_file() and not path.is_symlink(), "Regular immutable source asset required")
    return path


def _asset(root, relative, *, must_exist=True):
    root = Path(root).resolve()
    _require(isinstance(relative, str) and bool(relative) and "\\" not in relative,
             "Safe POSIX asset path required")
    name = PurePosixPath(relative)
    _require(bool(name.parts) and name.as_posix() == relative, "Noncanonical asset path")
    _require(not name.is_absolute() and all(p not in {".", "..", ""} for p in name.parts), "Unsafe asset path")
    result, cursor = root.joinpath(*name.parts), root
    for part in name.parts:
        cursor /= part
        _require(not cursor.is_symlink(), "Symlink assets are prohibited")
    _require(result.resolve().is_relative_to(root), "Asset escaped its root")
    if must_exist:
        _regular(result)
    return result


def _small_overlay_bytes(path, expected_sha256):
    path = _regular(path)
    _require(_sha_string(expected_sha256) and path.stat().st_size <= SMALL_OVERLAY_LIMIT,
             "A bounded SHA-bound properties overlay asset is required")
    before = path.stat()
    data = path.read_bytes()
    after = path.stat()
    identity = lambda value: (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)
    _require(identity(before) == identity(after) and hashlib.sha256(data).hexdigest() == expected_sha256,
             "Properties overlay asset changed or failed its actual SHA")
    return data


def _properties_overlay_header(value, *, catalog_sha256, candidate_count):
    _require(isinstance(value, dict) and value.get("format") == PROPERTIES_OVERLAY_FORMAT
             and value.get("base_catalog_manifest_sha256") == catalog_sha256
             and _version(value.get("rdkit_version")) == _version(EXPECTED_RDKIT_VERSION)
             and type(candidate_count) is int and candidate_count > 0
             and value.get("candidate_count") == candidate_count,
             "Canonical properties correction belongs to another immutable base catalogue")
    rows = value.get("rows")
    _require(isinstance(rows, list) and type(value.get("correction_count")) is int
             and value["correction_count"] == len(rows), "Properties correction row count is not explicit")
    width = value.get("fingerprint_bytes_per_row")
    _require(type(width) is int and 0 < width <= 8192 and value.get("fingerprint_bitorder") == "little"
             and _sha_string(value.get("audit_summary_sha256")), "Properties correction fingerprint/audit schema is missing")
    ids = []
    for row in rows:
        _require(isinstance(row, dict) and type(row.get("catalog_row_id")) is int
                 and 0 <= row["catalog_row_id"] < candidate_count
                 and isinstance(row.get("key"), str) and re.fullmatch(r"[A-Z]{14}", row["key"])
                 and _sha_string(row.get("smiles_sha256")), "Invalid canonical properties correction row identity")
        for field in ("old_mass", "new_mass", "old_np_likeness", "new_np_likeness"):
            _require(type(row.get(field)) in (int, float) and math.isfinite(row[field])
                     and (row[field] > 0 if field.endswith("mass") else True), "Nonfinite canonical property correction")
        _require(all(isinstance(row.get(field), str) and row[field] for field in ("old_formula", "new_formula"))
                 and _sha_string(row.get("old_fingerprint_sha256")) and _sha_string(row.get("new_fingerprint_sha256")),
                 "Canonical formula/fingerprint correction is unbound")
        raw = row.get("new_fingerprint_hex")
        _require(isinstance(raw, str) and re.fullmatch(r"[0-9a-f]+", raw) and len(raw) == width * 2,
                 "Canonical fingerprint correction has the wrong byte layout")
        _require(hashlib.sha256(bytes.fromhex(raw)).hexdigest() == row["new_fingerprint_sha256"]
                 and type(row.get("fingerprint_bit_difference")) is int
                 and 0 <= row["fingerprint_bit_difference"] <= width * 8,
                 "Canonical fingerprint correction bytes do not match their SHA")
        ids.append(row["catalog_row_id"])
    _require(ids == sorted(set(ids)), "Canonical property rows must be unique ascending base row IDs")
    return {"base_catalog_manifest_sha256": catalog_sha256, "candidate_count": candidate_count,
            "corrected_rows": len(rows), "fingerprint_bytes_per_row": width,
            "properties_audit_summary_sha256": value["audit_summary_sha256"]}


def _embedding_patch_header(data, *, rows):
    import struct
    _require(data[:6] == b"\x93NUMPY" and len(data) >= 10, "Canonical embedding patch must be a real NPY matrix")
    version = tuple(data[6:8])
    _require(version in {(1, 0), (2, 0), (3, 0)}, "Unsupported canonical embedding NPY version")
    start = 10 if version == (1, 0) else 12
    header_bytes = struct.unpack("<H" if start == 10 else "<I", data[8:start])[0]
    _require(0 < header_bytes <= 4096 and start + header_bytes <= len(data), "Invalid embedding patch header")
    header = ast.literal_eval(data[start:start + header_bytes].decode("utf-8" if version == (3, 0) else "latin1"))
    _require(isinstance(header, dict) and header.get("descr") == "<f2"
             and header.get("fortran_order") is False and header.get("shape") == (rows, 256)
             and len(data) - start - header_bytes == rows * 256 * 2,
             "Canonical embedding patch must preserve ascending correction rows and FP16 256-dimensional vectors")


def collect_catalogue_properties_overlay(path, expected_sha256, *, catalog_sha256,
        embedding_sha256, candidate_count, checkpoint_sha256_by_fold=None,
        mechanical_fingerprints_sha256=None):
    """Resolve the small immutable correction closure without editing base files.

    Wrapper-relative references stay inside its directory. The original audit
    JSON, optional tiny vector patches and producer evidence are retained byte-
    for-byte with independent hashes; existing large index/model hashes stay
    valid. Native model mechanics may be retained only with actual row proof.
    """
    _require(_sha_string(catalog_sha256) and _sha_string(embedding_sha256),
             "Canonical corrections must bind the original catalogue and embedding manifest hashes")
    path = _regular(path)
    document = json.loads(_small_overlay_bytes(path, expected_sha256))
    _require(isinstance(document, dict) and document.get("format") == RUNTIME_OVERLAY_FORMAT,
             "A complete canonical runtime-properties wrapper is required")
    base = path.parent
    seen = {path.name}
    entries = [(path, path.name, expected_sha256, "config")]
    def referenced(record, role):
        _require(isinstance(record, dict) and isinstance(record.get("path"), str)
                 and _sha_string(record.get("sha256")), "Canonical correction reference lacks a relative path or SHA")
        relative = record["path"]
        _require(relative not in seen, "Canonical correction references must be unique and cannot self-reference")
        seen.add(relative)
        source = _asset(base, relative)
        data = _small_overlay_bytes(source, record["sha256"])
        if "bytes" in record:
            _require(type(record["bytes"]) is int and record["bytes"] == len(data), "Canonical correction reference byte count differs")
        entries.append((source, relative, record["sha256"], role))
        return data
    properties_record = document.get("properties")
    properties = json.loads(referenced(properties_record, "config"))
    metadata = _properties_overlay_header(properties, catalog_sha256=catalog_sha256, candidate_count=candidate_count)
    patches = document.get("embedding_patches")
    _require(isinstance(patches, dict) and (not patches or set(patches) == set(map(str, range(5)))),
             "Canonical embedding corrections must cover all five folds or retain all native vectors")
    normalized, checkpoints = {}, {}
    if checkpoint_sha256_by_fold is not None:
        checkpoints = {str(key): value for key, value in checkpoint_sha256_by_fold.items()}
        _require(set(checkpoints) == set(map(str, range(5))) and all(_sha_string(value) for value in checkpoints.values()),
                 "Canonical embedding corrections require the exact five unchanged NN checkpoint hashes")
    for fold in sorted(patches):
        row = patches[fold]
        _require(isinstance(row, dict) and _sha_string(row.get("checkpoint_sha256"))
                 and row.get("base_embedding_manifest_sha256") == embedding_sha256
                 and (not checkpoints or row["checkpoint_sha256"] == checkpoints[fold]),
                 "Canonical embedding patch belongs to another original index or trained fold")
        data = referenced(row, "index")
        _require(type(row.get("bytes")) is int and row["bytes"] == len(data), "Canonical embedding patch size is unbound")
        _embedding_patch_header(data, rows=metadata["corrected_rows"])
        normalized[fold] = {name: row[name] for name in ("path", "sha256", "bytes", "checkpoint_sha256", "base_embedding_manifest_sha256")}
    proof_record = document.get("producer_proof")
    producer = json.loads(referenced(proof_record, "proof"))
    _require(isinstance(producer, dict), "Canonical correction producer proof must be JSON")
    fingerprint_policy = document.get("fingerprint_policy")
    if not patches:
        _require(fingerprint_policy == RETAINED_MODEL_MECHANICS_POLICY
                 and producer.get("format") == "casmi26-canonical-model-native-mechanics-proof-v1"
                 and producer.get("fingerprint_policy") == RETAINED_MODEL_MECHANICS_POLICY
                 and producer.get("base_catalog_manifest_sha256") == catalog_sha256
                 and producer.get("base_embedding_manifest_sha256") == embedding_sha256
                 and producer.get("property_audit_overlay_sha256") == properties_record["sha256"]
                 and all(type(producer.get(field)) is int and producer[field] == metadata["corrected_rows"]
                    for field in ("actual_checked_rows", "native_fingerprint_equal_index_rows", "graph_components_equal_original_producer_rows"))
                 and all(producer.get(field) is True for field in ("index_mechanical_fingerprints_full_sha_verified_this_run",
                    "all_base_vectors_retained", "all_base_index_files_unmodified", "trained_weights_unmodified"))
                 and all(producer.get(field) is False for field in
                    ("molecular_forward_executed", "cuda_inference_executed", "vector_patch_required"))
                 and _sha_string(producer.get("index_mechanical_fingerprints_sha256"))
                 and (mechanical_fingerprints_sha256 is None
                    or producer["index_mechanical_fingerprints_sha256"] == mechanical_fingerprints_sha256)
                 and isinstance(producer.get("sources"), dict) and producer["sources"]
                 and _sha_string(producer.get("producer_source_sha256")),
                 "Retaining original model fingerprints and vectors requires the actual source-bound mechanics proof")
        checks = producer.get("row_checks")
        _require(isinstance(checks, list) and len(checks) == metadata["corrected_rows"],
                 "Native mechanics proof does not cover every canonical audit row")
        for audit_row, check in zip(properties["rows"], checks):
            _require(isinstance(check, dict) and check.get("catalog_row_id") == audit_row["catalog_row_id"]
                     and check.get("smiles_sha256") == audit_row["smiles_sha256"]
                     and _sha_string(check.get("native_fingerprint_sha256"))
                     and check["native_fingerprint_sha256"] == check.get("index_fingerprint_sha256")
                     and _sha_string(check.get("native_graph_sha256"))
                     and check.get("graph_components_equal_original_producer") is True
                     and check.get("native_fp_equals_original_index") is True
                     and type(check.get("audit_plain_string_fp_equal_native")) is bool,
                     "Native fingerprint/graph row proof differs from the exact canonical property audit")
    else:
        _require(isinstance(fingerprint_policy, str) and fingerprint_policy != RETAINED_MODEL_MECHANICS_POLICY,
                 "A retained-native fingerprint policy cannot silently substitute changed fold vectors")
    return {"format": RUNTIME_OVERLAY_FORMAT, "policy": PROPERTIES_OVERLAY_POLICY,
        "path": path.name, "sha256": expected_sha256,
        "properties_sha256": properties_record["sha256"], **metadata,
        "fingerprint_policy": fingerprint_policy,
        "index_mechanical_fingerprints_sha256": producer.get("index_mechanical_fingerprints_sha256"),
        "base_embedding_manifest_sha256": embedding_sha256,
        "embedding_patches": normalized,
        "producer_proof": {key: proof_record[key] for key in ("path", "sha256")}}, entries


def _overlay_spec(spec):
    nested = spec.get("candidate_catalog", {})
    _require(isinstance(nested, dict), "Candidate catalogue overlay config must be an object")
    values = {}
    for field in ("mass_overlay", "mass_overlay_sha256"):
        top, inner = spec.get(field), nested.get(field)
        if top is not None and inner is not None:
            equal = Path(top).resolve() == Path(inner).resolve() if field == "mass_overlay" else top == inner
            _require(equal, "Conflicting top-level and candidate-catalogue correction settings")
        values[field] = top if top is not None else inner
    _require(isinstance(values["mass_overlay"], (str, Path)) and _sha_string(values["mass_overlay_sha256"]),
             "Formal export requires the exact canonical runtime-properties correction artifact")
    return Path(values["mass_overlay"]), values["mass_overlay_sha256"]


def verify_catalogue_properties_overlay(root, manifest):
    """Verify the complete small correction closure without reading big vectors."""
    root = Path(root).resolve()
    layout = manifest.get("layout", {})
    description = layout.get("mass_overlay")
    _require(isinstance(description, dict) and description.get("policy") == PROPERTIES_OVERLAY_POLICY
             and manifest.get("catalogue_mass_overlay_policy") == PROPERTIES_OVERLAY_POLICY
             and description.get("sha256") == manifest.get("catalogue_mass_overlay_sha256")
             and description.get("properties_sha256") == manifest.get("catalogue_properties_overlay_sha256"),
             "The independently hashed canonical properties correction must be explicit in the bundle")
    embedding_relative = layout.get("fold_embeddings", "") + "/fold_embeddings_manifest.json"
    embedding_path = _asset(root, embedding_relative)
    embedded = json.loads(_small_overlay_bytes(embedding_path, manifest.get("embedding_manifest_sha256")))
    folds = embedded.get("folds", [])
    _require(isinstance(folds, list) and len(folds) == 5
             and {row.get("fold") for row in folds} == set(range(5)),
             "Canonical properties correction requires all five original fold index bindings")
    fingerprints = embedded.get("mechanical_fingerprints", {})
    _require(isinstance(fingerprints, dict) and _sha_string(fingerprints.get("sha256")),
             "Canonical correction must bind the original model-mechanical fingerprint file")
    wrapper = _asset(root, description.get("path"))
    actual, entries = collect_catalogue_properties_overlay(wrapper, description.get("sha256"),
        catalog_sha256=manifest.get("catalog_manifest_sha256"),
        embedding_sha256=manifest.get("embedding_manifest_sha256"), candidate_count=manifest.get("candidate_rows"),
        checkpoint_sha256_by_fold={row["fold"]: row.get("checkpoint_sha256") for row in folds},
        mechanical_fingerprints_sha256=fingerprints["sha256"])
    actual["path"] = description["path"]
    _require(actual == description, "Canonical properties layout differs from the actual wrapper/proof closure")
    files = manifest.get("files", [])
    _require(isinstance(files, list) and len({row.get("path") for row in files}) == len(files),
             "Correction assets require an unambiguous bundle file table")
    by_path = {row["path"]: row for row in files}
    expected_entries = [(embedding_path, embedding_relative, manifest["embedding_manifest_sha256"], "index")]
    prefix = str(PurePosixPath(description["path"]).parent)
    for source, relative, digest, role in entries:
        target = description["path"] if source == wrapper else (PurePosixPath(prefix) / relative).as_posix()
        expected_entries.append((source, target, digest, role))
    for source, relative, digest, role in expected_entries:
        record = by_path.get(relative, {})
        _require(record.get("sha256") == digest and record.get("size_bytes") == source.stat().st_size
                 and record.get("role") == role,
                 "Every correction audit, optional vector patch and producer proof must be an actual bound bundle asset")
    return {**actual, "verified": True, "base_artifacts_rewritten": False,
            "embedding_patch_files": len(actual["embedding_patches"])}


def _version(value):
    return ".".join(str(int(p)) if p.isdigit() else p for p in str(value).split("."))


def _source_allowlist(project_root):
    # Reuse the explicit literal dependency closure without importing science or
    # executing the old builder. Stage3 packaging/inference functions are unused.
    tree = ast.parse((Path(project_root) / "src/inference/stage3_bundle.py").read_text())
    legacy = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SOURCE_ALLOWLIST" for t in node.targets):
            legacy = ast.literal_eval(node.value)
    _require(isinstance(legacy, tuple), "Existing explicit source closure is missing")
    names = list(dict.fromkeys((*legacy, *STAGE4_SOURCES)))
    for name in tuple(names):
        for directory in (Path(project_root) / name).parents:
            if directory == Path(project_root): break
            initial = directory / "__init__.py"
            if initial.is_file(): names.append(str(initial.relative_to(project_root)))
    result = tuple(dict.fromkeys(names))
    for name in result:
        _asset(project_root, name)
    return result


def _bound(provenance, fold):
    _require(isinstance(provenance, dict) and all(_sha_string(provenance.get(k)) for k in BINDING_KEYS),
             "Model lacks actual audited data SHA bindings")
    _require(provenance.get("excluded_training_folds") == [fold]
             and provenance.get("purpose") is None and provenance.get("training_scope") is None,
             "Model must exclude its one outer fold and cannot claim all-clean production scope")
    return provenance


def validate_retriever_report(report, *, fold, checkpoint_sha256, audit_sha256):
    _require(report.get("kind") == "stage4_retriever_training_completed"
             and report.get("formal_training_completed") is True and report.get("synthetic") is not True,
             "A real completed Stage4 retriever is required")
    config, bound = report.get("config", {}), _bound(report.get("training_provenance"), fold)
    implementation = report.get("implementation_binding", {})
    _require(set(implementation) == set(NN_IMPLEMENTATION_SOURCES)
             and all(_sha_string(value) for value in implementation.values()),
             "Actual retriever training/loss/graph implementation SHA bindings are required")
    _require(report.get("checkpoint_sha256") == checkpoint_sha256 and bound["training_audit_sha256"] == audit_sha256,
             "Retriever checkpoint/audit bytes do not match training")
    _require(_sha_string(report.get("molecule_pool_sha256")), "Actual completed NN molecular pool digest is required")
    pre, fine = config.get("pretrain_epochs"), config.get("finetune_epochs")
    _require(type(pre) is int and 6 <= pre <= 8 and fine == 3
             and type(config.get("batch_size")) is int and config["batch_size"] in (256, 512)
             and config.get("smoke_seconds") is None and config.get("smoke_steps") is None,
             "Formal retriever recipe requires B256/512 and full 6..8 plus3 epochs")
    _require(config.get("fingerprint_pos_weight") == 20. and config.get("fingerprint_weight", 0) > 0
             and config.get("fingerprint_bce_weight", 0) > 0
             and config.get("fingerprint_tanimoto_weight", 0) + config.get("fingerprint_cosine_weight", 0) > 0,
             "Stage4 weighted fingerprint and soft-similarity objectives are required")
    _require(report.get("completed_phases") == ["pretrain", "domain_finetune"], "Incomplete retriever phases")
    progress = report.get("training_progress", {})
    _require(all(type(progress.get(k)) is int and progress.get(k) == v for k, v in {"phase_index": 2, "epoch_index": 0, "next_batch": 0}.items())
             and type(report.get("optimizer_steps")) is int and report["optimizer_steps"] > 0,
             "Retriever cursor has not reached the actual terminal epoch")
    pool = report.get("training_pool_verification", {})
    _require(pool.get("scope") == "full_audited_fold" and pool.get("formal_full_pool_verified") is True
             and type(pool.get("audited_spectra")) is int and pool["audited_spectra"] > 0
             and pool.get("audited_spectra") == pool.get("provided_spectra")
             and pool.get("provided_molecules") == report.get("training_molecules")
             and pool.get("audit_sha256") == audit_sha256
             and pool.get("train_indices_sha256") == bound["train_indices_sha256"],
             "Full epochs over a smoke/subset pool cannot be called formal full-fold training")
    rows, targets = report.get("epoch_coverage", []), report.get("phase_targets", {})
    expected = [(p, e) for p, n in (("pretrain", pre), ("domain_finetune", fine)) for e in range(1, n + 1)]
    _require(len(rows) == len(expected), "Missing actual retriever epoch coverage")
    for row, (phase, epoch) in zip(rows, expected):
        target = targets.get(phase, {})
        _require(row.get("phase") == phase and row.get("epoch") == epoch
                 and row.get("all_molecules_covered") is True and row.get("all_spectra_covered") is True
                 and row.get("expected") == target and all(type(target.get(k)) is int and target[k] > 0 for k in ("molecules", "spectra", "windows"))
                 and row.get("molecules_covered") == target["molecules"]
                 and row.get("spectra_covered") == target["spectra"]
                 and row.get("training_windows") == target["windows"], "An epoch did not cover its complete audited phase")
    _require(targets["pretrain"]["molecules"] == report["training_molecules"]
             and targets["pretrain"]["spectra"] == pool["audited_spectra"], "Pretraining pool is not the full fold")
    return {"fold": fold, "checkpoint_sha256": checkpoint_sha256, "training_provenance": bound,
        "semantic_report_sha256": hashlib.sha256(_json_bytes(report)).hexdigest(), "formal_training_completed": True,
        "complete_molecule_epochs": {"pretrain": pre, "domain_finetune": fine},
        "epoch_coverage": rows, "training_pool_verification": pool, "optimizer_steps": report["optimizer_steps"],
        "config": config, "implementation_binding": report.get("implementation_binding", {}),
        "molecule_pool_sha256": report["molecule_pool_sha256"]}


def validate_formula_report(report, *, fold, checkpoint_sha256, audit_sha256):
    _require(report.get("kind") == "stage4_formula_epoch_training"
             and report.get("formal_training_completed") is True and report.get("complete_schedule") is True
             and report.get("execution_mode") == "cuda_bf16" and report.get("synthetic") is not True,
             "A real completed CUDA Stage4 FormulaNet is required")
    bound, config = _bound(report.get("training_provenance"), fold), report.get("stage4_config", {})
    _require(bound["training_audit_sha256"] == audit_sha256 and report.get("checkpoint_sha256") == checkpoint_sha256,
             "Formula checkpoint/audit bytes differ")
    epochs, batch, eligible = config.get("epochs"), report.get("actual_batch_size"), report.get("eligible_training_molecules")
    _require(type(epochs) is int and epochs >= 5 and type(batch) is int and batch in (64, 128)
             and config.get("batch_size") == batch and config.get("smoke_seconds") is None
             and type(eligible) is int and eligible > 0, "Five eligible FormulaNet epochs with B64/128 are required")
    cache = report.get("training_candidate_coverage", {})
    _require(cache.get("truth_candidate_injection") is False and cache.get("legacy_cache_modified") is False
             and cache.get("eligible_training_molecules") == eligible
             and type(cache.get("audited_training_molecules")) is int and cache["audited_training_molecules"] >= eligible
             and all(_sha_string(cache.get(k)) for k in ("example_manifest_sha256", "sqlite_sha256", "eligible_pool_sha256"))
             and bound.get("stage4_formula_cache_binding") == {k: v for k, v in cache.items() if k not in ("sqlite_entity", "adopted_preparation_fields")}
             and report.get("formula_examples_manifest_sha256") == cache["example_manifest_sha256"],
             "Formula model is not bound to its immutable existing example universe")
    progress, rows = report.get("progress", {}), report.get("completed_epochs", [])
    batches = math.ceil(eligible / batch)
    _require(all(type(progress.get(k)) is int for k in ("phase_index", "epoch_index", "next_batch", "optimizer_steps"))
             and progress.get("phase_index") == 1 and progress.get("epoch_index") == 0 and progress.get("next_batch") == 0
             and progress.get("optimizer_steps") == epochs * batches and report.get("optimizer_steps") == epochs * batches
             and report.get("config", {}).get("steps") == epochs * batches and len(rows) == epochs,
             "Formula epoch cursor/step count is incomplete")
    for i, row in enumerate(rows):
        _require(row.get("epoch") == i and row.get("molecules_optimized") == eligible
                 and row.get("optimizer_batches") == batches and row.get("replacement_sampling") is False
                 and row.get("eligible_pool_sha256") == cache["eligible_pool_sha256"]
                 and type(row.get("tail_batch_size")) is int and 1 <= row["tail_batch_size"] <= batch,
                 "A FormulaNet epoch did not visit its full eligible pool")
    return {"fold": fold, "checkpoint_sha256": checkpoint_sha256, "training_provenance": bound,
        "formal_training_completed": True, "completed_molecular_epochs": epochs,
        "eligible_training_molecules": eligible, "audited_training_molecules": cache["audited_training_molecules"],
        "epoch_coverage": rows, "old_formula_cache_binding": cache, "config": report.get("config", {}),
        "optimizer_steps": epochs * batches, "exporter_rehashed_training_sqlite": False}


def _validate_checkpoint(path, report, kind, proof):
    """Read final tensors safely; an optimizer snapshot is never a release model."""
    import torch
    payload = torch.load(path, map_location="cpu", weights_only=True)
    _require(isinstance(payload, dict) and not {"optimizer", "optimizer_state_dict", "rng", "epoch_seen_rows", "training_progress"}.intersection(payload),
             "A final model checkpoint, not a resumable optimizer state, is required")
    _require(payload.get("formal_training_completed") is True
             and payload.get("training_provenance") == proof["training_provenance"], "Final model payload was not formally completed/bound")
    state_names = ("spectrum", "molecular") if kind == "retriever" else ("formula",)
    for name in state_names:
        state = payload.get(name)
        _require(isinstance(state, dict) and bool(state), "Missing final model state")
        _require(all(isinstance(v, torch.Tensor) and bool(torch.isfinite(v).all()) for v in state.values()), "Nonfinite/non-tensor final weights")
    if kind == "retriever":
        from src.models.jestr_mist_retriever import HierarchicalSpectrumEncoder, MolecularGraphEncoder, GRAPH_FEATURE_SCHEMA_VERSION
        config = payload.get("config", {})
        _require(payload.get("completed_phases") == ["pretrain", "domain_finetune"]
                 and payload.get("stage4_epoch_coverage") == report["epoch_coverage"]
                 and payload.get("implementation_binding") == report.get("implementation_binding")
                 and payload.get("graph_feature_schema") == GRAPH_FEATURE_SCHEMA_VERSION
                 and all(config.get(k) == v for k, v in report["config"].items())
                 and config.get("pretrain_steps", 0) + config.get("finetune_steps", 0) == report["optimizer_steps"],
                 "Final retriever tensors differ from their complete epoch report")
        HierarchicalSpectrumEncoder(d_model=config["d_model"], num_layers=config["spectrum_layers"]).load_state_dict(payload["spectrum"], strict=True)
        MolecularGraphEncoder().load_state_dict(payload["molecular"], strict=True)
    else:
        from src.pipeline.stage3_formula import FormulaTrainingConfig, FORMULA_PIPELINE_VERSION, _model
        _require(payload.get("version") == FORMULA_PIPELINE_VERSION
                 and payload.get("stage4_training_version") == "casmi26-stage4-formula-complete-epochs-v1"
                 and payload.get("stage4_config") == report.get("stage4_config")
                 and payload.get("config") == report.get("config")
                 and payload.get("config", {}).get("smoke_seconds") is None
                 and payload.get("excluded_training_folds") == proof["training_provenance"]["excluded_training_folds"]
                 and payload.get("completed_molecular_epochs") == proof["completed_molecular_epochs"]
                 and payload.get("formula_examples_manifest_sha256") == proof["old_formula_cache_binding"]["example_manifest_sha256"]
                 and payload.get("optimizer_steps") == proof["optimizer_steps"], "Final FormulaNet epoch/cache binding differs")
        _model(FormulaTrainingConfig(**payload["config"])).load_state_dict(payload["formula"], strict=True)
    return True


def _metric(value, count):
    _require(isinstance(value, dict) and value.get("molecules") == count, "Missing actual complete validation count")
    for key in ("mrr_at_25", "recall_at_1", "recall_at_25"):
        if key in value:
            _require(type(value[key]) in (int, float) and math.isfinite(value[key]) and 0 <= value[key] <= 1,
                     "Invalid actual validation metric")
    _require("mrr_at_25" in value, "Actual reciprocal rank is required")


def validate_release_evidence(evidence, *, model_proofs, catalog_sha256, embedding_sha256, ranker_manifest,
                              mass_overlay_sha256=None):
    _require(evidence.get("format") == "casmi26-stage4-release-evidence-v1"
             and evidence.get("status") == "STAGE4_FIVE_FOLD_EVALUATED"
             and evidence.get("full_five_fold_cv_completed") is True and evidence.get("synthetic") is False,
             "Real complete five-fold evaluation, not training/smoke, is required")
    _require(evidence.get("candidate_db_manifest_sha256") == catalog_sha256
             and evidence.get("embedding_manifest_sha256") == embedding_sha256, "CV used another catalogue/index release")
    for kind, field in (("retriever", "nn_checkpoint_sha256_by_fold"), ("formula", "formula_checkpoint_sha256_by_fold")):
        _require(evidence.get(field) == {str(row["fold"]): row[kind]["checkpoint_sha256"] for row in model_proofs},
                 "CV weights differ from the actual release weights")
    expanded = evidence.get("expanded_cv", {})
    _metric(expanded.get("overall"), 1250)
    _require(set(expanded.get("by_fold", {})) == set(map(str, range(5))), "All five reporting folds are required")
    for row in expanded["by_fold"].values(): _metric(row, 250)
    views = evidence.get("np_views", {})
    _require(views.get("weights") == {"NP_CLASS_1": .17, "NP_CLASS_2": .50, "NP_CLASS_3": .33}
             and views.get("weights_origin") == "user_hypothesis_not_verified_hidden_distribution",
             "The NP mixture weights must remain an explicit unverified distribution hypothesis")
    for key in ("np_class1", "np_class2", "np_class3"):
        _metric(views.get(key), 250)
        _require(set(views[key].get("by_fold", {})) == set(map(str, range(5))), "NP view lacks complete reporting folds")
        _require(sum(row.get("molecules", 0) for row in views[key]["by_fold"].values()) == 250, "NP view count mismatch")
    expected = .17 * views["np_class1"]["mrr_at_25"] + .50 * views["np_class2"]["mrr_at_25"] + .33 * views["np_class3"]["mrr_at_25"]
    _require(math.isclose(float(views.get("realistic_np_mrr_at_25", -1)), expected, abs_tol=1e-12), "NP mixture is not the declared0.17/0.50/0.33 hypothesis")
    _require(evidence.get("ranker") == {k: ranker_manifest[k] for k in ("model_sha256", "metadata_sha256", "feature_schema_sha256")}, "CV/production ranker artifact mismatch")
    mode = evidence.get("evaluation_mode")
    _require(mode == "exploratory_level2_crossfit" and evidence.get("strict_nested") is False
             and evidence.get("level2_crossfit_unbiased") is False,
             "This five-outer-fold stacking release must retain its exploratory evaluation limits")
    _require(_sha_string(evidence.get("source_evaluation_summary_sha256")), "Evaluation summary needs its actual source SHA")
    algorithm = evidence.get("feature_algorithm_config")
    from src.pipeline.stage4_features import dataset_feature_contract
    membership_policy = dataset_feature_contract()["source_membership_policy"]
    _require(isinstance(algorithm, dict) and algorithm.get("format") == "casmi26-stage4-feature-algorithm-config-v2"
             and isinstance(algorithm.get("engine_options"), dict) and isinstance(algorithm.get("stage2_config"), dict)
             and algorithm.get("virtual_np", {}).get("enabled") is True
             and algorithm.get("metfrag", {}).get("enabled") is True
             and algorithm.get("fingerprint_calibration", {}).get("pos_weight") == 20.
             and algorithm.get("source_membership_policy") == membership_policy
             and algorithm.get("catalogue_mass_overlay_policy") == PROPERTIES_OVERLAY_POLICY
             and algorithm.get("catalogue_mass_overlay_sha256") == mass_overlay_sha256
             and (mass_overlay_sha256 is None or _sha_string(mass_overlay_sha256))
             and evidence.get("feature_algorithm_config_sha256") == _algorithm_digest(algorithm),
             "CV must bind the complete shared production feature algorithm configuration")
    expected_reuse = {"query_formula": "observed_digest_once",
        "neural_scores": "query_observation_and_candidate_representation_once",
        "view_sensitive_evidence": "recomputed_under_actual_reference_mask",
        "metfrag": "unique_union_of_each_view_top80"}
    _require(algorithm.get("execution_reuse_policy") == expected_reuse
             and algorithm["virtual_np"].get("policy") == "deterministic_bounded_work_v1"
             and algorithm["virtual_np"].get("max_parent_rows") == 8
             and algorithm["virtual_np"].get("max_reaction_calls") == 64
             and algorithm["virtual_np"].get("round_robin_rules") is True,
             "Parallel CV must bind mask-safe reuse and the shared deterministic virtual work limits")
    execution_keys = {"chemistry_workers", "chemistry_parallel_backend", "chemistry_cache_root",
        "graph_cache_root", "cache_directory"}
    virtual_options = algorithm["engine_options"].get("virtual_options", {})
    _require(not execution_keys.intersection(algorithm["engine_options"])
             and isinstance(virtual_options, dict) and "max_seconds" not in virtual_options,
             "Worker capacity and wall-clock-dependent generation cannot enter the scientific algorithm")
    return evidence


def _wheel_record(path):
    path = _regular(path)
    _require(path.suffix == ".whl", "Only wheel dependency assets are allowed")
    with zipfile.ZipFile(path) as archive:
        names = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
        _require(len(names) == 1, "Wheel must contain one distribution metadata")
        metadata = BytesParser().parsebytes(archive.read(names[0]))
    name = re.sub(r"[-_.]+", "-", str(metadata["Name"])).lower()
    _require(name in REQUIRED_PINS and _version(metadata["Version"]) == _version(REQUIRED_PINS[name]),
             "Unsupported or unpinned dependency; CUDA Torch replacement is prohibited")
    pieces = path.name[:-4].split("-")
    python_tags = pieces[-3].split(".") if len(pieces) >= 5 else []
    stable_abi = pieces[-2] == "abi3" and any(re.fullmatch(r"cp3[0-9]+", tag) and int(tag[3:]) <= 13 for tag in python_tags)
    compatible_python = any(tag in {"py3", "cp313"} for tag in python_tags) or stable_abi
    _require(len(pieces) >= 5 and compatible_python and pieces[-2] in {"none", "abi3", "cp313"}
             and (pieces[-1] == "any" or ("manylinux" in pieces[-1] and "x86_64" in pieces[-1])),
             "Wheel is not Python3.13 x86_64 Linux compatible")
    return {"name": name, "version": str(metadata["Version"]), "filename": path.name,
            "sha256": file_sha256(path), "size_bytes": path.stat().st_size}


def validate_wheelhouse(directory):
    records = [_wheel_record(path) for path in sorted(Path(directory).glob("*.whl"))]
    _require(len({r["name"] for r in records}) == len(records)
             and {r["name"] for r in records} == set(REQUIRED_PINS), "Exactly the ten pinned non-Torch scientific wheels are required")
    return records


def select_dependency_wheels(root, manifest, *, module_available=None, installed_version=None):
    """Install missing science plus exact official RDKit and LightGBM, never Torch."""
    def available(name):
        try: return importlib.util.find_spec(name) is not None
        except (ImportError, ValueError): return False
    module_available = module_available or available
    def current(name):
        try: return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: return None
    installed_version = installed_version or current
    table = {r["name"]: r for r in manifest["wheels"]}
    _require(set(table) == set(REQUIRED_PINS), "Incomplete dependency plan")
    wanted = {name for name, module in MODULES.items() if not module_available(module)}
    for name in ("rdkit", "lightgbm"):
        if _version(installed_version(name)) != _version(REQUIRED_PINS[name]): wanted.add(name)
    if "polars" in wanted: wanted.add("polars-runtime-32")
    paths = []
    for name in sorted(wanted):
        record = table[name]
        path = _asset(root, record["path"])
        _require(file_sha256(path) == record["sha256"] and path.stat().st_size == record["size_bytes"], "Offline wheel checksum mismatch")
        paths.append(str(path))
    return {"wheel_paths": paths, "distributions": sorted(wanted), "torch_installation_allowed": False,
            "torch_provider": "system_cuda", "system_scientific_versions_preserved_when_available": True}


def _materialize(source, target, *, expected_sha256, verifier, small_copy_limit=16 * 1024 * 1024):
    """Use hardlinks for large assets; a cross-filesystem large copy is refused."""
    source = _regular(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        try:
            os.link(source, target)
        except OSError as error:
            if source.stat().st_size > small_copy_limit:
                raise OSError("Large release assets require same-filesystem hardlinks; no duplicate ZIP/copy is made") from error
            shutil.copyfile(source, target)
    _require(not target.is_symlink() and target.is_file(), "Invalid export asset")
    verifier.verify(target, expected_sha256, expected_bytes=source.stat().st_size)
    return {"path": target.name, "sha256": expected_sha256, "size_bytes": target.stat().st_size}


def _directory_entries(manifest, *, files_key="files"):
    """Read both actual producers without rewriting their hash-bound JSON.

    CandidateDB uses a filename->proof object; the Stage2 index actually uses
    [{name,size_bytes,sha256}, ...]. Normalize only this local traversal view.
    """
    files = manifest.get(files_key)
    if isinstance(files, dict): entries = list(files.items())
    elif isinstance(files, list):
        entries = [(row.get("name"), row) for row in files if isinstance(row, dict)]
        _require(len(entries) == len(files), "Malformed directory file proof list")
    else: entries = []
    _require(bool(entries) and all(isinstance(name, str) and name and isinstance(proof, dict) for name, proof in entries)
             and len({name for name, _ in entries}) == len(entries), "Directory manifest needs explicit unique file proofs")
    return entries


def _directory_entry(manifest, relative):
    entries = dict(_directory_entries(manifest))
    _require(relative in entries, "Directory manifest lacks a required asset")
    return entries[relative]


def _collect_directory(source, prefix, *, manifest_name="manifest.json", files_key="files"):
    source = Path(source)
    manifest = _json(_regular(source / manifest_name))
    result = [(source / manifest_name, f"{prefix}/{manifest_name}", file_sha256(source / manifest_name))]
    for relative, record in _directory_entries(manifest, files_key=files_key):
        _require(_sha_string(record.get("sha256")), "Directory asset hash is missing")
        path = _asset(source, relative)
        expected_bytes = record.get("size_bytes", record.get("bytes"))
        _require(type(expected_bytes) is int and expected_bytes == path.stat().st_size, "Directory asset size mismatch")
        result.append((path, f"{prefix}/{relative}", record["sha256"]))
    return manifest, result


def validate_embedding_manifest(embedded, catalog, models):
    shape = embedded.get("shape")
    _require(shape is None or isinstance(shape, list) and len(shape) == 2,
             "Embedding shape must be an explicit two-dimensional array")
    dimension = embedded.get("dimension", shape[-1] if shape else None)
    _require(embedded.get("format") == "casmi26-stage4-fold-catalogue-v1"
             and embedded.get("purpose") == "fold_bound_cv_and_deployment" and embedded.get("cv_use_allowed") is True
             and embedded.get("latent_vectors_averaged") is False
             and embedded.get("rows") == catalog["rows"] and dimension == 256
             and embedded.get("shape", [catalog["rows"], dimension]) == [catalog["rows"], 256]
             and embedded.get("row_keys_sha256") == catalog["files"]["keys.npy"]["sha256"],
             "Only independent source-bound Stage4 FP16 fold indices can be released")
    rows = embedded.get("folds", [])
    _require(len(rows) == 5 and {r.get("fold") for r in rows} == set(range(5)), "Five distinct fold indices are required")
    for row in rows:
        fold = row["fold"]
        proof = models[fold]["retriever"]
        _require(row.get("checkpoint_sha256") == proof["checkpoint_sha256"]
                 and row.get("normalized") is True
                 and row.get("training_provenance", {}).get("excluded_training_folds") == [fold],
                 "Index weight/excluded-fold binding mismatch")
    return rows


def validate_embedding_producer(producer, embedded, models, *, project_root):
    """Retain the exact source/model receipt behind the final index digest.

    Shard data may already have been verified and pruned by the producer. This
    gate requires only its immutable receipt and the final arrays, not redundant
    shards or private model-spec paths. A training receipt is not a CV result.
    """
    _require(isinstance(producer, dict) and producer.get("format") == embedded.get("format")
             and embedded.get("binding_sha256") == _algorithm_digest(producer)
             and embedded.get("complete") is True and embedded.get("actual_cuda") is True
             and embedded.get("formal_five_fold_models_verified") is True
             and embedded.get("new_weights_encoded") is True
             and embedded.get("old_learned_vectors_reused") is False,
             "Completed new CUDA fold indices need their exact immutable producer receipt")
    for name in ("candidate_db_cv_manifest_sha256", "row_keys_sha256", "rows", "precision", "mechanical_graph"):
        _require(producer.get(name) == embedded.get(name), "Producer/final index binding differs: " + name)
    _require(producer.get("mechanical_fingerprints_sha256") == embedded["mechanical_fingerprints"]["sha256"]
             and _sha_string(producer.get("fold_models_manifest_sha256")),
             "Producer mechanical bytes/fold-model input binding is missing")
    source = _asset(project_root, "src/retrieval/stage4_embeddings.py")
    text = source.read_text()
    functions = [node for node in ast.parse(text).body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and node.name == "catalogue_graph_record"]
    _require(len(functions) == 1, "Producer numeric graph implementation is ambiguous")
    node = functions[0]
    function_text = "".join(text.splitlines(keepends=True)[node.lineno - 1:node.end_lineno])
    _require(producer.get("implementation_sha256") == file_sha256(source)
             and producer.get("new_numeric_graph_source_sha256") == hashlib.sha256(function_text.encode()).hexdigest(),
             "Producer source snapshot differs from the actual encoder/numeric graph")
    from src.data.stage3_graph_cache import source_bindings
    _require(producer.get("mechanical_graph") == source_bindings(), "Mechanical graph implementation changed after encoding")
    rows = producer.get("folds", [])
    _require(len(rows) == 5 and {row.get("fold") for row in rows} == set(range(5)), "Producer lacks five formal model records")
    final_by_fold = {row["fold"]: row for row in embedded["folds"]}
    for row in rows:
        fold, proof = row["fold"], models[row["fold"]]["retriever"]
        _require(row.get("checkpoint_sha256") == proof["checkpoint_sha256"]
                 and row.get("training_audit_sha256") == proof["training_provenance"]["training_audit_sha256"]
                 and row.get("training_report_sha256") == proof["source_report_sha256"]
                 and all(row.get("training_provenance", {}).get(k) == proof["training_provenance"][k]
                         for k in (*BINDING_KEYS, "excluded_training_folds"))
                 and all(final_by_fold[fold].get(k) == v for k, v in row.items()),
                 "Producer model/report/final-array fold binding mismatch")
    return {"source_sha256": producer["implementation_sha256"], "binding_sha256": embedded["binding_sha256"],
            "producer_receipt_verified": True, "redundant_shard_data_required": False}


def _validate_ranker(directory):
    from src.reranker.lgbm_ranker import load_ranker
    from src.pipeline.stage4_features import dataset_feature_contract
    ranker = load_ranker(directory)
    metadata = ranker.metadata
    training = metadata.get("training", {})
    _require(metadata.get("evaluation_mode") == "production_oof"
             and training.get("training_folds") == list(range(5))
             and training.get("training_queries") == 1250 and training.get("molecular_groups") == 1250
             and training.get("truth_candidate_injection") is False
             and training.get("feature_contract") == dataset_feature_contract()
             and metadata.get("boosting_rounds_completed") == ranker.booster.current_iteration()
             and ranker.booster.current_iteration() > 0, "Production text ranker needs real complete five-fold OOF training")
    return _json(Path(directory) / "manifest.json")


def _membership_input_bindings(spec):
    """Pin actual public structure metadata/cache without exporting either."""
    _require(all(spec.get(k) for k in ("metadata", "identity_cache", "identity_cache_manifest_sha256"))
             and _sha_string(spec["identity_cache_manifest_sha256"]),
             "Production training membership requires actual metadata and a pinned identity cache")
    metadata = _regular(spec["metadata"])
    directory = Path(spec["identity_cache"])
    manifest_path, records_path = _regular(directory / "manifest.json"), _regular(directory / "identities.parquet")
    manifest_sha = file_sha256(manifest_path)
    _require(manifest_sha == spec["identity_cache_manifest_sha256"], "Public identity-cache manifest pin differs")
    manifest, metadata_sha, records_sha = _json(manifest_path), file_sha256(metadata), file_sha256(records_path)
    _require(manifest.get("metadata_sha256") == metadata_sha and manifest.get("identities_sha256") == records_sha,
             "Public membership metadata/cache records differ from their actual source bytes")
    return {"membership_metadata_sha256": metadata_sha, "membership_identity_cache_manifest_sha256": manifest_sha,
            "membership_identity_records_sha256": records_sha}


def _membership_training_sources(model_rows, proofs):
    result = []
    for row in sorted(model_rows, key=lambda r: r["fold"]):
        checkpoint = _regular(row["retriever"])
        audit_path = _regular(row.get("retriever_audit", checkpoint.parent / "fold_training_audit.json"))
        index_path = row.get("train_indices", _json(audit_path).get("training_indices_path"))
        _require(index_path is not None, "Actual NN training membership needs the original explicit training-index path")
        result.append({"fold": row["fold"], "report": str(_regular(row["retriever_report"]).resolve()),
            "audit": str(audit_path.resolve()), "train_indices": str(_regular(index_path).resolve()),
            "checkpoint_sha256": proofs[row["fold"]]["retriever"]["checkpoint_sha256"]})
    return result


def _validate_membership_sources(manifest, provenance, *, stage2_manifest_sha256, reference_metadata_sha256):
    rows = manifest.get("nn_training_sources", [])
    _require(len(rows) == 5 and {row.get("fold") for row in rows} == set(range(5)),
             "Production membership needs the actual five audited NN sources")
    expected = {row["fold"]: row["retriever"] for row in provenance["folds"]}
    for row in rows:
        proof = expected[row["fold"]]
        _require(row.get("checkpoint_sha256") == proof["checkpoint_sha256"]
                 and row.get("training_report_sha256") == proof["source_report_sha256"]
                 and row.get("training_audit_sha256") == proof["training_provenance"]["training_audit_sha256"]
                 and row.get("train_indices_sha256") == proof["training_provenance"]["train_indices_sha256"]
                 and row.get("actual_pool_digest_recomputed") is True
                 and row.get("molecule_pool_sha256") == proof.get("molecule_pool_sha256")
                 and _sha_string(row.get("molecule_pool_sha256"))
                 and type(row.get("training_molecules")) is int and row["training_molecules"] > 0
                 and type(row.get("training_spectra")) is int and row["training_spectra"] > 0,
                 "Production membership keys are bound to another NN pool/report/audit/rowset")
        if "training_pool_verification" in proof:
            pool = proof["training_pool_verification"]
            _require(row["training_molecules"] == pool.get("provided_molecules")
                     and row["training_spectra"] == pool.get("audited_spectra"),
                     "Production membership counts differ from the completed NN pool")
    _require(manifest.get("reference_index_manifest_sha256") == stage2_manifest_sha256
             and manifest.get("reference_metadata_sha256") == reference_metadata_sha256,
             "Production membership references differ from the actual full reference index")


def _export_membership_assets(spec, root, proofs, sources, stage2_manifest, input_bindings, *, verifier=None, stage2_index=None):
    from src.pipeline.stage4_evaluation import (export_public_training_membership, PUBLIC_MEMBERSHIP_FORMAT,
        TRAIN_MEMBERSHIP_POLICY)
    expected_metadata = input_bindings["membership_metadata_sha256"]
    _require({proofs[f][kind]["training_provenance"]["metadata_sha256"] for f in range(5)
              for kind in ("retriever", "formula")} == {expected_metadata},
             "Production training membership and the five NN/CF pairs use different public metadata")
    _require(stage2_manifest.get("inputs", {}).get("clean_meta", {}).get("sha256") == expected_metadata,
             "Full Stage2 references are not bound to the same public training metadata")
    directory = root / "public_train_membership"
    manifest = export_public_training_membership(spec["metadata"], spec["identity_cache"], directory,
        expected_identity_cache_manifest_sha256=spec["identity_cache_manifest_sha256"],
        nn_training_sources=sources, stage2_index=stage2_index or spec["stage2_index"], verifier=verifier)
    _require(manifest.get("format") == PUBLIC_MEMBERSHIP_FORMAT and manifest.get("policy") == TRAIN_MEMBERSHIP_POLICY
             and manifest.get("metadata_sha256") == expected_metadata
             and manifest.get("identity_cache_manifest_sha256") == input_bindings["membership_identity_cache_manifest_sha256"]
             and manifest.get("identity_records_sha256") == input_bindings["membership_identity_records_sha256"]
             and manifest.get("contains_all_public_reference_rows") is True and manifest.get("query_labels_used") is False
             and type(manifest.get("key_count")) is int and manifest["key_count"] > 0,
             "Public training membership export lacks the exact source/context proof")
    _validate_membership_sources(manifest, {"folds": list(proofs.values())},
        stage2_manifest_sha256=file_sha256(Path(spec["stage2_index"]) / "manifest.json"),
        reference_metadata_sha256=_directory_entry(stage2_manifest, "metadata.parquet")["sha256"])
    manifest_path, keys_path = _regular(directory / "manifest.json"), _regular(directory / "keys.npy")
    _require(_json(manifest_path) == manifest and keys_path.stat().st_size == manifest.get("keys_size_bytes")
             and file_sha256(keys_path) == manifest.get("keys_sha256"), "Public training membership output bytes differ")
    layout = {"root": "public_train_membership", "manifest_sha256": file_sha256(manifest_path),
        **{name: manifest[name] for name in ("keys_sha256", "metadata_sha256", "identity_cache_manifest_sha256", "identity_records_sha256", "key_count")}}
    files = [(manifest_path, "public_train_membership/manifest.json", layout["manifest_sha256"], "training_membership"),
        (keys_path, "public_train_membership/keys.npy", manifest["keys_sha256"], "training_membership")]
    return layout, files


def _load_membership_context(root, layout, provenance, library_manifest, *, reference_rows, verifier):
    from src.pipeline.stage4_evaluation import load_public_training_membership
    description = layout.get("public_train_membership")
    _require(isinstance(description, dict), "Source-bound actual training membership is required for production")
    expected_metadata = description.get("metadata_sha256")
    _require(_sha_string(expected_metadata) and _sha_string(description.get("manifest_sha256"))
             and _sha_string(description.get("keys_sha256"))
             and {r[kind]["training_provenance"]["metadata_sha256"] for r in provenance["folds"]
                 for kind in ("retriever", "formula")} == {expected_metadata}
             and library_manifest.get("inputs", {}).get("clean_meta", {}).get("sha256") == expected_metadata,
             "Production membership, five NN/CF pairs and full reference index need the same metadata source")
    directory = _asset(root, description["root"], must_exist=False)
    manifest, _ = verifier.manifest(_asset(directory, "manifest.json"), description["manifest_sha256"])
    _require(all(manifest.get(k) == description.get(k) for k in
        ("metadata_sha256", "keys_sha256", "identity_cache_manifest_sha256", "identity_records_sha256", "key_count")),
        "Production membership descriptor does not match its actual asset manifest")
    _, index_sha = verifier.manifest(_asset(root, layout["stage2_index"] + "/manifest.json"))
    _validate_membership_sources(manifest, provenance, stage2_manifest_sha256=index_sha,
        reference_metadata_sha256=_directory_entry(library_manifest, "metadata.parquet")["sha256"])
    return load_public_training_membership(directory, reference_rows=reference_rows,
        expected_metadata_sha256=expected_metadata, expected_keys_sha256=description["keys_sha256"],
        expected_manifest_sha256=description["manifest_sha256"], verifier=verifier)


def build_stage4_bundle(spec, output, *, project_root):
    """Build loose immutable assets, publishing the manifest only after all gates.

    Required spec: catalog, fold_embeddings, stage2_index, models (five dicts with
    fold/retriever/retriever_report/formula/formula_report), ranker,
    release_evidence, wheelhouse, metadata, identity_cache and its pinned
    identity_cache_manifest_sha256. Optional audits default beside each model;
    each model row may specify its original train_indices path explicitly.
    Old formula example databases, raw query inputs and optimizers stay private.
    """
    from src.retrieval.stage4_catalog import OnceSHA256Verifier
    root, project = Path(output).resolve(), Path(project_root).resolve()
    verifier = OnceSHA256Verifier()
    _require(isinstance(spec, dict) and spec.get("smoke") is not True, "Formal export spec required")
    input_bindings = {}
    input_bindings.update(_membership_input_bindings(spec))
    for key in ("release_evidence", "ppm_model"):
        if not spec.get(key): continue
        input_bindings[key] = file_sha256(_regular(spec[key]))
    if isinstance(spec.get("stage2_config"), str):
        input_bindings["stage2_config"] = file_sha256(_regular(spec["stage2_config"]))
    for key, name in (("catalog", "manifest.json"), ("fold_embeddings", "fold_embeddings_manifest.json"),
                      ("stage2_index", "manifest.json"), ("ranker", "manifest.json")):
        input_bindings[key] = file_sha256(_regular(Path(spec[key]) / name))
    input_bindings["embedding_producer"] = file_sha256(_regular(Path(spec["fold_embeddings"]) / "producer_manifest.json"))
    for row in spec.get("models", []):
        for kind in ("retriever", "formula"):
            input_bindings[f"fold{row['fold']}:{kind}:report"] = file_sha256(_regular(row[kind + "_report"]))
            input_bindings[f"fold{row['fold']}:{kind}:checkpoint"] = file_sha256(_regular(row[kind]))
            audit_name = "fold_training_audit.json" if kind == "retriever" else "formula_training_audit.json"
            input_bindings[f"fold{row['fold']}:{kind}:audit"] = file_sha256(_regular(
                row.get(kind + "_audit", Path(row[kind]).parent / audit_name)))
            if kind == "retriever":
                audit_path = row.get(kind + "_audit", Path(row[kind]).parent / audit_name)
                train_path = row.get("train_indices", _json(audit_path).get("training_indices_path"))
                _require(train_path is not None, "Actual NN membership requires its original training-index path")
                input_bindings[f"fold{row['fold']}:nn_membership_train_indices"] = file_sha256(_regular(train_path))
    overlay_path, overlay_sha = _overlay_spec(spec)
    base_catalog_header = _json(_regular(Path(spec["catalog"]) / "manifest.json"))
    base_embedding_header = _json(_regular(Path(spec["fold_embeddings"]) / "fold_embeddings_manifest.json"))
    overlay_description, overlay_assets = collect_catalogue_properties_overlay(overlay_path, overlay_sha,
        catalog_sha256=input_bindings["catalog"], embedding_sha256=input_bindings["fold_embeddings"],
        candidate_count=base_catalog_header.get("rows"),
        checkpoint_sha256_by_fold={row["fold"]: input_bindings[f"fold{row['fold']}:retriever:checkpoint"]
            for row in spec.get("models", [])},
        mechanical_fingerprints_sha256=base_embedding_header.get("mechanical_fingerprints", {}).get("sha256"))
    for _, relative, digest, _ in overlay_assets:
        input_bindings["canonical_properties_overlay:" + relative] = digest
    for name in _source_allowlist(project):
        data = _regular(project / name).read_bytes()
        if name.endswith(".py"): compile(data, name, "exec")
        input_bindings["source:" + name] = hashlib.sha256(data).hexdigest()
    spec_sha = hashlib.sha256(_json_bytes({"spec": spec, "current_small_input_bindings": input_bindings})).hexdigest()
    if (root / MANIFEST_NAME).exists():
        previous = _json(root / MANIFEST_NAME)
        _require(previous.get("build_spec_sha256") == spec_sha, "Existing release belongs to a different spec")
        return verify_bundle(root, expected_manifest_sha256=file_sha256(root / MANIFEST_NAME), verifier=verifier)
    root.mkdir(parents=True, exist_ok=True)
    model_rows = spec.get("models", [])
    _require(len(model_rows) == 5 and {r.get("fold") for r in model_rows} == set(range(5)), "Five model pairs are required")
    proofs, source_assets = {}, []
    for row in sorted(model_rows, key=lambda r: r["fold"]):
        fold, pair = row["fold"], {"fold": row["fold"]}
        for kind in ("retriever", "formula"):
            checkpoint = _regular(row[kind])
            report_path = _regular(row[kind + "_report"])
            audit_name = "fold_training_audit.json" if kind == "retriever" else "formula_training_audit.json"
            audit_path = _regular(row.get(kind + "_audit", checkpoint.parent / audit_name))
            report = _json(report_path)
            checkpoint_sha = input_bindings[f"fold{fold}:{kind}:checkpoint"]
            audit_sha = input_bindings[f"fold{fold}:{kind}:audit"]
            fn = validate_retriever_report if kind == "retriever" else validate_formula_report
            proof = fn(report, fold=fold, checkpoint_sha256=checkpoint_sha, audit_sha256=audit_sha)
            audit = _json(audit_path)
            _require(audit.get("excluded_training_folds") == [fold]
                     and audit.get("metadata_sha256") == proof["training_provenance"]["metadata_sha256"]
                     and audit.get("train_indices_sha256") == proof["training_provenance"]["train_indices_sha256"]
                     and all(audit.get(k) == 0 for k in ("official_identity_overlap", "legacy_identity_overlap", "exact_spectrum_overlap")),
                     "Adjacent training audit does not prove the actual held-out boundary")
            if kind == "retriever":
                _require(audit.get("train_molecules") == report.get("training_molecules")
                         and audit.get("train_spectra") == report["training_pool_verification"]["audited_spectra"],
                         "Retriever coverage does not match the adjacent full-fold audit")
            _validate_checkpoint(checkpoint, report, kind, proof)
            if kind == "retriever":
                for name, digest in proof["implementation_binding"].items():
                    _require(file_sha256(_asset(project, name)) == digest, "Retriever implementation changed after training")
            proof["source_report_sha256"] = file_sha256(report_path)
            proof["path"] = f"models/fold_{fold}/{kind}.pt"
            source_assets.append((checkpoint, proof["path"], checkpoint_sha, "model"))
            pair[kind] = proof
        for name in ("train_indices_sha256", "metadata_sha256", "raw_train_sha256", "observed_cache_manifest_sha256"):
            _require(pair["retriever"]["training_provenance"][name] == pair["formula"]["training_provenance"][name],
                     "NN/FormulaNet were not supervised on the same audited fold")
        proofs[fold] = pair
    catalog, listed = _collect_directory(spec["catalog"], "catalog")
    _require(catalog.get("format_version") == 1 and type(catalog.get("rows")) is int and catalog["rows"] > 0,
             "A completed eligible catalogue is required")
    source_assets.extend((a, p, h, "catalog") for a, p, h in listed)
    catalog_sha = file_sha256(Path(spec["catalog"]) / "manifest.json")
    _require(catalog_sha == input_bindings["catalog"] and catalog["rows"] == overlay_description["candidate_count"],
             "Base catalogue changed after the canonical properties overlay was verified")
    overlay_prefix = PurePosixPath("catalog_properties_overlay")
    wrapper_relative = (overlay_prefix / "runtime_properties_overlay.json").as_posix()
    for source, relative, digest, role in overlay_assets:
        exported = wrapper_relative if Path(source) == overlay_path else (overlay_prefix / relative).as_posix()
        source_assets.append((source, exported, digest, role))
    overlay_description = {**overlay_description, "path": wrapper_relative}
    embedding_root = Path(spec["fold_embeddings"])
    embedded_path = _regular(embedding_root / "fold_embeddings_manifest.json")
    embedded, embedded_sha = _json(embedded_path), file_sha256(embedded_path)
    _require(embedded.get("candidate_db_cv_manifest_sha256") == catalog_sha, "Indices refer to another candidate table")
    entries = validate_embedding_manifest(embedded, catalog, proofs)
    producer_path = _regular(embedding_root / "producer_manifest.json")
    validate_embedding_producer(_json(producer_path), embedded, proofs, project_root=project)
    source_assets.append((producer_path, "fold_embeddings/producer_manifest.json", file_sha256(producer_path), "proof"))
    source_assets.append((embedded_path, "fold_embeddings/fold_embeddings_manifest.json", embedded_sha, "index"))
    for entry in [*entries, embedded["mechanical_fingerprints"]]:
        path = _asset(embedding_root, entry["path"])
        _require(entry.get("size_bytes") == path.stat().st_size and _sha_string(entry.get("sha256")), "Index file proof is missing")
        source_assets.append((path, "fold_embeddings/" + entry["path"], entry["sha256"], "index"))
    stage2_manifest, index_assets = _collect_directory(spec["stage2_index"], "stage2_index")
    source_assets.extend((a, p, h, "reference_library") for a, p, h in index_assets)
    # The membership producer reads actual indexed reference rows. Materialize
    # these two assets first and share live SHA proofs with it, so the large
    # reference metadata is not hashed once via source and again via hardlink.
    for source, relative, digest in index_assets:
        if relative in {"stage2_index/manifest.json", "stage2_index/metadata.parquet"}:
            _materialize(source, _asset(root, relative, must_exist=False), expected_sha256=digest, verifier=verifier)
    membership_layout, membership_files = _export_membership_assets(spec, root, proofs,
        _membership_training_sources(model_rows, proofs), stage2_manifest, input_bindings,
        verifier=verifier, stage2_index=root / "stage2_index")
    source_assets.extend(membership_files)
    ranker_root = Path(spec["ranker"])
    ranker_manifest = _validate_ranker(ranker_root)
    for name in ("model.txt", "metadata.json", "manifest.json"):
        path = _regular(ranker_root / name)
        source_assets.append((path, "ranker/" + name, file_sha256(path), "ranker"))
    evaluation_path = _regular(spec["release_evidence"])
    evaluation = validate_release_evidence(_json(evaluation_path), model_proofs=list(proofs.values()),
        catalog_sha256=catalog_sha, embedding_sha256=embedded_sha, ranker_manifest=ranker_manifest,
        mass_overlay_sha256=overlay_sha)
    source_assets.append((evaluation_path, "release_evidence.json", file_sha256(evaluation_path), "proof"))
    wheels = validate_wheelhouse(spec["wheelhouse"])
    for wheel in wheels:
        path = Path(spec["wheelhouse"]) / wheel["filename"]
        wheel["path"] = "wheels/" + wheel["filename"]
        source_assets.append((path, wheel["path"], wheel["sha256"], "wheel"))
    for name in _source_allowlist(project):
        source_assets.append((project / name, name, file_sha256(project / name), "source"))
    ppm = None
    if spec.get("ppm_model"):
        from src.reranker.metfrag_shield import AsymmetricPPMModel
        path = _regular(spec["ppm_model"])
        raw_ppm = _json(path)
        model = AsymmetricPPMModel.from_report(raw_ppm,
            expected_training_manifest_sha256=raw_ppm.get("training_manifest_sha256"))
        _require(model.purpose == "production_all_clean" and not model.excluded_folds,
                 "The production-only auxiliary PPM model cannot be a mismatched reporting-fold model")
        ppm = {"path": "ppm_model.json", "training_manifest_sha256": model.training_manifest_sha256,
               "molecules": model.molecules, "purpose": model.purpose}
        source_assets.append((path, "ppm_model.json", file_sha256(path), "auxiliary_model"))
    _require(spec.get("execution_source_archive_sha256") is None or _sha_string(spec["execution_source_archive_sha256"]),
             "Execution source archive binding must be an actual SHA-256")
    _require(not spec.get("require_ppm_model") or ppm is not None, "Requested PPM calibration has not actually been fitted")
    algorithm = evaluation["feature_algorithm_config"]
    options = dict(spec.get("runtime_options", algorithm["engine_options"]))
    _require(options == algorithm["engine_options"], "Production runtime options differ from the actual CV feature algorithm")
    _require(all(options.get(k, True) is True for k in ("enable_analog", "enable_network", "enable_virtual_np", "enable_metfrag")),
             "Stage4 production modules cannot be silently disabled")
    stage2_config = spec.get("stage2_config", algorithm["stage2_config"])
    if isinstance(stage2_config, str):
        stage2_config = _json(_regular(stage2_config))
    if isinstance(stage2_config, dict):
        stage2_config = stage2_config.get("pipeline_config", stage2_config)
    _require(stage2_config is None or isinstance(stage2_config, dict), "Stage2 configuration must be an observed-only config object")
    from src.pipeline.stage2 import configuration
    stage2_config = configuration(stage2_config)
    _require(stage2_config == algorithm["stage2_config"], "Production Stage2 parameters differ from the actual CV feature algorithm")
    execution_options = chemistry_execution_options(spec.get("execution_options"))
    _require(execution_options["chemistry_workers"] == DEFAULT_CHEMISTRY_WORKERS,
             "The exported Kaggle execution policy must default to four CPU chemistry workers")
    config = {"max_runtime_seconds": 9 * 3600 - 60, "performance_target_seconds": 25 * 60,
        "query_batch_size": int(options.get("query_batch_size", 32)), "candidate_batch_size": int(options.get("candidate_batch_size", 4096)),
        "formula_batch_size": int(options.get("formula_batch_size", 16)), "formula_workers": int(options.get("formula_workers", 0)),
        "stage2_config": stage2_config, "options": options,
        "candidate_catalog": {"mass_overlay": wrapper_relative, "mass_overlay_sha256": overlay_sha},
        "execution_options": execution_options, "chemistry_execution_format": CHEMISTRY_EXECUTION_FORMAT,
        "expected_rehearsal_molecules": 400, "hidden_test_count_is_dynamic": True}
    _require(spec.get("predictor_entrypoint", PREDICTOR_ENTRYPOINT) == PREDICTOR_ENTRYPOINT,
             "Only the shared evaluated Stage4 predictor can be exported")
    config_path = root / "runtime_config.json"
    _atomic_json(config_path, config)
    source_assets.append((config_path, "runtime_config.json", file_sha256(config_path), "config"))
    provenance = {"folds": list(proofs.values()), "model_scope": MODEL_SCOPE,
        "nn_cf_training_source_sha_claim": "NN implementation binding checked; CF cache/data/payload bound; no unsupported optimizer-source assertion",
        "execution_source_archive_sha256": spec.get("execution_source_archive_sha256"), "ppm_model": ppm}
    _atomic_json(root / "model_provenance.json", provenance)
    source_assets.append((root / "model_provenance.json", "model_provenance.json", file_sha256(root / "model_provenance.json"), "proof"))
    from src.pipeline.stage4_features import dataset_feature_contract
    contract = dataset_feature_contract()
    _atomic_json(root / "feature_contract.json", contract)
    source_assets.append((root / "feature_contract.json", "feature_contract.json", file_sha256(root / "feature_contract.json"), "config"))
    files = []
    _require(len({p for _, p, _, _ in source_assets}) == len(source_assets), "Duplicate release paths")
    for source, relative, digest, role in source_assets:
        _require(not any(text in relative.lower() for text in PRIVATE_ASSETS), "Private training/cache/label artifacts cannot enter the inference package")
        target = _asset(root, relative, must_exist=False)
        if Path(source).resolve() == target.resolve():
            verifier.verify(target, digest, expected_bytes=target.stat().st_size)
        else:
            _materialize(source, target, expected_sha256=digest, verifier=verifier)
        files.append({"path": relative, "sha256": digest, "size_bytes": target.stat().st_size, "role": role})
    manifest = {"format": FORMAT, "manifest_version": 2, "python_target": PYTHON_TARGET,
        "rdkit_runtime": EXPECTED_RDKIT_VERSION, "torch_provider": "system_cuda", "cuda_required": True,
        "model_scope": MODEL_SCOPE, "formal_training_and_cv_verified": True, "build_spec_sha256": spec_sha,
        "candidate_rows": catalog["rows"], "catalog_manifest_sha256": catalog_sha,
        "embedding_manifest_sha256": embedded_sha, "predictor_entrypoint": PREDICTOR_ENTRYPOINT,
        "catalogue_mass_overlay_policy": PROPERTIES_OVERLAY_POLICY,
        "catalogue_mass_overlay_sha256": overlay_sha,
        "catalogue_properties_overlay_sha256": overlay_description["properties_sha256"],
        "layout": {"catalog": "catalog", "fold_embeddings": "fold_embeddings", "stage2_index": "stage2_index",
            "ranker": "ranker", "model_provenance": "model_provenance.json", "runtime_config": "runtime_config.json",
            "feature_contract": "feature_contract.json", "release_evidence": "release_evidence.json", "ppm_model": ppm},
        "wheels": wheels, "files": sorted(files, key=lambda r: r["path"]), "feature_schema_sha256": contract["schema_sha256"],
        "feature_schema_version": contract["schema_version"],
        "source_membership_policy_sha256": contract["source_membership_policy_sha256"],
        "large_asset_policy": "loose_hardlinks_read_only_mmap_no_zip_no_tmp_copy",
        "ranker_serialization": "LightGBM text, not pickle", "torch_checkpoint_load_weights_only": True,
        "public_commit_shortcut_allowed": False, "fallback_predictions_allowed": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat()}
    manifest["layout"]["public_train_membership"] = membership_layout
    manifest["layout"]["mass_overlay"] = overlay_description
    # Validate actual mmap headers and row/weight bindings with the SAME live
    # verifier: big files verified during materialization are not re-hashed.
    # The completion manifest is published only after this header validation.
    from src.retrieval.stage4_catalog import Stage4Catalog
    validated_catalog = Stage4Catalog(root / "catalog", root / "fold_embeddings",
        {f: proofs[f]["retriever"]["checkpoint_sha256"] for f in range(5)},
        verifier=verifier, usage="test_deployment_only", expected_catalog_manifest_sha256=catalog_sha,
        expected_embedding_manifest_sha256=embedded_sha,
        mass_overlay=_asset(root, wrapper_relative), mass_overlay_sha256=overlay_sha)
    _require(len(validated_catalog) == catalog["rows"], "Actual mmap catalogue row count mismatch")
    _atomic_json(root / MANIFEST_NAME, manifest)
    result = verify_bundle(root, expected_manifest_sha256=file_sha256(root / MANIFEST_NAME), verifier=verifier)
    result["integrity"] = verifier.report()
    _atomic_json(root / "stage4_bundle_identity.json", {"manifest_sha256": result["manifest_sha256"],
        "format": FORMAT, "candidate_rows": catalog["rows"], "files": len(files), "archive_created": False})
    return result


def verify_bundle(root, *, expected_manifest_sha256, verifier):
    """Verify the entire release in this process; consumers reuse this verifier."""
    _require(_sha_string(expected_manifest_sha256), "The caller must bind the exact bundle manifest SHA")
    root = Path(root).resolve()
    manifest_path = _asset(root, MANIFEST_NAME)
    manifest, actual = verifier.manifest(manifest_path, expected_manifest_sha256)
    from src.pipeline.stage4_features import dataset_feature_contract
    contract = dataset_feature_contract()
    _require(manifest.get("format") == FORMAT and manifest.get("python_target") == PYTHON_TARGET
             and manifest.get("rdkit_runtime") == EXPECTED_RDKIT_VERSION and manifest.get("torch_provider") == "system_cuda"
             and manifest.get("model_scope") == MODEL_SCOPE and manifest.get("formal_training_and_cv_verified") is True
             and manifest.get("public_commit_shortcut_allowed") is False and manifest.get("fallback_predictions_allowed") is False,
             "Unsupported, incomplete, CPU or partial-query Stage4 release")
    _require(type(manifest.get("manifest_version")) is int and manifest["manifest_version"] == 2
             and manifest.get("feature_schema_version") == contract["schema_version"]
             and manifest.get("feature_schema_sha256") == contract["schema_sha256"]
             and manifest.get("source_membership_policy_sha256") == contract["source_membership_policy_sha256"],
             "Old or unbound source-membership feature artifacts cannot be used for deployment")
    files = manifest.get("files", [])
    _require(files and len({r.get("path") for r in files}) == len(files), "Release files must be explicit and unique")
    for row in files:
        path = _asset(root, row["path"])
        _require(type(row.get("size_bytes")) is int and row["size_bytes"] >= 0 and _sha_string(row.get("sha256")), "Incomplete asset hash/size proof")
        verifier.verify(path, row["sha256"], expected_bytes=row["size_bytes"])
    overlay = verify_catalogue_properties_overlay(root, manifest)
    return {"verified": True, "format": FORMAT, "manifest_sha256": actual, "model_scope": MODEL_SCOPE,
        "candidate_rows": manifest["candidate_rows"], "asset_files": len(files), "verification_asset_bytes_copied": 0,
        "same_process_verifier_required": True, "integrity": verifier.report(),
        "catalogue_mass_overlay_sha256": overlay["sha256"],
        "catalogue_properties_overlay_sha256": overlay["properties_sha256"],
        "catalogue_mass_overlay_policy": overlay["policy"],
        "catalogue_fingerprint_policy": overlay["fingerprint_policy"],
        "corrected_catalogue_rows": overlay["corrected_rows"],
        "base_catalogue_and_vectors_rewritten": False}


def verify_small_assets_stdlib(root, *, expected_manifest_sha256):
    """Verify code and wheels before science imports, including direct CLI use.

    This is deliberately separate from the full live-verifier pass. Small
    manifests/source/wheels may be read again; catalogue and index bytes are
    never read by this bootstrap helper.
    """
    _require(_sha_string(expected_manifest_sha256), "An exact formal manifest SHA is required")
    root = Path(root).resolve()
    path = _asset(root, MANIFEST_NAME)
    _require(file_sha256(path) == expected_manifest_sha256, "Bootstrap manifest SHA mismatch")
    manifest = _json(path)
    _require(manifest.get("format") == FORMAT and manifest.get("formal_training_and_cv_verified") is True
             and type(manifest.get("manifest_version")) is int and manifest["manifest_version"] == 2
             and manifest.get("feature_schema_version") == "casmi26-stage4-continuous-ranker-v2",
             "A formal Stage4 release is required before importing source")
    seen, verified = set(), []
    for row in manifest.get("files", []):
        _require(row.get("path") not in seen, "Repeated bootstrap asset path")
        seen.add(row.get("path"))
        if row.get("role") not in {"source", "wheel", "config", "proof", "ranker", "auxiliary_model", "training_membership"}: continue
        asset = _asset(root, row["path"])
        _require(_sha_string(row.get("sha256")) and type(row.get("size_bytes")) is int
                 and asset.stat().st_size == row["size_bytes"] and file_sha256(asset) == row["sha256"],
                 "Bootstrap source/wheel/small asset integrity failure")
        verified.append(row["path"])
    _require("src/inference/stage4_bundle.py" in verified, "Bootstrap entry source is not bound")
    overlay = verify_catalogue_properties_overlay(root, manifest)
    return {"verified_small_assets": len(verified), "large_asset_sha_reads": 0,
            "catalogue_mass_overlay_sha256": overlay["sha256"],
            "catalogue_properties_overlay_sha256": overlay["properties_sha256"]}


def _system_cuda_snapshot(dependency_root):
    """Anchor original Torch, activate verified science, then import Torch.

    Torch imports NumPy itself. Appending dependencies until after Torch import
    can permanently cache system NumPy while metadata resolves an override.
    Never reload a cached scientific module across that binary boundary: reject
    a preloaded wrong provider and require the advertised fresh worker instead.
    """
    target = Path(dependency_root).resolve()
    spec = importlib.util.find_spec("torch")
    _require(spec is not None and spec.origin, "System CUDA Torch is required")
    original = str(Path(spec.origin).resolve())
    _require(not Path(original).is_relative_to(target)
             and importlib.machinery.PathFinder.find_spec("torch", [str(target)]) is None,
             "Offline dependencies must never shadow system CUDA Torch")
    origins, overrides = {}, {}
    for name in [*MODULES.values(), "torch"]:
        spec = importlib.util.find_spec(name)
        origins[name] = str(Path(spec.origin).resolve()) if spec is not None and spec.origin else None
        if name == "torch": continue
        selected = importlib.machinery.PathFinder.find_spec(name, [str(target)])
        if selected is None: continue
        _require(selected.origin is not None and Path(selected.origin).resolve().is_relative_to(target),
                 "Selected scientific override needs a concrete dependency-root origin")
        overrides[name] = str(Path(selected.origin).resolve())
        loaded = sys.modules.get(name)
        if loaded is not None:
            loaded_file = getattr(loaded, "__file__", None)
            _require(loaded_file is not None and str(Path(loaded_file).resolve()) == overrides[name],
                     "Scientific override was already cached from another provider; use a fresh worker")
    # The caller has already checked source/wheel SHA and selected non-Torch
    # archives. Anchor resolution again before executing ANY Torch module code.
    sys.path[:] = [str(target), *[entry for entry in sys.path if entry != str(target)]]
    selected_torch = importlib.util.find_spec("torch")
    _require(selected_torch is not None and selected_torch.origin
             and str(Path(selected_torch.origin).resolve()) == original,
             "Dependency activation changed original system Torch resolution")
    import torch
    _require(str(Path(torch.__file__).resolve()) == original and torch.version.cuda is not None
             and torch.cuda.is_available(), "No working original system CUDA Torch")
    return {"torch_file": original, "torch_version": str(torch.__version__), "torch_cuda_version": torch.version.cuda,
            "origins": origins, "dependency_override_module_origins": overrides}


def _checked_scientific_modules(dependency_root, baseline):
    """Check actual providers AND module/distribution version consistency.

    PIL is the Pillow module; leading zeros in RDKit's version are equivalent.
    Polars' binary runtime is separately pinned as a wheel, and is not invented
    as a Python module with an independent ``__version__`` attribute here.
    Working system science can keep its version; selected overrides must use
    the exact pinned provider. Metadata by itself never proves module version.
    """
    target = Path(dependency_root).resolve()
    origins, providers, versions, distribution_versions = {}, {}, {}, {}
    for distribution, name in MODULES.items():
        module = importlib.import_module(name)
        path = Path(module.__file__).resolve()
        within = path.is_relative_to(target)
        expected = baseline.get("dependency_override_module_origins", {}).get(name)
        _require(expected is None or within and str(path) == expected,
                 "Selected scientific override was not loaded from its dependency root: " + name)
        _require(within or str(path) == baseline["origins"].get(name), "Unexpected scientific module origin: " + name)
        metadata_version = importlib.metadata.version(distribution)
        module_version = getattr(module, "__version__", None)
        _require(module_version is not None and _version(module_version) == _version(metadata_version),
                 "Scientific module and distribution versions disagree: " + name)
        if within:
            _require(_version(metadata_version) == _version(REQUIRED_PINS[distribution]),
                     "Selected offline scientific override has the wrong pin")
        origins[name], providers[name] = True, "offline_override" if within else "system"
        versions[name], distribution_versions[name] = str(module_version), str(metadata_version)
    return origins, providers, versions, distribution_versions


def validate_cuda_inventory(names, *, require_t4x2):
    _require(bool(names) and all(isinstance(name, str) and name for name in names), "Actual CUDA inventory required")
    if require_t4x2:
        _require(len(names) >= 2 and all(re.search(r"(?:^|\W)T4(?:$|\W)", n) for n in names[:2]),
                 "Kaggle deployment requires two actual Tesla T4 devices")
    return True


def check_execution_environment(root, dependency_root, baseline, *, require_t4x2=False):
    _require(sys.version_info[:2] == (3, 13), "Stage4 full offline inference requires a fresh Python3.13 interpreter")
    import torch
    from rdkit import rdBase
    _require(str(Path(torch.__file__).resolve()) == baseline["torch_file"]
             and str(torch.__version__) == baseline["torch_version"] and torch.version.cuda is not None
             and torch.cuda.is_available(), "System CUDA Torch was replaced or CUDA is unavailable")
    _require(rdBase.rdkitVersion == EXPECTED_RDKIT_VERSION and importlib.metadata.version("lightgbm") == "4.6.0",
             "Exact official RDKit and LightGBM4.6.0 are required")
    origins, providers, versions, distribution_versions = _checked_scientific_modules(dependency_root, baseline)
    origins["torch"], providers["torch"], versions["torch"] = True, "system_cuda", str(torch.__version__)
    names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    validate_cuda_inventory(names, require_t4x2=require_t4x2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    probed = []
    for device in range(2 if require_t4x2 else 1):
        with torch.cuda.device(device):
            x = torch.ones((8, 8), device=f"cuda:{device}")
            _require(bool(torch.all(x @ x == 8).item()), "Native CUDA matrix operation failed")
            torch.cuda.synchronize(device)
        probed.append(device)
    return {"fresh_python_process": True, "python_target_executed": PYTHON_TARGET,
        "python_version": sys.version.split()[0], "cuda_available": True, "cpu_only_torch": False,
        "torch_provider": "system_cuda", "system_cuda_torch_preserved": True,
        "inference_device": "cuda", "module_origins_verified": origins, "module_providers": providers,
        "module_versions": versions, "gpu_names": names, "cuda_device_count": len(names),
        "module_distribution_versions": distribution_versions,
        "selected_offline_override_modules": sorted(baseline.get("dependency_override_module_origins", {})),
        "native_cuda_probe_passed": True, "native_cuda_devices_probed": probed,
        "two_devices_probed_is_not_a_claim_both_were_used_by_predictor": True}


def block_python_ip_network():
    """Deny Python IP/DNS networking; permit local UNIX IPC used by workers.

    Kaggle's Internet=false is independently checked by the publishing operator.
    This is not an adversarial native syscall sandbox or an IPC isolation proof.
    """
    import socket
    def audit(event, args):
        if event in {"socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr"}:
            raise PermissionError("Stage4 inference forbids Python DNS/IP networking")
        if event == "socket.__new__" and len(args) > 1 and args[1] != socket.AF_UNIX:
            raise PermissionError("Stage4 inference forbids Python IP sockets")
        if event in {"socket.connect", "socket.bind", "socket.sendto"} and args and getattr(args[0], "family", None) != socket.AF_UNIX:
            raise PermissionError("Stage4 inference forbids Python IP networking")
    sys.addaudithook(audit)
    return {"python_ip_network_blocked": True, "local_unix_ipc_allowed": True,
            "native_network_isolation_verified": False, "platform_internet_off_independently_required": True}


def _cpu_slots():
    limits = [os.cpu_count() or 1]
    if hasattr(os, "sched_getaffinity"): limits.append(len(os.sched_getaffinity(0)))
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max": limits.append(max(1, math.ceil(int(quota) / int(period))))
    except (OSError, ValueError): pass
    return max(1, min(limits))


def _load_predictors(root, provenance, verifier, manifest, device):
    """Keep legacy loader audits but route their SHA calls through live proofs."""
    from src.pipeline import stage3_evaluation, stage3_formula
    weights = {str(_asset(root, row["path"]).resolve()): row for row in manifest["files"] if row["role"] == "model"}
    def checked_sha(path):
        name = str(Path(path).resolve())
        _require(name in weights, "Checkpoint loader requested a non-manifest file")
        row = weights[name]
        return verifier.verify(path, row["sha256"], expected_bytes=row["size_bytes"])["sha256"]
    old_nn, old_cf = stage3_evaluation.sha256_file, stage3_formula.sha256_file
    stage3_evaluation.sha256_file = stage3_formula.sha256_file = checked_sha
    retrievers, formulas = {}, []
    try:
        for row in provenance["folds"]:
            fold = row["fold"]
            nn = {**row["retriever"]["training_provenance"], "checkpoint_sha256": row["retriever"]["checkpoint_sha256"]}
            cf = {**row["formula"]["training_provenance"], "checkpoint_sha256": row["formula"]["checkpoint_sha256"]}
            retrievers[fold] = stage3_evaluation.RetrieverPredictor.from_checkpoint(_asset(root, row["retriever"]["path"]),
                provenance=nn, device=device, allow_production=False)
            formulas.append(stage3_formula.FormulaPredictor.from_checkpoint(_asset(root, row["formula"]["path"]),
                provenance=cf, device=device, allow_production=False))
    finally:
        stage3_evaluation.sha256_file, stage3_formula.sha256_file = old_nn, old_cf
    return retrievers, formulas


def load_production_engine(root, manifest, verifier, *, device="cuda", chemistry_workers=None,
                           cache_directory=None, score_cache_directory=None):
    """Construct the SAME engine as CV, with full references and five fold pairs."""
    import numpy as np
    from src.retrieval.stage4_catalog import Stage4Catalog
    from src.inference.stage4_runtime import BatchedStage4Retriever
    from src.inference.stage3_ensemble import EnsembleFormula
    from src.retrieval.spectral_library import SpectrumLibrary
    from src.pipeline.stage4_evaluation import Stage4FeatureEngine, _SeedCatalogueAdapter
    from src.denovo.virtual_np_expansion import NaturalProductSeedIndex, VirtualNPExpander
    from src.pipeline.stage4_parallel import DeterministicVirtualNPExpander
    from src.reranker.metfrag_shield import MetFragShield, AsymmetricPPMModel
    from src.reranker.lgbm_ranker import load_ranker
    root = Path(root)
    layout = manifest["layout"]
    provenance = _json(_asset(root, layout["model_provenance"]))
    config = _json(_asset(root, layout["runtime_config"]))
    overlay = verify_catalogue_properties_overlay(root, manifest)
    _require(config.get("candidate_catalog") == {"mass_overlay": overlay["path"], "mass_overlay_sha256": overlay["sha256"]},
             "Parent and CPU workers must use the exact evaluated canonical properties correction")
    _require(config.get("chemistry_execution_format") == CHEMISTRY_EXECUTION_FORMAT,
             "The parallel chemistry execution policy must be bound by the release")
    configured_execution = chemistry_execution_options(config.get("execution_options"))
    _require(configured_execution["chemistry_workers"] == DEFAULT_CHEMISTRY_WORKERS,
             "The published Kaggle execution policy must use four chemistry workers")
    execution = chemistry_execution_options(configured_execution, workers=chemistry_workers)
    if cache_directory is not None:
        cache_directory = Path(cache_directory).resolve()
        _require(not cache_directory.is_relative_to(root.resolve()),
                 "Current-input chemistry caches must not modify or enter immutable inference assets")
        cache_directory.mkdir(parents=True, exist_ok=True)
    if score_cache_directory is not None:
        score_cache_directory = Path(score_cache_directory).resolve()
        _require(not score_cache_directory.is_relative_to(root.resolve()),
                 "Fresh learned score caches must not modify immutable inference assets")
        score_cache_directory.mkdir(parents=True, exist_ok=True)
    _require(len(provenance.get("folds", [])) == 5 and {p["fold"] for p in provenance["folds"]} == set(range(5)),
             "Deployment cannot substitute a single fold or all-clean model")
    catalog = Stage4Catalog(_asset(root, layout["catalog"], must_exist=False),
        _asset(root, layout["fold_embeddings"], must_exist=False),
        {r["fold"]: r["retriever"]["checkpoint_sha256"] for r in provenance["folds"]},
        verifier=verifier, usage="test_deployment_only", expected_catalog_manifest_sha256=manifest["catalog_manifest_sha256"],
        expected_embedding_manifest_sha256=manifest["embedding_manifest_sha256"],
        mass_overlay=_asset(root, overlay["path"]), mass_overlay_sha256=overlay["sha256"])
    predictors, formulas = _load_predictors(root, provenance, verifier, manifest, device)
    retriever = BatchedStage4Retriever(catalog, predictors, device=device,
        query_batch_size=config["query_batch_size"], candidate_batch_size=config["candidate_batch_size"], pos_weight=20.,
        temperature=float(config.get("options", {}).get("fingerprint_temperature", 1.)))
    workers = config.get("formula_workers", 0) or min(8, max(1, _cpu_slots() // 2))
    formula = EnsembleFormula(formulas, batch_size=config["formula_batch_size"], workers=workers)
    library = SpectrumLibrary(_asset(root, layout["stage2_index"], must_exist=False))
    training_membership = _load_membership_context(root, layout, provenance, library.manifest,
        reference_rows=library.metadata.height, verifier=verifier)
    adapter = _SeedCatalogueAdapter(catalog)
    seeds = adapter.seed_index()
    virtual = DeterministicVirtualNPExpander(VirtualNPExpander(seeds, adapter,
        include_composed=bool(config.get("options", {}).get("virtual_include_composed", False))))
    ppm, ppm_details = None, layout.get("ppm_model")
    if ppm_details:
        ppm = AsymmetricPPMModel.from_report(_json(_asset(root, ppm_details["path"])),
            expected_training_manifest_sha256=ppm_details["training_manifest_sha256"])
        _require(ppm.purpose == "production_all_clean" and not ppm.excluded_folds,
                 "A production calibration cannot be silently reused for CV")
    base = {"retriever": {"model_scope": MODEL_SCOPE, "folds": [r["retriever"]["training_provenance"] for r in provenance["folds"]]},
            "formula": {"model_scope": MODEL_SCOPE, "folds": [r["formula"]["training_provenance"] for r in provenance["folds"]]}}
    engine = Stage4FeatureEngine(catalog=catalog, retriever=retriever, formula=formula, library=library,
        reference_mask=np.ones(library.metadata.height, dtype=bool), base_model_provenance=base, fold=None,
        virtual_expander=virtual, shield=MetFragShield(), ppm_model=ppm,
        training_membership_context=training_membership,
        stage2_config=config.get("stage2_config"), options=config.get("options", {}),
        execution_options=execution, cache_directory=cache_directory,
        score_cache_directory=score_cache_directory)
    evidence = _json(_asset(root, layout["release_evidence"]))
    _require(engine.feature_algorithm_config() == evidence["feature_algorithm_config"],
             "Loaded production engine differs from the exact evaluated feature algorithm")
    ranker = load_ranker(_asset(root, layout["ranker"], must_exist=False))
    return engine, ranker, {"np_seeds": seeds.audit(), "ppm_calibration_available": ppm is not None,
        "training_membership": training_membership.source_binding(),
        "ppm_training_molecules": ppm.molecules if ppm is not None else 0,
        "ppm_training_manifest_sha256": ppm.training_manifest_sha256 if ppm is not None else None,
        "formula_workers": workers, "predictor_devices_requested": [device],
        "chemistry_execution_format": CHEMISTRY_EXECUTION_FORMAT,
        "chemistry_execution_options": execution,
        "published_kaggle_chemistry_workers": configured_execution["chemistry_workers"],
        "catalogue_properties_overlay": overlay,
        "catalogue_asset_bytes_copied": 0, "catalogue_mmap": True}


def run_full_inference(root, test_path, output_path, *, dependency_root, expected_manifest_sha256,
                       expected_molecules=None, require_t4x2=False, chemistry_workers=None,
                       chemistry_cache_root=None):
    """Every actual query uses the full five-fold Stage4 algorithm, with no stub."""
    started = time.monotonic()
    _require(sys.version_info[:2] == (3, 13), "Use the real Python3.13 interpreter, not a simulated report")
    root, target = Path(root).resolve(), Path(dependency_root).resolve()
    test_sha256 = file_sha256(test_path)
    bootstrap = verify_small_assets_stdlib(root, expected_manifest_sha256=expected_manifest_sha256)
    baseline = _system_cuda_snapshot(target)
    sys.path[:0] = [str(target), str(root)]
    sys.dont_write_bytecode = True
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if chemistry_cache_root is None:
        import tempfile
        chemistry_cache_root = Path(tempfile.gettempdir()) / "casmi26-stage4-runtime"
    cache_directory = Path(chemistry_cache_root).resolve() / (expected_manifest_sha256[:16] + "-" + test_sha256[:16])
    os.environ["NUMBA_CACHE_DIR"] = str(cache_directory / "numba")
    environment = check_execution_environment(root, target, baseline, require_t4x2=require_t4x2)
    from src.retrieval.stage4_catalog import OnceSHA256Verifier
    verifier = OnceSHA256Verifier()
    verification = verify_bundle(root, expected_manifest_sha256=expected_manifest_sha256, verifier=verifier)
    manifest = _json(_asset(root, MANIFEST_NAME))
    guard = block_python_ip_network()
    config = _json(_asset(root, manifest["layout"]["runtime_config"]))
    score_cache_directory = cache_directory / "fresh-learned" / os.urandom(12).hex()
    engine, ranker, loading = load_production_engine(root, manifest, verifier, device="cuda",
        chemistry_workers=chemistry_workers, cache_directory=cache_directory,
        score_cache_directory=score_cache_directory)
    try:
        predictor_module = importlib.import_module("src.pipeline.stage4_evaluation")
        _require(Path(predictor_module.__file__).resolve().is_relative_to(root), "Predictor source came from outside the verified bundle")
        cold = time.monotonic() - started
        result = predictor_module.predict_stage4(test_path, output, engine=engine, ranker=ranker,
            expected_molecules=expected_molecules, require_cuda=True)
        parallel_execution = engine.execution_report()
        chemistry_source = next((row for row in manifest["files"]
            if row["path"] == "src/pipeline/stage4_parallel.py" and row["role"] == "source"), None)
        _require(chemistry_source is not None, "Parallel chemistry worker source is absent from the verified release")
        chemistry_validation = validate_chemistry_execution_report(parallel_execution,
            expected_workers=loading["chemistry_execution_options"]["chemistry_workers"],
            expected_source_sha256=chemistry_source["sha256"], bundle_root=root)
    finally:
        engine.close()
    elapsed = time.monotonic() - started
    count, validation = result.get("test_molecules"), result.get("submission_validation", {})
    _require(result.get("status") == "STAGE4_FULL_INFERENCE_COMPLETED" and type(count) is int and count > 0
             and result.get("actual_inference_molecules") == count and result.get("fallback_molecules") == 0
             and result.get("all_current_test_molecules_inferred") is True and result.get("public_commit_shortcut_used") is False
             and result.get("actual_cuda_scoring_verified") is True and validation.get("molecules") == count
             and validation.get("assertions_count") == 10 and validation.get("all_passed") is True,
             "Full current-test CUDA inference and all ten real submission checks are required")
    _require(elapsed < config["max_runtime_seconds"], "The actual inference exceeded the official runtime budget")
    _require(len(engine.formula_cache) == count, "Formula prediction did not cover every current query")
    _require(file_sha256(test_path) == test_sha256, "Actual test input changed during full inference")
    failures, model_success = 0, {}
    for prediction in engine.formula_cache.values():
        failures += prediction.get("status") != "ok"
        statuses = prediction.get("diagnostics", {}).get("model_statuses", [])
        key = str(sum(status == "ok" for status in statuses)) if len(statuses) == 5 else "unreported"
        model_success[key] = model_success.get(key, 0) + 1
    result.update(execution_environment=environment, bundle_verification={**verification, "integrity": verifier.report()},
        bootstrap_verification=bootstrap, network_guard=guard, cold_start_seconds=cold, inference_loop_elapsed_seconds=result["elapsed_seconds"],
        elapsed_seconds=elapsed, elapsed_scope="fresh worker environment+all asset verification+models+full query inference+ten checks",
        performance_target_seconds=config["performance_target_seconds"],
        actual_performance_target_met=elapsed < config["performance_target_seconds"],
        actual_full400_under_25_minutes=(count == 400 and elapsed < 1500),
        actual_full400_under_30_minutes=(count == 400 and elapsed < 1800),
        formula_failure_queries=failures, formula_ensemble_successful_models_distribution=model_success,
        production_loading=loading, parallel_execution=parallel_execution,
        chemistry_execution_validation=chemistry_validation,
        catalogue_mass_overlay_sha256=verification["catalogue_mass_overlay_sha256"],
        catalogue_properties_overlay_sha256=verification["catalogue_properties_overlay_sha256"],
        catalogue_mass_overlay_policy=verification["catalogue_mass_overlay_policy"],
        catalogue_fingerprint_policy=verification["catalogue_fingerprint_policy"],
        learned_score_cache_scope="fresh_per_process_for_all_current_queries",
        mechanical_chemistry_cache_reuse_allowed=True,
        production_cv_blacklist_loaded=False, kaggle_submitted=False,
        inference_scope="all current input molecule IDs, no public-placeholder hash branch or fallback",
        actual_test_sha256=test_sha256, submission_sha256=file_sha256(output),
        full_data_sha_policy="one actual SHA per unchanged asset entity in this fresh process; shared live verifier")
    _atomic_json(output.with_name(REPORT_NAME), result)
    print(json.dumps({"status": result["status"], "test_molecules": count, "actual_inference_molecules": count,
        "fallback_molecules": 0, "elapsed_seconds": elapsed, "actual_full400_under_25_minutes": result["actual_full400_under_25_minutes"],
        "all_ten_assertions_passed": True, "formula_failure_queries": failures,
        "cuda_devices_detected": environment["cuda_device_count"], "kaggle_submitted": False}), flush=True)
    return result


def main(argv=None):
    import argparse
    import signal
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle-root", "dependency-root", "test-path", "output-path"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--bundle-manifest-sha256", required=True)
    parser.add_argument("--expected-molecules", type=int)
    parser.add_argument("--require-t4x2", action="store_true")
    parser.add_argument("--chemistry-workers", type=int, choices=range(1, MAX_CHEMISTRY_WORKERS + 1),
                        help="CPU-only preparation workers; default four, AutoDL rehearsal uses twenty")
    parser.add_argument("--chemistry-cache-root", type=Path,
                        help="Mutable current-input caches outside immutable assets and Notebook outputs")
    parser.add_argument("--timeout-seconds", type=float, default=9 * 3600 - 60)
    args = parser.parse_args(argv)
    _require(math.isfinite(args.timeout_seconds) and 0 < args.timeout_seconds < 9 * 3600, "A finite sub-nine-hour budget is required")
    def expired(signum, frame):
        raise TimeoutError("Stage4 fresh-process runtime budget expired")
    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, args.timeout_seconds)
    try:
        run_full_inference(args.bundle_root, args.test_path, args.output_path, dependency_root=args.dependency_root,
            expected_manifest_sha256=args.bundle_manifest_sha256, expected_molecules=args.expected_molecules,
            require_t4x2=args.require_t4x2, chemistry_workers=args.chemistry_workers,
            chemistry_cache_root=args.chemistry_cache_root)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    return 0



NOTEBOOK_BOOTSTRAP = r'''# Standard-library bootstrap: source/wheels first, no catalogue/index scan here.
import hashlib, json, os, runpy, subprocess, sys, time
from pathlib import Path, PurePosixPath
NOTEBOOK_STARTED = time.monotonic()
assert isinstance(EXPECTED_STAGE4_MANIFEST_SHA256, str) and len(EXPECTED_STAGE4_MANIFEST_SHA256) == 64, "Bind the formal Stage4 manifest before publication"
WORKING_ROOT = Path("/kaggle/working")
WORKING_ROOT.mkdir(parents=True, exist_ok=True)
TEMP_ROOT = Path("/kaggle/temp") / "casmi26-stage4"
TEMP_ROOT.mkdir(parents=True, exist_ok=True)
def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8*1024*1024), b""): h.update(block)
    return h.hexdigest()
def safe(root, name):
    value = PurePosixPath(name)
    assert name and not value.is_absolute() and value.as_posix() == name and "\\" not in name and all(p not in {".", ".."} for p in value.parts)
    result, cursor = root.joinpath(*value.parts), root
    for part in value.parts:
        cursor /= part
        assert not cursor.is_symlink(), "No symlinked inference assets"
    assert result.resolve().is_relative_to(root) and result.is_file()
    return result
matches = {}
for path in Path("/kaggle/input").rglob("stage4_bundle_manifest.json"):
    if path.is_file() and not path.is_symlink() and sha(path) == EXPECTED_STAGE4_MANIFEST_SHA256:
        matches[str(path.resolve())] = path.resolve()
assert len(matches) == 1, "Attach the one exact verified Stage4 loose-asset Dataset"
MANIFEST_PATH = next(iter(matches.values()))
BUNDLE_ROOT = MANIFEST_PATH.parent
manifest = json.loads(MANIFEST_PATH.read_text())
assert manifest["format"] == "casmi26-stage4-loose-offline-v1" and manifest["python_target"] == "3.13"
assert type(manifest["manifest_version"]) is int and manifest["manifest_version"] == 2 and manifest["feature_schema_version"] == "casmi26-stage4-continuous-ranker-v2"
assert manifest["model_scope"] == "5fold_ensemble" and manifest["formal_training_and_cv_verified"] is True
assert manifest["torch_provider"] == "system_cuda" and manifest["public_commit_shortcut_allowed"] is False
assert manifest["fallback_predictions_allowed"] is False
seen = set()
for row in manifest["files"]:
    assert row["path"] not in seen; seen.add(row["path"])
    if row["role"] in {"source", "wheel", "config", "proof", "ranker", "auxiliary_model", "training_membership"}:
        path = safe(BUNDLE_ROOT, row["path"])
        assert path.stat().st_size == row["size_bytes"] and sha(path) == row["sha256"], "Small/source/wheel integrity failure"
assert "src/inference/stage4_bundle.py" in seen
api = runpy.run_path(str(safe(BUNDLE_ROOT, "src/inference/stage4_bundle.py")))
overlay_binding = api["verify_catalogue_properties_overlay"](BUNDLE_ROOT, manifest)
plan = api["select_dependency_wheels"](BUNDLE_ROOT, manifest)
assert plan["torch_installation_allowed"] is False and plan["torch_provider"] == "system_cuda"
DEPENDENCY_ROOT = TEMP_ROOT / ("stage4-dependencies-" + EXPECTED_STAGE4_MANIFEST_SHA256[:16])
DEPENDENCY_ROOT.mkdir(parents=True, exist_ok=True)
assert not (DEPENDENCY_ROOT / "torch").exists(), "Never install CPU Torch over the system CUDA provider"
proof = {"manifest_sha256": EXPECTED_STAGE4_MANIFEST_SHA256, "distributions": plan["distributions"],
    "wheels": [{"path": p, "sha256": sha(p)} for p in plan["wheel_paths"]], "torch_installation_allowed": False}
ready = DEPENDENCY_ROOT / "installation_complete.json"
previous = json.loads(ready.read_text()) if ready.is_file() else None
if previous != proof:
    if plan["wheel_paths"]:
        subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-index", "--no-deps",
            "--upgrade", "--target", str(DEPENDENCY_ROOT), *plan["wheel_paths"]], check=True)
    ready.write_text(json.dumps(proof, sort_keys=True))
print(json.dumps({"event": "stage4_small_asset_and_dependency_bootstrap_verified", "installed_distributions": plan["distributions"],
    "system_cuda_torch_preserved_by_policy": True, "catalogue_bytes_copied": 0,
    "large_catalogue_or_index_sha_reads_in_notebook": 0, "elapsed_seconds": time.monotonic()-NOTEBOOK_STARTED}), flush=True)
'''

NOTEBOOK_INFERENCE = r'''# Every current test ID goes through the same full five-fold pipeline.
test_candidates = [p for p in Path("/kaggle/input").rglob("test.parquet") if not p.resolve().is_relative_to(BUNDLE_ROOT)]
assert len(test_candidates) == 1, "The attached competition's current test input must be unambiguous"
TEST_PATH = test_candidates[0]
OUTPUT_PATH = WORKING_ROOT / "submission.csv"
remaining = 9*3600 - (time.monotonic()-NOTEBOOK_STARTED) - 30
assert remaining > 0, "Bootstrap exhausted the competition runtime budget"
worker_environment = dict(os.environ)
worker_environment["PYTHONNOUSERSITE"] = "1"
worker_environment["PYTHONDONTWRITEBYTECODE"] = "1"
worker_environment["NUMBA_CACHE_DIR"] = str(TEMP_ROOT / "stage4_numba_cache")
for thread_option in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "POLARS_MAX_THREADS"):
    worker_environment[thread_option] = "1"
subprocess.run([sys.executable, "-I", "-B", str(safe(BUNDLE_ROOT, "src/inference/stage4_bundle.py")),
    "--bundle-root", str(BUNDLE_ROOT), "--dependency-root", str(DEPENDENCY_ROOT),
    "--bundle-manifest-sha256", EXPECTED_STAGE4_MANIFEST_SHA256,
    "--test-path", str(TEST_PATH), "--output-path", str(OUTPUT_PATH),
    "--require-t4x2", "--chemistry-workers", "4",
    "--chemistry-cache-root", str(TEMP_ROOT / "runtime-cache"),
    "--timeout-seconds", str(remaining)], env=worker_environment, check=True, timeout=remaining)
report = json.loads(OUTPUT_PATH.with_name("stage4_offline_inference_report.json").read_text())
assert report["status"] == "STAGE4_FULL_INFERENCE_COMPLETED" and report["model_scope"] == "5fold_ensemble"
assert report["all_current_test_molecules_inferred"] and report["actual_inference_molecules"] == report["test_molecules"]
assert report["fallback_molecules"] == 0 and report["public_commit_shortcut_used"] is False
assert report["submission_validation"]["assertions_count"] == 10 and report["submission_validation"]["all_passed"]
assert report["actual_cuda_scoring_verified"] and report["execution_environment"]["fresh_python_process"]
assert report["execution_environment"]["python_target_executed"] == "3.13"
assert report["execution_environment"]["system_cuda_torch_preserved"] and report["execution_environment"]["native_cuda_probe_passed"]
assert report["execution_environment"]["torch_provider"] == "system_cuda" and report["execution_environment"]["cuda_device_count"] >= 2
assert report["bundle_verification"]["manifest_sha256"] == EXPECTED_STAGE4_MANIFEST_SHA256
assert report["catalogue_mass_overlay_sha256"] == manifest["catalogue_mass_overlay_sha256"]
assert report["catalogue_properties_overlay_sha256"] == manifest["catalogue_properties_overlay_sha256"]
assert report["catalogue_mass_overlay_policy"] == "serialized_structure_properties_overlay_v1"
assert report["production_loading"]["chemistry_execution_format"] == "casmi26-stage4-parallel-chemistry-execution-v1"
assert report["production_loading"]["chemistry_execution_options"] == {"chemistry_workers": 4, "chemistry_parallel_backend": "spawn"}
worker_source = next(row for row in manifest["files"] if row["path"] == "src/pipeline/stage4_parallel.py" and row["role"] == "source")
chemistry_validation = api["validate_chemistry_execution_report"](report["parallel_execution"],
    expected_workers=4, expected_source_sha256=worker_source["sha256"], bundle_root=BUNDLE_ROOT)
assert chemistry_validation == report["chemistry_execution_validation"] and chemistry_validation["validated"]
assert OUTPUT_PATH.is_file() and OUTPUT_PATH.stat().st_size > 0
wall = time.monotonic()-NOTEBOOK_STARTED
assert wall < 9*3600, "Whole Notebook exceeded the competition budget"
report.update(whole_notebook_elapsed_seconds=wall, whole_notebook_budget_seconds=9*3600,
    whole_notebook_runtime_scope="bootstrap+fresh worker+output validation before this report write",
    actual_400_under_25_minutes_including_bootstrap=report["test_molecules"] == 400 and wall < 1500,
    actual_400_under_30_minutes_including_bootstrap=report["test_molecules"] == 400 and wall < 1800)
OUTPUT_PATH.with_name("stage4_offline_inference_report.json").write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False)+"\n")
print(json.dumps({"status": report["status"], "actual_inference_molecules": report["actual_inference_molecules"],
    "fallback_molecules": 0, "whole_notebook_elapsed_seconds": wall,
    "actual_400_under_25_minutes_including_bootstrap": report["test_molecules"] == 400 and wall < 1500,
    "actual_400_under_30_minutes_including_bootstrap": report["test_molecules"] == 400 and wall < 1800,
    "performance_target_is_reported_not_fabricated": True, "kaggle_submitted": False}, indent=2), flush=True)
'''


def stage4_notebook(manifest_sha256=None):
    if manifest_sha256 is not None:
        _require(_sha_string(manifest_sha256), "A real formal manifest SHA is required")
    configuration = "EXPECTED_STAGE4_MANIFEST_SHA256 = " + repr(manifest_sha256) + "\n"
    cells = [{"cell_type": "markdown", "metadata": {}, "source": [
        "# CASMI26 Stage4 — full five-fold GPU inference\n",
        "Attach the exact formal loose-asset Dataset and the competition input. All current molecules use full inference; no public-placeholder shortcut or fallback rows.\n",
        "The two T4 devices are actually probed; runtime reports distinguish allocation/probing from predictor device use.\n"]}]
    for text in (configuration, NOTEBOOK_BOOTSTRAP, NOTEBOOK_INFERENCE):
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(keepends=True)})
    return {"nbformat": 4, "nbformat_minor": 5, "metadata": {"gpu": True,
        "kernelspec": {"display_name": "Python3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"}}, "cells": cells}


def write_stage4_notebook(path, *, manifest_sha256=None):
    _atomic_json(path, stage4_notebook(manifest_sha256))
    return {"notebook_sha256": file_sha256(path), "bundle_manifest_sha256": manifest_sha256,
            "publication_ready_identity_bound": manifest_sha256 is not None}


if __name__ == "__main__":
    raise SystemExit(main())
