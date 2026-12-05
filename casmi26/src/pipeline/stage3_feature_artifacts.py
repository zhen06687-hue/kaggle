"""Verified context artifacts for resuming unchanged Stage3 inference.

This module contains orchestration/provenance only. It never computes candidates,
features, model outputs or scores. Legacy adoption is explicitly recorded as a
post-generation verification, rather than a contemporaneous generation proof.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import sys
import uuid

from src.utils.artifacts import sha256_file

SNAPSHOT_VERSION = "casmi26-stage3-feature-snapshot-v1"
RECEIPT_VERSION = "casmi26-stage3-context-artifact-v1"
PARTIAL_VERSION = "casmi26-stage3-partial-prefix-v1"
FOLD_FILES = ("train_indices.parquet", "reference_indices.parquet", "candidate_structures.parquet",
              "forbidden_candidate_keys.parquet", "query_indices.parquet", "ground_truth.parquet")
FROZEN_SOURCE_DIRS = ("src/models", "src/chemistry", "src/analog")
FROZEN_SOURCE_FILES = (
    "src/data/spectra.py", "src/data/stage3_identity_cache.py", "src/data/stage3_graph_cache.py",
    "src/data/stage3_portable_identity_cache.py", "src/pipeline/stage2.py", "src/pipeline/stage3.py",
    "src/pipeline/stage3_formula.py", "src/pipeline/stage3_evaluation.py",
    "src/retrieval/spectral_library.py", "src/analog/analog_propagation.py",
    "src/retrieval/candidate_db.py", "src/evaluation/metrics.py", "src/utils/artifacts.py",
)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def ordered_contexts(specification):
    result, seen = [], set()
    for entry in specification.get("folds", []):
        fold = int(entry["fold"])
        result.append({"scope": f"fold_{fold}", "entry": entry, "outer_fold": None,
                       "query_fold": fold, "excluded_folds": [fold]})
    for entry in specification.get("nested", []):
        outer, query = int(entry["outer_fold"]), int(entry["query_fold"])
        if outer == query:
            raise ValueError("A nested context requires distinct held-out folds")
        result.append({"scope": f"outer_{outer}_inner_{query}", "entry": entry,
                       "outer_fold": outer, "query_fold": query,
                       "excluded_folds": sorted([outer, query])})
    for task in result:
        if task["scope"] in seen or any(f not in range(5) for f in task["excluded_folds"]):
            raise ValueError("Duplicate or invalid evaluation context")
        seen.add(task["scope"])
    return result


def driver_class_sha256(path):
    """Freeze all existing feature-generation methods while allowing new CLI code."""
    tree = ast.parse(Path(path).read_text())
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name == "EvaluationRunner"]
    if len(classes) != 1:
        raise ValueError("Missing unique scientific evaluation driver class")
    return hashlib.sha256(ast.dump(classes[0], include_attributes=False).encode()).hexdigest()


def scientific_source_hashes(project):
    project = Path(project)
    # Freeze actual feature/scoring dependencies. Deployment/archive code is not
    # a CV input. New GPU orchestration modules are recorded separately in each
    # new receipt; they do not retroactively become part of a legacy proof.
    paths = {project / name for name in FROZEN_SOURCE_FILES}
    for directory in FROZEN_SOURCE_DIRS:
        paths.update((project / directory).rglob("*.py"))
    return {str(path.relative_to(project)): sha256_file(path) for path in sorted(paths)}


def _resolve(value, base):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (Path(base) / path).resolve()


def evaluation_input_paths(specification, base):
    paths = set()
    def add(value):
        if value:
            paths.add(_resolve(value, base))
    for key in ("raw_train", "metadata", "stage2_fold_configs", "observed_cache_manifest"):
        add(specification.get(key))
    for key in ("candidate_db", "stage2_index"):
        directory = _resolve(specification[key], base)
        paths.add(directory / "manifest.json")
        for name in _payload_hashes(directory):
            path = (directory / name).resolve()
            if not path.is_relative_to(directory):
                raise ValueError("Manifest payload path escapes its artifact directory")
            paths.add(path)
    cv = _resolve(specification["cv_root"], base)
    paths.update((cv / f"fold_{fold}" / name).resolve()
                 for fold in range(5) for name in FOLD_FILES)
    for task in ordered_contexts(specification):
        for key in ("checkpoint", "training_audit", "train_indices", "observed_cache_manifest",
                    "formula_checkpoint", "formula_training_audit", "formula_train_indices",
                    "formula_observed_cache_manifest"):
            add(task["entry"].get(key))
    if specification.get("identity_cache"):
        directory = _resolve(specification["identity_cache"], base)
        paths.update((directory / name).resolve() for name in ("manifest.json", "identities.parquet"))
    if specification.get("mechanical_graph_cache"):
        directory = _resolve(specification["mechanical_graph_cache"], base)
        paths.update((directory / name).resolve()
                     for name in ("prebuild_manifest.json", "graph_bytes.sqlite3"))
    return sorted(paths)


def _payload_hashes(directory):
    manifest = json.loads((Path(directory) / "manifest.json").read_text())
    files = manifest.get("files")
    if isinstance(files, dict):
        return {name: row["sha256"] for name, row in files.items()}
    if isinstance(files, list):
        return {row["name"]: row["sha256"] for row in files}
    raise ValueError("Artifact manifest lacks declared payload hashes")


def _versions():
    return {"python": sys.version.split()[0], **{name: importlib.metadata.version(name)
            for name in ("torch", "numpy", "polars", "pyarrow", "rdkit")}}


def capture_evaluation_snapshot(manifest_path, project):
    manifest_path, project = Path(manifest_path).resolve(), Path(project).resolve()
    specification = json.loads(manifest_path.read_text())
    # Fail before hashing large payloads if the source inventory is invalid.
    driver = project / "scripts/evaluate_stage3.py"
    scientific_sources = scientific_source_hashes(project)
    feature_driver_sha256 = driver_class_sha256(driver)
    inventory = {}
    for path in evaluation_input_paths(specification, manifest_path.parent):
        before = path.stat()
        digest = sha256_file(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("Evaluation input changed during snapshot")
        inventory[str(path)] = {"sha256": digest, "bytes": after.st_size}
    for key in ("candidate_db", "stage2_index"):
        directory = _resolve(specification[key], manifest_path.parent)
        for name, expected in _payload_hashes(directory).items():
            if inventory[str((directory / name).resolve())]["sha256"] != expected:
                raise ValueError("Declared artifact payload hash mismatch")
    body = {"version": SNAPSHOT_VERSION, "evaluation_manifest_sha256": sha256_file(manifest_path),
            "feature_driver_sha256": feature_driver_sha256,
            "scientific_sources": scientific_sources, "input_files": inventory,
            "software_versions": _versions()}
    return {**body, "fingerprint_sha256": _digest(body),
            "driver_source_sha256": sha256_file(driver),
            "all_source_files_at_capture": {str(path.relative_to(project)): sha256_file(path)
                for path in sorted((project / "src").rglob("*.py"))
                if str(path.relative_to(project)) != "src/pipeline/stage3_feature_artifacts.py"},
            "captured_at_utc": datetime.now(timezone.utc).isoformat(),
            "proof_scope": "Frozen source and inputs captured before controlled context handoff; legacy outputs verified separately after generation."}


def validate_evaluation_snapshot(snapshot, manifest_path, project):
    current = capture_evaluation_snapshot(manifest_path, project)
    if snapshot.get("version") != SNAPSHOT_VERSION or snapshot.get("fingerprint_sha256") != current["fingerprint_sha256"]:
        raise ValueError("Evaluation source, inputs, configuration or software differ from frozen snapshot")
    # Recompute the stored body too, rejecting an edited proof with stale digest.
    keys = ("version", "evaluation_manifest_sha256", "feature_driver_sha256", "scientific_sources",
            "input_files", "software_versions")
    if _digest({key: snapshot[key] for key in keys}) != snapshot["fingerprint_sha256"]:
        raise ValueError("Evaluation snapshot digest mismatch")
    return current


def context_provenance(specification, base, task, snapshot):
    from src.pipeline.stage3_evaluation import validate_checkpoint_provenance
    entry = task["entry"]
    resolve = lambda value: _resolve(value, base) if value else None
    raw, metadata = resolve(specification["raw_train"]), resolve(specification["metadata"])
    common = dict(cv_root=resolve(specification["cv_root"]), excluded_folds=task["excluded_folds"],
                  metadata_path=metadata, raw_train_path=raw,
                  known_metadata_sha256=snapshot["input_files"][str(metadata)]["sha256"],
                  known_raw_sha256=snapshot["input_files"][str(raw)]["sha256"])
    cache = entry.get("observed_cache_manifest", specification.get("observed_cache_manifest"))
    retriever = validate_checkpoint_provenance(resolve(entry["checkpoint"]), resolve(entry["training_audit"]),
        train_indices_path=resolve(entry.get("train_indices")), observed_cache_manifest_path=resolve(cache), **common)
    formula = None
    if entry.get("formula_checkpoint"):
        # FormulaPredictor stores its full checkpoint metadata in feature records;
        # verify the external binding, then reproduce that same metadata on CPU.
        from src.pipeline.stage3_formula import FormulaPredictor
        formula_proof = validate_checkpoint_provenance(resolve(entry["formula_checkpoint"]),
            resolve(entry.get("formula_training_audit", entry["training_audit"])),
            train_indices_path=resolve(entry.get("formula_train_indices", entry.get("train_indices"))),
            observed_cache_manifest_path=resolve(entry.get("formula_observed_cache_manifest", cache)), **common)
        predictor = FormulaPredictor.from_checkpoint(resolve(entry["formula_checkpoint"]),
                                                     device="cpu", provenance=formula_proof)
        formula = predictor.provenance
        del predictor
    return {"retriever": retriever, "formula": formula}


def truth_records(specification, base, task):
    import polars as pl
    from src.pipeline.stage3_evaluation import query_np_flags
    cv = _resolve(specification["cv_root"], base) / f"fold_{task['query_fold']}"
    records = pl.read_parquet(cv / "ground_truth.parquet").to_dicts()
    natural = query_np_flags(_resolve(specification["metadata"], base), cv / "query_indices.parquet")
    return [{**row, "is_natural_product_example": natural[row["molecule_id"]]} for row in records]


def validate_context_records(records, task, truth, provenance, contrast, expected_molecules=250):
    if not isinstance(records, list) or len(records) != expected_molecules or len(truth) != expected_molecules:
        raise ValueError("Incomplete context molecule count")
    ids = [row.get("molecule_id") for row in records]
    expected = [row["molecule_id"] for row in truth]
    if len(set(ids)) != len(ids) or ids != expected or len(set(expected)) != len(expected):
        raise ValueError("Context query identities or source ordering differ")
    for row, target in zip(records, truth):
        if type(row.get("fold")) is not int or row["fold"] != task["query_fold"]:
            raise ValueError("Feature record belongs to another query fold")
        if (row.get("truth_smiles") != target["normalized_smiles"] or
                row.get("novelty_class") != target["novelty_class"] or
                row.get("is_natural_product_example") != target.get("is_natural_product_example")):
            raise ValueError("Feature scoring annotations differ from source truth")
        feature = row["features"]
        if feature.get("contrast") != contrast or feature.get("checkpoint_provenance") != provenance["retriever"]:
            raise ValueError("Feature contrast or checkpoint provenance mismatch")
        if feature.get("formula_checkpoint_provenance") != provenance["formula"]:
            raise ValueError("Feature formula checkpoint provenance mismatch")
        active = feature.get("active_features", [])
        if ("formula" in active) != (provenance["formula"] is not None):
            raise ValueError("Feature formula availability differs from checkpoint proof")
        for candidate in feature["candidates"]:
            values = candidate["features"]
            if any(type(value) not in (int, float) or not math.isfinite(value)
                   for value in values.values()):
                raise ValueError("Invalid candidate feature numeric value")


def artifact_paths(output, task):
    directory = Path(output) / "private_features"
    return {contrast: directory / f"{task['scope']}_{contrast}.json"
            for contrast in ("original", "expanded")}


def _read_context_files(output, task, provenance, truth, expected_molecules):
    records, files = {}, {}
    def invalid_constant(value):
        raise ValueError("Nonfinite numeric token in context artifact")
    for contrast, path in artifact_paths(output, task).items():
        if not path.is_file():
            raise ValueError("Context is missing a contrast artifact")
        before = path.stat()
        blob = path.read_bytes()
        after = path.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError("Feature artifact changed while reading")
        rows = json.loads(blob, parse_constant=invalid_constant)
        validate_context_records(rows, task, truth, provenance, contrast, expected_molecules)
        records[contrast] = rows
        files[contrast] = {"name": path.name, "bytes": len(blob),
                           "sha256": hashlib.sha256(blob).hexdigest(), "molecules": len(rows)}
    return records, files


def write_context_receipt(output, task, snapshot, provenance, truth, *, legacy_adoption=False,
                          expected_molecules=250, cache_report=None, execution_sources=None,
                          execution_report=None):
    from src.pipeline.stage3 import write_json
    _, files = _read_context_files(output, task, provenance, truth, expected_molecules)
    receipt = {"version": RECEIPT_VERSION, "scope": task["scope"], "query_fold": task["query_fold"],
               "outer_fold": task["outer_fold"], "excluded_folds": task["excluded_folds"],
               "fingerprint_sha256": snapshot["fingerprint_sha256"], "files": files,
               "provenance": provenance, "legacy_adoption": bool(legacy_adoption),
               "proof_scope": "Post-generation legacy adoption" if legacy_adoption else "Verified worker generation",
               "source_snapshot_driver_sha256": snapshot.get("driver_source_sha256"),
               "verified_at_utc": datetime.now(timezone.utc).isoformat(), "cache_report": cache_report,
               "execution_sources": execution_sources, "execution_report": execution_report}
    write_json(Path(output) / "private_features" / f"{task['scope']}.receipt.json", receipt)
    return receipt


def load_context_artifact(output, task, snapshot, provenance, truth, *, expected_molecules=250,
                          execution_sources=None):
    receipt_path = Path(output) / "private_features" / f"{task['scope']}.receipt.json"
    if not receipt_path.is_file():
        raise ValueError("Context is missing a completed receipt")
    receipt = json.loads(receipt_path.read_text())
    if (receipt.get("version") != RECEIPT_VERSION or receipt.get("scope") != task["scope"] or
            receipt.get("query_fold") != task["query_fold"] or receipt.get("outer_fold") != task["outer_fold"] or
            receipt.get("excluded_folds") != task["excluded_folds"] or
            receipt.get("fingerprint_sha256") != snapshot["fingerprint_sha256"] or
            receipt.get("provenance") != provenance):
        raise ValueError("Context artifact receipt does not match verified evaluation")
    if (not receipt.get("legacy_adoption") and execution_sources is not None
            and receipt.get("execution_sources") != execution_sources):
        raise ValueError("Worker numerical implementation differs from cached artifact")
    records, files = _read_context_files(output, task, provenance, truth, expected_molecules)
    if files != receipt.get("files"):
        raise ValueError("Context artifact output hash mismatch")
    return records


def _partial_directory(output, task):
    return Path(output) / "private_features" / "partials" / task["scope"]


def _partial_truth_ids(truth):
    ids = [row["molecule_id"] for row in truth]
    if not ids or any(value is None for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("Partial context requires unique complete source truth identities")
    return ids


def load_partial_context(output, task, snapshot, provenance, truth, execution_sources):
    """Read only an atomically published, fully verified ordered prefix."""
    truth_ids = _partial_truth_ids(truth)
    directory = _partial_directory(output, task)
    head = directory / "prefix.json"
    records = {"original": [], "expanded": []}
    if not head.exists():
        return records, 0, None
    proof = json.loads(head.read_text())
    expected = {"version": PARTIAL_VERSION, "scope": task["scope"],
                "query_fold": task["query_fold"], "outer_fold": task["outer_fold"],
                "fingerprint_sha256": snapshot["fingerprint_sha256"], "provenance": provenance,
                "execution_sources": execution_sources,
                "ordered_truth_ids_sha256": _digest(truth_ids)}
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError("Partial context input, model, source or query order differs")
    offset = 0
    for batch in proof.get("batches", []):
        start, stop = batch.get("start"), batch.get("stop")
        if type(start) is not int or type(stop) is not int or start != offset or not start < stop <= len(truth):
            raise ValueError("Partial context does not form a contiguous completed prefix")
        if not isinstance(batch.get("execution_recipe"), dict):
            raise ValueError("Partial batch lacks its actual execution recipe")
        if not isinstance(batch.get("files"), dict) or set(batch["files"]) != set(records):
            raise ValueError("Partial batch is missing a contrast descriptor")
        for contrast in records:
            entry = batch["files"][contrast]
            if not isinstance(entry, dict) or not {"name", "bytes", "sha256"} <= set(entry):
                raise ValueError("Malformed partial contrast descriptor")
            path = (directory / entry["name"]).resolve()
            if not path.is_relative_to(directory.resolve()):
                raise ValueError("Partial payload path escapes its context")
            if not path.is_file():
                raise ValueError("Partial batch payload is missing")
            blob = path.read_bytes()
            if len(blob) != entry["bytes"] or hashlib.sha256(blob).hexdigest() != entry["sha256"]:
                raise ValueError("Partial context output hash mismatch")
            rows = json.loads(blob, parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite partial token")))
            validate_context_records(rows, task, truth[start:stop], provenance, contrast, stop - start)
            records[contrast].extend(rows)
        offset = stop
    if proof.get("completed_prefix_molecules") != offset or proof.get("complete_context") is not False:
        raise ValueError("Partial prefix count or completion claim is invalid")
    return records, offset, proof


def save_partial_batch(output, task, snapshot, provenance, truth, execution_sources, *, start,
                       batch_records, execution_recipe, previous=None, batch_report=None):
    """Publish immutable shards, then one atomic head; never marks complete."""
    from src.pipeline.stage3 import write_json
    truth_ids = _partial_truth_ids(truth)
    count = len(batch_records["original"])
    stop = start + count
    if not count or len(batch_records["expanded"]) != count or stop > len(truth):
        raise ValueError("Invalid partial batch molecule count")
    if (previous or {}).get("completed_prefix_molecules", 0) != start:
        raise ValueError("Partial batch does not extend its verified prefix")
    if previous:
        required = {"version": PARTIAL_VERSION, "scope": task["scope"],
            "fingerprint_sha256": snapshot["fingerprint_sha256"], "provenance": provenance,
            "execution_sources": execution_sources,
            "ordered_truth_ids_sha256": _digest(truth_ids)}
        if any(previous.get(key) != value for key, value in required.items()):
            raise ValueError("Partial append differs from its original input/model/source binding")
    directory = _partial_directory(output, task)
    directory.mkdir(parents=True, exist_ok=True)
    files = {}
    nonce = uuid.uuid4().hex
    for contrast in ("original", "expanded"):
        rows = batch_records[contrast]
        validate_context_records(rows, task, truth[start:stop], provenance, contrast, count)
        path = directory / f"batch_{start:04d}_{stop:04d}_{contrast}_{nonce}.json"
        write_json(path, rows)
        files[contrast] = {"name": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size}
    batch = {"start": start, "stop": stop, "files": files,
             "execution_recipe": dict(execution_recipe), "report": batch_report}
    proof = {"version": PARTIAL_VERSION, "scope": task["scope"], "query_fold": task["query_fold"],
        "outer_fold": task["outer_fold"], "fingerprint_sha256": snapshot["fingerprint_sha256"],
        "provenance": provenance, "execution_sources": execution_sources,
        "ordered_truth_ids_sha256": _digest(truth_ids),
        "completed_prefix_molecules": stop, "complete_context": False,
        "batches": [*(previous or {}).get("batches", []), batch],
        "proof_scope": "Actual completed numerical batches only; not a complete context receipt",
        "updated_at_utc": datetime.now(timezone.utc).isoformat()}
    write_json(directory / "prefix.json", proof)
    return proof


@contextmanager
def context_lock(output, task):
    directory = Path(output) / "private_features" / "locks"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{task['scope']}.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Evaluation context is already owned by another worker") from None
        yield
