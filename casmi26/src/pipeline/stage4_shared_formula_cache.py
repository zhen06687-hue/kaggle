"""Compact supervised FormulaNet views over frozen observed-only universes.

The old universe database is never opened writable.  Only a small, new label
database is made for each fold; compressed candidate features stay in the old
universe database.  Missing mechanical universes, if explicitly allowed, are
generated from observations into a separate new overlay before any label match.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
import random
from pathlib import Path
import sqlite3
import time
from urllib.parse import quote
import zlib

import numpy as np

from src.pipeline.stage3 import ObservedSpectrumStore, write_json
from src.pipeline.stage3_formula import (
    FORMULA_PIPELINE_VERSION, FormulaTrainingConfig, ObservedPrecursorTable,
    _FormulaUniverseCache, _GENERATION_CONFIG_FIELDS, _observed_formula_digest,
    _universe_cache_namespace, audit_formula_training, bind_formula_training_audit,
    formula_counts, generate_formula_universe,
)
from src.utils.artifacts import sha256_file

SHARED_FORMULA_VIEW_VERSION = "casmi26-stage4-shared-formula-label-view-v1"
LABEL_DATABASE = "formula_labels.sqlite"
VIEW_MANIFEST = "shared_formula_examples_manifest.json"
PREPARATION_FIELDS = tuple(dict.fromkeys((*_GENERATION_CONFIG_FIELDS, "seed", "max_spectra")))
AUDIT_FIELDS = ("excluded_training_folds", "training_row_ids_sha256", "training_molecules",
                "training_spectra", "train_indices_sha256", "metadata_sha256")
_UNIVERSE_COLUMNS = "status,candidates,features,diagnostics,payload_sha256"


def _canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _entity(path):
    stat = Path(path).stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _frozen_file(path):
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError("A real frozen cache file is required: " + str(path))
    for suffix in ("-wal", "-journal"):
        sidecar = Path(str(path) + suffix)
        if sidecar.exists() and sidecar.stat().st_size:
            raise ValueError("Frozen formula source has a nonempty transaction sidecar")
    return _entity(path)


def _readonly(path):
    return sqlite3.connect("file:" + quote(str(Path(path).resolve()), safe="/") + "?mode=ro&immutable=1", uri=True)


def _namespace(connection, namespace, payload):
    row = connection.execute("SELECT payload FROM namespaces WHERE namespace=?", (namespace,)).fetchone()
    if row is None or row[0] != payload:
        raise ValueError("Frozen shared universe namespace provenance differs or is absent")


def selected_formula_rows(molecule, config):
    rng = random.Random(config.seed ^ int.from_bytes(hashlib.sha256(molecule.key.encode()).digest()[:8], "little"))
    return sorted(rng.sample(molecule.row_ids, min(config.max_spectra, len(molecule.row_ids))))


def _decode_universe(row):
    status, candidates_blob, features_blob, diagnostics, payload_sha = row
    if _FormulaUniverseCache._digest(status, candidates_blob, features_blob, diagnostics) != payload_sha:
        raise ValueError("Shared formula universe record payload SHA differs")
    try:
        candidates = json.loads(zlib.decompress(candidates_blob))
        features = np.frombuffer(zlib.decompress(features_blob), dtype="<f4").reshape(len(candidates), 16)
        details = json.loads(diagnostics)
        if not isinstance(candidates, list) or not isinstance(details, dict) or not np.isfinite(features).all():
            raise ValueError("Invalid shared formula candidate/features payload")
        for candidate in candidates:
            if (tuple(candidate["counts"]) != formula_counts(candidate["formula"])
                    or not math.isfinite(candidate["exact_mass"]) or not math.isfinite(candidate["rdbe"])):
                raise ValueError("Shared formula candidate identity/counts differ")
    except (KeyError, TypeError, zlib.error, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("Invalid compressed shared formula universe") from error
    if status == "ok" and not candidates:
        raise ValueError("Successful shared universe has no candidates")
    return status, candidates, payload_sha


def _formula_keys(blob):
    return json.dumps([candidate["formula"] for candidate in json.loads(zlib.decompress(blob))])


def _legacy_binding(directory, audit, config, raw_sha, namespace):
    directory = Path(directory)
    manifest_path, receipt_path = directory / "formula_examples_manifest.json", directory / "cleanup_receipt.json"
    _frozen_file(manifest_path)
    _frozen_file(receipt_path)
    manifest, receipt = json.loads(manifest_path.read_text()), json.loads(receipt_path.read_text())
    provenance = manifest.get("provenance", {})
    source_config, source_audit = provenance.get("config", {}), provenance.get("audit", {})
    manifest_sha = sha256_file(manifest_path)
    if (manifest.get("version") != FORMULA_PIPELINE_VERSION or provenance.get("version") != FORMULA_PIPELINE_VERSION
            or manifest.get("development_smoke_limit") is not None or source_config.get("smoke_seconds") is not None
            or provenance.get("raw_sha256") != raw_sha or receipt.get("status") != "completed"
            or receipt.get("examples_manifest_sha256") != manifest_sha
            or receipt.get("original_sqlite_sha256") != manifest.get("sqlite_sha256")):
        raise ValueError("Legacy formula manifest/cleanup receipt provenance differs")
    if any(source_audit.get(name) != audit.get(name) or name not in audit for name in AUDIT_FIELDS):
        raise ValueError("Legacy formula supervision differs from the actual fold audit")
    if any(name not in source_config or source_config[name] != getattr(config, name) for name in PREPARATION_FIELDS):
        raise ValueError("Compact formula preparation differs from the legacy preparation")
    if source_config.get("timstof_weight") != config.timstof_weight:
        raise ValueError("Compact formula label weights differ from legacy preparation")
    if (manifest.get("shared_universe_cache", {}).get("namespace") != namespace
            or manifest.get("shared_universe_cache", {}).get("contains_supervised_labels") is not False):
        raise ValueError("Legacy formula examples reference a different or supervised universe namespace")
    checkpoint = directory.parent / "formula_weights.pt"
    _frozen_file(checkpoint)
    if sha256_file(checkpoint) != receipt.get("checkpoint_sha256"):
        raise ValueError("Legacy final FormulaNet checkpoint differs from its cleanup receipt")
    return {"manifest_path": str(manifest_path.resolve()), "manifest_sha256": manifest_sha,
            "cleanup_receipt_path": str(receipt_path.resolve()), "cleanup_receipt_sha256": sha256_file(receipt_path),
            "historical_deleted_sqlite_sha256": manifest["sqlite_sha256"],
            "checkpoint_sha256": receipt["checkpoint_sha256"], "preparation_config": source_config}


def _new_overlay(path, namespace, payload):
    if Path(path).is_symlink():
        raise ValueError("New overlay must never redirect to an existing source file")
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("CREATE TABLE IF NOT EXISTS namespaces(namespace TEXT PRIMARY KEY,payload TEXT)")
    connection.execute("CREATE TABLE IF NOT EXISTS universes(namespace TEXT,observed_digest TEXT,status TEXT,candidates BLOB,features BLOB,diagnostics TEXT,payload_sha256 TEXT,PRIMARY KEY(namespace,observed_digest)) WITHOUT ROWID")
    row = connection.execute("SELECT payload FROM namespaces WHERE namespace=?", (namespace,)).fetchone()
    if row is not None and row[0] != payload:
        connection.close()
        raise ValueError("New overlay namespace conflicts with previous preparation")
    connection.execute("INSERT OR IGNORE INTO namespaces VALUES(?,?)", (namespace, payload))
    connection.commit()
    return connection


def _insert_observed_universe(connection, namespace, digest, observed, config):
    # Generation receives observations and fixed chemistry budgets only.  The
    # caller deliberately computes the supervised target AFTER this function.
    universe = generate_formula_universe(observed, config)
    candidates = zlib.compress(json.dumps([asdict(item) for item in universe.candidates], sort_keys=True, allow_nan=False).encode())
    features = zlib.compress(np.asarray(universe.features, dtype="<f4").tobytes())
    diagnostics = json.dumps(universe.diagnostics, sort_keys=True, allow_nan=False)
    payload_sha = _FormulaUniverseCache._digest(universe.status, candidates, features, diagnostics)
    row = (universe.status, candidates, features, diagnostics, payload_sha)
    connection.execute("INSERT INTO universes VALUES(?,?,?,?,?,?,?)", (namespace, digest, *row))
    return row


def prepare_shared_formula_views(raw_train, metadata, cv_root, store_dir, identity_cache_path,
        shared_universe_dir, output_root, config, *, legacy_model_root, folds=range(5), allow_missing_generation=False):
    """Prepare all requested folds, then freeze ONE overlay and publish manifests.

    A partial build can be resumed with the same arguments.  Original files are
    opened read-only; only files under the new output root may be written.
    """
    started = time.monotonic()
    config.validate()
    if config.smoke_seconds is not None or config.bounds_from_training:
        raise ValueError("Shared view preparation requires full fixed chemistry settings")
    folds = list(folds)
    if not folds or len(set(folds)) != len(folds) or any(type(fold) is not int or fold not in range(5) for fold in folds):
        raise ValueError("Select distinct actual folds0..4")
    requested_output = Path(output_root)
    if requested_output.is_symlink():
        raise ValueError("Compact output must be a real new directory, not a symlink")
    output = requested_output.resolve()
    shared_path = Path(shared_universe_dir) / "formula_universes.sqlite"
    old_entity = _frozen_file(shared_path)
    shared_path = shared_path.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if output == shared_path.parent or output in shared_path.parents:
        raise ValueError("Compact output must not contain or replace the old shared source")
    store = ObservedSpectrumStore(store_dir, verify_hashes=True)
    raw_sha = sha256_file(raw_train)
    if raw_sha != store.manifest["raw_sha256"]:
        raise ValueError("Shared view raw/observed provenance differs")
    namespace, payload = _universe_cache_namespace(store, config)
    shared_sha = sha256_file(shared_path)  # One full shared-file hash per all-fold preparation.
    if _entity(shared_path) != old_entity:
        raise ValueError("Old shared formula source changed while hashing")
    common = {"version": SHARED_FORMULA_VIEW_VERSION, "namespace": namespace, "namespace_payload": payload,
        "builder_source_sha256": sha256_file(Path(__file__)),
        "raw_train_sha256": raw_sha, "observed_cache_manifest_sha256": sha256_file(store.root / "manifest.json"),
        "shared_database_path": str(shared_path), "shared_database_sha256": shared_sha,
        "preparation_config": {name: getattr(config, name) for name in PREPARATION_FIELDS},
        "timstof_weight": config.timstof_weight, "folds": folds}
    state = output / "preparation_inputs.json"
    if state.exists() and json.loads(state.read_text()) != common:
        raise ValueError("Existing compact preparation inputs differ; preserve them and use a new output")
    if not state.exists():
        write_json(state, common)
    aggregate_path = output / "aggregate.json"
    if aggregate_path.exists():
        aggregate = json.loads(aggregate_path.read_text())
        if aggregate.get("status") != "SHARED_FORMULA_VIEWS_FROZEN":
            raise ValueError("Existing aggregate is not frozen")
        for item in aggregate["files"]:
            actual_sha = shared_sha if Path(item["path"]) == shared_path else sha256_file(Path(item["path"]))
            if actual_sha != item["sha256"]:
                raise ValueError("Completed compact preparation artifact changed")
        if _frozen_file(shared_path) != old_entity:
            raise ValueError("Original shared source changed during completed-preparation verification")
        return {**aggregate, "reused_completed_preparation": True}
    shared = _readonly(shared_path)
    overlay_path = output / "formula_universe_overlay.sqlite"
    overlay = _new_overlay(overlay_path, namespace, payload)
    if (output / "preparation_memo.sqlite").is_symlink():
        overlay.close()
        shared.close()
        raise ValueError("New preparation memo must not be a symlink")
    memo = sqlite3.connect(output / "preparation_memo.sqlite")
    memo.execute("CREATE TABLE IF NOT EXISTS matches(digest TEXT,truth_counts TEXT,source TEXT,payload_sha TEXT,target INTEGER,status TEXT,candidate_count INTEGER,PRIMARY KEY(digest,truth_counts)) WITHOUT ROWID")
    memo.execute("CREATE TABLE IF NOT EXISTS observations(row_ids TEXT PRIMARY KEY,observed_digest TEXT NOT NULL,record_sha256 TEXT NOT NULL) WITHOUT ROWID")
    precursors = ObservedPrecursorTable(raw_train)
    results = []
    try:
        _namespace(shared, namespace, payload)
        shared_namespace_universes = shared.execute("SELECT count(*) FROM universes WHERE namespace=?", (namespace,)).fetchone()[0]
        shared_namespace_status_counts = dict(shared.execute("SELECT status,count(*) FROM universes WHERE namespace=? GROUP BY status", (namespace,)))
        for fold in folds:
            fold_started = time.monotonic()
            fold_dir, destination = Path(cv_root) / f"fold_{fold}", output / f"fold_{fold}"
            if destination.is_symlink():
                raise ValueError("Compact fold output must not be a symlink")
            destination.mkdir(parents=True, exist_ok=True)
            molecules, audit = audit_formula_training(metadata, fold_dir, identity_cache_path=identity_cache_path)
            audit, _ = bind_formula_training_audit(molecules, audit, metadata, fold_dir, destination, store=store)
            legacy = _legacy_binding(Path(legacy_model_root) / f"fold_{fold}/formula/examples", audit, config, raw_sha, namespace)
            label_path = destination / LABEL_DATABASE
            if label_path.is_symlink():
                raise ValueError("New compact label database must not be a symlink")
            labels = sqlite3.connect(label_path)
            try:
                labels.execute("PRAGMA journal_mode=WAL")
                labels.execute("PRAGMA synchronous=NORMAL")
                labels.execute("CREATE TABLE IF NOT EXISTS preparation(payload TEXT NOT NULL)")
                label_inputs = _canonical({"common": common, "audit": {name: audit[name] for name in AUDIT_FIELDS}, "legacy": legacy})
                existing_inputs = labels.execute("SELECT payload FROM preparation").fetchall()
                if existing_inputs and existing_inputs != [(label_inputs,)]:
                    raise ValueError("Partial compact fold preparation provenance differs")
                if not existing_inputs:
                    labels.execute("INSERT INTO preparation VALUES(?)", (label_inputs,))
                labels.execute("CREATE TABLE IF NOT EXISTS labels(key TEXT PRIMARY KEY,row_ids TEXT NOT NULL,observed_digest TEXT NOT NULL,universe_source TEXT NOT NULL CHECK(universe_source IN ('shared','overlay')),payload_sha256 TEXT NOT NULL,target INTEGER NOT NULL,weight REAL NOT NULL,status TEXT NOT NULL,candidate_count INTEGER NOT NULL,spectrum_count INTEGER NOT NULL)")
                counts = Counter()
                generation_seconds = 0.
                for position, molecule in enumerate(molecules):
                    row_ids = selected_formula_rows(molecule, config)
                    rows_text, observed = json.dumps(row_ids), None
                    memo_observed = memo.execute("SELECT observed_digest,record_sha256 FROM observations WHERE row_ids=?", (rows_text,)).fetchone()
                    if memo_observed is None:
                        observed = precursors.records(row_ids, store)
                        digest = _observed_formula_digest(observed)
                        record_sha = hashlib.sha256((rows_text + ":" + digest).encode()).hexdigest()
                        memo.execute("INSERT INTO observations VALUES(?,?,?)", (rows_text, digest, record_sha))
                        counts["observed_context_digest_computed"] += 1
                    else:
                        digest, record_sha = memo_observed
                        if hashlib.sha256((rows_text + ":" + digest).encode()).hexdigest() != record_sha:
                            raise ValueError("New observed-context memo record integrity differs")
                        counts["observed_context_digest_reused_for_identical_selected_rows"] += 1
                    try:
                        truth = tuple(formula_counts(molecule.formula))
                    except ValueError:
                        truth = None
                    truth_text = _canonical(truth)
                    cached = memo.execute("SELECT source,payload_sha,target,status,candidate_count FROM matches WHERE digest=? AND truth_counts=?", (digest, truth_text)).fetchone()
                    if cached is None:
                        row = shared.execute("SELECT " + _UNIVERSE_COLUMNS + " FROM universes WHERE namespace=? AND observed_digest=?", (namespace, digest)).fetchone()
                        source = "shared"
                        if row is None:
                            source = "overlay"
                            row = overlay.execute("SELECT " + _UNIVERSE_COLUMNS + " FROM universes WHERE namespace=? AND observed_digest=?", (namespace, digest)).fetchone()
                        if row is None:
                            counts["mechanical_cache_misses_generated"] += 1
                            if not allow_missing_generation:
                                raise ValueError("Mechanical universe cache miss requires observed-only overlay generation; no audited row may be dropped")
                            if observed is None:
                                observed = precursors.records(row_ids, store)
                                if _observed_formula_digest(observed) != digest:
                                    raise ValueError("Memoized observed context digest differs before missing-universe generation")
                            tick = time.monotonic()
                            row = _insert_observed_universe(overlay, namespace, digest, observed, config)
                            generation_seconds += time.monotonic() - tick
                        generation_status, candidates, payload_sha = _decode_universe(row)
                        target = next((index for index, candidate in enumerate(candidates) if tuple(candidate["counts"]) == truth), -1)
                        status = generation_status if truth is not None else "unsupported_training_formula"
                        if status == "ok" and target < 0:
                            status = "training_truth_outside_universe"
                        cached = (source, payload_sha, target, status, len(candidates))
                        memo.execute("INSERT INTO matches VALUES(?,?,?,?,?,?,?)", (digest, truth_text, *cached))
                    source, payload_sha, target, status, candidate_count = cached
                    weight = config.timstof_weight if set(row_ids).intersection(molecule.domain_row_ids) else 1.
                    value = (molecule.key, json.dumps(row_ids), digest, source, payload_sha, target, weight, status, candidate_count, len(row_ids))
                    old = labels.execute("SELECT * FROM labels WHERE key=?", (molecule.key,)).fetchone()
                    if old is not None and old != value:
                        raise ValueError("Partial compact supervised pointer differs from recomputed actual audit")
                    labels.execute("INSERT OR IGNORE INTO labels VALUES(?,?,?,?,?,?,?,?,?,?)", value)
                    counts[status] += 1
                    counts["source_" + source] += 1
                    counts["training_truth_covered"] += int(status == "ok" and target >= 0)
                    counts["training_truth_not_covered"] += int(target < 0)
                    if (position + 1) % 256 == 0:
                        overlay.commit()
                        memo.commit()
                        labels.commit()
                    if (position + 1) % 10000 == 0:
                        progress = {"fold": fold, "processed": position + 1, "total": len(molecules), "counts": dict(counts),
                            "elapsed_seconds": time.monotonic() - fold_started, "formal_training_completed": False}
                        write_json(destination / "preparation_progress.json", progress)
                        print(json.dumps({"event": "compact_formula_views_preparing", **progress}), flush=True)
                if labels.execute("SELECT count(*) FROM labels").fetchone()[0] != len(molecules):
                    raise ValueError("Compact labels contain extra or missing audited molecules")
                labels.commit()
                labels.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                labels.execute("PRAGMA journal_mode=DELETE")
                results.append({"fold": fold, "destination": str(destination), "audit": {name: audit[name] for name in AUDIT_FIELDS},
                    "legacy": legacy, "counts": dict(counts), "audited_training_molecules": len(molecules),
                    "generation_seconds": generation_seconds, "elapsed_seconds": time.monotonic() - fold_started})
                write_json(destination / "preparation_progress.json", {"fold": fold, "processed": len(molecules),
                    "total": len(molecules), "counts": dict(counts), "complete": True,
                    "formal_training_completed": False, "elapsed_seconds": time.monotonic() - fold_started})
            finally:
                labels.close()
        overlay.commit()
        overlay.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        overlay.execute("PRAGMA journal_mode=DELETE")
        overlay_unique_universes = overlay.execute("SELECT count(*) FROM universes WHERE namespace=?", (namespace,)).fetchone()[0]
        memo.commit()
    finally:
        shared.close()
        overlay.close()
        memo.close()
    if _frozen_file(shared_path) != old_entity:
        raise ValueError("Original shared formula database changed during compact preparation")
    overlay_sha = sha256_file(overlay_path)
    files = [{"path": str(shared_path), "sha256": shared_sha}, {"path": str(overlay_path), "sha256": overlay_sha},
             {"path": str(state), "sha256": sha256_file(state)},
             {"path": str(output / "preparation_memo.sqlite"), "sha256": sha256_file(output / "preparation_memo.sqlite")}]
    for result in results:
        destination = Path(result["destination"])
        label_path = destination / LABEL_DATABASE
        manifest = {**common, **result, "overlay_database_path": str(overlay_path), "overlay_database_sha256": overlay_sha,
            "labels_database_sha256": sha256_file(label_path), "truth_candidate_injection": False,
            "legacy_cache_modified": False, "all_audited_molecules_present": True,
            "features_storage": "original frozen universes.features compressed blobs; no per-fold feature copies",
            "historical_examples_restored_byte_identically": False, "frozen": True}
        manifest_path = destination / VIEW_MANIFEST
        write_json(manifest_path, manifest)
        files.extend([{"path": str(label_path), "sha256": manifest["labels_database_sha256"]},
                      {"path": str(manifest_path), "sha256": sha256_file(manifest_path)}])
        for filename in ("formula_training_audit.json", "preparation_progress.json"):
            files.append({"path": str(destination / filename), "sha256": sha256_file(destination / filename)})
    aggregate = {"version": SHARED_FORMULA_VIEW_VERSION, "status": "SHARED_FORMULA_VIEWS_FROZEN", "folds": results,
        "files": files, "shared_database_hashed_once": True, "old_shared_database_unchanged": True,
        "shared_namespace_universes": shared_namespace_universes,
        "shared_namespace_status_counts": shared_namespace_status_counts,
        "overlay_unique_universes": overlay_unique_universes,
        "generation_counter_and_seconds_scope": "new observed-only universes generated during this invocation; overlay_unique_universes covers all resumed preparation",
        "truth_candidate_injection": False, "elapsed_seconds": time.monotonic() - started}
    write_json(aggregate_path, aggregate)
    return aggregate


def open_verified_shared_formula_examples(examples_dir, molecules, audit, store, config):
    """Return the legacy-compatible four-tuple backed by a TEMP read-only view."""
    from src.pipeline.stage4_formula_training import STAGE4_FORMULA_VERSION, _pool_digest
    directory = Path(examples_dir)
    manifest_path, labels_path = directory / VIEW_MANIFEST, directory / LABEL_DATABASE
    _frozen_file(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("version") != SHARED_FORMULA_VIEW_VERSION or manifest.get("frozen") is not True
            or manifest.get("truth_candidate_injection") is not False or manifest.get("legacy_cache_modified") is not False
            or manifest.get("raw_train_sha256") != store.manifest["raw_sha256"]
            or manifest.get("observed_cache_manifest_sha256") != sha256_file(store.root / "manifest.json")):
        raise ValueError("Compact shared formula manifest is not a frozen matching dataset")
    if any(manifest.get("audit", {}).get(name) != audit.get(name) or name not in audit for name in AUDIT_FIELDS):
        raise ValueError("Compact formula labels belong to a different audited fold")
    if (manifest.get("preparation_config") != {name: getattr(config, name) for name in PREPARATION_FIELDS}
            or manifest.get("timstof_weight") != config.timstof_weight):
        raise ValueError("Compact formula preparation differs from requested settings")
    namespace, payload = _universe_cache_namespace(store, config)
    if namespace != manifest.get("namespace") or payload != manifest.get("namespace_payload"):
        raise ValueError("Compact formula generation namespace differs")
    legacy = _legacy_binding(Path(manifest["legacy"]["manifest_path"]).parent, audit, config, store.manifest["raw_sha256"], namespace)
    if legacy != manifest["legacy"]:
        raise ValueError("Legacy formula archive/cleanup binding changed")
    paths = {"labels": labels_path, "shared": Path(manifest["shared_database_path"]),
             "overlay": Path(manifest["overlay_database_path"])}
    expected = {"labels": manifest["labels_database_sha256"], "shared": manifest["shared_database_sha256"],
                "overlay": manifest["overlay_database_sha256"]}
    entities = {}
    for name, path in paths.items():
        entities[name] = _frozen_file(path)
        if sha256_file(path) != expected[name] or _entity(path) != entities[name]:
            raise ValueError("Frozen compact formula source file hash differs: " + name)
    connection = _readonly(labels_path)
    try:
        connection.create_function("formula_keys_from_candidates", 1, _formula_keys, deterministic=True)
        for alias in ("shared", "overlay"):
            uri = "file:" + quote(str(paths[alias].resolve()), safe="/") + "?mode=ro&immutable=1"
            connection.execute("ATTACH DATABASE ? AS " + alias, (uri,))
            row = connection.execute("SELECT payload FROM " + alias + ".namespaces WHERE namespace=?", (namespace,)).fetchone()
            if row != (payload,):
                raise ValueError("Attached formula namespace differs")
        # UNION ALL source predicates prevent duplicate rows when the same
        # observed digest exists in both databases.  PK joins avoid full scans.
        pieces = []
        for alias in ("shared", "overlay"):
            pieces.append("SELECT l.key,l.row_ids,formula_keys_from_candidates(u.candidates) AS formula_keys,u.features,l.target,l.weight,l.status,u.diagnostics FROM main.labels l JOIN " + alias + ".universes u ON u.namespace='" + namespace + "' AND u.observed_digest=l.observed_digest AND u.payload_sha256=l.payload_sha256 WHERE l.universe_source='" + alias + "'")
        connection.execute("CREATE TEMP VIEW examples AS " + " UNION ALL ".join(pieces))
        connection.execute("PRAGMA query_only=ON")
        by_key = {molecule.key: molecule for molecule in molecules}
        if len(by_key) != len(molecules):
            raise ValueError("Actual formula training keys are not unique")
        seen, eligible, used, counts = set(), [], set(), Counter()
        for key, serialized_rows, target, status in connection.execute("SELECT key,row_ids,target,status FROM examples ORDER BY key"):
            if key in seen or key not in by_key:
                raise ValueError("Compact view has a duplicated/out-of-audit key")
            seen.add(key)
            rows = json.loads(serialized_rows)
            if rows != selected_formula_rows(by_key[key], config):
                raise ValueError("Compact formula spectrum rows differ from exact legacy seed selection")
            counts[status] += 1
            if status == "ok" and type(target) is int and target >= 0:
                eligible.append(key)
                used.update(rows)
        if seen != set(by_key) or not eligible:
            raise ValueError("Compact view lost audited rows or contains no eligible independent truths")
        binding = {"version": STAGE4_FORMULA_VERSION, "storage_format": SHARED_FORMULA_VIEW_VERSION,
            "example_manifest_sha256": sha256_file(manifest_path), "sqlite_sha256": expected["labels"],
            "sqlite_hash_scope": "new compact per-fold supervised labels, not the historically deleted examples database",
            "sqlite_entity": entities, "source_database_paths": {name: str(path.resolve()) for name, path in paths.items()},
            "source_database_sha256": expected, "namespace": namespace,
            "legacy_example_manifest_sha256": legacy["manifest_sha256"],
            "legacy_cleanup_receipt_sha256": legacy["cleanup_receipt_sha256"],
            "legacy_checkpoint_sha256": legacy["checkpoint_sha256"],
            "historical_deleted_examples_sqlite_sha256": legacy["historical_deleted_sqlite_sha256"],
            "eligible_pool_sha256": _pool_digest(eligible), "eligible_training_molecules": len(eligible),
            "audited_training_molecules": len(molecules), "eligible_observed_spectra": len(used),
            "not_optimized_due_to_independent_universe_miss_or_failure": len(molecules) - len(eligible),
            "cache_status_counts": dict(counts), "adopted_preparation_fields": {},
            "spectrum_selection": "exact legacy seed-bound observed rows; no label-dependent generation or spectrum rotation",
            "truth_candidate_injection": False, "legacy_cache_modified": False,
            "historical_examples_restored_byte_identically": False}
        return connection, eligible, config, binding
    except BaseException:
        connection.close()
        raise


def verify_shared_formula_entities(binding):
    for name, path in binding["source_database_paths"].items():
        if _frozen_file(path) != binding["sqlite_entity"][name]:
            raise ValueError("Frozen shared formula cache changed during optimization: " + name)


def legacy_shared_warmstart_manifest(binding, checkpoint_path):
    """Allow old own-fold weights without pretending the new cache is old bytes."""
    if sha256_file(checkpoint_path) != binding["legacy_checkpoint_sha256"]:
        raise ValueError("Compact cache warm-start checkpoint differs from the verified legacy cleanup receipt")
    return binding["legacy_example_manifest_sha256"]
