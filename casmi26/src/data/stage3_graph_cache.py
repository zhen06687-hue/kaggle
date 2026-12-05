"""Immutable, source-bound CPU graph bytes shared across independent processes.

Only the existing mechanical helper's output is stored. There are no model
parameters, learned embeddings, labels, fold memberships, or CUDA objects here.
SQLite WAL permits a bounded prebuild writer alongside read-only trainers.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import inspect
import json
import multiprocessing
import os
from pathlib import Path
import sqlite3
import struct

FORMAT = "casmi26-mechanical-graph-bytes-v1"
DATABASE_NAME = "graph_bytes.sqlite3"
_MAGIC = b"CS26GR01"
_HEADER = struct.Struct("<8sQQ")
_PACKED_FINGERPRINT_BYTES = (4263 + 7) // 8
MAX_RECORD_BYTES = 64 * 1024 * 1024


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def source_bindings():
    """Bind exact mechanical implementation, schema, and pinned RDKit runtime."""
    from src.chemistry.official_identity import EXPECTED_RDKIT_VERSION, assert_rdkit_version
    from src.models.jestr_mist_retriever import GRAPH_FEATURE_SCHEMA_VERSION, _immutable_molecular_features
    assert_rdkit_version()
    helper = _immutable_molecular_features.__wrapped__
    return {"format": FORMAT, "graph_feature_schema": GRAPH_FEATURE_SCHEMA_VERSION,
            "rdkit_version": EXPECTED_RDKIT_VERSION,
            "helper_source_sha256": hashlib.sha256(inspect.getsource(helper).encode()).hexdigest(),
            "cache_implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "learned_features": False, "fold_roles_used": False}


def _input_record(text, require_single_component, allow_unknown_elements, schema):
    if not isinstance(text, str) or not text:
        raise ValueError("Graph cache requires an exact nonempty SMILES string")
    if type(require_single_component) is not bool or type(allow_unknown_elements) is not bool:
        raise ValueError("Graph cache policy flags must be booleans")
    description = _json({"smiles": text, "require_single_component": require_single_component,
                         "allow_unknown_elements": allow_unknown_elements, "schema": schema})
    return hashlib.sha256(description.encode()).digest(), description


def _encode(features):
    if not isinstance(features, tuple) or len(features) != 6:
        raise ValueError("Invalid immutable graph feature record")
    n, nodes, e, edges, bonds, fingerprint = features
    if type(n) is not int or n < 1 or type(e) is not int or e < 0:
        raise ValueError("Invalid graph node/edge counts")
    values = (nodes, edges, bonds, fingerprint)
    if any(type(value) is not bytes for value in values):
        raise ValueError("Graph cache accepts immutable bytes only")
    if tuple(map(len, values)) != (n * 32 * 4, e * 2 * 8, e * 8 * 4, _PACKED_FINGERPRINT_BYTES):
        raise ValueError("Graph feature byte lengths disagree with schema")
    payload = _HEADER.pack(_MAGIC, n, e) + b"".join(values)
    if len(payload) > MAX_RECORD_BYTES:
        raise ValueError("Graph feature record exceeds size budget")
    return payload


def _decode(payload):
    if type(payload) is not bytes or not _HEADER.size <= len(payload) <= MAX_RECORD_BYTES:
        raise ValueError("Invalid graph cache payload size")
    magic, n, e = _HEADER.unpack_from(payload)
    if magic != _MAGIC or not n:
        raise ValueError("Invalid graph cache payload header")
    sizes = (n * 32 * 4, e * 2 * 8, e * 8 * 4, _PACKED_FINGERPRINT_BYTES)
    if _HEADER.size + sum(sizes) != len(payload):
        raise ValueError("Graph cache payload does not match declared shape")
    cursor, values = _HEADER.size, []
    for size in sizes:
        values.append(payload[cursor:cursor + size])
        cursor += size
    return n, values[0], e, values[1], values[2], values[3]


class GraphByteCache:
    """Per-connection bounded SQLite cache; every returned row is hash-checked.

    The directory can be shared by readers and prebuild processes. Record
    inserts are immutable: an existing value must be byte-identical. No pickle
    deserialization or learned tensors are involved.
    """
    def __init__(self, directory, *, read_only=False):
        if type(read_only) is not bool:
            raise ValueError("read_only must be a boolean")
        self.directory = Path(directory).resolve()
        self.path = self.directory / DATABASE_NAME
        self.read_only = read_only
        self.bindings = source_bindings()
        self.hits = self.misses = self.writes = 0
        if not read_only:
            self.directory.mkdir(parents=True, exist_ok=True)
        elif not self.path.is_file():
            raise ValueError("Graph cache is missing; run build_stage3_graph_cache.py first")
        address = self.path.as_uri() + "?mode=ro" if read_only else str(self.path)
        self.connection = sqlite3.connect(address, uri=read_only, timeout=30, isolation_level=None)
        try:
            self.connection.execute("PRAGMA busy_timeout=30000")
            self.connection.execute("PRAGMA cache_size=-16384")
            self.connection.execute("PRAGMA temp_store=FILE")
            if read_only:
                self.connection.execute("PRAGMA query_only=ON")
            else:
                self.connection.execute("PRAGMA journal_mode=WAL")
                self.connection.execute("PRAGMA synchronous=NORMAL")
                self.connection.execute("CREATE TABLE IF NOT EXISTS metadata(name TEXT PRIMARY KEY,value TEXT NOT NULL) WITHOUT ROWID")
                self.connection.execute("CREATE TABLE IF NOT EXISTS graphs(key BLOB PRIMARY KEY,input_json TEXT NOT NULL,payload BLOB NOT NULL,sha256 TEXT NOT NULL) WITHOUT ROWID")
            if not read_only:
                with self.transaction():
                    self.connection.execute("INSERT OR IGNORE INTO metadata VALUES('bindings',?)", (_json(self.bindings),))
            row = self.connection.execute("SELECT value FROM metadata WHERE name='bindings'").fetchone()
            if row is None or json.loads(row[0]) != self.bindings:
                raise ValueError("Graph cache helper/schema/RDKit/source binding mismatch")
        except BaseException:
            self.connection.close()
            raise

    @contextmanager
    def transaction(self):
        if self.read_only:
            raise ValueError("Graph cache was opened read-only")
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.connection.execute("COMMIT")
        except BaseException:
            self.connection.execute("ROLLBACK")
            raise

    def _key(self, text, require_single_component, allow_unknown_elements, schema):
        if schema != self.bindings["graph_feature_schema"]:
            raise ValueError("Graph cache schema mismatch")
        return _input_record(text, require_single_component, allow_unknown_elements, schema)

    def get(self, text, require_single_component, allow_unknown_elements, schema):
        key, description = self._key(text, require_single_component, allow_unknown_elements, schema)
        row = self.connection.execute("SELECT input_json,payload,sha256 FROM graphs WHERE key=?", (key,)).fetchone()
        if row is None:
            self.misses += 1
            return None
        actual_input, payload, sha = row
        if actual_input != description or hashlib.sha256(payload).hexdigest() != sha:
            raise ValueError("Graph cache record key/hash mismatch")
        result = _decode(payload)
        self.hits += 1
        return result

    def put_many(self, records):
        """Atomically insert one bounded batch, rejecting collisions/corruption."""
        prepared = []
        for text, single, unknown, schema, features in records:
            key, description = self._key(text, single, unknown, schema)
            payload = _encode(features)
            prepared.append((key, description, payload, hashlib.sha256(payload).hexdigest()))
        written = 0
        with self.transaction():
            for row in prepared:
                existing = self.connection.execute("SELECT input_json,payload,sha256 FROM graphs WHERE key=?", (row[0],)).fetchone()
                if existing is not None:
                    if existing != row[1:]:
                        raise ValueError("Refusing to overwrite an immutable graph cache record")
                    continue
                self.connection.execute("INSERT INTO graphs VALUES(?,?,?,?)", row)
                written += 1
        self.writes += written
        return written

    def put(self, text, require_single_component, allow_unknown_elements, schema, features):
        return self.put_many([(text, require_single_component, allow_unknown_elements, schema, features)])

    def stats(self):
        return {"hits": self.hits, "misses": self.misses, "writes": self.writes,
                "read_only": self.read_only, "directory": str(self.directory)}

    def close(self):
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _build_graph_batch(arguments):
    """Worker returns only exact helper output; parent owns all SQLite writes."""
    from src.models.jestr_mist_retriever import _immutable_molecular_features
    from rdkit import rdBase
    texts, single, unknown, schema = arguments
    results = []
    for text in texts:
        try:
            # Suppress diagnostics only, keeping default Canonicalize and the
            # exact helper output unchanged; progress remains visible to users.
            with rdBase.BlockLogs():
                features = _immutable_molecular_features.__wrapped__(text, single, unknown, schema)
            results.append((text, features, None))
        except (ValueError, RuntimeError, TypeError) as error:
            results.append((text, None, type(error).__name__))
    return results


def build_graph_cache(metadata_path, output, *, workers=8, smiles_column="normalized_smiles",
                      batch_size=16, input_batch_size=8192, require_single_component=False,
                      allow_unknown_elements=True, progress_interval=1000):
    """Stream a single structure column, disk-dedup, and prebuild with bounded jobs.

    Only exact SMILES strings are selected from metadata; labels and fold roles
    are not read. A SQLite input queue avoids an unbounded Python set/future list.
    Invalid/charged structures are reported and left uncached. A later training
    request still runs the exact helper and fails normally for invalid inputs.
    """
    import pyarrow.parquet as pq
    from src.utils.artifacts import sha256_file
    if any(type(value) is not int or value < 1 for value in (workers, batch_size, input_batch_size, progress_interval)):
        raise ValueError("Positive worker, batch and progress limits required")
    if type(require_single_component) is not bool or type(allow_unknown_elements) is not bool:
        raise ValueError("Graph cache policy flags must be booleans")
    metadata_path = Path(metadata_path)
    if smiles_column not in pq.read_schema(metadata_path).names:
        raise ValueError("Metadata lacks the requested SMILES column")
    metadata_sha = sha256_file(metadata_path)
    counts = Counter()
    failures = Counter()
    with GraphByteCache(output) as cache:
        cache.connection.execute("CREATE TABLE IF NOT EXISTS build_inputs(metadata_sha TEXT NOT NULL,input TEXT NOT NULL,PRIMARY KEY(metadata_sha,input)) WITHOUT ROWID")
        for batch in pq.ParquetFile(metadata_path).iter_batches(columns=[smiles_column], batch_size=input_batch_size):
            values = batch.column(0).to_pylist()
            records = [(metadata_sha, text) for text in values if isinstance(text, str) and text]
            with cache.transaction():
                cache.connection.executemany("INSERT OR IGNORE INTO build_inputs VALUES(?,?)", records)
        total = cache.connection.execute("SELECT count(*) FROM build_inputs WHERE metadata_sha=?", (metadata_sha,)).fetchone()[0]
        if not total:
            raise ValueError("No nonempty structure strings to prebuild")
        schema = cache.bindings["graph_feature_schema"]

        def pending_batches():
            previous = None
            queued = []
            while True:
                if previous is None:
                    rows = cache.connection.execute("SELECT input FROM build_inputs WHERE metadata_sha=? ORDER BY input LIMIT ?", (metadata_sha, input_batch_size)).fetchall()
                else:
                    rows = cache.connection.execute("SELECT input FROM build_inputs WHERE metadata_sha=? AND input>? ORDER BY input LIMIT ?", (metadata_sha, previous, input_batch_size)).fetchall()
                if not rows:
                    break
                previous = rows[-1][0]
                for (text,) in rows:
                    if cache.get(text, require_single_component, allow_unknown_elements, schema) is not None:
                        counts["already_cached"] += 1
                        continue
                    queued.append(text)
                    if len(queued) == batch_size:
                        yield queued
                        queued = []
            if queued:
                yield queued

        def accept(results):
            records = []
            for text, features, failure in results:
                counts["processed"] += 1
                if failure:
                    failures[failure] += 1
                    counts["invalid"] += 1
                else:
                    records.append((text, require_single_component, allow_unknown_elements, schema, features))
                    counts["valid"] += 1
            if records:
                cache.put_many(records)
            if counts["processed"] // progress_interval != (counts["processed"] - len(results)) // progress_interval:
                print(json.dumps({"event": "graph_cache_prebuild", "unique_inputs": total, **dict(counts)}), flush=True)

        batches = iter(pending_batches())
        if workers == 1:
            for texts in batches:
                accept(_build_graph_batch((texts, require_single_component, allow_unknown_elements, schema)))
        else:
            # Spawn avoids inheriting OpenMP/PyTorch/SQLite state into CPU workers.
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as executor:
                inflight = set()
                exhausted = False
                while inflight or not exhausted:
                    while len(inflight) < workers * 2 and not exhausted:
                        try:
                            texts = next(batches)
                        except StopIteration:
                            exhausted = True
                            break
                        inflight.add(executor.submit(_build_graph_batch,
                            (texts, require_single_component, allow_unknown_elements, schema)))
                    if inflight:
                        completed, inflight = wait(inflight, return_when=FIRST_COMPLETED)
                        for future in completed:
                            accept(future.result())
        manifest = {"format": FORMAT, "source_bindings": cache.bindings,
                    "metadata_sha256": metadata_sha, "smiles_column": smiles_column,
                    "unique_inputs": total, "workers": workers, "counts": dict(counts),
                    "invalid_error_classes": dict(failures),
                    "require_single_component": require_single_component,
                    "allow_unknown_elements": allow_unknown_elements,
                    "learned_features": False, "fold_roles_used": False,
                    "created_at_utc": datetime.now(timezone.utc).isoformat()}
        if counts["already_cached"] + counts["processed"] != total:
            raise ValueError("Graph cache prebuild did not account for every exact input")
        # No long-lived read transaction is held, so WAL growth remains bounded.
        cache.connection.execute("PRAGMA wal_checkpoint(PASSIVE)")
        target = Path(output) / "prebuild_manifest.json"
        temporary = target.with_name(target.name + f".{os.getpid()}.pending")
        temporary.write_text(json.dumps(manifest, indent=2) + "\n")
        temporary.replace(target)
        return manifest
