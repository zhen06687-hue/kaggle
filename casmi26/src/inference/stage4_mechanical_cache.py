"""Process-shared exact chemistry bytes and model-bound query/candidate scores.

These working-directory caches are not deployable learned assets.  Mechanical
records contain only the existing graph helper's bytes.  Scores additionally
bind the actual model/index/calibration/runtime, observed spectrum digest and
candidate representation; an official key alone is never a score-cache key.
"""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import sqlite3
import tempfile

import numpy as np

GRAPH_FORMAT = "casmi26-stage4-shared-graph-cache-v1"
SCORE_FORMAT = "casmi26-stage4-query-candidate-score-cache-v2"
CHANNELS = ("cosine", "fp_logodds", "fp_loglikelihood", "fp_soft_tanimoto", "fp_soft_cosine")
SOURCE11_BINDING_SHA256 = "a102cac4f93c01f47521c1048503e7aa8841144b061dd108a4c801475d26186b"
SOURCE11_RUNTIME_SHA256 = "a21749608d5c41800dca8170371aa7411564aa3f996c2aa5c333527dd4a33c99"
SOURCE11_SCORE_CACHE_SHA256 = "825b83d24bdcb206d37fb43b07abe0dfa820b6bac566a3e41f7eae0ed0c5d7f9"


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _safe_directory(root, *, create=True):
    root = Path(root).absolute()
    for parent in (root, *root.parents):
        if parent.is_symlink():
            raise ValueError("Cache directories cannot be symlinked")
    if create:
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not root.is_dir():
        raise ValueError("Cache root must be a directory")
    return root


@contextmanager
def _lock(path):
    path = Path(path)
    _safe_directory(path.parent)
    if path.is_symlink():
        raise ValueError("Cache lock cannot be symlinked")
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _immutable_json(path, value):
    path = Path(path)
    wanted = (_json(value) + "\n").encode()
    if path.is_symlink():
        raise ValueError("Cache manifest cannot be symlinked")
    if path.exists():
        if path.read_bytes() != wanted:
            raise ValueError("Cache source/algorithm binding mismatch")
        return
    fd, temp = tempfile.mkstemp(prefix=".binding-", suffix=".pending", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            os.fchmod(stream.fileno(), 0o600)
            stream.write(wanted); stream.flush(); os.fsync(stream.fileno())
        try:
            os.link(temp, path)
        except FileExistsError:
            if path.is_symlink() or path.read_bytes() != wanted:
                raise ValueError("Cache source/algorithm binding mismatch")
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(temp).unlink(missing_ok=True)


def graph_source_binding():
    from src.data.stage3_graph_cache import source_bindings
    # Bind the exact mechanical adapter, not the independent score-cache code:
    # changing score provenance or a model namespace cannot invalidate otherwise
    # byte-identical RDKit graph preparation shared across folds.
    implementation = "\n".join(inspect.getsource(function) for function in
        (graph_source_binding, _build_graph, MechanicalGraphCache, _safe_directory,
         _lock, _immutable_json, _json, _digest))
    return {"format": GRAPH_FORMAT, "mechanical": source_bindings(),
            "adapter_source_sha256": hashlib.sha256(implementation.encode()).hexdigest(),
            "require_single_component": False, "allow_unknown_elements": True,
            "learned_outputs": False, "query_or_view_labels_used": False}


def _build_graph(text, schema):
    from rdkit import rdBase
    from src.models.jestr_mist_retriever import _immutable_molecular_features
    # This is the unchanged normalization/tautomer enumeration.  Suppression
    # changes diagnostics only; neither its limits nor its products are changed.
    with rdBase.BlockLogs():
        # The persistent single-flight store already owns reuse.  Avoid keeping
        # a second 32k graph-byte LRU in each of twenty CPU workers.
        return _immutable_molecular_features.__wrapped__(text, False, True, schema)


class MechanicalGraphCache:
    """Single-flight graph preparation with immutable SHA-checked SQLite rows.

    Workers open this independently; only descriptors cross their IPC channel.
    A GPU parent calls ``get_many`` after the CPU workers prepared a finalized
    candidate pool.  Missing records fail closed instead of silently doing slow
    chemistry in the GPU process.  Construction itself performs no chemistry.
    """
    def __init__(self, root, *, source_binding=None, readonly=False):
        if type(readonly) is not bool:
            raise ValueError("Graph cache readonly flag must be boolean")
        self.root = _safe_directory(root, create=not readonly)
        self.readonly = readonly
        self.binding = graph_source_binding()
        if source_binding is not None and source_binding != self.binding:
            raise ValueError("Expected mechanical source binding differs")
        self.binding_sha256 = _digest(self.binding)
        self.schema = self.binding["mechanical"]["graph_feature_schema"]
        from src.data.stage3_graph_cache import GraphByteCache
        from src.data.stage3_graph_cache import DATABASE_NAME
        for suffix in ("", "-wal", "-shm", "-journal"):
            if (self.root / (DATABASE_NAME + suffix)).is_symlink():
                raise ValueError("Graph cache database and journals cannot be symlinked")
        manifest = self.root / "mechanical_cache_manifest.json"
        if readonly:
            if manifest.is_symlink() or not manifest.is_file() or json.loads(manifest.read_text()) != self.binding:
                raise ValueError("Mechanical cache source manifest is missing or differs")
            self.cache = GraphByteCache(self.root, read_only=True)
        else:
            with _lock(self.root / ".initialize.lock"):
                _immutable_json(manifest, self.binding)
                self.cache = GraphByteCache(self.root, read_only=False)
                self.cache.connection.execute("PRAGMA synchronous=FULL")
        self.prepared = self.reused = self.loaded = 0

    def _key(self, text):
        from src.data.stage3_graph_cache import _input_record
        return _input_record(text, False, True, self.schema)[0].hex()

    def _descriptor(self, text, value):
        from src.data.stage3_graph_cache import _encode
        payload = _encode(value)
        return {"format": GRAPH_FORMAT, "key_sha256": self._key(text),
                "source_binding_sha256": self.binding_sha256,
                "payload_sha256": hashlib.sha256(payload).hexdigest(),
                "size_bytes": len(payload), "node_count": value[0], "edge_count": value[2]}

    def prepare_many(self, smiles):
        if self.readonly:
            raise ValueError("Read-only graph cache cannot prepare missing records")
        descriptors = []
        for text in smiles:
            key = self._key(text)
            with _lock(self.root / ".graph-locks" / key[:2] / (key + ".lock")):
                record = self.cache.get(text, False, True, self.schema)
                if record is None:
                    record = _build_graph(text, self.schema)
                    self.cache.put(text, False, True, self.schema, record)
                    self.prepared += 1
                else:
                    self.reused += 1
            descriptors.append(self._descriptor(text, record))
        return descriptors

    def get_many(self, smiles, descriptors=None):
        smiles = list(smiles)
        if descriptors is not None and len(descriptors) != len(smiles):
            raise ValueError("Graph descriptors changed candidate alignment")
        records = []
        for index, text in enumerate(smiles):
            record = self.cache.get(text, False, True, self.schema)
            if record is None:
                raise KeyError("A finalized external candidate lacks CPU-prepared graph bytes")
            if descriptors is not None and descriptors[index] != self._descriptor(text, record):
                raise ValueError("Prepared graph descriptor source/key/SHA mismatch")
            records.append(record); self.loaded += 1
        return records

    def report(self):
        return {"format": GRAPH_FORMAT, "source_binding_sha256": self.binding_sha256,
                "prepared": self.prepared, "preparation_cache_hits": self.reused,
                "loaded": self.loaded, "read_only": self.readonly,
                "learned_outputs": False, "graph_payload_bytes_passed_through_worker_ipc": 0}

    def clear_builder_memory(self):
        """Release only optional process-local graph bytes after durable puts."""
        from src.models.jestr_mist_retriever import molecular_graph_cache_info, clear_molecular_graph_cache
        before = molecular_graph_cache_info().currsize
        clear_molecular_graph_cache()
        return {"graph_builder_lru_entries_before": before,
                "graph_builder_lru_entries_after": molecular_graph_cache_info().currsize,
                "persistent_graph_records_changed": False}

    def close(self):
        self.cache.close()


class QueryCandidateScoreCache:
    """Persistent per-representation FP32 scores in source/model namespaces.

    ``bind`` chooses a new namespace on any model, calibration, graph, catalogue
    or runtime change.  Old entries remain immutable.  No fold/view label or
    truth key is used to derive scores; view eligibility is checked separately.
    """
    def __init__(self, root, binding=None):
        self.root = _safe_directory(root)
        self.connection = None
        self.binding = self.namespace = None
        self.hits = self.misses = self.writes = 0
        self.source11_connection = None
        self.source11_namespace = self.source11_binding = None
        self.source11_manifest_sha256 = None
        self.source11_hits = 0
        if binding is not None:
            self.bind(binding)

    def bind(self, binding):
        normalized = json.loads(_json(binding))
        implementation = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        namespace = _digest({"format": SCORE_FORMAT, "binding": normalized, "channels": CHANNELS,
                             "cache_implementation_sha256": implementation})
        if self.namespace == namespace:
            return self
        if self.connection is not None:
            self.connection.close()
        self._close_source11()
        directory = _safe_directory(self.root / namespace)
        with _lock(directory / ".initialize.lock"):
            _immutable_json(directory / "score_cache_manifest.json",
                            {"format": SCORE_FORMAT, "binding": normalized, "channels": list(CHANNELS),
                             "cache_implementation_sha256": implementation})
            path = directory / "scores.sqlite3"
            for suffix in ("", "-wal", "-shm", "-journal"):
                if path.with_name(path.name + suffix).is_symlink():
                    raise ValueError("Score database and journals cannot be symlinked")
            connection = sqlite3.connect(path, timeout=30, isolation_level=None)
            connection.execute("PRAGMA busy_timeout=30000")
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute("PRAGMA cache_size=-8192")
            connection.execute("CREATE TABLE IF NOT EXISTS scores(key TEXT PRIMARY KEY,input_json TEXT NOT NULL,payload BLOB NOT NULL,sha256 TEXT NOT NULL,origin_json TEXT NOT NULL) WITHOUT ROWID")
        self.connection, self.binding, self.namespace = connection, normalized, namespace
        return self

    def _close_source11(self):
        if self.source11_connection is not None:
            self.source11_connection.close()
        self.source11_connection = None
        self.source11_namespace = self.source11_binding = None
        self.source11_manifest_sha256 = None

    def configure_source11_adoption(self, compatibility):
        """Read unchanged model scores in their original, exact Source11 namespace.

        This is restricted to the single audited property repair. The caller's
        native-mechanics proof must establish that the overlay changes neither
        model inputs nor learned vectors. No payload or CUDA origin is copied or
        re-attested in the new namespace.
        """
        if self.connection is None:
            raise ValueError("Actual score binding is required before legacy adoption")
        source = compatibility.get("source_binding") if isinstance(compatibility, dict) else None
        if (not isinstance(source, dict) or _digest(source) != SOURCE11_BINDING_SHA256
                or source.get("inference/stage4_runtime.py") != SOURCE11_RUNTIME_SHA256
                or source.get("inference/stage4_mechanical_cache.py") != SOURCE11_SCORE_CACHE_SHA256
                or compatibility.get("catalog_manifest_sha256") != self.binding.get("catalog_manifest_sha256")
                or compatibility.get("embedding_manifest_sha256") != self.binding.get("embedding_manifest_sha256")
                or compatibility.get("mass_overlay_sha256") != self.binding.get("catalogue_properties_overlay_sha256")):
            raise ValueError("Score adoption is restricted to the exact Source11 native-mechanics property repair")
        expected = compatibility.get("manifest_sha256")
        if not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
            raise ValueError("A pinned Source11 compatibility manifest is required")
        old_binding = dict(self.binding)
        old_binding.pop("catalogue_properties_overlay_sha256", None)
        old_binding["runtime_source_sha256"] = SOURCE11_RUNTIME_SHA256
        manifest = {"format": SCORE_FORMAT, "binding": old_binding, "channels": list(CHANNELS),
                    "cache_implementation_sha256": SOURCE11_SCORE_CACHE_SHA256}
        namespace = _digest({"format": SCORE_FORMAT, "binding": old_binding, "channels": CHANNELS,
                             "cache_implementation_sha256": SOURCE11_SCORE_CACHE_SHA256})
        if (self.source11_connection is not None and self.source11_namespace == namespace
                and self.source11_manifest_sha256 == expected):
            return self
        self._close_source11()
        directory = self.root / namespace
        if not directory.exists():
            return self  # An absent prior namespace is a real miss, never fabricated reuse.
        _safe_directory(directory, create=False)
        for name in ("score_cache_manifest.json", "scores.sqlite3", "scores.sqlite3-wal", "scores.sqlite3-shm", "scores.sqlite3-journal"):
            if (directory / name).is_symlink():
                raise ValueError("Legacy score assets must not be symlinks")
        path = directory / "score_cache_manifest.json"
        if not path.is_file() or json.loads(path.read_text()) != manifest:
            raise ValueError("Original Source11 score manifest differs from exact pure-model binding")
        database = directory / "scores.sqlite3"
        if not database.is_file():
            raise ValueError("Original Source11 score database is missing")
        # immutable=1 prevents even SQLite shared-memory/locking writes. It is
        # safe only after every WAL frame has been checkpointed; never silently
        # ignore committed rows in a surviving journal.
        for suffix in ("-wal", "-journal"):
            sidecar = database.with_name(database.name + suffix)
            if sidecar.exists() and sidecar.stat().st_size:
                raise ValueError("Original Source11 scores retain an uncheckpointed journal; immutable adoption refused")
        self.source11_connection = sqlite3.connect(database.as_uri() + "?mode=ro&immutable=1", uri=True, timeout=30)
        self.source11_connection.execute("PRAGMA query_only=ON")
        self.source11_namespace, self.source11_binding = namespace, old_binding
        self.source11_manifest_sha256 = expected
        return self

    def _key(self, observed_digest, candidate):
        if self.connection is None:
            raise ValueError("Score cache must be bound to the actual runtime before use")
        if not isinstance(observed_digest, str) or len(observed_digest) != 64 or any(c not in "0123456789abcdef" for c in observed_digest):
            raise ValueError("Scores require the exact observed-spectrum SHA256")
        description = _json({"observed_sha256": observed_digest, "candidate": candidate})
        return hashlib.sha256(description.encode()).hexdigest(), description

    def _origin_verified(self, origin):
        return (isinstance(origin, dict)
            and origin.get("format") == "casmi26-actual-cuda-score-origin-v1"
            and origin.get("actual_cuda_scoring") is True
            and origin.get("runtime_namespace_sha256") == self.namespace
            and self.binding.get("device_type") == "cuda"
            and origin.get("gpu_name") == self.binding.get("gpu_name")
            and origin.get("fold_checkpoints") == self.binding.get("fold_checkpoints")
            and isinstance(origin.get("fold_checkpoints"), dict)
            and bool(origin["fold_checkpoints"]))

    @staticmethod
    def _row_sha(description, origin_json, payload):
        return hashlib.sha256(description.encode() + b"\0" + origin_json.encode() + b"\0" + payload).hexdigest()

    def get_with_origin(self, observed_digest, candidate):
        key, description = self._key(observed_digest, candidate)
        row = self.connection.execute("SELECT input_json,payload,sha256,origin_json FROM scores WHERE key=?", (key,)).fetchone()
        legacy = False
        if row is None and self.source11_connection is not None:
            row = self.source11_connection.execute("SELECT input_json,payload,sha256,origin_json FROM scores WHERE key=?", (key,)).fetchone()
            legacy = row is not None
        if row is None:
            self.misses += 1
            return None, False
        actual, payload, expected, origin_json = row
        if (not isinstance(actual, str) or type(payload) is not bytes or not isinstance(expected, str)
                or not isinstance(origin_json, str) or actual != description or len(payload) != len(CHANNELS) * 4
                or self._row_sha(actual, origin_json, payload) != expected):
            raise ValueError("Score-cache representation/key/SHA mismatch")
        try:
            origin = json.loads(origin_json)
        except (ValueError, TypeError):
            raise ValueError("Score-cache origin evidence is malformed") from None
        if (not isinstance(origin, dict) or origin.get("format") != "casmi26-actual-cuda-score-origin-v1"
                or type(origin.get("actual_cuda_scoring")) is not bool):
            raise ValueError("Score-cache origin evidence format is unsupported")
        origin_verified = self._origin_verified(origin)
        if legacy:
            origin_verified = (origin.get("actual_cuda_scoring") is True
                and origin.get("runtime_namespace_sha256") == self.source11_namespace
                and self.source11_binding.get("device_type") == "cuda"
                and origin.get("gpu_name") == self.source11_binding.get("gpu_name")
                and origin.get("fold_checkpoints") == self.source11_binding.get("fold_checkpoints")
                and bool(origin.get("fold_checkpoints")))
            if not origin_verified:
                raise ValueError("Original Source11 score lacks its actual unchanged-model CUDA origin")
        if origin.get("actual_cuda_scoring") is True and not origin_verified:
            raise ValueError("Score-cache CUDA origin differs from the bound model/runtime")
        result = np.frombuffer(payload, dtype="<f4").copy()
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite persisted scores")
        self.hits += 1
        self.source11_hits += int(legacy)
        return result, origin_verified

    def get(self, observed_digest, candidate):
        return self.get_with_origin(observed_digest, candidate)[0]

    def put_many(self, records, *, origin=None):
        if self.connection is None:
            raise ValueError("Score cache must be bound to the actual runtime before use")
        origin = {"format": "casmi26-actual-cuda-score-origin-v1", "actual_cuda_scoring": False} if origin is None else dict(origin)
        if (origin.get("format") != "casmi26-actual-cuda-score-origin-v1"
                or type(origin.get("actual_cuda_scoring")) is not bool):
            raise ValueError("Score origin evidence format is unsupported")
        if origin.get("actual_cuda_scoring") is True and not self._origin_verified(origin):
            raise ValueError("Only the exact bound CUDA model/runtime may attest score origin")
        origin_json = _json(origin)
        rows = []
        for observed, candidate, value in records:
            key, description = self._key(observed, candidate)
            array = np.asarray(value, dtype="<f4")
            if array.shape != (len(CHANNELS),) or not np.isfinite(array).all():
                raise ValueError("Only five finite FP32 channel scores may be persisted")
            payload = array.tobytes()
            rows.append((key, description, payload, self._row_sha(description, origin_json, payload), origin_json))
        self.connection.execute("BEGIN IMMEDIATE")
        written = 0
        try:
            for row in rows:
                old = self.connection.execute("SELECT input_json,payload,sha256,origin_json FROM scores WHERE key=?", (row[0],)).fetchone()
                if old is not None:
                    if old != row[1:]:
                        raise ValueError("Refusing to overwrite immutable model scores")
                    continue
                self.connection.execute("INSERT INTO scores VALUES(?,?,?,?,?)", row)
                written += 1
            self.connection.execute("COMMIT")
        except BaseException:
            self.connection.execute("ROLLBACK")
            raise
        self.writes += written
        return written

    def report(self):
        return {"format": SCORE_FORMAT, "namespace_sha256": self.namespace,
                "hits": self.hits, "misses": self.misses, "writes": self.writes,
                "channels": list(CHANNELS), "working_directory_only": True,
                "source11_adoption": {"read_only": True, "hits": self.source11_hits,
                    "original_namespace_sha256": self.source11_namespace,
                    "compatibility_manifest_sha256": self.source11_manifest_sha256,
                    "original_payloads_copied_or_relabelled": False}}

    def close(self):
        if self.source11_connection is not None:
            self.source11_connection.close(); self.source11_connection = None
        if self.connection is not None:
            self.connection.close(); self.connection = None


ScoreCache = QueryCandidateScoreCache
