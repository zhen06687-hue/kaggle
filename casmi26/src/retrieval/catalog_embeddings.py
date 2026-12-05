"""Stream production catalogue embeddings from exact mechanical graph bytes.

Workers never receive model weights or CUDA tensors. Only complete, immutable,
source-bound row shards may be resumed; learned embeddings are release assets,
not a mechanical cache shared by OOF models.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import time

FORMAT = "casmi26-production-catalogue-embeddings-v1"
_WORKER_BINDING = None
_WORKER_GRAPH_CACHE = None


def _sha(path):
    from src.utils.artifacts import sha256_file
    return sha256_file(Path(path))


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _atomic_json(path, value):
    path = Path(path)
    if path.is_symlink():
        raise ValueError("Owned embedding artifacts cannot be symlinks")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="." + path.name, suffix=".pending", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _read(path):
    return json.loads(Path(path).read_text())


def _worker_init(binding, graph_cache=None):
    # Spawned children import this stdlib-only module before the initializer.
    # They cannot initialize CUDA or inherit the parent model/context.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    from src.data.stage3_graph_cache import source_bindings
    if source_bindings() != binding:
        raise ValueError("Embedding worker mechanical source binding mismatch")
    global _WORKER_BINDING
    _WORKER_BINDING = _digest(binding)
    global _WORKER_GRAPH_CACHE
    _WORKER_GRAPH_CACHE = None
    if graph_cache is not None:
        from src.data.stage3_graph_cache import GraphByteCache
        _WORKER_GRAPH_CACHE = GraphByteCache(graph_cache, read_only=True)


def _graph_worker(rows):
    from rdkit import rdBase
    from src.models.jestr_mist_retriever import _immutable_molecular_features, GRAPH_FEATURE_SCHEMA_VERSION
    values = []
    for index, key, text in rows:
        features = None
        if _WORKER_GRAPH_CACHE is not None:
            features = _WORKER_GRAPH_CACHE.get(text, False, True, GRAPH_FEATURE_SCHEMA_VERSION)
        with rdBase.BlockLogs():
            if features is None:
                features = _immutable_molecular_features.__wrapped__(
                    text, False, True, GRAPH_FEATURE_SCHEMA_VERSION)
        values.append((index, key, hashlib.sha256(text.encode()).hexdigest(), features))
    return _WORKER_BINDING, values


def assemble_graph_bytes(records, *, device="cpu"):
    """Allocate the same caller-owned tensors as frozen molecular_graph_batch."""
    import numpy as np
    import torch
    if not records:
        raise ValueError("A nonempty graph byte batch is required")
    nodes, edges, bonds, assignments, fingerprints, offset = [], [], [], [], [], 0
    for graph_index, record in enumerate(records):
        if not isinstance(record, tuple) or len(record) != 6:
            raise ValueError("Invalid mechanical graph tuple")
        n, node_bytes, e, edge_bytes, bond_bytes, packed = record
        if (type(n) is not int or n < 1 or type(e) is not int or e < 0
                or any(type(value) is not bytes for value in (node_bytes, edge_bytes, bond_bytes, packed))
                or tuple(map(len, (node_bytes, edge_bytes, bond_bytes, packed)))
                   != (n * 32 * 4, e * 2 * 8, e * 8 * 4, 533)):
            raise ValueError("Mechanical graph bytes disagree with the frozen feature schema")
        node = np.frombuffer(node_bytes, dtype="<f4").reshape(n, 32)
        edge = np.frombuffer(edge_bytes, dtype="<i8").reshape(e, 2)
        bond = np.frombuffer(bond_bytes, dtype="<f4").reshape(e, 8)
        if not np.isfinite(node).all() or not np.isfinite(bond).all() or (e and (edge.min() < 0 or edge.max() >= n)):
            raise ValueError("Invalid mechanical graph values")
        nodes.append(node)
        edges.append(edge + offset)
        bonds.append(bond)
        assignments.append(np.full(n, graph_index, dtype=np.int64))
        fingerprints.append(np.unpackbits(np.frombuffer(packed, dtype=np.uint8), bitorder="little", count=4263))
        offset += n
    return {"node_features": torch.tensor(np.concatenate(nodes), dtype=torch.float32, device=device),
            "edge_index": torch.tensor(np.concatenate(edges).T.copy(), dtype=torch.long, device=device),
            "edge_features": torch.tensor(np.concatenate(bonds), dtype=torch.float32, device=device),
            "batch": torch.tensor(np.concatenate(assignments), dtype=torch.long, device=device),
            "fingerprints": torch.tensor(np.stack(fingerprints), dtype=torch.float32, device=device)}


def _rows(database, start, stop):
    return [(index, bytes(database.keys[index]), database.smiles(index)) for index in range(start, stop)]


def _input_digest(rows):
    digest = hashlib.sha256()
    for index, key, text in rows:
        encoded = text.encode()
        digest.update(index.to_bytes(8, "little"))
        digest.update(key)
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return digest.hexdigest()


def verify_worker_result(result, expected, binding_digest):
    source, values = result
    if source != binding_digest or len(values) != len(expected):
        raise ValueError("Embedding worker source/count mismatch")
    features = []
    for row, (index, key, text) in zip(values, expected):
        if (len(row) != 4 or row[:3] != (index, key, hashlib.sha256(text.encode()).hexdigest())):
            raise ValueError("Embedding worker row/key/input order mismatch")
        features.append(row[3])
    return features


def _feature_batches(database, start, stop, batch_size, executor, max_pending, binding_digest):
    pending, cursor = deque(), start
    while cursor < stop or pending:
        while cursor < stop and len(pending) < max_pending:
            rows = _rows(database, cursor, min(stop, cursor + batch_size))
            pending.append((executor.submit(_graph_worker, rows), rows))
            cursor += len(rows)
        future, rows = pending.popleft()
        # Ordered consumption preserves the catalogue even when workers finish
        # out of order. At most max_pending bounded batches are submitted.
        yield rows, verify_worker_result(future.result(), rows, binding_digest)


def preserve_cv_manifest(database_directory, copy_path, cv_report, *, allow_attached=False):
    """Keep exact pre-embedding bytes and bind them to the actual CV catalogue."""
    current_path = Path(database_directory) / "manifest.json"
    current = _read(current_path)
    copy_path = Path(copy_path)
    if copy_path.is_symlink() or copy_path.resolve() == current_path.resolve():
        raise ValueError("The preserved CV manifest must be a separate regular file")
    expected = _read(cv_report).get("candidate_db_manifest_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError("CV report lacks its candidate catalogue manifest digest")
    if not copy_path.exists():
        if current.get("embeddings") is not None or _sha(current_path) != expected:
            raise ValueError("Cannot preserve an unrelated or already embedded CV catalogue")
        copy_path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".candidate_cv_", suffix=".pending", dir=copy_path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(current_path.read_bytes())
                stream.flush()
                os.fsync(stream.fileno())
            # An exclusive link publishes all bytes atomically without ever
            # overwriting a concurrently created preserved manifest.
            os.link(temporary, copy_path)
        finally:
            Path(temporary).unlink(missing_ok=True)
    if _sha(copy_path) != expected:
        raise ValueError("Preserved CV catalogue manifest does not match completed evaluation")
    original = _read(copy_path)
    if original.get("embeddings") is not None or "embeddings.npy" in original.get("files", {}):
        raise ValueError("CV manifest must describe the catalogue before production embeddings")
    structural = json.loads(json.dumps(current))
    structural["embeddings"] = None
    structural.get("files", {}).pop("embeddings.npy", None)
    if structural != original:
        raise ValueError("Current catalogue structural assets differ from its CV manifest")
    if current.get("embeddings") is not None and not allow_attached:
        raise ValueError("Catalogue is already embedded; resume its matching completed job explicitly")
    return expected, current.get("embeddings") is not None


def _shard_name(start, stop):
    return f"rows_{start:012d}_{stop:012d}"


def _validate_vectors(path, rows):
    import numpy as np
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    if values.shape != (rows, 256) or values.dtype != np.dtype("<f2"):
        raise ValueError("Embedding shard must contain row-aligned float16 256D vectors")
    for start in range(0, rows, 8192):
        block = np.asarray(values[start:start + 8192], dtype=np.float32)
        if not np.isfinite(block).all() or np.any(np.abs(np.linalg.norm(block, axis=1) - 1) > 2e-3):
            raise ValueError("Embedding shard contains nonfinite or non-normalized vectors")


def _shard_proof(database, start, stop, binding):
    return {"format": FORMAT, "binding_sha256": binding, "start": start, "stop": stop,
            "row_keys_sha256": hashlib.sha256(database.keys[start:stop].tobytes()).hexdigest(),
            "row_inputs_sha256": _input_digest(_rows(database, start, stop))}


def validated_shards(directory, database, binding, shard_rows, *, resume):
    """Reject committed corruption; discard only known uncommitted local files."""
    directory = Path(directory)
    if directory.is_symlink():
        raise ValueError("Owned embedding shard directory cannot be a symlink")
    directory.mkdir(parents=True, exist_ok=True)
    if any(path.is_symlink() for path in directory.iterdir()):
        raise ValueError("Owned embedding shard artifacts cannot be symlinks")
    expected_files, completed, gap = set(), [], False
    for start in range(0, len(database), shard_rows):
        stop = min(len(database), start + shard_rows)
        name = _shard_name(start, stop)
        data, proof = directory / (name + ".npy"), directory / (name + ".json")
        temporary = directory / ("." + name + ".pending.npy")
        expected_files.update({data.name, proof.name, temporary.name})
        if resume:
            temporary.unlink(missing_ok=True)
            for partial_proof in directory.glob("." + name + ".json*.pending"):
                if partial_proof.is_file():
                    partial_proof.unlink()
        if not proof.exists():
            if data.exists():
                if not resume:
                    raise ValueError("Uncommitted embedding shard requires explicit resume or a new output")
                data.unlink()  # A data file alone never establishes completion.
            gap = True
            continue
        if gap or not data.is_file():
            raise ValueError("Committed embedding shards are missing or not contiguous")
        item = _read(proof)
        expected = _shard_proof(database, start, stop, binding)
        if any(item.get(key) != value for key, value in expected.items()) or item.get("sha256") != _sha(data):
            raise ValueError("Embedding shard hash/source/row binding mismatch")
        _validate_vectors(data, stop - start)
        completed.append((start, stop, data))
    if any(path.name not in expected_files for path in directory.iterdir()):
        raise ValueError("Unexpected files in owned embedding shard directory")
    return completed


def _write_shard(database, start, stop, output, binding, molecular, device, executor,
                 batch_size, max_pending, mechanical_digest, progress):
    import numpy as np
    import torch
    name = _shard_name(start, stop)
    temporary, target = output / ("." + name + ".pending.npy"), output / (name + ".npy")
    if temporary.is_symlink() or target.is_symlink():
        raise ValueError("Owned embedding shard artifacts cannot be symlinks")
    values = np.lib.format.open_memmap(temporary, mode="w+", dtype="<f2", shape=(stop - start, 256))
    cursor = start
    try:
        with torch.inference_mode():
            for rows, features in _feature_batches(database, start, stop, batch_size, executor,
                                                   max_pending, mechanical_digest):
                if rows[0][0] != cursor:
                    raise ValueError("Embedding batch is not in fixed catalogue row order")
                graph = assemble_graph_bytes(features, device=device)
                vectors = molecular(**graph).float()
                norms = torch.linalg.vector_norm(vectors, dim=-1)
                if vectors.shape != (len(rows), 256) or not torch.isfinite(vectors).all() or not torch.all(norms > 0):
                    raise ValueError("Invalid production molecular tower output")
                # The tower already normalizes; normalize FP32 again before the
                # explicit FP16 storage conversion and validate after rounding.
                vectors = torch.nn.functional.normalize(vectors, dim=-1).cpu().numpy().astype("<f2")
                values[cursor - start:cursor - start + len(rows)] = vectors
                cursor += len(rows)
                progress(cursor)
        if cursor != stop:
            raise ValueError("Incomplete production embedding shard")
        values.flush()
    finally:
        del values
    _validate_vectors(temporary, stop - start)
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, target)
    proof = {**_shard_proof(database, start, stop, binding), "sha256": _sha(target)}
    _atomic_json(output / (name + ".json"), proof)
    return target


def _assemble_shards(shards, output, rows, binding):
    import numpy as np
    target, proof_path = output / "embeddings.npy", output / "embeddings_complete.json"
    temporary = output / ".embeddings.pending.npy"
    if any(path.is_symlink() for path in (target, proof_path, temporary)):
        raise ValueError("Owned embedding mmap artifacts cannot be symlinks")
    if proof_path.exists():
        proof = _read(proof_path)
        if (proof.get("binding_sha256") != binding or proof.get("rows") != rows
                or not target.is_file() or proof.get("sha256") != _sha(target)):
            raise ValueError("Completed embedding mmap hash/source binding mismatch")
        _validate_vectors(target, rows)
        return target
    result = np.lib.format.open_memmap(temporary, mode="w+", dtype="<f2", shape=(rows, 256))
    cursor = 0
    try:
        for start, stop, path in shards:
            if start != cursor:
                raise ValueError("Completed embedding shards do not cover the catalogue in order")
            result[start:stop] = np.load(path, mmap_mode="r", allow_pickle=False)
            cursor = stop
        if cursor != rows:
            raise ValueError("Completed embedding shards do not cover every catalogue row")
        result.flush()
    finally:
        del result
    _validate_vectors(temporary, rows)
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, target)
    _atomic_json(proof_path, {"binding_sha256": binding, "rows": rows, "sha256": _sha(target)})
    return target


def embed_production_catalogue(*, candidate_db, checkpoint, training_audit, raw_train, metadata,
        train_indices, cv_selection_report, observed_cache_manifest, cv_manifest, output,
        workers=8, batch_size=128, shard_rows=8192, max_pending=None, device="cuda", resume=False,
        progress_rows=2048):
    """Verify real release supervision, encode bounded batches, then attach."""
    import numpy as np
    import torch
    from src.data.stage3_graph_cache import source_bindings
    from src.pipeline.stage3_evaluation import validate_release_checkpoint_provenance, RetrieverPredictor
    from src.retrieval.candidate_db import CandidateDB, attach_embeddings
    if (type(workers) is not int or not 1 <= workers <= 64 or type(batch_size) is not int or batch_size < 1
            or type(shard_rows) is not int or shard_rows < 1 or type(progress_rows) is not int or progress_rows < 1
            or device not in {"cpu", "cuda"}):
        raise ValueError("Invalid production embedding worker/batch/shard/device configuration")
    max_pending = 2 * workers if max_pending is None else max_pending
    if type(max_pending) is not int or not 1 <= max_pending <= 2 * workers:
        raise ValueError("Pending mechanical batches must be bounded by twice the worker count")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Production GPU catalogue embedding requires the selected remote CUDA device")
    if Path(output).is_symlink():
        raise ValueError("Embedding work output cannot be a symlink")
    candidate_db, output = Path(candidate_db).resolve(), Path(output).resolve()
    project_root = Path(__file__).resolve().parents[3]
    if (output.is_relative_to(project_root) or output == candidate_db or output.is_relative_to(candidate_db)
            or candidate_db.is_relative_to(output)):
        raise ValueError("Embedding work output must be outside Git and separate from the candidate DB")
    cv_manifest = Path(cv_manifest)
    if cv_manifest.resolve().is_relative_to(candidate_db) or cv_manifest.resolve().is_relative_to(output):
        raise ValueError("Preserved CV manifest must be outside the candidate DB and embedding work output")
    if any((candidate_db / name).is_symlink() for name in ("manifest.json", "embeddings.npy", "embeddings.pending.npy")):
        raise ValueError("Candidate catalogue publication targets cannot be symlinks")
    if output.exists() and any(output.iterdir()) and not resume:
        raise ValueError("Embedding output must be empty; use --resume for its exact bound job")
    if resume and not (output / "binding.json").is_file():
        raise ValueError("Resume requires the original embedding job binding")
    output.mkdir(parents=True, exist_ok=True)
    if any(path.is_symlink() for path in output.rglob("*")):
        raise ValueError("Owned embedding work artifacts cannot be symlinks")
    provenance = validate_release_checkpoint_provenance(checkpoint, training_audit, metadata_path=metadata,
        raw_train_path=raw_train, train_indices_path=train_indices, cv_selection_report_path=cv_selection_report,
        observed_cache_manifest_path=observed_cache_manifest)
    # This second gate checks full formal phases, graph schema and actual model
    # state loading, beyond the release audit's all-clean row/CV provenance.
    predictor = RetrieverPredictor.from_checkpoint(checkpoint, provenance=provenance,
        device=device, batch_size=batch_size, allow_production=True)
    source_sha, already_attached = preserve_cv_manifest(candidate_db, cv_manifest, cv_selection_report,
                                                       allow_attached=resume)
    database = CandidateDB(candidate_db, verify_hashes=True)
    if not len(database) or database.keys.dtype != np.dtype("S14"):
        raise ValueError("Production candidate catalogue requires nonempty S14 row keys")
    mechanical = source_bindings()
    bindings = {"format": FORMAT, "candidate_db_cv_manifest_sha256": source_sha,
        "candidate_rows": len(database), "candidate_keys_sha256": _sha(candidate_db / "keys.npy"),
        "production_checkpoint": provenance, "mechanical_graph": mechanical,
        "graph_policy": {"require_single_component": False, "allow_unknown_elements": True},
        "implementation_sha256": _sha(__file__), "batch_size": batch_size, "shard_rows": shard_rows,
        "device": device, "torch_version": torch.__version__, "precision": "fp32_to_float16",
        "shape": [len(database), 256], "normalized": True}
    binding_sha = _digest(bindings)
    binding_path = output / "binding.json"
    if resume:
        if _read(binding_path) != bindings:
            raise ValueError("Embedding resume checkpoint/catalogue/source/config binding mismatch")
    else:
        _atomic_json(binding_path, bindings)
    shard_directory = output / "shards"
    shards = validated_shards(shard_directory, database, binding_sha, shard_rows, resume=resume)
    cursor = shards[-1][1] if shards else 0
    if already_attached and cursor != len(database):
        raise ValueError("An already attached catalogue cannot resume an incomplete embedding job")
    started, last_progress, resumed_rows = time.perf_counter(), cursor, cursor
    def progress(rows):
        nonlocal last_progress
        if rows - last_progress >= progress_rows or rows == len(database):
            event = {"event": "production_catalogue_embedding", "rows_encoded_this_run": rows - resumed_rows,
                "rows_processed": rows, "catalogue_rows": len(database), "elapsed_seconds": time.perf_counter() - started,
                "device": device, "gpu_name": torch.cuda.get_device_name() if device == "cuda" else None}
            if device == "cuda":
                event["peak_cuda_memory_bytes"] = torch.cuda.max_memory_allocated()
            _atomic_json(output / "progress.json", event)
            print(json.dumps(event), flush=True)
            last_progress = rows
    if cursor < len(database):
        torch.set_float32_matmul_precision("highest")
        if device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                initializer=_worker_init, initargs=(mechanical,)) as executor:
            for start in range(cursor, len(database), shard_rows):
                stop = min(len(database), start + shard_rows)
                path = _write_shard(database, start, stop, shard_directory, binding_sha,
                    predictor.molecular, device, executor, batch_size, max_pending, _digest(mechanical), progress)
                shards.append((start, stop, path))
                _atomic_json(output / "committed_progress.json", {"binding_sha256": binding_sha,
                    "committed_rows": stop, "catalogue_rows": len(database)})
    vectors = _assemble_shards(shards, output, len(database), binding_sha)
    if source_bindings() != mechanical:
        raise ValueError("Mechanical graph source changed during production embedding")
    for path, key in ((checkpoint, "checkpoint_sha256"), (training_audit, "training_audit_sha256"),
                      (cv_selection_report, "cv_selection_report_sha256"),
                      (observed_cache_manifest, "observed_cache_manifest_sha256")):
        if _sha(path) != provenance.get(key):
            raise ValueError("Production checkpoint/audit/CV/cache changed during catalogue embedding")
    # Recheck all immutable structural inputs immediately before publication.
    CandidateDB(candidate_db, verify_hashes=True)
    preserve_cv_manifest(candidate_db, cv_manifest, cv_selection_report, allow_attached=resume)
    if any((candidate_db / name).is_symlink() for name in ("manifest.json", "embeddings.npy", "embeddings.pending.npy")):
        raise ValueError("Candidate catalogue publication targets cannot be symlinks")
    if already_attached:
        attached = _read(candidate_db / "manifest.json")["embeddings"]
        if (attached.get("checkpoint_sha256") != provenance["checkpoint_sha256"]
                or attached.get("training_manifest_sha256") != provenance["training_audit_sha256"]
                or attached.get("row_keys_sha256") != _sha(candidate_db / "keys.npy")
                or attached.get("shape") != [len(database), 256]
                or _sha(candidate_db / "embeddings.npy") != _sha(vectors)):
            raise ValueError("Already attached catalogue differs from its completed embedding job")
    else:
        attached = attach_embeddings(candidate_db, vectors, row_keys_path=candidate_db / "keys.npy",
            checkpoint_sha256=provenance["checkpoint_sha256"],
            training_manifest_sha256=provenance["training_audit_sha256"])
    published = CandidateDB(candidate_db, verify_hashes=True)
    _validate_vectors(candidate_db / "embeddings.npy", len(database))
    report = {"status": "PRODUCTION_CATALOGUE_EMBEDDINGS_ATTACHED", "format": FORMAT,
        "binding_sha256": binding_sha, "production_checkpoint": provenance,
        "candidate_db_cv_manifest_sha256": source_sha,
        "candidate_db_manifest_sha256": _sha(candidate_db / "manifest.json"),
        "embedding_sha256": published.manifest["files"]["embeddings.npy"]["sha256"],
        "embedding_bytes": (candidate_db / "embeddings.npy").stat().st_size,
        "rows": len(database), "shape": [len(database), 256], "dtype": "float16", "l2_normalized": True,
        "row_order_verified": True, "mechanical_graph": mechanical, "workers": workers,
        "max_pending_batches": max_pending, "device": device, "resumed": resume, "resumed_rows": resumed_rows,
        "gpu_name": torch.cuda.get_device_name() if device == "cuda" else None,
        "elapsed_seconds_this_run": time.perf_counter() - started, "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "trained_on_all_clean": True, "oof_checkpoint_reused": False, "kaggle_submitted": False}
    _atomic_json(output / "embedding_report.json", report)
    return report


ENSEMBLE_FORMAT = 'casmi26-fold-ensemble-catalogue-embeddings-v1'


def _load_fold_models(specification, *, cv_root, metadata, raw_train, observed_cache_manifest, device):
    import torch
    from src.pipeline.stage3_evaluation import validate_checkpoint_provenance, RetrieverPredictor
    spec_path = Path(specification).resolve()
    entries = _read(spec_path)['folds']
    if (any(type(entry.get('fold')) is not int for entry in entries)
            or sorted(entry['fold'] for entry in entries) != list(range(5))):
        raise ValueError('Deployment requires each of the five distinct outer-fold retrievers')
    raw_sha, meta_sha = _sha(raw_train), _sha(metadata)
    models, proofs = {}, []
    for entry in sorted(entries, key=lambda item: item['fold']):
        fold = entry['fold']
        def resolve(value):
            path = Path(value)
            return path if path.is_absolute() else spec_path.parent / path
        checkpoint, audit = resolve(entry['checkpoint']), resolve(entry['training_audit'])
        train_indices = (resolve(entry['train_indices']) if entry.get('train_indices') else
                         Path(cv_root) / f'fold_{fold}' / 'train_indices.parquet')
        proof = validate_checkpoint_provenance(checkpoint, audit, cv_root=cv_root,
            excluded_folds=[fold], metadata_path=metadata, raw_train_path=raw_train,
            train_indices_path=train_indices, observed_cache_manifest_path=observed_cache_manifest,
            known_metadata_sha256=meta_sha, known_raw_sha256=raw_sha)
        predictor = RetrieverPredictor.from_checkpoint(checkpoint, provenance=proof, device='cpu',
                                                       allow_production=False)
        models[fold] = predictor.molecular.eval().to(device)
        del predictor
        proofs.append({'fold': fold, 'checkpoint_sha256': proof['checkpoint_sha256'],
                       'training_audit_sha256': proof['training_audit_sha256'], 'training_provenance': proof})
    return models, proofs


def _autocast(device, precision):
    import torch
    from contextlib import nullcontext
    if device == 'cpu' or precision == 'fp32':
        return nullcontext()
    return torch.autocast('cuda', dtype=torch.bfloat16 if precision == 'bf16' else torch.float16)


def _encode_fold_batch(features, models, *, device, precision, max_nodes, max_edges):
    """Yield bounded subbatches; OOM retries split only uncommitted current rows."""
    import numpy as np
    import torch
    cursor = 0
    while cursor < len(features):
        stop, nodes, edges = cursor, 0, 0
        while stop < len(features):
            n, _, e, *_ = features[stop]
            if stop > cursor and (nodes + n > max_nodes or edges + e > max_edges):
                break
            nodes += n
            edges += e
            stop += 1
        current = features[cursor:stop]
        try:
            graph = assemble_graph_bytes(current, device=device)
            vectors = {}
            with torch.inference_mode(), _autocast(device, precision):
                for fold, model in models.items():
                    values = model(**graph).float()
                    if values.shape != (len(current), 256) or not torch.isfinite(values).all():
                        raise ValueError('Invalid fold molecular tower output')
                    values = torch.nn.functional.normalize(values, dim=-1)
                    vectors[fold] = values.cpu().numpy().astype('<f2')
            packed = np.asarray([np.frombuffer(record[5], dtype='u1') for record in current], dtype='u1')
            del graph
            yield cursor, stop, vectors, packed, {'rows': len(current), 'nodes': nodes, 'edges': edges}
        except torch.cuda.OutOfMemoryError:
            if device != 'cuda' or len(current) <= 1:
                raise
            if 'graph' in locals():
                del graph
            torch.cuda.empty_cache()
            for substart, substop, vectors, packed, stats in _encode_fold_batch(current, models,
                    device=device, precision=precision, max_nodes=max(1, nodes // 2), max_edges=max(1, edges // 2)):
                yield cursor + substart, cursor + substop, vectors, packed, stats
        cursor = stop


def validate_fold_precision(features, models, *, device, precision):
    import numpy as np
    import torch
    graph = assemble_graph_bytes(features[:min(8, len(features))], device=device)
    reports = []
    with torch.inference_mode():
        for fold, model in models.items():
            reference = model(**graph).float()
            with _autocast(device, precision):
                actual = model(**graph).float()
            cosine = torch.nn.functional.cosine_similarity(reference, actual, dim=-1)
            minimum = float(cosine.min().cpu())
            difference = float((reference - actual).abs().max().cpu())
            if not np.isfinite(minimum) or minimum < .995:
                raise ValueError('Fold AMP precision check differs excessively from FP32')
            reports.append({'fold': fold, 'sample_rows': len(reference), 'min_fp32_cosine': minimum,
                            'max_abs_diff': difference})
    del graph
    return reports


def _ensemble_shards(output, database, binding, shard_rows, *, resume):
    folder = output / 'shards'
    if folder.is_symlink():
        raise ValueError('Embedding shard directory cannot be a symlink')
    folder.mkdir(exist_ok=True)
    shards, gap = [], False
    for start in range(0, len(database), shard_rows):
        stop = min(len(database), start + shard_rows)
        directory = folder / _shard_name(start, stop)
        proof_path = directory / 'complete.json'
        if directory.is_symlink():
            raise ValueError('Embedding shard cannot be a symlink')
        if not proof_path.is_file():
            gap = True
            if directory.exists():
                if not resume:
                    raise ValueError('Uncommitted ensemble shard requires explicit resume')
                expected = {f'fold_{i}.npy' for i in range(5)} | {'fingerprints.npy'}
                for path in directory.iterdir():
                    partial_proof = path.name.startswith('.complete.json') and path.name.endswith('.pending')
                    if path.is_symlink() or (path.name not in expected and not partial_proof):
                        raise ValueError('Unexpected uncommitted shard artifact')
                    path.unlink()
            continue
        if gap:
            raise ValueError('Committed ensemble shards must be contiguous')
        proof = _read(proof_path)
        expected = _shard_proof(database, start, stop, binding)
        if any(proof.get(key) != value for key, value in expected.items()):
            raise ValueError('Ensemble shard row/source binding mismatch')
        for name, details in proof['files'].items():
            path = directory / name
            if path.is_symlink() or path.name != name or _sha(path) != details['sha256']:
                raise ValueError('Ensemble shard hash mismatch')
            if name.startswith('fold_'):
                _validate_vectors(path, stop - start)
        if set(proof['files']) != {f'fold_{i}.npy' for i in range(5)} | {'fingerprints.npy'}:
            raise ValueError('Ensemble shard lacks a fold or mechanical fingerprints')
        shards.append((start, stop, directory))
    return shards


def _assemble_ensemble_arrays(shards, output, rows):
    import numpy as np
    details = []
    for fold in list(range(5)) + [None]:
        filename = 'mechanical_fingerprints.npy' if fold is None else f'fold_{fold}/embeddings.npy'
        target = output / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink():
            raise ValueError('Embedding output array cannot be a symlink')
        shape, dtype = ((rows, 533), 'u1') if fold is None else ((rows, 256), '<f2')
        temporary = target.with_name('.' + target.name + '.pending')
        if temporary.is_symlink():
            raise ValueError('Embedding temporary array cannot be a symlink')
        values = np.lib.format.open_memmap(temporary, mode='w+', dtype=dtype, shape=shape)
        cursor = 0
        try:
            for start, stop, directory in shards:
                if start != cursor:
                    raise ValueError('Embedding shards do not cover every row in order')
                source = directory / ('fingerprints.npy' if fold is None else f'fold_{fold}.npy')
                values[start:stop] = np.load(source, mmap_mode='r', allow_pickle=False)
                cursor = stop
            if cursor != rows:
                raise ValueError('Embedding shards are incomplete')
            values.flush()
        finally:
            del values
        if fold is not None:
            _validate_vectors(temporary, rows)
        os.replace(temporary, target)
        details.append({'fold': fold, 'path': filename, 'sha256': _sha(target),
                        'size_bytes': target.stat().st_size, 'shape': list(shape),
                        'dtype': 'uint8' if fold is None else 'float16'})
    return details


def embed_fold_ensemble_catalogue(*, candidate_db, fold_models, cv_root, raw_train, metadata,
        cv_selection_report, observed_cache_manifest, cv_manifest, output, graph_cache=None,
        workers=12, batch_size=4096, shard_rows=65536, max_pending=None, device='cuda',
        precision='bf16', max_nodes=750000, max_edges=2000000, resume=False, progress_rows=4096):
    """Encode five independent fold spaces once per structural batch, for test only.

    The structural catalogue and its preserved CV manifest remain byte-identical.
    Each tower keeps its own index; fusion must average scores or ranks, never
    independently trained latent vectors. These learned assets are forbidden in CV.
    """
    import numpy as np
    import torch
    from src.data.stage3_graph_cache import source_bindings
    from src.retrieval.candidate_db import CandidateDB
    if (any(type(value) is not int or value < 1 for value in
            (workers, batch_size, shard_rows, max_nodes, max_edges, progress_rows))
            or workers > 64 or device not in {'cpu', 'cuda'} or precision not in {'bf16', 'fp16', 'fp32'}):
        raise ValueError('Invalid ensemble embedding resource configuration')
    if device == 'cpu' and precision != 'fp32':
        raise ValueError('CPU fixture mode requires explicit fp32 precision')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Full-catalogue embedding requires the selected CUDA device')
    if device == 'cuda' and precision == 'bf16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('Selected GPU does not support BF16')
    max_pending = workers if max_pending is None else max_pending
    if type(max_pending) is not int or not 1 <= max_pending <= 2 * workers:
        raise ValueError('Pending CPU batches must be bounded by twice workers')
    if Path(output).is_symlink():
        raise ValueError('Embedding output cannot be a symlink')
    candidate_db, output = Path(candidate_db).resolve(), Path(output).resolve()
    if (output.is_relative_to(Path(__file__).resolve().parents[3]) or output == candidate_db
            or output.is_relative_to(candidate_db) or candidate_db.is_relative_to(output)):
        raise ValueError('Embedding output must be external to Git and the structural catalogue')
    if output.exists() and any(output.iterdir()) and not resume:
        raise ValueError('Ensemble output must be new or explicitly resumed')
    output.mkdir(parents=True, exist_ok=True)
    if any(path.is_symlink() for path in output.rglob('*')):
        raise ValueError('Ensemble outputs cannot contain symlinks')
    original_sha, attached = preserve_cv_manifest(candidate_db, cv_manifest, cv_selection_report)
    if attached:
        raise ValueError('Fold ensemble needs the immutable pre-embedding structural catalogue')
    database = CandidateDB(candidate_db, verify_hashes=True)
    models, proofs = _load_fold_models(fold_models, cv_root=cv_root, metadata=metadata, raw_train=raw_train,
                                      observed_cache_manifest=observed_cache_manifest, device=device)
    mechanical = source_bindings()
    binding = {'format': ENSEMBLE_FORMAT, 'purpose': 'test_deployment_only', 'cv_use_allowed': False,
        'candidate_db_cv_manifest_sha256': original_sha, 'row_keys_sha256': _sha(candidate_db / 'keys.npy'),
        'fold_models_manifest_sha256': _sha(fold_models), 'folds': proofs, 'mechanical_graph': mechanical,
        'rows': len(database), 'batch_size': batch_size, 'shard_rows': shard_rows, 'precision': precision,
        'device': device, 'max_nodes': max_nodes, 'max_edges': max_edges, 'implementation_sha256': _sha(__file__)}
    binding_sha = _digest(binding)
    if resume:
        if not (output / 'ensemble_binding.json').is_file() or _read(output / 'ensemble_binding.json') != binding:
            raise ValueError('Ensemble resume checkpoint/catalogue/config binding mismatch')
    else:
        _atomic_json(output / 'ensemble_binding.json', binding)
    shards = _ensemble_shards(output, database, binding_sha, shard_rows, resume=resume)
    cursor = shards[-1][1] if shards else 0
    started, last_progress = time.perf_counter(), cursor
    precision_report, maxima = [], {'rows': 0, 'nodes': 0, 'edges': 0}
    def progress(rows):
        nonlocal last_progress
        if rows - last_progress >= progress_rows or rows == len(database):
            elapsed = time.perf_counter() - started
            report = {'event': 'fold_ensemble_catalogue_embedding', 'rows_processed': rows,
                      'catalogue_rows': len(database), 'elapsed_seconds': elapsed, 'device': device,
                      'precision': precision, 'fold_models': 5, 'max_actual_batch': maxima,
                      'peak_cuda_memory_bytes': torch.cuda.max_memory_allocated() if device == 'cuda' else 0}
            _atomic_json(output / 'progress.json', report)
            print(json.dumps(report), flush=True)
            last_progress = rows
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    if cursor < len(database):
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                initializer=_worker_init, initargs=(mechanical, str(graph_cache) if graph_cache else None)) as executor:
            for start in range(cursor, len(database), shard_rows):
                stop = min(len(database), start + shard_rows)
                directory = output / 'shards' / _shard_name(start, stop)
                directory.mkdir(exist_ok=True)
                targets = {fold: np.lib.format.open_memmap(directory / f'fold_{fold}.npy', mode='w+',
                           dtype='<f2', shape=(stop - start, 256)) for fold in range(5)}
                packed_target = np.lib.format.open_memmap(directory / 'fingerprints.npy', mode='w+',
                                                          dtype='u1', shape=(stop - start, 533))
                written = start
                try:
                    for rows, features in _feature_batches(database, start, stop, batch_size, executor,
                                                            max_pending, _digest(mechanical)):
                        if rows[0][0] != written:
                            raise ValueError('Ensemble CPU feature rows are out of order')
                        if not precision_report:
                            precision_report = validate_fold_precision(features, models, device=device, precision=precision)
                            _atomic_json(output / 'precision_validation.json', precision_report)
                        for a, b, vectors, packed, stats in _encode_fold_batch(features, models, device=device,
                                precision=precision, max_nodes=max_nodes, max_edges=max_edges):
                            offset = written - start
                            for fold in range(5):
                                targets[fold][offset:offset + b - a] = vectors[fold]
                            packed_target[offset:offset + b - a] = packed
                            for name in maxima:
                                maxima[name] = max(maxima[name], stats[name])
                            written += b - a
                            progress(written)
                    if written != stop:
                        raise ValueError('Incomplete ensemble row shard')
                    for target in targets.values():
                        target.flush()
                    packed_target.flush()
                finally:
                    targets.clear()
                    del packed_target
                files = {}
                for name in [f'fold_{fold}.npy' for fold in range(5)] + ['fingerprints.npy']:
                    path = directory / name
                    if name.startswith('fold_'):
                        _validate_vectors(path, stop - start)
                    files[name] = {'sha256': _sha(path), 'size_bytes': path.stat().st_size}
                _atomic_json(directory / 'complete.json', {**_shard_proof(database, start, stop, binding_sha),
                                                           'files': files})
                shards.append((start, stop, directory))
                _atomic_json(output / 'committed_progress.json', {'binding_sha256': binding_sha,
                                                                'committed_rows': stop, 'catalogue_rows': len(database)})
    arrays = _assemble_ensemble_arrays(shards, output, len(database))
    if _sha(candidate_db / 'manifest.json') != original_sha or source_bindings() != mechanical:
        raise ValueError('Immutable catalogue or mechanical feature source changed during embedding')
    folds = [{**proof, **arrays[proof['fold']], 'row_keys_sha256': binding['row_keys_sha256'], 'normalized': True}
             for proof in proofs]
    fingerprints = {key: value for key, value in arrays[-1].items() if key != 'fold'}
    fingerprints.update(bitorder='little', bits=4263)
    report = {'format': ENSEMBLE_FORMAT, 'purpose': 'test_deployment_only', 'cv_use_allowed': False,
        'fusion': 'mean_scores', 'rows': len(database), 'shape': [len(database), 256], 'dtype': 'float16',
        'normalized': True, 'row_keys_sha256': binding['row_keys_sha256'],
        'candidate_db_cv_manifest_sha256': original_sha, 'binding_sha256': binding_sha,
        'folds': folds, 'mechanical_fingerprints': fingerprints, 'precision': precision,
        'mechanical_graph': mechanical, 'workers': workers, 'max_pending_batches': max_pending,
        'max_actual_batch': maxima, 'peak_cuda_memory_bytes': torch.cuda.max_memory_allocated() if device == 'cuda' else 0,
        'elapsed_seconds_this_run': time.perf_counter() - started, 'completed_at_utc': datetime.now(timezone.utc).isoformat(),
        'precision_validation': (_read(output / 'precision_validation.json')
                                 if (output / 'precision_validation.json').is_file() else []),
        'resumed_rows': cursor, 'max_actual_batch_scope': 'this_run',
        'all_clean_training_performed': False, 'latent_vectors_averaged': False, 'kaggle_submitted': False}
    _atomic_json(output / 'fold_embeddings_manifest.json', report)
    return report


class FoldCatalogueEmbeddingProvider:
    """Exact-input deployment lookup in one verified fold's independent latent space."""
    def __init__(self, candidate_db, embedding_root, fold, checkpoint_sha256, *, usage='test_deployment_only',
                 verify_hashes=True):
        import numpy as np
        from src.retrieval.candidate_db import CandidateDB
        if usage != 'test_deployment_only':
            raise ValueError('Full-catalogue learned fold embeddings are prohibited in CV')
        self.database = candidate_db if isinstance(candidate_db, CandidateDB) else CandidateDB(candidate_db, verify_hashes=verify_hashes)
        self.root = Path(embedding_root).resolve()
        report = _read(self.root / 'fold_embeddings_manifest.json')
        if (report.get('format') != ENSEMBLE_FORMAT or report.get('purpose') != usage
                or report.get('cv_use_allowed') is not False or report.get('latent_vectors_averaged') is not False
                or report.get('rows') != len(self.database)
                or report.get('candidate_db_cv_manifest_sha256') != _sha(self.database.directory / 'manifest.json')
                or report.get('row_keys_sha256') != _sha(self.database.directory / 'keys.npy')):
            raise ValueError('Fold embedding catalogue/purpose/row provenance mismatch')
        if sorted(entry.get('fold') for entry in report['folds']) != list(range(5)):
            raise ValueError('Fold embedding manifest must contain five distinct spaces')
        entries = [entry for entry in report['folds'] if entry['fold'] == fold]
        if len(entries) != 1 or entries[0]['checkpoint_sha256'] != checkpoint_sha256:
            raise ValueError('Fold embedding checkpoint provenance mismatch')
        entry = entries[0]
        arrays = []
        for details in (entry, report['mechanical_fingerprints']):
            path = (self.root / details['path']).resolve()
            if not path.is_relative_to(self.root) or not path.is_file() or path.stat().st_size != details['size_bytes']:
                raise ValueError('Fold embedding asset path/size mismatch')
            if verify_hashes and _sha(path) != details['sha256']:
                raise ValueError('Fold embedding asset hash mismatch')
            arrays.append(np.load(path, mmap_mode='r', allow_pickle=False))
        self.embeddings, self.fingerprints = arrays
        if (self.embeddings.shape != (len(self.database), 256) or self.embeddings.dtype != np.float16
                or self.fingerprints.shape != (len(self.database), 533) or self.fingerprints.dtype != np.uint8):
            raise ValueError('Fold embedding/fingerprint shape or dtype mismatch')
        self.checkpoint_sha256, self.fold = checkpoint_sha256, fold

    def lookup_many(self, candidates, device='cpu'):
        import numpy as np
        import torch
        vectors = np.zeros((len(candidates), 256), dtype=np.float32)
        fingerprints = np.zeros((len(candidates), 4263), dtype=np.float32)
        found = np.zeros(len(candidates), dtype=bool)
        for index, candidate in enumerate(candidates):
            mass = float(candidate.exact_mass)
            if not np.isfinite(mass) or mass <= 0:
                continue
            tolerance = max(1e-8, abs(mass) * 1e-10)
            start = np.searchsorted(self.database.masses, mass - tolerance, side='left')
            stop = np.searchsorted(self.database.masses, mass + tolerance, side='right')
            for row in range(start, stop):
                if (self.database.keys[row].decode('ascii') == candidate.key
                        and self.database.smiles(row) == candidate.smiles):
                    vectors[index] = self.embeddings[row]
                    fingerprints[index] = np.unpackbits(self.fingerprints[row], bitorder='little', count=4263)
                    found[index] = True
                    break
        return {'embeddings': torch.as_tensor(vectors, device=device),
                'fingerprints': torch.as_tensor(fingerprints, device=device),
                'found': torch.as_tensor(found, device=device)}
