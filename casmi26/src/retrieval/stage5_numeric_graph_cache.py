"""Immutable compressed numerical graphs prepared before learned GPU encoding.

Each record is the literal catalogue_graph_record(..., canonicalize=True) result
with its exact source row/key/text/fingerprint binding. No neural model, learned
vector, fold or label enters this cache. Durable per-row bitmaps retain complete
work across failures; an incomplete cache never publishes a success manifest.
"""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
import fcntl
import hashlib
import inspect
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import struct
import time
import zlib

import numpy as np

from src.retrieval import stage4_embeddings as graph_helper
from src.retrieval.stage4_embeddings import _Rows, _atomic, _digest, _entity, _sha
from src.retrieval.stage4_catalog import OnceSHA256Verifier

FORMAT = "casmi26-stage5-numeric-graph-cache-v1"
MANIFEST = "numeric_graph_cache_manifest.json"
SHARD_FILES = ("graphs.bin", "offsets.npy", "sizes.npy", "complete_bitmap.npy")
HEADER = struct.Struct("<8sQ14s32s32sQQ")
MAGIC = b"CS5NGC01"
BOOKKEEPING_RESERVE_BYTES = 2 * 1024**2
_WORKER_FP = _WORKER_FP_ENTITY = None


class NumericCacheBudgetExceeded(OSError):
    pass


def _safe_asset(root, relative):
    value = Path(relative)
    if value.is_absolute() or ".." in value.parts or not value.parts:
        raise ValueError("Unsafe cache source asset")
    path = Path(root) / value
    if path.is_symlink() or not path.resolve().is_relative_to(Path(root).resolve()) or not path.is_file():
        raise ValueError("Cache source must be a regular contained file")
    return path


def source_binding():
    from src.data.stage3_graph_cache import source_bindings
    return {"mechanical_graph": source_bindings(),
        "catalogue_graph_record_sha256": hashlib.sha256(inspect.getsource(
            graph_helper.catalogue_graph_record).encode()).hexdigest(),
        "numeric_cache_implementation_sha256": _sha(__file__),
        "record_encoding": "CS5NGC01-header plus zlib of CS26GR01 immutable graph bytes",
        "learned_vectors": False, "canonicalize": True}


def verified_inputs(candidate_db, mechanical_manifest):
    rows = _Rows(candidate_db)
    verifier = OnceSHA256Verifier()
    path = Path(mechanical_manifest).resolve()
    manifest, manifest_sha = verifier.manifest(path)
    fp = manifest.get("mechanical_fingerprints", {})
    if (manifest.get("rows") != len(rows)
            or manifest.get("candidate_db_cv_manifest_sha256") != rows.sha
            or manifest.get("row_keys_sha256") != rows.manifest["files"]["keys.npy"]["sha256"]
            or manifest.get("mechanical_graph") != source_binding()["mechanical_graph"]
            or fp.get("shape") != [len(rows), 533] or fp.get("bits") != 4263
            or fp.get("bitorder") != "little"):
        raise ValueError("Mechanical fingerprints differ from actual catalogue rows/schema/source")
    fp_path = _safe_asset(path.parent, fp.get("path", ""))
    verifier.verify(fp_path, fp.get("sha256"), expected_bytes=fp.get("size_bytes"))
    values = np.load(fp_path, mmap_mode="r", allow_pickle=False)
    if values.shape != (len(rows), 533) or values.dtype != np.uint8:
        raise ValueError("Mechanical fingerprint header differs")
    # Workers and live readers check all relevant inode entities on every task.
    entities = {str(rows.root / name): _entity(rows.root / name)
        for name in ("manifest.json", "keys.npy", "smiles_offsets.npy", "smiles.utf8")}
    entities[str(path)] = _entity(path)
    entities[str(fp_path)] = _entity(fp_path)
    binding = {"format": FORMAT, "rows": len(rows),
        "candidate_db_manifest_sha256": rows.sha,
        "row_keys_sha256": rows.manifest["files"]["keys.npy"]["sha256"],
        "mechanical_manifest_sha256": manifest_sha,
        "mechanical_fingerprints_sha256": fp["sha256"], "source": source_binding()}
    return rows, fp_path, values, binding, entities


def _unchanged(entities):
    for path, expected in entities.items():
        if _entity(path) != expected:
            raise ValueError("Verified numeric graph cache input changed during execution")


def _worker_init(fp_path, fp_entity, rows, source):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    if source_binding() != source or _entity(fp_path) != fp_entity:
        raise ValueError("Numeric graph worker implementation/fingerprint source changed")
    global _WORKER_FP, _WORKER_FP_ENTITY
    _WORKER_FP = np.load(fp_path, mmap_mode="r", allow_pickle=False)
    _WORKER_FP_ENTITY = (str(fp_path), fp_entity)
    if _WORKER_FP.shape != (rows, 533) or _WORKER_FP.dtype != np.uint8:
        raise ValueError("Numeric graph worker mechanical fingerprint rows differ")


def encode_records(source_rows, compression_level=3):
    """Executed in CPU workers; zlib preserves every original numeric byte."""
    from src.data.stage3_graph_cache import _encode
    from rdkit import rdBase
    if _WORKER_FP is None or _entity(_WORKER_FP_ENTITY[0]) != _WORKER_FP_ENTITY[1]:
        raise ValueError("Numeric graph worker fingerprint source changed")
    result = []
    for row, key, text in source_rows:
        fingerprint = np.asarray(_WORKER_FP[row]).tobytes()
        with rdBase.BlockLogs():
            graph = graph_helper.catalogue_graph_record(text, fingerprint, canonicalize=True)
        raw = _encode(graph)
        compressed = zlib.compress(raw, level=compression_level)
        header = HEADER.pack(MAGIC, row, key, hashlib.sha256(text.encode()).digest(),
            hashlib.sha256(fingerprint).digest(), len(raw), len(compressed))
        result.append((row, header + compressed))
    return result


def decode_record(record, *, row, key, text_sha256, fingerprint):
    from src.data.stage3_graph_cache import _decode, MAX_RECORD_BYTES
    if len(record) < HEADER.size:
        raise ValueError("Truncated numerical graph record")
    magic, actual_row, actual_key, text_sha, fp_sha, raw_size, compressed_size = HEADER.unpack_from(record)
    if (magic != MAGIC or actual_row != row or actual_key != key
            or text_sha != text_sha256 or fp_sha != hashlib.sha256(fingerprint).digest()
            or not 1 <= raw_size <= MAX_RECORD_BYTES or len(record) != HEADER.size + compressed_size):
        raise ValueError("Numerical graph record row/key/text/fingerprint binding differs")
    decompressor = zlib.decompressobj()
    raw = decompressor.decompress(record[HEADER.size:], raw_size + 1)
    if (len(raw) != raw_size or not decompressor.eof or decompressor.unused_data
            or decompressor.unconsumed_tail):
        raise ValueError("Numerical graph record decompression differs")
    graph = _decode(raw)
    if graph[-1] != fingerprint:
        raise ValueError("Numerical graph target fingerprint differs from actual source row")
    return graph


def _shard_folder(output, start, stop):
    return Path(output) / "shards" / f"rows_{start:012d}_{stop:012d}"


def _files(folder):
    return {name: {"sha256": _sha(folder / name), "size_bytes": (folder / name).stat().st_size}
        for name in SHARD_FILES}


def _open_partial(folder, *, start, stop, binding_sha, resume):
    folder.mkdir(parents=True, exist_ok=True)
    if folder.is_symlink() or any(p.is_symlink() for p in folder.iterdir()):
        raise ValueError("Numerical graph cache cannot contain symlinks")
    recipe = {"binding_sha256": binding_sha, "start": start, "stop": stop}
    path = folder / "shard_binding.json"
    if path.exists():
        if not resume or json.loads(path.read_text()) != recipe:
            raise ValueError("Partial shard requires exact explicit same-source resume")
    else:
        if any(folder.iterdir()):
            raise ValueError("Unknown files predate the owned numerical graph shard")
        _atomic(path, recipe)
    arrays = {}
    for name, dtype in (("offsets.npy", "<u8"), ("sizes.npy", "<u8"), ("complete_bitmap.npy", "u1")):
        asset = folder / name
        if asset.exists():
            value = np.load(asset, mmap_mode="r+", allow_pickle=False)
            if value.shape != (stop - start,) or value.dtype != np.dtype(dtype):
                raise ValueError("Partial cache completion array header differs")
        else:
            # It is unsafe to reconstruct one missing bitmap/offset file after
            # any data was appended. Preserve the partial files for inspection.
            if (folder / "graphs.bin").exists() and (folder / "graphs.bin").stat().st_size:
                raise ValueError("A partial graph cache lost its completion metadata")
            value = np.lib.format.open_memmap(asset, mode="w+", dtype=dtype, shape=(stop - start,))
            value[:] = 0
            value.flush()
        arrays[name] = value
    if not np.isin(arrays["complete_bitmap.npy"], [0, 1]).all():
        raise ValueError("Numerical graph completion bitmap contains invalid values")
    (folder / "graphs.bin").touch(exist_ok=True)
    return arrays


def _validate_partial(folder, arrays, rows, fingerprints, start, stop):
    """Validate each durable completed row before reusing it after interruption."""
    data = np.memmap(folder / "graphs.bin", mode="r", dtype=np.uint8) if (folder / "graphs.bin").stat().st_size else b""
    for relative in np.flatnonzero(arrays["complete_bitmap.npy"]):
        index = start + int(relative)
        offset, size = int(arrays["offsets.npy"][relative]), int(arrays["sizes.npy"][relative])
        if size < HEADER.size or offset + size > len(data):
            raise ValueError("Committed numerical graph cache row points outside data file")
        _, key, text = rows.rows(index, index + 1)[0]
        decode_record(bytes(data[offset:offset + size]), row=index, key=key,
            text_sha256=hashlib.sha256(text.encode()).digest(), fingerprint=np.asarray(fingerprints[index]).tobytes())
    return int(arrays["complete_bitmap.npy"].sum())


def _cache_bytes(output):
    return sum(p.stat().st_size for p in Path(output).rglob("*") if p.is_file())


def _accept_records(folder, arrays, sources, records, *, fingerprints, start, output,
                    budget_bytes, reserve_bytes, budget_state=None):
    expected = {row: (key, hashlib.sha256(text.encode()).digest()) for row, key, text in sources}
    if (len(expected) != len(sources) or len(records) != len(sources)
            or [row for row, _ in records] != [row for row, _, _ in sources]):
        raise ValueError("Graph worker missed or duplicated a source row")
    seen, payloads = set(), []
    for row, record in records:
        if row not in expected or row in seen or arrays["complete_bitmap.npy"][row - start]:
            raise ValueError("Graph worker replayed or reordered an unbound source row")
        header = HEADER.unpack_from(record)
        if (header[0] != MAGIC or header[1] != row or header[2] != expected[row][0]
                or header[3] != expected[row][1]
                or header[4] != hashlib.sha256(np.asarray(fingerprints[row]).tobytes()).digest()
                or not 1 <= header[-2] <= 64 * 1024**2
                or HEADER.size + header[-1] != len(record)):
            raise ValueError("Graph worker changed its actual row/key/text binding")
        seen.add(row)
        payloads.append((row, record))
    additional = sum(len(record) for _, record in payloads)
    current_bytes = _cache_bytes(output) if budget_state is None else budget_state["owned_bytes"]
    if current_bytes + additional + BOOKKEEPING_RESERVE_BYTES > budget_bytes:
        raise NumericCacheBudgetExceeded("Compressed numeric graph cache reached its explicit disk budget; partial rows retained")
    if shutil.disk_usage(output).free < additional + reserve_bytes:
        raise NumericCacheBudgetExceeded("Insufficient free disk for numeric graph cache; partial rows retained")
    with (folder / "graphs.bin").open("ab") as stream:
        for row, record in payloads:
            offset = stream.tell()
            stream.write(record)
            arrays["offsets.npy"][row - start] = offset
            arrays["sizes.npy"][row - start] = len(record)
        stream.flush()
        os.fsync(stream.fileno())
    arrays["offsets.npy"].flush()
    arrays["sizes.npy"].flush()
    # A row becomes reusable only after its data and both index arrays flush.
    for row, _ in payloads:
        arrays["complete_bitmap.npy"][row - start] = 1
    arrays["complete_bitmap.npy"].flush()
    if budget_state is not None:
        budget_state["owned_bytes"] += additional
    return len(payloads)


def _verify_complete_shard(folder, proof, binding_sha, start, stop):
    if (proof.get("binding_sha256") != binding_sha or proof.get("start") != start
            or proof.get("stop") != stop or proof.get("complete") is not True
            or proof.get("completed_rows") != stop - start or set(proof.get("files", {})) != set(SHARD_FILES)):
        raise ValueError("Completed numerical graph shard binding/coverage differs")
    for name, info in proof["files"].items():
        path = _safe_asset(folder, name)
        if path.stat().st_size != info["size_bytes"] or _sha(path) != info["sha256"]:
            raise ValueError("Completed numerical graph shard bytes changed")
    bitmap = np.load(folder / "complete_bitmap.npy", mmap_mode="r", allow_pickle=False)
    if bitmap.shape != (stop - start,) or bitmap.dtype != np.uint8 or not np.all(bitmap == 1):
        raise ValueError("Completed numerical graph shard lacks its full completion bitmap")
    offsets = np.load(folder / "offsets.npy", mmap_mode="r", allow_pickle=False)
    sizes = np.load(folder / "sizes.npy", mmap_mode="r", allow_pickle=False)
    if (offsets.shape != bitmap.shape or sizes.shape != bitmap.shape
            or offsets.dtype != np.dtype("<u8") or sizes.dtype != np.dtype("<u8")
            or np.any(sizes < HEADER.size) or np.any(offsets > (folder / "graphs.bin").stat().st_size)
            or np.any(sizes > (folder / "graphs.bin").stat().st_size - offsets)
            or len(np.unique(offsets)) != len(offsets)):
        raise ValueError("Completed numerical graph shard offset/size/row coverage differs")


def prepare_numeric_graph_cache(*, candidate_db, mechanical_manifest, output, workers=20,
        task_rows=256, shard_rows=65536, max_pending=None, compression_level=3,
        budget_bytes=20 * 1024**3, reserve_bytes=1024**3, resume=False):
    """Prepare the exact graphs with bounded CPU work, durable failures and resume."""
    if (any(type(value) is not int or value < 1 for value in (workers, task_rows, shard_rows, budget_bytes))
            or workers > 64 or not 0 <= compression_level <= 9 or reserve_bytes < 0):
        raise ValueError("Invalid numerical graph cache resource/compression configuration")
    max_pending = 2 * workers if max_pending is None else max_pending
    if type(max_pending) is not int or not 1 <= max_pending <= 4 * workers:
        raise ValueError("Numerical graph preparation CPU queue must be bounded")
    unresolved = Path(output)
    if unresolved.is_symlink():
        raise ValueError("Cache output cannot be a symlink")
    output, catalog, mechanical = unresolved.resolve(), Path(candidate_db).resolve(), Path(mechanical_manifest).resolve()
    project = Path(__file__).resolve().parents[2]
    if any(output == source or output.is_relative_to(source) or source.is_relative_to(output)
            for source in (catalog, mechanical.parent, project)):
        raise ValueError("Numerical graph cache must be disjoint from source catalogue/FP/project")
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError("Use a fresh numerical graph cache output or explicit exact resume")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with (output / "producer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(path.is_symlink() for path in output.rglob("*")):
            raise ValueError("Owned numerical graph cache cannot contain symlinks")
        rows, fp_path, fingerprints, inputs, entities = verified_inputs(catalog, mechanical)
        binding = {**inputs, "shard_rows": shard_rows, "task_rows": task_rows,
            "compression": "zlib", "compression_level": compression_level,
            "record_header_bytes": HEADER.size}
        binding_sha = _digest(binding)
        recipe = output / "producer_binding.json"
        if recipe.exists():
            if json.loads(recipe.read_text()) != binding:
                raise ValueError("Numerical graph cache resume source/schema/recipe differs")
        else:
            _atomic(recipe, binding)
        final = output / MANIFEST
        if final.exists():
            reader = NumericGraphCache(output, candidate_db=catalog, mechanical_manifest=mechanical)
            return {**reader.manifest, "complete_manifest_reused": True, "new_rows_prepared_this_run": 0}
        proofs, new_rows, reused_rows = [], 0, 0
        budget_state = {"owned_bytes": _cache_bytes(output)}
        try:
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                    initializer=_worker_init, initargs=(str(fp_path), _entity(fp_path), len(rows), inputs["source"])) as pool:
                for start in range(0, len(rows), shard_rows):
                    stop = min(len(rows), start + shard_rows)
                    folder = _shard_folder(output, start, stop)
                    receipt = folder / "complete.json"
                    if receipt.exists():
                        proof = json.loads(receipt.read_text())
                        _verify_complete_shard(folder, proof, binding_sha, start, stop)
                        reused_rows += stop - start
                        proofs.append(proof)
                        continue
                    old_metadata_bytes = sum(p.stat().st_size for p in folder.iterdir() if p.is_file()) if folder.exists() else 0
                    projected_metadata = (stop - start) * 17 + 4096 if not folder.exists() else 0
                    if budget_state["owned_bytes"] + projected_metadata + BOOKKEEPING_RESERVE_BYTES > budget_bytes:
                        raise NumericCacheBudgetExceeded("Numerical graph cache metadata exceeds explicit output budget")
                    arrays = _open_partial(folder, start=start, stop=stop, binding_sha=binding_sha, resume=resume)
                    budget_state["owned_bytes"] += sum(p.stat().st_size for p in folder.iterdir() if p.is_file()) - old_metadata_bytes
                    reused_rows += _validate_partial(folder, arrays, rows, fingerprints, start, stop)
                    missing = (np.flatnonzero(arrays["complete_bitmap.npy"] == 0) + start).tolist()
                    pending, cursor = {}, 0
                    while cursor < len(missing) or pending:
                        _unchanged(entities)
                        while cursor < len(missing) and len(pending) < max_pending:
                            indices = missing[cursor:cursor + task_rows]
                            cursor += len(indices)
                            source = [rows.rows(i, i + 1)[0] for i in indices]
                            pending[pool.submit(encode_records, source, compression_level)] = source
                        done, _ = wait(pending, return_when=FIRST_COMPLETED)
                        for future in done:
                            source = pending.pop(future)
                            records = future.result()
                            _unchanged(entities)
                            new_rows += _accept_records(folder, arrays, source, records, fingerprints=fingerprints,
                                start=start, output=output, budget_bytes=budget_bytes,
                                reserve_bytes=reserve_bytes, budget_state=budget_state)
                    if not np.all(arrays["complete_bitmap.npy"] == 1):
                        raise RuntimeError("Graph shard task queue ended with missing rows")
                    arrays.clear()
                    proof = {"binding_sha256": binding_sha, "start": start, "stop": stop,
                        "complete": True, "completed_rows": stop - start, "files": _files(folder),
                        "completed_at_utc": datetime.now(timezone.utc).isoformat()}
                    _atomic(receipt, proof)
                    proofs.append(proof)
                    progress = {"status": "RUNNING", "completed_rows": stop,
                        "rows": len(rows), "new_rows_prepared_this_run": new_rows,
                        "rows_reused_this_run": reused_rows, "elapsed_seconds": time.perf_counter() - started}
                    _atomic(output / "progress.json", progress)
                    print(json.dumps({"event": "stage5_numeric_graph_shard_complete", **progress}), flush=True)
            _unchanged(entities)
            report = {"format": FORMAT, "complete": True, "rows": len(rows),
                "binding_sha256": binding_sha, "source_binding": binding,
                "shards": proofs, "compressed_cache_bytes": _cache_bytes(output),
                "budget_bytes": budget_bytes, "workers": workers, "max_pending": max_pending,
                "new_rows_prepared_this_run": new_rows, "rows_reused_this_run": reused_rows,
                "literal_canonicalization_precomputed": True, "learned_vectors": False,
                "elapsed_seconds_this_run": time.perf_counter() - started,
                "completed_at_utc": datetime.now(timezone.utc).isoformat()}
            _atomic(final, report)
            return report
        except BaseException as error:
            # Do not discard compressed records or mark a failed shard complete.
            _atomic(output / "failure.json", {"status": "FAILED", "complete": False,
                "exception_type": type(error).__name__,
                "exception_message_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
                "new_rows_prepared_this_run": new_rows, "rows_reused_this_run": reused_rows,
                "elapsed_seconds": time.perf_counter() - started, "partial_files_preserved": True})
            raise


class NumericGraphCache:
    """Read-only verified mmap cache; each returned record is source-row checked."""
    def __init__(self, root, *, candidate_db, mechanical_manifest, expected_manifest_sha256=None):
        self.root = Path(root).resolve()
        if Path(root).is_symlink() or any(path.is_symlink() for path in self.root.rglob("*")):
            raise ValueError("Numerical graph cache cannot contain symlinks")
        self.rows, fp_path, self.fingerprints, inputs, self.entities = verified_inputs(candidate_db, mechanical_manifest)
        verifier = OnceSHA256Verifier()
        self.manifest, self.manifest_sha256 = verifier.manifest(self.root / MANIFEST, expected_manifest_sha256)
        binding = self.manifest.get("source_binding", {})
        if (self.manifest.get("format") != FORMAT or self.manifest.get("complete") is not True
                or self.manifest.get("rows") != len(self.rows)
                or any(binding.get(k) != v for k, v in inputs.items())
                or self.manifest.get("binding_sha256") != _digest(binding)
                or json.loads((self.root / "producer_binding.json").read_text()) != binding):
            raise ValueError("Numerical graph cache input/source/completion binding differs")
        self.entities[str(self.root / MANIFEST)] = _entity(self.root / MANIFEST)
        self.entities[str(self.root / "producer_binding.json")] = _entity(self.root / "producer_binding.json")
        self.shard_rows = binding["shard_rows"]
        self.shards = []
        proofs = self.manifest.get("shards", [])
        expected = list(range(0, len(self.rows), self.shard_rows))
        if len(proofs) != len(expected):
            raise ValueError("Numerical graph cache is missing a completed shard")
        actual_folders = {path.name for path in (self.root / "shards").iterdir()}
        expected_folders = {_shard_folder(self.root, start, min(len(self.rows), start + self.shard_rows)).name
            for start in expected}
        if actual_folders != expected_folders:
            raise ValueError("Numerical graph cache contains unknown/replayed/missing shard directories")
        for proof, start in zip(proofs, expected):
            stop = min(len(self.rows), start + self.shard_rows)
            folder = _shard_folder(self.root, start, stop)
            _verify_complete_shard(folder, proof, self.manifest["binding_sha256"], start, stop)
            if json.loads((folder / "complete.json").read_text()) != proof:
                raise ValueError("Numerical graph shard receipt differs from root manifest")
            shard_entities = {str(folder / name): _entity(folder / name) for name in SHARD_FILES}
            self.shards.append({"start": start, "stop": stop,
                "entities": shard_entities,
                "offsets": np.load(folder / "offsets.npy", mmap_mode="r", allow_pickle=False),
                "sizes": np.load(folder / "sizes.npy", mmap_mode="r", allow_pickle=False),
                "data": np.memmap(folder / "graphs.bin", mode="r", dtype=np.uint8)})

    def read_rows(self, sources):
        _unchanged(self.entities)
        result, seen, previous, checked_shards = [], set(), -1, set()
        for row, key, text in sources:
            if type(row) is not int or not 0 <= row < len(self.rows) or row in seen or row <= previous:
                raise ValueError("Numeric cache request duplicated or changed source row order")
            seen.add(row)
            previous = row
            actual_row, actual_key, actual_text = self.rows.rows(row, row + 1)[0]
            if (actual_row, actual_key, actual_text) != (row, key, text):
                raise ValueError("Numeric cache caller row/key/text differs from the actual catalogue")
            shard = self.shards[row // self.shard_rows]
            shard_index = row // self.shard_rows
            if shard_index not in checked_shards:
                _unchanged(shard["entities"])
                checked_shards.add(shard_index)
            index = row - shard["start"]
            offset, size = int(shard["offsets"][index]), int(shard["sizes"][index])
            if size < HEADER.size or offset + size > len(shard["data"]):
                raise ValueError("Numeric cache record offsets point outside verified shard")
            text_sha = hashlib.sha256(text.encode()).digest()
            graph = decode_record(bytes(shard["data"][offset:offset + size]), row=row, key=key,
                text_sha256=text_sha, fingerprint=np.asarray(self.fingerprints[row]).tobytes())
            result.append((row, key, text_sha.hex(), graph))
        _unchanged(self.entities)
        for shard_index in checked_shards:
            _unchanged(self.shards[shard_index]["entities"])
        return result


class CachedGraphExecutor:
    """Bounded thread decompression adapter for the existing exact GPU producer."""
    def __init__(self, executor, cache):
        self.executor, self.cache = executor, cache

    def submit(self, operation, sources):
        if operation is not graph_helper._graph_task:
            raise ValueError("Numeric cache executor only replaces the mechanical graph task")
        return self.executor.submit(self.cache.read_rows, sources)
