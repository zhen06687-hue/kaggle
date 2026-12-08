"""Exact-input mechanical FP migration for a new Stage5 catalogue row order.

This producer never reuses learned vectors. Existing 4,263-bit targets are
copied only after both official IK14 and serialized SMILES match. New inputs
(including same-IK14 different-text aliases) run the original graph helper.
All input files stay read-only; receipts bind exact source and row identities.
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
import time

import numpy as np

from src.retrieval.stage4_embeddings import _Rows, _atomic, _digest, _entity, _json, _sha
from src.retrieval.stage4_catalog import OnceSHA256Verifier

FORMAT = "casmi26-stage5-row-aligned-mechanical-fingerprints-v1"
BYTES, BITS = 533, 4263
_OLD_ROWS = _OLD_FP = _WORKER_BINDINGS = _WORKER_ENTITIES = None


def _stable(entities):
    if any(_entity(path) != value for path, value in entities.items()):
        raise ValueError("An immutable mechanical source changed during production")


def _read_old(old_catalogue, old_manifest):
    from src.data.stage3_graph_cache import source_bindings
    rows = _Rows(old_catalogue)
    manifest = Path(old_manifest).resolve()
    before = _entity(manifest)
    data = _json(manifest)
    if _entity(manifest) != before:
        raise ValueError("Old mechanical manifest changed while loading")
    descriptor = data.get("mechanical_fingerprints", {})
    if (data.get("rows") != len(rows)
            or data.get("row_keys_sha256") != rows.manifest["files"]["keys.npy"]["sha256"]
            or data.get("candidate_db_cv_manifest_sha256") != rows.sha
            or data.get("mechanical_graph") != source_bindings()
            or descriptor.get("shape") != [len(rows), BYTES]
            or descriptor.get("bits") != BITS or descriptor.get("bitorder") != "little"):
        raise ValueError("Old mechanical fingerprints do not match their catalogue/helper")
    relative = Path(descriptor.get("path", ""))
    fp = manifest.parent / relative
    if (not str(relative) or relative.is_absolute() or ".." in relative.parts
            or fp.is_symlink() or not fp.resolve().is_relative_to(manifest.parent)):
        raise ValueError("Unsafe old mechanical fingerprint path")
    verifier = OnceSHA256Verifier()
    verifier.verify(fp, descriptor["sha256"], expected_bytes=descriptor["size_bytes"])
    array = np.load(fp, mmap_mode="r", allow_pickle=False)
    _validate_array(array, len(rows))
    return rows, data, fp.resolve(), array, verifier.report()


def _validate_array(array, rows):
    if array.shape != (rows, BYTES) or array.dtype != np.uint8:
        raise ValueError("Mechanical fingerprint shape/dtype differs from the 4263-bit ABI")
    for start in range(0, rows, 65536):
        if np.any(array[start:start + 65536, -1] & 128):
            raise ValueError("Mechanical fingerprint padding bit is not zero")


def _source_entities(old_rows, new_rows, old_manifest, fp):
    paths = [Path(old_manifest).resolve(), Path(fp).resolve()]
    for rows in (old_rows, new_rows):
        paths.append(rows.root / "manifest.json")
        paths.extend(rows.root / name for name in ("keys.npy", "smiles_offsets.npy", "smiles.utf8"))
    return {str(path.resolve()): _entity(path) for path in paths}


def _worker_init(old_catalogue, old_fp, entities, bindings):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    from src.data.stage3_graph_cache import source_bindings
    if bindings != source_bindings():
        raise ValueError("Mechanical helper bindings changed in a worker")
    _stable(entities)
    global _OLD_ROWS, _OLD_FP, _WORKER_BINDINGS, _WORKER_ENTITIES
    # Parent performed full hashes once. Worker uses only readonly mmaps and
    # rechecks unchanged filesystem entities before/after every bounded task.
    _OLD_ROWS = _WorkerRows(old_catalogue)
    _OLD_FP = np.load(old_fp, mmap_mode="r", allow_pickle=False)
    _WORKER_BINDINGS, _WORKER_ENTITIES = bindings, entities


class _WorkerRows:
    """Readonly mmap projection after the parent verified full source hashes."""
    def __init__(self, root):
        root = Path(root)
        manifest = _json(root / "manifest.json")
        self.keys = np.load(root / "keys.npy", mmap_mode="r", allow_pickle=False)
        self.offsets = np.load(root / "smiles_offsets.npy", mmap_mode="r", allow_pickle=False)
        self.strings = np.memmap(root / "smiles.utf8", mode="r", dtype=np.uint8)
        count = manifest["rows"]
        if (self.keys.shape != (count,) or self.keys.dtype != np.dtype("S14")
                or self.offsets.shape != (count + 1,) or self.offsets.dtype != np.dtype("<u8")
                or self.offsets[0] != 0 or self.offsets[-1] != len(self.strings)):
            raise ValueError("Verified old catalogue headers changed in worker")

    def rows(self, start, stop):
        output = []
        for index in range(start, stop):
            a, b = map(int, self.offsets[index:index + 2])
            if not 0 <= a <= b <= len(self.strings):
                raise ValueError("Invalid worker serialized string offsets")
            output.append((index, bytes(self.keys[index]), self.strings[a:b].tobytes().decode()))
        return output


def _fingerprint_task(items):
    from src.models.jestr_mist_retriever import _immutable_molecular_features, GRAPH_FEATURE_SCHEMA_VERSION
    from rdkit import rdBase
    if _OLD_ROWS is None or _OLD_FP is None:
        raise ValueError("Mechanical worker was not initialized")
    _stable(_WORKER_ENTITIES)
    result = []
    for index, key, text, old_index in items:
        reused = False
        category = "new_identity"
        if old_index >= 0:
            _, old_key, old_text = _OLD_ROWS.rows(old_index, old_index + 1)[0]
            if old_key != key:
                raise ValueError("Old/new official identity lookup disagrees")
            if text == old_text:
                packed = np.asarray(_OLD_FP[old_index]).tobytes()
                reused, category = True, "exact_identity_and_text_reused"
            else:
                category = "same_identity_changed_text_recomputed"
        if not reused:
            try:
                with rdBase.BlockLogs():
                    packed = _immutable_molecular_features.__wrapped__(
                        text, False, True, GRAPH_FEATURE_SCHEMA_VERSION)[-1]
            except Exception as error:
                raise ValueError("New mechanical fingerprint generation failed") from error
        if len(packed) != BYTES or packed[-1] & 128:
            raise ValueError("Generated mechanical fingerprint has invalid packed bytes")
        result.append((index, key, hashlib.sha256(text.encode()).hexdigest(), packed, category))
    _stable(_WORKER_ENTITIES)
    return result


def _row_binding(rows, start, stop, binding_sha):
    digest = hashlib.sha256()
    for _, key, text in rows.rows(start, stop):
        digest.update(key)
        digest.update(hashlib.sha256(text.encode()).digest())
    return {"binding_sha256": binding_sha, "start": start, "stop": stop,
        "rows_sha256": digest.hexdigest()}


def _receipt_path(output, start, stop):
    return output / "shards" / f"rows_{start:012d}_{stop:012d}.json"


def _validated_receipts(output, rows, values, bitmap, binding_sha, shard_rows, *, repair_bitmap=True):
    receipts, covered = [], np.zeros(len(rows), dtype=bool)
    expected_paths = set()
    for start in range(0, len(rows), shard_rows):
        stop = min(len(rows), start + shard_rows)
        path = _receipt_path(output, start, stop)
        expected_paths.add(path.name)
        if not path.exists():
            continue
        if path.is_symlink():
            raise ValueError("Mechanical shard receipt cannot be a symlink")
        row = _json(path)
        if row.get("complete") is not True or any(row.get(k) != value for k, value in _row_binding(rows, start, stop, binding_sha).items()):
            raise ValueError("Mechanical shard source/row binding differs")
        if hashlib.sha256(values[start:stop].tobytes()).hexdigest() != row.get("fingerprint_bytes_sha256"):
            raise ValueError("Committed mechanical fingerprint rows changed")
        counts = row.get("counts", {})
        if (set(counts) != {"exact_identity_and_text_reused", "same_identity_changed_text_recomputed", "new_identity"}
                or any(type(count) is not int or count < 0 for count in counts.values())
                or sum(counts.values()) != stop - start):
            raise ValueError("Mechanical shard counts do not cover every row")
        covered[start:stop] = True
        receipts.append(row)
    unknown = [path.name for path in (output / "shards").glob("*.json") if path.name not in expected_paths]
    if unknown:
        raise ValueError("Unknown/replayed mechanical shard receipt")
    # Receipts are authoritative commits. A crash after bytes/bitmap flush but
    # before the atomic receipt leaves an uncommitted shard to retry explicitly.
    repaired = int(np.count_nonzero(bitmap != covered))
    if repaired and repair_bitmap:
        bitmap[:] = covered
        bitmap.flush()
    return receipts, covered, repaired


def _write_shard(*, output, rows, values, bitmap, start, stop, binding_sha,
                 old_key_order, old_sorted_keys, executor, task_rows, max_pending):
    expected = rows.rows(start, stop)
    indices = np.searchsorted(old_sorted_keys, np.asarray([key for _, key, _ in expected], dtype="S14"))
    old_ids = np.full(len(expected), -1, dtype=np.int64)
    valid = indices < len(old_sorted_keys)
    valid_positions = np.flatnonzero(valid)
    matched = old_sorted_keys[indices[valid]] == np.asarray([expected[i][1] for i in valid_positions], dtype="S14")
    old_ids[valid_positions[matched]] = old_key_order[indices[valid_positions[matched]]]
    items = [(index, key, text, int(old_id)) for (index, key, text), old_id in zip(expected, old_ids)]
    pending, cursor, seen = {}, 0, np.zeros(stop - start, dtype=bool)
    counts = {"exact_identity_and_text_reused": 0, "same_identity_changed_text_recomputed": 0, "new_identity": 0}
    while cursor < len(items) or pending:
        while cursor < len(items) and len(pending) < max_pending:
            part = items[cursor:cursor + task_rows]
            cursor += len(part)
            pending[executor.submit(_fingerprint_task, part)] = part
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            part, actual = pending.pop(future), future.result()
            if len(part) != len(actual):
                raise ValueError("Mechanical worker omitted a row")
            for (index, key, text, _), (got, got_key, text_sha, packed, category) in zip(part, actual):
                position = index - start
                if (got != index or got_key != key or text_sha != hashlib.sha256(text.encode()).hexdigest()
                        or not 0 <= position < len(seen) or seen[position] or category not in counts):
                    raise ValueError("Mechanical worker changed/replayed row identity or input")
                values[index] = np.frombuffer(packed, dtype=np.uint8)
                seen[position] = True
                counts[category] += 1
    if not seen.all():
        raise ValueError("Mechanical shard did not complete every row")
    values.flush()
    bitmap[start:stop] = True
    bitmap.flush()
    row = {**_row_binding(rows, start, stop, binding_sha), "counts": counts,
        "fingerprint_bytes_sha256": hashlib.sha256(values[start:stop].tobytes()).hexdigest(),
        "complete": True}
    _atomic(_receipt_path(output, start, stop), row)
    return row


def prepare_stage5_mechanical_fingerprints(*, old_catalogue, old_mechanical_manifest,
        candidate_db, output, workers=20, task_rows=256, shard_rows=65536,
        max_pending=None, reserve_bytes=1024**3, budget_bytes=8 * 1024**3, resume=False):
    """Produce a new row-aligned matrix and old-consumer-compatible manifest."""
    from src.data.stage3_graph_cache import source_bindings
    from src.models.jestr_mist_retriever import _immutable_molecular_features
    if (any(type(v) is not int or v < 1 for v in (workers, task_rows, shard_rows, budget_bytes))
            or workers > 64 or type(reserve_bytes) is not int or reserve_bytes < 0):
        raise ValueError("Invalid mechanical producer resource budget")
    max_pending = workers * 2 if max_pending is None else max_pending
    if type(max_pending) is not int or not 1 <= max_pending <= workers * 4:
        raise ValueError("Mechanical worker prefetch must be bounded")
    supplied = Path(output).absolute()
    if any(path.is_symlink() for path in (supplied, *supplied.parents)):
        raise ValueError("Mechanical output cannot contain symlinks")
    output = supplied.resolve()
    sources = [Path(old_catalogue).resolve(), Path(candidate_db).resolve(), Path(old_mechanical_manifest).resolve().parent]
    if any(output.is_relative_to(root) or root.is_relative_to(output) for root in sources):
        raise ValueError("Mechanical output must be separate from every old/new input asset")
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError("Mechanical output must be new or explicitly resumed")
    output.mkdir(parents=True, exist_ok=True)
    (output / "shards").mkdir(exist_ok=True)
    started = time.perf_counter()
    with (output / "producer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(path.is_symlink() for path in output.rglob("*")):
            raise ValueError("Owned mechanical output contains a symlink")
        old, old_manifest, fp_path, old_fp, fp_integrity = _read_old(old_catalogue, old_mechanical_manifest)
        rows = _Rows(candidate_db)
        if len(set(map(bytes, old.keys))) != len(old) or len(set(map(bytes, rows.keys))) != len(rows):
            raise ValueError("Mechanical migration requires unique official catalogue identities")
        old_order = np.argsort(old.keys, kind="stable")
        old_sorted = np.asarray(old.keys[old_order])
        entities = _source_entities(old, rows, old_mechanical_manifest, fp_path)
        bindings = source_bindings()
        binding = {"format": FORMAT, "old_catalogue_manifest_sha256": old.sha,
            "old_mechanical_manifest_sha256": _sha(old_mechanical_manifest),
            "old_mechanical_fingerprint_sha256": old_manifest["mechanical_fingerprints"]["sha256"],
            "candidate_db_cv_manifest_sha256": rows.sha,
            "row_keys_sha256": rows.manifest["files"]["keys.npy"]["sha256"],
            "serialized_smiles_sha256": rows.manifest["files"]["smiles.utf8"]["sha256"],
            "mechanical_graph": bindings, "graph_helper_sha256": hashlib.sha256(
                inspect.getsource(_immutable_molecular_features.__wrapped__).encode()).hexdigest(),
            "producer_sha256": _sha(__file__), "rows": len(rows), "shard_rows": shard_rows,
            "reuse_policy": "official_key_and_exact_serialized_text_only_else_original_helper"}
        binding_sha = _digest(binding)
        producer = output / "producer_manifest.json"
        if producer.exists():
            if _json(producer) != binding:
                raise ValueError("Mechanical resume source/helper/row binding differs")
        else:
            _atomic(producer, binding)
        pending_path = output / "mechanical_fingerprints.pending.npy"
        final_path = output / "mechanical_fingerprints.npy"
        bitmap_path = output / "complete_bitmap.npy"
        final_manifest = output / "mechanical_fingerprints_manifest.json"
        final = _json(final_manifest) if final_manifest.exists() else None
        if final is not None:
            descriptor = final["mechanical_fingerprints"]
            if final.get("producer_binding_sha256") != binding_sha or not final.get("complete"):
                raise ValueError("Completed mechanical manifest binding differs")
            if _sha(final_path) != descriptor["sha256"] or final_path.stat().st_size != descriptor["size_bytes"]:
                raise ValueError("Completed mechanical fingerprint file changed")
            values = np.load(final_path, mmap_mode="r", allow_pickle=False)
            _validate_array(values, len(rows))
            bitmap = np.load(bitmap_path, mmap_mode="r+", allow_pickle=False)
            if bitmap.shape != (len(rows),) or bitmap.dtype != np.bool_:
                raise ValueError("Mechanical completion bitmap has another row universe")
            receipts, covered, repaired = _validated_receipts(output, rows, values, bitmap, binding_sha, shard_rows,
                repair_bitmap=False)
            if not covered.all() or repaired:
                raise ValueError("Completed mechanical output lacks intact completion evidence")
            _stable(entities)
            return {**final, "completion_reused_without_rewriting_bytes": True}
        needed = len(rows) * (BYTES + 1) + 1024 * 1024
        existing_owned_bytes = sum(path.stat().st_size for path in (pending_path, final_path, bitmap_path) if path.is_file())
        additional = max(0, needed - existing_owned_bytes)
        if needed > budget_bytes or shutil.disk_usage(output).free < additional + reserve_bytes:
            raise OSError("Mechanical output exceeds the new-disk budget; old files are untouched")
        # A crash between final-array rename and final manifest publication can
        # retain the exact owned bytes and proceed without re-encoding.
        matrix_path = final_path if final_path.exists() else pending_path
        if matrix_path.exists():
            if not resume:
                raise FileExistsError("Unpublished mechanical output needs explicit resume")
            values = np.load(matrix_path, mmap_mode="r+", allow_pickle=False)
            _validate_array(values, len(rows))
        else:
            values = np.lib.format.open_memmap(pending_path, mode="w+", dtype=np.uint8, shape=(len(rows), BYTES))
            matrix_path = pending_path
        if bitmap_path.exists():
            bitmap = np.load(bitmap_path, mmap_mode="r+", allow_pickle=False)
            if bitmap.shape != (len(rows),) or bitmap.dtype != np.bool_:
                raise ValueError("Mechanical completion bitmap has another row universe")
        else:
            bitmap = np.lib.format.open_memmap(bitmap_path, mode="w+", dtype=bool, shape=(len(rows),))
            bitmap[:] = False
            bitmap.flush()
        receipts, covered, repaired = _validated_receipts(output, rows, values, bitmap, binding_sha, shard_rows)
        completed_before = int(covered.sum())
        try:
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                    initializer=_worker_init, initargs=(str(Path(old_catalogue).resolve()), str(fp_path), entities, bindings)) as executor:
                for start in range(0, len(rows), shard_rows):
                    stop = min(len(rows), start + shard_rows)
                    if covered[start:stop].all():
                        continue
                    row = _write_shard(output=output, rows=rows, values=values, bitmap=bitmap,
                        start=start, stop=stop, binding_sha=binding_sha, old_key_order=old_order,
                        old_sorted_keys=old_sorted, executor=executor, task_rows=task_rows, max_pending=max_pending)
                    receipts.append(row)
                    covered[start:stop] = True
                    _stable(entities)
                    print(json.dumps({"event": "stage5_mechanical_fp_shard_complete",
                        "completed_rows": int(covered.sum()), "rows": len(rows)}), flush=True)
        except Exception as error:
            _atomic(output / "failure.json", {"status": "FAILED", "error_class": type(error).__name__,
                "committed_rows": int(covered.sum()), "row_count": len(rows),
                "partial_bytes_and_bitmap_preserved": True, "binding_sha256": binding_sha})
            raise
        if not covered.all() or not bitmap.all():
            raise ValueError("Mechanical production omitted catalogue rows")
        values.flush()
        del values
        if matrix_path != final_path:
            os.replace(matrix_path, final_path)
        _stable(entities)
        total_counts = {key: sum(row["counts"][key] for row in receipts) for key in (
            "exact_identity_and_text_reused", "same_identity_changed_text_recomputed", "new_identity")}
        descriptor = {"path": final_path.name, "sha256": _sha(final_path),
            "size_bytes": final_path.stat().st_size, "shape": [len(rows), BYTES],
            "dtype": "uint8", "bits": BITS, "bitorder": "little"}
        report = {"format": FORMAT, "complete": True, "rows": len(rows),
            "candidate_db_cv_manifest_sha256": rows.sha, "row_keys_sha256": binding["row_keys_sha256"],
            "mechanical_graph": bindings, "mechanical_fingerprints": descriptor,
            "producer_binding_sha256": binding_sha, "input_binding": binding,
            "fingerprints_recomputed": total_counts["same_identity_changed_text_recomputed"] + total_counts["new_identity"],
            "counts": total_counts, "learned_vectors_used": False, "old_input_assets_modified": False,
            "old_input_full_integrity": {"catalogue": old.verifier.report(), "fingerprints": fp_integrity},
            "new_catalogue_full_integrity": rows.verifier.report(), "resumed_committed_rows": completed_before,
            "unpublished_bitmap_rows_repaired": repaired, "workers": workers,
            "elapsed_seconds": time.perf_counter() - started,
            "completed_at_utc": datetime.now(timezone.utc).isoformat()}
        _atomic(final_manifest, report)
        return report
