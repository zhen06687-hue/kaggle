#!/usr/bin/env python3
"""Probe actual CUDA fold-catalogue encoding without publishing any index.

Reads a bounded catalogue prefix and the same audited five model inputs as the
formal encoder. Only this diagnostic's new JSON report is written. A successful
probe establishes neither full-catalogue completion nor OOF model quality.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import multiprocessing
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.retrieval import catalog_embeddings as embedding


def prepare_probe_features(database, count, *, mechanical, graph_cache=None, workers=12,
                           task_rows=64, max_pending=None):
    """Run the CUDA-hiding initializer only in spawned CPU child processes."""
    if (any(type(value) is not int or value < 1 for value in (count, workers, task_rows))
            or count > 8192 or count > len(database) or workers > 12):
        raise ValueError('Probe requires 1..8192 rows, 1..12 CPU workers and positive task rows')
    max_pending = workers if max_pending is None else max_pending
    if type(max_pending) is not int or not 1 <= max_pending <= 2 * workers:
        raise ValueError('Probe pending CPU tasks must be bounded by twice workers')
    features, cursor = [], 0
    # Do not call embedding._worker_init in this parent: it intentionally masks
    # CUDA_VISIBLE_DEVICES for children and would disable the probe's GPU.
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
            initializer=embedding._worker_init,
            initargs=(mechanical, str(graph_cache) if graph_cache is not None else None)) as executor:
        for rows, prepared in embedding._feature_batches(database, 0, count, task_rows, executor,
                                                         max_pending, embedding._digest(mechanical)):
            if rows[0][0] != cursor:
                raise ValueError('Probe CPU feature rows do not match the catalogue prefix')
            features.extend(prepared)
            cursor += len(rows)
    if cursor != count:
        raise ValueError('Probe CPU preparation omitted catalogue rows')
    return features


def validate_probe_vectors(vectors, rows):
    import numpy as np
    if set(vectors) != set(range(5)):
        raise ValueError('Probe must encode each independent fold space')
    result = []
    for fold in range(5):
        block = vectors[fold]
        if block.shape != (rows, 256) or block.dtype != np.dtype('<f2'):
            raise ValueError('Probe vectors must have row-aligned float16 [N,256] shape')
        norms = np.linalg.norm(np.asarray(block, dtype=np.float32), axis=1)
        if not np.isfinite(block).all() or np.any(np.abs(norms - 1) > 2e-3):
            raise ValueError('Probe vectors are nonfinite or not L2 normalized')
        result.append({'fold': fold, 'rows': rows, 'finite': True,
                       'max_l2_norm_error': float(np.max(np.abs(norms - 1)))})
    return result


def probe(*, candidate_db, fold_models, cv_root, raw_train, metadata, observed_cache_manifest,
          output, graph_cache=None, rows=4096, workers=12, cpu_task_rows=64,
          max_pending=None, precision='bf16', max_nodes=750000, max_edges=2000000):
    import numpy as np
    import torch
    from src.data.stage3_graph_cache import source_bindings
    from src.retrieval.candidate_db import CandidateDB
    if (type(rows) is not int or not 1 <= rows <= 8192 or type(workers) is not int
            or not 1 <= workers <= 12 or type(cpu_task_rows) is not int or cpu_task_rows < 1
            or any(type(value) is not int or value < 1 for value in (max_nodes, max_edges))
            or precision not in {'bf16', 'fp16', 'fp32'}):
        raise ValueError('Invalid GPU probe row/CPU/precision/node/edge resource limits')
    if not torch.cuda.is_available():
        raise RuntimeError('Actual CUDA hardware is required; CPU checks cannot pass this GPU probe')
    if precision == 'bf16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('Selected CUDA device does not support BF16')
    candidate_db, output = Path(candidate_db).resolve(), Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError('GPU probe report must be a new regular file')
    output = output.resolve()
    if (output.is_relative_to(candidate_db)
            or output.is_relative_to(Path(__file__).resolve().parents[2])):
        raise ValueError('GPU probe report must be separate from the catalogue and Git checkout')
    started = time.perf_counter()
    catalogue_sha = embedding._sha(candidate_db / 'manifest.json')
    models_sha = embedding._sha(fold_models)
    database = CandidateDB(candidate_db, verify_hashes=True)
    if len(database) < rows:
        raise ValueError('Catalogue contains fewer rows than requested by the probe')
    models, proofs = embedding._load_fold_models(fold_models, cv_root=cv_root, metadata=metadata,
        raw_train=raw_train, observed_cache_manifest=observed_cache_manifest, device='cuda')
    mechanical = source_bindings()
    cpu_started = time.perf_counter()
    before_cuda_setting = os.environ.get('CUDA_VISIBLE_DEVICES')
    features = prepare_probe_features(database, rows, mechanical=mechanical, graph_cache=graph_cache,
                                      workers=workers, task_rows=cpu_task_rows, max_pending=max_pending)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != before_cuda_setting:
        raise RuntimeError('CPU preparation unexpectedly changed the parent CUDA device setting')
    cpu_seconds = time.perf_counter() - cpu_started
    torch.cuda.synchronize()
    precision_checks = embedding.validate_fold_precision(features, models, device='cuda', precision=precision)
    torch.cuda.reset_peak_memory_stats()
    gpu_started = time.perf_counter()
    encoded, chunks = 0, []
    with torch.inference_mode():
        for start, stop, vectors, packed, stats in embedding._encode_fold_batch(
                features, models, device='cuda', precision=precision, max_nodes=max_nodes, max_edges=max_edges):
            if start != encoded or packed.shape != (stop - start, 533) or packed.dtype != np.uint8:
                raise ValueError('GPU probe output rows/fingerprints are misaligned')
            validations = validate_probe_vectors(vectors, stop - start)
            chunks.append({'start': start, 'stop': stop, **stats, 'fold_vectors': validations})
            encoded = stop
    torch.cuda.synchronize()
    gpu_seconds = time.perf_counter() - gpu_started
    if (encoded != rows or embedding._sha(candidate_db / 'manifest.json') != catalogue_sha
            or embedding._sha(fold_models) != models_sha or source_bindings() != mechanical):
        raise ValueError('GPU probe did not finish the prefix or an immutable input changed')
    report = {
        'format': 'casmi26-actual-fold-catalogue-gpu-probe-v1', 'status': 'GPU_PREFLIGHT_PASSED',
        'purpose': 'bounded_gpu_preflight_only', 'full_catalogue_encoded': False,
        'index_published': False, 'cv_quality_evaluated': False,
        'gpu_name': torch.cuda.get_device_name(), 'torch_version': torch.__version__,
        'precision': precision, 'autocast_enabled': precision != 'fp32', 'inference_mode': True,
        'catalogue_rows': len(database), 'prefix_rows_encoded': rows, 'fold_models': 5,
        'candidate_db_manifest_sha256': catalogue_sha, 'fold_models_manifest_sha256': models_sha,
        'prefix_row_keys_sha256': hashlib.sha256(database.keys[:rows].tobytes()).hexdigest(),
        'folds': proofs, 'mechanical_graph': mechanical,
        'precision_validation_first_rows': precision_checks, 'actual_splits': chunks,
        'max_actual_batch_rows': max(chunk['rows'] for chunk in chunks),
        'max_actual_nodes': max(chunk['nodes'] for chunk in chunks),
        'max_actual_edges': max(chunk['edges'] for chunk in chunks),
        'peak_cuda_memory_bytes': torch.cuda.max_memory_allocated(),
        'cpu_preparation_seconds': cpu_seconds, 'gpu_encoding_seconds': gpu_seconds,
        'total_seconds': time.perf_counter() - started,
        'prefix_rows_per_gpu_second': rows / gpu_seconds,
        'cpu_workers': workers, 'cpu_task_rows': cpu_task_rows,
        'max_pending_cpu_tasks': max_pending if max_pending is not None else workers,
        'max_nodes_budget': max_nodes, 'max_edges_budget': max_edges,
        'completed_at_utc': datetime.now(timezone.utc).isoformat(),
    }
    embedding._atomic_json(output, report)
    return report


def main(argv=None):
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('candidate-db', 'fold-models', 'cv-root', 'raw-train', 'metadata',
                 'observed-cache-manifest', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--graph-cache', type=Path)
    parser.add_argument('--rows', type=int, default=4096)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--cpu-task-rows', type=int, default=64)
    parser.add_argument('--max-pending', type=int)
    parser.add_argument('--precision', choices=['bf16', 'fp16', 'fp32'], default='bf16')
    parser.add_argument('--max-nodes', type=int, default=750000)
    parser.add_argument('--max-edges', type=int, default=2000000)
    args = parser.parse_args(argv)
    result = probe(**vars(args))
    print(json.dumps(result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
