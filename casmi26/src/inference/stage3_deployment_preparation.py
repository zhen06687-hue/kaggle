"""Spawned observed-only deployment chemistry; all neural work stays in parent.

Workers use only the bundled structural catalogue, original structures, portable
identities, reference spectra and fixed Stage2 configuration. They neither load
checkpoints nor read training metadata, fold manifests or validation annotations.
"""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

_CONTEXT = None


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _asset(root, name):
    relative = Path(name)
    path = root / relative
    if relative.is_absolute() or ".." in relative.parts or path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError("Unsafe deployment structural asset path")
    return path


def _stamp(path):
    value = path.stat()
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)


def _structural_snapshot(root):
    """Hash only used structural assets once, never model/embedding payloads."""
    manifest = json.loads((root / "stage3_bundle_manifest.json").read_text())
    if manifest.get("model_scope") != "5fold_ensemble":
        raise ValueError("Deployment preparation requires the five-fold bundle scope")
    inventory = {}
    for item in manifest.get("files", []):
        if item["path"] in inventory:
            raise ValueError("Duplicate deployment bundle asset")
        inventory[item["path"]] = item
    names = {"catalog/manifest.json", "stage2_index/manifest.json", "stage2_config.json", "original_candidates.parquet"}
    catalog = json.loads(_asset(root, "catalog/manifest.json").read_text())
    if catalog.get("embeddings"):
        raise ValueError("CPU preparation requires a structural catalogue without learned embeddings")
    names.update("catalog/" + name for name in catalog["files"])
    index = json.loads(_asset(root, "stage2_index/manifest.json").read_text())
    names.update("stage2_index/" + item["name"] for item in index["files"])
    if manifest.get("original_identity_cache_included", False):
        names.update(("original_identity_cache/manifest.json", "original_identity_cache/identities.parquet"))
    snapshot = {}
    for name in sorted(names):
        if name not in inventory:
            raise ValueError("Deployment structural asset is not covered by bundle inventory")
        path = _asset(root, name)
        before = _stamp(path)
        item = inventory[name]
        if before[2] != item["size_bytes"] or _sha(path) != item["sha256"] or _stamp(path) != before:
            raise ValueError("Deployment structural asset checksum changed")
        snapshot[name] = before
    return snapshot, bool(manifest.get("original_identity_cache_included", False))


def _assert_snapshot(root, snapshot):
    for name, expected in snapshot.items():
        if _stamp(_asset(root, name)) != tuple(expected):
            raise ValueError("Deployment structural asset changed after verification")


def _initialize(root, snapshot, identities_included, hide_cuda=True):
    global _CONTEXT
    root, started = Path(root), time.monotonic()
    if hide_cuda:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["POLARS_MAX_THREADS"] = "1"
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        import torch
        torch.set_num_threads(1)
    _assert_snapshot(root, snapshot)
    from src.data.stage3_portable_identity_cache import load_portable_identity_cache
    from src.inference.stage3_bundle import validate_stage2_config
    from src.pipeline.stage2 import collect_molecule_features, rank_feature_candidates
    from src.pipeline.stage3_evaluation import OriginalCandidateCatalogue
    from src.retrieval.candidate_db import CandidateDB
    from src.retrieval.spectral_library import SpectrumLibrary
    identities = (load_portable_identity_cache(root / "original_identity_cache", root / "original_candidates.parquet")
                  if identities_included else None)
    originals = OriginalCandidateCatalogue(root / "original_candidates.parquet", identity_cache=identities)
    database = CandidateDB(root / "catalog", verify_hashes=False)
    library = SpectrumLibrary(root / "stage2_index")
    references = library.metadata["row_id"].to_numpy()
    if len(references) == 0:
        raise ValueError("Deployment reference library is empty")
    known = set(library.metadata["tautomer_inchikey14"].drop_nulls().unique().to_list())
    config = validate_stage2_config(json.loads((root / "stage2_config.json").read_text()))
    config = {**config, "top_k": 2**31 - 1, "variant": "entropy_multi_analog"}
    def stage2(observed):
        features = collect_molecule_features(observed, library, references, candidate_keys=known,
                                            config=config, enable_analog=True)
        return rank_feature_candidates(features, config=config, variant="entropy_multi_analog")
    _CONTEXT = (originals, database, stage2, identities, time.monotonic() - started)


def _prepare(item):
    from dataclasses import replace
    from src.data.stage3_prepared_graphs import prepare_molecular_graph_features
    from src.pipeline.stage2 import observed_spectra
    from src.pipeline.stage3_gpu_scoring import prepare_query_features
    identifier, observed = item
    observed = observed_spectra(observed)
    originals, database, stage2, identities, initialization = _CONTEXT
    started = time.monotonic()
    prepared = prepare_query_features(observed, originals, None, expanded_database=database,
                                      stage2_predictor=stage2, identity_cache=identities)
    graph_features = prepare_molecular_graph_features(prepared.candidates, identity_cache=identities)
    prepared = replace(prepared, graph_features=graph_features)
    return identifier, prepared, time.monotonic() - started, os.getpid(), initialization


def _terminate_owned(executor, grace_seconds=5.):
    # These handles belong only to this executor, never a training/controller PID.
    processes = list((getattr(executor, "_processes", None) or {}).values())
    for process in processes:
        if process.is_alive():
            process.terminate()
    deadline = time.monotonic() + grace_seconds
    for process in processes:
        process.join(timeout=max(0., deadline - time.monotonic()))
    for process in processes:
        if process.is_alive():
            process.kill()
            process.join(timeout=.2)
    executor.shutdown(wait=False, cancel_futures=True)


def deployment_worker_count(workers=None):
    if workers is None or (type(workers) is int and workers == 0):
        return min(12, os.cpu_count() or 1)
    if type(workers) is not int or not 1 <= workers <= 12:
        raise ValueError("Deployment preparation workers must be in1..12, or0/None for auto")
    return workers


def iter_deployment_prepared_queries(bundle_root, queries, *, workers=None, output_directory=None):
    """Yield (actual ID, expanded PreparedQuery) in original input order.

    No structural truth label or model object is dispatched. At most2×workers pending
    and ready results are retained. Close the iterator in a parent finally block
    on GPU failure/timeout; only its own CPU children are then terminated.
    """
    global _CONTEXT
    from src.pipeline.stage2 import observed_spectra
    root, workers = Path(bundle_root).resolve(), deployment_worker_count(workers)
    started = time.monotonic()
    snapshot, identities = _structural_snapshot(root)
    source = iter(queries)
    seen, initialization = set(), {}
    report = {"workers": workers, "submitted_queries": 0, "completed_queries": 0, "yielded_queries": 0,
              "max_inflight": 0, "max_ready": 0, "sum_worker_task_wall_seconds": 0.,
              "status": "running", "observed_only_tasks": True, "neural_weights_loaded_in_workers": False,
              "raw_training_metadata_loaded": False, "cv_truth_or_fold_masks_loaded": False,
              "asset_scope": "Bundled structures and approved Stage2 reference library only",
              "cuda_operations_in_preparation": False}
    def item():
        identifier, observed = next(source)
        if not isinstance(identifier, str) or not identifier.strip() or identifier in seen:
            raise ValueError("Deployment query IDs must be distinct nonempty strings")
        seen.add(identifier)
        return identifier, observed_spectra(observed)
    def received(value):
        identifier, prepared, elapsed, pid, cold_start = value
        report["completed_queries"] += 1
        report["sum_worker_task_wall_seconds"] += elapsed
        initialization[str(pid)] = cold_start
        return identifier, prepared
    executor, completed = None, False
    try:
        if workers == 1:
            _initialize(root, snapshot, identities, hide_cuda=False)
            while True:
                try:
                    current = item()
                except StopIteration:
                    break
                report["submitted_queries"] += 1
                result = received(_prepare(current))
                report["yielded_queries"] += 1
                yield result
        else:
            executor = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                initializer=_initialize, initargs=(root, snapshot, identities))
            pending, ready, exhausted, next_index = {}, {}, False, 0
            while pending or ready or not exhausted:
                while not exhausted and len(pending) + len(ready) < 2 * workers:
                    try:
                        current = item()
                    except StopIteration:
                        exhausted = True
                        break
                    sequence = report["submitted_queries"]
                    pending[executor.submit(_prepare, current)] = sequence
                    report["submitted_queries"] += 1
                    report["max_inflight"] = max(report["max_inflight"], len(pending) + len(ready))
                while next_index in ready:
                    result = ready.pop(next_index)
                    next_index += 1
                    report["yielded_queries"] += 1
                    yield result
                if pending:
                    finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in finished:
                        ready[pending.pop(future)] = received(future.result())
                    report["max_ready"] = max(report["max_ready"], len(ready))
        _assert_snapshot(root, snapshot)
        completed = True
        report["status"] = "completed"
    except GeneratorExit:
        report["status"] = "cancelled_by_parent"
        raise
    except BaseException:
        report["status"] = "failed"
        raise
    finally:
        if executor is not None:
            if completed:
                executor.shutdown(wait=True, cancel_futures=True)
            else:
                _terminate_owned(executor)
        _CONTEXT = None
        report["elapsed_seconds"] = time.monotonic() - started
        report["elapsed_scope"] = "Structural verification, worker startup and ordered iteration including parent GPU overlap"
        report["worker_initialization_wall_seconds"] = initialization
        if output_directory is not None:
            target = Path(output_directory) / "stage3_deployment_preparation_report.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            pending_path = target.with_suffix(".json.pending")
            pending_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            pending_path.replace(target)
