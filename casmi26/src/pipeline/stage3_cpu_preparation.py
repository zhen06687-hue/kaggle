"""Bounded spawned CPU chemistry preparation; model/CUDA work stays in parent."""
from __future__ import annotations
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import multiprocessing as mp
import os
from pathlib import Path
import time

_CONTEXT = None
CPU_GRAPH_CACHE_CAPACITY = 32768


def _initialize(specification, base, output, fold, provenance, hide_cuda=True):
    global _CONTEXT
    # A spawned interpreter owns no parent's CUDA context. Hide CUDA before any
    # optional runtime probe; constructing this runner never loads a checkpoint.
    if hide_cuda:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        import torch
        torch.set_num_threads(1)
    from scripts.evaluate_stage3 import EvaluationRunner
    from src.pipeline.stage3_evaluation import FoldCandidatePolicy
    runner = EvaluationRunner(specification, base, output=Path(output), device="cpu")
    if hide_cuda:
        # Twelve CPU workers must not each grow the remote single-process300k
        # LRU. This changes eviction only, never the exact helper/disk bytes.
        from src.models.jestr_mist_retriever import configure_molecular_graph_cache
        configure_molecular_graph_cache(maxsize=CPU_GRAPH_CACHE_CAPACITY, preserve_existing=True)
    policy = FoldCandidatePolicy(runner.cv / f"fold_{fold}", metadata_path=runner.metadata,
                                 identity_cache=runner.identity_cache)
    originals = runner.originals(fold)
    _CONTEXT = runner, policy, originals, fold, provenance


def _prepare_query(item):
    from dataclasses import replace
    from src.pipeline.stage3_gpu_scoring import prepare_query_features
    from src.data.stage3_prepared_graphs import prepare_molecular_graph_features
    from src.pipeline.stage2 import observed_spectra
    identifier, observed = item
    observed = observed_spectra(observed)
    runner, policy, originals, fold, provenance = _CONTEXT
    stage2 = runner.stage2_predictor(fold, None, identifier)
    prepared = tuple(prepare_query_features(observed, originals, policy,
        retriever_provenance=provenance,
        expanded_database=runner.database if contrast == "expanded" else None,
        stage2_predictor=stage2, identity_cache=runner.identity_cache)
        for contrast in ("original", "expanded"))
    # Preserve every(smiles,key,mass) identity token. The helper shares exact
    # SMILES graph bytes internally, including overlap between both contrasts.
    graphs = prepare_molecular_graph_features([candidate for query in prepared for candidate in query.candidates],
                                             identity_cache=runner.identity_cache)
    return tuple(replace(query, graph_features=graphs) for query in prepared)


def _terminate_owned_executor(executor, grace_seconds=5):
    # ProcessPoolExecutor exposes no bounded terminate API before Python3.14.
    # Retain only its own Process handles; never find/signal external processes.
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


def iter_prepared_queries(specification, manifest_directory, output, fold, retriever_provenance,
                          queries, *, workers=4):
    """Yield original/expanded pairs in source order with at most2×workers live.

    Tasks contain only grouping IDs and whitelisted observations, never truth
    annotations. Read-only fold policies/reference masks remain the original
    implementation. No model state is passed, loaded, or invoked here.
    """
    if type(workers) is not int or not 1 <= workers <= 16:
        raise ValueError("CPU preparation workers must be in1..16")
    from src.pipeline.stage2 import observed_spectra
    # Whitelist before pickling: accidental labels never reach worker tasks.
    source = iter((identifier, observed_spectra(observed)) for identifier, observed in queries)
    if workers == 1:
        _initialize(specification, manifest_directory, output, fold, retriever_provenance, hide_cuda=False)
        try:
            for item in source:
                yield _prepare_query(item)
        finally:
            global _CONTEXT
            _CONTEXT = None
        return
    executor = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
        initializer=_initialize, initargs=(specification, manifest_directory, output, fold, retriever_provenance))
    pending, ready, exhausted = {}, {}, False
    submitted, next_index, completed = 0, 0, False
    try:
        while pending or ready or not exhausted:
            while not exhausted and len(pending) + len(ready) < 2 * workers:
                try:
                    item = next(source)
                except StopIteration:
                    exhausted = True
                    break
                pending[executor.submit(_prepare_query, item)] = submitted
                submitted += 1
            while next_index in ready:
                result = ready.pop(next_index)
                next_index += 1
                yield result
            if pending:
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    ready[pending.pop(future)] = future.result()
        completed = True
    finally:
        if completed:
            executor.shutdown(wait=True, cancel_futures=True)
        else:
            _terminate_owned_executor(executor)
