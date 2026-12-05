"""FP32 batched FormulaNet inference with unchanged mechanical chemistry.

Candidate generation always calls the existing observed-only generator on CPU.
Prepared universes can be reused across models only when the observations and
mechanical generation configuration agree. No learned scores or query labels are
stored in a prepared batch. This module does not change checkpoint configuration,
weights, numerical-backend settings, formula bounds, spectra or peak limits.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import multiprocessing as mp
import time

import numpy as np

from src.pipeline.stage2 import observed_spectra
from src.pipeline.stage3_formula import (
    FORMULA_PIPELINE_VERSION, _GENERATION_CONFIG_FIELDS, _observed_formula_digest,
    collate_observed_formula_spectra, generate_formula_universe,
)


@dataclass(frozen=True)
class PreparedFormulaBatch:
    """Transient, model-independent universes; callers must not mutate contents."""
    generation_key: str
    observed_keys: tuple[str, ...]
    universes: tuple
    elapsed_seconds: float

    def report(self):
        return {"groups": len(self.universes), "generation_key": self.generation_key,
                "status_counts": dict(Counter(item.status for item in self.universes)),
                "elapsed_seconds": self.elapsed_seconds, "learned_features": False,
                "truth_candidate_injection": False}


def _positive_integer(value, name, *, maximum=None):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or value < 1 or (maximum is not None and value > maximum)):
        raise ValueError(f"{name} must be a positive integer" +
                         (f" <= {maximum}" if maximum is not None else ""))
    return int(value)


def _generation_key(config):
    config.validate()
    # These are the same mechanical fields as the persistent universe cache.
    # Optimization/architecture/checkpoint settings cannot affect generation.
    payload = {"version": FORMULA_PIPELINE_VERSION,
               "generation_config": {name: getattr(config, name) for name in _GENERATION_CONFIG_FIELDS}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _worker_initialize():
    import torch
    torch.set_num_threads(1)


def _worker_generate(payload):
    rows, config = payload
    return generate_formula_universe(rows, config)


def _groups(observed_groups):
    if not isinstance(observed_groups, Sequence) or isinstance(observed_groups, (str, bytes)):
        raise TypeError("observed_groups must be a sequence of spectrum groups")
    # The same whitelist as existing inference removes any supplied truth fields.
    return tuple(observed_spectra(group) for group in observed_groups)


def prepare_formula_many(config, observed_groups, *, workers=1):
    """Generate exactly the existing universes, with bounded asynchronous work.

    The returned object retains all generated universes in host memory so a
    caller can reuse them across ensemble checkpoints. Parallel workers receive
    only observed rows and configuration; no CUDA model is serialized or forked.
    """
    workers = _positive_integer(workers, "workers", maximum=64)
    generation_key = _generation_key(config)
    groups = _groups(observed_groups)
    observed_keys = tuple(_observed_formula_digest(group) for group in groups)
    started = time.monotonic()
    if workers == 1 or len(groups) < 2:
        universes = tuple(generate_formula_universe(group, config) for group in groups)
    else:
        count = min(workers, len(groups))
        output = [None] * len(groups)
        with ProcessPoolExecutor(max_workers=count, mp_context=mp.get_context("spawn"),
                                 initializer=_worker_initialize) as executor:
            pending = {}
            position = 0
            while position < min(2 * count, len(groups)):
                pending[executor.submit(_worker_generate, (groups[position], config))] = position
                position += 1
            while pending:
                completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in completed:
                    index = pending.pop(future)
                    output[index] = future.result()
                    if position < len(groups):
                        pending[executor.submit(_worker_generate, (groups[position], config))] = position
                        position += 1
        universes = tuple(output)
    return PreparedFormulaBatch(generation_key, observed_keys, universes,
                                time.monotonic() - started)


def _failure_result(universe, *, status=None, error=None):
    diagnostics = deepcopy(universe.diagnostics)
    if error is not None:
        diagnostics["error"] = str(error)
    return {"status": status or universe.status, "probabilities": {},
            "candidate_count": len(universe.candidates) if status is not None else 0,
            "diagnostics": diagnostics}


def predict_formula_many(predictor, observed_groups, *, batch_size=16, workers=1, prepared=None):
    """Return existing ``FormulaPredictor.predict`` result dictionaries in order.

    Each successful query keeps its original complete candidate universe and
    performs ONE softmax over all its valid candidates. Ragged spectra, peaks and
    candidate counts are masked. Failed generation/collation queries retain their
    individual status rather than invalidating unrelated successful batch rows.

    Models must already be FP32/eval, as guaranteed by FormulaPredictor. Ambient
    autocast is disabled. The function does not enable TF32, choose an attention
    backend or promise bitwise parity across device/batch kernels. Validate FP32
    tolerances and rankings on the intended device before changing runtime mode.
    ``predictor.provenance`` is neither changed nor copied into mechanical caches.
    """
    import torch

    batch_size = _positive_integer(batch_size, "batch_size")
    workers = _positive_integer(workers, "workers", maximum=64)
    groups = _groups(observed_groups)
    key = _generation_key(predictor.config)
    observed_keys = tuple(_observed_formula_digest(group) for group in groups)
    if prepared is None:
        prepared = prepare_formula_many(predictor.config, groups, workers=workers)
    elif not isinstance(prepared, PreparedFormulaBatch):
        raise TypeError("prepared must be a PreparedFormulaBatch")
    if (prepared.generation_key != key or prepared.observed_keys != observed_keys
            or len(prepared.universes) != len(groups)):
        raise ValueError("Prepared formula universes differ from observations or generation configuration")
    if predictor.model.training:
        raise ValueError("Batched FormulaNet inference requires eval mode")
    tensors = list(predictor.model.parameters()) + list(predictor.model.buffers())
    if any(tensor.is_floating_point() and tensor.dtype != torch.float32 for tensor in tensors):
        raise ValueError("Batched FormulaNet inference requires FP32 parameters and buffers")
    device_type = torch.device(predictor.device).type
    output = [None] * len(groups)
    successful = []
    for index, universe in enumerate(prepared.universes):
        if universe.status != "ok":
            output[index] = _failure_result(universe)
        else:
            if not universe.candidates or np.asarray(universe.features).shape != (len(universe.candidates), 16):
                raise ValueError("Successful formula universe has invalid candidate/feature dimensions")
            successful.append(index)
    for start in range(0, len(successful), batch_size):
        indices = successful[start:start + batch_size]
        try:
            inputs = collate_observed_formula_spectra([groups[index] for index in indices],
                top_peaks=predictor.config.top_peaks, device=predictor.device)
        except (TypeError, ValueError):
            valid = []
            # Diagnose malformed groups independently; healthy rows still run.
            for index in indices:
                try:
                    collate_observed_formula_spectra([groups[index]],
                        top_peaks=predictor.config.top_peaks, device="cpu")
                except (TypeError, ValueError) as error:
                    output[index] = _failure_result(prepared.universes[index],
                        status="spectrum_feature_failure", error=error)
                else:
                    valid.append(index)
            indices = valid
            if not indices:
                continue
            inputs = collate_observed_formula_spectra([groups[index] for index in indices],
                top_peaks=predictor.config.top_peaks, device=predictor.device)
        sizes = [len(prepared.universes[index].candidates) for index in indices]
        features = np.zeros((len(indices), max(sizes), 16), dtype=np.float32)
        mask = np.zeros((len(indices), max(sizes)), dtype=bool)
        for row, (index, size) in enumerate(zip(indices, sizes)):
            features[row, :size] = prepared.universes[index].features
            mask[row, :size] = True
        with torch.no_grad(), torch.autocast(device_type, enabled=False):
            candidate_mask = torch.as_tensor(mask, device=predictor.device)
            logits = predictor.model(**inputs,
                formula_features=torch.as_tensor(features, device=predictor.device),
                candidate_mask=candidate_mask).float()
            if logits.shape != mask.shape or not torch.isfinite(logits[candidate_mask]).all():
                raise RuntimeError("Nonfinite or incorrectly shaped batched formula inference logits")
            # Softmax sees exactly C valid logits per query, never Cmax padding
            # or separate candidate chunks. One host transfer avoids B syncs.
            probabilities = torch.cat([logits[row, :size].softmax(dim=-1)
                                       for row, size in enumerate(sizes)]).cpu().tolist()
        offset = 0
        for index, size in zip(indices, sizes):
            universe = prepared.universes[index]
            row_probabilities = probabilities[offset:offset + size]
            offset += size
            output[index] = {"status": "ok", "probabilities": {
                candidate.formula: probability
                for candidate, probability in zip(universe.candidates, row_probabilities)},
                "candidate_count": size, "diagnostics": deepcopy(universe.diagnostics)}
    return output
