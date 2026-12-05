"""Batched numerical Stage3 inference around unchanged CPU candidate semantics.

No weights or learned representations are shared across predictor instances.
Batching changes floating point reduction shapes; callers must record measured
numeric/ranking parity on the target device, rather than assert bit equality.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Mapping

import numpy as np
import torch

from src.pipeline.stage3_evaluation import (
    FEATURE_NAMES, Candidate, collect_query_features, collate_observed,
)


@dataclass(frozen=True)
class PreparedQuery:
    spectra: object
    candidates: tuple[Candidate, ...]
    features: dict
    graph_features: object | None = None


def prepare_query_features(observed, originals, policy, *, retriever_provenance=None,
                           expanded_database=None, stage2_predictor=None, ppm=15., identity_cache=None):
    """Execute the original CPU selection once, capturing its exact NN inputs."""
    captured = []
    class Capture:
        provenance = dict(retriever_provenance or {})
        def score(self, spectra, candidates):
            if captured:
                raise RuntimeError("Unexpected repeated retrieval call during CPU preparation")
            captured.append((spectra, tuple(candidates)))
            return np.zeros((len(candidates), 2), dtype=np.float64)
    features = collect_query_features(observed, originals, policy, Capture(),
        expanded_database=expanded_database, stage2_predictor=stage2_predictor,
        ppm=ppm, identity_cache=identity_cache)
    if len(captured) != 1:
        raise RuntimeError("CPU preparation did not capture candidate-aligned scoring")
    spectra, candidates = captured[0]
    return PreparedQuery(spectra, candidates, features)


def finalize_query_features(prepared, neural_scores, *, formula_prediction=None,
                            formula_provenance=None, retriever_provenance=None):
    """Restore the original feature schema without rerunning CPU chemistry."""
    from src.models.formula_net import formula_counts
    scores = np.asarray(neural_scores, dtype=np.float64)
    if scores.shape != (len(prepared.candidates), 2) or not np.isfinite(scores).all():
        raise ValueError("Batched retriever scores must be finite and candidate-aligned")
    result = deepcopy(prepared.features)
    prediction = {"status": "excluded_ablation", "probabilities": {}} if formula_prediction is None else formula_prediction
    if not isinstance(prediction, Mapping) or "probabilities" not in prediction:
        raise ValueError("Formula predictor returned invalid results")
    probabilities = prediction["probabilities"]
    by_counts = ({formula_counts(formula): float(value) for formula, value in probabilities.items()}
                 if formula_prediction is not None else {})
    for row, candidate, (cosine, fingerprint) in zip(result["candidates"], prepared.candidates, scores):
        if (row["smiles"], row["key"], row["formula"]) != (candidate.smiles, candidate.key, candidate.formula):
            raise ValueError("Prepared candidate identity or ordering changed")
        probability = 0.
        if formula_prediction is not None:
            try:
                probability = by_counts.get(formula_counts(candidate.formula), 0.)
            except ValueError:
                pass
        if not 0 <= probability <= 1 or not -1.00001 <= cosine <= 1.00001 or not 0 <= fingerprint <= 1.00001:
            raise ValueError("Candidate feature outside supported range")
        # Assignment preserves the original dict insertion/reduction order.
        row["features"]["cosine"] = (float(cosine) + 1.) / 2.
        row["features"]["fingerprint"] = float(fingerprint)
        row["features"]["formula"] = probability
    result.update(formula_status=prediction.get("status"), formula_diagnostics=prediction.get("diagnostics", {}),
                  formula_probabilities=probabilities,
                  active_features=[name for name in FEATURE_NAMES if name != "formula" or formula_prediction is not None],
                  formula_checkpoint_provenance=dict(formula_provenance or {}) if formula_prediction is not None else None)
    if retriever_provenance is not None:
        result["checkpoint_provenance"] = dict(retriever_provenance)
    return result


def collate_retriever_groups(observed_groups, *, device="cpu"):
    """Pad the exact single-query contract, including valid empty spectra."""
    if not observed_groups:
        raise ValueError("At least one observed query is required")
    singles = [collate_observed(group, device="cpu") for group in observed_groups]
    b, s, p = len(singles), max(row["mz"].shape[1] for row in singles), max(row["mz"].shape[2] for row in singles)
    arrays = {"mz": torch.zeros(b, s, p, dtype=torch.float32), "intensity": torch.zeros(b, s, p, dtype=torch.float32),
              "peak_mask": torch.zeros(b, s, p, dtype=torch.bool),
              "precursor_mz": torch.zeros(b, s, dtype=torch.float32), "metadata": torch.zeros(b, s, 8, dtype=torch.float32),
              "spectrum_mask": torch.zeros(b, s, dtype=torch.bool)}
    for i, row in enumerate(singles):
        ns, np_ = row["mz"].shape[1:]
        for name in ("mz", "intensity", "peak_mask"):
            arrays[name][i, :ns, :np_] = row[name][0]
        for name in ("precursor_mz", "metadata", "spectrum_mask"):
            arrays[name][i, :ns] = row[name][0]
    return {name: value.to(device) for name, value in arrays.items()}


def _positive_integer(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(name + " must be a positive integer")


def _fp32_eval(module):
    tensors = list(module.parameters()) + list(module.buffers())
    if module.training or any(value.is_floating_point() and value.dtype != torch.float32 for value in tensors):
        raise ValueError("Batched inference requires eval mode and FP32 model parameters")


def _validated_prepared_graphs(payloads):
    from src.data.stage3_prepared_graphs import merge_prepared_graphs
    prepared = merge_prepared_graphs(payloads)
    if prepared.require_single_component or not prepared.allow_unknown_elements:
        raise ValueError("Prepared graph policy differs from the original inference graph policy")
    return prepared


def score_retriever_many(predictor, observed_groups, candidate_groups, *, query_batch_size=32,
                         candidate_batch_size=512, molecular_provider=None, prepared_graphs=None):
    """Encode several queries per GPU call; return original candidate-aligned Nx2.

    A provider must be bound to this exact fold checkpoint and support
    lookup_many(candidates, device=...) returning embeddings/fingerprints/found.
    Missing exact serialized candidates are encoded by the current molecular
    tower. Provider assets must independently restrict their permitted CV/test
    scope; this function never constructs or broadens that scope.
    """
    from src.models.jestr_mist_retriever import molecular_graph_batch
    if prepared_graphs is not None:
        prepared_graphs = _validated_prepared_graphs(prepared_graphs)
    _positive_integer(query_batch_size, "query_batch_size")
    _positive_integer(candidate_batch_size, "candidate_batch_size")
    if len(observed_groups) != len(candidate_groups):
        raise ValueError("Observed and candidate query groups must align")
    _fp32_eval(predictor.spectrum)
    _fp32_eval(predictor.molecular)
    if molecular_provider is not None:
        expected = predictor.provenance.get("checkpoint_sha256")
        if not expected or molecular_provider.checkpoint_sha256 != expected:
            raise ValueError("Molecular embedding provider is bound to another checkpoint")
    outputs = [np.empty((len(group), 2), dtype=np.float64) for group in candidate_groups]
    active = [index for index, group in enumerate(candidate_groups) if len(group)]
    with torch.inference_mode(), torch.autocast(device_type=torch.device(predictor.device).type, enabled=False):
        for offset in range(0, len(active), query_batch_size):
            indices = active[offset:offset + query_batch_size]
            spectral = predictor.spectrum(**collate_retriever_groups([observed_groups[i] for i in indices], device=predictor.device))
            z, fp = spectral["embedding"].float(), spectral["fingerprint_logits"].float().sigmoid()
            unique, lookup, mappings = [], {}, []
            for index in indices:
                mapped = []
                for candidate in candidate_groups[index]:
                    key = (candidate.smiles, candidate.key, candidate.exact_mass)
                    if key not in lookup:
                        lookup[key] = len(unique)
                        unique.append(candidate)
                    mapped.append(lookup[key])
                mappings.append(mapped)
            chunks = []
            for start in range(0, len(unique), candidate_batch_size):
                candidates = unique[start:start + candidate_batch_size]
                n = len(candidates)
                vectors = torch.empty((n, z.shape[1]), dtype=torch.float32, device=predictor.device)
                targets = torch.empty((n, fp.shape[1]), dtype=torch.float32, device=predictor.device)
                found = torch.zeros(n, dtype=torch.bool, device=predictor.device)
                if molecular_provider is not None:
                    supplied = molecular_provider.lookup_many(candidates, device=predictor.device)
                    found = torch.as_tensor(supplied["found"], dtype=torch.bool, device=predictor.device)
                    supplied_vectors = torch.as_tensor(supplied["embeddings"], dtype=torch.float32, device=predictor.device)
                    supplied_targets = torch.as_tensor(supplied["fingerprints"], dtype=torch.float32, device=predictor.device)
                    if found.shape != (n,) or supplied_vectors.shape != vectors.shape or supplied_targets.shape != targets.shape:
                        raise ValueError("Invalid molecular embedding provider output shapes")
                    # FP16 catalogue storage can slightly perturb unit norms.
                    # Renormalize supplied rows as the existing offline adapter
                    # does; freshly encoded FP32 tower outputs stay unchanged.
                    vectors[found] = torch.nn.functional.normalize(supplied_vectors[found], dim=-1)
                    targets[found] = supplied_targets[found]
                missing = (~found).nonzero(as_tuple=True)[0]
                if len(missing):
                    missing_ids = missing.cpu().tolist()
                    if prepared_graphs is None:
                        graph = molecular_graph_batch([candidates[i].smiles for i in missing_ids], device=predictor.device)
                    else:
                        from src.data.stage3_prepared_graphs import assemble_prepared_graph_batch
                        graph = assemble_prepared_graph_batch([candidates[i] for i in missing_ids],
                                                             prepared_graphs, device=predictor.device)
                    vectors[missing], targets[missing] = predictor.molecular(**graph).float(), graph["fingerprints"].float()
                if not torch.isfinite(vectors).all() or not torch.isfinite(targets).all():
                    raise ValueError("Nonfinite molecular embedding or fingerprint")
                cosine = z @ vectors.T
                # Matrix product replaces per-query broadcast reductions. FP32
                # errors are measured by compare_neural_batches below.
                overlap = fp @ targets.T
                tanimoto = overlap / (fp.sum(-1)[:, None] + targets.sum(-1)[None, :] - overlap).clamp_min(1e-12)
                values = torch.stack((cosine, tanimoto), -1).cpu().numpy()
                if not np.isfinite(values).all():
                    raise ValueError("Nonfinite batched neural scores")
                chunks.append(values)
            scores = np.concatenate(chunks, axis=1)
            for row, (index, mapped) in enumerate(zip(indices, mappings)):
                outputs[index] = scores[row, mapped].astype(np.float64, copy=True)
    return outputs


def score_reference_prepared(predictor, observed, candidates, prepared_graphs, *, batch_size=128):
    """Original B1/128 scoring operations using verified bytes instead of RDKit.

    This intentionally keeps the original per-query fingerprint broadcast/sum
    and graph candidate order. Target-device preflight must independently compare
    this implementation with the unchanged original ``predictor.score`` oracle.
    """
    from src.data.stage3_prepared_graphs import assemble_prepared_graph_batch
    _positive_integer(batch_size, "reference_batch_size")
    _fp32_eval(predictor.spectrum)
    _fp32_eval(predictor.molecular)
    prepared_graphs = _validated_prepared_graphs(prepared_graphs)
    if not candidates:
        return np.empty((0, 2), dtype=np.float32)
    scores = []
    with torch.inference_mode(), torch.autocast(device_type=torch.device(predictor.device).type, enabled=False):
        spectral = predictor.spectrum(**collate_observed(observed, device=predictor.device))
        z = spectral["embedding"].float()
        fp = spectral["fingerprint_logits"].float().sigmoid()
        for start in range(0, len(candidates), batch_size):
            batch = candidates[start:start + batch_size]
            graph = assemble_prepared_graph_batch(batch, prepared_graphs, device=predictor.device)
            molecular = predictor.molecular(**graph).float()
            cosine = (z @ molecular.T)[0]
            target = graph["fingerprints"].float()
            overlap = (fp * target).sum(-1)
            tanimoto = overlap / (fp.sum(-1) + target.sum(-1) - overlap).clamp_min(1e-12)
            block = torch.stack((cosine, tanimoto), -1).cpu().numpy()
            if not np.isfinite(block).all():
                raise ValueError("Nonfinite prepared reference retrieval score")
            scores.append(block)
    return np.concatenate(scores, axis=0)


def refine_near_tie_scores(predictor, observed_groups, candidate_groups, raw_scores, *, prepared_graphs,
                           ranking_scores=None, band=2e-5, top_k=25):
    """Recompute only ambiguous complete groups with the B1/128 reference.

    ``ranking_scores`` can supply candidate-aligned scalar fused scores for each
    group, in addition to the raw cosine/fingerprint channels always inspected.
    The band is conservative numerical tolerance, never a ranking quantizer.
    All reference scores replace an ambiguous group's entire score list; final
    ranking remains the existing exact score/key/SMILES ordering.
    """
    import time
    _positive_integer(top_k, "top_k")
    if not isinstance(band, (int, float)) or not np.isfinite(band) or band < 0:
        raise ValueError("Near-tie band must be finite and nonnegative")
    if len(observed_groups) != len(candidate_groups) or len(raw_scores) != len(candidate_groups):
        raise ValueError("Near-tie query groups must align")
    additional = ranking_scores or {}
    if not isinstance(additional, Mapping) or any(len(values) != len(candidate_groups) for values in additional.values()):
        raise ValueError("Additional ranking score groups must align")
    if set(additional) & {"cosine", "fingerprint"}:
        raise ValueError("Additional ranking channels must not replace raw neural channels")
    prepared_graphs = _validated_prepared_graphs(prepared_graphs)
    output = [np.array(values, dtype=np.float64, copy=True) for values in raw_scores]
    triggers = {}
    for index, (values, candidates) in enumerate(zip(output, candidate_groups)):
        if values.shape != (len(candidates), 2) or not np.isfinite(values).all():
            raise ValueError("Near-tie scores must be finite and candidate-aligned")
        channels = {"cosine": values[:, 0], "fingerprint": values[:, 1]}
        channels.update({name: np.asarray(scores[index], dtype=np.float64) for name, scores in additional.items()})
        for name, scores in channels.items():
            if scores.shape != (len(candidates),) or not np.isfinite(scores).all():
                raise ValueError("Near-tie ranking scores must be finite and candidate-aligned")
            ordered = sorted(range(len(candidates)), key=lambda i: (-float(scores[i]), candidates[i].key, candidates[i].smiles))[:top_k + 1]
            if any(abs(float(scores[left]) - float(scores[right])) <= band
                   for left, right in zip(ordered, ordered[1:])):
                triggers.setdefault(index, []).append(name)
    started = time.monotonic()
    for index in triggers:
        output[index] = score_reference_prepared(predictor, observed_groups[index], candidate_groups[index],
                                                  prepared_graphs).astype(np.float64, copy=False)
    report = {"band": float(band), "top_k": top_k, "total_groups": len(output),
              "refined_groups": len(triggers), "refined_group_indices": list(triggers),
              "trigger_channels": {str(index): names for index, names in triggers.items()},
              "reference_candidate_rows": sum(len(candidate_groups[index]) for index in triggers),
              "reference_elapsed_seconds": time.monotonic() - started,
              "reference_execution": "FP32 B1 spectrum and candidate batch128 from verified mechanical bytes",
              "raw_to_refined": compare_neural_batches(raw_scores, output, candidate_groups),
              "scope": "Measured ambiguity refinement; no promise of raw batch bit equality or untested fused ranks."}
    return output, report


def compare_neural_batches(reference, actual, candidate_groups):
    """Record measured FP32 reduction differences and stable standalone rankings."""
    if len(reference) != len(actual) or len(actual) != len(candidate_groups):
        raise ValueError("Parity comparison groups must align")
    maxima = np.zeros(2, dtype=np.float64)
    mismatches = {"cosine_top25": 0, "fingerprint_top25": 0}
    for before, after, candidates in zip(reference, actual, candidate_groups):
        before, after = np.asarray(before), np.asarray(after)
        if before.shape != after.shape or before.shape != (len(candidates), 2):
            raise ValueError("Parity comparison candidate shapes differ")
        if not np.isfinite(before).all() or not np.isfinite(after).all():
            raise ValueError("Parity comparison requires finite values")
        if len(candidates):
            maxima = np.maximum(maxima, np.max(np.abs(before - after), axis=0))
        for column, name in enumerate(mismatches):
            order = lambda values: sorted(range(len(candidates)), key=lambda i: (-float(values[i, column]), candidates[i].key, candidates[i].smiles))[:25]
            mismatches[name] += order(before) != order(after)
    return {"queries": len(actual), "candidate_rows": sum(map(len, candidate_groups)),
            "max_abs_cosine_difference": float(maxima[0]), "max_abs_fingerprint_difference": float(maxima[1]),
            "fp32_within_1e_5": bool(max(maxima) < 1e-5), "bit_exact": bool(not maxima.any()),
            "rank_mismatch_queries": mismatches,
            "scope": "Measured score and standalone rank parity only; fused top25 must also be compared."}


def _maximum_inverted_score_gap(first_order, second_order, first_scores):
    """Exhaustive inversion bound in O(N), after sorting both permutations.

    Scan the second order. Among previously seen candidates, the largest rank
    in the first order also has the smallest first score. If that rank exceeds
    the current rank, it is an inverted pair and maximizes the score gap to any
    inverted predecessor. Thus prefix extrema cover every pair without an
    O(N²) pair table. Swapping the orders checks gaps in the other score array.
    """
    ranks = np.empty(len(first_order), dtype=np.int64)
    for rank, index in enumerate(first_order):
        ranks[index] = rank
    largest, witness, maximum, inverted_rows = -1, None, 0., 0
    for index in second_order:
        rank = int(ranks[index])
        if largest > rank:
            previous = first_order[largest]
            gap = float(first_scores[index]) - float(first_scores[previous])
            if witness is None or gap > maximum:
                maximum, witness = gap, (index, previous)
            inverted_rows += 1
        largest = max(largest, rank)
    return maximum, witness, inverted_rows


def compare_neural_reference_ties(reference, actual, candidate_groups, *, score_atol=1e-5,
                                  rank_band=1e-5, top_k=25):
    """Tie-aware numerical reference check, preserving raw exact rank differences.

    Each caller must explicitly declare which channel admits near-tie
    equivalence; this report does not relax any other channel, fused-ranking or
    FormulaNet gate. It requires strict absolute score error <score_atol
    and proves that EVERY order inversion, including below Top25, has score
    gaps <=rank_band in BOTH arrays. No scores are rounded, reordered or edited.
    The report does not infer any cause for observed repeat-call differences.
    """
    _positive_integer(top_k, "top_k")
    for name, value, positive in (("score_atol", score_atol, True), ("rank_band", rank_band, False)):
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value)
                or (value <= 0 if positive else value < 0)):
            raise ValueError(name + " must be a finite valid tolerance")
    exact = compare_neural_batches(reference, actual, candidate_groups)
    channels = ("cosine", "fingerprint")
    maximum_error, maximum_reference_gap, maximum_actual_gap = 0., 0., 0.
    mismatch_counts = {name + f"_top{top_k}": 0 for name in channels}
    inverted_groups = dict.fromkeys(channels, 0)
    outside = []
    for group, (before, after, candidates) in enumerate(zip(reference, actual, candidate_groups)):
        before, after = np.asarray(before, dtype=np.float64), np.asarray(after, dtype=np.float64)
        if len(candidates):
            maximum_error = max(maximum_error, float(np.max(np.abs(before - after))))
        for column, name in enumerate(channels):
            ordered = lambda values: sorted(range(len(candidates)),
                key=lambda i: (-float(values[i, column]), candidates[i].key, candidates[i].smiles))
            first, second = ordered(before), ordered(after)
            mismatch_counts[name + f"_top{top_k}"] += first[:top_k] != second[:top_k]
            gap_before, pair_before, count_before = _maximum_inverted_score_gap(first, second, before[:, column])
            gap_after, pair_after, count_after = _maximum_inverted_score_gap(second, first, after[:, column])
            maximum_reference_gap = max(maximum_reference_gap, gap_before)
            maximum_actual_gap = max(maximum_actual_gap, gap_after)
            inverted_groups[name] += bool(count_before or count_after)
            if (gap_before > rank_band or gap_after > rank_band) and len(outside) < 8:
                pair = pair_before if gap_before > rank_band else pair_after
                left, right = pair
                outside.append({"group_index": group, "channel": name,
                    "candidate_indices": [int(left), int(right)],
                    "reference_scores": [float(before[left, column]), float(before[right, column])],
                    "actual_scores": [float(after[left, column]), float(after[right, column])],
                    "maximum_reference_inversion_gap": gap_before,
                    "maximum_actual_inversion_gap": gap_after})
    score_passed = maximum_error < score_atol
    band_passed = maximum_reference_gap <= rank_band and maximum_actual_gap <= rank_band
    return {"passed": bool(score_passed and band_passed), "score_bound_passed": bool(score_passed),
            "inversion_band_passed": bool(band_passed), "score_atol": float(score_atol),
            "rank_band": float(rank_band), "top_k": top_k, "raw_exact_comparison": exact,
            "exact_rank_mismatch_queries": mismatch_counts, "inverted_groups": inverted_groups,
            "maximum_abs_score_difference": maximum_error,
            "maximum_reference_inversion_gap": maximum_reference_gap,
            "maximum_actual_inversion_gap": maximum_actual_gap,
            "outside_band_witnesses": outside, "all_candidate_inversions_checked": True,
            "inversion_method": "Both complete stable permutations checked by monotone prefix extrema",
            "scope": "Numerical near-tie equivalence only for explicitly permitted channels; exact rank differences retained, all other channel/fused/formula gates remain separate and strict."}
