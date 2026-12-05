"""Exploratory level-2 crossfit; deliberately not strict nested evaluation."""
from __future__ import annotations
import time
import sys
import numpy as np
import torch
from src.chemistry.official_identity import canonicalize_smiles_to_ik14
from src.pipeline.stage3_evaluation import FEATURE_NAMES

CROSSFIT_CAVEAT = ("Fusion fits use labels from the other four outer folds. Those outer models may "
    "have trained on this reporting fold; level-2 crossfit is exploratory and is not unbiased strict nested OOF.")


def fusion_candidates(names, trials, seed):
    if trials < 1:
        raise ValueError("Positive fusion trial count required")
    rng = np.random.default_rng(seed)
    result = [{name: float(name == selected) for name in names} for selected in names]
    result += [{name: 1. / len(names) for name in names}]
    result += [dict(zip(names, map(float, rng.dirichlet(np.ones(len(names)))))) for _ in range(trials)]
    return result


def reciprocal_rank_table(records, weights, *, device="cpu", top_k=25):
    """One reusable numerical table matching this Python's float ``sum``.

    Final serialized identities for the union of actual top25 predictions are
    checked with the literal official function. Stored candidate keys never
    substitute for that boundary without this check.
    """
    if type(top_k) is not int or top_k < 1:
        raise ValueError("Positive integer ranking cutoff required")
    for weight in weights:
        values = [float(value) for value in weight.values()]
        if not values or not all(np.isfinite(value) and value >= 0 for value in values) or sum(values) <= 0:
            raise ValueError("Fusion weights must be finite, nonnegative and have positive sum")
    output = np.zeros((len(records), len(weights)), dtype=np.float64)
    with torch.inference_mode(), torch.autocast(device_type=torch.device(device).type, enabled=False):
        for position, record in enumerate(records):
            feature = record["features"]
            if any(set(weight) - set(feature["active_features"]) for weight in weights):
                raise ValueError("Weight uses an unavailable feature")
            candidates = sorted(feature["candidates"], key=lambda row: (row["key"], row["smiles"]))
            truth = canonicalize_smiles_to_ik14(record["truth_smiles"])
            if not truth:
                raise ValueError("Invalid official scoring truth")
            if not candidates:
                continue
            names = list(candidates[0]["features"])
            if any(list(row["features"]) != names for row in candidates):
                raise ValueError("Feature reduction order differs within a query")
            values = torch.tensor([[float(row["features"][name]) for row in candidates] for name in names],
                                  dtype=torch.float64, device=device)
            if not torch.isfinite(values).all():
                raise ValueError("Nonfinite feature table")
            scores = torch.zeros((len(weights), len(candidates)), dtype=torch.float64, device=device)
            compensation = torch.zeros_like(scores)
            compensated = sys.implementation.name == "cpython" and sys.version_info >= (3, 12)
            # CPython3.12+ sum uses Neumaier compensation, not a naive left
            # fold. Separate eager ops mirror bltinmodule.c; no GEMM/FMA.
            for column, name in enumerate(names):
                coefficient = torch.tensor([float(weight.get(name, 0.)) for weight in weights],
                                           dtype=torch.float64, device=device)
                product = coefficient[:, None] * values[column][None, :]
                following = scores + product
                if compensated:
                    correction = torch.where(scores.abs() >= product.abs(),
                        (scores - following) + product, (product - following) + scores)
                    compensation = compensation + correction
                scores = following
            if compensated:
                scores = torch.where((compensation != 0) & torch.isfinite(compensation),
                                     scores + compensation, scores)
            for index, weight in enumerate(weights):
                positive = {name for name, value in weight.items() if float(value) > 0}
                if positive in ({"stage2"}, {"formula"}):
                    name = next(iter(positive))
                    scores[index, values[names.index(name)] <= 0] = -torch.inf
            indices = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :top_k]
            valid = torch.gather(scores, 1, indices).isfinite().cpu().numpy()
            selected = indices.cpu().numpy()
            used = set(map(int, selected[valid]))
            official = {}
            for index in used:
                key = canonicalize_smiles_to_ik14(candidates[index]["smiles"])
                if not key or key != candidates[index]["key"]:
                    raise ValueError("Ranked candidate differs from final serialized official identity")
                official[index] = key
            for trial, ranking in enumerate(selected):
                rank = next((rank for rank, index in enumerate(ranking, 1)
                             if valid[trial, rank - 1] and official[int(index)] == truth), None)
                output[position, trial] = 1 / rank if rank else 0.
    return output


def fit_level2_crossfit(records, *, trials=128, seed=42, device="cpu"):
    if {int(row["fold"]) for row in records} != set(range(5)):
        raise ValueError("Level-2 crossfit requires five actual outer folds")
    active = set(records[0]["features"]["active_features"])
    for row in records:
        feature = row["features"]
        if set(feature["active_features"]) != active:
            raise ValueError("Outer folds disagree on feature availability")
        if int(row["fold"]) not in feature["checkpoint_provenance"]["excluded_training_folds"]:
            raise ValueError("Outer feature model did not exclude its own query fold")
        if "formula" in active and int(row["fold"]) not in (feature.get("formula_checkpoint_provenance") or {}).get("excluded_training_folds", []):
            raise ValueError("Outer formula model did not exclude its own query fold")
    names = [name for name in FEATURE_NAMES if name in active]
    candidates, spans = [], {}
    for fold in range(5):
        start = len(candidates)
        candidates.extend(fusion_candidates(names, trials, seed + fold))
        spans[fold] = (start, len(candidates))
    started = time.monotonic()
    table = reciprocal_rank_table(records, candidates, device=device)
    weights, tuning = {}, {}
    for fold, (start, stop) in spans.items():
        selected = [i for i, row in enumerate(records) if int(row["fold"]) != fold]
        if {int(records[i]["fold"]) for i in selected} != set(range(5)) - {fold}:
            raise ValueError("Four distinct source folds required for fusion fit")
        best, score = None, -1.
        for column in range(start, stop):
            value = sum(float(table[i, column]) for i in selected) / len(selected)
            if value > score:
                best, score = candidates[column], value
        weights[fold] = best
        tuning[str(fold)] = {"reporting_fold": fold, "training_folds": sorted(set(range(5)) - {fold}),
            "tuning_molecules": len(selected), "target_fold_labels_used_for_its_fusion_fit": 0,
            "method": "level2_crossfit", "strict_nested": False, "level2_crossfit_unbiased": False,
            "tuning_mrr_at_25": score, "trials": stop - start, "seed": seed + fold,
            "metric_scope": "Exploratory level-2 fit objective, not held-out MRR", "caveat": CROSSFIT_CAVEAT}
    return weights, tuning, {"device": str(device), "dtype": "float64", "weight_vectors": len(candidates),
        "query_tables": len(records), "elapsed_seconds": time.monotonic() - started,
        "reduction": ("CPython3.12+ Neumaier compensated float64 sum" if sys.version_info >= (3, 12)
                      else "CPython ordered float64 sum"),
        "official_identity": "literal verification of ranked union"}
